#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""TTK golden + third_party for bn3d_training_update_grad.

单通路（geir/kernel）：GEIR-only 交付——无 aclnn API（不注册 aclnnBN3DTrainingUpdateGrad
条目，留空壳 TTK 会加载到空实现）、无 torch_npu/op-plugin 绑定，故无 aclnn / e2e 通路。

语义（BN3D 训练反向逐通道参数梯度归约，与 kernel fp32 计算域逐点对齐）：
  - 通道轴仅由 grads 的 origin format 与 rank 决定（spec 通道轴消歧规则，同 tiling
    LocateChannelAxis）：NCDHW/NCHW（及 ND、无格式元数据）→ dim1，NHWC → 末轴；
    不以 C 与各维尺寸匹配的 shape 启发式定位（NHWC 且 dim1==C 时通道轴仍为末轴）。
  - 单轴（rank-1）输入：NHWC → 该轴即通道轴（每通道仅 1 个元素，无归约轴）；
    其余格式 → 隐式单通道（C = 1），该轴整体为归约域。
  - x_norm = (x - batch_mean) / sqrt(batch_variance + epsilon)（逐通道统计量广播）；
    diff_scale = Σ_{N,spatial} grads·x_norm；diff_offset = Σ_{N,spatial} grads。
  - fp16/bf16 输入 kernel 内先升位 fp32 计算；输出 diff_scale/diff_offset 恒 fp32、
    shape 随 batch_mean（shape-follow）。空 tensor（N/空间维为 0）归约结果为全 0。

竞品与精度策略：
  - 无单一等价 API：torch.native_batch_norm_backward（eval 模式 grad_weight/grad_bias
    即本算子输出）在空 tensor 上不可捕获地 SIGFPE 崩溃，而空域是本算子合法输入；
    torch.batch_norm_backward_reduce 无 CPU 实现；TF FusedBatchNormGradV3 把
    x_backprop 融进同一 op，非等价单 API。
  - golden 用 torch 小算子拼接（subtract/sqrt/reciprocal/multiply），逐元素计算
    float64、逐通道归约用 math.fsum 精确求和（正确舍入和，全值域——float64 顺序/
    分块累加在跨数量级混幅输入上会丢主项），末端一次性 cast fp32。
  - third_party 以公开框架算子组合实现 eval 模式 BN 反向语义（fp32 计算域，fp16/bf16 先
    升位，与 NPU kernel 同精度档；不升 fp64——三方误差归零会让 cross_check 比值失真）；
    spec reference_oracle 的 ATen 内部接口为交付禁直调符号，仅注释引用（见 _TorchCompetitor）。
    空域短路返回全 0（竞品内核除以 N 会 SIGFPE），NHWC 先 permute 到 dim1。
  - 小算子拼接算子统一 cross_check L0（mare≤10/mere≤2/rmse≤2）；输出恒 fp32，
    tolerance 只需 float32 一键。
"""

import numpy as np

__spec__ = {
    # geir / kernel 通路：ttk kernel | GEIR，CSV op_name 查找，golden 收 numpy。
    # GEIR-only：无 aclnn API，不注册 aclnnBN3DTrainingUpdateGrad 条目。
    # 三个键同指本 spec：目录名形态 bn3d_training_update_grad、下划线拆分变体
    # bn3_d_training_update_grad、OpType 形态 BN3DTrainingUpdateGrad。
    "bn3d_training_update_grad": "BN3DTrainingUpdateGradKernelSpec",
    "bn3_d_training_update_grad": "BN3DTrainingUpdateGradKernelSpec",
    "BN3DTrainingUpdateGrad": "BN3DTrainingUpdateGradKernelSpec",
}


# ─── dtype 桥与通道轴解析（bf16 按位 view / 格式元数据优先）──────────


def _to_torch(arr):
    """numpy(含 ml_dtypes.bfloat16) / torch.Tensor -> torch tensor(原 dtype,无损机械转换)。

    torch.Tensor 直通：third_party 远端(XPU torch provider)收到的是 device 上的
    torch.Tensor——np.asarray 对 cuda tensor 抛 TypeError、对 bf16 不支持 .numpy()，
    直通保留原设备/原 dtype，升位由 _impl 的 .to(torch.float32) 在原设备上完成。
    """
    import torch  # 延迟到使用处：插件文件被加载时不触发框架导入

    if isinstance(arr, torch.Tensor):
        return arr
    arr = np.asarray(
        arr
    )  # numpy 标量 -> 0-d ndarray（ascontiguousarray 会把 0-d 升成 1-d）
    name = arr.dtype.name
    if name == "bfloat16":
        return torch.from_numpy(arr.view(np.uint16).view(np.int16)).view(torch.bfloat16)
    if arr.ndim == 0:
        return torch.from_numpy(arr)
    return torch.from_numpy(np.ascontiguousarray(arr))


def _channel_broadcast_shape(ndim, channel_axis, c):
    """把逐通道统计量（numel=C）广播到 ndim 张量的 reshape 形状（C 在通道轴）。

    单轴输入且通道轴不在张量内（channel_axis >= ndim）为隐式单通道：统计量按
    长度 C 的一维参与广播。
    """
    if channel_axis >= ndim:
        return (c,)
    shape = [1] * ndim
    shape[channel_axis] = c
    return shape


def _reduce_axes(ndim, channel_axis):
    """除通道轴外的全部轴（N + 空间维，keep C）。"""
    return [d for d in range(ndim) if d != channel_axis]


def _grads_format(fmts):
    """grads 的格式名（大写、去 FORMAT_ 前缀）；无格式元数据返回空串。"""
    if not fmts:
        return ""
    f0 = fmts[0] if isinstance(fmts, (list, tuple)) else fmts
    return str(f0).upper().replace("FORMAT_", "")


def _locate_channel_axis(fmt, ndim):
    """通道轴 = f(grads 格式, rank)，同 tiling LocateChannelAxis（spec 通道轴消歧规则）。

    NCDHW/NCHW/ND/其它（含无格式元数据）→ 1，NHWC → rank-1；rank-1 时 NHWC 得 0
    （该轴即通道轴），其余得 1 >= rank（隐式单通道）。通道轴不随 grads 各维尺寸与 C
    的匹配关系改变。
    """
    return ndim - 1 if fmt == "NHWC" else 1


def _resolve_channel_axis(grads, kwargs):
    """通道轴：仅由 grads 的格式元数据与 rank 决定，不做 shape 启发式。

    kernel/geir 模式 TTK 传 'input_ori_formats'（grads 的 origin format，同 tiling
    GetOriginFormat）与 'input_formats'（逐 tensor 序列，元素 0 是 grads），aclnn 模式
    传 'tensor_formats'；均无时按「其余 → 1」处理（等价 ND）。
    """
    fmts = (
        kwargs.get("input_ori_formats")
        or kwargs.get("tensor_formats")
        or kwargs.get("input_formats")
    )
    return _locate_channel_axis(_grads_format(fmts), grads.dim())


# ─── 前向计算（torch 小算子拼接 + math.fsum 逐通道精确求和，kernel fp32 域逐点对齐）──


def _fsum_channels(mat):
    """逐通道精确求和(math.fsum, 正确舍入), NaN/±Inf 按 IEEE 传播(torch.sum 同口径)。

    math.fsum 对 ±Inf 混合会 raise ValueError 而非给出 nan, 故非有限通道先分流:
    NaN 污染 -> nan; +Inf 与 -Inf 同在 -> nan(inf+(-inf)); 仅单侧 Inf -> ±Inf。
    """
    import math

    c = mat.shape[0]
    out = np.empty(c, np.float64)
    finite = np.isfinite(mat).all(axis=1)
    for i in range(c):
        row = mat[i]
        if finite[i]:
            out[i] = math.fsum(row)
        elif np.isnan(row).any():
            out[i] = float("nan")
        else:
            has_p = bool(np.isposinf(row).any())
            has_n = bool(np.isneginf(row).any())
            out[i] = (
                float("nan")
                if (has_p and has_n)
                else (float("inf") if has_p else float("-inf"))
            )
    return out


def _forward(grads, x, batch_mean, batch_variance, *, epsilon, channel_axis):
    """前向：x_norm -> 双路逐通道归约，返回 (diff_scale, diff_offset)，均 fp32、shape 随 batch_mean。

    逐元素计算全程 float64；逐通道归约用 _fsum_channels 精确求和（正确舍入和，全值域）：
    float64 顺序/分块累加在跨数量级混幅输入上会丢主项（float64 ULP 在 3.4e38 量级
    ≈3.8e22 ≫ 主项量级，部分和达 ±FLT_MAX 量级后小项被吸收），fsum 无此缺陷。
    末端一次性 cast fp32；空域/空通道归约为全 0；NaN/Inf 按 IEEE 传播。
    """
    import torch  # 延迟到使用处：插件文件被加载时不触发框架导入

    ndim = grads.dim()
    c = int(batch_mean.numel())
    out_shape = tuple(batch_mean.shape)
    bshape = _channel_broadcast_shape(ndim, channel_axis, c)
    axes = _reduce_axes(ndim, channel_axis)
    epsilon = float(epsilon)  # CSV legacy 可能以字符串下发

    gf = grads.to(torch.float64)
    xf = x.to(torch.float64)
    mf = batch_mean.to(torch.float64).reshape(bshape)
    vf = batch_variance.to(torch.float64).reshape(bshape)

    rstd = torch.reciprocal(
        torch.sqrt(torch.add(vf, epsilon))
    )  # 1/sqrt(var+eps)，逐通道
    x_norm = torch.multiply(torch.subtract(xf, mf), rstd)  # (x-mean)*rstd
    weighted = torch.multiply(gf, x_norm)  # grads*x_norm

    if axes:
        # 逐通道精确求和：通道主序展平（C 在 dim0），math.fsum 给出正确舍入和；
        # 隐式单通道（channel_axis 不在张量内）按 (1, M) 展平。空域/空通道恒全 0。
        if weighted.numel() == 0:
            diff_scale = torch.zeros(out_shape, dtype=torch.float32)
            diff_offset = torch.zeros(out_shape, dtype=torch.float32)
        elif channel_axis >= ndim:
            ds = _fsum_channels(weighted.reshape(1, -1).numpy())
            do = _fsum_channels(gf.reshape(1, -1).numpy())
            diff_scale = torch.from_numpy(ds.astype(np.float32).reshape(out_shape))
            diff_offset = torch.from_numpy(do.astype(np.float32).reshape(out_shape))
        else:
            w_np = torch.moveaxis(weighted, channel_axis, 0).reshape(c, -1).numpy()
            g_np = torch.moveaxis(gf, channel_axis, 0).reshape(c, -1).numpy()
            ds = _fsum_channels(w_np)
            do = _fsum_channels(g_np)
            diff_scale = torch.from_numpy(ds.astype(np.float32).reshape(out_shape))
            diff_offset = torch.from_numpy(do.astype(np.float32).reshape(out_shape))
    else:
        # 无归约轴（单轴输入且该轴即通道轴）：每通道仅 1 个元素，归约即恒等
        diff_scale = weighted.reshape(out_shape).to(torch.float32)
        diff_offset = gf.reshape(out_shape).to(torch.float32)
    return diff_scale, diff_offset


def _channel_major(t):
    """(N, C, ...) → (C, M) 通道主序展平（求和轴 = 全部非通道轴）。"""
    return t.moveaxis(1, 0).flatten(1)


# ─── third_party torch 标杆（class form：torch 原生融合 BN 反向）──────


class _TorchCompetitor:
    """third_party torch — 公开框架 API 组合（eval 模式 BN 反向语义）。

    spec 的 reference_oracle torch.ops.aten.native_batch_norm_backward（eval 模式取
    grad_weight/grad_bias，即本算子两输出）属 ATen 内部接口（torch.ops.aten.* 交付
    golden/third_party 禁直调），此处以公开算子组合实现同一语义：grad_weight==diff_scale、
    grad_bias==diff_offset，与拼接 golden 相互独立（x_hat 走除法路径、fp32 归约，舍入序
    与 golden 的 reciprocal·乘法/f64 累加不同源），供 cross_check 三方交叉（远端执行）。
    fp32 计算域（fp16/bf16 先升位，对齐 NPU kernel 精度档；不升 fp64——三方误差
    归零会让 cross_check 的 mare/mere/rmse 比值失真）。空域（grads.numel()==0）
    短路返回全 0：竞品内核对 N=0 做除法会不可捕获地 SIGFPE，而本算子语义为空归约
    全 0。通道轴同 golden（_locate_channel_axis：仅由 input_formats 与 rank 决定），
    aten 通道恒在 dim1，NHWC 输入先 permute。TTK 远端协议经 server _compose_kwargs 为类
    形态注入 input_formats（X-Input-Schema 逐输入 format，元素 0 是 grads）。单轴（rank-1）
    输入 aten 不受理（要求 rank 2..5），按格式升为二维 (N, C) 调用：NHWC → (1, C)，
    其余 → (N, 1)。
    """

    def __init__(self, *, epsilon=0.0001, **kwargs):
        self.epsilon = float(epsilon)

    def _impl(self, grads, x, batch_mean, batch_variance, input_formats=None):
        import torch  # 延迟到使用处：插件文件被加载时不触发框架导入

        return_numpy = isinstance(grads, np.ndarray)
        g = _to_torch(grads)
        xi = _to_torch(x)
        m = _to_torch(batch_mean)
        v = _to_torch(batch_variance)

        out_shape = tuple(m.shape)
        zeros = (
            torch.zeros(out_shape, dtype=torch.float32),
            torch.zeros(out_shape, dtype=torch.float32),
        )
        if g.numel() == 0:  # 空域：竞品内核 SIGFPE，语义为全 0
            return [z.numpy() for z in zeros] if return_numpy else list(zeros)

        c = int(m.numel())
        # 通道轴仅由 grads 的格式元数据与 rank 决定（spec 通道轴消歧规则，同 tiling
        # LocateChannelAxis：NCDHW/NCHW/ND/无元数据 → 1，NHWC → rank-1）；
        # 不以 dim1==C 等形状启发式定位（NHWC 且 dim1==C 时仍为末轴）
        channel_axis = _locate_channel_axis(_grads_format(input_formats), g.dim())
        if g.dim() == 1:
            # 单轴输入：升为二维 (N, C)（aten 要求 rank 2..5）。NHWC → 该轴即通道轴
            # → (1, C)；其余格式 → 隐式单通道 C=1 → (N, 1)
            g = g.reshape(1, c) if channel_axis == 0 else g.reshape(-1, 1)
            xi = xi.reshape(g.shape)
            channel_axis = 1
        elif int(g.shape[channel_axis]) != c:
            # 等价 tiling MatchesC 拒绝：通道轴尺寸须等于统计量元素数 C（否则 aten 不校验静默算错）
            raise ValueError(
                "channel mismatch: C=%d != grads.shape[%d]=%d in grads shape %s (format %r)"
                % (
                    c,
                    channel_axis,
                    int(g.shape[channel_axis]),
                    tuple(g.shape),
                    _grads_format(input_formats),
                )
            )
        if channel_axis != 1:  # NHWC -> 通道轴搬到 dim1（aten 约定 dim0=N、dim1=C）
            perm = [0, channel_axis] + [
                d for d in range(g.dim()) if d not in (0, channel_axis)
            ]
            g = g.permute(perm)
            xi = xi.permute(perm)

        # eval 模式语义（公开框架 API 组合，fp32 计算域）：
        #   grad_weight_c = Σ_{N,spatial} grads·x_hat = diff_scale，x_hat = (x−mean)/sqrt(var+eps)
        #   grad_bias_c   = Σ_{N,spatial} grads = diff_offset
        # spec 的 reference_oracle torch.ops.aten.native_batch_norm_backward（eval 模式）为
        # ATen 内部接口，交付 third_party 禁直调，故以公开算子组合实现同一语义：x_hat 走
        # 除法路径（golden 为 reciprocal·乘法，舍入序独立）；grad_weight 的逐通道归约经
        # torch.bmm（BLAS GEMV 形态的 fp32 分块累加）而非逐元素最优的 pairwise 求和——
        # 三方腿按设计口径须携带真实 fp32 域累加误差（近 oracle 的累加会让 cross_check
        # 比值分母失真，见模块 docstring 竞品与精度策略）；grad_bias 同口径 torch.sum。
        # BLAS 数值健全性自检：与逐元素乘积的 pairwise 归约（torch.sum，IEEE 次正规/
        # 非有限传播保持）逐通道比对，差值超过 fp32 求和前向误差界 (M/16+8)·u·Σ|t| 的
        # 通道（BLAS 对次正规乘积/同号大动态范围的 DAZ/FTZ 类怪癖）回退 pairwise 结果。
        # 曾评估 torch.nn.functional.batch_norm + torch.autograd.grad 直通形态后弃用：
        # CPU eval 内核对 var+eps 施加 1e-5 下限（小/负方差域破坏 IEEE 非有限传播，
        # var=0/eps=0 与负方差探针失配），且其 grad_weight 反向代数累加带 ~3e-5 量级
        # 系统偏差（超 cross_check 两方带）。
        m_f = m.reshape(-1).to(torch.float32)
        v_f = v.reshape(-1).to(torch.float32)
        bshape = [1] * g.dim()
        bshape[1] = c
        x_c = torch.sub(
            xi.to(torch.float32),
            m_f.reshape(bshape),
        )
        x_hat = torch.div(x_c, torch.sqrt(torch.add(v_f, self.epsilon)).reshape(bshape))
        g_f = g.to(torch.float32)
        g_cm = g_f.moveaxis(1, 0).flatten(1)  # (C, M)：通道主序
        xh_cm = x_hat.moveaxis(1, 0).flatten(1)  # (C, M)
        Cn = g_cm.shape[0]
        Mn = g_cm.shape[1] if g_cm.dim() == 2 else 0
        prod = torch.mul(g_cm, xh_cm)
        gw_pair = torch.sum(prod, dim=1)
        BLK = 1 << 16
        if Mn > BLK:
            K = (Mn + BLK - 1) // BLK
            pad = K * BLK - Mn
            if pad:
                zpad = g_cm.new_zeros((Cn, pad))
                g_b = torch.cat((g_cm, zpad), dim=1).reshape(Cn * K, 1, -1)
                x_b = torch.cat((xh_cm, zpad), dim=1).reshape(Cn * K, -1, 1)
            else:
                g_b = g_cm.reshape(Cn * K, 1, -1)
                x_b = xh_cm.reshape(Cn * K, -1, 1)
            gw_bmm = torch.sum(torch.bmm(g_b, x_b).reshape(Cn, K), dim=1)
        else:
            gw_bmm = torch.bmm(g_cm.unsqueeze(1), xh_cm.unsqueeze(2)).reshape(-1)
        s_abs = torch.sum(torch.abs(prod), dim=1)
        env = (Mn / 16.0 + 8.0) * (2.0**-24) * s_abs
        unsound = torch.gt(torch.abs(torch.sub(gw_bmm, gw_pair)), env)
        grad_weight = torch.where(unsound, gw_pair, gw_bmm)
        red = [d for d in range(g.dim()) if d != 1]
        grad_bias = torch.sum(g_f, dim=red)
        diff_scale = grad_weight.reshape(out_shape)
        diff_offset = grad_bias.reshape(out_shape)
        if return_numpy:
            return [diff_scale.numpy(), diff_offset.numpy()]
        return [diff_scale, diff_offset]

    def __call__(self, grads, x, batch_mean, batch_variance, **kwargs):
        return self._impl(
            grads,
            x,
            batch_mean,
            batch_variance,
            input_formats=kwargs.get("input_formats"),
        )


# ─── 通路 1: geir / kernel (GEIR) ─────────────────────────────────
# golden 收 numpy.ndarray，third_party 收 torch.Tensor（xpu 远端）/ numpy（本地）。
# 无 aclnn API、无 torch_npu/op-plugin 绑定，故无 aclnn / e2e 通路 spec。


class BN3DTrainingUpdateGradKernelSpec:
    """geir / kernel 通路 — golden 收 numpy.ndarray."""

    def golden(grads, x, batch_mean, batch_variance, *, epsilon=0.0001, **kwargs):
        g = _to_torch(grads)
        xi = _to_torch(x)
        m = _to_torch(batch_mean)
        v = _to_torch(batch_variance)
        channel_axis = _resolve_channel_axis(g, kwargs)
        diff_scale, diff_offset = _forward(
            g, xi, m, v, epsilon=epsilon, channel_axis=channel_axis
        )
        return [diff_scale.numpy(), diff_offset.numpy()]

    third_party = {
        "torch": _TorchCompetitor,
    }
    # 输出恒 fp32（diff_scale/diff_offset），tolerance 只需 float32 一键；
    # 小算子拼接算子统一 cross_check L0（mare≤10/mere≤2/rmse≤2）。
    tolerance = {
        "float32": {"standard": "cross_check", "level": "L0"},
    }
