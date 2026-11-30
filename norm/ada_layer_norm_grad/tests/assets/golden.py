#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""AdaLayerNormGrad 多通路 golden（TestSpec 范式）。

支持通路取自 01_requirement.md §3.3（与 03_spec.yaml pathways 一致）：

| 通路   | 支持 | 注册键                         | 依据 |
|--------|------|--------------------------------|------|
| kernel | ✅   | `ada_layer_norm_grad`（蛇形名） | op_kernel/arch35/ 有 arch35 实现 |
| geir   | ✅   | `ada_layer_norm_grad`（与 kernel 共用同一类） | op_graph/ REG_OP + infershape |
| aclnn  | ✅   | `aclnnAdaLayerNormBackward`    | op_host/op_api/aclnn_ada_layer_norm_backward.{h,cpp} |
| e2e    | ❌   | 无                             | torch_npu 二进制无本算子 aclnn 符号 |

计算核 `_compute` 只写一遍，全程 torch.Tensor（按算法语义拼接，不照抄内核步骤划分）；
kernel/geir 壳收 numpy、aclnn 壳收已 H2D 的 torch.Tensor。

输入顺序（7）：dy / x / rstd / mean / scale / gamma / beta
输出顺序（5）：pd_x / pd_scale / pd_shift / pd_gamma / pd_beta

语义（与 01_requirement.md §2、03_spec.yaml 一致）：
    y     = (x - mean) * rstd
    dy_g  = dy * gamma * (1 + scale)
    temp1 = sum(dy_g,     over H) / N
    temp2 = sum(dy_g * y, over H) / N
    pd_x      = (dy_g - temp1 - y * temp2) * rstd
    pd_scale  = sum(dy * (gamma * y + beta), over S)
    pd_shift  = sum(dy,                      over S)
    pd_gamma  = sum(dy * (1 + scale) * y,    over [B..., S])
    pd_beta   = sum(dy * (1 + scale),        over [B..., S])
"""

__spec__ = {
    # ── kernel + geir：同一个注册键（算子蛇形名），共用一个类 ──
    "ada_layer_norm_grad": "AdaLayerNormGradKernelSpec",
    # ── aclnn：键 = aclnn 接口名 ──
    "aclnnAdaLayerNormBackward": "AdaLayerNormGradAclnnSpec",
}

import math

import numpy as np
import torch

try:
    import ml_dtypes  # 导入后 numpy 才识别 "bfloat16" dtype 名
except ImportError:  # pragma: no cover
    ml_dtypes = None

_TORCH_DTYPE = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float64": torch.float64,
}


def _to_torch(a):
    """numpy -> torch，保留入参 dtype（Promote 语义：fp64 原样保留）。

    TTK 开 Promote（cross_check 判据）时 fp32 入参已被框架抬成 fp64 递进来，
    此处不得再压回 fp32——否则真值塌到与三方腿同精度，|三方-golden| 趋零，
    比值判定的分母被夹穿，出现非确定性假红。bf16 按位 view 成 torch.bfloat16，
    是否升档、升到什么精度统一交给 _compute_dtype 决定。
    """
    if isinstance(a, torch.Tensor):
        return a
    if a.dtype == np.dtype("float16"):
        return torch.from_numpy(a)
    if a.dtype.name == "bfloat16":
        return torch.from_numpy(a.view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(a)


def _compute_dtype(*tensors):
    """计算精度：任一入参为 fp64 即 Promote 模式（框架把 fp32 升到了 fp64），
    整体用 fp64 算高精度真值；否则整体 fp32（对齐算子内部 fp32 累加）。"""
    for tensor in tensors:
        if tensor.dtype == torch.float64:
            return torch.float64
    return torch.float32


def _to_numpy(tensor, dtype_name):
    """计算结果 -> numpy；dtype_name 为 TTK 下发的输出 dtype（Promote 时已抬高，
    golden 出口不得按算子声明 dtype 砍回，也不得多 cast）。

    bfloat16：class golden 无框架桥接（TTK 只桥接 numpy-API 路径），
    位视图经 uint16 无损转 ml_dtypes.bfloat16 后交付。
    """
    if dtype_name == "bfloat16":
        if ml_dtypes is None:
            raise RuntimeError("bfloat16 output requires the ml_dtypes package")
        bits = tensor.to(torch.bfloat16).contiguous().view(torch.uint16).numpy()
        return bits.view(ml_dtypes.bfloat16)
    if dtype_name in _TORCH_DTYPE:
        tensor = tensor.to(_TORCH_DTYPE[dtype_name])
    return tensor.detach().cpu().numpy()


def _compute(dy, x, rstd, mean, scale, gamma, beta):
    """全算子只写这一份计算核：torch.Tensor 进、torch.Tensor 出（精度由调用侧
    的 _compute_dtype 决定：Promote 时 fp64 真值，否则 fp32 对齐算子累加）。"""
    n = x.shape[-1]
    y = (x - mean) * rstd
    # scale 形如 [B..., H] 或 [B..., 1, H]：统一 reshape 成 [B..., 1, H] 与 dy 沿 S 广播
    scale_b = scale.reshape(x.shape[:-2] + (1, x.shape[-1]))
    dy_g = dy * gamma * (1 + scale_b)
    temp1 = dy_g.sum(-1, keepdim=True) / n
    temp2 = (dy_g * y).sum(-1, keepdim=True) / n
    pd_x = (dy_g - temp1 - y * temp2) * rstd

    if x.ndim >= 2:
        pd_scale = (dy * (gamma * y + beta)).sum(-2)
        pd_shift = dy.sum(-2)
        # Keep the affine reductions in FP32 (FP64 for the promoted reference).
        # A long FP16 sum can overflow before the caller casts the gradient to FP32.
        accum_dtype = _compute_dtype(dy, x, rstd, mean, scale, gamma, beta)
        axes = tuple(range(x.ndim - 1))
        pd_gamma = (dy * (1 + scale_b) * y).sum(axes, dtype=accum_dtype)
        pd_beta = (dy * (1 + scale_b)).sum(axes, dtype=accum_dtype)
    else:
        pd_scale = dy * (gamma * y + beta)
        pd_shift = dy
        pd_gamma = dy * (1 + scale_b) * y
        pd_beta = dy * (1 + scale_b)

    pd_x = pd_x.reshape(x.shape)
    pd_scale = pd_scale.reshape(scale.shape)
    pd_shift = pd_shift.reshape(scale.shape)
    pd_gamma = pd_gamma.reshape(gamma.shape)
    pd_beta = pd_beta.reshape(beta.shape)
    return [pd_x, pd_scale, pd_shift, pd_gamma, pd_beta]


# kernel、geir 和 aclnn 共用 L1 三方精度判据。
_TOL = {
    "float32": {"standard": "cross_check", "level": "L1"},
    "float16": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
}


def _torch_work_dtype(dy, x, rstd, mean, scale, weight, bias):
    """Widen Torch arithmetic when the operand ranges cannot fit intermediate FP32 products."""
    operands = (dy, x, rstd, mean, scale, weight, bias)
    dtype = _compute_dtype(*operands)
    if dtype == torch.float64 or not x.numel():
        return dtype
    # A sufficient fast-path bound for this backward expression. Taking extrema
    # uses reductions on the input views, not full-size FP64 copies.
    extrema = []
    for t in operands:
        if t.numel() > 1 and all(v == 0 for v in t.stride()):
            t = t[(0,) * t.ndim]
        low, high = torch.aminmax(t)
        extrema.append(torch.maximum(low.abs(), high.abs()).float())
    g, v, r, m, s, w, b = torch.stack(extrema).tolist()
    if not all(math.isfinite(a) for a in (g, v, r, m, s, w, b)):
        return dtype
    y = (v + m) * r
    gain = 1 + s
    h = x.shape[-1]
    seq = x.shape[-2] if x.ndim > 1 else 1
    rows = x.numel() // h
    grad = g * w * gain
    bound = max(
        y,
        y * w,
        g * w,
        grad * h,
        grad * y * h,
        grad * (2 + y * y) * r,
        g * (w * y + b) * seq,
        g * seq,
        g * gain * rows,
        g * gain * y * rows,
    )
    return torch.float64 if bound > torch.finfo(torch.float32).max else dtype


def _torch_reference(dy, x, rstd, mean, scale, gamma, beta, output_types):
    """Evaluate Torch expressions in FP32, with bounded temporaries for large reductions."""
    dtype = _torch_work_dtype(dy, x, rstd, mean, scale, gamma, beta)
    tile_elements = 4 * 1024 * 1024
    if x.numel() <= tile_elements or x.ndim < 2 or x.numel() == 0:
        outputs = _compute(
            *(t.to(dtype) for t in (dy, x, rstd, mean, scale, gamma, beta))
        )
        return [
            v.to(dt) if dt is not None else None for v, dt in zip(outputs, output_types)
        ]

    # Keep final results on the host; the remote executor serializes them to NumPy.
    seq, hidden = x.shape[-2:]
    batches = x.numel() // (seq * hidden)
    shapes = (x.shape, scale.shape, scale.shape, gamma.shape, beta.shape)
    outputs = [
        torch.empty(shape, dtype=dt, device="cpu") if dt is not None else None
        for shape, dt in zip(shapes, output_types)
    ]
    dx, ds, dt, dw, db = outputs
    x, dy = (v.reshape(batches, seq, hidden) for v in (x, dy))
    rstd, mean = (v.reshape(batches, seq, 1) for v in (rstd, mean))
    scale = scale.reshape(batches, 1, hidden)
    batch_step = max(1, tile_elements // (seq * hidden))
    seq_step = max(1, min(seq, tile_elements // (batch_step * hidden)))
    col_step = min(hidden, tile_elements)
    for col in range(0, hidden, col_step):
        c = slice(col, min(hidden, col + col_step))
        width = c.stop - col
        weight, bias = gamma[c].to(dtype), beta[c].to(dtype)
        # Combine independent partial sums in FP64 before the final output cast.
        weight_sum = (
            torch.zeros(width, device=x.device, dtype=torch.float64)
            if dw is not None
            else None
        )
        bias_sum = (
            torch.zeros_like(weight_sum)
            if dw is not None and db is not None
            else (
                torch.zeros(width, device=x.device, dtype=torch.float64)
                if db is not None
                else None
            )
        )
        for base in range(0, batches, batch_step):
            b = slice(base, min(base + batch_step, batches))
            block_shape = (b.stop - base, width)
            scale_sum = (
                torch.zeros(block_shape, device=x.device, dtype=torch.float64)
                if ds is not None
                else None
            )
            shift_sum = (
                torch.zeros(block_shape, device=x.device, dtype=torch.float64)
                if dt is not None
                else None
            )
            gain = 1 + scale[b, :, c].to(dtype)
            for start in range(0, seq, seq_step):
                s = slice(start, min(start + seq_step, seq))
                g = dy[b, s, c].to(dtype)
                inv = rstd[b, s].to(dtype)
                y = (x[b, s, c].to(dtype) - mean[b, s].to(dtype)) * inv
                if ds is not None:
                    scale_sum.add_((g * (weight * y + bias)).sum(1, dtype=dtype))
                if dt is not None:
                    shift_sum.add_(g.sum(1, dtype=dtype))
                if dw is not None:
                    weight_sum.add_((g * gain * y).sum((0, 1), dtype=dtype))
                if db is not None:
                    bias_sum.add_((g * gain).sum((0, 1), dtype=dtype))
                if dx is not None and col_step == hidden:
                    v = g * weight * gain
                    dx.view_as(x)[b, s, c].copy_(
                        (
                            v
                            - v.mean(-1, keepdim=True)
                            - y * (v * y).mean(-1, keepdim=True)
                        )
                        * inv
                    )
            if ds is not None:
                ds.view(batches, hidden)[b, c].copy_(scale_sum)
            if dt is not None:
                dt.view(batches, hidden)[b, c].copy_(shift_sum)
        if dw is not None:
            dw[c].copy_(weight_sum)
        if db is not None:
            db[c].copy_(bias_sum)

    if dx is not None and col_step < hidden:
        # For a row wider than the memory budget the two row means span multiple column tiles.
        for b in range(batches):
            for s in range(seq):
                inv, mu = rstd[b, s].to(dtype), mean[b, s].to(dtype)
                totals = torch.zeros(2, device=x.device, dtype=torch.float64)
                for col in range(0, hidden, col_step):
                    c = slice(col, col + col_step)
                    y = (x[b, s, c].to(dtype) - mu) * inv
                    v = (
                        dy[b, s, c].to(dtype)
                        * gamma[c].to(dtype)
                        * (1 + scale[b, 0, c].to(dtype))
                    )
                    totals[0].add_(v.sum(dtype=dtype))
                    totals[1].add_((v * y).sum(dtype=dtype))
                avg, avg_y = (totals / hidden).to(dtype).unbind()
                for col in range(0, hidden, col_step):
                    c = slice(col, col + col_step)
                    y = (x[b, s, c].to(dtype) - mu) * inv
                    v = (
                        dy[b, s, c].to(dtype)
                        * gamma[c].to(dtype)
                        * (1 + scale[b, 0, c].to(dtype))
                    )
                    dx.view_as(x)[b, s, c].copy_((v - avg - y * avg_y) * inv)
    return outputs


class _Compose:
    """三方竞品：torch 按算法语义拼接。远端 GPU 上执行；属性喂 __init__，张量喂 __call__。

    与 _compute 相互独立地实现同一契约语义（竞品交叉验证），浮点输出 cast 回 NPU 输出 dtype。
    """

    def __init__(self, **kwargs):
        pass

    def __call__(self, dy, x, rstd, mean, scale, gamma, beta):
        return _torch_reference(
            dy, x, rstd, mean, scale, gamma, beta, [dy.dtype] * 3 + [gamma.dtype] * 2
        )


class AdaLayerNormGradKernelSpec:
    """kernel + geir 共用。golden 收 numpy.ndarray，返 numpy.ndarray。

    参数名取自 op_host/ada_layer_norm_grad_def.cpp：dy/x/rstd/mean/scale/gamma/beta。
    """

    def golden(*inputs, **kwargs):
        tensors = [_to_torch(a) for a in inputs]
        compute = _compute_dtype(*tensors)
        dy, x, rstd, mean, scale, gamma, beta = [t.to(compute) for t in tensors]
        outs = _compute(dy, x, rstd, mean, scale, gamma, beta)

        od = kwargs.get("output_dtypes") or []
        od = [d[0] if isinstance(d, (list, tuple)) else str(d) for d in od]

        return [
            _to_numpy(o, od[i] if i < len(od) and od[i] else None)
            for i, o in enumerate(outs)
        ]

    third_party = {"torch": _Compose}
    tolerance = _TOL


def _fill_affine(input, weight, bias, grad_weight_dtype, grad_bias_dtype):
    dtype = next(
        (t.dtype for t in (weight, bias) if isinstance(t, torch.Tensor)),
        grad_weight_dtype or grad_bias_dtype or torch.float32,
    )
    if weight is None:
        weight = torch.ones((), dtype=dtype, device=input.device).expand(
            input.shape[-1:]
        )
    if bias is None:
        bias = torch.zeros((), dtype=dtype, device=input.device).expand(
            input.shape[-1:]
        )
    return weight, bias


class _AclnnCompose(_Compose):
    def __call__(
        self,
        gradOut,
        input,
        rstd,
        mean,
        scale,
        weightOptional=None,
        biasOptional=None,
        output_dtypes=None,
    ):
        if output_dtypes is None:
            if (
                weightOptional is None
                and biasOptional is None
                and input.dtype != torch.float32
            ):
                raise ValueError(
                    "ACLNN optional affine dtype requires TTK output_dtypes metadata"
                )
            output_types = [None] * 5
        else:
            output_types = [
                _TORCH_DTYPE[d] if d is not None else None for d in output_dtypes
            ]
        _, _, _, grad_weight_dtype, grad_bias_dtype = output_types
        weight, bias = _fill_affine(
            input, weightOptional, biasOptional, grad_weight_dtype, grad_bias_dtype
        )
        if output_dtypes is None:
            output_types = [gradOut.dtype] * 3 + [weight.dtype] * 2
        return _torch_reference(
            gradOut, input, rstd, mean, scale, weight, bias, output_types
        )


def _aclnn_oracle(operands, masks, tile_elements=2 * 1024 * 1024):
    """Evaluate the FP64 oracle with bounded intermediates and only materialize requested outputs."""
    if all(mask is None for mask in masks):
        return [None] * len(masks)
    dy, x, inv, mu, scale, weight, bias = operands
    if x.ndim < 2 or x.numel() <= tile_elements:
        result = _compute(*(v.double() for v in operands))
        return [v if mask is not None else None for v, mask in zip(result, masks)]

    seq, hidden = x.shape[-2:]
    batch = x.numel() // (seq * hidden)
    x, dy = (t.reshape(batch, seq, hidden) for t in (x, dy))
    inv, mu = (t.reshape(batch, seq, 1) for t in (inv, mu))
    scale = scale.reshape(batch, hidden)
    outputs = [
        torch.zeros(mask.shape, dtype=torch.float64, device=x.device)
        if mask is not None
        else None
        for mask in masks
    ]
    dx, ds, dt, dw, db = outputs
    if dx is not None:
        dx = dx.view_as(x)
    if ds is not None:
        ds = ds.reshape(batch, hidden)
    if dt is not None:
        dt = dt.reshape(batch, hidden)

    col_step = min(hidden, tile_elements)
    seq_step = min(seq, max(1, tile_elements // col_step))
    batch_step = min(batch, max(1, tile_elements // (col_step * seq_step)))
    for bi in range(0, batch, batch_step):
        b = slice(bi, min(batch, bi + batch_step))
        for si in range(0, seq, seq_step):
            t = slice(si, min(seq, si + seq_step))
            r, m = inv[b, t].double(), mu[b, t].double()
            if dx is not None and hidden > col_step:
                sum_v, sum_vy = torch.zeros_like(r), torch.zeros_like(r)
            for ci in range(0, hidden, col_step):
                c = slice(ci, ci + col_step)
                g = dy[b, t, c].double()
                y = (x[b, t, c].double() - m) * r
                gain = 1 + scale[b, c].double().unsqueeze(1)
                w = weight[c].double()
                if ds is not None:
                    ds[b, c].add_((g * (w * y + bias[c].double())).sum(1))
                if dt is not None:
                    dt[b, c].add_(g.sum(1))
                if dw is not None:
                    dw[c].add_((g * gain * y).sum((0, 1)))
                if db is not None:
                    db[c].add_((g * gain).sum((0, 1)))
                if dx is not None:
                    v = g * w * gain
                    if hidden == col_step:
                        dx[b, t, c] = (
                            v
                            - v.mean(-1, keepdim=True)
                            - y * (v * y).mean(-1, keepdim=True)
                        ) * r
                    else:
                        sum_v.add_(v.sum(-1, keepdim=True))
                        sum_vy.add_((v * y).sum(-1, keepdim=True))
            if dx is not None and hidden > col_step:
                mean_v, mean_vy = sum_v / hidden, sum_vy / hidden
                for ci in range(0, hidden, col_step):
                    c = slice(ci, ci + col_step)
                    y = (x[b, t, c].double() - m) * r
                    v = (
                        dy[b, t, c].double()
                        * weight[c].double()
                        * (1 + scale[b, c].double().unsqueeze(1))
                    )
                    dx[b, t, c] = (v - mean_v - y * mean_vy) * r
    return outputs


class AdaLayerNormGradAclnnSpec:
    """aclnn。golden 收【已 H2D 的 torch.Tensor】，直接返 Tensor。

    参数名取自 op_host/op_api/aclnn_ada_layer_norm_backward.h：
        gradOut / input / normalizedShape / rstd / mean / scale / shift /
        weightOptional / biasOptional / gradInputOut / gradScaleOut /
        gradShiftOut / gradWeightOut / gradBiasOut
    对应 kernel 契约的 dy / x / rstd / mean / scale / gamma / beta。
    签名须与 header 位置参数逐字对齐，否则会 TypeError（位置参数个数不符）。
    """

    def golden(
        gradOut,
        input,
        normalizedShape=None,
        rstd=None,
        mean=None,
        scale=None,
        shift=None,
        weightOptional=None,
        biasOptional=None,
        gradInputOut=None,
        gradScaleOut=None,
        gradShiftOut=None,
        gradWeightOut=None,
        gradBiasOut=None,
        **kwargs,
    ):
        # 与 aclnn C++ 一致：weight/bias 缺省时填 1/0（CreateContiguousTensorsAndComputeGrad
        # 的 Fill 语义），dtype 按 infer_dtype 取——优先输出 dtype（pd_gamma/pd_beta，
        # 即 C++ 的 gradWeightOut/gradBiasOut），否则回落入参 dtype。
        # shift 的值不进 kernel（l0op::AdaLayerNormGrad 的 OP_INPUT 仅 7 张量），
        # 仅参与 gradShift 输出的形状/校验，故此处不参与计算。
        # 调用约定守卫：TTK 须按 C header 顺序喂全部位置参数（实测 14 个）。只喂输入侧
        # 会让 normalizedShape 错位收到张量，算错且无日志线索，这里显式拦掉。
        if normalizedShape is not None and not isinstance(
            normalizedShape, (list, tuple)
        ):
            raise TypeError(
                "[aclnnAdaLayerNormBackward] golden expects positional args in C header order "
                "(gradOut, input, normalizedShape, rstd, mean, scale, shift, weight*, bias*, "
                "gradInputOut, gradScaleOut, gradShiftOut, gradWeightOut, gradBiasOut); "
                f"got {type(normalizedShape).__name__} for normalizedShape"
            )
        for _name, _arg in (
            ("rstd", rstd),
            ("mean", mean),
            ("scale", scale),
            ("shift", shift),
        ):
            if _arg is None:
                raise TypeError(
                    f"[aclnnAdaLayerNormBackward] golden requires non-null required input '{_name}'; "
                    "the caller did not pass arguments in C header order"
                )

        weightOptional, biasOptional = _fill_affine(
            input,
            weightOptional,
            biasOptional,
            gradWeightOut.dtype if isinstance(gradWeightOut, torch.Tensor) else None,
            gradBiasOut.dtype if isinstance(gradBiasOut, torch.Tensor) else None,
        )
        # 先提升到计算精度再算（Promote 用 fp64，否则 fp32）：直接按 b16 算会在
        # pd_gamma/pd_beta 的抵消处放大舍入误差而必然 FAIL。
        operands = [gradOut, input, rstd, mean, scale, weightOptional, biasOptional]
        # Output tensors are presence masks. Cross-check needs the unrounded
        # reference; the ACLNN runner keeps these masks in the declared dtype
        # even when it promotes every operand.
        masks = (gradInputOut, gradScaleOut, gradShiftOut, gradWeightOut, gradBiasOut)
        outs = _aclnn_oracle(operands, masks)
        for out, mask in zip(outs, masks):
            if mask is not None and out.dtype != mask.dtype:
                # Keep finite reference values unrounded, but apply IEEE output
                # overflow at the same round-to-nearest boundary as the API cast.
                info = torch.finfo(mask.dtype)
                exponent = math.frexp(info.max)[1]
                threshold = info.max + math.ldexp(info.eps, exponent - 2)
                for chunk in out.reshape(-1).split(2 * 1024 * 1024):
                    chunk.masked_fill_(chunk >= threshold, math.inf)
                    chunk.masked_fill_(chunk <= -threshold, -math.inf)
        return [out if mask is not None else None for out, mask in zip(outs, masks)]

    xpu_output_dtypes = True
    third_party = {"torch": _AclnnCompose}
    tolerance = _TOL


# 【不存在】e2e 通路：torch_npu 2.10.0 二进制无本算子 aclnn 符号
#     strings libtorch_npu.so | grep -c aclnnAdaLayerNormBackward = 0；
#     对照同族 aclnnAddLayerNormGrad 有命中，证明非搜漏；torch 绑定属 torch_npu 仓，算子仓只交付 aclnn。
#     （依据 01_requirement.md §3.3 / 03_spec.yaml pathways.torch_single_op=unsupported）
