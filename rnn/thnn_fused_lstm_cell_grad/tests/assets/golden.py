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
"""ThnnFusedLstmCellGrad 三方交叉校验 Golden（cross_check 标准版）。

本文件是 ``golden.py`` 的三方 golden：golden 实现、third_party 竞品直调、
双通路注册与其完全一致，**仅精度标准由 ``mix_tolerance`` 改为 ``cross_check``**
（需远程 GPU torch 端点执行 third_party，端点配置见同目录 ``ttk.conf.yaml``）。

通路覆盖（GEIR/Kernel、ACLNN、torch.ops 各一个 Golden；tf/onnx 不支持）
--------------------------------------------------------------------
| 通路 | 注册名（CSV op_name/api_name） | Spec 类 | 入参形态 |
|:-----|:-------------------------------|:--------|:---------|
| Kernel/GEIR | ``thnn_fused_lstm_cell_grad`` | ``ThnnFusedLstmCellGradTestSpec`` | numpy.ndarray，def.cpp 输入参数序（dhy, dc, cx, cy, storage） |
| ACLNN | ``aclnnThnnFusedLstmCellBackward`` | ``AclnnThnnFusedLstmCellBackwardTestSpec`` | torch.Tensor，aclnn*.h 头文件参数序（gradHyOptional, gradCOptional, cx, cy, storage, hasBias, gradGatesOut, gradCxOut, gradBiasOut） |
| torch(E2E) | ``torch.ops.aten._thnn_fused_lstm_cell_backward_impl`` | ``TorchOpsThnnFusedLstmCellBackwardImplTestSpec`` | torch.Tensor，aten schema 参数序（grad_hy, grad_cy, cx, cy, workspace, has_bias） |
| tf / onnx | 不支持 | - | TF 无单算子对标（REQUIREMENTS §3）；onnx 无对应通路 |

torch 通路说明
--------------
- 算子无 torch_npu/op-plugin 适配（无 NPU dispatch 的 torch API），E2E 目标即竞品
  ``torch.ops.aten._thnn_fused_lstm_cell_backward_impl``（3 输出 impl 版；composite
  版 ``_thnn_fused_lstm_cell_backward`` 是 5 输出复制展开，不对齐，勿用），经远程
  GPU torch 端点执行；
- 该 aten 算子为 **CUDA-only**，E2E 框架默认的 CPU 同 API golden 不可用，故本通路
  golden 显式提供——复用与 Kernel/ACLNN 通路同一 ``_compute`` 单一计算核心（FP32
  计算域 + db 舍入前归约），仅参数名适配 aten schema（第 5 输入 aten 命名为
  ``workspace``，语义即本算子 ``storage``）。

物理隔离声明
------------
本模块与被测 kernel **物理隔离**：仅依赖 torch，**不 import** 任何 `op_kernel` /
`op_host` / `tiling` / `aclnn` 被测实现；语义唯一锚定 `spec.yaml`
`math_semantics.formula`（与 aten `_thnn_fused_lstm_cell_backward_impl` 同一数学
语义，已对 torch autograd 经预激活链路逐输出验证）。**禁用 numpy 计算接口**——
numpy 仅作为 kernel 通路入参/出参的边界表示（框架契约）。

数学语义（spec.yaml math_semantics.formula，门布局 [i, f, g, o]）::

    h           = dhy.shape[1]
    i, f, g, o  = storage[:, 0:h], storage[:, h:2h], storage[:, 2h:3h], storage[:, 3h:4h]
    tanh_cy     = tanh(cy)
    grad_c      = dhy * o * (1 - tanh_cy^2) + dc
    dc_prev     = grad_c * f
    dgi         = (grad_c * g) * i * (1 - i)
    dgf         = (grad_c * cx) * f * (1 - f)
    dgg         = (grad_c * i) * (1 - g^2)
    dgo         = (dhy * tanh_cy) * o * (1 - o)
    dgates      = cat([dgi, dgf, dgg, dgo], dim=1)     # 布局 [i, f, g, o]
    db          = sum(dgates_f32, dim=0)               # batch 维归约（has_bias=true）

升精度策略（FP16/BF16，计算前整体完成）
---------------------------------------
- golden 为 torch 小算子拼接（竞品 aten 为 CUDA-only，无法作 CPU golden）：
  输入 dtype ∈ {FP16, BF16} 时，**计算之前**将全部 5 路输入一次性升精度到 FP32，
  全程单一 FP32 计算域，**不在计算过程中升精度**；
- 末次**单回合**回输出 dtype（round-to-nearest-even，对齐 kernel CAST_NONE；
  超界 → ±Inf，对齐 PyTorch F2H）；
- `db` 取**舍入前** FP32 域 dgates 归约后单次舍入——对齐 kernel 的 workspace
  FP32 中转路径（避免「先舍入再累加」的双舍入偏差，DESIGN §5.7）。

三方标杆（third_party：PyTorch 竞品直调，**不升精度**）
------------------------------------------------------
- ``ThirdPartyImpl``（Kernel/GEIR 通路）/ ``AclnnThirdPartyImpl``（ACLNN 通路）：
  直调竞品 ``torch.ops.aten._thnn_fused_lstm_cell_backward_impl``（CUDA kernel，
  3 输出 grad_gates/grad_cx/grad_bias 与本算子逐一对应；composite 版
  ``_thnn_fused_lstm_cell_backward`` 是 5 输出复制展开，不对齐，勿用）；
- `__call__` 内**零 dtype 转换、零 .to()**（竞品性能统计即 `__call__` 耗时，
  无多余数据转换操作）；CUDA-only——由远程 torch(GPU) 端点在 cross_check
  三方比对中执行，端点不可达时 fail-closed 报 third_party_unavailable。

精度标准（tolerance，按通路 × dtype）
-------------------------------------
- 双通路统一 ``cross_check``（TTK 三方交叉校验标准）——NPU 输出、golden、
  third_party（远程 GPU torch 竞品直调）三方互比：
  - Path A 特殊值（NaN/Inf 位）：NPU 与 third_party **或** golden 一致即通过
    （竞品单方面的 NaN/Inf 属竞品缺陷，不归因 NPU）；
  - Path B-1 大值域（|golden| ≥ small_value）：mare/mere/rmse 三比值
    （NPU 对 golden 误差 ÷ 竞品对 golden 误差，分母夹 small_value 防噪声地板
    放大）≤ level 限值；
  - Path B-2 小值域（|golden| < small_value）：ErrorCount 比值 ≤ 2.0
    （small_value_atol 阈值）；
- level 取 ``L0``（mare_ratio 10 / mere_ratio 2 / rmse_ratio 2，DESIGN §4.3）：
  NPU（硬件 tanh/sigmoid 指令）与竞品 aten CUDA kernel（libm 超越函数）跨实现
  ULP 差在 cy 饱和带（fp32 |cy|≤2.5 病态带，(1-tanh²(cy)) 放大）内方向各异，
  L0 为该形态的最高比值容忍档；
- small_value / small_value_atol 均用 TTK 官方 dtype 默认（fp16: 2^-11 / 2^-16；
  fp32: 2^-14 / 2^-30），不另行收严放宽；
- 比 ``mix_tolerance``（|a-g| ≤ atol+rtol·|g|）更强：mix 只看 NPU-golden 双边
  绝对/相对误差，cross_check 以竞品误差为动态标尺——竞品能对上 golden 而 NPU
  对不上时必 FAIL，是可用的最强第三方校验口径。

特殊值传播（IEEE 754，无兜底，对齐 PyTorch / spec §1.4）
--------------------------------------------------------
- NaN：逐元素传播——`dhy[n,j]=NaN` → `dc_prev[n,j]`、`dgates[n,{j,h,2h,3h}]` NaN；
  has_bias=true 时对应 4 列 `db` NaN（batch 求和命中 NaN 行）；
- ±Inf：门导数非零位置 → ±Inf（同号）；门饱和位置 → Inf·0=NaN；
- 全零上游梯度（dhy=0 且 dc=0）/ storage 全零（每个输出均含门因子）→ 三输出全 0。

hasBias=false：`db` 输出位返回 ``None``（TTK 比对器 SUPPRESSED），对齐算子
「has_bias=false 时 db 不写有效数据」语义。
输入约束防御：rank≠2、storage 末维≠4*hidden、输入间 shape 不一致、batch/hidden
=0 等负向场景，golden 返回 ``[None, None, None]``——这些用例属 L2 负向套件，
由算子侧拒绝（NO_OUTPUT/FAIL）作反向门禁，golden 不做数值比对。
"""

from __future__ import annotations

import torch

__spec__ = {
    # Kernel/GEIR 通路（ttk kernel；numpy 入参，def.cpp 参数序）
    "thnn_fused_lstm_cell_grad": "ThnnFusedLstmCellGradTestSpec",
    # ACLNN 通路（ttk aclnn；torch.Tensor 入参，aclnn*.h 参数序）
    "aclnnThnnFusedLstmCellBackward": "AclnnThnnFusedLstmCellBackwardTestSpec",
    # torch/E2E 通路（ttk e2e；torch.Tensor 入参，aten schema 参数序）
    "torch.ops.aten._thnn_fused_lstm_cell_backward_impl": "TorchOpsThnnFusedLstmCellBackwardImplTestSpec",
}

# 精度标准：按通路 × dtype 统一 cross_check（TTK 三方交叉校验标准），level 取 L0
# （mare_ratio 10 / mere_ratio 2 / rmse_ratio 2，DESIGN §4.3）：NPU 对 golden 误差
# 与竞品 aten 对 golden 误差的三比值（mare/mere/rmse）≤ L0 限值，小值域 ErrorCount
# 比值 ≤ 2.0，特殊值位 NPU 与 third_party 或 golden 一致即通过。third_party 由
# 远程 GPU torch 端点执行（ttk.conf.yaml），端点不可达时 fail-closed（GOLDEN_FAILURE）。
# small_value / small_value_atol 均用官方 dtype 默认（fp16: 2^-11/2^-16；
# fp32: 2^-14/2^-30），不另行收严放宽。
_CROSS_CHECK = {
    # L0 依据：NPU 硬件 tanh/sigmoid 指令与竞品 libm 超越函数的跨实现 ULP 差在
    # cy 饱和带（fp32 |cy|≤2.5、fp16 ≤3.8）内被 (1-tanh²(cy)) 放大且方向各异，
    # 三比值容忍取最高档；垃圾输出仍由 mare/rmse 比值拦截（竞品误差远小于 NPU
    # 垃圾误差时比值≈∞）。
    "float16": {"standard": "cross_check", "level": "L0"},
    "float32": {"standard": "cross_check", "level": "L0"},
    "bfloat16": {"standard": "cross_check", "level": "L0"},
}
_KERNEL_TOL = _CROSS_CHECK
_ACLNN_TOL = _CROSS_CHECK
_TORCH_TOL = _CROSS_CHECK


def _to_torch(x):
    """边界归一：numpy → torch（共享内存，零拷贝）；torch 原样返回；None 透传。"""
    if x is None:
        return None
    return x if torch.is_tensor(x) else torch.as_tensor(x)


def _fill_optional_grads(dhy, dc, cx):
    """可选梯度缺省按零梯度参与计算（对齐 op_api MakeZeroGradTensor）。

    基准张量顺序 gradHy -> gradC -> cx；三者在算子约束下 shape/dtype 一致。
    """
    ref = dhy if dhy is not None else (dc if dc is not None else cx)
    if dhy is None:
        dhy = torch.zeros_like(ref)
    if dc is None:
        dc = torch.zeros_like(ref)
    return dhy, dc


def _zero_outputs(cx, storage, has_bias):
    """两个可选梯度均缺省时输出恒为零（对齐算子出参置零快速路径）。"""
    dtype = cx.dtype
    device = cx.device
    dgates = torch.zeros(storage.shape, dtype=dtype, device=device)
    dc_prev = torch.zeros(cx.shape, dtype=dtype, device=device)
    db = torch.zeros(storage.shape[1], dtype=dtype, device=device) if has_bias else None
    return [dgates, dc_prev, db]


def _invalid(dhy, dc, cx, cy, storage):
    """负向 shape 防御：rank≠2 / 输入间 shape 不一致 / storage 末维≠4H / batch、hidden≤0。"""
    ts = (dhy, dc, cx, cy, storage)
    if any(t.dim() != 2 for t in ts):
        return True
    n, h = dhy.shape
    if n <= 0 or h <= 0:
        return True
    return not (
        dc.shape == cx.shape == cy.shape == dhy.shape
        and storage.shape[0] == n
        and storage.shape[1] == 4 * h
    )


def _compute(dhy, dc, cx, cy, storage, has_bias):
    """torch 小算子拼接核心（FP32 计算域，升精度在计算之前全部完成）。

    入参 torch.Tensor（任意浮点 dtype），返回 ``[dgates, dc_prev, db|None]``
    （torch.Tensor，输出 dtype = 输入 dtype；has_bias=false 时 db=None）。
    """
    out_dtype = dhy.dtype
    calc_dtype = (
        torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype
    )

    # —— 升精度：计算之前全部完成（不在计算过程中升精度）——
    dhy_c = dhy.to(calc_dtype)
    dc_c = dc.to(calc_dtype)
    cx_c = cx.to(calc_dtype)
    cy_c = cy.to(calc_dtype)
    st_c = storage.to(calc_dtype)

    # —— 计算域：单一 calc_dtype，纯 torch 小算子（门布局 [i, f, g, o]）——
    i_g, f_g, g_g, o_g = st_c.chunk(4, dim=1)

    tanh_cy = torch.tanh(cy_c)
    grad_c = dhy_c.mul(o_g).mul(torch.sub(1.0, tanh_cy.mul(tanh_cy))).add(dc_c)
    dc_prev_f = grad_c.mul(f_g)
    dgi = grad_c.mul(g_g).mul(i_g).mul(torch.sub(1.0, i_g))
    dgf = grad_c.mul(cx_c).mul(f_g).mul(torch.sub(1.0, f_g))
    dgg = grad_c.mul(i_g).mul(torch.sub(1.0, g_g.mul(g_g)))
    dgo = dhy_c.mul(tanh_cy).mul(o_g).mul(torch.sub(1.0, o_g))
    dgates_f = torch.cat((dgi, dgf, dgg, dgo), dim=1)

    # db 取舍入前 FP32 值归约（对齐 kernel workspace FP32 中转，DESIGN §5.7）
    db_f = torch.sum(dgates_f, dim=0) if has_bias else None

    # —— 末次单回合回输出 dtype ——
    dgates = dgates_f.to(out_dtype)
    dc_prev = dc_prev_f.to(out_dtype)
    db = db_f.to(out_dtype) if has_bias else None
    return [dgates, dc_prev, db]


def thnn_fused_lstm_cell_grad_golden(
    dhy, dc, cx, cy, storage, has_bias=False, **kwargs
):
    """Kernel/GEIR 通路 golden：numpy 入参（def.cpp 输入序，不含输出）。

    ``has_bias`` 由框架按关键字传入；``**kwargs`` 吸收元信息
    （input/output dtypes、soc_version 等）。
    返回 numpy list（每输出一个元素）。
    """
    del kwargs
    ts = [_to_torch(x) for x in (dhy, dc, cx, cy, storage)]
    if ts[2] is None or ts[3] is None or ts[4] is None:
        return [None, None, None]
    both_none = ts[0] is None and ts[1] is None
    ts[0], ts[1] = _fill_optional_grads(ts[0], ts[1], ts[2])
    if _invalid(*ts):
        return [None, None, None]
    outs = (
        _zero_outputs(ts[2], ts[4], has_bias) if both_none else _compute(*ts, has_bias)
    )
    return [o.numpy() if torch.is_tensor(o) else o for o in outs]


def aclnn_thnn_fused_lstm_cell_backward_golden(
    gradHyOptional,
    gradCOptional,
    cx,
    cy,
    storage,
    hasBias=False,
    gradGatesOut=None,
    gradCxOut=None,
    gradBiasOut=None,
    **kwargs,
):
    """ACLNN 通路 golden：torch.Tensor 入参（aclnn*.h 头文件参数序，不含 workspaceSize/executor）。

    ``gradGatesOut/gradCxOut/gradBiasOut`` 为框架传入的输出占位张量（只读）。
    返回 torch.Tensor list（每输出一个元素）。
    """
    del kwargs
    ts = [_to_torch(x) for x in (gradHyOptional, gradCOptional, cx, cy, storage)]
    if ts[2] is None or ts[3] is None or ts[4] is None:
        return [None, None, None]
    both_none = ts[0] is None and ts[1] is None
    ts[0], ts[1] = _fill_optional_grads(ts[0], ts[1], ts[2])
    if _invalid(*ts):
        return [None, None, None]
    if both_none:
        return _zero_outputs(ts[2], ts[4], hasBias)
    return _compute(*ts, hasBias)


def e2e_thnn_fused_lstm_cell_backward_golden(
    grad_hy,
    grad_cy,
    cx,
    cy,
    workspace,
    has_bias=False,
    **kwargs,
):
    """torch/E2E 通路 golden：torch.Tensor 入参（aten schema 参数序）。

    ``torch.ops.aten._thnn_fused_lstm_cell_backward_impl`` 为 CUDA-only，E2E 框架
    默认 CPU 同 API golden 不可用，故显式提供；复用 ``_compute`` 单一计算核心，
    第 5 输入 aten 命名 ``workspace``（语义即本算子 ``storage``）。
    返回 torch.Tensor list（每输出一个元素）。
    """
    del kwargs
    ts = [_to_torch(x) for x in (grad_hy, grad_cy, cx, cy, workspace)]
    if ts[2] is None or ts[3] is None or ts[4] is None:
        return [None, None, None]
    both_none = ts[0] is None and ts[1] is None
    ts[0], ts[1] = _fill_optional_grads(ts[0], ts[1], ts[2])
    if _invalid(*ts):
        return [None, None, None]
    if both_none:
        return _zero_outputs(ts[2], ts[4], has_bias)
    return _compute(*ts, has_bias)


def _aten_thnn_fused_lstm_cell_backward(dhy, dc, cx, cy, storage, has_bias):
    """竞品直调核心：aten 原生实现（CUDA kernel），零 dtype 转换、零 .to()。

    返回 ``[grad_gates, grad_cx, grad_bias|None]``（has_bias=false 时 db=None，
    对齐 aten 返回 undefined Tensor 与 golden 的 SUPPRESSED 契约）。
    """
    # kernel/GEIR 通路 third_party 入参可能为 numpy，先统一为 torch
    dhy, dc, cx, cy, storage = (_to_torch(x) for x in (dhy, dc, cx, cy, storage))
    # aten CUDA 实现在两个可选梯度同时缺省时不可用；算子语义为输出全零
    if dhy is None and dc is None:
        return _zero_outputs(cx, storage, has_bias)
    grad_gates, grad_cx, grad_bias = torch.ops.aten._thnn_fused_lstm_cell_backward_impl(
        dhy, dc, cx, cy, storage, has_bias
    )
    return [
        grad_gates,
        grad_cx,
        grad_bias if has_bias and grad_bias is not None else None,
    ]


class ThirdPartyImpl:
    """Kernel/GEIR 通路三方标杆（参数名 ⊆ def.cpp inputs∪attrs：dhy/dc/cx/cy/storage/has_bias）。

    PyTorch 竞品直调，**不升精度、无任何 .to 转换**（竞品性能统计即 __call__ 耗时）。
    在远程 torch(GPU) 端点执行（cross_check 三方比对）。
    """

    def __call__(self, dhy, dc, cx, cy, storage, has_bias=False, **kwargs):
        del kwargs
        return _aten_thnn_fused_lstm_cell_backward(dhy, dc, cx, cy, storage, has_bias)


class AclnnThirdPartyImpl:
    """ACLNN 通路三方标杆（参数名 ⊆ aclnn*.h 输入∪属性：gradHyOptional/gradCOptional/cx/cy/storage/hasBias）。

    同 ``ThirdPartyImpl``：PyTorch 竞品直调，**不升精度、无任何 .to 转换**。
    """

    def __call__(
        self, gradHyOptional, gradCOptional, cx, cy, storage, hasBias=False, **kwargs
    ):
        del kwargs
        return _aten_thnn_fused_lstm_cell_backward(
            gradHyOptional, gradCOptional, cx, cy, storage, hasBias
        )


class TorchOpsThirdPartyImpl:
    """torch/E2E 通路三方标杆（参数名 ⊆ aten schema：grad_hy/grad_cy/cx/cy/workspace/has_bias）。

    同 ``ThirdPartyImpl``：PyTorch 竞品直调，**不升精度、无任何 .to 转换**。
    """

    def __call__(self, grad_hy, grad_cy, cx, cy, workspace, has_bias=False, **kwargs):
        del kwargs
        return _aten_thnn_fused_lstm_cell_backward(
            grad_hy, grad_cy, cx, cy, workspace, has_bias
        )


class ThnnFusedLstmCellGradTestSpec:
    """Kernel/GEIR 通路测试规范（ttk kernel，numpy 入参 / def.cpp 参数序）。"""

    golden = staticmethod(thnn_fused_lstm_cell_grad_golden)
    third_party = {"torch": ThirdPartyImpl}
    tolerance = _KERNEL_TOL


class AclnnThnnFusedLstmCellBackwardTestSpec:
    """ACLNN 通路测试规范（ttk aclnn，torch.Tensor 入参 / aclnn*.h 参数序）。"""

    golden = staticmethod(aclnn_thnn_fused_lstm_cell_backward_golden)
    third_party = {"torch": AclnnThirdPartyImpl}
    tolerance = _ACLNN_TOL


class TorchOpsThnnFusedLstmCellBackwardImplTestSpec:
    """torch/E2E 通路测试规范（ttk e2e，torch.Tensor 入参 / aten schema 参数序）。

    目标 API：``torch.ops.aten._thnn_fused_lstm_cell_backward_impl``（3 输出 impl 版，
    与本算子输出逐一对应）。golden 与 Kernel/ACLNN 通路共用 ``_compute`` 核心；
    third_party 直调同一 aten 实现（竞品即目标实现，cross_check 口径下作三方基准）。
    """

    golden = staticmethod(e2e_thnn_fused_lstm_cell_backward_golden)
    third_party = {"torch": TorchOpsThirdPartyImpl}
    tolerance = _TORCH_TOL


def _self_test() -> int:
    """自洽性检查（不依赖设备，纯 CPU torch）：

    1-2. Kernel 通路（numpy 边界往返）fp32 / fp16 vs torch autograd；
    3.   ACLNN 通路（torch 直入直出）fp32 / fp16 vs autograd；
    4.   hasBias=False → db=None（两通路）；
    5-6. NaN / +Inf 位置级传播；
    7.   全零上游梯度 / storage 全零 → 三输出全 0；
    8.   fp16 上溢边界（cx=60000）：与显式「FP32 域计算→单回合」参考 bitwise
          一致——若计算中途落回 FP16 域会提前溢出为 Inf，bitwise 必失配；
    9.   负向 shape 防御（两通路）；
    10.  ThirdPartyImpl / AclnnThirdPartyImpl / TorchOpsThirdPartyImpl：aten 竞品可解析
          callable、`__call__` 源码零 `.to(`/零升精度、参数名 ⊆ 对应通路 inputs∪attrs；
    11.  注册完整性：__spec__ 三 key、三 Spec 类 golden/third_party/tolerance 就位、
          三通路 tolerance 标准 cross_check + level L0；
    12.  torch/E2E 通路：golden vs autograd（fp32）、aten schema 参数名契约
          （grad_hy/grad_cy/cx/cy/workspace/has_bias）、TorchOpsThirdPartyImpl 零转换、
          hasBias=False → db=None。
    """
    import inspect

    results = []

    def _make(n, h, dtype):
        """生成预激活 z 与严格对应的 storage / cy（cy 取真实 cell 状态 f⊙cx+i⊙g）。"""
        g = torch.Generator().manual_seed(7)

        def rnd(*s):
            return torch.rand(*s, generator=g) * 4 - 2

        z = rnd(n, 4 * h)
        dhy = rnd(n, h)
        dc = rnd(n, h)
        cx = rnd(n, h)
        i_g, f_g, g_g, o_g = (
            torch.sigmoid(z[:, 0:h]),
            torch.sigmoid(z[:, h : 2 * h]),
            torch.tanh(z[:, 2 * h : 3 * h]),
            torch.sigmoid(z[:, 3 * h : 4 * h]),
        )
        storage = torch.cat((i_g, f_g, g_g, o_g), dim=1)
        cy = f_g * cx + i_g * g_g

        def cast(t):
            return t.to(dtype)

        return cast(dhy), cast(dc), cast(cx), cast(cy), cast(storage), cast(z)

    def _ref_autograd(dhy, dc, cx, cy, z):
        """参考：autograd 经预激活链路（z→激活→cell 前向）反传。"""
        tz = z.detach().clone().requires_grad_(True)
        tcx = cx.detach().clone().requires_grad_(True)
        zi, zf, zg, zo = tz.chunk(4, dim=1)
        cy_t = torch.sigmoid(zf) * tcx + torch.sigmoid(zi) * torch.tanh(zg)
        hy_t = torch.sigmoid(zo) * torch.tanh(cy_t)
        torch.autograd.backward([hy_t, cy_t], [dhy.detach(), dc.detach()])
        return tz.grad, tcx.grad

    # 1-2. Kernel 通路（numpy 边界）：fp32 逐点、fp16 容差 1e-3（spec numerical_tolerance）
    for dtype, (rtol, atol) in (
        (torch.float32, (1e-5, 1e-7)),
        (torch.float16, (1e-3, 1e-3)),
    ):
        dhy, dc, cx, cy, storage, z = _make(5, 8, dtype)
        outs = thnn_fused_lstm_cell_grad_golden(
            dhy.numpy(), dc.numpy(), cx.numpy(), cy.numpy(), storage.numpy(), True
        )
        dg_ref, dcp_ref = _ref_autograd(dhy, dc, cx, cy, z)
        db_ref = dg_ref.sum(dim=0)
        ok = (
            torch.as_tensor(outs[0]).dtype == dtype
            and torch.allclose(torch.as_tensor(outs[0]), dg_ref, rtol=rtol, atol=atol)
            and torch.allclose(torch.as_tensor(outs[1]), dcp_ref, rtol=rtol, atol=atol)
            and torch.allclose(torch.as_tensor(outs[2]), db_ref, rtol=rtol, atol=atol)
        )
        results.append((f"kernel vs autograd ({str(dtype).split('.')[-1]})", bool(ok)))

    # 3. ACLNN 通路（torch 直入直出）
    for dtype in (torch.float32, torch.float16):
        dhy, dc, cx, cy, storage, z = _make(5, 8, dtype)
        outs = aclnn_thnn_fused_lstm_cell_backward_golden(
            dhy, dc, cx, cy, storage, True
        )
        dg_ref, dcp_ref = _ref_autograd(dhy, dc, cx, cy, z)
        ok = (
            all(torch.is_tensor(o) for o in outs)
            and outs[0].dtype == dtype
            and torch.allclose(outs[0], dg_ref, rtol=1e-3, atol=1e-3)
            and torch.allclose(outs[1], dcp_ref, rtol=1e-3, atol=1e-3)
        )
        results.append((f"aclnn torch in/out ({str(dtype).split('.')[-1]})", bool(ok)))

    # 4. hasBias=False → db=None（两通路）
    dhy, dc, cx, cy, storage, _ = _make(4, 8, torch.float32)
    _, _, db_k = thnn_fused_lstm_cell_grad_golden(
        dhy.numpy(), dc.numpy(), cx.numpy(), cy.numpy(), storage.numpy(), False
    )
    _, _, db_a = aclnn_thnn_fused_lstm_cell_backward_golden(
        dhy, dc, cx, cy, storage, False
    )
    results.append(("hasBias=False -> db None (both)", db_k is None and db_a is None))

    # 5. NaN 位置传播（dhy[1,3]）
    dhy, dc, cx, cy, storage, _ = _make(4, 8, torch.float32)
    dhy = dhy.clone()
    dhy[1, 3] = float("nan")
    dg, dcp, db = aclnn_thnn_fused_lstm_cell_backward_golden(
        dhy, dc, cx, cy, storage, True
    )
    nan_cols = (3, 8 + 3, 16 + 3, 24 + 3)
    ok = (
        torch.isnan(dcp[1, 3])
        and all(torch.isnan(dg[1, c]) for c in nan_cols)
        and all(torch.isnan(db[c]) for c in nan_cols)
        and not torch.isnan(dcp[0, 3])
    )
    results.append(("NaN position propagation", bool(ok)))

    # 6. +Inf 传播（dhy[2,5]，同号 Inf）
    dhy, dc, cx, cy, storage, _ = _make(4, 8, torch.float32)
    dhy = dhy.clone()
    dhy[2, 5] = float("inf")
    dg, dcp, db = aclnn_thnn_fused_lstm_cell_backward_golden(
        dhy, dc, cx, cy, storage, True
    )
    ok = torch.isinf(dcp[2, 5]) and torch.isinf(dg[2, 5]) and torch.isinf(db[5])
    results.append(("+Inf propagation", bool(ok)))

    # 7. 全零上游梯度 / storage 全零 → 三输出全 0
    zh = torch.zeros(4, 8)
    st = torch.rand(4, 32, generator=torch.Generator().manual_seed(3)) * 2 - 1
    o1 = aclnn_thnn_fused_lstm_cell_backward_golden(
        zh, zh, torch.full((4, 8), 2.0), torch.full((4, 8), 0.5), st, True
    )
    o2 = aclnn_thnn_fused_lstm_cell_backward_golden(
        torch.ones(4, 8),
        torch.ones(4, 8),
        torch.ones(4, 8),
        torch.ones(4, 8),
        torch.zeros(4, 32),
        True,
    )
    ok = all(torch.equal(o, torch.zeros_like(o)) for o in o1) and all(
        torch.equal(o, torch.zeros_like(o)) for o in o2
    )
    results.append(("all-zero dhy+dc / storage", bool(ok)))

    # 8. fp16 上溢边界（cx=60000）：与显式 FP32 域→单回合参考 bitwise 一致。
    #    参考按 _compute 同序小算子复写（锁 op 序与 dtype 纪律）：若任何中间
    #    乘加落回 FP16（grad_c·60000 立即溢出为 Inf），bitwise 必失配。
    dhy, dc, _, cy, storage, _ = _make(4, 8, torch.float16)
    cx16 = torch.full((4, 8), 60000.0, dtype=torch.float16)
    dg, dcp, db = aclnn_thnn_fused_lstm_cell_backward_golden(
        dhy, dc, cx16, cy, storage, True
    )

    def up(t):
        return t.to(torch.float32)

    dhy_f, dc_f, cx_f, cy_f, st_f = up(dhy), up(dc), up(cx16), up(cy), up(storage)
    i_g, f_g, g_g, o_g = st_f.chunk(4, dim=1)
    tanh_cy = torch.tanh(cy_f)
    grad_c = dhy_f.mul(o_g).mul(torch.sub(1.0, tanh_cy.mul(tanh_cy))).add(dc_f)
    dgi = grad_c.mul(g_g).mul(i_g).mul(torch.sub(1.0, i_g))
    dgf = grad_c.mul(cx_f).mul(f_g).mul(torch.sub(1.0, f_g))
    dgg = grad_c.mul(i_g).mul(torch.sub(1.0, g_g.mul(g_g)))
    dgo = dhy_f.mul(tanh_cy).mul(o_g).mul(torch.sub(1.0, o_g))
    dgates_f = torch.cat((dgi, dgf, dgg, dgo), dim=1)
    dg_ref = dgates_f.to(torch.float16)
    db_ref = torch.sum(dgates_f, dim=0).to(torch.float16)
    ok = torch.equal(dg, dg_ref) and torch.equal(db, db_ref)
    results.append(("fp16 overflow single-round (fp32 domain)", bool(ok)))

    # 9. 负向防御（两通路）：rank3 / shape 不一致 / storage≠4H / batch=0
    r3 = torch.zeros(2, 2, 8)
    a = torch.zeros(2, 8)
    b_ = torch.zeros(2, 16)
    st32 = torch.zeros(2, 32)
    neg_a = aclnn_thnn_fused_lstm_cell_backward_golden(
        r3, r3, r3, r3, torch.zeros(2, 2, 32), True
    )
    neg_b = aclnn_thnn_fused_lstm_cell_backward_golden(a, b_, a, a, st32, True)
    neg_c = aclnn_thnn_fused_lstm_cell_backward_golden(
        a, a, a, a, torch.zeros(2, 30), True
    )
    neg_d = aclnn_thnn_fused_lstm_cell_backward_golden(
        torch.zeros(0, 8),
        torch.zeros(0, 8),
        torch.zeros(0, 8),
        torch.zeros(0, 8),
        torch.zeros(0, 32),
        True,
    )
    neg_k = thnn_fused_lstm_cell_grad_golden(
        r3.numpy(),
        r3.numpy(),
        r3.numpy(),
        r3.numpy(),
        torch.zeros(2, 2, 32).numpy(),
        True,
    )
    ok = all(r == [None, None, None] for r in (neg_a, neg_b, neg_c, neg_d, neg_k))
    results.append(("negative-shape guard (both pathways)", bool(ok)))

    # 10. ThirdPartyImpl / AclnnThirdPartyImpl：竞品可达 + 零转换 + 参数名契约
    aten = torch.ops.aten._thnn_fused_lstm_cell_backward_impl
    ok = callable(aten)
    for impl, allowed in (
        (ThirdPartyImpl, {"dhy", "dc", "cx", "cy", "storage", "has_bias"}),
        (
            AclnnThirdPartyImpl,
            {"gradHyOptional", "gradCOptional", "cx", "cy", "storage", "hasBias"},
        ),
    ):
        src = inspect.getsource(impl.__call__)
        sig = inspect.signature(impl.__call__)
        params = {p for p in sig.parameters if p not in ("self", "kwargs")}
        ok = ok and params <= allowed and ".to(" not in src and "float32" not in src
    results.append(("ThirdPartyImpl no-upcast + contract", bool(ok)))

    # 11. 注册完整性：__spec__ 三 key、三 Spec 类三属性就位、tolerance 分通路
    #     （cross_check 标准 + L0 level，三通路 × 双 dtype 全覆盖）
    ok = set(__spec__) == {
        "thnn_fused_lstm_cell_grad",
        "aclnnThnnFusedLstmCellBackward",
        "torch.ops.aten._thnn_fused_lstm_cell_backward_impl",
    }
    ok = (
        ok
        and ThnnFusedLstmCellGradTestSpec.tolerance == _KERNEL_TOL
        and AclnnThnnFusedLstmCellBackwardTestSpec.tolerance == _ACLNN_TOL
        and TorchOpsThnnFusedLstmCellBackwardImplTestSpec.tolerance == _TORCH_TOL
    )
    ok = (
        ok
        and ThnnFusedLstmCellGradTestSpec.third_party == {"torch": ThirdPartyImpl}
        and AclnnThnnFusedLstmCellBackwardTestSpec.third_party
        == {"torch": AclnnThirdPartyImpl}
        and TorchOpsThnnFusedLstmCellBackwardImplTestSpec.third_party
        == {"torch": TorchOpsThirdPartyImpl}
    )
    ok = (
        ok
        and all(
            _KERNEL_TOL[d]["standard"] == "cross_check"
            and _KERNEL_TOL[d]["level"] == "L0"
            for d in ("float16", "float32")
        )
        and all(
            _ACLNN_TOL[d]["standard"] == "cross_check"
            and _ACLNN_TOL[d]["level"] == "L0"
            for d in ("float16", "float32")
        )
        and all(
            _TORCH_TOL[d]["standard"] == "cross_check"
            and _TORCH_TOL[d]["level"] == "L0"
            for d in ("float16", "float32")
        )
        and all(
            "small_value_atol" not in _KERNEL_TOL[d]
            and "small_value_atol" not in _ACLNN_TOL[d]
            and "small_value_atol" not in _TORCH_TOL[d]
            for d in ("float16", "float32")
        )
    )
    results.append(("tri-pathway registration & tolerance", bool(ok)))

    # 12. torch/E2E 通路：golden vs autograd（fp32）、aten schema 参数名契约、
    #     TorchOpsThirdPartyImpl 零转换、hasBias=False → db=None
    dhy, dc, cx, cy, storage, z = _make(5, 8, torch.float32)
    outs = e2e_thnn_fused_lstm_cell_backward_golden(dhy, dc, cx, cy, storage, True)
    dg_ref, dcp_ref = _ref_autograd(dhy, dc, cx, cy, z)
    db_ref = dg_ref.sum(dim=0)
    ok = (
        all(torch.is_tensor(o) for o in outs)
        and torch.allclose(outs[0], dg_ref, rtol=1e-5, atol=1e-7)
        and torch.allclose(outs[1], dcp_ref, rtol=1e-5, atol=1e-7)
        and torch.allclose(outs[2], db_ref, rtol=1e-5, atol=1e-7)
    )
    schema_params = {
        p
        for p in inspect.signature(e2e_thnn_fused_lstm_cell_backward_golden).parameters
        if p != "kwargs"
    }
    ok = ok and schema_params == {
        "grad_hy",
        "grad_cy",
        "cx",
        "cy",
        "workspace",
        "has_bias",
    }
    tp_src = inspect.getsource(TorchOpsThirdPartyImpl.__call__)
    tp_params = {
        p
        for p in inspect.signature(TorchOpsThirdPartyImpl.__call__).parameters
        if p not in ("self", "kwargs")
    }
    ok = (
        ok
        and tp_params == schema_params
        and ".to(" not in tp_src
        and "float32" not in tp_src
    )
    _, _, db_e2e = e2e_thnn_fused_lstm_cell_backward_golden(
        dhy, dc, cx, cy, storage, False
    )
    ok = ok and db_e2e is None
    results.append(("e2e torch-path golden & contract", bool(ok)))

    ok = all(r[1] for r in results)
    for i, (name, passed) in enumerate(results, 1):
        print(f"[{i:2d}] {name:44s}: {'PASS' if passed else 'FAIL'}")
    print(f"\nAll tests passed: {ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    import sys

    sys.exit(_self_test())
