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
"""ActsULQ Golden：raw(kernel/geir)。

ActsULQ 前向（ULQ 激活线性量化，QAT fake quantization）：
    step           = 2**num_bits - 1
    eps            = 1.192092896e-07
    ori_clip_min   = fixed_min ? 0 : min(clamp_min, 0)
    ori_clip_max   = max(clamp_max, step * eps)
    scale          = (ori_clip_max - ori_clip_min) / step
    offset         = round(ori_clip_min / scale)
    clip_min       = scale * offset
    clip_max       = scale * (offset + step)
    clamped_x      = min(max(x, clip_min), clip_max)
    clamp_min_mask = (x >= clip_min)                     # 1.0 / 0.0
    clamp_max_mask = (x <= clip_max)                     # 1.0 / 0.0
    raw_x          = clamped_x / scale
    round_x        = round(raw_x)                        # half-to-even
    clamped_loss   = (round_x - raw_x) / step
    loss_m         = (offset - ori_clip_min / scale) / step
    x_clamped_loss = where(mask_min, clamped_loss, loss_m)
                     → where(mask_max, x_clamped_loss, loss_m)
    y              = round_x * scale

CANN 专有 QAT 算子，无单一 torch API 对应。golden 与 third_party 同一函数、
同一数值口径（纯计算：无中间精度注入、无内部精度策略）：

    链精度按输入 dtype 映射——fp16 输入升 fp32 计算、单次舍入（half-to-even）
    舍回 fp16（公式执行口径的一部分，对齐设备 kernel 的 fp32 计算路径）；
    fp32 输入 fp32 直算。scale 标量商链精度单步直除（IEEE 正确舍入）；
    raw_m 取等价代数序（ori_clip_min/span）×step（数学恒等 a/(b/c)=(a/b)×c，
    与 kernel 标量链同运算序——±0.5 类对称 clamp 的精确 tie 上 half-even
    取偶侧）；其余各步均按公式以 torch 原生算子直译（min/max 的 NaN
    传播与相等取左操作数语义、dtype 转换的 torch 原生舍入行为）。

clamp_min/clamp_max 是 numel==1 的标量张量（合法形态含 rank-0 ()、(1,)、
(1,1) 等），以标量值参与逐元素计算：4 个输出 shape 恒等于 x.shape
（rank-0 输入不被广播升维），y/x_clamped_loss 的 dtype 恒等于 x.dtype，
clamp_min_mask/clamp_max_mask 的 dtype 为 x.dtype 或 bool（用例声明，
bool 载体值 1/0 与 fp 1.0/0.0 逐元素语义等价），x 支持空 Tensor。

精度契约：fp16 输入升 fp32 中间计算、结果单次舍入（half-to-even）舍回
fp16；fp32/fp64 输入按收到精度直算，输出 dtype 与收到的输入 dtype 一致。
"""

import numpy as np

__spec__ = {
    "acts_ulq": "ActsULQKernelSpec",
    "ActsULQ": "ActsULQKernelSpec",
}

# 精度标准：量化计算类浮点走三方交叉比对（cross_check），比对阈值由 TTK 按
# level 预设档位执行；逐 dtype 数值容差（rtol/atol/metric）真值以 spec.yaml
# 的 numerical_tolerance 为准，不在此重复携带。
_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L0"},
    "float32": {"standard": "cross_check", "level": "L0"},
}


def _compute(x, clamp_min, clamp_max, fixed_min=False, num_bits=8):
    """torch 小算子拼接实现；入参支持 numpy.ndarray / torch.Tensor。

    numpy 入参返回 numpy list（kernel/geir golden 腿），torch 入参返回 torch
    list（third_party/aclnn/e2e 腿）。fp16 输入升 fp32 计算，输出转回原 dtype。

    单口径纯函数：链精度按输入 dtype 映射（fp16→fp32、其余直算），scale
    单步直除（IEEE 正确舍入），raw_m 等价代数序（ori_clip_min/span）×step
    （与 kernel 标量链同运算序）。
    """
    import torch

    numpy_in = not isinstance(x, torch.Tensor)
    if numpy_in:
        x_arr = np.asarray(x)
        t_x = torch.from_numpy(x_arr)
        t_min = torch.from_numpy(np.asarray(clamp_min))
        t_max = torch.from_numpy(np.asarray(clamp_max))
    else:
        t_x, t_min, t_max = x, clamp_min, clamp_max

    # clamp 是 numel==1 标量张量：取标量值参与逐元素计算，
    # rank-0 的 x 不被广播升维（输出 shape 恒等于 x.shape）
    t_min = t_min.reshape(-1)[0]
    t_max = t_max.reshape(-1)[0]

    # 链精度按输入 dtype 映射：fp16 升 fp32 计算、其余直算，输出转回原 dtype
    orig_dtype = t_x.dtype
    chain = torch.float32 if orig_dtype == torch.float16 else orig_dtype
    t_x = t_x.to(chain)
    t_min = t_min.to(chain)
    t_max = t_max.to(chain)

    step = torch.tensor(float(2 ** int(num_bits) - 1), dtype=chain, device=t_x.device)
    eps = torch.tensor(1.192092896e-07, dtype=chain, device=t_x.device)
    inv_step = torch.tensor(1.0, dtype=chain, device=t_x.device) / step
    zero = torch.tensor(0.0, dtype=chain, device=t_x.device)

    if fixed_min:
        ori_clip_min = torch.zeros_like(t_min)
    else:
        ori_clip_min = torch.minimum(t_min, zero)

    ori_clip_max = torch.maximum(t_max, step * eps)

    # scale=span/step 链精度单步直除（IEEE 正确舍入）；raw_m 取等价代数序
    # （ori_clip_min/span）×step（数学恒等 a/(b/c)=(a/b)×c）：±0.5 类对称
    # clamp 的精确 tie（−127.5）上 half-even→−128，与 kernel 标量链同运算
    # 序；span=ori_clip_max−ori_clip_min≥step×eps>0（ori_clip_max 下限保护
    # 保证 scale>0 即 span>0），除数安全
    span = ori_clip_max - ori_clip_min
    scale = span / step
    raw_m = (ori_clip_min / span) * step

    offset = torch.round(raw_m)

    clip_min = scale * offset
    clip_max = scale * (offset + step)

    clamped_x = torch.minimum(torch.maximum(t_x, clip_min), clip_max)

    clamp_min_mask = (t_x >= clip_min).to(chain)
    clamp_max_mask = (t_x <= clip_max).to(chain)

    raw_x = clamped_x / scale
    round_x = torch.round(raw_x)

    clamped_loss = (round_x - raw_x) * inv_step
    loss_m = (offset - raw_m) * inv_step

    half = torch.tensor(0.5, dtype=chain, device=t_x.device)
    x_clamped_loss = torch.where(clamp_min_mask > half, clamped_loss, loss_m)
    x_clamped_loss = torch.where(clamp_max_mask > half, x_clamped_loss, loss_m)

    y = round_x * scale

    results = [y, clamp_min_mask, clamp_max_mask, x_clamped_loss]
    if numpy_in:
        return [r.to(orig_dtype).numpy() for r in results]
    return [r.to(orig_dtype) for r in results]


def acts_ulq_golden(x, clamp_min, clamp_max, *, fixed_min=False, num_bits=8, **kwargs):
    """golden 与 third_party 共用入口（同一函数、同一口径）。

    numpy 入参返回 numpy list（kernel/geir golden 腿），torch 入参返回 torch
    list（third_party 腿）。TTK 自定义 golden 形态经 kwargs 下发用例元信息
    （output_dtypes 等）；掩码输出声明为 bool 时以 bool 载体产出，否则与
    x dtype 一致。
    """
    out = _compute(x, clamp_min, clamp_max, fixed_min, num_bits)
    out_dtypes = kwargs.get("output_dtypes")
    if out_dtypes is not None and len(out_dtypes) == len(out):
        for i in (1, 2):
            if str(out_dtypes[i]).lower() == "bool":
                out[i] = np.asarray(out[i]).astype(np.bool_)
    return out


class _TorchActsULQ:
    """third_party：torch 原生小算子拼接（与 golden 同一函数、同一口径）。"""

    def __init__(self, *, fixed_min=False, num_bits=8, **kwargs):
        del kwargs
        self.fixed_min = bool(fixed_min)
        self.num_bits = int(num_bits)

    def __call__(self, x, clamp_min, clamp_max, **kwargs):
        del kwargs
        return acts_ulq_golden(
            x, clamp_min, clamp_max, fixed_min=self.fixed_min, num_bits=self.num_bits
        )


class ActsULQKernelSpec:
    golden = staticmethod(acts_ulq_golden)
    third_party = {"torch": _TorchActsULQ}
    tolerance = _TOLERANCE
