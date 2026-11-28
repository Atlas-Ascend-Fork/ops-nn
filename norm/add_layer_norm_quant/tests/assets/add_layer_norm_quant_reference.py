#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import torch


def _kernel_dtype(kt):
    if kt == 1:
        return torch.float16
    if kt == 2:
        return torch.bfloat16
    return torch.float32


def _round_i8(value):
    return torch.clamp(torch.round(value), -128, 127).to(torch.int8)


def _add_inputs(x1, x2, bias, kt, compute_dtype=torch.float32):
    # Kernel accumulates the sum in FP32 (arch35 regbase common); the public
    # x output is cast back to the input dtype at the return site only.
    x = x1.to(compute_dtype) + x2.to(compute_dtype)
    if bias is not None:
        x = x + bias.to(compute_dtype)
    return x


def _layernorm_y(x, gamma, beta, kt, epsilon, compute_dtype=torch.float32):
    xf = x.to(compute_dtype)
    row = gamma.numel()
    if row == 0 or xf.numel() == 0:
        # Empty reduction dim: the kernel skips statistics and fills dynamic
        # scales with -Inf; LayerNorm output is empty with x's shape.
        return torch.zeros(x.shape, dtype=compute_dtype)
    xr = xf.reshape(-1, row)
    mean = xr.mean(-1, keepdim=True)
    var = xr.var(-1, unbiased=False, keepdim=True)
    rstd = torch.rsqrt(var + epsilon)
    norm = (xr - mean) * rstd
    # Keep affine in compute dtype: the kernel applies gamma/beta on the FP32
    # normalized tensor; only the public x output is cast back per kt.
    y = norm * gamma.to(compute_dtype).reshape(-1)
    if beta is not None:
        y = y + beta.to(compute_dtype).reshape(-1)
    return y


def _quant_static(y, sv, zv, div_mode, compute_dtype=torch.float32):
    sv = sv.to(compute_dtype).reshape(-1)
    base = y / sv if div_mode else y * sv
    if zv is not None:
        base = base + zv.to(compute_dtype).reshape(-1)
    return _round_i8(base)


def _quant_dynamic(y, sv, row, os_shape, compute_dtype=torch.float32):
    if row == 0 or y.numel() == 0:
        # Empty reduction dim: the 950 kernel fills dynamic scales with -Inf
        # (NegativeInfinity) and produces empty quantized outputs.
        out_scale = torch.full(os_shape, float("-inf"), dtype=torch.float32)
        return torch.zeros(y.shape, dtype=torch.int8), out_scale
    yr = y.reshape(-1, row)
    tmp = yr if sv is None else yr * sv.to(compute_dtype)
    row_max = tmp.abs().amax(-1)
    out_scale = (row_max / 127.0).to(compute_dtype)
    denom = out_scale.unsqueeze(-1).clone()
    denom[denom == 0] = 1.0
    yq = _round_i8(tmp / denom).reshape(y.shape)
    return yq, out_scale.reshape(os_shape)


def add_layer_norm_quant_golden(
    x1,
    x2,
    gamma,
    beta,
    bias,
    scales1,
    scales2,
    zero_points1,
    zero_points2,
    quant_mode,
    epsilon,
    div_mode,
    kt,
    compute_dtype=torch.float32,
):
    """Return (y1, y2, x, out_scales1, out_scales2). Undefined outputs are
    returned as zeros and zeroed on the NPU path as well."""
    x = _add_inputs(x1, x2, bias, kt, compute_dtype)
    y = _layernorm_y(x, gamma, beta, kt, epsilon, compute_dtype)
    os_shape = tuple(x.shape[:-1]) if x.dim() > 1 else (1,)
    if quant_mode == "static":
        y1 = _quant_static(y, scales1, zero_points1, div_mode, compute_dtype)
        if scales2 is not None:
            y2 = _quant_static(y, scales2, zero_points2, div_mode, compute_dtype)
        else:
            y2 = torch.zeros(x.shape, dtype=torch.int8)
        os1 = torch.zeros(os_shape, dtype=torch.float32)
        os2 = torch.zeros(os_shape, dtype=torch.float32)
    else:
        row = gamma.numel()
        y1, os1 = _quant_dynamic(y, scales1, row, os_shape, compute_dtype)
        if scales2 is not None:
            y2, os2 = _quant_dynamic(y, scales2, row, os_shape, compute_dtype)
        else:
            y2 = torch.zeros(x.shape, dtype=torch.int8)
            os2 = torch.zeros(os_shape, dtype=torch.float32)
    # Public x output is cast back to the kernel input dtype; internal math stays FP32.
    x_out = x.to(_kernel_dtype(kt))
    # LayerNorm computes rows internally; public quantized outputs retain x shape.
    return y1.reshape(x.shape), y2.reshape(x.shape), x_out, os1, os2
