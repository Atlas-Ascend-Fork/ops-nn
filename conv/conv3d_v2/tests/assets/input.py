#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np

__input__ = {"kernel": {"conv3dv2": "conv3dv2_input"}}

NCDHW_FORMAT = "NCDHW"


def fp32_to_hf32(data):
    """
    Convert float32 to HF32 format.
    HF32: 1 sign bit, 8 exponent bits, 10 mantissa bits (vs 23 for FP32)
    """
    import torch

    is_torch = isinstance(data, torch.Tensor)
    if is_torch:
        data_np = data.cpu().numpy()
    else:
        data_np = np.asarray(data)

    data_uint32 = data_np.view(np.uint32)
    sign = (data_uint32 >> 31) & 0x1
    exponent = (data_uint32 >> 23) & 0xFF
    mantissa_fp32 = data_uint32 & 0x7FFFFF

    sign_out = sign
    exponent_out = exponent
    mantissa_hf32 = mantissa_fp32 >> 13

    result = (sign_out << 31) | (exponent_out << 23) | (mantissa_hf32 << 13)
    result_np = result.view(np.float32)

    if is_torch:
        return torch.from_numpy(result_np)
    return result_np


def numpy_to_torch_tensor(arr):
    """Convert numpy array to torch tensor"""
    import torch

    return torch.from_numpy(arr)


def torch_to_numpy_tensor(tensor):
    """Convert torch tensor to numpy array"""
    return tensor.cpu().numpy()


def conv3dv2_input(
    x,
    filter,
    bias=None,
    scale=None,
    offset=None,
    offset_w=None,
    *,
    strides,
    pads: list = [0, 0, 0, 0, 0, 0],
    dilations: list = [1, 1, 1, 1, 1, 1],
    groups: int = 1,
    data_format: str = NCDHW_FORMAT,
    offset_x: int = 0,
    pad_mod: str = "SPECIFIC",
    enable_hf32: bool = False,
    **kwargs,
):
    """
    Input function for conv3dv2.
    All the parameters (names and order) follow @conv3d_v2_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        x: Input tensor
        filter: Filter tensor
        bias: Bias tensor (optional)
        scale: Scale tensor (optional)
        offset: Offset tensor (optional)
        offset_w: Offset w tensor (optional)
        **kwargs: Extended context including:
            - input_dtypes: List of input data types
            - full_soc_version: Full SoC version (e.g., 'Ascend910B2')
            - short_soc_version: Short SoC version (e.g., 'Ascend910B')
            - enable_hf32: Boolean for HF32 precision mode

    Returns:
        List of processed inputs
    """

    x_input = x
    filter_input = filter
    bias_input = bias
    scale_input = scale
    offset_input = offset
    offset_w_input = offset_w

    # bias/scale 必须保持 CSV 声明的 dtype:
    # TTK 按 CSV 声明 dtype 生成数据并以其编译 kernel 宏(DTYPE_BIAS/DTYPE_SCALE),
    # 此处强转其他 dtype 会造成"编译宏=声明、运行时数据=强转后"的错位,
    # kernel 按声明 dtype 的元素宽度读取, 得到逐位错误数据。
    # 例外：二进制 release 模式使用包内预编译 .o，conv3dv2 量化路径的 .o 仍是
    # DTYPE_BIAS=float（宿主会把 fp16/bf16 bias cast 成 fp32 后下发）。因此二进制
    # 模式必须还原宿主行为把 bias 转 fp32；动态/静态模式仍保持 CSV 声明 dtype。
    try:
        from ttk.switches import get_global_storage as _ttk_get_switches

        _sw = _ttk_get_switches()
        _bin_release = (
            bool(getattr(_sw.bin_switches, "enabled", False))
            and _sw.bin_switches.use_release_bin()
        )
    except Exception:
        _bin_release = False

    if _bin_release and x.dtype == np.int8 and scale is not None:
        if bias_input is not None and bias_input.dtype != np.float32:
            bias_input = bias_input.astype(np.float32)

    if x.dtype == np.float32 and enable_hf32:
        x_input = torch_to_numpy_tensor(fp32_to_hf32(numpy_to_torch_tensor(x)))
        filter_input = torch_to_numpy_tensor(
            fp32_to_hf32(numpy_to_torch_tensor(filter))
        )

    return [
        x_input,
        filter_input,
        bias_input,
        scale_input,
        offset_input,
        offset_w_input,
    ]
