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
"""Golden function for conv2d_transpose.

Forward transposed 2D convolution (the gradient of a conv2d with respect to its
input, evaluated as a forward pass):

    y = conv_transpose2d(x, filter) + bias

Inputs:
    input_size  (int32, ND)                 - const tensor holding the output shape
    x           (NCHW/NHWC, fp16/fp32/bf16) - input feature map
    filter      (NCHW/HWCN, fp16/fp32/bf16) - (C_out, C_in/groups, kH, kW) in CANN,
                                              which already matches PyTorch's
                                              conv_transpose (in, out/g, kH, kW)
    bias        (ND, optional)              - per-channel bias
Output:
    y                                       - transposed convolution result

Attributes: strides, pads (required), dilations, groups, data_format,
output_padding, offset_x, enable_hf32.

PyTorch only accepts symmetric padding, so the symmetric part goes into the
conv_transpose call while any asymmetry is trimmed from the output afterwards.
"""

import numpy as np
import torch

__golden__ = {
    "kernel": {
        "conv2d_transpose": "conv2d_transpose_golden",
    },
    "geir": {
        "Conv2DTranspose": "conv2d_transpose_golden",
        "conv2d_transpose": "conv2d_transpose_golden",
    },
}

NCHW_FORMAT = "NCHW"
NHWC_FORMAT = "NHWC"
HWCN_FORMAT = "HWCN"
NC1HWC0_FORMAT = "NC1HWC0"
FP32_STR = "float32"
C0_SIZE = 16


def _split_hwc(shape, layout):
    """Return (c_out, c_in_per_group, kh, kw) for a 4-element filter shape.

    Layout semantics:
        NCHW: (C_out, C_in/groups, kH, kW)
        NHWC: (C_out, kH, kW, C_in/groups)
        HWCN: (kH, kW, C_in/groups, C_out)
    """
    lay = str(layout).upper()
    if len(shape) != 4:
        raise ValueError(f"filter shape must have 4 elements, got {shape}")
    if lay in ("NHWC", "NDHWC"):
        return shape[0], shape[3], shape[1], shape[2]
    if lay in ("HWCN", "DHWCN"):
        return shape[3], shape[2], shape[0], shape[1]
    return shape[0], shape[1], shape[2], shape[3]


def _split_nchw_shape(shape, layout):
    """Return a 4-D shape in NCHW order for layouts NCHW/NHWC/HWCN."""
    lay = str(layout).upper()
    if len(shape) != 4:
        return tuple(shape)
    if lay in ("NHWC", "NDHWC"):
        return (shape[0], shape[3], shape[1], shape[2])
    if lay in ("HWCN", "DHWCN"):
        return (shape[3], shape[2], shape[0], shape[1])
    return tuple(shape)


def ceil_div(a, b):
    return (a + b - 1) // b


def due_fp16_overflow(data):
    """Clamp to the finite float16 range before the narrowing cast."""
    return np.clip(data, -65504.0, 65504.0)


def simulate_hf32_precision(data):
    """Simulate HF32: round the fp32 mantissa to 10 bits with RNE."""
    bits = np.ascontiguousarray(data, dtype=np.float32).view(np.uint32)
    shift = 13
    mask = np.uint32((1 << shift) - 1)
    half = np.uint32(1 << (shift - 1))
    low = bits & mask
    base = bits & np.uint32(~mask & 0xFFFFFFFF)
    lsb = (bits >> np.uint32(shift)) & np.uint32(1)
    round_up = (low > half) | ((low == half) & (lsb == np.uint32(1)))
    rounded = base + round_up.astype(np.uint32) * np.uint32(1 << shift)
    return rounded.view(np.float32)


def convert_output_dtype(out, output_dtype, enable_hf32=False):
    """Cast the accumulation result to the declared output dtype."""
    if output_dtype == FP32_STR:
        return simulate_hf32_precision(out) if enable_hf32 else out.astype(np.float32)
    if output_dtype in ("float16", "fp16"):
        return due_fp16_overflow(out).astype(np.float16)
    if output_dtype in ("bfloat16", "bf16"):
        try:
            from ml_dtypes import bfloat16
        except ModuleNotFoundError:
            return out.astype(np.float32)
        return out.astype(bfloat16)
    return out.astype(np.float32)


def parse_pads(pads):
    """Return (pad_top, pad_bottom, pad_left, pad_right)."""
    if isinstance(pads, (list, tuple)):
        if len(pads) == 4:
            return int(pads[0]), int(pads[1]), int(pads[2]), int(pads[3])
        if len(pads) == 2:
            first, second = pads[0], pads[1]
            if isinstance(first, (list, tuple)):
                return int(first[0]), int(first[1]), int(second[0]), int(second[1])
            return int(first), int(first), int(second), int(second)
        val = int(pads[0])
        return val, val, val, val
    val = int(pads)
    return val, val, val, val


def parse_hw(param, data_format=NHWC_FORMAT):
    """Return (h, w) from a stride/dilation list whose layout depends on data_format."""
    if isinstance(param, (list, tuple)):
        if len(param) == 4:
            if data_format in (NHWC_FORMAT, "NDHWC"):
                return int(param[1]), int(param[2])
            return int(param[2]), int(param[3])
        if len(param) == 2:
            return int(param[0]), int(param[1])
        val = int(param[0])
        return val, val
    val = int(param)
    return val, val


def to_nchw(data, data_format, ori_shape=None):
    """Convert the input layout to NCHW for computation."""
    data = np.asarray(data)
    if data_format == NHWC_FORMAT:
        return data.transpose(0, 3, 1, 2)
    if data_format == NC1HWC0_FORMAT and ori_shape is not None:
        n, c, h, w = ori_shape
        c1 = ceil_div(c, C0_SIZE)
        data = data.transpose(0, 2, 4, 1, 3, 5)
        return data.reshape((n, c1 * C0_SIZE, h, w))[:, :c, :, :]
    return data


def filter_to_nchw(data, data_format):
    """Normalise the filter layout to (C_out, C_in/groups, kH, kW)."""
    data = np.asarray(data)
    if data_format == HWCN_FORMAT:
        # (kH, kW, C_in/groups, C_out) -> (C_out, C_in/groups, kH, kW)
        return data.transpose(3, 2, 0, 1)
    if data_format == NHWC_FORMAT:
        # (C_out, kH, kW, C_in/groups) -> (C_out, C_in/groups, kH, kW)
        return data.transpose(0, 3, 1, 2)
    return data


def from_nchw(data, data_format, target_shape=None):
    """Convert an NCHW-ordered result to the declared output format."""
    if data_format == NHWC_FORMAT:
        return data.transpose(0, 2, 3, 1)
    if data_format == NC1HWC0_FORMAT and target_shape is not None:
        n, c, h, w = target_shape
        c1 = ceil_div(c, C0_SIZE)
        padded = np.zeros((n, c1 * C0_SIZE, h, w), dtype=data.dtype)
        padded[:, :c, :, :] = data
        return padded.reshape((n, c1, C0_SIZE, h, w)).transpose(0, 2, 3, 4, 1)
    return data


def conv2d_transpose_golden(
    input_size,
    x,
    filter,
    bias=None,
    offset_w=None,
    *,
    strides,
    pads,
    dilations=(1, 1, 1, 1),
    groups=1,
    data_format=NHWC_FORMAT,
    output_padding=(0, 0, 0, 0),
    offset_x=0,
    enable_hf32=False,
    **kwargs,
):
    """Forward transposed 2D convolution.

    ``kwargs`` may carry: input_formats, output_formats, input_dtypes,
    output_dtypes, input_ori_shapes, output_ori_shapes.
    """
    input_formats = kwargs.get("input_formats") or [
        data_format,
        data_format,
        data_format,
    ]
    output_formats = kwargs.get("output_formats") or [data_format]
    input_dtypes = kwargs.get("input_dtypes") or [
        "int32",
        "float16",
        "float16",
        "float16",
    ]
    output_dtypes = kwargs.get("output_dtypes") or ["float16"]
    input_ori_shapes = kwargs.get("input_ori_shapes")
    output_ori_shapes = kwargs.get("output_ori_shapes")
    groups = int(groups)

    x_dtype_str = input_dtypes[1] if len(input_dtypes) > 1 else "float16"
    output_dtype_str = output_dtypes[0] if len(output_dtypes) > 0 else "float16"
    x_format = input_formats[1] if len(input_formats) > 1 else data_format
    filter_format = input_formats[2] if len(input_formats) > 2 else NCHW_FORMAT
    output_format = output_formats[0] if len(output_formats) > 0 else data_format

    x_ori_shape = (
        input_ori_shapes[1] if input_ori_shapes and len(input_ori_shapes) > 1 else None
    )
    output_ori_shape = output_ori_shapes[0] if output_ori_shapes else None

    x_nchw = to_nchw(x, x_format, x_ori_shape)
    # filter 是输入，布局随 input_formats[2]；先还原成 (C_out, C_in/g, kH, kW)。
    # PyTorch conv_transpose 需要 (in_channels, out_channels/g, kH, kW)，
    # 转置语义下 in=C_out、out=C_in，故该顺序可直接使用。
    filter_nchw = filter_to_nchw(filter, filter_format)

    stride_h, stride_w = parse_hw(strides, data_format)
    dilation_h, dilation_w = parse_hw(dilations, data_format)
    pad_top, pad_bottom, pad_left, pad_right = parse_pads(pads)
    out_pad_h, out_pad_w = parse_hw(output_padding, data_format)

    calc_dtype = np.float64 if x_dtype_str == FP32_STR else np.float32
    x_calc = x_nchw.astype(calc_dtype)
    filter_calc = filter_nchw.astype(calc_dtype)
    if enable_hf32 and x_dtype_str == FP32_STR:
        x_calc = simulate_hf32_precision(x_calc.astype(np.float32))
        filter_calc = simulate_hf32_precision(filter_calc.astype(np.float32))
        calc_dtype = np.float32

    bias_torch = None
    if bias is not None:
        bias_np = np.asarray(bias).astype(calc_dtype).flatten()
        if bias_np.size:
            bias_torch = torch.from_numpy(bias_np)

    # PyTorch only supports symmetric padding; asymmetry is trimmed afterwards.
    sym_pad_h = min(pad_top, pad_bottom)
    sym_pad_w = min(pad_left, pad_right)

    out = torch.nn.functional.conv_transpose2d(
        torch.from_numpy(np.ascontiguousarray(x_calc)).float()
        if calc_dtype == np.float32
        else torch.from_numpy(np.ascontiguousarray(x_calc)).double(),
        torch.from_numpy(np.ascontiguousarray(filter_calc)).float()
        if calc_dtype == np.float32
        else torch.from_numpy(np.ascontiguousarray(filter_calc)).double(),
        bias=bias_torch,
        stride=(stride_h, stride_w),
        padding=(sym_pad_h, sym_pad_w),
        output_padding=(out_pad_h, out_pad_w),
        dilation=(dilation_h, dilation_w),
        groups=groups,
    ).numpy()

    extra_top = max(0, pad_top - pad_bottom)
    extra_bottom = max(0, pad_bottom - pad_top)
    extra_left = max(0, pad_left - pad_right)
    extra_right = max(0, pad_right - pad_left)
    if any((extra_top, extra_bottom, extra_left, extra_right)):
        height, width = out.shape[2], out.shape[3]
        out = out[
            :,
            :,
            extra_top : height - extra_bottom if extra_bottom else height,
            extra_left : width - extra_right if extra_right else width,
        ]

    out = convert_output_dtype(out, output_dtype_str, enable_hf32)
    return from_nchw(out, output_format, output_ori_shape)
