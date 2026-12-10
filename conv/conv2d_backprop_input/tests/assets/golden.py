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
"""Golden function for conv2d_backprop_input.

Computes the gradient of a 2D convolution with respect to the input:

    y = dL/dx, with shape given by the ``input_size`` const input

Inputs (from op_graph/conv2d_backprop_input_proto.h):
    input_size    (int32, ND)                 - const tensor holding the input shape
    filter        (NCHW/NHWC, fp16/fp32/bf16) - convolution filter (C_out, C_in/g, kH, kW)
    out_backprop  (NCHW/NHWC, fp16/fp32/bf16) - gradient from the next layer
Output:
    y             (fp16/fp32/bf16)            - input gradient

Attributes: strides, pads (required), dilations, groups, data_format.

The gradient is exactly a transposed convolution, so it can be expressed through
``torch.ops.aten.convolution_backward`` with ``output_mask=[True, False, False]``.
"""

import numpy as np
import torch

__golden__ = {
    "kernel": {
        "conv2d_backprop_input": "conv2d_backprop_input_golden",
    },
    "geir": {
        "Conv2DBackpropInput": "conv2d_backprop_input_golden",
        "conv2d_backprop_input": "conv2d_backprop_input_golden",
    },
}

NCHW_FORMAT = "NCHW"
NHWC_FORMAT = "NHWC"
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


def from_nchw(data, data_format, target_shape=None):
    """Convert an NCHW-ordered result back to the declared output format."""
    if data_format == NHWC_FORMAT:
        return data.transpose(0, 2, 3, 1)
    if data_format == NC1HWC0_FORMAT and target_shape is not None:
        n, c, h, w = target_shape
        c1 = ceil_div(c, C0_SIZE)
        padded = np.zeros((n, c1 * C0_SIZE, h, w), dtype=data.dtype)
        padded[:, :c, :, :] = data
        # NCHW -> NC1HWC0: (n, c1, h, w, C0)
        return padded.reshape((n, c1, C0_SIZE, h, w)).transpose(0, 1, 3, 4, 2)
    return data


def _resolve_input_shape(input_size, output_ori_shapes):
    """Return (N, C, H, W) from the const input_size tensor."""
    if isinstance(input_size, np.ndarray):
        shape = tuple(input_size.astype(int).flatten())
    else:
        shape = tuple(int(v) for v in input_size)
    if any(s <= 0 for s in shape) and output_ori_shapes:
        shape = tuple(int(v) for v in output_ori_shapes[0])
    if len(shape) != 4:
        raise ValueError(f"input_size must have 4 elements, got {shape}")
    return shape


def conv2d_backprop_input_golden(
    input_size,
    filter,
    out_backprop,
    *,
    strides,
    pads,
    dilations=(1, 1, 1, 1),
    groups=1,
    data_format=NHWC_FORMAT,
    **kwargs,
):
    """Input gradient of a 2D convolution.

    ``kwargs`` may carry: input_formats, output_formats, input_dtypes,
    output_dtypes, input_ori_shapes, output_ori_shapes, enable_hf32.
    """
    input_formats = kwargs.get("input_formats") or [
        NC1HWC0_FORMAT,
        data_format,
        data_format,
    ]
    output_formats = kwargs.get("output_formats") or [data_format]
    input_dtypes = kwargs.get("input_dtypes") or ["int32", "float16", "float16"]
    output_dtypes = kwargs.get("output_dtypes") or ["float16"]
    input_ori_shapes = kwargs.get("input_ori_shapes")
    output_ori_shapes = kwargs.get("output_ori_shapes")
    enable_hf32 = bool(kwargs.get("enable_hf32", False))
    groups = int(groups)

    filter_dtype_str = input_dtypes[1] if len(input_dtypes) > 1 else "float16"
    output_dtype_str = output_dtypes[0] if len(output_dtypes) > 0 else "float16"
    filter_format = input_formats[1] if len(input_formats) > 1 else data_format
    out_backprop_format = input_formats[2] if len(input_formats) > 2 else data_format
    output_format = output_formats[0] if len(output_formats) > 0 else data_format

    filter_ori_shape = (
        input_ori_shapes[1] if input_ori_shapes and len(input_ori_shapes) > 1 else None
    )
    out_backprop_ori_shape = (
        input_ori_shapes[2] if input_ori_shapes and len(input_ori_shapes) > 2 else None
    )

    in_size_raw = _resolve_input_shape(input_size, output_ori_shapes)
    n, c, h, w = _split_nchw_shape(in_size_raw, output_format)

    # The filter arrives in its declared input layout; parse it in that layout
    # first, then reshape to NCHW order. Calling to_nchw() before parsing would
    # apply the layout twice.
    filter_raw = np.asarray(filter)
    if filter_ori_shape is not None and filter_raw.ndim != 4:
        filter_raw = filter_raw.reshape(tuple(int(v) for v in filter_ori_shape))
    _co, _cig, _kh, _kw = _split_hwc(
        tuple(int(v) for v in filter_raw.shape), filter_format
    )
    # Reorder (not reshape) into NCHW: reshape alone would keep the element
    # mapping of the source layout and silently produce wrong values.
    _lay = str(filter_format).upper()
    if _lay in ("NHWC", "NDHWC"):  # (Co, kH, kW, Ci/g) -> (Co, Ci/g, kH, kW)
        filter_nchw = filter_raw.transpose(0, 3, 1, 2)
    elif _lay in ("HWCN", "DHWCN"):  # (kH, kW, Ci/g, Co) -> (Co, Ci/g, kH, kW)
        filter_nchw = filter_raw.transpose(3, 2, 0, 1)
    else:
        filter_nchw = filter_raw
    filter_nchw = np.ascontiguousarray(filter_nchw)
    grad_nchw = to_nchw(out_backprop, out_backprop_format, out_backprop_ori_shape)

    stride_h, stride_w = parse_hw(strides, data_format)
    dilation_h, dilation_w = parse_hw(dilations, data_format)
    pad_top, pad_bottom, pad_left, pad_right = parse_pads(pads)

    calc_dtype = np.float64
    filter_calc = filter_nchw.astype(calc_dtype)
    grad_calc = grad_nchw.astype(calc_dtype)
    if enable_hf32 and filter_dtype_str == FP32_STR:
        filter_calc = simulate_hf32_precision(filter_calc.astype(np.float32))
        grad_calc = simulate_hf32_precision(grad_calc.astype(np.float32))

    grad_output_torch = torch.from_numpy(np.ascontiguousarray(grad_calc)).float()
    weight_torch = torch.from_numpy(np.ascontiguousarray(filter_calc)).float()

    # The input gradient is a transposed convolution of the output gradient.
    # ``output_padding`` is derived so that the transposed result is at least the
    # target HxW; any excess is trimmed below. This mirrors the reference
    # behaviour for asymmetric padding, where only the top/left pads enter the
    # transposed convolution.
    _, _, kh, kw = weight_torch.shape
    out_h, out_w = grad_output_torch.shape[2], grad_output_torch.shape[3]
    dil_kh = dilation_h * (kh - 1) + 1
    dil_kw = dilation_w * (kw - 1) + 1
    output_pad_h = max(0, h - (out_h - 1) * stride_h + 2 * pad_top - dil_kh)
    output_pad_w = max(0, w - (out_w - 1) * stride_w + 2 * pad_left - dil_kw)
    # torch requires output_padding < stride/dilation for each axis.
    output_pad_h = min(output_pad_h, max(stride_h, dilation_h) - 1)
    output_pad_w = min(output_pad_w, max(stride_w, dilation_w) - 1)

    result = torch.nn.functional.conv_transpose2d(
        grad_output_torch,
        weight_torch,
        groups=groups,
        stride=[stride_h, stride_w],
        padding=[pad_top, pad_left],
        output_padding=[output_pad_h, output_pad_w],
        dilation=[dilation_h, dilation_w],
    ).numpy()
    result = result[:, :, :h, :w]

    result = convert_output_dtype(result, output_dtype_str, enable_hf32)
    return from_nchw(result, output_format, (n, c, h, w))
