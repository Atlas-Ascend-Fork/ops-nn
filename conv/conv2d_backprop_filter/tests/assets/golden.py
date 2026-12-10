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
"""Golden function for conv2d_backprop_filter.

Computes the gradient of a 2D convolution with respect to the filter weights:

    y = dL/dw = correlate(x, out_backprop) with the given strides/dilations/pads

Inputs (from op_graph/conv2d_backprop_filter_proto.h):
    x             (NCHW/NHWC, fp16/fp32/bf16) - forward input feature map
    filter_size   (int32, ND)                 - const tensor holding the filter shape
    out_backprop  (NCHW/NHWC, fp16/fp32/bf16) - gradient from the next layer
Output:
    y             (fp32)                      - filter gradient

Attributes: strides, pads (required), dilations, groups, data_format, output_padding.

For the depthwise case (groups == C_in, C_out is a multiple of C_in) PyTorch's
convolution_backward handles it directly, so depthwise_conv2d_backprop_filter
reuses this implementation with groups = C_in.
"""

import numpy as np
import torch

__golden__ = {
    "kernel": {
        "conv2d_backprop_filter": "conv2d_backprop_filter_golden",
    },
    "geir": {
        "Conv2DBackpropFilter": "conv2d_backprop_filter_golden",
        "conv2d_backprop_filter": "conv2d_backprop_filter_golden",
    },
}

NCHW_FORMAT = "NCHW"
NHWC_FORMAT = "NHWC"
FRACTAL_Z_FORMAT = "FRACTAL_Z"
FP32_STR = "float32"
C0_SIZE = 16


def ceil_div(a, b):
    return (a + b - 1) // b


def align(a, b):
    return ceil_div(a, b) * b


def _lcm(a, b):
    return a * b // np.gcd(a, b)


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
    """Cast the fp64/fp32 accumulation result to the declared output dtype."""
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
    """Return (pad_top, pad_bottom, pad_left, pad_right).

    Accepts ``[top, bottom, left, right]``, a symmetric ``[pad_h, pad_w]``,
    a scalar, or the nested ``[[top, bottom], [left, right]]`` form.
    """
    if isinstance(pads, (list, tuple)):
        if len(pads) == 4:
            return int(pads[0]), int(pads[1]), int(pads[2]), int(pads[3])
        if len(pads) == 2:
            first, second = pads[0], pads[1]
            if isinstance(first, (list, tuple)):
                # [[top, bottom], [left, right]]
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
    if data_format == "NC1HWC0" and ori_shape is not None:
        n, c, h, w = ori_shape
        c1 = ceil_div(c, C0_SIZE)
        data = data.transpose(0, 2, 4, 1, 3, 5)
        data = data.reshape((n, c1 * C0_SIZE, h, w))
        return data[:, :c, :, :]
    return data


def to_fractal_z_from_nchw(data, filter_ori_shape, groups=1):
    """Convert an NCHW-ordered filter gradient to FRACTAL_Z.

    result shape: (real_g * kh * cin1_g * kw, cout1_g, C0, C0)
    """
    c_out, c_in_per_group, kh, kw = filter_ori_shape
    cin_ori = c_in_per_group
    cout_ori = c_out // groups

    mag_factor0 = _lcm(cin_ori, C0_SIZE) // cin_ori
    mag_factor1 = _lcm(cout_ori, C0_SIZE) // cout_ori
    mag_factor = min(_lcm(mag_factor0, mag_factor1), groups)

    cin_g = align(mag_factor * cin_ori, C0_SIZE)
    cout_g = align(mag_factor * cout_ori, C0_SIZE)
    real_g = ceil_div(groups, mag_factor)
    cin1_g = cin_g // C0_SIZE
    cout1_g = cout_g // C0_SIZE

    weight_group = np.zeros((real_g, kh, cin1_g, kw, cout_g, C0_SIZE), dtype=data.dtype)
    for g in range(groups):
        for ci in range(c_in_per_group):
            for co in range(c_out // groups):
                e = g % mag_factor
                dst_cin = e * cin_ori + ci
                dst_cout = e * cout_ori + co
                src_cout = g * cout_ori + co
                weight_group[
                    g // mag_factor,
                    :,
                    dst_cin // C0_SIZE,
                    :,
                    dst_cout,
                    dst_cin % C0_SIZE,
                ] = data[src_cout, ci, :, :]

    return weight_group.reshape((real_g * kh * cin1_g * kw, cout1_g, C0_SIZE, C0_SIZE))


def process_output_format(data, output_format, output_ori_shape=None, groups=1):
    """Convert the NCHW-ordered filter gradient to the declared output format.

    NCHW data is ``(C_out, C_in/groups, kH, kW)``:
    - ``NHWC`` -> ``(C_out, kH, kW, C_in/groups)``  = transpose(0, 2, 3, 1)
    - ``HWCN`` -> ``(kH, kW, C_in/groups, C_out)``  = transpose(2, 3, 1, 0)
    """
    if output_format == FRACTAL_Z_FORMAT:
        shape = output_ori_shape if output_ori_shape else data.shape
        return to_fractal_z_from_nchw(data, tuple(shape), groups)
    if output_format == NHWC_FORMAT:
        return data.transpose(0, 2, 3, 1)
    if output_format == "HWCN":
        return data.transpose(2, 3, 1, 0)
    return data


def _resolve_filter_shape(filter_size, output_format, output_ori_shapes):
    """Return (c_out, c_in_per_group, kh, kw) from the const filter_size input.

    The const tensor carries the filter in the operator's *declared* output
    layout, which varies per case:

    - ``NCHW`` / ``FRACTAL_Z``: ``(C_out, C_in/groups, kH, kW)``
    - ``NHWC``                : ``(C_out, kH, kW, C_in/groups)``
    - ``HWCN``                : ``(kH, kW, C_in/groups, C_out)``
    """
    if isinstance(filter_size, np.ndarray):
        shape = tuple(filter_size.astype(int).flatten())
    else:
        shape = tuple(int(v) for v in filter_size)
    if any(s <= 0 for s in shape) and output_ori_shapes:
        shape = tuple(int(v) for v in output_ori_shapes[0])

    if len(shape) != 4:
        raise ValueError(f"filter_size must have 4 elements, got {shape}")
    if output_format == NHWC_FORMAT:
        return shape[0], shape[3], shape[1], shape[2]
    if output_format == "HWCN":
        return shape[3], shape[2], shape[0], shape[1]
    # NCHW / FRACTAL_Z
    return shape[0], shape[1], shape[2], shape[3]


def conv2d_backprop_filter_golden(
    x,
    filter_size,
    out_backprop,
    *,
    strides,
    pads,
    dilations=(1, 1, 1, 1),
    groups=1,
    data_format=NHWC_FORMAT,
    output_padding=(0, 0, 0, 0),
    **kwargs,
):
    """Filter gradient of a 2D convolution.

    ``kwargs`` may carry: input_formats, output_formats, input_dtypes,
    output_dtypes, input_ori_shapes, output_ori_shapes, enable_hf32.
    """
    input_formats = kwargs.get("input_formats") or [data_format, "ND", data_format]
    output_formats = kwargs.get("output_formats") or [NCHW_FORMAT]
    input_dtypes = kwargs.get("input_dtypes") or ["float16", "int32", "float16"]
    output_dtypes = kwargs.get("output_dtypes") or [FP32_STR]
    input_ori_shapes = kwargs.get("input_ori_shapes")
    output_ori_shapes = kwargs.get("output_ori_shapes")
    enable_hf32 = bool(kwargs.get("enable_hf32", False))
    groups = int(groups)

    x_dtype_str = input_dtypes[0] if len(input_dtypes) > 0 else "float16"
    output_dtype_str = output_dtypes[0] if len(output_dtypes) > 0 else FP32_STR
    x_format = input_formats[0] if len(input_formats) > 0 else data_format
    out_backprop_format = input_formats[2] if len(input_formats) > 2 else data_format
    output_ori_formats = kwargs.get("output_ori_formats") or output_formats
    output_format = output_formats[0] if len(output_formats) > 0 else NCHW_FORMAT
    output_ori_format = (
        output_ori_formats[0] if len(output_ori_formats) > 0 else output_format
    )

    x_ori_shape = input_ori_shapes[0] if input_ori_shapes else None
    out_backprop_ori_shape = (
        input_ori_shapes[2] if input_ori_shapes and len(input_ori_shapes) > 2 else None
    )

    x_nchw = to_nchw(x, x_format, x_ori_shape)
    out_backprop_nchw = to_nchw(
        out_backprop, out_backprop_format, out_backprop_ori_shape
    )

    c_out, c_in_per_group, kh, kw = _resolve_filter_shape(
        filter_size, output_ori_format, output_ori_shapes
    )

    stride_h, stride_w = parse_hw(strides, data_format)
    dilation_h, dilation_w = parse_hw(dilations, data_format)
    pad_top, pad_bottom, pad_left, pad_right = parse_pads(pads)

    calc_dtype = np.float64
    x_calc = x_nchw.astype(calc_dtype)
    grad_calc = out_backprop_nchw.astype(calc_dtype)
    if enable_hf32 and x_dtype_str == FP32_STR:
        x_calc = simulate_hf32_precision(x_calc.astype(np.float32))
        grad_calc = simulate_hf32_precision(grad_calc.astype(np.float32))

    x_torch = torch.from_numpy(np.ascontiguousarray(x_calc)).float()
    grad_output_torch = torch.from_numpy(np.ascontiguousarray(grad_calc)).float()

    # torch's conv only takes symmetric padding; fold the asymmetry into an
    # extra pad on the input so that filter gradients stay exact.
    sym_pad_h = min(pad_top, pad_bottom)
    sym_pad_w = min(pad_left, pad_right)
    extra_top = max(0, pad_top - pad_bottom)
    extra_bottom = max(0, pad_bottom - pad_top)
    extra_left = max(0, pad_left - pad_right)
    extra_right = max(0, pad_right - pad_left)
    if any((extra_top, extra_bottom, extra_left, extra_right)):
        x_padded = np.pad(
            x_torch.numpy(),
            ((0, 0), (0, 0), (extra_top, extra_bottom), (extra_left, extra_right)),
            "constant",
            constant_values=0,
        )
        x_torch = torch.from_numpy(x_padded).float()

    weight_shape = (c_out, c_in_per_group, kh, kw)
    _, grad_weight, _ = torch.ops.aten.convolution_backward(
        grad_output_torch,
        x_torch,
        torch.zeros(weight_shape, dtype=x_torch.dtype),
        None,
        [stride_h, stride_w],
        [sym_pad_h, sym_pad_w],
        [dilation_h, dilation_w],
        False,
        [int(v) for v in (list(output_padding) + [0, 0])[:2]],
        groups,
        # grad_input / grad_bias are not requested for a filter gradient.
        [False, True, False],
    )

    result = grad_weight.numpy()
    result = convert_output_dtype(result, output_dtype_str, enable_hf32)

    output_ori_shape = output_ori_shapes[0] if output_ori_shapes else None
    return process_output_format(result, output_ori_format, output_ori_shape, groups)
