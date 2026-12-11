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
"""
Golden function for quant_conv2d kernel.

Based on quant_conv2d_def.cpp:
- Inputs: x (REQUIRED), filter (REQUIRED), scale (REQUIRED), bias (OPTIONAL), offset (OPTIONAL)
- Output: y (REQUIRED)

Format and DataType support:
- x: Format=NCHW, DataType=INT8/HIFLOAT8/FLOAT8_E4M3FN
- filter: Format=NCHW, DataType=INT8/HIFLOAT8/FLOAT8_E4M3FN
- scale: Format=ND, DataType=INT64/UINT64 (stores FLOAT32 binary)
- bias: Format=ND, DataType=INT32/FLOAT
- offset: Format=NCHW, DataType=FLOAT
- y(output): Format=NCHW, DataType=FLOAT16/FLOAT/BF16/HIFLOAT8/FLOAT8_E4M3FN

Supported dtypes: float16, float32, bfloat16, hifloat8, float8_e4m3fn, int8, int32

GEIR (GE graph mode): QuantConv2D is a distinct operator
(conv/quant_conv2d/op_graph/quant_conv2d_proto.h) that shares this golden function;
it has no pad_mode attribute, adds the REQUIRED dtype attribute and defaults
round_mode to "rint".
"""

import numpy as np

__golden__ = {
    "kernel": {
        "quant_conv2d": "quant_conv2d_golden",
        "QuantConv2D": "quant_conv2d_golden",
    },
}

NCHW_FORMAT = "NCHW"
FP32_STR = "float32"


def simulate_hf32_precision(data):
    """Simulate HF32: round fp32 mantissa to 10 bits (19 bits total), RNE (round-to-nearest-even)."""
    bits = np.ascontiguousarray(data, dtype=np.float32).view(np.uint32)
    shift = 13
    mask = np.uint32((1 << shift) - 1)
    half = np.uint32(1 << (shift - 1))
    low = bits & mask
    base = bits & np.uint32(~mask & 0xFFFFFFFF)
    lsb = (bits >> np.uint32(shift)) & np.uint32(1)
    round_up = (low > half) | ((low == half) & (lsb == np.uint32(1)))
    rounded = base + round_up.astype(np.uint32) * np.uint32(1 << shift)
    # NaN/Inf (exponent all ones) keep their classification: truncating a signalling
    # NaN payload would turn 0x7f800001 into +Inf (0xff800001 into -Inf), and a
    # full-payload NaN could even carry into the sign bit. Leave them bit-identical.
    non_finite = (bits & np.uint32(0x7F800000)) == np.uint32(0x7F800000)
    if non_finite.any():
        rounded = np.where(non_finite, bits, rounded)
    return rounded.view(np.float32)


def _ceil_div(a, b):
    """Ceiling division: returns ceil(a / b)."""
    return -(-a // b)


def _parse_padding(pads):
    """
    Parse padding parameter into 4-element format [pad_top, pad_bottom, pad_left, pad_right].

    Args:
        pads: padding value, can be int, or list/tuple with 1, 2, or 4 elements.

    Returns:
        tuple: (pad_top, pad_bottom, pad_left, pad_right)
    """
    if isinstance(pads, (list, tuple)):
        if len(pads) == 4:
            return pads[0], pads[1], pads[2], pads[3]
        elif len(pads) == 2:
            return pads[0], pads[0], pads[1], pads[1]
        else:
            val = pads[0]
            return val, val, val, val
    else:
        val = int(pads)
        return val, val, val, val


def _apply_pad_mode(
    pad_mode, input_shape, filter_shape, stride_h, stride_w, dilation_h, dilation_w
):
    """
    Calculate padding based on pad_mode, aligned with C++ GetOriPadFromPadMode logic.

    Supported modes:
        - VALID: no padding, all zeros
        - SAME: same output size, extra padding distributed equally
        - SAME_UPPER: extra padding goes to bottom/right
        - SAME_LOWER: extra padding goes to top/left

    Args:
        pad_mode: padding mode string
        input_shape: input tensor shape (N, C, H, W)
        filter_shape: filter tensor shape (C_out, C_in, kH, kW)
        stride_h/w: stride values for each spatial dimension
        dilation_h/w: dilation values for each spatial dimension

    Returns:
        tuple: (pad_top, pad_bottom, pad_left, pad_right)
    """
    mode = pad_mode.upper()

    if mode == "VALID":
        return 0, 0, 0, 0

    if mode == "SPECIFIC":
        return 0, 0, 0, 0

    hi, wi = input_shape[2], input_shape[3]
    kh, kw = filter_shape[2], filter_shape[3]

    pad_h = (_ceil_div(hi, stride_h) - 1) * stride_h + dilation_h * (kh - 1) - hi + 1
    pad_w = (_ceil_div(wi, stride_w) - 1) * stride_w + dilation_w * (kw - 1) - wi + 1

    if mode == "SAME":
        pad_h = max(0, pad_h)
        pad_w = max(0, pad_w)
        pad_bottom = _ceil_div(pad_h, 2)
        pad_top = pad_h - pad_bottom
        pad_right = _ceil_div(pad_w, 2)
        pad_left = pad_w - pad_right
    elif mode == "SAME_UPPER":
        pad_bottom = _ceil_div(pad_h, 2)
        pad_top = pad_h - pad_bottom
        pad_right = _ceil_div(pad_w, 2)
        pad_left = pad_w - pad_right
    elif mode == "SAME_LOWER":
        pad_top = _ceil_div(pad_h, 2)
        pad_bottom = pad_h - pad_top
        pad_left = _ceil_div(pad_w, 2)
        pad_right = pad_w - pad_left
    else:
        raise ValueError(f"Unsupported pad_mode: {pad_mode}")

    return pad_top, pad_bottom, pad_left, pad_right


def _process_conv2d_padding(
    x_np, pads, pad_mode, filter_shape, stride_h, stride_w, dilation_h, dilation_w
):
    """
    Process padding for conv2d operation.

    Handles both explicit padding (SPECIFIC mode) and automatic padding
    modes (VALID, SAME, SAME_UPPER, SAME_LOWER). It applies asymmetric padding by
    splitting it into symmetric padding (for torch.conv2d) and extra padding (applied to input).

    Args:
        x_np: input numpy array (N, C, H, W)
        pads: explicit padding values
        pad_mode: padding mode string
        filter_shape: filter tensor shape
        stride_h/w: stride values
        dilation_h/w: dilation values

    Returns:
        tuple: (padded_input_np, torch_pad_list)
    """
    pad_top, pad_bottom, pad_left, pad_right = _parse_padding(pads)

    if pad_mode is not None and pad_mode.upper() not in (
        "SPECIFIC",
        "VALID",
        "SAME",
        "SAME_UPPER",
        "SAME_LOWER",
    ):
        pad_mode = "SPECIFIC"

    if pad_mode is not None and pad_mode.upper() != "SPECIFIC":
        pad_top, pad_bottom, pad_left, pad_right = _apply_pad_mode(
            pad_mode,
            x_np.shape,
            filter_shape,
            stride_h,
            stride_w,
            dilation_h,
            dilation_w,
        )

    sym_pad_h = min(pad_top, pad_bottom)
    sym_pad_w = min(pad_left, pad_right)

    extra_pad_top = max(0, pad_top - pad_bottom)
    extra_pad_bottom = max(0, pad_bottom - pad_top)
    extra_pad_left = max(0, pad_left - pad_right)
    extra_pad_right = max(0, pad_right - pad_left)

    input_pad = np.pad(
        x_np,
        (
            (0, 0),
            (0, 0),
            (extra_pad_top, extra_pad_bottom),
            (extra_pad_left, extra_pad_right),
        ),
        "constant",
        constant_values=(0, 0),
    )

    torch_pad = [sym_pad_h, sym_pad_w]

    return input_pad, torch_pad


def _dtype_name_of(dtype_like):
    """Normalize the output_dtypes value received by the golden into a dtype name string.

    TTK may pass either the CSV string ("float16") or a numpy/ml_dtypes/en_dtypes
    dtype object (an np.dtype instance carrying .name, or the module-level dtype
    class itself, e.g. ml_dtypes.float8_e4m3fn / en_dtypes.hifloat8), or even a
    torch.dtype / torch_npu int code / ge::DataType enum code. The original
    implementation only looked up strings and silently fell back to float32,
    leaving the output unrounded for the target dtype (1 ulp on fp8), so every
    documented form must resolve to a real dtype name instead of degrading the
    cast to fp32.
    """
    if isinstance(dtype_like, str):
        return dtype_like
    if isinstance(dtype_like, int):
        # torch_npu dtype codes and ge::DataType enum codes (graph/c_types.h)
        return {
            # torch_npu
            256: "float32",
            257: "float16",
            258: "int8",
            283: "bfloat16",
            290: "hifloat8",
            292: "float8_e4m3fn",
            # ge::DataType
            0: "float32",
            1: "float16",
            2: "int8",
            3: "int32",
            27: "bfloat16",
            34: "hifloat8",
            36: "float8_e4m3fn",
        }.get(dtype_like, "float32")
    name = getattr(dtype_like, "name", None)
    if isinstance(name, str) and name:
        return name
    if isinstance(dtype_like, type):
        # module-level dtype classes (ml_dtypes.float8_e4m3fn, en_dtypes.hifloat8,
        # np.float16) carry no .name; str() would yield "<class '...'>" fragments
        # such as "float8_e4m3fn'>" which never match the dtype map
        return dtype_like.__name__
    return str(dtype_like).split(".")[-1]


def convert_output_dtype(out, output_dtype, enable_hf32=False):
    output_dtype = _dtype_name_of(output_dtype)
    dtype_map = {
        "float16": np.float16,
        "float32": np.float32,
        "bfloat16": "ml_dtypes.bfloat16",
        "hifloat8": "en_dtypes.hifloat8",
        "float8_e4m3fn": "ml_dtypes.float8_e4m3fn",
        "int8": np.int8,
        "int32": np.int32,
    }

    dtype_ref = dtype_map.get(output_dtype)
    if dtype_ref is None:
        return out.astype(np.float32)

    if isinstance(dtype_ref, str):
        module_name, dtype_name = dtype_ref.split(".")
        try:
            dtype_cls = getattr(
                __import__(module_name, fromlist=[dtype_name]), dtype_name
            )
        except (ImportError, AttributeError):
            raise RuntimeError(
                f"{module_name} is required for {output_dtype}. "
                f"Install: pip install {module_name}"
            )
        out = out.astype(dtype_cls)
    else:
        out = out.astype(dtype_ref)

    # Note: quant_conv2d is an int8 quantized convolution and does not involve HF32; the output is not HF32-truncated here

    return out


def quant_conv2d_golden(
    x,
    filter,
    scale,
    bias=None,
    offset=None,
    *,
    dtype: int,
    strides: list,
    pads: list = [0, 0, 0, 0],
    dilations: list = [1, 1, 1, 1],
    groups: int = 1,
    data_format: str = NCHW_FORMAT,
    offset_x: int = 0,
    round_mode: str = "rint",
    **kwargs,
):
    """
    Kernel golden for quant_conv2d.
    All parameters follow @quant_conv2d_def.cpp without outputs.
    All input Tensors are numpy.ndarray.
    kwargs may contain: input_ori_shapes, output_ori_shapes,
        input_formats, output_formats, input_ori_formats, output_ori_formats,
        output_dtypes.
    """
    import torch

    x_dtype_str = x.dtype.name

    x_np = x
    filter_np = filter

    calc_dtype = np.float64 if x_dtype_str == "float32" else np.float32
    x_np = x_np.astype(calc_dtype)
    filter_np = filter_np.astype(calc_dtype)

    if bias is not None:
        bias_np = bias.astype(calc_dtype)
    else:
        bias_np = None

    if isinstance(strides, (list, tuple)):
        if len(strides) == 4:
            stride_h, stride_w = strides[2], strides[3]
        elif len(strides) == 2:
            stride_h, stride_w = strides[0], strides[1]
        else:
            stride_h = stride_w = strides[0]
    else:
        stride_h = stride_w = int(strides)

    if isinstance(dilations, (list, tuple)):
        if len(dilations) == 4:
            dilation_h, dilation_w = dilations[2], dilations[3]
        elif len(dilations) == 2:
            dilation_h, dilation_w = dilations[0], dilations[1]
        else:
            dilation_h = dilation_w = dilations[0]
    else:
        dilation_h = dilation_w = int(dilations)

    output_dtypes = kwargs.get("output_dtypes", [FP32_STR])
    output_dtype = output_dtypes[0]

    pad_mode = kwargs.get("pad_mode", "SPECIFIC")

    input_pad, pad_torch = _process_conv2d_padding(
        x_np,
        pads,
        pad_mode,
        filter_np.shape,
        stride_h,
        stride_w,
        dilation_h,
        dilation_w,
    )
    input_torch = torch.from_numpy(input_pad)
    weight_torch = torch.from_numpy(filter_np)
    bias_torch = torch.from_numpy(bias_np) if bias_np is not None else None

    stridehw = [stride_h, stride_w]
    dilationhw = [dilation_h, dilation_w]

    out = torch.nn.functional.conv2d(
        input_torch,
        weight_torch,
        bias_torch,
        stride=stridehw,
        padding=pad_torch,
        dilation=dilationhw,
        groups=groups,
    )

    scale_np = scale if isinstance(scale, np.ndarray) else np.array(scale)
    # The NPU fixpipe takes bits[31:13] (19 bits) as the fp32 dequant value
    scale_f32 = np.bitwise_and(scale_np.astype(np.uint32), np.uint32(0xFFFFE000)).view(
        np.float32
    )
    scale_tensor = torch.from_numpy(scale_f32.reshape(1, scale_f32.shape[0], 1, 1))
    out = torch.multiply(out, scale_tensor)
    out = out.numpy()

    out = convert_output_dtype(out, output_dtype)

    return out


_FP8_COMPARE_DTYPES = ("float8_e5m2", "float8_e4m3fn", "float8_e8m0", "hifloat8")


def _is_fp8_dtype(dtype):
    """Whether this is an fp8/hifloat8 dtype family (must be aligned to the target dtype when comparing)."""
    name = getattr(dtype, "name", None)
    if isinstance(name, str):
        return name in _FP8_COMPARE_DTYPES
    return any(token in str(dtype) for token in _FP8_COMPARE_DTYPES)


def _align_fp8_golden_for_compare(arrays):
    """fp8/hif8 outputs: quantize the golden side to the real dtype of the NPU output
    first, then upcast both sides to fp32 for the comparison.

    Background: under Promote mode the golden inputs and output_dtypes are upcast to
    fp32, so the golden returns unquantized exact values while the NPU output is already
    quantized to fp8/hifloat8; one minimum-precision ulp can be 6.25%~12.5%, which sits
    right on the rtol / max-abs-error limits of mix_tolerance and produces false
    failures. The aclnn pathway golden casts by the real output dtype from
    tensor_dtypes; the kernel/GEIR pathway does not receive an un-promoted dtype, so it
    derives it from the device output tensor dtype (hook arguments are the NPU outputs
    first and the goldens second, split in half) and aligns the golden before the
    numeric comparison.
    """
    arrays = list(arrays)
    half = len(arrays) // 2
    for idx in range(half):
        target = arrays[idx]
        gi = half + idx
        if target is None or gi >= len(arrays) or arrays[gi] is None:
            continue
        if not _is_fp8_dtype(target.dtype):
            continue
        golden = arrays[gi]
        if not _is_fp8_dtype(golden.dtype) and golden.dtype != target.dtype:
            arrays[gi] = np.asarray(golden).astype(target.dtype)
    return [_upcast_fp8_for_compare(arr) for arr in arrays]


def _upcast_fp8_for_compare(arr):
    dtype = getattr(arr, "dtype", None)
    if dtype is None:
        return arr
    dtype_name = getattr(dtype, "name", None)
    if dtype_name is not None:
        if dtype_name in _FP8_COMPARE_DTYPES:
            return arr.astype("float32")
        return arr
    dtype_str = str(dtype)
    if any(t in dtype_str for t in _FP8_COMPARE_DTYPES):
        return arr.float()
    return arr


class QuantConv2DSpec:
    """pre_compare hook: upcast fp8/hifloat8 arrays to float32 (lossless).

    numpy raises DTypePromotionError inside np.isclose on fp8 arrays
    (fp8 has no common dtype with float16), which crashes the stock
    TTK close-compare on fp8 outputs. Upcast output and golden sides
    before the standard compare; other dtypes pass through unchanged.
    """

    @staticmethod
    def pre_compare(*arrays, **kwargs):
        return _align_fp8_golden_for_compare(arrays)


__spec__ = {"quant_conv2d": "QuantConv2DSpec"}
