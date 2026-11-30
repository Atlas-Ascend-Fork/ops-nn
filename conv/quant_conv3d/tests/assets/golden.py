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
Golden function for quant_conv3d kernel.

Based on quant_conv3d_def.cpp:
- Inputs: x (REQUIRED), filter (REQUIRED), scale (REQUIRED), bias (OPTIONAL), offset (OPTIONAL)
- Output: y (REQUIRED)

Format and DataType support:
- x: Format=NCDHW, DataType=INT8
- filter: Format=NCDHW, DataType=INT8
- scale: Format=ND, DataType=INT32/INT64 (stores FLOAT32 bit patterns)
- bias: Format=ND, DataType=INT32
- offset: Format=ND, DataType=INT32
- y(output): Format=NCDHW, DataType=INT8/INT32/FLOAT16/BF16/FLOAT

Supported dtypes: float16, float32, bfloat16, hifloat8, float8_e4m3fn, int8, int32

GEIR (GE graph mode): QuantConv3D is a distinct operator
(conv/quant_conv3d/op_graph/quant_conv3d_proto.h) that shares this golden function;
it adds the REQUIRED dtype attribute, defaults round_mode to "rint" and pad_mode
to "SPECIFIC".
"""

import numpy as np

__golden__ = {
    "kernel": {
        "quant_conv3d": "quant_conv3d_golden",
        "QuantConv3D": "quant_conv3d_golden",
    },
}

NCDHW_FORMAT = "NCDHW"
NDHWC_FORMAT = "NDHWC"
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


def process_formats(x, filter, input_formats):
    """
    Process format.

    Constraints:
    - x supports: NCDHW, NDHWC
    - filter supports: NCDHW, DHWCN, NDHWC
    - when x is NCDHW, filter is NCDHW
    - when x is NDHWC, filter is DHWCN or NDHWC
    """
    input_data_format, input_filter_format = input_formats[0], input_formats[1]

    if input_data_format == NDHWC_FORMAT:
        x = x.transpose(0, 4, 1, 2, 3)

    if input_filter_format == "DHWCN":
        filter = filter.transpose(4, 3, 0, 1, 2)
    elif input_filter_format == NDHWC_FORMAT:
        filter = filter.transpose(0, 4, 1, 2, 3)

    return x, filter


def process_output_format(out, output_format, input_format=None):
    """
    Process output format.

    The computation (torch conv3d) is always done in NCDHW, so the output layout depends
    **only on output_format**: an NDHWC target needs one NCDHW->NDHWC transpose, while an
    NCDHW target stays as is.
    (The original implementation also used input_format as a condition: output=NDHWC with
    input=NDHWC did not transpose, while output=NCDHW with input=NDHWC transposed twice, so
    both combinations were wrong.)

    Constraints:
    - y supports: NCDHW, NDHWC
    - when x is NCDHW, y is NCDHW
    - when x is NDHWC, y is NDHWC

    Args:
        out: output in the computation format (NCDHW)
        output_format: target layout ("NCDHW" or "NDHWC")
        input_format: kept for signature compatibility, no longer used
    """
    if output_format == NDHWC_FORMAT:
        out = out.transpose((0, 2, 3, 4, 1))

    return out


def _dtype_name_of(dtype_like):
    """Normalize the output_dtypes value received by the golden into a dtype name string.

    TTK may pass either the CSV string ("float16") or a numpy/ml_dtypes dtype object
    (e.g. float8_e4m3fn resolved to a dtype), or even a torch.dtype / torch_npu int
    code. The original implementation only looked up strings and silently fell back
    to float32, leaving the output unrounded for the target dtype (1 ulp on fp8).
    """
    if isinstance(dtype_like, str):
        return dtype_like
    name = getattr(dtype_like, "name", None)
    if isinstance(name, str) and name:
        return name
    if isinstance(dtype_like, int):
        return {
            256: "float32",
            257: "float16",
            258: "int8",
            283: "bfloat16",
            290: "hifloat8",
            292: "float8_e4m3fn",
        }.get(dtype_like, "float32")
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

    if output_dtype == FP32_STR and enable_hf32:
        out = simulate_hf32_precision(out)

    return out


def _ceil_div(a, b):
    """Ceiling division: returns ceil(a / b)."""
    return -(-a // b)


def _parse_padding(pads):
    """
    Parse padding parameter into 6-element format [pad_d_front, pad_d_back, pad_top, pad_bottom, pad_left, pad_right].

    Args:
        pads: padding value, can be int, or list/tuple with 1, 3, or 6 elements.

    Returns:
        tuple: (pad_d_front, pad_d_back, pad_top, pad_bottom, pad_left, pad_right)
    """
    if isinstance(pads, (list, tuple)):
        if len(pads) == 6:
            # Already in 6-element format: [d_front, d_back, top, bottom, left, right]
            return pads[0], pads[1], pads[2], pads[3], pads[4], pads[5]
        elif len(pads) == 3:
            # 3-element format: symmetric padding for [d, h, w]
            return pads[0], pads[0], pads[1], pads[1], pads[2], pads[2]
        else:
            # Single or other element count: use first value for all dimensions
            val = pads[0]
            return val, val, val, val, val, val
    else:
        # Scalar value: use for all dimensions
        val = int(pads)
        return val, val, val, val, val, val


def _apply_pad_mode(
    pad_mode,
    input_shape,
    filter_shape,
    stride_d,
    stride_h,
    stride_w,
    dilation_d,
    dilation_h,
    dilation_w,
):
    """
    Calculate padding based on pad_mode, aligned with C++ GetOriPadFromPadMode and ApplySamesPad logic.

    Supported modes:
        - VALID: no padding, all zeros
        - SAME: same output size, extra padding distributed equally (extra goes to tail/bottom/right)
        - SAME_UPPER: same output size, extra padding goes to tail/bottom/right
        - SAME_LOWER: same output size, extra padding goes to head/top/left

    Args:
        pad_mode: padding mode string
        input_shape: input tensor shape (N, C, D, H, W)
        filter_shape: filter tensor shape (C_out, C_in, kD, kH, kW)
        stride_d/h/w: stride values for each spatial dimension
        dilation_d/h/w: dilation values for each spatial dimension

    Returns:
        tuple: (pad_d_front, pad_d_back, pad_top, pad_bottom, pad_left, pad_right)
    """
    mode = pad_mode.upper()

    if mode == "VALID":
        # VALID mode: no padding
        return 0, 0, 0, 0, 0, 0

    if mode == "SPECIFIC":
        # SPECIFIC mode: padding provided explicitly, return zeros here
        return 0, 0, 0, 0, 0, 0

    # Get input spatial dimensions
    di, hi, wi = input_shape[2], input_shape[3], input_shape[4]
    # Get kernel spatial dimensions
    kd, kh, kw = filter_shape[2], filter_shape[3], filter_shape[4]

    # Calculate total padding needed for each dimension
    # Formula: pad = (ceil(in / stride) - 1) * stride + dilation * (kernel - 1) - in + 1
    pad_d = (_ceil_div(di, stride_d) - 1) * stride_d + dilation_d * (kd - 1) - di + 1
    pad_h = (_ceil_div(hi, stride_h) - 1) * stride_h + dilation_h * (kh - 1) - hi + 1
    pad_w = (_ceil_div(wi, stride_w) - 1) * stride_w + dilation_w * (kw - 1) - wi + 1

    if mode == "SAME":
        # SAME mode: clamp negative padding to 0, extra goes to tail/bottom/right
        pad_d = max(0, pad_d)
        pad_h = max(0, pad_h)
        pad_w = max(0, pad_w)
        pad_d_back = _ceil_div(pad_d, 2)
        pad_d_front = pad_d - pad_d_back
        pad_bottom = _ceil_div(pad_h, 2)
        pad_top = pad_h - pad_bottom
        pad_right = _ceil_div(pad_w, 2)
        pad_left = pad_w - pad_right
    elif mode == "SAME_UPPER":
        # SAME_UPPER: extra padding goes to tail/bottom/right
        pad_d_back = _ceil_div(pad_d, 2)
        pad_d_front = pad_d - pad_d_back
        pad_bottom = _ceil_div(pad_h, 2)
        pad_top = pad_h - pad_bottom
        pad_right = _ceil_div(pad_w, 2)
        pad_left = pad_w - pad_right
    elif mode == "SAME_LOWER":
        # SAME_LOWER: extra padding goes to head/top/left
        pad_d_front = _ceil_div(pad_d, 2)
        pad_d_back = pad_d - pad_d_front
        pad_top = _ceil_div(pad_h, 2)
        pad_bottom = pad_h - pad_top
        pad_left = _ceil_div(pad_w, 2)
        pad_right = pad_w - pad_left
    else:
        raise ValueError(f"Unsupported pad_mode: {pad_mode}")

    return pad_d_front, pad_d_back, pad_top, pad_bottom, pad_left, pad_right


def _process_conv3d_padding(
    x_np,
    pads,
    pad_mode,
    filter_shape,
    stride_d,
    stride_h,
    stride_w,
    dilation_d,
    dilation_h,
    dilation_w,
):
    """
    Process padding for conv3d operation.

    This function handles both explicit padding (SPECIFIC mode) and automatic padding
    modes (VALID, SAME, SAME_UPPER, SAME_LOWER). It applies asymmetric padding by
    splitting it into symmetric padding (for torch.conv3d) and extra padding (applied to input).

    Args:
        x_np: input numpy array (N, C, D, H, W)
        pads: explicit padding values
        pad_mode: padding mode string
        filter_shape: filter tensor shape
        stride_d/h/w: stride values
        dilation_d/h/w: dilation values

    Returns:
        tuple: (padded_input_np, torch_pad_list)
            - padded_input_np: input with extra asymmetric padding applied
            - torch_pad_list: symmetric padding [d, h, w] for torch.conv3d
    """
    # Parse explicit padding into 6-element format
    pad_d_front, pad_d_back, pad_top, pad_bottom, pad_left, pad_right = _parse_padding(
        pads
    )

    # Apply pad_mode if not SPECIFIC
    if pad_mode.upper() != "SPECIFIC":
        pad_d_front, pad_d_back, pad_top, pad_bottom, pad_left, pad_right = (
            _apply_pad_mode(
                pad_mode,
                x_np.shape,
                filter_shape,
                stride_d,
                stride_h,
                stride_w,
                dilation_d,
                dilation_h,
                dilation_w,
            )
        )

    # Calculate symmetric padding (minimum of front/back, top/bottom, left/right)
    sym_pad_d = min(pad_d_front, pad_d_back)
    sym_pad_h = min(pad_top, pad_bottom)
    sym_pad_w = min(pad_left, pad_right)

    # Calculate extra asymmetric padding to be applied directly to input
    extra_pad_d_front = max(0, pad_d_front - pad_d_back)
    extra_pad_d_back = max(0, pad_d_back - pad_d_front)
    extra_pad_top = max(0, pad_top - pad_bottom)
    extra_pad_bottom = max(0, pad_bottom - pad_top)
    extra_pad_left = max(0, pad_left - pad_right)
    extra_pad_right = max(0, pad_right - pad_left)

    # Apply extra padding to input (N, C, D, H, W dimensions)
    input_pad = np.pad(
        x_np,
        (
            (0, 0),  # N dimension: no padding
            (0, 0),  # C dimension: no padding
            (extra_pad_d_front, extra_pad_d_back),  # D dimension
            (extra_pad_top, extra_pad_bottom),  # H dimension
            (extra_pad_left, extra_pad_right),  # W dimension
        ),
        "constant",
        constant_values=(0, 0),
    )

    # Symmetric padding for torch.nn.functional.conv3d
    torch_pad = [sym_pad_d, sym_pad_h, sym_pad_w]

    return input_pad, torch_pad


def quant_conv3d_golden(
    x,
    filter,
    scale,
    bias=None,
    offset=None,
    *,
    dtype: int,
    strides: list,
    pads: list = [0, 0, 0, 0, 0, 0],
    dilations: list = [1, 1, 1, 1, 1],
    groups: int = 1,
    data_format: str = NCDHW_FORMAT,
    offset_x: int = 0,
    round_mode: str = "rint",
    pad_mode: str = "SPECIFIC",
    **kwargs,
):
    """
    Kernel golden for quant_conv3d.
    All parameters follow @quant_conv3d_def.cpp without outputs.
    All input Tensors are numpy.ndarray.
    kwargs may contain: input_ori_shapes, output_ori_shapes,
        input_formats, output_formats, input_ori_formats, output_ori_formats,
        output_dtypes.
    """
    import torch

    input_formats = kwargs.get("input_formats", [NCDHW_FORMAT, NCDHW_FORMAT])
    input_format = input_formats[0]
    x_dtype_str = x.dtype.name

    x_np, filter_np = process_formats(x, filter, input_formats)

    # int8 is accumulated as integers; float32 represents integers only up to 2^24 exactly, so large tap counts / bias lose low bits
    if x_dtype_str in ("float32", "int8", "uint8", "int16"):
        calc_dtype = np.float64
    else:
        calc_dtype = np.float32
    x_np = x_np.astype(calc_dtype)
    filter_np = filter_np.astype(calc_dtype)

    if bias is not None:
        bias_np = bias.astype(calc_dtype)
    else:
        bias_np = None

    if isinstance(strides, (list, tuple)):
        if len(strides) == 5:
            if input_format == NCDHW_FORMAT:
                stride_d, stride_h, stride_w = strides[2], strides[3], strides[4]
            else:
                stride_d, stride_h, stride_w = strides[1], strides[2], strides[3]
        elif len(strides) == 3:
            stride_d, stride_h, stride_w = strides[0], strides[1], strides[2]
        else:
            stride_d = stride_h = stride_w = strides[0]
    else:
        stride_d = stride_h = stride_w = int(strides)

    if isinstance(dilations, (list, tuple)):
        if len(dilations) == 5:
            dilation_d, dilation_h, dilation_w = (
                dilations[2],
                dilations[3],
                dilations[4],
            )
        elif len(dilations) == 3:
            dilation_d, dilation_h, dilation_w = (
                dilations[0],
                dilations[1],
                dilations[2],
            )
        else:
            dilation_d = dilation_h = dilation_w = dilations[0]
    else:
        dilation_d = dilation_h = dilation_w = int(dilations)

    output_dtypes = kwargs.get("output_dtypes", [FP32_STR])
    output_dtype = output_dtypes[0]
    output_formats = kwargs.get("output_formats", [NCDHW_FORMAT])
    output_format = output_formats[0]

    # Process padding and prepare tensors for conv3d
    input_pad, pad_torch = _process_conv3d_padding(
        x_np,
        pads,
        pad_mode,
        filter_np.shape,
        stride_d,
        stride_h,
        stride_w,
        dilation_d,
        dilation_h,
        dilation_w,
    )
    input_torch = torch.from_numpy(input_pad)
    weight_torch = torch.from_numpy(filter_np)
    bias_torch = torch.from_numpy(bias_np) if bias_np is not None else None

    stridedhw = [stride_d, stride_h, stride_w]
    dilationdhw = [dilation_d, dilation_h, dilation_w]

    out = torch.nn.functional.conv3d(
        input_torch,
        weight_torch,
        bias_torch,
        stride=stridedhw,
        padding=pad_torch,
        dilation=dilationdhw,
        groups=groups,
    )

    scale_np = scale if isinstance(scale, np.ndarray) else np.array(scale)
    # The NPU fixpipe takes bits[31:13] (19 bits) as the fp32 dequant value
    scale_f32 = np.bitwise_and(scale_np.astype(np.uint32), np.uint32(0xFFFFE000)).view(
        np.float32
    )
    scale_tensor = torch.from_numpy(scale_f32.reshape(1, scale_f32.shape[0], 1, 1, 1))
    out = torch.multiply(out, scale_tensor)
    out = out.numpy()

    out = convert_output_dtype(out, output_dtype)

    out = process_output_format(out, output_format, input_format)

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


class QuantConv3DSpec:
    """QuantConv3D test spec (the kernel and GEIR pathways share the same compute core).

    The input/attribute surface of the GE IR QuantConv3D matches the kernel mode item by
    item (x/filter/scale/bias/offset plus dtype/strides/pads/dilations/groups/data_format/
    offset_x/round_mode/pad_mode, with the same defaults), so the golden points directly at
    the kernel golden function itself (the same function object, not a copy); this class
    used to carry only pre_compare, and after the golden attribute was added for the GEIR
    pathway both kernel and GEIR resolve to the same implementation.

    pre_compare hook: upcast fp8/hifloat8 arrays to float32 (lossless).

    numpy raises DTypePromotionError inside np.isclose on fp8 arrays
    (fp8 has no common dtype with float16), which crashes the stock
    TTK close-compare on fp8 outputs. Upcast output and golden sides
    before the standard compare; other dtypes pass through unchanged.
    """

    @staticmethod
    def pre_compare(*arrays, **kwargs):
        return _align_fp8_golden_for_compare(arrays)


__spec__ = {"quant_conv3d": "QuantConv3DSpec"}
