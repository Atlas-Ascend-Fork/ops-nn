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
Golden function for extend_conv2d kernel.

Based on extend_conv2d_def.cpp:
- Inputs: x (REQUIRED), filter (REQUIRED), bias (OPTIONAL), offset_w (OPTIONAL),
          scale0 (OPTIONAL), scale1 (OPTIONAL), relu_weight0 (OPTIONAL), relu_weight1 (OPTIONAL)
- Outputs: y0 (REQUIRED), y1 (OPTIONAL)

Format and DataType support (DAV_3510 only):
- x: Format=NCHW/NHWC, DataType=BF16/FLOAT16/FLOAT/HIFLOAT8
- filter: Format=NCHW/HWCN, DataType=BF16/FLOAT16/FLOAT/HIFLOAT8
- bias: Format=ND, DataType=BF16/FLOAT16/FLOAT
- y(output): Format=NCHW/NHWC, DataType=BF16/FLOAT16/FLOAT/HIFLOAT8

Supported dtypes: float16, float32, bfloat16, hifloat8, float8_e4m3fn, int8, int32

GEIR (GE graph mode): ExtendConv2D is a distinct operator
(conv/extend_conv2d/op_graph/extend_conv2d_proto.h) whose input/attribute surface
matches the kernel operator item by item, so both share this golden function.
"""

import numpy as np
import torch

__golden__ = {
    "kernel": {
        "extend_conv2d": "extend_conv2d_golden",
        "ExtendConv2D": "extend_conv2d_golden",
    },
}

FP32_STR = "float32"
NCHW_FORMAT = "NCHW"
NHWC_FORMAT = "NHWC"


def due_fp16_overflow(data):
    """Clip values to float16 finite range [-65504, 65504]."""
    data = np.maximum(data, -65504)
    data = np.minimum(data, 65504)
    return data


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


def _round_to_int8(out, round_mode="rint"):
    """Cast the accumulated output to int8 following the fixpipe rounding mode.

    round_mode "rint" (default, and the only legal mode for non-hifloat8 outputs)
    rounds half to even; "round" / "hybrid" round half away from zero, matching the
    hardware CAST_RINT / half-to-away behaviour. The result saturates to int8.
    """
    mode = str(round_mode or "rint").strip().lower()
    if mode in ("round", "hybrid"):
        rounded = np.floor(np.abs(out) + 0.5) * np.sign(out)
    else:
        rounded = np.rint(out)
    return np.clip(rounded, -128, 127)


def convert_output_dtype(out, output_dtype, enable_hf32=False, round_mode="rint"):
    """
    Convert output array to target dtype with overflow handling.

    Args:
        out: Output numpy array
        output_dtype: Target dtype - can be str, torch.dtype, int (torch_npu dtype code)
        enable_hf32: Apply HF32 precision simulation for float32

    Returns:
        numpy array with target dtype
    """
    output_dtype = _dtype_name_of(output_dtype)
    dtype_map = {
        "float16": (np.float16, True, False),
        "float32": (np.float32, False, False),
        # bfloat16 has the same exponent range as float32, so it must NOT be
        # clipped to the float16 finite range
        "bfloat16": ("ml_dtypes.bfloat16", False, False),
        "hifloat8": ("en_dtypes.hifloat8", False, True),
        "float8_e4m3fn": ("ml_dtypes.float8_e4m3fn", False, True),
        "int8": (np.int8, False, False),
        "int32": (np.int32, False, False),
    }

    dtype_info = dtype_map.get(output_dtype)
    if dtype_info is None:
        return out.astype(np.float32)

    dtype_ref, need_overflow, is_npu_dtype = dtype_info
    if need_overflow:
        out = due_fp16_overflow(out)

    if output_dtype == "int8":
        # the hardware rounds (CAST_RINT) and saturates; a plain astype would truncate
        # toward zero, which is inconsistent with the device
        out = _round_to_int8(out, round_mode)

    if isinstance(dtype_ref, str):
        module_name, dtype_cls_name = dtype_ref.split(".")
        try:
            dtype_cls = getattr(
                __import__(module_name, fromlist=[dtype_cls_name]), dtype_cls_name
            )
        except (ImportError, AttributeError):
            raise RuntimeError(
                f"{module_name} is required for {output_dtype}. "
                f"Install: pip install {module_name}"
            )
        out = out.astype(dtype_cls)
    else:
        out = out.astype(dtype_ref)

    # Note: HF32 truncation is already done on the inputs (see the enable_hf32 handling in
    # extend_conv2d_golden); the output is not truncated again (it is an fp32 accumulation
    # result and not on the HF32 grid).

    return out


def process_input_format(x, filter, input_formats):
    """
    Convert input tensors to NCHW format for computation.

    Args:
        x: Input tensor (N, C, H, W) or (N, H, W, C)
        filter: Weight tensor (OutC, InC, kH, kW), (kH, kW, InC, OutC) or (OutC, kH, kW, InC)
        input_formats: [data_format, filter_format] e.g. ["NCHW", "NCHW"] or ["NHWC", "HWCN"]

    Returns:
        (x_nchw, filter_nchw) tuple
    """
    input_data_format, input_filter_format = input_formats[0], input_formats[1]

    if input_data_format == NHWC_FORMAT:
        x = x.transpose(0, 3, 1, 2)

    if input_filter_format == "HWCN":
        filter = filter.transpose(3, 2, 0, 1)
    elif input_filter_format == NHWC_FORMAT:
        filter = filter.transpose(0, 3, 1, 2)

    return x, filter


def process_output_format(out, output_format, input_format=None):
    """
    Convert output tensor to target format.

    The computation (torch conv2d) is always done in NCHW, so the output layout depends
    **only on output_format**: an NHWC target needs one NCHW->NHWC transpose, while an
    NCHW target stays as is.
    (The original implementation also used input_format as a condition: output=NHWC with
    input=NHWC did not transpose, while output=NCHW with input=NHWC transposed twice, so
    both combinations were wrong.)

    Args:
        out: Output tensor in computation format (NCHW)
        output_format: Target output format ("NCHW" or "NHWC")
        input_format: kept for signature compatibility, no longer used

    Returns:
        Output tensor in target format
    """
    if output_format == NHWC_FORMAT:
        out = out.transpose((0, 2, 3, 1))

    return out


def get_ori_pad_from_pad_mode(
    x_np, filter_np, pads, pad_mode, stride_h, stride_w, dilation_h, dilation_w
):
    """
    Calculate padding values based on pad_mode.

    Args:
        x_np: Input feature map (N, C, H, W)
        filter_np: Weight tensor (OutC, InC, kH, kW)
        pads: Padding value (scalar, list of 2, or list of 4)
        pad_mode: "SPECIFIC", "VALID", "SAME", "SAME_UPPER", "SAME_LOWER"
        stride_h, stride_w: Stride values
        dilation_h, dilation_w: Dilation values

    Returns:
        (pad_top, pad_bottom, pad_left, pad_right)
    """
    _, _, in_h, in_w = x_np.shape
    _, _, k_h, k_w = filter_np.shape

    def conv_ceil_div(a, b):
        return (a + b - 1) // b if b != 0 else 0

    pad_mode_upper = pad_mode.upper()
    if pad_mode_upper == "SPECIFIC":
        if isinstance(pads, (list, tuple)):
            if len(pads) == 4:
                pad_top, pad_bottom, pad_left, pad_right = (
                    int(pads[0]),
                    int(pads[1]),
                    int(pads[2]),
                    int(pads[3]),
                )
            elif len(pads) == 2:
                pad_top, pad_bottom, pad_left, pad_right = (
                    int(pads[0]),
                    int(pads[0]),
                    int(pads[1]),
                    int(pads[1]),
                )
            else:
                pad_val = int(pads[0])
                pad_top = pad_bottom = pad_left = pad_right = pad_val
        else:
            pad_val = int(pads)
            pad_top = pad_bottom = pad_left = pad_right = pad_val
    elif pad_mode_upper == "VALID":
        pad_top = pad_bottom = pad_left = pad_right = 0
    else:
        pad_h = (
            (conv_ceil_div(in_h, stride_h) - 1) * stride_h
            + dilation_h * (k_h - 1)
            - in_h
            + 1
        )
        pad_w = (
            (conv_ceil_div(in_w, stride_w) - 1) * stride_w
            + dilation_w * (k_w - 1)
            - in_w
            + 1
        )
        if pad_mode_upper == "SAME" or pad_mode_upper == "SAME_UPPER":
            if pad_mode_upper == "SAME":
                pad_h = max(0, pad_h)
                pad_w = max(0, pad_w)
            pad_bottom = conv_ceil_div(pad_h, 2)
            pad_top = pad_h - pad_bottom
            pad_right = conv_ceil_div(pad_w, 2)
            pad_left = pad_w - pad_right
        else:
            pad_top = conv_ceil_div(pad_h, 2)
            pad_bottom = pad_h - pad_top
            pad_left = conv_ceil_div(pad_w, 2)
            pad_right = pad_w - pad_left

    return pad_top, pad_bottom, pad_left, pad_right


def extend_conv2d_golden(
    x,
    filter,
    bias=None,
    offset_w=None,
    scale0=None,
    relu_weight0=None,
    clip_value0=None,
    scale1=None,
    relu_weight1=None,
    clip_value1=None,
    *,
    strides,
    pads: list = [0, 0, 0, 0],
    dilations: list = [1, 1, 1, 1],
    groups: int = 1,
    data_format: str = "NCHW",
    offset_x: int = 0,
    round_mode: str = "rint",
    pad_mode: str = "SPECIFIC",
    enable_hf32: bool = False,
    enable_relu0: bool = False,
    enable_relu1: bool = False,
    dual_output: bool = False,
    dtype0: int = -1,
    dtype1: int = -1,
    **kwargs,
):
    """
    Kernel golden for extend_conv2d.

    Supports dual output mode with optional scale, relu, and clip operations.

    Args:
        x: Input tensor (N, C, H, W)
        filter: Weight tensor (OutC, InC/groups, kH, kW)
        bias: Bias tensor (OutC) or None
        offset_w: Offset weight (unused)
        scale0, scale1: Scale tensors for output scaling
        relu_weight0, relu_weight1: ReLU weights (unused)
        clip_value0, clip_value1: Clip values (unused)
        strides: Stride list [strideH, strideW] or [1, 1, strideH, strideW]
        pads: Padding list
        dilations: Dilation list
        groups: Number of groups
        data_format: Data format string
        offset_x: Padding offset value
        round_mode: Rounding mode
        pad_mode: Padding mode
        enable_hf32: Enable HF32 precision
        enable_relu0, enable_relu1: Enable ReLU on outputs
        dual_output: Return two outputs
        dtype0, dtype1: Output dtype codes
        **kwargs: Contains input_formats, output_formats, etc.

    Returns:
        (out0, out1) if dual_output=True, else (out, None)
    """
    import torch.nn.functional as F

    input_formats = kwargs.get("input_formats", [NCHW_FORMAT, NCHW_FORMAT])
    x_dtype_str = x.dtype.name

    x_np, filter_np = process_input_format(x, filter, input_formats)

    # int8 is accumulated as integers; float32 represents integers only up to 2^24 exactly, so large tap counts / bias lose low bits
    if x_dtype_str in ("float32", "int8", "uint8", "int16"):
        calc_dtype = np.float64
    else:
        calc_dtype = np.float32
    x_np = x_np.astype(calc_dtype)
    filter_np = filter_np.astype(calc_dtype)

    # HF32 truncation is done on the inputs (matching the NPU SetHF32Mode: the FP32 data in
    # L0A/L0B is rounded to HF32 before the matrix multiply, i.e. only the cube operands
    # (fmap/weight) are affected; bias does not go through the cube path and is accumulated
    # in FP32 on the fixpipe, so it is not truncated).
    if enable_hf32 and x_dtype_str == FP32_STR:
        x_np = simulate_hf32_precision(x_np.astype(np.float32)).astype(calc_dtype)
        filter_np = simulate_hf32_precision(filter_np.astype(np.float32)).astype(
            calc_dtype
        )

    bias_np = bias.astype(calc_dtype) if bias is not None else None

    scale0_np = None
    if scale0 is not None:
        scale0_arr = scale0 if isinstance(scale0, np.ndarray) else np.array(scale0)
        # The NPU fixpipe takes bits[31:13] (19 bits) as the fp32 dequant value
        # (set_quant_pre: "bits[31:13] is deq value of fp32")
        scale0_np = np.bitwise_and(
            scale0_arr.astype(np.uint32), np.uint32(0xFFFFE000)
        ).view(np.float32)

    scale1_np = None
    if scale1 is not None:
        scale1_arr = scale1 if isinstance(scale1, np.ndarray) else np.array(scale1)
        scale1_np = np.bitwise_and(
            scale1_arr.astype(np.uint32), np.uint32(0xFFFFE000)
        ).view(np.float32)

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

    pad_top, pad_bottom, pad_left, pad_right = get_ori_pad_from_pad_mode(
        x_np, filter_np, pads, pad_mode, stride_h, stride_w, dilation_h, dilation_w
    )

    input_torch = torch.from_numpy(x_np)
    weight_torch = torch.from_numpy(filter_np)
    bias_torch = torch.from_numpy(bias_np) if bias_np is not None else None

    if any(pad > 0 for pad in (pad_top, pad_bottom, pad_left, pad_right)):
        pad_value = float(offset_x) if offset_x != 0 else 0.0
        input_torch = F.pad(
            input_torch,
            (pad_left, pad_right, pad_top, pad_bottom),
            "constant",
            pad_value,
        )

    out = torch.nn.functional.conv2d(
        input_torch,
        weight_torch,
        bias_torch,
        stride=(stride_h, stride_w),
        padding=0,
        dilation=(dilation_h, dilation_w),
        groups=groups,
    )

    if dual_output:
        out0 = out.clone()
        out1 = out.clone()

        if scale0_np is not None:
            scale0_tensor = torch.from_numpy(
                scale0_np.reshape(1, scale0_np.shape[0], 1, 1)
            )
            out0 = torch.multiply(out, scale0_tensor).numpy()
        else:
            out0 = out0.numpy()

        if scale1_np is not None:
            scale1_tensor = torch.from_numpy(
                scale1_np.reshape(1, scale1_np.shape[0], 1, 1)
            )
            out1 = torch.multiply(out, scale1_tensor).numpy()
        else:
            out1 = out1.numpy()

        if enable_relu0:
            out0 = np.maximum(out0, 0)

        if enable_relu1:
            out1 = np.maximum(out1, 0)

        output_dtypes = kwargs.get("output_dtypes", [FP32_STR, FP32_STR])
        output_formats = kwargs.get("output_formats", [NCHW_FORMAT, NCHW_FORMAT])
        input_format = input_formats[0]

        out0 = convert_output_dtype(out0, output_dtypes[0], round_mode=round_mode)
        out1 = convert_output_dtype(out1, output_dtypes[1], round_mode=round_mode)

        out0 = process_output_format(out0, output_formats[0], input_format)
        out1 = process_output_format(out1, output_formats[1], input_format)

        return out0, out1
    else:
        if scale0_np is not None:
            scale0_tensor = torch.from_numpy(
                scale0_np.reshape(1, scale0_np.shape[0], 1, 1)
            )
            out = torch.multiply(out, scale0_tensor).numpy()
        else:
            out = out.numpy()

        if enable_relu0:
            out = np.maximum(out, 0)

        output_dtypes = kwargs.get("output_dtypes", [FP32_STR])
        output_formats = kwargs.get("output_formats", [NCHW_FORMAT])
        input_format = input_formats[0]

        out = convert_output_dtype(out, output_dtypes[0], round_mode=round_mode)
        out = process_output_format(out, output_formats[0], input_format)

        return out, None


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


class ExtendConv2DSpec:
    """ExtendConv2D test spec (the kernel and GEIR pathways share the same compute core).

    The input/attribute surface of the GE IR ExtendConv2D matches the kernel mode item by
    item (see _def.cpp and the extend_conv2d_golden signature in this file), so the golden
    points directly at the kernel golden function itself (the same function object, not a
    copy); this class used to carry only pre_compare, and after the golden attribute was
    added for the GEIR pathway both kernel and GEIR resolve to the same implementation.

    pre_compare hook: upcast fp8/hifloat8 arrays to float32 (lossless).

    numpy raises DTypePromotionError inside np.isclose on fp8 arrays
    (fp8 has no common dtype with float16), which crashes the stock
    TTK close-compare on fp8 outputs. Upcast output and golden sides
    before the standard compare; other dtypes pass through unchanged.
    """

    @staticmethod
    def pre_compare(*arrays, **kwargs):
        return _align_fp8_golden_for_compare(arrays)


# ============================================================================
# Conv2DFixPipeToExtendConv2DFusionPass（Conv2D+FixPipe→ExtendConv2D）golden。
#
# 源模式（GEIR graph_ops/graph_edges 声明）：Conv2D → {Relu/LeakyRelu/
# AscendQuant/AscendDequant/AscendRequant} 后处理链（单输出），或 conv 输出
# 分叉的双分支（双输出）。融合后 ExtendConv2D 的 fixpipe 语义：
#   acc = conv(x, w, bias)     # fp16 入: fp32 累加; int8 入: int32 精确累加
#   v   = acc * scale19(scale) # quant/dequant/requant 分支（bits[31:13]→fp32）
#   v   = leaky(v, slope)/relu(v)
#   y   = cast(v, dtype)       # fp16 RNE；int8 rint+饱和；int32 原样
# scale 来源：AscendQuant 的 scale 属性（float，按 19 位截断）；AscendDequant/
# AscendRequant 的 deq_scale/req_scale 图输入（uint64/int64，低 32 位取
# bits[31:13]）。链上节点按属性键识别：scale→AscendQuant；sqrt_mode/relu_flag
# →AscendDequant/AscendRequant；negative_slope→LeakyRelu；空→Relu。
# scale>0、offset=0 时链序（先 scale 后 act 或反之）数值等价，按声明序应用。
# ============================================================================


def _fusion_scale_f32(scale):
    """uint64/int64 fixpipe scale：低 32 位 bits[31:13] → fp32（VDEQ/M1 约定）。"""
    arr = np.asarray(scale).reshape(-1)
    low32 = (arr.astype(np.uint64) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    return (low32 & np.uint32(0xFFFFE000)).view(np.float32)


def _fusion_attr_scale_f32(value):
    """AscendQuant scale 属性（float）→ fixpipe 19 位 fp32。"""
    bits = np.array([value], dtype=np.float32).view(np.uint32) & np.uint32(0xFFFFE000)
    return bits.view(np.float32)[0]


def _fusion_bcast(scale_f32, data_format="NCHW"):
    """per-channel scale 广播到 NCHW/NHWC 数据布局。"""
    if scale_f32.size == 1:
        return scale_f32.reshape(1)
    if str(data_format).upper() == "NHWC":
        return scale_f32.reshape(1, 1, -1)
    return scale_f32.reshape(-1, 1, 1)


def _fusion_conv(x, filt, bias, attrs, filter_fmt="NCHW"):
    """源图 Conv2D：fp16 入走 fp32 累加；int8 入走 fp64 精确累加后再按硬件
    语义转 fp32（int32→fp32 与 fixpipe 读数转换一致，|acc|≤2^24 时无舍入）。"""
    attrs = attrs or {}
    fmt = str(attrs.get("data_format", "NCHW")).upper()
    strides = list(attrs.get("strides", [1, 1, 1, 1]))
    pads = list(attrs.get("pads", [0, 0, 0, 0]))
    dil = list(attrs.get("dilations", [1, 1, 1, 1]))
    groups = int(attrs.get("groups", 1))

    calc = np.float64 if np.asarray(x).dtype == np.int8 else np.float32
    xn = np.asarray(x).astype(calc)
    wn = np.asarray(filt).astype(calc)
    filter_fmt_upper = str(filter_fmt).upper()
    if filter_fmt_upper == "HWCN":  # (kh,kw,ic,oc) → torch (oc,ic,kh,kw)
        wn = wn.transpose(3, 2, 0, 1)
    elif filter_fmt_upper == "NHWC":  # (oc,kh,kw,ic) → torch (oc,ic,kh,kw)
        wn = wn.transpose(0, 3, 1, 2)
    if fmt == "NHWC":
        xn = xn.transpose(0, 3, 1, 2)
        sh, sw, dh, dw = strides[1], strides[2], dil[1], dil[2]
    else:
        sh, sw, dh, dw = strides[2], strides[3], dil[2], dil[3]

    pad_mode = attrs.get("auto_pad")
    if not isinstance(pad_mode, str) or not pad_mode:
        pad_mode = attrs.get("padding")
    if not isinstance(pad_mode, str) or not pad_mode:
        pad_mode = attrs.get("pad_mode")
    if (
        not isinstance(pad_mode, str)
        or not pad_mode
        or pad_mode.upper() in ("NOTSET", "EXPLICIT", "SPECIFIC")
    ):
        pad_mode = "SPECIFIC"
    pad_top, pad_bottom, pad_left, pad_right = get_ori_pad_from_pad_mode(
        xn, wn, pads, pad_mode, sh, sw, dh, dw
    )

    import torch.nn.functional as F

    tx = torch.from_numpy(np.ascontiguousarray(xn))
    tw = torch.from_numpy(np.ascontiguousarray(wn))
    tb = None
    if bias is not None:
        bias_np = np.asarray(bias).astype(calc).reshape(-1)
        if bias_np.size == 1:
            bias_np = np.full((wn.shape[0],), bias_np[0], dtype=calc)
        tb = torch.from_numpy(np.ascontiguousarray(bias_np))
    if any(p > 0 for p in (pad_top, pad_bottom, pad_left, pad_right)):
        offset_x = attrs.get("offset_x", 0) or 0
        tx = F.pad(
            tx,
            (pad_left, pad_right, pad_top, pad_bottom),
            "constant",
            float(offset_x),
        )
    y = F.conv2d(
        tx, tw, bias=tb, stride=(sh, sw), padding=0, dilation=(dh, dw), groups=groups
    )
    return y.numpy()


def _fusion_scale_input_node(na):
    return "scale" not in na and ("sqrt_mode" in na or "relu_flag" in na)


def _fusion_apply_nodes(v, node_idxs, kwargs, scale_iter):
    """按声明序应用后处理链节点（scale 乘法 / leaky / relu）。"""
    for idx in node_idxs:
        na = kwargs.get("o%d" % idx) or {}
        if "scale" in na:  # AscendQuant：scale/offset 来自属性
            s = _fusion_attr_scale_f32(float(na.get("scale", 1.0)))
            v = v.astype(np.float32, copy=False) * _fusion_bcast(s) + np.float32(
                float(na.get("offset", 0.0))
            )
        elif _fusion_scale_input_node(na):  # AscendDequant / AscendRequant
            raw = next(scale_iter, None)
            if raw is not None:
                v = v.astype(np.float32, copy=False) * _fusion_bcast(
                    _fusion_scale_f32(raw)
                )
            if bool(na.get("relu_flag", False)):
                v = np.maximum(v, 0)
        elif "negative_slope" in na:  # LeakyRelu
            slope = np.float32(float(na.get("negative_slope", 0.0)))
            v = np.where(v >= 0, v, v * slope)
        else:  # Relu
            v = np.maximum(v, 0)
    return v


def _fusion_chain_idxs(kwargs, start=1):
    """收集从 start 起连续存在的链节点属性键 o1、o2、…（缺省即链尾）。"""
    idxs = []
    idx = start
    while kwargs.get("o%d" % idx) is not None:
        idxs.append(idx)
        idx += 1
    return idxs


def _fusion_bias_and_scales(args, kwargs, idxs):
    scale_input_count = 0
    for idx in idxs:
        na = kwargs.get("o%d" % idx) or {}
        if _fusion_scale_input_node(na):
            scale_input_count += 1
    has_bias = len(args) > 2 + scale_input_count
    bias = args[2] if has_bias else None
    scales = args[3:] if has_bias else args[2:]
    return bias, scales


def _fusion_cast(v, kwargs, idx):
    dts = kwargs.get("output_dtypes") or ()
    dt = dts[idx] if idx < len(dts) else "float16"
    fmts = kwargs.get("output_formats") or ()
    fmt = str(fmts[idx]).upper() if idx < len(fmts) else "NCHW"
    out = convert_output_dtype(np.asarray(v), dt, round_mode="rint")
    if fmt == "NHWC":
        out = out.transpose(0, 2, 3, 1)
    return out


def _fusion_acc(args, kwargs, bias):
    fmts = kwargs.get("input_ori_formats") or ()
    filter_fmt = str(fmts[1]).upper() if len(fmts) > 1 else "NCHW"
    return _fusion_conv(
        args[0],
        args[1],
        bias,
        kwargs.get("o0"),
        filter_fmt,
    )


class FixPipeConv2dChainFloatSpec:
    """单输出链·浮点卷积（fp16 入）：fixpipe_conv2d_{relu,leakyrelu,quant,
    quant_relu,quant_leakyrelu}。args = [x, filter, bias]；链节点 o1..oK 按声明
    序走链。"""

    def golden(*args, **kwargs):
        idxs = _fusion_chain_idxs(kwargs)
        bias, scales = _fusion_bias_and_scales(args, kwargs, idxs)
        acc = _fusion_acc(args, kwargs, bias)
        v = _fusion_apply_nodes(acc, idxs, kwargs, iter(scales))
        return [_fusion_cast(v, kwargs, 0)]


class FixPipeConv2dChainIntSpec(FixPipeConv2dChainFloatSpec):
    """单输出链·整型卷积（int8 入 int32 精确累加）：fixpipe_conv2d_{dequant,
    requant,dequant_relu,requant_relu}。acc 为精确 int32、scale 乘法单次 fp32
    确定序，与硬件逐位一致。"""


class FixPipeConv2dDirectO2FloatSpec:
    """双输出·浮点卷积（output1 为 Conv2D 直连、output2 走链）：
    fixpipe_conv2d_{relu,leakyrelu,quant}_o2。y0 = conv 直出、y1 = 链结果。"""

    def golden(*args, **kwargs):
        idxs = _fusion_chain_idxs(kwargs)
        bias, scales = _fusion_bias_and_scales(args, kwargs, idxs)
        acc = _fusion_acc(args, kwargs, bias)
        v = _fusion_apply_nodes(acc, idxs, kwargs, iter(scales))
        return [_fusion_cast(acc, kwargs, 0), _fusion_cast(v, kwargs, 1)]


class FixPipeConv2dDirectO2IntSpec:
    """双输出·整型卷积（output1 为 Conv2D 直连 int32、output2 走链）：
    fixpipe_conv2d_{dequant,requant}_o2。acc 为精确 int32，与硬件逐位一致。"""

    def golden(*args, **kwargs):
        idxs = _fusion_chain_idxs(kwargs)
        bias, scales = _fusion_bias_and_scales(args, kwargs, idxs)
        acc = _fusion_acc(args, kwargs, bias)
        v = _fusion_apply_nodes(acc, idxs, kwargs, iter(scales))
        return [_fusion_cast(acc, kwargs, 0), _fusion_cast(v, kwargs, 1)]


class FixPipeConv2dDualHalfSpec:
    """双输出·双后处理链（链节点对半分：前半→y0，后半→y1）：
    conv2d_{relu,leakyrelu}_o1_{quant,dequant}_o2、conv2d_{quant,dequant,requant}_
    o1_quant_o2、conv2d_requant_o1_requant_o2、conv2d_{quant_relu,quant_leakyrelu}_
    o1_{quant_relu,quant_leakyrelu}_o2、conv2d_requant_relu_o1_requant_relu_o2。"""

    def golden(*args, **kwargs):
        idxs = _fusion_chain_idxs(kwargs)
        bias, scales = _fusion_bias_and_scales(args, kwargs, idxs)
        acc = _fusion_acc(args, kwargs, bias)
        half = (len(idxs) + 1) // 2
        scale_iter = iter(scales)
        v0 = _fusion_apply_nodes(acc, idxs[:half], kwargs, scale_iter)
        v1 = _fusion_apply_nodes(acc, idxs[half:], kwargs, scale_iter)
        return [_fusion_cast(v0, kwargs, 0), _fusion_cast(v1, kwargs, 1)]


class FixPipeConv2dDualOneTwoSpec(FixPipeConv2dDualHalfSpec):
    """双输出·1+2 链（y0 = 单 scale 节点 o1，y1 = o2..oK 链）：
    conv2d_dequant_o1_quant_relu_o2、conv2d_dequant_o1_quant_leakyrelu_o2
    （整型卷积下量化侧以 requant+relu 构图，LeakyRelu 不支持 int8 入）、
    conv2d_quant_o1_dequant_relu_o2（quant 入需 fp16 卷积、dequant 入需 int32
    卷积，同一 conv 无法同时满足，仅注册保留）。"""

    def golden(*args, **kwargs):
        idxs = _fusion_chain_idxs(kwargs)
        bias, scales = _fusion_bias_and_scales(args, kwargs, idxs)
        acc = _fusion_acc(args, kwargs, bias)
        scale_iter = iter(scales)
        v0 = _fusion_apply_nodes(acc, idxs[:1], kwargs, scale_iter)
        v1 = _fusion_apply_nodes(acc, idxs[1:], kwargs, scale_iter)
        return [_fusion_cast(v0, kwargs, 0), _fusion_cast(v1, kwargs, 1)]


class FixPipeConv2dChainPrefixSpec:
    """双输出·同一后处理链的前缀与后缀输出（y0=o1 输出，y1=o2.. 链输出）。"""

    def golden(*args, **kwargs):
        idxs = _fusion_chain_idxs(kwargs)
        bias, scales = _fusion_bias_and_scales(args, kwargs, idxs)
        acc = _fusion_acc(args, kwargs, bias)
        scale_iter = iter(scales)
        v0 = _fusion_apply_nodes(acc, idxs[:1], kwargs, scale_iter)
        v1 = _fusion_apply_nodes(v0, idxs[1:], kwargs, scale_iter)
        return [_fusion_cast(v0, kwargs, 0), _fusion_cast(v1, kwargs, 1)]


class FixPipeConv2dDualHalfFloatSpec(FixPipeConv2dDualHalfSpec):
    """双后处理链·浮点卷积变体（含 LeakyRelu 链序，int8 上不可再接 LeakyRelu）。"""


__spec__ = {
    "extend_conv2d": "ExtendConv2DSpec",
    # ---- Conv2DFixPipeToExtendConv2DFusionPass（单输出）----
    "fixpipe_conv2d_relu": "FixPipeConv2dChainFloatSpec",
    "fixpipe_conv2d_leakyrelu": "FixPipeConv2dChainFloatSpec",
    "fixpipe_conv2d_quant": "FixPipeConv2dChainFloatSpec",
    "fixpipe_conv2d_dequant": "FixPipeConv2dChainIntSpec",
    "fixpipe_conv2d_requant": "FixPipeConv2dChainIntSpec",
    "fixpipe_conv2d_quant_relu": "FixPipeConv2dChainFloatSpec",
    "fixpipe_conv2d_quant_leakyrelu": "FixPipeConv2dChainFloatSpec",
    "fixpipe_conv2d_dequant_relu": "FixPipeConv2dChainIntSpec",
    "fixpipe_conv2d_requant_relu": "FixPipeConv2dChainIntSpec",
    # ---- Conv2DFixPipeToExtendConv2DFusionPass（双输出）----
    "fixpipe_conv2d_relu_o2": "FixPipeConv2dDirectO2FloatSpec",
    "fixpipe_conv2d_leakyrelu_o2": "FixPipeConv2dDirectO2FloatSpec",
    "fixpipe_conv2d_quant_o2": "FixPipeConv2dDirectO2FloatSpec",
    "fixpipe_conv2d_dequant_o2": "FixPipeConv2dDirectO2IntSpec",
    "fixpipe_conv2d_requant_o2": "FixPipeConv2dDirectO2IntSpec",
    "conv2d_relu_o1_quant_o2": "FixPipeConv2dDualHalfFloatSpec",
    "conv2d_leakyrelu_o1_quant_o2": "FixPipeConv2dDualHalfFloatSpec",
    "conv2d_relu_o1_dequant_o2": "FixPipeConv2dDualHalfSpec",
    "conv2d_leakyrelu_o1_dequant_o2": "FixPipeConv2dDualHalfSpec",
    "conv2d_quant_o1_quant_o2": "FixPipeConv2dDualHalfFloatSpec",
    "conv2d_dequant_o1_quant_o2": "FixPipeConv2dDualHalfSpec",
    "conv2d_dequant_o1_quant_relu_o2": "FixPipeConv2dDualOneTwoSpec",
    "conv2d_dequant_o1_quant_leakyrelu_o2": "FixPipeConv2dDualOneTwoSpec",
    "conv2d_quant_o1_dequant_relu_o2": "FixPipeConv2dDualOneTwoSpec",
    "conv2d_requant_o1_requant_o2": "FixPipeConv2dDualHalfSpec",
    "conv2d_quant_relu_o1_quant_relu_o2": "FixPipeConv2dDualHalfFloatSpec",
    "conv2d_quant_relu_o1_quant_leakyrelu_o2": "FixPipeConv2dDualHalfFloatSpec",
    "conv2d_quant_leakyrelu_o1_quant_relu_o2": "FixPipeConv2dDualHalfFloatSpec",
    "conv2d_quant_leakyrelu_o1_quant_leakyrelu_o2": "FixPipeConv2dDualHalfFloatSpec",
    "conv2d_requant_relu_o1_requant_relu_o2": "FixPipeConv2dDualHalfSpec",
}
