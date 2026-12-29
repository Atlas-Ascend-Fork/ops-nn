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
"""
TTK golden / TestSpec for grouped_dynamic_mx_quant_with_dual_axis — Kernel /
GEIR.

Operator: grouped dual-axis dynamic MX quantization of a 2-D input x [M, N]
(N % 64 == 0) with FOUR outputs: y1 / y1_scale (-1 axis, per row) and
y2 / y2_scale (-2 axis, per column). Both axes are quantized inside the groups
described by group_index (CUMSUM mode: group g owns rows [group_index[g-1],
group_index[g]) with group 0 starting at row 0; empty groups are skipped).

Math core (numpy, CPU):
    amax  : per 32-element MX block, taken as the max of the |x| bit patterns
            (uint16 & 0x7fff) exactly like the kernel, so NaN > inf > finite.
    scale : scale_alg = 1 (cuBLAS). s = fp32(amax) * fp32(1 / dst_max); the
            kernel multiplies by the fp32 reciprocal, so does the golden.
            E8M0 code = biased fp32 exponent of s, rounded up when the
            mantissa is non-zero; amax == 0 -> code 0 (2^-127), amax
            non-finite -> code 255 (NaN).
    y     : cast_to_dst(x * 2^-(code - 127), round_mode) with saturation.
            Lanes of all-zero blocks (reciprocal == 0) are forced to +0 and
            NaN lanes are cast to +0 by the device.

Layout (encoding steps, all mirrored from the kernel):
    y1_scale : [M, N/64, 2] — slot s of pair p holds the scale of columns
               [64p + 32s, 64p + 32s + 32) of that row.
    y2_scale : [M//64 + G, N, 2] — tile k of group g (64 rows starting at
               group_start + 64k) owns pair row (group_start // 64 + g + k);
               slot 0 = tile rows [0, 32), slot 1 = tile rows [32, 64); a slot
               without any row of the group is the zero padding (code 0). Every
               group reserves one pair row, so an empty group's row is written
               to zero, and when the next group starts more than one pair row
               later the kernel also writes one explicit all-zero row right
               after the group's last row. Every other row of the buffer is
               never written and is skipped by the compare.
"""

import numpy as np
from ml_dtypes import bfloat16

__golden__ = {
    "kernel": {
        "grouped_dynamic_mx_quant_with_dual_axis": "grouped_dynamic_mx_quant_with_dual_axis_golden"
    }
}

__spec__ = {
    "grouped_dynamic_mx_quant_with_dual_axis": "GroupedDynamicMxQuantWithDualAxisKernelSpec"
}

MX_BLOCK_SIZE = 32
TILE_ROWS = 64  # kernel ROW_BLOCK_SIZE: one y2_scale pair row per 64-row tile
SCALE_AXIS_UNIT = 64  # one y1_scale pair per 64 columns
SCALE_PAIR = 2
SCALE_ALG_CUBLAS = 1
ABS_MASK_U16 = np.uint16(0x7FFF)
FP32_INF_BITS = np.uint32(0x7F800000)
FP32_MAN_MASK = np.uint32(0x007FFFFF)
BF16_NAN_BITS = np.uint16(0x7F81)  # kernel NAN_CUSTOMIZATION_PACK

DATA_TYPE_INT_TO_STR = {
    1: "float16",
    27: "bfloat16",
    35: "float8_e5m2",
    36: "float8_e4m3fn",
    37: "float8_e8m0",
}

# dst_type -> (mant_bits, min_normal_exp, max_norm)
_DST_TYPE_INFO = {
    35: (2, -14, 57344.0),  # FLOAT8_E5M2
    36: (3, -6, 448.0),  # FLOAT8_E4M3FN
}


def _numpy_mx_dtype(mx_ele_dtype):
    if mx_ele_dtype == "float8_e4m3fn":
        from ml_dtypes import float8_e4m3fn

        return float8_e4m3fn
    if mx_ele_dtype == "float8_e5m2":
        from ml_dtypes import float8_e5m2

        return float8_e5m2
    if mx_ele_dtype == "float8_e8m0":
        from en_dtypes import float8_e8m0

        return float8_e8m0
    raise ValueError(f"Unsupported mx dtype: {mx_ele_dtype}")


def _in_dtype_name(x):
    name = np.asarray(x).dtype.name
    if name not in ("float16", "bfloat16"):
        raise ValueError(f"x must be float16 or bfloat16, got {name}")
    return name


def _abs_bits(x):
    """|x| as uint16 bit patterns (fp16 / bf16), the kernel's amax domain."""
    return np.ascontiguousarray(x).view(np.uint16) & ABS_MASK_U16


def _block_amax_bits(abs_bits, axis, min_blocks=1):
    """Max of the |x| bit patterns per 32-element block along ``axis``.

    The axis is zero-padded to a multiple of 32 first (zeros never win the
    max), so the block dim of the result is max(min_blocks, ceil(len / 32)).
    """
    shape = list(abs_bits.shape)
    axis = axis % len(shape)
    n_blocks = max(int(min_blocks), -(-shape[axis] // MX_BLOCK_SIZE))
    pad = n_blocks * MX_BLOCK_SIZE - shape[axis]
    if pad > 0:
        pad_width = [(0, 0)] * len(shape)
        pad_width[axis] = (0, pad)
        abs_bits = np.pad(abs_bits, pad_width)
    new_shape = shape[:axis] + [n_blocks, MX_BLOCK_SIZE] + shape[axis + 1 :]
    return abs_bits.reshape(new_shape).max(axis=axis + 1)


def _e8m0_scale_and_reciprocal(amax_bits, in_name, dst_type):
    """cuBLAS (scale_alg = 1) E8M0 code + bf16 reciprocal for each block amax.

    ``amax_bits`` holds the |x| bit patterns of the block maxima (uint16).
    Returns (codes uint8, recip uint16) with the same shape; the reciprocal
    is the bf16 bit pattern of 2^-(code - 127), 0 for an all-zero block and
    the bf16 NaN 0x7f81 for a non-finite amax.
    """
    in_dtype = np.float16 if in_name == "float16" else bfloat16
    amax = amax_bits.view(in_dtype).astype(np.float32)
    bits = amax.view(np.uint32)
    is_finite = bits < FP32_INF_BITS
    is_nonzero = amax != 0
    max_norm = _DST_TYPE_INFO[dst_type][2]
    scaled = amax * (np.float32(1.0) / np.float32(max_norm))
    scaled_bits = scaled.view(np.uint32)
    exponents = scaled_bits >> np.uint32(23)
    mantissas = scaled_bits & FP32_MAN_MASK
    round_up = ((exponents > 0) & (exponents < 254) & (mantissas > 0)) | (
        (exponents == 0) & (mantissas > np.uint32(0x400000))
    )
    codes = np.where(round_up, exponents + 1, exponents).astype(np.uint32)
    codes = np.where(is_finite, codes, np.uint32(255))
    codes = np.where(is_nonzero, codes, np.uint32(0)).astype(np.uint8)

    # reciprocal (bf16 bits): exponent field 254 - code == 2^-(code - 127),
    # 0x7f00 - (code << 7) in the kernel; all-zero block -> 0, non-finite -> NaN
    exp_field = np.clip(254 - codes.astype(np.int32), 0, 254)
    recip = np.where(
        is_finite & is_nonzero, (exp_field << 7).astype(np.uint32), np.uint32(0)
    )
    recip = np.where(is_finite, recip, np.uint32(0x7F81)).astype(np.uint16)
    return codes, recip


def _round_mantissa(values, round_mode):
    if round_mode in ("rint", "even"):
        return np.rint(values)
    if round_mode in ("round", "nearest"):
        sign = np.signbit(values)
        rounded_abs = np.floor(np.abs(values) + np.float32(0.5))
        return np.where(sign, -rounded_abs, rounded_abs)
    if round_mode == "floor":
        return np.floor(values)
    if round_mode == "ceil":
        return np.ceil(values)
    if round_mode == "trunc":
        return np.trunc(values)
    raise ValueError(f"Unrecognized round mode: {round_mode}")


def _cast_to_dst(values_f32, dst_type, round_mode):
    """cast_to_dst_type(fp32 -> fp8) with round-to-even mantissa rounding and
    saturation at ±max_norm, element-wise on fp32 inputs."""
    mant_bits, min_exp, max_norm = _DST_TYPE_INFO[dst_type]
    private_exp = np.floor(np.log2(np.abs(values_f32) + (values_f32 == 0)))
    private_exp = np.maximum(private_exp, np.float32(min_exp))
    scaled = values_f32 / np.exp2(private_exp) * np.float32(float(2**mant_bits))
    scaled = _round_mantissa(scaled, round_mode)
    ret = scaled / np.float32(float(2**mant_bits)) * np.exp2(private_exp)
    return np.clip(ret, np.float32(-max_norm), np.float32(max_norm))


def _quantize(values, recip_u16, in_name, dst_type, round_mode):
    """Quantize ``values`` (fp16 / bf16, same shape as ``recip_u16``) with the
    per-element bf16 reciprocal and cast to the destination fp8 type.

    fp16 inputs are cast to fp32 before the multiply (kernel fp16 path), bf16
    inputs are multiplied in bf16 first (kernel bf16 path; exact here because
    the reciprocal is a power of two outside the subnormal range).
    """
    recip = recip_u16.view(bfloat16)
    if in_name == "float16":
        product = values.astype(np.float32) * recip.astype(np.float32)
    else:
        product = (values * recip).astype(np.float32)
    product = np.where(recip_u16 != 0, product, np.float32(0.0))
    # the device casts NaN elements (non-finite amax) to +0
    product = np.nan_to_num(product, nan=0.0)
    return _cast_to_dst(product, dst_type, round_mode).astype(
        _numpy_mx_dtype(DATA_TYPE_INT_TO_STR[dst_type])
    )


def _scale2_written_rows(group_index):
    """Pair rows of y2_scale the kernel deterministically writes (sorted).

    Group g tile k lands at pair row (group_start // 64 + g + k) with real data.
    The single row right after a group's last tile is written to zero when the
    next group starts later than that, and the reserved row of an empty group
    (group_start // 64 + g) is written to zero as well. All remaining rows of
    the [M//64 + G, N, 2] buffer are never written.
    """
    rows = set()
    for g, end in enumerate(group_index):
        start = 0 if g == 0 else int(group_index[g - 1])
        end = int(end)
        first = start // TILE_ROWS + g
        if end <= start:
            rows.add(first)
            continue
        tiles = -(-(end - start) // TILE_ROWS)
        rows.update(range(first, first + tiles))
        if first + tiles < end // TILE_ROWS + g + 1:
            rows.add(first + tiles)
    return np.asarray(sorted(rows), dtype=np.int64)


def grouped_dynamic_mx_quant_with_dual_axis_golden(
    x,
    group_index,
    *,
    round_mode="rint",
    scale_alg=SCALE_ALG_CUBLAS,
    dst_dtype=36,
    max_dtype_value=0.0,
    **kwargs,
):
    """Golden for grouped_dynamic_mx_quant_with_dual_axis (kernel/GEIR path).

    Parameter names/order follow grouped_dynamic_mx_quant_with_dual_axis_def.cpp
    (inputs positional, attributes keyword). All input tensors numpy.ndarray.

    Returns: (y1, y1_scale, y2, y2_scale)
    """
    if int(scale_alg) != SCALE_ALG_CUBLAS:
        raise ValueError(f"scale_alg only supports 1 (cuBLAS), got {scale_alg}")
    if float(max_dtype_value) != 0.0:
        raise ValueError(
            f"max_dtype_value is reserved and only 0.0 is supported, got {max_dtype_value}"
        )
    dst_type = int(dst_dtype)
    if dst_type not in _DST_TYPE_INFO:
        raise NotImplementedError(f"Not support dst_type {dst_type} yet!")
    round_mode = str(round_mode) if round_mode is not None else "rint"
    in_name = _in_dtype_name(x)

    x = np.ascontiguousarray(x)
    rows, cols = x.shape
    gi = np.asarray(group_index).reshape(-1).astype(np.int64)
    if gi.size == 0 or gi[-1] != rows or np.any(np.diff(gi) < 0) or gi[0] < 0:
        raise ValueError(
            f"group_index must be a non-decreasing cumsum ending at {rows}, got {gi.tolist()}"
        )

    abs_bits = _abs_bits(x)

    # -1 axis: 32-column blocks inside every row (group independent)
    codes1, recip1 = _e8m0_scale_and_reciprocal(
        _block_amax_bits(abs_bits, -1), in_name, dst_type
    )
    recip1_full = np.repeat(recip1, MX_BLOCK_SIZE, axis=-1)
    y1 = _quantize(x, recip1_full, in_name, dst_type, round_mode)
    y1_scale = codes1.reshape(rows, cols // SCALE_AXIS_UNIT, SCALE_PAIR)

    # -2 axis: 32-row blocks inside every 64-row tile of every group
    pair_rows = rows // TILE_ROWS + gi.size
    y2_scale = np.zeros((pair_rows, cols, SCALE_PAIR), dtype=np.uint8)
    y2 = np.zeros(x.shape, dtype=y1.dtype)
    for g, end in enumerate(gi):
        start = 0 if g == 0 else int(gi[g - 1])
        end = int(end)
        if end <= start:
            continue
        for tile_start in range(start, end, TILE_ROWS):
            tile_end = min(tile_start + TILE_ROWS, end)
            tile_bits = abs_bits[tile_start:tile_end]
            # always two slots per tile: slot 1 of a short tile is all-zero padding
            codes2, recip2 = _e8m0_scale_and_reciprocal(
                _block_amax_bits(tile_bits, 0, min_blocks=TILE_ROWS // MX_BLOCK_SIZE),
                in_name,
                dst_type,
            )
            recip2_full = np.repeat(recip2, MX_BLOCK_SIZE, axis=0)[
                : tile_end - tile_start
            ]
            y2[tile_start:tile_end] = _quantize(
                x[tile_start:tile_end], recip2_full, in_name, dst_type, round_mode
            )
            pair_row = tile_start // TILE_ROWS + g
            y2_scale[pair_row, :, 0] = codes2[0]
            y2_scale[pair_row, :, 1] = codes2[1]
    # the explicit zero padding rows and the reserved rows of empty groups keep
    # the zero initialization of the buffer

    from en_dtypes import float8_e8m0

    return [
        np.ascontiguousarray(y1),
        np.ascontiguousarray(y1_scale).view(float8_e8m0),
        np.ascontiguousarray(y2),
        np.ascontiguousarray(y2_scale).view(float8_e8m0),
    ]


# ---------------------------------------------------------------------------
# Custom compare: four outputs, bit-exact
# ---------------------------------------------------------------------------
def _raw_uint8(array):
    """Raw device bytes of a tensor (fp8 / e8m0 / uint8 are all 1 byte)."""
    array = np.ascontiguousarray(np.asarray(array))
    if array.dtype.itemsize != 1:
        raise ValueError(f"expected a 1-byte dtype tensor, got {array.dtype}")
    return array.reshape(-1).view(np.uint8)


def _binary_compare(actual, expected, output_name):
    actual_raw = _raw_uint8(actual)
    expected_raw = _raw_uint8(expected)
    if actual_raw.size != expected_raw.size:
        return {
            "pass": False,
            "precision": 0.0,
            "error_info": f"{output_name} byte size mismatch: actual={actual_raw.size}, expected={expected_raw.size}",
        }
    diff = int(np.count_nonzero(actual_raw != expected_raw))
    total = int(actual_raw.size)
    precision = 100.0 if total == 0 else (total - diff) / total * 100.0
    return {
        "pass": diff == 0,
        "precision": precision,
        "error_info": None
        if diff == 0
        else f"{output_name} mismatch: {diff}/{total} bytes",
    }


def _as_u8_2d(array):
    """Float8_E8M0 tensor -> (rows, bytes_per_row) raw byte view."""
    array = np.ascontiguousarray(np.asarray(array))
    return array.view(np.uint8).reshape(array.shape[0], -1)


def grouped_dynamic_mx_quant_with_dual_axis_compare(
    y1_npu,
    y1_scale_npu,
    y2_npu,
    y2_scale_npu,
    y1_gold,
    y1_scale_gold,
    y2_gold,
    y2_scale_gold,
    compare_context=None,
    **kwargs,
):
    """Per-output bit-exact compare; y2_scale is compared on the pair rows the
    kernel writes (real rows, explicit zero padding rows and the reserved rows
    of empty groups), because every other row of the [M//64 + G, N, 2] buffer
    is never written."""
    results = [
        _binary_compare(y1_npu, y1_gold, "y1"),
        _binary_compare(y1_scale_npu, y1_scale_gold, "y1_scale"),
        _binary_compare(y2_npu, y2_gold, "y2"),
    ]
    actual = _as_u8_2d(y2_scale_npu)
    expected = _as_u8_2d(y2_scale_gold)
    if actual.shape != expected.shape:
        results.append(
            {
                "pass": False,
                "precision": 0.0,
                "error_info": f"y2_scale shape mismatch: actual={actual.shape}, expected={expected.shape}",
            }
        )
        return results

    compared_rows = np.arange(actual.shape[0])
    if compare_context is not None and compare_context.input_tensors not in (None, ()):
        inputs = compare_context.input_tensors
        if len(inputs) > 1 and inputs[1] is not None:
            compared_rows = _scale2_written_rows(
                np.asarray(inputs[1]).reshape(-1).astype(np.int64)
            )
    result = _binary_compare(
        actual[compared_rows], expected[compared_rows], "y2_scale(written rows)"
    )
    if compared_rows.size != actual.shape[0]:
        result["error_info"] = (
            None
            if result["pass"]
            else f"{result['error_info']} ({actual.shape[0] - compared_rows.size} unwritten rows skipped)"
        )
    return results


# ---------------------------------------------------------------------------
# TestSpec class
# ---------------------------------------------------------------------------
class GroupedDynamicMxQuantWithDualAxisKernelSpec:
    """Kernel/GEIR spec (numpy I/O)."""

    golden = grouped_dynamic_mx_quant_with_dual_axis_golden
    compare = grouped_dynamic_mx_quant_with_dual_axis_compare
    tolerance = {
        "float8_e4m3fn": {"standard": "binary_equal"},
        "float8_e5m2": {"standard": "binary_equal"},
        "float8_e8m0": {"standard": "binary_equal"},
    }
