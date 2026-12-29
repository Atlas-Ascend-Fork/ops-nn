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
TTK golden / TestSpec for swiglu_backward_mx_quant_with_dual_axis — Kernel /
GEIR.

Fused operator = SwiGLU backward gradient + dual-axis (-1 / -2) dynamic MX
quantization with FOUR outputs: y1_out / mxscale1_out / y2_out / mxscale2_out.

Inputs: x [batch..., M, 2N] and y_grad [batch..., M, N] (N % 32 == 0), optional
group_index [G] in CUMSUM mode (group g owns rows [group_index[g-1],
group_index[g]) of every batch element, group 0 starting at row 0; empty groups
are skipped). Without group_index the M rows of every batch element form one
group.

Math core (numpy, CPU):
    swiglu backward : fp32 math in the kernel's operation order,
                      sig = 1 / (1 + exp(-A)) with A = x[..., :N] (hidden) and
                      B = x[..., N:] (gate, activate_left = true, the only
                      value the tiling accepts);
                      grad_A = ((((1 - sig) * A + 1) * B) * sig) * yGrad and
                      grad_B = (sig * yGrad) * A are rounded back to the input
                      dtype (fp16 / bf16) before quantization, exactly like the
                      kernel's intermediate storage; grad_x = concat(grad_A, grad_B).
    mx              : per 32-element block dynamic MX quantization on both axes.
                      amax is the max of the |x| bit patterns (uint16 & 0x7fff,
                      so NaN > inf > finite). scale_alg = 1 (cuBLAS):
                      s = fp32(amax) * fp32(1 / 448) (the kernel multiplies by the
                      fp32 reciprocal), E8M0 code = biased fp32 exponent of s
                      rounded up when the mantissa is non-zero; amax == 0 ->
                      code 0 (2^-127), amax non-finite -> code 255 (NaN).
                      y = cast_to_dst(x * 2^-(code - 127), round_mode) with
                      saturation; NaN lanes are cast to +0 by the device while
                      signed zeros are kept (no all-zero-block masking here).

Layout (encoding steps, all mirrored from the kernel / the interface doc):
    y1_out / y2_out : same shape as x, [batch..., M, 2N].
    mxscale1_out    : [batch..., M, ceil(2N / 64), 2] — slot s of pair p holds
                      the scale of columns [64p + 32s, 64p + 32s + 32) of that row.
    mxscale2_out    : [batch..., M // 64 + G, 2N, 2] with group_index
                      ([batch..., ceil(M / 64), 2N, 2] without it) — tile k of
                      group g (64 rows starting at group_start + 64k) owns pair
                      row (group_start // 64 + g + k); slot 0 = tile rows
                      [0, 32), slot 1 = tile rows [32, 64); a slot without any
                      row of the group is the zero padding (code 0). Pair rows no
                      group writes are never written and are skipped by the
                      compare.
"""

import math

import numpy as np
from ml_dtypes import bfloat16

__golden__ = {
    "kernel": {
        "swiglu_backward_mx_quant_with_dual_axis": "swiglu_backward_mx_quant_with_dual_axis_golden"
    }
}

__spec__ = {
    "swiglu_backward_mx_quant_with_dual_axis": "SwigluBackwardMxQuantWithDualAxisKernelSpec"
}

MX_BLOCK_SIZE = 32
TILE_ROWS = 64  # kernel splitBlockH: one mxscale2 pair row per 64-row tile
SCALE_AXIS_UNIT = 64  # one mxscale1 pair per 64 columns
SCALE_PAIR = 2
SCALE_ALG_CUBLAS = 1
DTYPE_FLOAT8_E4M3FN = 36
ABS_MASK_U16 = np.uint16(0x7FFF)
FP32_INF_BITS = np.uint32(0x7F800000)
FP32_MAN_MASK = np.uint32(0x007FFFFF)
BF16_NAN_BITS = np.uint32(0x7F81)  # kernel NAN_CUSTOMIZATION_PACK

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

# The device evaluates exp / div with a few ulp of error, which can flip the
# fp16/bf16 rounding of a gradient value and hence its fp8 code by one step
# (measured on Ascend950PR: ~2 of 1e6 elements; the block scales, which only
# depend on the block amax, stayed bit-exact).
Y_MAX_ULP = 1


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


# ---------------------------------------------------------------------------
# Stage 1: SwiGLU backward
# ---------------------------------------------------------------------------
def _swiglu_backward(x, y_grad):
    """grad_x = concat(grad_A, grad_B) rounded to the input dtype.

    fp32 arithmetic in the kernel's operation order (every step is one fp32
    op), then one RINT cast back to the x dtype (the kernel's intermediate
    storage contract) before the quantization stage.
    """
    half = x.shape[-1] // 2
    act = x[..., :half].astype(np.float32)
    gate = x[..., half:].astype(np.float32)
    grad = y_grad.astype(np.float32)
    one = np.float32(1.0)
    sig = one / (np.exp(-act) + one)
    grad_act = ((((one - sig) * act + one) * gate) * sig) * grad
    grad_gate = (sig * grad) * act
    return np.concatenate(
        [grad_act.astype(x.dtype), grad_gate.astype(x.dtype)], axis=-1
    )


# ---------------------------------------------------------------------------
# Stage 2: MX quantization helpers
# ---------------------------------------------------------------------------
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
    recip = np.where(is_finite, recip, BF16_NAN_BITS).astype(np.uint16)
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
    the reciprocal is a power of two outside the subnormal range). Signed
    zeros survive (x * 0 keeps the sign of x) and NaN lanes become +0.
    """
    recip = recip_u16.view(bfloat16)
    if in_name == "float16":
        product = values.astype(np.float32) * recip.astype(np.float32)
    else:
        product = (values * recip).astype(np.float32)
    # the device casts NaN elements (non-finite amax) to +0
    product = np.nan_to_num(product, nan=0.0)
    return _cast_to_dst(product, dst_type, round_mode).astype(
        _numpy_mx_dtype(DATA_TYPE_INT_TO_STR[dst_type])
    )


def _axis_neg1_quant(grad_x, abs_bits, in_name, dst_type, round_mode):
    """-1 axis (per row, 32-column blocks): y + [pairs][slots] scale codes."""
    codes, recip = _e8m0_scale_and_reciprocal(
        _block_amax_bits(abs_bits, -1), in_name, dst_type
    )
    recip_full = np.repeat(recip, MX_BLOCK_SIZE, axis=-1)
    y = _quantize(grad_x, recip_full, in_name, dst_type, round_mode)
    scale = codes.reshape(
        grad_x.shape[:-1] + (grad_x.shape[-1] // SCALE_AXIS_UNIT, SCALE_PAIR)
    )
    return y, scale


def _axis_neg2_quant_tile(grad_rows, abs_rows, in_name, dst_type, round_mode):
    """-2 axis for one 64-row tile: returns (y of the real rows, codes [2, cols]).

    Rows beyond the group are zero padding in the kernel, so a slot without
    any real row yields code 0 (the pair padding) and no y rows.
    """
    codes, recip = _e8m0_scale_and_reciprocal(
        _block_amax_bits(abs_rows, 0, min_blocks=TILE_ROWS // MX_BLOCK_SIZE),
        in_name,
        dst_type,
    )
    recip_full = np.repeat(recip, MX_BLOCK_SIZE, axis=0)[: grad_rows.shape[0]]
    y = _quantize(grad_rows, recip_full, in_name, dst_type, round_mode)
    return y, codes


def _group_tiles(start, end):
    """(tile_start, tile_end) of the 64-row tiles covering rows [start, end)."""
    return [(r, min(r + TILE_ROWS, end)) for r in range(start, end, TILE_ROWS)]


def _scale2_pair_rows(group_index, rows):
    """Pair rows of mxscale2_out the kernel writes for the CUMSUM-mode groups.

    Group g tile k lands at pair row (group_start // 64 + g + k); every other
    row of the [M // 64 + G, 2N, 2] buffer is never written.
    """
    written = []
    for g, end in enumerate(group_index):
        start = 0 if g == 0 else int(group_index[g - 1])
        end = int(end)
        if end <= start:
            continue
        first = start // TILE_ROWS + g
        written.extend(range(first, first + len(_group_tiles(start, end))))
    return np.asarray(written, dtype=np.int64)


# ---------------------------------------------------------------------------
# Kernel / GEIR golden
# ---------------------------------------------------------------------------
def swiglu_backward_mx_quant_with_dual_axis_golden(
    x,
    y_grad,
    group_index=None,
    *,
    activate_left=True,
    round_mode="rint",
    scale_alg=SCALE_ALG_CUBLAS,
    dst_dtype=DTYPE_FLOAT8_E4M3FN,
    max_dtype_value=0.0,
    **kwargs,
):
    """Golden for swiglu_backward_mx_quant_with_dual_axis (kernel/GEIR path).

    Parameter names/order follow swiglu_backward_mx_quant_with_dual_axis_def.cpp
    (inputs positional, attributes keyword). All input tensors numpy.ndarray.

    Returns: (y1_out, mxscale1_out, y2_out, mxscale2_out)
    """
    if not bool(activate_left):
        raise ValueError(
            "activate_left=false is rejected by the tiling; only True is supported"
        )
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
    y_grad = np.ascontiguousarray(y_grad)
    batch_shape = x.shape[:-2]
    batch = int(np.prod(batch_shape)) if batch_shape else 1
    rows, cols = x.shape[-2], x.shape[-1]
    if cols % SCALE_AXIS_UNIT != 0 or y_grad.shape[-1] != cols // 2:
        raise ValueError(
            f"x last dim must be a multiple of 64 and y_grad last dim must be its half, got {x.shape}"
        )
    grouped = group_index is not None
    if grouped:
        gi = np.asarray(group_index).reshape(-1).astype(np.int64)
        if gi.size == 0 or gi[-1] != rows or np.any(np.diff(gi) < 0) or gi[0] < 0:
            raise ValueError(
                f"group_index must be a non-decreasing cumsum ending at {rows}, got {gi.tolist()}"
            )
        if batch > 1:
            raise NotImplementedError(
                "group_index with batch > 1 is not covered: the kernel only processes batch 0"
            )
    else:
        gi = np.asarray([rows], dtype=np.int64)

    grad_x = _swiglu_backward(x, y_grad)
    abs_bits = _abs_bits(grad_x)
    grad_flat = grad_x.reshape((-1, cols))
    abs_flat = abs_bits.reshape((-1, cols))

    y1, scale1 = _axis_neg1_quant(grad_x, abs_bits, in_name, dst_type, round_mode)

    # -2 axis: 32-row blocks inside every 64-row tile of every group / batch
    pair_rows = (
        (rows // TILE_ROWS + gi.size) if grouped else math.ceil(rows / TILE_ROWS)
    )
    y2 = np.zeros(grad_flat.shape, dtype=y1.dtype)
    scale2 = np.zeros((batch, pair_rows, cols, SCALE_PAIR), dtype=np.uint8)
    for b in range(batch):
        row_base = b * rows
        for g, end in enumerate(gi):
            start = 0 if g == 0 else int(gi[g - 1])
            end = int(end)
            if end <= start:
                continue
            for tile_start, tile_end in _group_tiles(start, end):
                tile_rows = slice(row_base + tile_start, row_base + tile_end)
                y_tile, codes = _axis_neg2_quant_tile(
                    grad_flat[tile_rows],
                    abs_flat[tile_rows],
                    in_name,
                    dst_type,
                    round_mode,
                )
                y2[tile_rows] = y_tile
                # tile k of the group lands at pair row (group_start // 64 + g + k)
                pair_row = (
                    (tile_start // TILE_ROWS + g)
                    if grouped
                    else tile_start // TILE_ROWS
                )
                scale2[b, pair_row, :, 0] = codes[0]
                scale2[b, pair_row, :, 1] = codes[1]

    from en_dtypes import float8_e8m0

    return [
        np.ascontiguousarray(y1),
        np.ascontiguousarray(scale1).view(float8_e8m0),
        np.ascontiguousarray(y2).reshape(x.shape),
        np.ascontiguousarray(
            scale2.reshape(batch_shape + (pair_rows, cols, SCALE_PAIR))
        ).view(float8_e8m0),
    ]


# ---------------------------------------------------------------------------
# Custom compare: fp8 outputs within Y_MAX_ULP, scales bit-exact
# ---------------------------------------------------------------------------
def _raw_uint8(array):
    """Raw device bytes of a tensor (fp8 / e8m0 / uint8 are all 1 byte)."""
    array = np.ascontiguousarray(np.asarray(array))
    if array.dtype.itemsize != 1:
        raise ValueError(f"expected a 1-byte dtype tensor, got {array.dtype}")
    return array.reshape(-1).view(np.uint8)


def _result(passed, mismatches, total, output_name, detail):
    precision = 100.0 if total == 0 else (total - mismatches) / total * 100.0
    return {
        "pass": bool(passed),
        "precision": precision,
        "error_info": None
        if passed
        else f"{output_name} {detail}: {mismatches}/{total} elements",
    }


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
    return _result(diff == 0, diff, int(actual_raw.size), output_name, "mismatch")


def _fp8_ulp_compare(actual, expected, output_name):
    """FLOAT8_E4M3FN compare with a tolerance of Y_MAX_ULP least-significant steps.

    The device evaluates exp / div with a few ulp of error, so a gradient value
    may land one fp16/bf16 step away from the golden and round to the neighbouring
    fp8 code; everything else (including the sign and non-finite codes) must
    match exactly.
    """
    from ml_dtypes import float8_e4m3fn

    a_raw = _raw_uint8(actual)
    e_raw = _raw_uint8(expected)
    if a_raw.size != e_raw.size:
        return {
            "pass": False,
            "precision": 0.0,
            "error_info": f"{output_name} byte size mismatch: actual={a_raw.size}, expected={e_raw.size}",
        }
    a = a_raw.view(float8_e4m3fn).astype(np.float32)
    e = e_raw.view(float8_e4m3fn).astype(np.float32)
    mant_bits, min_exp, _ = _DST_TYPE_INFO[DTYPE_FLOAT8_E4M3FN]
    # one fp8 step of the expected value's binade (subnormal / zero spacing
    # below the smallest normal, i.e. 2^-9 for E4M3FN)
    with np.errstate(divide="ignore", invalid="ignore"):
        binade = np.where(e == 0, np.float32(min_exp), np.floor(np.log2(np.abs(e))))
        ulp = np.exp2(np.maximum(binade, np.float32(min_exp)) - np.float32(mant_bits))
        both_nan = np.isnan(a) & np.isnan(e)
        mismatch = ~both_nan & (
            (np.isnan(a) != np.isnan(e))
            | (np.signbit(a) != np.signbit(e))
            | (np.abs(a - e) > np.float32(Y_MAX_ULP) * ulp)
        )
    diff = int(np.count_nonzero(mismatch))
    return _result(
        diff == 0, diff, int(a.size), output_name, f">{Y_MAX_ULP} ulp mismatch"
    )


def _as_u8_rows(array):
    """FLOAT8_E8M0 tensor -> (pair rows, bytes per row) raw byte view."""
    array = np.ascontiguousarray(np.asarray(array))
    return array.view(np.uint8).reshape(-1, array.shape[-2] * array.shape[-1])


def _scale2_compare(actual, expected, compare_context):
    actual_rows = _as_u8_rows(actual)
    expected_rows = _as_u8_rows(expected)
    if actual_rows.shape != expected_rows.shape:
        return {
            "pass": False,
            "precision": 0.0,
            "error_info": f"mxscale2_out shape mismatch: actual={np.asarray(actual).shape}, expected={np.asarray(expected).shape}",
        }
    compared = np.arange(actual_rows.shape[0])
    skipped = 0
    if compare_context is not None and compare_context.input_tensors not in (None, ()):
        inputs = compare_context.input_tensors
        if len(inputs) > 2 and inputs[2] is not None:
            gi = np.asarray(inputs[2]).reshape(-1).astype(np.int64)
            rows = int(np.asarray(inputs[0]).shape[-2])
            batch = int(np.prod(np.asarray(inputs[0]).shape[:-2]))
            pair_rows = rows // TILE_ROWS + gi.size
            written = _scale2_pair_rows(gi, rows)
            compared = (
                np.arange(batch)[:, None] * pair_rows + written[None, :]
            ).reshape(-1)
            skipped = actual_rows.shape[0] - compared.size
    result = _binary_compare(
        actual_rows[compared], expected_rows[compared], "mxscale2_out(written rows)"
    )
    if not result["pass"]:
        result["error_info"] = (
            f"{result['error_info']} ({skipped} unwritten rows skipped)"
        )
    return result


def swiglu_backward_mx_quant_with_dual_axis_compare(
    y1_npu,
    mxscale1_npu,
    y2_npu,
    mxscale2_npu,
    y1_gold,
    mxscale1_gold,
    y2_gold,
    mxscale2_gold,
    compare_context=None,
    **kwargs,
):
    """Per-output compare: y1_out / y2_out within Y_MAX_ULP fp8 steps, both
    scales bit-exact; mxscale2_out is compared on the pair rows the kernel
    writes when group_index is present."""
    return [
        _fp8_ulp_compare(y1_npu, y1_gold, "y1_out"),
        _binary_compare(mxscale1_npu, mxscale1_gold, "mxscale1_out"),
        _fp8_ulp_compare(y2_npu, y2_gold, "y2_out"),
        _scale2_compare(mxscale2_npu, mxscale2_gold, compare_context),
    ]


# ---------------------------------------------------------------------------
# TestSpec class
# ---------------------------------------------------------------------------
class SwigluBackwardMxQuantWithDualAxisKernelSpec:
    """Kernel/GEIR spec (numpy I/O)."""

    golden = swiglu_backward_mx_quant_with_dual_axis_golden
    compare = swiglu_backward_mx_quant_with_dual_axis_compare
    tolerance = {
        "float8_e4m3fn": {"standard": "binary_equal"},
        "float8_e5m2": {"standard": "binary_equal"},
        "float8_e8m0": {"standard": "binary_equal"},
    }
