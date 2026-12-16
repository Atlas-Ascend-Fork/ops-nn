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
"""Kernel-level golden for QuantBatchMatmulInplaceAdd.

op: quant_batch_matmul_inplace_add
formula:
  MX:       y[m,n] = SUM_j( (SUM_k(x1_slice * x2_slice)) * (scale1[m,j] * scale2[j,n]) ) + y[m,n]
  HiFloat8: y[m,n] = (SUM_k(x1[m,k] * x2[k,n])) * trunc19(scale1 * scale2) + y[m,n]
"""

import os
import sys
from functools import lru_cache

import numpy as np

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../../../common/tests/st/arch35"
    ),
)
import matmul_golden_util as _util


@lru_cache(maxsize=8)
def _decode_table(dtype):
    # Use the installed dtype's own conversion, including signed zero and NaN.
    codes = np.arange(256, dtype=np.uint8)
    if "float4" in dtype.name:
        codes &= 0x0F
    return codes.view(dtype).astype(np.float32)


def _to_float(values, dtype):
    if values.dtype.name in ("float8_e4m3fn", "float8_e5m2", "float4_e2m1", "hifloat8"):
        codes = np.ascontiguousarray(values.view(np.uint8))
        return _decode_table(values.dtype)[codes].astype(dtype, copy=False)
    # The result is scaled in place. Never alias promoted inputs from ACLNN.
    return values.astype(dtype, copy=True, order="C")


def _mx_scales(values, scales, group_size):
    """Normalize the scale pairs to [ceil(K / group_size), channels]."""
    k, channels = values.shape
    groups = _util.ceil_div(k, group_size)
    pairs = _util.ceil_div(groups, 2)
    expected = (pairs, channels, 2)
    if scales.shape != expected:
        raise ValueError(f"MX scale shape must be {expected}, got {scales.shape}")
    scales = _util.e8m0_to_float(scales)
    return scales.swapaxes(1, 2).reshape(pairs * 2, channels)[:groups]


def _dequantize_mx(values, scales, group_size, dtype, *, k_last):
    # Preserve both the padded K length and C order of the logical matrices:
    # either can change BLAS reduction order, especially for small M and N.
    result = _to_float(values.T if k_last else values, dtype)
    pad = len(scales) * group_size - len(values)
    if pad:
        channels = values.shape[1]
        tail = np.zeros((channels, pad) if k_last else (pad, channels), dtype=dtype)
        result = np.concatenate((result, tail), axis=1 if k_last else 0)
    # Split K into groups as a view. Never expand scales to operand size.
    k_first = result.T if k_last else result
    blocks = k_first.reshape(len(scales), group_size, values.shape[1])
    blocks *= scales[:, None, :]
    return result


def _compute_mx(x1, x2, x1_scale, x2_scale, transpose_x1, transpose_x2, group_size):
    gs_k = _util.get_effective_group_size(group_size)
    if not transpose_x1:
        x1, x1_scale = x1.T, x1_scale.swapaxes(0, 1)
    if transpose_x2:
        x2, x2_scale = x2.T, x2_scale.swapaxes(0, 1)
    if x1.shape[0] != x2.shape[0]:
        raise ValueError("The contraction dimensions must match")
    x1s = _mx_scales(x1, x1_scale, gs_k)
    x2s = _mx_scales(x2, x2_scale, gs_k)

    # Extreme E8M0 exponents can overflow one FP32 operand even when the
    # other scale compensates. With |log2(scale)| <= 32, two E5M2 values
    # (< 2**16) and up to 2**31 terms still fit in the FP32 normal range.
    wide = any(
        s.size and not (s.min() >= 2.0**-32 and s.max() <= 2.0**32) for s in (x1s, x2s)
    )
    dtype = np.float64 if wide else np.float32
    a = _dequantize_mx(x1, x1s, gs_k, dtype, k_last=True)
    b = _dequantize_mx(x2, x2s, gs_k, dtype, k_last=False)
    return np.matmul(a, b)


def _compute_hif8_tt(x1, x2, x1_scale, x2_scale, transpose_x1, transpose_x2):
    x1 = _to_float(x1, np.float32)
    x2 = _to_float(x2, np.float32)

    if transpose_x1:
        x1 = np.swapaxes(x1, -2, -1)
    if transpose_x2:
        x2 = np.swapaxes(x2, -2, -1)

    matmul_out = np.matmul(x1, x2)

    s1 = x1_scale.astype(np.float32).reshape(-1)[0]
    s2 = x2_scale.astype(np.float32).reshape(-1)[0]
    merged = np.array(s1 * s2, dtype=np.float32)
    merged = _util.scale_generate(merged)

    matmul_out *= merged
    return matmul_out


def _kernel_compute(
    x1,
    x2,
    x2_scale,
    y,
    x1_scale=None,
    *,
    transpose_x1=False,
    transpose_x2=False,
    group_size=0,
    **kwargs,
):
    # ACLNN may promote E8M0 to float32 before invoking the golden.
    # MX uses [ceil(K/64), N, 2], while HiF8 uses one scalar scale.
    if x1_scale is None or x2_scale is None:
        raise ValueError("Both x1_scale and x2_scale are required")
    if x1_scale.ndim == x2_scale.ndim == 3:
        acc = _compute_mx(
            x1, x2, x1_scale, x2_scale, transpose_x1, transpose_x2, group_size
        )
    elif x1_scale.shape == x2_scale.shape == (1,):
        acc = _compute_hif8_tt(x1, x2, x1_scale, x2_scale, transpose_x1, transpose_x2)
    else:
        raise ValueError("Expected paired MX scales or two [1] HiFloat8 scales")

    if acc.shape != y.shape:
        raise ValueError(f"In-place y shape must be {acc.shape}, got {y.shape}")
    acc += y.astype(np.float32, copy=False)
    y_out = acc.astype(np.float32, copy=False)

    output_dtypes = kwargs.get("output_dtypes", None)
    if output_dtypes is not None:
        y_out = _util.cast_output_dtype(y_out, output_dtypes[0])

    return [y_out]


class QuantBatchMatmulInplaceAddTestSpec:
    compare = _util.isclose_compare

    @classmethod
    def golden(
        cls,
        x1,
        x2,
        x2_scale,
        y,
        x1_scale=None,
        *,
        transpose_x1=False,
        transpose_x2=False,
        group_size=0,
        **kwargs,
    ):
        return _kernel_compute(
            x1,
            x2,
            x2_scale,
            y,
            x1_scale,
            transpose_x1=transpose_x1,
            transpose_x2=transpose_x2,
            group_size=group_size,
            **kwargs,
        )


__spec__ = {
    "quant_batch_matmul_inplace_add": "QuantBatchMatmulInplaceAddTestSpec",
}
