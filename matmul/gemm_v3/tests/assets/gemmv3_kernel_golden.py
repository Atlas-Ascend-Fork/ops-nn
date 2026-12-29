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
"""Kernel-level golden for GemmV3.

op: gemm_v3   formula: y = alpha * a @ b + beta * c
"""

import ast
import os
import sys

import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "../../../common/tests/st/arch35")
)
import matmul_golden_util as _util


def _cube_ftz_f32(x):
    """Model Cube FP32 accumulation FTZ: subnormal products/accumulators flush to +0."""
    arr = np.asarray(x, dtype=np.float32)
    tiny = np.finfo(np.float32).tiny
    return np.where(np.abs(arr) < tiny, np.float32(0.0), arr).astype(np.float32)


def _cancellation_error_bound(compare_context, output_shape):
    """Estimate FP32 reduction-order error bound for cancellation-sensitive cases.

    For K > 1, different K summation orders (CPU BLAS vs Cube fractal/tile order)
    differ by at most O(K * eps_f32 * (|alpha| * |A| @ |B| + |beta| * |C|)).
    """
    if compare_context is None:
        return None
    inputs = getattr(compare_context, "input_tensors", None)
    if inputs is None or len(inputs) < 2:
        return None
    csv = getattr(compare_context, "csv_fields", {}) or {}
    if "FRACTAL" in str(csv.get("input_formats", "")):
        return None
    attrs = getattr(compare_context, "attributes", {}) or {}
    try:
        a = _util.to_numpy(inputs[0])[0]
        b = _util.to_numpy(inputs[1])[0]
    except Exception:
        return None
    if a is None or b is None or a.ndim < 2 or b.ndim < 2 or a.ndim > 3 or b.ndim > 3:
        return None
    if attrs.get("transpose_a", attrs.get("transA", False)):
        a = np.swapaxes(a, -2, -1)
    if attrs.get("transpose_b", attrs.get("transB", False)):
        b = np.swapaxes(b, -2, -1)
    if a.shape[-1] != b.shape[-2]:
        return None
    k = int(a.shape[-1])
    if k <= 1:
        return None
    try:
        bound = np.matmul(np.abs(a.astype(np.float64)), np.abs(b.astype(np.float64)))
        bound = bound * abs(float(attrs.get("alpha", 1.0)))
        beta = float(attrs.get("beta", 1.0))
        if len(inputs) >= 3 and inputs[2] is not None and beta != 0.0:
            c = _util.to_numpy(inputs[2])[0]
            if c is not None:
                bound = bound + abs(beta) * np.abs(c.astype(np.float64))
    except Exception:
        return None
    if tuple(bound.shape) != tuple(output_shape):
        return None
    return (k * np.finfo(np.float32).eps) * bound


def _compare_gemmv3(npu_out, golden_out, compare_context=None, **kwargs):
    base = _util.isclose_compare(
        npu_out, golden_out, compare_context=compare_context, **kwargs
    )
    if base.get("pass"):
        return base
    try:
        npu = _util.to_numpy(npu_out)[0]
        golden = _util.to_numpy(golden_out)[0]
    except Exception:
        return base
    if npu is None or golden is None or npu.size == 0 or npu.size != golden.size:
        return base
    if np.issubdtype(npu.dtype, np.integer):
        return base
    try:
        bound = _cancellation_error_bound(compare_context, golden.shape)
    except Exception:
        bound = None
    if bound is None:
        return base
    csv = getattr(compare_context, "csv_fields", {}) or {}
    ptol_raw = csv.get("precision_tolerances", "")
    atol_raw = csv.get("absolute_precision", "")
    if ptol_raw:
        rtol, ptol = ast.literal_eval(ptol_raw)[0]
    else:
        dtype_str = str(golden.dtype).split(".")[-1]
        rtol = ptol = (
            0.001 if dtype_str in ("float16", "bfloat16", "complex32") else 0.0001
        )
    atol = ast.literal_eval(atol_raw) if atol_raw else 1e-8
    npu_flat = npu.ravel()
    golden_flat = golden.ravel()
    if npu_flat.dtype != golden_flat.dtype:
        npu_flat = npu_flat.astype(np.float32)
        golden_flat = golden_flat.astype(np.float32)
    try:
        bound_flat = np.broadcast_to(bound, golden.shape).ravel()
    except Exception:
        return base
    diff = np.abs(npu_flat.astype(np.float64) - golden_flat.astype(np.float64))
    tol = (
        atol
        + rtol * np.abs(golden_flat.astype(np.float64))
        + bound_flat.astype(np.float64)
    )
    match = diff <= tol
    match = np.where(np.isnan(npu_flat) & np.isnan(golden_flat), True, match)
    matched = np.count_nonzero(match)
    precision = matched / match.size
    if (match.size - matched) / match.size <= ptol:
        return {"pass": True, "precision": round(precision * 100, 4)}
    bad = np.flatnonzero(~match)
    return {
        "pass": False,
        "precision": round(precision * 100, 4),
        "error_info": (
            f"{bad.size}/{match.size} mismatched after cancellation bound "
            f"(rtol={rtol}, atol={atol}, ptol={ptol})"
        ),
        "metrics": {"mismatch_count": int(bad.size)},
    }


def _kernel_compute(
    a,
    b,
    c=None,
    *,
    transpose_a=False,
    transpose_b=False,
    alpha=1.0,
    beta=1.0,
    enable_hf32=False,
    **kwargs,
):
    a_dtype = a.dtype

    if enable_hf32 and a_dtype == np.float32:
        a = _util.hf32_truncate_np(a)
        b = _util.hf32_truncate_np(b)

    if a_dtype in (np.float16, _util.np_bfloat16):
        a = a.astype(np.float32)
        b = b.astype(np.float32)
        comp_dtype = np.float32
    elif a_dtype == np.float32:
        # Cube accumulates A@B and rounds L0C output to FP32 before adding C.
        a = a.astype(np.float64)
        b = b.astype(np.float64)
        comp_dtype = np.float32
    else:
        a = a.astype(np.float64)
        b = b.astype(np.float64)
        comp_dtype = np.float64

    if transpose_a:
        a = np.swapaxes(a, -2, -1)
    if transpose_b:
        b = np.swapaxes(b, -2, -1)

    mm_out = np.matmul(a, b)
    if comp_dtype == np.float32:
        mm_out = _cube_ftz_f32(mm_out.astype(np.float32))
    mm_out = mm_out * comp_dtype(alpha)

    # If beta is 0, C is ignored and nan/inf in it must not propagate.
    if c is not None and beta != 0:
        c = c.astype(comp_dtype)
        mm_out = mm_out + comp_dtype(beta) * c

    output_dtypes = kwargs.get("output_dtypes", None)
    if output_dtypes is not None:
        mm_out = _util.cast_output_dtype(mm_out, output_dtypes[0])

    return [mm_out]


class GemmV3TestSpec:
    compare = _compare_gemmv3

    @staticmethod
    def golden(
        a,
        b,
        c=None,
        *,
        transpose_a=False,
        transpose_b=False,
        alpha=1.0,
        beta=1.0,
        enable_hf32=False,
        **kwargs,
    ):
        input_formats = kwargs.get("input_formats", ())
        input_ori_shapes = kwargs.get("input_ori_shapes", ())

        if len(input_formats) > 1 and input_formats[1] == "FRACTAL_NZ":
            ori_shape = input_ori_shapes[1] if len(input_ori_shapes) > 1 else None
            if ori_shape is not None and tuple(b.shape) != tuple(ori_shape):
                b = _util.nz_to_nd(b, ori_shape)

        return _kernel_compute(
            a,
            b,
            c,
            transpose_a=transpose_a,
            transpose_b=transpose_b,
            alpha=alpha,
            beta=beta,
            enable_hf32=enable_hf32,
            **kwargs,
        )


__spec__ = {
    "gemm_v3": "GemmV3TestSpec",
}
