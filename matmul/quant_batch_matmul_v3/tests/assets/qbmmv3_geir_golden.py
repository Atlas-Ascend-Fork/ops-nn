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

import ast

import numpy as np

__spec__ = {"quant_batch_matmul_v3_geir": "Qbmmv3GraphTestSpec"}

_RELATIVE_TOLERANCE = 0.001
_ELEMENTS_PER_ALLOWED_MISMATCH = 1000
_CLOSE_STANDARD = {
    dtype: {"standard": "isclose"} for dtype in ("float16", "bfloat16", "float32")
}


def _to_numpy(*values):
    return tuple(None if value is None else np.asarray(value) for value in values)


def compare_qbmm_output(actual, golden, *, compare_context=None):
    actual, golden = _to_numpy(actual, golden)
    if actual is None or golden is None:
        return {
            "pass": False,
            "precision": 0.0,
            "error_info": "Missing output or Golden",
        }
    if actual.shape != golden.shape:
        return {
            "pass": False,
            "precision": 0.0,
            "error_info": f"Output shape {actual.shape} != Golden shape {golden.shape}",
        }
    if actual.size == 0:
        return {"pass": True, "precision": 100.0}

    actual, golden = actual.ravel(), golden.ravel()
    if actual.dtype.kind in "biu":
        if golden.dtype.kind not in "biu":
            return {
                "pass": False,
                "precision": 0.0,
                "error_info": f"Integer output {actual.dtype} with Golden {golden.dtype}",
            }
        matches = actual == golden
        allowed_mismatches = 0
    else:
        csv_fields = compare_context.csv_fields if compare_context is not None else {}
        raw_atol = csv_fields.get("absolute_precision")
        atol = ast.literal_eval(raw_atol) if raw_atol else None
        if isinstance(atol, (tuple, list)):
            atol = atol[0] if atol else None
        if atol is None:
            atol = 1e-8
        if actual.dtype.itemsize < 4:
            actual = actual.astype(np.float32)
        if golden.dtype.itemsize < 4:
            golden = golden.astype(np.float32)
        matches = np.isclose(
            actual, golden, rtol=_RELATIVE_TOLERANCE, atol=atol, equal_nan=True
        )
        allowed_mismatches = actual.size // _ELEMENTS_PER_ALLOWED_MISMATCH

    mismatches = actual.size - np.count_nonzero(matches)
    result = {
        "pass": mismatches <= allowed_mismatches,
        "precision": 100.0 * (actual.size - mismatches) / actual.size,
    }
    if not result["pass"]:
        result["error_info"] = (
            f"{mismatches}/{actual.size} elements exceeded tolerance "
            f"(allowed {allowed_mismatches})"
        )
    return result


class Qbmmv3GraphTestSpec:
    compare = staticmethod(compare_qbmm_output)
    tolerance = _CLOSE_STANDARD

    @staticmethod
    def golden(*args, **kwargs):
        x1, x2 = args[0], args[1]
        bias = args[2] if len(args) > 2 else None
        node0 = kwargs.get("o0") or {}
        transpose_x1 = bool(node0.get("transpose_x1", False))
        transpose_x2 = bool(node0.get("transpose_x2", False))
        output_dtypes = kwargs.get("output_dtypes")
        out_dtype = str(output_dtypes[0]) if output_dtypes else "float32"

        x1 = np.asarray(x1).astype(np.float32)
        x2 = np.asarray(x2).astype(np.float32)
        if transpose_x1:
            x1 = x1.swapaxes(-1, -2)
        if transpose_x2:
            x2 = x2.swapaxes(-1, -2)

        y = np.matmul(x1, x2)
        if bias is not None:
            y = y + np.asarray(bias).astype(np.float32)

        return [y.astype(out_dtype)]
