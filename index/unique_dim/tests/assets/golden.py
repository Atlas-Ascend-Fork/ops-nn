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

"""TTK golden for UniqueDim (kernel/GEIR path, Ascend 950 / arch35).

Kernel contract (@unique_dim_def.cpp + arch35 tiling/kernel):

* Slices are taken along ``dim`` (normalized negative dimension supported) and
  compared as rows in lexicographic total order:
  - finite values ascend normally, all NaNs sort after finite values;
  - -0.0 and +0.0 compare equal;
  - a row containing any NaN is never deduplicated (each such row is unique),
    matching SimtRowCompareDedup in the kernel.
* The AICore implementation always emits sorted output; the tiling only reads
  ``dim``, ``return_inverse`` and ``return_counts`` from attrs (the ``sorted``
  attribute is accepted but ignored on this path).
* Outputs:
  - y     : input rank, dim replaced by num_unique; values in sorted order.
  - idx   : [numInp] int64 inverse indices when return_inverse=True;
            otherwise the kernel writes only a (1,) shape descriptor and leaves
            the payload undefined -> (1,) int64 placeholder (TTK initial value 1).
  - count : [numOut] int64 counts when return_counts=True;
            otherwise (1,) int64 placeholder (TTK initial value 1).
* Empty input (numInp == 0): the kernel writes three length-0 shape descriptors,
  so the golden returns three empty (0,) arrays.
"""

import numpy as np

__spec__ = {"UniqueDim": "UniqueDimKernelSpec"}
__golden__ = {"kernel": {"UniqueDim": "unique_dim_golden"}}


def _is_bfloat16(array):
    return array.dtype.name == "bfloat16"


def _is_float_like(array):
    return array.dtype.kind == "f" or _is_bfloat16(array)


def _float_order_key(column):
    """Monotonic integer key matching SimtCompareTotalOrder + NaN flag.

    Returns (key, nan_flag). -0.0 is normalized to +0.0 before sign transform.
    """
    if column.dtype == np.float16 or _is_bfloat16(column):
        bits = column.view(np.uint16)
        sign_bit = np.uint16(0x8000)
    elif column.dtype == np.float32:
        bits = column.view(np.uint32)
        sign_bit = np.uint32(0x80000000)
    elif column.dtype == np.float64:
        bits = column.view(np.uint64)
        sign_bit = np.uint64(0x8000000000000000)
    else:
        return None, None
    nan_mask = np.isnan(column)
    normalized = bits.copy()
    normalized[bits == sign_bit] = 0
    negative = (normalized & sign_bit) != 0
    key = np.where(negative, ~normalized, normalized ^ sign_bit).astype(bits.dtype)
    return key, nan_mask.astype(np.uint8)


def _row_sort_keys(rows, row_len, is_float):
    """Lexsort keys: primary col0, then col1, ... (last key is primary)."""
    keys = []
    for col_idx in range(row_len - 1, -1, -1):
        column = rows[:, col_idx]
        if is_float:
            key, nan_flag = _float_order_key(column)
            keys.append(key)
            keys.append(nan_flag)
        else:
            keys.append(column)
    return keys


def unique_dim_golden(
    x, *, dim=0, sorted=True, return_inverse=False, return_counts=False, **kwargs
):
    """Reference for kernel UniqueDim (numpy input, numpy outputs)."""
    array = np.asarray(x)
    ndim = array.ndim
    dim = int(dim)
    if dim < 0:
        dim += ndim
    if dim < 0 or dim >= ndim:
        raise ValueError(f"dim={dim} is out of range for rank {ndim}")

    num_inp = int(array.shape[dim])
    if array.size == 0 or num_inp == 0:
        return [
            np.empty((0,), dtype=array.dtype),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
        ]

    row_len = int(array.size // num_inp)
    tail_shape = tuple(array.shape[:dim]) + tuple(array.shape[dim + 1 :])
    rows = np.moveaxis(array, dim, 0).reshape(num_inp, row_len)
    is_float = _is_float_like(array)

    keys = _row_sort_keys(rows, row_len, is_float)
    order = np.lexsort(keys).astype(np.int64)
    sorted_rows = rows[order]

    is_new = np.ones(num_inp, dtype=bool)
    if num_inp > 1:
        equal_prev = np.all(sorted_rows[1:] == sorted_rows[:-1], axis=1)
        is_new[1:] = ~equal_prev
    group_sorted = np.cumsum(is_new, dtype=np.int64) - 1
    num_out = int(group_sorted[-1]) + 1

    starts = np.flatnonzero(is_new)
    unique_rows = sorted_rows[starts]
    values = np.moveaxis(unique_rows.reshape((num_out,) + tail_shape), 0, dim)
    values = np.ascontiguousarray(values)

    inverse = np.empty(num_inp, dtype=np.int64)
    inverse[order] = group_sorted
    counts = np.bincount(group_sorted, minlength=num_out).astype(np.int64)

    inverse_out = inverse if bool(return_inverse) else np.ones((1,), dtype=np.int64)
    counts_out = counts if bool(return_counts) else np.ones((1,), dtype=np.int64)
    return [values, inverse_out, counts_out]


def unique_dim_input(
    x, *, dim=0, sorted=True, return_inverse=False, return_counts=False, **kwargs
):
    """Deterministic input patterns keyed by testcase_name."""
    name = str(kwargs.get("testcase_name", ""))
    array = np.asarray(x)
    dim = int(dim)
    if dim < 0:
        dim += array.ndim
    if array.size == 0 or array.shape[dim] == 0:
        return [x]
    num_inp = int(array.shape[dim])
    row_len = int(array.size // num_inp)
    tail_shape = tuple(array.shape[:dim]) + tuple(array.shape[dim + 1 :])
    col = np.arange(row_len, dtype=np.int64).reshape(1, -1)

    if "_all_equal" in name:
        vals = np.ones((num_inp, row_len), dtype=np.int64)
    elif "_special" in name:
        if array.dtype.kind != "f" and not _is_bfloat16(array):
            return [x]
        pattern = [
            2.0,
            -1.0,
            np.inf,
            2.0,
            0.0,
            -np.inf,
            2.0,
            1.0,
            np.nan,
            -1.0,
            np.inf,
            0.0,
        ]
        vals = np.array(
            [pattern[i % len(pattern)] for i in range(num_inp)],
            dtype=np.float32,
        ).reshape(num_inp, 1)
        vals = np.broadcast_to(vals, (num_inp, row_len)).copy()
    elif "_reverse" in name:
        base = (num_inp - 1 - np.arange(num_inp, dtype=np.int64)).reshape(-1, 1)
        vals = base + col
    else:
        # Default: 3 distinct rows repeated across slices -> deterministic duplicates.
        base = (np.arange(num_inp, dtype=np.int64) % 3).reshape(-1, 1)
        vals = base + col

    if array.dtype == np.bool_:
        vals = (vals % 2).astype(np.bool_)
    else:
        vals = vals.astype(array.dtype)
    target = np.moveaxis(array, dim, 0)
    target[...] = vals.reshape((num_inp,) + tail_shape)
    return [x]


class UniqueDimKernelSpec:
    golden = staticmethod(unique_dim_golden)
    customize_inputs = staticmethod(unique_dim_input)
    tolerance = {
        dtype: {"standard": "binary_equal"}
        for dtype in (
            "bool",
            "float16",
            "bfloat16",
            "float32",
            "float64",
            "int8",
            "int16",
            "int32",
            "int64",
            "uint8",
            "uint16",
            "uint32",
            "uint64",
        )
    }
