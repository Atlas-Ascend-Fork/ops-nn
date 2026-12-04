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
"""
InplaceUpdate TestSpec (golden.py)

Row-index update (pure data movement, no arithmetic):

    y = x.copy(); y[indices[i]] = v[i]   for i in [0, K)

Reference implementation: tensorflow.raw_ops.InplaceUpdate (exposed as
tf.raw_ops.InplaceUpdate), imported lazily inside the compute core.

Semantics (confirmed by the SIMT kernel op_kernel/arch35/inplace_update_simt.h):
  - Out-of-range indices (negative or >= x.shape[0]) are skipped silently:
    the kernel only writes rows inside [startRow, endRow) subset of [0, N).
    The reference API treats out-of-range indices as undefined, so the
    in-range subset is selected before the reference call.
  - Duplicate indices: the last occurrence wins (the kernel Phase-2 kIdx
    loop and the reference CPU implementation are both sequential).
  - Pure row movement without arithmetic: outputs are bit-exact.

Import discipline: tensorflow is imported inside the function that uses
it; this file may be loaded inside a process that has already
initialized a device runtime. numpy is used at module level.
"""

import numpy as np


def _tf_inplace_update(x, indices, v):
    """Reference core: tf.raw_ops.InplaceUpdate on the in-range index subset.

    The reference API updates in place and returns an alias of its input,
    so x is copied first and the caller-owned input is never modified.
    Out-of-range indices are dropped before the call (the operator skips
    them silently), and the filtered index vector is cast to int32 as
    required by the API. Framework tensors (tensorflow/torch) arriving in
    any slot are neutralized to numpy first.
    """
    import tensorflow as tf

    if hasattr(x, "numpy"):
        x = x.numpy()
    if hasattr(indices, "numpy"):
        indices = indices.numpy()
    if hasattr(v, "numpy"):
        v = v.numpy()
    x = np.array(x, copy=True)
    indices = np.asarray(indices)
    v = np.asarray(v)
    n = x.shape[0]
    valid = (indices >= 0) & (indices < n)
    i_valid = indices[valid].astype(np.int32, copy=False)
    v_valid = v[valid]
    y = tf.raw_ops.InplaceUpdate(x=x, i=i_valid, v=v_valid)
    return y.numpy()


class InplaceUpdateTestSpec:
    """One TestSpec shared by Kernel and GEIR.

    Prototype (op_host/inplace_update_def.cpp):
        x (float16/float32, ND), indices (int32, ND), v (float16/float32, ND)
        -> y (float16/float32, ND)
    """

    def golden(x, indices, v, **kwargs):
        """Reference golden: copy x, then overwrite the rows selected by indices with v.

        All the input Tensors are numpy.ndarray.
        **kwargs carries {input,output}_{dtypes,ori_shapes,formats,ori_formats},
        full_soc_version, short_soc_version, testcase_name, golden_mode.
        Returns a list with one output tensor.

        The function is pure with respect to the arrival precision: whatever
        dtype reaches the slots is the dtype used for the computation and the
        output (pure data movement is dtype-preserving, no cast is performed).
        """
        return [_tf_inplace_update(x, indices, v)]

    # Reference-ecosystem declaration: the dotted API name is resolved and
    # executed by the test framework in an isolated third-party process.
    third_party = {"tf": "tf.raw_ops.InplaceUpdate"}
    tolerance = {
        "float16": {"standard": "binary_equal"},
        "float32": {"standard": "binary_equal"},
        "bfloat16": {"standard": "binary_equal"},
        "float64": {"standard": "binary_equal"},
        "int8": {"standard": "binary_equal"},
        "int16": {"standard": "binary_equal"},
        "int32": {"standard": "binary_equal"},
        "int64": {"standard": "binary_equal"},
        "uint8": {"standard": "binary_equal"},
        "uint16": {"standard": "binary_equal"},
        "uint32": {"standard": "binary_equal"},
        "uint64": {"standard": "binary_equal"},
        "complex64": {"standard": "binary_equal"},
        "complex128": {"standard": "binary_equal"},
    }


class TfInplaceUpdateSpec:
    """TensorFlow InplaceUpdate E2E TestSpec."""

    @staticmethod
    def golden(x, i, v, name=None, **kwargs):
        return [_tf_inplace_update(x, i, v)]

    # Reference-ecosystem declaration: the dotted API name is resolved and
    # executed by the test framework in an isolated third-party process.
    third_party = {"tf": "tf.raw_ops.InplaceUpdate"}
    tolerance = {
        "float16": {"standard": "binary_equal"},
        "float32": {"standard": "binary_equal"},
        "bfloat16": {"standard": "binary_equal"},
        "float64": {"standard": "binary_equal"},
        "int8": {"standard": "binary_equal"},
        "int16": {"standard": "binary_equal"},
        "int32": {"standard": "binary_equal"},
        "int64": {"standard": "binary_equal"},
        "uint8": {"standard": "binary_equal"},
        "uint16": {"standard": "binary_equal"},
        "uint32": {"standard": "binary_equal"},
        "uint64": {"standard": "binary_equal"},
        "complex64": {"standard": "binary_equal"},
        "complex128": {"standard": "binary_equal"},
    }


__spec__ = {
    "inplace_update": "InplaceUpdateTestSpec",
    "InplaceUpdate": "InplaceUpdateTestSpec",
    "tf.raw_ops.InplaceUpdate": "TfInplaceUpdateSpec",
}
