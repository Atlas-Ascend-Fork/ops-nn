#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np

__spec__ = {
    "sparse_apply_proximal_adagrad": "SparseApplyProximalAdagradKernelSpec",
    "tf.raw_ops.ResourceSparseApplyProximalAdagrad": "TfResourceSparseApplyProximalAdagradSpec",
}

# Legacy plugin registrations kept for older consumers without TestSpec support.
__golden__ = {
    "kernel": {"sparse_apply_proximal_adagrad": "sparse_apply_proximal_adagrad_golden"}
}

__input__ = {
    "kernel": {"sparse_apply_proximal_adagrad": "sparse_apply_proximal_adagrad_input"}
}


def _to_numpy(value):
    if hasattr(value, "numpy") and not isinstance(value, np.ndarray):
        return value.numpy()
    return np.asarray(value)


def sparse_apply_proximal_adagrad_input(
    var, accum, lr, l1, l2, grad, indices, **kwargs
):
    """
    Custom input generator that ensures indices are unique and accum is positive.
    Per SE doc C8: indices values must be unique, otherwise results are unpredictable.
    Per SE doc P4: accum must be > 0 (no epsilon in denominator).

    Strategy:
    - indices: unique, within [0, N) (best-effort; only valid in-range indices are deduped)
    - accum: clip to [0.1, Inf)
    - lr: ensure > 0
    - l1: clip to >= 0
    - l2: clip to >= 0
    """
    var_arr = np.asarray(var)
    accum_arr = np.asarray(accum)
    lr_arr = np.asarray(lr)
    l1_arr = np.asarray(l1)
    l2_arr = np.asarray(l2)
    indices_arr = np.asarray(indices)
    if var_arr.ndim == 0 or indices_arr.ndim != 1:
        return [var, accum, lr, l1, l2, grad, indices]
    N = var_arr.shape[0]
    M = indices_arr.shape[0]

    accum_new = np.where(
        np.isfinite(accum_arr) & (accum_arr > 0), accum_arr, accum_arr.dtype.type(2.0)
    )
    finite_lr = np.where(np.isfinite(lr_arr), lr_arr, lr_arr.dtype.type(0))
    lr_new = np.maximum(
        lr_arr, np.where(finite_lr > 0, lr_arr, lr_arr.dtype.type(1e-6))
    )
    l1_new = np.maximum(l1_arr, l1_arr.dtype.type(0.0))
    l2_new = np.maximum(l2_arr, l2_arr.dtype.type(0.0))

    # numpy < 2 returns numpy scalars for 0-d inputs of np.maximum; restore the
    # ndarray shape/dtype (TTK HBM copy accepts ndarray only).
    def _restore(value, ref):
        return np.asarray(value, dtype=ref.dtype).reshape(ref.shape)

    accum_new = _restore(accum_new, accum_arr)
    lr_new = _restore(lr_new, lr_arr)
    l1_new = _restore(l1_new, l1_arr)
    l2_new = _restore(l2_new, l2_arr)

    if M > 0 and N > 0:
        valid_mask = (indices_arr >= 0) & (indices_arr < N)
        valid_count = int(np.sum(valid_mask))

        if 0 < valid_count <= N and (
            valid_count != indices_arr.size
            or np.unique(indices_arr).size != valid_count
        ):
            unique_valid = np.random.choice(N, size=valid_count, replace=False).astype(
                indices_arr.dtype
            )
            indices_arr = indices_arr.copy()
            indices_arr[valid_mask] = unique_valid

    return [var_arr, accum_new, lr_new, l1_new, l2_new, grad, indices_arr]


def sparse_apply_proximal_adagrad_golden(
    var, accum, lr, l1, l2, grad, indices, *, use_locking=False, **kwargs
):
    """
    Golden function for sparse_apply_proximal_adagrad.

    All the parameters (names and order) follow SE doc prototype definition without outputs.
    All the input Tensors are numpy.ndarray.

    Implementation uses tf.raw_ops.ResourceSparseApplyProximalAdagrad for accuracy.
    For float16/bfloat16 inputs, computation is performed in float32 and then cast back.

    Args:
        var:     np.ndarray, shape [N, D1, D2, ...], variable to be updated
        accum:   np.ndarray, shape [N, D1, D2, ...], gradient-squared accumulator
        lr:      np.ndarray or float, scalar learning rate
        l1:      np.ndarray or float, scalar L1 regularization coefficient
        l2:      np.ndarray or float, scalar L2 regularization coefficient
        grad:    np.ndarray, shape [M, D1, D2, ...], sparse gradient
        indices: np.ndarray, shape [M], sparse indices (int32 or int64)
        use_locking: bool, whether to update using locks (default False)
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        (var_out, accum_out): tuple of numpy.ndarray, updated var and accum

    Note:
        SparseApplyProximalAdagrad denominator does NOT include epsilon.
        accum must be initialized to a positive value (e.g., 1.0) to avoid division by zero.
        OOB indices are silently filtered out (consistent with Ascend canndev behavior).
    """
    import tensorflow as tf

    var = _to_numpy(var)
    accum = _to_numpy(accum)
    lr = _to_numpy(lr)
    l1 = _to_numpy(l1)
    l2 = _to_numpy(l2)
    grad = _to_numpy(grad)
    indices = _to_numpy(indices)
    if any(arr.dtype == object for arr in (var, accum, lr, l1, l2, grad, indices)):
        raise ValueError("missing required input tensor")
    if var.ndim == 0 or accum.ndim == 0 or grad.ndim == 0 or indices.ndim != 1:
        return var.copy(), accum.copy()
    orig_dtype = var.dtype

    # 0-d scalar inputs may arrive as python floats (float64) from remote
    # serialization; normalize them to var's dtype (contract: same dtype).
    def _as_scalar(value):
        arr = _to_numpy(value)
        if arr.dtype != orig_dtype and np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(orig_dtype)
        return arr

    lr = _as_scalar(lr)
    l1 = _as_scalar(l1)
    l2 = _as_scalar(l2)

    # Check raw metadata before casts or index filtering can hide an invalid input.
    data_inputs = (var, accum, lr, l1, l2, grad)
    # Zero inner dimensions: README allows them (no update) while TF rejects them.
    # The third_party path sees pre-customize inputs (indices may repeat / be OOB),
    # which is irrelevant for a zero-inner update: it is always a no-op.
    empty_inner = (
        all(isinstance(tensor, np.ndarray) for tensor in data_inputs)
        and var.ndim > 1
        and 0 in var.shape[1:]
        and accum.shape == var.shape
        and grad.ndim == var.ndim
        and grad.shape[1:] == var.shape[1:]
        and all(tensor.dtype == orig_dtype for tensor in data_inputs)
        and all(scalar.shape in ((), (1,)) for scalar in (lr, l1, l2))
    )

    is_fp16 = str(orig_dtype) == "float16" or (
        hasattr(orig_dtype, "name") and orig_dtype.name == "float16"
    )
    is_bf16 = str(orig_dtype) == "bfloat16" or (
        hasattr(orig_dtype, "name") and orig_dtype.name == "bfloat16"
    )
    needs_upcast = is_fp16 or is_bf16
    compute_dtype = np.float32 if needs_upcast else orig_dtype

    def safe_cast(arr, target_dtype):
        if arr.dtype != target_dtype:
            return arr.astype(target_dtype)
        return arr

    var_c = safe_cast(var, compute_dtype)
    accum_c = safe_cast(accum, compute_dtype)
    lr_c = safe_cast(lr, compute_dtype)
    l1_c = safe_cast(l1, compute_dtype)
    l2_c = safe_cast(l2, compute_dtype)
    grad_c = safe_cast(grad, compute_dtype)

    # Filter OOB indices (consistent with Ascend SIMT operator behavior)
    N = var.shape[0]
    valid_mask = (indices >= 0) & (indices < N)
    if not np.all(valid_mask):
        if np.any(valid_mask):
            indices = indices[valid_mask]
            grad_c = grad_c[valid_mask]
        else:
            # All indices OOB: no updates, return original var/accum
            out_var = var.copy()
            out_accum = accum.copy()
            if needs_upcast:
                out_var = out_var.astype(orig_dtype, copy=False)
                out_accum = out_accum.astype(orig_dtype, copy=False)
            return out_var, out_accum

    if indices.size == 0:
        out_var = var.copy()
        out_accum = accum.copy()
        if needs_upcast:
            out_var = out_var.astype(orig_dtype, copy=False)
            out_accum = out_accum.astype(orig_dtype, copy=False)
        return out_var, out_accum

    # TensorFlow CPU rejects zero inner dimensions supported by this operator.
    if empty_inner:
        return var.copy(), accum.copy()

    v_var = tf.Variable(var_c, name="var")
    v_accum = tf.Variable(accum_c, name="accum")

    lr_val = lr_c.item() if hasattr(lr_c, "item") else float(lr_c)
    l1_val = l1_c.item() if hasattr(l1_c, "item") else float(l1_c)
    l2_val = l2_c.item() if hasattr(l2_c, "item") else float(l2_c)

    tf.raw_ops.ResourceSparseApplyProximalAdagrad(
        var=v_var.handle,
        accum=v_accum.handle,
        lr=lr_val,
        l1=l1_val,
        l2=l2_val,
        grad=tf.constant(grad_c),
        indices=tf.constant(indices),
        use_locking=use_locking,
    )

    out_var = v_var.read_value().numpy()
    out_accum = v_accum.read_value().numpy()

    if needs_upcast:
        out_var = out_var.astype(orig_dtype, copy=False)
        out_accum = out_accum.astype(orig_dtype, copy=False)

    return out_var, out_accum


class SparseApplyProximalAdagradKernelSpec:
    """Kernel / GEIR 流程 — golden 收到 numpy.ndarray，third_party 收到 tf.Tensor。

    参照 operator-artifacts thirdparty_golden：tolerance 使用 cross_check 三方比对。
    """

    @staticmethod
    def customize_inputs(var, accum, lr, l1, l2, grad, indices, **kwargs):
        return sparse_apply_proximal_adagrad_input(
            var, accum, lr, l1, l2, grad, indices, **kwargs
        )

    @staticmethod
    def golden(var, accum, lr, l1, l2, grad, indices, *, use_locking=False, **kwargs):
        out_var, out_accum = sparse_apply_proximal_adagrad_golden(
            var, accum, lr, l1, l2, grad, indices, use_locking=use_locking, **kwargs
        )
        return [np.asarray(out_var), np.asarray(out_accum)]

    class ThirdPartyImpl:
        def __init__(
            self,
            var,
            accum,
            lr,
            l1,
            l2,
            grad,
            indices,
            *,
            use_locking=False,
            device=None,
            **kwargs,
        ):
            self.inputs = (var, accum, lr, l1, l2, grad, indices)
            self.use_locking = use_locking
            self.device = device

        def __call__(self, **kwargs):
            out_var, out_accum = sparse_apply_proximal_adagrad_golden(
                *self.inputs, use_locking=self.use_locking
            )
            return [np.asarray(out_var), np.asarray(out_accum)]

    third_party = {"tf": ThirdPartyImpl}
    tolerance = {
        "float32": {"standard": "cross_check", "level": "L1"},
        "float16": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
    }


class TfResourceSparseApplyProximalAdagradSpec:
    """ResourceSparseApplyProximalAdagrad E2E TestSpec。"""

    # Slot of ``indices`` among the inputs (var, accum, lr, l1, l2, grad, indices).
    _INDICES_SLOT = 6

    @staticmethod
    def customize_inputs(var, accum, lr, l1, l2, grad, indices, **kwargs):
        del accum, lr, l1, l2, grad

        if indices is None or len(indices.shape) == 0:
            return None
        index_shape = tuple(int(dim) for dim in indices.shape)
        index_count = index_shape[0]
        if index_count == 0:
            return None
        row_count = int(var.shape[0]) if len(var.shape) > 0 else 0
        index_values = np.asarray(
            indices.numpy() if hasattr(indices, "numpy") else indices
        ).reshape(-1)
        if (
            index_values.size == index_count
            and np.unique(index_values).size == index_count
            and np.all((index_values >= 0) & (index_values < row_count))
        ):
            return None

        low, high = 0, row_count
        input_ranges = kwargs.get("input_ranges") or ()
        if len(input_ranges) > TfResourceSparseApplyProximalAdagradSpec._INDICES_SLOT:
            value_range = input_ranges[
                TfResourceSparseApplyProximalAdagradSpec._INDICES_SLOT
            ]
            if isinstance(value_range, (list, tuple)) and len(value_range) >= 2:
                try:
                    low = (
                        max(int(value_range[0]), 0) if value_range[0] is not None else 0
                    )
                    high = (
                        min(int(value_range[1]), row_count)
                        if value_range[1] is not None
                        else row_count
                    )
                except (TypeError, ValueError, OverflowError):
                    low, high = 0, row_count

        if max(high - low, 0) >= index_count:
            candidates = np.arange(low, high, dtype=np.int64)
        elif row_count >= index_count:
            candidates = np.arange(row_count, dtype=np.int64)
        else:
            raise ValueError(
                f"indices count ({index_count}) exceeds the row count of var ({row_count}); "
                f"unique in-range indices cannot be generated for this testcase"
            )
        index_dtype = getattr(indices.dtype, "as_numpy_dtype", None) or indices.dtype
        new_indices = np.random.choice(candidates, size=index_count, replace=False)
        new_indices = new_indices.astype(np.dtype(index_dtype)).reshape(index_shape)
        return [None, None, None, None, None, None, new_indices]

    @staticmethod
    def golden(
        var,
        accum,
        lr,
        l1,
        l2,
        grad,
        indices,
        use_locking=False,
        name=None,
        **kwargs,
    ):
        del name, kwargs
        out_var, out_accum = sparse_apply_proximal_adagrad_golden(
            var, accum, lr, l1, l2, grad, indices, use_locking=use_locking
        )
        return [np.asarray(out_var), np.asarray(out_accum)]

    class ThirdPartyImpl:
        def __init__(
            self,
            var,
            accum,
            lr,
            l1,
            l2,
            grad,
            indices,
            use_locking=False,
            name=None,
            device=None,
            **kwargs,
        ):
            del name, kwargs
            self.inputs = (var, accum, lr, l1, l2, grad, indices)
            self.use_locking = bool(use_locking)
            self.device = device or "/GPU:0"

        def __call__(self):
            out_var, out_accum = sparse_apply_proximal_adagrad_golden(
                *self.inputs, use_locking=self.use_locking
            )
            return [np.asarray(out_var), np.asarray(out_accum)]

    third_party = {"tf": ThirdPartyImpl}
    tolerance = {
        "float32": {"standard": "cross_check", "level": "L1"},
        "float16": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
    }
