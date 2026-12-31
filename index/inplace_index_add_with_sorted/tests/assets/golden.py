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
"""inplace_index_add_with_sorted golden：Kernel / GEIR 通路参考实现。

Formula: var[sorted_indices[i], ..., :] += alpha * value[pos[i], ..., :]
"""

__spec__ = {
    "inplace_index_add_with_sorted": "InplaceIndexAddWithSortedKernelSpec",
}

import numpy as np

_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
}

_LOW_PRECISION = {"fp16", "bf16", "float16", "bfloat16"}


def _to_torch(t):
    import torch

    if torch.is_tensor(t):
        return t
    a = np.asarray(t)
    if "bfloat16" in str(a.dtype):
        import ml_dtypes  # noqa: F401

        return (
            torch.from_numpy(np.ascontiguousarray(a).view(np.int16))
            .view(torch.bfloat16)
            .reshape(a.shape)
        )
    return torch.from_numpy(np.ascontiguousarray(a))


def _to_numpy(t, dtype_name):
    import torch

    t = t.detach().cpu().contiguous()
    if dtype_name in ("bf16", "bfloat16"):
        import ml_dtypes

        return t.to(torch.bfloat16).view(torch.int16).numpy().view(ml_dtypes.bfloat16)
    if dtype_name in ("fp16", "float16"):
        return t.to(torch.float16).numpy()
    return t.to(getattr(torch, dtype_name)).numpy()


def _declared_dtype(kwargs, var):
    name = None
    for seg in str(kwargs.get("testcase_name", "")).split("_"):
        if seg in {"fp16", "bf16", "float16", "bfloat16", "float32"}:
            name = seg
            break
    if name is None:
        if hasattr(var, "detach"):
            name = str(var.dtype).replace("torch.", "")
        else:
            name = str(np.asarray(var).dtype)
        if "bfloat16" in name:
            name = "bfloat16"
    return name


def _inplace_index_add_torch(
    var, value, sorted_indices, pos, alpha=None, axis=0, dtype_name=None
):
    import torch

    var_t = _to_torch(var)
    value_t = _to_torch(value)
    idx_t = _to_torch(sorted_indices).to(torch.int64)
    pos_t = _to_torch(pos).to(torch.int64)
    if dtype_name is None:
        dtype_name = _declared_dtype({}, var)
    if dtype_name in _LOW_PRECISION:
        acc_dtype = torch.float64
    else:
        acc_dtype = getattr(torch, dtype_name)
    var_acc = var_t.to(acc_dtype)
    value_acc = value_t.to(acc_dtype)
    alpha_val = (
        1.0
        if alpha is None
        else float(
            alpha.detach().cpu().item()
            if hasattr(alpha, "detach")
            else np.asarray(alpha).item()
        )
    )
    value_reordered = value_acc[pos_t] * alpha_val
    out = var_acc.clone()
    out.index_add_(int(axis), idx_t, value_reordered)
    return _to_numpy(out, dtype_name)


def _inplace_kernel_third_party(
    var, value, sorted_indices, pos, alpha=None, *, axis=0, **kwargs
):
    import torch

    dtype_name = _declared_dtype(kwargs, var)
    var_t = _to_torch(var)
    value_t = _to_torch(value)
    idx_t = _to_torch(sorted_indices).to(torch.int64)
    pos_t = _to_torch(pos).to(torch.int64)
    if dtype_name in _LOW_PRECISION:
        acc = torch.float64
    else:
        acc = getattr(torch, dtype_name)
    alpha_val = (
        1.0
        if alpha is None
        else float(
            alpha.detach().cpu().item()
            if hasattr(alpha, "detach")
            else np.asarray(alpha).item()
        )
    )
    out = var_t.to(acc).clone()
    out.index_add_(int(axis), idx_t, value_t.to(acc)[pos_t] * alpha_val)
    return [
        out.to(
            getattr(
                torch,
                "bfloat16"
                if dtype_name in ("bf16", "bfloat16")
                else "float16"
                if dtype_name in ("fp16", "float16")
                else dtype_name,
            )
        )
    ]


class InplaceIndexAddWithSortedKernelSpec:
    """Kernel / GEIR golden：输入 numpy，返回 numpy 输出。"""

    @staticmethod
    def golden(var, value, sorted_indices, pos, alpha=None, *, axis=0, **kwargs):
        dtype_name = _declared_dtype(kwargs, var)
        res = _inplace_index_add_torch(
            var, value, sorted_indices, pos, alpha, axis, dtype_name
        )
        return [res]

    third_party = {"torch": _inplace_kernel_third_party}
    tolerance = _TOLERANCE
