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
"""foreach_copy golden：Kernel / GEIR / ACLNN / Torch 多通路参考实现。

功能：张量列表逐元素复制 y_i = x_i；支持输出 dtype 与输入不同的类型转换
（文档允许 float32->float16/bfloat16、float16->float32、bfloat16->float32 等组合）。
"""

__spec__ = {
    "foreach_copy": "ForeachCopyKernelSpec",
    "aclnnForeachCopy": "AclnnForeachCopySpec",
    "torch._foreach_copy_": "TorchForeachCopySpec",
}

import numpy as np

_TOLERANCE = {
    "float16": {"standard": "binary_equal"},
    "bfloat16": {"standard": "binary_equal"},
    "float32": {"standard": "binary_equal"},
    "float64": {"standard": "binary_equal"},
    "int8": {"standard": "binary_equal"},
    "uint8": {"standard": "binary_equal"},
    "int16": {"standard": "binary_equal"},
    "uint16": {"standard": "binary_equal"},
    "int32": {"standard": "binary_equal"},
    "uint32": {"standard": "binary_equal"},
    "int64": {"standard": "binary_equal"},
    "uint64": {"standard": "binary_equal"},
    "bool": {"standard": "binary_equal"},
}


def _as_list(x):
    if isinstance(x, (list, tuple)):
        return list(x)
    return [x]


def _to_torch(t):
    import torch

    if torch.is_tensor(t):
        return t
    a = np.asarray(t)
    if str(a.dtype).endswith("bfloat16"):
        import ml_dtypes  # noqa: F401

        return (
            torch.from_numpy(np.ascontiguousarray(a).view(np.int16))
            .view(torch.bfloat16)
            .reshape(a.shape)
        )
    return torch.from_numpy(np.ascontiguousarray(a)).reshape(a.shape)


def _to_numpy(t):
    import torch

    if not torch.is_tensor(t):
        return t
    t = t.detach().cpu().contiguous()
    if t.dtype == torch.bfloat16:
        import ml_dtypes

        return t.view(torch.int16).numpy().view(ml_dtypes.bfloat16)
    return t.numpy()


def _per_tensor_dtypes(od):
    if od is None:
        return None
    flat = []
    for e in od:
        if isinstance(e, (tuple, list)):
            flat.extend(e)
        else:
            flat.append(e)
    return flat


def _torch_dtype(name):
    import torch

    n = str(name).replace("torch.", "")
    alias = {
        "fp32": "float32",
        "fp16": "float16",
        "bf16": "bfloat16",
        "double": "float64",
        "bool": "bool",
    }
    n = alias.get(n, n)
    if n == "bfloat16":
        return torch.bfloat16
    return getattr(torch, n)


def _foreach_kernel_third_party(x, **kwargs):
    import torch

    xs = _as_list(x)
    out_dtypes = _per_tensor_dtypes(kwargs.get("output_dtypes"))
    srcs = [_to_torch(x) for x in xs]
    dsts = []
    for i, s in enumerate(srcs):
        dt = (
            _torch_dtype(out_dtypes[i])
            if out_dtypes is not None and i < len(out_dtypes)
            else s.dtype
        )
        dsts.append(torch.empty_like(s.to(dt)))
    if dsts:
        torch._foreach_copy_(dsts, srcs)
    return dsts


def _foreach_aclnn_third_party(x, out=None, **kwargs):
    import torch

    xs = [_to_torch(t) for t in _as_list(x)]
    outs = _as_list(out) if out is not None else []
    dsts = []
    for i, s in enumerate(xs):
        if i < len(outs) and torch.is_tensor(outs[i]):
            dsts.append(torch.zeros_like(outs[i]))
        else:
            dsts.append(torch.empty_like(s))
    if dsts:
        torch._foreach_copy_(dsts, xs)
    return dsts


def _foreach_torch_third_party(self, src, non_blocking=False, **kwargs):
    import torch

    dsts = [_to_torch(t).detach().clone() for t in _as_list(self)]
    srcs = [_to_torch(t) for t in _as_list(src)]
    if dsts:
        torch._foreach_copy_(dsts, srcs)
    return dsts


class ForeachCopyKernelSpec:
    """Kernel / GEIR golden：输入为 numpy 张量列表，返回 numpy 张量列表。"""

    @staticmethod
    def golden(x, **kwargs):
        xs = _as_list(x)
        out_dtypes = _per_tensor_dtypes(kwargs.get("output_dtypes"))
        results = []
        for i, x in enumerate(xs):
            t = _to_torch(x)
            if out_dtypes is not None and i < len(out_dtypes):
                t = t.to(_torch_dtype(out_dtypes[i]))
            results.append(_to_numpy(t.clone()))
        return results

    third_party = {"torch": _foreach_kernel_third_party}
    tolerance = _TOLERANCE


class AclnnForeachCopySpec:
    """aclnnForeachCopy golden：输入 CPU torch 张量列表，返回输出张量列表。"""

    @staticmethod
    def golden(x, out=None, **kwargs):
        import torch

        xs = _as_list(x)
        outs = _as_list(out) if out is not None else []
        results = []
        for i, t in enumerate(xs):
            if not torch.is_tensor(t):
                t = _to_torch(t)
            if i < len(outs) and torch.is_tensor(outs[i]):
                target = outs[i].dtype
                res = t.detach().clone().to(target)
            else:
                res = t.detach().clone()
            results.append(res)
        return results

    third_party = {"torch": _foreach_aclnn_third_party}
    tolerance = _TOLERANCE


class TorchForeachCopySpec:
    """torch._foreach_copy_ E2E golden：原地复制到 self 列表，不修改输入副本。"""

    @staticmethod
    def golden(self, src, non_blocking=False, **kwargs):
        import torch

        dsts = _as_list(self)
        srcs = _as_list(src)
        results = []
        for dst, s in zip(dsts, srcs):
            if not torch.is_tensor(dst):
                dst = _to_torch(dst)
            if not torch.is_tensor(s):
                s = _to_torch(s)
            res = dst.detach().clone()
            res.copy_(s.to(dst.dtype))
            results.append(res)
        return results

    third_party = {"torch": _foreach_torch_third_party}
    tolerance = _TOLERANCE
