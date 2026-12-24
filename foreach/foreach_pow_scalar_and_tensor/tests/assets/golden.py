#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""foreach_pow_scalar_and_tensor Golden — 标量底数张量指数幂。

参考语义（XPU/三方 baseline）：torch _foreach_pow.ScalarAndTensor 的 XPU 快路径把
标量底数转到 opmath（bf16/half/fp32 -> float32）后计算，不先舍入到张量窄 dtype。

本算子支持的全部 dtype 均有 torch 原生 pow 实现，统一走 torch._foreach_pow：
1. golden（CPU）路径：
   - 通用场景直接调用 torch._foreach_pow(scalar, x_list)；
   - 仅对需要对齐 XPU/三方语义的场景做特殊处理：float16 / bfloat16 按 opmath 抬到
     float32 后调用 _foreach_pow 再单次舍回；int* 先将指数转为 int64 后调用标量
     底数 _foreach_pow(int(s), tensor_list)，保证标量按 int64 语义解析并回绕写回
     原 dtype；
2. third_party（三方）路径：直接以输入原 dtype 调用 torch._foreach_pow，
   不做任何精度提升。
"""

__spec__ = {
    "foreach_pow_scalar_and_tensor": "ForeachPowScalarAndTensorKernelSpec",
    "aclnnForeachPowScalarAndTensor": "AclnnForeachPowScalarAndTensorSpec",
    "torch._foreach_pow": "TorchForeachPowScalarAndTensorSpec",
}

import numpy as np
import torch
from ttk.utilities.dtypes import numpy_to_torch_tensor, torch_to_numpy_tensor

_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L0"},
    "float32": {"standard": "cross_check", "level": "L0"},
    "bfloat16": {"standard": "cross_check", "level": "L0"},
    "int8": {"standard": "binary_equal"},
    "int16": {"standard": "binary_equal"},
    "int32": {"standard": "binary_equal"},
    "int64": {"standard": "binary_equal"},
    "uint8": {"standard": "binary_equal"},
}


_OPMATH_DTYPE = {
    torch.float16: torch.float32,
    torch.bfloat16: torch.float32,
    torch.float32: torch.float32,
    torch.float64: torch.float64,
}

_INT_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)


def _to_scalar(v):
    if isinstance(v, np.ndarray):
        return v.reshape(-1)[0].item()
    if isinstance(v, torch.Tensor):
        return v.reshape(-1)[0].item()
    return v


def _as_torch_tensor(t):
    if isinstance(t, torch.Tensor):
        return t
    return numpy_to_torch_tensor(np.ascontiguousarray(t))


def _as_torch_list(x):
    """Accepts torch.Tensor or numpy.ndarray inputs (kernel vs aclnn/e2e)."""
    return [_as_torch_tensor(t) for t in x]


def _pow_native(s, x_list):
    """golden 路径：统一走 torch._foreach_pow；仅 opmath / 整型回绕场景做特殊处理。"""
    if not x_list:
        return []
    results = [None] * len(x_list)
    groups = {}
    for index, tensor in enumerate(x_list):
        groups.setdefault(tensor.dtype, []).append((index, tensor))

    for dtype, items in groups.items():
        tensors = [tensor for _, tensor in items]
        if dtype in (torch.float16, torch.bfloat16):
            om = _OPMATH_DTYPE[dtype]
            computed = torch._foreach_pow(
                float(s), [tensor.to(om) for tensor in tensors]
            )
            computed = [tensor.to(dtype) for tensor in computed]
        elif dtype in _INT_DTYPES:
            # Cast exponent tensors to int64 so torch's scalar overload sees an
            # int64 tensor dtype and keeps the full int64 scalar base semantics
            # (only exact 1/-1/0 are special; other bases give 0 for x < 0).
            computed = torch._foreach_pow(
                int(s), [tensor.to(torch.int64) for tensor in tensors]
            )
            computed = [tensor.to(dtype) for tensor in computed]
        else:
            computed = list(torch._foreach_pow(float(s), tensors))
        for (index, _), tensor in zip(items, computed):
            results[index] = tensor
    return results


def _pow_third_party(s, x_list):
    """三方标杆：torch 原生接口直接计算（原 dtype，禁止任何精度提升）。"""
    if not x_list:
        return []
    return list(torch._foreach_pow(s, x_list))


class _TorchForeachPowScalarAndTensorImpl:
    """Kernel/ACLNN 三方标杆：torch 原生 _foreach_pow（原 dtype，不做精度提升）。"""

    def __init__(self, **kwargs):
        pass

    def __call__(self, scalar, x, **kwargs):
        return _pow_third_party(_to_scalar(scalar), _as_torch_list(x))


class _TorchForeachPowScalarAndTensorE2EImpl:
    """E2E 三方标杆：torch 原生 _foreach_pow（原 dtype，不做精度提升）。"""

    def __init__(self, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        if len(args) >= 2:
            base_arg, x_arg = args[0], args[1]
        else:
            base_arg = kwargs.pop("self", kwargs.get("scalar"))
            x_arg = kwargs.pop("exponent", kwargs.get("x"))
        base = _to_scalar(base_arg)
        xs = (
            _as_torch_list(x_arg)
            if isinstance(x_arg, (list, tuple))
            else [_as_torch_tensor(x_arg)]
        )
        return _pow_third_party(base, xs)


_ACLNN_THIRD_PARTY = {"torch": _TorchForeachPowScalarAndTensorImpl}
_E2E_THIRD_PARTY = {"torch": _TorchForeachPowScalarAndTensorE2EImpl}


class ForeachPowScalarAndTensorKernelSpec:
    """Kernel 路径 — list[np.ndarray] -> list[np.ndarray]。公式: y[i]=scalar**x[i]"""

    def golden(scalar, x, **kwargs):
        s = _to_scalar(scalar)
        x_list = _as_torch_list(x)
        result = _pow_native(s, x_list)
        return [torch_to_numpy_tensor(t) for t in result]

    third_party = _ACLNN_THIRD_PARTY
    tolerance = _TOLERANCE


class AclnnForeachPowScalarAndTensorSpec:
    """ACLNN 路径 — list[torch.Tensor] -> list[torch.Tensor]。

    aclnn 签名: aclnnForeachPowScalarAndTensorGetWorkspaceSize(scalar, x, out, workspaceSize, executor)
    """

    def golden(scalar, x, out=None, **kwargs):
        s = _to_scalar(scalar)
        result = _pow_native(s, _as_torch_list(x))
        if out is not None:
            for o, r in zip(out, result):
                o.copy_(r)
            return list(out)
        return list(result)

    third_party = _ACLNN_THIRD_PARTY
    tolerance = _TOLERANCE


class TorchForeachPowScalarAndTensorSpec:
    """E2E 路径 — list[torch.Tensor] -> list[torch.Tensor]。

    torch 接口 torch._foreach_pow(self: Scalar, exponent: TensorList)，golden
    使用 _foreach_pow 并仅对 opmath / 整型回绕等特殊场景对齐 XPU/三方语义。
    """

    def golden(self=None, exponent=None, scalar=None, x=None, **kwargs):
        actual_scalar = self if self is not None else scalar
        actual_x = exponent if exponent is not None else x
        s = _to_scalar(actual_scalar)
        xs = (
            _as_torch_list(actual_x)
            if isinstance(actual_x, (list, tuple))
            else [_as_torch_tensor(actual_x)]
        )
        return _pow_native(s, xs)

    third_party = _E2E_THIRD_PARTY
    tolerance = _TOLERANCE
