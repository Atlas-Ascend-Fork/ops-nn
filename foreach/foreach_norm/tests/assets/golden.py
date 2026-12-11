#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


import math
import numpy as np


__golden__ = {
    "kernel": {"foreach_norm": "foreach_norm_golden"},
    "aclnn": {"aclnnForeachNorm": "aclnn_foreach_norm_golden"},
}

# 显式 TestSpec 注册：kernel / aclnn / torch 三条通路均声明，避免依赖命名约定推导。
__spec__ = {
    "foreach_norm": "ForeachNormKernelSpec",
    "ForeachNorm": "ForeachNormKernelSpec",
    "aclnnForeachNorm": "AclnnForeachNormSpec",
    "torch._foreach_norm": "TorchForeachNormSpec",
}


def _scalar_value(scalar):
    if isinstance(scalar, np.ndarray):
        return scalar.reshape(-1)[0] if scalar.size else 0.0
    return scalar


def _norm_fp32(array, mode):
    data = np.asarray(array, dtype=np.float32)
    if data.size == 0:
        return np.float32(0.0)
    abs_data = np.abs(data)
    if mode == 1:
        return np.float32(np.sum(abs_data, dtype=np.float32))
    if math.isinf(mode):
        return np.float32(np.max(abs_data))
    square_sum = np.sum(data * data, dtype=np.float32)
    return np.float32(np.sqrt(np.float32(square_sum)))


def foreach_norm_golden(x, scalar, **kwargs):
    dtype = x[0].dtype
    scalar_val = _scalar_value(scalar)
    if math.isinf(scalar_val):
        mode = float("inf")
    elif int(scalar_val) == 1:
        mode = 1
    else:
        mode = 2
    results = []
    for inp in x:
        value = _norm_fp32(inp, mode)
        results.append(np.asarray(value, dtype=np.float32).astype(dtype))
    return tuple(results)


def aclnn_foreach_norm_golden(x, scalar, out, **kwargs):
    import torch

    dtype = x[0].dtype
    scalar_val = _scalar_value(scalar)
    if math.isinf(scalar_val):
        mode = float("inf")
    elif int(scalar_val) == 1:
        mode = 1
    else:
        mode = 2
    results = []
    for inp in x:
        if isinstance(inp, torch.Tensor):
            data = inp.detach().to(torch.float32).cpu().numpy()
        else:
            data = np.asarray(inp, dtype=np.float32)
        value = _norm_fp32(data, mode)
        results.append(
            torch.as_tensor(np.asarray(value, dtype=np.float32), dtype=dtype)
        )
    return tuple(results)


def _to_ord(scalar):
    """与 kernel 分派保持一致：int(scalar)==1 取 L1，+Inf 取 max，其余取 L2。"""
    value = _scalar_value(scalar)
    if isinstance(value, np.ndarray):
        value = value.reshape(-1)[0]
    if hasattr(value, "item"):
        value = value.item()
    value = float(value)
    if math.isinf(value):
        return float("inf")
    return 1 if int(value) == 1 else 2


def _to_torch(value):
    """numpy（含 ml_dtypes.bfloat16 / V2 原始载体）→ torch.Tensor；已是 Tensor 则原样返回。"""
    import torch

    if isinstance(value, torch.Tensor):
        return value
    array = np.ascontiguousarray(np.asarray(value))
    if array.dtype.kind == "V" and array.dtype.itemsize == 2:
        return torch.from_numpy(array.view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(array)


class _TorchForeachNormImpl:
    """TestSpec.third_party：以 torch._foreach_norm 作为跨实现参考。"""

    def __call__(self, x, scalar, **kwargs):
        del kwargs
        import torch

        return list(torch._foreach_norm([_to_torch(t) for t in x], _to_ord(scalar)))


class ForeachNormKernelSpec:
    """Kernel/GEIR 路径 — (list[np.ndarray], scalar) -> tuple[np.ndarray]。"""

    def golden(x, scalar, **kwargs):
        return foreach_norm_golden(x, scalar, **kwargs)

    third_party = {"torch": _TorchForeachNormImpl}


class AclnnForeachNormSpec:
    """ACLNN 路径 — (list[torch.Tensor], scalar, out) -> list[torch.Tensor]。"""

    def golden(x, scalar, out=None, **kwargs):
        result = aclnn_foreach_norm_golden(x, scalar, out, **kwargs)
        if out is None:
            return list(result)
        for target, value in zip(out, result):
            target.copy_(value)
        return list(out)

    third_party = {"torch": _TorchForeachNormImpl}


class TorchForeachNormSpec:
    """E2E 路径（torch._foreach_norm）— (list[torch.Tensor], scalar) -> list[torch.Tensor]。"""

    def golden(x, scalar, **kwargs):
        del kwargs
        import torch

        return list(torch._foreach_norm([_to_torch(t) for t in x], _to_ord(scalar)))

    third_party = {"torch": _TorchForeachNormImpl}
