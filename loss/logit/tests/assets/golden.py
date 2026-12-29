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

import numpy as np
import torch

__spec__ = {
    "logit": "LogitKernelSpec",
    "Logit": "LogitKernelSpec",
    "aclnnLogit": "LogitAclnnSpec",
    "torch.logit": "LogitTorchE2ESpec",
    "torch.special.logit": "LogitTorchE2ESpec",
}

__golden__ = {
    "kernel": {"logit": "logit_golden"},
    "aclnn": {"aclnnLogit": "aclnn_logit_golden"},
    "e2e": {
        "torch.logit": "logit_torch_e2e_golden",
        "torch.special.logit": "logit_torch_e2e_golden",
    },
}

_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
}


def _bf16_dtype():
    from ml_dtypes import bfloat16

    return np.dtype(bfloat16)


def _array_to_numpy(x):
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, "detach"):
        tensor = x.detach().cpu().contiguous()
        if tensor.dtype == torch.bfloat16:
            return tensor.view(torch.int16).numpy().view(_bf16_dtype())
        return tensor.numpy()
    return np.asarray(x)


def _as_torch(x):
    if isinstance(x, torch.Tensor):
        return x
    arr = np.ascontiguousarray(_array_to_numpy(x))
    if arr.dtype.name == "bfloat16":
        return torch.from_numpy(arr.view(np.int16)).view(torch.bfloat16)
    return torch.from_numpy(arr)


def _numpy_to_torch(arr, torch_dtype=None):
    arr = np.ascontiguousarray(arr)
    if arr.dtype.name == "bfloat16":
        tensor = torch.from_numpy(arr.view(np.int16)).view(torch.bfloat16)
    else:
        tensor = torch.from_numpy(arr)
    if torch_dtype is not None and tensor.dtype != torch_dtype:
        tensor = tensor.to(torch_dtype)
    return tensor


def _normalize_eps(eps):
    if eps is None:
        return -1.0
    if hasattr(eps, "item"):
        eps = eps.item()
    return float(eps)


def _logit_numpy(x, eps):
    arr = _array_to_numpy(x)
    src_dtype = arr.dtype
    eps_value = _normalize_eps(eps)
    compute_dtype = np.float64 if src_dtype == np.float64 else np.float32
    compute = arr.astype(compute_dtype)
    with np.errstate(divide="ignore", invalid="ignore"):
        if eps_value >= 0.0:
            eps_val = compute_dtype(eps_value)
            hi_val = compute_dtype(1.0) - eps_val
            compute = np.minimum(compute, hi_val)
            compute = np.maximum(compute, eps_val)
        result = np.log(compute / (compute_dtype(1.0) - compute))
    if src_dtype.kind == "f" or src_dtype.name == "bfloat16":
        out_dtype = src_dtype
    else:
        out_dtype = np.dtype(np.float32)
    return result.astype(out_dtype)


def _torch_out_dtype(input):
    if not isinstance(input, torch.Tensor):
        return None
    if input.dtype.is_floating_point:
        return input.dtype
    return torch.float32


class _LogitKernelThirdParty:
    def __init__(self, eps=-1.0, **kwargs):
        del kwargs
        self.eps = _normalize_eps(eps)

    def __call__(self, input=None, *args, **kwargs):
        if input is None and args:
            input = args[0]
        eps_value = _normalize_eps(kwargs.get("eps", self.eps))
        eps = None if eps_value < 0.0 else eps_value
        tensor = _as_torch(input)
        if not tensor.dtype.is_floating_point:
            tensor = tensor.to(torch.float32)
        return [torch.logit(tensor, eps=eps)]


class _LogitAclnnThirdParty:
    def __init__(self, eps=-1.0, **kwargs):
        del kwargs
        self.eps = _normalize_eps(eps)

    def __call__(self, *args, **kwargs):
        tensor = None
        for value in args:
            if isinstance(value, torch.Tensor):
                tensor = value
                break
        if tensor is None:
            for key in ("input", "self"):
                if isinstance(kwargs.get(key), torch.Tensor):
                    tensor = kwargs[key]
                    break
        if tensor is None:
            raise TypeError("Logit ACLNN third_party requires a tensor input")
        eps_value = _normalize_eps(kwargs.get("eps", self.eps))
        eps = None if eps_value < 0.0 else eps_value
        if not tensor.dtype.is_floating_point:
            tensor = tensor.to(torch.float32)
        return [torch.logit(tensor, eps=eps)]


class _LogitTorchThirdParty:
    def __init__(self, eps=None, **kwargs):
        del kwargs
        self.eps = _normalize_eps(eps)

    def __call__(self, input=None, *args, **kwargs):
        if input is None:
            for value in args:
                if isinstance(value, torch.Tensor):
                    input = value
                    break
        if input is None:
            raise TypeError("Logit torch third_party requires a tensor input")
        eps_value = _normalize_eps(kwargs.get("eps", self.eps))
        eps = None if eps_value < 0.0 else eps_value
        tensor = _as_torch(input)
        if not tensor.dtype.is_floating_point:
            tensor = tensor.to(torch.float32)
        return [torch.logit(tensor, eps=eps)]


def logit_golden(input, eps=-1.0, **kwargs):
    del kwargs
    return _logit_numpy(input, eps)


def _aclnn_logit_golden(input, eps=-1.0, out=None, **kwargs):
    del out, kwargs
    result = _logit_numpy(input, eps)
    return [_numpy_to_torch(result, _torch_out_dtype(input))]


def logit_torch_e2e_golden(input, eps=None, **kwargs):
    del kwargs
    result = _logit_numpy(input, eps)
    return [_numpy_to_torch(result, _torch_out_dtype(input))]


class LogitKernelSpec:
    golden = staticmethod(logit_golden)
    third_party = {"torch": _LogitKernelThirdParty}
    tolerance = dict(_TOLERANCE)


class LogitAclnnSpec:
    golden = staticmethod(_aclnn_logit_golden)
    third_party = {"torch": _LogitAclnnThirdParty}
    tolerance = dict(_TOLERANCE)


class LogitTorchE2ESpec:
    golden = staticmethod(logit_torch_e2e_golden)
    third_party = {"torch": _LogitTorchThirdParty}
    tolerance = dict(_TOLERANCE)


def aclnn_logit_golden(input, eps=-1.0, out=None, **kwargs):
    return _aclnn_logit_golden(input, eps, out, **kwargs)
