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
"""sync_bn_training_update 算子 golden（TTK TestSpec）。

公式（float32 域；momentum 默认 0.1）：
    running_mean_update = (1 - momentum) * running_mean + momentum * mean

通路：kernel。
dtype：FLOAT16 / BF16 / FLOAT。
"""

import numpy
import torch

__spec__ = {
    "sync_bn_training_update": "TrainingUpdateKernelSpec",
    "SyncBNTrainingUpdate": "TrainingUpdateKernelSpec",
}

__golden__ = {"kernel": {"sync_bn_training_update": "training_update_golden"}}

_TORCH_DTYPE = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}
_DEFAULT_MOMENTUM = 0.1


def _first_dtype_name(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        value = value[0]
    return str(value).lower().strip().strip("'\"() ")


def _resolve_out_dtype(kwargs, fallback=None):
    for key in ("output_dtypes", "output_dtype", "out_dtypes", "out_dtype"):
        name = _first_dtype_name(kwargs.get(key))
        if name in _TORCH_DTYPE:
            return _TORCH_DTYPE[name]
    declared = kwargs.get("tensor_dtypes")
    if declared:
        name = (
            _first_dtype_name(declared[-1])
            if isinstance(declared, (list, tuple))
            else _first_dtype_name(declared)
        )
        if name in _TORCH_DTYPE:
            return _TORCH_DTYPE[name]
    return fallback


def _as_torch(value):
    if value is None or isinstance(value, torch.Tensor):
        return value
    array = numpy.asarray(value)
    if array.dtype.name == "bfloat16":
        return torch.from_numpy(array.view(numpy.uint16)).view(torch.bfloat16)
    return torch.from_numpy(array)


def _attr_float(kwargs, name, default):
    value = kwargs.get(name, default)
    if isinstance(value, (list, tuple)):
        value = value[0] if value else default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _training_update(mean, running_mean, momentum):
    """running_mean_update = (1 - momentum) * running_mean + momentum * mean。"""
    m = _as_torch(mean).to(torch.float32)
    rm = _as_torch(running_mean).to(torch.float32)
    return rm * (1.0 - momentum) + m * momentum


def _cast_result(result, out_dtype):
    if out_dtype is None or result.dtype == out_dtype:
        return result
    return result.to(out_dtype)


class ThirdPartyImpl:
    """第三方参考实现。"""

    def __init__(self, **kwargs):
        pass

    def __call__(self, mean, running_mean, **kwargs):
        out_dtype = _resolve_out_dtype(kwargs, None)
        momentum = _attr_float(kwargs, "momentum", _DEFAULT_MOMENTUM)
        try:
            m = _as_torch(mean).to(torch.float32)
            rm = _as_torch(running_mean).to(torch.float32)
            batch_mean = m
            new_rm = rm * (1.0 - momentum) + batch_mean * momentum
            return [_cast_result(new_rm, out_dtype)]
        except Exception:
            return [
                _cast_result(_training_update(mean, running_mean, momentum), out_dtype)
            ]


class TrainingUpdateKernelSpec:
    """kernel/GEIR 流程（op_name = sync_bn_training_update）。"""

    @staticmethod
    def golden(mean, running_mean, **kwargs):
        from ttk.utilities import numpy_to_torch_tensor, torch_to_numpy_tensor

        m = numpy_to_torch_tensor(mean)
        out_dtype = _resolve_out_dtype(kwargs, m.dtype)
        result = _training_update(
            m,
            numpy_to_torch_tensor(running_mean),
            _attr_float(kwargs, "momentum", _DEFAULT_MOMENTUM),
        )
        return [torch_to_numpy_tensor(_cast_result(result, out_dtype))]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "mix_tolerance"},
        "bfloat16": {"standard": "mix_tolerance"},
        "float32": {"standard": "mix_tolerance"},
    }


def training_update_golden(mean, running_mean, **kwargs):
    """__golden__ 入口（旧加载器只做模块级属性查找）。"""
    return TrainingUpdateKernelSpec.golden(mean, running_mean, **kwargs)
