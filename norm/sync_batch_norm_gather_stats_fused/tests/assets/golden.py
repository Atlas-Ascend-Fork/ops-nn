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
"""sync_batch_norm_gather_stats_fused 算子 golden（TTK TestSpec）。

公式（float32 域；counts 为每设备计数，momentum / eps 为属性）：
    count      = Σ counts
    mean_all   = Σ (mean_i · counts_i) / count
    var_i      = 1/invstd_i² − eps
    M2         = Σ counts_i · (var_i + (mean_i − mean_all)²)
    invstd_all = 1 / sqrt(M2 / count + eps)
    running_mean_out = (1 − momentum) · running_mean + momentum · mean_all
    running_var_out  = (1 − momentum) · running_var + momentum · M2 / (count − 1)

通路：kernel。
"""

import numpy
import torch

__spec__ = {
    "sync_batch_norm_gather_stats_fused": "GatherStatsFusedKernelSpec",
    "SyncBatchNormGatherStatsFused": "GatherStatsFusedKernelSpec",
}

__golden__ = {
    "kernel": {"sync_batch_norm_gather_stats_fused": "gather_stats_fused_golden"}
}

_TORCH_DTYPE = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}
_DEFAULT_MOMENTUM = 0.01
_DEFAULT_EPS = 1e-5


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


def _as_2d_counts(value):
    """counts 归一化为 (world_size, 1) 的 float32；(N,) 视为每设备一个计数。"""
    counts = _as_torch(value).to(torch.float32)
    if counts.dim() == 1:
        counts = counts.reshape(-1, 1)
    return counts


def _as_2d_stat(value):
    """mean / invstd 归一化为 (world_size, C) 的 float32。"""
    stat = _as_torch(value).to(torch.float32)
    if stat.dim() == 1:
        stat = stat.reshape(1, -1)
    return stat


def _rowwise_accumulate(term):
    """按首维行序逐个 float32 累加，对齐 kernel 的 NlastReduceSum 求和顺序。"""
    acc = torch.zeros(term.shape[1:], dtype=term.dtype)
    for index in range(term.shape[0]):
        acc = acc + term[index]
    return acc


def _gather_stats_fused(mean, invstd, counts, running_mean, running_var, momentum, eps):
    counts = _as_2d_counts(counts)
    mean = _as_2d_stat(mean)
    invstd = _as_2d_stat(invstd)
    rm = _as_torch(running_mean).to(torch.float32)
    rv = _as_torch(running_var).to(torch.float32)

    total = counts.sum()
    # counts 和为 0 时按除零语义得到 inf/nan
    safe_total = total
    # 与 kernel Evaluate 顺序对齐（common/workspace/first-axis 路径一致）：
    #   mean_all = sum_rows((mean * counts) / countSum)
    #   var_i    = (1 / invstd)^2 - eps
    #   m2       = sum_rows(counts * (var_i + (mean - mean_all)^2))
    # 求和也与 kernel 的 NlastReduceSum 一致：按行序逐个 float32 累加。
    mean_term = mean * counts / safe_total
    mean_all = _rowwise_accumulate(mean_term)
    recip = 1.0 / invstd
    var_i = recip * recip - eps
    mean_diff = mean - mean_all
    m2 = _rowwise_accumulate(counts * (var_i + mean_diff * mean_diff))
    invstd_all = 1.0 / torch.sqrt(m2 / safe_total + eps)
    rm_out = rm * (1.0 - momentum) + mean_all * momentum
    rv_out = rv * (1.0 - momentum) + (m2 / (total - 1.0)) * momentum
    return [mean_all, invstd_all, rm_out, rv_out]


def _cast_result(result, out_dtype):
    if out_dtype is None or result.dtype == out_dtype:
        return result
    return result.to(out_dtype)


class ThirdPartyImpl:
    """float32 域等价公式实现。"""

    def __init__(self, **kwargs):
        pass

    def __call__(self, mean, invstd, counts, running_mean, running_var, **kwargs):
        out_dtype = _resolve_out_dtype(kwargs, None)
        outs = _gather_stats_fused(
            mean,
            invstd,
            counts,
            running_mean,
            running_var,
            _attr_float(kwargs, "momentum", _DEFAULT_MOMENTUM),
            _attr_float(kwargs, "eps", _DEFAULT_EPS),
        )
        return [_cast_result(o, out_dtype) for o in outs]


class GatherStatsFusedKernelSpec:
    """kernel/GEIR 流程（op_name = sync_batch_norm_gather_stats_fused）。"""

    @staticmethod
    def golden(mean, invstd, counts, running_mean, running_var, **kwargs):
        from ttk.utilities import numpy_to_torch_tensor, torch_to_numpy_tensor

        m = numpy_to_torch_tensor(mean)
        out_dtype = _resolve_out_dtype(kwargs, m.dtype)
        outs = _gather_stats_fused(
            m,
            numpy_to_torch_tensor(invstd),
            counts,
            numpy_to_torch_tensor(running_mean),
            numpy_to_torch_tensor(running_var),
            _attr_float(kwargs, "momentum", _DEFAULT_MOMENTUM),
            _attr_float(kwargs, "eps", _DEFAULT_EPS),
        )
        return [torch_to_numpy_tensor(_cast_result(o, out_dtype)) for o in outs]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "mix_tolerance"},
        "bfloat16": {"standard": "mix_tolerance"},
        "float32": {"standard": "mix_tolerance"},
    }


def gather_stats_fused_golden(
    mean, invstd, counts, running_mean, running_var, **kwargs
):
    """__golden__ 入口（旧加载器只做模块级属性查找）。"""
    return GatherStatsFusedKernelSpec.golden(
        mean, invstd, counts, running_mean, running_var, **kwargs
    )
