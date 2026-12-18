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
"""sync_batch_norm_backward_reduce 算子 golden（TTK TestSpec）。

公式（float32 域）：
    tmp        = sum_dy_dx_pad − mean · sum_dy
    sum_dy_xmu = tmp
    y          = tmp · invstd

通路：kernel、aclnnBatchNormReduceBackward。
dtype：FLOAT16 / BF16 / FLOAT。
"""

import numpy
import torch

__spec__ = {
    "sync_batch_norm_backward_reduce": "ReduceKernelSpec",
    "SyncBatchNormBackwardReduce": "ReduceKernelSpec",
    "aclnnBatchNormReduceBackward": "AclnnReduceTestSpec",
}

__golden__ = {"kernel": {"sync_batch_norm_backward_reduce": "reduce_golden"}}

_TORCH_DTYPE = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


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


def _reduce(sum_dy, sum_dy_dx_pad, mean, invert_std):
    """按 dag.h 顺序计算 (sum_dy_xmu, y)，float32 域。"""
    a = _as_torch(sum_dy).to(torch.float32)
    b = _as_torch(sum_dy_dx_pad).to(torch.float32)
    m = _as_torch(mean).to(torch.float32)
    v = _as_torch(invert_std).to(torch.float32)
    tmp = b - m * a
    return tmp, tmp * v


def _cast_result(result, out_dtype):
    if out_dtype is None or result.dtype == out_dtype:
        return result
    return result.to(out_dtype)


class ThirdPartyImpl:
    """float32 域等价公式实现。"""

    def __init__(self, **kwargs):
        pass

    def __call__(self, sum_dy, sum_dy_dx_pad, mean, invert_std, **kwargs):
        out_dtype = _resolve_out_dtype(kwargs, None)
        r0, r1 = _reduce(sum_dy, sum_dy_dx_pad, mean, invert_std)
        return [_cast_result(r0, out_dtype), _cast_result(r1, out_dtype)]


class ReduceKernelSpec:
    """kernel/GEIR 流程（op_name = sync_batch_norm_backward_reduce）。"""

    @staticmethod
    def golden(sum_dy, sum_dy_dx_pad, mean, invert_std, **kwargs):
        from ttk.utilities import numpy_to_torch_tensor, torch_to_numpy_tensor

        a = numpy_to_torch_tensor(sum_dy)
        out_dtype = _resolve_out_dtype(kwargs, a.dtype)
        r0, r1 = _reduce(
            a,
            numpy_to_torch_tensor(sum_dy_dx_pad),
            numpy_to_torch_tensor(mean),
            numpy_to_torch_tensor(invert_std),
        )
        return [
            torch_to_numpy_tensor(_cast_result(r0, out_dtype)),
            torch_to_numpy_tensor(_cast_result(r1, out_dtype)),
        ]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "mix_tolerance"},
        "bfloat16": {"standard": "mix_tolerance"},
        "float32": {"standard": "mix_tolerance"},
    }


class AclnnReduceTestSpec:
    """aclnnBatchNormReduceBackward 流程。

    接口签名（op_api/aclnn_batch_norm_backward_reduce.cpp）：
        (gradOut, input, mean, invstd, weight, inputG, weightG, biasG,
         sumDy, sumDyXmu, gradWeight, gradBias)
    该层从原始 gradOut / input 自行归约，输出 4 个量：
        sumDy      = Σ gradOut
        sumDyXmu   = Σ gradOut·input − mean·Σ gradOut
        gradWeight = sumDyXmu · invstd
        gradBias   = sumDy
    """

    @staticmethod
    def golden(*args, **kwargs):
        """TTK 按 aclnn 接口顺序把全部参数作为位置参数传入，这里逐位解析。"""
        a = list(args)
        gradOut, input, mean, invstd = a[0], a[1], a[2], a[3]
        g = _as_torch(gradOut).to(torch.float32)
        x = _as_torch(input).to(torch.float32)
        m = _as_torch(mean).to(torch.float32)
        v = _as_torch(invstd).to(torch.float32)
        # BN 的通道维是 dim=1，归约掉除通道外的所有维
        # 通道维位置按输入维度决定：4D 为 dim=1；3D 为 dim=1；2D 为 dim=1；1D 不归约
        if g.dim() >= 2:
            dims = tuple(d for d in range(g.dim()) if d != 1)
        else:
            dims = None
        sum_dy = g.sum(dim=dims)
        sum_dx = (g * x).sum(dim=dims)
        sum_dy_xmu = sum_dx - m * sum_dy
        out_dtype = _resolve_out_dtype(kwargs, None)
        # aclnn 的 4 个输出张量可能部分为 None（如 biasG=False 时 gradBias 缺省），
        # 只返回实际存在的输出，数量与 aclnn 声明一致
        candidates = [sum_dy, sum_dy_xmu, sum_dy_xmu * v, sum_dy]
        present = [i for i in range(4) if not (8 + i < len(a) and a[8 + i] is None)]
        return [_cast_result(candidates[i], out_dtype) for i in present]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = ReduceKernelSpec.tolerance


def reduce_golden(sum_dy, sum_dy_dx_pad, mean, invert_std, **kwargs):
    """__golden__ 入口（旧加载器只做模块级属性查找）。"""
    return ReduceKernelSpec.golden(sum_dy, sum_dy_dx_pad, mean, invert_std, **kwargs)
