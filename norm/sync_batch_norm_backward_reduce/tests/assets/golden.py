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

通路：kernel、aclnnBatchNormReduceBackward、torch.batch_norm_backward_reduce（e2e）。
dtype：FLOAT16 / BF16 / FLOAT。
"""

import numpy
import torch

__spec__ = {
    "sync_batch_norm_backward_reduce": "ReduceKernelSpec",
    "SyncBatchNormBackwardReduce": "ReduceKernelSpec",
    "aclnnBatchNormReduceBackward": "AclnnReduceTestSpec",
    "torch.batch_norm_backward_reduce": "TorchBatchNormBackwardReduceSpec",
}

__golden__ = {
    "kernel": {"sync_batch_norm_backward_reduce": "reduce_golden"},
    "e2e": {
        "torch.batch_norm_backward_reduce": "batch_norm_backward_reduce_e2e_golden"
    },
}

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
            _first_dtype_name(declared[0])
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


def _reduce_backward_stats(grad_out, input, mean, invstd):
    """从原始 grad_out / input 归约出 4 个量（float32 域）。

    顺序：sumDy, sumDyXmu, gradWeight, gradBias。BN 通道维是 dim=1，归约掉
    除通道外的所有维；1D 输入不归约。
    """
    g = _as_torch(grad_out).to(torch.float32)
    x = _as_torch(input).to(torch.float32)
    m = _as_torch(mean).to(torch.float32)
    v = _as_torch(invstd).to(torch.float32)

    dims = tuple(d for d in range(g.dim()) if d != 1) if g.dim() >= 2 else None
    sum_dy = g.sum(dim=dims)
    sum_dy_xmu = (g * x).sum(dim=dims) - m * sum_dy
    return [sum_dy, sum_dy_xmu, sum_dy_xmu * v, sum_dy]


def _flag_bool(value):
    """把 input_g / weight_g / bias_g 布尔标量统一成 bool。"""
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes")
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (ValueError, TypeError):
            pass
    try:
        return bool(value)
    except (ValueError, TypeError):
        return False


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
        # aclnn 的 4 个输出张量可能部分为 None（如 biasG=False 时 gradBias 缺省），
        # 按输出槽位对齐返回（缺失位 None），且各输出按自身声明的 dtype 舍入。
        candidates = _reduce_backward_stats(gradOut, input, mean, invstd)
        present = {i for i in range(4) if 8 + i < len(a) and a[8 + i] is not None}
        results = []
        for i in range(4):
            if i not in present:
                results.append(None)
                continue
            out_t = a[8 + i]
            out_dt = (
                out_t.dtype
                if isinstance(out_t, torch.Tensor)
                else _resolve_out_dtype(kwargs, None)
            )
            results.append(_cast_result(candidates[i], out_dt))
        return results

    third_party = {"torch": ThirdPartyImpl}
    tolerance = ReduceKernelSpec.tolerance


def batch_norm_backward_reduce_e2e_golden(
    grad_out, input, mean, invstd, weight, input_g, weight_g, bias_g, **kwargs
):
    """torch.batch_norm_backward_reduce e2e golden，返回 4 输出
    (sum_dy, sum_dy_xmu, grad_weight, grad_bias)。

    接口签名（op_plugin/torch）：
        batch_norm_backward_reduce(Tensor grad_out, Tensor input, Tensor mean,
            Tensor invstd, Tensor? weight, bool input_g, bool weight_g,
            bool bias_g) -> (Tensor, Tensor, Tensor, Tensor)
    该层从原始 grad_out / input 自行归约（float32 域）：
        sumDy      = Σ grad_out
        sumDyXmu   = Σ grad_out·input − mean·Σ grad_out
        gradWeight = sumDyXmu · invstd
        gradBias   = sumDy
    weight 仅做 dtype/format/shape 校验，不参与计算。input_g / weight_g / bias_g
    控制对应输出是否有效：input_g → sumDy/sumDyXmu，weight_g → gradWeight，
    bias_g → gradBias；缺省（False）时该输出为未定义（None）。
    """
    ig = _flag_bool(input_g)
    wg = _flag_bool(weight_g)
    bg = _flag_bool(bias_g)
    flags = [ig, ig, wg, bg]

    stats = _reduce_backward_stats(grad_out, input, mean, invstd)
    # 输出 dtype 与 op_plugin 实现对齐：input(self) 与 mean 均为 fp16 时输出 fp16，
    # 否则输出 fp32。用 CSV 声明的 tensor_dtypes（而非运行时张量 dtype）判断，
    # 保证 golden 升精度（Promote）时仍得到与设备一致的输出 dtype。
    declared = kwargs.get("tensor_dtypes")
    if isinstance(declared, (list, tuple)) and len(declared) > 2:
        input_dtype = _first_dtype_name(declared[1])
        mean_dtype = _first_dtype_name(declared[2])
    else:
        x = _as_torch(input)
        m = _as_torch(mean)
        input_dtype = None if x is None else _first_dtype_name(str(x.dtype))
        mean_dtype = None if m is None else _first_dtype_name(str(m.dtype))
    out_dtype = (
        torch.float16
        if input_dtype == "float16" and mean_dtype == "float16"
        else torch.float32
    )

    return [_cast_result(stats[i], out_dtype) if flags[i] else None for i in range(4)]


class TorchReduceThirdParty:
    """torch 三方参考（e2e 形态）：参数顺序同 torch.batch_norm_backward_reduce。"""

    def __init__(self, **kwargs):
        pass

    def __call__(
        self, grad_out, input, mean, invstd, weight, input_g, weight_g, bias_g, **kwargs
    ):
        return batch_norm_backward_reduce_e2e_golden(
            grad_out, input, mean, invstd, weight, input_g, weight_g, bias_g, **kwargs
        )


class TorchBatchNormBackwardReduceSpec:
    """torch.batch_norm_backward_reduce e2e 流程，4 输出。"""

    golden = staticmethod(batch_norm_backward_reduce_e2e_golden)
    third_party = {"torch": TorchReduceThirdParty}
    tolerance = ReduceKernelSpec.tolerance


def reduce_golden(sum_dy, sum_dy_dx_pad, mean, invert_std, **kwargs):
    """__golden__ 入口（旧加载器只做模块级属性查找）。"""
    return ReduceKernelSpec.golden(sum_dy, sum_dy_dx_pad, mean, invert_std, **kwargs)
