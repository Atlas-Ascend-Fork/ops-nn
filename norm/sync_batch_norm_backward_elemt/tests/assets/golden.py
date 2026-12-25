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
"""sync_batch_norm_backward_elemt 算子 golden（TTK TestSpec）。

语义：aclnn 层先做 mean_dy = sum_dy / counter、mean_dy_xmu = sum_dy_xmu / counter，
kernel 层直接收均值。float32 域计算，最后按输出 dtype 舍入。

公式：
    t1 = grad_output - mean_dy
    t2 = save_input - mean
    t3 = invstd * invstd
    t4 = mean_dy_xmu * t3
    t5 = t2 * t4
    t6 = t1 - t5
    t7 = invstd * weight
    grad_input = t6 * t7

通路：kernel、aclnnBatchNormElemtBackward、torch.batch_norm_backward_elemt（e2e）。
dtype：FLOAT16 / BF16 / FLOAT。
"""

import numpy
import torch

__spec__ = {
    "sync_batch_norm_backward_elemt": "ElemtKernelSpec",
    "SyncBatchNormBackwardElemt": "ElemtKernelSpec",
    "aclnnBatchNormElemtBackward": "AclnnElemtTestSpec",
    "torch.batch_norm_backward_elemt": "TorchBatchNormBackwardElemtSpec",
}

__golden__ = {
    "kernel": {"sync_batch_norm_backward_elemt": "elemt_golden"},
    "e2e": {"torch.batch_norm_backward_elemt": "batch_norm_backward_elemt_e2e_golden"},
}

_TORCH_DTYPE = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}
_HALF_DTYPES = (torch.float16, torch.bfloat16)


def _first_dtype_name(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        value = value[0]
    return str(value).lower().strip().strip("'\"() ")


def _resolve_out_dtype(kwargs, fallback=None):
    """输出 dtype：output_dtypes -> tensor_dtypes 末位 -> 回退值。"""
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


def _broadcast_channel(tensor, x, dim):
    """把通道向量按 (N, C, ...) 布局广播，与 kernel 的通道维对齐。"""
    shape = [1] * x.dim()
    if tensor.dim() == 1:
        shape[dim] = tensor.numel()
    else:
        shape = list(tensor.shape)
    return tensor.reshape(shape)


def _elemt(grad_output, save_input, mean, invstd, weight, mean_dy, mean_dy_xmu):
    """按 dag.h 的求值链在 float32 域计算 grad_input。"""
    g = _as_torch(grad_output)
    x = _as_torch(save_input)
    m = _as_torch(mean)
    v = _as_torch(invstd)
    w = _as_torch(weight)
    dy = _as_torch(mean_dy)
    dyx = _as_torch(mean_dy_xmu)

    compute = torch.float32
    g, x, m, v, dy, dyx = (t.to(compute) for t in (g, x, m, v, dy, dyx))
    if w is None:
        ch = g.shape[1] if g.dim() > 1 else g.shape[0]
        w = torch.ones(ch, dtype=compute)
    else:
        w = w.to(compute)

    # 通道维按第 1 维（NCHW）；若输入本身是 (C,) 则视为单通道
    dim = 1 if g.dim() > 1 else 0
    m_b = _broadcast_channel(m, g, dim)
    v_b = _broadcast_channel(v, g, dim)
    w_b = _broadcast_channel(w, g, dim)
    dy_b = _broadcast_channel(dy, g, dim)
    dyx_b = _broadcast_channel(dyx, g, dim)

    t1 = g - dy_b
    t2 = x - m_b
    t3 = v_b * v_b
    t4 = dyx_b * t3
    t5 = t2 * t4
    t6 = t1 - t5
    t7 = v_b * w_b
    return t6 * t7


def _cast_result(result, out_dtype):
    if out_dtype is None or result.dtype == out_dtype:
        return result
    return result.to(out_dtype)


class ThirdPartyImpl:
    """float32 域等价公式实现。"""

    def __init__(self, **kwargs):
        pass

    def __call__(
        self,
        grad_output,
        save_input,
        mean,
        invstd,
        weight,
        mean_dy,
        mean_dy_xmu,
        **kwargs,
    ):
        out_dtype = _resolve_out_dtype(kwargs, None)
        return [
            _cast_result(
                _elemt(
                    grad_output, save_input, mean, invstd, weight, mean_dy, mean_dy_xmu
                ),
                out_dtype,
            )
        ]


class ElemtKernelSpec:
    """kernel/GEIR 流程（op_name = sync_batch_norm_backward_elemt）。"""

    @staticmethod
    def golden(
        grad_output, save_input, mean, invstd, weight, mean_dy, mean_dy_xmu, **kwargs
    ):
        from ttk.utilities import numpy_to_torch_tensor, torch_to_numpy_tensor

        g = numpy_to_torch_tensor(grad_output)
        out_dtype = _resolve_out_dtype(kwargs, g.dtype)
        result = _elemt(
            g,
            numpy_to_torch_tensor(save_input),
            numpy_to_torch_tensor(mean),
            numpy_to_torch_tensor(invstd),
            numpy_to_torch_tensor(weight),
            numpy_to_torch_tensor(mean_dy),
            numpy_to_torch_tensor(mean_dy_xmu),
        )
        return [torch_to_numpy_tensor(_cast_result(result, out_dtype))]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "mix_tolerance"},
        "bfloat16": {"standard": "mix_tolerance"},
        "float32": {"standard": "mix_tolerance"},
    }


class AclnnElemtTestSpec:
    """aclnnBatchNormElemtBackward 流程。

    接口签名（op_api/aclnn_batch_norm_elemt_backward.cpp）：
        (gradOut, input, mean, invstd, weight, sumDy, sumDyXmu, counter, gradInput)
    该层先用 RealDiv 把 sumDy / sumDyXmu 除以 counter 得到 mean_dy / mean_dy_xmu，再调 kernel；
    因此本 golden 在 aclnn 层要**先做除法**，与 kernel 层（直接收平均值）不同。
    """

    @staticmethod
    def golden(*args, **kwargs):
        """TTK 按 aclnn 接口顺序把全部参数作为位置参数传入，这里逐位解析。"""
        a = list(args)
        gradOut, input, mean, invstd, weight, sumDy, sumDyXmu, counter = (
            a[0],
            a[1],
            a[2],
            a[3],
            a[4],
            a[5],
            a[6],
            a[7],
        )
        gradInput = a[8] if len(a) > 8 else None
        out_dtype = (
            gradInput.dtype
            if torch.is_tensor(gradInput)
            else _resolve_out_dtype(kwargs, None)
        )
        cnt = _as_torch(counter).to(torch.float32)
        cnt = cnt.sum() if cnt.numel() else torch.tensor(1.0)
        mean_dy = _as_torch(sumDy).to(torch.float32) / cnt
        mean_dy_xmu = _as_torch(sumDyXmu).to(torch.float32) / cnt
        result = _elemt(gradOut, input, mean, invstd, weight, mean_dy, mean_dy_xmu)
        return [_cast_result(result, out_dtype)]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = ElemtKernelSpec.tolerance


def _counter_total(count):
    """counter（各 device 样本数）元素求和得到总样本数。"""
    cnt = _as_torch(count)
    if cnt is None:
        return torch.tensor(1.0)
    cnt = cnt.to(torch.float32)
    return cnt.sum() if cnt.numel() else torch.tensor(1.0)


def batch_norm_backward_elemt_e2e_golden(
    grad_out, input, mean, invstd, weight, sum_dy, sum_dy_xmu, count, **kwargs
):
    """torch.batch_norm_backward_elemt e2e golden，单输出 grad_input。

    接口签名（op_plugin/torch）：
        batch_norm_backward_elemt(Tensor grad_out, Tensor input, Tensor mean,
            Tensor invstd, Tensor? weight, Tensor sum_dy, Tensor sum_dy_xmu,
            Tensor count) -> Tensor
    与 aclnn 层语义一致：sum_dy / sum_dy_xmu 为原始累加量，count 为各 device 的
    样本数（元素和即总样本数），golden 先除以总样本数得到 mean_dy / mean_dy_xmu，
    再按 elemnt 公式计算。weight 为可选参数，None 等价全 1。
    """
    x = _as_torch(input)

    total = _counter_total(count)
    dy = _as_torch(sum_dy)
    dyx = _as_torch(sum_dy_xmu)
    mean_dy = dy.to(torch.float32) / total
    mean_dy_xmu = dyx.to(torch.float32) / total

    if weight is None:
        ch = int(x.shape[1] if x.dim() > 1 else x.shape[0])
        weight = torch.ones(ch, dtype=torch.float32)

    # grad_input 的 dtype 跟随 grad_out（算子契约），不能复用 _resolve_out_dtype 的
    # tensor_dtypes[-1] 回退——本算子末位是 count（可为 float16/int32），与输出 dtype 无关。
    out_dtype = _as_torch(grad_out).dtype
    result = _elemt(grad_out, input, mean, invstd, weight, mean_dy, mean_dy_xmu)
    return [_cast_result(result, out_dtype)]


class TorchElemtThirdParty:
    """torch 三方参考（e2e 形态）：参数顺序同 torch.batch_norm_backward_elemt。"""

    def __init__(self, **kwargs):
        pass

    def __call__(
        self, grad_out, input, mean, invstd, weight, sum_dy, sum_dy_xmu, count, **kwargs
    ):
        return batch_norm_backward_elemt_e2e_golden(
            grad_out, input, mean, invstd, weight, sum_dy, sum_dy_xmu, count, **kwargs
        )


class TorchBatchNormBackwardElemtSpec:
    """torch.batch_norm_backward_elemt e2e 流程，单输出 grad_input。"""

    golden = staticmethod(batch_norm_backward_elemt_e2e_golden)
    third_party = {"torch": TorchElemtThirdParty}
    tolerance = ElemtKernelSpec.tolerance


def elemt_golden(
    grad_output, save_input, mean, invstd, weight, mean_dy, mean_dy_xmu, **kwargs
):
    """__golden__ 入口（旧加载器只做模块级属性查找）。"""
    return ElemtKernelSpec.golden(
        grad_output, save_input, mean, invstd, weight, mean_dy, mean_dy_xmu, **kwargs
    )
