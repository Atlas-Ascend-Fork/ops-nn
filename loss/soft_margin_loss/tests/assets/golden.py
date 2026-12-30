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
"""SoftMarginLoss isolated golden for raw kernel, ACLNN and Torch APIs.

The reference calls torch.nn.functional.soft_margin_loss directly so that shape
validation matches PyTorch: target may broadcast to input, while a target that
would expand input raises RuntimeError and is treated as an illegal case.
"""

import numbers

import torch

__spec__ = {
    "soft_margin_loss": "SoftMarginLossKernelSpec",
    "aclnnSoftMarginLoss": "SoftMarginLossAclnnSpec",
    "torch.nn.functional.soft_margin_loss": "SoftMarginLossTorchSpec",
}

_L2 = {
    "float16": {"standard": "cross_check", "level": "L2"},
    "bfloat16": {"standard": "cross_check", "level": "L2"},
    "float32": {"standard": "cross_check", "level": "L2"},
}

_REDUCTION_INT_TO_STR = {0: "none", 1: "mean", 2: "sum"}


def _resolve_reduction(reduction):
    """Normalize GEIR strings and ACLNN integer enums to the Torch spelling."""
    if reduction is None:
        return "mean"
    if isinstance(reduction, numbers.Integral):
        value = int(reduction)
        if value not in _REDUCTION_INT_TO_STR:
            raise ValueError(f"unsupported reduction enum: {reduction}")
        return _REDUCTION_INT_TO_STR[value]
    if isinstance(reduction, str):
        value = reduction.lower()
        if value not in {"none", "mean", "sum"}:
            raise ValueError(f"unsupported reduction: {reduction}")
        return value
    try:
        return _resolve_reduction(int(reduction))
    except (TypeError, ValueError) as error:
        raise ValueError(f"unsupported reduction: {reduction}") from error


def _reduction_from_kwargs(reduction, kwargs):
    """Read attributes from both TestSpec kwargs and legacy TTK context shapes."""
    if "reduction" in kwargs:
        reduction = kwargs["reduction"]
    attributes = kwargs.get("attributes")
    if isinstance(attributes, dict) and "reduction" in attributes:
        reduction = attributes["reduction"]
    context = kwargs.get("context")
    if context is not None and hasattr(context, "scalars"):
        scalars = context.scalars
        if scalars:
            reduction = scalars[0]
    return _resolve_reduction(reduction)


def _compute(input_x, target, reduction="mean"):
    from ttk.utilities.dtypes import numpy_to_torch_tensor, torch_to_numpy_tensor

    is_torch = isinstance(input_x, torch.Tensor)
    input_tensor = input_x if is_torch else numpy_to_torch_tensor(input_x)
    target_tensor = (
        target if isinstance(target, torch.Tensor) else numpy_to_torch_tensor(target)
    )

    output_dtype = torch.promote_types(input_tensor.dtype, target_tensor.dtype)
    reduction = _resolve_reduction(reduction)
    result = torch.nn.functional.soft_margin_loss(
        input_tensor,
        target_tensor,
        reduction=reduction,
    )
    result = result.to(output_dtype)
    return result if is_torch else torch_to_numpy_tensor(result.detach().cpu())


def _pick_pair(args, kwargs):
    def _by_name(*names):
        for name in names:
            value = kwargs.get(name)
            if isinstance(value, torch.Tensor):
                return value
        return None

    input_tensor = _by_name("input_x", "self", "x")
    target_tensor = _by_name("input_y", "target", "y")
    if input_tensor is not None and target_tensor is not None:
        return input_tensor, target_tensor

    tensors = [value for value in args if isinstance(value, torch.Tensor)]
    tensors += [value for value in kwargs.values() if isinstance(value, torch.Tensor)]
    if len(tensors) < 2:
        raise TypeError(
            f"cannot locate (input, target) from kwargs={sorted(kwargs)} args={len(args)}"
        )
    return tensors[0], tensors[1]


def _reference_dtype(input_tensor, target_tensor):
    promoted = torch.promote_types(input_tensor.dtype, target_tensor.dtype)
    if promoted in (torch.float16, torch.bfloat16):
        return torch.float32
    return promoted


def soft_margin_loss_golden(self, target, reduction="mean", **kwargs):
    reduction = _reduction_from_kwargs(reduction, kwargs)
    return [_compute(self, target, reduction)]


def aclnn_soft_margin_loss_golden(
    self,
    target,
    *args,
    reduction=1,
    out=None,
    **kwargs,
):
    """Support both ``(self, target, out)`` and ``(self, target, reduction, out)``."""
    reduction = _reduction_from_kwargs(reduction, kwargs)
    for value in args:
        if isinstance(value, torch.Tensor):
            out = value
        else:
            reduction = value

    result = _compute(self, target, reduction)
    if out is not None:
        result = result.reshape(out.shape).to(out.dtype)
    return [result]


def torch_soft_margin_loss_golden(
    input, target, *args, reduction="mean", out=None, **kwargs
):
    reduction = _reduction_from_kwargs(reduction, kwargs)
    for value in args:
        if isinstance(value, torch.Tensor):
            out = value
        else:
            reduction = value
    result = _compute(input, target, reduction)
    if out is not None:
        result = result.reshape(out.shape).to(out.dtype)
    return [result]


class ThirdPartyImpl:
    """torch 三方实现：预处理全部前置到 __init__，__call__ 只调接口计算。

    __call__ 计入性能比对时间，因此 reduction 归一化等预处理一律在
    __init__ 完成；__call__ 只保留 torch 接口调用。不做任何精度提升，
    按 TTK 传入的 dtype（Promote 模式下已升精度）直接计算。
    """

    def __init__(self, *args, **kwargs):
        self.reduction = _reduction_from_kwargs(kwargs.get("reduction", "mean"), kwargs)
        self.input, self.target = _pick_pair(args, kwargs)
        self.dtype = self._result_dtype()

    def _result_dtype(self):
        return None

    def __call__(self, *args, **kwargs):
        # 输入已在 __init__ 预处理，__call__ 只保留纯计算。
        result = torch.nn.functional.soft_margin_loss(
            self.input,
            self.target,
            reduction=self.reduction,
        )
        return [result if self.dtype is None else result.to(self.dtype)]


class AclnnThirdPartyImpl(ThirdPartyImpl):
    def _result_dtype(self):
        return _reference_dtype(self.input, self.target)


class _SoftMarginLossGraph(torch.nn.Module):
    def __init__(self, reduction="mean", **kwargs):
        super().__init__()
        del kwargs
        self.reduction = _resolve_reduction(reduction)

    def forward(self, input, target, **kwargs):
        del kwargs
        return torch.nn.functional.soft_margin_loss(
            input,
            target,
            reduction=self.reduction,
        )


class SoftMarginLossKernelSpec:
    golden = staticmethod(soft_margin_loss_golden)
    third_party = {"torch": ThirdPartyImpl}
    tolerance = _L2


class SoftMarginLossAclnnSpec:
    golden = staticmethod(aclnn_soft_margin_loss_golden)
    third_party = {"torch": AclnnThirdPartyImpl}
    tolerance = _L2


class SoftMarginLossTorchSpec:
    golden = staticmethod(torch_soft_margin_loss_golden)
    third_party = {"torch": "torch.nn.functional.soft_margin_loss"}
    torch_graph = _SoftMarginLossGraph
    tolerance = _L2
