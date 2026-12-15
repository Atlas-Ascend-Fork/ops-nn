#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""GroupNormSwish golden：kernel/GEIR = group_norm_swish（numpy），aclnn = aclnnGroupNormSwish，
无 e2e 注册。真值为 CPU aten.native_group_norm 加 Swish。

布局：x: (N, C, ...)；gamma/beta: (C,)；mean/rstd: (N, num_groups)。
yOut 与 x 同 dtype，meanOut、rstdOut 与 gamma 同 dtype；kernel 内部按 float32 计算，
写回时转成各输出的 dtype。activate_swish 为 True 时，对组归一化的结果继续做 Swish。"""

import numpy as np
import torch

try:
    import ml_dtypes  # noqa: F401
except ImportError:  # pragma: no cover
    ml_dtypes = None

__spec__ = {
    "group_norm_swish": "GroupNormSwishSpec",
    "aclnnGroupNormSwish": "AclnnGroupNormSwishSpec",
}


def _np_to_torch(array):
    """numpy → torch CPU 张量（bf16 经 uint16 位视图无损转换）。"""
    array = np.ascontiguousarray(array)
    if ml_dtypes is not None and array.dtype == np.dtype(ml_dtypes.bfloat16):
        return torch.from_numpy(array.view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(array)


def _compute_dtype(*tensors):
    """计算精度：任一入参 fp64 则整体 fp64（Promote），否则 fp32。"""
    for tensor in tensors:
        if tensor.dtype == torch.float64:
            return torch.float64
    return torch.float32


def _torch_to_numpy(tensor, dtype_name):
    """结果 → numpy，cast 到输出 dtype。"""
    array = tensor.detach().cpu().numpy()
    return np.ascontiguousarray(array.astype(dtype_name, copy=False))


def _check_group(group):
    """num_groups 须为正整数，非法取值直接报错而不是让后续计算崩溃。"""
    group = int(group)
    if group <= 0:
        raise ValueError(f"group must be a positive integer, got {group}")
    return group


def _dtype_names(values):
    """output_dtypes → dtype 名列表；元素为 (dtype, format) 时取 dtype。"""
    return [str(v[0]) if isinstance(v, (tuple, list)) else str(v) for v in values]


_TORCH_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
}


def _dtype_from_name(name):
    """dtype 名 → torch dtype（bf16 等非 numpy 原生类型按名字映射）。"""
    return _TORCH_DTYPES[str(name).replace("torch.", "")]


def _group_norm_swish(x, gamma, beta, group, eps, activate_swish, swish_scale):
    """aten 真值：组归一化后按需做 Swish；入参须为同一计算精度，y 还原 x 的形状。"""
    n, c = x.shape[0], x.shape[1]
    hw = x.numel() // (n * c)
    y, mean, rstd = torch.ops.aten.native_group_norm(
        x.contiguous(), gamma.contiguous(), beta.contiguous(), n, c, hw, group, eps
    )
    if activate_swish:
        y = y * torch.sigmoid(swish_scale * y)
    return y.reshape(tuple(x.shape)), mean, rstd


def _cast_outputs(results, targets, defaults):
    """结果按输出张量或输出 dtype 转换；未给出时取默认 dtype。"""
    outputs = []
    for result, target, default in zip(results, targets, defaults):
        if isinstance(target, torch.dtype):
            outputs.append(result.to(target))
        else:
            outputs.append(result.to(target.dtype if target is not None else default))
    return outputs


class GroupNormSwishSpec:
    """kernel/GEIR 流程：numpy 入/出。"""

    def golden(
        x,
        gamma,
        beta,
        *,
        num_groups,
        data_format="NCHW",
        eps=1e-5,
        activate_swish=True,
        swish_scale=1.0,
        **kwargs,
    ):
        """参数跟随 group_norm_swish_def.cpp，num_groups 必选。"""
        x_raw = _np_to_torch(x)
        gamma_raw = _np_to_torch(gamma)
        beta_raw = _np_to_torch(beta)
        compute = _compute_dtype(x_raw, gamma_raw, beta_raw)
        y, mean, rstd = _group_norm_swish(
            x_raw.to(compute),
            gamma_raw.to(compute),
            beta_raw.to(compute),
            _check_group(num_groups),
            float(eps),
            bool(activate_swish),
            float(swish_scale),
        )

        out_dtypes = _dtype_names(kwargs.get("output_dtypes") or ())
        defaults = [str(x.dtype), str(gamma.dtype), str(gamma.dtype)]
        return [
            _torch_to_numpy(
                result, out_dtypes[i] if i < len(out_dtypes) else defaults[i]
            )
            for i, result in enumerate((y, mean, rstd))
        ]

    class ThirdPartyImpl:
        """torch 三方标杆：num_groups → group 适配，按 float32 计算后转回各输出的 dtype。"""

        def __init__(
            self,
            *,
            num_groups=None,
            eps=1e-5,
            activate_swish=True,
            swish_scale=1.0,
            **kwargs,
        ):
            self.group = int(num_groups) if num_groups is not None else 1
            self.eps = float(eps)
            self.activate_swish = bool(activate_swish)
            self.swish_scale = float(swish_scale)

        def __call__(self, x, gamma, beta, **kwargs):
            y, mean, rstd = _group_norm_swish(
                x.float(),
                gamma.float(),
                beta.float(),
                _check_group(self.group),
                self.eps,
                self.activate_swish,
                self.swish_scale,
            )
            return [y.to(x.dtype), mean.to(gamma.dtype), rstd.to(gamma.dtype)]

    third_party = {"torch": ThirdPartyImpl}


class AclnnGroupNormSwishSpec:
    """aclnn 流程：torch 入/出；yOut 与 x 同 dtype，meanOut、rstdOut 与 gamma 同 dtype。"""

    def golden(
        x,
        gamma,
        beta,
        numGroups,
        dataFormatOptional=None,
        eps=1e-5,
        activateSwish=True,
        swishScale=1.0,
        yOut=None,
        meanOut=None,
        rstdOut=None,
        **kwargs,
    ):
        """参数跟随 aclnnGroupNormSwishGetWorkspaceSize（不含 workspaceSize 与 executor）。"""
        compute = _compute_dtype(x, gamma, beta)
        y, mean, rstd = _group_norm_swish(
            x.to(compute),
            gamma.to(compute),
            beta.to(compute),
            _check_group(numGroups),
            float(eps),
            bool(activateSwish),
            float(swishScale),
        )
        return _cast_outputs(
            (y, mean, rstd),
            (yOut, meanOut, rstdOut),
            (x.dtype, gamma.dtype, gamma.dtype),
        )

    class ThirdPartyImpl:
        """torch 三方标杆：numGroups/eps/activateSwish/swishScale 直传。"""

        def __init__(
            self,
            *,
            numGroups=None,
            eps=1e-5,
            activateSwish=True,
            swishScale=1.0,
            output_dtypes=None,
            **kwargs,
        ):
            self.group = int(numGroups) if numGroups is not None else 1
            self.eps = float(eps)
            self.activate_swish = bool(activateSwish)
            self.swish_scale = float(swishScale)
            self.output_dtypes = (
                [_dtype_from_name(d) for d in output_dtypes] if output_dtypes else None
            )

        def __call__(self, x, gamma, beta, **kwargs):
            y, mean, rstd = _group_norm_swish(
                x.float(),
                gamma.float(),
                beta.float(),
                _check_group(self.group),
                self.eps,
                self.activate_swish,
                self.swish_scale,
            )
            return _cast_outputs(
                (y, mean, rstd), self.output_dtypes, (x.dtype, gamma.dtype, gamma.dtype)
            )

    third_party = {"torch": ThirdPartyImpl}
