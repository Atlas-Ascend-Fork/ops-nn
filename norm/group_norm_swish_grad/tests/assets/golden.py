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

"""GroupNormSwishGrad golden：kernel/GEIR = group_norm_swish_grad（numpy），aclnn = aclnnGroupNormSwishGrad，
无 e2e 注册。真值为 CPU aten.native_group_norm_backward。

布局：dy/x: (N, C, ...)；mean/rstd: (N, num_groups)；gamma/beta: (C,)。
先由 x、mean、rstd、gamma、beta 还原正向的组归一化结果，把 Swish 的导数作用到 dy 上，
再按组归一化的反向求 dx、dgamma、dbeta。三个输出均为 dy 的 dtype，未要求输出的项返回 None；
kernel 内部按 float32 计算，写回时转成输出 dtype。"""

import numpy as np
import torch

try:
    import ml_dtypes  # noqa: F401
except ImportError:  # pragma: no cover
    ml_dtypes = None

__spec__ = {
    "group_norm_swish_grad": "GroupNormSwishGradSpec",
    "aclnnGroupNormSwishGrad": "AclnnGroupNormSwishGradSpec",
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


def _group_norm_swish_grad(dy, mean, rstd, x, gamma, beta, group, swish_scale, mask):
    """aten 真值：dy 先乘上 Swish 的导数，再做组归一化的反向。

    入参须为同一计算精度；dx 还原 x 的形状，mask 为 False 的输出为 None。
    """
    n, c = x.shape[0], x.shape[1]
    hw = x.numel() // (n * c)
    x_hat = (
        (x.reshape(n, group, c // group, hw) - mean.reshape(n, group, 1, 1))
        * rstd.reshape(n, group, 1, 1)
    ).reshape(n, c, hw)
    y = x_hat * gamma.reshape(1, c, 1) + beta.reshape(1, c, 1)
    sigmoid = torch.sigmoid(swish_scale * y)
    grad = dy.reshape(n, c, hw) * sigmoid * (1.0 + swish_scale * y * (1.0 - sigmoid))
    dx, dgamma, dbeta = torch.ops.aten.native_group_norm_backward(
        grad.contiguous(),
        x.contiguous(),
        mean.contiguous(),
        rstd.contiguous(),
        gamma.contiguous(),
        n,
        c,
        hw,
        group,
        mask,
    )
    dx = dx.reshape(tuple(x.shape)) if dx is not None else None
    return dx, dgamma, dbeta


class GroupNormSwishGradSpec:
    """kernel/GEIR 流程：numpy 入/出。"""

    def golden(
        dy,
        mean,
        rstd,
        x,
        gamma,
        beta,
        *,
        num_groups,
        data_format="NCHW",
        swish_scale=1.0,
        dgamma_is_require=True,
        dbeta_is_require=True,
        **kwargs,
    ):
        """参数跟随 group_norm_swish_grad_def.cpp，num_groups 必选。"""
        mask = [True, bool(dgamma_is_require), bool(dbeta_is_require)]
        dy_raw = _np_to_torch(dy)
        mean_raw = _np_to_torch(mean)
        rstd_raw = _np_to_torch(rstd)
        x_raw = _np_to_torch(x)
        gamma_raw = _np_to_torch(gamma)
        beta_raw = _np_to_torch(beta)
        compute = _compute_dtype(dy_raw, mean_raw, rstd_raw, x_raw, gamma_raw, beta_raw)
        results = _group_norm_swish_grad(
            dy_raw.to(compute),
            mean_raw.to(compute),
            rstd_raw.to(compute),
            x_raw.to(compute),
            gamma_raw.to(compute),
            beta_raw.to(compute),
            _check_group(num_groups),
            float(swish_scale),
            mask,
        )

        out_dtypes = _dtype_names(kwargs.get("output_dtypes") or ())
        outputs = []
        for i, result in enumerate(results):
            if not mask[i]:
                outputs.append(None)
            else:
                outputs.append(
                    _torch_to_numpy(
                        result,
                        out_dtypes[i] if i < len(out_dtypes) else str(dy.dtype),
                    )
                )
        return outputs

    class ThirdPartyImpl:
        """torch 三方标杆：num_groups → group 适配，*_is_require → 掩码。"""

        def __init__(
            self,
            *,
            num_groups=None,
            swish_scale=1.0,
            dgamma_is_require=True,
            dbeta_is_require=True,
            **kwargs,
        ):
            self.group = int(num_groups) if num_groups is not None else 1
            self.swish_scale = float(swish_scale)
            self.mask = [True, bool(dgamma_is_require), bool(dbeta_is_require)]

        def __call__(self, dy, mean, rstd, x, gamma, beta, **kwargs):
            results = _group_norm_swish_grad(
                dy.float(),
                mean.float(),
                rstd.float(),
                x.float(),
                gamma.float(),
                beta.float(),
                _check_group(self.group),
                self.swish_scale,
                self.mask,
            )
            return [None if r is None else r.to(dy.dtype) for r in results]

    third_party = {"torch": ThirdPartyImpl}


class AclnnGroupNormSwishGradSpec:
    """aclnn 流程：torch 入/出；三个输出均为 dy 的 dtype。"""

    def golden(
        dy,
        mean,
        rstd,
        x,
        gamma,
        beta,
        numGroups,
        dataFormatOptional=None,
        swishScale=1.0,
        dgammaIsRequire=True,
        dbetaIsRequire=True,
        dxOut=None,
        dgammaOut=None,
        dbetaOut=None,
        **kwargs,
    ):
        """参数跟随 aclnnGroupNormSwishGradGetWorkspaceSize（不含 workspaceSize 与 executor）。"""
        mask = [True, bool(dgammaIsRequire), bool(dbetaIsRequire)]
        compute = _compute_dtype(dy, mean, rstd, x, gamma, beta)
        results = _group_norm_swish_grad(
            dy.to(compute),
            mean.to(compute),
            rstd.to(compute),
            x.to(compute),
            gamma.to(compute),
            beta.to(compute),
            _check_group(numGroups),
            float(swishScale),
            mask,
        )
        targets = (dxOut, dgammaOut, dbetaOut)
        outputs = []
        for i, result in enumerate(results):
            if not mask[i]:
                outputs.append(None)
            else:
                outputs.append(
                    result.to(targets[i].dtype if targets[i] is not None else dy.dtype)
                )
        return outputs

    class ThirdPartyImpl:
        """torch 三方标杆：numGroups/swishScale/*IsRequire 直传。"""

        def __init__(
            self,
            *,
            numGroups=None,
            swishScale=1.0,
            dgammaIsRequire=True,
            dbetaIsRequire=True,
            output_dtypes=None,
            **kwargs,
        ):
            self.group = int(numGroups) if numGroups is not None else 1
            self.swish_scale = float(swishScale)
            self.mask = [True, bool(dgammaIsRequire), bool(dbetaIsRequire)]
            self.output_dtypes = (
                [_dtype_from_name(d) for d in output_dtypes] if output_dtypes else None
            )

        def __call__(self, dy, mean, rstd, x, gamma, beta, **kwargs):
            results = _group_norm_swish_grad(
                dy.float(),
                mean.float(),
                rstd.float(),
                x.float(),
                gamma.float(),
                beta.float(),
                _check_group(self.group),
                self.swish_scale,
                self.mask,
            )
            outputs = []
            for i, result in enumerate(results):
                if result is None:
                    outputs.append(None)
                elif self.output_dtypes:
                    outputs.append(result.to(self.output_dtypes[i]))
                else:
                    outputs.append(result.to(dy.dtype))
            return outputs

    third_party = {"torch": ThirdPartyImpl}
