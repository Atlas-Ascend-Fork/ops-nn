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

# Kernel / GEIR 共用算子名；ACLNN / Torch 按实际 API 名注册。
__golden__ = {
    "kernel": {"rms_norm_grad": "rms_norm_grad_golden"},
    "aclnn": {"aclnnRmsNormGrad": "aclnn_rms_norm_grad_golden"},
    "e2e": {"torch_npu.npu_rms_norm_backward": "torch_rms_norm_grad_golden"},
}

__spec__ = {
    "rms_norm_grad": "RmsNormGradSpec",
    "aclnnRmsNormGrad": "AclnnRmsNormGradSpec",
    "torch_npu.npu_rms_norm_backward": "TorchRmsNormGradSpec",
}


def _rms_norm_grad_reference(dy, x, rstd, gamma):
    """FP32 reference shared by all golden entries; inputs and outputs are torch tensors."""
    import torch

    rows = rstd.numel()
    cols = gamma.numel()
    dy_calc = dy.to(torch.float32).reshape(rows, cols)
    x_calc = x.to(torch.float32).reshape(rows, cols)
    rstd_calc = rstd.to(torch.float32).reshape(rows, 1)
    gamma_calc = gamma.to(torch.float32).reshape(1, cols)

    x_rstd = x_calc * rstd_calc
    dy_gamma = dy_calc * gamma_calc
    dgamma = (dy_calc * x_rstd).sum(0)
    dx = (dy_gamma - x_rstd * (dy_gamma * x_rstd).mean(-1, keepdim=True)) * rstd_calc
    return dx.reshape(x.shape), dgamma.reshape(gamma.shape)


def rms_norm_grad_golden(dy, x, rstd, gamma, **kwargs):
    """
    Golden function for rms_norm_grad.
    All the parameters (names and order) follow @rms_norm_grad_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    """
    import torch

    def _to_torch(arr):
        if arr.dtype.name == "bfloat16":
            return torch.from_numpy(arr.view(np.int16)).view(torch.bfloat16)
        return torch.from_numpy(arr)

    def _torch_to_np(t):
        if t.dtype == torch.bfloat16:
            return t.view(torch.int16).numpy().view(np.dtype("bfloat16"))
        return t.numpy()

    ori_dtype = x.dtype
    _np_to_torch = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
        np.int8: torch.int8,
        np.int16: torch.int16,
        np.int32: torch.int32,
    }

    dx, dgamma = _rms_norm_grad_reference(
        _to_torch(dy), _to_torch(x), torch.tensor(rstd), _to_torch(gamma)
    )

    if ori_dtype.name == "bfloat16":
        dx = _torch_to_np(dx.to(torch.bfloat16))
    else:
        dx = dx.to(_np_to_torch[ori_dtype.type]).numpy()
    return dx, dgamma.to(torch.float32).numpy()


def aclnn_rms_norm_grad_golden(
    dy, x, rstd, gamma, dx_out=None, dgamma_out=None, **kwargs
):
    """
    Aclnn golden for aclnnRmsNormGrad.
    All the parameters (name & order) follow
        function `aclnnRmsNormGradGetWorkspaceSize` in aclnn_rms_norm_grad.h
        without `workspaceSize` & `executor`.
    Inputs are torch.Tensor. Optional output placeholders are unused.

    Args:
        kwargs: tensor_{dtypes, formats}, scalar_dtypes, short_soc_version, testcase_name

    Returns:
        Output tensors.
    """
    dx, dgamma = _rms_norm_grad_reference(dy, x, rstd, gamma)
    return dx.to(x.dtype), dgamma


def torch_rms_norm_grad_golden(dy, input, gamma, rstd, **kwargs):
    """Golden for torch_npu.npu_rms_norm_backward; argument order follows that API."""
    return aclnn_rms_norm_grad_golden(dy, input, rstd, gamma)


class RmsNormGradSpec:
    # torch 无独立的 RMSNorm 反向实现，不声明 third_party（自指声明会误导 cross_check 比对）。
    golden = staticmethod(rms_norm_grad_golden)


class AclnnRmsNormGradSpec(RmsNormGradSpec):
    golden = staticmethod(aclnn_rms_norm_grad_golden)


class TorchRmsNormGradSpec(AclnnRmsNormGradSpec):
    # e2e 接口的 gamma 与 rstd 顺序和 aclnn 接口相反，golden 不能复用 aclnn 入口。
    golden = staticmethod(torch_rms_norm_grad_golden)
