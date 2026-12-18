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


__golden__ = {
    "kernel": {"add_layer_norm_grad": "add_layer_norm_grad_golden"},
    "aclnn": {"aclnnAddLayerNormGrad": "aclnn_add_layer_norm_grad_golden"},
}
__spec__ = {
    "add_layer_norm_grad": "AddLayerNormGradTestSpec",
    "aclnnAddLayerNormGrad": "AddLayerNormGradAclnnSpec",
}


def add_layer_norm_grad_golden(dy, x1, x2, rstd, mean, gamma, dsum=None, **kwargs):
    """Return dx, dgamma and dbeta using the statistics saved by the forward pass."""
    output_dtypes = kwargs.get("output_dtypes") or (dy.dtype, np.float32, np.float32)
    # Match the sum precision used by the AddLayerNorm forward golden.
    sum_dtype = (
        np.float64 if max(x1.dtype.itemsize, x2.dtype.itemsize) >= 4 else np.float32
    )
    x = np.add(x1, x2, dtype=sum_dtype)
    inputs = (dy, x, rstd, mean, gamma)
    # Convert before bridging to Torch so NumPy BF16 arrays are also supported.
    tensors = [_to_torch(v) for v in inputs]
    residual = None if dsum is None else _to_torch(dsum)
    grads = _layer_norm_backward(*tensors, residual)
    return tuple(
        grad.numpy().astype(out_dtype) for grad, out_dtype in zip(grads, output_dtypes)
    )


def _to_torch(array):
    import torch

    dtype = np.float32 if array.dtype.name == "bfloat16" else array.dtype
    return torch.from_numpy(np.ascontiguousarray(array, dtype=dtype))


def _layer_norm_backward(dy, x, rstd, mean, gamma, dsum):
    import torch

    inputs = (dy, x, rstd, mean, gamma)
    dtype = (
        torch.float64
        if any(v.dtype == torch.float64 for v in inputs)
        else torch.float32
    )
    dy, x, rstd, mean, gamma = (v.to(dtype).contiguous() for v in inputs)
    dx, dgamma, dbeta = torch.ops.aten.native_layer_norm_backward(
        dy,
        x,
        list(gamma.shape),
        mean,
        rstd,
        gamma,
        torch.zeros_like(gamma),
        [True] * 3,
    )
    if dsum is not None:
        dx = dx + dsum.to(dtype)
    return dx, dgamma, dbeta


class AddLayerNormGradTorchThirdParty:
    def __call__(self, dy, x1, x2, rstd, mean, gamma, dsum=None, dsumOptional=None):
        import torch

        # CUDA uses the input dtype for parameter gradients, which must be FP32 here.
        x = x1.float() + x2.float()
        weight = gamma.float()
        dx, dgamma, dbeta = torch.ops.aten.native_layer_norm_backward(
            dy.float(),
            x,
            list(gamma.shape),
            mean,
            rstd,
            weight,
            torch.zeros_like(weight),
            [True] * 3,
        )
        residual = dsum if dsum is not None else dsumOptional
        if residual is not None:
            dx = dx + residual.float()
        return dx.to(dy.dtype), dgamma, dbeta


class AddLayerNormGradTestSpec:
    third_party = {"torch": AddLayerNormGradTorchThirdParty}
    golden = staticmethod(add_layer_norm_grad_golden)


def aclnn_add_layer_norm_grad_golden(
    dy,
    x1,
    x2,
    rstd,
    mean,
    gamma,
    dsumOptional=None,
    dxOut=None,
    dgammaOut=None,
    dbetaOut=None,
    **kwargs,
):
    """Torch reference for aclnnAddLayerNormGrad using the saved forward statistics."""
    import torch

    sum_dtype = (
        torch.float64
        if max(x1.element_size(), x2.element_size()) >= 4
        else torch.float32
    )
    x = x1.to(sum_dtype) + x2.to(sum_dtype)
    dx, dgamma, dbeta = _layer_norm_backward(dy, x, rstd, mean, gamma, dsumOptional)
    return (
        dx.to(dxOut.dtype if dxOut is not None else dy.dtype),
        dgamma.to(dgammaOut.dtype if dgammaOut is not None else torch.float32),
        dbeta.to(dbetaOut.dtype if dbetaOut is not None else torch.float32),
    )


class AddLayerNormGradAclnnSpec:
    third_party = {"torch": AddLayerNormGradTorchThirdParty}
    golden = staticmethod(aclnn_add_layer_norm_grad_golden)
