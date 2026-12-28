#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""
ScaledMaskedSoftmaxGradV2 golden spec for TTK.

out = (gradOutput * y - sum(gradOutput * y, dim=-1, keepdim=True) * y) * scale,
with masked positions (mask == True) filled with 0. The computation is done in
float32 and cast back to the input dtype.

aclnn pathway (`aclnnScaledMaskedSoftmaxBackward`): arguments arrive in
aclnnScaledMaskedSoftmaxBackwardGetWorkspaceSize(gradOutput, y, mask, scale,
fixTriuMask, out, ...) order. `fixTriuMask=True` is rejected with a ValueError,
mirroring the op host check (ACLNN_ERR_PARAM_INVALID, 161002).

GEIR pathway (`scaled_masked_softmax_grad_v2`): numpy arrays arrive in input
order (yGrad, y, mask); attributes come from kwargs (`scale`,
`fixed_triu_mask`).

Golden classes split __init__ (attribute parsing, validation and data
conversion) from __call__ (operator computation flow).
"""

import numpy as np
import torch

__spec__ = {
    "aclnnScaledMaskedSoftmaxBackward": "AclnnScaledMaskedSoftmaxBackwardTestSpec",
    "scaled_masked_softmax_grad_v2": "GeirScaledMaskedSoftmaxGradV2TestSpec",
}


def _to_torch(array):
    if str(array.dtype) == "bfloat16":
        return torch.from_numpy(array.view(np.int16)).view(torch.bfloat16)
    return torch.from_numpy(array)


def _from_torch(tensor):
    if tensor.dtype == torch.bfloat16:
        from ml_dtypes import bfloat16

        return tensor.view(torch.int16).numpy().view(bfloat16)
    return tensor.numpy()


def _scaled_masked_softmax_grad(grad_output, y, mask, scale):
    dtype = grad_output.dtype
    grad_f = grad_output.to(torch.float32)
    y_f = y.to(torch.float32)
    x_grad = grad_f * y_f
    tmp_sum = x_grad.sum(dim=-1, keepdim=True)
    x_grad = x_grad - tmp_sum * y_f
    x_grad = x_grad * scale
    x_grad = x_grad.masked_fill(mask, 0.0)
    if x_grad.dtype != dtype:
        x_grad = x_grad.to(dtype)
    return x_grad


class _AclnnScaledMaskedSoftmaxBackwardGolden:
    def __init__(self, scale=None, fixTriuMask=False, **kwargs):
        if bool(fixTriuMask):
            raise ValueError(
                "aclnnScaledMaskedSoftmaxBackward only supports fixTriuMask=False "
                "(op rejects true with ACLNN_ERR_PARAM_INVALID); no golden reference exists"
            )
        self.scale = 1.0 if scale is None else float(scale)

    def __call__(self, gradOutput, y, mask, **kwargs):
        return [_scaled_masked_softmax_grad(gradOutput, y, mask, self.scale)]


class _GeirScaledMaskedSoftmaxGradGolden:
    def __init__(self, yGrad, y, mask, scale=None, fixed_triu_mask=False, **kwargs):
        if bool(fixed_triu_mask):
            raise ValueError(
                "ScaledMaskedSoftmaxGradV2 only supports fixed_triu_mask=False; "
                "no golden reference exists"
            )
        self.scale = 1.0 if scale is None else float(scale)
        self.y_grad = _to_torch(yGrad)
        self.y = _to_torch(y)
        self.mask = _to_torch(mask)

    def __call__(self, **kwargs):
        return [
            _from_torch(
                _scaled_masked_softmax_grad(self.y_grad, self.y, self.mask, self.scale)
            )
        ]


class AclnnScaledMaskedSoftmaxBackwardTestSpec:
    golden = _AclnnScaledMaskedSoftmaxBackwardGolden


class GeirScaledMaskedSoftmaxGradV2TestSpec:
    golden = _GeirScaledMaskedSoftmaxGradGolden
