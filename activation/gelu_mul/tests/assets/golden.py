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
"""GeluMul TestSpec: kernel/GEIR (numpy) + aclnn (torch).

通路注册:
  - Kernel / GEIR: gelu_mul / GeluMul -> GeluMulKernelSpec
  - ACLNN:         aclnnGeluMul       -> AclnnGeluMulTestSpec
"""

import numpy as np
from scipy.special import erf
import torch

try:
    import ml_dtypes  # noqa: F401
except ImportError:  # pragma: no cover
    pass

__spec__ = {
    "gelu_mul": "GeluMulKernelSpec",
    "GeluMul": "GeluMulKernelSpec",
    "aclnnGeluMul": "AclnnGeluMulTestSpec",
    "torch_npu.npu_gelu_mul": "E2eGeluMulTestSpec",
}


class GeluMulKernelSpec:
    """Kernel / GEIR 通路 — golden 收 numpy.ndarray。"""

    @staticmethod
    def golden(input_tensor, approximate="none", **kwargs):
        in_dtype = input_tensor.dtype
        need_cast = str(in_dtype) in ("float16", "bfloat16")
        x = input_tensor.astype(np.float32) if need_cast else input_tensor
        last_dim = x.shape[-1]
        if last_dim % 2 == 1:
            raise ValueError("last dim of input must be even")
        d = last_dim // 2
        x1 = x[..., :d]
        x2 = x[..., d:]
        if approximate == "tanh":
            y = (
                0.5
                * x1
                * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x1 + 0.044715 * x1**3)))
            )
        else:
            y = 0.5 * x1 * (1.0 + erf(x1 / np.sqrt(2.0)))
        y = y * x2
        if need_cast:
            y = y.astype(in_dtype, copy=False)
        return [y]


class AclnnGeluMulTestSpec:
    """ACLNN 通路 — aclnnGeluMul(input, approximateOptional, out)（torch.Tensor）。"""

    @staticmethod
    def golden(input, approximateOptional="none", out=None, **kwargs):
        x = input.float()
        d = x.shape[-1] // 2
        x1, x2 = x[..., :d], x[..., d:]
        approx = "tanh" if str(approximateOptional).lower() == "tanh" else "none"
        res = torch.nn.functional.gelu(x1, approximate=approx) * x2
        target = out.dtype if out is not None else input.dtype
        res = res.to(target)
        if out is not None:
            out.copy_(res)
            return [out]
        return [res]


class E2eGeluMulTestSpec:
    """E2E 通路 — torch_npu.npu_gelu_mul(input, approximate='none')。"""

    @staticmethod
    def golden(input, approximate="none", **kwargs):
        return AclnnGeluMulTestSpec.golden(
            input, approximateOptional=approximate, out=None
        )
