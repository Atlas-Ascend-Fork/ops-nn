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
"""logit_grad golden：Kernel / GEIR / ACLNN / Torch 多通路参考实现。

公式（aclnnLogitGrad，对应 aclnnLogit 反向）：
  eps < 0:
    x < 0 或 x > 1           -> NaN
    0 <= x <= 1              -> dy / (x * (1 - x))
  eps >= 0:
    x < eps 或 x > 1 - eps   -> 0
    否则                     -> dy / (x * (1 - x))
"""

__spec__ = {
    "logit_grad": "LogitGradKernelSpec",
    "aclnnLogitGrad": "AclnnLogitGradSpec",
    "torch.ops.aten.logit_backward": "TorchLogitGradSpec",
}

import numpy as np

_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
}


def _to_torch(t):
    import torch

    if torch.is_tensor(t):
        return t
    a = np.asarray(t)
    if str(a.dtype).endswith("bfloat16"):
        import ml_dtypes  # noqa: F401

        return torch.from_numpy(np.ascontiguousarray(a).view(np.int16)).view(
            torch.bfloat16
        )
    return torch.from_numpy(np.ascontiguousarray(a))


def _to_numpy(t):
    import torch

    if not torch.is_tensor(t):
        return t
    t = t.detach().cpu().contiguous()
    if t.dtype == torch.bfloat16:
        import ml_dtypes

        return t.view(torch.int16).numpy().view(ml_dtypes.bfloat16)
    return t.numpy()


def _logit_grad_torch(x, dy, eps=-1.0):
    import torch

    x_t = _to_torch(x)
    dy_t = _to_torch(dy)
    orig_dtype = x_t.dtype
    xf = x_t.to(torch.float32)
    dyf = dy_t.to(torch.float32)
    eps_f = -1.0 if eps is None else float(eps)
    if eps_f < 0.0:
        with torch.no_grad():
            denom = xf * (1.0 - xf)
            out = dyf / denom
            out = torch.where(
                (xf < 0.0) | (xf > 1.0), torch.full_like(xf, float("nan")), out
            )
    else:
        with torch.no_grad():
            denom = xf * (1.0 - xf)
            valid = (xf >= eps_f) & (xf <= 1.0 - eps_f)
            out = torch.where(valid, dyf / denom, torch.zeros_like(xf))
    return out.to(orig_dtype)


def _logit_third_party_op(x, dy, eps=-1.0, **kwargs):
    import torch

    x_t = _to_torch(x)
    dy_t = _to_torch(dy)
    eps_f = float(eps) if eps is not None else -1.0
    eps_arg = None if eps_f < 0.0 else eps_f
    return [torch.ops.aten.logit_backward(dy_t, x_t, eps_arg)]


def _logit_torch_third_party(grad_output, self, eps=None, **kwargs):
    return _logit_third_party_op(self, grad_output, eps)


class LogitGradKernelSpec:
    """Kernel / GEIR golden：输入 numpy.ndarray，返回 numpy 输出。"""

    @staticmethod
    def golden(x, dy, eps=-1.0, **kwargs):
        res = _logit_grad_torch(x, dy, eps)
        return [_to_numpy(res)]

    third_party = {"torch": _logit_third_party_op}
    tolerance = _TOLERANCE


class AclnnLogitGradSpec:
    """aclnnLogitGrad golden：输入 CPU torch.Tensor，返回 torch 输出。"""

    @staticmethod
    def golden(x, dy, eps=-1.0, out=None, **kwargs):
        res = _logit_grad_torch(x, dy, eps)
        if out is not None:
            return [res.to(out.dtype)]
        return [res]

    third_party = {"torch": _logit_third_party_op}
    tolerance = _TOLERANCE


class TorchLogitGradSpec:
    """torch.ops.aten.logit_backward E2E golden。"""

    @staticmethod
    def golden(grad_output, self, eps=None, **kwargs):
        return [_logit_grad_torch(self, grad_output, eps)]

    third_party = {"torch": _logit_torch_third_party}
    tolerance = _TOLERANCE
