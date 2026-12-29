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

"""Modulate golden spec for TTK (kernel / GEIR / ACLNN paths).

Mathematical contract (docs/aclnnModulate.md, op_kernel/arch35/modulate_regbase.h):

    y = x * (1 + scale) + shift

scale/shift are optional:
  - both present : y = x * (1 + scale) + shift
  - scale only   : y = x * (1 + scale)
  - shift only   : y = x + shift
  - both absent  : y = x

x is (B, L, D); scale/shift are (B, 1, D) or (B, D), the latter broadcast as
(B, 1, D). All tensors share the same dtype (float16 / float32 / bfloat16)
and y has the same shape/dtype as x.

Precision contract:
  - The reference computes in float32 for fp16/bf16 inputs and rounds once to
    the output dtype; float32 inputs compute in float32; float64 inputs
    (TTK Promote for fp32 cases) compute in float64 and stay float64.
  - Under TTK golden_mode=Promote the inputs/output arrive at the promoted
    dtype (fp16/bf16 -> fp32, fp32 -> fp64); the reference computes at the
    received dtype and returns it without casting back.
  - third_party is an independent torch composition (scale + 1, multiply,
    add) mirroring the kernel arithmetic: float16 computes in float16,
    bfloat16 computes in float32 and rounds once, float32/float64 compute in
    their own dtype.

Registered keys:
  kernel / GEIR : modulate, Modulate
  aclnn         : aclnnModulate
"""

import numpy as np
import torch

try:
    from ml_dtypes import bfloat16 as _BF16
except ImportError:  # pragma: no cover
    _BF16 = None

__spec__ = {
    "modulate": "ModulateKernelSpec",
    "Modulate": "ModulateKernelSpec",
    "aclnnModulate": "AclnnModulateSpec",
}

__golden__ = {
    "kernel": {
        "modulate": "modulate_golden",
        "Modulate": "modulate_golden",
    },
    "aclnn": {
        "aclnnModulate": "aclnn_modulate_golden",
    },
}

_TOL = {
    "float32": {"standard": "cross_check", "level": "L1"},
    "float16": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
}


def _to_torch(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach()
    array = np.ascontiguousarray(value)
    if array.dtype.name == "bfloat16":
        if _BF16 is None:
            raise RuntimeError("ml_dtypes is required for bfloat16 golden input")
        return torch.from_numpy(array.view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(array)


def _to_numpy(tensor):
    tensor = tensor.detach()
    if tensor.device.type != "cpu":
        tensor = tensor.cpu()
    if tensor.dtype == torch.bfloat16:
        if _BF16 is None:
            raise RuntimeError("ml_dtypes is required for bfloat16 golden output")
        return tensor.contiguous().view(torch.uint16).numpy().view(_BF16)
    return tensor.numpy()


def _expand_optional(optional, x):
    if optional is not None and x.dim() >= 2 and optional.dim() == x.dim() - 1:
        return optional.unsqueeze(0 if x.dim() == 2 else 1)
    return optional


def _modulate_torch(x, scale=None, shift=None):
    x_t = _to_torch(x)
    scale_t = _to_torch(scale)
    shift_t = _to_torch(shift)
    out_dtype = x_t.dtype
    if (
        out_dtype == torch.float64
        or (scale_t is not None and scale_t.dtype == torch.float64)
        or (shift_t is not None and shift_t.dtype == torch.float64)
    ):
        work_dtype = torch.float64
    else:
        work_dtype = torch.float32

    x_w = x_t if x_t.dtype == work_dtype else x_t.to(work_dtype)
    if scale_t is not None:
        scale_w = scale_t if scale_t.dtype == work_dtype else scale_t.to(work_dtype)
        scale_w = _expand_optional(scale_w, x_w)
        factor = scale_w + 1
        if shift_t is not None:
            shift_w = shift_t if shift_t.dtype == work_dtype else shift_t.to(work_dtype)
            shift_w = _expand_optional(shift_w, x_w)
            result = torch.addcmul(shift_w, x_w, factor)
        else:
            result = torch.mul(x_w, factor)
    elif shift_t is not None:
        shift_w = shift_t if shift_t.dtype == work_dtype else shift_t.to(work_dtype)
        shift_w = _expand_optional(shift_w, x_w)
        result = torch.add(x_w, shift_w)
    else:
        result = x_w
    return result if result.dtype == out_dtype else result.to(out_dtype)


def _modulate_reference_torch(x, scale=None, shift=None):
    x_t = _to_torch(x)
    scale_t = _to_torch(scale)
    shift_t = _to_torch(shift)
    out_dtype = x_t.dtype
    if out_dtype == torch.float16:
        work_dtype = torch.float16
    elif out_dtype == torch.bfloat16:
        work_dtype = torch.float32
    else:
        work_dtype = out_dtype

    x_w = x_t if x_t.dtype == work_dtype else x_t.to(work_dtype)
    if scale_t is not None:
        scale_w = scale_t if scale_t.dtype == work_dtype else scale_t.to(work_dtype)
        factor = _expand_optional(scale_w, x_w) + 1
        result = torch.mul(x_w, factor)
        if shift_t is not None:
            shift_w = shift_t if shift_t.dtype == work_dtype else shift_t.to(work_dtype)
            result.add_(_expand_optional(shift_w, x_w))
    elif shift_t is not None:
        shift_w = shift_t if shift_t.dtype == work_dtype else shift_t.to(work_dtype)
        result = torch.add(x_w, _expand_optional(shift_w, x_w))
    else:
        result = x_w
    return result if result.dtype == out_dtype else result.to(out_dtype)


def modulate_golden(x, scale=None, shift=None, **kwargs):
    """Kernel / GEIR legacy entry: numpy in, numpy out."""
    del kwargs
    return [_to_numpy(_modulate_torch(x, scale, shift))]


def aclnn_modulate_golden(
    self, scaleOptional=None, shiftOptional=None, out=None, **kwargs
):
    """ACLNN legacy entry: numpy out (ignores the output slot value)."""
    del out, kwargs
    return [_to_numpy(_modulate_torch(self, scaleOptional, shiftOptional))]


def _aclnn_modulate_golden(
    self, scaleOptional=None, shiftOptional=None, out=None, **kwargs
):
    del out, kwargs
    return [_modulate_torch(self, scaleOptional, shiftOptional)]


class _ModulateKernelReference:
    """Torch third-party reference for the kernel / GEIR parameter names."""

    def __init__(self, **kwargs):
        del kwargs

    def __call__(self, x, scale=None, shift=None, **kwargs):
        del kwargs
        return [_modulate_reference_torch(x, scale, shift)]


class _ModulateAclnnReference:
    """Torch third-party reference for the aclnn parameter names."""

    def __init__(self, **kwargs):
        del kwargs

    def __call__(
        _impl, self, scaleOptional=None, shiftOptional=None, out=None, **kwargs
    ):
        del out, kwargs
        return [_modulate_reference_torch(self, scaleOptional, shiftOptional)]


class ModulateKernelSpec:
    """Kernel / GEIR TestSpec (CSV op_name: modulate / Modulate)."""

    @staticmethod
    def golden(x, scale=None, shift=None, **kwargs):
        return modulate_golden(x, scale, shift, **kwargs)

    third_party = {"torch": _ModulateKernelReference}
    tolerance = _TOL


class AclnnModulateSpec:
    """ACLNN TestSpec (CSV api_name: aclnnModulate)."""

    @staticmethod
    def golden(self, scaleOptional=None, shiftOptional=None, out=None, **kwargs):
        return _aclnn_modulate_golden(self, scaleOptional, shiftOptional, out, **kwargs)

    third_party = {"torch": _ModulateAclnnReference}
    tolerance = _TOL
