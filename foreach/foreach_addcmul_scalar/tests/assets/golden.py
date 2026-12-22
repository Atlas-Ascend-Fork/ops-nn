#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import numpy as np


__golden__ = {
    "kernel": {"foreach_addcmul_scalar": "foreach_addcmul_scalar_golden"},
    "aclnn": {
        "aclnnForeachAddcmulScalar": "aclnn_foreach_addcmul_scalar_golden",
        "aclnnForeachAddcmulScalarV2": "aclnn_foreach_addcmul_scalar_golden",
    },
}


def _convert_to_float32_if_needed(tensor, dtype_str):
    if "float16" in dtype_str:
        if isinstance(tensor, np.ndarray):
            return tensor.astype(np.float32)
        else:
            import torch

            return tensor.to(torch.float32)
    return tensor


def _convert_tensor_list_to_float32_if_needed(tensor_list, dtype_str):
    import torch

    result = []
    for tensor in tensor_list:
        tensor = _convert_to_float32_if_needed(tensor, dtype_str)
        if isinstance(tensor, np.ndarray):
            result.append(torch.from_numpy(tensor))
        else:
            result.append(tensor)
    return result


def _foreach_addcmul_core(result_pts, dtype):
    import torch

    if isinstance(dtype, torch.dtype):
        return tuple(result_pt.to(dtype) for result_pt in result_pts)
    else:
        return tuple(result_pt.numpy().astype(dtype) for result_pt in result_pts)


def _process_scalar(scalar):
    import torch

    scalar_dtype = scalar.dtype
    if getattr(scalar_dtype, "__module__", None) != "torch":  # 'numpy'
        if isinstance(scalar, np.ndarray):
            if scalar_dtype.name == "bfloat16":
                scalar = torch.from_numpy(scalar.view(np.int16)).view(torch.bfloat16)
            else:
                scalar = torch.from_numpy(scalar)
        else:
            scalar = torch.tensor(scalar)

    scalar = _convert_to_float32_if_needed(scalar, str(scalar_dtype))
    return scalar.item()


def _foreach_addcmul_impl(x1, x2, x3, scalar, dtype_str):
    import torch

    input_pts = _convert_tensor_list_to_float32_if_needed(x1, dtype_str)
    input_pts1 = _convert_tensor_list_to_float32_if_needed(x2, dtype_str)
    input_pts2 = _convert_tensor_list_to_float32_if_needed(x3, dtype_str)

    scalar_val = _process_scalar(scalar)

    result_pts = torch._foreach_addcmul(input_pts, input_pts1, input_pts2, scalar_val)

    dtype = x1[0].dtype
    return _foreach_addcmul_core(result_pts, dtype)


def foreach_addcmul_scalar_golden(x1, x2, x3, scalar, **kwargs):
    """
    Golden function for foreach_addcmul_scalar.
    All the parameters (names and order) follow @foreach_addcmul_scalar_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        x1, x2, x3: Input tensor lists (numpy.ndarray)
        scalar: Scalar value (numpy.ndarray)
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Tuple of output tensors (numpy.ndarray)
    """
    dtype_str = str(x1[0].dtype)
    scalar_val = scalar.reshape(-1)[0] if isinstance(scalar, np.ndarray) else scalar

    if "float16" in dtype_str:
        scalar_val = scalar_val.astype(np.float32)

    return _foreach_addcmul_impl(x1, x2, x3, scalar_val, dtype_str)


def aclnn_foreach_addcmul_scalar_golden(x1, x2, x3, scalar, out, **kwargs):
    """
    Aclnn golden for aclnnForeachAddcmulScalar and aclnnForeachAddcmulScalarV2.
    All the parameters (name & order) follow \
        function `aclnnForeachAddcmulScalarV2GetWorkspaceSize` in @aclnn_foreach_addcmul_scalar_v2.h \
        without `workspaceSize` & `executor`.
    When all dtypes are natively supported by torch, \
        the Tensors in the parameters are all torch.Tensor. \
        Conversely, when not, the Tensors in the parameters are all numpy.ndarray.

    Args:
        x1: First input tensor list
        x2: Second input tensor list
        x3: Third input tensor list
        scalar: Scalar value (for V1: torch.Tensor with shape [1]; for V2: scalar attribute)
        out: Output tensor list (placeholder, not used)
        **kwargs: tensor_{dtypes, formats}, scalar_dtypes, short_soc_version, testcase_name

    Returns:
        Output tensors.
    """
    dtype_str = str(x1[0].dtype)

    return _foreach_addcmul_impl(x1, x2, x3, scalar, dtype_str)


# ---- 三方精度验证注册（参考库上 foreach_log1p + 长尾 skill golden 模板）----
# golden() 委托既有函数（竞品接口 torch._foreach_addcmul）；
# third_party 用【独立逐张量拼接】而非同款 _foreach_*，保证 cross_check 的 golden/三方路径相互独立。
_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
}


class _Compose:
    """third_party 独立拼接：y_i = x1_i + scalar*(x2_i*x3_i)（分步，避免 FMA），逐张量循环。"""

    def __init__(self, **kwargs):
        pass

    def __call__(self, x1, x2, x3, scalar, **kwargs):
        import torch

        s = scalar.item() if torch.is_tensor(scalar) else scalar
        out_dtype = x1[0].dtype if torch.is_tensor(x1[0]) else None
        res = []
        for a, b, c in zip(x1, x2, x3):
            y = a + (b * c) * s
            res.append(y.to(out_dtype) if out_dtype is not None else y)
        return res


_THIRD_PARTY = {"torch": _Compose}


def _e2e_scalar(v):
    if v is None:
        return None
    try:
        import torch

        if torch.is_tensor(v):
            return v.reshape(-1)[0].item()
    except Exception:
        pass
    try:
        import numpy as _np

        if isinstance(v, _np.ndarray):
            return _np.asarray(v).reshape(-1)[0].item()
    except Exception:
        pass
    if hasattr(v, "item"):
        return v.item()
    return v


class _TpE2e:
    """E2E 通路三方：torch._foreach_addcmul 形参 self/tensor1/tensor2/value，转调 _Compose。"""

    def __call__(self, /, *args, tensor1=None, tensor2=None, value=None, **kwargs):
        vals = list(args)
        x1 = vals[0] if vals else kwargs.pop("self", None)
        if x1 is None:
            x1 = kwargs.pop("x1", None)
        x2 = (
            tensor1
            if tensor1 is not None
            else (vals[1] if len(vals) > 1 else kwargs.get("x2"))
        )
        x3 = (
            tensor2
            if tensor2 is not None
            else (vals[2] if len(vals) > 2 else kwargs.get("x3"))
        )
        sc = (
            value
            if value is not None
            else (vals[3] if len(vals) > 3 else kwargs.get("scalar"))
        )
        return _Compose()(x1, x2, x3, sc)


_E2E_THIRD_PARTY = {"torch": _TpE2e}


class ForeachAddcmulScalarKernelSpec:
    """Kernel/GEIR 路径 Golden（委托既有 foreach_addcmul_scalar_golden，数值不变）。"""

    def golden(x1, x2, x3, scalar, **kwargs):
        return foreach_addcmul_scalar_golden(x1, x2, x3, scalar, **kwargs)

    third_party = _THIRD_PARTY
    tolerance = _TOLERANCE


class ForeachAddcmulScalarAclnnSpec:
    """ACLNN 路径 Golden（V1/V2，委托既有 aclnn golden，数值不变）。"""

    def golden(x1, x2, x3, scalar, out=None, **kwargs):
        return aclnn_foreach_addcmul_scalar_golden(x1, x2, x3, scalar, out, **kwargs)

    third_party = _THIRD_PARTY
    tolerance = _TOLERANCE


class ForeachAddcmulScalarTorchSpec:
    """E2E 路径 Golden（torch 接口 torch._foreach_addcmul，形参 self/tensor1/tensor2/value）。"""

    def golden(self=None, tensor1=None, tensor2=None, value=None, **kwargs):
        import torch

        x1 = self if self is not None else kwargs.pop("x1", None)
        x2 = tensor1 if tensor1 is not None else kwargs.get("x2")
        x3 = tensor2 if tensor2 is not None else kwargs.get("x3")
        sc = value if value is not None else kwargs.get("scalar")
        return list(torch._foreach_addcmul(x1, x2, x3, _e2e_scalar(sc)))

    third_party = _E2E_THIRD_PARTY
    tolerance = _TOLERANCE


__spec__ = {
    "foreach_addcmul_scalar": "ForeachAddcmulScalarKernelSpec",
    "ForeachAddcmulScalar": "ForeachAddcmulScalarKernelSpec",
    "aclnnForeachAddcmulScalar": "ForeachAddcmulScalarAclnnSpec",
    "aclnnForeachAddcmulScalarV2": "ForeachAddcmulScalarAclnnSpec",
    "torch._foreach_addcmul": "ForeachAddcmulScalarTorchSpec",
}
