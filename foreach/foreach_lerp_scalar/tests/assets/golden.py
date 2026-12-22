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
    "kernel": {"foreach_lerp_scalar": "foreach_lerp_scalar_golden"},
    "aclnn": {"aclnnForeachLerpScalar": "aclnn_foreach_lerp_scalar_golden"},
}


def foreach_lerp_scalar_golden(x1, x2, weight, **kwargs):
    """
    Golden function for foreach_lerp_scalar.
    All the parameters (names and order) follow @foreach_lerp_scalar_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Tuple of output tensors
    """
    import torch

    # 单元素 weight：任意形状（含 2-D 单元素）都取标量，避免 weight[0] 取成数组
    weight_val = weight.reshape(-1)[0] if isinstance(weight, np.ndarray) else weight

    dtype = x1[0].dtype
    dtype_str = str(dtype)

    input_pts = []
    input_pts1 = []

    for inp in x1:
        if "bfloat16" in dtype_str or "float16" in dtype_str:
            inp = inp.astype(np.float32)
        inp_pt = torch.from_numpy(inp)
        input_pts.append(inp_pt)

    for inp in x2:
        if "bfloat16" in dtype_str or "float16" in dtype_str:
            inp = inp.astype(np.float32)
        inp_pt1 = torch.from_numpy(inp)
        input_pts1.append(inp_pt1)

    weight_val = weight_val.astype(np.float32)

    result_pts = torch._foreach_lerp(input_pts, input_pts1, weight_val)

    return tuple(result_pt.numpy().astype(dtype) for result_pt in result_pts)


def aclnn_foreach_lerp_scalar_golden(x1, x2, weight, out, **kwargs):
    """
    Aclnn golden for aclnnForeachLerpScalar.
    All the parameters (name and order) follow \
        function `aclnnForeachLerpScalarGetWorkspaceSize` in @aclnn_foreach_lerp_scalar.h \
        without `workspaceSize` & `executor`.
    When all dtypes are natively supported by torch, \
        the Tensors in the parameters are all torch.Tensor. \
        Conversely, when not, the Tensors in the parameters are all numpy.ndarray.

    Args:
        kwargs: tensor_{dtypes, formats}, scalar_dtypes, short_soc_version, testcase_name

    Returns:
        Output tensors.
    """
    import torch

    dtype = x1[0].dtype
    dtype_str = str(dtype)

    input_pts = []
    input_pts1 = []
    for inp in x1:
        if "float16" in dtype_str:
            inp = inp.to(torch.float32)
        input_pts.append(inp)
    for inp in x2:
        if "float16" in dtype_str:
            inp = inp.to(torch.float32)
        input_pts1.append(inp)

    weight_val = weight.item() if hasattr(weight, "item") else weight
    if "float16" in dtype_str:
        if hasattr(weight_val, "to"):
            weight_val = (
                weight_val.to(torch.float32).item()
                if hasattr(weight_val, "item")
                else weight_val
            )

    result_pts = torch._foreach_lerp(input_pts, input_pts1, weight_val)
    return tuple(result_pt.to(dtype) for result_pt in result_pts)


# ---- 三方精度验证注册（参考库上 foreach_log1p + 长尾 skill golden 模板）----
# third_party 用【独立逐张量拼接】而非同款 _foreach_*，保证 cross_check 的 golden/三方路径相互独立。
_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
}


class _Compose:
    """third_party 独立拼接：y_i = x1_i + weight*(x2_i - x1_i)，逐张量循环。"""

    def __init__(self, **kwargs):
        pass

    def __call__(self, x1, x2, weight, **kwargs):
        import torch

        w = _e2e_scalar(weight)
        out_dtype = x1[0].dtype if torch.is_tensor(x1[0]) else None
        res = []
        for a, b in zip(x1, x2):
            y = a + (b - a) * w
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
    """E2E 通路三方：torch._foreach_lerp 形参 self/tensors1/weight（兼容 end），转调 _Compose。"""

    def __call__(self, /, *args, tensors1=None, end=None, weight=None, **kwargs):
        vals = list(args)
        x1 = vals[0] if vals else kwargs.pop("self", None)
        if x1 is None:
            x1 = kwargs.pop("x1", None)
        x2 = (
            tensors1
            if tensors1 is not None
            else (
                end
                if end is not None
                else (vals[1] if len(vals) > 1 else kwargs.get("x2"))
            )
        )
        w = (
            weight
            if weight is not None
            else (vals[2] if len(vals) > 2 else kwargs.get("weight"))
        )
        return _Compose()(x1, x2, w)


_E2E_THIRD_PARTY = {"torch": _TpE2e}


class ForeachLerpScalarKernelSpec:
    def golden(x1, x2, weight, **kwargs):
        return foreach_lerp_scalar_golden(x1, x2, weight, **kwargs)

    third_party = _THIRD_PARTY
    tolerance = _TOLERANCE


class ForeachLerpScalarAclnnSpec:
    def golden(x1, x2, weight, out=None, **kwargs):
        return aclnn_foreach_lerp_scalar_golden(x1, x2, weight, out, **kwargs)

    third_party = _THIRD_PARTY
    tolerance = _TOLERANCE


class ForeachLerpScalarTorchSpec:
    """E2E 路径 Golden（torch 接口 torch._foreach_lerp，形参 self/tensors1/weight）。"""

    def golden(self=None, tensors1=None, weight=None, end=None, **kwargs):
        import torch

        x1 = self if self is not None else kwargs.pop("x1", None)
        x2 = (
            tensors1
            if tensors1 is not None
            else (end if end is not None else kwargs.get("x2"))
        )
        wv = weight if weight is not None else kwargs.get("weight")
        return list(torch._foreach_lerp(x1, x2, _e2e_scalar(wv)))

    third_party = _E2E_THIRD_PARTY
    tolerance = _TOLERANCE


__spec__ = {
    "foreach_lerp_scalar": "ForeachLerpScalarKernelSpec",
    "ForeachLerpScalar": "ForeachLerpScalarKernelSpec",
    "aclnnForeachLerpScalar": "ForeachLerpScalarAclnnSpec",
    "torch._foreach_lerp": "ForeachLerpScalarTorchSpec",
}
