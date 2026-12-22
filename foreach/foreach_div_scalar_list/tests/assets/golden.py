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
    "kernel": {"foreach_div_scalar_list": "foreach_div_scalar_list_golden"},
    "aclnn": {"aclnnForeachDivScalarList": "aclnn_foreach_div_scalar_list_golden"},
}


def foreach_div_scalar_list_golden(x, scalars, **kwargs):
    """
    Golden function for foreach_div_scalar_list.
    All the parameters (names and order) follow @foreach_div_scalar_list_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Tuple of output tensors
    """
    import torch

    dtype = x[0].dtype
    dtype_str = str(dtype)

    input_pts = []
    scalar_pts = []
    for idx, inp in enumerate(x):
        if "float16" in dtype_str:
            inp = inp.astype(np.float32)
        inp_pt = torch.from_numpy(inp)
        input_pts.append(inp_pt)
        scalar_tensor = torch.scalar_tensor(scalars[idx], dtype=torch.float32)
        scalar_pts.append(scalar_tensor)

    input_tuple = tuple(input_pt for input_pt in input_pts)
    result_pts = torch._foreach_div(input_tuple, scalar_pts)

    return tuple(result_pt.numpy().astype(dtype) for result_pt in result_pts)


def _to_torch_float64(tensor):
    """Convert numpy.ndarray or torch.Tensor to torch.float64 tensor."""
    import torch

    if isinstance(tensor, np.ndarray):
        return torch.from_numpy(tensor.astype(np.float64))
    return tensor.to(torch.float64)


def _aclnn_foreach_div_scalar_list_core(x, scalars):
    import torch

    dtype = x[0].dtype
    input_pts = [_to_torch_float64(inp) for inp in x]
    scalar_pts = [torch.scalar_tensor(float(s), dtype=torch.float64) for s in scalars]

    result_pts = torch._foreach_div(input_pts, scalar_pts)

    if isinstance(dtype, torch.dtype):
        return tuple(result_pt.to(dtype) for result_pt in result_pts)
    return tuple(result_pt.numpy().astype(dtype) for result_pt in result_pts)


def aclnn_foreach_div_scalar_list_golden(x, scalars, out, **kwargs):
    """
    Aclnn golden for aclnnForeachDivScalarList.
    All the parameters (name & order) follow
        function `aclnnForeachDivScalarListGetWorkspaceSize` in aclnn_foreach_div_scalar_list.h
        without `workspaceSize` & `executor`.
    When all dtypes are natively supported by torch,
        the Tensors in the parameters are all torch.Tensor.
        Conversely, when not, the Tensors in the parameters are all numpy.ndarray.

    Args:
        kwargs: tensor_{dtypes, formats}, scalar_dtypes, short_soc_version, testcase_name

    Returns:
        Output tensors.
    """
    return _aclnn_foreach_div_scalar_list_core(x, scalars)


# ---- 三方精度验证注册（参考库上 foreach_log1p + 长尾 skill golden 模板）----
# third_party 用【独立逐张量拼接】而非同款 _foreach_*，保证 cross_check 的 golden/三方路径相互独立。
_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
}


class _Compose:
    """third_party 独立拼接：y_i = x_i / scalars_i，逐张量循环。"""

    def __init__(self, **kwargs):
        pass

    def __call__(self, x, scalars, **kwargs):
        import torch

        out_dtype = x[0].dtype if torch.is_tensor(x[0]) else None
        res = []
        for xi, si in zip(x, scalars):
            s = si.item() if torch.is_tensor(si) else si
            y = xi / s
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
    """E2E 通路三方：torch._foreach_div 形参 self/scalars（与 kernel def 名 x/scalars 不同），转调 _Compose。"""

    def __call__(self, /, *args, scalars=None, **kwargs):
        x = args[0] if args else kwargs.pop("self", None)
        if x is None:
            x = kwargs.pop("x", None)
        scl = (
            scalars
            if scalars is not None
            else (args[1] if len(args) > 1 else kwargs.get("scalars"))
        )
        return _Compose()(x, scl)


_E2E_THIRD_PARTY = {"torch": _TpE2e}


class ForeachDivScalarListKernelSpec:
    def golden(x, scalars, **kwargs):
        return foreach_div_scalar_list_golden(x, scalars, **kwargs)

    third_party = _THIRD_PARTY
    tolerance = _TOLERANCE


class ForeachDivScalarListAclnnSpec:
    def golden(x, scalars, out=None, **kwargs):
        return aclnn_foreach_div_scalar_list_golden(x, scalars, out, **kwargs)

    third_party = _THIRD_PARTY
    tolerance = _TOLERANCE


class ForeachDivScalarListTorchSpec:
    """E2E 路径 Golden（torch 接口 torch._foreach_div，形参 self/scalars）。"""

    def golden(self=None, scalars=None, **kwargs):
        import torch

        x = self if self is not None else kwargs.pop("x", None)
        scl = scalars if scalars is not None else kwargs.get("scalars")
        return list(torch._foreach_div(x, scl))

    third_party = _E2E_THIRD_PARTY
    tolerance = _TOLERANCE


__spec__ = {
    "foreach_div_scalar_list": "ForeachDivScalarListKernelSpec",
    "ForeachDivScalarList": "ForeachDivScalarListKernelSpec",
    "aclnnForeachDivScalarList": "ForeachDivScalarListAclnnSpec",
    "torch._foreach_div": "ForeachDivScalarListTorchSpec",
}
