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

try:
    from ml_dtypes import bfloat16 as _BF16
except ImportError:  # pragma: no cover
    _BF16 = None


__golden__ = {
    "kernel": {"foreach_mul_scalar_list": "foreach_mul_scalar_list_golden"},
    "aclnn": {"aclnnForeachMulScalarList": "aclnn_foreach_mul_scalar_list_golden"},
    "e2e": {
        "torch._foreach_mul.ScalarList": "e2e_foreach_mul_scalar_list_golden",
        "torch._foreach_mul": "e2e_foreach_mul_scalar_list_golden",
    },
}


def _flatten_dtypes(dtypes):
    if dtypes is None:
        return []
    flattened = []
    for dtype in dtypes:
        if isinstance(dtype, (list, tuple)):
            flattened.extend(dtype)
        else:
            flattened.append(dtype)
    return flattened


def _to_torch_tensor(value):
    import torch

    array = np.asarray(value)
    if array.dtype.kind == "V":
        if _BF16 is None:
            raise TypeError("Raw V2 bfloat16 input requires ml_dtypes.")
        array = array.view(_BF16)
    if array.dtype == np.float16 or (_BF16 is not None and array.dtype == _BF16):
        array = array.astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(array))


def _cast_result(value, target, input_dtype):
    target = str(target) if target is not None else ""
    if target == "bfloat16" or (input_dtype.kind == "V" and not target):
        if _BF16 is None:
            raise TypeError("Bfloat16 output requires ml_dtypes.")
        return value.numpy().astype(_BF16)
    return value.numpy().astype(target or input_dtype)


def foreach_mul_scalar_list_golden(x, scalars, **kwargs):
    """
    Golden function for foreach_mul_scalar_list.
    All the parameters (names and order) follow @foreach_mul_scalar_list_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Tuple of output tensors
    """
    import torch

    dtype = x[0].dtype
    scalars_dtype = getattr(scalars, "dtype", None)
    output_dtypes = _flatten_dtypes(kwargs.get("output_dtypes"))

    input_pts = []
    scalar_pts = []
    for idx, inp in enumerate(x):
        input_pts.append(_to_torch_tensor(inp))

        if scalars_dtype and scalars_dtype.name == "int64":
            scalar_tensor = torch.scalar_tensor(scalars[idx], dtype=torch.int64)
        else:
            scalar_tensor = torch.scalar_tensor(scalars[idx], dtype=torch.float32)
        scalar_pts.append(scalar_tensor)

    result_pts = torch._foreach_mul(tuple(input_pts), scalar_pts)

    return tuple(
        _cast_result(
            result_pt,
            output_dtypes[idx] if idx < len(output_dtypes) else None,
            dtype,
        )
        for idx, result_pt in enumerate(result_pts)
    )


def aclnn_foreach_mul_scalar_list_golden(x, scalars, out, **kwargs):
    """ACLNN golden for aclnnForeachMulScalarList (torch/numpy inputs).

    Keep exactly the same semantics as the kernel golden:
    - x dtype containing 'float16' (float16/bfloat16) is computed in float32;
    - scalar is float32 for float x and int64 for int32 x;
    - multiply uses torch._foreach_mul (int32 wrap / float32 rounding);
    - result is cast back to the original x dtype.
    """
    import torch

    dtype = x[0].dtype
    dtype_str = str(dtype)
    use_torch = isinstance(x[0], torch.Tensor)
    scalar_dtype = torch.int64 if "int" in dtype_str else torch.float32

    input_pts = []
    scalar_pts = []
    for idx, inp in enumerate(x):
        if "float16" in dtype_str:
            inp_pt = (
                inp.to(torch.float32)
                if isinstance(inp, torch.Tensor)
                else torch.from_numpy(inp.astype(np.float32))
            )
        else:
            inp_pt = inp if isinstance(inp, torch.Tensor) else torch.from_numpy(inp)
        input_pts.append(inp_pt)
        scalar_val = (
            int(scalars[idx]) if scalar_dtype == torch.int64 else float(scalars[idx])
        )
        scalar_pts.append(torch.scalar_tensor(scalar_val, dtype=scalar_dtype))

    result_pts = torch._foreach_mul(tuple(input_pts), scalar_pts)
    if use_torch:
        return tuple(result_pt.to(dtype) for result_pt in result_pts)
    return tuple(result_pt.numpy().astype(dtype) for result_pt in result_pts)


# 显式 TestSpec 注册（kernel/aclnn），避免仅依赖历史 __golden__ 扫描；
# kernel key 同时注册蛇形与驼峰，兼容冻结设计 CSV 的 op_name 写法。
__spec__ = {
    "foreach_mul_scalar_list": "ForeachMulScalarListKernelSpec",
    "ForeachMulScalarList": "ForeachMulScalarListKernelSpec",
    "aclnnForeachMulScalarList": "AclnnForeachMulScalarListSpec",
    "torch._foreach_mul.ScalarList": "TorchForeachMulScalarListSpec",
    "torch._foreach_mul": "TorchForeachMulScalarListSpec",
}


class _TorchForeachMulScalarListImpl:
    """TestSpec.third_party：以 torch._foreach_mul(scalar_list) 作为跨实现参考。"""

    def __call__(self, x, scalars, **kwargs):
        del kwargs
        import torch

        dtype = x[0].dtype
        scalar_dtype = torch.int64 if "int" in str(dtype) else torch.float32
        inputs = [_to_torch_tensor(t) for t in x]
        scalar_tensors = [
            torch.scalar_tensor(
                int(scalars[i]) if scalar_dtype == torch.int64 else float(scalars[i]),
                dtype=scalar_dtype,
            )
            for i in range(len(inputs))
        ]
        return list(torch._foreach_mul(tuple(inputs), scalar_tensors))


class ForeachMulScalarListKernelSpec:
    """Kernel/GEIR 路径 — (list[np.ndarray], scalars)。"""

    def golden(x, scalars, **kwargs):
        return foreach_mul_scalar_list_golden(x, scalars, **kwargs)

    third_party = {"torch": _TorchForeachMulScalarListImpl}


class AclnnForeachMulScalarListSpec:
    """ACLNN 路径 — (list[torch.Tensor], scalars, out)。"""

    def golden(x, scalars, out=None, **kwargs):
        result = aclnn_foreach_mul_scalar_list_golden(x, scalars, out, **kwargs)
        if out is None:
            return list(result)
        for target, value in zip(out, result):
            target.copy_(value)
        return list(out)

    third_party = {"torch": _TorchForeachMulScalarListImpl}


def e2e_foreach_mul_scalar_list_golden(x, scalars, **kwargs):
    """e2e（torch 图/eager）golden：复用 aclnn 参考实现，输入为 torch.Tensor 列表。"""
    return aclnn_foreach_mul_scalar_list_golden(x, scalars, None, **kwargs)


class TorchForeachMulScalarListSpec:
    """E2E 路径（torch._foreach_mul，scalar list 形态）。"""

    def golden(x, scalars, **kwargs):
        return e2e_foreach_mul_scalar_list_golden(x, scalars, **kwargs)

    third_party = {"torch": _TorchForeachMulScalarListImpl}
