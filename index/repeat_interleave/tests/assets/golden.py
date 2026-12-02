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
import torch

__golden__ = {
    "aclnn": {
        "aclnnRepeatInterleaveWithDim": "aclnn_repeat_interleave_with_dim_golden",
        "aclnnRepeatInterleaveTensor": "aclnn_repeat_interleave_tensor_golden",
        "aclnnRepeatInterleaveIntWithDim": "aclnn_repeat_interleave_int_with_dim_golden",
        "aclnnRepeatInterleaveInt": "aclnn_repeat_interleave_int_golden",
        "aclnnRepeatInterleave": "aclnn_repeat_interleave_golden",
    },
    "kernel": {"repeat_interleave": "repeat_interleave_golden"},
    "e2e": {"torch.repeat_interleave": "torch_repeat_interleave_golden"},
}


def _torch_repeat_interleave(input, repeats, dim=None):
    input_is_numpy = isinstance(input, np.ndarray)
    if input_is_numpy:
        input = torch.from_numpy(np.ascontiguousarray(input))
    if isinstance(repeats, np.ndarray):
        repeats = torch.from_numpy(np.ascontiguousarray(repeats))
    elif isinstance(repeats, np.integer):
        repeats = int(repeats)
    if isinstance(dim, np.integer):
        dim = int(dim)

    signed_dtypes = {"uint16": "int16", "uint32": "int32", "uint64": "int64"}
    original_dtype = input.dtype
    dtype_name = str(original_dtype).rsplit(".", 1)[-1]
    signed_name = signed_dtypes.get(dtype_name)
    if signed_name is not None:
        input = input.contiguous().view(getattr(torch, signed_name))
    result = torch.repeat_interleave(input, repeats, dim)
    if signed_name is not None:
        result = result.view(original_dtype)
    return result.numpy() if input_is_numpy else result


def repeat_interleave_golden(x, repeats, *, axis=1000, **kwargs):
    """
    Golden function for repeat_interleave.
    All the parameters (names and order) follow @repeat_interleave_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    """
    import torch

    axis_val = int(np.asarray(axis).reshape(-1)[0])
    axis_val = len(x.shape) - 1 if axis_val == 1000 else axis_val % len(x.shape)

    if isinstance(repeats, np.ndarray):
        repeats_val = torch.from_numpy(np.ascontiguousarray(repeats.reshape(-1)))
    else:
        repeats_val = repeats

    dtypes = {"uint64": "int64", "uint16": "int16", "uint32": "int32"}
    if x.dtype.name in dtypes.keys():
        input_x = x.view(dtypes[x.dtype.name])
    else:
        input_x = x

    input_dtype = input_x.dtype
    if input_dtype.name == "bfloat16":
        x_torch = torch.from_numpy(input_x.view(np.int16)).view(torch.bfloat16)
    else:
        x_torch = torch.from_numpy(input_x)

    res_torch = _torch_repeat_interleave(x_torch, repeats_val, axis_val)

    if input_dtype.name == "bfloat16":
        return res_torch.view(torch.int16).numpy().view(x.dtype)
    return res_torch.numpy().view(x.dtype)


def aclnn_repeat_interleave_golden(self, repeats, outputSize=0, out=None, **kwargs):
    """
    Aclnn golden for aclnnRepeatInterleave.
    Parameters follow @aclnnRepeatInterleaveGetWorkspaceSize without workspaceSize & executor.
    All the input Tensors are torch.Tensor.
    """
    input = self
    repeats = repeats
    return _torch_repeat_interleave(input, repeats)


def aclnn_repeat_interleave_int_golden(
    self, repeats=0, outputSize=0, out=None, **kwargs
):
    """
    Aclnn golden for aclnnRepeatInterleaveInt.
    Parameters follow @aclnnRepeatInterleaveIntGetWorkspaceSize without workspaceSize & executor.
    All the input Tensors are torch.Tensor.
    """
    input = self
    if hasattr(repeats, "item"):
        repeats = repeats.item()
    return _torch_repeat_interleave(input, repeats)


def aclnn_repeat_interleave_int_with_dim_golden(
    self, repeats=0, dim=0, outputSize=0, out=None, **kwargs
):
    """
    Aclnn golden for aclnnRepeatInterleaveIntWithDim.
    Parameters follow @aclnnRepeatInterleaveIntWithDimGetWorkspaceSize without workspaceSize & executor.
    All the input Tensors are torch.Tensor.
    """
    input = self
    if hasattr(repeats, "item"):
        repeats = repeats.item()
    if hasattr(dim, "item"):
        dim = dim.item()
    return _torch_repeat_interleave(input, repeats, dim)


def aclnn_repeat_interleave_tensor_golden(repeats, outputSize=0, out=None, **kwargs):
    """
    Aclnn golden for aclnnRepeatInterleaveTensor.
    Parameters follow @aclnnRepeatInterleaveTensorGetWorkspaceSize without workspaceSize & executor.
    All the input Tensors are torch.Tensor.
    """
    repeats = repeats
    return torch.repeat_interleave(repeats)


def aclnn_repeat_interleave_with_dim_golden(
    self, repeats, dim=0, outputSize=0, out=None, **kwargs
):
    """
    Aclnn golden for aclnnRepeatInterleaveWithDim.
    Parameters follow @aclnnRepeatInterleaveWithDimGetWorkspaceSize without workspaceSize & executor.
    All the input Tensors are torch.Tensor.
    """
    input = self
    repeats = repeats
    if hasattr(dim, "item"):
        dim = dim.item()
    return _torch_repeat_interleave(input, repeats, dim)


def torch_repeat_interleave_golden(input, repeats, dim, **kwargs):
    """
    E2e golden for torch.repeat_interleave.
    Parameters follow @torch.repeat_interleave(input, repeats, dim).
    All the input Tensors are torch.Tensor.
    """
    return _torch_repeat_interleave(input, repeats, dim)
