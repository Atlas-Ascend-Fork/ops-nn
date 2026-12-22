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
from copy import deepcopy

__spec__ = {
    "max_pool_with_argmax_v3": "MaxPoolWithArgmaxV3KernelSpec",
    "aclnnMaxPool2dWithIndices": "AclnnMaxPool2dWithIndicesSpec",
    "torch.ops.aten.max_pool2d_with_indices": "TorchAtenMaxPool2dWithIndicesSpec",
    "torch.nn.functional.max_pool2d_with_indices": "TorchAtenMaxPool2dWithIndicesSpec",
    "F.max_pool2d_with_indices": "TorchAtenMaxPool2dWithIndicesSpec",
}

_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
    "int32": {"standard": "binary_equal"},
    "int64": {"standard": "binary_equal"},
}


def max_pool_with_argmax_v3_golden(
    x,
    *,
    ksize,
    strides,
    pads,
    dtype=3,
    dilation=[1, 1],
    ceil_mode=False,
    data_format="NCHW",
    **kwargs,
):
    """
    Golden function for max_pool_with_argmax_v3.
    All the parameters (names and order) follow @max_pool_with_argmax_v3_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor (y, argmax)
    """
    import torch
    import torch.nn as nn

    input_x = deepcopy(x)
    input_x_format = kwargs["input_formats"][0]
    inpu_x_dtype = input_x.dtype

    out_y_format = kwargs["output_formats"][0]
    out_argmax_format = kwargs["output_formats"][1]

    attr_re_ksize = ksize
    if len(attr_re_ksize) == 4:
        attr_re_ksize = [attr_re_ksize[1], attr_re_ksize[2]]
    attr_re_strides = strides
    if len(attr_re_strides) == 4:
        attr_re_strides = [attr_re_strides[1], attr_re_strides[2]]
    attr_re_pads = pads
    if len(attr_re_pads) == 4:
        attr_re_pads = [attr_re_pads[1], attr_re_pads[2]]

    attr_op_dtype = dtype
    attr_op_dilations = dilation
    if len(attr_op_dilations) == 4:
        attr_op_dilations = [attr_op_dilations[1], attr_op_dilations[2]]

    attr_op_ceil_mode = ceil_mode
    attr_op_format = data_format

    if (
        input_x_format != attr_op_format
        or out_y_format != attr_op_format
        or out_argmax_format != attr_op_format
    ):
        pass

    # NHWC -> NCHW（ND 格式下布局由 data_format 属性决定）
    if input_x_format == "NHWC" or (
        input_x_format == "ND" and attr_op_format == "NHWC"
    ):
        input_x = input_x.transpose(0, 3, 1, 2)
    # numpy -> torch
    if "float16" == str(inpu_x_dtype) or "bfloat16" == str(inpu_x_dtype):
        input_x = input_x.astype(np.float32)
    input_x = torch.from_numpy(input_x)

    # cpu pooling with default value
    attr = {
        "kernel_size": attr_re_ksize,
        "stride": attr_re_strides,
        "padding": attr_re_pads,
    }
    attr["dilation"] = attr_op_dilations
    attr["ceil_mode"] = attr_op_ceil_mode
    attr["return_indices"] = True
    cpuMaxPool = nn.MaxPool2d(**attr)
    max_out, max_indices = cpuMaxPool(input_x)

    if "bfloat16" == str(inpu_x_dtype):
        out_y = max_out.numpy().astype(inpu_x_dtype, copy=False)
    else:
        out_y = max_out.numpy().astype(inpu_x_dtype)
    # NCHW -> NHWC
    if out_y_format == "NHWC" or (out_y_format == "ND" and attr_op_format == "NHWC"):
        out_y = out_y.transpose(0, 2, 3, 1)

    if attr_op_dtype == 3 or attr_op_dtype is None:
        out_argmax = max_indices.numpy().astype(np.int32)
    elif attr_op_dtype == 9:
        out_argmax = max_indices.numpy().astype(np.int64)
    else:
        out_argmax = max_indices.numpy()

    # NCHW -> NHWC
    if out_argmax_format == "NHWC" or (
        out_argmax_format == "ND" and attr_op_format == "NHWC"
    ):
        out_argmax = out_argmax.transpose(0, 2, 3, 1)

    return out_y, out_argmax


def _norm_pair(value, default=None):
    if value is None:
        value = default
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return [int(value), int(value)]
    values = list(value)
    if not values:
        return None
    if len(values) == 1:
        return [int(values[0]), int(values[0])]
    if len(values) == 4:
        values = [values[1], values[2]]
    return [int(values[0]), int(values[1])]


def _as_torch_tensor(value):
    import torch

    if isinstance(value, torch.Tensor):
        return value
    arr = np.ascontiguousarray(np.asarray(value))
    dtype_name = getattr(arr.dtype, "name", str(arr.dtype))
    if dtype_name == "bfloat16":
        return torch.from_numpy(arr.view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(arr)


def _torch_pool2d_v3(
    x,
    ksize,
    strides,
    pads,
    dilation,
    ceil_mode,
    data_format,
    dtype_flag=3,
):
    import torch
    import torch.nn.functional as F

    x = _as_torch_tensor(x)
    orig_dtype = x.dtype
    fmt = str(data_format or "NCHW").upper()
    ndim = x.ndim
    if ndim not in (3, 4):
        raise ValueError(f"max_pool_with_argmax_v3 expects 3D/4D input, got {ndim}D")
    if ndim == 3:
        if fmt == "NHWC":
            xt = x.unsqueeze(0).permute(0, 3, 1, 2).contiguous()
        else:
            xt = x.unsqueeze(0).contiguous()
    elif fmt == "NHWC":
        xt = x.permute(0, 3, 1, 2).contiguous()
    else:
        xt = x

    if xt.dtype in (torch.float16, torch.bfloat16):
        xt = xt.to(torch.float32)
    kernel_size = tuple(_norm_pair(ksize))
    stride = tuple(_norm_pair(strides)) if _norm_pair(strides) else kernel_size
    padding = tuple(_norm_pair(pads, [0, 0]))
    dil = tuple(_norm_pair(dilation, [1, 1]))
    y, idx = F.max_pool2d(
        xt,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        dilation=dil,
        ceil_mode=bool(ceil_mode),
        return_indices=True,
    )
    y = y.to(orig_dtype)
    idx_dtype = torch.int32 if dtype_flag == 3 else torch.int64
    idx = idx.to(idx_dtype)
    if ndim == 3:
        if fmt == "NHWC":
            y = y.permute(0, 2, 3, 1).squeeze(0).contiguous()
            idx = idx.permute(0, 2, 3, 1).squeeze(0).contiguous()
        else:
            y = y.squeeze(0).contiguous()
            idx = idx.squeeze(0).contiguous()
    elif fmt == "NHWC":
        y = y.permute(0, 2, 3, 1).contiguous()
        idx = idx.permute(0, 2, 3, 1).contiguous()
    return y, idx


def _first_format(kwargs, default="NCHW"):
    for key in ("input_formats", "tensor_formats"):
        value = kwargs.get(key)
        if not value:
            continue
        if isinstance(value, str):
            return value
        first = value[0]
        if isinstance(first, (list, tuple)):
            first = first[0] if first else default
        return str(first)
    return default


def _resolve_dtype_flag(attrs, indices=None):
    if indices is not None:
        dtype = getattr(indices, "dtype", None)
        s = str(dtype).lower()
        if "int32" in s:
            return 3
        if "int64" in s:
            return 9
    if "dtype" in attrs and attrs["dtype"] is not None:
        value = attrs["dtype"]
        if isinstance(value, str):
            if value.endswith("32") or value.strip() == "3":
                return 3
            if value.endswith("64") or value.strip() == "9":
                return 9
        if int(value) == 3:
            return 3
        if int(value) == 9:
            return 9
    for key in ("output_dtypes", "tensor_dtypes"):
        values = attrs.get(key)
        if not values:
            continue
        flat = []
        stack = list(values) if isinstance(values, (list, tuple)) else [values]
        while stack:
            item = stack.pop(0)
            if isinstance(item, (list, tuple)):
                stack = list(item) + stack
            else:
                flat.append(str(item).lower())
        for item in reversed(flat):
            if "int32" in item:
                return 3
            if "int64" in item:
                return 9
    return 3


class _TorchMaxPoolV3Ref:
    """Torch reference shared by Kernel/GEIR, ACLNN and torch_npu E2E paths."""

    def __init__(self, **kwargs):
        self._attrs = dict(kwargs)

    def __call__(self, *inputs, **kwargs):
        attrs = dict(self._attrs)
        attrs.update(kwargs)
        tensor = None
        for value in inputs:
            if hasattr(value, "shape") and hasattr(value, "dtype"):
                tensor = value
                break
        if tensor is None:
            for key in ("x", "self", "input"):
                value = attrs.get(key)
                if value is not None and hasattr(value, "shape"):
                    tensor = value
                    break
        if tensor is None:
            raise ValueError(
                "max_pool_with_argmax_v3 third_party requires an input tensor"
            )

        ksize = attrs.get("ksize", attrs.get("kernelSize", attrs.get("kernel_size")))
        strides = attrs.get("strides", attrs.get("stride"))
        pads = attrs.get("pads", attrs.get("padding"))
        dilation = attrs.get("dilation", [1, 1])
        ceil_mode = attrs.get("ceil_mode", attrs.get("ceilMode", False))
        data_format = attrs.get("data_format")
        if data_format is None:
            data_format = _first_format(attrs, "NCHW")
        dtype_flag = _resolve_dtype_flag(attrs, attrs.get("indices"))
        y, idx = _torch_pool2d_v3(
            tensor,
            ksize,
            strides,
            pads,
            dilation,
            ceil_mode,
            data_format,
            dtype_flag,
        )
        return [y, idx]


def _kernel_spec_golden(
    x,
    *,
    ksize,
    strides,
    pads,
    dtype=3,
    dilation=[1, 1],
    ceil_mode=False,
    data_format="NCHW",
    **kwargs,
):
    squeeze_batch = getattr(x, "ndim", None) == 3
    if squeeze_batch:
        x = np.expand_dims(x, axis=0)
    result = max_pool_with_argmax_v3_golden(
        x,
        ksize=ksize,
        strides=strides,
        pads=pads,
        dtype=dtype,
        dilation=dilation,
        ceil_mode=ceil_mode,
        data_format=data_format,
        **kwargs,
    )
    outputs = list(result)
    if squeeze_batch:
        outputs = [output[0] if output.ndim > 0 else output for output in outputs]
    return outputs


class MaxPoolWithArgmaxV3KernelSpec:
    golden = staticmethod(_kernel_spec_golden)
    third_party = {"torch": _TorchMaxPoolV3Ref}
    tolerance = _TOLERANCE


def _aclnn_attr(attrs, *names, default=None):
    for name in names:
        if name in attrs and attrs[name] is not None:
            return attrs[name]
    return default


def aclnn_max_pool2d_with_indices_golden(
    self,
    kernelSize=None,
    stride=None,
    padding=None,
    dilation=None,
    ceilMode=None,
    out=None,
    indices=None,
    **kwargs,
):
    attrs = dict(kwargs.get("attributes") or {})
    ksize = _aclnn_attr(attrs, "kernelSize", default=kernelSize)
    strides = _aclnn_attr(attrs, "stride", default=stride)
    pads = _aclnn_attr(attrs, "padding", default=padding)
    dil = _aclnn_attr(attrs, "dilation", default=dilation)
    ceil = _aclnn_attr(attrs, "ceilMode", default=ceilMode)
    data_format = _first_format(kwargs, "NCHW")
    dtype_flag = _resolve_dtype_flag({**kwargs, **attrs}, indices)
    y, idx = _torch_pool2d_v3(
        self, ksize, strides, pads, dil, bool(ceil), data_format, dtype_flag
    )
    return [y, idx]


class AclnnMaxPool2dWithIndicesSpec:
    golden = staticmethod(aclnn_max_pool2d_with_indices_golden)
    third_party = {"torch": _TorchMaxPoolV3Ref}
    tolerance = _TOLERANCE


def torch_npu_max_pool2d_with_indices_golden(*args, **kwargs):
    tensor = None
    for value in args:
        if hasattr(value, "shape") and hasattr(value, "dtype"):
            tensor = value
            break
    if tensor is None:
        for key in ("self", "input", "x"):
            value = kwargs.get(key)
            if value is not None and hasattr(value, "shape"):
                tensor = value
                break
    if tensor is None:
        raise ValueError("torch_npu.npu_max_pool2d_with_indices golden requires input")
    attrs = dict(kwargs)
    positional_scalars = [
        value
        for value in args
        if not (hasattr(value, "shape") and hasattr(value, "dtype"))
    ]
    names = ("kernel_size", "stride", "padding", "dilation", "ceil_mode")
    for name, value in zip(names, positional_scalars):
        attrs.setdefault(name, value)
    ksize = _aclnn_attr(attrs, "kernel_size", "kernelSize", "ksize")
    strides = _aclnn_attr(attrs, "stride", "strides")
    pads = _aclnn_attr(attrs, "padding", "pads")
    dil = _aclnn_attr(attrs, "dilation", default=[1, 1])
    ceil = _aclnn_attr(attrs, "ceil_mode", "ceilMode", default=False)
    data_format = _first_format(attrs, "NCHW")
    dtype_flag = _resolve_dtype_flag(attrs)
    y, idx = _torch_pool2d_v3(
        tensor, ksize, strides, pads, dil, bool(ceil), data_format, dtype_flag
    )
    return [y, idx]


class TorchAtenMaxPool2dWithIndicesSpec:
    golden = staticmethod(torch_npu_max_pool2d_with_indices_golden)
    third_party = {"torch": _TorchMaxPoolV3Ref}
    tolerance = _TOLERANCE


# Backward-compatible alias for the earlier synthesized torch_npu wrapper name.
TorchNpuMaxPool2dWithIndicesSpec = TorchAtenMaxPool2dWithIndicesSpec
