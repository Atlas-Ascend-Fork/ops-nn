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

"""SoftmaxGrad golden：kernel/GEIR = softmax_grad（numpy），aclnn = aclnnSoftmaxBackward，
e2e = torch.ops.aten._softmax_backward_data、tf.raw_ops.SoftmaxGrad（torch 真值）。真值为 CPU aten._softmax_backward_data。

输入顺序：kernel op 为 (softmax, grad_softmax)（前向输出在前），
aclnn/aten 为 (gradOutput, output)（梯度在前），各自跟随定义。"""

import numpy as np
import torch

try:
    import ml_dtypes  # noqa: F401
except ImportError:  # pragma: no cover
    ml_dtypes = None

__spec__ = {
    "softmax_grad": "SoftmaxGradSpec",
    "aclnnSoftmaxBackward": "AclnnSoftmaxBackwardSpec",
    "torch.ops.aten._softmax_backward_data": "AtenSoftmaxBackwardSpec",
    "tf.raw_ops.SoftmaxGrad": "TfSoftmaxGradSpec",
}


def _np_to_torch(array):
    """numpy → torch CPU 张量（bf16 经 uint16 位视图无损转换）。"""
    array = np.ascontiguousarray(array)
    if ml_dtypes is not None and array.dtype == np.dtype(ml_dtypes.bfloat16):
        return torch.from_numpy(array.view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(array)


def _compute_dtype(*tensors):
    """计算精度：任一入参 fp64 则整体 fp64（Promote），否则 fp32。"""
    for tensor in tensors:
        if tensor.dtype == torch.float64:
            return torch.float64
    return torch.float32


def _torch_to_numpy(tensor, dtype_name):
    """结果 → numpy，cast 到输出 dtype。"""
    array = tensor.detach().cpu().numpy()
    return np.ascontiguousarray(array.astype(dtype_name, copy=False))


_TORCH_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
}


def _dtype_from_name(name):
    """dtype 名 → torch dtype（bf16 等非 numpy 原生类型按名字映射）。"""
    return _TORCH_DTYPES[str(name).replace("torch.", "")]


def _normalize_axes(axes, ndim):
    """axes/axis 归一化：负轴转正、去重排序，缺省 [-1]。"""
    if axes is None:
        axes = [-1]
    if isinstance(axes, int):
        axes = [axes]
    axes = [int(a) for a in axes]
    if not axes:
        axes = [-1]
    return sorted({a if a >= 0 else a + ndim for a in axes})


def _aten_softmax_backward(grad, softmax_out, axes, compute_dtype):
    """aten 真值：单轴直调；多轴折叠到末轴整体归约。input_dtype 须与入参一致。"""
    if len(axes) == 1:
        return torch.ops.aten._softmax_backward_data(
            grad, softmax_out, axes[0], compute_dtype
        )
    keep = [i for i in range(grad.dim()) if i not in axes]
    keep_shape = [grad.shape[i] for i in keep]
    axes_shape = [grad.shape[i] for i in axes]
    perm = keep + axes
    g_folded = grad.permute(perm).reshape(*keep_shape, -1)
    y_folded = softmax_out.permute(perm).reshape(*keep_shape, -1)
    out = torch.ops.aten._softmax_backward_data(g_folded, y_folded, -1, compute_dtype)
    return out.reshape(*keep_shape, *axes_shape).permute(
        [perm.index(i) for i in range(grad.dim())]
    )


def _tf_to_torch(tensor):
    """TF 张量 → torch CPU 张量（bf16 经位视图还原）；numpy 与 torch 入参原样转换。"""
    if isinstance(tensor, torch.Tensor):
        return tensor
    if isinstance(tensor, np.ndarray):
        return _np_to_torch(tensor)
    array = np.asarray(tensor.numpy())
    as_numpy_dtype = getattr(tensor.dtype, "as_numpy_dtype", None)
    if as_numpy_dtype is not None:
        array = array.view(as_numpy_dtype)
    return _np_to_torch(array)


def _dtype_names(values):
    """output_dtypes → dtype 名列表；元素为 (dtype, format) 时取 dtype。"""
    return [str(v[0]) if isinstance(v, (tuple, list)) else str(v) for v in values]


class SoftmaxGradSpec:
    """kernel/GEIR 流程：numpy 入/出。"""

    def golden(softmax, grad_softmax, *, axes=None, axis=None, **kwargs):
        """参数跟随 softmax_grad_def.cpp，axes 默认 [-1]；softmax 为前向输出。"""
        dim = _normalize_axes(axes if axes is not None else axis, softmax.ndim)
        y_raw = _np_to_torch(softmax)
        g_raw = _np_to_torch(grad_softmax)
        compute = _compute_dtype(y_raw, g_raw)
        gx = _aten_softmax_backward(g_raw.to(compute), y_raw.to(compute), dim, compute)

        out_dtypes = _dtype_names(kwargs.get("output_dtypes") or ())
        target = out_dtypes[0] if out_dtypes else str(softmax.dtype)
        return _torch_to_numpy(gx, target)

    class ThirdPartyImpl:
        """torch 三方标杆：axes → dim 适配。"""

        def __init__(self, *, axes=None, **kwargs):
            self.dim = int(axes[0]) if axes else -1

        def __call__(self, softmax, grad_softmax, **kwargs):
            return [
                torch.ops.aten._softmax_backward_data(
                    grad_softmax, softmax, self.dim, grad_softmax.dtype
                )
            ]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "mix_tolerance"},
        "bfloat16": {"standard": "mix_tolerance"},
        "float32": {"standard": "mix_tolerance"},
    }


class AclnnSoftmaxBackwardSpec:
    """aclnn 流程：torch 入/出。"""

    def golden(gradOutput, output, dim, out=None, **kwargs):
        """参数跟随 aclnnSoftmaxBackwardGetWorkspaceSize（不含 workspaceSize 与 executor）。"""
        dim = _normalize_axes(dim, gradOutput.dim())[0]
        compute = _compute_dtype(gradOutput, output)
        gx = _aten_softmax_backward(
            gradOutput.to(compute), output.to(compute), [dim], compute
        )
        target = out.dtype if out is not None else gradOutput.dtype
        return gx.to(target)

    class ThirdPartyImpl:
        """torch 三方标杆：dim 直传。"""

        def __init__(self, *, dim=-1, output_dtypes=None, **kwargs):
            self.dim = int(dim)
            self.y_dtype = _dtype_from_name(output_dtypes[0]) if output_dtypes else None

        def __call__(self, gradOutput, output, **kwargs):
            y = torch.ops.aten._softmax_backward_data(
                gradOutput, output, self.dim, gradOutput.dtype
            )
            return [y] if self.y_dtype is None else [y.to(self.y_dtype)]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "mix_tolerance", "rtol": 0.01, "atol": 0.01},
        "bfloat16": {"standard": "mix_tolerance"},
        "float32": {
            "standard": "mix_tolerance",
            "rtol": 0.01,
            "atol": 0.01,
            "max_abs_error_limit": float("inf"),
        },
        "float64": {
            "standard": "mix_tolerance",
            "rtol": 0.01,
            "atol": 0.01,
            "max_abs_error_limit": float("inf"),
        },
    }


def _two_inputs(first_names, second_names, args, kwargs):
    """按位置或按名称取两个输入：优先位置参数，否则按候选名从关键字参数取。"""
    if len(args) >= 2:
        return args[0], args[1]
    first = next(kwargs[name] for name in first_names if name in kwargs)
    second = next(kwargs[name] for name in second_names if name in kwargs)
    return first, second


class TfSoftmaxGradRef:
    """TF 三方标杆：softmax 的反向。"""

    def __init__(self, *, dim=-1, **kwargs):
        self.axis = int(dim)

    def __call__(self, *args, **kwargs):
        import tensorflow as tf

        grads, output = _two_inputs(
            ("grads", "grad_output"), ("softmax", "output"), args, kwargs
        )
        return [
            output
            * (grads - tf.reduce_sum(grads * output, axis=self.axis, keepdims=True))
        ]


class AtenSoftmaxBackwardSpec:
    """e2e 流程：torch 入/出。"""

    def golden(grad_output, output, dim, input_dtype=None, **kwargs):
        """参数跟随 aten schema；输出 dtype 为 input_dtype。"""
        dim = _normalize_axes(dim, grad_output.dim())[0]
        g_raw = grad_output.detach().cpu()
        y_raw = output.detach().cpu()
        compute = _compute_dtype(g_raw, y_raw)
        gx = _aten_softmax_backward(
            g_raw.to(compute), y_raw.to(compute), [dim], compute
        )
        target = input_dtype if input_dtype is not None else grad_output.dtype
        return gx.to(target)

    class ThirdPartyImpl:
        """torch 三方标杆：dim 直传，input_dtype 取输入 dtype。"""

        def __init__(self, *, dim=-1, input_dtype=None, **kwargs):
            self.dim = int(dim)

        def __call__(self, grad_output, output, **kwargs):
            return [
                torch.ops.aten._softmax_backward_data(
                    grad_output, output, self.dim, grad_output.dtype
                )
            ]

    third_party = {"torch": ThirdPartyImpl, "tf": TfSoftmaxGradRef}
    tolerance = {
        "float16": {"standard": "mix_tolerance"},
        "bfloat16": {"standard": "mix_tolerance"},
        "float32": {"standard": "mix_tolerance"},
    }


class TfSoftmaxGradSpec:
    """e2e 流程：tf.raw_ops.SoftmaxGrad 入/出，输入顺序 (grads, softmax)。"""

    def golden(grads, softmax, **kwargs):
        """参数跟随 TF SoftmaxGrad 算子；输出与 grads 同 dtype。"""
        return AtenSoftmaxBackwardSpec.golden(
            _tf_to_torch(grads), _tf_to_torch(softmax), -1
        )

    third_party = {"tf": TfSoftmaxGradRef}
