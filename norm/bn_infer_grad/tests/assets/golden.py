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
"""BNInferGrad 独立 Golden：Kernel、GEIR。"""

from ctypes import c_float

import torch


__spec__ = {
    # kernel / GEIR：CSV op_name 查找
    "bn_infer_grad": "BNInferGradKernelSpec",
    "BNInferGrad": "BNInferGradKernelSpec",
    # aclnn 通路：Dashboard 将 BNInferGrad 映射到 BatchNorm 反向的两个公开入口
    "aclnnBatchNormBackward": "AclnnBNInferGradSpec",
    "aclnnFastBatchNormBackward": "AclnnBNInferGradSpec",
    # torch 单算子 / 图模式：spec.yaml 声明的参考入口 native_batch_norm_backward(train=False)
    "torch.ops.aten.native_batch_norm_backward": "TorchBNInferGradE2ESpec",
    "torch.ops.aten.native_batch_norm_backward.default": "TorchBNInferGradE2ESpec",
    "torch.native_batch_norm_backward": "TorchBNInferGradE2ESpec",
    # tf 通路：TF plugin 以 BNInferGrad 为 OriginOpType；等价入口为 FusedBatchNormGradV3(is_training=False)
    "tf.raw_ops.FusedBatchNormGradV3": "TfBNInferGradE2ESpec",
    "tf.raw_ops.BNInferGrad": "TfBNInferGradE2ESpec",
}


_L0 = {
    "float16": {"standard": "cross_check", "level": "L0"},
    "bfloat16": {"standard": "cross_check", "level": "L0"},
    "float32": {"standard": "cross_check", "level": "L0"},
}


def _compute(grads, scale, batch_variance, epsilon, format_x):
    is_torch = isinstance(grads, torch.Tensor)
    if not is_torch:
        from ttk.utilities.dtypes import numpy_to_torch_tensor, torch_to_numpy_tensor

        # TF e2e 通路下 golden 收到的是 tensorflow EagerTensor（框架原生张量，
        # needs_numpy_fallback=False）。先统一归一化为 numpy 再转 torch。
        grads = grads.numpy() if hasattr(grads, "numpy") else grads
        scale = scale.numpy() if hasattr(scale, "numpy") else scale
        batch_variance = (
            batch_variance.numpy()
            if hasattr(batch_variance, "numpy")
            else batch_variance
        )
        grads = numpy_to_torch_tensor(grads)
        scale = numpy_to_torch_tensor(scale)
        batch_variance = numpy_to_torch_tensor(batch_variance)
    output_dtype = grads.dtype

    if grads.numel() == 0 or scale.numel() == 0 or batch_variance.numel() == 0:
        result = torch.zeros(grads.shape, dtype=output_dtype, device=grads.device)
        return result if is_torch else torch_to_numpy_tensor(result.detach().cpu())

    if scale.ndim == 1 and format_x in ("NCHW", "NCDHW"):
        channel_shape = (1, scale.shape[0], *((1,) * (grads.ndim - 2)))
        scale = scale.reshape(channel_shape)
        batch_variance = batch_variance.reshape(channel_shape)

    # epsilon 是 FP32 属性，先按接口精度取值，避免 v == -epsilon 时错过抵消。
    # 保持独立的 FP64 数学参考，避免中间乘积溢出。负的开方参数按 sqrt 传播 NaN。
    eps = c_float(float(epsilon)).value
    denom = torch.sqrt(batch_variance.double() + eps)
    result = (grads.double() * scale.double()) / denom
    result = result.to(output_dtype)
    return result if is_torch else torch_to_numpy_tensor(result.detach().cpu())


def bn_infer_grad_golden(grads, scale, batch_variance, epsilon=None, **kwargs):
    if epsilon is None:
        epsilon = _resolve_epsilon(kwargs)
    return [_compute(grads, scale, batch_variance, epsilon, _resolve_format(kwargs))]


def _channel_view(tensor, ndim, axis):
    shape = [1] * ndim
    shape[axis] = tensor.numel()
    return tensor.reshape(shape)


class _TorchBNInferGrad:
    """独立的 FP32 对照，按 TF 冻结分支先算每通道系数。"""

    def __call__(self, grads, scale, batch_variance, epsilon=None, **kwargs):
        if epsilon is None:
            epsilon = _resolve_epsilon(kwargs)
        g, s, v = map(_as_torch_tensor, (grads, scale, batch_variance))
        axis = 1 if _resolve_format(kwargs) in ("NCHW", "NCDHW") else -1
        coef = torch.rsqrt(v.float() + float(epsilon)) * s.float()
        dx = (g.float() * _channel_view(coef, g.ndim, axis)).to(g.dtype)
        if isinstance(grads, torch.Tensor):
            return [dx]
        from ttk.utilities.dtypes import torch_to_numpy_tensor

        return [torch_to_numpy_tensor(dx.detach().cpu())]


def _as_torch_tensor(value):
    """torch.Tensor / TF EagerTensor / numpy → torch.Tensor。"""
    if isinstance(value, torch.Tensor):
        return value
    if hasattr(value, "numpy"):
        value = value.numpy()
    from ttk.utilities.dtypes import numpy_to_torch_tensor

    return numpy_to_torch_tensor(value)


def _bn_grad_full_outputs(y_backprop, x, scale, mean, variance, epsilon, format_x):
    """按 FusedBatchNormFreezeGrad 的 FP32 计算顺序返回三项梯度和两个空占位。"""
    g, x_t, s, m, v = map(_as_torch_tensor, (y_backprop, x, scale, mean, variance))
    empty = g.new_empty(0, dtype=torch.float32)
    if g.numel() == 0:
        return [
            torch.empty_like(g),
            torch.zeros_like(s),
            torch.zeros_like(s),
            empty,
            empty,
        ]

    axis = 1 if format_x.upper() in ("NCHW", "NCDHW") else g.ndim - 1
    axes = tuple(i for i in range(g.ndim) if i != axis)
    dy = g.float()
    inv_std = torch.rsqrt(v.float() + float(epsilon))
    dx = dy * _channel_view(inv_std * s.float(), g.ndim, axis)
    centered = x_t.float() - _channel_view(m.float(), g.ndim, axis)
    dscale = (dy * centered).sum(dim=axes) * inv_std
    doffset = dy.sum(dim=axes)
    return [dx.to(g.dtype), dscale, doffset, empty, empty]


class _TfBNInferGrad:
    """TF 三方竞争类：入参名与 FusedBatchNormGradV3 对齐，返回 5 路输出。"""

    def __call__(
        instance,
        y_backprop=None,
        x=None,
        scale=None,
        reserve_space_1=None,
        reserve_space_2=None,
        reserve_space_3=None,
        epsilon=None,
        data_format=None,
        is_training=False,
        **kwargs,
    ):
        if y_backprop is None:
            y_backprop = kwargs.get("grads")
        if x is None:
            x = kwargs.get("x", kwargs.get("input"))
        if scale is None:
            scale = kwargs.get("weight")
        if reserve_space_1 is None:
            reserve_space_1 = kwargs.get("running_mean")
        if reserve_space_2 is None:
            reserve_space_2 = kwargs.get("batch_variance", kwargs.get("running_var"))
        if data_format is None:
            attrs = kwargs.get("attributes")
            data_format = (
                attrs.get("data_format", "NHWC") if isinstance(attrs, dict) else "NHWC"
            )
        if epsilon is None:
            epsilon = _resolve_epsilon(kwargs, default=0.0001)
        return _bn_grad_full_outputs(
            y_backprop,
            x,
            scale,
            reserve_space_1,
            reserve_space_2,
            float(epsilon),
            str(data_format),
        )


class BNInferGradKernelSpec:
    golden = staticmethod(bn_infer_grad_golden)
    third_party = {"torch": _TorchBNInferGrad}
    tolerance = _L0


# ─── 缺失通路（aclnn / torch / tf）的 golden 补齐 ──────────────────────
# 语义统一按 BNInferGrad 推理反向公式：
#   x_backprop = grads * scale / sqrt(batch_variance + epsilon)
# 各通路只是入口签名不同，计算核心复用 _compute。


def _resolve_epsilon(kwargs, default=0.0001):
    """epsilon/eps 兼容 CSV 属性、扁平 kwargs 与 attributes 嵌套三种下发形态。"""
    for name in ("epsilon", "eps"):
        value = kwargs.get(name)
        if value is not None:
            if isinstance(value, (list, tuple)) and value:
                value = value[0]
            return float(value)
    attrs = kwargs.get("attributes")
    if isinstance(attrs, dict):
        for name in ("epsilon", "eps"):
            value = attrs.get(name)
            if value is not None:
                if isinstance(value, (list, tuple)) and value:
                    value = value[0]
                return float(value)
    return default


def _resolve_format(kwargs):
    # TF 的 tensor_formats 通常是 ND，逻辑通道轴由 data_format 指定。
    attrs = kwargs.get("attributes")
    data_format = kwargs.get("data_format")
    if not data_format and isinstance(attrs, dict):
        data_format = attrs.get("data_format")
    if data_format:
        return str(data_format).upper().replace("FORMAT_", "")
    fmts = kwargs.get("tensor_formats") or kwargs.get("input_formats") or ()
    if not fmts:
        return (
            "NHWC" if "y_backprop" in kwargs or "reserve_space_2" in kwargs else "NCHW"
        )
    fmt = fmts if isinstance(fmts, str) else fmts[0]
    return str(fmt).upper().replace("FORMAT_", "")


def _pick_scale_variance(args, kwargs):
    """从各通路的入参布局中取出 (scale, batch_variance)。

    - aclnnBatchNormBackward: grads, input, weight, running_mean, running_var, ...
    - native_batch_norm_backward: grad_out, input, weight, running_mean, running_var, ...
    - FusedBatchNormGradV3: y_backprop, x, scale, reserve_space_1, reserve_space_2, reserve_space_3
    - Kernel 兼容调用: grads, scale, batch_variance
    """
    scale = (
        kwargs.get("weight")
        if kwargs.get("weight") is not None
        else kwargs.get("scale")
    )
    variance = None
    for key in (
        "running_var",
        "batch_variance",
        "variance",
        "running_variance",
        "reserve_space_2",
    ):
        if kwargs.get(key) is not None:
            variance = kwargs[key]
            break

    if len(args) >= 4:
        # aclnn / native_batch_norm_backward / FusedBatchNormGradV3 统一布局：
        # (input|x, scale|weight, mean, variance, ...)
        if scale is None:
            scale = args[1]
        if variance is None:
            variance = args[3]
    elif len(args) == 2:
        # Kernel 兼容布局 (grads, scale, batch_variance)
        if scale is None:
            scale = args[0]
        if variance is None:
            variance = args[1]
    elif len(args) == 1 and scale is None:
        scale = args[0]
    return scale, variance


def _resolve_output_mask(kwargs):
    for name in ("output_mask", "outputMask"):
        value = kwargs.get(name)
        if value is None and isinstance(kwargs.get("attributes"), dict):
            value = kwargs["attributes"].get(name)
        if value is not None:
            if isinstance(value, str):
                import ast

                value = ast.literal_eval(value)
            return [bool(item) for item in value]
    return None


def _pathway_bn_infer_grad_golden(grads=None, *args, **kwargs):
    # TF e2e 按算子入参关键字名下发（y_backprop/x/scale/reserve_space_*），
    # 首个位置参数 grads 取不到，需从关键字入参兜底。
    if grads is None:
        for name in ("y_backprop", "grad_output", "grad_out"):
            if kwargs.get(name) is not None:
                grads = kwargs[name]
                break
    if grads is None:
        raise TypeError(
            "BNInferGrad golden: missing grads input "
            "(expected grads/y_backprop/grad_output/grad_out)"
        )
    scale, variance = _pick_scale_variance(args, kwargs)
    result = _compute(
        grads,
        scale,
        variance,
        _resolve_epsilon(kwargs),
        _resolve_format(kwargs),
    )
    # aclnn 全 10-tensor 布局：grads + (input, weight, mean, var, save_mean,
    # save_invstd, out_grad_input, out_grad_weight, out_grad_bias)。推理反向
    # outputMask=[True,False,False]，禁用的 grad_weight/grad_bias 直接透传
    # 调用方传入的输出缓冲，只有 grad_input 由 golden 改写。
    mask = _resolve_output_mask(kwargs)
    if len(args) >= 9 and mask is not None and len(mask) >= 3:
        if mask[0] and not mask[1] and not mask[2]:
            return [result, args[7], args[8]]
    return [result]


class AclnnBNInferGradSpec:
    """aclnn 通路别名：按推理反向口径给出 x_backprop（单输出）。"""

    golden = staticmethod(_pathway_bn_infer_grad_golden)
    third_party = {"torch": _TorchBNInferGrad}
    tolerance = _L0


class TorchBNInferGradE2ESpec:
    """torch 单算子 / 图模式：native_batch_norm_backward(train=False) 的 grad_input。"""

    golden = staticmethod(_pathway_bn_infer_grad_golden)
    third_party = {"torch": _TorchBNInferGrad}
    tolerance = _L0


class TfBNInferGradE2ESpec:
    """TF 通路：FusedBatchNormGradV3(is_training=False) 的 x_backprop。

    golden 只比对 x_backprop；三方竞争类按原生 TF 5 路输出实现，保证
    cross_check 的 third_party 输出路数与 NPU 侧一致。
    """

    golden = staticmethod(_pathway_bn_infer_grad_golden)
    third_party = {"torch": _TfBNInferGrad}
    tolerance = _L0
