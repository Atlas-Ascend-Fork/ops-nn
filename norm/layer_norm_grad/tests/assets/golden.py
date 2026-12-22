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

"""LayerNormGrad golden（TTK kernel / GEIR / e2e 模式）。

kernel / GEIR 真值通路为 CPU 上的 torch.ops.aten.native_layer_norm_backward；
e2e 真值通路为 TensorFlow 实现（对齐原生 FusedLayerNormGrad 语义）。
全部输入先统一 cast 到同一计算精度再计算（cast 后整体升档，不混合）：
默认 fp32（与算子内部 fp32 累加一致）；开启 --golden-mode Promote 时
（框架把 fp32 入参升为 fp64，据此探测）整体用 fp64 算高精度真值。
输出再 cast 回目标 dtype。

注册关系（GEIR 模式按 op_name 复用 kernel 条目，框架无独立 geir 键）：
- kernel/GEIR : op_name = layer_norm_grad （框架规定 numpy 入/出参）
- e2e         : api_name = npu_device.npu_device.gen_npu_ops.fused_layer_norm_grad
                （原生 TF 接口 FusedLayerNormGrad，tf.Tensor 入/出参）

本算子无 aclnn API（仓内无 op_api）。

计算公式（与 README 一致）：
    rstd     = 1 / sqrt(variance + epsilon)
             epsilon 与 tiling 保持一致（layer_norm_grad_tiling_base.cpp）：
             原始 x 为 FLOAT 时 1e-12，否则 1e-5
    x_hat    = (x - mean) * rstd
    dy_gamma = dy * gamma
    pd_x     = (dy_gamma - (mean_N(dy_gamma) + x_hat * mean_N(dy_gamma * x_hat))) * rstd
    pd_gamma = sum_M(dy * x_hat)
    pd_beta  = sum_M(dy)
"""

import numpy as np
import torch

try:
    import ml_dtypes  # noqa: F401  导入后 numpy 才识别 "bfloat16" dtype 名
except ImportError:  # pragma: no cover
    ml_dtypes = None

__golden__ = {
    "kernel": {"layer_norm_grad": "layer_norm_grad_golden"},
}

__spec__ = {
    "layer_norm_grad": "LayerNormGradTestSpec",
    "npu_device.npu_device.gen_npu_ops.fused_layer_norm_grad": "TfLayerNormGradTestSpec",
}

# epsilon 取值与 tiling 一致（layer_norm_grad_tiling_base.cpp）：x 为 FLOAT 时 1e-12，否则 1e-5
_EPSILON_FP32 = 1e-12
_EPSILON_HALF = 1e-5


# ---------------------------------------------------------------------------
# 小工具（每个只做一件事）
# ---------------------------------------------------------------------------
def _np_to_torch(array):
    """kernel/GEIR 的 numpy 入参 → torch CPU 张量。

    bf16 特殊处理：ttk 用 ml_dtypes.bfloat16 表示 bf16 numpy 数组，
    torch.from_numpy 不认识它，需经 uint16 位视图无损转换。
    """
    array = np.ascontiguousarray(array)
    if ml_dtypes is not None and array.dtype == np.dtype(ml_dtypes.bfloat16):
        return torch.from_numpy(array.view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(array)


def _compute_dtype(*tensors):
    """计算精度：任一入参为 fp64 即 Promote 模式（框架把 fp32 升到了 fp64），
    整体用 fp64 算高精度真值；否则整体 fp32（对齐算子内部 fp32 累加）。"""
    for tensor in tensors:
        if tensor.dtype == torch.float64:
            return torch.float64
    return torch.float32


def _torch_to_numpy(tensor, dtype_name):
    """计算结果 → numpy 并 cast 到期望输出 dtype（bf16 依赖 ml_dtypes 注册的 dtype 名）。"""
    array = tensor.detach().cpu().numpy()
    return np.ascontiguousarray(array.astype(dtype_name, copy=False))


# ---------------------------------------------------------------------------
# kernel / GEIR golden（numpy 入/出参，框架规定）
# ---------------------------------------------------------------------------
def layer_norm_grad_golden(dy, x, variance, mean, gamma, **kwargs):
    """
    Kernel/GEIR golden for layer_norm_grad.
    参数名与顺序跟随 layer_norm_grad_def.cpp 输入（不含输出），本算子无属性。

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        [pd_x, pd_gamma, pd_beta]（numpy），三个输出恒必需（无 output_mask 属性）。
    """
    # ---- 1. 异常校验 ----
    for name, array in (
        ("dy", dy),
        ("x", x),
        ("variance", variance),
        ("mean", mean),
        ("gamma", gamma),
    ):
        if array is None:
            raise ValueError(f"input {name} must not be None (all inputs are REQUIRED)")

    # ---- 2. 前处理：numpy → torch，variance → rstd，统一 cast 到计算精度 ----
    dy_raw = _np_to_torch(dy)
    x_raw = _np_to_torch(x)
    variance_raw = _np_to_torch(variance)
    mean_raw = _np_to_torch(mean)
    gamma_raw = _np_to_torch(gamma)
    # epsilon 与 tiling 一致：原始 x 为 FLOAT 取 1e-12，否则 1e-5。须在 cast 前判断：
    # Promote 下 x/variance 同步升档，两者 dtype 相等即原始 x 为 FLOAT
    epsilon = _EPSILON_FP32 if x_raw.dtype == variance_raw.dtype else _EPSILON_HALF

    compute = _compute_dtype(dy_raw, x_raw, variance_raw, mean_raw, gamma_raw)
    dy_t = dy_raw.to(compute)
    x_t = x_raw.to(compute)
    variance_t = variance_raw.to(compute)
    mean_t = mean_raw.to(compute)
    gamma_t = gamma_raw.to(compute)
    rstd_t = 1.0 / torch.sqrt(variance_t + epsilon)
    # normalized_shape 即 gamma 的 shape（gamma 恒为 norm 轴 [R1..Rj]）
    normalized_shape = list(gamma_t.shape)

    # ---- 3. 计算：aten 真值 ----
    # aten 不接受 None bias，传零张量
    bias_t = torch.zeros_like(gamma_t)
    pd_x, pd_gamma, pd_beta = torch.ops.aten.native_layer_norm_backward(
        dy_t, x_t, normalized_shape, mean_t, rstd_t, gamma_t, bias_t, [True, True, True]
    )

    # ---- 4. 后处理：cast 到用例声明的输出 dtype → numpy ----
    out_dtypes = [str(d) for d in (kwargs.get("output_dtypes") or ())]
    outputs = []
    for i, result in enumerate((pd_x, pd_gamma, pd_beta)):
        if i < len(out_dtypes):
            outputs.append(_torch_to_numpy(result, out_dtypes[i]))
        else:
            outputs.append(_torch_to_numpy(result, "float32"))
    return outputs


class LayerNormGradTorchThirdParty:
    def __call__(self, dy, x, variance, mean, gamma, output_dtypes=None, **kwargs):
        epsilon = _EPSILON_FP32 if x.dtype == torch.float32 else _EPSILON_HALF
        rstd = torch.rsqrt(variance.float() + epsilon)
        weight = gamma.float()
        outputs = torch.ops.aten.native_layer_norm_backward(
            dy.float(),
            x.float(),
            gamma.shape,
            mean.float(),
            rstd,
            weight,
            torch.zeros_like(weight),
            [True, True, True],
        )
        dtypes = (x.dtype, gamma.dtype, gamma.dtype)
        if output_dtypes:
            dtypes = [getattr(torch, name) for name in output_dtypes]
        return [value.to(dtype) for value, dtype in zip(outputs, dtypes)]


class LayerNormGradTestSpec:
    golden = staticmethod(layer_norm_grad_golden)
    third_party = {"torch": LayerNormGradTorchThirdParty}


# ---------------------------------------------------------------------------
# e2e golden（npu_device fused_layer_norm_grad，tf.Tensor 入/出参）
# ---------------------------------------------------------------------------
def _epsilon_for(dtype):
    """x 为 FP32 取 1e-12，否则（FP16/BF16）取 1e-5（与 tiling 一致）。"""
    return _EPSILON_FP32 if "float32" in str(dtype).lower() else _EPSILON_HALF


def _layer_norm_grad_tf(dy, x, variance, mean, gamma, epsilon):
    """TensorFlow 实现 LayerNormGrad 语义，返回 [pd_x, pd_gamma, pd_beta]。

    dy/x/variance/mean/gamma 为 tf.Tensor。归约轴由 gamma 的秩推出：gamma 恒
    覆盖 x 尾部维度（normalized_suffix），故 normalized 维 = x 尾部
    len(gamma.shape) 个维度，batch 维 = 其余前导维度。整体升到计算精度
    （Promote 下 fp64，否则 fp32，对齐内核 fp32 累加）后按输出 dtype 回转
    （pd_x 随 x，pd_gamma/pd_beta 随 gamma）。
    """
    import tensorflow as tf

    rank = x.shape.rank
    gamma_rank = gamma.shape.rank
    norm_axes = list(range(rank - gamma_rank, rank))
    batch_axes = list(range(0, rank - gamma_rank))

    x_dtype = x.dtype
    gamma_dtype = gamma.dtype
    compute = (
        tf.float64
        if any(t.dtype == tf.float64 for t in (dy, x, variance, mean, gamma))
        else tf.float32
    )

    dy_c = tf.cast(dy, compute)
    x_c = tf.cast(x, compute)
    variance_c = tf.cast(variance, compute)
    mean_c = tf.cast(mean, compute)
    gamma_c = tf.cast(gamma, compute)

    rstd = tf.math.rsqrt(variance_c + tf.cast(epsilon, compute))
    x_hat = (x_c - mean_c) * rstd
    dy_g = dy_c * gamma_c

    pd_x_c = (
        dy_g
        - tf.reduce_mean(dy_g, axis=norm_axes, keepdims=True)
        - x_hat * tf.reduce_mean(dy_g * x_hat, axis=norm_axes, keepdims=True)
    ) * rstd

    if batch_axes:
        pd_gamma_c = tf.reduce_sum(dy_c * x_hat, axis=batch_axes)
        pd_beta_c = tf.reduce_sum(dy_c, axis=batch_axes)
    else:
        pd_gamma_c = dy_c * x_hat
        pd_beta_c = dy_c

    pd_x = tf.cast(pd_x_c, x_dtype)
    pd_gamma = tf.cast(pd_gamma_c, gamma_dtype)
    pd_beta = tf.cast(pd_beta_c, gamma_dtype)
    return [pd_x, pd_gamma, pd_beta]


class TfLayerNormGradRef:
    """E2E 三方标杆（cross_check）：参数名对齐 npu_device fused_layer_norm_grad。"""

    def __call__(self, dy, x, variance, mean, gamma, **kwargs):
        epsilon = _epsilon_for(getattr(x, "dtype", "float32"))
        return _layer_norm_grad_tf(dy, x, variance, mean, gamma, epsilon)


class TfLayerNormGradTestSpec:
    """E2E 流程：npu_device fused_layer_norm_grad（tf.Tensor 入/出）。

    e2e 的 FusedLayerNormGrad 各输入同 dtype（仅 FP16/FP32），故 epsilon 直接
    按 x 的 dtype 判定。
    """

    @staticmethod
    def golden(dy, x, variance, mean, gamma, **kwargs):
        epsilon = _epsilon_for(getattr(x, "dtype", "float32"))
        return _layer_norm_grad_tf(dy, x, variance, mean, gamma, epsilon)

    third_party = {"tf": TfLayerNormGradRef}
