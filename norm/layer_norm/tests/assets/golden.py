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

"""LayerNorm 算子测试规范（TTK TestSpec）。

kernel / GEIR = layer_norm（numpy 入/出）：真值用 TensorFlow 实现。
e2e = npu_device.compat.v1.estimator.npu_aicore_ops.layer_norm（原生 TF 接口
FusedLayerNorm，tf.Tensor 入/出）：真值同为 TensorFlow。

算子语义（与内核对齐）：

    norm_axis = begin_norm_axis（负值则 + rank 归一化）
    归约维 = [norm_axis, rank)
    mean = mean(x, 归约维)（keepdims，尾部维置 1）
    variance = mean((x - mean)^2, 归约维)（biased 总体方差）
    rstd = rsqrt(variance + epsilon)
    y = (x - mean) * rstd * gamma + beta

    输出：y（dtype 同 x）/ mean / variance（shape 尾部归约维置 1）。

fp16/bf16 输入抬 float32 中间精度计算后回转（对齐内核 float32 提升）。
"""

__spec__ = {
    "layer_norm": "LayerNormTestSpec",  # Kernel / GEIR
    "npu_device.compat.v1.estimator.npu_aicore_ops.layer_norm": "TfLayerNormTestSpec",  # E2E
}


def _layer_norm_tf(x, gamma, beta, begin_norm_axis, begin_params_axis, epsilon):
    """TensorFlow 实现 LayerNorm 算子语义，返回 [y, mean, variance]。

    x/gamma/beta 为 tf.Tensor。begin_params_axis 仅用于 gamma/beta 的广播
    形状约束（通常与 begin_norm_axis 一致），计算由 TF 广播自动完成。
    """
    import tensorflow as tf

    rank = x.shape.rank
    norm_axis = begin_norm_axis if begin_norm_axis >= 0 else begin_norm_axis + rank
    axes = list(range(norm_axis, rank))

    x_dtype = x.dtype
    gamma_dtype = gamma.dtype
    x_f32 = tf.cast(x, tf.float32) if x_dtype != tf.float32 else x
    gamma_f32 = tf.cast(gamma, tf.float32)
    beta_f32 = tf.cast(beta, tf.float32)
    eps = tf.cast(epsilon, tf.float32)

    mean = tf.reduce_mean(x_f32, axis=axes, keepdims=True)
    variance = tf.reduce_mean(tf.square(x_f32 - mean), axis=axes, keepdims=True)
    if any(int(x.shape[a]) == 0 for a in axes):
        # 空归约维：TF reduce_mean 返回 NaN，内核侧对空归约维写出 0，须显式置 0。
        mean = tf.zeros_like(mean)
        variance = tf.zeros_like(variance)
    rstd = tf.math.rsqrt(variance + eps)
    y_f32 = (x_f32 - mean) * rstd * gamma_f32 + beta_f32

    y = tf.cast(y_f32, x_dtype) if x_dtype != tf.float32 else y_f32
    mean_out = tf.cast(mean, gamma_dtype) if gamma_dtype != tf.float32 else mean
    var_out = tf.cast(variance, gamma_dtype) if gamma_dtype != tf.float32 else variance
    return [y, mean_out, var_out]


def _parse_attrs(kwargs):
    begin_norm_axis = kwargs.get("begin_norm_axis", 0)
    begin_params_axis = kwargs.get("begin_params_axis", 0)
    epsilon = kwargs.get("epsilon", 1e-12)
    return int(begin_norm_axis), int(begin_params_axis), float(epsilon)


class LayerNormTfRef:
    """TensorFlow 三方标杆（cross_check）：参数名对齐 layer_norm 输入。"""

    def __call__(
        self,
        x,
        gamma,
        beta,
        begin_norm_axis=0,
        begin_params_axis=0,
        epsilon=1e-12,
        **kwargs,
    ):
        return _layer_norm_tf(
            x, gamma, beta, begin_norm_axis, begin_params_axis, epsilon
        )


class LayerNormTestSpec:
    """kernel / GEIR 流程：numpy 入/出，用 TensorFlow 实现。"""

    @staticmethod
    def golden(x, gamma, beta, **kwargs):
        """numpy 入/出，返回 [y, mean, variance]。"""
        import tensorflow as tf

        begin_norm_axis, begin_params_axis, epsilon = _parse_attrs(kwargs)
        xt = tf.convert_to_tensor(x)
        gt = tf.convert_to_tensor(gamma)
        bt = tf.convert_to_tensor(beta)
        outs = _layer_norm_tf(xt, gt, bt, begin_norm_axis, begin_params_axis, epsilon)
        return [o.numpy() if hasattr(o, "numpy") else o for o in outs]

    # 三方标杆：TF 实现
    third_party = {"tf": LayerNormTfRef}


class TfLayerNormRef:
    """E2E 三方标杆：参数名对齐 npu_device FusedLayerNorm。"""

    def __call__(
        self,
        x,
        gamma,
        beta,
        begin_norm_axis=0,
        begin_params_axis=0,
        epsilon=1e-07,
        **kwargs,
    ):
        return _layer_norm_tf(
            x, gamma, beta, int(begin_norm_axis), int(begin_params_axis), float(epsilon)
        )


class TfLayerNormTestSpec:
    """E2E 流程：npu_device FusedLayerNorm（tf.Tensor 入/出）。

    FusedLayerNorm 的 OpDef 将 begin_norm_axis/begin_params_axis/epsilon 声明为
    Tensor，TTK 按位置参数传入（scalar fallback 为 python 标量），故签名显式
    列出这三个参数位。
    """

    @staticmethod
    def golden(
        x, gamma, beta, begin_norm_axis=0, begin_params_axis=0, epsilon=1e-07, **kwargs
    ):
        return _layer_norm_tf(
            x, gamma, beta, int(begin_norm_axis), int(begin_params_axis), float(epsilon)
        )

    third_party = {"tf": TfLayerNormRef}
