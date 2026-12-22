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

"""BatchNorm 算子测试规范（TTK TestSpec）。

kernel / GEIR = batch_norm（numpy 入/出）：真值用 TensorFlow 实现。
e2e = tf.raw_ops.FusedBatchNormV3（tf.Tensor 入/出）：真值同为 TensorFlow。

算子语义（与内核对齐，kernel/e2e 上板验证一致）：

训练（is_training=True）：
    batch_mean = mean(x, 除通道维外全部维度)
    biased_var = mean((x - batch_mean)^2, 除通道维外全部维度)
    rstd = rsqrt(biased_var + epsilon)
    y = (x - batch_mean) * rstd * scale + offset
    running 统计更新（momentum = exponential_avg_factor）：
        mean/variance 未提供时（或 factor≈1.0）→ 输出 batch 统计（Bessel 校正方差）；
        否则 → factor*batch 统计 + (1-factor)*输入 running 统计。
    输出：y / batch_mean(running) / batch_variance(running) /
          reserve_space_1(batch_mean) / reserve_space_2(rstd) / reserve_space_3(不比较)

推理（is_training=False）：
    rstd = rsqrt(variance + epsilon)
    y = (x - mean) * rstd * scale + offset
    输出：y / mean / variance / mean / variance / reserve_space_3(不比较)

e2e 场景直接调用原生 TF 接口 tf.raw_ops.FusedBatchNormV3 作真值；原生 TF 的
reserve_space_1/2/3 语义与内核不同（TF 训练态 reserve_space_2 为 biased
variance、推理态为未初始化垃圾；内核训练态为 rstd、推理态为 variance），故
reserve_space_1/2 按内核语义换算，reserve_space_3 恒 None 抑制比较。
"""

__spec__ = {
    "batch_norm": "BatchNormTestSpec",  # Kernel / GEIR
    "tf.raw_ops.FusedBatchNormV3": "TfFusedBatchNormV3TestSpec",  # E2E
}


def _channel_axis(data_format, rank):
    """NHWC/NDHWC 通道在最后一维，其余（NCHW/NCDHW/ND）在维 1。"""
    if data_format in ("NHWC", "NDHWC"):
        return rank - 1
    return 1


def _isclose_one(value):
    return abs(float(value) - 1.0) < 1e-6


def _batch_norm_tf(
    x,
    scale,
    offset,
    mean,
    variance,
    epsilon,
    data_format,
    is_training,
    exponential_avg_factor,
):
    """TensorFlow 实现 BatchNorm 算子语义。

    x/scale/offset/mean/variance 为 tf.Tensor（mean/variance 可为 None）。
    返回 [y, batch_mean, batch_variance, reserve_space_1, reserve_space_2,
    reserve_space_3]，其中 reserve_space_3 恒为 None（内核不写，抑制比较）。
    """
    import tensorflow as tf

    rank = x.shape.rank
    axis = _channel_axis(data_format, rank)
    reduce_axes = [i for i in range(rank) if i != axis]

    reduce_count = 1
    for i in reduce_axes:
        reduce_count *= int(x.shape[i])

    param_shape = [1] * rank
    param_shape[axis] = -1

    x_dtype = x.dtype
    x_f32 = tf.cast(x, tf.float32) if x_dtype != tf.float32 else x
    scale_f32 = tf.cast(scale, tf.float32)
    offset_f32 = tf.cast(offset, tf.float32)
    eps = tf.cast(epsilon, tf.float32)

    if is_training:
        batch_mean = tf.reduce_mean(x_f32, axis=reduce_axes, keepdims=True)
        centered = x_f32 - batch_mean
        biased_var = tf.reduce_mean(
            tf.square(centered), axis=reduce_axes, keepdims=True
        )
        rstd = tf.math.rsqrt(biased_var + eps)

        y_f32 = centered * rstd * tf.reshape(scale_f32, param_shape) + tf.reshape(
            offset_f32, param_shape
        )

        # running 统计更新：方差用 Bessel 校正（reduce_count<=1 时退化为 biased）。
        n = tf.cast(reduce_count, tf.float32)
        correction = tf.where(n > 1.0, n / (n - 1.0), tf.ones_like(n))
        unbiased = biased_var * correction

        use_running = (
            mean is not None
            and variance is not None
            and not _isclose_one(exponential_avg_factor)
        )
        if use_running:
            momentum = tf.cast(exponential_avg_factor, tf.float32)
            mean_r = tf.reshape(tf.cast(mean, tf.float32), param_shape)
            var_r = tf.reshape(tf.cast(variance, tf.float32), param_shape)
            out_mean = momentum * batch_mean + (1.0 - momentum) * mean_r
            out_var = momentum * unbiased + (1.0 - momentum) * var_r
        else:
            out_mean = batch_mean
            out_var = unbiased

        y = tf.cast(y_f32, x_dtype) if x_dtype != tf.float32 else y_f32
        return [
            y,
            tf.reshape(out_mean, [-1]),
            tf.reshape(out_var, [-1]),
            tf.reshape(batch_mean, [-1]),
            tf.reshape(rstd, [-1]),
            None,
        ]

    mean_r = tf.reshape(tf.cast(mean, tf.float32), param_shape)
    var_r = tf.reshape(tf.cast(variance, tf.float32), param_shape)
    rstd = tf.math.rsqrt(var_r + eps)
    y_f32 = (x_f32 - mean_r) * rstd * tf.reshape(scale_f32, param_shape) + tf.reshape(
        offset_f32, param_shape
    )
    y = tf.cast(y_f32, x_dtype) if x_dtype != tf.float32 else y_f32
    mean_1d = tf.reshape(mean_r, [-1])
    var_1d = tf.reshape(var_r, [-1])
    return [y, mean_1d, var_1d, mean_1d, var_1d, None]


def _parse_attrs(kwargs):
    epsilon = kwargs.get("epsilon", 1e-4)
    data_format = kwargs.get("data_format", "NHWC")
    is_training = kwargs.get("is_training", True)
    exponential_avg_factor = kwargs.get("exponential_avg_factor", 1.0)
    return (
        float(epsilon),
        str(data_format),
        bool(is_training),
        float(exponential_avg_factor),
    )


def batch_norm_e2e_golden(
    x,
    scale,
    offset,
    mean,
    variance,
    *,
    epsilon=1e-4,
    data_format="NHWC",
    is_training=True,
    exponential_avg_factor=1.0,
    **kwargs,
):
    """e2e golden：调用原生 TF 接口 tf.raw_ops.FusedBatchNormV3。

    y / batch_mean / batch_variance 直接取原生 op 输出。原生 TF 的
    reserve_space_1/2/3 语义与 BatchNorm 内核不一致（TF 训练态
    reserve_space_2 为 biased variance、推理态为未初始化垃圾；内核训练态为
    rstd、推理态为 variance），故 reserve_space_1/2 按内核语义换算，
    reserve_space_3 恒 None 抑制比较。
    """
    import tensorflow as tf

    x_t = tf.convert_to_tensor(x)
    x_dtype = x_t.dtype
    # tf 2.6 的 FusedBatchNormV3 CPU 实现不支持 bf16 x（返回空张量），升 fp32
    # 计算，y 再回转 x 原 dtype（与内核 fp32 中间精度对齐）。
    x_op = tf.cast(x_t, tf.float32) if x_dtype == tf.bfloat16 else x_t
    # FusedBatchNormV3 的 x 走 T 属性（half/bfloat16/float），scale/offset/
    # mean/variance 走 U 属性（仅 bfloat16/float，不含 half），TF 不自动插
    # cast；CSV 中 x 为 fp16/bf16 而参数为 fp32 时会 dtype 不匹配（fp16 参数
    # 更会触发 U 属性非法）。统一把参数 cast 到 fp32（内核亦以 fp32 累积参数）。
    scale_op = tf.cast(tf.convert_to_tensor(scale), tf.float32)
    offset_op = tf.cast(tf.convert_to_tensor(offset), tf.float32)
    mean_op = tf.cast(tf.convert_to_tensor(mean), tf.float32)
    variance_op = tf.cast(tf.convert_to_tensor(variance), tf.float32)

    y, batch_mean, batch_variance, raw_rs1, raw_rs2, _ = tf.raw_ops.FusedBatchNormV3(
        x=x_op,
        scale=scale_op,
        offset=offset_op,
        mean=mean_op,
        variance=variance_op,
        epsilon=float(epsilon),
        data_format=str(data_format),
        is_training=bool(is_training),
        exponential_avg_factor=float(exponential_avg_factor),
    )
    if y.dtype != x_dtype:
        y = tf.cast(y, x_dtype)
    if is_training:
        # 内核训练态 reserve_space_2 = rstd = 1/sqrt(biased_var + eps)；raw op
        # 的 reserve_space_2 即 biased variance，据此换算 rstd。
        eps_t = tf.constant(float(epsilon), tf.float32)
        rs1 = batch_mean
        rs2 = tf.math.rsqrt(tf.cast(raw_rs2, tf.float32) + eps_t)
    else:
        # 内核推理态 reserve_space_1/2 = mean / variance；raw op 推理态输出
        # batch_mean/batch_variance 即等于输入 mean/variance。
        rs1 = batch_mean
        rs2 = batch_variance
    return [y, batch_mean, batch_variance, rs1, rs2, None]


class BatchNormTfRef:
    """TensorFlow 三方标杆（cross_check）：参数名对齐 batch_norm 输入。

    训练态 mean/variance 可缺省（None）。
    """

    def __call__(self, x, scale, offset, mean=None, variance=None, **kwargs):
        epsilon, data_format, is_training, factor = _parse_attrs(kwargs)
        return _batch_norm_tf(
            x, scale, offset, mean, variance, epsilon, data_format, is_training, factor
        )


class BatchNormTestSpec:
    """kernel / GEIR 流程：numpy 入/出，用 TensorFlow 实现。"""

    @staticmethod
    def golden(x, scale, offset, mean=None, variance=None, **kwargs):
        """numpy 入/出，返回 6 输出列表（reserve_space_3 恒 None 抑制比较）。"""
        import tensorflow as tf

        epsilon, data_format, is_training, factor = _parse_attrs(kwargs)
        xt = tf.convert_to_tensor(x)
        st = tf.convert_to_tensor(scale)
        ot = tf.convert_to_tensor(offset)
        mt = tf.convert_to_tensor(mean) if mean is not None else None
        vt = tf.convert_to_tensor(variance) if variance is not None else None
        outs = _batch_norm_tf(
            xt, st, ot, mt, vt, epsilon, data_format, is_training, factor
        )
        return [o.numpy() if hasattr(o, "numpy") else o for o in outs]

    # 三方标杆：TF 实现
    third_party = {"tf": BatchNormTfRef}


class TfFusedBatchNormV3TestSpec:
    """E2E 流程：tf.raw_ops.FusedBatchNormV3（原生 TF 接口）。"""

    golden = staticmethod(batch_norm_e2e_golden)
    third_party = {"tf": "tf.raw_ops.FusedBatchNormV3"}
