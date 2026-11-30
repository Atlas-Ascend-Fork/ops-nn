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
"""ApplyFtrl：真实 TensorFlow ApplyFtrl V1 参考 + XPU 三方标杆。

主干参考实现（来源：operator-artifacts 58597ec06344f5920f49e26ba203d16ba7a47592，
InplaceApplyFtrl(ApplyFtrl)/Golden/golden_thirdparty.py）保留不变：
8 个同 dtype 输入，use_locking=False，单显式输出 var；内部真实计算三态。
F16/BF16 reference 升 F32，实际 F32/F64 保持，尊重 TTK Promote 后的实际输入。
TensorFlow 延迟导入；Graph/Session/RefVariable 均为局部，不改变全局 eager 状态。

本轮移植补齐通路（不改参考数值口径）：
  - __spec__ 增加 GE 类型名键 "ApplyFtrl"（op_graph REG_OP(ApplyFtrl)），与
    "apply_ftrl" 共同指向同一 TestSpec；
  - third_party 仅保留 tf 一条腿：cross_check 的语义是在 XPU 环境运行第三方
    标杆，与 CPU（golden）、NPU（DUT）交叉比对，故第三方标杆即 TF 官方
    更新本身 —— 在输入 Tensor 所在设备调用 ResourceApplyFtrl（与
    tf.raw_ops.ApplyFtrl 同一 FTRL V1 数学），不使用基础算子拼接；
  - tolerance 默认使用 mix_tolerance 判据（CSV 内每用例 precision_tolerances /
    absolute_precision 为 legacy 命名空间注入，mix_tolerance 不消费、未放宽）；
    third_party 的三方交叉比对可经 CLI --compare 显式启用。
"""

import numpy as np


__spec__ = {
    "apply_ftrl": "ApplyFtrlTestSpec",
    "ApplyFtrl": "ApplyFtrlTestSpec",
}

# Keep the legacy TTK loader working: newer runners resolve ``__spec__``, older
# probes only inspect ``__golden__``. Both may coexist; ``__spec__`` wins.
__golden__ = {"kernel": {"apply_ftrl": "apply_ftrl_golden"}}

_INPUT_NAMES = ("var", "accum", "linear", "grad", "lr", "l1", "l2", "lr_power")
_DTYPES = ("float16", "bfloat16", "float32")

# tolerance 默认使用 mix_tolerance 判据（CSV 内每用例 precision_tolerances /
# absolute_precision 为 legacy 命名空间注入，mix_tolerance 不消费、未放宽）；
# third_party 三方交叉比对可经 CLI --compare 显式启用。
_TOLERANCE = {
    "float32": {"standard": "mix_tolerance"},
    "float16": {"standard": "mix_tolerance"},
    "bfloat16": {"standard": "mix_tolerance"},
}

_TF = None


def _tf():
    """Lazily import TensorFlow (quiet) so plugin discovery stays cheap."""
    global _TF
    if _TF is None:
        import tensorflow as tf

        tf.get_logger().setLevel("ERROR")
        _TF = tf
    return _TF


def _validate_numpy(inputs, use_locking):
    if use_locking:
        raise ValueError("ApplyFtrl only supports use_locking=False")
    dtype = inputs[0].dtype
    if dtype.name not in _DTYPES + ("float64",):
        raise TypeError("ApplyFtrl reference supports float16/bfloat16/float32/float64")
    if any(x.dtype != dtype for x in inputs):
        raise TypeError("All ApplyFtrl inputs must have the same dtype")
    if any(x.shape != inputs[0].shape for x in inputs[1:4]):
        raise ValueError("var, accum, linear and grad must have the same shape")
    if any(x.size != 1 for x in inputs[4:]):
        raise ValueError("FTRL scalar inputs must contain exactly one element")


def _compute_tf(inputs):
    """Run the real Ref ApplyFtrl once, then read its updated three states."""
    import tensorflow as tf

    var, accum, linear, grad, lr, l1, l2, lr_power = inputs
    tf_dtype = tf.as_dtype(var.dtype)
    graph = tf.compat.v1.Graph()
    with graph.as_default(), tf.device("/CPU:0"):
        v = tf.compat.v1.Variable(var, dtype=tf_dtype, use_resource=False)
        a = tf.compat.v1.Variable(accum, dtype=tf_dtype, use_resource=False)
        lin = tf.compat.v1.Variable(linear, dtype=tf_dtype, use_resource=False)
        var_op = tf.raw_ops.ApplyFtrl(
            var=v,
            accum=a,
            linear=lin,
            grad=tf.constant(grad, dtype=tf_dtype),
            lr=tf.constant(lr.reshape(()), dtype=tf_dtype),
            l1=tf.constant(l1.reshape(()), dtype=tf_dtype),
            l2=tf.constant(l2.reshape(()), dtype=tf_dtype),
            lr_power=tf.constant(lr_power.reshape(()), dtype=tf_dtype),
            use_locking=False,
            multiply_linear_by_lr=False,
        )
        init = tf.compat.v1.global_variables_initializer()
        config = tf.compat.v1.ConfigProto(
            intra_op_parallelism_threads=1, inter_op_parallelism_threads=1
        )
        with tf.compat.v1.Session(graph=graph, config=config) as sess:
            sess.run(init)
            var_new = sess.run(var_op)
            accum_new, linear_new = sess.run((a, lin))
    return tuple(np.array(x, copy=True) for x in (var_new, accum_new, linear_new))


def _reference_states(
    var, accum, linear, grad, lr, l1, l2, lr_power, *, use_locking=False
):
    inputs = tuple(
        np.asarray(x) for x in (var, accum, linear, grad, lr, l1, l2, lr_power)
    )
    _validate_numpy(inputs, use_locking)
    input_dtype = inputs[0].dtype
    reference_dtype = (
        np.float32 if input_dtype.name in ("float16", "bfloat16") else input_dtype
    )
    # TTK 直接传 NumPy 输入：所有 TF 初值必须独立；不因模式标签再升/降精度。
    private_inputs = tuple(
        np.array(x, dtype=reference_dtype, order="C", copy=True) for x in inputs
    )
    return _compute_tf(private_inputs)


def apply_ftrl_golden(
    var, accum, linear, grad, lr, l1, l2, lr_power, *, use_locking=False, **kwargs
):
    """Kernel/GEIR golden：三态计算只映射单个显式输出 var。"""
    var_new, _, _ = _reference_states(
        var, accum, linear, grad, lr, l1, l2, lr_power, use_locking=use_locking
    )
    # 有 metadata 时按本次调用声明的输出 dtype 转换；直接调用回到 var dtype。
    # Promote 的原输出 dtype 由隔离 runtime 在上下文恢复后完整转换。
    output_dtypes = kwargs.get("output_dtypes")
    output_dtype = np.asarray(var).dtype
    if output_dtypes is not None:
        if len(output_dtypes) != 1:
            raise ValueError("ApplyFtrl requires exactly one output dtype")
        output_dtype = np.dtype(output_dtypes[0])
        if output_dtype.name not in _DTYPES + ("float64",):
            raise TypeError("Unsupported ApplyFtrl output dtype")
    return [var_new.astype(output_dtype, copy=False)]


class _TfApplyFtrl:
    """TF third-party provider: the official ApplyFtrl update on the XPU.

    cross_check runs the third-party benchmark on the device where TTK placed
    the input tensors and compares NPU (DUT) vs CPU golden vs XPU third party.
    tf.raw_ops.ResourceApplyFtrl implements the same FTRL V1 update as
    tf.raw_ops.ApplyFtrl and accepts eager provider Tensors without a
    numpy/CPU graph boundary, so the computation stays on the assigned device
    and nothing is pulled back to the host.

    Returns ONE tensor (var), matching the single Output() of the op def;
    accum / linear are in-place optimizer states of the provider, not
    compared outputs.
    """

    def __call__(
        self,
        var,
        accum,
        linear,
        grad,
        lr,
        l1,
        l2,
        lr_power,
        *,
        use_locking=False,
        **kwargs,
    ):
        tf = _tf()

        if use_locking:
            raise ValueError("ApplyFtrl third_party only supports use_locking=False")
        inputs = (var, accum, linear, grad, lr, l1, l2, lr_power)
        if not all(tf.is_tensor(value) for value in inputs):
            raise TypeError("TF third_party requires provider Tensor inputs")
        if var.dtype not in (tf.float16, tf.bfloat16, tf.float32, tf.float64):
            raise TypeError("ApplyFtrl third_party requires floating-point inputs")
        for name, value in zip(_INPUT_NAMES, inputs):
            if value.dtype != var.dtype:
                raise TypeError(f"{name} must have the same dtype as var")
            if value.device != var.device:
                raise ValueError(f"{name} must be on the same device as var")
        if var.shape.rank > 8:
            raise ValueError("ApplyFtrl state rank must be at most 8")
        if any(value.shape != var.shape for value in inputs[1:4]):
            raise ValueError("var, accum, linear and grad must have the same shape")
        for name, value in zip(_INPUT_NAMES[4:], inputs[4:]):
            if value.shape not in ((), (1,)):
                raise ValueError(f"{name} must be a scalar (0D) or shape [1]")

        # Keep all resources and scalar reshapes on the remotely assigned device.
        with tf.device(var.device):
            compute_inputs = (
                [tf.cast(value, tf.float32) for value in inputs]
                if var.dtype in (tf.float16, tf.bfloat16)
                else list(inputs)
            )
            states = [
                tf.Variable(value, trainable=False) for value in compute_inputs[:3]
            ]
            if any(state.device != var.device for state in states):
                raise RuntimeError(
                    "TF third_party resources moved off the input device"
                )
            update = tf.raw_ops.ResourceApplyFtrl(
                var=states[0].handle,
                accum=states[1].handle,
                linear=states[2].handle,
                grad=compute_inputs[3],
                lr=tf.reshape(compute_inputs[4], ()),
                l1=tf.reshape(compute_inputs[5], ()),
                l2=tf.reshape(compute_inputs[6], ()),
                lr_power=tf.reshape(compute_inputs[7], ()),
                use_locking=False,
            )
            with tf.control_dependencies([] if update is None else [update]):
                outputs = [tf.cast(states[0].read_value(), var.dtype)]
            if any(value.device != var.device for value in outputs):
                raise RuntimeError("TF third_party outputs moved off the input device")
            return outputs


class ApplyFtrlTestSpec:
    """Kernel/GEIR 共用；三态计算只映射单个显式输出 var。"""

    golden = staticmethod(apply_ftrl_golden)

    third_party = {
        "tf": _TfApplyFtrl,
    }
    tolerance = _TOLERANCE


# 通路交付情况
# 已注册: kernel + GEIR —— __spec__ 同时注册 CSV op_name "apply_ftrl" 与
#   op_graph REG_OP 类型名 "ApplyFtrl"，两者指向同一 ApplyFtrlTestSpec。
#   __golden__ 保留旧 loader 的 kernel 键。
# 参考实现: 主干 operator-artifacts 适配原样保留（tf.raw_ops.ApplyFtrl, V1
#   multiply_linear_by_lr=False，隔离 Graph/Session/RefVariable，一次执行读回
#   var/accum/linear 三态，非 NumPy 公式）。本轮未改公式、未改输出数。
# 输出数: 仍只返回 1 个显式输出 var —— @apply_ftrl_def.cpp 只声明 Output("var")，
#   accum / linear 是 device 原位状态，不是参与比对的输出。
# aclnn: 不注册 —— 标准安装包 libopapi.so 无 aclnnApplyFtrlGetWorkspaceSize 符号
#   （正式目录 ExtendCfgInfo 产出的是 Inner 接口；experimental 下的手写 op_api
#   需自定义算子包）。源码存在不等于标准包已部署；解除阻塞需在部署后的
#   libopapi.so 上复测符号并核对签名，属待验证，不等于永久不支持。
# e2e: 不注册 —— framework/apply_ftrl_tf_plugin.cpp 是 CANN 侧图转换映射，
#   tf.raw_ops.ApplyFtrl 本身可用，但当前环境无 Ascend TF adapter(tfplugin /
#   npu_device)，无法证明 TF 图下沉命中，记为待验证。
# 三方腿: 仅 tf 一条 —— cross_check 的语义是在 XPU 环境运行第三方标杆，与
#   CPU（golden）、NPU（DUT）交叉比对，独立性来自环境而非算法改写；第三方标杆
#   即 TF 官方 FTRL V1 更新（ResourceApplyFtrl，与 tf.raw_ops.ApplyFtrl 同一
#   数学），计算保持在输入 Tensor 所在设备，不回落 host/numpy，输出仅 var。
# GPU 三方实跑: 当前环境 ttk remote 未配置 endpoint，third_party 已声明但三方比对
#   结果记为未验证 —— 不等于不支持，也不等于已通过。
