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
"""Softsign golden：Kernel、GEIR 与 TensorFlow 通路测试规范。

softsign(x) = x / (1 + |x|)，逐元素计算，输出值域 (-1, 1)。

golden 采用 TensorFlow 参考实现 ``tf.nn.softsign``，class 形态按通路分
三类，签名与各通路的按名绑定键一致（单输入单参数实名）：

- ``SoftsignGolden``：Kernel/GEIR 通路 golden，numpy 输入（键 ``x``，
  def.cpp 输入名），``__call__`` 返回 numpy 数组；
- ``SoftsignTfGolden``：Kernel/GEIR/ACLNN 通路 third_party 类（远端三方
  腿，键 ``x``），输入 TF 张量（``tf.convert_to_tensor`` 对 numpy 兼容），
  ``__call__`` 返回 TF 张量；
- ``SoftsignTfE2EGolden``：TF-e2e 通路 golden 与三方腿（键 ``features``，
  ``tf.nn.softsign`` 签名参数名），输入输出形态同 ``SoftsignTfGolden``。

fp16/bf16 输入在 ``__init__`` 中升 FP32（cast 前置，性能采集仅计时
``__call__`` 的纯计算），``__call__`` 在 FP32 域计算并按 RNE 舍入回投
原 dtype；fp32/fp64 原样直算。输入规范化与升格、计算与回投分别为模块
级 ``_tf_softsign_setup`` / ``_tf_softsign_y`` 单份共享。
"""

__spec__ = {
    "softsign": "SoftsignKernelSpec",
    "Softsign": "SoftsignKernelSpec",
    "tf.nn.softsign": "SoftsignTensorFlowSpec",
}

_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
    "float64": {"standard": "isclose"},
}


def _load_tf():
    """延迟导入 TensorFlow（交付件 import 纪律）。"""
    import tensorflow as tf

    return tf


def _tf_softsign_setup(t):
    """输入规范化与 FP32 域升格（三类共享）：返回 (原 dtype, 计算域张量)。

    ``tf.convert_to_tensor`` 对 TF 张量恒等、对 numpy 数组转换；fp16/bf16
    升 FP32（精确值域扩展，无舍入），fp32/fp64 原样。
    """
    tf = _load_tf()
    t = tf.convert_to_tensor(t)
    return t.dtype, (
        t if t.dtype in (tf.float32, tf.float64) else tf.cast(t, tf.float32)
    )


def _tf_softsign_y(dtype, x):
    """FP32 域计算并按 RNE 回投原 dtype（三类共享），返回 TF 张量。"""
    tf = _load_tf()
    y = tf.nn.softsign(x)
    return y if dtype in (tf.float32, tf.float64) else tf.cast(y, dtype)


class SoftsignGolden:
    """Kernel/GEIR 通路 golden：numpy 输入（键 ``x``），返回 numpy 数组。"""

    def __init__(self, x):
        self._dtype, self._x = _tf_softsign_setup(x)

    def __call__(self):
        return _tf_softsign_y(self._dtype, self._x).numpy()


class SoftsignTfGolden:
    """Kernel/GEIR/ACLNN 通路 third_party 类（远端三方腿，键 ``x``）。

    输入 TF 张量（``tf.convert_to_tensor`` 对 numpy 兼容），返回 TF
    张量；与 golden 同域（FP32 计算 + RNE 回投）。
    """

    def __init__(self, x):
        self._dtype, self._x = _tf_softsign_setup(x)

    def __call__(self):
        return _tf_softsign_y(self._dtype, self._x)


class SoftsignTfE2EGolden:
    """TF-e2e 通路 golden 与三方腿（键 ``features``，tf.nn.softsign 签名名）。

    输入输出形态与计算域同 ``SoftsignTfGolden``。
    """

    def __init__(self, features):
        self._dtype, self._x = _tf_softsign_setup(features)

    def __call__(self):
        return _tf_softsign_y(self._dtype, self._x)


class SoftsignKernelSpec:
    """Kernel/GEIR 通路：golden 为 TF 参考实现（numpy 输入形态）。

    third_party 类形态：远端 server 按 def.cpp 输入名 ``x`` 实例化
    ``SoftsignTfGolden``（__init__ cast 升 FP32 + __call__ 纯计算），三方
    腿与 golden 同 FP32 域。
    """

    golden = SoftsignGolden
    third_party = {"tf": SoftsignTfGolden}
    tolerance = _TOLERANCE


class SoftsignTensorFlowSpec:
    """TF 通路（tf.nn.softsign）：golden 为 TF 参考实现（TF 张量输入形态）。

    golden 与 third_party 均为 ``SoftsignTfE2EGolden``（e2e 路按
    ``tf.nn.softsign`` 签名参数名 ``features`` 绑定）。
    """

    golden = SoftsignTfE2EGolden
    third_party = {"tf": SoftsignTfE2EGolden}
    tolerance = _TOLERANCE
