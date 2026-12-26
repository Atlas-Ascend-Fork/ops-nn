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
import zlib

import tensorflow as tf

__spec__ = {
    "broadcast_gradient_args": "BroadcastGradientArgsKernelSpec",
    "BroadcastGradientArgs": "BroadcastGradientArgsKernelSpec",
    "aclnnBroadcastGradientArgs": "BroadcastGradientArgsAclnnSpec",
    "tf.raw_ops.BroadcastGradientArgs": "BroadcastGradientArgsE2eSpec",
}

__input__ = {
    "kernel": {
        "broadcast_gradient_args": "broadcast_gradient_args_input",
        "BroadcastGradientArgs": "broadcast_gradient_args_input",
    },
    "e2e": {
        "tf.raw_ops.BroadcastGradientArgs": "broadcast_gradient_args_e2e_input",
        "tensorflow.raw_ops.BroadcastGradientArgs": "broadcast_gradient_args_e2e_input",
    },
}


def _to_numpy(t):
    if isinstance(t, np.ndarray):
        return t
    try:
        return t.numpy()
    except (AttributeError, NotImplementedError):
        pass
    # 符号化 TF 张量（图模式）：经 session 求值后返回 numpy
    try:
        import tensorflow as _tf

        if isinstance(t, (_tf.Tensor, _tf.Variable)):
            with _tf.compat.v1.Session() as sess:
                return sess.run(t)
    except Exception:
        pass
    return np.asarray(t)


def _broadcast_gradient_args(x1, x2):
    """
    调用 tensorflow tf.raw_ops.BroadcastGradientArgs 计算 golden。
    x1/x2 为 numpy.ndarray，返回 (y1, y2) 两个 numpy.ndarray，
    dtype 与输入保持一致。
    """
    graph = tf.Graph()
    with graph.as_default():
        x1_tensor = tf.compat.v1.placeholder(shape=x1.shape, dtype=x1.dtype)
        x2_tensor = tf.compat.v1.placeholder(shape=x2.shape, dtype=x2.dtype)
        out = tf.raw_ops.BroadcastGradientArgs(s0=x1_tensor, s1=x2_tensor)
    with tf.compat.v1.Session(graph=graph) as sess:
        res = sess.run(out, feed_dict={x1_tensor: x1, x2_tensor: x2})
    return res[0].astype(x1.dtype), res[1].astype(x2.dtype)


class BroadcastGradientArgsKernelSpec:
    """Kernel / GEIR 流程 — golden 收到 numpy.ndarray"""

    third_party = {"tf": "tf.raw_ops.BroadcastGradientArgs"}

    tolerance = {
        "int32": {"standard": "binary_equal"},
        "int64": {"standard": "binary_equal"},
    }

    def golden(x1, x2, **kwargs):
        return list(_broadcast_gradient_args(x1, x2))


class BroadcastGradientArgsAclnnSpec:
    """ACLNN 流程 — golden 收到 torch.Tensor（已在设备上）"""

    third_party = {"tf": "tf.raw_ops.BroadcastGradientArgs"}

    tolerance = {
        "int32": {"standard": "binary_equal"},
        "int64": {"standard": "binary_equal"},
    }

    def golden(x1, x2, y1, y2, **kwargs):
        return list(_broadcast_gradient_args(_to_numpy(x1), _to_numpy(x2)))

    def customize_inputs(x1, x2, y1, y2, **kwargs):
        """
        ACLNN 输入生成：保证 x1/x2 满足广播规则。

        TTK 按 C 头文件参数序传入 x1, x2, y1, y2（torch.Tensor 或
        numpy.ndarray，随输入载体）。返回与纯输入槽位 [x1, x2] 一一对应的
        新张量序列；y1/y2 为纯输出槽，不在返回值内。
        """
        x1_dim = x1.shape[0]
        x2_dim = x2.shape[0]
        testcase_name = kwargs.get("testcase_name", "")
        x1_tuple, x2_tuple = generate_broadcastable_shapes(
            x1_dim, x2_dim, testcase_name
        )

        import torch

        if isinstance(x1, torch.Tensor):
            return [
                torch.tensor(list(x1_tuple), dtype=x1.dtype),
                torch.tensor(list(x2_tuple), dtype=x2.dtype),
            ]
        return [
            np.array(list(x1_tuple), dtype=x1.dtype),
            np.array(list(x2_tuple), dtype=x2.dtype),
        ]


class BroadcastGradientArgsE2eSpec:
    """E2E (TF 前端) 流程 — golden 收到框架张量 (torch.Tensor / tf.Tensor)"""

    third_party = {"tf": "tf.raw_ops.BroadcastGradientArgs"}

    tolerance = {
        "int32": {"standard": "binary_equal"},
        "int64": {"standard": "binary_equal"},
    }

    @staticmethod
    def golden(s0, s1, name=None, **kwargs):
        return list(_broadcast_gradient_args(_to_numpy(s0), _to_numpy(s1)))


def generate_broadcastable_shapes(ndim1: int, ndim2: int, testcase_name: str = ""):
    """
    根据输入维度生成一对可广播的 shape。
    较短 shape 的每个维度取 1 或对应较长 shape 的同维度值。
    每个维度的取值范围为 [0, 5]，确保 1 出现的概率足够高以覆盖广播分支。
    使用 testcase_name 派生确定性 seed，保证同一用例多次运行结果一致。
    """
    seed = zlib.crc32(testcase_name.encode()) if testcase_name else 0
    rng = np.random.default_rng(seed)

    if ndim1 < ndim2:
        small_ndim, large_ndim = ndim1, ndim2
        swapped = False
    else:
        small_ndim, large_ndim = ndim2, ndim1
        swapped = True

    large_shape = tuple(int(rng.integers(0, 6)) for _ in range(large_ndim))
    small_shape = tuple(
        int(rng.choice([1, large_shape[large_ndim - small_ndim + i]]))
        for i in range(small_ndim)
    )

    if swapped:
        return large_shape, small_shape
    else:
        return small_shape, large_shape


def broadcast_gradient_args_input(x1, x2, **kwargs):
    """
    Kernel input generator for broadcast_gradient_args.
    根据原始 x1/x2 的维度生成可广播的 shape 数据。
    维度取值范围为 [0, 5]，使用 testcase_name 派生确定性 seed。
    """
    print("ori_x1: ", x1)
    print("ori_x2: ", x2)
    x1_dim = x1.shape[0]
    x2_dim = x2.shape[0]
    testcase_name = kwargs.get("testcase_name", "")
    x1_tuple, x2_tuple = generate_broadcastable_shapes(x1_dim, x2_dim, testcase_name)
    x1_array = np.array(x1_tuple).astype(x1.dtype)
    x2_array = np.array(x2_tuple).astype(x2.dtype)

    print("x1: ", x1_array)
    print("x2: ", x2_array)
    return x1_array, x2_array


def broadcast_gradient_args_e2e_input(s0, s1, name=None, **kwargs):
    """
    E2E input generator for tf.raw_ops.BroadcastGradientArgs.
    保证 s0/s1 满足广播规则。与 kernel 通路一致，使用 testcase_name 派生确定性 seed。
    入参为框架张量（torch.Tensor / tf.Tensor）或 numpy.ndarray，返回同 shape 的可广播值。
    """
    x1 = _to_numpy(s0)
    x2 = _to_numpy(s1)
    x1_dim = x1.shape[0]
    x2_dim = x2.shape[0]
    testcase_name = kwargs.get("testcase_name", "")
    x1_tuple, x2_tuple = generate_broadcastable_shapes(x1_dim, x2_dim, testcase_name)
    x1_array = np.array(x1_tuple).astype(x1.dtype)
    x2_array = np.array(x2_tuple).astype(x2.dtype)
    return x1_array, x2_array
