#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import os
import numpy as np
from copy import deepcopy

__spec__ = {
    "max_pool_with_argmax": "MaxPoolWithArgmaxKernelSpec",
    "tf.raw_ops.MaxPoolWithArgmax": "TfMaxPoolWithArgmaxSpec",
    "tf.compat.v1.raw_ops.MaxPoolWithArgmax": "TfMaxPoolWithArgmaxSpec",
}

_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
    "int32": {"standard": "binary_equal"},
    "int64": {"standard": "binary_equal"},
}


def nchw_to_nhwc_ksize_stride(v):
    """
    NCHW: [N, C, H, W]
    NHWC: [N, H, W, C]
    """
    return [v[0], v[2], v[3], v[1]]


def nhwc_index_to_nchw(idx, H, W, C):
    """
    Convert NHWC flatten index to NCHW flatten index
    """
    if idx < 0:
        return idx
    c = idx % C
    idx //= C
    w = idx % W
    idx //= W
    h = idx % H
    idx //= H
    n = idx
    return ((n * C + c) * H + h) * W + w


def max_pool_with_argmax_golden(
    x,
    *,
    ksize,
    strides,
    padding,
    targmax=9,
    include_batch_in_index=False,
    data_format="NHWC",
    nan_prop=False,
    **kwargs,
):
    """
    Golden function for max_pool_with_argmax.
    All the parameters (names and order) follow @max_pool_with_argmax_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    布局仅由 data_format 属性决定，与本仓 infershape/tiling 的属性单一来源实现一致；
    张量 format（input_formats/output_formats）仅为元数据，不参与布局计算。

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensors (y, argmax)
    """
    os.environ["TF_ENABLE_MAXPOOL_NANPROP"] = "1" if nan_prop else "0"

    import tensorflow as tf

    input_x = deepcopy(x)
    x_dtype = input_x.dtype

    ksize = list(ksize)
    strides = list(strides)
    include_batch = include_batch_in_index

    # ============================================================
    # 强制 NCHW → NHWC（golden 内部统一 NHWC）
    # 布局按 data_format 属性判定（与本仓 infershape/tiling 属性单一来源一致），
    # 张量 format 仅为元数据；属性 NCHW 时 kernel 按 NCHW 解释同一 buffer
    # ============================================================
    force_nhwc = False

    if data_format == "NCHW":
        force_nhwc = True

        input_x = input_x.transpose(0, 2, 3, 1)
        ksize = nchw_to_nhwc_ksize_stride(ksize)
        strides = nchw_to_nhwc_ksize_stride(strides)
        data_format = "NHWC"
    # 属性 NHWC：TF 与 kernel 对同一 buffer 的 NHWC 视图一致，直通

    x_tf = tf.convert_to_tensor(input_x)

    y_tf, arg_tf = tf.raw_ops.MaxPoolWithArgmax(
        input=x_tf,
        ksize=ksize,
        strides=strides,
        padding=padding,
        Targmax=tf.int64,
        include_batch_in_index=include_batch,
    )

    # ============================================================
    # 输出 dtype
    # ============================================================
    y_np = y_tf.numpy().astype(x_dtype)

    if targmax == 3:
        arg_np = arg_tf.numpy().astype(np.int32)
    else:
        arg_np = arg_tf.numpy().astype(np.int64)

    # ============================================================
    # NCHW index 语义修正
    # ============================================================
    if force_nhwc:
        N, H, W, C = input_x.shape
        arg_flat = arg_np.reshape(-1)
        for i in range(arg_flat.size):
            idx = int(arg_flat[i])
            arg_flat[i] = idx if idx < 0 else nhwc_index_to_nchw(idx, H, W, C)
        arg_np = arg_flat.reshape(arg_np.shape)

    # ============================================================
    # 输出 format 转换：内部统一 NHWC，按 data_format 属性还原 NCHW 排布
    # （kernel 按属性布局写出 buffer，golden 与其对齐）
    # ============================================================
    if force_nhwc:
        y_np = y_np.transpose(0, 3, 1, 2)
        arg_np = arg_np.transpose(0, 3, 1, 2)

    return y_np, arg_np


def _spec_golden(
    x,
    *,
    ksize,
    strides,
    padding,
    Targmax=9,
    include_batch_in_index=False,
    data_format="NHWC",
    nan_prop=False,
    **kwargs,
):
    return list(
        max_pool_with_argmax_golden(
            x,
            ksize=ksize,
            strides=strides,
            padding=padding,
            targmax=Targmax,
            include_batch_in_index=include_batch_in_index,
            data_format=data_format,
            nan_prop=nan_prop,
            **kwargs,
        )
    )


def _resolve_targmax_dtype(Targmax):
    import tensorflow as tf

    if isinstance(Targmax, tf.DType):
        return Targmax
    if isinstance(Targmax, str):
        value = Targmax.strip().lower()
        if value in ("3", "int32", "tf.int32"):
            return tf.int32
        if value in ("9", "int64", "tf.int64"):
            return tf.int64
    if Targmax == 3:
        return tf.int32
    if Targmax is None or Targmax == 9:
        return tf.int64
    return tf.as_dtype(Targmax)


def _tf_max_pool_with_argmax(
    input_t,
    *,
    ksize,
    strides,
    padding,
    Targmax=9,
    include_batch_in_index=False,
    name=None,
):
    import tensorflow as tf

    return tf.raw_ops.MaxPoolWithArgmax(
        input=input_t,
        ksize=[int(value) for value in ksize],
        strides=[int(value) for value in strides],
        padding=str(padding).upper(),
        Targmax=_resolve_targmax_dtype(Targmax),
        include_batch_in_index=bool(include_batch_in_index),
        name=name,
    )


class _TfMaxPoolWithArgmaxThirdParty:
    """TensorFlow third-party reference for cross_check."""

    def __init__(
        self,
        *,
        ksize=None,
        strides=None,
        padding="VALID",
        Targmax=9,
        include_batch_in_index=False,
        data_format="NHWC",
        nan_prop=False,
        **kwargs,
    ):
        del kwargs
        self.ksize = list(ksize) if ksize is not None else [1, 1, 1, 1]
        self.strides = list(strides) if strides is not None else [1, 1, 1, 1]
        self.padding = padding
        self.Targmax = Targmax
        self.include_batch_in_index = include_batch_in_index
        self.data_format = data_format
        self.nan_prop = nan_prop

    def __call__(self, x=None, input=None, **kwargs):
        del kwargs
        import tensorflow as tf

        source = x if x is not None else input
        if isinstance(source, tf.Tensor):
            x_t = source
        elif hasattr(source, "detach"):
            x_t = tf.convert_to_tensor(source.detach().cpu().numpy())
        else:
            x_t = tf.convert_to_tensor(source)

        ksize = list(self.ksize)
        strides = list(self.strides)
        data_format = str(self.data_format).upper()
        if data_format == "NCHW":
            x_nhwc = tf.transpose(x_t, [0, 2, 3, 1])
            ksize = nchw_to_nhwc_ksize_stride(ksize)
            strides = nchw_to_nhwc_ksize_stride(strides)
        else:
            x_nhwc = x_t

        os.environ["TF_ENABLE_MAXPOOL_NANPROP"] = "1" if self.nan_prop else "0"
        y_t, arg_t = _tf_max_pool_with_argmax(
            x_nhwc,
            ksize=ksize,
            strides=strides,
            padding=self.padding,
            Targmax=9,
            include_batch_in_index=self.include_batch_in_index,
        )
        arg_t = tf.cast(arg_t, _resolve_targmax_dtype(self.Targmax))

        if data_format == "NCHW":
            y_t = tf.transpose(y_t, [0, 3, 1, 2])
            H = tf.cast(tf.shape(x_nhwc)[1], arg_t.dtype)
            W = tf.cast(tf.shape(x_nhwc)[2], arg_t.dtype)
            C = tf.cast(tf.shape(x_nhwc)[3], arg_t.dtype)
            c = tf.math.floormod(arg_t, C)
            t = tf.math.floordiv(arg_t, C)
            w = tf.math.floormod(t, W)
            t2 = tf.math.floordiv(t, W)
            if self.include_batch_in_index:
                h = tf.math.floormod(t2, H)
                n = tf.math.floordiv(t2, H)
                nchw_arg = ((n * C + c) * H + h) * W + w
            else:
                nchw_arg = (c * H + t2) * W + w
            arg_t = tf.where(arg_t < 0, arg_t, nchw_arg)
            arg_t = tf.transpose(arg_t, [0, 3, 1, 2])
        return [y_t, arg_t]


class MaxPoolWithArgmaxKernelSpec:
    golden = staticmethod(_spec_golden)
    third_party = {"tf": _TfMaxPoolWithArgmaxThirdParty}
    tolerance = _TOLERANCE


def _tf_spec_golden(
    input,
    ksize,
    strides,
    padding,
    Targmax=9,
    include_batch_in_index=False,
    name=None,
    **kwargs,
):
    import tensorflow as tf

    if isinstance(input, tf.Tensor):
        input_t = input
    elif hasattr(input, "detach"):
        input_t = tf.convert_to_tensor(input.detach().cpu().numpy())
    else:
        input_t = tf.convert_to_tensor(input)

    nan_prop = bool(kwargs.get("nan_prop", False))
    os.environ["TF_ENABLE_MAXPOOL_NANPROP"] = "1" if nan_prop else "0"
    with tf.device("/CPU:0"):
        y_t, arg_t = _tf_max_pool_with_argmax(
            input_t,
            ksize=ksize,
            strides=strides,
            padding=padding,
            Targmax=Targmax,
            include_batch_in_index=include_batch_in_index,
            name=name,
        )
    return [y_t, arg_t]


class TfMaxPoolWithArgmaxSpec:
    golden = staticmethod(_tf_spec_golden)
    third_party = {"tf": _TfMaxPoolWithArgmaxThirdParty}
    tolerance = _TOLERANCE
