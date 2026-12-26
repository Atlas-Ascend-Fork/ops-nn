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

"""AvgPoolGrad golden for kernel/GEIR and TF E2E paths.

The operator exposes the TensorFlow interface (tf.raw_ops.AvgPoolGrad) and reuses
the AvgPoolV2Grad kernel with fixed TF semantics (count_include_pad=False,
divisor_override=0, global_pooling=False, padding in {SAME, VALID}). The golden
delegates to tf.raw_ops.AvgPoolGrad as the authoritative reference, computing in
float32 and casting back to the requested output dtype.

Third-party (cross_check) uses the TensorFlow interface tf.raw_ops.AvgPoolGrad,
matching the operator's TF API.
"""

import ast

import numpy as np

__spec__ = {
    "avg_pool_grad": "AvgPoolGradKernelSpec",
    "AvgPoolGrad": "AvgPoolGradKernelSpec",
    "tf.raw_ops.AvgPoolGrad": "TfAvgPoolGradSpec",
    "tf.compat.v1.raw_ops.AvgPoolGrad": "TfAvgPoolGradSpec",
}

_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
}


def _parse(value):
    if isinstance(value, str):
        text = value.strip()
        try:
            return ast.literal_eval(text)
        except (ValueError, SyntaxError):
            if text.lower() in ("true", "false"):
                return text.lower() == "true"
            return value
    return value


def _shape_list(value):
    value = _parse(value)
    if hasattr(value, "detach"):
        value = value.detach().cpu().tolist()
    elif hasattr(value, "numpy"):
        value = value.numpy()
    elif hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (int, float)):
        return [int(value)]
    return [int(v) for v in value]


def _as_int_list(value):
    value = _parse(value)
    if value is None:
        return []
    if hasattr(value, "detach"):
        value = value.detach().cpu().tolist()
    elif hasattr(value, "numpy"):
        value = value.numpy()
    elif hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (int, float, bool)):
        return [int(value)]
    return [int(v) for v in value]


def _normalize_dtype_name(value):
    text = str(value).lower().strip()
    if text.startswith("torch."):
        text = text[len("torch.") :]
    if "bfloat16" in text or text == "bf16":
        return "bfloat16"
    if "float16" in text or text in ("half", "fp16"):
        return "float16"
    if "float64" in text or text in ("double", "fp64"):
        return "float64"
    if "float32" in text or text in ("float", "fp32"):
        return "float32"
    return text


def _dtype_name(value):
    dtype = getattr(value, "dtype", None)
    if dtype is None:
        return "float32"
    name = getattr(dtype, "name", None)
    if name:
        return _normalize_dtype_name(name)
    return _normalize_dtype_name(dtype)


def _output_dtype_name(kwargs, fallback):
    out = kwargs.get("output_dtypes") if kwargs else None
    if isinstance(out, (list, tuple)) and out:
        first = out[0]
        if isinstance(first, (list, tuple)) and first:
            first = first[0]
        return _normalize_dtype_name(first)
    if isinstance(out, str):
        return _normalize_dtype_name(out)
    return _normalize_dtype_name(fallback)


def _to_numpy(value):
    if isinstance(value, np.ndarray):
        return value
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        if "bfloat16" in str(getattr(value, "dtype", "")).lower():
            return value.float().numpy()
        return value.numpy()
    if hasattr(value, "numpy"):
        return value.numpy()
    return np.asarray(value)


def _cast_numpy(array, dtype_name):
    name = _normalize_dtype_name(dtype_name)
    if name == "bfloat16":
        try:
            from ml_dtypes import bfloat16

            return array.astype(bfloat16, copy=False)
        except ImportError:
            return array.astype(np.float32, copy=False)
    return array.astype(name, copy=False)


def _normalize_data_format(data_format):
    value = str(data_format or "NHWC").upper()
    if value not in ("NCHW", "NHWC"):
        raise ValueError("avg_pool_grad only supports NCHW and NHWC")
    return value


def _normalize_padding(padding):
    value = str(padding or "VALID").upper()
    if value not in ("SAME", "VALID"):
        raise ValueError("avg_pool_grad only supports SAME and VALID padding")
    return value


def _spatial_pair(param, data_format):
    values = _as_int_list(param)
    if len(values) == 0:
        return 1, 1
    if len(values) == 1:
        return values[0], values[0]
    if len(values) == 2:
        return values[0], values[1]
    if len(values) == 4:
        h_dim, w_dim = (2, 3) if data_format == "NCHW" else (1, 2)
        return values[h_dim], values[w_dim]
    raise ValueError("unsupported spatial attribute length: %d" % len(values))


def _avg_pool_grad_tf(
    orig_input_shape, input_grad, ksize, strides, padding, data_format
):
    import tensorflow as tf

    data_format = _normalize_data_format(data_format)
    padding = _normalize_padding(padding)
    orig_shape = _shape_list(orig_input_shape)
    if len(orig_shape) not in (3, 4):
        raise ValueError("avg_pool_grad expects 3D or 4D orig_input_shape")

    grad = _to_numpy(input_grad)
    orig_rank = len(orig_shape)
    if orig_rank == 3:
        orig_shape_4d = [1] + orig_shape
        grad_4d = np.expand_dims(grad, axis=0)
    else:
        orig_shape_4d = list(orig_shape)
        grad_4d = grad

    if data_format == "NCHW":
        n_val, c_val, h_val, w_val = (int(v) for v in orig_shape_4d)
        grad_nhwc = np.transpose(grad_4d, (0, 2, 3, 1))
        orig_shape_nhwc = [n_val, h_val, w_val, c_val]
    else:
        n_val, h_val, w_val, c_val = (int(v) for v in orig_shape_4d)
        grad_nhwc = grad_4d
        orig_shape_nhwc = [n_val, h_val, w_val, c_val]

    ksize_h, ksize_w = _spatial_pair(ksize, data_format)
    stride_h, stride_w = _spatial_pair(strides, data_format)
    grad_f32 = np.asarray(grad_nhwc, dtype=np.float32)

    with tf.device("/CPU:0"):
        result = tf.raw_ops.AvgPoolGrad(
            orig_input_shape=tf.constant(orig_shape_nhwc, dtype=tf.int32),
            grad=tf.constant(grad_f32, dtype=tf.float32),
            ksize=[1, int(ksize_h), int(ksize_w), 1],
            strides=[1, int(stride_h), int(stride_w), 1],
            padding=padding,
            data_format="NHWC",
        )
    try:
        output = result.numpy()
    except AttributeError:
        with tf.compat.v1.Session() as sess:
            output = sess.run(result)

    if data_format == "NCHW":
        output = output.transpose(0, 3, 1, 2)
    if orig_rank == 3:
        output = np.squeeze(output, axis=0)
    return output


def avg_pool_grad_golden(
    orig_input_shape, input_grad, ksize, strides, padding, data_format="NHWC", **kwargs
):
    """Kernel/GEIR golden for avg_pool_grad using tf.raw_ops.AvgPoolGrad."""
    data_format = _normalize_data_format(data_format)
    padding = _normalize_padding(padding)
    output = _avg_pool_grad_tf(
        orig_input_shape, input_grad, ksize, strides, padding, data_format
    )
    target_dtype = _output_dtype_name(kwargs, _dtype_name(input_grad))
    return _cast_numpy(output, target_dtype)


def tf_avg_pool_grad_golden(
    orig_input_shape,
    grad,
    ksize,
    strides,
    padding,
    data_format="NHWC",
    name=None,
    **kwargs,
):
    """TF E2E golden for tf.raw_ops.AvgPoolGrad."""
    del name, kwargs
    import tensorflow as tf

    data_format = _normalize_data_format(data_format)
    padding = _normalize_padding(padding)
    output = _avg_pool_grad_tf(
        orig_input_shape, grad, ksize, strides, padding, data_format
    )
    output = _cast_numpy(output, _dtype_name(grad))
    if isinstance(grad, tf.Tensor):
        return [tf.convert_to_tensor(output, dtype=grad.dtype)]
    return [output]


class _TfAvgPoolGradThirdParty:
    """TF third-party reference using tf.raw_ops.AvgPoolGrad."""

    def __init__(
        self, ksize=None, strides=None, padding=None, data_format="NHWC", **kwargs
    ):
        del kwargs
        self.data_format = _normalize_data_format(data_format)
        self.padding = _normalize_padding(padding)
        self.ksize = _spatial_pair(ksize, self.data_format)
        self.strides = _spatial_pair(strides, self.data_format)

    def __call__(self, orig_input_shape, input_grad=None, grad=None, **kwargs):
        del kwargs
        import tensorflow as tf

        grad_value = input_grad if input_grad is not None else grad
        if grad_value is None:
            raise ValueError("avg_pool_grad third_party requires grad input")
        grad_t = (
            grad_value
            if isinstance(grad_value, tf.Tensor)
            else tf.convert_to_tensor(grad_value)
        )

        orig_shape = _shape_list(orig_input_shape)
        orig_rank = len(orig_shape)
        if orig_rank not in (3, 4):
            raise ValueError("avg_pool_grad expects 3D or 4D orig_input_shape")

        if orig_rank == 3:
            orig_shape_4d = [1] + orig_shape
            grad_4d = tf.expand_dims(grad_t, axis=0)
        else:
            orig_shape_4d = list(orig_shape)
            grad_4d = grad_t

        if self.data_format == "NCHW":
            n_val, c_val, h_val, w_val = (int(v) for v in orig_shape_4d)
            grad_nhwc = tf.transpose(grad_4d, [0, 2, 3, 1])
            orig_shape_nhwc = [n_val, h_val, w_val, c_val]
        else:
            n_val, h_val, w_val, c_val = (int(v) for v in orig_shape_4d)
            grad_nhwc = grad_4d
            orig_shape_nhwc = [n_val, h_val, w_val, c_val]

        ksize_h, ksize_w = self.ksize
        stride_h, stride_w = self.strides
        orig_dtype = grad_t.dtype
        output = tf.raw_ops.AvgPoolGrad(
            orig_input_shape=tf.constant(orig_shape_nhwc, dtype=tf.int32),
            grad=tf.cast(grad_nhwc, tf.float32),
            ksize=[1, int(ksize_h), int(ksize_w), 1],
            strides=[1, int(stride_h), int(stride_w), 1],
            padding=self.padding,
            data_format="NHWC",
        )
        if self.data_format == "NCHW":
            output = tf.transpose(output, [0, 3, 1, 2])
        if orig_rank == 3:
            output = tf.squeeze(output, axis=0)
        return [tf.cast(output, orig_dtype)]


def _kernel_spec_golden(orig_input_shape, input_grad, **kwargs):
    return [avg_pool_grad_golden(orig_input_shape, input_grad, **kwargs)]


class AvgPoolGradKernelSpec:
    golden = staticmethod(_kernel_spec_golden)
    third_party = {"tf": _TfAvgPoolGradThirdParty}
    tolerance = _TOLERANCE


class TfAvgPoolGradSpec:
    golden = staticmethod(tf_avg_pool_grad_golden)
    third_party = {"tf": _TfAvgPoolGradThirdParty}
    tolerance = _TOLERANCE
