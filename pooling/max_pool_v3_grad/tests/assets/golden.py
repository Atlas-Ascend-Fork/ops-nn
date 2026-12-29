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

"""MaxPoolV3Grad golden aligned with the common MaxPoolGrad SIMT kernel."""

__spec__ = {"max_pool_v3_grad": "MaxPoolV3GradKernelSpec"}

import ast
import numpy as np
import tensorflow as tf


_MISSING = object()
_CHUNK_ELEMS = 1 << 24


def _parse(value):
    if not isinstance(value, str):
        return value
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def _attr(params, name, default=_MISSING):
    if name in params:
        return _parse(params[name])
    for key in (
        "attributes",
        "attrs",
        "other_compilation_params",
        "other_runtime_params",
    ):
        values = _parse(params.get(key))
        if isinstance(values, dict) and name in values:
            return _parse(values[name])
    if default is not _MISSING:
        return default
    raise RuntimeError("Required attribute [{}] is missing.".format(name))


def _as_bool(value):
    value = _parse(value)
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1")
    return bool(value)


def _tensor(value):
    try:
        return tf.convert_to_tensor(value)
    except (TypeError, ValueError, tf.errors.OpError):
        dtype = getattr(value, "dtype", None)
        if str(getattr(dtype, "name", dtype)).lower() == "bfloat16" and hasattr(
            value, "tolist"
        ):
            return tf.convert_to_tensor(value.tolist(), dtype=tf.bfloat16)
        raise


def _spatial(value, data_format):
    value = list(_parse(value))
    if len(value) == 1:
        return int(value[0]), int(value[0])
    if len(value) == 2:
        return int(value[0]), int(value[1])
    axes = (2, 3) if data_format == "NCHW" else (1, 2)
    return int(value[axes[0]]), int(value[axes[1]])


def _pads(value):
    value = list(_parse(value))
    if len(value) == 1:
        return int(value[0]), int(value[0]), int(value[0]), int(value[0])
    if len(value) == 2:
        return int(value[0]), int(value[0]), int(value[1]), int(value[1])
    return tuple(int(item) for item in value[:4])


def _pool_params(input_nhwc, output_nhwc, params, data_format):
    input_h, input_w = input_nhwc.shape.as_list()[1:3]
    output_h, output_w = output_nhwc.shape.as_list()[1:3]
    kernel_h, kernel_w = _spatial(_attr(params, "ksize"), data_format)
    stride_h, stride_w = _spatial(_attr(params, "strides"), data_format)
    mode = str(_attr(params, "padding_mode", "CALCULATED")).upper()

    if _as_bool(_attr(params, "global_pooling", False)):
        return input_h, input_w, 1, 1, 0, 0, output_h, output_w
    if mode == "SAME":
        pad_top = max((output_h - 1) * stride_h + kernel_h - input_h, 0) // 2
        pad_left = max((output_w - 1) * stride_w + kernel_w - input_w, 0) // 2
    elif mode == "VALID":
        pad_top, pad_left = 0, 0
    else:
        pad_top, _, pad_left, _ = _pads(_attr(params, "pads", [0, 0, 0, 0]))
    return kernel_h, kernel_w, stride_h, stride_w, pad_top, pad_left, output_h, output_w


def _max_pool_v3_grad_numpy(
    input_data,
    grad_data,
    kernel_h,
    kernel_w,
    stride_h,
    stride_w,
    pad_top,
    pad_left,
    output_h,
    output_w,
    floating,
    accumulator_dtype,
):
    batch, input_h, input_w, channels = input_data.shape
    result = np.zeros(input_data.shape, dtype=accumulator_dtype)
    if (
        0 in (batch, input_h, input_w, channels, output_h, output_w)
        or kernel_h <= 0
        or kernel_w <= 0
        or stride_h <= 0
        or stride_w <= 0
    ):
        return result

    if floating:
        work_dtype = np.float64 if input_data.dtype == np.float64 else np.float32
        x = input_data.astype(work_dtype, copy=False)
    else:
        work_dtype = input_data.dtype
        x = input_data
    g = np.asarray(grad_data, dtype=accumulator_dtype)

    pad_bottom = max(0, (output_h - 1) * stride_h + kernel_h - (input_h + pad_top))
    pad_right = max(0, (output_w - 1) * stride_w + kernel_w - (input_w + pad_left))
    pad_value = -np.inf if floating else work_dtype.type(0)
    xp = np.pad(
        x,
        ((0, 0), (pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
        constant_values=pad_value,
    )
    validp = np.zeros((batch, xp.shape[1], xp.shape[2]), dtype=bool)
    validp[:, pad_top : pad_top + input_h, pad_left : pad_left + input_w] = True

    win = kernel_h * kernel_w
    n_per = max(1, _CHUNK_ELEMS // max(1, output_w * channels * win))
    for n0 in range(0, batch, n_per):
        n1 = min(batch, n0 + n_per)
        nb = n1 - n0
        rows_per = max(1, _CHUNK_ELEMS // max(1, nb * output_w * channels * win))
        batch_idx = np.arange(n0, n1)[:, None, None, None]
        chan_idx = np.arange(channels)[None, None, None, :]
        a = 0
        while a < output_h:
            b = min(output_h, a + rows_per)
            rb = b - a
            row_span = (rb - 1) * stride_h + 1
            col_span = (output_w - 1) * stride_w + 1
            block = np.empty((nb, rb, output_w, channels, win), dtype=work_dtype)
            ok = np.empty((nb, rb, output_w, win), dtype=bool)
            for index in range(win):
                i, j = divmod(index, kernel_w)
                h_start = a * stride_h + i
                w_start = j
                block[..., index] = xp[
                    n0:n1,
                    h_start : h_start + row_span : stride_h,
                    w_start : w_start + col_span : stride_w,
                    :,
                ]
                ok[..., index] = validp[
                    n0:n1,
                    h_start : h_start + row_span : stride_h,
                    w_start : w_start + col_span : stride_w,
                ]
            ok_b = ok[..., None, :]
            if floating:
                isnan = np.isnan(block)
                block_cmp = block.copy()
                block_cmp[isnan] = -np.inf
                max_val = block_cmp.max(axis=-1)
            else:
                isnan = None
                sentinel = np.iinfo(work_dtype).min
                block_cmp = block
                max_val = np.where(ok_b, block, sentinel).max(axis=-1)
            first_match = ok_b & (block_cmp == max_val[..., None])
            if floating:
                first_match &= ~isnan
            pick = first_match.argmax(axis=-1).astype(np.int64)
            if floating:
                nan_any = isnan.any(axis=-1)
                last_nan = win - 1 - np.argmax(isnan[..., ::-1], axis=-1)
                pick = np.where(nan_any, last_nan, pick)
            win_valid = ok.any(axis=-1)

            oh_idx = np.arange(a, b)[None, :, None, None]
            ow_idx = np.arange(output_w)[None, None, :, None]
            h_in = oh_idx * stride_h - pad_top + pick // kernel_w
            w_in = ow_idx * stride_w - pad_left + pick % kernel_w
            flat = ((batch_idx * input_h + h_in) * input_w + w_in) * channels + chan_idx
            valid = np.broadcast_to(win_valid[..., None], pick.shape)
            grad_chunk = g[n0:n1, a:b, :, :]
            np.add.at(result.reshape(-1), flat[valid], grad_chunk[valid])
            a = b
    return result


def _tf_max_pool_grad(orig_input, orig_output, grad, pool_params):
    kernel_h, kernel_w, stride_h, stride_w, pad_top, pad_left, output_h, output_w = (
        pool_params
    )
    batch, input_h, input_w, channels = orig_input.shape.as_list()
    if 0 in (batch, input_h, input_w, channels, output_h, output_w):
        return tf.zeros_like(orig_input)

    floating = orig_input.dtype.is_floating
    if floating:
        accumulator_dtype = np.float64
    elif orig_input.dtype.name.startswith("uint"):
        accumulator_dtype = np.uint64
    else:
        accumulator_dtype = np.int64
    result = _max_pool_v3_grad_numpy(
        orig_input.numpy(),
        grad.numpy(),
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        pad_top,
        pad_left,
        output_h,
        output_w,
        floating,
        accumulator_dtype,
    )
    return tf.convert_to_tensor(result, dtype=orig_input.dtype)


def _golden(orig_input, orig_output, grad, params):
    input_tensor, output_tensor, grad_tensor = (
        _tensor(orig_input),
        _tensor(orig_output),
        _tensor(grad),
    )
    data_format = str(_attr(params, "data_format", "NCHW")).upper()
    if data_format == "NCHW":
        input_nhwc, output_nhwc, grad_nhwc = (
            tf.transpose(input_tensor, [0, 2, 3, 1]),
            tf.transpose(output_tensor, [0, 2, 3, 1]),
            tf.transpose(grad_tensor, [0, 2, 3, 1]),
        )
    else:
        input_nhwc, output_nhwc, grad_nhwc = input_tensor, output_tensor, grad_tensor
    if 0 in input_nhwc.shape.as_list():
        return tf.zeros_like(input_tensor).numpy()

    pool_params = _pool_params(input_nhwc, output_nhwc, params, data_format)
    result = _tf_max_pool_grad(input_nhwc, output_nhwc, grad_nhwc, pool_params)
    if data_format == "NCHW":
        result = tf.transpose(result, [0, 3, 1, 2])
    return tf.cast(result, input_tensor.dtype).numpy()


def _max_pool_grad_tf(
    input_nhwc, output_nhwc, grad_nhwc, ksize, strides, padding, pads
):
    """
    TensorFlow MaxPoolGrad on NHWC tensors. TensorFlow has no explicit padding, so it
    is emulated by padding the input, running VALID pooling and cropping the result.
    """
    input_h, input_w = input_nhwc.shape.as_list()[1:3]
    output_h, output_w = output_nhwc.shape.as_list()[1:3]
    pad_top, pad_bottom, pad_left, pad_right = pads
    if padding == "VALID":
        # ceil_mode may leave the last window outside the padded input.
        pad_bottom = max(
            (output_h - 1) * strides[1] + ksize[1] - input_h - pad_top, pad_bottom
        )
        pad_right = max(
            (output_w - 1) * strides[2] + ksize[2] - input_w - pad_left, pad_right
        )
    if not (pad_top or pad_bottom or pad_left or pad_right):
        return tf.raw_ops.MaxPoolGrad(
            orig_input=input_nhwc,
            orig_output=output_nhwc,
            grad=grad_nhwc,
            ksize=ksize,
            strides=strides,
            padding=padding,
        )

    input_dtype = input_nhwc.dtype
    if input_dtype.is_integer and input_dtype != tf.int64:
        # The padding value has to stay below every real element, which needs a wider type.
        input_nhwc = tf.cast(input_nhwc, tf.int64)
        output_nhwc = tf.cast(output_nhwc, tf.int64)
        grad_nhwc = tf.cast(grad_nhwc, tf.int64)
    input_nhwc = tf.pad(
        input_nhwc,
        [[0, 0], [pad_top, pad_bottom], [pad_left, pad_right], [0, 0]],
        constant_values=input_nhwc.dtype.min,
    )
    # Windows that fit in the padded input but have no gradient get a zero gradient.
    extra_h = (input_h + pad_top + pad_bottom - ksize[1]) // strides[1] + 1 - output_h
    extra_w = (input_w + pad_left + pad_right - ksize[2]) // strides[2] + 1 - output_w
    output_nhwc = tf.pad(output_nhwc, [[0, 0], [0, extra_h], [0, extra_w], [0, 0]])
    grad_nhwc = tf.pad(grad_nhwc, [[0, 0], [0, extra_h], [0, extra_w], [0, 0]])
    result = tf.raw_ops.MaxPoolGrad(
        orig_input=input_nhwc,
        orig_output=output_nhwc,
        grad=grad_nhwc,
        ksize=ksize,
        strides=strides,
        padding="VALID",
    )
    result = tf.slice(result, [0, pad_top, pad_left, 0], [-1, input_h, input_w, -1])
    return tf.cast(result, input_dtype)


def _third_party(orig_input, orig_output, grad, params):
    input_tensor, output_tensor, grad_tensor = (
        _tensor(orig_input),
        _tensor(orig_output),
        _tensor(grad),
    )
    if 0 in input_tensor.shape.as_list():
        return tf.zeros_like(input_tensor)
    input_dtype = input_tensor.dtype
    if input_dtype.is_floating and input_dtype != tf.float32:
        # MaxPoolGrad accumulates in the input dtype; float32 keeps the sums close to the golden.
        input_tensor = tf.cast(input_tensor, tf.float32)
        output_tensor = tf.cast(output_tensor, tf.float32)
        grad_tensor = tf.cast(grad_tensor, tf.float32)
    data_format = str(_attr(params, "data_format", "NCHW")).upper()
    if data_format == "NCHW":
        input_nhwc, output_nhwc, grad_nhwc = (
            tf.transpose(input_tensor, [0, 2, 3, 1]),
            tf.transpose(output_tensor, [0, 2, 3, 1]),
            tf.transpose(grad_tensor, [0, 2, 3, 1]),
        )
    else:
        input_nhwc, output_nhwc, grad_nhwc = input_tensor, output_tensor, grad_tensor

    input_h, input_w = input_nhwc.shape.as_list()[1:3]
    if _as_bool(_attr(params, "global_pooling", False)):
        kernel_h, kernel_w, stride_h, stride_w = input_h, input_w, 1, 1
        padding, pads = "VALID", (0, 0, 0, 0)
    else:
        kernel_h, kernel_w = _spatial(_attr(params, "ksize"), data_format)
        stride_h, stride_w = _spatial(_attr(params, "strides"), data_format)
        mode = str(_attr(params, "padding_mode", "CALCULATED")).upper()
        padding = "SAME" if mode == "SAME" else "VALID"
        pads = (
            _pads(_attr(params, "pads", [0, 0, 0, 0]))
            if mode == "CALCULATED"
            else (0, 0, 0, 0)
        )
    result = _max_pool_grad_tf(
        input_nhwc,
        output_nhwc,
        grad_nhwc,
        [1, kernel_h, kernel_w, 1],
        [1, stride_h, stride_w, 1],
        padding,
        pads,
    )
    if data_format == "NCHW":
        result = tf.transpose(result, [0, 3, 1, 2])
    return tf.cast(result, input_dtype)


class MaxPoolV3GradKernelSpec:
    @staticmethod
    def golden(orig_input, orig_output, grad, **kwargs):
        return [_golden(orig_input, orig_output, grad, kwargs)]

    class ThirdPartyImpl:
        def __init__(self, **kwargs):
            self.params = kwargs

        def __call__(self, orig_input, orig_output, grad, **kwargs):
            return [_third_party(orig_input, orig_output, grad, self.params)]

    third_party = {"tf": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "cross_check", "level": "L1"},
        "float32": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
        "int8": {"standard": "binary_equal"},
        "uint8": {"standard": "binary_equal"},
        "int16": {"standard": "binary_equal"},
        "uint16": {"standard": "binary_equal"},
        "int32": {"standard": "binary_equal"},
        "int64": {"standard": "binary_equal"},
    }
