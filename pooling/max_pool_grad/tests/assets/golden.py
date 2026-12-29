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

import ast

import numpy as np

__golden__ = {"kernel": {"max_pool_grad": "max_pool_grad_golden"}}
__spec__ = {
    "max_pool_grad": "MaxPoolGradKernelSpec",
    "tf.raw_ops.MaxPoolGrad": "TfMaxPoolGradSpec",
}

_CHUNK_ELEMS = 1 << 25  # window elements materialised at once by _max_pool_grad_numpy
_SCAN_ELEMS = 1 << 24  # input elements scanned per step by _has_special_values


def nhwc_2_nc1hwc0(array, dtype):
    shape_from = array.shape
    axis_n = shape_from[0]
    axis_h = shape_from[1]
    axis_w = shape_from[2]
    axis_c = shape_from[3]
    c0 = 32 if dtype == "int8" or dtype == "uint8" else 16
    c1 = (axis_c + c0 - 1) // c0
    x_pad = np.zeros((axis_n, c1 * c0, axis_h, axis_w), dtype)
    tmp_array = array.reshape(shape_from)
    tmp_array = np.transpose(tmp_array, axes=(0, 3, 1, 2))
    x_pad[:, :axis_c, :, :] = tmp_array
    tmp_array = (
        x_pad.reshape(axis_n, c1, c0, axis_h, axis_w).transpose(0, 1, 3, 4, 2).copy()
    )
    return tmp_array


def nc1hwc0_2_nhwc(array, shape_to):
    shape_from = array.shape
    axis_n = shape_from[0]
    axis_c1 = shape_from[1]
    axis_h = shape_from[2]
    axis_w = shape_from[3]
    axis_c0 = shape_from[4]
    c_pad = (
        None if axis_c1 * axis_c0 == shape_to[3] else shape_to[3] - axis_c1 * axis_c0
    )
    array_shape = array.reshape(axis_n, axis_c1, axis_h, axis_w, axis_c0)
    tmp_input_tensor = np.transpose(array_shape, axes=(0, 2, 3, 1, 4))
    tmp_input_tensor = tmp_input_tensor.reshape(
        (axis_n, axis_h, axis_w, axis_c1 * axis_c0)
    )
    return tmp_input_tensor[:, :, :, :c_pad]


def _pool_geometry(h, w, kh, kw, sh, sw, padding):
    """Output size and padding (SAME: pad_before = pad_total // 2), as TensorFlow computes them."""
    if padding == "SAME":
        ho, wo = -(-h // sh), -(-w // sw)
        pad_h = max((ho - 1) * sh + kh - h, 0)
        pad_w = max((wo - 1) * sw + kw - w, 0)
        return ho, wo, pad_h // 2, pad_h - pad_h // 2, pad_w // 2, pad_w - pad_w // 2
    if padding == "VALID":
        if h < kh or w < kw:
            raise ValueError(
                f"computed output size would be negative for input {(h, w)} and window {(kh, kw)}"
            )
        return (h - kh) // sh + 1, (w - kw) // sw + 1, 0, 0, 0, 0
    raise ValueError(f"unsupported padding {padding!r}")


def _has_special_values(x):
    """NaN or -inf anywhere in x, scanned in bounded pieces along the batch axis."""
    step = max(1, _SCAN_ELEMS // max(1, int(np.prod(x.shape[1:]))))
    for start in range(0, x.shape[0], step):
        piece = x[start : start + step]
        if np.isnan(piece).any() or (piece == -np.inf).any():
            return True
    return False


def _max_pool_grad_numpy(x, grad, kh, kw, sh, sw, padding):
    """
    NumPy reference on logical NHWC tensors: x (N, H, W, C) and grad (N, HO, WO, C) in the
    same float dtype, result shaped like x. The running maximum of a window starts at its
    first in-bounds element and is replaced only by a strictly greater later element, so ties
    keep the first element; a NaN always replaces it, so a window containing NaN selects its
    last NaN in scan order, as the kernel does. Overlapping windows add their grad in (oh, ow)
    order and every addition is rounded in the dtype of x.
    """
    n, h, w, c = x.shape
    ho, wo, pt, pb, pl, pr = _pool_geometry(h, w, kh, kw, sh, sw, padding)
    if grad.shape != (n, ho, wo, c):
        raise ValueError(
            f"expected orig_output shape to be {(n, ho, wo, c)}, but got {tuple(grad.shape)}"
        )
    result = np.zeros(
        x.shape, dtype=x.dtype
    )  # C order: reshape(-1) below must stay a view
    if x.size == 0:
        return result

    xp = np.full((n, h + pt + pb, w + pl + pr, c), -np.inf, dtype=x.dtype)
    xp[:, pt : pt + h, pl : pl + w] = x
    win = kh * kw
    # Without NaN / -inf in x the -inf padding never wins and a plain argmax is exact;
    # otherwise windows containing NaN and all -inf windows have to be handled explicitly.
    special = _has_special_values(x)
    if special:
        validp = np.zeros(xp.shape[:-1], dtype=bool)
        validp[:, pt : pt + h, pl : pl + w] = True

    # batch pieces keep the materialised window block under the chunk budget
    n_per = max(1, _CHUNK_ELEMS // max(1, wo * c * win))
    for n0 in range(0, n, n_per):
        n1 = min(n, n0 + n_per)
        nb = n1 - n0
        rows_per = max(1, _CHUNK_ELEMS // max(1, nb * wo * c * win))
        batch = np.arange(n0, n1)[:, None, None, None]
        chan = np.arange(c)
        a = 0
        while a < ho:
            b = min(ho, a + rows_per)
            rb = b - a
            row_span = (rb - 1) * sh + 1
            col_span = (wo - 1) * sw + 1
            block = np.empty((nb, rb, wo, c, win), dtype=x.dtype)
            ok = np.empty((nb, rb, wo, win), dtype=bool) if special else None
            for index in range(win):
                i, j = divmod(index, kw)
                block[..., index] = xp[
                    n0:n1,
                    a * sh + i : a * sh + i + row_span : sh,
                    j : j + col_span : sw,
                    :,
                ]
                if special:
                    ok[..., index] = validp[
                        n0:n1,
                        a * sh + i : a * sh + i + row_span : sh,
                        j : j + col_span : sw,
                    ]
            if special:
                isnan = np.isnan(block)
                block[isnan] = -np.inf
            pick = block.argmax(axis=-1)
            if special:
                first = ok.argmax(axis=-1)[..., None, None]  # first in-bounds position
                all_neg_inf = (
                    np.take_along_axis(block, pick[..., None], axis=-1)[..., 0]
                    == -np.inf
                )
                pick = np.where(all_neg_inf, first[..., 0], pick)
                # A window containing NaN routes its gradient to the last NaN in scan order.
                last_nan = win - 1 - np.argmax(isnan[..., ::-1], axis=-1)
                pick = np.where(isnan.any(axis=-1), last_nan, pick)
            di, dj = pick // kw, pick % kw
            row_in = (np.arange(a, b) * sh - pt)[None, :, None, None] + di
            col_in = np.arange(wo)[None, :, None] * sw - pl + dj
            flat = ((batch * h + row_in) * w + col_in) * c + chan
            np.add.at(
                result.reshape(-1), flat.reshape(-1), grad[n0:n1, a:b].reshape(-1)
            )
            a = b
    return result


def _max_pool_grad_tf(x1, x2, grad, ksize, strides, padding, data_format, dtype):
    """
    TensorFlow MaxPoolGrad on logical 4D tensors (NHWC or NCHW), used as the cross_check
    third party while the golden is the NumPy reference. The parameters follow
    @max_pool_grad_def.cpp, and the result uses the same layout as the inputs.
    """
    import tensorflow as tf

    input_data, input_orig_y_data, grad_data = x1, x2, grad
    if data_format == "NCHW":
        input_data = np.transpose(x1, (0, 2, 3, 1))
        input_orig_y_data = np.transpose(x2, (0, 2, 3, 1))
        grad_data = np.transpose(grad, (0, 2, 3, 1))
        ksize = [ksize[0], ksize[2], ksize[3], ksize[1]]
        strides = [strides[0], strides[2], strides[3], strides[1]]

    compute_dtype = "float16" if dtype == "float16" else "float32"
    res = tf.raw_ops.MaxPoolGrad(
        orig_input=tf.convert_to_tensor(np.asarray(input_data, dtype=compute_dtype)),
        orig_output=tf.convert_to_tensor(
            np.asarray(input_orig_y_data, dtype=compute_dtype)
        ),
        grad=tf.convert_to_tensor(np.asarray(grad_data, dtype=compute_dtype)),
        ksize=ksize,
        strides=strides,
        padding=padding,
        data_format="NHWC",
    ).numpy()
    if data_format == "NCHW":
        res = np.transpose(res, (0, 3, 1, 2))
    return res


def max_pool_grad_golden(
    x1, x2, grad, *, ksize, strides, padding, data_format="NHWC", **kwargs
):
    """
    Golden function for max_pool_grad.
    All the parameters (names and order) follow @max_pool_grad_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.
    The reference is computed with NumPy (see _max_pool_grad_numpy); the TensorFlow call
    is the cross_check third party (MaxPoolGradKernelSpec.ThirdPartyImpl).

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    """
    input_shape, input_orig_y_shape, grad_shape = kwargs["input_ori_shapes"][:3]
    dtype = kwargs["input_dtypes"][0]
    if data_format == "NCHW":
        x, g = (np.transpose(a, (0, 2, 3, 1)) for a in (x1, grad))
        kh, kw, sh, sw = ksize[2], ksize[3], strides[2], strides[3]
    else:
        x = nc1hwc0_2_nhwc(x1, input_shape)
        g = nc1hwc0_2_nhwc(grad, grad_shape)
        kh, kw, sh, sw = ksize[1], ksize[2], strides[1], strides[2]
    compute_dtype = np.float16 if dtype == "float16" else np.float32
    res = _max_pool_grad_numpy(
        np.asarray(x, compute_dtype),
        np.asarray(g, compute_dtype),
        kh,
        kw,
        sh,
        sw,
        padding,
    )
    if data_format == "NCHW":
        res = np.transpose(res, (0, 3, 1, 2))
    else:
        res = nhwc_2_nc1hwc0(res, dtype)
    return res.astype(kwargs["output_dtypes"][0], copy=False)


def _parse(value):
    return ast.literal_eval(value) if isinstance(value, str) else value


class MaxPoolGradKernelSpec:
    @staticmethod
    def golden(x1, x2, grad, **kwargs):
        return [max_pool_grad_golden(x1, x2, grad, **kwargs)]

    class ThirdPartyImpl:
        def __call__(
            self, x1, x2, grad, *, ksize, strides, padding, data_format="NHWC", **kwargs
        ):
            x1, x2, grad = (np.asarray(value) for value in (x1, x2, grad))
            dtype = x1.dtype.name
            res = _max_pool_grad_tf(
                x1,
                x2,
                grad,
                _parse(ksize),
                _parse(strides),
                padding,
                data_format,
                dtype,
            )
            if data_format != "NCHW":
                res = nhwc_2_nc1hwc0(res, dtype)
            return [res.astype(x1.dtype, copy=False)]

    third_party = {"tf": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "cross_check", "level": "L1"},
        "float32": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
    }


class TfMaxPoolGradSpec:
    @staticmethod
    def golden(
        orig_input,
        orig_output,
        grad,
        ksize,
        strides,
        padding,
        data_format="NHWC",
        **kwargs,
    ):
        del orig_output, kwargs
        x = (
            orig_input.numpy()
            if hasattr(orig_input, "numpy")
            else np.asarray(orig_input)
        )
        g = grad.numpy() if hasattr(grad, "numpy") else np.asarray(grad)
        dtype = x.dtype
        compute_dtype = np.float16 if dtype == np.float16 else np.float32
        x_work = np.asarray(x, compute_dtype)
        g_work = np.asarray(g, compute_dtype)
        ksize = _parse(ksize)
        strides = _parse(strides)
        if data_format == "NCHW":
            x_work = np.transpose(x_work, (0, 2, 3, 1))
            g_work = np.transpose(g_work, (0, 2, 3, 1))
            kh, kw, sh, sw = ksize[2], ksize[3], strides[2], strides[3]
        else:
            kh, kw, sh, sw = ksize[1], ksize[2], strides[1], strides[2]
        res = _max_pool_grad_numpy(x_work, g_work, kh, kw, sh, sw, padding)
        if data_format == "NCHW":
            res = np.transpose(res, (0, 3, 1, 2))
        return [res.astype(dtype, copy=False)]

    class ThirdPartyImpl:
        def __call__(
            self,
            orig_input,
            orig_output,
            grad,
            *,
            ksize,
            strides,
            padding,
            data_format="NHWC",
            **kwargs,
        ):
            del kwargs
            x = (
                orig_input.numpy()
                if hasattr(orig_input, "numpy")
                else np.asarray(orig_input)
            )
            y = (
                orig_output.numpy()
                if hasattr(orig_output, "numpy")
                else np.asarray(orig_output)
            )
            g = grad.numpy() if hasattr(grad, "numpy") else np.asarray(grad)
            res = _max_pool_grad_tf(
                x,
                y,
                g,
                _parse(ksize),
                _parse(strides),
                padding,
                data_format,
                x.dtype.name,
            )
            return [res.astype(x.dtype, copy=False)]

    third_party = {"tf": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "cross_check", "level": "L1"},
        "float32": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
    }
