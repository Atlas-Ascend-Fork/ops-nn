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

__golden__ = {"kernel": {"max_pool3d_grad": "max_pool3d_grad_golden"}}
__spec__ = {
    "max_pool3d_grad": "MaxPool3DGradKernelSpec",
    "tf.raw_ops.MaxPool3DGrad": "TfMaxPool3DGradSpec",
}

_CHUNK_ELEMS = 1 << 23


# __input__ = {"kernel": {"max_pool3d_grad": "customize_inputs"}}
def _forward_max_pool3d(orig_x, ksize, strides, padding, pads, data_format):
    x = orig_x.astype(np.float32)
    x_shape = x.shape
    if data_format == "NDHWC":
        n, d, h, w, c = x_shape
        kd, kh, kw = ksize[1], ksize[2], ksize[3]
        sd, sh, sw = strides[1], strides[2], strides[3]
        x = np.transpose(x, (0, 4, 1, 2, 3))
    elif data_format == "NCDHW":
        n, c, d, h, w = x_shape
        kd, kh, kw = ksize[2], ksize[3], ksize[4]
        sd, sh, sw = strides[2], strides[3], strides[4]
    else:
        raise ValueError(f"Unsupported data_format: {data_format}")
    if padding == "SAME":
        yd = (d + sd - 1) // sd
        yh = (h + sh - 1) // sh
        yw = (w + sw - 1) // sw
        pad_d = max((yd - 1) * sd + kd - d, 0)
        pad_h = max((yh - 1) * sh + kh - h, 0)
        pad_w = max((yw - 1) * sw + kw - w, 0)
        pf, pb = pad_d // 2, pad_d - pad_d // 2
        pt, pbo = pad_h // 2, pad_h - pad_h // 2
        pl, pr = pad_w // 2, pad_w - pad_w // 2
    elif padding == "VALID":
        yd = (d - kd) // sd + 1
        yh = (h - kh) // sh + 1
        yw = (w - kw) // sw + 1
        pf = pb = pt = pbo = pl = pr = 0
    else:
        if pads is not None and len(pads) == 6:
            pf, pb, pt, pbo, pl, pr = pads
        elif pads is not None and len(pads) == 3:
            pf, pt, pl = pads
            pb, pbo, pr = pads
        else:
            pf = pb = pt = pbo = pl = pr = 0
        yd = (d + pf + pb - kd) // sd + 1
        yh = (h + pt + pbo - kh) // sh + 1
        yw = (w + pl + pr - kw) // sw + 1
    if pf or pb or pt or pbo or pl or pr:
        x = np.pad(
            x, ((0, 0), (0, 0), (pf, pb), (pt, pbo), (pl, pr)), constant_values=-np.inf
        )
    y = np.zeros((n, c, yd, yh, yw), dtype=np.float32)
    for nn in range(n):
        for cc in range(c):
            for od in range(yd):
                for oh in range(yh):
                    for ow in range(yw):
                        ds, hs, ws = od * sd, oh * sh, ow * sw
                        window = x[nn, cc, ds : ds + kd, hs : hs + kh, ws : ws + kw]
                        y[nn, cc, od, oh, ow] = window.max()
    if data_format == "NDHWC":
        y = np.transpose(y, (0, 2, 3, 4, 1))
    return y.astype(orig_x.dtype)


def customize_inputs(
    orig_x,
    orig_y,
    grads,
    *,
    ksize,
    strides,
    padding="SAME",
    pads=None,
    data_format="NDHWC",
    **kwargs,
):
    orig_x = (
        np.arange(orig_x.size, dtype=np.float32)
        .reshape(orig_x.shape)
        .astype(orig_x.dtype)
    )
    grads = (
        np.arange(grads.size, dtype=np.float32).reshape(grads.shape).astype(grads.dtype)
    )
    orig_y = _forward_max_pool3d(orig_x, ksize, strides, padding, pads, data_format)
    return (orig_x, orig_y, grads)


def max_pool3d_grad_golden(
    orig_x,
    orig_y,
    grads,
    *,
    ksize,
    strides,
    padding="SAME",
    pads=None,
    data_format="NDHWC",
    **kwargs,
):
    """
    Golden function for max_pool3d_grad.
    All the parameters (names and order) follow @max_pool3d_grad_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.
    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name
    Returns:
        Output tensor
    """
    input_dtype = orig_x.dtype
    x_shape = orig_x.shape
    y_shape = orig_y.shape
    if data_format == "NDHWC":
        n, d, h, w, c = x_shape
        yn, yd, yh, yw, yc = y_shape
    elif data_format == "NCDHW":
        n, c, d, h, w = x_shape
        yn, yc, yd, yh, yw = y_shape
    else:
        raise ValueError(f"Unsupported data_format: {data_format}")
    if len(ksize) == 5:
        if data_format == "NDHWC":
            kd, kh, kw = ksize[1], ksize[2], ksize[3]
            sd, sh, sw = strides[1], strides[2], strides[3]
        else:
            kd, kh, kw = ksize[2], ksize[3], ksize[4]
            sd, sh, sw = strides[2], strides[3], strides[4]
    else:
        kd, kh, kw = ksize[0], ksize[1], ksize[2]
        sd, sh, sw = strides[0], strides[1], strides[2]
    if padding == "SAME":
        pad_d = max((yd - 1) * sd + kd - d, 0)
        pad_h = max((yh - 1) * sh + kh - h, 0)
        pad_w = max((yw - 1) * sw + kw - w, 0)
        pad_front = pad_d // 2
        pad_back = pad_d - pad_front
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        padding_tuple = (pad_front, pad_back, pad_top, pad_bottom, pad_left, pad_right)
    elif padding == "VALID":
        padding_tuple = (0, 0, 0, 0, 0, 0)
    else:
        if pads is not None and len(pads) == 6:
            padding_tuple = (pads[0], pads[1], pads[2], pads[3], pads[4], pads[5])
        elif pads is not None and len(pads) == 3:
            padding_tuple = (pads[0], pads[0], pads[1], pads[1], pads[2], pads[2])
        else:
            padding_tuple = (0, 0, 0, 0, 0, 0)
    pad_front, pad_back, pad_top, pad_bottom, pad_left, pad_right = padding_tuple
    x_work_dtype = np.float64 if orig_x.dtype == np.float64 else np.float32
    x = orig_x.astype(x_work_dtype)
    g = grads.astype(np.float64)
    if data_format == "NDHWC":
        x = np.transpose(x, (0, 4, 1, 2, 3))
        g = np.transpose(g, (0, 4, 1, 2, 3))
    grad_output = _max_pool3d_grad_numpy(
        x,
        g,
        kd,
        kh,
        kw,
        sd,
        sh,
        sw,
        pad_front,
        pad_back,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        yd,
        yh,
        yw,
    )
    if data_format == "NDHWC":
        grad_output = np.transpose(grad_output, (0, 2, 3, 4, 1))
    result = grad_output
    if input_dtype.name == "bfloat16":
        # ml_dtypes.bfloat16 直接转换; transpose 后的非连续数组禁用 view() 位操作
        return result.astype(input_dtype)
    elif input_dtype == np.float16:
        return result.astype(np.float16, copy=False)
    else:
        return result.astype(input_dtype, copy=False)


def _max_pool3d_grad_numpy(
    x,
    g,
    kd,
    kh,
    kw,
    sd,
    sh,
    sw,
    pad_front,
    pad_back,
    pad_top,
    pad_bottom,
    pad_left,
    pad_right,
    yd,
    yh,
    yw,
):
    n, c, d, h, w = x.shape
    result = np.zeros((n, c, d, h, w), dtype=np.float64)
    if 0 in (n, c, d, h, w, yd, yh, yw):
        return result
    win = kd * kh * kw
    if win <= 0 or sd <= 0 or sh <= 0 or sw <= 0:
        return result

    back_d = max(pad_back, (yd - 1) * sd + kd - d - pad_front, 0)
    back_h = max(pad_bottom, (yh - 1) * sh + kh - h - pad_top, 0)
    back_w = max(pad_right, (yw - 1) * sw + kw - w - pad_left, 0)
    xp = np.full(
        (n, c, d + pad_front + back_d, h + pad_top + back_h, w + pad_left + back_w),
        -np.inf,
        dtype=x.dtype,
    )
    xp[
        :,
        :,
        pad_front : pad_front + d,
        pad_top : pad_top + h,
        pad_left : pad_left + w,
    ] = x

    output_plane = yd * yh * yw
    total_slots = c * output_plane
    chunk_slots = max(1, _CHUNK_ELEMS // win)
    flat_result = result.reshape(-1)
    for nn in range(n):
        xp_n = xp[nn]
        g_flat = g[nn].reshape(-1)
        for q0 in range(0, total_slots, chunk_slots):
            q1 = min(total_slots, q0 + chunk_slots)
            q = np.arange(q0, q1, dtype=np.int64)
            c_idx = q // output_plane
            spatial = q % output_plane
            pd = spatial // (yh * yw)
            rem = spatial % (yh * yw)
            ph = rem // yw
            pw = rem % yw
            block = np.empty((q.size, win), dtype=x.dtype)
            ok = np.empty((q.size, win), dtype=bool)
            d_offsets = np.empty(win, dtype=np.int64)
            h_offsets = np.empty(win, dtype=np.int64)
            w_offsets = np.empty(win, dtype=np.int64)
            for index in range(win):
                dd, remainder = divmod(index, kh * kw)
                dh, dw = divmod(remainder, kw)
                dp = pd * sd + dd
                hp = ph * sh + dh
                wp = pw * sw + dw
                block[:, index] = xp_n[c_idx, dp, hp, wp]
                d_in = dp - pad_front
                h_in = hp - pad_top
                w_in = wp - pad_left
                ok[:, index] = (
                    (d_in >= 0)
                    & (d_in < d)
                    & (h_in >= 0)
                    & (h_in < h)
                    & (w_in >= 0)
                    & (w_in < w)
                )
                d_offsets[index] = dd
                h_offsets[index] = dh
                w_offsets[index] = dw

            isnan = np.isnan(block)
            block_cmp = block.copy()
            block_cmp[isnan] = -np.inf
            max_val = block_cmp.max(axis=-1)
            first_match = ok & ~isnan & (block_cmp == max_val[:, None])
            pick = first_match.argmax(axis=-1).astype(np.int64)
            nan_any = isnan.any(axis=-1)
            last_nan = win - 1 - np.argmax(isnan[:, ::-1], axis=-1)
            pick = np.where(nan_any, last_nan, pick)

            d_in = pd * sd - pad_front + d_offsets[pick]
            h_in = ph * sh - pad_top + h_offsets[pick]
            w_in = pw * sw - pad_left + w_offsets[pick]
            flat = (((nn * c + c_idx) * d + d_in) * h + h_in) * w + w_in
            win_valid = ok.any(axis=-1)
            grad_chunk = g_flat[q]
            np.add.at(flat_result, flat[win_valid], grad_chunk[win_valid])
    return result


def _parse(value):
    return ast.literal_eval(value) if isinstance(value, str) else value


def _tensor(value):
    import tensorflow as tf

    try:
        return tf.convert_to_tensor(value)
    except (TypeError, ValueError, tf.errors.OpError):
        dtype = getattr(value, "dtype", None)
        if str(getattr(dtype, "name", dtype)).lower() == "bfloat16" and hasattr(
            value, "tolist"
        ):
            return tf.convert_to_tensor(value.tolist(), dtype=tf.bfloat16)
        raise


def _max_pool3d_grad_tf(
    orig_x, orig_y, grads, ksize, strides, padding, pads, data_format
):
    """
    TensorFlow MaxPool3DGrad used as the cross_check third party while the golden
    is the NumPy reference. The TensorFlow CPU kernel only supports NDHWC/float32,
    so the computation is carried out in that layout and dtype.
    """
    import tensorflow as tf

    orig_x_t = _tensor(orig_x)
    orig_y_t = _tensor(orig_y)
    grads_t = _tensor(grads)
    input_dtype = orig_x_t.dtype
    if 0 in orig_x_t.shape.as_list() or 0 in grads_t.shape.as_list():
        return tf.zeros_like(orig_x_t)

    x, y, g = orig_x_t, orig_y_t, grads_t
    if input_dtype != tf.float32:
        x = tf.cast(x, tf.float32)
        y = tf.cast(y, tf.float32)
        g = tf.cast(g, tf.float32)
    depth, height, width = (
        x.shape.as_list()[1:4] if data_format == "NDHWC" else x.shape.as_list()[2:5]
    )
    if data_format == "NCDHW":
        x = tf.transpose(x, [0, 2, 3, 4, 1])
        y = tf.transpose(y, [0, 2, 3, 4, 1])
        g = tf.transpose(g, [0, 2, 3, 4, 1])
    if len(ksize) == 5:
        spatial = (1, 2, 3) if data_format == "NDHWC" else (2, 3, 4)
        kernel = [ksize[axis] for axis in spatial]
        stride = [strides[axis] for axis in spatial]
    else:
        kernel, stride = list(ksize[:3]), list(strides[:3])
    ksize_tf, strides_tf = [1, *kernel, 1], [1, *stride, 1]

    pad_front = pad_back = pad_top = pad_bottom = pad_left = pad_right = 0
    if padding == "CALCULATED":
        if pads is not None and len(pads) == 6:
            pad_front, pad_back, pad_top, pad_bottom, pad_left, pad_right = pads
        elif pads is not None and len(pads) == 3:
            pad_front = pad_back = pads[0]
            pad_top = pad_bottom = pads[1]
            pad_left = pad_right = pads[2]
        # TensorFlow has no explicit padding: pad the input and run VALID pooling.
        x = tf.pad(
            x,
            [
                [0, 0],
                [pad_front, pad_back],
                [pad_top, pad_bottom],
                [pad_left, pad_right],
                [0, 0],
            ],
            constant_values=float("-inf"),
        )
        x_shape = x.shape.as_list()
        y_shape = y.shape.as_list()
        extra = [
            max(
                (x_shape[axis] - ksize_tf[axis]) // strides_tf[axis]
                + 1
                - y_shape[axis],
                0,
            )
            for axis in (1, 2, 3)
        ]
        # Windows that fit in the padded input but have no gradient get a zero gradient.
        y = tf.pad(y, [[0, 0], [0, extra[0]], [0, extra[1]], [0, extra[2]], [0, 0]])
        g = tf.pad(g, [[0, 0], [0, extra[0]], [0, extra[1]], [0, extra[2]], [0, 0]])
        padding = "VALID"

    result = tf.raw_ops.MaxPool3DGrad(
        orig_input=x,
        orig_output=y,
        grad=g,
        ksize=ksize_tf,
        strides=strides_tf,
        padding=padding,
    )
    result = result[
        :,
        pad_front : pad_front + depth,
        pad_top : pad_top + height,
        pad_left : pad_left + width,
        :,
    ]
    if data_format == "NCDHW":
        result = tf.transpose(result, [0, 4, 1, 2, 3])
    return tf.cast(result, input_dtype)


class MaxPool3DGradKernelSpec:
    @staticmethod
    def golden(orig_x, orig_y, grads, **kwargs):
        return [max_pool3d_grad_golden(orig_x, orig_y, grads, **kwargs)]

    class ThirdPartyImpl:
        def __call__(
            self,
            orig_x,
            orig_y,
            grads,
            *,
            ksize,
            strides,
            padding="SAME",
            pads=None,
            data_format="NDHWC",
            **kwargs,
        ):
            return [
                _max_pool3d_grad_tf(
                    orig_x,
                    orig_y,
                    grads,
                    _parse(ksize),
                    _parse(strides),
                    padding,
                    _parse(pads),
                    data_format,
                )
            ]

    third_party = {"tf": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "cross_check", "level": "L1"},
        "float32": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
    }


class TfMaxPool3DGradSpec:
    @staticmethod
    def golden(
        orig_input,
        orig_output,
        grad,
        ksize,
        strides,
        padding="SAME",
        data_format="NDHWC",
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
        return [
            max_pool3d_grad_golden(
                x,
                y,
                g,
                ksize=_parse(ksize),
                strides=_parse(strides),
                padding=padding,
                data_format=data_format,
            )
        ]

    class ThirdPartyImpl:
        def __call__(
            self,
            orig_input,
            orig_output,
            grad,
            *,
            ksize,
            strides,
            padding="SAME",
            data_format="NDHWC",
            **kwargs,
        ):
            del kwargs
            return [
                _max_pool3d_grad_tf(
                    orig_input,
                    orig_output,
                    grad,
                    _parse(ksize),
                    _parse(strides),
                    padding,
                    None,
                    data_format,
                )
            ]

    third_party = {"tf": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "cross_check", "level": "L1"},
        "float32": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
    }
