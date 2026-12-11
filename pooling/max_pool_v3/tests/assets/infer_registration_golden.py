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

"""NumPy golden and remote CUDA reference for the MaxPool family."""

import numpy as np

__spec__ = {
    "max_pool": "MaxPoolInferTestSpec",
    "max_pool_v2": "MaxPoolV2InferTestSpec",
    "max_pool_v3": "MaxPoolV3InferTestSpec",
}


def boundary_inputs(x, **kwargs):
    """Include dtype limits and integers that cannot round-trip through FP32."""
    del kwargs
    x = x.copy()
    if np.issubdtype(x.dtype, np.integer):
        limits = np.iinfo(x.dtype)
        probes = [limits.min, limits.max, 0, 1]
        if limits.max > 2**24:
            probes.extend([2**24 + 1, 2**24 + 3, -(2**24 + 1)])
        if limits.max > 2**53:
            probes.extend([2**53 + 1, -(2**53 + 1)])
        count = min(x.size, len(probes))
        x.flat[:count] = probes[:count]
    else:
        probes = [-32, -1, -0.0, 0.0, 1, 32]
        count = min(x.size, len(probes))
        x.flat[:count] = probes[:count]
    return (x,)


def pool_reference(
    x, ksize, strides, mode, pads=(0, 0, 0, 0), global_pooling=False, ceil_mode=False
):
    """Evaluate valid elements of each window independently in NumPy."""
    x = np.asarray(x)
    if not np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float64)
    if global_pooling:
        return np.max(x, axis=(2, 3), keepdims=True)
    kh, kw = int(ksize[2]), int(ksize[3])
    sh, sw = int(strides[2]), int(strides[3])
    h, w = x.shape[2:]
    if mode == "SAME":
        oh, ow = (h + sh - 1) // sh, (w + sw - 1) // sw
        ph, pw = max(0, (oh - 1) * sh + kh - h), max(0, (ow - 1) * sw + kw - w)
        top, left = ph // 2, pw // 2
    else:
        top, bottom, left, right = pads if mode == "CALCULATED" else (0, 0, 0, 0)
        oh = (h + top + bottom - kh + (sh - 1 if ceil_mode else 0)) // sh + 1
        ow = (w + left + right - kw + (sw - 1 if ceil_mode else 0)) // sw + 1
        if ceil_mode:
            oh -= (oh - 1) * sh >= h + top
            ow -= (ow - 1) * sw >= w + left
    values = np.empty((*x.shape[:2], oh, ow), dtype=x.dtype)
    for i in range(oh):
        for j in range(ow):
            start_h, start_w = i * sh - top, j * sw - left
            window = x[
                :,
                :,
                max(start_h, 0) : min(start_h + kh, h),
                max(start_w, 0) : min(start_w + kw, w),
            ]
            values[:, :, i, j] = np.max(window, axis=(2, 3))
    return values


class TorchMaxPool:
    """Run padded pooling windows on the actual remote CUDA device."""

    def __call__(
        self,
        x,
        ksize,
        strides,
        *,
        padding=None,
        padding_mode="CALCULATED",
        pads=(0, 0, 0, 0),
        data_format="NCHW",
        global_pooling=False,
        ceil_mode=False,
        **kwargs,
    ):
        import torch
        import torch.nn.functional as functional

        del kwargs
        if x.device.type != "cuda":
            raise RuntimeError("MaxPool third-party reference requires CUDA")
        if data_format != "NCHW":
            raise ValueError("This regression suite uses NCHW")
        if isinstance(ksize, torch.Tensor):
            ksize = ksize.detach().cpu().tolist()
        if isinstance(strides, torch.Tensor):
            strides = strides.detach().cpu().tolist()
        # Keep integer comparisons exact, including UINT16 and full INT64 limits.
        # CUDA reduction kernels do not implement every narrow unsigned dtype.
        output_dtype = x.dtype
        if not x.is_floating_point():
            x = x.to(torch.int64)
        if global_pooling:
            return x.amax(dim=(2, 3), keepdim=True).to(output_dtype)
        kh, kw = int(ksize[2]), int(ksize[3])
        sh, sw = int(strides[2]), int(strides[3])
        h, w = x.shape[2:]
        mode = padding if padding is not None else padding_mode
        if mode == "SAME":
            oh, ow = (h + sh - 1) // sh, (w + sw - 1) // sw
            ph, pw = max(0, (oh - 1) * sh + kh - h), max(0, (ow - 1) * sw + kw - w)
            top, bottom, left, right = ph // 2, ph - ph // 2, pw // 2, pw - pw // 2
        else:
            top, bottom, left, right = pads if mode == "CALCULATED" else (0, 0, 0, 0)
            oh = (h + top + bottom - kh + (sh - 1 if ceil_mode else 0)) // sh + 1
            ow = (w + left + right - kw + (sw - 1 if ceil_mode else 0)) // sw + 1
            if ceil_mode:
                oh -= (oh - 1) * sh >= h + top
                ow -= (ow - 1) * sw >= w + left
            bottom = max(bottom, (oh - 1) * sh + kh - h - top)
            right = max(right, (ow - 1) * sw + kw - w - left)
        fill = float("-inf") if x.is_floating_point() else torch.iinfo(x.dtype).min
        padded = functional.pad(x, (left, right, top, bottom), value=fill)
        windows = padded.unfold(2, kh, sh).unfold(3, kw, sw)
        return windows[:, :, :oh, :ow].amax(dim=(-2, -1)).to(output_dtype)


class TensorFlowMaxPool:
    """Execute a second CUDA reference when the Torch service is unavailable."""

    def __call__(
        self,
        x,
        ksize,
        strides,
        *,
        padding=None,
        padding_mode="CALCULATED",
        pads=(0, 0, 0, 0),
        data_format="NCHW",
        global_pooling=False,
        ceil_mode=False,
        **kwargs,
    ):
        import tensorflow as tf

        del kwargs
        if "GPU:" not in x.device.upper():
            raise RuntimeError("MaxPool TensorFlow reference requires a GPU input")
        if data_format != "NCHW":
            raise ValueError("This regression suite uses NCHW")
        if tf.is_tensor(ksize):
            ksize = ksize.numpy().tolist()
        if tf.is_tensor(strides):
            strides = strides.numpy().tolist()
        output_dtype = x.dtype
        with tf.device(x.device):
            if x.dtype.is_integer:
                x = tf.cast(x, tf.int64)
            if global_pooling:
                result = tf.reduce_max(x, axis=(2, 3), keepdims=True)
            else:
                kh, kw = int(ksize[2]), int(ksize[3])
                sh, sw = int(strides[2]), int(strides[3])
                h, w = int(x.shape[2]), int(x.shape[3])
                mode = padding if padding is not None else padding_mode
                if mode == "SAME":
                    oh, ow = (h + sh - 1) // sh, (w + sw - 1) // sw
                    ph = max(0, (oh - 1) * sh + kh - h)
                    pw = max(0, (ow - 1) * sw + kw - w)
                    top, bottom = ph // 2, ph - ph // 2
                    left, right = pw // 2, pw - pw // 2
                else:
                    top, bottom, left, right = (
                        pads if mode == "CALCULATED" else (0, 0, 0, 0)
                    )
                    oh = (
                        h + top + bottom - kh + (sh - 1 if ceil_mode else 0)
                    ) // sh + 1
                    ow = (
                        w + left + right - kw + (sw - 1 if ceil_mode else 0)
                    ) // sw + 1
                    if ceil_mode:
                        oh -= (oh - 1) * sh >= h + top
                        ow -= (ow - 1) * sw >= w + left
                    bottom = max(bottom, (oh - 1) * sh + kh - h - top)
                    right = max(right, (ow - 1) * sw + kw - w - left)
                fill = -(2**63) if x.dtype.is_integer else float("-inf")
                padded = tf.pad(
                    x,
                    ((0, 0), (0, 0), (top, bottom), (left, right)),
                    constant_values=fill,
                )
                rows = tf.signal.frame(padded, kh, sh, axis=2)
                windows = tf.signal.frame(rows, kw, sw, axis=4)
                result = tf.reduce_max(windows, axis=(3, 5))[:, :, :oh, :ow]
            result = tf.cast(result, output_dtype)
        if "GPU:" not in result.device.upper():
            raise RuntimeError("MaxPool TensorFlow reference requires a GPU output")
        return result


class MaxPoolInferTestSpec:
    customize_inputs = staticmethod(boundary_inputs)
    third_party = {"torch": TorchMaxPool, "tf": TensorFlowMaxPool}
    tolerance = {
        "float16": {"standard": "cross_check", "level": "L0"},
        "float32": {"standard": "cross_check", "level": "L0"},
        "bfloat16": {"standard": "cross_check", "level": "L0"},
        "int8": {"standard": "binary_equal"},
        "int16": {"standard": "binary_equal"},
        "int32": {"standard": "binary_equal"},
        "int64": {"standard": "binary_equal"},
        "uint8": {"standard": "binary_equal"},
        "uint16": {"standard": "binary_equal"},
    }

    @staticmethod
    def golden(x, *, ksize, strides, padding, data_format="NCHW", **kwargs):
        if data_format != "NCHW":
            raise ValueError("This regression suite uses NCHW")
        return pool_reference(x, ksize, strides, padding)


class MaxPoolV2InferTestSpec(MaxPoolInferTestSpec):
    @staticmethod
    def customize_inputs(x, ksize, strides, **kwargs):
        return (*boundary_inputs(x, **kwargs), ksize, strides)

    @staticmethod
    def golden(x, ksize, strides, *, padding, data_format="NCHW", **kwargs):
        if data_format != "NCHW":
            raise ValueError("This regression suite uses NCHW")
        return pool_reference(x, ksize, strides, padding)


class MaxPoolV3InferTestSpec(MaxPoolInferTestSpec):
    @staticmethod
    def golden(
        x,
        *,
        ksize,
        strides,
        padding_mode="CALCULATED",
        pads=(0, 0, 0, 0),
        data_format="NCHW",
        global_pooling=False,
        ceil_mode=False,
        **kwargs,
    ):
        if data_format != "NCHW":
            raise ValueError("This regression suite uses NCHW")
        return pool_reference(
            x, ksize, strides, padding_mode, pads, global_pooling, ceil_mode
        )
