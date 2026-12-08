#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software: you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""TTK golden plugin for DepthwiseConv2D (kernel / geir flow).

depthwise conv is a grouped convolution with groups=C_in: the numeric core and the
output dtype conversion are reused from ../conv2d_v2/tests/assets/golden.py
(conv2d_v2_golden). This file only adapts the filter layout, maps padding to
pad_mode, and downcasts the Promote (float64) inputs.
"""

import importlib.util
import pathlib

import numpy as np

__golden__ = {
    "kernel": {
        "DepthwiseConv2D": "depthwise_conv2d_golden",
        "depthwise_conv2d": "depthwise_conv2d_golden",
    },
}

NCHW_FORMAT = "NCHW"
DEFAULT_DATA_FORMAT = "NHWC"  # data_format default of the GE IR / def.cpp

_CONV2DV2_MODULE = None


def _conv2dv2_module():
    """Load the conv2d_v2 golden by file path (TTK loads plugins by path, so package imports are unavailable)."""
    global _CONV2DV2_MODULE
    if _CONV2DV2_MODULE is None:
        path = (
            pathlib.Path(__file__).resolve().parents[3]
            / "conv2d_v2"
            / "tests"
            / "assets"
            / "golden.py"
        )
        spec = importlib.util.spec_from_file_location(
            "ttk_conv2d_v2_golden_core", str(path)
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _CONV2DV2_MODULE = module
    return _CONV2DV2_MODULE


def _depthwise_weight(x, weight, data_format):
    """Reshape the depthwise filter into a grouped-conv weight; returns (weight, groups)."""
    if data_format == NCHW_FORMAT:
        # filter NCHW [C*M, 1, kh, kw] is already a valid grouped-conv weight
        return weight, int(x.shape[1])
    channels = int(x.shape[3])
    kh, kw, _, multiplier = weight.shape
    return weight.transpose(2, 3, 0, 1).reshape(
        channels * multiplier, 1, kh, kw
    ), channels


def depthwise_conv2d_golden(
    x,
    filter,
    bias=None,
    offset_w=None,
    *,
    strides,
    pads=(0, 0, 0, 0),
    dilations=(1, 1, 1, 1),
    data_format=None,
    offset_x=0,
    pad_mode=None,
    **kwargs,
):
    """DepthwiseConv2D golden shared by the kernel / GEIR paths; numeric core and dtype come from conv2d_v2."""
    # Empty/degenerate input: return a 0-element array instead of failing inside torch
    if (
        x is None
        or filter is None
        or getattr(x, "size", 0) == 0
        or getattr(filter, "size", 0) == 0
    ):
        out_dtypes = kwargs.get("output_dtypes") or []
        out_dtype = (
            out_dtypes[0] if out_dtypes and out_dtypes[0] is not None else np.float32
        )
        return np.zeros(
            (0,), dtype=np.dtype(out_dtype) if isinstance(out_dtype, str) else out_dtype
        )

    formats = list(kwargs.get("input_formats") or [DEFAULT_DATA_FORMAT])
    data_format = str(data_format or formats[0] or DEFAULT_DATA_FORMAT).upper()
    weight, derived_groups = _depthwise_weight(x, filter, data_format)

    # x follows the resolved data_format; the filter is already NCHW, declaring it avoids a second transpose
    kwargs["input_formats"] = [data_format, NCHW_FORMAT]
    kwargs.setdefault("output_formats", [data_format])

    # legacy depthwise padding (SAME/VALID) maps to pad_mode; defaults to SPECIFIC (which uses pads)
    mode = str(pad_mode or kwargs.pop("padding", "") or "SPECIFIC").upper()

    # TTK Promote upcasts fp32 inputs to float64, while the conv2d_v2 HF32 branch only
    # matches float32; without downcasting, the HF32 truncation would be skipped (fp32
    # depthwise takes the Conv2DV2 HF32 path on device).
    if x.dtype == np.float64:
        x = x.astype(np.float32)
        weight = weight.astype(np.float32)
        if bias is not None and getattr(bias, "dtype", None) == np.float64:
            bias = bias.astype(np.float32)

    quantized = x.dtype in (np.int8, np.int16)
    if quantized:
        # quantized input: compute in float32 then cast back to int32 (previous depthwise behavior)
        kwargs["output_dtypes"] = [np.dtype("float32")]
    if kwargs.get("enable_hf32") is None:
        # fp32 depthwise takes the Conv2DV2 HF32 path on device; fp16/bf16 are already on the HF32 grid
        kwargs["enable_hf32"] = x.dtype == np.float32

    call_kwargs = dict(kwargs)
    call_kwargs.update(
        strides=strides,
        pads=pads,
        dilations=dilations,
        groups=derived_groups,
        data_format=data_format,
        offset_x=offset_x,
        pad_mode=mode,
    )
    out = _conv2dv2_module().conv2d_v2_golden(x, weight, bias, offset_w, **call_kwargs)
    return out.astype(np.int32) if quantized else out


__spec__ = {"depthwise_to_conv2d_fuse": "DepthwiseToConv2dFuseSpec"}


class DepthwiseToConv2dFuseSpec:
    """depthwise_to_conv2d_fuse：单节点 depthwise_conv2d，d0→x、d1→filter、
    d2→bias（offset_w 缺省不接）；DepthwiseToConv2dFusionPass 融合后语义不变，
    golden 复用本文件 depthwise_conv2d_golden，属性从嵌套 o0 展平传入。"""

    def golden(*args, **kwargs):
        x, filt = args[0], args[1]
        bias = args[2] if len(args) > 2 else None
        attrs = kwargs.get("o0") or {}
        pass_kwargs = {
            k: kwargs[k]
            for k in ("input_formats", "output_formats", "output_dtypes")
            if k in kwargs
        }
        return depthwise_conv2d_golden(
            x,
            filt,
            bias,
            None,
            strides=list(attrs.get("strides", [1, 1, 1, 1])),
            pads=list(attrs.get("pads", [0, 0, 0, 0])),
            dilations=list(attrs.get("dilations", [1, 1, 1, 1])),
            data_format=str(attrs.get("data_format", "NHWC")).upper(),
            **pass_kwargs,
        )
