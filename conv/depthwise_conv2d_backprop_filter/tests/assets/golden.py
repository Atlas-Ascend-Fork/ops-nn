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

"""TTK golden plugin for DepthwiseConv2DBackpropFilter (kernel / geir flow).

depthwise dw is the grouped conv weight gradient with groups = C_in: the golden pads x
manually with (left, right, top, bottom) and computes the gradient via unfold + einsum,
which keeps asymmetric pads exact and avoids aten conv primitives (unavailable for some
grouped/dilated configs on the host):

    patches = unfold(pad(x, (pl, pr, pt, pb)), (kh, kw), stride, dilation)   # [N, C, kh*kw, L]
    dw      = einsum('ncml,nckl->cmk', dy[N, C, M, L], patches)              # [C, M, kh, kw]

output_formats[0] determines the layout of filter_size and filter_grad.
The grouped result [C, M, kh, kw] is restored to that layout:
  - NCHW [M, C, kh, kw] : transpose(1, 0, 2, 3)
  - NHWC [M, kh, kw, C] : transpose(1, 2, 3, 0)
  - HWCN [kh, kw, C, M] : transpose(2, 3, 0, 1)
x / out_backprop follow the data_format layout (NCHW or NHWC); filter_grad dtype is fp32.
"""

import numpy as np
import torch
import torch.nn.functional as F

__golden__ = {
    "kernel": {
        "DepthwiseConv2DBackpropFilter": "depthwise_conv2d_backprop_filter_golden",
        "depthwise_conv2d_backprop_filter": "depthwise_conv2d_backprop_filter_golden",
        "depthwise_conv2_d_backprop_filter": "depthwise_conv2d_backprop_filter_golden",
    },
}

NCHW_FORMAT = "NCHW"
FP32_STR = "float32"


def _simulate_hf32(data):
    """Round fp32 data to the HF32 grid (10-bit mantissa, round-half-up) as the A5 fp32
    conv-backward path reads its inputs in HF32."""
    if data.dtype != np.dtype(np.float32):
        return data
    bits = data.view(np.int32)
    bits = np.left_shift(np.right_shift(np.right_shift(bits, 12) + 1, 1), 13)
    return bits.view(np.float32)


def _to_nchw(data, data_format):
    if str(data_format).upper() == NCHW_FORMAT:
        return data
    return np.ascontiguousarray(data.transpose(0, 3, 1, 2))


def _convert_output_dtype(out, output_dtype):
    dtype_map = {
        "float16": np.float16,
        "float32": np.float32,
        "float": np.float32,
        "bfloat16": "ml_dtypes.bfloat16",
    }
    dtype_ref = dtype_map.get(str(output_dtype))
    if dtype_ref is None:
        return out.astype(np.float32)
    if isinstance(dtype_ref, str):
        module_name, dtype_name = dtype_ref.split(".")
        try:
            dtype_cls = getattr(
                __import__(module_name, fromlist=[dtype_name]), dtype_name
            )
        except (ImportError, AttributeError):
            return out.astype(np.float32)
        return np.ascontiguousarray(out.astype(dtype_cls))
    return np.ascontiguousarray(out.astype(dtype_ref))


def depthwise_conv2d_backprop_filter_golden(
    x,
    filter_size,
    out_backprop,
    *,
    strides: list,
    pads: list,
    dilations: list = [1, 1, 1, 1],
    data_format: str = None,
    **kwargs,
):
    """Kernel/GEIR golden for DepthwiseConv2DBackpropFilter (depthwise dw)."""
    input_formats = list(
        kwargs.get("input_formats") or [NCHW_FORMAT, "ND", NCHW_FORMAT]
    )
    output_formats = list(kwargs.get("output_formats") or [NCHW_FORMAT])
    output_dtypes = kwargs.get("output_dtypes") or [FP32_STR]
    data_format = str(data_format or input_formats[0] or NCHW_FORMAT).upper()

    if (
        x is None
        or out_backprop is None
        or getattr(x, "size", 0) == 0
        or getattr(out_backprop, "size", 0) == 0
    ):
        out_dtype = output_dtypes[0] if output_dtypes and output_dtypes[0] else FP32_STR
        return np.zeros(
            (0,), dtype=np.dtype(out_dtype) if isinstance(out_dtype, str) else out_dtype
        )

    # TTK Promote（mixed/cross_check 比对）会把低精度输入升档（fp32→float64）；
    # --compare close 不升档，bf16 以 ml_dtypes.bfloat16 原生到达，torch.from_numpy
    # 不支持该 dtype——非 fp16/fp32/float64 的输入统一升 fp32（无损）后再计算。
    _TORCH_DYPES = (np.dtype(np.float16), np.dtype(np.float32), np.dtype(np.float64))
    if x.dtype not in _TORCH_DYPES:
        x = x.astype(np.float32)
    if out_backprop.dtype not in _TORCH_DYPES:
        out_backprop = out_backprop.astype(np.float32)
    # fp32 depthwise backward takes the HF32 path on device: round inputs to the HF32
    # grid before computing (fp16/bf16 are already on coarser grids).
    if x.dtype == np.float64:
        x = x.astype(np.float32)
    if out_backprop.dtype == np.float64:
        out_backprop = out_backprop.astype(np.float32)
    if x.dtype == np.float32:
        x = _simulate_hf32(x)
    if out_backprop.dtype == np.float32:
        out_backprop = _simulate_hf32(out_backprop)

    # filter_size follows filter_grad, independently of the feature map layout.
    fshape = [int(v) for v in np.asarray(filter_size).reshape(-1)]
    fmt = str(output_formats[0] if output_formats else NCHW_FORMAT).upper()
    if fmt == "HWCN":
        kh, kw, c, m = fshape
    elif fmt == "NHWC":
        m, kh, kw, c = fshape
    else:
        m, c, kh, kw = fshape

    x_nchw = _to_nchw(x, data_format)
    if c != x_nchw.shape[1]:
        raise ValueError(f"filter_size C={c} disagrees with x C={x_nchw.shape[1]}")

    # Strides and dilations follow the feature map layout, independently of the filter.
    if data_format == "NHWC":
        _, s_h, s_w, _ = map(int, strides)
        _, d_h, d_w, _ = map(int, dilations)
    else:
        _, _, s_h, s_w = map(int, strides)
        _, _, d_h, d_w = map(int, dilations)
    p_top, p_bottom, p_left, p_right = [int(v) for v in pads]

    n, _, h_in, w_in = x_nchw.shape
    out_channels = c * m
    if min(s_h, s_w, d_h, d_w) <= 0:
        raise ValueError("Spatial strides and dilations must be positive")
    ho = (h_in + p_top + p_bottom - d_h * (kh - 1) - 1) // s_h + 1
    wo = (w_in + p_left + p_right - d_w * (kw - 1) - 1) // s_w + 1
    expected = (
        (n, ho, wo, out_channels)
        if data_format == "NHWC"
        else (n, out_channels, ho, wo)
    )
    if out_backprop.shape != expected:
        raise ValueError(
            f"out_backprop shape {out_backprop.shape} disagrees with expected {data_format} shape {expected}"
        )

    xt = torch.from_numpy(np.ascontiguousarray(x_nchw)).double()
    dy = torch.from_numpy(
        np.ascontiguousarray(_to_nchw(out_backprop, data_format))
    ).double()

    # asymmetric-safe: manual pad, then unfold + einsum (no aten conv primitives)
    x_pad = F.pad(xt, (p_left, p_right, p_top, p_bottom))
    patches = F.unfold(x_pad, (kh, kw), dilation=(d_h, d_w), stride=(s_h, s_w))
    patches = patches.reshape(n, c, kh * kw, ho * wo)
    dy_r = dy.reshape(n, c, m, ho * wo)
    dw = torch.einsum("ncml,nckl->cmk", dy_r, patches).reshape(c, m, kh, kw)

    dw = dw.numpy()
    if fmt == "HWCN":
        # [C, M, kh, kw] -> [kh, kw, C, M]
        dw = dw.transpose(2, 3, 0, 1)
    elif fmt == "NHWC":
        dw = dw.transpose(1, 2, 3, 0)
    else:
        # [C, M, kh, kw] -> [M, C, kh, kw]
        dw = dw.transpose(1, 0, 2, 3)
    return _convert_output_dtype(
        np.ascontiguousarray(dw), output_dtypes[0] if output_dtypes else FP32_STR
    )
