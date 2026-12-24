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

"""TTK golden plugin for DepthwiseConv2DBackpropInput (kernel / geir flow).

depthwise backward is a grouped conv backward with groups = C_in: the golden builds the
grouped weight from the depthwise filter layout, then computes the input gradient as a
conv_transpose2d with zero padding followed by an exact crop, which keeps asymmetric pads
exact (no center-crop approximation):

    dx_full = conv_transpose2d(dy, w, stride, padding=0, dilation, groups=C_in)
    dx      = dx_full[..., pad_top : pad_top + H, pad_left : pad_left + W]

Filter layouts (per input_formats[1]):
  - NCHW [M, C, kh, kw] : transpose(1,0,2,3) -> [C, M, kh, kw] -> reshape [C*M, 1, kh, kw]
  - NHWC [M, kh, kw, C] : transpose(3,0,1,2) -> [C, M, kh, kw] -> reshape [C*M, 1, kh, kw]
  - HWCN [kh, kw, C, M] : transpose(2,3,0,1) -> [C, M, kh, kw] -> reshape [C*M, 1, kh, kw]
out_backprop / input_grad follow the data_format layout (NCHW or NHWC).
"""

import numpy as np
import torch
import torch.nn.functional as F

__golden__ = {
    "kernel": {
        "DepthwiseConv2DBackpropInput": "depthwise_conv2d_backprop_input_golden",
        "depthwise_conv2d_backprop_input": "depthwise_conv2d_backprop_input_golden",
        "depthwise_conv2_d_backprop_input": "depthwise_conv2d_backprop_input_golden",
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


def _from_nchw(data, data_format):
    if str(data_format).upper() == NCHW_FORMAT:
        return np.ascontiguousarray(data)
    return np.ascontiguousarray(data.transpose(0, 2, 3, 1))


def _grouped_weight(filter_arr, filter_format):
    """Depthwise filter -> torch grouped weight [C*M, 1, kh, kw]; returns (weight, C_in)."""
    fmt = str(filter_format).upper()
    if fmt == "HWCN":
        kh, kw, c, m = filter_arr.shape
        # [kh, kw, C, M] -> [C, M, kh, kw] -> [C*M, 1, kh, kw]
        grouped = filter_arr.transpose(2, 3, 0, 1).reshape(c * m, 1, kh, kw)
        return grouped, c
    if fmt in (NCHW_FORMAT, "NHWC"):
        filter_arr = _to_nchw(filter_arr, fmt)
        m, c, kh, kw = filter_arr.shape
        grouped = filter_arr.transpose(1, 0, 2, 3).reshape(c * m, 1, kh, kw)
        return grouped, c
    raise ValueError(f"unsupported depthwise filter format: {filter_format}")


def _convert_output_dtype(out, output_dtype):
    """Convert to the declared output dtype; unknown dtype names fall back to float32."""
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


def depthwise_conv2d_backprop_input_golden(
    input_size,
    filter,
    out_backprop,
    *,
    strides: list,
    pads: list,
    dilations: list = [1, 1, 1, 1],
    data_format: str = None,
    **kwargs,
):
    """Kernel/GEIR golden for DepthwiseConv2DBackpropInput (depthwise dx)."""
    input_formats = list(
        kwargs.get("input_formats") or ["ND", NCHW_FORMAT, NCHW_FORMAT]
    )
    output_dtypes = kwargs.get("output_dtypes") or ["float16"]
    data_format = str(data_format or input_formats[2] or NCHW_FORMAT).upper()

    if (
        out_backprop is None
        or filter is None
        or getattr(out_backprop, "size", 0) == 0
        or getattr(filter, "size", 0) == 0
    ):
        out_dtype = output_dtypes[0] if output_dtypes and output_dtypes[0] else FP32_STR
        return np.zeros(
            (0,), dtype=np.dtype(out_dtype) if isinstance(out_dtype, str) else out_dtype
        )

    # TTK Promote（mixed/cross_check 比对）会把低精度输入升档（fp32→float64）；
    # --compare close 不升档，bf16 以 ml_dtypes.bfloat16 原生到达，torch.from_numpy
    # 不支持该 dtype——非 fp16/fp32/float64 的输入统一升 fp32（无损）后再计算。
    _TORCH_DYPES = (np.dtype(np.float16), np.dtype(np.float32), np.dtype(np.float64))
    if out_backprop.dtype not in _TORCH_DYPES:
        out_backprop = out_backprop.astype(np.float32)
    if filter.dtype not in _TORCH_DYPES:
        filter = filter.astype(np.float32)
    # fp32 depthwise backward takes the HF32 path on device: round inputs to the HF32
    # grid before computing (fp16/bf16 are already on coarser grids).
    if out_backprop.dtype == np.float64:
        out_backprop = out_backprop.astype(np.float32)
    if filter.dtype == np.float64:
        filter = filter.astype(np.float32)
    if out_backprop.dtype == np.float32:
        out_backprop = _simulate_hf32(out_backprop)
    if filter.dtype == np.float32:
        filter = _simulate_hf32(filter)

    # x shape (N, C, H, W) from the const input_size values, in data_format order
    shape = [int(v) for v in np.asarray(input_size).reshape(-1)]
    if data_format == NCHW_FORMAT:
        n, c, h_in, w_in = shape
    else:
        n, h_in, w_in, c = shape

    grouped, c_in = _grouped_weight(
        filter, input_formats[1] if len(input_formats) > 1 else NCHW_FORMAT
    )
    if c_in != c:
        raise ValueError(f"input_size C={c} disagrees with filter C={c_in}")

    # Strides and dilations follow the feature map layout, independently of the filter.
    if data_format == "NHWC":
        _, s_h, s_w, _ = map(int, strides)
        _, d_h, d_w, _ = map(int, dilations)
    else:
        _, _, s_h, s_w = map(int, strides)
        _, _, d_h, d_w = map(int, dilations)
    p_top, p_bottom, p_left, p_right = [int(v) for v in pads]

    out_channels, _, kh, kw = grouped.shape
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

    dy = torch.from_numpy(
        np.ascontiguousarray(_to_nchw(out_backprop, data_format))
    ).double()
    w = torch.from_numpy(np.ascontiguousarray(grouped)).double()

    # exact gradient: zero-pad conv_transpose then crop the [p_top, p_left] window;
    # positions not covered by any output window get a zero gradient, so a short crop
    # tail is zero-padded back to (H, W)
    full = F.conv_transpose2d(
        dy, w, bias=None, stride=(s_h, s_w), padding=0, dilation=(d_h, d_w), groups=c_in
    )
    dx = full[:, :, p_top : p_top + h_in, p_left : p_left + w_in]
    if dx.shape[2] < h_in or dx.shape[3] < w_in:
        dx = F.pad(dx, (0, w_in - dx.shape[3], 0, h_in - dx.shape[2]))

    out = _from_nchw(dx.numpy(), data_format)
    return _convert_output_dtype(out, output_dtypes[0] if output_dtypes else FP32_STR)
