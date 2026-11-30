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
"""TTK golden plugin for DepthwiseConv2D (kernel/geir flow).

golden math: depthwise convolution = grouped convolution with groups=C_in, computed on
CPU with torch.nn.functional.conv2d; fp16/bf16 inputs are upcast to fp32 first and cast
back afterwards to keep golden precision.

GEIR (GE graph mode): DepthwiseConv2D is a distinct operator
(conv/depthwise_conv2d/op_graph/depthwise_conv2d_proto.h) that shares this compute
core; its data_format defaults to "NHWC" (the kernel operator defaults to NCHW).
"""

__spec__ = {"depthwise_conv2d": "DepthwiseConv2DTestSpec"}

__golden__ = {
    "kernel": {"DepthwiseConv2D": "depthwise_conv2d_geir_golden"},
}

import numpy as np
import torch
import torch.nn.functional as F


HF32_SHIFT = 13


def simulate_hf32_precision(data):
    """Simulate HF32 precision: round the fp32 mantissa to 10 bits (RNE on the low 13
    bits, keeping the 8-bit exponent).

    Origin: an fp32 depthwise convolution is rewritten on the graph into Conv2D(groups=C)
    -> Conv2DV2; conv_fusion_utils_pass computes
    enable_hf32 = (fmap dtype is FLOAT) and _op_impl_mode_enum in {0x1, 0x2, 0x40}
    (the default is 1) and sets fixed_shift_value = 13, so the Conv2DV2 HF32 path reduces
    the input mantissa to 10 bits (the fp16 mantissa width, but with the fp32 exponent
    range). The fp32 reference must apply the same truncation to match the device.
    """
    arr = np.ascontiguousarray(data)
    # Under Promote mode TTK upcasts fp32 inputs to float64, so convert back to fp32
    # before the HF32 truncation; fp16/bf16 (mantissa <= 10 bits) are already on the HF32
    # grid, so the truncation is an idempotent no-op.
    if arr.dtype == np.float64:
        arr = arr.astype(np.float32)
    if arr.dtype != np.float32:
        return data
    bits = arr.view(np.uint32)
    shift = HF32_SHIFT
    mask = np.uint32((1 << shift) - 1)
    half = np.uint32(1 << (shift - 1))
    low = bits & mask
    base = bits & np.uint32(~mask & 0xFFFFFFFF)
    lsb = (bits >> np.uint32(shift)) & np.uint32(1)
    round_up = (low > half) | ((low == half) & (lsb == np.uint32(1)))
    rounded = base + round_up.astype(np.uint32) * np.uint32(1 << shift)
    # NaN/Inf (exponent all ones) keep their classification: truncating a signalling
    # NaN payload would turn 0x7f800001 into +Inf (0xff800001 into -Inf), and a
    # full-payload NaN could even carry into the sign bit. Leave them bit-identical.
    non_finite = (bits & np.uint32(0x7F800000)) == np.uint32(0x7F800000)
    if non_finite.any():
        rounded = np.where(non_finite, bits, rounded)
    return rounded.view(np.float32)


class DepthwiseConv2DTestSpec:
    @staticmethod
    def golden(x, w, *args, **kwargs):
        strides = list(kwargs.get("strides", [1, 1, 1, 1]))
        pads = list(kwargs.get("pads", [0, 0, 0, 0]))
        dilations = list(kwargs.get("dilations", [1, 1, 1, 1]))
        data_format = kwargs.get("data_format", "NCHW")
        padding_mode = str(kwargs.get("padding", "") or "").upper()
        bias = args[0] if args and args[0] is not None else None

        # Quantized inputs/outputs are INT32; fp16/bf16 are compared in fp32 (the tolerance covers the low-precision rounding); otherwise follow the input dtype
        if x.dtype in (np.int8, np.int16):
            out_dtype = np.int32
        elif x.dtype in (np.float16,) or str(x.dtype) == "bfloat16":
            out_dtype = np.float32
        else:
            out_dtype = x.dtype

        # Empty/degenerate input guard: TTK versions may pass an empty filter with a non-4D
        # shape (crash observed in an isolated environment); return an empty array (0
        # elements) so it aligns with an empty output graph (0 bytes) by size=0.
        if (
            x is None
            or w is None
            or x.ndim < 2
            or w.ndim < 2
            or x.size == 0
            or w.size == 0
        ):
            return [np.zeros((0,), dtype=out_dtype)]
        # bf16 (ml_dtypes) cannot be fed to torch.from_numpy, so upcast to float32 first; fp16/fp32 semantics are unchanged
        # fp32 inputs always take HF32 on the graph: in the fusion chain
        # enable_hf32 = (fmap dtype is FLOAT) and _op_impl_mode_enum in {0x1,0x2,0x40}
        # (the default is 1) with fixed_shift_value=13, so the input mantissa must be
        # rounded to 10 bits to match the device. The CSV enable_hf32 attribute is not
        # consulted, Promote mode may upcast inputs to float64, and fp16/bf16 inputs are
        # already on the HF32 grid, so all floating inputs are truncated here.
        x = simulate_hf32_precision(x)
        w = simulate_hf32_precision(w)
        # Note: bias is NOT HF32-truncated - the device adds bias in fp32 on the fixpipe
        # (measured: only truncating x/filter matches the device bit-exactly).
        bt = bias
        xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        wt = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32))
        bt = (
            torch.from_numpy(np.ascontiguousarray(bt, dtype=np.float32))
            if bt is not None
            else None
        )

        if data_format == "NHWC":
            # x: [N,H,W,C] -> [N,C,H,W]
            xt = xt.permute(0, 3, 1, 2)
            # filter HWCN [kh,kw,C,M] -> [C*M,1,kh,kw] (group-major)
            kh, kw, _, _ = wt.shape
            wt = wt.permute(2, 3, 0, 1).reshape(-1, 1, kh, kw)
            sh, sw = strides[1], strides[2]
            dh, dw = dilations[1], dilations[2]
        else:
            # filter NCHW [C*M,1,kh,kw] can be used as is
            sh, sw = strides[2], strides[3]
            dh, dw = dilations[2], dilations[3]
        groups = xt.shape[1]
        in_h, in_w = int(xt.shape[2]), int(xt.shape[3])
        kh, kw = int(wt.shape[2]), int(wt.shape[3])

        # the padding attr overrides pads (same three-level precedence as infershape: _padding > "padding" > pads)
        if padding_mode == "SAME":
            pt, pb, pl, pr = DepthwiseConv2DTestSpec._same_pads(
                in_h, in_w, kh, kw, sh, sw, dh, dw
            )
        elif padding_mode == "VALID":
            pt, pb, pl, pr = 0, 0, 0, 0
        else:
            pt, pb, pl, pr = pads[0], pads[1], pads[2], pads[3]

        if pt != pb or pl != pr:
            xt = F.pad(xt, (int(pl), int(pr), int(pt), int(pb)))
            pad2 = (0, 0)
        else:
            pad2 = (int(pt), int(pl))

        # Zero-tensor/zero-output-channel guard: depthwise outC = filterN * filterC; return a zero array when it is 0
        if data_format == "NHWC":
            out_c = int(w.shape[2]) * int(w.shape[3])
        else:
            out_c = int(w.shape[0]) * int(w.shape[1])
        if out_c == 0 or in_h == 0 or in_w == 0:
            oh = max((in_h + pt + pb - dh * (kh - 1) - 1) // sh + 1, 0)
            ow = max((in_w + pl + pr - dw * (kw - 1) - 1) // sw + 1, 0)
            if data_format == "NHWC":
                shape = (xt.shape[0], oh, ow, out_c)
            else:
                shape = (xt.shape[0], out_c, oh, ow)
            return [np.zeros(shape).astype(out_dtype)]

        yt = F.conv2d(
            xt,
            wt,
            bt,
            stride=(int(sh), int(sw)),
            padding=pad2,
            dilation=(int(dh), int(dw)),
            groups=int(groups),
        )
        if data_format == "NHWC":
            yt = yt.permute(0, 2, 3, 1)
        return [yt.numpy().astype(out_dtype)]

    @staticmethod
    def _same_pads(in_h, in_w, kh, kw, sh, sw, dh, dw):
        def one(i, k, s, d):
            eff = (k - 1) * d + 1
            out = -(-i // s)
            total = max((out - 1) * s + eff - i, 0)
            before = total // 2
            return before, total - before

        pt, pb = one(in_h, kh, sh, dh)
        pl, pr = one(in_w, kw, sw, dw)
        return pt, pb, pl, pr


# ---------------------------------------------------------------------------
# GEIR pathway (GE graph mode)
# ---------------------------------------------------------------------------
# The GE IR is DepthwiseConv2D (op_graph/depthwise_conv2d_proto.h); its attribute surface
# is identical to the kernel mode (strides/pads REQUIRED, dilations, data_format,
# offset_x) and the numeric contract matches (y = depthwise_conv(x, filter) + bias), so
# the GEIR pathway reuses the compute core above instead of adding a second numeric
# implementation (which would let the two drift apart).
#
# The only difference from the kernel mode is the default value: the GE IR / def.cpp
# defaults data_format to NHWC (ATTR(data_format, String, "NHWC")) while the compute core
# historically defaults to NCHW, so the entry point fills in the GE default before
# calling the core. The GE operator name resolves to that entry point through
# DepthwiseConv2DGeirSpec (see __spec__ / __golden__ at the top of the file).
GEIR_DEPTHWISE_DEFAULT_DATA_FORMAT = "NHWC"


def depthwise_conv2d_geir_golden(x, w, *args, **kwargs):
    """GEIR (GE graph mode) entry: fill in the GE defaults and delegate to the same kernel compute core."""
    if not kwargs.get("data_format"):
        kwargs["data_format"] = GEIR_DEPTHWISE_DEFAULT_DATA_FORMAT
    return DepthwiseConv2DTestSpec.golden(x, w, *args, **kwargs)
