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
"""GEIR 图模式 golden：conv3d 图融合 Pass 用例的整图等价计算。

锚点与连线：
- conv3d_to_conv3dv2_fuse: 单节点 conv3d，y = conv3d(x, w)（Conv3dToConv3dV2FusionPass
  融合后 Conv3DV2 与原 Conv3D 输入输出属性完全一致）
"""

import numpy as np

__spec__ = {
    "conv3d_to_conv3dv2_fuse": "Conv3dToV2FuseSpec",
}


def _simulate_hf32(data):
    """Conv3DV2 fp32 走 HF32：输入按 fp32 19 位（10 位尾数）RNE 截断后再进 cube。"""
    bits = np.ascontiguousarray(data, dtype=np.float32).view(np.uint32)
    shift = np.uint32(13)
    mask = np.uint32((1 << 13) - 1)
    half = np.uint32(1 << 12)
    low = bits & mask
    base = bits & np.uint32(~mask & 0xFFFFFFFF)
    lsb = (bits >> shift) & np.uint32(1)
    round_up = (low > half) | ((low == half) & (lsb == np.uint32(1)))
    rounded = base + round_up.astype(np.uint32) * (np.uint32(1) << shift)
    non_finite = (bits & np.uint32(0x7F800000)) == np.uint32(0x7F800000)
    if non_finite.any():
        rounded = np.where(non_finite, bits, rounded)
    return rounded.view(np.float32)


class Conv3dToV2FuseSpec:
    """conv3d_to_conv3dv2_fuse：单节点 conv3d，d0→x、d1→filter（bias/offset_w 缺省不接）。

    GE pads 语义 [head, tail, top, bottom, left, right]（NDHWC 下 head/tail 为 D 维），
    strides/dilations 为 5 元素列表（NDHWC 下 [1, sd, sh, sw, 1]）。

    float32 输出路由 close 判据（fp32 原样进 golden，消费 CSV precision_tolerances）；
    fp16/bf16 维持默认 mixed。"""

    tolerance = {"float32": {"standard": "close"}}

    def golden(*args, **kwargs):
        import torch
        import torch.nn.functional as F

        x, filt = args[0], args[1]
        attrs = kwargs.get("o0") or {}
        strides = list(attrs.get("strides", [1, 1, 1, 1, 1]))
        pads = list(attrs.get("pads", [0, 0, 0, 0, 0, 0]))
        dilations = list(attrs.get("dilations", [1, 1, 1, 1, 1]))
        groups = int(attrs.get("groups", 1))
        data_format = str(attrs.get("data_format", "NDHWC")).upper()

        if data_format == "NDHWC":
            x_n = np.transpose(x, (0, 4, 1, 2, 3))
            sd, sh, sw = strides[1], strides[2], strides[3]
            dd, dh, dw = dilations[1], dilations[2], dilations[3]
        else:
            x_n = x
            sd, sh, sw = strides[2], strides[3], strides[4]
            dd, dh, dw = dilations[2], dilations[3], dilations[4]

        x_n = np.asarray(x_n)
        filt = np.asarray(filt)
        # filter 按 input_ori_formats 声明转 NCDHW：DHWCN (kd,kh,kw,kc,oc) → transpose(4,3,0,1,2)
        fmts = kwargs.get("input_ori_formats") or ()
        wfmt = str(fmts[1]).upper() if 1 < len(fmts) else "NCDHW"
        if wfmt == "DHWCN":
            filt = np.transpose(filt, (4, 3, 0, 1, 2))
        if x_n.dtype == np.float32:
            # fp32 输入：默认 HF32 截断（19 位 RNE）
            x_n = _simulate_hf32(x_n)
            filt = _simulate_hf32(filt)
        # golden 一律以 fp32 计算（不做载体升精度；半精度不经 torch——CPU half
        # conv3d 兼容性、ml_dtypes bf16 载体 torch.from_numpy 不支持）
        x_n = x_n.astype(np.float32)
        filt = filt.astype(np.float32)

        t_x = torch.from_numpy(np.ascontiguousarray(x_n))
        t_w = torch.from_numpy(np.ascontiguousarray(filt))
        # GE pads [head, tail, top, bottom, left, right] → F.pad 尾轴起 (l, r, t, b, front, back)
        if any(pads):
            t_x = F.pad(t_x, (pads[4], pads[5], pads[2], pads[3], pads[0], pads[1]))
        out = F.conv3d(
            t_x,
            t_w,
            None,
            stride=(sd, sh, sw),
            padding=0,
            dilation=(dd, dh, dw),
            groups=groups,
        ).numpy()

        if data_format == "NDHWC":
            out = np.transpose(out, (0, 2, 3, 4, 1))

        dts = kwargs.get("output_dtypes") or ()
        out_dtype = dts[0] if dts else "float16"
        return [out.astype(out_dtype)]
