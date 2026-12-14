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
"""GEIR 图模式 golden：conv2d 图融合 Pass 用例的整图等价计算。

锚点与连线：
- conv2d_quant_process_fuse: ascend_quant→conv2d→ascend_dequant，量化回退语义
- conv2d_to_conv2dv2_fuse: 单节点 conv2d，y = conv(x, w)
- conv2d_fixpipe_to_extendconv2d_fuse: conv2d(int8→int32)→fixpipe(dequant)，
  y = conv_int32(x, w) * fixpipe_scale(bits[31:13]→fp32)
"""

import numpy as np

__spec__ = {
    "conv2d_quant_process_fuse": "Conv2dQuantProcessFuseSpec",
    "conv2d_to_conv2dv2_fuse": "Conv2dToV2FuseSpec",
    "conv2d_fixpipe_to_extendconv2d_fuse": "Conv2DFixPipeToExtendFuseSpec",
}


def _node_attrs(kwargs, node):
    return kwargs.get("o%d" % node) or {}


def _conv2d_attrs(kwargs, node):
    attrs = _node_attrs(kwargs, node)
    strides = list(attrs.get("strides", [1, 1, 1, 1]))
    pads = list(attrs.get("pads", [0, 0, 0, 0]))
    dilations = list(attrs.get("dilations", [1, 1, 1, 1]))
    groups = int(attrs.get("groups", 1))
    data_format = str(attrs.get("data_format", "NCHW")).upper()
    return strides, pads, dilations, groups, data_format


def _fixpipe_scale_f32(scale):
    """NPU fixpipe 取低 32 位中的 bits[31:13]（19 位）作为 fp32 dequant 值。
    scale 支持 (OC,) 数组或单值标量（标量按位型转换后随乘法广播到全通道）。"""
    scale_arr = np.atleast_1d(np.array(scale))
    return np.bitwise_and(scale_arr.astype(np.uint32), np.uint32(0xFFFFE000)).view(
        np.float32
    )


def _scale_bcast(scale, data_format):
    """deq/fixpipe scale (OC,) 或标量 → 按输出布局广播：NCHW 需 (oc,1,1)
    （numpy 尾维对齐，(oc,) 会错配到 W 维），NHWC 尾维对齐可直接乘。"""
    arr = _fixpipe_scale_f32(scale)
    if str(data_format).upper() != "NHWC":
        arr = arr.reshape(-1, 1, 1)
    return arr


def _simulate_hf32(data):
    """Conv2DV2 fp32 走 HF32：输入按 fp32 19 位（10 位尾数）RNE 截断后再进 cube。"""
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


def _torch_conv2d(x, filt, bias, strides, pads, dilations, groups, data_format):
    import torch
    import torch.nn.functional as F

    nhwc = data_format == "NHWC"
    if nhwc:
        x = np.transpose(x, (0, 3, 1, 2))
        sh, sw, dh, dw = strides[1], strides[2], dilations[1], dilations[2]
    else:
        sh, sw, dh, dw = strides[2], strides[3], dilations[2], dilations[3]
    t_x = torch.from_numpy(np.ascontiguousarray(x))
    t_w = torch.from_numpy(np.ascontiguousarray(filt))
    t_b = torch.from_numpy(np.ascontiguousarray(bias)) if bias is not None else None
    # GE pads [top, bottom, left, right] → F.pad 尾轴起的 (left, right, top, bottom)
    if any(pads):
        t_x = F.pad(t_x, (pads[2], pads[3], pads[0], pads[1]))
    out = F.conv2d(
        t_x, t_w, bias=t_b, stride=(sh, sw), padding=0, dilation=(dh, dw), groups=groups
    )
    if nhwc:
        return np.transpose(out.numpy(), (0, 2, 3, 1))
    return out.numpy()


def _out_dtype(kwargs, idx=0, default="float16"):
    dts = kwargs.get("output_dtypes") or ()
    d = dts[idx] if idx < len(dts) else default
    # str（float16/int8 等）或 TTK 解析好的 numpy dtype 对象（bfloat16/fp8）均可直接 astype
    return d


def _to_torch_filter(filt, kwargs, filt_idx=1):
    """filter 按 input_ori_formats 声明转 torch 的 (oc,kc,kh,kw)：HWCN (kh,kw,kc,oc) → transpose(3,2,0,1)。"""
    fmts = kwargs.get("input_ori_formats") or ()
    fmt = str(fmts[filt_idx]).upper() if filt_idx < len(fmts) else "NCHW"
    if fmt == "HWCN":
        filt = np.transpose(filt, (3, 2, 0, 1))
    return filt


class Conv2dQuantProcessFuseSpec:
    """conv2d_quant_process_fuse：d0→ascend_quant.x、d1→conv2d.filter、d2→ascend_dequant.deq_scale。
    Bias 优化模式：quant/dequant 结构保留 + QuantBiasOptimization 折算 int32 bias
    （用例无 bias → 补零 bias，scale=1/offset=0/deq_scale=1 时折算不改变数值）：
    y = dequant(conv_int8(xq, w))，xq = clip(round(x*scale+offset))；
    量化回退模式：weight/bias 回退 fp16 后 conv_fp16（整值无损），y 数值同式。"""

    def golden(*args, **kwargs):
        x, filt, deq_scale = args[0], args[1], args[2]
        attrs0 = _node_attrs(kwargs, 0)
        scale = float(attrs0.get("scale", 1.0))
        offset = float(attrs0.get("offset", 0.0))
        xq = np.clip(np.round(x.astype(np.float32) * scale + offset), -128, 127).astype(
            np.int8
        )
        strides, pads, dilations, groups, data_format = _conv2d_attrs(kwargs, 1)
        # pass 按 C 选择模式（doc：C 不大于 fp16 C0(16) 且 conv 支持 fp16 → 回退）：
        # - 量化回退（C≤16）：AscendQuant/AscendDequant 删除，conv 直接吃原始 fp16 x
        #   （weight 按 scale 回退 fp16），golden 建模融合后语义 y = fp16(conv(x, w))——
        #   连续随机 x 下与源图 conv(round(x)) 的差异为量化误差（pass 设计使然，
        #   整值 x 时两者一致）；
        # - Bias 优化（C>16）：quant/dequant 结构保留，源图语义精确保持
        #   y = deq(conv_int8(round(x), w))（int32 累加精确）。
        c_in = x.shape[-1] if str(data_format).upper() == "NHWC" else x.shape[1]
        if c_in <= 16:
            # 量化回退：dequant 节点删除，输出为 conv fp16 结果（不乘 deq_scale）
            out = _torch_conv2d(
                x.astype(np.float32),
                filt.astype(np.float32),
                None,
                strides,
                pads,
                dilations,
                groups,
                data_format,
            )
            return [out.astype(_out_dtype(kwargs, 0))]
        conv32 = _torch_conv2d(
            xq.astype(np.float64),
            filt.astype(np.float64),
            None,
            strides,
            pads,
            dilations,
            groups,
            data_format,
        ).astype(np.int32)
        y = conv32.astype(np.float64) * _scale_bcast(deq_scale, data_format)
        dts = kwargs.get("output_dtypes") or ()
        if len(dts) <= 1:
            return [y.astype(_out_dtype(kwargs, 0))]
        return [xq, conv32, y.astype(_out_dtype(kwargs, 2))]


class Conv2dToV2FuseSpec:
    """conv2d_to_conv2dv2_fuse：单节点 conv2d，d0→x、d1→filter、d2→bias
    （offset_w 缺省不接）。融合后 Conv2DV2 与原 Conv2D 输入输出属性完全一致：y = conv(x, w)。
    fp32 输入走的 HF32 路径（输入 19 位 RNE 截断，实测 attr 未配置时设备同样
    截断）；golden 一律以 fp32 计算，不做载体升精度。"""

    # float32 输出路由 close 判据：close 不在 PROMOTE_GOLDEN_TOKENS 内（fp32 原样
    # 进 golden，无 float64 载体），且消费 CSV precision_tolerances=(rtol, ptol)
    tolerance = {"float32": {"standard": "close"}}

    def golden(*args, **kwargs):
        x, filt = np.asarray(args[0]), np.asarray(args[1])
        bias = np.asarray(args[2]).astype(np.float32) if len(args) > 2 else None
        filt = _to_torch_filter(filt, kwargs)
        strides, pads, dilations, groups, data_format = _conv2d_attrs(kwargs, 0)
        if x.dtype == np.float32:
            # fp32 输入：默认 HF32 截断（19 位 RNE，bias 不截断）
            x = _simulate_hf32(x)
            filt = _simulate_hf32(filt)
        x = x.astype(np.float32)
        filt = filt.astype(np.float32)
        out = _torch_conv2d(
            x, filt, bias, strides, pads, dilations, groups, data_format
        )
        return [out.astype(_out_dtype(kwargs))]


class Conv2DFixPipeToExtendFuseSpec:
    """conv2d_fixpipe_to_extendconv2d_fuse：d0→conv2d.x、d1→conv2d.filter、（int8 路径时 d2→fixpipe.quant_scale_0）。
    图输出 [o0:y（conv 输出）, o1:y（最终输出）]。
    fp16+AscendQuant 路径（post_quant 单元）：y = quant(conv_fp16(x, w))，
    xq = clip(rint(conv * scale + offset), -128, 127)。
    int8+AscendDequant 路径（pre_conv 单元）：y = conv_int32(x, w) * fixpipe_scale(scale)。"""

    def golden(*args, **kwargs):
        x, filt = args[0], args[1]
        filt = _to_torch_filter(np.asarray(filt), kwargs)
        scale = args[2] if len(args) > 2 else None
        strides, pads, dilations, groups, data_format = _conv2d_attrs(kwargs, 0)
        out = _torch_conv2d(
            x.astype(np.float32),
            filt.astype(np.float32),
            None,
            strides,
            pads,
            dilations,
            groups,
            data_format,
        )
        attrs1 = _node_attrs(kwargs, 1)
        if "scale" in attrs1 or "offset" in attrs1:
            # AscendQuant 后处理：y = rint(conv * scale + offset) 截断 int8
            qs = float(attrs1.get("scale", 1.0))
            qo = float(attrs1.get("offset", 0.0))
            y = np.clip(np.rint(out * qs + qo), -128, 127).astype(np.int8)
            return [out.astype(_out_dtype(kwargs, 0)), y]
        # AscendDequant 后处理：y = conv_int32 * fixpipe_scale
        # （fp32 卷积对 int8 输入精确等价 int32 累加：|乘积|≤127²、部分和
        # <2^24 均为 fp32 可精确表示整数，累加无舍入，故 astype(int32) 无损）
        out32 = out.astype(np.int32)
        y = out32.astype(np.float64) * _scale_bcast(scale, data_format)
        dts = kwargs.get("output_dtypes") or ()
        if len(dts) <= 1:
            # 融合后 ExtendConv2D 仅保留 fp16 输出（int32 中间量不可作图输出）
            return [y.astype(_out_dtype(kwargs, 0))]
        return [out32, y.astype(_out_dtype(kwargs, 1))]
