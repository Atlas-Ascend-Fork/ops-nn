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
"""

import numpy as np

__spec__ = {
    "conv2d_quant_process_fuse": "Conv2dQuantProcessFuseSpec",
    "conv2d_quant_process_pad_fuse": "Conv2dQuantProcessPadFuseSpec",
    "conv2d_to_conv2dv2_fuse": "Conv2dToV2FuseSpec",
    "pad_conv2d_fuse": "PadConv2dFuseSpec",
    "aabiasadd_conv_fuse": "AaBiasaddConvFuseSpec",
    "aabiasadd_conv_add_rev_fuse": "AaBiasaddConvFuseSpec",
    "aabiasadd_depthwise_biasadd_fuse": "AaDepthwiseAddFuseSpec",
    "aabiasadd_conv3d_add_fuse": "AaConv3dAddFuseSpec",
    "aabiasadd_conv3d_reshape_add_fuse": "AaConv3dReshapeAddFuseSpec",
    "aconv2d_mul_fuse": "AConv2dMulFuseSpec",
    "aconv3d_mul_fuse": "AConv3dMulFuseSpec",
    "padv3_conv2d_fuse": "PadConv2dFuseSpec",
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
    elif fmt == "NHWC":
        filt = np.transpose(filt, (0, 3, 1, 2))
    return filt


def _prep(arr):
    a = np.asarray(arr)
    if a.dtype in (np.float32, np.float64):
        return _simulate_hf32(a.astype(np.float32))
    return a.astype(np.float32)


def _conv2d(x, w, bias, attrs, filter_fmt=None):
    import torch
    import torch.nn.functional as F

    if filter_fmt and str(filter_fmt).upper() == "HWCN":
        w = np.transpose(np.asarray(w), (3, 2, 0, 1))

    fmt = str(attrs.get("data_format", "NCHW")).upper()
    strides = list(attrs.get("strides", [1, 1, 1, 1]))
    pads = list(attrs.get("pads", [0, 0, 0, 0]))
    dil = list(attrs.get("dilations", [1, 1, 1, 1]))
    groups = int(attrs.get("groups", 1))

    x = _prep(x)
    w = _prep(w)
    if fmt == "NHWC":
        x = np.transpose(x, (0, 3, 1, 2))
        sh, sw, dh, dw = strides[1], strides[2], dil[1], dil[2]
    else:
        sh, sw, dh, dw = strides[2], strides[3], dil[2], dil[3]

    t_x = torch.from_numpy(np.ascontiguousarray(x)).float()
    t_w = torch.from_numpy(np.ascontiguousarray(w)).float()
    t_b = None
    if bias is not None:
        t_b = (
            torch.from_numpy(np.ascontiguousarray(np.asarray(bias).astype("float32")))
            .float()
            .reshape(-1)
        )
    if any(pads):
        t_x = F.pad(t_x, (pads[2], pads[3], pads[0], pads[1]))
    y = F.conv2d(
        t_x, t_w, bias=t_b, stride=(sh, sw), padding=0, dilation=(dh, dw), groups=groups
    )
    if fmt == "NHWC":
        return np.transpose(y.numpy(), (0, 2, 3, 1))
    return y.numpy()


def _depthwise2d(x, w, bias, attrs, filter_fmt=None):
    import torch
    import torch.nn.functional as F

    fmt = str(attrs.get("data_format", "NHWC")).upper()
    strides = list(attrs.get("strides", [1, 1, 1, 1]))
    pads = list(attrs.get("pads", [0, 0, 0, 0]))
    dil = list(attrs.get("dilations", [1, 1, 1, 1]))

    x = _prep(x)
    w = _prep(w)
    if filter_fmt is None:
        filter_fmt = "HWCN" if fmt == "NHWC" else "NCHW"
    filter_fmt = str(filter_fmt).upper()
    if filter_fmt == "HWCN":
        kh, kw, c, m = w.shape
        t_w = (
            torch.from_numpy(np.ascontiguousarray(w))
            .float()
            .permute(2, 3, 0, 1)
            .reshape(-1, 1, kh, kw)
        )
        groups = c
    else:
        cin_expected = x.shape[3] if fmt == "NHWC" else x.shape[1]
        if w.ndim == 4 and w.shape[1] == 1 and w.shape[0] == cin_expected:
            c = int(w.shape[0])
            t_w = (
                torch.from_numpy(np.ascontiguousarray(w))
                .float()
                .reshape(c, 1, w.shape[2], w.shape[3])
            )
            groups = c
        elif w.ndim == 4 and w.shape[0] == 1 and w.shape[1] == cin_expected:
            c = int(w.shape[1])
            t_w = torch.from_numpy(
                np.ascontiguousarray(np.transpose(w, (1, 0, 2, 3)))
            ).float()
            groups = c
        else:
            mult, cin, kh, kw = w.shape
            t_w = torch.from_numpy(
                np.ascontiguousarray(
                    np.transpose(w, (1, 0, 2, 3)).reshape(cin * mult, 1, kh, kw)
                )
            ).float()
            groups = int(cin)
    if fmt == "NHWC":
        x = np.transpose(x, (0, 3, 1, 2))
        sh, sw, dh, dw = strides[1], strides[2], dil[1], dil[2]
    else:
        sh, sw, dh, dw = strides[2], strides[3], dil[2], dil[3]

    t_x = torch.from_numpy(np.ascontiguousarray(x)).float()
    t_b = None
    if bias is not None:
        t_b = (
            torch.from_numpy(np.ascontiguousarray(np.asarray(bias).astype("float32")))
            .float()
            .reshape(-1)
        )
    if any(pads):
        t_x = F.pad(t_x, (pads[2], pads[3], pads[0], pads[1]))
    y = F.conv2d(
        t_x, t_w, bias=t_b, stride=(sh, sw), padding=0, dilation=(dh, dw), groups=groups
    )
    if fmt == "NHWC":
        return np.transpose(y.numpy(), (0, 2, 3, 1))
    return y.numpy()


def _conv3d(x, w, bias, attrs, filter_fmt=None):
    import torch
    import torch.nn.functional as F

    if filter_fmt and str(filter_fmt).upper() == "DHWCN":
        w = np.transpose(np.asarray(w), (4, 3, 0, 1, 2))

    fmt = str(attrs.get("data_format", "NCDHW")).upper()
    strides = list(attrs.get("strides", [1, 1, 1, 1, 1]))
    pads = list(attrs.get("pads", [0, 0, 0, 0, 0, 0]))
    dil = list(attrs.get("dilations", [1, 1, 1, 1, 1]))
    groups = int(attrs.get("groups", 1))

    x = _prep(x)
    w = _prep(w)
    if fmt == "NDHWC":
        x = np.transpose(x, (0, 4, 1, 2, 3))
        sd, sh, sw, dd, dh, dw = (
            strides[1],
            strides[2],
            strides[3],
            dil[1],
            dil[2],
            dil[3],
        )
    else:
        sd, sh, sw, dd, dh, dw = (
            strides[2],
            strides[3],
            strides[4],
            dil[2],
            dil[3],
            dil[4],
        )

    t_x = torch.from_numpy(np.ascontiguousarray(x)).float()
    t_w = torch.from_numpy(np.ascontiguousarray(w)).float()
    t_b = None
    if bias is not None:
        t_b = (
            torch.from_numpy(np.ascontiguousarray(np.asarray(bias).astype("float32")))
            .float()
            .reshape(-1)
        )
    if any(pads):
        t_x = F.pad(t_x, (pads[4], pads[5], pads[2], pads[3], pads[0], pads[1]))
    y = F.conv3d(
        t_x,
        t_w,
        bias=t_b,
        stride=(sd, sh, sw),
        padding=0,
        dilation=(dd, dh, dw),
        groups=groups,
    )
    if fmt == "NDHWC":
        return np.transpose(y.numpy(), (0, 2, 3, 4, 1))
    return y.numpy()


def _add_bias(y, bias, fmt):
    b = _f32(bias).reshape(-1)
    if fmt == "NHWC":
        return y + b.reshape(1, 1, 1, -1)
    if fmt == "NDHWC":
        return y + b.reshape(1, 1, 1, 1, -1)
    if y.ndim == 5:
        return y + b.reshape(1, -1, 1, 1, 1)
    return y + b.reshape(1, -1, 1, 1)


def _mul_scale(y, scale, fmt):
    s = _f32(scale).reshape(-1)
    if fmt == "NHWC":
        return y * s.reshape(1, 1, 1, -1)
    if fmt == "NDHWC":
        return y * s.reshape(1, 1, 1, 1, -1)
    if y.ndim == 5:
        return y * s.reshape(1, -1, 1, 1, 1)
    return y * s.reshape(1, -1, 1, 1)


def _f32(arr):
    return np.asarray(arr, dtype=np.float32)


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


def _pad_fusion_input(x, paddings, cval, data_format):
    paddings = np.asarray(paddings).reshape(-1, 2)
    pad_spec = tuple((int(paddings[i][0]), int(paddings[i][1])) for i in range(4))
    if str(data_format).upper() == "NHWC":
        return np.pad(x, pad_spec, constant_values=cval)
    return np.pad(x, pad_spec, constant_values=cval)


def _add_fusion_bias(y, bias, data_format):
    if bias is None:
        return y
    b = np.asarray(bias).astype(y.dtype).reshape(-1)
    if b.size == 1:
        return y + b[0]
    if str(data_format).upper() == "NHWC":
        return y + b.reshape(1, 1, 1, -1)
    return y + b.reshape(1, -1, 1, 1)


class Conv2dQuantProcessPadFuseSpec:
    """ascend_quant -> pad -> conv2d -> ascend_dequant 融合链路黄金实现。"""

    def golden(*args, **kwargs):
        x = args[0]
        paddings = np.asarray(args[1]).reshape(-1, 2)
        rest = list(args[2:])
        cval = 0.0
        has_cval = False
        if rest:
            a0 = rest[0]
            if a0 is None:
                rest = rest[1:]
            else:
                arr0 = np.asarray(a0)
                if arr0.size == 1 and arr0.ndim <= 1:
                    cval = float(arr0.reshape(-1)[0])
                    has_cval = True
                    rest = rest[1:]
        deq_scale = rest[-1] if rest else None
        middle = rest[:-1]
        filt = middle[0] if middle else None
        bias = middle[1] if len(middle) > 1 else None

        attrs0 = _node_attrs(kwargs, 0)
        scale = float(attrs0.get("scale", 1.0))
        offset = float(attrs0.get("offset", 0.0))
        strides, pads, dilations, groups, data_format = _conv2d_attrs(kwargs, 2)
        filter_pos = 2 + (1 if has_cval else 0)
        filt = _to_torch_filter(np.asarray(filt), kwargs, filter_pos)
        data_format = str(data_format).upper()
        c_in = x.shape[-1] if data_format == "NHWC" else x.shape[1]
        if c_in <= 16:
            x_pad = _pad_fusion_input(
                np.asarray(x).astype(np.float32), paddings, cval, data_format
            )
            out = _torch_conv2d(
                x_pad,
                filt.astype(np.float32),
                None,
                strides,
                pads,
                dilations,
                groups,
                data_format,
            )
            out = _add_fusion_bias(out, bias, data_format)
            return [out.astype(_out_dtype(kwargs, 0))]
        xq = np.clip(
            np.round(np.asarray(x).astype(np.float32) * scale + offset), -128, 127
        ).astype(np.int8)
        xq_pad = _pad_fusion_input(xq, paddings, cval, data_format)
        conv32 = _torch_conv2d(
            xq_pad.astype(np.float64),
            filt.astype(np.float64),
            None,
            strides,
            pads,
            dilations,
            groups,
            data_format,
        )
        conv32 = _add_fusion_bias(conv32, bias, data_format).astype(np.int32)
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


class AaBiasaddConvFuseSpec:
    tolerance = {"float32": {"standard": "close"}}

    def golden(*args, **kwargs):
        conv_attrs = _node_attrs(kwargs, 0)
        fmts = kwargs.get("input_ori_formats") or ()
        filter_fmt = str(fmts[1]).upper() if len(fmts) > 1 else "NCHW"
        y = _conv2d(args[0], args[1], None, conv_attrs, filter_fmt)
        y = _add_bias(y, args[2], str(conv_attrs.get("data_format", "NCHW")).upper())
        return [y.astype(_out_dtype(kwargs))]


class AaDepthwiseAddFuseSpec:
    tolerance = {"float32": {"standard": "close"}}

    def golden(*args, **kwargs):
        conv_attrs = _node_attrs(kwargs, 0)
        fmts = kwargs.get("input_ori_formats") or ()
        filter_fmt = str(fmts[1]).upper() if len(fmts) > 1 else None
        y = _depthwise2d(args[0], args[1], None, conv_attrs, filter_fmt)
        y = _add_bias(y, args[2], str(conv_attrs.get("data_format", "NHWC")).upper())
        return [y.astype(_out_dtype(kwargs))]


class AConv2dMulFuseSpec:
    tolerance = {"float32": {"standard": "close"}}

    def golden(*args, **kwargs):
        conv_attrs = _node_attrs(kwargs, 0)
        fmts = kwargs.get("input_ori_formats") or ()
        filter_fmt = str(fmts[1]).upper() if len(fmts) > 1 else "NCHW"
        y = _conv2d(args[0], args[1], None, conv_attrs, filter_fmt)
        y = _mul_scale(y, args[2], str(conv_attrs.get("data_format", "NCHW")).upper())
        return [y.astype(_out_dtype(kwargs))]


class AConv3dMulFuseSpec:
    tolerance = {"float32": {"standard": "close"}}

    def golden(*args, **kwargs):
        conv_attrs = _node_attrs(kwargs, 0)
        fmts = kwargs.get("input_ori_formats") or ()
        filter_fmt = str(fmts[1]).upper() if len(fmts) > 1 else "NCDHW"
        y = _conv3d(args[0], args[1], None, conv_attrs, filter_fmt)
        y = _mul_scale(y, args[2], str(conv_attrs.get("data_format", "NCDHW")).upper())
        return [y.astype(_out_dtype(kwargs))]


class AaConv3dAddFuseSpec:
    tolerance = {"float32": {"standard": "close"}}

    def golden(*args, **kwargs):
        conv_attrs = _node_attrs(kwargs, 0)
        fmts = kwargs.get("input_ori_formats") or ()
        filter_fmt = str(fmts[1]).upper() if len(fmts) > 1 else "NCDHW"
        y = _conv3d(args[0], args[1], None, conv_attrs, filter_fmt)
        y = _add_bias(y, args[2], str(conv_attrs.get("data_format", "NCDHW")).upper())
        return [y.astype(_out_dtype(kwargs))]


class AaConv3dReshapeAddFuseSpec:
    tolerance = {"float32": {"standard": "close"}}

    def golden(*args, **kwargs):
        conv_attrs = _node_attrs(kwargs, 0)
        fmts = kwargs.get("input_ori_formats") or ()
        filter_fmt = str(fmts[1]).upper() if len(fmts) > 1 else "NCDHW"
        y = _conv3d(args[0], args[1], None, conv_attrs, filter_fmt)
        shape = tuple(int(v) for v in np.asarray(args[3]).reshape(-1))
        bias = _f32(args[2]).reshape(shape)
        return [(y + bias).astype(_out_dtype(kwargs))]


class PadConv2dFuseSpec:
    tolerance = {"float32": {"standard": "close"}}

    def golden(*args, **kwargs):
        x = np.asarray(args[0])
        paddings = np.asarray(args[1]).reshape(-1, 2)
        rest = list(args[2:])
        cval = 0.0
        has_cval = False
        if rest:
            a0 = rest[0]
            if a0 is None:
                rest = rest[1:]
            else:
                arr0 = np.asarray(a0)
                if arr0.size == 1 and arr0.ndim <= 1:
                    cval = float(arr0.reshape(-1)[0])
                    has_cval = True
                    rest = rest[1:]
        w = rest[0] if rest else None
        bias = rest[1] if len(rest) > 1 else None

        conv_attrs = _node_attrs(kwargs, 1)
        fmt = str(conv_attrs.get("data_format", "NCHW")).upper()
        if fmt == "NHWC":
            pt, pb = int(paddings[1][0]), int(paddings[1][1])
            pl, pr = int(paddings[2][0]), int(paddings[2][1])
        else:
            pt, pb = int(paddings[2][0]), int(paddings[2][1])
            pl, pr = int(paddings[3][0]), int(paddings[3][1])

        x = _prep(x)
        if fmt == "NHWC":
            x = np.pad(x, ((0, 0), (pt, pb), (pl, pr), (0, 0)), constant_values=cval)
        else:
            x = np.pad(x, ((0, 0), (0, 0), (pt, pb), (pl, pr)), constant_values=cval)
        fmts = kwargs.get("input_ori_formats") or ()
        filter_pos = 2 + (1 if has_cval else 0)
        filter_fmt = str(fmts[filter_pos]).upper() if len(fmts) > filter_pos else "NCHW"
        y = _conv2d(x, w, bias, conv_attrs, filter_fmt)
        return [y.astype(_out_dtype(kwargs))]
