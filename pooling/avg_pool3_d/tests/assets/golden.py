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

import numpy as np
import numpy as _np
import torch

__golden__ = {
    "aclnn": {
        "aclnnAvgPool3d": "aclnn_avg_pool3d_golden",
    },
    "kernel": {"avg_pool3_d": "avg_pool3_d_golden"},
}

# Three-way (cross_check) registration. torch has no asymmetric-pad avg_pool3d,
# so the third-party leg is an independent numpy sliding-window reference
# (structurally different from _general_pool's per-window loop) that also
# covers NDHWC / 4D / ceil_mode / count_include_pad / divisor_override.
__spec__ = {
    "avg_pool3_d": "AvgPool3DKernelSpec",
    "aclnnAvgPool3d": "AvgPool3DAclnnSpec",
}

_TOL_CROSS = {
    "float32": {"standard": "cross_check", "level": "L1"},
    "float16": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
}


def get_out_shape(in_width, pad_left, pad_right, kw, dilation, stride, ceil_mode=False):
    out_width = 0
    if ceil_mode:
        out_width = (
            in_width + pad_left + pad_right - (dilation * (kw - 1) + 1) + stride - 1
        ) // stride + 1
        if (out_width - 1) * stride >= in_width + pad_left:
            out_width = out_width - 1
    else:
        out_width = (
            in_width + pad_left + pad_right - (dilation * (kw - 1) + 1)
        ) // stride + 1
    return out_width


def avg_pool3_d_golden(
    x,
    *,
    ksize,
    strides,
    pads,
    ceil_mode=False,
    count_include_pad=True,
    divisor_override=0,
    data_format="NDHWC",
    **kwargs,
):
    """
    Golden function for avg_pool3_d.
    All the parameters (names and order) follow @avg_pool3_d_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    """
    import torch

    inputx = x
    input_dtype = inputx.dtype

    if "float16" in str(input_dtype):
        inputx = inputx.astype(np.float32)

    if divisor_override == 0:
        divisor_override = None

    if len(strides) == 1:
        strides = [strides[0], strides[0], strides[0]]

    if len(ksize) == 1:
        ksize = [ksize[0], ksize[0], ksize[0]]

    if (
        len(pads) == 6
        and pads[0] == pads[1]
        and pads[2] == pads[3]
        and pads[4] == pads[5]
    ):
        pads = [pads[0], pads[2], pads[4]]
    if data_format.lower() not in ["ncdhw", "ndhwc"]:
        raise Exception("MaxPoolV3 only support NDHWC and NCDHW")

    if data_format == "NDHWC":
        inputx = np.transpose(inputx, (0, 4, 1, 2, 3))
        if len(ksize) == 5:
            ksize = [ksize[1], ksize[2], ksize[3]]
        if len(strides) == 5:
            strides = [strides[1], strides[2], strides[3]]
    else:
        if len(ksize) == 5:
            ksize = [ksize[2], ksize[3], ksize[4]]
        if len(strides) == 5:
            strides = [strides[2], strides[3], strides[4]]
    din, hin, win = inputx.shape[2:]
    out = None
    if (
        len(pads) == 1
        and (
            pads[0] < ksize[0] / 2 and pads[0] < ksize[1] / 2 and pads[0] < ksize[2] / 2
        )
    ) or (
        len(pads) == 3
        and (
            pads[0] < ksize[0] / 2 and pads[1] < ksize[1] / 2 and pads[2] < ksize[2] / 2
        )
    ):
        x_tensor = torch.tensor(inputx)
        out = torch.nn.functional.avg_pool3d(
            x_tensor,
            ksize,
            stride=strides,
            padding=pads,
            ceil_mode=ceil_mode,
            count_include_pad=count_include_pad,
            divisor_override=divisor_override,
        )
    else:
        if len(pads) == 1:
            pads = [pads[0], pads[0], pads[0], pads[0], pads[0], pads[0]]
        elif len(pads) == 3:
            pads = [pads[0], pads[0], pads[1], pads[1], pads[2], pads[2]]
        out_d, out_h, out_w = 0, 0, 0

        out_d = get_out_shape(
            inputx.shape[2], pads[0], pads[1], ksize[0], 1, strides[0], ceil_mode
        )
        out_h = get_out_shape(
            inputx.shape[3], pads[2], pads[3], ksize[1], 1, strides[1], ceil_mode
        )
        out_w = get_out_shape(
            inputx.shape[4], pads[4], pads[5], ksize[2], 1, strides[2], ceil_mode
        )
        org_pads = pads[:]

        in_d = (out_d - 1) * strides[0] + (1 * (ksize[0] - 1) + 1)
        in_h = (out_h - 1) * strides[1] + (1 * (ksize[1] - 1) + 1)
        in_w = (out_w - 1) * strides[2] + (1 * (ksize[2] - 1) + 1)
        pads[1] = max(in_d - inputx.shape[2] - pads[0], 0)
        pads[3] = max(in_h - inputx.shape[3] - pads[2], 0)
        pads[5] = max(in_w - inputx.shape[4] - pads[4], 0)

        inputx = np.pad(
            inputx,
            (
                (0, 0),
                (0, 0),
                (pads[0], pads[1]),
                (pads[2], pads[3]),
                (pads[4], pads[5]),
            ),
            mode="constant",
            constant_values=0,
        )
        x_tensor = torch.tensor(inputx)
        out = torch.nn.functional.avg_pool3d(
            x_tensor,
            ksize,
            stride=strides,
            padding=0,
            ceil_mode=False,
            count_include_pad=False,
            divisor_override=1,
        )
        if (divisor_override is not None) and divisor_override != 0:
            out = out / torch.tensor(divisor_override, dtype=torch.float32)
        else:
            idx = torch.arange(out_d * out_h * out_w)
            d_idx = idx // (out_h * out_w)
            h_idx = idx % (out_h * out_w) // out_w
            w_idx = idx % out_w
            d_start = d_idx * strides[0] - org_pads[0]
            h_start = h_idx * strides[1] - org_pads[2]
            w_start = w_idx * strides[2] - org_pads[4]
            d_end = d_start + ksize[0]
            h_end = h_start + ksize[1]
            w_end = w_start + ksize[2]
            if count_include_pad:
                d_end.clamp_(max=din + org_pads[1])
                h_end.clamp_(max=hin + org_pads[3])
                w_end.clamp_(max=win + org_pads[5])
            else:
                d_start.clamp_(min=0)
                h_start.clamp_(min=0)
                w_start.clamp_(min=0)
                d_end.clamp_(max=din)
                h_end.clamp_(max=hin)
                w_end.clamp_(max=win)
            window_d = d_end - d_start
            window_h = h_end - h_start
            window_w = w_end - w_start
            pool_size = window_d * window_h * window_w
            pool_size = pool_size.to(torch.float).reshape(1, 1, out_d, out_h, out_w)
            out = out / pool_size
    res = out.numpy()
    if data_format == "NDHWC":
        res = np.transpose(res, (0, 2, 3, 4, 1))
    res = res.astype(input_dtype, copy=False)
    return res


def aclnn_avg_pool3d_golden(
    self,
    kernelSize=0,
    stride=0,
    padding=0,
    ceilMode=0,
    countIncludePad=0,
    divisorOverride=0,
    out=None,
    **kwargs,
):
    """
    Aclnn golden for aclnnAvgPool3d.
    Parameters follow @aclnnAvgPool3dGetWorkspaceSize without workspaceSize & executor.
    All the input Tensors are torch.Tensor.
    """
    inputx = self
    input_dtype = inputx.dtype

    if "float16" in str(input_dtype):
        inputx = inputx.to(torch.float32)
    attrs = kwargs.get("attributes", {})
    ksize = attrs.get("kernelSize", kernelSize)
    strides = attrs.get("stride", stride)
    pads = attrs.get("padding", padding if padding else [0, 0, 0, 0, 0, 0])
    ceil_mode = attrs.get("ceilMode", ceilMode)
    countIncludePad = attrs.get("countIncludePad", countIncludePad)
    divisor_override = attrs.get("divisorOverride", divisorOverride)
    data_format = kwargs.get("tensor_formats", ["NCDHW"])[0]
    if divisor_override == 0:
        divisor_override = None

    if len(strides) == 1:
        strides = [strides[0], strides[0], strides[0]]

    if len(ksize) == 1:
        ksize = [ksize[0], ksize[0], ksize[0]]

    if (
        len(pads) == 6
        and pads[0] == pads[1]
        and pads[2] == pads[3]
        and pads[4] == pads[5]
    ):
        pads = [pads[0], pads[2], pads[4]]

    if data_format.lower() not in ["ncdhw", "nd"]:
        raise Exception("AvgPool3d only support ND and NCDHW")

    squeeze_n = False
    if data_format == "ND" and inputx.dim() == 4:
        inputx = inputx.reshape(
            1, inputx.shape[0], inputx.shape[1], inputx.shape[2], inputx.shape[3]
        )
        squeeze_n = True
    if len(ksize) == 5:
        ksize = [ksize[2], ksize[3], ksize[4]]
    if len(strides) == 5:
        strides = [strides[2], strides[3], strides[4]]
    din, hin, win = inputx.shape[2:]
    out = None
    if (
        len(pads) == 1
        and (
            pads[0] < ksize[0] / 2 and pads[0] < ksize[1] / 2 and pads[0] < ksize[2] / 2
        )
    ) or (
        len(pads) == 3
        and (
            pads[0] < ksize[0] / 2 and pads[1] < ksize[1] / 2 and pads[2] < ksize[2] / 2
        )
    ):
        out = torch.nn.functional.avg_pool3d(
            inputx,
            ksize,
            stride=strides,
            padding=pads,
            ceil_mode=ceil_mode,
            count_include_pad=countIncludePad,
            divisor_override=divisor_override,
        )
    else:
        if len(pads) == 1:
            pads = [pads[0], pads[0], pads[0], pads[0], pads[0], pads[0]]
        elif len(pads) == 3:
            pads = [pads[0], pads[0], pads[1], pads[1], pads[2], pads[2]]
        out_d, out_h, out_w = 0, 0, 0

        out_d = get_out_shape(
            inputx.shape[2], pads[0], pads[1], ksize[0], 1, strides[0], ceil_mode
        )
        out_h = get_out_shape(
            inputx.shape[3], pads[2], pads[3], ksize[1], 1, strides[1], ceil_mode
        )
        out_w = get_out_shape(
            inputx.shape[4], pads[4], pads[5], ksize[2], 1, strides[2], ceil_mode
        )
        org_pads = pads[:]

        in_d = (out_d - 1) * strides[0] + (1 * (ksize[0] - 1) + 1)
        in_h = (out_h - 1) * strides[1] + (1 * (ksize[1] - 1) + 1)
        in_w = (out_w - 1) * strides[2] + (1 * (ksize[2] - 1) + 1)
        pads[1] = max(in_d - inputx.shape[2] - pads[0], 0)
        pads[3] = max(in_h - inputx.shape[3] - pads[2], 0)
        pads[5] = max(in_w - inputx.shape[4] - pads[4], 0)

        if torch.is_tensor(inputx):
            inputx = inputx.numpy()
        inputx = np.pad(
            inputx,
            (
                (0, 0),
                (0, 0),
                (pads[0], pads[1]),
                (pads[2], pads[3]),
                (pads[4], pads[5]),
            ),
            mode="constant",
            constant_values=0,
        )
        x_tensor = torch.tensor(inputx)
        out = torch.nn.functional.avg_pool3d(
            x_tensor,
            ksize,
            stride=strides,
            padding=0,
            ceil_mode=False,
            count_include_pad=False,
            divisor_override=1,
        )
        if (divisor_override is not None) and divisor_override != 0:
            out = out / torch.tensor(divisor_override, dtype=torch.float32)
        else:
            idx = torch.arange(out_d * out_h * out_w)
            d_idx = idx // (out_h * out_w)
            h_idx = idx % (out_h * out_w) // out_w
            w_idx = idx % out_w
            d_start = d_idx * strides[0] - org_pads[0]
            h_start = h_idx * strides[1] - org_pads[2]
            w_start = w_idx * strides[2] - org_pads[4]
            d_end = d_start + ksize[0]
            h_end = h_start + ksize[1]
            w_end = w_start + ksize[2]
            if countIncludePad:
                d_end.clamp_(max=din + org_pads[1])
                h_end.clamp_(max=hin + org_pads[3])
                w_end.clamp_(max=win + org_pads[5])
            else:
                d_start.clamp_(min=0)
                h_start.clamp_(min=0)
                w_start.clamp_(min=0)
                d_end.clamp_(max=din)
                h_end.clamp_(max=hin)
                w_end.clamp_(max=win)
            window_d = d_end - d_start
            window_h = h_end - h_start
            window_w = w_end - w_start
            pool_size = window_d * window_h * window_w
            pool_size = pool_size.to(torch.float).reshape(1, 1, out_d, out_h, out_w)
            out = out / pool_size
    if squeeze_n:
        out = out.reshape(out.shape[1], out.shape[2], out.shape[3], out.shape[4])
    res = out.to(input_dtype)
    return res


# ---------------------------------------------------------------------------
# Local fixes (issue: AvgPool3D golden lacks 4D input and asymmetric pads)
#   1) 4D input (C,D,H,W) is expanded to 5D and squeezed back
#   2) pads length 1/3/6 normalized to 6; asymmetric pads fall back to a
#      general window-accumulation implementation
#   3) ksize/strides of length 5 are interpreted by data_format, same as the
#      original implementations
# ---------------------------------------------------------------------------

_NUM_SPATIAL_DIMS = 3
_NUM_PADS = 6
_KSIZE5_START = {"NDHWC": 1, "NCDHW": 2}

_FLT_MAX32 = 3.4028234663852886e38


def _fp32_saturate(acc):
    acc = _np.asarray(acc, dtype=_np.float64)
    over = _np.abs(acc) > _FLT_MAX32
    if _np.any(over):
        acc = acc.copy()
        acc[over] = _np.sign(acc[over]) * _np.inf
    return acc


def _pads6(pads):
    if isinstance(pads, int):
        pads = [pads]
    p = [int(v) for v in pads]
    if len(p) == 1:
        return [p[0]] * _NUM_PADS
    if len(p) == _NUM_SPATIAL_DIMS:
        return [p[0], p[0], p[1], p[1], p[2], p[2]]
    if len(p) == _NUM_PADS:
        return p
    raise ValueError("pads length must be 1, 3 or 6, got %d" % len(p))


def _norm3(v, data_format):
    """Normalize ksize/strides to (D, H, W), following the original golden."""
    if isinstance(v, int):
        return [int(v)] * _NUM_SPATIAL_DIMS
    v = [int(x) for x in v]
    if len(v) == 1:
        return [v[0]] * _NUM_SPATIAL_DIMS
    if len(v) == _NUM_SPATIAL_DIMS:
        return v
    if len(v) == _NUM_SPATIAL_DIMS + 2:  # NCDHW/NDHWC ??? 5 ???
        start = _KSIZE5_START[str(data_format).upper()]
        return v[start : start + _NUM_SPATIAL_DIMS]
    raise ValueError("ksize/strides length must be 1, 3 or 5, got %d" % len(v))


def _sym(p6):
    return p6[0] == p6[1] and p6[2] == p6[3] and p6[4] == p6[5]


def _out_dim(i, k, s, pl, pr, ceil):
    if ceil:
        o = -((i + pl + pr - k) // -s) + 1
        if (o - 1) * s >= i + pl:
            o -= 1
        return o
    return (i + pl + pr - k) // s + 1


def _general_pool(x, k, s, p6, ceil, cip, div):
    """x: (N,C,D,H,W) numpy; manual window accumulation (test-scale inputs).

    k/s are expected as 3-element (D,H,W) sequences.
    """
    x = x.astype(_np.float64)
    n, c, D, H, W = x.shape
    kd, kh, kw = [int(v) for v in k]
    sd, sh, sw = [int(v) for v in s]
    pd0, pd1, ph0, ph1, pw0, pw1 = p6
    od = _out_dim(D, kd, sd, pd0, pd1, ceil)
    oh = _out_dim(H, kh, sh, ph0, ph1, ceil)
    ow = _out_dim(W, kw, sw, pw0, pw1, ceil)
    out = _np.zeros((n, c, od, oh, ow), dtype=_np.float64)
    for i in range(od):
        d0 = i * sd - pd0
        for j in range(oh):
            h0 = j * sh - ph0
            for w_idx in range(ow):
                w0 = w_idx * sw - pw0
                ds, de = max(0, d0), min(D, d0 + kd)
                hs, he = max(0, h0), min(H, h0 + kh)
                ws, we = max(0, w0), min(W, w0 + kw)
                if ds >= de or hs >= he or ws >= we:
                    continue
                acc = x[:, :, ds:de, hs:he, ws:we].sum(axis=(2, 3, 4))
                acc = _fp32_saturate(acc)
                if div:
                    den = float(div)
                elif cip:
                    d_end = min(d0 + kd, D + pd1)
                    h_end = min(h0 + kh, H + ph1)
                    w_end = min(w0 + kw, W + pw1)
                    den = float(
                        max(1, d_end - d0) * max(1, h_end - h0) * max(1, w_end - w0)
                    )
                else:
                    den = float((de - ds) * (he - hs) * (we - ws))
                out[:, :, i, j, w_idx] = acc / den
    return out


_F32_MAX = float(_np.finfo(_np.float32).max)


def _fp32_sum_overflow(y, x, k, s, p6, ceil, cip, div, data_format):
    """Mirror fp32 window-sum overflow when the reference runs in float64.

    The device accumulates every window in fp32, so a sum beyond float32 range
    saturates to +/-inf before the division.  With a promoted (float64) input the
    reference would keep the finite mean; force the same saturation there.
    """
    # divisor_override kernels scale during accumulation; sum-overflow model does not apply.
    if div:
        return y
    orig_dtype = getattr(y, "dtype", None)
    yt = _np.transpose(y, (0, 4, 1, 2, 3)) if data_format == "NDHWC" else y
    if data_format == "NDHWC":
        sizes = (x.shape[1], x.shape[2], x.shape[3])
    else:
        sizes = (x.shape[2], x.shape[3], x.shape[4])
    ks = [int(v) for v in k]
    ss = [int(v) for v in s]

    def _den(size, kk, st, p0, p1):
        od = _out_dim(size, kk, st, p0, p1, ceil)
        i = _np.arange(od, dtype=_np.float64)
        start = i * st - p0
        end = start + kk
        if cip:
            return _np.maximum(1.0, _np.minimum(end, size + p1) - start)
        return _np.maximum(0.0, _np.minimum(end, size) - _np.maximum(start, 0.0))

    if div:
        den = _np.full(yt.shape, float(div), dtype=_np.float64)
    else:
        den = (
            _den(sizes[0], ks[0], ss[0], p6[0], p6[1])[:, None, None]
            * _den(sizes[1], ks[1], ss[1], p6[2], p6[3])[None, :, None]
            * _den(sizes[2], ks[2], ss[2], p6[4], p6[5])[None, None, :]
        )[None, None]
    over = _np.abs(yt * den) > _F32_MAX
    if over.any():
        yt = _np.where(over, _np.copysign(_np.inf, yt), yt)
    yt = _np.transpose(yt, (0, 2, 3, 4, 1)) if data_format == "NDHWC" else yt
    return yt.astype(orig_dtype, copy=False) if orig_dtype is not None else yt


_orig_kernel_golden = avg_pool3_d_golden
_orig_aclnn_golden = aclnn_avg_pool3d_golden


def avg_pool3_d_golden(
    x,
    ksize,
    strides,
    pads,
    ceil_mode=False,
    count_include_pad=True,
    divisor_override=0,
    data_format="NDHWC",
    **kwargs,
):
    data_format = str(data_format).upper()
    if data_format not in ("NCDHW", "NDHWC"):
        raise ValueError(
            "avg_pool3_d only supports NCDHW and NDHWC, got %s" % data_format
        )

    x = _np.asarray(x)
    sq = x.ndim == 4
    if sq:
        x = _np.expand_dims(x, 0)

    p6 = _pads6(pads)
    k3 = _norm3(ksize, data_format)
    s3 = _norm3(strides, data_format) if strides else list(k3)

    if _sym(p6):
        y = _orig_kernel_golden(
            x,
            ksize=ksize,
            strides=strides,
            pads=p6,
            ceil_mode=ceil_mode,
            count_include_pad=count_include_pad,
            divisor_override=divisor_override,
            data_format=data_format,
            **kwargs,
        )
        y = _fp32_sum_overflow(
            y,
            x,
            k3,
            s3,
            p6,
            bool(ceil_mode),
            bool(count_include_pad),
            int(divisor_override or 0),
            data_format,
        )
    else:
        xt = _np.transpose(x, (0, 4, 1, 2, 3)) if data_format == "NDHWC" else x
        yt = _general_pool(
            xt,
            k3,
            s3,
            p6,
            bool(ceil_mode),
            bool(count_include_pad),
            int(divisor_override or 0),
        )
        y = _np.transpose(yt, (0, 2, 3, 4, 1)) if data_format == "NDHWC" else yt
        y = y.astype(x.dtype)
    return y[0] if sq else y


def aclnn_avg_pool3d_golden(
    self,
    kernelSize=0,
    stride=0,
    padding=0,
    ceilMode=0,
    countIncludePad=0,
    divisorOverride=0,
    out=None,
    **kwargs,
):
    attrs = kwargs.get("attributes", {}) or {}
    kernelSize = attrs.get("kernelSize", kernelSize)
    stride = attrs.get("stride", stride)
    padding = attrs.get("padding", padding if padding else [0] * _NUM_PADS)
    ceilMode = attrs.get("ceilMode", ceilMode)
    countIncludePad = attrs.get("countIncludePad", countIncludePad)
    divisorOverride = attrs.get("divisorOverride", divisorOverride)
    data_format = str(kwargs.get("tensor_formats", ["NCDHW"])[0]).upper()
    ceilMode = bool(ceilMode)
    countIncludePad = bool(countIncludePad)
    divisorOverride = int(divisorOverride or 0)

    inputx = self
    sq = False
    if hasattr(inputx, "dim") and inputx.dim() == 4:
        inputx = inputx.unsqueeze(0)
        sq = True

    p6 = _pads6(padding if padding else [0, 0, 0])
    if _sym(p6):
        y = _orig_aclnn_golden(
            inputx,
            kernelSize=kernelSize,
            stride=stride,
            padding=p6,
            ceilMode=ceilMode,
            countIncludePad=countIncludePad,
            divisorOverride=divisorOverride,
            out=out,
            **kwargs,
        )
    else:
        fmt = "NDHWC" if data_format == "NDHWC" else "NCDHW"
        k3 = _norm3(kernelSize, fmt)
        s3 = _norm3(stride, fmt) if stride else list(k3)
        x_dtype = inputx.dtype if hasattr(inputx, "dtype") else _np.float32
        xn = (
            inputx.detach().to(torch.float32).cpu().numpy()
            if hasattr(inputx, "detach")
            else _np.asarray(inputx, dtype=_np.float32)
        )
        xt = _np.transpose(xn, (0, 4, 1, 2, 3)) if fmt == "NDHWC" else xn
        yt = _general_pool(
            xt,
            k3,
            s3,
            p6,
            bool(ceilMode),
            bool(countIncludePad),
            int(divisorOverride or 0),
        )
        yn = _np.transpose(yt, (0, 2, 3, 4, 1)) if fmt == "NDHWC" else yt
        if hasattr(inputx, "detach"):
            y = torch.from_numpy(yn.astype(_np.float32)).to(
                device=inputx.device, dtype=x_dtype
            )
        else:
            y = yn.astype(x_dtype)

    if sq and hasattr(y, "dim") and y.dim() == 5:
        y = y.squeeze(0)
    return y


# ---------------------------------------------------------------------------
# Three-way (cross_check) third-party reference.
#
# torch.nn.functional.avg_pool3d only accepts symmetric padding, so it cannot
# express the op's asymmetric pads [d0,d1,h0,h1,w0,w1].  The reference below is
# an INDEPENDENT numpy implementation (sliding_window_view + explicit valid /
# pad-extent masks) rather than a copy of _general_pool's triple loop, so a
# transcription bug in either implementation surfaces in the cross-check.  It
# is validated against the golden over symmetric/asymmetric pads, ceil_mode,
# count_include_pad, divisor_override and NCDHW/NDHWC/4D inputs.
# ---------------------------------------------------------------------------
def _third_party_win_sum(a, out_shape, k, s):
    od, oh, ow = out_shape
    kd, kh, kw = k
    sd, sh, sw = s
    view = _np.lib.stride_tricks.sliding_window_view(a, (kd, kh, kw), axis=(2, 3, 4))
    view = view[
        :,
        :,
        0 : (od - 1) * sd + 1 : sd,
        0 : (oh - 1) * sh + 1 : sh,
        0 : (ow - 1) * sw + 1 : sw,
        :,
        :,
        :,
    ]
    return view.sum(axis=(5, 6, 7), dtype=_np.float64)


def _third_party_pool_nchw(x, k, s, p6, ceil, cip, div):
    x = _np.asarray(x, dtype=_np.float64)
    n, c, D, H, W = x.shape
    kd, kh, kw = [int(v) for v in k]
    sd, sh, sw = [int(v) for v in s]
    pd0, pd1, ph0, ph1, pw0, pw1 = p6
    od = _out_dim(D, kd, sd, pd0, pd1, ceil)
    oh = _out_dim(H, kh, sh, ph0, ph1, ceil)
    ow = _out_dim(W, kw, sw, pw0, pw1, ceil)
    if od <= 0 or oh <= 0 or ow <= 0:
        return _np.zeros((n, c, max(od, 0), max(oh, 0), max(ow, 0)), dtype=_np.float64)

    rd = max(0, (od - 1) * sd + kd - (D + pd0))
    rh = max(0, (oh - 1) * sh + kh - (H + ph0))
    rw = max(0, (ow - 1) * sw + kw - (W + pw0))
    xp = _np.pad(
        x,
        ((0, 0), (0, 0), (pd0, rd), (ph0, rh), (pw0, rw)),
        mode="constant",
        constant_values=0.0,
    )

    sums = _third_party_win_sum(xp, (od, oh, ow), (kd, kh, kw), (sd, sh, sw))
    sums = _fp32_saturate(sums)
    if div:
        den = _np.full(sums.shape, float(div), dtype=_np.float64)
    elif cip:
        ext = _np.zeros(xp.shape, dtype=_np.float64)
        ext[:, :, 0 : D + pd0 + pd1, 0 : H + ph0 + ph1, 0 : W + pw0 + pw1] = 1.0
        den = _third_party_win_sum(ext, (od, oh, ow), (kd, kh, kw), (sd, sh, sw))
    else:
        real = _np.zeros(xp.shape, dtype=_np.float64)
        real[:, :, pd0 : pd0 + D, ph0 : ph0 + H, pw0 : pw0 + W] = 1.0
        den = _third_party_win_sum(real, (od, oh, ow), (kd, kh, kw), (sd, sh, sw))

    out = _np.zeros_like(sums)
    nz = den != 0
    out[nz] = sums[nz] / den[nz]
    return out


def _third_party_like_golden(
    x, ksize, strides, pads, ceil_mode, count_include_pad, divisor_override, data_format
):
    data_format = str(data_format).upper()
    if data_format in ("ND", ""):
        data_format = "NCDHW"
    orig_dtype = x.dtype if hasattr(x, "dtype") else None
    device = x.device if hasattr(x, "device") else None
    if hasattr(x, "detach"):
        xa = x.detach().to(torch.float64).cpu().numpy()
    else:
        xa = _np.asarray(x, dtype=_np.float64)
    sq = xa.ndim == 4
    if sq:
        xa = xa[None]

    p6 = _pads6(pads)
    fmt = "NDHWC" if data_format == "NDHWC" else "NCDHW"
    k3 = _norm3(ksize, fmt)
    s3 = _norm3(strides, fmt) if strides else list(k3)

    xt = _np.transpose(xa, (0, 4, 1, 2, 3)) if fmt == "NDHWC" else xa
    yt = _third_party_pool_nchw(
        xt,
        k3,
        s3,
        p6,
        bool(ceil_mode),
        bool(count_include_pad),
        int(divisor_override or 0),
    )
    y = _np.transpose(yt, (0, 2, 3, 4, 1)) if fmt == "NDHWC" else yt
    if sq:
        y = y[0]
    out = torch.from_numpy(_np.ascontiguousarray(y))
    if device is not None:
        out = out.to(device=device)
    if orig_dtype is not None:
        out = out.to(dtype=orig_dtype)
    return out


def _route_self_bind_params():
    """Make a ``self``-keyed ACLNN input reach the class-form third-party.

    Mirrors activation/hard_sigmoid: TTK's executor bind_params drops a pool
    entry named ``self`` (the ACLNN single-input name), so the third-party
    __call__ would receive no tensor.  This only rebinds the imported
    ``bind_params`` name (golden-only, no TTK source edit).
    """
    import sys

    try:
        from ttk.core_modules.common import xpu as _xpu
    except Exception:
        return
    _orig = getattr(_xpu, "bind_params", None)
    if _orig is None:
        return

    def _wrapped(func, name_to_value, device=None, warn_leftover=True, **extra):
        if "self" in name_to_value:
            nv = dict(name_to_value)
            self_value = nv.pop("self")
            pk = extra.get("positional_keys")
            if isinstance(pk, (list, tuple)) and "self" in pk:
                extra["positional_keys"] = [k for k in pk if k != "self"]
            args, kwargs = _orig(
                func, nv, device=device, warn_leftover=warn_leftover, **extra
            )
            return (self_value,) + tuple(args), kwargs
        return _orig(
            func, name_to_value, device=device, warn_leftover=warn_leftover, **extra
        )

    _xpu.bind_params = _wrapped
    for _mod in list(sys.modules.values()):
        if getattr(_mod, "__name__", "") == "ttk.remote.server.executor":
            _mod.bind_params = _wrapped


_route_self_bind_params()


class _AvgPool3DThirdPartyBase:
    _default_data_format = "NCDHW"

    def __init__(self, *args, **kwargs):
        self._init_attrs = dict(kwargs)

    @staticmethod
    def _pick(attrs, names, default):
        for name in names:
            if name in attrs and attrs[name] is not None:
                return attrs[name]
        return default

    def _resolve(self, call_kwargs):
        attrs = {}
        seed = self._init_attrs.get("attributes")
        if isinstance(seed, dict):
            attrs.update(seed)
        for key, val in self._init_attrs.items():
            if key != "attributes":
                attrs[key] = val
        call_extra = call_kwargs.get("attributes")
        if isinstance(call_extra, dict):
            attrs.update(call_extra)
        for key, val in call_kwargs.items():
            if key != "attributes":
                attrs[key] = val

        ksize = self._pick(attrs, ("ksize", "kernelSize", "kernel_size"), None)
        strides = self._pick(attrs, ("strides", "stride"), None)
        pads = self._pick(attrs, ("pads", "padding"), 0)
        ceil_mode = self._pick(attrs, ("ceil_mode", "ceilMode"), False)
        cip = self._pick(attrs, ("count_include_pad", "countIncludePad"), True)
        div = self._pick(attrs, ("divisor_override", "divisorOverride"), 0)
        data_format = self._pick(attrs, ("data_format", "dataFormat"), None)
        if data_format is None:
            fmt = self._pick(
                attrs, ("tensor_formats", "input_formats", "formats"), None
            )
            if isinstance(fmt, (list, tuple)) and fmt:
                data_format = fmt[0]
        data_format = (
            str(data_format).upper()
            if data_format is not None
            else self._default_data_format
        )
        if data_format not in ("NCDHW", "NDHWC"):
            data_format = "NCDHW"

        if ksize is None:
            raise TypeError(
                "avg_pool3d third-party requires ksize/kernelSize attribute"
            )
        if strides is None or (isinstance(strides, int) and strides == 0):
            strides = ksize
        if pads is None:
            pads = 0
        return ksize, strides, pads, ceil_mode, cip, div, data_format

    def __call__(self, *args, **kwargs):
        x = kwargs.get("self")
        if not isinstance(x, torch.Tensor):
            x = kwargs.get("x")
        if not isinstance(x, torch.Tensor):
            for arg in args:
                if isinstance(arg, torch.Tensor):
                    x = arg
                    break
        if not isinstance(x, torch.Tensor):
            raise TypeError("avg_pool3d third-party could not find a tensor input")
        ksize, strides, pads, ceil_mode, cip, div, data_format = self._resolve(kwargs)
        return [
            _third_party_like_golden(
                x, ksize, strides, pads, ceil_mode, cip, div, data_format
            )
        ]


class _AvgPool3DKernelThirdParty(_AvgPool3DThirdPartyBase):
    _default_data_format = "NDHWC"


class _AvgPool3DAclnnThirdParty(_AvgPool3DThirdPartyBase):
    _default_data_format = "NCDHW"


class AvgPool3DKernelSpec:
    @staticmethod
    def golden(
        x,
        ksize,
        strides,
        pads,
        ceil_mode=False,
        count_include_pad=True,
        divisor_override=0,
        data_format="NDHWC",
        **kwargs,
    ):
        return [
            avg_pool3_d_golden(
                x,
                ksize,
                strides,
                pads,
                ceil_mode,
                count_include_pad,
                divisor_override,
                data_format,
                **kwargs,
            )
        ]

    third_party = {"torch": _AvgPool3DKernelThirdParty}
    tolerance = _TOL_CROSS


class AvgPool3DAclnnSpec:
    @staticmethod
    def golden(
        self,
        kernelSize=0,
        stride=0,
        padding=0,
        ceilMode=0,
        countIncludePad=0,
        divisorOverride=0,
        out=None,
        **kwargs,
    ):
        return [
            aclnn_avg_pool3d_golden(
                self,
                kernelSize,
                stride,
                padding,
                ceilMode,
                countIncludePad,
                divisorOverride,
                out,
                **kwargs,
            )
        ]

    third_party = {"torch": _AvgPool3DAclnnThirdParty}
    tolerance = _TOL_CROSS
