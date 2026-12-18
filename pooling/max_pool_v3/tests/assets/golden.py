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

__golden__ = {
    "aclnn": {
        "aclnnMaxPool": "aclnn_max_pool_golden",
    },
    "kernel": {"max_pool_v3": "max_pool_v3_golden"},
}


__input__ = {"kernel": {"max_pool_v3": "max_pool_v3_input"}}


def max_pool_v3_input(x, *, testcase_name="", **kwargs):
    if testcase_name == "MaxPoolV3_int8_tall_strided_copy":
        # Only the last row contains the maximum. The skipped column is larger.
        x[..., -1, 0] = -1
        x[..., 1] = 1
    return (x,)


def _pool_axis(size, kernel, stride, before, after, padding_mode, ceil_mode):
    if kernel <= 0 or stride <= 0:
        raise ValueError("kernel size and stride must be positive")
    if padding_mode == "SAME":
        count = (size + stride - 1) // stride
        total = max((count - 1) * stride + kernel - size, 0)
        return count, total // 2
    if padding_mode == "VALID":
        # Match SameUpdateDim in max_pool_v3_infershape.cpp. C++ integer
        # division truncates toward zero even for a negative numerator.
        numerator = size - kernel + stride
        count = numerator // stride if numerator >= 0 else -((-numerator) // stride)
        if count < 0:
            raise ValueError("MaxPoolV3 output size must be nonnegative")
        return count, 0
    if padding_mode != "CALCULATED":
        raise ValueError(f"unsupported MaxPoolV3 padding mode: {padding_mode}")
    if before < 0 or after < 0:
        raise ValueError("padding must be nonnegative")

    count = (
        size + before + after - kernel + (stride - 1 if ceil_mode else 0)
    ) // stride + 1
    if ceil_mode and (count - 1) * stride >= size + before:
        count -= 1
    if count < 0:
        raise ValueError("MaxPoolV3 output size must be nonnegative")
    return count, before


def _prefix_maxima(x, lengths):
    # Reduce disjoint intervals, then combine them into the requested prefixes.
    ends, indices = np.unique(lengths, return_inverse=True)
    starts = np.concatenate(([0], ends[:-1]))
    values = np.maximum.reduceat(x[..., : ends[-1]], starts, axis=-1)
    np.maximum.accumulate(values, axis=-1, out=values)
    return np.take(values, indices, axis=-1)


def _full_windows(x, start, kernel, stride, out):
    count = out.shape[-1]
    if kernel <= 64 * stride or count <= 64:
        windows = np.lib.stride_tricks.sliding_window_view(x, kernel, axis=-1)
        windows[..., start : start + count * stride : stride, :].max(axis=-1, out=out)
        return

    # Each window in a block is a suffix of its first window plus a prefix
    # of the following elements. Scan both once instead of rereading overlaps.
    block = (kernel + stride - 1) // stride
    for i in range(0, count, block):
        n = min(block, count - i)
        left = start + i * stride
        right = left + kernel
        target = out[..., i : i + n]
        suffix = np.maximum.accumulate(x[..., left:right][..., ::-1], axis=-1)
        target[...] = suffix[..., ::-stride][..., :n]
        del suffix
        if n > 1:
            prefix = np.maximum.accumulate(
                x[..., right : right + (n - 1) * stride], axis=-1
            )
            np.maximum(
                target[..., 1:], prefix[..., stride - 1 :: stride], out=target[..., 1:]
            )
            del prefix


def _pool_spatial_axis(x, axis, kernel, stride, pad_before, count, minimum):
    x = np.moveaxis(x, axis, -1)
    size = x.shape[-1]
    if size == 0:
        result = np.full(x.shape[:-1] + (count,), minimum, dtype=x.dtype)
        return np.moveaxis(result, -1, axis)

    first_full = min(count, (pad_before + stride - 1) // stride)
    end_full = max(first_full, min(count, (size + pad_before - kernel) // stride + 1))
    if first_full == 0 and end_full == count and kernel == 1:
        return np.moveaxis(x[..., : count * stride : stride], -1, axis)

    result = np.empty(x.shape[:-1] + (count,), dtype=x.dtype)
    # ACLNN allows one pad to equal the kernel when the opposite pad is zero.
    # A window entirely in padding contributes the max identity.
    begin = int(pad_before == kernel)
    end = count - int((count - 1) * stride >= size + pad_before)
    if begin:
        result[..., 0] = minimum
    if end < count:
        result[..., -1] = minimum
    if first_full > begin:
        stops = np.minimum(
            np.arange(begin, first_full) * stride + kernel - pad_before, size
        )
        result[..., begin:first_full] = _prefix_maxima(x, stops)
    if end_full > first_full:
        start = first_full * stride - pad_before
        _full_windows(x, start, kernel, stride, result[..., first_full:end_full])
    if end_full < end:
        lengths = size + pad_before - np.arange(end - 1, end_full - 1, -1) * stride
        suffixes = _prefix_maxima(x[..., ::-1], lengths)
        result[..., end_full:end] = suffixes[..., ::-1]
    return np.moveaxis(result, -1, axis)


def _max_pool2d(
    x,
    kernel_size,
    strides,
    pads,
    padding_mode="CALCULATED",
    ceil_mode=False,
    global_pooling=False,
    aclnn=False,
):
    # NumPy propagates NaNs through the windows that contain them.
    minimum = np.iinfo(x.dtype).min if x.dtype.kind in "iu" else -np.inf
    if global_pooling:
        if x.shape[-2:] == (1, 1):
            return x
        return x.max(axis=(-2, -1), keepdims=True, initial=minimum)

    kh, kw = kernel_size
    sh, sw = strides
    top, bottom, left, right = pads if padding_mode == "CALCULATED" else (0, 0, 0, 0)
    out_h, top = _pool_axis(x.shape[-2], kh, sh, top, bottom, padding_mode, ceil_mode)
    out_w, left = _pool_axis(x.shape[-1], kw, sw, left, right, padding_mode, ceil_mode)
    output_shape = x.shape[:-2] + (out_h, out_w)
    if padding_mode == "CALCULATED" and (top + bottom > kh or left + right > kw):
        raise ValueError("sum of pads exceeds kernel size")
    if aclnn and (out_h <= 0 or out_w <= 0):
        raise ValueError("ACLNN requires positive spatial output dimensions")
    if 0 in output_shape:
        # Empty outputs bypass kernel tiling.
        return np.empty(output_shape, dtype=x.dtype)

    # Clip each window to the input. Process the axis that gives the smaller
    # intermediate first, since max pooling is separable.
    if out_h * x.shape[-1] <= out_w * x.shape[-2]:
        x = _pool_spatial_axis(x, -2, kh, sh, top, out_h, minimum)
        return _pool_spatial_axis(x, -1, kw, sw, left, out_w, minimum)
    x = _pool_spatial_axis(x, -1, kw, sw, left, out_w, minimum)
    return _pool_spatial_axis(x, -2, kh, sh, top, out_h, minimum)


def max_pool_v3_golden(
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
    """Reference for the MaxPoolV3 GEIR and kernel tests."""
    data_format = data_format.upper()
    if x.ndim != 4:
        raise ValueError("MaxPoolV3 requires a rank-4 input")
    if not global_pooling:
        channel_axis = 3 if data_format == "NHWC" else 1
        if any(
            len(v) != 4 or v[0] != 1 or v[channel_axis] != 1 for v in (ksize, strides)
        ):
            raise ValueError("ksize and strides require four entries with N=C=1")
    if data_format == "NHWC":
        x = x.transpose(0, 3, 1, 2)
        kernel_size, spatial_strides = ksize[1:3], strides[1:3]
    elif data_format == "NCHW":
        kernel_size, spatial_strides = ksize[2:4], strides[2:4]
    else:
        raise ValueError("MaxPoolV3 only supports NHWC and NCHW")
    result = _max_pool2d(
        x, kernel_size, spatial_strides, pads, padding_mode, ceil_mode, global_pooling
    )
    return result.transpose(0, 2, 3, 1) if data_format == "NHWC" else result


def _as_tuple(values):
    return (values,) if np.isscalar(values) else tuple(values)


def _spatial_pair(values):
    values = _as_tuple(values)
    return values * 2 if len(values) == 1 else values


def aclnn_max_pool_golden(
    self,
    kernelShape=0,
    strides=(),
    autoPad=0,
    pads=(),
    dilations=(),
    ceilMode=0,
    out=None,
    **kwargs,
):
    """
    Aclnn golden for aclnnMaxPool.
    Parameters follow @aclnnMaxPoolGetWorkspaceSize without workspaceSize & executor.
    Preserve the NumPy array or CPU Torch tensor type supplied by TTK.
    """
    attrs = kwargs.get("attributes") or {}
    if attrs.get("autoPad", autoPad) != 0:
        raise ValueError("aclnnMaxPool only supports autoPad=0")
    dilation = _as_tuple(attrs.get("dilations", dilations))
    if len(dilation) not in (0, 1, 2, 4) or any(value != 1 for value in dilation):
        raise ValueError("aclnnMaxPool only supports unit dilation")

    kernel_size = _spatial_pair(attrs.get("kernelShape", kernelShape))
    stride = _spatial_pair(attrs.get("strides", strides)) or (1, 1)
    padding = _spatial_pair(attrs.get("pads", pads))
    if len(padding) == 2:
        padding *= 2
    top, left, bottom, right = padding or (0, 0, 0, 0)

    if self.ndim not in (3, 4) or 0 in self.shape[-3:]:
        raise ValueError("aclnnMaxPool requires CHW or NCHW with positive C, H, W")
    numpy_input = isinstance(self, np.ndarray)
    if numpy_input:
        x = self.astype(np.float32) if self.dtype.name == "bfloat16" else self
    else:
        import torch

        x = self.detach()
        if x.dtype == torch.bfloat16:
            x = x.float()
        x = x.numpy()
    is_nhwc = kwargs.get("tensor_formats", ("NCHW",))[0].upper() == "NHWC"
    if is_nhwc:
        x = x.transpose(0, 3, 1, 2)
    result = _max_pool2d(
        x,
        kernel_size,
        stride,
        (top, bottom, left, right),
        ceil_mode=bool(attrs.get("ceilMode", ceilMode)),
        aclnn=True,
    )
    if is_nhwc:
        result = result.transpose(0, 2, 3, 1)
    if numpy_input:
        return result.astype(self.dtype, copy=False)
    return torch.from_numpy(result).to(self.dtype)


# Keep two-way runs on the existing Golden. TTK resolves these providers only
# when cross_check or XPU collection is requested. GEIR shares the kernel spec.
__spec__ = {
    "max_pool_v3": "MaxPoolV3KernelSpec",
    "aclnnMaxPool": "AclnnMaxPoolSpec",
}


def _integer_axis(x, axis, kernel, stride):
    """Exact sliding maxima without casting int64 to floating point."""
    import torch

    if kernel <= 32 or kernel <= 2 * stride:
        return x.unfold(axis, kernel, stride).amax(dim=-1)
    # Build overlapping maxima of lengths 2, 4, ... . Two such intervals
    # cover the final window, even when its length is not a power of two.
    x = x.movedim(axis, -1)
    width = 1
    while width * 2 < kernel:
        x = torch.maximum(x[..., :-width], x[..., width:])
        width *= 2
    offset = kernel - width
    return torch.maximum(x[..., :-offset:stride], x[..., offset::stride]).movedim(
        -1, axis
    )


def _torch_pool(x, kernel, stride, pads, mode, ceil, global_pool, nhwc):
    """Pool on the input device, without copying values through NumPy."""
    import torch
    import torch.nn.functional as F

    dtype = x.dtype
    minimum = -float("inf") if x.is_floating_point() else torch.iinfo(dtype).min
    # PyTorch has limited reduction support for uint16.
    if dtype == torch.uint16:
        x = x.int()

    if nhwc:
        x = x.permute(0, 3, 1, 2)
    if global_pool:
        if 0 in x.shape[-2:]:
            result = x.new_full((*x.shape[:-2], 1, 1), minimum)
        else:
            result = x.amax(dim=(-2, -1), keepdim=True)
    else:
        kh, kw = kernel
        sh, sw = stride
        h, w = x.shape[-2:]
        top, bottom, left, right = pads if mode == "CALCULATED" else (0, 0, 0, 0)
        if top + bottom > kh or left + right > kw:
            raise ValueError("sum of pads exceeds kernel size")
        oh, top = _pool_axis(h, kh, sh, top, bottom, mode, ceil)
        ow, left = _pool_axis(w, kw, sw, left, right, mode, ceil)
        shape = (*x.shape[:-2], oh, ow)
        if 0 in shape:
            result = x.new_empty(shape)
        else:
            # A single window can be much larger than the input. Clip away
            # padding before allocating memory or passing sizes to PyTorch.
            if oh == 1:
                kh, top, sh = min(h, kh - top), 0, 1
            if ow == 1:
                kw, left, sw = min(w, kw - left), 0, 1
            if kh == 0 or kw == 0:
                result = x.new_full(shape, minimum, dtype=dtype)
                return result.permute(0, 2, 3, 1).contiguous() if nhwc else result
            # Materialize only padding touched by emitted windows. In particular
            # ceil mode can drop the last window or extend beyond explicit pads.
            bottom = max(0, (oh - 1) * sh + kh - h - top)
            right = max(0, (ow - 1) * sw + kw - w - left)
            if top or bottom or left or right:
                x = F.pad(x, (left, right, top, bottom), value=minimum)
            x = x[..., : (oh - 1) * sh + kh, : (ow - 1) * sw + kw]
            if x.is_floating_point():
                result = F.max_pool2d(x, (kh, kw), (sh, sw))
            elif oh * x.shape[-1] <= ow * x.shape[-2]:
                result = _integer_axis(_integer_axis(x, -2, kh, sh), -1, kw, sw)
            else:
                result = _integer_axis(_integer_axis(x, -1, kw, sw), -2, kh, sh)
    result = result.to(dtype)
    return result.permute(0, 2, 3, 1).contiguous() if nhwc else result


def _cuda_input(x):
    if not x.is_cuda:
        raise RuntimeError("MaxPoolV3 cross_check requires a CUDA GPU xpu-server")
    return x


class _KernelGpu:
    def __call__(
        self,
        x,
        *,
        ksize,
        strides,
        pads=(0, 0, 0, 0),
        padding_mode="CALCULATED",
        data_format="NCHW",
        global_pooling=False,
        ceil_mode=False,
        **kwargs,
    ):
        data_format = data_format.upper()
        if data_format not in ("NCHW", "NHWC"):
            raise ValueError(f"Unsupported data_format: {data_format}")
        nhwc = data_format == "NHWC"
        spatial = slice(1, 3) if nhwc else slice(2, 4)
        return [
            _torch_pool(
                _cuda_input(x),
                ksize[spatial],
                strides[spatial],
                pads,
                padding_mode,
                ceil_mode,
                global_pooling,
                nhwc,
            )
        ]


class _AclnnGpu:
    # The ACLNN tensor parameter is itself named "self". TTK supplies it
    # positionally, separately from the scalar and list attributes.
    def __call__(
        self,
        *inputs,
        kernelShape,
        strides=(),
        pads=(),
        dilations=(),
        autoPad=0,
        ceilMode=0,
        input_formats=(),
        **kwargs,
    ):
        (x,) = inputs
        if autoPad != 0 or any(v != 1 for v in _as_tuple(dilations)):
            raise ValueError("aclnnMaxPool requires autoPad=0 and unit dilation")
        padding = _spatial_pair(pads)
        if len(padding) == 2:
            padding *= 2
        top, left, bottom, right = padding or (0, 0, 0, 0)
        nhwc = bool(input_formats) and input_formats[0] == "NHWC"
        return [
            _torch_pool(
                _cuda_input(x),
                _spatial_pair(kernelShape),
                _spatial_pair(strides) or (1, 1),
                (top, bottom, left, right),
                "CALCULATED",
                bool(ceilMode),
                False,
                nhwc,
            )
        ]


class MaxPoolV3KernelSpec:
    third_party = {"torch": _KernelGpu}


class AclnnMaxPoolSpec:
    third_party = {"torch": _AclnnGpu}
