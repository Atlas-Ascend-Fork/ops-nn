# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent CPU reference and remote CUDA reference for V1 GEIR fusion."""

import numpy as np

__spec__ = {"max_pool_with_argmax_v1": "MaxPoolWithArgmaxV1TestSpec"}


def max_pool_with_argmax_v1_golden(
    x,
    *,
    ksize,
    strides,
    pads,
    dtype=3,
    dilation=(1, 1, 1, 1),
    ceil_mode=False,
    **kwargs,
):
    """Compute pooling in FP64 and preserve first-index tie breaking."""
    del kwargs
    x = np.asarray(x, dtype=np.float64)
    n, c, height, width = x.shape
    kh, kw = ksize[1:3]
    sh, sw = strides[1:3]
    ph, pw = pads[1:3]
    dh, dw = dilation[1:3]

    def output_size(size, kernel, stride, pad, dil):
        numerator = size + 2 * pad - dil * (kernel - 1) - 1
        out = (numerator + (stride - 1 if ceil_mode else 0)) // stride + 1
        if ceil_mode and (out - 1) * stride >= size + pad:
            out -= 1
        return out

    oh = output_size(height, kh, sh, ph, dh)
    ow = output_size(width, kw, sw, pw, dw)
    values = np.empty((n, c, oh, ow), dtype=np.float64)
    indices = np.empty(values.shape, dtype=np.int32 if dtype == 3 else np.int64)
    for h in range(oh):
        for w in range(ow):
            coords = [
                (h * sh - ph + i * dh, w * sw - pw + j * dw)
                for i in range(kh)
                for j in range(kw)
                if 0 <= h * sh - ph + i * dh < height
                and 0 <= w * sw - pw + j * dw < width
            ]
            window = np.stack([x[:, :, ih, iw] for ih, iw in coords], axis=-1)
            winner = window.argmax(axis=-1)
            values[:, :, h, w] = np.take_along_axis(window, winner[..., None], axis=-1)[
                ..., 0
            ]
            offsets = np.array([ih * width + iw for ih, iw in coords])
            indices[:, :, h, w] = offsets[winner]
    return values, indices


class TorchMaxPoolWithArgmaxV1:
    """Execute the independent third-party reference on the remote CUDA GPU."""

    def __call__(
        self,
        x,
        *,
        ksize,
        strides,
        pads,
        dtype=3,
        dilation=(1, 1, 1, 1),
        ceil_mode=False,
        **kwargs,
    ):
        import torch

        del kwargs
        if x.device.type != "cuda":
            raise RuntimeError(
                "MaxPoolWithArgmaxV1 third-party reference requires CUDA"
            )
        values, indices = torch.nn.functional.max_pool2d(
            x,
            kernel_size=ksize[1:3],
            stride=strides[1:3],
            padding=pads[1:3],
            dilation=dilation[1:3],
            ceil_mode=ceil_mode,
            return_indices=True,
        )
        return values, indices.to(torch.int32 if dtype == 3 else torch.int64)


class MaxPoolWithArgmaxV1TestSpec:
    golden = staticmethod(max_pool_with_argmax_v1_golden)
    third_party = {"torch": TorchMaxPoolWithArgmaxV1}
    tolerance = {
        "float16": {"standard": "cross_check", "level": "L0"},
        "float32": {"standard": "cross_check", "level": "L0"},
        "bfloat16": {"standard": "cross_check", "level": "L0"},
        "int32": {"standard": "binary_equal"},
    }
