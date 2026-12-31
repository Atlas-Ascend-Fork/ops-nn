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
"""unsorted_segment_max golden：Kernel / GEIR / TF 多通路参考实现。

公式：y[i] = max_{j: segment_ids[j] == i} x[j]；空段填充 dtype 最小值，
负值或越界 segment_ids 忽略。
"""

__spec__ = {
    "unsorted_segment_max": "UnsortedSegmentMaxKernelSpec",
    "tf.raw_ops.UnsortedSegmentMax": "TfUnsortedSegmentMaxSpec",
    "tf.math.unsorted_segment_max": "TfUnsortedSegmentMaxSpec",
}

import numpy as np

_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
    "int32": {"standard": "binary_equal"},
    "int64": {"standard": "binary_equal"},
    "uint32": {"standard": "binary_equal"},
    "uint64": {"standard": "binary_equal"},
}


def _to_torch(t):
    import torch

    if torch.is_tensor(t):
        return t
    a = np.asarray(t)
    if "bfloat16" in str(a.dtype):
        import ml_dtypes  # noqa: F401

        return (
            torch.from_numpy(np.ascontiguousarray(a).view(np.int16))
            .view(torch.bfloat16)
            .reshape(a.shape)
        )
    return torch.from_numpy(np.ascontiguousarray(a)).reshape(a.shape)


def _to_numpy(t):
    import torch

    if not torch.is_tensor(t):
        return t
    t = t.detach().cpu().contiguous()
    if t.dtype == torch.bfloat16:
        import ml_dtypes

        return t.view(torch.int16).numpy().view(ml_dtypes.bfloat16)
    return t.numpy()


def _as_int(v, kwargs=None):
    if v is None and kwargs is not None:
        v = kwargs.get("num_segments", kwargs.get("numSegments"))
    if v is None:
        raise ValueError("unsorted_segment_max golden: num_segments is required")
    import torch

    if torch.is_tensor(v):
        return int(v.detach().cpu().reshape(-1)[0].item())
    return int(np.asarray(v).reshape(-1)[0])


def _dtype_min(torch, dtype):
    if dtype in (torch.uint32, torch.uint64):
        return 0
    if dtype.is_floating_point:
        return -torch.finfo(dtype).max
    return torch.iinfo(dtype).min


def _fallback_loop(torch, x_flat, ids_list, n_seg, cols, dtype, device=None):
    vals = x_flat.tolist()
    out = [[0 for _ in range(cols)] for _ in range(n_seg)]
    for i, sid in enumerate(ids_list):
        if 0 <= sid < n_seg:
            row = vals[i]
            dst = out[sid]
            for c in range(cols):
                if row[c] > dst[c]:
                    dst[c] = row[c]
    return torch.tensor(out, dtype=dtype, device=device)


def _unsorted_segment_max_torch(x, segment_ids, num_segments):
    import torch

    x_t = _to_torch(x)
    ids_t = _to_torch(segment_ids).to(torch.long).reshape(-1)
    n_seg = int(num_segments)
    ids_rank = _to_torch(segment_ids).dim()
    num_slices = int(_to_torch(segment_ids).numel())
    suffix = tuple(x_t.shape[ids_rank:])
    cols = 1
    for dim in suffix:
        cols *= int(dim)
    x_flat = x_t.reshape(num_slices, cols)
    init = _dtype_min(torch, x_t.dtype)
    if x_t.dtype in (torch.uint32, torch.uint64):
        out = _fallback_loop(
            torch,
            x_flat,
            [int(v) for v in ids_t.tolist()],
            n_seg,
            cols,
            x_t.dtype,
            x_t.device,
        )
        return out.reshape((n_seg,) + suffix)
    out = torch.full((n_seg, cols), init, dtype=x_t.dtype, device=x_t.device)
    if num_slices > 0 and n_seg > 0:
        valid = (ids_t >= 0) & (ids_t < n_seg)
        if bool(valid.any().item()):
            idx = ids_t[valid].unsqueeze(1).expand(-1, cols)
            src = x_flat[valid]
            out.scatter_reduce_(0, idx, src, reduce="amax", include_self=True)
    return out.reshape((n_seg,) + suffix)


def _unsorted_segment_max_third_party(x, segment_ids, num_segments=None, **kwargs):
    n_seg = _as_int(num_segments, kwargs)
    return [_unsorted_segment_max_torch(x, segment_ids, n_seg)]


def _tf_unsorted_segment_max_third_party(
    data, segment_ids, num_segments=None, **kwargs
):
    n_seg = _as_int(num_segments, kwargs)
    return [_unsorted_segment_max_torch(data, segment_ids, n_seg)]


class UnsortedSegmentMaxKernelSpec:
    """Kernel / GEIR golden：输入 numpy，返回 numpy 输出。"""

    @staticmethod
    def golden(x, segment_ids, num_segments=None, **kwargs):
        n_seg = _as_int(num_segments, kwargs)
        res = _unsorted_segment_max_torch(x, segment_ids, n_seg)
        return [_to_numpy(res)]

    third_party = {"torch": _unsorted_segment_max_third_party}
    tolerance = _TOLERANCE


class TfUnsortedSegmentMaxSpec:
    """TF E2E golden：tf.raw_ops.UnsortedSegmentMax。"""

    @staticmethod
    def golden(x=None, segment_ids=None, num_segments=None, **kwargs):
        if x is None:
            x = kwargs.get("data")
        n_seg = _as_int(num_segments, kwargs)
        res = _unsorted_segment_max_torch(x, segment_ids, n_seg)
        return [res]

    third_party = {"torch": _tf_unsorted_segment_max_third_party}
    tolerance = _TOLERANCE
