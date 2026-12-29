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
import torch


def _to_np(t):
    if isinstance(t, torch.Tensor):
        return t.detach().cpu().numpy()
    return np.asarray(t)


def _chamfer_grad_golden(
    xyz1, xyz2, idx1, idx2, grad_dist1, grad_dist2, *extra, **kwargs
):
    is_torch = isinstance(xyz1, torch.Tensor)
    x1_np, x2_np = _to_np(xyz1), _to_np(xyz2)
    i1_np, i2_np = _to_np(idx1), _to_np(idx2)
    gd1_np, gd2_np = _to_np(grad_dist1), _to_np(grad_dist2)
    b, n, c = x1_np.shape
    _, m, _ = x2_np.shape
    g1 = np.zeros_like(x1_np, dtype=np.float64)
    g2 = np.zeros_like(x2_np, dtype=np.float64)
    for bi in range(b):
        for ni in range(n):
            j = int(i1_np[bi, ni])
            if 0 <= j < m:
                diff = x1_np[bi, ni].astype(np.float64) - x2_np[bi, j].astype(
                    np.float64
                )
                w = float(gd1_np[bi, ni]) * 2.0
                g1[bi, ni] += diff * w
                g2[bi, j] -= diff * w
        for mi in range(m):
            i = int(i2_np[bi, mi])
            if 0 <= i < n:
                diff = x2_np[bi, mi].astype(np.float64) - x1_np[bi, i].astype(
                    np.float64
                )
                w = float(gd2_np[bi, mi]) * 2.0
                g2[bi, mi] += diff * w
                g1[bi, i] -= diff * w
    r1, r2 = g1.astype(x1_np.dtype), g2.astype(x2_np.dtype)
    if is_torch:
        return [torch.from_numpy(r1), torch.from_numpy(r2)]
    return [r1, r2]


class ChamferDistanceGradSpec:
    golden = staticmethod(_chamfer_grad_golden)
    tolerance = {
        "float32": {
            "standard": "mix_tolerance",
            "rtol": 1e-4,
            "atol": 1e-4,
            "matched_ratio": 0.99,
        }
    }


__spec__ = {
    "ChamferDistanceGrad": "ChamferDistanceGradSpec",
    "chamfer_distance_grad": "ChamferDistanceGradSpec",
    "aclnnChamferDistanceBackward": "ChamferDistanceGradSpec",
}
