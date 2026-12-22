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

# 跨 2^32 边界回归专用 golden：分块流式 float64 计算（全量转换峰值内存超 200GB 会 OOM）。
# 公式与 tests/assets/golden.py 的 950 路径一致（行局部计算，分块与全量等价）。
import numpy as np

__golden__ = {"kernel": {"add_rms_norm_cast": "add_rms_norm_cast_u32_golden"}}

CHUNK_ROWS = 1 << 20


def add_rms_norm_cast_u32_golden(x1, x2, gamma, epsilon=1e-6, **kwargs):
    """分块流式计算 add_rms_norm_cast 的 y1/y2/rstd/x，中间量 float64。"""
    gamma_ndim = gamma.ndim
    lead = x1.shape[: x1.ndim - gamma_ndim]
    red = x1.shape[x1.ndim - gamma_ndim :]
    rows = 1
    for d in lead:
        rows *= d
    red_num = 1
    for d in red:
        red_num *= d

    x1f = x1.reshape(rows, red_num)
    x2f = x2.reshape(rows, red_num)
    g64 = gamma.astype(np.float64).reshape(red_num)

    y1 = np.empty((rows, red_num), dtype=np.float32)
    y2 = np.empty((rows, red_num), dtype=x1.dtype)
    rstd = np.empty((rows, 1), dtype=np.float32)
    x_out = np.empty((rows, red_num), dtype=x1.dtype)

    eps = float(epsilon)
    for start in range(0, rows, CHUNK_ROWS):
        end = min(start + CHUNK_ROWS, rows)
        x = x1f[start:end].astype(np.float64) + x2f[start:end].astype(np.float64)
        mean_sq = np.square(x).mean(axis=1, keepdims=True)
        r = 1.0 / np.sqrt(mean_sq + eps)
        rstd[start:end] = r.astype(np.float32)
        y1_c = (x * r) * g64[None, :]
        y1[start:end] = y1_c.astype(np.float32)
        y2[start:end] = y1_c.astype(x1.dtype)
        x_out[start:end] = x.astype(x1.dtype)

    out_shape = lead + red
    rstd_shape = lead + (1,) * gamma_ndim
    return [
        y1.reshape(out_shape),
        y2.reshape(out_shape),
        rstd.reshape(rstd_shape),
        x_out.reshape(out_shape),
    ]
