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

# 跨 2^32 列边界回归专用 golden：列分块流式 float64 累加（超大 d 下全量转换峰值内存
# 会 OOM，行分块模板不适用于 d 为 2^32 量级的用例）。公式与 tests/assets/golden.py 一致。

import numpy as np

__golden__ = {"kernel": {"rms_norm_grad": "rms_norm_grad_golden"}}

CHUNK_COLS = 1 << 26


def rms_norm_grad_golden(dy, x, rstd, gamma, **kwargs):
    """列分块流式计算 rms_norm_grad 的 dx/dgamma，中间量 float64。"""
    n, d = x.shape
    dx = np.empty(x.shape, dtype=x.dtype)
    if n == 0:
        return dx, np.zeros(d, dtype=np.float32)
    dgamma = np.empty(d, dtype=np.float32)
    r64 = rstd.astype(np.float64)[:, None]
    # 第一遍：按列分块累计每行的 mean 分子（mean 依赖全行，需先扫全部列）
    sums = np.zeros(n, dtype=np.float64)
    for c0 in range(0, d, CHUNK_COLS):
        c1 = min(c0 + CHUNK_COLS, d)
        g_c = gamma[c0:c1].astype(np.float64)
        a = dy[:, c0:c1].astype(np.float64) * g_c[None, :]
        b = x[:, c0:c1].astype(np.float64) * r64
        sums += (a * b).sum(axis=1)
    m = (sums / d)[:, None]
    # 第二遍：按列分块产出 dx 与 dgamma（每块列互斥写入，无需保留全宽 float64 缓冲）
    for c0 in range(0, d, CHUNK_COLS):
        c1 = min(c0 + CHUNK_COLS, d)
        g_c = gamma[c0:c1].astype(np.float64)
        dy_c = dy[:, c0:c1].astype(np.float64)
        a = dy_c * g_c[None, :]
        b = x[:, c0:c1].astype(np.float64) * r64
        dx[:, c0:c1] = ((a - b * m) * r64).astype(x.dtype)
        dgamma[c0:c1] = (dy_c * b).sum(axis=0).astype(np.float32)
    return dx, dgamma
