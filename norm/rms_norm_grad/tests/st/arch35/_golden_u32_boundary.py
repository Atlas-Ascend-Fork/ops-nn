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

# 跨 2^32 边界回归专用 golden：分块流式 float64 累加（全量转换峰值内存超 240GB 会 OOM）。
# 公式与 tests/assets/golden.py 一致。

import numpy as np

__golden__ = {"kernel": {"rms_norm_grad": "rms_norm_grad_golden"}}

CHUNK_ROWS = 16384


def rms_norm_grad_golden(dy, x, rstd, gamma, **kwargs):
    """分块流式计算 rms_norm_grad 的 dx/dgamma，中间量 float64。"""
    n, d = x.shape
    dx = np.empty(x.shape, dtype=x.dtype)
    dgamma_acc = np.zeros(d, dtype=np.float64)

    g64 = gamma.astype(np.float64)
    for start in range(0, n, CHUNK_ROWS):
        end = min(start + CHUNK_ROWS, n)
        dy_c = dy[start:end].astype(np.float64)
        x_c = x[start:end].astype(np.float64)
        r_c = rstd[start:end].astype(np.float64)[:, None]
        b = x_c * r_c
        a = dy_c * g64[None, :]
        m = (a * b).mean(axis=1)[:, None]
        dx[start:end] = ((a - b * m) * r_c).astype(x.dtype)
        dgamma_acc += (dy_c * b).sum(axis=0)

    return dx, dgamma_acc.astype(np.float32)
