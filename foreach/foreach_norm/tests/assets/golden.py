#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


import math
import numpy as np


__golden__ = {
    "kernel": {"foreach_norm": "foreach_norm_golden"},
    "aclnn": {"aclnnForeachNorm": "aclnn_foreach_norm_golden"},
}


def _scalar_value(scalar):
    if isinstance(scalar, np.ndarray):
        return scalar.reshape(-1)[0] if scalar.size else 0.0
    return scalar


def _norm_fp32(array, mode):
    data = np.asarray(array, dtype=np.float32)
    if data.size == 0:
        return np.float32(0.0)
    abs_data = np.abs(data)
    if mode == 1:
        return np.float32(np.sum(abs_data, dtype=np.float32))
    if math.isinf(mode):
        return np.float32(np.max(abs_data))
    square_sum = np.sum(data * data, dtype=np.float32)
    return np.float32(np.sqrt(np.float32(square_sum)))


def foreach_norm_golden(x, scalar, **kwargs):
    dtype = x[0].dtype
    scalar_val = scalar[0] if isinstance(scalar, np.ndarray) else scalar
    if math.isinf(scalar_val):
        mode = float("inf")
    elif int(scalar_val) == 1:
        mode = 1
    else:
        mode = 2
    results = []
    for inp in x:
        value = _norm_fp32(inp, mode)
        results.append(np.asarray(value, dtype=np.float32).astype(dtype))
    return tuple(results)


def aclnn_foreach_norm_golden(x, scalar, out, **kwargs):
    import torch

    dtype = x[0].dtype
    scalar_val = _scalar_value(scalar)
    if math.isinf(scalar_val):
        mode = float("inf")
    elif int(scalar_val) == 1:
        mode = 1
    else:
        mode = 2
    results = []
    for inp in x:
        if isinstance(inp, torch.Tensor):
            data = inp.detach().to(torch.float32).cpu().numpy()
        else:
            data = np.asarray(inp, dtype=np.float32)
        value = _norm_fp32(data, mode)
        results.append(
            torch.as_tensor(np.asarray(value, dtype=np.float32), dtype=dtype)
        )
    return tuple(results)
