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

__spec__ = {"gemm_v3": "GemmGraphTestSpec"}


def _is_low_precision(dtype):
    name = str(dtype).lower()
    return name in ("float16", "bfloat16", "bf16")


class GemmGraphTestSpec:
    @staticmethod
    def golden(*args, **kwargs):
        a, b = args[0], args[1]
        c = args[2] if len(args) > 2 else None
        node0 = kwargs.get("o0") or {}
        transpose_a = bool(node0.get("transpose_x1", node0.get("transpose_a", False)))
        transpose_b = bool(node0.get("transpose_x2", node0.get("transpose_b", False)))
        output_dtypes = kwargs.get("output_dtypes")
        out_dtype = str(output_dtypes[0]) if output_dtypes else "float32"

        if _is_low_precision(a.dtype):
            af = np.asarray(a).astype(np.float32)
            bf = np.asarray(b).astype(np.float32)
            comp_dtype = np.float32
        else:
            af = np.asarray(a).astype(np.float64)
            bf = np.asarray(b).astype(np.float64)
            comp_dtype = np.float64

        if transpose_a:
            af = np.swapaxes(af, -2, -1)
        if transpose_b:
            bf = np.swapaxes(bf, -2, -1)

        y = np.matmul(af, bf)
        if c is not None:
            y = y + np.asarray(c).astype(comp_dtype)

        return [y.astype(out_dtype)]
