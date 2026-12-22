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
"""ACLNN-level golden for MatmulEmuSplitWeight.

C parameter order: (x, wHigh, wLow, y, wLowScale, yDtype).
ACLNN detects transposed operands from strides (IsTransposeLastTwoDims) and
swaps their descriptor shapes before launching the kernel. Mirror that flow:
materialize the logical view, restore the storage layout for transposed
operands, then invoke the kernel golden with the matching transpose flags.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "../../../common/tests/st/arch35")
)

import matmul_golden_util as _util
import mesw_kernel_golden as _kernel


def _detect_transpose(tensor, kwargs, key):
    explicit = kwargs.get(key)
    if explicit is not None:
        return bool(explicit)
    return _util.detect_transpose_from_strides(tensor)


class AclnnMatmulEmuSplitWeightTestSpec:
    tolerance = _util.STORAGE_DTYPE_TOLERANCE
    compare = _util.isclose_compare

    @staticmethod
    def golden(x, w_high, w_low, out=None, w_low_scale=0.00390625, y_dtype=0, **kwargs):
        x_np, w_high_np, w_low_np = _util.to_numpy(x, w_high, w_low)
        transpose_x = _detect_transpose(x, kwargs, "transpose_x")
        transpose_w = _detect_transpose(w_high, kwargs, "transpose_w")
        if transpose_x:
            x_np = np.ascontiguousarray(np.swapaxes(x_np, -2, -1))
        if transpose_w:
            w_high_np = np.ascontiguousarray(np.swapaxes(w_high_np, -2, -1))
            w_low_np = np.ascontiguousarray(np.swapaxes(w_low_np, -2, -1))
        out_dtype = _util.dtype_to_str(out) if out is not None else "float32"
        temp_kwargs = dict(kwargs)
        temp_kwargs["output_dtypes"] = [out_dtype]
        return _kernel.MatmulEmuSplitWeightKernelTestSpec.golden(
            x_np,
            w_high_np,
            w_low_np,
            transpose_x=transpose_x,
            transpose_w=transpose_w,
            w_low_scale=w_low_scale,
            y_dtype=y_dtype,
            **temp_kwargs,
        )


__spec__ = {
    "aclnnMatmulEmuSplitWeight": "AclnnMatmulEmuSplitWeightTestSpec",
}
