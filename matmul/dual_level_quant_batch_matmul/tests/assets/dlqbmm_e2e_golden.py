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
"""Shared CPU reference for Torch Eager and ACLGraph with packed MXFP4 inputs."""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(sys.path[0], "../../../common/tests/st/arch35"))

import matmul_golden_util as _util
from dlqbmm_kernel_golden import DualLevelQuantBatchMatmulTestSpec


def _unpack_fp4(x):
    """Each byte holds K[2i] in its low nibble and K[2i+1] in its high nibble."""
    if x.ndim != 2 or x.dtype not in (np.int8, np.uint8):
        raise ValueError(f"Expected packed 2D FP4 bytes, got {x.shape}, {x.dtype}")
    raw = x.view(np.uint8)
    codes = np.empty((raw.shape[0], raw.shape[1] * 2), dtype=np.uint8)
    codes[:, 0::2] = raw & 15
    codes[:, 1::2] = raw >> 4
    return codes.view(_util.np_fp4_e2m1)


class DualLevelQuantMatmulTorchTestSpec:
    @staticmethod
    def golden(
        x1,
        x2,
        x1_level0_scale,
        x2_level0_scale,
        x1_level1_scale,
        x2_level1_scale,
        bias=None,
        output_dtype=15,
        **kwargs,
    ):
        # TTK casts x2 to NZ on device. Its CPU tensor is still packed ND.
        a, b, a0, b0, a1, b1, offset = _util.to_numpy(
            x1,
            x2,
            x1_level0_scale,
            x2_level0_scale,
            x1_level1_scale,
            x2_level1_scale,
            bias,
        )
        # Torch ScalarType -> kernel dtype attribute.
        if output_dtype in (15, torch.bfloat16, "bfloat16"):
            dtype = 27
        elif output_dtype in (5, torch.float16, "float16"):
            dtype = 1
        else:
            raise ValueError(f"Unsupported output_dtype={output_dtype}")
        # Torch groups scales by level, whereas the kernel Golden groups them by operand.
        return DualLevelQuantBatchMatmulTestSpec.golden(
            _unpack_fp4(a),
            _unpack_fp4(b),
            x1_level0_scale=a0,
            x1_level1_scale=a1,
            x2_level0_scale=b0,
            x2_level1_scale=b1,
            bias=offset,
            dtype=dtype,
            transpose_x1=False,
            transpose_x2=True,
            level0_group_size=512,
            level1_group_size=32,
        )

    @staticmethod
    def compare(npu_out, golden_out, compare_context=None, **kwargs):
        actual, reference = _util.to_numpy(npu_out, golden_out)
        if actual is None or reference is None:
            return _util.isclose_compare(
                actual, reference, compare_context=compare_context
            )
        if actual.shape != reference.shape or actual.dtype != reference.dtype:
            return {
                "pass": False,
                "precision": 0.0,
                "error_info": f"Actual {actual.shape}/{actual.dtype}, "
                f"golden {reference.shape}/{reference.dtype}",
            }
        return _util.isclose_compare(actual, reference, compare_context=compare_context)


__spec__ = {
    "torch_npu.npu_dual_level_quant_matmul": "DualLevelQuantMatmulTorchTestSpec"
}
