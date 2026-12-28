# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""
GemmSyrk golden spec for TTK E2E path (ops-test-kit, torch direct invoke).

api_name: torch.ops.cann_ops_nn.gemm_syrk (cann_ops_nn torch extension, in-place on c).

    C = alpha * (A @ A^T) + beta * C (transpose_x=False, a is (m, k)),
    C = alpha * (A^T @ A) + beta * C (transpose_x=True, a is the transposed (k, m) storage).

The extension is registered by the cann_ops_nn package (torch_extension/); TTK's
TorchOpsPackageLoader imports cann_ops_nn on demand when resolving
"torch.ops.cann_ops_nn.gemm_syrk".

TTK e2e calling convention (ParamPlan.build_args):
    - customize_inputs / golden receive (a, c) positionally, alpha/beta/transpose_x/
      fill_mode as kwargs (keyword-only schema params fed from CSV attributes).
    - Tensors arrive as CPU torch.Tensor.
    - customize_inputs modifies tensors in place and returns nothing.
    - golden returns a list of output tensors.

The input c must be symmetric per the syrk contract (the JI region of the
result is written as the transposed mirror of the IJ region), so the input is
symmetrized in-place before the launch. The golden delegates to the aclnn
golden, which computes in float32 for fp16/bf16 inputs and float64 for fp32
inputs, then casts back to the input dtype.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
import aclnn_gemm_syrk_spec as _aclnn

__spec__ = {"torch.ops.cann_ops_nn.gemm_syrk": "E2eGemmSyrkTestSpec"}


class E2eGemmSyrkTestSpec:
    @staticmethod
    def customize_inputs(a, c, **kwargs):
        # Positional args: (a, c); alpha/beta/transpose_x/fill_mode arrive as kwargs.
        fill_mode = kwargs.get("fill_mode", "full")
        if fill_mode == "full":
            # The syrk contract requires a symmetric c when the complete
            # matrix is written (the JI region is the transposed mirror).
            c_sym = ((c.float() + c.float().transpose(-1, -2)) / 2).to(c.dtype)
            c.copy_(c_sym)
        else:
            # fill_mode "up"/"low" only read and write the named triangle;
            # poison the untouched mirror with a sentinel so that any
            # accidental read surfaces in the comparison.
            if fill_mode == "up":
                mask = torch.tril(torch.ones_like(c, dtype=torch.bool), diagonal=-1)
            else:
                mask = torch.triu(torch.ones_like(c, dtype=torch.bool), diagonal=1)
            c.copy_(c.float().masked_fill_(mask, 999.0).to(c.dtype))

    @staticmethod
    def golden(
        a, c, alpha=1.0, beta=1.0, transpose_x=False, fill_mode="full", **kwargs
    ):
        cube_math_type = int(
            kwargs.get("cubeMathType", kwargs.get("cube_math_type", 0))
        )
        return _aclnn.AclnnGemmSyrkTestSpec.golden(
            a, c, alpha, beta, transpose_x, fill_mode, cube_math_type
        )
