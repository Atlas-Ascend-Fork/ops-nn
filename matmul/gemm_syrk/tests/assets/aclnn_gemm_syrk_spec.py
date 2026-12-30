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
GemmSyrk golden spec for TTK aclnn path (ops-test-kit, aclnnGemmSyrk C API direct invoke).

aclnnGemmSyrkGetWorkspaceSize(a, cRef, alphaOptional, betaOptional, transposeX, fillMode, cubeMathType, ws, exec):
    C = alpha * (A @ A^T) + beta * C (transposeX=false, a is (m, k)),
    C = alpha * (A^T @ A) + beta * C (transposeX=true, a is the transposed (k, m) storage),
    in-place on cRef (a and cRef share one device buffer).
    cubeMathType in (1, 3) rounds the fp32 A operand to HF32; cubeMathType 2
    computes with the fp32 A operand truncated to fp16.

TTK aclnn calling convention (AclnnParamPlan.build_args):
    - customize_inputs / golden receive parameters POSITIONALLY in C header
      order: (a, cRef, alpha, beta, transposeX, fillMode, cubeMathType) — tensors, then scalars,
      then non-tensor params filled from CSV attributes; use *args to capture and
      avoid the context kwargs collision.
    - Tensors arrive as torch.Tensor (fp16/bf16 are torch-native dtypes).
    - customize_inputs modifies tensors in place and returns nothing.
    - golden returns a list of output tensors.

The input c must be symmetric per the syrk contract (the JI region of the
result is written as the transposed mirror of the IJ region), so the input is
symmetrized in-place before the launch. The golden computes in float32 for
fp16/bf16 inputs and float64 for fp32 inputs, then casts back to the input dtype.
"""

import os
import sys

import torch

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "../../../common/tests/st/arch35")
)
import matmul_golden_util as _util

__spec__ = {"aclnnGemmSyrk": "AclnnGemmSyrkTestSpec"}

_CUBE_MATH_FP32_DOWN = 1
_CUBE_MATH_USE_FP16 = 2
_CUBE_MATH_USE_HF32 = 3


def _apply_cube_type(a, cube_math_type):
    """USE_FP16: fp32 input is truncated to fp16 before the syrk."""
    if a.dtype != torch.float32:
        return a
    if cube_math_type == _CUBE_MATH_USE_FP16:
        return a.to(torch.float16)
    if cube_math_type in (_CUBE_MATH_FP32_DOWN, _CUBE_MATH_USE_HF32):
        a_np = _util.hf32_truncate_np(a.contiguous().numpy())
        return torch.from_numpy(a_np)
    return a


def _to_torch(x):
    if isinstance(x, torch.Tensor):
        return x
    return torch.from_numpy(x)


def _matmul_syrk(a_t, transpose_x):
    # transpose_x=false: a is (..., m, k) -> C = a @ a^T
    # transpose_x=true:  a is (..., k, m) -> C = a^T @ a
    if transpose_x:
        return torch.matmul(a_t.transpose(-1, -2), a_t)
    return torch.matmul(a_t, a_t.transpose(-1, -2))


class AclnnGemmSyrkTestSpec:
    @staticmethod
    def customize_inputs(*args, **kwargs):
        # Positional args in C header order: (a, cRef, alpha, beta, transposeX, fillMode, cubeMathType).
        c = args[1]
        c_t = _to_torch(c)
        fill_mode = kwargs.get("fillMode", kwargs.get("fill_mode", "full"))
        if fill_mode == "full":
            # The syrk contract requires a symmetric c when the complete
            # matrix is written (the JI region is the transposed mirror).
            c_sym = ((c_t.float() + c_t.float().transpose(-1, -2)) / 2).to(c_t.dtype)
            if isinstance(c, torch.Tensor):
                c.copy_(c_sym)
            else:
                c[...] = c_sym.numpy()
        else:
            # fill_mode "up"/"low" only read and write the named triangle;
            # poison the untouched mirror with a sentinel so that any
            # accidental read surfaces in the comparison.
            if fill_mode == "up":
                mask = torch.tril(torch.ones_like(c_t, dtype=torch.bool), diagonal=-1)
            else:
                mask = torch.triu(torch.ones_like(c_t, dtype=torch.bool), diagonal=1)
            c_dirty = c_t.float().masked_fill_(mask, 999.0).to(c_t.dtype)
            if isinstance(c, torch.Tensor):
                c.copy_(c_dirty)
            else:
                c[...] = c_dirty.numpy()

    @staticmethod
    def golden(*args, **kwargs):
        a, c = _to_torch(args[0]), _to_torch(args[1])
        alpha = (
            float(args[2])
            if len(args) > 2 and args[2] is not None
            else float(kwargs.get("alpha", 1.0))
        )
        beta = (
            float(args[3])
            if len(args) > 3 and args[3] is not None
            else float(kwargs.get("beta", 1.0))
        )
        transpose_x = (
            bool(args[4])
            if len(args) > 4 and args[4] is not None
            else bool(kwargs.get("transposeX", False))
        )
        fill_mode = (
            args[5]
            if len(args) > 5 and args[5] is not None
            else kwargs.get("fillMode", kwargs.get("fill_mode", "full"))
        )
        cube_math_type = (
            int(args[6])
            if len(args) > 6 and args[6] is not None
            else int(kwargs.get("cubeMathType", kwargs.get("cube_math_type", 0)))
        )
        out_dtype = a.dtype
        a = _apply_cube_type(a, cube_math_type)
        compute_dtype = (
            torch.float32
            if a.dtype in (torch.float16, torch.bfloat16)
            else torch.float64
        )
        a_t = a.to(compute_dtype)
        c_t = c.to(compute_dtype)
        if alpha == 0:
            # aclnn degenerate path (k == 0 or alpha == 0): A @ A^T is the zero
            # matrix, so A must not be read; out = beta * C (zeros when beta == 0).
            out = beta * c_t if beta != 0 else torch.zeros_like(c_t)
        else:
            aat = alpha * _matmul_syrk(a_t, transpose_x)
            if beta != 0:
                out = aat + beta * c_t
            else:
                # cuBLAS contract: beta == 0 -> C is not read, NaN/Inf in C must
                # not propagate; out = alpha * (A @ A^T).
                out = aat
        if fill_mode == "up" or fill_mode == "low":
            # Only the named triangle (incl. the diagonal) is written; the
            # mirrored triangle keeps the original c contents untouched.
            if fill_mode == "up":
                out = torch.triu(out, diagonal=0) + torch.tril(c_t, diagonal=-1)
            else:
                out = torch.tril(out, diagonal=0) + torch.triu(c_t, diagonal=1)
        return [out.to(out_dtype)]
