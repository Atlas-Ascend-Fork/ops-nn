# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""
GemmSymm golden spec for TTK aclnn path (ops-test-kit, aclnnGemmSymm C API direct invoke).

aclnnGemmSymmGetWorkspaceSize(a, b, c, y, alphaOptional, betaOptional,
                              transposeA, transposeB, isInplace, fillMode,
                              side, cubeMathType, ws, exec):
    - isInplace=true (inplace mode): C_out = alpha * (A_sym @ B) + beta * C,
      written back into c in place; y must be nullptr. Only the fillMode
      triangle (including the diagonal) of a is read; side must be "left".
    - isInplace=false (non-inplace mode): Y = alpha * (A @ B) + beta * C,
      with the caller guaranteeing A @ B is symmetric.

TTK aclnn calling convention (AclnnParamPlan.build_args):
    - customize_inputs / golden receive parameters POSITIONALLY in C header
      order: (a, b, c, y, alphaOptional, betaOptional, transposeA,
      transposeB, isInplace, fillMode, side, cubeMathType).
    - Tensors arrive as torch.Tensor; non-tensor params come from CSV attributes.
    - customize_inputs modifies tensors in place and returns nothing.
    - golden returns a list of output tensors.

The golden is computed in float32 (matching the kernel's fp32 accumulator) and
cast back to the input dtype.
"""

import torch

__spec__ = {"aclnnGemmSymm": "AclnnGemmSymmTestSpec"}


def _scalar(v, default):
    if v is None:
        return default
    if hasattr(v, "item"):
        return float(v.item())
    return float(v)


def _is_inplace(v):
    return True if v is None else bool(v)


def _symmetrize(a_t, fill_mode):
    # Rebuild the full symmetric matrix by selecting the valid triangle (incl.
    # the diagonal); the mirror region is never read by the op.
    m = a_t.shape[-1]
    mask = torch.ones((m, m), dtype=torch.bool, device=a_t.device)
    mask = (
        torch.triu(mask, diagonal=0)
        if fill_mode == "up"
        else torch.tril(mask, diagonal=0)
    )
    return torch.where(mask, a_t, a_t.transpose(-1, -2))


def _customize_full_inputs(a, b, c, transpose_a, transpose_b, beta):
    a_l = a.transpose(-1, -2) if transpose_a else a
    b_l = a_l.transpose(-1, -2).contiguous()
    b_src = b_l.transpose(-1, -2).contiguous() if transpose_b else b_l
    b.copy_(b_src.to(b.dtype))
    if c is not None and beta != 0.0:
        c_f = c.float()
        c.copy_(((c_f + c_f.transpose(-1, -2)) * 0.5).to(c.dtype))


class AclnnGemmSymmTestSpec:
    @staticmethod
    def customize_inputs(
        a,
        b,
        c,
        y=None,
        alphaOptional=None,
        betaOptional=None,
        transposeA=False,
        transposeB=False,
        isInplace=None,
        fillMode=None,
        side=None,
        cubeMathType=0,
        **kwargs,
    ):
        if _is_inplace(isInplace):
            return
        beta = _scalar(betaOptional, 1.0)
        _customize_full_inputs(a, b, c, bool(transposeA), bool(transposeB), beta)

    @staticmethod
    def golden(
        a,
        b,
        c,
        y=None,
        alphaOptional=None,
        betaOptional=None,
        transposeA=False,
        transposeB=False,
        isInplace=None,
        fillMode=None,
        side=None,
        cubeMathType=0,
        **kwargs,
    ):
        alpha = _scalar(alphaOptional, 1.0)
        beta = _scalar(betaOptional, 1.0)
        if not _is_inplace(isInplace):
            a_t = a.float()
            b_t = b.float()
            if transposeA:
                a_t = a_t.transpose(-1, -2)
            if transposeB:
                b_t = b_t.transpose(-1, -2)
            out_shape = a_t.shape[:-1] + (b_t.shape[-1],)
            if alpha == 0.0:
                out = torch.zeros(out_shape, dtype=torch.float32)
            else:
                out = alpha * torch.matmul(a_t, b_t)
            if c is not None and beta != 0.0:
                out = out + beta * c.float()
            return [out.to(a.dtype)]

        side_s = "left" if side is None else str(side)
        if side_s != "left":
            raise ValueError(
                'side only supports "left"; "right" is temporarily not supported, got %r'
                % (side_s,)
            )
        fill = "up" if fillMode is None else str(fillMode)
        if fill not in ("up", "low"):
            raise ValueError(
                'fillMode must be "up" or "low" when isInplace is true, got %r'
                % (fill,)
            )
        if c is None:
            raise ValueError("c is required when isInplace is true")
        a_t = a.float()
        b_t = b.float()
        if transposeB:
            b_t = b_t.transpose(-1, -2)
        out_shape = a_t.shape[:-1] + (b_t.shape[-1],)
        if alpha == 0.0:
            if beta != 0.0:
                out = beta * c.float()
            else:
                out = torch.zeros(out_shape, dtype=torch.float32)
        else:
            out = alpha * torch.matmul(_symmetrize(a_t, fill), b_t)
            if beta != 0.0:
                out = out + beta * c.float()
        return [out.to(a.dtype)]
