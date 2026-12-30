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
GemmSymm golden spec for TTK E2E path (ops-test-kit, torch direct invoke).

api_name: torch.ops.cann_ops_nn.gemm_symm (cann_ops_nn torch extension).

    - is_inplace=True (default, inplace mode):
      C_out = alpha * (A_sym @ B) + beta * C, written back into c in place and
      returning c itself. Only the fill_mode triangle (including the diagonal)
      of a is read; side must be "left".
    - is_inplace=False (non-inplace mode):
      Y = alpha * (A @ B) + beta * C, with the caller guaranteeing A @ B is
      symmetric.

TTK e2e calling convention (ParamPlan.build_args):
    - customize_inputs / golden receive (a, b, c) positionally; the remaining
      attributes (alpha, beta, transpose_a, transpose_b, is_inplace, fill_mode,
      side, cube_math_type) arrive as kwargs from CSV attributes.
    - Tensors arrive as CPU torch.Tensor.
    - customize_inputs modifies tensors in place and returns nothing.
    - golden returns a list of output tensors.

The golden is computed in float32 (matching the kernel's fp32 accumulator) and
cast back to the input dtype.
"""

import torch

__spec__ = {"torch.ops.cann_ops_nn.gemm_symm": "E2eGemmSymmTestSpec"}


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


class E2eGemmSymmTestSpec:
    @staticmethod
    def customize_inputs(a, b, c, **kwargs):
        is_inplace = _is_inplace(kwargs.get("is_inplace", True))
        if is_inplace:
            return
        beta = _scalar(kwargs.get("beta", 1.0), 1.0)
        _customize_full_inputs(
            a,
            b,
            c,
            bool(kwargs.get("transpose_a", False)),
            bool(kwargs.get("transpose_b", False)),
            beta,
        )

    @staticmethod
    def golden(
        a,
        b,
        c,
        alpha=1.0,
        beta=1.0,
        transpose_a=False,
        transpose_b=False,
        is_inplace=True,
        fill_mode="up",
        side="left",
        cube_math_type=0,
        **kwargs,
    ):
        alpha = _scalar(alpha, 1.0)
        beta = _scalar(beta, 1.0)
        if not _is_inplace(is_inplace):
            a_t = a.float()
            b_t = b.float()
            if transpose_a:
                a_t = a_t.transpose(-1, -2)
            if transpose_b:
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
        fill = "up" if fill_mode is None else str(fill_mode)
        if fill not in ("up", "low"):
            raise ValueError(
                'fill_mode must be "up" or "low" when is_inplace is true, got %r'
                % (fill,)
            )
        if c is None:
            raise ValueError("c is required when is_inplace is true")
        a_t = a.float()
        b_t = b.float()
        if transpose_b:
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
