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
InplaceGemmSymm golden spec for TTK (ops-test-kit, kernel pathway).

Inplace GEMM (cublas symm side="left" writable-C form):

  Y = alpha * (A_sym @ B) + beta * C

  a: only the fill_mode triangle (incl. the diagonal) carries valid data; the
     mirror region is arbitrary and is never read.
  b: (m, n) or (batch, m, n), dense; when transpose_b is true, stored as
     (n, m) or (batch, n, m) and interpreted as transposed (m, n).
  c: (m, n) or (batch, m, n), beta addend; the op writes its result back into
     c (inplace), so y aliases c.
  y: (m, n) or (batch, m, n), dense output.

bfloat16 arrives from numpy as ml_dtypes.bfloat16, which torch.from_numpy
cannot ingest, so we bridge through the bit-identical uint16 view. The golden
computes in float32 (matching the fp32 accumulator of the kernel) and casts
back to the input dtype. Attributes (alpha, beta, side, fill_mode,
transpose_b) arrive as keyword arguments.
"""

import numpy
import torch
from ml_dtypes import bfloat16 as ml_bfloat16

__spec__ = {"inplace_gemm_symm": "InplaceGemmSymmTestSpec"}


def _np_to_torch(x):
    x = numpy.ascontiguousarray(x)
    if x.dtype == ml_bfloat16:
        # ml_dtypes.bfloat16 is bit-identical to torch.bfloat16 (2 bytes).
        return torch.from_numpy(x.view(numpy.uint16)).view(torch.bfloat16)
    return torch.from_numpy(x)


def _torch_to_np_like(t, ref):
    ref_np = numpy.asarray(ref)
    if ref_np.dtype == ml_bfloat16:
        return t.contiguous().view(torch.uint16).numpy().view(ml_bfloat16)
    return t.numpy()


def _symmetrize(a_t, fill_mode):
    # Rebuild the full symmetric matrix from the valid triangle (incl. the
    # diagonal); the mirror region is never read by the op.
    if fill_mode == "up":
        tri = torch.triu(a_t, diagonal=0)
        return (
            tri
            + tri.transpose(-1, -2)
            - torch.diag_embed(torch.diagonal(a_t, dim1=-2, dim2=-1))
        )
    tri = torch.tril(a_t, diagonal=0)
    return (
        tri
        + tri.transpose(-1, -2)
        - torch.diag_embed(torch.diagonal(a_t, dim1=-2, dim2=-1))
    )


def inplace_gemm_symm_golden(
    a,
    b,
    c,
    alpha=1.0,
    beta=1.0,
    side="left",
    fill_mode="up",
    transpose_b=False,
    transpose_a=False,
    **kwargs,
):
    alpha = float(alpha)
    beta = float(beta)
    if side != "left":
        raise ValueError(
            'side only supports "left"; "right" is temporarily not supported, got %r'
            % (side,)
        )
    dtype = _np_to_torch(a).dtype
    c_t = None if c is None else _np_to_torch(c).float()
    if alpha == 0.0:
        # Short-circuit contract: alpha == 0 skips A_sym @ B and must not read
        # a/b; output is beta * C (zeros when beta == 0, without reading c).
        if beta != 0.0 and c_t is not None:
            out = beta * c_t
        elif c_t is not None:
            out = torch.zeros_like(c_t)
        else:
            out = torch.zeros((), dtype=torch.float32)
    else:
        a_t = _np_to_torch(a).float()
        b_t = _np_to_torch(b).float()
        if transpose_b:
            b_t = b_t.transpose(-1, -2)
        a_used = _symmetrize(a_t, fill_mode)
        out = alpha * torch.matmul(a_used, b_t)
        if beta != 0.0 and c_t is not None:
            out = out + beta * c_t
    out = out.to(dtype)
    return [_torch_to_np_like(out, a)]


def inplace_gemm_symm_customize_inputs(a, b, c, **kwargs):
    a_t = numpy.asarray(a)
    fill_mode = kwargs.get("fill_mode", "up")
    alpha = float(kwargs.get("alpha", 1.0))
    if alpha == 0.0:
        # The alpha == 0 path must not read a or b; poison both so any
        # accidental read surfaces in the comparison.
        a_dirty = numpy.full_like(a_t, 999.0)
        b_dirty = numpy.full_like(numpy.asarray(b), 999.0)
        return (numpy.ascontiguousarray(a_dirty), numpy.ascontiguousarray(b_dirty), c)
    a_dirty = a_t.copy()
    n = a_dirty.shape[-1]
    if fill_mode == "up":
        rows, cols = numpy.tril_indices(n, -1)
    else:
        rows, cols = numpy.triu_indices(n, 1)
    a_dirty[..., rows, cols] = 999.0
    return (numpy.ascontiguousarray(a_dirty), b, c)


class InplaceGemmSymmTestSpec:
    golden = inplace_gemm_symm_golden
    customize_inputs = inplace_gemm_symm_customize_inputs
