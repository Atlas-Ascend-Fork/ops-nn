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
GemmSyrk golden spec for TTK (ops-test-kit, kernel pathway).

GemmSyrk: C = alpha * (A @ A^T) + beta * C   (transpose_x = False, a is (m, k))
          C = alpha * (A^T @ A) + beta * C   (transpose_x = True, a is the transposed (k, m) storage)
  - a: (m, k) or (batch, m, k) / (k, m) or (batch, k, m) when transposed, fp16/bf16, ND
  - c: (m, m) or (batch, m, m), symmetric input, in-place input/output

The kernel pathway feeds the golden numpy arrays (bfloat16 arrives as
ml_dtypes.bfloat16, which torch.from_numpy cannot ingest — bridge through the
bit-identical uint16 view). The golden computes in float32 for fp16/bf16 inputs
and in float64 for fp32 inputs, then casts back to the input dtype. Attributes
(alpha, beta, transpose_x, fill_mode) arrive as keyword arguments; op_impl_mode=64
emulates the HF32 cube path by rounding the fp32 A operand before the matmul.
"""

import os
import sys

import numpy
import torch
from ml_dtypes import bfloat16 as ml_bfloat16

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "../../../common/tests/st/arch35")
)
import matmul_golden_util as _util

__spec__ = {"gemm_syrk": "GemmSyrkTestSpec"}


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


def _matmul_syrk(a_t, transpose_x):
    if transpose_x:
        return torch.matmul(a_t.transpose(-1, -2), a_t)
    return torch.matmul(a_t, a_t.transpose(-1, -2))


def gemm_syrk_golden(
    a,
    c,
    alpha=1.0,
    beta=1.0,
    transpose_x=False,
    fill_mode="full",
    op_impl_mode=0,
    **kwargs,
):
    a_np = numpy.asarray(a)
    compute_dtype = (
        torch.float32 if a_np.dtype in (numpy.float16, ml_bfloat16) else torch.float64
    )
    if op_impl_mode == 64 and a_np.dtype == numpy.float32:
        a_np = _util.hf32_truncate_np(a_np)
    a_t = _np_to_torch(a_np).to(compute_dtype)
    c_t = _np_to_torch(c).to(compute_dtype)
    aat = alpha * _matmul_syrk(a_t, transpose_x)
    if beta != 0:
        out = aat + beta * c_t
    else:
        # cuBLAS contract: beta == 0 -> C is not read, NaN/Inf in C must not
        # propagate; out = alpha * (A @ A^T).
        out = aat
    if fill_mode == "up" or fill_mode == "low":
        # Triangle-restricted output (cublas syrk uplo semantics): only the
        # named triangle (incl. the diagonal) is written; the mirrored
        # triangle keeps the original c contents untouched.
        if fill_mode == "up":
            written = torch.triu(out, diagonal=0)
            keep = torch.tril(c_t, diagonal=-1)
        else:
            written = torch.tril(out, diagonal=0)
            keep = torch.triu(c_t, diagonal=1)
        out = written + keep
    out = out.to(_np_to_torch(a).dtype)
    return [_torch_to_np_like(out, a)]


def gemm_syrk_customize_inputs(a, c, **kwargs):
    # The GemmSyrk contract requires c to be a symmetric matrix when
    # fill_mode == "full" (the JI region of the result is written as the
    # transposed mirror of the IJ region). fill_mode "up"/"low" only read and
    # write the named triangle, so the mirror may hold arbitrary data.
    c_t = numpy.asarray(c)
    fill_mode = kwargs.get("fill_mode", "full")
    if fill_mode == "full":
        c_sym = (c_t + numpy.swapaxes(c_t, -1, -2)) / 2
        return (a, numpy.ascontiguousarray(c_sym))
    # Poison the untouched mirror with a distinctive sentinel: any accidental
    # read of the region that fill_mode promises to ignore must surface in
    # the comparison.
    n = c_t.shape[-1]
    if fill_mode == "up":
        mask = numpy.tril(numpy.ones((n, n), dtype=bool), -1)
    else:
        mask = numpy.triu(numpy.ones((n, n), dtype=bool), 1)
    # Vectorized poison (a [..., tril_indices] fancy assignment is orders of
    # magnitude slower for the large network shapes).
    sentinel = numpy.array(999.0, dtype=c_t.dtype)
    c_dirty = numpy.where(mask, sentinel, c_t)
    return (a, numpy.ascontiguousarray(c_dirty))


class GemmSyrkTestSpec:
    golden = gemm_syrk_golden
    customize_inputs = gemm_syrk_customize_inputs
