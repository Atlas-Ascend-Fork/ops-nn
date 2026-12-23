# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import os

import torch
from torch.library import impl

from cann_ops_nn.op_builder import OpBuilder, get_as_library


def _check_is_inplace(is_inplace):
    if not isinstance(is_inplace, bool):
        raise TypeError(
            "is_inplace must be a bool, got %s." % type(is_inplace).__name__
        )


def _validate_mode_params(is_inplace, fill_mode, side):
    _check_is_inplace(is_inplace)
    if is_inplace:
        if fill_mode not in ("up", "low"):
            raise ValueError('fill_mode must be "up" or "low" when is_inplace=True.')
        if side != "left":
            raise ValueError(
                'side only supports "left" when is_inplace=True; "right" is temporarily not supported.'
            )
    else:
        if fill_mode != "full":
            raise ValueError('fill_mode must be "full" when is_inplace=False.')
        if side != "out":
            raise ValueError('side must be "out" when is_inplace=False.')


class GemmSymmOpBuilder(OpBuilder):
    def __init__(self):
        super().__init__("gemm_symm")

    def sources(self) -> list:
        # A source checkout keeps the adapter beside this file. The installed wheel
        # also copies it to the package csrc directory.
        filename = "gemm_symm.cpp"
        here = os.path.dirname(os.path.abspath(__file__))
        candidates = [os.path.join(here, "csrc", filename)]
        parent = here
        for _ in range(6):
            parent = os.path.dirname(parent)
            candidates.append(os.path.join(parent, "csrc", filename))
        for path in candidates:
            if os.path.isfile(path):
                return [path]
        return [self.resolve_source(filename)]

    def schema(self) -> list:
        # gemm_symm is the single external torch op; is_inplace=True routes
        # internally to the inplace aclnn implementation (InplaceGemmSymm).
        return [
            "gemm_symm(Tensor a, Tensor b, Tensor c, *, float alpha=1.0, float beta=1.0, "
            'bool transpose_a=False, bool transpose_b=False, bool is_inplace=True, str fill_mode="up", '
            'str side="left", int cube_math_type=0) -> Tensor'
        ]

    def register_meta(self):
        @impl(get_as_library(), "gemm_symm", "Meta")
        def gemm_symm_meta(
            a,
            b,
            c,
            *,
            alpha=1.0,
            beta=1.0,
            transpose_a=False,
            transpose_b=False,
            is_inplace=True,
            fill_mode="up",
            side="left",
            cube_math_type=0,
        ):
            _validate_mode_params(is_inplace, fill_mode, side)
            if c is None:
                raise ValueError("c is required for gemm_symm.")
            if is_inplace:
                return c
            m = a.size(-1) if transpose_a else a.size(-2)
            out_shape = (a.size(0), m, m) if a.dim() == 3 else (m, m)
            return torch.empty(out_shape, dtype=a.dtype, device="meta")


gemm_symm_builder = GemmSymmOpBuilder()
gemm_symm_builder._ensure_initialized()


@impl(get_as_library(), "gemm_symm", "PrivateUse1")
def _gemm_symm(
    a,
    b,
    c,
    *,
    alpha=1.0,
    beta=1.0,
    transpose_a=False,
    transpose_b=False,
    is_inplace=True,
    fill_mode="up",
    side="left",
    cube_math_type=0,
):
    _validate_mode_params(is_inplace, fill_mode, side)
    if c is None:
        raise ValueError("c is required for gemm_symm.")
    op_module = gemm_symm_builder.load()
    return op_module.gemm_symm(
        a,
        b,
        c,
        alpha,
        beta,
        transpose_a,
        transpose_b,
        is_inplace,
        fill_mode,
        side,
        cube_math_type,
    )


def gemm_symm(
    a,
    b,
    c,
    *,
    alpha=1.0,
    beta=1.0,
    transpose_a=False,
    transpose_b=False,
    is_inplace=True,
    fill_mode="up",
    side="left",
    cube_math_type=0,
):
    """GemmSymm on NPU.

    is_inplace=True (default) is input-symmetric in-place mode (requires c) and
    writes the result back into c (returning c); is_inplace=False is
    output-symmetric (non-inplace) mode and returns a new output tensor. Both
    modes share this single torch op and route internally to the matching aclnn
    implementation.

    The default fill_mode="up" and side="left" target inplace mode; non-inplace
    mode must explicitly pass is_inplace=False, fill_mode="full" and side="out".
    """
    _validate_mode_params(is_inplace, fill_mode, side)
    if c is None:
        raise ValueError("c is required for gemm_symm.")
    return torch.ops.cann_ops_nn.gemm_symm(
        a,
        b,
        c,
        alpha=alpha,
        beta=beta,
        transpose_a=transpose_a,
        transpose_b=transpose_b,
        is_inplace=is_inplace,
        fill_mode=fill_mode,
        side=side,
        cube_math_type=cube_math_type,
    )


gemm_symm._cann_ops_nn_public_entry_ = True
