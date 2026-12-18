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
"""ACLNN golden specs backed by MatMulV3.

The addmm golden mirrors the host-side graph selection of aclnnAddmm: bias
fusion, scaled fusion, and 16-in-32-out retain the FP32 accumulator. The
decomposed path rounds the matrix product before applying the coefficients.

Naming rules: variables reuse the API parameter names (self/mat1/mat2/out/
cubeMathType) wherever applicable; numpy arrays carry the _np suffix; dtype
variables use the full _dtype suffix; booleans use is_/enable_ prefixes;
host-side semantic names are used for intermediate results (matmul_result,
bias_term, add_result).
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "../../../common/tests/st/arch35")
)

import matmul_golden_util as _util
import mmv3_kernel_golden as _kernel

_OP_IMPL_HF32 = 0x40
_CUBE_MATH_FP32_DOWN = 1
_CUBE_MATH_USE_FP16 = 2
_CUBE_MATH_USE_HF32 = 3
_CUBE_MATH_USE_FP32_ADD = 4


def _apply_cube_type(x1, x2, cubeMathType):
    """USE_FP16: fp32 inputs are truncated to fp16 before the mm."""
    if cubeMathType is None or int(cubeMathType) != _CUBE_MATH_USE_FP16:
        return x1, x2
    if x1 is not None and x1.dtype == np.float32:
        x1 = x1.astype(np.float16)
    if x2 is not None and x2.dtype == np.float32:
        x2 = x2.astype(np.float16)
    return x1, x2


def _kernel_bmm(x1, x2, *, cubeMathType, out_dtype, **kwargs):
    """Run the kernel-level mm golden; HF32 impl mode for cmt in {1, 3}."""
    kernel_kwargs = dict(kwargs)
    kernel_kwargs["output_dtypes"] = [out_dtype] if out_dtype else None
    cube_math_type = 0 if cubeMathType is None else int(cubeMathType)
    op_impl_mode = (
        _OP_IMPL_HF32
        if cube_math_type in (_CUBE_MATH_FP32_DOWN, _CUBE_MATH_USE_HF32)
        else 0
    )
    return _kernel.MatMulV3TestSpec.golden(
        x1,
        x2,
        bias=None,
        transpose_x1=False,
        transpose_x2=False,
        opImplMode=op_impl_mode,
        **kernel_kwargs,
    )[0]


class AclnnMatmulTestSpec:
    compare = _util.isclose_compare

    @staticmethod
    def golden(self, mat2, out=None, cubeMathType=0, **kwargs):
        self_np, mat2_np = _util.to_numpy(self, mat2)
        self_np, mat2_np = _apply_cube_type(self_np, mat2_np, cubeMathType)
        return _kernel_bmm(
            self_np,
            mat2_np,
            cubeMathType=cubeMathType,
            out_dtype=_util.dtype_to_str(out if out is not None else self.dtype),
            **kwargs,
        )


class AclnnMatmulWeightNzTestSpec(AclnnMatmulTestSpec):
    """aclnnMatmulWeightNz: mat2 为 NZ（tensor index 1），先解码为 ND 再计算。"""

    @staticmethod
    def customize_inputs(self, mat2, out=None, cubeMathType=0, **kwargs):
        """aclnn 输入定制：NZ mat2 规范化（in-place 覆写 storage）。"""
        _util.prepare_nz_input(mat2, kwargs.get("tensor_formats", ()), 1)

    @staticmethod
    def golden(self, mat2, out=None, cubeMathType=0, **kwargs):
        mat2 = _util.nz_input_to_nd(mat2, kwargs.get("tensor_formats", ()), 1)
        return AclnnMatmulTestSpec.golden(
            self, mat2, out=out, cubeMathType=cubeMathType, **kwargs
        )


class AclnnMmTestSpec(AclnnMatmulTestSpec):
    """aclnnMm shares the plain mm semantics."""


def _is_3510_series(kwargs):
    """3510系列平台判定，对齐C++ IsNpuArch3510Series: 3510=Ascend950, 920x=Ascend960DT/PR。"""
    return str(kwargs.get("short_soc_version") or "").startswith(
        ("Ascend950", "Ascend960DT", "Ascend960PR")
    )


def _is_contiguous(t):
    """torch/numpy 通用的 C 序连续判定（对齐 op::IsContiguous）。

    注意必须用 torch 原参判定：to_numpy 内部 .contiguous() 强制连续化会抹掉
    strides，numpy 侧布局信息已丢失。"""
    if hasattr(t, "is_contiguous"):
        return t.is_contiguous()
    return bool(t.flags["C_CONTIGUOUS"])


def _is_std_transpose_last2(t):
    """镜像 Ops::NN::IsTransposeLastTwoDims(matmul_util.cpp)：仅识别"标准末两维
    转置"——内轴交换(strides[dim2]==1 且 strides[dim1]==shape[dim2])且所有 batch
    维 stride 按转置布局逐层连乘完全连续；1x1 退化不算。strides 为元素单位
    (torch .stride()/aclTensor GetViewStrides 同单位)。"""
    shape = tuple(t.shape)
    ndim = len(shape)
    if ndim < 2 or ndim > 6:
        return False
    if hasattr(t, "stride"):  # torch: 元素单位
        strides = t.stride()
    else:  # numpy: 字节单位, 换算为元素单位
        itemsize = t.dtype.itemsize
        strides = tuple(s // itemsize for s in t.strides)
    dim1, dim2 = ndim - 1, ndim - 2
    if strides[dim2] == 1 and strides[dim1] == shape[dim2]:
        tmp = shape[dim1] * shape[dim2]
        for batch_dim in range(ndim - 3, -1, -1):
            if strides[batch_dim] != tmp:
                return False
            tmp *= shape[batch_dim]
        if shape[dim1] == 1 and shape[dim2] == 1:
            return False
        return True
    return False


def _fmm_add_supported(
    self, mat1, mat2, out, alpha, beta, cubeMathType, kwargs, *, scale_add=False
):
    """Check 2D add/scale_add dtype, shape, format and layout before the CPU golden selects its rounding."""
    if not _is_3510_series(kwargs):
        return False
    if not scale_add and (alpha != 1.0 or beta != 1.0):
        return False
    if mat1.ndim != 2 or mat2.ndim != 2 or self.ndim != 2:
        return False
    m_dim, n_dim = mat1.shape[0], mat2.shape[1]
    if tuple(self.shape) != (m_dim, n_dim):
        return False
    if mat1.shape[1] == 0 or mat2.shape[0] == 0:
        return False
    dtype_str = _util.dtype_to_str(mat1.dtype)
    if scale_add and (
        min(m_dim, n_dim) <= 0
        or mat1.shape[1] != mat2.shape[0]
        or (out is not None and out.shape != self.shape)
    ):
        return False
    if dtype_str not in ("float16", "bfloat16", "float32"):
        return False
    if (
        _util.dtype_to_str(mat2.dtype) != dtype_str
        or _util.dtype_to_str(self.dtype) != dtype_str
    ):
        return False
    out_dtype_str = (
        _util.dtype_to_str(out.dtype)
        if out is not None
        else _util.dtype_to_str(self.dtype)
    )
    if out_dtype_str != dtype_str:
        return False
    cube_math_type = 0 if cubeMathType is None else int(cubeMathType)
    if dtype_str == "float32" and (scale_add or cube_math_type != _CUBE_MATH_USE_HF32):
        return False
    fmts = kwargs.get("tensor_formats") or ()
    if scale_add and "FRACTAL_NZ" in fmts:
        return False
    if not scale_add and any(f not in (None, "", "ND") for f in fmts[:3]):
        return False
    # 输入布局: 仅接受连续或标准末两维转置(ContiguousAndCast 零拷贝),
    # 其余非连续布局回退默认拼接路径
    if not (
        (_is_contiguous(mat1) or _is_std_transpose_last2(mat1))
        and (_is_contiguous(mat2) or _is_std_transpose_last2(mat2))
    ):
        return False
    return True


class AclnnAddmmTestSpec:
    tolerance = _util.STORAGE_DTYPE_TOLERANCE
    compare = _util.isclose_compare

    @staticmethod
    def _upper_dtype(mat1_dtype, mat2_dtype, cube_math_type):
        """Upper dtype of the mm op (host MatMulRule promote table)."""
        if cube_math_type == _CUBE_MATH_USE_FP16:
            return np.float16
        if mat1_dtype == np.float32 or mat2_dtype == np.float32:
            return np.float32
        if mat1_dtype == _util.np_bfloat16 and mat2_dtype == _util.np_bfloat16:
            return _util.np_bfloat16
        if mat1_dtype == np.float16 and mat2_dtype == np.float16:
            return np.float16
        return np.float32

    @staticmethod
    def _need_fp32_out(mat1_dtype, mat2_dtype, out_dtype, cube_math_type):
        """Mirrors NeedEnableFp32Output for the fused (bias-free) mm."""
        both_inputs_low_precision = (
            mat1_dtype == np.float16 and mat2_dtype == np.float16
        ) or (mat1_dtype == _util.np_bfloat16 and mat2_dtype == _util.np_bfloat16)
        return both_inputs_low_precision and (
            out_dtype == "float32" or cube_math_type == _CUBE_MATH_USE_FP32_ADD
        )

    @staticmethod
    def _bias_can_fold(bias_np, mat1_dtype, mat2_cols, alpha, beta):
        """Mirrors NeedToConvertBias/CheckDtypeSupportBias (no split-K on 3510)."""
        if alpha != 1 or beta != 1:
            return False
        is_bias_vector = bias_np.ndim == 1 and bias_np.shape[0] == mat2_cols
        is_bias_row = (
            bias_np.ndim == 2
            and bias_np.shape[0] == 1
            and bias_np.shape[1] == mat2_cols
        )
        if not (is_bias_vector or is_bias_row):
            return False
        if mat1_dtype == _util.np_bfloat16:
            return bias_np.dtype in (_util.np_bfloat16, np.float32)
        return bias_np.dtype in (mat1_dtype, np.float32)

    @staticmethod
    def golden(
        self, mat1, mat2, beta=1.0, alpha=1.0, out=None, cubeMathType=0, **kwargs
    ):
        self_np, mat1_np, mat2_np = _util.to_numpy(self, mat1, mat2)
        mat1_dtype, mat2_dtype = mat1_np.dtype, mat2_np.dtype
        mat1_np, mat2_np = _apply_cube_type(mat1_np, mat2_np, cubeMathType)
        cube_math_type = 0 if cubeMathType is None else int(cubeMathType)
        out_dtype = _util.dtype_to_str(out if out is not None else self.dtype)
        alpha, beta = np.float32(alpha), np.float32(beta)
        is_3510 = _is_3510_series(kwargs)
        mat1_np, mat2_np, kernel_math_type = _util.prepare_scaled_cube_inputs(
            mat1_np, mat2_np, cubeMathType, alpha, beta, is_3510
        )

        if alpha == 0 and beta == 0:
            return np.zeros(
                (*mat1_np.shape[:-1], mat2_np.shape[-1]),
                dtype=_util.dtype_to_np(out_dtype),
            )
        if alpha == 0 or (is_3510 and mat1_np.shape[-1] == 0):
            # alpha == 0: output is beta * self broadcast to the mm shape
            bias_term = self_np
            if beta != 1:
                bias_term = (bias_term.astype(np.float32) * np.float32(beta)).astype(
                    bias_term.dtype
                )
            matmul_shape = (mat1_np.shape[-2], mat2_np.shape[-1])
            bias_term = np.broadcast_to(bias_term, matmul_shape)
            return (
                _util.cast_output_dtype(bias_term, out_dtype)
                if out_dtype
                else bias_term
            )

        # NeedToConvertBias selects the Cube bias before either fused epilogue.
        # It compares the FP32 multipliers to one and passes neither multiplier to MM.
        if AclnnAddmmTestSpec._bias_can_fold(
            self_np, mat1_dtype, mat2_np.shape[-1], alpha, beta
        ):
            matmul_result = _kernel_bmm(
                mat1_np,
                mat2_np,
                cubeMathType=kernel_math_type,
                out_dtype=None,
                **kwargs,
            )
            return _util.cast_output_dtype(
                matmul_result.astype(np.float32) + self_np.astype(np.float32), out_dtype
            )

        # 950 fmm(add) 单 kernel 路由。epilogue 精度域：
        #   M>1 且 cmt!=4 -> mm acc 先 round 到 out dtype 再融合（高性能模式）
        #   M==1（退化 tiling 模板）或 cmt==4（fp16/bf16 高精度模式，
        #     innerPrecise=HIGH_PRECISION）-> mm 保持 fp32 累加精度直通融合
        # α/β 不缩放（设备直调链无缩放参数）。
        if _fmm_add_supported(self, mat1, mat2, out, alpha, beta, cubeMathType, kwargs):
            mm_passthrough = (
                mat1.shape[0] == 1 or cube_math_type == _CUBE_MATH_USE_FP32_ADD
            )
            matmul_result = _kernel_bmm(
                mat1_np,
                mat2_np,
                cubeMathType=kernel_math_type,
                out_dtype=None if mm_passthrough else out_dtype,
                **kwargs,
            )
            add_result = matmul_result.astype(np.float32) + self_np.astype(np.float32)
            return (
                _util.cast_output_dtype(add_result, out_dtype)
                if out_dtype
                else add_result
            )

        if beta != 0 and _fmm_add_supported(
            self, mat1, mat2, out, alpha, beta, cubeMathType, kwargs, scale_add=True
        ):
            return _util.scale_add(mat1_np, mat2_np, self_np, alpha, beta)

        matmul_result = _kernel_bmm(
            mat1_np, mat2_np, cubeMathType=kernel_math_type, out_dtype=None, **kwargs
        )
        enable_fp32_out = AclnnAddmmTestSpec._need_fp32_out(
            mat1_dtype, mat2_dtype, out_dtype, cube_math_type
        )
        matmul_out_dtype = (
            np.float32
            if enable_fp32_out
            else AclnnAddmmTestSpec._upper_dtype(mat1_dtype, mat2_dtype, cube_math_type)
        )

        if beta == 0:
            # beta == 0: output is alpha * mm, rounded once to the mm dtype
            matmul_out = matmul_result.astype(matmul_out_dtype)
            if alpha != 1:
                matmul_out = (matmul_out.astype(np.float32) * np.float32(alpha)).astype(
                    matmul_out.dtype
                )
            return (
                _util.cast_output_dtype(matmul_out, out_dtype)
                if out_dtype
                else matmul_out
            )

        if enable_fp32_out:
            matmul_term = matmul_result.astype(np.float32)
            bias_term = self_np.astype(np.float32)
            if is_3510:
                matmul_term *= np.float32(alpha)
                bias_term *= np.float32(beta)
            return _util.cast_output_dtype(matmul_term + bias_term, out_dtype)

        # 拼接路径：mm round 到 upper dtype 后，与 β·self 在 fp32 域融合
        # （Axpy/Add 为融合算子：单 pass、单次 round），单次截回 out dtype。
        matmul_out = matmul_result.astype(matmul_out_dtype)
        bias_term = self_np
        if beta != 1:
            bias_term = (bias_term.astype(np.float32) * np.float32(beta)).astype(
                bias_term.dtype
            )
        combined_fp32 = matmul_out.astype(np.float32) * np.float32(
            alpha
        ) + bias_term.astype(np.float32)
        return (
            _util.cast_output_dtype(combined_fp32, out_dtype)
            if out_dtype
            else combined_fp32
        )


class AclnnAddmmWeightNzTestSpec(AclnnAddmmTestSpec):
    """aclnnAddmmWeightNz: mat2 为 NZ（tensor index 2），先解码为 ND 再计算。"""

    @staticmethod
    def customize_inputs(
        self, mat1, mat2, beta=1.0, alpha=1.0, out=None, cubeMathType=0, **kwargs
    ):
        """aclnn 输入定制：NZ mat2 规范化（in-place 覆写 storage）。"""
        _util.prepare_nz_input(mat2, kwargs.get("tensor_formats", ()), 2)

    @staticmethod
    def golden(
        self, mat1, mat2, beta=1.0, alpha=1.0, out=None, cubeMathType=0, **kwargs
    ):
        mat2 = _util.nz_input_to_nd(mat2, kwargs.get("tensor_formats", ()), 2)
        return AclnnAddmmTestSpec.golden(
            self,
            mat1,
            mat2,
            beta=beta,
            alpha=alpha,
            out=out,
            cubeMathType=cubeMathType,
            **kwargs,
        )


class AclnnInplaceAddmmTestSpec(AclnnAddmmTestSpec):
    @staticmethod
    def golden(selfRef, mat1, mat2, beta=1.0, alpha=1.0, cubeMathType=0, **kwargs):
        # selfRef is both the bias and the output; no separate out tensor
        return AclnnAddmmTestSpec.golden(
            selfRef,
            mat1,
            mat2,
            beta=beta,
            alpha=alpha,
            out=None,
            cubeMathType=cubeMathType,
            **kwargs,
        )


__spec__ = {
    "aclnnAddmm": "AclnnAddmmTestSpec",
    "aclnnAddmmWeightNz": "AclnnAddmmWeightNzTestSpec",
    "aclnnInplaceAddmm": "AclnnInplaceAddmmTestSpec",
    "aclnnMatmul": "AclnnMatmulTestSpec",
    "aclnnMatmulWeightNz": "AclnnMatmulWeightNzTestSpec",
    "aclnnMm": "AclnnMmTestSpec",
}
