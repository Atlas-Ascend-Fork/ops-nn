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
"""quant_batch_matmul_v3 golden 实现。

本模块按调用层次组织：
- kernel 路径：QuantBatchMatmulV3TestSpec，直接调用 qbmmv3_kernel_compute 做核心计算。
- aclnn 路径：AclnnQuantMatmulV3/V4/WeightNz TestSpec，统一经 _kernel_qbmm 调用
  qbmmv3_kernel_compute。
- e2e 路径：TorchNpuQuantMatmulTestSpec（torch_npu.npu_quant_matmul），委托
  _kernel_qbmm 计算。
- ScaleNZ 布局辅助：is_nz / scale_nz_to_nd / storage_view / full_storage /
  aclnn_mx_nz_to_nd，负责 WeightNz 与 MX scale 的 NZ→ND 转换。

三条路径共享 qbmmv3_kernel_compute。
"""

import ast
import os
import sys

import numpy as np
import torch


# ============================================================================
# matmul common test utilities
# ============================================================================

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../../../common/tests/st/arch35"
    ),
)
import matmul_golden_util as _util
from matmul_quant_util import _extract_group_size_fields


# Decode byte-sized formats once using the same casts as NumPy's dtype loops.
_QUANTIZED_BYTES = np.arange(256, dtype=np.uint8)
_FP32_LUTS = {
    np.dtype(dtype): _QUANTIZED_BYTES.view(dtype).astype(np.float32)
    for dtype in (
        _util.np_fp8_e4m3,
        _util.np_fp8_e5m2,
        _util.np_fp4_e2m1,
        _util.np_fp4_e1m2,
    )
}


def _operand_to_fp32(operand):
    lut = _FP32_LUTS.get(operand.dtype)
    if lut is not None:
        return lut[operand.view(np.uint8)]
    return operand.astype(np.float32, copy=False)


def _fast_int_matmul(x1, x2):
    """Use exact floating-point GEMM for INT4/INT8 dot products within range."""
    k = x1.shape[-1]
    # Each product is at most 2**14 in magnitude. All FP32 partial sums
    # are exact up to 2**24, and FP64 is exact throughout the INT32 range.
    if k < (1 << 17):
        dtype = np.float32 if k <= 1024 else np.float64
        return (np.asarray(x1, dtype=dtype) @ np.asarray(x2, dtype=dtype)).astype(
            np.int32
        )

    # Retain INT32 wraparound when the dot product can overflow.
    a = np.ascontiguousarray(x1, dtype=np.int32)
    b = np.ascontiguousarray(x2, dtype=np.int32)
    return torch.matmul(torch.from_numpy(a), torch.from_numpy(b)).numpy()


# ============================================================================
# V3 quantization input dtype constants
# ============================================================================


# PerBlock 模式支持的输入 dtype（FP8/HIF8，不含 FP4）
PERBLOCK_INPUT_DTYPE = ("float8_e4m3fn", "float8_e5m2", "hifloat8")
# MX (G-G) 模式支持的输入 dtype（FP4/FP8，不含 HIF8）
MX_INPUT_DTYPE = ("float4_e2m1", "float4_e1m2", "float8_e4m3fn", "float8_e5m2")
# 整数量化输入 dtype（走 integer cube + fixpipe 流水线）
INT_QUANT_INPUT_DTYPE = ("int8", "int4")
# 触发 epilogue 后加的浮点 bias dtype
FLOAT_BIAS_DTYPE = ("float32", "bfloat16", "float16")
HIF4_SCALE_DTYPE = "hifloat4_scale"
HIF4_GROUP_SIZE = 64
# torch_npu custom dtype values are the ACL dtype values plus 256.
_TORCH_HIF4 = 298
_TORCH_HIF4_SCALE = 299


# ============================================================================
# ScaleNZ layout helpers
# ============================================================================


def is_nz(formats, index):
    return bool(
        formats and len(formats) > index and formats[index] in ("NZ", "FRACTAL_NZ")
    )


def scale_nz_to_nd(data, logical_shape):
    """Decode (..., N1, Kg, 16, 2), preserving the canonical Kg/N order."""
    shape = tuple(logical_shape)
    if len(shape) < 3 or shape[-1] != 2:
        raise ValueError(f"ScaleNZ logical shape must end in (Kg, N, 2): {shape}")
    kg, n, _ = shape[-3:]
    storage_shape = shape[:-3] + ((n + 15) // 16, kg, 16, 2)
    if data.shape != storage_shape:
        raise ValueError(
            f"ScaleNZ storage shape {data.shape}, expected {storage_shape}"
        )
    values = data.swapaxes(-4, -3).reshape(shape[:-3] + (kg, storage_shape[-4] * 16, 2))
    return np.ascontiguousarray(values[..., :n, :])


def storage_view(tensor):
    """Return a writable flat view of the backing storage, on its original device."""
    if isinstance(tensor, torch.Tensor):
        count = tensor.untyped_storage().nbytes() // tensor.element_size()
        return torch.empty(0, dtype=tensor.dtype, device=tensor.device).set_(
            tensor.untyped_storage(), 0, (count,), (1,)
        )
    base = tensor
    while getattr(base, "base", None) is not None:
        base = base.base
    array = np.asarray(base)
    flat = array.ravel(order="K")
    if array.size and not np.shares_memory(flat, tensor):
        raise ValueError(
            "NZ storage must have a writable contiguous backing allocation"
        )
    return flat


def full_storage(tensor):
    """Read the full storage on CPU; the returned array may be a copy."""
    return _util.to_numpy(storage_view(tensor))[0]


def aclnn_mx_nz_to_nd(tensor, *, scale=False, declared_dtype=None):
    """Decode MX/HIF4 WeightNZ or MX ScaleNZ from the backing storage."""
    shape = tuple(tensor.shape)
    dtype = _util.dtype_to_str(declared_dtype or tensor.dtype)
    if scale:
        if dtype != "float8_e8m0":
            raise ValueError(f"MX ScaleNZ requires E8M0, got {dtype}")
        physical = shape[:-3] + ((shape[-2] + 15) // 16, shape[-3], 16, 2)
        return scale_nz_to_nd(full_storage(tensor).reshape(physical), shape)
    c0_by_dtype = {
        "float4_e2m1": 64,
        "float4_e1m2": 64,
        "hifloat4": 32 if tensor.dtype in (np.uint8, torch.uint8) else 64,
        "float8_e4m3fn": 32,
        "float8_e5m2": 32,
    }
    if dtype not in c0_by_dtype:
        raise ValueError(f"WeightNZ helper does not support {dtype}")
    c0 = c0_by_dtype[dtype]
    physical = shape[:-2] + ((shape[-1] + c0 - 1) // c0, (shape[-2] + 15) // 16, 16, c0)
    return _util.nz_to_nd(full_storage(tensor).reshape(physical), shape)


# ============================================================================
# V3-specific quantization mode determination
# ============================================================================


def determine_quant_mode(
    x1,
    x2,
    scale,
    pertoken_scale,
    scale_dtype,
    transpose_x1,
    transpose_x2,
    group_size_n,
    output_shapes,
    *,
    x1_dtype=None,
    x1_scale_dtype=None,
):
    """
    判定量化模式，完全对齐 tiling 的 SetX1QuantMode + SetX2QuantMode + SetQuantMode。

    对应 tiling 代码:
    - SetX2QuantMode: tiling_base.cpp:458-483
    - SetX1QuantMode: tiling_base.cpp:484-512
    - SetQuantMode:   tiling_base.cpp:528-557

    返回:
      "G-G"             — MX (scale_dtype == float8_e8m0)
      "B-B"             — PerBlock (FP8/HIF8 + float32 + scale/pertoken 多维)
      "T-T-doublescale" — FP8/HIF8 + pertoken[-1]==1 + scale[-1]==1 → Cube: merge + 19bit 截断
      "T-C-doublescale" — FP8/HIF8 + pertoken[-1]==1 + scale[-1]==N → Mix: 分离乘法, 无截断
      "K-C"             — pertoken[-1]==M + scale[-1]==N → Mix: 分离乘法, 无截断
      "T-T"             — 无 pertoken + scale[-1]==1
      "T-C"             — 无 pertoken + scale[-1]==N
    """
    if scale_dtype == "float8_e8m0":
        return "G-G"
    scale_last = scale.shape[-1]
    tensor_mode = "T-T" if scale_last == 1 else "T-C"
    if pertoken_scale is None and scale.ndim == 1:
        return tensor_mode

    if x1_dtype is None:
        x1_dtype = _util.dtype_to_str(x1.dtype)
    if x1_scale_dtype is None and pertoken_scale is not None:
        x1_scale_dtype = _util.dtype_to_str(pertoken_scale.dtype)
    is_fp8_hif8 = x1_dtype in PERBLOCK_INPUT_DTYPE
    if pertoken_scale is None or pertoken_scale.ndim != 1:
        # INT8 per-K-tile follows the same grouped accumulation as PerBlock.
        if (
            (is_fp8_hif8 or x1_dtype == "int8")
            and scale_dtype == "float32"
            and scale.ndim > 1
            and (scale.ndim > 2 or scale.shape[0] != 1 or group_size_n > 1)
            and (
                pertoken_scale is None
                or (pertoken_scale.ndim > 1 and x1_scale_dtype == "float32")
            )
        ):
            return "B-B"
        return tensor_mode

    # Prefer the inferred output shape when it supplies the logical M/N.
    out_shape = output_shapes[0] if output_shapes else None
    have_mn = out_shape is not None and len(out_shape) >= 2
    if is_fp8_hif8 and pertoken_scale.shape[-1] == 1:
        n = out_shape[-1] if have_mn else x2.shape[-2 if transpose_x2 else -1]
        return (
            "T-C-doublescale"
            if scale_last != 1 and scale_last == n
            else "T-T-doublescale"
        )
    m = out_shape[-2] if have_mn else x1.shape[-1 if transpose_x1 else -2]
    if pertoken_scale.shape[-1] == m:
        return "K-C"
    return tensor_mode


# ============================================================================
# V3 compute functions
# ============================================================================


def _apply_mx_scale(matrix, scale, k_axis=-1):
    """Broadcast each paired MX factor over its 32-element group."""
    k = matrix.shape[k_axis]
    groups = _util.ceil_div(k, 32)
    padded_k = groups * 32
    if padded_k > k:
        padding = [(0, 0)] * matrix.ndim
        padding[k_axis] = (0, padded_k - k)
        matrix = np.pad(matrix, padding)

    if k_axis == -1:
        factors = np.asarray(scale, dtype=np.float32).reshape(
            scale.shape[:-2] + (scale.shape[-2] * 2,)
        )[..., :groups, None]
    else:
        # Keep the non-K factors contiguous for K-first operands.
        factors = np.ascontiguousarray(
            scale.swapaxes(-1, -2), dtype=np.float32
        ).reshape(scale.shape[:-3] + (scale.shape[-3] * 2, scale.shape[-2]))[
            ..., :groups, None, :
        ]
    matrix = _operand_to_fp32(matrix)
    axis = matrix.ndim + k_axis
    grouped = matrix.reshape(
        matrix.shape[:axis] + (groups, 32) + matrix.shape[axis + 1 :]
    )
    # Preserve the logical C-order operands that the expanded scales produced.
    scaled = np.multiply(grouped, factors, order="C")
    axis = scaled.ndim + k_axis - 1
    return scaled.reshape(scaled.shape[:axis] + (padded_k,) + scaled.shape[axis + 2 :])


def compute_mx(
    x1, x2, x2_scale, x1_scale, bias, bias_dtype, transpose_x1, transpose_x2, y_dtype
):
    """
    G-G (MX) 量化模式计算。

    计算流程:
    1. x1/x2 转换为 float32
    2. 将 x1Scale(E8M0) 预乘到 x1，将 x2Scale(E8M0) 预乘到 x2（含 transpose 对齐和 K 轴 padding）
    3. matmul(x1, x2) → 结果已含 scale 效果
    4. + bias (FP32 opt)
    5. cast 到 y_dtype
    """
    if transpose_x1:
        x1 = x1.swapaxes(-1, -2)
        x1_scale = x1_scale.swapaxes(-3, -2)
    if transpose_x2:
        x2 = x2.swapaxes(-1, -2)
        x2_scale = x2_scale.swapaxes(-3, -2)

    x1 = _apply_mx_scale(x1, x1_scale)
    x2 = _apply_mx_scale(x2, x2_scale, k_axis=-2)
    y = np.matmul(x1, x2)
    if bias is not None:
        y = y + np.asarray(bias, dtype=np.float32)
    return y if y_dtype == "float32" else _util.cast_output_dtype(y, y_dtype)


def _unpack_hif4(matrix):
    """Expand the innermost axis of a uint8 carrier into logical E1M2 values."""
    if matrix.dtype != np.uint8:
        return matrix
    logical = np.empty(matrix.shape[:-1] + (matrix.shape[-1] * 2,), dtype=np.uint8)
    logical[..., ::2] = matrix & 0x0F
    logical[..., 1::2] = matrix >> 4
    return logical.view(_util.np_fp4_e1m2)


def _hif4_scale_words(scale, packed):
    """Return one uint32 scale per row or column and K group."""
    if scale.dtype == np.float64:
        scale = scale.astype(np.float32)
    words = scale[..., 0].view(np.uint32)
    if not packed:
        return words

    # transA and !transB store each K group's low halves before its high halves.
    halves = (
        np.ascontiguousarray(words)
        .view(np.uint16)
        .reshape(words.shape[:-1] + (2, words.shape[-1]))
    )
    low = halves[..., 0, :].astype(np.uint32)
    high = halves[..., 1, :].astype(np.uint32)
    return (low | (high << 16)).swapaxes(-1, -2)


def _apply_hif4_scale(matrix, words):
    """Decode the Ea/Eb/Ec scale word for each group on the last (K) axis."""
    k = matrix.shape[-1]
    groups = _util.ceil_div(k, HIF4_GROUP_SIZE)
    ea = words & 0xFF
    exponent = (ea >> 2).astype(np.int32)
    mantissa = (ea & 3).astype(np.float32) * 0.25
    ea_value = np.ldexp(mantissa + (exponent != 0), np.maximum(exponent, 1) - 48)
    # Eb contributes one exponent bit per eight values, Ec one per four.
    quartet = np.arange(16, dtype=np.uint32)
    eb = (words[..., None] >> (8 + quartet // 2)) & 1
    ec = (words[..., None] >> (16 + quartet)) & 1
    factors = np.ldexp(ea_value[..., None], (eb + ec).astype(np.int32))

    matrix = _operand_to_fp32(matrix)
    if k % HIF4_GROUP_SIZE:
        padding = [(0, 0)] * (matrix.ndim - 1) + [(0, groups * HIF4_GROUP_SIZE - k)]
        matrix = np.pad(matrix, padding)
    grouped = matrix.reshape(matrix.shape[:-1] + (groups, 16, 4))
    return (grouped * factors[..., None]).reshape(matrix.shape)[..., :k]


def compute_hif4(
    x1, x2, x2_scale, x1_scale, transpose_x1, transpose_x2, y_dtype, bias=None
):
    x1 = _unpack_hif4(x1)
    x2 = _unpack_hif4(x2)
    # Keep K last on both operands while applying the per-group scale words.
    if transpose_x1:
        x1 = x1.swapaxes(-1, -2)
    if not transpose_x2:
        x2 = x2.swapaxes(-1, -2)
    a = _apply_hif4_scale(x1, _hif4_scale_words(x1_scale, packed=transpose_x1))
    b = _apply_hif4_scale(x2, _hif4_scale_words(x2_scale, packed=not transpose_x2))
    y = np.matmul(a, b.swapaxes(-1, -2))
    if bias is not None:
        y = y + np.asarray(bias, dtype=np.float32)
    return y if y_dtype == "float32" else _util.cast_output_dtype(y, y_dtype)


def _infer_perblock_group_sizes(
    x1, x2, x1_scale, x2_scale, transpose_x1, transpose_x2, group_sizes
):
    """Infer the zero M/N/K fields from the logical data and scale dimensions."""
    m_axis, k_axis = (-1, -2) if transpose_x1 else (-2, -1)
    n_axis = -2 if transpose_x2 else -1
    input_dims = (x1.shape[m_axis], x2.shape[n_axis], x1.shape[k_axis])
    scale_dims = (
        x1_scale.shape[m_axis],
        x2_scale.shape[n_axis],
        x1_scale.shape[k_axis],
    )
    inferred_sizes = []
    for axis, size, input_dim, scale_dim in zip(
        "MNK", group_sizes, input_dims, scale_dims
    ):
        if size == 0:
            if scale_dim == 0 or input_dim % scale_dim:
                raise ValueError(
                    f"Cannot infer PerBlock group size for {axis} from input size "
                    f"{input_dim} and scale size {scale_dim}"
                )
            size = input_dim // scale_dim
        inferred_sizes.append(size)
    return inferred_sizes


def compute_perblock(
    x1,
    x2,
    x2_scale,
    x1_scale,
    group_size_m,
    group_size_n,
    group_size_k,
    transpose_x1,
    transpose_x2,
    y_dtype,
    bias=None,
):
    """
    B-B (PerBlock) 量化模式计算。

    计算流程:
    1. x1/x2 转换为 float32
    2. 对 x1Scale/x2Scale 做 transpose 对齐 x1/x2 的行列方向
    3. broadcast 对齐 batch 维度
    4. x1Scale 沿 M 轴 repeat(groupSizeM)，x2Scale 沿 N 轴 repeat(groupSizeN)
    5. 分 K 轴 block 级累加: matmul(x1[:,k_start:k_end], x2[k_start:k_end,:]) × (x1Scale[:,k_idx] × x2Scale[k_idx,:])
    6. cast 到 y_dtype

    注: B-B 不支持 bias；仅 FP8/HIF8 可走 PerBlock（INT8/INT4 走 V4）
    """
    x1 = _operand_to_fp32(x1)
    x2 = _operand_to_fp32(x2)
    x1_scale_fp32 = np.asarray(x1_scale, dtype=np.float32)
    x2_scale_fp32 = np.asarray(x2_scale, dtype=np.float32)

    if transpose_x1:
        x1 = x1.swapaxes(-1, -2)
        x1_scale_fp32 = x1_scale_fp32.swapaxes(-1, -2)
    if transpose_x2:
        x2 = x2.swapaxes(-1, -2)
        x2_scale_fp32 = x2_scale_fp32.swapaxes(-1, -2)

    batch_shape = np.broadcast_shapes(
        x1.shape[:-2], x2.shape[:-2], x1_scale_fp32.shape[:-2], x2_scale_fp32.shape[:-2]
    )
    m, k = x1.shape[-2:]
    n = x2.shape[-1]
    x1_scale_m = x1_scale_fp32
    if group_size_m != 1:
        x1_scale_m = np.repeat(x1_scale_m, group_size_m, axis=-2)
    x1_scale_m = x1_scale_m[..., :m, :]
    x2_scale_n = np.repeat(x2_scale_fp32, group_size_n, axis=-1)[..., :n]
    y = np.zeros(batch_shape + (m, n), dtype=np.float32)
    for k_idx in range(_util.ceil_div(k, group_size_k)):
        k_start = k_idx * group_size_k
        k_end = min(k_start + group_size_k, k)
        scale = x1_scale_m[..., :, k_idx, None] * x2_scale_n[..., k_idx, None, :]
        y += np.matmul(x1[..., k_start:k_end], x2[..., k_start:k_end, :]) * scale

    if bias is not None:
        y = y + np.asarray(bias, dtype=np.float32)
    return y if y_dtype == "float32" else _util.cast_output_dtype(y, y_dtype)


def compute_pertoken(
    matmul_out, x2_scale, x1_scale, bias, bias_dtype, is_bias_vec, y_dtype, x1_dtype
):
    """
    K-C (PerToken) 量化模式计算。

    计算流程:
    1. INT32 bias 前加（int32 域加法，与硬件 fixpipe 一致）
    2. 转 float32：分离 scale 乘法（out × x2Scale × x1Scale，float32 域）
    3. float bias（非 is_bias_vec）和 is_bias_vec 的 bias 均在 scale 乘法后加入
    4. cast 到 y_dtype
    """
    out = matmul_out
    if bias is not None and bias_dtype == "int32":
        out = out + bias

    if out.dtype != np.float32:
        out = out.astype(np.float32)
    x1_scale_slice = np.asarray(x1_scale, dtype=np.float32)[:, None]
    out = out * np.asarray(x2_scale, dtype=np.float32) * x1_scale_slice

    if not is_bias_vec and bias is not None and bias_dtype in FLOAT_BIAS_DTYPE:
        out = out + np.asarray(bias, dtype=np.float32)
    if is_bias_vec and bias is not None:
        return _util.cast_output_dtype(
            out + np.asarray(bias, dtype=np.float32), y_dtype
        )
    if y_dtype == "float32":
        return out
    return _util.cast_output_dtype(out, y_dtype)


def compute_tc(
    matmul_out,
    x2_scale,
    bias,
    bias_dtype,
    do_scale_gen,
    is_bias_vec,
    y_dtype,
    pertoken_scale=None,
    x1_dtype=None,
    scale_dtype=None,
    do_merge_trunc=False,
):
    """
    T-C/T-T 量化模式计算。

    customize_inputs 已将 UINT64 scale 转为 float32 deq_scale，
    T-C-static(uint64) 和 T-C-dynamic(float32/bf16) 合并处理，bias 位置由 is_bias_vec 决定。

    doubleScale 按 kernel 流水线区分（由 do_merge_trunc 控制）：
    - Cube 路径 (do_merge_trunc=True and not is_bias_vec): merge=scale*pertoken → _util.scale_generate 19-bit 截断 → apply
      对应 qbmm_cube_on_the_fly.h:159-162: deqScale = scale * pertoken; & DEQ_SCALE_MUL
      IsNonMxCubeBasicApiCapable 排除 IsFp8OrHif8TTFloatBiasMix 场景 (tiling_util.h:176-180)
    - Mix  路径 (is_bias_vec 或 do_merge_trunc=False): 分离乘法 out*scale → *pertoken，无截断
      对应 qbmm_mix_online_dynamic.h:684-707: Muls(out, scaleScalar) → Muls(out, pertokenScalar)
      IsFp8OrHif8TTFloatBiasMix 场景 bias 在 scale 后加 (isBiasEpilogue_=True)

    计算流程:
    1. 非 is_bias_vec: + bias（int32 域/float32 域加法，反量化前加入）
    2. 转 float32
    3. doubleScale: cube 路径合并乘法 + 19-bit 截断；mix 路径分离乘法
    4. 普通 T-C/T-T: 若 do_scale_gen=True 截断 x2Scale 高 19 位 → out × x2Scale
    5. is_bias_vec 时 + float bias（fixpipe 后处理，反量化后加入）
    6. cast 到 y_dtype
    """
    out = matmul_out

    if not is_bias_vec and bias is not None:
        if bias_dtype == "int32":
            out = out + bias
        elif bias_dtype in FLOAT_BIAS_DTYPE:
            out = np.asarray(out, dtype=np.float32) + np.asarray(bias, dtype=np.float32)

    if out.dtype != np.float32:
        out = out.astype(np.float32)

    if pertoken_scale is not None and do_merge_trunc and not is_bias_vec:
        x2_scale = np.asarray(x2_scale, dtype=np.float32) * np.asarray(
            pertoken_scale, dtype=np.float32
        )
        pertoken_scale = None
        do_scale_gen = True
    if do_scale_gen:
        x2_scale = _util.scale_generate(x2_scale)
    out = out * np.asarray(x2_scale, dtype=np.float32)
    if pertoken_scale is not None:
        out = out * np.asarray(pertoken_scale, dtype=np.float32)

    if is_bias_vec and bias is not None:
        return _util.cast_output_dtype(
            out + np.asarray(bias, dtype=np.float32), y_dtype
        )
    if y_dtype == "float32":
        return out
    return _util.cast_output_dtype(out, y_dtype)


def compute_requant(matmul_out, x2_scale, offset, bias, bias_dtype):
    """
    Requant (y=INT8) 计算流程 — T-C 的输出 dtype 变体。

    计算流程:
    1. + INT32 bias（int32 域加法，反量化前加入）
    2. 转 float32: _util.f32_2_s9(out × x2Scale) — float32 域乘法 + 9bit 量化截断
    3. + _util.f32_2_s9(offset)（若有）
    4. clip[-128, 127] → int8

    注: 仅 INT8×INT8+UINT64 scale 支持 requant
    """
    out = matmul_out
    if bias is not None and bias_dtype == "int32":
        out = out + bias

    if out.dtype != np.float32:
        out = out.astype(np.float32)
    out = _util.f32_2_s9(out * np.asarray(x2_scale, dtype=np.float32))
    if offset is not None:
        out = out + _util.f32_2_s9(offset)
    return np.clip(out, -128, 127).astype(np.int8)


def compute_int32(matmul_out, bias, bias_dtype):
    """
    纯整数 (y=INT32) 计算流程 — scale 不参与计算的输出 dtype 变体。

    计算流程:
    1. + INT32 bias（int32 域加法）；float32 bias 在 float32 域加法
    2. cast 到 int32

    注: 仅 INT8×INT8 支持；scale 不参与，bias 位置不影响最终结果
    """
    out = matmul_out
    if bias is not None:
        if bias_dtype == "int32":
            out = out + bias
        else:
            out = out.astype(np.float32) + np.asarray(bias, dtype=np.float32)
    if out.dtype != np.int32:
        out = out.astype(np.int32)
    return out


# ============================================================================
# V3 kernel compute entry
# ============================================================================


def qbmmv3_kernel_compute(
    x1,
    x2,
    scale,
    offset,
    bias,
    pertoken_scale,
    *,
    dtype,
    transpose_x1,
    transpose_x2,
    group_size,
    force_scale_gen=False,
    declared_x1_dtype=None,
    declared_x1_scale_dtype=None,
    **kwargs,
):
    """
    V3 kernel 级别 numpy 模拟计算入口。

    参数签名对应 V3 算子入参：x1, x2, scale, offset, bias, pertoken_scale

    根据量化模式分发到对应的 compute 函数：
    - HIF4 (per-group): compute_hif4
    - G-G (MX): compute_mx
    - B-B (PerBlock): compute_perblock
    - K-C (PerToken): compute_pertoken
    - T-C (PerTensor/PerChannel): compute_tc / compute_requant / compute_int32
    """
    # 获取 scale 的原始 dtype（用于判断是否需要 _util.scale_generate）
    scale_dtype = (
        kwargs["scale_dtype"]
        if "scale_dtype" in kwargs
        else _util.dtype_to_str(scale.dtype)
    )

    # 获取输出 dtype
    y_dtype = kwargs.get("output_dtypes", ["float32"])[0]

    if (
        scale_dtype == HIF4_SCALE_DTYPE
        or HIF4_SCALE_DTYPE in kwargs.get("input_dtypes", ())[2:3]
    ):
        return [
            compute_hif4(
                x1, x2, scale, pertoken_scale, transpose_x1, transpose_x2, y_dtype, bias
            )
        ]

    # 转换 dtype 为字符串
    x1_dtype = declared_x1_dtype or _util.dtype_to_str(x1.dtype)
    bias_dtype = _util.dtype_to_str(bias.dtype) if bias is not None else None

    # 准备 scale（MX 模式不转 float32）
    x2_scale = (
        np.asarray(scale, dtype=np.float32)
        if scale.dtype != _util.np_fp8_e8m0
        else scale
    )
    x1_scale = pertoken_scale
    x1_scale_dtype = declared_x1_scale_dtype
    if x1_scale is not None and x1_scale_dtype is None:
        x1_scale_dtype = _util.dtype_to_str(x1_scale.dtype)

    # Tiling infers missing PerBlock groups before selecting the quantization mode.
    group_sizes = _extract_group_size_fields(group_size)
    if (
        x1_dtype in PERBLOCK_INPUT_DTYPE
        and scale_dtype == x1_scale_dtype == "float32"
        and x2_scale.ndim >= 2
        and x1_scale is not None
        and x1_scale.ndim >= 2
    ):
        if 0 in group_sizes:
            group_sizes = _infer_perblock_group_sizes(
                x1, x2, x1_scale, x2_scale, transpose_x1, transpose_x2, group_sizes
            )
        if tuple(group_sizes) not in ((1, 128, 128), (128, 128, 128)):
            raise ValueError(
                f"Invalid PerBlock group sizes {tuple(group_sizes)}. "
                "Expected (1, 128, 128) for G-B or (128, 128, 128) for B-B."
            )
    group_size_m, group_size_n, group_size_k = (size or 1 for size in group_sizes)

    # 判定量化模式
    output_shapes = kwargs.get("output_ori_shapes", kwargs.get("output_shapes", ()))
    quant_mode = determine_quant_mode(
        x1,
        x2,
        x2_scale,
        x1_scale,
        scale_dtype,
        transpose_x1,
        transpose_x2,
        group_size_n,
        output_shapes,
        x1_dtype=x1_dtype,
        x1_scale_dtype=x1_scale_dtype,
    )

    # 根据量化模式分发计算
    if quant_mode == "G-G":
        y = compute_mx(
            x1,
            x2,
            x2_scale,
            x1_scale,
            bias,
            bias_dtype,
            transpose_x1,
            transpose_x2,
            y_dtype,
        )
        return [y]
    if quant_mode == "B-B":
        y = compute_perblock(
            x1,
            x2,
            x2_scale,
            x1_scale,
            group_size_m,
            group_size_n,
            group_size_k,
            transpose_x1,
            transpose_x2,
            y_dtype,
            bias,
        )
        return [y]

    # T-C / K-C 模式：先做 matmul，再处理输出对应的反量化。
    if transpose_x1:
        x1 = x1.swapaxes(-1, -2)
    if transpose_x2:
        x2 = x2.swapaxes(-1, -2)
    is_int_x1 = x1_dtype in INT_QUANT_INPUT_DTYPE
    if is_int_x1 and _util.dtype_to_str(x2.dtype) in INT_QUANT_INPUT_DTYPE:
        matmul_out = _fast_int_matmul(x1, x2)
    else:
        matmul_out = np.matmul(_operand_to_fp32(x1), _operand_to_fp32(x2))

    if y_dtype == "int32":
        return [compute_int32(matmul_out, bias, bias_dtype)]

    do_scale_gen = force_scale_gen or _util.needs_scale_generate(
        x1_dtype, x2_scale, bias_dtype, scale_dtype
    )
    if y_dtype == "int8":
        if do_scale_gen:
            x2_scale = _util.scale_generate(x2_scale)
        if offset is not None:
            offset = np.asarray(offset, dtype=np.float32)
        return [compute_requant(matmul_out, x2_scale, offset, bias, bias_dtype)]

    is_bias_vec = bias_dtype in FLOAT_BIAS_DTYPE and (
        is_int_x1 or (x1_dtype in PERBLOCK_INPUT_DTYPE and pertoken_scale is not None)
    )
    if quant_mode == "K-C":
        y = compute_pertoken(
            matmul_out,
            x2_scale,
            x1_scale,
            bias,
            bias_dtype,
            is_bias_vec,
            y_dtype,
            x1_dtype,
        )
    else:
        y = compute_tc(
            matmul_out,
            x2_scale,
            bias,
            bias_dtype,
            do_scale_gen,
            is_bias_vec,
            y_dtype,
            pertoken_scale=x1_scale if quant_mode.endswith("-doublescale") else None,
            do_merge_trunc=quant_mode == "T-T-doublescale",
        )

    return [y]


# ============================================================================
# shared helpers
# ============================================================================


def _out_shape(out):
    """从 out tensor 获取 output shape（用于 determine_quant_mode 推断 M/N）。"""
    if out is None:
        return ()
    (out_np,) = _util.to_numpy(out)
    if out_np is not None:
        return (out_np.shape,)
    return ()


def _kernel_qbmm(
    x1_np,
    x2_np,
    scale_np,
    offset_np,
    bias_np,
    pertoken_np,
    *,
    transpose_x1,
    transpose_x2,
    group_size,
    out_dtype,
    out_shapes,
    declared_scale_dtype=None,
    **kwargs,
):
    """调 kernel golden 做核心计算，返回 numpy 结果。"""
    temp_kwargs = dict(kwargs)
    if out_dtype:
        temp_kwargs["output_dtypes"] = [out_dtype]
    if scale_np is not None:
        temp_kwargs["scale_dtype"] = declared_scale_dtype or _util.dtype_to_str(
            scale_np.dtype
        )
    if out_shapes:
        temp_kwargs["output_shapes"] = out_shapes
        temp_kwargs["output_ori_shapes"] = out_shapes
    return qbmmv3_kernel_compute(
        x1_np,
        x2_np,
        scale_np,
        offset_np,
        bias_np,
        pertoken_np,
        dtype=0,
        transpose_x1=transpose_x1,
        transpose_x2=transpose_x2,
        group_size=group_size,
        **temp_kwargs,
    )[0]


# ============================================================================
# customize_inputs helpers
# ============================================================================


def _customize_hif4_scales(x1_scale, x2_scale, transpose_x1, transpose_x2):
    for scale, packed in ((x1_scale, transpose_x1), (x2_scale, not transpose_x2)):
        shape = tuple(scale.shape[:-1])
        # Use ordinary E6M2 values with exponents -4 and -3. Keep all Eb/Ec bits
        # random and write the packed word through its integer view.
        words = np.random.randint(0, 1 << 24, size=shape, dtype=np.uint32) << 8
        words |= np.random.randint(176, 184, size=shape, dtype=np.uint32)
        if packed:
            halves = np.stack(
                (words.astype(np.uint16), (words >> 16).astype(np.uint16)), axis=-2
            )
            words = halves.reshape(shape[:-1] + (2 * shape[-1],)).view(np.uint32)
        # Keep the float32 carrier finite during Promote by clearing an Eb/Ec bit.
        words[(words & 0x7F800000) == 0x7F800000] ^= np.uint32(0x40000000)
        words = words[..., None]
        if isinstance(scale, torch.Tensor):
            scale.view(torch.int32).copy_(torch.from_numpy(words.view(np.int32)))
        else:
            scale.view(np.uint32)[...] = words


def _is_e8m0_dtype_hint(dtype_hint):
    return dtype_hint == 293 or str(dtype_hint) in ("293", "float8_e8m0")


def _customize_inputs_impl(
    x1, x2, scale, offset, bias, pertoken_scale, y_scale=None, **kwargs
):
    """ACLNN 模式的 customize_inputs 核心逻辑（in-place 修改）。

    与 kernel 模式的 customize_inputs 逻辑一致：
    1. E8M0 NaN 清洗
    2. UINT64 scale 合理化重新生成

    ACLNN 模式不捕获返回值，需要用 write_back in-place 修改。
    """
    testcase_name = kwargs.get("testcase_name", "unknown")

    # 1. E8M0 NaN 清洗（in-place write_back）
    for tensor in [x1, x2, scale, pertoken_scale]:
        if tensor is None:
            continue
        cleaned = _util.sanitize_e8m0_scale(tensor, testcase_name)
        if cleaned is not tensor:
            _util.write_back(tensor, cleaned)

    # Only scale slots can use an E8M0 byte carrier. FP4 data uses bytes too.
    for tensor, dtype_hint in (
        (scale, kwargs.get("scale_dtype")),
        (pertoken_scale, kwargs.get("pertoken_scale_dtype")),
    ):
        if tensor is None or not _is_e8m0_dtype_hint(dtype_hint):
            continue
        cleaned = _util.sanitize_e8m0_carrier(tensor, testcase_name)
        if cleaned is not tensor:
            _util.write_back(tensor, cleaned)

    # 2. UINT64 scale 合理化重新生成（in-place write_back）
    for tensor in [scale, y_scale]:
        if tensor is None:
            continue
        if isinstance(tensor, np.ndarray):
            scale_dt = _util.dtype_to_str(tensor.dtype)
        else:
            scale_dt = str(tensor.dtype).replace("torch.", "")
        if scale_dt in ("uint64", "int64"):
            scale_shape = tuple(tensor.shape)
            new_scale = _util.generate_u64_scale(scale_shape)
            if scale_dt == "int64":
                new_scale = new_scale.astype(np.int64)
            _util.write_back(tensor, new_scale)


# ============================================================================
# Output comparison
# ============================================================================


_RELATIVE_TOLERANCE = 0.001
_ELEMENTS_PER_ALLOWED_MISMATCH = 1000
# Keep TTK's Golden preparation the same with or without --compare close.
_CLOSE_STANDARD = {
    dtype: {"standard": "isclose"} for dtype in ("float16", "bfloat16", "float32")
}


def compare_qbmm_output(actual, golden, *, compare_context=None):
    """Compare the device output against Golden using QBMM's precision criteria."""
    actual, golden = _util.to_numpy(actual, golden)
    if actual is None or golden is None:
        return {
            "pass": False,
            "precision": 0.0,
            "error_info": "Missing output or Golden",
        }
    if actual.size != golden.size:
        return {
            "pass": False,
            "precision": 0.0,
            "error_info": f"Output size {actual.size} != Golden size {golden.size}",
        }
    if actual.size == 0:
        return {"pass": True, "precision": 100.0}

    actual, golden = actual.ravel(), golden.ravel()
    if actual.dtype.kind in "biu":
        if golden.dtype.kind not in "biu":
            return {
                "pass": False,
                "precision": 0.0,
                "error_info": f"Integer output {actual.dtype} with Golden {golden.dtype}",
            }
        matches = actual == golden
        allowed_mismatches = 0
    else:
        csv_fields = compare_context.csv_fields if compare_context is not None else {}
        raw_atol = csv_fields.get("absolute_precision")
        atol = ast.literal_eval(raw_atol) if raw_atol else None
        if isinstance(atol, (tuple, list)):
            atol = atol[0] if atol else None
        if atol is None:
            atol = 1e-8
        if actual.dtype.itemsize < 4:
            actual = actual.astype(np.float32)
        if golden.dtype.itemsize < 4:
            golden = golden.astype(np.float32)
        matches = np.isclose(
            actual, golden, rtol=_RELATIVE_TOLERANCE, atol=atol, equal_nan=True
        )
        allowed_mismatches = actual.size // _ELEMENTS_PER_ALLOWED_MISMATCH

    mismatches = actual.size - np.count_nonzero(matches)
    result = {
        "pass": mismatches <= allowed_mismatches,
        "precision": 100.0 * (actual.size - mismatches) / actual.size,
    }
    if not result["pass"]:
        result["error_info"] = (
            f"{mismatches}/{actual.size} elements exceeded tolerance "
            f"(allowed {allowed_mismatches})"
        )
    return result


# ============================================================================
# TestSpec classes
# ============================================================================


class QuantBatchMatmulV3TestSpec:
    """quant_batch_matmul_v3 算子的 TestSpec 类。"""

    compare = staticmethod(compare_qbmm_output)
    tolerance = _CLOSE_STANDARD

    @staticmethod
    def golden(
        x1,
        x2,
        scale,
        offset=None,
        bias=None,
        pertoken_scale=None,
        *,
        dtype: int,
        transpose_x1: bool = False,
        transpose_x2: bool = False,
        group_size: int = 0,
        **kwargs,
    ):
        """
        V3 kernel golden: NZ→ND 转换 + UINT64 解码 + 调用 kernel 计算。

        处理流程：
        1. customize_inputs: UINT64→deq_scale, NZ→ND
        2. 调用 qbmmv3_kernel_compute
        """
        # customize_inputs 逻辑
        if scale.dtype in (np.uint64, np.int64):
            deq_scale = _util.u64_to_deq_scale(scale)
            if offset is not None:
                offset = _util.u64_to_offset(scale)
        else:
            deq_scale = scale

        input_formats = kwargs.get("input_formats", ())
        input_ori_shapes = kwargs.get("input_ori_shapes", ())

        if len(input_formats) > 1 and input_formats[1] == "FRACTAL_NZ":
            ori_shape = input_ori_shapes[1] if len(input_ori_shapes) > 1 else None
            x2 = _util.nz_to_nd(x2, ori_shape)

        if (
            len(input_formats) > 2
            and input_formats[2] == "FRACTAL_NZ"
            and kwargs.get("scale_dtype") not in ("uint64", "int64")
        ):
            ori_shape = input_ori_shapes[2] if len(input_ori_shapes) > 2 else None
            if _util.dtype_to_str(deq_scale.dtype) == "float8_e8m0":
                deq_scale = scale_nz_to_nd(deq_scale, ori_shape)
                # compute_mx consumes the old ND contract when transpose_x2 is true.
                if transpose_x2:
                    deq_scale = np.swapaxes(deq_scale, -3, -2)
            else:
                deq_scale = _util.nz_to_nd(deq_scale, ori_shape)

        # 调用 kernel compute
        return qbmmv3_kernel_compute(
            x1,
            x2,
            deq_scale,
            offset,
            bias,
            pertoken_scale,
            dtype=dtype,
            transpose_x1=transpose_x1,
            transpose_x2=transpose_x2,
            group_size=group_size,
            **kwargs,
        )

    @staticmethod
    def customize_inputs(
        x1,
        x2,
        scale,
        offset=None,
        bias=None,
        pertoken_scale=None,
        *,
        dtype: int,
        transpose_x1: bool = False,
        transpose_x2: bool = False,
        group_size: int = 0,
        **kwargs,
    ):
        """
        输入预处理：清洗 E8M0 NaN + UINT64 scale 生成。
        """
        testcase_name = kwargs.get("testcase_name", "unknown")
        output_dtypes = kwargs.get("output_dtypes", ["float32"])
        out_dtype = output_dtypes[0]

        if HIF4_SCALE_DTYPE in kwargs.get("input_dtypes", ())[2:3]:
            _customize_hif4_scales(pertoken_scale, scale, transpose_x1, transpose_x2)
            return x1, x2, scale, offset, bias, pertoken_scale

        # 清洗 E8M0 NaN
        x1 = _util.sanitize_e8m0_scale(x1, testcase_name)
        x2 = _util.sanitize_e8m0_scale(x2, testcase_name)
        scale = _util.sanitize_e8m0_scale(scale, testcase_name)
        pertoken_scale = _util.sanitize_e8m0_scale(pertoken_scale, testcase_name)

        # UINT64 scale 生成
        if scale.dtype in ("uint64", "int64"):
            deq_scale_shape = scale.shape
            scale_orig_dtype = scale.dtype
            # 生成随机 scale
            fp32_deq_scale = np.random.uniform(
                low=-5, high=5, size=deq_scale_shape
            ).astype(np.float32)
            uint32_deq_scale = _util.scale_generate(fp32_deq_scale).view(np.uint32)

            if out_dtype != "int8":
                scale = np.zeros(deq_scale_shape, np.uint64)
                scale |= uint32_deq_scale.astype(np.uint64)
            else:
                # INT8 输出需要 offset
                s9_offset = 0
                if offset is not None:
                    fp32_offset = np.random.uniform(
                        low=-5, high=5, size=offset.shape
                    ).astype(np.float32)
                    s9_offset = (
                        _util.f32_2_s9(fp32_offset).astype(int).reshape(offset.shape)
                    )
                    s9_offset &= 0x1FF
                    s9_offset = (
                        s9_offset[0]
                        if deq_scale_shape[-1] < offset.shape[-1]
                        else s9_offset
                    )
                scale = np.zeros(deq_scale_shape, np.uint64)
                scale |= uint32_deq_scale.astype(np.uint64)
                scale |= (np.asarray(s9_offset, dtype=np.int64) << 37).astype(np.uint64)
                scale |= 1 << 46

            if scale_orig_dtype == "int64":
                scale = scale.astype(np.int64)

        return x1, x2, scale, offset, bias, pertoken_scale


class AclnnQuantMatmulV3TestSpec:
    """aclnnQuantMatmulV3: (x1, x2, scale, offset, bias, transposeX1, transposeX2, out)

    无 pertoken_scale，group_size=0。
    """

    compare = staticmethod(compare_qbmm_output)
    tolerance = _CLOSE_STANDARD

    @staticmethod
    def golden(
        x1,
        x2,
        scale,
        offset=None,
        bias=None,
        transposeX1=False,
        transposeX2=False,
        out=None,
        **kwargs,
    ):
        # 1) torch → numpy
        x1_np, x2_np, scale_np, offset_np, bias_np = _util.to_numpy(
            x1, x2, scale, offset, bias
        )

        # 2) UINT64 解码
        deq_scale, u64_offset = _util.decode_u64_scale(scale_np)
        if u64_offset is not None and offset_np is None:
            offset_np = u64_offset

        # 4) dtype + output shape 推断
        out_dtype = _util.dtype_to_str(out if out is not None else x1.dtype)
        out_shapes = _out_shape(out)

        # 5) 调 kernel golden
        return _kernel_qbmm(
            x1_np,
            x2_np,
            deq_scale,
            offset_np,
            bias_np,
            None,
            transpose_x1=transposeX1,
            transpose_x2=transposeX2,
            group_size=0,
            out_dtype=out_dtype,
            out_shapes=out_shapes,
            **kwargs,
        )

    @staticmethod
    def customize_inputs(
        x1,
        x2,
        scale,
        offset=None,
        bias=None,
        transposeX1=False,
        transposeX2=False,
        out=None,
        **kwargs,
    ):
        _customize_inputs_impl(x1, x2, scale, offset, bias, None, **kwargs)


class AclnnQuantMatmulV4TestSpec:
    """aclnnQuantMatmulV4: (x1, x2, scale, offset, pertokenScaleOptional, bias, transposeX1, transposeX2, out)

    比 V3 多 pertokenScaleOptional，group_size=0。
    """

    compare = staticmethod(compare_qbmm_output)
    tolerance = _CLOSE_STANDARD

    @staticmethod
    def golden(
        x1,
        x2,
        scale,
        offset=None,
        pertokenScaleOptional=None,
        bias=None,
        transposeX1=False,
        transposeX2=False,
        out=None,
        **kwargs,
    ):
        x1_np, x2_np, scale_np, offset_np, pertoken_np, bias_np = _util.to_numpy(
            x1, x2, scale, offset, pertokenScaleOptional, bias
        )
        is_hif4 = HIF4_SCALE_DTYPE in kwargs.get("tensor_dtypes", ())[2:3]
        if is_hif4 and is_nz(kwargs.get("tensor_formats", ()), 1):
            x2_np = aclnn_mx_nz_to_nd(x2, declared_dtype="hifloat4")

        deq_scale, u64_offset = _util.decode_u64_scale(scale_np)
        if u64_offset is not None and offset_np is None:
            offset_np = u64_offset

        out_dtype = _util.dtype_to_str(out if out is not None else x1.dtype)
        out_shapes = _out_shape(out)

        return _kernel_qbmm(
            x1_np,
            x2_np,
            deq_scale,
            offset_np,
            bias_np,
            pertoken_np,
            transpose_x1=transposeX1,
            transpose_x2=transposeX2,
            group_size=0,
            out_dtype=out_dtype,
            out_shapes=out_shapes,
            declared_scale_dtype=HIF4_SCALE_DTYPE if is_hif4 else None,
            **kwargs,
        )

    @staticmethod
    def customize_inputs(
        x1,
        x2,
        scale,
        offset=None,
        pertokenScaleOptional=None,
        bias=None,
        transposeX1=False,
        transposeX2=False,
        out=None,
        **kwargs,
    ):
        if HIF4_SCALE_DTYPE in kwargs.get("tensor_dtypes", ())[2:3]:
            _customize_hif4_scales(
                pertokenScaleOptional, scale, transposeX1, transposeX2
            )
            return
        _customize_inputs_impl(
            x1, x2, scale, offset, bias, pertokenScaleOptional, **kwargs
        )


class AclnnQuantMatmulWeightNzTestSpec:
    """aclnnQuantMatmulWeightNz: (x1, x2, x1Scale, x2Scale, yScale, x1Offset, x2Offset, yOffset, bias, transposeX1, transposeX2, groupSize, out)

    参数映射: x2Scale→scale, x1Scale→pertoken_scale, x2Offset→offset
    yScale/x1Offset/yOffset 为保留参数，当前不支持。
    """

    compare = staticmethod(compare_qbmm_output)
    tolerance = _CLOSE_STANDARD

    @staticmethod
    def golden(
        x1,
        x2,
        x1Scale,
        x2Scale,
        yScale=None,
        x1Offset=None,
        x2Offset=None,
        yOffset=None,
        bias=None,
        transposeX1=False,
        transposeX2=False,
        groupSize=0,
        out=None,
        **kwargs,
    ):
        x1_np, x2_np, x2Scale_np, x2Offset_np, bias_np, x1Scale_np = _util.to_numpy(
            x1, x2, x2Scale, x2Offset, bias, x1Scale
        )

        # Quantization mode and NZ tile geometry use the types declared
        # before TTK promotes the numerical arrays.
        declared_dtypes = (
            kwargs.pop("_qbmm_declared_tensor_dtypes", kwargs.get("tensor_dtypes", ()))
            or ()
        )
        x1_dtype, weight_dtype, x1_scale_dtype, scale_dtype = (
            _util.dtype_to_str(
                declared_dtypes[i] if i < len(declared_dtypes) else tensor.dtype
            )
            if tensor is not None
            else None
            for i, tensor in enumerate((x1, x2, x1Scale, x2Scale))
        )
        formats = kwargs.get("tensor_formats", ())
        is_mx = x2Scale is not None and scale_dtype == "float8_e8m0"
        if (is_mx or scale_dtype == HIF4_SCALE_DTYPE) and is_nz(formats, 1):
            x2_np = aclnn_mx_nz_to_nd(x2, declared_dtype=weight_dtype)
        if is_mx and is_nz(formats, 3):
            x2Scale_np = aclnn_mx_nz_to_nd(
                x2Scale, scale=True, declared_dtype=scale_dtype
            )
            if transposeX2:
                x2Scale_np = np.swapaxes(x2Scale_np, -3, -2)

        deq_scale, u64_offset = _util.decode_u64_scale(x2Scale_np)
        if u64_offset is not None and x2Offset_np is None:
            x2Offset_np = u64_offset

        out_dtype = _util.dtype_to_str(out if out is not None else x1.dtype)
        out_shapes = _out_shape(out)

        return _kernel_qbmm(
            x1_np,
            x2_np,
            deq_scale,
            x2Offset_np,
            bias_np,
            x1Scale_np,
            transpose_x1=transposeX1,
            transpose_x2=transposeX2,
            group_size=groupSize,
            out_dtype=out_dtype,
            out_shapes=out_shapes,
            declared_scale_dtype=scale_dtype,
            declared_x1_dtype=x1_dtype,
            declared_x1_scale_dtype=x1_scale_dtype,
            **kwargs,
        )

    @staticmethod
    def customize_inputs(
        x1,
        x2,
        x1Scale,
        x2Scale,
        yScale=None,
        x1Offset=None,
        x2Offset=None,
        yOffset=None,
        bias=None,
        transposeX1=False,
        transposeX2=False,
        groupSize=0,
        out=None,
        **kwargs,
    ):
        testcase = kwargs.get("testcase")
        if testcase is not None:
            # Extra attributes reach the golden without becoming ACLNN API
            # arguments; retain this case's declaration before TTK Promote.
            testcase.attributes["_qbmm_declared_tensor_dtypes"] = tuple(
                kwargs["tensor_dtypes"]
            )
        if HIF4_SCALE_DTYPE in kwargs.get("tensor_dtypes", ())[3:4]:
            _customize_hif4_scales(x1Scale, x2Scale, transposeX1, transposeX2)
            return
        # 对 x2Scale 和 x1Scale 做 E8M0 清洗 + UINT64 生成
        _customize_inputs_impl(x1, x2, x2Scale, x2Offset, bias, x1Scale, **kwargs)
        if (
            x2Scale is not None
            and _util.dtype_to_str(x2Scale.dtype) == "float8_e8m0"
            and is_nz(kwargs.get("tensor_formats", ()), 3)
        ):
            storage = storage_view(x2Scale)
            cleaned = _util.sanitize_e8m0_scale(
                storage, kwargs.get("testcase_name", "unknown")
            )
            if cleaned is not storage:
                _util.write_back(storage, cleaned)


# ============================================================================
# e2e helpers
# ============================================================================


# torch ScalarType enum → dtype 字符串
# npu_quant_matmul 的 output_dtype 参数使用 torch ScalarType int（不是 CANN dtype int）
_SCALAR_TYPE_TO_STR = {
    1: "int8",
    3: "int32",
    5: "float16",
    6: "float32",
    15: "bfloat16",
}


def _output_dtype_to_str(output_dtype):
    """将 output_dtype 参数（int 或 torch.dtype）转换为 dtype 字符串。

    int 值使用 torch ScalarType enum（不是 CANN dtype enum）。
    """
    if output_dtype is None:
        return None
    if isinstance(output_dtype, int):
        return _SCALAR_TYPE_TO_STR.get(output_dtype, str(output_dtype))
    # torch.dtype
    return _util.dtype_to_str(output_dtype)


# ACL_FLOAT4_E2M1：x1_dtype/x2_dtype 属性声明值（1 字节载体，2 个 fp4/字节）
_ACL_FLOAT4_E2M1 = 296
_FP4_LUT = np.array(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=np.float32,
)


def _decode_fp4_carrier(arr, dtype_code, axis, expect_dim=None, *, force_packed=False):
    """uint8 载体 fp4 解码为 float32（x1_dtype/x2_dtype 属性=296 时生效）。

    两种载体约定（按 scale 逻辑维自动判定）：
      - 压缩 2 元素/字节（奇数打包维用例的 [L] 路线）：axis 维长 x2 == expect_dim，
        低半字节为前一个元素；
      - 1 元素/字节（无法压缩的奇数逻辑维）：直接按字节低半字节解码。
    """
    if arr is None or dtype_code != _ACL_FLOAT4_E2M1 or arr.dtype != np.uint8:
        return arr
    ax = axis % arr.ndim
    if force_packed or arr.shape[ax] * 2 == expect_dim:
        lo = _FP4_LUT[arr & 0x0F]
        hi = _FP4_LUT[arr >> 4]
        stacked = np.stack([lo, hi], axis=ax + 1)
        new_shape = arr.shape[:ax] + (arr.shape[ax] * 2,) + arr.shape[ax + 1 :]
        return stacked.reshape(new_shape)
    if expect_dim == arr.shape[ax]:
        return _FP4_LUT[arr & 0x0F]
    raise ValueError(
        f"FP4 carrier axis {arr.shape[ax]} cannot represent {expect_dim} elements"
    )


def _packed_inner_axis(tensor):
    strides = (
        tensor.stride()
        if isinstance(tensor, torch.Tensor)
        else tuple(s // tensor.itemsize for s in tensor.strides)
    )
    return -2 if strides[-2] == 1 and strides[-1] != 1 else -1


def _hif4_e2e_transposes(x1, x2):
    transpose_x2 = _packed_inner_axis(x2) == -2
    k = x2.shape[-2]
    if transpose_x2 and x2.dtype in (np.uint8, torch.uint8):
        k *= 2
    # When M=2 is packed into one byte, the transposed A has equal strides.
    transpose_x1 = _packed_inner_axis(x1) == -2 or (
        x1.dtype in (np.uint8, torch.uint8) and x1.shape[-2:] == (1, k)
    )
    return transpose_x1, transpose_x2


def _fp4_axes_and_k(x1, x2, a, b, a_dtype, b_dtype, pertoken, scale):
    """Resolve packed/unpacked K from both operands and MX group counts.

    For small K where both encodings fit the same scale group, the public
    two-elements-per-byte API convention takes precedence.
    """
    a_byte = a_dtype == _ACL_FLOAT4_E2M1 and a.dtype == np.uint8
    b_byte = b_dtype == _ACL_FLOAT4_E2M1 and b.dtype == np.uint8
    if not (a_byte or b_byte):
        return None
    if min(a.ndim, b.ndim) < 2:
        raise ValueError("FP4 matmul inputs must have at least two dimensions")

    aa, ba = _packed_inner_axis(x1), _packed_inner_axis(x2)
    a_k, b_k = a.shape[-1], b.shape[-2]
    candidates = ({a_k, 2 * a_k} if a_byte and aa == -1 else {a_k}) & (
        {b_k, 2 * b_k} if b_byte and ba == -2 else {b_k}
    )
    for tensor, kg_axis in ((pertoken, -2), (scale, -3)):
        if tensor is not None and tensor.ndim >= 3 and tensor.shape[-1] == 2:
            kg = tensor.shape[kg_axis]
            candidates = {k for k in candidates if (k + 63) // 64 == kg}
    if not candidates:
        raise ValueError("FP4 carrier K axes do not match the MX scale group counts")
    return aa, ba, max(candidates)


# ============================================================================
# TestSpec class
# ============================================================================


class QuantMatmulGraph(torch.nn.Module):
    """Expose matrix and paired scale transposes for GE fusion."""

    def __init__(
        self,
        x1,
        x2,
        scale,
        pertoken_scale=None,
        group_sizes=None,
        *,
        x1_dtype=None,
        x2_dtype=None,
        scale_dtype=None,
        pertoken_scale_dtype=None,
    ):
        super().__init__()
        import torch_npu

        self.api = torch_npu.npu_quant_matmul
        is_perblock = (
            scale.dtype == torch.float32
            and scale.ndim > 1
            and pertoken_scale is not None
            and pertoken_scale.ndim > 1
            and group_sizes in ([1, 128, 128], [128, 128, 128])
        )
        plain_input_dtypes = (torch.int8, torch.float8_e4m3fn, torch.float8_e5m2)
        is_plain = (
            scale.ndim == 1
            and x1.dtype in plain_input_dtypes
            and x2.dtype in plain_input_dtypes
        )
        fp8_dtypes = (torch.float8_e4m3fn, torch.float8_e5m2)
        is_mx_fp8 = x1.dtype in fp8_dtypes and x2.dtype in fp8_dtypes
        is_mx_fp4 = x1_dtype == x2_dtype == _ACL_FLOAT4_E2M1
        is_mx = (
            (is_mx_fp8 or is_mx_fp4)
            and pertoken_scale is not None
            and all(
                tensor.dtype == torch.float8_e8m0fnu
                or (
                    tensor.dtype in (torch.uint8, torch.int8)
                    and _is_e8m0_dtype_hint(dtype_hint)
                )
                for tensor, dtype_hint in (
                    (scale, scale_dtype),
                    (pertoken_scale, pertoken_scale_dtype),
                )
            )
        )
        is_hif4 = x1.dtype == x2.dtype == torch.uint8 and group_sizes == [
            1,
            1,
            HIF4_GROUP_SIZE,
        ]
        keep_transpose = (
            is_perblock
            or is_plain
            or is_mx
            or is_hif4
            or x1.dtype == x2.dtype == torch.int32
        )
        self.scale_axes = (-3, -2) if is_mx or is_hif4 else (-1, -2)
        self.transpose_x1 = (
            keep_transpose and x1.stride(-2) == 1 and x1.stride(-1) == x1.shape[-2]
        )
        self.transpose_x2 = (
            keep_transpose and x2.stride(-2) == 1 and x2.stride(-1) == x2.shape[-2]
        )
        # Plain tensor attributes become graph inputs. Recover their physical
        # views before capture, then express the paired transposes in forward.
        self.x1_storage = x1.transpose(-1, -2) if self.transpose_x1 else None
        self.x2_storage = x2.transpose(-1, -2) if self.transpose_x2 else None
        paired_scales = is_perblock or is_mx or is_hif4
        self.scale_storage = (
            scale.transpose(*self.scale_axes)
            if paired_scales and self.transpose_x2
            else None
        )
        self.pertoken_storage = (
            pertoken_scale.transpose(*self.scale_axes)
            if paired_scales and self.transpose_x1
            else None
        )
        if is_mx:
            # GE can transpose the uint8 carrier before bitcasting it to E8M0.
            if self.scale_storage is not None:
                self.scale_storage = self.scale_storage.view(torch.uint8)
            if self.pertoken_storage is not None:
                self.pertoken_storage = self.pertoken_storage.view(torch.uint8)

    def forward(
        self,
        x1,
        x2,
        scale,
        *,
        offset=None,
        pertoken_scale=None,
        bias=None,
        output_dtype=None,
        x1_dtype=None,
        x2_dtype=None,
        pertoken_scale_dtype=None,
        scale_dtype=None,
        group_sizes=None,
        y_scale=None,
    ):
        if self.transpose_x1:
            x1 = self.x1_storage.transpose(-1, -2)
            if self.pertoken_storage is not None:
                pertoken_scale = self.pertoken_storage.transpose(*self.scale_axes)
        if self.transpose_x2:
            x2 = self.x2_storage.transpose(-1, -2)
            if self.scale_storage is not None:
                scale = self.scale_storage.transpose(*self.scale_axes)
        return self.api(
            x1,
            x2,
            scale,
            offset=offset,
            pertoken_scale=pertoken_scale,
            bias=bias,
            output_dtype=output_dtype,
            x1_dtype=x1_dtype,
            x2_dtype=x2_dtype,
            pertoken_scale_dtype=pertoken_scale_dtype,
            scale_dtype=scale_dtype,
            group_sizes=group_sizes,
            y_scale=y_scale,
        )


class TorchNpuQuantMatmulTestSpec:
    """torch_npu.npu_quant_matmul E2E golden。

    参数签名对齐 torch_npu.npu_quant_matmul schema:
      (x1, x2, scale, *, offset, pertoken_scale, bias,
       output_dtype, x1_dtype, x2_dtype, pertoken_scale_dtype,
       scale_dtype, group_sizes, y_scale) -> Tensor

    Golden 接收逻辑视图，按 stride 判断低位数据的打包轴和 HIF4 scale 的布局。
    output_dtype 使用 torch ScalarType；x1_dtype/x2_dtype 声明 FP4 载体语义。
    """

    compare = staticmethod(compare_qbmm_output)
    tolerance = _CLOSE_STANDARD
    torch_graph = QuantMatmulGraph

    @staticmethod
    def golden(
        x1,
        x2,
        scale,
        *,
        offset=None,
        pertoken_scale=None,
        bias=None,
        output_dtype=None,
        x1_dtype=None,
        x2_dtype=None,
        pertoken_scale_dtype=None,
        scale_dtype=None,
        group_sizes=None,
        y_scale=None,
        fp4_packed_lastdim=None,
        **kwargs,
    ):
        # E2E views already carry the logical transpose. HIF4 restores the
        # physical axes below before calling the shared kernel Golden.
        # 2. output_dtype → dtype 字符串
        out_dtype = _output_dtype_to_str(output_dtype)

        # 3. group_sizes → group_size int
        group_size = _util.pack_group_sizes(group_sizes)

        if (
            x1_dtype == x2_dtype == _TORCH_HIF4
            and scale_dtype == pertoken_scale_dtype == _TORCH_HIF4_SCALE
        ):
            transpose_x1, transpose_x2 = _hif4_e2e_transposes(x1, x2)
            a, b, b_scale, a_scale, bias_np = _util.to_numpy(
                x1, x2, scale, pertoken_scale, bias
            )
            # Recover the storage axes so compute_hif4 can unpack both data and scale.
            if transpose_x1:
                a = a.swapaxes(-1, -2)
                a_scale = a_scale.swapaxes(-3, -2)
            if transpose_x2:
                b = b.swapaxes(-1, -2)
                b_scale = b_scale.swapaxes(-3, -2)
            return compute_hif4(
                a, b, b_scale, a_scale, transpose_x1, transpose_x2, out_dtype, bias_np
            )

        # 4. 委托 ACLNN _kernel_qbmm（绕过 golden() 的 _out_dtype fallback）
        # E2E 模式无 out tensor，output dtype 从 output_dtype 参数获取
        inputs_np = list(_util.to_numpy(x1, x2, scale, offset, pertoken_scale, bias))
        # TTK Promote changes floating-point storage dtypes, but quantization
        # mode and bias placement still depend on the declared input dtypes.
        # The promoted values already represent quantized inputs; restore their
        # types before dispatch. Packed integer carriers must remain byte-exact.
        if kwargs.get("golden_mode") == "Promote":
            for i, declared_dtype in enumerate(kwargs.get("tensor_dtypes", ())[:6]):
                value = inputs_np[i]
                target = _util.dtype_to_np(declared_dtype)
                if (
                    value is not None
                    and value.dtype in (np.float32, np.float64)
                    and target is not None
                ):
                    inputs_np[i] = value.astype(target, copy=False)
        x1_np, x2_np, scale_np, offset_np, pertoken_np, bias_np = inputs_np

        if x1_dtype == 290:
            x1_np = np.ascontiguousarray(x1_np).view(_util.np_hif8)
        if x2_dtype == 290:
            x2_np = np.ascontiguousarray(x2_np).view(_util.np_hif8)
        int4_carrier = (
            _util.dtype_to_str(x1_np.dtype) == "int32"
            and _util.dtype_to_str(x2_np.dtype) == "int32"
        )
        if int4_carrier:
            x1_np = _util.unpack_int32_to_int4(x1_np, -1)
            # A transposed int32 carrier packs eight K elements per word;
            # its logical view is (..., K/8, N), not (..., K, N/8).
            if x2_np.shape[-2] * 8 == x1_np.shape[-1]:
                x2_np = _util.unpack_int32_to_int4(x2_np.swapaxes(-1, -2), -1).swapaxes(
                    -1, -2
                )
            else:
                x2_np = _util.unpack_int32_to_int4(x2_np, -1)

        # Preserve MX dispatch when E8M0 scale values are decoded to float32.
        declared_scale_dtype = None
        if scale_np is not None and _is_e8m0_dtype_hint(scale_dtype):
            scale_np = _util.e8m0_to_float(scale_np)
            declared_scale_dtype = "float8_e8m0"
        if pertoken_np is not None and _is_e8m0_dtype_hint(pertoken_scale_dtype):
            pertoken_np = _util.e8m0_to_float(pertoken_np)

        if fp4_packed_lastdim:
            x1_np = _decode_fp4_carrier(x1_np, x1_dtype, -1, force_packed=True)
            x2_np = _decode_fp4_carrier(x2_np, x2_dtype, -1, force_packed=True)
        else:
            packed = _fp4_axes_and_k(
                x1, x2, x1_np, x2_np, x1_dtype, x2_dtype, pertoken_np, scale_np
            )
            if packed is not None:
                m_expect = None
                n_expect = None
                if pertoken_np is not None and pertoken_np.ndim >= 2:
                    m_expect = pertoken_np.shape[-3 if pertoken_np.ndim >= 3 else -2]
                if scale_np is not None and scale_np.ndim >= 2:
                    n_expect = scale_np.shape[-2 if scale_np.ndim >= 3 else -1]
                a_axis, b_axis, logical_k = packed
                x1_np = _decode_fp4_carrier(
                    x1_np, x1_dtype, a_axis, m_expect if a_axis == -2 else logical_k
                )
                x2_np = _decode_fp4_carrier(
                    x2_np, x2_dtype, b_axis, n_expect if b_axis == -1 else logical_k
                )

        if y_scale is not None:
            # V4 identifies T-CG from the unpacked weight's FP4 dtype.
            if x2_dtype == _ACL_FLOAT4_E2M1 and x2.dtype in (np.uint8, torch.uint8):
                x2_np = x2_np.astype(_util.np_fp4_e2m1)
            (y_scale_np,) = _util.to_numpy(y_scale)
            return _load_v4_aclnn_module()._v4_compute(
                x1_np,
                x2_np,
                bias_np,
                None,
                scale_np,
                y_scale_np,
                None,
                False,
                False,
                group_size,
                out_dtype,
                **kwargs,
            )

        deq_scale, u64_offset = _util.decode_u64_scale(scale_np)
        if u64_offset is not None:
            if offset_np is None:
                offset_np = u64_offset
            elif out_dtype == "int8" and u64_offset.size == 1 and offset_np.size > 1:
                # Match the single offset encoded by customize_inputs for packed scalar scale.
                offset_np = offset_np.reshape(-1)[:1]

        # 从 x1/x2 shape 推断 output shape（用于 determine_quant_mode 的 M/N）
        out_shapes = ((x1_np.shape[-2], x2_np.shape[-1]),) if x1_np.ndim >= 2 else ()

        # Torch encodes static FP32 scales with TransQuantParamV2. The legacy
        # INT8 path keeps the FP32 scale for BF16 output.
        int8_uses_encoded_scale = x1_np.dtype == x2_np.dtype == np.int8 and (
            out_dtype != "bfloat16" or x1_dtype is not None
        )
        encode_float_scale = (
            pertoken_np is None
            and scale_np.dtype == np.float32
            and (
                int8_uses_encoded_scale
                or _util.dtype_to_str(x1_np.dtype) in PERBLOCK_INPUT_DTYPE
            )
        )
        return _kernel_qbmm(
            x1_np,
            x2_np,
            deq_scale,
            offset_np,
            bias_np,
            pertoken_np,
            transpose_x1=False,
            transpose_x2=False,
            group_size=group_size,
            out_dtype=out_dtype,
            out_shapes=out_shapes,
            declared_scale_dtype=declared_scale_dtype,
            force_scale_gen=int4_carrier or encode_float_scale,
            **kwargs,
        )

    @staticmethod
    def customize_inputs(
        x1,
        x2,
        scale,
        *,
        offset=None,
        pertoken_scale=None,
        bias=None,
        output_dtype=None,
        x1_dtype=None,
        x2_dtype=None,
        pertoken_scale_dtype=None,
        scale_dtype=None,
        group_sizes=None,
        y_scale=None,
        **kwargs,
    ):
        """E2E 模式的 customize_inputs（in-place 修改）。

        与 ACLNN customize_inputs 逻辑一致：
        1. E8M0 NaN 清洗
        2. UINT64 scale 合理化重新生成

        HIF4 的 scale 按矩阵转置方向打包后写回输入视图。
        """
        if scale_dtype == pertoken_scale_dtype == _TORCH_HIF4_SCALE:
            transpose_x1, transpose_x2 = _hif4_e2e_transposes(x1, x2)
            a_scale = (
                pertoken_scale.swapaxes(-3, -2) if transpose_x1 else pertoken_scale
            )
            b_scale = scale.swapaxes(-3, -2) if transpose_x2 else scale
            _customize_hif4_scales(a_scale, b_scale, transpose_x1, transpose_x2)
            return
        _customize_inputs_impl(
            x1,
            x2,
            scale,
            offset,
            bias,
            pertoken_scale,
            y_scale=y_scale,
            scale_dtype=scale_dtype,
            pertoken_scale_dtype=pertoken_scale_dtype,
            **kwargs,
        )
        # INT8 output uses requantization parameters, including the enable bit
        # and the signed nine-bit offset carried by UINT64/INT64 scale.
        if output_dtype == 1 and _util.dtype_to_str(scale.dtype) in ("uint64", "int64"):
            scale_np, offset_np = _util.to_numpy(scale, offset)
            if scale_np.size == 1 and offset_np is not None and offset_np.size > 1:
                # The scalar scale has space for a single offset.
                offset_np = offset_np.reshape(-1)[:1]
            packed = _util.pack_u64_scale(_util.u64_to_deq_scale(scale_np), offset_np)
            _util.write_back(scale, packed.astype(scale_np.dtype))


# ============================================================================
# V5 entry (delegates to the v4 golden; loaded lazily to break the v3<->v4 import cycle)
# ============================================================================

_V4_ACLNN_MODULE = None


def _load_v4_aclnn_module():
    global _V4_ACLNN_MODULE
    if _V4_ACLNN_MODULE is None:
        import importlib.util

        path = os.path.normpath(
            os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "../../../quant_batch_matmul_v4/tests/assets/qbmmv4_aclnn_golden.py",
            )
        )
        spec = importlib.util.spec_from_file_location(
            "qbmmv4_aclnn_golden_for_v3_e2e", path
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _V4_ACLNN_MODULE = module
    return _V4_ACLNN_MODULE


class AclnnQuantMatmulV5TestSpec:
    compare = staticmethod(compare_qbmm_output)
    tolerance = _CLOSE_STANDARD
    _impl = None

    @classmethod
    def _load(cls):
        if cls._impl is None:
            import importlib.util

            path = os.path.normpath(
                os.path.join(
                    os.path.dirname(os.path.abspath(__file__)),
                    "../../../quant_batch_matmul_v4/tests/assets/qbmmv4_aclnn_golden.py",
                )
            )
            spec = importlib.util.spec_from_file_location(
                "qbmmv4_aclnn_golden_for_v3", path
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            cls._impl = module.AclnnQuantMatmulV5TestSpec
        return cls._impl

    @staticmethod
    def golden(*args, **kwargs):
        declared_dtypes = kwargs.get(
            "_qbmm_declared_tensor_dtypes", kwargs.get("tensor_dtypes", ())
        )
        if HIF4_SCALE_DTYPE in declared_dtypes[3:4]:
            return AclnnQuantMatmulWeightNzTestSpec.golden(*args, **kwargs)
        return AclnnQuantMatmulV5TestSpec._load().golden(*args, **kwargs)

    @staticmethod
    def customize_inputs(*args, **kwargs):
        if HIF4_SCALE_DTYPE in kwargs.get("tensor_dtypes", ())[3:4]:
            return AclnnQuantMatmulWeightNzTestSpec.customize_inputs(*args, **kwargs)
        return AclnnQuantMatmulV5TestSpec._load().customize_inputs(*args, **kwargs)


# ============================================================================
# TTK spec registry
# ============================================================================


# Public aliases for GEIR fixpipe golden (avoid private helper access).
CLOSE_STANDARD = _CLOSE_STANDARD
pack_u64_scale = _util.pack_u64_scale
u64_to_deq_scale = _util.u64_to_deq_scale
u64_to_offset = _util.u64_to_offset


__spec__ = {
    "quant_batch_matmul_v3": "QuantBatchMatmulV3TestSpec",
    "aclnnQuantMatmulV3": "AclnnQuantMatmulV3TestSpec",
    "aclnnQuantMatmulV4": "AclnnQuantMatmulV4TestSpec",
    "aclnnQuantMatmulV5": "AclnnQuantMatmulV5TestSpec",
    "aclnnQuantMatmulWeightNz": "AclnnQuantMatmulWeightNzTestSpec",
    "torch_npu.npu_quant_matmul": "TorchNpuQuantMatmulTestSpec",
}
