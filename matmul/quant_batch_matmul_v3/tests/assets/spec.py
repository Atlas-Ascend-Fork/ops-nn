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
- aclnn 路径：AclnnQuantMatmulV3/V4/V5/WeightNz TestSpec，统一经 _kernel_qbmm 调用
  qbmmv3_kernel_compute。
- e2e 路径：TorchNpuQuantMatmulTestSpec（torch_npu.npu_quant_matmul），委托
  _kernel_qbmm 计算。
- GEIR 路径：Qbmmv3GraphTestSpec 计算融合图的 MatMul 和 bias，
  Qbmmv3FixpipeGraphTestSpec 打包反量化参数后调用 qbmmv3_kernel_compute。
- ScaleNZ 布局辅助：is_nz / scale_nz_to_nd / storage_view / full_storage /
  aclnn_mx_nz_to_nd，负责 WeightNz 与 MX scale 的 NZ→ND 转换。

Kernel、aclnn、e2e 和 GEIR FixPipe 共享 qbmmv3_kernel_compute。
"""

import ast
import ctypes
import hashlib
import os
import platform
import subprocess
import sys
import tempfile
from functools import lru_cache
from math import prod
from pathlib import Path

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


_dtype_name = lru_cache(maxsize=64)(_util.dtype_to_str)


# Decode byte-sized formats once using the same casts as NumPy's dtype loops.
_QUANTIZED_BYTES = np.arange(256, dtype=np.uint8)
_FP32_LUTS = {
    np.dtype(dtype): _QUANTIZED_BYTES.view(dtype).astype(np.float32)
    for dtype in (
        _util.np_fp8_e4m3,
        _util.np_fp8_e5m2,
        _util.np_fp8_e8m0,
        _util.np_hif8,
        _util.np_fp4_e2m1,
        _util.np_fp4_e1m2,
    )
}


def _operand_to_fp32(operand):
    lut = _FP32_LUTS.get(operand.dtype)
    if lut is None:
        return operand.astype(np.float32, copy=False)
    codes = operand.view(np.uint8)
    if operand.flags.c_contiguous and operand.size >= 1 << 15:
        if operand.size >= 1 << 18:
            backend = _load_golden_backend()
            if backend is not None:
                result = np.empty(operand.shape, dtype=np.float32)
                backend.qbmm_decode_bytes(
                    operand.ctypes.data,
                    lut.ctypes.data,
                    result.ctypes.data,
                    operand.size,
                    _golden_threads(operand.size, 18, 8),
                )
                return result
        return np.take(lut, codes, mode="clip")
    return lut[codes]


def _decode_e8m0_scale(scale):
    if scale.dtype.itemsize == 1:
        return _operand_to_fp32(scale.view(_util.np_fp8_e8m0))
    return _util.e8m0_to_float(scale)


def _sanitize_e8m0_scale(tensor, testcase_name):
    if tensor is None or "float8_e8m0" not in str(tensor.dtype):
        return tensor
    # E8M0 reserves only byte 255 for NaN. Check the backing bytes before
    # asking the shared sanitizer to regenerate a tensor with invalid values.
    codes = (
        tensor.detach().cpu().view(torch.uint8).numpy()
        if isinstance(tensor, torch.Tensor)
        else tensor.view(np.uint8)
    )
    if np.any(codes == 255):
        return _util.sanitize_e8m0_scale(tensor, testcase_name)
    return tensor


def _fast_int_matmul(x1, x2, *, fp32_output=False):
    """Use exact floating-point GEMM for INT4/INT8 dot products within range."""
    k = x1.shape[-1]
    # Each product is at most 2**14 in magnitude. All FP32 partial sums
    # are exact up to 2**24, and FP64 is exact throughout the INT32 range.
    output_type = np.float32 if fp32_output else np.int32
    if k < (1 << 17):
        dtype = np.float32
        if k > 1024:
            a_max = max(-int(x1.min(initial=0)), int(x1.max(initial=0)))
            b_max = max(-int(x2.min(initial=0)), int(x2.max(initial=0)))
            if k * a_max * b_max > 1 << 24:
                dtype = np.float64
        return (np.asarray(x1, dtype=dtype) @ np.asarray(x2, dtype=dtype)).astype(
            output_type, copy=False
        )

    # Retain INT32 wraparound when the dot product can overflow.
    a = np.ascontiguousarray(x1, dtype=np.int32)
    b = np.ascontiguousarray(x2, dtype=np.int32)
    return (
        torch.matmul(torch.from_numpy(a), torch.from_numpy(b))
        .numpy()
        .astype(output_type, copy=False)
    )


def _int8_cube_matmul(x1, x2, bias, *, fp32_output=False):
    """Accumulate with the Cube's INT32 saturation every 32 K elements."""
    limits = np.iinfo(np.int32)
    k = x1.shape[-1]
    max_dot = k * (1 << 14)
    if bias is None and max_dot <= limits.max:
        return _fast_int_matmul(x1, x2, fp32_output=fp32_output)
    bias = np.int32(0) if bias is None else bias
    bias_min, bias_max = bias.min(initial=0), bias.max(initial=0)
    if limits.min + max_dot <= bias_min and bias_max <= limits.max - max_dot:
        fp32_limit = 1 << 24
        if (
            fp32_output
            and bias.dtype == np.int32
            and -fp32_limit + max_dot <= bias_min
            and bias_max <= fp32_limit - max_dot
        ):
            # Every possible integer dot and biased sum fits in exact FP32.
            return _fast_int_matmul(x1, x2, fp32_output=True) + np.asarray(
                bias, dtype=np.float32
            )
        return _fast_int_matmul(x1, x2) + bias

    # When all products have the same sign, intermediate saturation is
    # equivalent to saturation after the complete dot product.
    x1_one_sign = x1.min(initial=0) == 0 or x1.max(initial=0) == 0
    x2_one_sign = x2.min(initial=0) == 0 or x2.max(initial=0) == 0
    if x1_one_sign and x2_one_sign:
        acc = np.asarray(x1, dtype=np.float64) @ np.asarray(x2, dtype=np.float64)
        return np.clip(acc + bias, limits.min, limits.max).astype(np.int32)

    batch_shape = np.broadcast_shapes(x1.shape[:-2], x2.shape[:-2])
    matmul_shape = batch_shape + (x1.shape[-2], x2.shape[-1])
    result_shape = np.broadcast_shapes(matmul_shape, bias.shape)
    acc = np.broadcast_to(bias, result_shape).astype(np.float64)
    cube_k = 32
    for start in range(0, k, cube_k):
        end = start + cube_k
        a_block = x1[..., start:end].astype(np.float32)
        b_block = x2[..., start:end, :].astype(np.float32)
        acc += a_block @ b_block
        np.clip(acc, limits.min, limits.max, out=acc)
    return acc.astype(np.int32)


def _float_cube_matmul(x1, x2, bias, k_step=32):
    """Seed the FP32 Cube accumulator with bias before the first K group."""
    if bias is None:
        return x1 @ x2

    acc = np.asarray(bias, dtype=np.float32)
    if x1.shape[-1] == 0:
        return acc
    partial = x1[..., :k_step] @ x2[..., :k_step, :]
    acc = acc + partial
    for start in range(k_step, x1.shape[-1], k_step):
        k_slice = slice(start, start + k_step)
        np.matmul(x1[..., k_slice], x2[..., k_slice, :], out=partial)
        acc += partial
    return acc


def _fp8_cube_matmul_rtz(x1, x2):
    """Carry the FP32 Cube accumulator across 32-element FP8 groups."""
    m, k = x1.shape
    n = x2.shape[-1]
    if k == 1:
        # One FP8 product is already exact in FP32.
        acc = x1 @ x2
        acc += np.float32(0)
        return acc
    acc = np.zeros((m, n), dtype=np.float32)
    if acc.size == 0:
        return acc

    # Widen the shared operand once and the left operand one row chunk at a time.
    x2 = x2.astype(np.float64, order="K", copy=False)
    k_group = 32
    rows_per_chunk = max(1, _OUTPUT_CHUNK_SIZE // n)
    scratch = np.empty((min(m, rows_per_chunk), n), dtype=np.float64)
    # Every nonzero finite sum of FP8 products is normal in FP32 here.
    # Dropping the 29 extra mantissa bits before narrowing rounds toward zero.
    mantissa_mask = np.uint64(0xFFFFFFFFE0000000)
    for row_start in range(0, m, rows_per_chunk):
        rows = slice(row_start, row_start + rows_per_chunk)
        a_rows = x1[rows].astype(np.float64, order="K", copy=False)
        acc_rows = acc[rows]
        partial = scratch[: acc_rows.shape[0]]
        partial_bits = partial.view(np.uint64)
        for k_start in range(0, k, k_group):
            group = slice(k_start, k_start + k_group)
            np.matmul(a_rows[:, group], x2[group, :], out=partial)
            partial += acc_rows
            partial_bits &= mantissa_mask
            np.copyto(acc_rows, partial, casting="unsafe")
    return acc


def _live_ttk_tiling(caller):
    """Read the selected tiling from the current TTK kernel call, if unambiguous."""
    # The TTK Kernel function dispatcher has the parsed tiling in its case
    # context, but does not yet pass it to custom Golden functions.
    if (
        caller.f_globals.get("__name__") != "ttk.core_modules.kernel.golden"
        or caller.f_code.co_name != "_call_custom_golden"
    ):
        return None
    testcase = caller.f_locals.get("context")
    tilings = set()
    for mode in ("dyn", "cst", "bin"):
        result = getattr(testcase, f"{mode}_compile_result", None)
        if result is not None and result.compile_success():
            data = getattr(testcase, f"{mode}_tuple_tiling_data", None)
            tilings.add((result.tiling_key, result.block_dim, data))
    # TTK shares one Golden across the enabled modes.
    if len(tilings) != 1:
        return None
    key, block_dim, data = tilings.pop()
    if key is None or data is None:
        return None
    return {"tiling_key": key, "block_dim": block_dim, "tiling_data": data}


def _compute_pertensor_streamk(
    x1,
    x2,
    scale,
    x1_scale,
    bias,
    is_bias_vec,
    is_int,
    y_dtype,
    tiling,
    *,
    use_hif8_cube=False,
):
    """Mirror the Blaze DP tiles and split-K tiles of a per-tensor kernel."""
    # QuantBatchMatmulV3StreamKBasicAPITilingData: 22 words of data params
    # followed by BasicAPICubeTiling, StreamKBasicAPIParams and SlidingWindowParams.
    block_dim = tiling["block_dim"]
    data = tiling["tiling_data"]
    cube_offset = 22
    streamk_offset = cube_offset + 10
    window_offset = streamk_offset + 4
    base_m = data[cube_offset + 3]
    base_n = data[cube_offset + 4]
    single_core_k = data[streamk_offset]
    window_len = data[window_offset + 6]
    m, k = x1.shape[-2:]
    n = x2.shape[-1]
    m_tiles, n_tiles = _util.ceil_div(m, base_m), _util.ceil_div(n, base_n)
    tile_count = m_tiles * n_tiles
    dp_tiles = tile_count - tile_count % block_dim

    cube_bias = None if is_bias_vec else bias
    vector_bias = bias if is_bias_vec else None
    if not is_bias_vec:
        if x1_scale is not None:
            scale = scale * x1_scale
            x1_scale = None
        scale = _util.scale_generate(scale)
    if not is_int:
        x1, x2 = _operand_to_fp32(x1), _operand_to_fp32(x2)
    cube_matmul = _int8_cube_matmul if is_int else _float_cube_matmul
    if use_hif8_cube:
        cube_matmul = _hif8_cube_matmul

    if dp_tiles:
        out = compute_tc(
            cube_matmul(x1, x2, cube_bias),
            scale,
            False,
            "float32",
        )
        if is_int and y_dtype == "float16":
            np.clip(out, -_FP16_MAX, _FP16_MAX, out=out)
    else:
        batch_shape = np.broadcast_shapes(x1.shape[:-2], x2.shape[:-2])
        out = np.empty(batch_shape + (m, n), dtype=np.float32)

    # The scheduler visits the tiles in sliding windows along M, reversing
    # the N traversal on alternate windows. Only the last round uses split K.
    window = min(window_len or 4, m_tiles)
    last_row = m_tiles // window - 1
    for tile_idx in range(dp_tiles, tile_count):
        row = min(tile_idx // (n_tiles * window), last_row)
        row_start = row * window
        tile_offset = tile_idx - row_start * n_tiles
        row_height = window if row < last_row else m_tiles - row_start
        n_tile, m_offset = divmod(tile_offset, row_height)
        if row % 2:
            n_tile = n_tiles - n_tile - 1
        m_tile = row_start + m_offset
        rows = slice(m_tile * base_m, (m_tile + 1) * base_m)
        cols = slice(n_tile * base_n, (n_tile + 1) * base_n)

        first_bias = cube_bias[..., cols] if cube_bias is not None else None
        a, b = x1[..., rows, :], x2[..., :, cols]
        acc = cube_matmul(a[..., :single_core_k], b[..., :single_core_k, :], first_bias)
        # The AIV reduces the raw workspace values before applying scale.
        for start in range(single_core_k, k, single_core_k):
            chunk = slice(start, start + single_core_k)
            acc += cube_matmul(a[..., chunk], b[..., chunk, :], None)
        tile_bias = vector_bias[..., cols] if vector_bias is not None else None
        out[..., rows, cols] = compute_tc(
            acc, scale, False, "float32", pertoken_scale=x1_scale, vector_bias=tile_bias
        )
    return _cast_epilogue_output(out, y_dtype)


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
_DT_INT8 = 2
_CANN_OUTPUT_DTYPES = {
    0: "float32",
    1: "float16",
    _DT_INT8: "int8",
    3: "int32",
    27: "bfloat16",
    34: "hifloat8",
}
HIF4_SCALE_DTYPE = "hifloat4_scale"
HIF4_GROUP_SIZE = 64
HIF4_WEIGHT_NZ_C0 = 64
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


def _hif4_weight_c0(dtype):
    # HIF4 WeightNZ stores 64 values per row, or 32 bytes in a packed carrier.
    if dtype in (np.uint8, torch.uint8):
        return HIF4_WEIGHT_NZ_C0 // 2
    return HIF4_WEIGHT_NZ_C0


def _kernel_hif4_weight_nz_to_nd(weight, logical_shape):
    """Crop an NZ weight using the kernel's origin shape in HIF4 elements."""
    c0 = _hif4_weight_c0(weight.dtype)
    if weight.shape[-2:] != (16, c0):
        raise ValueError(f"HIF4 WeightNZ storage must end in (16, {c0})")
    if logical_shape is not None and weight.dtype == np.uint8:
        logical_shape = (*logical_shape[:-1], logical_shape[-1] // 2)
    return _util.nz_to_nd(weight, logical_shape)


def aclnn_mx_nz_to_nd(tensor, *, scale=False, declared_dtype=None, weight_c0=None):
    """Decode WeightNZ or MX ScaleNZ from the backing storage."""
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
        "hifloat4": _hif4_weight_c0(tensor.dtype),
        "float8_e4m3fn": 32,
        "float8_e5m2": 32,
        "int8": 32,
        "hifloat8": 32,
    }
    c0 = weight_c0 if weight_c0 is not None else c0_by_dtype.get(dtype)
    if c0 is None:
        raise ValueError(f"WeightNZ helper does not support {dtype}")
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
    if pertoken_scale is None:
        return tensor_mode
    if pertoken_scale.ndim != 1:
        # INT8 per-K-tile follows the same grouped accumulation as PerBlock.
        if (
            (is_fp8_hif8 or x1_dtype == "int8")
            and scale_dtype == "float32"
            and scale.ndim > 1
            and (scale.ndim > 2 or scale.shape[0] != 1 or group_size_n > 1)
            and x1_scale_dtype == "float32"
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
        factors = scale.reshape(scale.shape[:-2] + (scale.shape[-2] * 2,))[
            ..., :groups, None
        ]
    else:
        # Keep the non-K factors contiguous for K-first operands.
        factors = np.ascontiguousarray(scale.swapaxes(-1, -2)).reshape(
            scale.shape[:-3] + (scale.shape[-3] * 2, scale.shape[-2])
        )[..., :groups, None, :]
    if k == padded_k and matrix.size >= 1 << 18 and matrix.flags.c_contiguous:
        lookup = _FP32_LUTS.get(matrix.dtype)
        if k_axis == -1:
            width = 1
            factor_shape = (*matrix.shape[:-1], groups, 1)
        else:
            width = matrix.shape[-1]
            factor_shape = (*matrix.shape[:-2], groups, 1, width)
        if lookup is not None and factors.shape == factor_shape:
            backend = _load_golden_backend()
            if backend is not None:
                scaled = np.empty(matrix.shape, dtype=np.float32)
                factors = np.ascontiguousarray(factors)
                backend.qbmm_scale_mx_bytes(
                    matrix.ctypes.data,
                    lookup.ctypes.data,
                    factors.ctypes.data,
                    scaled.ctypes.data,
                    matrix.size // (32 * width),
                    width,
                    _golden_threads(matrix.size, 18, 8),
                )
                return scaled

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
    2. 用可选的 FP32 bias 初始化 Cube 累加器
    3. 每 32 个 K 元素应用一对 E8M0 scale 并累加
    4. cast 到 y_dtype
    """
    if transpose_x1:
        x1 = x1.swapaxes(-1, -2)
        x1_scale = x1_scale.swapaxes(-3, -2)
    if transpose_x2:
        x2 = x2.swapaxes(-1, -2)
        x2_scale = x2_scale.swapaxes(-3, -2)

    x1_scale = _operand_to_fp32(x1_scale)
    x2_scale = _operand_to_fp32(x2_scale)
    # FP8 finite magnitudes range from 2**-16 to below 2**16. In this scale
    # interval the scaled products stay normal and their sum fits in FP32.
    max_fast_exponent = (96 - x1.shape[-1].bit_length()) // 2
    if bias is None and all(
        np.all((scale >= 2.0**-47) & (scale <= 2.0**max_fast_exponent))
        for scale in (x1_scale, x2_scale)
    ):
        y = _apply_mx_scale(x1, x1_scale) @ _apply_mx_scale(x2, x2_scale, k_axis=-2)
    else:
        y = _compute_mx_with_combined_exponents(x1, x2, x1_scale, x2_scale, bias)
    return _cast_epilogue_output(y, y_dtype)


def _compute_mx_with_combined_exponents(x1, x2, x1_scale, x2_scale, bias):
    """Apply both E8M0 exponents to each 32-element dot product."""
    a, b = _operand_to_fp32(x1), _operand_to_fp32(x2)
    a_scale = x1_scale.reshape(x1_scale.shape[:-2] + (-1,))
    b_scale = x2_scale.swapaxes(-1, -2).reshape(x2_scale.shape[:-3] + (-1, b.shape[-1]))
    a_mantissa, a_exp = np.frexp(a_scale)
    b_mantissa, b_exp = np.frexp(b_scale)
    seed = None if bias is None else np.asarray(bias, dtype=np.float32)
    if a.shape[-1] == 0:
        return seed
    dot_shape = np.broadcast_shapes(a.shape[:-2], b.shape[:-2]) + (
        a.shape[-2],
        b.shape[-1],
    )
    result_shape = np.broadcast_shapes(
        dot_shape,
        a_scale.shape[:-1] + (1,),
        b_scale.shape[:-2] + (1, b.shape[-1]),
        () if seed is None else seed.shape,
    )
    partial = np.empty(dot_shape, dtype=np.float32)
    term = np.empty(result_shape, dtype=np.float64)
    acc = np.empty(result_shape, dtype=np.float32)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for group, start in enumerate(range(0, a.shape[-1], 32)):
            k_slice = slice(start, start + 32)
            np.matmul(a[..., k_slice], b[..., k_slice, :], out=partial)
            # frexp uses a mantissa of 0.5 for each finite E8M0 factor.
            mantissa = a_mantissa[..., group, None] * b_mantissa[..., group, None, :]
            exponent = a_exp[..., group, None] + b_exp[..., group, None, :]
            # Round the sum after applying the exponent. An overflowing term
            # is still finite in the multiplication when the accumulator is Inf.
            np.multiply(partial, mantissa, out=term, dtype=np.float64)
            np.ldexp(term, exponent, out=term)
            previous = acc if group else seed
            if previous is not None:
                np.add(previous, term, out=term)
            np.copyto(acc, term, casting="unsafe")
    return acc


def _compute_x2_pergroup(
    x1, x2, scale, group_size_k, bias, *, saturate_group_fp16: bool
):
    """Apply the weight scale per K group, then run the vector epilogue."""
    out = None
    for group, start in enumerate(range(0, x1.shape[-1], group_size_k)):
        k_slice = slice(start, start + group_size_k)
        raw = _fast_int_matmul(x1[..., k_slice], x2[..., k_slice, :], fp32_output=True)
        partial = raw * scale[..., group, None, :]
        if saturate_group_fp16:
            # VDEQF16 writes each group to an FP16 slot before the AIV sum.
            partial = _cast_fixpipe_fp16(partial).astype(np.float32)
        if out is None:
            out = partial
        else:
            out += partial
    if bias is not None:
        out += np.asarray(bias, dtype=np.float32)
    return _cast_epilogue_output(out, "float16")


def _compute_fp8_fp4_pergroup(
    x1,
    x2,
    scale,
    scale_dtype,
    y_scale,
    bias,
    transpose_x1,
    transpose_x2,
    group_size,
    y_dtype,
):
    """Apply the weight scale in FP16/BF16 and round the weight to FP8."""
    a = x1.swapaxes(-1, -2) if transpose_x1 else x1
    b = x2.swapaxes(-1, -2) if transpose_x2 else x2
    scale = scale.swapaxes(-1, -2) if transpose_x2 else scale
    group_k = _util.get_effective_group_size(group_size)
    scale = np.repeat(scale, group_k, axis=-2)[..., : b.shape[-2], :]
    scale_type = _util.np_bfloat16 if scale_dtype == "bfloat16" else np.float16
    weight = _operand_to_fp32(b).astype(scale_type) * scale.astype(scale_type)
    weight = weight.astype(x1.dtype)
    output_scale = _util.u64_to_deq_scale(y_scale).reshape(-1)[: b.shape[-1]]
    return compute_tc(
        _operand_to_fp32(a) @ _operand_to_fp32(weight),
        output_scale,
        False,
        y_dtype,
        vector_bias=bias,
    )


def _compute_int4_asymmetric_pergroup(
    x1, x2, x1_scale, x2_scale, x2_offset, transpose_x1, transpose_x2, y_dtype
):
    """Subtract the per-group weight zero point before applying the scales."""
    a = x1.swapaxes(-1, -2) if transpose_x1 else x1
    b = x2.swapaxes(-1, -2) if transpose_x2 else x2
    x2_offset = np.asarray(x2_offset, dtype=np.float32)
    batch_shape = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    out = np.zeros(batch_shape + (a.shape[-2], b.shape[-1]), dtype=np.float32)
    group_k = 256
    for group, start in enumerate(range(0, a.shape[-1], group_k)):
        k_slice = slice(start, start + group_k)
        a_group = a[..., k_slice]
        dot = _fast_int_matmul(a_group, b[..., k_slice, :], fp32_output=True)
        a_sum = a_group.sum(axis=-1, keepdims=True, dtype=np.float32)
        correction = a_sum * x2_offset[..., group, None, :]
        out += (dot - correction) * x2_scale[..., group, None, :]
    return _cast_epilogue_output(out * x1_scale[..., :, :1], y_dtype)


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
    batch = matrix.shape[:-2]
    if words.shape[:-2] != batch:
        raise ValueError(
            f"HIF4 scale batch {words.shape[:-2]} must match its operand batch {batch}"
        )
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
    # Apply each scale in its operand's batch shape. Matmul right-aligns and
    # broadcasts those batch shapes after dequantization.
    a = _apply_hif4_scale(x1, _hif4_scale_words(x1_scale, packed=transpose_x1))
    b = _apply_hif4_scale(
        x2, _hif4_scale_words(x2_scale, packed=not transpose_x2)
    ).swapaxes(-1, -2)

    if bias is not None:
        n = b.shape[-1]
        batch = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
        # A 1D bias is shared by all output batches. A 3D bias addresses
        # each batch of a 3D output separately.
        if bias.shape != (n,) and (len(batch) != 1 or bias.shape != (*batch, 1, n)):
            raise ValueError(
                f"Invalid HIF4 bias shape {bias.shape} for batch {batch}, N={n}"
            )
        # TTK Promote can pass the original FP32 bias in a float64 array.
        bias = np.asarray(bias, dtype=np.float32)
    y = _float_cube_matmul(a, b, bias, k_step=HIF4_GROUP_SIZE)
    return _cast_epilogue_output(y, y_dtype)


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


def _hif8_aligned_sum(values, fraction_bits):
    """Truncate each term toward zero at the largest term's exponent."""
    _, exponent = np.frexp(np.max(np.abs(values), axis=-1, keepdims=True))
    step = np.ldexp(1.0, exponent - 1 - fraction_bits)
    return np.trunc(values / step).sum(axis=-1) * step[..., 0]


def _hif8_perblock_cube_matmul(x1, x2, out, bias=None):
    """Model one unscaled dot product on the Ascend950 HiFloat8 Cube."""
    m, k = x1.shape[-2:]
    n = x2.shape[-1]
    batch_shape = out.shape[:-2]
    x1 = np.broadcast_to(x1, batch_shape + (m, k))
    x2 = np.broadcast_to(x2, batch_shape + (k, n))
    if bias is not None:
        bias = np.broadcast_to(bias, out.shape)
    lanes = 16
    k_step = 2 * lanes
    # Tile the CPU work so the temporary products do not grow with M or N.
    tile = 128
    for batch in np.ndindex(batch_shape):
        for row in range(0, m, tile):
            rows = slice(row, row + tile)
            a = x1[batch][rows].astype(np.float64)
            for col in range(0, n, tile):
                cols = slice(col, col + tile)
                b = x2[batch][:, cols].T.astype(np.float64)
                acc = out[batch][rows, cols]
                if bias is None:
                    acc.fill(0)
                else:
                    acc[:] = bias[batch][rows, cols]
                for start in range(0, k, k_step):
                    # Products in each 16-lane group share an exponent.
                    first = slice(start, start + lanes)
                    partial = _hif8_aligned_sum(
                        a[:, None, first] * b[None, :, first], 18
                    )
                    if start + lanes < k:
                        second = slice(start + lanes, start + k_step)
                        upper = _hif8_aligned_sum(
                            a[:, None, second] * b[None, :, second], 18
                        )
                        partial = _hif8_aligned_sum(
                            np.stack((partial, upper), axis=-1), 23
                        )
                    # Keep the FP32 accumulator between 32-element K steps.
                    acc[:] = _hif8_aligned_sum(np.stack((acc, partial), axis=-1), 23)


_HIF8_CUBE_SOURCE = r"""
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

enum { LANES = 16, COLUMNS = 16 };

static inline uint32_t float_bits(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static inline float bits_float(uint32_t bits)
{
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static inline float exponent_step(float peak, int fraction_bits)
{
    uint32_t exponent = float_bits(peak) & 0x7f800000;
    // frexp(0) returns an exponent of zero, so the reference uses 2**-1.
    exponent = exponent ? exponent : 0x3f000000;
    return bits_float(exponent - ((uint32_t)fraction_bits << 23));
}

static inline double aligned_add(double a, double b)
{
    double abs_a = fabs(a), abs_b = fabs(b);
    double peak = abs_a > abs_b ? abs_a : abs_b;
    uint64_t exponent;
    memcpy(&exponent, &peak, sizeof(exponent));
    exponent &= UINT64_C(0x7ff0000000000000);
    exponent = exponent ? exponent : UINT64_C(0x3fe0000000000000);
    uint64_t step_bits = exponent - (UINT64_C(23) << 52);
    uint64_t inverse_bits = UINT64_C(0x7fe0000000000000) - step_bits;
    double step, inverse;
    memcpy(&step, &step_bits, sizeof(step));
    memcpy(&inverse, &inverse_bits, sizeof(inverse));
    return (trunc(a * inverse) + trunc(b * inverse)) * step;
}

#if defined(__AVX512F__)
static inline __m512 dot16_columns(const float *a, const float *b, size_t n)
{
    const __m512i absolute = _mm512_set1_epi32(0x7fffffff);
    __m512 products[LANES];
    __m512 peak[4] = {0};
    #pragma GCC unroll 16
    for (size_t k = 0; k < LANES; ++k) {
        __m512 product = _mm512_mul_ps(_mm512_set1_ps(a[k]), _mm512_loadu_ps(b + k * n));
        __m512 magnitude = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(product), absolute));
        products[k] = product;
        peak[k % 4] = _mm512_max_ps(peak[k % 4], magnitude);
    }

    __m512 maximum = _mm512_max_ps(_mm512_max_ps(peak[0], peak[1]), _mm512_max_ps(peak[2], peak[3]));
    __m512i exponent = _mm512_and_si512(_mm512_castps_si512(maximum), _mm512_set1_epi32(0x7f800000));
    // A zero group stays zero for any normal step.
    exponent = _mm512_max_epu32(exponent, _mm512_set1_epi32(19 << 23));
    __m512i step = _mm512_sub_epi32(exponent, _mm512_set1_epi32(18 << 23));
    __m512 inverse = _mm512_castsi512_ps(_mm512_sub_epi32(_mm512_set1_epi32(0x7f000000), step));
    __m512i sum[4] = {0};
    #pragma GCC unroll 16
    for (size_t k = 0; k < LANES; ++k) {
        __m512i aligned = _mm512_cvttps_epi32(_mm512_mul_ps(products[k], inverse));
        sum[k % 4] = _mm512_add_epi32(sum[k % 4], aligned);
    }
    __m512i total = _mm512_add_epi32(_mm512_add_epi32(sum[0], sum[1]), _mm512_add_epi32(sum[2], sum[3]));
    return _mm512_mul_ps(_mm512_cvtepi32_ps(total), _mm512_castsi512_ps(step));
}
#endif

#if defined(__AVX512CD__)
static inline __m512i column_exponents(__m512 values)
{
    __m512i bits = _mm512_and_si512(_mm512_castps_si512(values), _mm512_set1_epi32(0x7f800000));
    return _mm512_srli_epi32(bits, 23);
}

static inline __m512i accumulator_step(__m512i exponents)
{
    exponents = _mm512_max_epi32(exponents, _mm512_set1_epi32(24));
    return _mm512_slli_epi32(_mm512_sub_epi32(exponents, _mm512_set1_epi32(23)), 23);
}

static inline __m512i accumulator_units(__m512 values, __m512i step)
{
    __m512 inverse = _mm512_castsi512_ps(_mm512_sub_epi32(_mm512_set1_epi32(0x7f000000), step));
    return _mm512_cvttps_epi32(_mm512_mul_ps(values, inverse));
}

static inline __m512 accumulate_column_pair(__m512 acc, __m512 lower, __m512 upper)
{
    __m512i pair_exp = _mm512_max_epi32(column_exponents(lower), column_exponents(upper));
    __m512i pair_step = accumulator_step(pair_exp);
    __m512i pair = _mm512_add_epi32(accumulator_units(lower, pair_step), accumulator_units(upper, pair_step));
    __m512i magnitude = _mm512_abs_epi32(pair);
    // Keep the exact 25-bit pair until it shares an exponent with the FP32 accumulator.
    __m512i exponent = _mm512_sub_epi32(_mm512_add_epi32(pair_exp, _mm512_set1_epi32(8)),
                                      _mm512_lzcnt_epi32(magnitude));
    exponent = _mm512_maskz_mov_epi32(_mm512_test_epi32_mask(magnitude, magnitude), exponent);
    exponent = _mm512_max_epi32(exponent, column_exponents(acc));
    __m512i shift = _mm512_sub_epi32(exponent, pair_exp);
    __m512i scaled = _mm512_or_si512(
        _mm512_srlv_epi32(magnitude, shift),
        _mm512_sllv_epi32(magnitude, _mm512_sub_epi32(_mm512_setzero_si512(), shift)));
    __m512i sign = _mm512_srai_epi32(pair, 31);
    scaled = _mm512_sub_epi32(_mm512_xor_si512(scaled, sign), sign);
    __m512i step = accumulator_step(exponent);
    __m512i total = _mm512_add_epi32(accumulator_units(acc, step), scaled);
    return _mm512_mul_ps(_mm512_cvtepi32_ps(total), _mm512_castsi512_ps(step));
}
#endif

static inline void dot16(const float *a, const float *b, size_t n,
                         size_t lanes, size_t width, float *sum)
{
#if defined(__AVX512F__)
    if (width == COLUMNS && lanes == LANES) {
        _mm512_storeu_ps(sum, dot16_columns(a, b, n));
        return;
    }
#endif
    float products[LANES][COLUMNS];
    float peak[COLUMNS] = {0};
    for (size_t k = 0; k < lanes; ++k) {
        #pragma omp simd
        for (size_t j = 0; j < width; ++j) {
            float product = a[k] * b[k * n + j];
            products[k][j] = product;
            float magnitude = fabsf(product);
            peak[j] = magnitude > peak[j] ? magnitude : peak[j];
        }
    }

    float step[COLUMNS], inverse[COLUMNS];
    #pragma omp simd
    for (size_t j = 0; j < width; ++j) {
        step[j] = exponent_step(peak[j], 18);
        inverse[j] = bits_float(0x7f000000 - float_bits(step[j]));
        sum[j] = 0;
    }
    // A HiF8 product is exact in FP32. An aligned term has 19 bits, so
    // all partial sums of the 16 aligned terms are also exact in FP32.
    for (size_t k = 0; k < lanes; ++k) {
        #pragma omp simd
        for (size_t j = 0; j < width; ++j) {
            sum[j] += truncf(products[k][j] * inverse[j]);
        }
    }
    #pragma omp simd
    for (size_t j = 0; j < width; ++j) {
        sum[j] *= step[j];
    }
}

static inline void cube_tile(const float *a, const float *b, float *out,
                             size_t k, size_t n, size_t width, const float *bias)
{
    float acc[COLUMNS] = {0};
    size_t start = 0;
    if (bias) {
        memcpy(acc, bias, width * sizeof(float));
    }
#if defined(__AVX512CD__)
    if (width == COLUMNS) {
        __m512 acc_columns = _mm512_loadu_ps(acc);
        for (; start + 2 * LANES <= k; start += 2 * LANES) {
            __m512 lower = dot16_columns(a + start, b + start * n, n);
            __m512 upper = dot16_columns(a + start + LANES, b + (start + LANES) * n, n);
            acc_columns = accumulate_column_pair(acc_columns, lower, upper);
        }
        _mm512_storeu_ps(acc, acc_columns);
    }
#endif
    for (; start < k; start += 2 * LANES) {
        size_t remaining = k - start;
        float lower[COLUMNS], upper[COLUMNS];
        dot16(a + start, b + start * n, n, remaining < LANES ? remaining : LANES, width, lower);
        if (remaining > LANES) {
            size_t lanes = remaining - LANES;
            dot16(a + start + LANES, b + (start + LANES) * n, n,
                  lanes < LANES ? lanes : LANES, width, upper);
            #pragma omp simd
            for (size_t j = 0; j < width; ++j) {
                // The pair can require 25 bits before alignment with the accumulator.
                acc[j] = (float)aligned_add(acc[j], aligned_add(lower[j], upper[j]));
            }
        } else {
            #pragma omp simd
            for (size_t j = 0; j < width; ++j) {
                acc[j] = (float)aligned_add(acc[j], lower[j]);
            }
        }
    }
    memcpy(out, acc, width * sizeof(float));
}

static inline void cube_tile_with_nonfinite(const float *a, const float *b,
                                            const uint8_t *b_nonfinite, float *out,
                                            size_t k, size_t width, const float *bias)
{
    unsigned special[COLUMNS] = {0};
    for (size_t i = 0; i < k; ++i) {
        if (!b_nonfinite[i] && isfinite(a[i])) {
            continue;
        }
        #pragma omp simd
        for (size_t j = 0; j < width; ++j) {
            uint32_t bits = float_bits(a[i] * b[i * COLUMNS + j]);
            uint32_t magnitude = bits & 0x7fffffff;
            // Bit 0 denotes +Inf, bit 1 denotes -Inf. NaN sets both bits.
            special[j] |= magnitude > 0x7f800000 ? 3 :
                magnitude == 0x7f800000 ? 1 + (bits >> 31) : 0;
        }
    }
    for (size_t j = 0; j < width; ++j) {
        if (!special[j]) {
            // The SIMD lanes are independent. Replace the nonfinite lanes below.
            cube_tile(a, b, out, k, COLUMNS, COLUMNS, bias);
            break;
        }
    }
    // Exponent alignment leaves infinities unchanged. An invalid product
    // or a sum of opposing infinities makes the entire K block NaN.
    for (size_t j = 0; j < width; ++j) {
        if (special[j]) {
            out[j] = special[j] == 1 ? INFINITY :
                special[j] == 2 ? -INFINITY : NAN;
        }
    }
}

static inline float vector_dot16(const void *a, size_t offset, const float *b,
                                 size_t lanes, const float *lookup)
{
#if defined(__AVX512F__)
    if (lanes == LANES) {
        __m512 values;
        if (lookup) {
            __m128i packed = _mm_loadu_si128((const __m128i *)((const uint8_t *)a + offset));
            __m128i inf = _mm_cmpeq_epi8(_mm_and_si128(packed, _mm_set1_epi8(0x7f)), _mm_set1_epi8(0x6f));
            __m128i nan = _mm_cmpeq_epi8(packed, _mm_set1_epi8((char)0x80));
            if (_mm_movemask_epi8(_mm_or_si128(inf, nan))) {
                return NAN;
            }
            values = _mm512_i32gather_ps(_mm512_cvtepu8_epi32(packed), lookup, sizeof(float));
        } else {
            values = _mm512_loadu_ps((const float *)a + offset);
        }
        __m512 products = _mm512_mul_ps(values, _mm512_loadu_ps(b));
        __m512i magnitude = _mm512_and_si512(_mm512_castps_si512(products), _mm512_set1_epi32(0x7fffffff));
        float step = exponent_step(_mm512_reduce_max_ps(_mm512_castsi512_ps(magnitude)), 18);
        float inverse = bits_float(0x7f000000 - float_bits(step));
        __m512i terms = _mm512_cvttps_epi32(_mm512_mul_ps(products, _mm512_set1_ps(inverse)));
        return (float)_mm512_reduce_add_epi32(terms) * step;
    }
#endif
    float decoded[LANES];
    const float *a_values;
    if (lookup) {
        const uint8_t *codes = (const uint8_t *)a + offset;
        #pragma omp simd
        for (size_t i = 0; i < lanes; ++i) {
            decoded[i] = lookup[codes[i]];
        }
        a_values = decoded;
    } else {
        a_values = (const float *)a + offset;
    }
    float products[LANES], peak = 0;
    #pragma omp simd reduction(max:peak)
    for (size_t i = 0; i < lanes; ++i) {
        float product = a_values[i] * b[i];
        products[i] = product;
        float magnitude = fabsf(product);
        peak = magnitude > peak ? magnitude : peak;
    }
    float step = exponent_step(peak, 18);
    float inverse = bits_float(0x7f000000 - float_bits(step));
    float sum = 0;
    #pragma omp simd reduction(+:sum)
    for (size_t i = 0; i < lanes; ++i) {
        sum += truncf(products[i] * inverse);
    }
    return sum * step;
}

static inline float cube_vector(const void *a, size_t offset, const float *b,
                                size_t k, const float *lookup, float acc)
{
    for (size_t start = 0; start < k; start += 2 * LANES) {
        size_t remaining = k - start;
        double partial = vector_dot16(a, offset + start, b + start,
                                      remaining < LANES ? remaining : LANES, lookup);
        if (remaining > LANES) {
            size_t lanes = remaining - LANES;
            float upper = vector_dot16(a, offset + start + LANES, b + start + LANES,
                                       lanes < LANES ? lanes : LANES, lookup);
            partial = aligned_add(partial, upper);
        }
        acc = (float)aligned_add(acc, partial);
    }
    return acc;
}

void qbmm_decode_bytes(const uint8_t *codes, const float *lookup, float *out,
                       size_t size, int threads)
{
    #pragma omp parallel for simd if (threads > 1) num_threads(threads) schedule(static)
    for (size_t i = 0; i < size; ++i) {
        out[i] = lookup[codes[i]];
    }
}

void qbmm_scale_mx_bytes(const uint8_t *codes, const float *lookup, const float *scale,
                        float *out, size_t groups, size_t width, int threads)
{
    #pragma omp parallel for if (threads > 1) num_threads(threads) schedule(static)
    for (size_t group = 0; group < groups; ++group) {
        size_t start = group * 32 * width;
        const float *factors = scale + group * width;
        if (width == 1) {
            #pragma omp simd
            for (size_t i = 0; i < 32; ++i) {
                out[start + i] = lookup[codes[start + i]] * factors[0];
            }
        } else {
            for (size_t i = 0; i < 32; ++i) {
                #pragma omp simd
                for (size_t j = 0; j < width; ++j) {
                    size_t index = start + i * width + j;
                    out[index] = lookup[codes[index]] * factors[j];
                }
            }
        }
    }
}

ptrdiff_t qbmm_cast_f32_to_f16(const float *input, uint16_t *output,
                              size_t size, size_t *boundary)
{
#if defined(__AVX512F__)
    const __m512i absolute = _mm512_set1_epi32(0x7fffffff);
    const __m512i low = _mm512_set1_epi32(float_bits(65519.75f));
    const __m512i high = _mm512_set1_epi32(float_bits(65520.25f));
    const __m512i infinity = _mm512_set1_epi32(0x7f800000);
    const __m512i fp16_max = _mm512_set1_epi32(float_bits(65504.0f));
    size_t count = 0;
    for (size_t i = 0; i < size; i += 16) {
        size_t width = size - i < 16 ? size - i : 16;
        __m512 values = _mm512_maskz_loadu_ps((1u << width) - 1, input + i);
        __m512i bits = _mm512_castps_si512(values);
        __m512i magnitude = _mm512_and_si512(bits, absolute);
        if (!boundary) {
            // A null index buffer selects FixPipe saturation, including infinities.
            __mmask16 clamp = _mm512_cmpgt_epi32_mask(magnitude, fp16_max) &
                              _mm512_cmple_epi32_mask(magnitude, infinity);
            __m512i signed_max = _mm512_or_si512(_mm512_andnot_si512(absolute, bits), fp16_max);
            values = _mm512_castsi512_ps(_mm512_mask_mov_epi32(bits, clamp, signed_max));
        }
        __m256i half = _mm512_cvtps_ph(values, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        if (width == 16) {
            _mm256_storeu_si256((__m256i *)(output + i), half);
        } else {
            uint16_t tail[16];
            _mm256_storeu_si256((__m256i *)tail, half);
            memcpy(output + i, tail, width * sizeof(*output));
        }

        if (boundary) {
            unsigned near = _mm512_cmpge_epi32_mask(magnitude, low) & _mm512_cmple_epi32_mask(magnitude, high);
            while (near) {
                boundary[count++] = i + __builtin_ctz(near);
                near &= near - 1;
            }
        }
        // NumPy keeps the high NaN payload bits without forcing the quiet bit.
        unsigned nans = _mm512_cmpgt_epi32_mask(magnitude, infinity);
        while (nans) {
            size_t j = i + __builtin_ctz(nans);
            uint32_t bits = float_bits(input[j]);
            uint16_t payload = (bits >> 13) & 0x03ff;
            output[j] = ((bits >> 16) & 0x8000) | 0x7c00 | (payload ? payload : 1);
            nans &= nans - 1;
        }
    }
    return count;
#else
    return -1;
#endif
}

int qbmm_hif8_perblock(const void *a, const float *b, const float *scale_a, const float *scale_b,
                       float *out, const size_t *a_batch, const size_t *b_batch,
                       const size_t *sa_batch, const size_t *sb_batch, size_t batches,
                       size_t m, size_t n, size_t k, size_t gm, size_t gn, size_t gk,
                       const float *lookup, const uint8_t *b_nonfinite, const float *bias, int threads)
{
    const size_t rows_per_tile = 32;
    const size_t row_tiles = (m + rows_per_tile - 1) / rows_per_tile;
    const size_t col_tiles = (n + COLUMNS - 1) / COLUMNS;
    const size_t m_groups = (m + gm - 1) / gm;
    const size_t n_groups = (n + gn - 1) / gn;
    const size_t k_groups = (k + gk - 1) / gk;
    int nonfinite = 0;
    #pragma omp parallel for if (threads > 1) num_threads(threads) schedule(static) reduction(|:nonfinite)
    for (size_t tile = 0; tile < batches * row_tiles * col_tiles; ++tile) {
        size_t batch = tile / (row_tiles * col_tiles);
        size_t col = (tile / row_tiles % col_tiles) * COLUMNS;
        size_t width = n - col < COLUMNS ? n - col : COLUMNS;
        size_t row_start = (tile % row_tiles) * rows_per_tile;
        size_t row_end = row_start + rows_per_tile < m ? row_start + rows_per_tile : m;
        size_t panel_offset = (b_batch[batch] * col_tiles + col / COLUMNS) * k;
        const float *b_panel = n == 1 ? b + b_batch[batch] * k :
            b + panel_offset * COLUMNS;
        const float *sb_panel = scale_b + sb_batch[batch] * k_groups * n_groups + col / gn;
        // A bias is supplied only for an unscaled dot with a single K block.
        const float *tile_bias = bias ? bias + batch * col_tiles * COLUMNS + col : NULL;
        for (size_t row = row_start; row < row_end; ++row) {
            size_t a_offset = (a_batch[batch] * m + row) * k;
            const float *sa = scale_a + (sa_batch[batch] * m_groups + row / gm) * k_groups;
            float acc[COLUMNS];
            for (size_t i = 0, start = 0; start < k; ++i, start += gk) {
                size_t lanes = k - start < gk ? k - start : gk;
                float raw[COLUMNS];
                if (n == 1) {
                    raw[0] = cube_vector(a, a_offset + start, b_panel + start, lanes, lookup,
                                         tile_bias ? tile_bias[0] : 0);
                    nonfinite |= lookup && !isfinite(raw[0]);
                } else if (b_nonfinite) {
                    cube_tile_with_nonfinite((const float *)a + a_offset + start,
                                             b_panel + start * COLUMNS,
                                             b_nonfinite + panel_offset + start, raw, lanes, width, tile_bias);
                } else {
                    cube_tile((const float *)a + a_offset + start, b_panel + start * COLUMNS,
                              raw, lanes, COLUMNS, COLUMNS, tile_bias);
                }
                // Column tiles do not cross a scale group. Preserve the two
                // multiplies and the sequential FP32 sum across K blocks.
                float scale = sa[i] * sb_panel[i * n_groups];
                if (i == 0) {
                    #pragma omp simd
                    for (size_t j = 0; j < width; ++j) {
                        acc[j] = raw[j] * scale;
                    }
                } else {
                    #pragma omp simd
                    for (size_t j = 0; j < width; ++j) {
                        acc[j] += raw[j] * scale;
                    }
                }
            }
            memcpy(out + (batch * m + row) * n + col, acc, width * sizeof(float));
        }
    }
    return nonfinite;
}

void qbmm_accumulate_block(const float *dot, const float *scale, float *out,
                           size_t batches, size_t m, size_t n, size_t gm, size_t gn,
                           size_t scale_row_stride, size_t scale_batch_stride,
                           int add, int threads)
{
    #pragma omp parallel for if (threads > 1) num_threads(threads) schedule(static)
    for (size_t i = 0; i < batches * m; ++i) {
        const float *scale_row = scale + i / m * scale_batch_stride + i % m / gm * scale_row_stride;
        const float *dot_row = dot + i * n;
        float *out_row = out + i * n;
        for (size_t col = 0, group = 0; col < n; col += gn, ++group) {
            size_t end = col + gn < n ? col + gn : n;
            float weight = scale_row[group];
            if (add) {
                #pragma omp simd
                for (size_t j = col; j < end; ++j) {
                    out_row[j] += dot_row[j] * weight;
                }
            } else {
                #pragma omp simd
                for (size_t j = col; j < end; ++j) {
                    out_row[j] = dot_row[j] * weight;
                }
            }
        }
    }
}
"""


@lru_cache(maxsize=2)
def _load_golden_backend(*, build_if_missing=True):
    """Share the optional CPU implementation between golden workers."""
    if sys.platform != "linux":
        return None

    import fcntl

    flags = ["-O3", "-march=native", "-fno-math-errno", "-ffp-contract=off", "-fopenmp"]
    if platform.machine() == "x86_64":
        flags.append("-mprefer-vector-width=512")

    def build(library):
        subprocess.run(
            [
                "cc",
                *flags,
                "-shared",
                "-fPIC",
                "-x",
                "c",
                "-",
                "-lm",
                "-o",
                str(library),
            ],
            input=_HIF8_CUBE_SOURCE,
            text=True,
            check=True,
            capture_output=True,
        )

    try:
        try:
            # A shared home can serve hosts with different native CPU targets.
            with open("/proc/cpuinfo", encoding="utf-8") as cpuinfo:
                cpu = [
                    line.strip()
                    for line in cpuinfo.read().split("\n\n", 1)[0].splitlines()
                    if line.partition(":")[0].strip()
                    in (
                        "vendor_id",
                        "model name",
                        "flags",
                        "Features",
                        "CPU implementer",
                        "CPU part",
                    )
                ]
            identity = "\0".join((_HIF8_CUBE_SOURCE, platform.machine(), *flags, *cpu))
            key = hashlib.sha256(identity.encode()).hexdigest()
            cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
            cache = cache / "qbmm-golden"
            library = cache / (key + ".so")
            if not library.is_file():
                if not build_if_missing:
                    return None
                cache.mkdir(mode=0o700, parents=True, exist_ok=True)
                with (cache / (key + ".lock")).open("ab") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    if not library.is_file():
                        with tempfile.TemporaryDirectory(dir=cache) as directory:
                            target = Path(directory) / "hif8_cube.so"
                            build(target)
                            target.replace(library)
            backend = ctypes.CDLL(str(library))
        except OSError:
            if not build_if_missing:
                return None
            with tempfile.TemporaryDirectory(prefix="qbmm-hif8-") as directory:
                library = Path(directory) / "hif8_cube.so"
                build(library)
                backend = ctypes.CDLL(str(library))
    except (OSError, subprocess.CalledProcessError):
        return None
    cube = backend.qbmm_hif8_perblock
    cube.argtypes = (
        [ctypes.c_void_p] * 9
        + [ctypes.c_size_t] * 7
        + [ctypes.c_void_p] * 3
        + [ctypes.c_int]
    )
    cube.restype = ctypes.c_int
    decode = backend.qbmm_decode_bytes
    decode.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_size_t, ctypes.c_int]
    decode.restype = None
    scale_mx = backend.qbmm_scale_mx_bytes
    scale_mx.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_size_t] * 2 + [ctypes.c_int]
    scale_mx.restype = None
    cast_fp16 = backend.qbmm_cast_f32_to_f16
    cast_fp16.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_size_t, ctypes.c_void_p]
    cast_fp16.restype = ctypes.c_ssize_t
    backend.supports_fp16 = cast_fp16(None, None, 0, None) == 0
    accumulate = backend.qbmm_accumulate_block
    accumulate.argtypes = (
        [ctypes.c_void_p] * 3 + [ctypes.c_size_t] * 7 + [ctypes.c_int] * 2
    )
    accumulate.restype = None
    return backend


def _golden_threads(work, shift, maximum):
    return min(maximum, len(os.sched_getaffinity(0)), max(1, work >> shift))


def _hif8_native_perblock(
    x1, x2, scale_a, scale_b, gm, gn, gk, batch_shape, *, bias=None
):
    """Keep the K blocks and their scales in the same CPU tile."""
    m, k = x1.shape[-2:]
    b_k, n = x2.shape[-2:]
    groups = _util.ceil_div(k, gk)
    if (
        k != b_k
        or (n != 1 and gn % 16)
        or scale_a.shape[-2:] != (_util.ceil_div(m, gm), groups)
        or scale_b.shape[-2:] != (groups, _util.ceil_div(n, gn))
    ):
        return None

    backend = _load_golden_backend()
    if backend is None:
        return None
    a = np.ascontiguousarray(x1)
    lut = _FP32_LUTS.get(a.dtype)
    classify_nonfinite = not np.isfinite(x2).all() or (
        lut is None and not np.isfinite(a).all()
    )
    if classify_nonfinite and (
        n == 1 or np.geterr()["invalid"] in ("raise", "call", "log")
    ):
        return None
    if n == 1:
        b = np.ascontiguousarray(x2)
    else:
        columns = 16
        full, tail = divmod(n, columns)
        b = np.empty(x2.shape[:-2] + (full + bool(tail), k, columns), dtype=np.float32)
        b[..., :full, :, :] = (
            x2[..., : full * columns]
            .reshape(x2.shape[:-2] + (k, full, columns))
            .swapaxes(-3, -2)
        )
        if tail:
            b[..., -1, :, :tail] = x2[..., full * columns :]
            b[..., -1, :, tail:] = 0
    # A weight panel is reused by all output rows. Classify its K rows once.
    b_nonfinite = (
        np.ascontiguousarray(~np.isfinite(b).all(axis=-1))
        if classify_nonfinite
        else None
    )
    operands = a, b, np.ascontiguousarray(scale_a), np.ascontiguousarray(scale_b)

    offsets = [
        np.ascontiguousarray(
            np.broadcast_to(
                np.arange(prod(operand.shape[:-2]), dtype=np.uintp).reshape(
                    operand.shape[:-2]
                ),
                batch_shape,
            )
        )
        for operand in (x1, x2, scale_a, scale_b)
    ]
    y = np.empty(batch_shape + (m, n), dtype=np.float32)
    batches = offsets[0].size
    # One call processes all K groups. Small jobs leave room for other
    # TTK workers and avoid starting more threads than the tiles can use.
    work = batches * m * n * k
    threads = _golden_threads(work, 23, 32 if n >= 256 else 16)
    nonfinite = backend.qbmm_hif8_perblock(
        *(operand.ctypes.data for operand in operands),
        y.ctypes.data,
        *(offset.ctypes.data for offset in offsets),
        batches,
        m,
        n,
        k,
        gm,
        gn,
        gk,
        lut.ctypes.data if lut is not None else None,
        b_nonfinite.ctypes.data if b_nonfinite is not None else None,
        bias.ctypes.data if bias is not None else None,
        threads,
    )
    return None if nonfinite else y


def _hif8_cube_matmul(x1, x2, bias=None):
    m, k = x1.shape[-2:]
    n = x2.shape[-1]
    batch = np.broadcast_shapes(x1.shape[:-2], x2.shape[:-2])
    native_bias = None
    use_native = prod(batch) * m * n * k >= 1 << 20
    if bias is not None:
        bias = np.asarray(bias, dtype=np.float32)
        batch = np.broadcast_shapes(batch + (m, n), bias.shape)[:-2]
    if use_native and bias is not None:
        # The native accumulator uses a normal FP32 alignment step.
        use_native = (bias.ndim <= 1 or bias.shape[-2] == 1) and np.all(
            np.isfinite(bias) & ((bias == 0) | (np.abs(bias) >= np.float32(2.0**-103)))
        )
    if use_native:
        # Keep the whole dot in one Cube accumulation and apply scales afterward.
        unit = np.ones((1, 1), dtype=np.float32)
        group_n = _util.ceil_div(n, 16) * 16
        if bias is not None:
            native_bias = np.empty(batch + (group_n,), dtype=np.float32)
            native_bias[..., :n] = np.broadcast_to(bias, batch + (1, n))[..., 0, :]
            native_bias[..., n:] = 0
        out = _hif8_native_perblock(
            x1, x2, unit, unit, m, group_n, k, batch, bias=native_bias
        )
        if out is not None:
            return out
    out = np.empty(batch + (m, n), dtype=np.float32)
    _hif8_perblock_cube_matmul(x1, x2, out, bias)
    return out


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
    *,
    use_hif8_cube=False,
):
    """
    B-B (PerBlock) 量化模式计算。

    计算流程:
    1. INT8 tile 使用整数累加，浮点输入使用 FP32 累加
    2. 对 x1Scale/x2Scale 做 transpose 对齐 x1/x2 的行列方向
    3. broadcast 对齐 batch 维度
    4. x1Scale 沿 M 轴 repeat(groupSizeM)，x2Scale 沿 N 轴 repeat(groupSizeN)
    5. 分 K 轴 block 级累加: matmul(x1[:,k_start:k_end], x2[k_start:k_end,:]) × (x1Scale[:,k_idx] × x2Scale[k_idx,:])
    6. cast 到 y_dtype

    FP8/HIF8 PerBlock 不带 bias，INT8 PerTile 可在累加后加 bias。
    """
    int8_tiles = x1.dtype == x2.dtype == np.int8
    native_hif8 = use_hif8_cube and x1.dtype == x2.dtype == _util.np_hif8
    # A single output column streams each left-hand value once. Decode it
    # inside the dot product so there is no full FP32 copy of the operand.
    packed_vector = native_hif8 and x2.shape[-2 if transpose_x2 else -1] == 1
    if not int8_tiles:
        if not packed_vector:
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
    dot_batch = np.broadcast_shapes(x1.shape[:-2], x2.shape[:-2])
    if (
        native_hif8
        and batch_shape == dot_batch
        and m * n * k * prod(dot_batch) >= 1 << 20
    ):
        y = _hif8_native_perblock(
            x1,
            x2,
            x1_scale_fp32,
            x2_scale_fp32,
            group_size_m,
            group_size_n,
            group_size_k,
            batch_shape,
        )
        if y is not None:
            if bias is not None:
                y = y + np.asarray(bias, dtype=np.float32)
            return _cast_epilogue_output(y, y_dtype)
    if packed_vector:
        x1 = _operand_to_fp32(x1)

    group_count = _util.ceil_div(k, group_size_k)
    batches = prod(batch_shape)
    m_groups = _util.ceil_div(m, group_size_m)
    n_groups = _util.ceil_div(n, group_size_n)
    backend = None
    if (
        not int8_tiles
        and not use_hif8_cube
        and group_count > 0
        and batches * m * n >= 1 << 18
        and batch_shape == dot_batch
        and np.broadcast_shapes(x1_scale_fp32.shape[:-2], x2_scale_fp32.shape[:-2])
        == batch_shape
        and x1_scale_fp32.shape[-2:] == (m_groups, group_count)
        and x2_scale_fp32.shape[-2:] == (group_count, n_groups)
    ):
        backend = _load_golden_backend()
    if backend is not None:
        # A factor is shared across its entire M/N block.
        block_scale = np.ascontiguousarray(
            x1_scale_fp32[..., :, :, None] * x2_scale_fp32[..., None, :, :]
        )
        scale_base = block_scale.ctypes.data
        scale_row_stride = group_count * n_groups
        scale_batch_stride = m_groups * scale_row_stride
        threads = _golden_threads(batches * m * n, 16, 8)
        y = np.empty(batch_shape + (m, n), dtype=np.float32)
        y_address = y.ctypes.data
    else:
        x1_scale_m = x1_scale_fp32
        if group_size_m != 1:
            x1_scale_m = np.repeat(x1_scale_m, group_size_m, axis=-2)
        x1_scale_m = x1_scale_m[..., :m, :]
        x2_scale_n = np.repeat(x2_scale_fp32, group_size_n, axis=-1)[..., :n]
        allocate = np.empty if group_count else np.zeros
        y = allocate(batch_shape + (m, n), dtype=np.float32)
        partial = np.empty_like(y) if group_count > 1 else y
    # Keep the dot product at its own batch shape. Scales may add batch dimensions.
    dot = None if int8_tiles else np.empty(dot_batch + (m, n), dtype=np.float32)
    for k_idx in range(group_count):
        k_start = k_idx * group_size_k
        k_end = min(k_start + group_size_k, k)
        x1_block = x1[..., k_start:k_end]
        x2_block = x2[..., k_start:k_end, :]
        if int8_tiles:
            dot = _fast_int_matmul(x1_block, x2_block, fp32_output=True)
        elif use_hif8_cube:
            _hif8_perblock_cube_matmul(x1_block, x2_block, dot)
        else:
            np.matmul(x1_block, x2_block, out=dot)

        if backend is not None:
            backend.qbmm_accumulate_block(
                dot.ctypes.data,
                scale_base + k_idx * n_groups * block_scale.itemsize,
                y_address,
                batches,
                m,
                n,
                group_size_m,
                group_size_n,
                scale_row_stride,
                scale_batch_stride,
                bool(k_idx),
                threads,
            )
            continue
        # Reuse the scaled product buffer for the scale and keep both FP32 roundings.
        block_output = partial if k_idx else y
        np.multiply(
            x1_scale_m[..., :, k_idx, None],
            x2_scale_n[..., k_idx, None, :],
            out=block_output,
        )
        np.multiply(dot, block_output, out=block_output)
        if k_idx:
            y += block_output

    if bias is not None:
        y = y + np.asarray(bias, dtype=np.float32)
    return _cast_epilogue_output(y, y_dtype)


_OUTPUT_CHUNK_SIZE = 1 << 20
_FP16_MAX = np.finfo(np.float16).max
_FP16_OVERFLOW_THRESHOLD = 65520.0
_FP16_OVERFLOW_WINDOW = 0.25


class _Fp16Golden(np.ndarray):
    """Keep C-order overflow-boundary indices with the FP16 output through TTK copies."""

    overflow_boundary_indices = None

    def copy(self, order="C"):
        copied = super().copy(order=order)
        if self.flags.c_contiguous and copied.flags.c_contiguous:
            copied.overflow_boundary_indices = self.overflow_boundary_indices
        return copied

    def ravel(self, order="C"):
        flat = super().ravel(order=order)
        if self.flags.c_contiguous and (
            order not in ("F", "f") or self.flags.f_contiguous
        ):
            flat.overflow_boundary_indices = self.overflow_boundary_indices
        return flat


def _cast_fp16_native(out, cast):
    rounded = np.empty(out.shape, dtype=np.float16)
    scratch = np.empty(min(out.size, _OUTPUT_CHUNK_SIZE), dtype=np.intp)
    boundary_indices = []
    src, dst, indices = out.ctypes.data, rounded.ctypes.data, scratch.ctypes.data
    for start in range(0, out.size, scratch.size):
        count = cast(
            src + start * out.itemsize,
            dst + start * rounded.itemsize,
            min(scratch.size, out.size - start),
            indices,
        )
        if count:
            boundary_indices.append(start + scratch[:count])
    if boundary_indices:
        rounded = rounded.view(_Fp16Golden)
        rounded.overflow_boundary_indices = np.concatenate(boundary_indices)
    return rounded


def _cast_epilogue_output(out, y_dtype):
    if y_dtype == "float32":
        return out
    if (
        y_dtype == "float16"
        and out.dtype == np.float32
        and out.size >= 1 << 17
        and out.flags.c_contiguous
    ):
        backend = _load_golden_backend(build_if_missing=False)
        if backend is not None and backend.supports_fp16:
            return _cast_fp16_native(out, backend.qbmm_cast_f32_to_f16)
    with np.errstate(over="ignore"):
        rounded = _util.cast_output_dtype(out, y_dtype)
    if y_dtype == "float16" and out.dtype in (np.float32, np.float64):
        # Only the largest finite FP16 value and infinity straddle the boundary.
        boundary_indices = []
        codes = rounded.ravel().view(np.uint16)
        flat = out.ravel()
        for start in range(0, flat.size, _OUTPUT_CHUNK_SIZE):
            end = start + _OUTPUT_CHUNK_SIZE
            magnitudes = codes[start:end] & 0x7FFF
            candidates = np.flatnonzero((magnitudes == 0x7BFF) | (magnitudes == 0x7C00))
            if not candidates.size:
                continue
            magnitude = np.abs(flat[start + candidates])
            near_boundary = (
                magnitude >= _FP16_OVERFLOW_THRESHOLD - _FP16_OVERFLOW_WINDOW
            ) & (magnitude <= _FP16_OVERFLOW_THRESHOLD + _FP16_OVERFLOW_WINDOW)
            indices = candidates[near_boundary]
            if indices.size:
                boundary_indices.append(start + indices)
        if boundary_indices:
            rounded = np.ascontiguousarray(rounded).view(_Fp16Golden)
            rounded.overflow_boundary_indices = np.concatenate(boundary_indices)
    return rounded


def _cast_fixpipe_fp16(out):
    if out.dtype == np.float32 and out.size >= 1 << 17 and out.flags.c_contiguous:
        backend = _load_golden_backend(build_if_missing=False)
        if backend is not None and backend.supports_fp16:
            rounded = np.empty(out.shape, dtype=np.float16)
            backend.qbmm_cast_f32_to_f16(
                out.ctypes.data, rounded.ctypes.data, out.size, None
            )
            return rounded
    return np.clip(out, -_FP16_MAX, _FP16_MAX).astype(np.float16)


def compute_tc(
    matmul_out,
    x2_scale,
    do_scale_gen,
    y_dtype,
    *,
    pertoken_scale=None,
    do_merge_trunc=False,
    vector_bias=None,
    saturate_fp16=False,
):
    """Apply FixPipe or vector dequantization after Cube accumulation."""
    if do_merge_trunc:
        x2_scale = np.asarray(x2_scale, dtype=np.float32) * np.asarray(
            pertoken_scale, dtype=np.float32
        )
        pertoken_scale = None
        do_scale_gen = True
    if do_scale_gen:
        x2_scale = _util.scale_generate(x2_scale)
    out = matmul_out.astype(np.float32, copy=False) * np.asarray(
        x2_scale, dtype=np.float32
    )
    if pertoken_scale is not None:
        pertoken_scale = np.asarray(pertoken_scale, dtype=np.float32)
        if np.broadcast_shapes(out.shape, pertoken_scale.shape) == out.shape:
            np.multiply(out, pertoken_scale, out=out)
        else:
            out = out * pertoken_scale
    if vector_bias is not None:
        vector_bias = np.asarray(vector_bias, dtype=np.float32)
        if np.broadcast_shapes(out.shape, vector_bias.shape) == out.shape:
            np.add(out, vector_bias, out=out)
        else:
            out = out + vector_bias
    if y_dtype == "float16" and saturate_fp16:
        return _cast_fixpipe_fp16(out)
    return _cast_epilogue_output(out, y_dtype)


def compute_requant(matmul_out, x2_scale, offset):
    """Round and clamp the scaled Cube output to S9 before adding the offset."""
    out = _util.f32_2_s9(matmul_out.astype(np.float32, copy=False) * x2_scale)
    if offset is not None:
        out = out + _util.f32_2_s9(offset)
    return np.clip(out, -128, 127).astype(np.int8)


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
    declared_scale_dtype=None,
    kernel_tiling=None,
    y_scale=None,
    **kwargs,
):
    """
    V3 kernel 和 ACLNN V3/V4/V5 共享的 NumPy 计算入口。

    参数签名对应 V3 算子入参：x1, x2, scale, offset, bias, pertoken_scale

    根据量化模式分发到对应的 compute 函数：
    - HIF4 (per-group): compute_hif4
    - G-G (MX): compute_mx
    - PerBlock / INT8 PerTile: compute_perblock
    - FP8×FP4 T-CG: _compute_fp8_fp4_pergroup with y_scale
    - INT4 非对称 PerGroup: _compute_int4_asymmetric_pergroup
    - K-C (PerToken): compute_tc with a scale for each output row
    - T-C (PerTensor/PerChannel): compute_tc / compute_requant
    """
    # 获取 scale 的原始 dtype（用于判断是否需要 _util.scale_generate）
    scale_dtype = declared_scale_dtype or (
        kwargs["scale_dtype"] if "scale_dtype" in kwargs else _dtype_name(scale.dtype)
    )

    # 获取输出 dtype
    y_dtype = kwargs.get("output_dtypes", [_CANN_OUTPUT_DTYPES.get(dtype, "float32")])[
        0
    ]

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
    x1_dtype = declared_x1_dtype or _dtype_name(x1.dtype)
    x2_dtype = _dtype_name(x2.dtype)
    bias_dtype = _dtype_name(bias.dtype) if bias is not None else None

    # 准备 scale（MX 模式不转 float32）
    x2_scale = (
        np.asarray(scale, dtype=np.float32)
        if scale.dtype != _util.np_fp8_e8m0
        else scale
    )
    x1_scale = pertoken_scale
    x1_scale_dtype = declared_x1_scale_dtype
    if x1_scale is not None and x1_scale_dtype is None:
        x1_scale_dtype = _dtype_name(x1_scale.dtype)

    group_sizes = _extract_group_size_fields(group_size)
    if (
        y_scale is not None
        and x1_dtype in ("float8_e4m3fn", "float8_e5m2")
        and x2_dtype in ("float4_e2m1", "float4_e1m2")
        and scale_dtype in ("float16", "bfloat16")
    ):
        return [
            _compute_fp8_fp4_pergroup(
                x1,
                x2,
                x2_scale,
                scale_dtype,
                y_scale,
                bias,
                transpose_x1,
                transpose_x2,
                group_size,
                y_dtype,
            )
        ]
    if (
        x1_dtype == x2_dtype == "int4"
        and scale_dtype == x1_scale_dtype == "float32"
        and offset is not None
        and offset.ndim >= 2
    ):
        return [
            _compute_int4_asymmetric_pergroup(
                x1, x2, x1_scale, x2_scale, offset, transpose_x1, transpose_x2, y_dtype
            )
        ]
    if (
        x1_dtype == x2_dtype == "int8"
        and scale_dtype == x1_scale_dtype == "float32"
        and x1_scale.ndim == x1.ndim
        and x2_scale.ndim == x2.ndim
    ):
        groups = (1, 128, 128) if group_size < 0 else _util.unpack_groupsize(group_size)
        return [
            compute_perblock(
                x1,
                x2,
                x2_scale,
                x1_scale,
                *groups,
                transpose_x1,
                transpose_x2,
                y_dtype,
                bias,
            )
        ]

    k = x1.shape[-2 if transpose_x1 else -1]
    n = x2.shape[-2 if transpose_x2 else -1]
    packed_scale = scale_dtype in ("uint64", "int64")
    if (
        x1_dtype == "int8"
        and x2_dtype in INT_QUANT_INPUT_DTYPE
        and y_dtype == "float16"
        and scale_dtype in ("uint64", "float32")
        and x1_scale is None
        and offset is None
        and group_sizes[:2] == (1, 1)
        and group_sizes[2] > 0
        and x2_scale.shape[-2:] == (_util.ceil_div(k, group_sizes[2]), n)
    ):
        a = x1.swapaxes(-1, -2) if transpose_x1 else x1
        b = x2.swapaxes(-1, -2) if transpose_x2 else x2
        saturate_group_fp16 = packed_scale
        return [
            _compute_x2_pergroup(
                a,
                b,
                x2_scale,
                group_sizes[2],
                bias,
                saturate_group_fp16=saturate_group_fp16,
            )
        ]

    # Tiling infers missing PerBlock groups before selecting the quantization mode.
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
    use_hif8_cube = (
        x1_dtype == x2_dtype == "hifloat8"
        and kwargs.get("short_soc_version") == "Ascend950"
    )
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
            use_hif8_cube=use_hif8_cube,
        )
        return [y]

    # T-C / K-C 模式：先做 matmul，再处理输出对应的反量化。
    if transpose_x1:
        x1 = x1.swapaxes(-1, -2)
    if transpose_x2:
        x2 = x2.swapaxes(-1, -2)
    is_int_x1 = x1_dtype in INT_QUANT_INPUT_DTYPE
    is_int_matmul = is_int_x1 and x2_dtype in INT_QUANT_INPUT_DTYPE
    uses_int8_cube = x1_dtype == x2_dtype == "int8"
    if (
        x1_dtype == x2_dtype == "int4"
        and kwargs.get("short_soc_version") == "Ascend950"
    ):
        # A4W4I widens both inputs to INT8 before running the Cube kernel.
        x1 = x1.astype(np.int8)
        x2 = x2.astype(np.int8)
        uses_int8_cube = True

    is_bias_vec = bias_dtype in FLOAT_BIAS_DTYPE and (
        is_int_x1
        or (
            x1_dtype in PERBLOCK_INPUT_DTYPE
            and bias_dtype == scale_dtype == x1_scale_dtype == "float32"
            and pertoken_scale is not None
        )
    )
    # Type 11, API level 2 selects the Blaze per-tensor StreamK kernel here.
    # When tiling is unavailable, the per-tensor golden uses the unsplit path.
    if kernel_tiling is not None and kernel_tiling["tiling_key"] >> 8 == 0x20B:
        return [
            _compute_pertensor_streamk(
                x1,
                x2,
                x2_scale,
                x1_scale,
                bias,
                is_bias_vec,
                uses_int8_cube,
                y_dtype,
                kernel_tiling,
                use_hif8_cube=use_hif8_cube,
            )
        ]

    cube_bias = None if is_bias_vec else bias
    if uses_int8_cube:
        matmul_out = _int8_cube_matmul(
            x1, x2, cube_bias, fp32_output=y_dtype != "int32"
        )
    elif is_int_matmul:
        matmul_out = _fast_int_matmul(
            x1, x2, fp32_output=y_dtype != "int32" and cube_bias is None
        )
        if cube_bias is not None:
            matmul_out = matmul_out + cube_bias
    else:
        a, b = _operand_to_fp32(x1), _operand_to_fp32(x2)
        if use_hif8_cube:
            matmul_out = _hif8_cube_matmul(a, b, cube_bias)
        elif (
            quant_mode == "K-C"
            and y_dtype == "float16"
            and x1.ndim == x2.ndim == 2
            and cube_bias is None
            and x1_dtype in ("float8_e4m3fn", "float8_e5m2")
            and x2_dtype in ("float8_e4m3fn", "float8_e5m2")
        ):
            matmul_out = _fp8_cube_matmul_rtz(a, b)
        else:
            matmul_out = _float_cube_matmul(a, b, cube_bias)

    if y_dtype == "int32":
        return [matmul_out.astype(np.int32, copy=False)]

    do_scale_gen = force_scale_gen or _util.needs_scale_generate(
        x1_dtype, x2_scale, bias_dtype, scale_dtype
    )
    if y_dtype == "int8":
        if do_scale_gen:
            x2_scale = _util.scale_generate(x2_scale)
        if offset is not None:
            offset = np.asarray(offset, dtype=np.float32)
        return [compute_requant(matmul_out, x2_scale, offset)]

    if quant_mode == "K-C":
        x1_scale = np.asarray(x1_scale, dtype=np.float32)[:, None]
        do_scale_gen = False
    elif not quant_mode.endswith("-doublescale"):
        x1_scale = None
    saturate_fp16 = (
        y_dtype == "float16"
        and is_int_matmul
        and packed_scale
        and pertoken_scale is None
        and not is_bias_vec
    )
    return [
        compute_tc(
            matmul_out,
            x2_scale,
            do_scale_gen,
            y_dtype,
            pertoken_scale=x1_scale,
            do_merge_trunc=quant_mode == "T-T-doublescale" and not is_bias_vec,
            vector_bias=bias if is_bias_vec else None,
            saturate_fp16=saturate_fp16,
        )
    ]


# ============================================================================
# shared helpers
# ============================================================================


def _out_shape(out):
    """从 out tensor 获取 output shape（用于 determine_quant_mode 推断 M/N）。"""
    return (tuple(out.shape),) if out is not None else ()


def _decode_golden_scale(scale, offset, out_dtype):
    """Decode the scale and read a packed offset only for requantization."""
    if scale is None or _dtype_name(scale.dtype) not in ("uint64", "int64"):
        return scale, offset, None
    if out_dtype == "int8":
        offset = _util.u64_to_offset(scale)
    return _util.u64_to_deq_scale(scale), offset, scale.dtype.name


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
    if out_dtype:
        kwargs["output_dtypes"] = [out_dtype]
    if scale_np is not None:
        kwargs["scale_dtype"] = declared_scale_dtype or _dtype_name(scale_np.dtype)
    if out_shapes:
        kwargs["output_shapes"] = out_shapes
        kwargs["output_ori_shapes"] = out_shapes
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
        **kwargs,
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
        cleaned = _sanitize_e8m0_scale(tensor, testcase_name)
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


def _pack_requant_scale(scale, offset):
    if scale is None or _util.dtype_to_str(scale.dtype) not in ("uint64", "int64"):
        return
    scale_np, offset_np = _util.to_numpy(scale, offset)
    if scale_np.size == 1 and offset_np is not None and offset_np.size > 1:
        # A scalar scale stores one offset.
        offset_np = offset_np.reshape(-1)[:1]
    packed = _util.pack_u64_scale(_util.u64_to_deq_scale(scale_np), offset_np)
    _util.write_back(scale, packed.astype(scale_np.dtype))


# ============================================================================
# Output comparison
# ============================================================================


_RELATIVE_TOLERANCE = 0.001
_ELEMENTS_PER_ALLOWED_MISMATCH = 1000
# Keep TTK's Golden preparation the same with or without --compare close.
_CLOSE_STANDARD = {
    dtype: {"standard": "isclose"} for dtype in ("float16", "bfloat16", "float32")
}


@lru_cache(maxsize=1)
def _hif8_ulp_table():
    """Distances on the HiF8 value grid; -1 denotes a NaN/Inf mismatch."""
    values = _QUANTIZED_BYTES.view(_util.np_hif8).astype(np.float32)
    # HiF8 codes are not monotonic: 0x17 is 3.75, but 0x18 is 0.5.
    # Like RotateQuant, order distinct finite values before measuring ULPs.
    finite_values = np.unique(values[np.isfinite(values)])
    ranks = np.searchsorted(finite_values, values).astype(np.int16)
    distances = np.abs(ranks[:, None] - ranks[None, :])
    special = ~np.isfinite(values)
    special_pairs = special[:, None] | special[None, :]
    same_special = (values[:, None] == values[None, :]) | (
        np.isnan(values[:, None]) & np.isnan(values[None, :])
    )
    distances[special_pairs] = -1
    distances[special_pairs & same_special] = 0
    return distances


def compare_qbmm_output(actual, golden, *, compare_context=None, geir_matmul=False):
    """Compare outputs using the precision rules for the selected test path."""
    if geir_matmul:
        actual = None if actual is None else np.asarray(actual)
        golden = None if golden is None else np.asarray(golden)
    else:
        actual, golden = _util.to_numpy(actual, golden)
    if actual is None or golden is None:
        return {
            "pass": False,
            "precision": 0.0,
            "error_info": "Missing output or Golden",
        }
    if geir_matmul and actual.shape != golden.shape:
        return {
            "pass": False,
            "precision": 0.0,
            "error_info": f"Output shape {actual.shape} != Golden shape {golden.shape}",
        }
    if actual.size != golden.size:
        return {
            "pass": False,
            "precision": 0.0,
            "error_info": f"Output size {actual.size} != Golden size {golden.size}",
        }
    is_hif8 = golden.dtype == np.dtype(_util.np_hif8)
    if is_hif8 and (
        actual.shape != golden.shape
        or actual.dtype not in (np.dtype(_util.np_hif8), np.dtype("uint8"))
    ):
        return {
            "pass": False,
            "precision": 0.0,
            "error_info": "HiF8 output dtype/shape mismatch",
        }
    if actual.size == 0:
        return {"pass": True, "precision": 100.0}

    if is_hif8:
        table = _hif8_ulp_table()
        bad = nonfinite_mismatches = 0
        for actual_bits, golden_bits in np.nditer(
            (actual.view(np.uint8), golden.view(np.uint8)),
            flags=["external_loop", "buffered"],
            buffersize=_OUTPUT_CHUNK_SIZE,
        ):
            if np.array_equal(actual_bits, golden_bits):
                continue
            ulp = table[actual_bits, golden_bits]
            bad += int(np.count_nonzero(ulp > 1))
            nonfinite_mismatches += int(np.count_nonzero(ulp < 0))
            del ulp
        return {
            "pass": nonfinite_mismatches == 0 and bad * 1000 <= actual.size,
            "precision": 100.0 * (1 - (bad + nonfinite_mismatches) / actual.size),
            "error_info": (
                f"{bad}/{actual.size} elements exceed 1 HiF8 ULP; "
                f"NaN/Inf mismatches: {nonfinite_mismatches}"
            ),
        }

    boundary_indices = getattr(golden, "overflow_boundary_indices", None)
    actual, golden = np.asarray(actual).ravel(), np.asarray(golden).ravel()
    nonfinite_mismatches = 0
    if actual.dtype.kind in "biu":
        if golden.dtype.kind not in "biu":
            return {
                "pass": False,
                "precision": 0.0,
                "error_info": f"Integer output {actual.dtype} with Golden {golden.dtype}",
            }
        mismatches = np.count_nonzero(actual != golden)
        allowed_mismatches = 0
    else:
        csv_fields = compare_context.csv_fields if compare_context is not None else {}
        raw_atol = csv_fields.get("absolute_precision")
        atol = ast.literal_eval(raw_atol) if raw_atol else None
        if isinstance(atol, (tuple, list)):
            atol = atol[0] if atol else None
        if atol is None:
            atol = 1e-8
        allow_one_ulp = (
            not geir_matmul
            and actual.dtype == golden.dtype
            and golden.dtype in (np.float16, _util.np_bfloat16)
        )
        mismatches = 0
        for start in range(0, actual.size, _OUTPUT_CHUNK_SIZE):
            end = start + _OUTPUT_CHUNK_SIZE
            actual_chunk, golden_chunk = actual[start:end], golden[start:end]
            if allow_one_ulp:
                # Identical codes already match. Only differing elements need FP32 conversion.
                different = actual_chunk.view(np.uint16) != golden_chunk.view(np.uint16)
                if not different.any():
                    continue
                actual_chunk, golden_chunk = (
                    actual_chunk[different],
                    golden_chunk[different],
                )
            actual_value = (
                actual_chunk.astype(np.float32)
                if actual.dtype.itemsize < 4
                else actual_chunk
            )
            golden_value = (
                golden_chunk.astype(np.float32)
                if golden.dtype.itemsize < 4
                else golden_chunk
            )
            matches = np.isclose(
                actual_value,
                golden_value,
                rtol=_RELATIVE_TOLERANCE,
                atol=atol,
                equal_nan=True,
            )
            if not geir_matmul:
                nonfinite = ~np.isfinite(actual_value) | ~np.isfinite(golden_value)
                nonfinite_mismatches += np.count_nonzero(~matches & nonfinite)
                if allow_one_ulp:
                    # One output step can exceed the relative tolerance, especially for BF16.
                    candidates = ~matches & ~nonfinite
                    expected = golden_chunk[candidates]
                    observed = actual_chunk[candidates]
                    with np.errstate(under="ignore"):
                        matches[candidates] = (
                            np.nextafter(expected, observed) == observed
                        )
            mismatches += matches.size - np.count_nonzero(matches)
        if (
            nonfinite_mismatches
            and boundary_indices is not None
            and actual.dtype == golden.dtype == np.float16
        ):
            actual_boundary = actual[boundary_indices]
            golden_boundary = golden[boundary_indices]
            overflow_pairs = (
                np.signbit(actual_boundary) == np.signbit(golden_boundary)
            ) & (
                (np.isinf(actual_boundary) & (np.abs(golden_boundary) == _FP16_MAX))
                | (np.isinf(golden_boundary) & (np.abs(actual_boundary) == _FP16_MAX))
            )
            # Keep these as mismatches under the ordinary error budget.
            nonfinite_mismatches -= np.count_nonzero(overflow_pairs)
        allowed_mismatches = actual.size // _ELEMENTS_PER_ALLOWED_MISMATCH

    result = {
        "pass": mismatches <= allowed_mismatches and nonfinite_mismatches == 0,
        "precision": 100.0 * (actual.size - mismatches) / actual.size,
    }
    if nonfinite_mismatches:
        result["error_info"] = f"{nonfinite_mismatches} nonfinite output mismatches"
    elif not result["pass"]:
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
        kernel_tiling=None,
        **kwargs,
    ):
        """
        V3 kernel golden: NZ→ND 转换 + UINT64 解码 + 调用 kernel 计算。

        处理流程：
        1. customize_inputs: UINT64→deq_scale, NZ→ND
        2. 调用 qbmmv3_kernel_compute

        kernel_tiling in the case attributes can supply tiling_key (int),
        block_dim and tiling_data (int32 words) for a single-mode replay.
        Otherwise use the current TTK tiling when the enabled modes agree.
        Callers outside TTK can pass the same metadata for a StreamK replay.
        """
        if (
            kernel_tiling is None
            and scale.shape == (1,)
            and (pertoken_scale is None or pertoken_scale.shape == (1,))
        ):
            kernel_tiling = _live_ttk_tiling(sys._getframe(1))
        # customize_inputs 逻辑
        if scale.dtype in (np.uint64, np.int64):
            kwargs["scale_dtype"] = scale.dtype.name
            deq_scale = _util.u64_to_deq_scale(scale)
            if (
                kwargs.get("output_dtypes", [_CANN_OUTPUT_DTYPES.get(dtype)])[0]
                == "int8"
            ):
                offset = _util.u64_to_offset(scale)
        else:
            deq_scale = scale

        input_formats = kwargs.get("input_formats", ())
        input_ori_shapes = kwargs.get("input_ori_shapes", ())

        if is_nz(input_formats, 1):
            ori_shape = input_ori_shapes[1] if len(input_ori_shapes) > 1 else None
            is_hif4 = (
                kwargs.get("scale_dtype") == HIF4_SCALE_DTYPE
                or HIF4_SCALE_DTYPE in kwargs.get("input_dtypes", ())[2:3]
            )
            if is_hif4:
                x2 = _kernel_hif4_weight_nz_to_nd(x2, ori_shape)
            else:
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
            kernel_tiling=kernel_tiling,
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
        output_dtypes = kwargs.get("output_dtypes", [_CANN_OUTPUT_DTYPES.get(dtype)])
        out_dtype = output_dtypes[0]

        if HIF4_SCALE_DTYPE in kwargs.get("input_dtypes", ())[2:3]:
            _customize_hif4_scales(pertoken_scale, scale, transpose_x1, transpose_x2)
            return x1, x2, scale, offset, bias, pertoken_scale

        # 清洗 E8M0 NaN
        x1 = _sanitize_e8m0_scale(x1, testcase_name)
        x2 = _sanitize_e8m0_scale(x2, testcase_name)
        scale = _sanitize_e8m0_scale(scale, testcase_name)
        pertoken_scale = _sanitize_e8m0_scale(pertoken_scale, testcase_name)

        # UINT64 scale 生成
        if scale.dtype in ("uint64", "int64"):
            deq_scale_shape = scale.shape
            scale_orig_dtype = scale.dtype
            # The longest HiF8 network dot product is bounded by 32768 * 10**2.
            scale_limit = 1 / 64
            fp32_deq_scale = np.random.uniform(
                low=-scale_limit, high=scale_limit, size=deq_scale_shape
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

        out_dtype = _dtype_name(out.dtype if out is not None else x1.dtype)
        deq_scale, offset_np, packed_dtype = _decode_golden_scale(
            scale_np, offset_np, out_dtype
        )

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
            out_shapes=_out_shape(out),
            declared_scale_dtype=packed_dtype,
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
        is_hif4 = HIF4_SCALE_DTYPE in kwargs.get("tensor_dtypes", ())[2:3]
        if is_hif4 and is_nz(kwargs.get("tensor_formats", ()), 1):
            x2 = aclnn_mx_nz_to_nd(x2, declared_dtype="hifloat4")
        x1_np, x2_np, scale_np, offset_np, pertoken_np, bias_np = _util.to_numpy(
            x1, x2, scale, offset, pertokenScaleOptional, bias
        )

        out_dtype = _dtype_name(out.dtype if out is not None else x1.dtype)
        deq_scale, offset_np, packed_dtype = _decode_golden_scale(
            scale_np, offset_np, out_dtype
        )
        declared_scale_dtype = packed_dtype or (HIF4_SCALE_DTYPE if is_hif4 else None)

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
            out_shapes=_out_shape(out),
            declared_scale_dtype=declared_scale_dtype,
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
        # Quantization mode and NZ tile geometry use the types declared
        # before TTK promotes the numerical arrays.
        declared_dtypes = (
            kwargs.pop("_qbmm_declared_tensor_dtypes", kwargs.get("tensor_dtypes", ()))
            or ()
        )
        x1_dtype, weight_dtype, x1_scale_dtype, scale_dtype = (
            _dtype_name(
                declared_dtypes[i] if i < len(declared_dtypes) else tensor.dtype
            )
            if tensor is not None
            else None
            for i, tensor in enumerate((x1, x2, x1Scale, x2Scale))
        )
        formats = kwargs.get("tensor_formats", ())
        is_mx = x2Scale is not None and scale_dtype == "float8_e8m0"
        is_a8w4 = x1_dtype == "float8_e4m3fn" and weight_dtype == "float4_e2m1"
        decode_weight = (
            is_mx
            or scale_dtype == HIF4_SCALE_DTYPE
            or is_a8w4
            or weight_dtype in ("int8", "hifloat8", "float8_e4m3fn")
        )
        if is_nz(formats, 1) and decode_weight:
            # Match ACLNN's implicit transpose using the original view strides.
            # The NumPy conversion can materialize a contiguous copy.
            strides = (
                x2.stride()
                if isinstance(x2, torch.Tensor)
                else tuple(stride // x2.itemsize for stride in x2.strides)
            )
            if strides[-2:] == (1, x2.shape[-2]):
                x2 = x2.swapaxes(-1, -2)
                transposeX2 = not transposeX2
            # A8W4 preprocessing uses a 32-element row for the FP4 weight.
            weight_c0 = 32 if is_a8w4 else None
            x2 = aclnn_mx_nz_to_nd(x2, declared_dtype=weight_dtype, weight_c0=weight_c0)
        if is_mx and is_nz(formats, 3):
            x2Scale = aclnn_mx_nz_to_nd(x2Scale, scale=True, declared_dtype=scale_dtype)
            if transposeX2:
                x2Scale = np.swapaxes(x2Scale, -3, -2)

        x1_np, x2_np, x2Scale_np, x2Offset_np, bias_np, x1Scale_np = _util.to_numpy(
            x1, x2, x2Scale, x2Offset, bias, x1Scale
        )
        out_dtype = _dtype_name(out.dtype if out is not None else x1.dtype)
        deq_scale, x2Offset_np, _ = _decode_golden_scale(
            x2Scale_np, x2Offset_np, out_dtype
        )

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
            out_shapes=_out_shape(out),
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
        if out is not None and _util.dtype_to_str(out.dtype) == "int8":
            _pack_requant_scale(x2Scale, x2Offset)
        if (
            x2Scale is not None
            and _util.dtype_to_str(x2Scale.dtype) == "float8_e8m0"
            and is_nz(kwargs.get("tensor_formats", ()), 3)
        ):
            storage = storage_view(x2Scale)
            cleaned = _sanitize_e8m0_scale(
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
    290: "hifloat8",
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
        new_shape = arr.shape[:ax] + (arr.shape[ax] * 2,) + arr.shape[ax + 1 :]
        unpacked = np.empty(new_shape, dtype=np.float32)
        middle = ax + 1
        lanes = unpacked.reshape(arr.shape[:middle] + (2,) + arr.shape[middle:])
        axis_prefix = (slice(None),) * middle
        lanes[axis_prefix + (0,)] = _FP4_LUT[arr & 0x0F]
        lanes[axis_prefix + (1,)] = _FP4_LUT[arr >> 4]
        return unpacked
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
            scale_np = _decode_e8m0_scale(scale_np)
            declared_scale_dtype = "float8_e8m0"
        if pertoken_np is not None and _is_e8m0_dtype_hint(pertoken_scale_dtype):
            pertoken_np = _decode_e8m0_scale(pertoken_np)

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

        deq_scale, offset_np, packed_dtype = _decode_golden_scale(
            scale_np, offset_np, out_dtype
        )
        declared_scale_dtype = packed_dtype or declared_scale_dtype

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
                or _dtype_name(x1_np.dtype) in PERBLOCK_INPUT_DTYPE
            )
        )
        if out_dtype == "float16" and int8_uses_encoded_scale and encode_float_scale:
            # Torch's encoded INT8 scale selects the packed FixPipe output path.
            declared_scale_dtype = "uint64"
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
        if output_dtype == 1:
            _pack_requant_scale(scale, offset)


# ============================================================================
# V4 golden for the Torch E2E path with y_scale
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
    """Normalize ACLNN V5 inputs for the shared kernel golden."""

    compare = staticmethod(compare_qbmm_output)
    tolerance = _CLOSE_STANDARD

    @staticmethod
    def golden(
        x1,
        x2,
        x1Scale=None,
        x2Scale=None,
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
        declared_dtypes = (
            kwargs.get("_qbmm_declared_tensor_dtypes", kwargs.get("tensor_dtypes", ()))
            or ()
        )
        scale_dtype = None
        if x2Scale is not None:
            scale_dtype = _dtype_name(
                declared_dtypes[3] if len(declared_dtypes) > 3 else x2Scale.dtype
            )
        if out is not None and 0 in out.shape:
            return _util.to_numpy(out)[0]
        if scale_dtype in (HIF4_SCALE_DTYPE, "float8_e8m0"):
            return AclnnQuantMatmulWeightNzTestSpec.golden(
                x1,
                x2,
                x1Scale,
                x2Scale,
                yScale,
                x1Offset,
                x2Offset,
                yOffset,
                bias,
                transposeX1,
                transposeX2,
                groupSize,
                out,
                **kwargs,
            )

        a, b, a_scale, scale, y_scale, offset, bias_np = _util.to_numpy(
            x1, x2, x1Scale, x2Scale, yScale, x2Offset, bias
        )
        if a.dtype == b.dtype == np.int32:
            a = _util.unpack_int32_to_int4(a, -1)
            b = _util.unpack_int32_to_int4(b, -1)

        out_dtype = _dtype_name(out.dtype if out is not None else x1.dtype)
        deq_scale, offset, _ = _decode_golden_scale(scale, offset, out_dtype)
        return _kernel_qbmm(
            a,
            b,
            deq_scale,
            offset,
            bias_np,
            a_scale,
            transpose_x1=transposeX1,
            transpose_x2=transposeX2,
            group_size=groupSize,
            out_dtype=out_dtype,
            out_shapes=_out_shape(out),
            declared_scale_dtype=scale_dtype,
            y_scale=y_scale,
            **kwargs,
        )

    @staticmethod
    def customize_inputs(
        x1,
        x2,
        x1Scale=None,
        x2Scale=None,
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
        scale_dtype = _util.dtype_to_str(x2Scale.dtype) if x2Scale is not None else None
        tensor_dtypes = kwargs.get("tensor_dtypes", ()) or ()
        if len(tensor_dtypes) > 3:
            scale_dtype = _util.dtype_to_str(tensor_dtypes[3])
        if scale_dtype in (HIF4_SCALE_DTYPE, "float8_e8m0"):
            return AclnnQuantMatmulWeightNzTestSpec.customize_inputs(
                x1,
                x2,
                x1Scale,
                x2Scale,
                yScale,
                x1Offset,
                x2Offset,
                yOffset,
                bias,
                transposeX1,
                transposeX2,
                groupSize,
                out,
                **kwargs,
            )
        _customize_inputs_impl(
            x1, x2, x2Scale, x2Offset, bias, x1Scale, yScale, **kwargs
        )
        if out is not None and _util.dtype_to_str(out.dtype) == "int8":
            _pack_requant_scale(x2Scale, x2Offset)


class Qbmmv3GraphTestSpec:
    """Golden for the GEIR MatMul and optional bias fusion graph."""

    tolerance = _CLOSE_STANDARD

    @staticmethod
    def compare(actual, golden, *, compare_context=None):
        return compare_qbmm_output(
            actual, golden, compare_context=compare_context, geir_matmul=True
        )

    @staticmethod
    def golden(*args, **kwargs):
        x1, x2 = args[0], args[1]
        bias = args[2] if len(args) > 2 else None
        node0 = kwargs.get("o0") or {}
        transpose_x1 = bool(node0.get("transpose_x1", False))
        transpose_x2 = bool(node0.get("transpose_x2", False))
        output_dtypes = kwargs.get("output_dtypes")
        out_dtype = str(output_dtypes[0]) if output_dtypes else "float32"

        x1 = np.asarray(x1).astype(np.float32)
        x2 = np.asarray(x2).astype(np.float32)
        if transpose_x1:
            x1 = x1.swapaxes(-1, -2)
        if transpose_x2:
            x2 = x2.swapaxes(-1, -2)

        y = np.matmul(x1, x2)
        if bias is not None:
            y = y + np.asarray(bias).astype(np.float32)

        return [y.astype(out_dtype)]


class Qbmmv3FixpipeGraphTestSpec:
    """Golden for the GEIR FixPipe graph with INT8 output."""

    compare = staticmethod(compare_qbmm_output)
    tolerance = _CLOSE_STANDARD

    @staticmethod
    def golden(x1, x2, scale, offset=None, bias=None, **kwargs):
        node0 = kwargs.get("o0") or {}
        transpose_x1 = bool(node0.get("adj_x1", False))
        transpose_x2 = bool(node0.get("adj_x2", False))

        packed_scale = _util.pack_u64_scale(
            np.ascontiguousarray(scale, dtype=np.float32),
            None if offset is None else np.ascontiguousarray(offset, dtype=np.float32),
        )
        deq_scale = _util.u64_to_deq_scale(packed_scale)
        deq_offset = _util.u64_to_offset(packed_scale) if offset is not None else None

        for key in ("dtype", "transpose_x1", "transpose_x2", "group_size"):
            kwargs.pop(key, None)
        kwargs.setdefault("output_dtypes", ("int8",))
        return qbmmv3_kernel_compute(
            x1,
            x2,
            deq_scale,
            deq_offset,
            bias,
            None,
            dtype=_DT_INT8,
            transpose_x1=transpose_x1,
            transpose_x2=transpose_x2,
            group_size=0,
            **kwargs,
        )


# ============================================================================
# TTK spec registry
# ============================================================================


__spec__ = {
    "quant_batch_matmul_v3": "QuantBatchMatmulV3TestSpec",
    "aclnnQuantMatmulV3": "AclnnQuantMatmulV3TestSpec",
    "aclnnQuantMatmulV4": "AclnnQuantMatmulV4TestSpec",
    "aclnnQuantMatmulV5": "AclnnQuantMatmulV5TestSpec",
    "aclnnQuantMatmulWeightNz": "AclnnQuantMatmulWeightNzTestSpec",
    "torch_npu.npu_quant_matmul": "TorchNpuQuantMatmulTestSpec",
    "quant_batch_matmul_v3_geir": "Qbmmv3GraphTestSpec",
    "quant_batch_matmul_v3_fixpipe_geir": "Qbmmv3FixpipeGraphTestSpec",
}
