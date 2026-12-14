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

"""Golden for aclnnQuantMaxV2 (kernel level).

Covers both quantization modes and both grouping modes:

* static  (`scale` given):        y = SAT_cast(x * scale[g]),  amax[g] = max|x_g|  (cast back to x.dtype)
* dynamic (`scale` is None):      q[g] = dstTypeMax / amax[g]  (computed in float64, i.e. the ideal
                                  formula, so a subnormal amax does not overflow), y = SAT_cast(x * q[g]),
                                  yScale[g] = amax[g] / dstTypeMax

`group_list` holds cumulative *row* counts (the kernel multiplies each entry by dim1, the last
dimension); `None` means Per-Tensor.  dstTypeMax only takes effect for dst_type=34 (HIFLOAT8), FP8
targets always use their own maximum finite value (mirrors the tiling override).

Rounding: the en_dtypes HIFLOAT8 cast rounds half away from zero, which matches round_mode="round";
ml_dtypes FP8 casts are round-to-nearest-even, which matches round_mode="rint".  The two modes only
differ on exact ties, so CSV cases are expected to use the mode their target type supports.
"""

import numpy as np


DATA_TYPE_INT_TO_STR = {
    0: "float32",
    1: "float16",
    2: "int8",
    3: "int32",
    4: "uint8",
    6: "int16",
    7: "uint16",
    8: "uint32",
    9: "int64",
    10: "uint64",
    11: "double",
    12: "bool",
    27: "bfloat16",
    29: "int4",
    34: "hifloat8",
    35: "float8_e5m2",
    36: "float8_e4m3fn",
    37: "float8_e8m0",
    40: "float4_e2m1",
    41: "float4_e1m2",
}

DST_TYPE_HIFLOAT8 = 34
DST_TYPE_FLOAT8_E5M2 = 35
DST_TYPE_FLOAT8_E4M3FN = 36
# 与 tiling 的覆盖规则一致：FP8 目标固定使用自身最大有限值，dst_type_max 只对 HIFLOAT8 生效。
DST_TYPE_MAX_OVERRIDE = {DST_TYPE_FLOAT8_E5M2: 57344.0, DST_TYPE_FLOAT8_E4M3FN: 448.0}
DEFAULT_DST_TYPE_MAX = 15.0


def _get_dtype_range(dt):
    if "bfloat16" in str(dt):
        return -float.fromhex("0x1.FEp127"), float.fromhex("0x1.FEp127")
    if "int4" in str(dt):
        return -8, 7
    if "bool" in str(dt):
        return 0, 1
    if "float4_e2m1" in str(dt):
        return -float.fromhex("0x1.8p2"), float.fromhex("0x1.8p2")
    if "float4_e1m2" in str(dt):
        return -float.fromhex("0x1.Cp0"), float.fromhex("0x1.Cp0")
    if "float8_e8m0" in str(dt):
        return float.fromhex("0x1.p-127"), float.fromhex("0x1.p127")
    if "float8_e5m2" in str(dt):
        return -float.fromhex("0x1.Cp15"), float.fromhex("0x1.Cp15")
    if "float8_e4m3fn" in str(dt):
        return -float.fromhex("0x1.Cp8"), float.fromhex("0x1.Cp8")
    if "hifloat8" in str(dt):
        return -float.fromhex("0x1.p15"), float.fromhex("0x1.p15")
    numpy_dtype = np.dtype(dt)
    if numpy_dtype.kind in "iu":
        numpy_info = np.iinfo(numpy_dtype)
    else:
        numpy_info = np.finfo(numpy_dtype)
    return numpy_info.min, numpy_info.max


def _set_float_overflow_mode(dst_type, round_data):
    dst_type_str = DATA_TYPE_INT_TO_STR[dst_type]
    max_norm = _get_dtype_range(dst_type_str)[1]
    np.clip(round_data, a_min=-max_norm, a_max=max_norm, out=round_data)
    round_data = np.nan_to_num(round_data, nan=0.0, copy=False)
    return round_data


def _dst_numpy_dtype(dst_type):
    if dst_type == DST_TYPE_HIFLOAT8:
        from en_dtypes import hifloat8

        return hifloat8
    if dst_type == DST_TYPE_FLOAT8_E5M2:
        from ml_dtypes import float8_e5m2

        return float8_e5m2
    if dst_type == DST_TYPE_FLOAT8_E4M3FN:
        from ml_dtypes import float8_e4m3fn

        return float8_e4m3fn
    raise ValueError(
        f"Unsupported dst_type {dst_type}, only 34(hifloat8)/35(float8_e5m2)/36(float8_e4m3fn)."
    )


def _saturate_and_cast(values, dst_type):
    """SAT cast to the target type: clip to the maximum finite value first (the cast libraries
    produce inf/NaN on overflow), then round; NaN maps to 0 like the kernel's saturated cast."""
    work = np.array(values, dtype=np.float32, copy=True)
    work = _set_float_overflow_mode(dst_type, work)
    return work.astype(_dst_numpy_dtype(dst_type), copy=False)


def _group_bounds(x, group_list):
    """Element offsets of the group boundaries.  group_list holds cumulative row counts."""
    total = int(x.size)
    if group_list is None:
        return [0, total]
    dim1 = int(x.shape[-1]) if x.ndim >= 1 else 1
    bounds = [0]
    for value in np.asarray(group_list).reshape(-1):
        bounds.append(min(int(value) * dim1, total))
    if bounds[-1] != total:
        bounds[-1] = total
    return bounds


def _group_amax(flat_fp32, bounds):
    num_groups = len(bounds) - 1
    amax = np.zeros(num_groups, dtype=np.float32)
    for group in range(num_groups):
        start, end = bounds[group], bounds[group + 1]
        if end > start:
            amax[group] = np.max(np.abs(flat_fp32[start:end]))
    return amax


def _repeat_per_group(values_fp64, bounds):
    sizes = np.diff(np.asarray(bounds, dtype=np.int64))
    return np.repeat(values_fp64, sizes)


__golden__ = {"kernel": {"quant_max": "quant_max_golden"}}


def quant_max_golden(
    x,
    scale=None,
    group_list=None,
    *,
    round_mode="rint",
    dst_type=35,
    dst_type_max=DEFAULT_DST_TYPE_MAX,
    **kwargs,
):
    """
    Golden function for quant_max.
    All the parameters (names and order) follow @quant_max_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        x: input tensor (float32 / float16 / bfloat16).
        scale: static quantization scale, one value per group; None means dynamic quantization.
        group_list: cumulative row counts of the groups; None means Per-Tensor.
        round_mode, dst_type, dst_type_max: operator attributes.
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        (y, amax) for static quantization, (y, amax, y_scale) for dynamic quantization.
    """
    x = np.asarray(x)
    x_fp32 = x.astype(np.float32, copy=False)
    flat_fp32 = x_fp32.reshape(-1)
    bounds = _group_bounds(x, group_list)
    num_groups = len(bounds) - 1

    amax_fp32 = _group_amax(flat_fp32, bounds)
    amax = amax_fp32.astype(x.dtype, copy=False)
    flat_fp64 = flat_fp32.astype(np.float64)

    if scale is not None:
        scale_fp32 = np.asarray(scale, dtype=np.float32).reshape(-1)
        if scale_fp32.size == 1 and num_groups > 1:
            scale_fp32 = np.full(num_groups, scale_fp32[0], dtype=np.float32)
        if scale_fp32.size != num_groups:
            raise ValueError(
                f"scale length {scale_fp32.size} does not match num_groups {num_groups}"
            )
        y = (
            flat_fp64 * _repeat_per_group(scale_fp32.astype(np.float64), bounds)
        ).astype(np.float32)
        return _saturate_and_cast(y, dst_type).reshape(x.shape), amax

    eff_dst_type_max = np.float64(DST_TYPE_MAX_OVERRIDE.get(dst_type, dst_type_max))
    # amax == 0 -> q = 0 (y all zero); NaN amax keeps NaN through the multiply and is flushed to 0 by
    # the saturated cast, matching the kernel; Inf amax gives q = 0 as well.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        q = np.where(
            amax_fp32 > 0.0, eff_dst_type_max / amax_fp32.astype(np.float64), 0.0
        )
    y = (flat_fp64 * _repeat_per_group(q, bounds)).astype(np.float32)
    y = _saturate_and_cast(y, dst_type).reshape(x.shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        y_scale = (amax_fp32 / np.float32(eff_dst_type_max)).astype(np.float32)
    return y, amax, y_scale
