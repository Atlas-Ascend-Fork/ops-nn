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

import numpy as np

__golden__ = {"kernel": {"dynamic_block_quant": "dynamic_block_quant_golden"}}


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
    16: "complex64",
    17: "complex128",
    18: "qint8",
    19: "qint16",
    20: "qint32",
    21: "quint8",
    22: "quint16",
    23: "resource",
    25: "dual",
    26: "variant",
    27: "bfloat16",
    29: "int4",
    30: "uint1",
    31: "int2",
    32: "uint2",
    33: "complex32",
    34: "hifloat8",
    35: "float8_e5m2",
    36: "float8_e4m3fn",
    37: "float8_e8m0",
    40: "float4_e2m1",
    41: "float4_e1m2",
    42: "hifloat4",
}


def _get_dtype_range(dt):
    if "bfloat16" in str(dt):
        return -float.fromhex("0x1.FEp127"), float.fromhex("0x1.FEp127")
    if "uint4" in str(dt):
        return 0, 15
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
    if "complex32" in str(dt):
        dt = "float16"
    numpy_dtype = np.dtype(dt)
    if numpy_dtype.kind in "iu":
        numpy_info = np.iinfo(numpy_dtype)
    else:
        numpy_info = np.finfo(numpy_dtype)
    return numpy_info.min, numpy_info.max


def dynamic_block_quant_golden(
    x,
    *,
    min_scale=0.0,
    round_mode="rint",
    dst_type=35,
    row_block_size=1,
    col_block_size=128,
    dst_type_max=0.0,
    **kwargs,
):
    """
    Golden function for dynamic_block_quant.
    All the parameters (names and order) follow @dynamic_block_quant_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Mirrors the device formula (aclnnDynamicBlockQuantV2 docs):
        input_max = block_reduce_max(abs(x))   -- inf/NaN are kept, no pre-filtering
        scale = min(input_max / DST_TYPE_MAX, 1/min_scale)  -- clamp skipped when scale is inf/NaN
        y = SAT-cast(x / scale)                -- NaN maps to 0
    A 3-D input [B, M, N] is processed per batch; blocks never cross the batch dim.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    """

    def block_max_with_padding(x, row_block_size, col_block_size):
        # 获取数组的形状
        rows, cols = x.shape

        # 计算需要填充的行数和列数
        pad_rows = (row_block_size - rows % row_block_size) % row_block_size
        pad_cols = (col_block_size - cols % col_block_size) % col_block_size

        # 对数组进行填充，填充值为 0
        x_padded = np.pad(
            x, ((0, pad_rows), (0, pad_cols)), mode="constant", constant_values=0
        )

        # 获取填充后数组的形状
        padded_rows, padded_cols = x_padded.shape

        # 计算每个块的行和列数
        row_blocks = padded_rows // row_block_size
        col_blocks = padded_cols // col_block_size

        # 初始化结果数组
        result = np.zeros((row_blocks, col_blocks))

        # 对每个块进行取最大值操作
        for i in range(row_blocks):
            for j in range(col_blocks):
                # 获取当前块
                block = x_padded[
                    i * row_block_size : (i + 1) * row_block_size,
                    j * col_block_size : (j + 1) * col_block_size,
                ]
                # 取最大值；np.max 会传播 NaN、保留 inf，与设备侧位运算 absmax 一致
                result[i, j] = np.max(block)

        return result

    def quant_plane(x_plane):
        dst_type_str = DATA_TYPE_INT_TO_STR[dst_type]

        # 计算 max_value 根据 dst_type_str（与 kernel GetDstTypeMaxValue 一致）
        if dst_type_str == "hifloat8":
            max_value = float(dst_type_max) if dst_type_max != 0 else pow(2, 15)
        elif dst_type_str == "float8_e5m2":
            max_value = (2 - pow(2, -2)) * pow(2, 15)
        elif dst_type_str == "float8_e4m3fn":
            max_value = (2 - pow(2, -2)) * pow(2, 8)
        elif dst_type_str == "int8":
            max_value = 127.0
        else:
            raise ValueError(
                "dynamic_block_quant golden does not support dst_type %s (%s)"
                % (dst_type, dst_type_str)
            )

        # input_max = block_reduce_max(abs(x))：不剔除 inf/NaN（np.abs 保留二者，np.max 传播 NaN）
        block_max = block_max_with_padding(
            np.abs(x_plane), row_block_size, col_block_size
        )
        block_max_f32 = block_max.astype(np.float32)

        # 计算 scale
        scale = block_max_f32 / np.float32(max_value)
        if min_scale != 0:
            # 设备侧仅在 scale 有限时做 min(scale, 1/min_scale) 钳位，inf/NaN 原样透传
            finite = scale < np.float32(np.inf)
            scale = np.where(
                finite, np.minimum(scale, np.float32(1.0 / min_scale)), scale
            )
        scale = scale.astype(np.float32)

        # 扩展 scale，使每个块的缩放因子应用到对应的区域
        scale_expanded = np.zeros_like(x_plane).astype(np.float32)
        for i in range(scale.shape[0]):
            for j in range(scale.shape[1]):
                scale_expanded[
                    i * row_block_size : (i + 1) * row_block_size,
                    j * col_block_size : (j + 1) * col_block_size,
                ] = scale[i, j]

        # y = SAT-cast(x / scale)：inf/scale -> inf -> clip 到 ±max_norm；
        # NaN/scale、0/0、inf/inf -> NaN -> 0
        x_f32 = x_plane.astype(np.float32)
        with np.errstate(invalid="ignore", divide="ignore"):
            out_f32 = x_f32 / scale_expanded
        max_norm = _get_dtype_range(dst_type_str)[1]
        np.clip(out_f32, a_min=-max_norm, a_max=max_norm, out=out_f32)
        # 不做十进制预舍入，避免商落在 x.5 舍入边界时被提前翻转
        round_data = out_f32
        # NPU will cast NaN (with or without sign) to positive ZERO (sign is dropped)
        round_data = np.nan_to_num(round_data, nan=0.0, copy=False)

        if dst_type == 2:
            round_data = np.rint(round_data).astype(np.int8)
            np.clip(round_data, -128, 127, out=round_data)
        elif dst_type == 35:
            from ml_dtypes import float8_e5m2

            round_data = round_data.astype(float8_e5m2, copy=False)
        elif dst_type == 36:
            from ml_dtypes import float8_e4m3fn

            round_data = round_data.astype(float8_e4m3fn, copy=False)
        elif dst_type == 34:
            from en_dtypes import hifloat8

            round_data = round_data.astype(hifloat8, copy=False)

        return round_data, scale

    x = np.asarray(x)
    if x.ndim == 2:
        return quant_plane(x)
    if x.ndim == 3:
        y_list = []
        scale_list = []
        for b in range(x.shape[0]):
            y_b, scale_b = quant_plane(x[b])
            y_list.append(y_b)
            scale_list.append(scale_b)
        return np.stack(y_list, axis=0), np.stack(scale_list, axis=0)
    raise ValueError(
        "dynamic_block_quant golden expects a 2-D/3-D x, got shape %s" % (x.shape,)
    )
