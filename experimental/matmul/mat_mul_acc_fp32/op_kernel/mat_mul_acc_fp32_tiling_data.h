/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mat_mul_acc_fp32_tiling_data.h
 * \brief Tiling data shared (byte-identical) between host tiling and device kernel.
 */

#ifndef MAT_MUL_ACC_FP32_TILING_DATA_H
#define MAT_MUL_ACC_FP32_TILING_DATA_H

#include <cstdint>

#include "kernel_tiling/kernel_tiling.h"

struct MatMulAccFp32TilingData {
    TCubeTiling cubeTiling;

    int32_t m; // M = a rows
    int32_t k; // K = a cols = b rows
    int32_t n; // N = b cols
    int32_t blockDim;
    int32_t mTotalCnt; // number of M tiles
    int32_t nTotalCnt; // number of N tiles
    int32_t mBaseTail; // rows in the last M tile
    int32_t nBaseTail; // cols in the last N tile
};

#endif // MAT_MUL_ACC_FP32_TILING_DATA_H
