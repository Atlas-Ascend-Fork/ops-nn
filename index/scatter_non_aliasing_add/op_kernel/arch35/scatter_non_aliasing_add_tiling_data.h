/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SCATTER_NON_ALIASING_ADD_TILING_DATA_H
#define SCATTER_NON_ALIASING_ADD_TILING_DATA_H

constexpr int32_t MAX_STRIDES = 8;

// Kernel execution mode stored in ScatterNonAliasingAddTilingData::execMode.
constexpr int32_t SCATTER_EXEC_SIMD = 0; // primary SIMD (DMA + vector) path
constexpr int32_t SCATTER_EXEC_SIMT = 1; // fallback SIMT path

// UB-resident accumulator path budget constants shared by host tiling and kernel.
constexpr uint32_t SCATTER_RESIDENT_STAGING_BYTES = 48U * 1024U;
constexpr uint32_t SCATTER_RESIDENT_INDICES_BYTES = 16U * 1024U;
constexpr uint32_t SCATTER_RESIDENT_OFFSET_BYTES = 16U * 1024U;
constexpr uint32_t SCATTER_RESIDENT_META_BYTES = 8U * 1024U;
constexpr uint32_t SCATTER_RESIDENT_STRIDE_BYTES = 256U;
constexpr uint32_t SCATTER_RESIDENT_ACC_ELEM_BYTES = 4U;
constexpr uint32_t SCATTER_RESIDENT_SLACK_BYTES = 256U;
constexpr uint32_t SCATTER_RESIDENT_MARGIN_BYTES = 512U;
constexpr int64_t SCATTER_RESIDENT_ALIGN_BYTES = 32;
constexpr int64_t SCATTER_RESIDENT_MAX_BATCH_ROWS = 1024;

struct ScatterNonAliasingAddTilingData {
    int64_t totalElements;
    int64_t perCoreElements;
    int64_t totalScatters;
    int64_t updateDataNum;
    int32_t K;
    int32_t execMode; // SCATTER_EXEC_SIMD / SCATTER_EXEC_SIMT
    int64_t strides[MAX_STRIDES];
    int32_t residentMode; // 1 when the UB-resident slot accumulator path is eligible
    int32_t reserved;     // tail padding to match opParaSize (112 bytes)
};

static_assert(sizeof(ScatterNonAliasingAddTilingData) == 112,
              "ScatterNonAliasingAddTilingData size must stay 112 bytes");

#endif
