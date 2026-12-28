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
constexpr int32_t SCATTER_EXEC_SIMD = 0;             // primary SIMD (DMA + vector) path
constexpr int32_t SCATTER_EXEC_SIMT = 1;             // fallback SIMT path
constexpr int32_t SCATTER_EXEC_SIMT_ATOMIC = 2;      // SIMT atomic-update path for small afterAxis
constexpr int32_t SCATTER_EXEC_SIMT_ATOMIC_FP32 = 3; // same with fp32 workspace accumulation for FLOAT16
constexpr int64_t SCATTER_ATOMIC_MIN_SCATTERS = 65536;
constexpr int64_t SCATTER_ATOMIC_MAX_AFTER_AXIS = 64;
constexpr int64_t SCATTER_ATOMIC_FP32_MAX_ELEMS = 268435456; // 256M elements -> 1GiB fp32 workspace
constexpr uint32_t SCATTER_ATOMIC_CACHE_SIZE = 4096U;
constexpr uint32_t SCATTER_FP32_WS_CACHE_BYTES = 2U * SCATTER_ATOMIC_CACHE_SIZE * sizeof(uint32_t);
constexpr uint32_t SCATTER_FP32_WS_STRIDE_BYTES = 64U;
constexpr uint32_t SCATTER_FP32_WS_UB_MARGIN_BYTES = 1024U;
constexpr uint32_t SCATTER_FP32_WS_TILE_ALIGN_ELEMS = 16U;
constexpr uint32_t SCATTER_FP32_WS_TILE_MAX_ELEMS = 8192U;
constexpr uint32_t SCATTER_FP32_WS_TILE_MIN_ELEMS = 256U;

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

// Column-split path budget constants shared by host tiling and kernel.  The
// path splits the after-axis (updateDataNum) across cores so large-D / few-slot
// shapes still use every core, and accumulates all updates of a target slot in
// UB fp32 before a single rounding write-back.
constexpr uint32_t SCATTER_COLSPLIT_TILE_ELEMS = 4096U;
constexpr uint32_t SCATTER_COLSPLIT_TILE_FP16_ELEMS = 8192U;
constexpr uint64_t SCATTER_COLSPLIT_FP16_MIN_UB_BYTES = 192ULL * 1024ULL;
constexpr uint32_t SCATTER_COLSPLIT_INDICES_BYTES = 16U * 1024U;
constexpr uint32_t SCATTER_COLSPLIT_OFFSET_BYTES = 32U * 1024U;
constexpr uint32_t SCATTER_COLSPLIT_HEAD_BYTES = 16U * 1024U;
constexpr uint32_t SCATTER_COLSPLIT_NEXT_BYTES = 16U * 1024U;
constexpr int64_t SCATTER_COLSPLIT_MAX_SLOTS = 4096;
constexpr int64_t SCATTER_COLSPLIT_MAX_ROWS = 4096;
constexpr int64_t SCATTER_COLSPLIT_MIN_COLS_PER_CORE = 64;

struct ScatterNonAliasingAddTilingData {
    int64_t totalElements;
    int64_t perCoreElements;
    int64_t totalScatters;
    int64_t updateDataNum;
    int32_t K;
    int32_t execMode; // SCATTER_EXEC_SIMD / SCATTER_EXEC_SIMT / SCATTER_EXEC_SIMT_ATOMIC(_FP32)
    int64_t strides[MAX_STRIDES];
    int32_t residentMode;    // 1 when the UB-resident slot accumulator path is eligible
    int32_t colSplitMode;    // 1 when the column-split path is selected (perCoreElements = per-core columns)
    int32_t atomicTileElems; // UB tile elements for fp32 workspace init/finalize (0 when mode not used)
};

static_assert(sizeof(ScatterNonAliasingAddTilingData) == 120,
              "ScatterNonAliasingAddTilingData size must stay 112 bytes");

#endif
