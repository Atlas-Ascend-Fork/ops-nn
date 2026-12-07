/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_NORM_CENTRALIZATION_TILING_DATA_H_
#define OPS_NORM_CENTRALIZATION_TILING_DATA_H_
#include <cstdint>

namespace Centralization {
constexpr int64_t kCompactLayoutSegments = 8;
// Every non-unit segment contributes at least a factor of two to the int64 element count.
constexpr int64_t kLayoutCapacity = 64;
constexpr int64_t kSegmentDataSlots = 2 * kLayoutCapacity;
constexpr int64_t kMaxPackedFp32Columns = 320;
constexpr int64_t kMaxBatchedSuffixElements = 2048;
constexpr int64_t kStridedSuffixPath = 2;
constexpr int64_t kInterleavedColumnsPath = 3;
constexpr int64_t kMaxInterleavedGroups = 32;
} // namespace Centralization

struct CentralizationTilingData {
    int64_t reduceRank = 0;
    int64_t keepRank = 0;
    int64_t groupCount = 0;
    int64_t reduceCount = 0;
    int64_t totalCount = 0;
    int64_t blockFactor = 1;
    int64_t rowsPerLoop = 1;
    int64_t rowsPerBatch = 1;
    int64_t ubFactor = 0;
    int64_t bufNum = 2;
    int64_t largePath = 0;
    int64_t largePlane = 0;
    int64_t rowParallel = 0;
    int64_t coresPerRow = 1;
    int64_t alignedCoresPerRow = 1;
    int64_t alignedReduce = 0;
    int64_t contiguousGeneric = 0;
    int64_t meanCache = 0;
    int64_t groupVector = 0;
    int64_t contiguousOuterCount = 1;
    int64_t contiguousInnerCount = 1;
    int64_t contiguousInnerTileElements = 0;
    int64_t contiguousInnerTileCount = 0;
    // 通用连续路径的均值累加槽数（2 的幂，1 表示单链累加）。
    // 多个槽轮转累加后两两折叠，把 fp32 累加链长由 R 降到 R/numAccSlots + log2(numAccSlots)。
    int64_t numAccSlots = 1;
    int64_t smallContiguous = 0;
    int64_t smallContiguousMode = 0;
    int64_t smallContiguousBlockElements = 0;
    int64_t smallContiguousMeanElements = 0;
    int64_t largeContiguousSmallInner = 0;
    int64_t largeContiguousReduceTile = 0;
    int64_t irregularVectorizable = 0;
    int64_t irregularReduceChunks = 1;
    int64_t irregularPartialStride = 0;
    int64_t irregularKeepOuterRank = 0;
    int64_t irregularVectorInnerCount = 1;
    int64_t irregularVectorTileElements = 0;
    int64_t irregularVectorTileCount = 0;
    int64_t irregularKeepTileElements = 1;
    int64_t irregularKeepInnerCount = 1;
    int64_t irregularKeepTileCountPerPrefix = 1;
    int64_t irregularKeepTileTaskCount = 1;
    int64_t irregularVectorTaskCount = 1;
    int64_t useReduceOffsetTable = 0;
    int64_t reduceSegmentCount = 0;
    int64_t irregularReduceSuffixElements = 1;
    int64_t irregularReduceOuterRank = 0;
    int64_t irregularReduceOuterCount = 1;
    uint32_t genericInputBufferBytes = 0;
    uint32_t genericOutputBufferBytes = 0;
    uint32_t genericSumBufferBytes = 0;
    uint32_t largeTrailingInputBufferBytes = 0;
    uint32_t largeTrailingOutputBufferBytes = 0;
    uint32_t largeTrailingCalcBufferBytes = 0;
    uint32_t largeTrailingMeanBufferBytes = 0;
    // Reduction axis used by the strided-suffix and interleaved-column paths.
    uint32_t stridedReduceAxis = 0;
    int64_t irregularKeepOuterIndexStrides[8] = {};
    int64_t irregularReduceOuterIndexStrides[8] = {};
    // The offset-table path uses all slots for reduction offsets. The extended path stores dimensions
    // in the first half and strides in the second, with kept segments preceding reduced segments in both.
    int64_t segmentData[Centralization::kSegmentDataSlots] = {};
    int64_t dims[8] = {};
    int64_t keepDims[8] = {};
    int64_t keepIndexStrides[8] = {};
    int64_t keepStrides[8] = {};
    int64_t reduceDims[8] = {};
    int64_t reduceIndexStrides[8] = {};
    int64_t reduceStrides[8] = {};
    int64_t reduceMask[8] = {};
};
#endif
