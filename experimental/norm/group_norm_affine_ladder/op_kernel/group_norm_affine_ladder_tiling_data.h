/**
 * Copyright (c) 2026 weixin_63345884 and dhltat.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file group_norm_affine_ladder_tiling_data.h
 * \brief Runtime tiling data for GroupNormAffineLadder.
 */

#ifndef GROUP_NORM_AFFINE_LADDER_TILING_DATA_H
#define GROUP_NORM_AFFINE_LADDER_TILING_DATA_H

#include <cstdint>
#include <cstddef>

// The static tiny leaf only needs this 64-byte prefix.  Keeping the same
// field offsets in the full layout lets that leaf transfer one short tiling
// record while all other leaves retain the full record.
struct GroupNormAffineLadderTinyTilingData {
    int64_t blockFactor = 1;
    int64_t totalGroups = 0;
    int64_t numGroups = 1;
    int64_t channels = 0;
    int64_t channelsPerGroup = 0;
    int64_t spatial = 0;
    int64_t groupElements = 0;
    float epsilon = 1.0e-5f;
    float invGroupElements = 0.0f;
};

struct GroupNormAffineLadderTilingData {
    int64_t blockFactor = 1; // groups handled by a regular core
    int64_t totalGroups = 0; // N * numGroups
    int64_t numGroups = 1;
    int64_t channels = 0;
    int64_t channelsPerGroup = 0;
    int64_t spatial = 0;
    int64_t groupElements = 0;
    float epsilon = 1.0e-5f;
    float invGroupElements = 0.0f;
    int64_t outputFactor = 8192; // elements handled by one output tile
    int64_t ubFactor = 8192;     // elements handled by one statistics tile
    int64_t lastCoreGroups = 0;
    int64_t channelsAlign = 0;
    int32_t statisticsPrefetchMode = 1; // 1=off, 2=FP32 depth2, 3=2-byte depth1
    int32_t outputSplitWorkers = 1;     // identical moments, disjoint output channel ranges
};

// Static streaming kernels keep the shared 64-byte prefix and encode the
// single-group queue layout in the binary rather than transferring it per call.
template <int32_t StatisticsMode>
struct GroupNormAffineLadderStaticStreamTilingData : GroupNormAffineLadderTinyTilingData {
    static constexpr int64_t blockFactor = 1;
    static constexpr int64_t outputFactor = 16384;
    static constexpr int64_t ubFactor = 16384;
    static constexpr int64_t lastCoreGroups = 1;
    static constexpr int64_t channelsAlign = 512;
    static constexpr int32_t statisticsPrefetchMode = StatisticsMode;
    static constexpr int32_t outputSplitWorkers = 1;
};
using GroupNormAffineLadderStaticShiftedTilingData = GroupNormAffineLadderStaticStreamTilingData<3>;
using GroupNormAffineLadderStaticRawTilingData = GroupNormAffineLadderStaticStreamTilingData<6>;
static_assert(sizeof(GroupNormAffineLadderStaticShiftedTilingData) == 64);
static_assert(sizeof(GroupNormAffineLadderStaticRawTilingData) == 64);

// The fixed pair leaf is selected only when both owned groups are present.
struct GroupNormAffineLadderStaticPairTilingData : GroupNormAffineLadderTinyTilingData {
    static constexpr int64_t blockFactor = 2;
    static constexpr int64_t outputFactor = 8192;
    static constexpr int64_t ubFactor = 8192;
    static constexpr int64_t lastCoreGroups = 2;
    static constexpr int64_t channelsAlign = 512;
    static constexpr int32_t statisticsPrefetchMode = 1;
    static constexpr int32_t outputSplitWorkers = 1;
};
static_assert(sizeof(GroupNormAffineLadderStaticPairTilingData) == 64);

static_assert(sizeof(GroupNormAffineLadderTinyTilingData) == 64);
static_assert(offsetof(GroupNormAffineLadderTilingData, invGroupElements) ==
              offsetof(GroupNormAffineLadderTinyTilingData, invGroupElements));

#endif // GROUP_NORM_AFFINE_LADDER_TILING_DATA_H
