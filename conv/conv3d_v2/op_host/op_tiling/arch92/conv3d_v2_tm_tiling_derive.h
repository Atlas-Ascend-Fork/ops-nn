/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_CONV3D_V2_TM_TILING_DERIVE_H
#define OPS_CONV3D_V2_TM_TILING_DERIVE_H

#include "conv3d_v2_tm_tiling_types.h"

namespace optiling {
namespace conv_ops_tiling {
namespace w5hd_mmode_9201 {
struct DerivedInfo {
    int64_t kTot;
    int64_t mTotal;
    int64_t iterateMnOrder;
    int64_t singleCoreM;
    int64_t singleCoreN;
    int64_t doBatchIters;
    int64_t mAl1Iters;
    int64_t nBl1Iters;
    int64_t mL0ItersTotal;
    int64_t nL0ItersTotal;
    int64_t mStepAlign;
    int64_t nStepAlign;
    int64_t kBl1;
    int64_t kAIters;
    int64_t kBIters;
    bool kAl1Full;
    bool kBl1Full;
    bool biasFullLoadFlag;
    int64_t aL1InputSpan;      // Valid input rows of the first AL1 load times input width, in elements.
    int64_t maxAl1InputHeight; // Rows reserved for the largest core, not necessarily the representative core.
    int64_t depthStart;
    int64_t aL1Bytes;
    int64_t bL1Bytes;
    int64_t biasL1Bytes;
    int64_t l1Need;
    int64_t l0aBytes;
    int64_t l0bBytes;
    int64_t l0cBytes;
    int64_t bUbKStep;
    int64_t bUbNStep;
    int64_t firstFmapBytes;
    int64_t firstWeightBytes;
    int64_t firstBiasBytes;
    int64_t firstBiasBtBytes;
    int64_t fmapBytes;
    int64_t weightBytes;
    int64_t biasBytes;
    int64_t biasBtBytes;
    int64_t fmapIters;
    int64_t weightIters;
    int64_t mte2Bytes;
    int64_t mte1ABytes;
    int64_t mte1BBytes;
    int64_t mte1Bytes;
    int64_t fixpipeBytes;
    int64_t mmadMacs;
};

namespace detail {
int64_t Overlap(int64_t begin, int64_t end, int64_t lo, int64_t hi);

struct MProfile {
    int64_t size;
    int64_t loops;
    int64_t rows;
    int64_t first;
};

// Internal boundaries are x = start + i * step, i = 1..count. Solve x == 0 (mod width)
// by extended Euclid once, then count row-aligned boundaries in any prefix.
struct RowHits {
    int64_t first;
    int64_t period;

    int64_t Prefix(int64_t count) const;
};

struct RowStride {
    int64_t gcd;
    int64_t period;
    int64_t inverse;

    RowHits Hits(int64_t start, int64_t width, int64_t count) const;
};

RowStride GetRowStride(int64_t step, int64_t width);

MProfile ProfileM(const PlanParams& params, const TileConfig& tile, int64_t start, int64_t size,
                  const RowStride& stride);

// Only the first block, the first maximum, and the tail can win on an axis.
// Equal-sized blocks differ only in rows (M) or planes (D). When the other
// factor vanishes, the first block wins even if its own factor is smaller.
struct MStats {
    MProfile first{};
    MProfile peak{};
    MProfile tail{};
};

// Scoped to a single shape, M split and (mAL1, mL0). Reuse across all N/K tiles.
struct MCache {
    static constexpr int REUSE_MODE_COUNT = 2;
    MStats stats[REUSE_MODE_COUNT];

    const MStats& Get(const PlanParams& params, const TileConfig& tile, const DerivedInfo& derived,
                      int64_t singleCoreM);
};

struct NProfile {
    int64_t size;
    int64_t tiles;
    int64_t loops;
    int64_t weighted;
};

NProfile ProfileN(const TileConfig& tile, int64_t channels);

struct Core {
    int64_t batch;
    int64_t depth;
    int64_t start;
    int64_t planes;
    int64_t channels;
};

void Accumulate(const PlanParams& params, const TileConfig& tile, const Core& core, const MProfile& mProfile,
                const NProfile& nProfile, DerivedInfo& derived);

void Traffic(const PlanParams& params, const TileConfig& tile, int64_t singleCoreM, int64_t singleCoreN, MCache& cache,
             DerivedInfo& derived);

int64_t InferMaxHiL1(const PlanParams& params, const TileConfig& tile, int64_t singleCoreM);
void UbSteps(const PlanParams& params, DerivedInfo& derived);

// Shared by early candidate pruning and final tile validation.
bool IsRegisteredTile(const PlanParams& params, const TileConfig& tile, const DerivedInfo& derived);
} // namespace detail

// For a fixed iteration order only kL0 and ping-pong flags may vary here.
void Update(const PlanParams& params, const TileConfig& tile, DerivedInfo& derived);

// Changing K slices preserves the representative core only within one (A-full, B-full, order) group.
void UpdateK(const PlanParams& params, const TileConfig& tile, DerivedInfo& derived);

// Search needs the representative core and MTE1 traffic before it needs
// any K-slice-specific data. Defer UB and first-load work until after pruning.
DerivedInfo DeriveCore(const PlanParams& params, const TileConfig& tile, detail::MCache& cache);

DerivedInfo Derive(const PlanParams& params, const TileConfig& tile, detail::MCache& cache);

DerivedInfo Derive(const PlanParams& params, const TileConfig& tile);

bool IsValidTile(const PlanParams& params, const TileConfig& tile, const DerivedInfo& derived);

} // namespace w5hd_mmode_9201
} // namespace conv_ops_tiling
} // namespace optiling
#endif // OPS_CONV3D_V2_TM_TILING_DERIVE_H
