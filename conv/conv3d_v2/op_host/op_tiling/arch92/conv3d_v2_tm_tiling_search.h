/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_CONV3D_V2_TM_TILING_SEARCH_H
#define OPS_CONV3D_V2_TM_TILING_SEARCH_H

#include <array>
#include <limits>
#include <map>
#include <utility>
#include <vector>
#include "conv3d_v2_tm_tiling_types.h"

namespace optiling {
namespace conv_ops_tiling {
namespace w5hd_mmode_9201 {
struct CandidateScore;

constexpr double PRUNE_EPSILON_US = 1e-9;
namespace search {
constexpr double TIE_RATIO = 0.05;
constexpr double MIN_TIE_US = 1.0;
constexpr double ISSUE_SCALE = 1e9;
constexpr int64_t MAX_PADDING_BLOCKS = 4;

enum class SplitIndex : int64_t { WORK, BATCH_DIM, DEPTH_DIM, M_DIM, N_DIM, ALIGNED_M, ALIGNED_N, SPLIT_SIZE };
using Split = std::array<int64_t, static_cast<std::size_t>(SplitIndex::SPLIT_SIZE)>;
using Axis = std::pair<int64_t, int64_t>;

struct KPair {
    int64_t kSliceAl1;
    int64_t kSliceBl1;
    std::vector<uint64_t> common;
    double aivTime;
    int64_t ubKStep;
    int64_t ubNStep;
    int64_t kSliceAIterations;
    int64_t kSliceBIterations;
};

// Keep only non-dominated entries in each tie band. A faster candidate with
// no larger scalar count survives every subsequent tightening of the band.
class CandidateFrontier {
    using Frontier = std::map<double, std::pair<double, TileConfig>>;
    static constexpr int FRONTIER_COUNT = 2; // Preferred and penalized candidates.
    Frontier front_[FRONTIER_COUNT];
    double limit_ = std::numeric_limits<double>::infinity();
    double best_ = std::numeric_limits<double>::infinity();

public:
    double Limit() const;
    // A faster, clean entry remains eligible whenever this candidate is eligible.
    bool Dominated(double lower, bool avoid, double minIssue) const;
    void Offer(const TileConfig& tile, const CandidateScore& score);
    bool Select(TileConfig& tile) const;
};
} // namespace search

bool Search(const PlanParams& params, TileConfig& result);

} // namespace w5hd_mmode_9201
} // namespace conv_ops_tiling
} // namespace optiling
#endif // OPS_CONV3D_V2_TM_TILING_SEARCH_H
