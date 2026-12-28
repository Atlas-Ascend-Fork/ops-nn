/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "conv3d_v2_tm_tiling_search.h"
#include <algorithm>
#include <cmath>
#include <iterator>
#include <tuple>
#include "conv3d_v2_tm_tiling_cost.h"

namespace optiling {
namespace conv_ops_tiling {
namespace w5hd_mmode_9201 {
namespace search {
namespace {
constexpr int AXIS_CANDIDATE_COUNT = 3;
constexpr int L1_MODE_COUNT = 4;
constexpr int SINGLE_SIDED_MODE_COUNT = 2;
using L1Modes = std::array<BufferMode, L1_MODE_COUNT>;
// Partial/partial, B full, A full, then both full in either iteration order.
constexpr int FULL_A_STRIDE = 2;
constexpr int SPLIT_GROUP_COUNT = 5;

std::vector<Split> Splits(const PlanParams& params)
{
    std::vector<Split> result;
    const int64_t mTotal = params.hout * params.wout;
    for (int64_t b = 1; b <= std::min(params.cores, params.batch); ++b) {
        const auto singleCoreBatch = CeilDiv(params.batch, b);
        if ((b - 1) * singleCoreBatch >= params.batch) {
            continue;
        }
        for (int64_t z = 1; z <= std::min(params.cores / b, params.dout); ++z) {
            const auto singleCoreDepth = CeilDiv(params.dout, z);
            if ((z - 1) * singleCoreDepth >= params.dout) {
                continue;
            }
            for (int64_t n = 1; n <= std::min(params.cores / (b * z), CeilDiv(params.cout, detail::BLOCK)); ++n) {
                const auto singleCoreN = AlignUp(CeilDiv(AlignUp(params.cout, detail::BLOCK), n), detail::BLOCK);
                if ((n - 1) * singleCoreN >= params.cout) {
                    continue;
                }
                for (int64_t i = 1; i <= std::min(mTotal, params.cores / (b * z * n)); ++i) {
                    const auto singleCoreM = CeilDiv(AlignUp(mTotal, detail::BLOCK), i);
                    if ((i - 1) * singleCoreM < mTotal) {
                        const auto alignedM = AlignUp(singleCoreM, detail::BLOCK);
                        result.push_back({singleCoreBatch * singleCoreDepth * alignedM * singleCoreN, b, z, i, n,
                                          alignedM, singleCoreN});
                    }
                }
            }
        }
    }
    std::sort(result.begin(), result.end());
    return result;
}

std::vector<Axis> AxisTileConfigs(int64_t size, int64_t limit)
{
    std::vector<Axis> result;
    for (int64_t l0 = detail::BLOCK; l0 <= std::min(size, limit); l0 += detail::BLOCK) {
        const auto cover = AlignUp(size, l0);
        if (cover - size > MAX_PADDING_BLOCKS * detail::BLOCK) {
            continue;
        }
        // Consider one L0 tile, full coverage and a half-axis split.
        std::array<int64_t, AXIS_CANDIDATE_COUNT> values{l0, cover, size / 2};
        std::sort(values.begin(), values.end());
        const auto end = std::unique(values.begin(), values.end());
        for (auto it = values.begin(); it != end; ++it) {
            if (*it >= l0 && *it % l0 == 0) {
                result.emplace_back(*it, l0);
            }
        }
    }
    return result;
}

// Precompute common K divisors and one AIV cost per BL1 slice, local to this shape.
std::vector<KPair> KGrid(const PlanParams& params)
{
    std::vector<uint64_t> grid;
    const auto k0 = params.K0();
    const auto blocks = CeilDiv(params.cin, k0);
    const auto sliceUnit = k0 * detail::FILTER_HW;
    conv_tiling::CalcCommFactor(blocks, UINT16_MAX / sliceUnit, grid);
    conv_tiling::VectorElementMultip(grid, sliceUnit);
    if (params.TotalK() <= UINT16_MAX) {
        grid.push_back(params.TotalK());
    }
    std::vector<KPair> slices;
    for (int64_t kSliceBl1 : grid) {
        TileConfig tile{};
        tile.kBl1 = kSliceBl1;
        DerivedInfo derived{};
        derived.kBl1 = kSliceBl1;
        detail::UbSteps(params, derived);
        slices.push_back({0,
                          kSliceBl1,
                          {},
                          cost_model::AivTime(params, tile, derived),
                          derived.bUbKStep,
                          derived.bUbNStep,
                          0,
                          CeilDiv(params.TotalK(), kSliceBl1)});
    }
    std::vector<KPair> pairs;
    for (int64_t kSliceAl1 : grid) {
        for (size_t i = 0; i < grid.size(); ++i) {
            const int64_t kSliceBl1 = grid[i];
            KPair pair = slices[i];
            // UB steps depend only on BL1. Validate the complete double buffer once.
            if (pair.ubKStep <= 0 || pair.ubNStep <= 0 ||
                detail::DOUBLE_BUFFER * pair.ubKStep * pair.ubNStep * AlignUp(detail::FILTER_HW, k0) * params.elem >
                    params.ubSize) {
                continue;
            }
            pair.kSliceAl1 = kSliceAl1;
            pair.kSliceAIterations = CeilDiv(params.TotalK(), kSliceAl1);
            // Both slices are K0 multiples. Visit common K0-aligned divisors largest first for pruning.
            conv_tiling::CalcCommFactorOfTwoNum(kSliceAl1 / k0, kSliceBl1 / k0, pair.common);
            conv_tiling::VectorElementMultip(pair.common, k0);
            std::reverse(pair.common.begin(), pair.common.end());
            pairs.push_back(std::move(pair));
        }
    }
    return pairs;
}

int64_t KLimit(const PlanParams& params, const TileConfig& tile)
{
    const auto capA = params.l0aSize / (tile.mL0 * params.elem * (1 + static_cast<int64_t>(tile.Al0Db())));
    const auto capB = params.l0bSize / (tile.nL0 * params.elem * (1 + static_cast<int64_t>(tile.Bl0Db())));
    return static_cast<int64_t>(conv_tiling::FloorAlign(std::min({capA, capB, tile.kAl1, tile.kBl1}), params.K0()));
}

} // namespace

double CandidateFrontier::Limit() const { return limit_; }

bool CandidateFrontier::Dominated(double lower, bool avoid, double minIssue) const
{
    if (lower <= best_ || front_[0].empty()) {
        return false;
    }
    auto pos = front_[0].upper_bound(lower);
    return pos != front_[0].begin() && (avoid || std::prev(pos)->second.first <= minIssue);
}

void CandidateFrontier::Offer(const TileConfig& tile, const CandidateScore& score)
{
    if (!std::isfinite(score.time) || score.time > limit_) {
        return;
    }
    if (score.time < best_) {
        best_ = score.time;
        limit_ = best_ + std::max(best_ * TIE_RATIO, MIN_TIE_US);
        for (auto& frontier : front_) {
            frontier.erase(frontier.upper_bound(limit_), frontier.end());
        }
    }
    auto& frontier = front_[score.avoid ? 1 : 0];
    const double issue = std::nearbyint(score.scalar * ISSUE_SCALE);
    auto pos = frontier.upper_bound(score.time);
    if (pos != frontier.begin() && std::prev(pos)->second.first <= issue) {
        return;
    }
    while (pos != frontier.end() && pos->second.first >= issue) {
        pos = frontier.erase(pos);
    }
    frontier[score.time] = {issue, tile};
}

bool CandidateFrontier::Select(TileConfig& tile) const
{
    const auto& frontier = front_[0].empty() ? front_[1] : front_[0];
    if (frontier.empty()) {
        return false;
    }
    tile = frontier.rbegin()->second.second;
    return true;
}

namespace {
// All non-full K slices share traffic and reuse. Only first loads, L1 storage
// and load counts depend on the actual pair. Grid slices divide K exactly.
void SetSlice(const PlanParams& params, const TileConfig& tile, const KPair& pair, DerivedInfo& derived)
{
    derived.kAIters = pair.kSliceAIterations;
    derived.kBIters = pair.kSliceBIterations;
    derived.bUbKStep = pair.ubKStep;
    derived.bUbNStep = pair.ubNStep;
    const auto ci = pair.kSliceAl1 / detail::FILTER_HW;
    const auto depth = derived.kAl1Full ? detail::FILTER_DEPTH : 1;
    const auto planes = detail::Overlap(derived.depthStart, derived.depthStart + depth, params.padHead,
                                        params.din + params.padHead);
    derived.firstFmapBytes = derived.aL1InputSpan * std::min(ci, params.cin) * planes * params.elem;
    derived.firstWeightBytes = pair.kSliceBl1 * std::min(derived.singleCoreN, tile.nBl1) * params.elem;
    derived.aL1Bytes = ci * derived.maxAl1InputHeight * params.win * params.elem;
    derived.bL1Bytes = pair.kSliceBl1 * tile.nBl1 * params.elem;
    derived.l1Need = derived.biasL1Bytes + derived.aL1Bytes + derived.bL1Bytes;
}

int CollectL1Modes(const PlanParams& params, const DerivedInfo& derived, int64_t singleL1, TileConfig& tile,
                   L1Modes& modes)
{
    int count = 0;
    for (BufferMode l1 : {DB_BOTH, DB_B, DB_A, DB_NONE}) {
        tile.l1Pingpong = l1;
        const int64_t dbBytes = static_cast<int64_t>(tile.A1Db()) * derived.aL1Bytes +
                                static_cast<int64_t>(tile.B1Db()) * derived.bL1Bytes;
        if (singleL1 + dbBytes <= params.l1Size && detail::IsRegisteredTile(params, tile, derived)) {
            // A superset of enabled buffers has no larger penalty and is
            // visited first. The two single-sided choices remain incomparable.
            if (l1 != DB_NONE || count == 0) {
                modes[count++] = l1;
            }
            if (l1 == DB_BOTH) {
                break;
            }
        }
    }
    return count;
}

void EvaluateKVariants(const PlanParams& params, const KPair& pair, const CandidateTerms& shared, int64_t singleL1,
                       bool reduce, TileConfig& tile, DerivedInfo& derived, CandidateFrontier& decision)
{
    const auto limit = KLimit(params, tile);
    L1Modes modes{};
    const int count = CollectL1Modes(params, derived, singleL1, tile, modes);
    if (count == 0) {
        return;
    }
    for (int64_t k : pair.common) {
        if (k > limit || (reduce && k != derived.kTot)) {
            continue;
        }
        tile.kL0 = k;
        CandidateTerms fullCandidateTerms{};
        if (k == derived.kTot) {
            Update(params, tile, derived);
            fullCandidateTerms = MakeCandidateTerms(params, tile, derived, pair.aivTime);
        }
        const auto& terms = k == derived.kTot ? fullCandidateTerms : shared;
        tile.l1Pingpong = modes[0];
        auto score = Evaluate(terms, tile);
        if (count == SINGLE_SIDED_MODE_COUNT) {
            tile.l1Pingpong = modes[1];
            const auto other = Evaluate(terms, tile);
            if (other.time < score.time) {
                score = other;
            } else {
                tile.l1Pingpong = modes[0];
            }
        }
        decision.Offer(tile, score);
        // Descending K means all remaining variants have at least this
        // scalar work. Full K can have different reuse, so exclude it.
        if (k != derived.kTot &&
            decision.Dominated(terms.base, terms.avoid, std::nearbyint(score.scalar * ISSUE_SCALE))) {
            break;
        }
    }
}

void Variants(const PlanParams& params, TileConfig tile, const KPair& pair, DerivedInfo& derived,
              CandidateFrontier& decision)
{
    // KGrid checks UB and divisibility, AxisTileConfigs checks M/N alignment,
    // KLimit bounds L0A/B, and the caller has checked single-buffer L0C.
    if (derived.l1Need > params.l1Size) {
        return;
    }
    const bool both = derived.kAl1Full && derived.kBl1Full;
    const auto shared = MakeCandidateTerms(params, tile, derived, pair.aivTime);
    if (!both && (shared.base > decision.Limit() || decision.Dominated(shared.base, shared.avoid, 0.0))) {
        return;
    }
    const auto singleL1 = derived.l1Need;
    // L0C DB has no other cost and is visited first. If it fits, single buffering
    // cannot win: same scalar work and avoidance, non-negative extra serialization.
    tile.l0cPingpong = detail::DOUBLE_BUFFER * derived.l0cBytes <= params.l0cSize;
    for (BufferMode db : {DB_BOTH, DB_NONE, DB_A, DB_B}) {
        // Only the dual-full-load template permits L0 DB off; one-sided DB
        // additionally requires ReduceOneK. Other pairs only admit DB_BOTH.
        if (!both && db != DB_BOTH) {
            break;
        }
        tile.l0Pingpong = db;
        const bool reduce = tile.IsSingleSidedL0();
        if (reduce && tile.iterateMnOrder != tile.SingleSidedOrder()) {
            continue;
        }
        EvaluateKVariants(params, pair, shared, singleL1, reduce, tile, derived, decision);
    }
}

// A full-sized M block dominates the short tail when its row count is no
// smaller: both its L1 and L0 loop counts are also nondecreasing. Otherwise
// retain the conservative tail bound. Test both AL1 reuse modes independently.
bool FullMDominates(const PlanParams& params, const TileConfig& tile, detail::MCache& profiles, int64_t singleCoreM)
{
    if (params.hout * params.wout <= singleCoreM || params.hout * params.wout % singleCoreM == 0) {
        return true;
    }
    // Often the first block alone proves dominance. Comparing it against
    // the tail avoids scanning every intermediate M partition just to prune.
    if (tile.mAl1 == tile.mL0) {
        const auto stride = singleCoreM > tile.mAl1 ? detail::GetRowStride(tile.mAl1, params.wout) :
                                                      detail::RowStride{};
        const auto mTotal = params.hout * params.wout;
        const auto tail = mTotal % singleCoreM;
        if (detail::ProfileM(params, tile, 0, singleCoreM, stride).rows >=
            detail::ProfileM(params, tile, mTotal - tail, tail, stride).rows) {
            return true;
        }
    }
    DerivedInfo shape{};
    shape.mTotal = params.hout * params.wout;
    for (bool full : {false, true}) {
        if (full && params.TotalK() > UINT16_MAX) {
            continue;
        }
        shape.kAl1Full = full;
        const auto& mStats = profiles.Get(params, tile, shape, singleCoreM);
        if (mStats.tail.rows > std::max(mStats.first.rows, mStats.peak.rows)) {
            return false;
        }
    }
    return true;
}

// The representative core maximizes MTE2 bytes, hence even the first
// core is a safe lower bound. Partial K forces both L0 reloads. This
// check precedes construction of all K pairs for a given M/N tile.
bool SkipTraffic(const PlanParams& params, const TileConfig& tile, const detail::MStats& mStats, int64_t singleCoreN,
                 double limit)
{
    const auto singleCoreDepth = CeilDiv(params.dout, tile.doDim);
    const auto singleCoreBatch = CeilDiv(params.batch, tile.batchDim);
    int64_t planes = 0;
    for (int64_t kd = 0; kd < detail::FILTER_DEPTH; ++kd) {
        planes += detail::Overlap(0, singleCoreDepth, params.padHead - kd, params.din + params.padHead - kd);
    }
    const auto nProfile = detail::ProfileN(tile, std::min(singleCoreN, params.cout));
    const auto fmapBytes = mStats.first.rows * nProfile.loops * planes * singleCoreBatch * params.win * params.cin *
                           params.elem;
    const auto weightBytes = nProfile.weighted * singleCoreBatch * singleCoreDepth * mStats.first.loops *
                             params.TotalK() * params.elem;
    const auto rate = cost_model::Rates(params.cores).l2;
    return cost_model::START_US + (fmapBytes + weightBytes) / rate + cost_model::END_US > limit + PRUNE_EPSILON_US;
}

void SearchK(const PlanParams& params, TileConfig tile, int64_t rows, bool partialOnly, const std::vector<KPair>& grid,
             detail::MCache& profiles, CandidateFrontier& decision)
{
    const auto full = params.TotalK();
    DerivedInfo cache[SPLIT_GROUP_COUNT];
    bool ready[SPLIT_GROUP_COUNT]{};
    double floors[SPLIT_GROUP_COUNT]{};
    tile.kL0 = params.K0();
    for (const auto& pair : grid) {
        if (params.elem * ((pair.kSliceAl1 / detail::FILTER_HW) * rows * params.win + pair.kSliceBl1 * tile.nBl1) >
            params.l1Size) {
            continue;
        }
        tile.kAl1 = pair.kSliceAl1;
        tile.kBl1 = pair.kSliceBl1;
        const bool both = pair.kSliceAl1 == full && pair.kSliceBl1 == full;
        for (int order = 0; order <= static_cast<int>(both); ++order) {
            tile.iterateMnOrder = both ? order : static_cast<int>(pair.kSliceAl1 == full);
            const int group = FULL_A_STRIDE * static_cast<int>(pair.kSliceAl1 == full) +
                              static_cast<int>(pair.kSliceBl1 == full) + order;
            auto& derived = cache[group];
            if (!ready[group]) {
                derived = DeriveCore(params, tile, profiles);
                Update(params, tile, derived);
                floors[group] = CalculateLowerBound(params, tile, derived, 0.0);
                if (partialOnly && floors[group] > decision.Limit() + PRUNE_EPSILON_US) {
                    return;
                }
                ready[group] = true;
            }
            const double floor = std::max(floors[group], cost_model::START_US + pair.aivTime + cost_model::END_US);
            if (floor <= decision.Limit() + PRUNE_EPSILON_US) {
                SetSlice(params, tile, pair, derived);
                Variants(params, tile, pair, derived, decision);
            }
        }
    }
}
// A full D block with at least as many valid planes dominates the short
// tail for every M, N and K setting (equal traffic prefers more output).
int64_t MinDepth(const PlanParams& params, int64_t singleCoreDepth)
{
    const auto tail = params.dout % singleCoreDepth;
    if (tail == 0) {
        return singleCoreDepth;
    }
    const auto planes = [&params](int64_t z, int64_t length) {
        int64_t valid = 0;
        for (int64_t k = 0; k < detail::FILTER_DEPTH; ++k) {
            valid += detail::Overlap(z, z + length, params.padHead - k, params.din + params.padHead - k);
        }
        return valid;
    };
    const auto last = planes(params.dout - tail, tail);
    for (int64_t z = 0; z + singleCoreDepth <= params.dout; z += singleCoreDepth) {
        if (planes(z, singleCoreDepth) >= last) {
            return singleCoreDepth;
        }
    }
    return tail;
}

struct SplitSearch {
    const PlanParams& params;
    const std::vector<KPair>& grid;
    const std::vector<Axis>& nTiles;
    int64_t singleCoreM;
    int64_t singleCoreN;
    CandidateFrontier& decision;
};

void SearchNTiles(const SplitSearch& split, TileConfig tile, detail::MCache& profiles)
{
    const auto& [params, grid, nTiles, singleCoreM, singleCoreN, decision] = split;
    const auto rows = detail::InferMaxHiL1(params, tile, singleCoreM);
    // Even the smallest possible A and B buffers must fit before we
    // pay for N enumeration or any representative-core calculations.
    if (rows * params.win * detail::ROW_BYTES + detail::FILTER_HW * detail::BLOCK * detail::ROW_BYTES > params.l1Size) {
        return;
    }
    for (const auto& nTile : nTiles) {
        std::tie(tile.nBl1, tile.nL0) = nTile;
        if (tile.mL0 * tile.nL0 * detail::L0C_ELEM_BYTES > params.l0cSize ||
            detail::ROW_BYTES * (rows * params.win + detail::FILTER_HW * tile.nBl1) > params.l1Size) {
            continue;
        }
        const auto full = params.TotalK();
        const bool partialOnly = full > UINT16_MAX ||
                                 ((full / detail::FILTER_HW) * rows * params.win * params.elem +
                                          detail::ROW_BYTES * detail::FILTER_HW * tile.nBl1 >
                                      params.l1Size &&
                                  full * tile.nBl1 * params.elem + detail::ROW_BYTES * rows * params.win >
                                      params.l1Size);
        if (partialOnly) {
            DerivedInfo shape{};
            shape.mTotal = params.hout * params.wout;
            const auto& mStats = profiles.Get(params, tile, shape, singleCoreM);
            if (SkipTraffic(params, tile, mStats, singleCoreN, decision.Limit())) {
                continue;
            }
        }
        SearchK(params, tile, rows, partialOnly, grid, profiles, decision);
    }
}
} // namespace
} // namespace search

bool Search(const PlanParams& params, TileConfig& result)
{
    search::CandidateFrontier decision;
    const auto grid = search::KGrid(params);
    for (const auto& split : search::Splits(params)) {
        TileConfig tile{};
        tile.batchDim = split[static_cast<std::size_t>(search::SplitIndex::BATCH_DIM)];
        tile.doDim = split[static_cast<std::size_t>(search::SplitIndex::DEPTH_DIM)];
        tile.mDim = split[static_cast<std::size_t>(search::SplitIndex::M_DIM)];
        tile.nDim = split[static_cast<std::size_t>(search::SplitIndex::N_DIM)];
        const auto singleCoreM = CeilDiv(AlignUp(params.hout * params.wout, detail::BLOCK), tile.mDim);
        // M and Do can be represented by a tail core. Using full extents here would
        // incorrectly eliminate candidates for shapes with uneven partitions.
        const auto singleCoreDepth = CeilDiv(params.dout, tile.doDim);
        const auto minM = AlignUp((params.hout * params.wout - 1) % singleCoreM + 1, detail::BLOCK);
        const auto minD = search::MinDepth(params, singleCoreDepth);
        const auto alignedM = split[static_cast<std::size_t>(search::SplitIndex::ALIGNED_M)];
        const auto alignedN = split[static_cast<std::size_t>(search::SplitIndex::ALIGNED_N)];
        const auto work = CeilDiv(params.batch, tile.batchDim) * minD * minM * alignedN;
        const auto floor = cost_model::START_US + work * params.TotalK() / cost_model::CubeRate(params) +
                           cost_model::END_US;
        if (floor > decision.Limit() + PRUNE_EPSILON_US) {
            continue;
        }
        const auto fullWork = CeilDiv(params.batch, tile.batchDim) * minD * alignedM * alignedN;
        const auto fullFloor = cost_model::START_US + fullWork * params.TotalK() / cost_model::CubeRate(params) +
                               cost_model::END_US;
        const auto nTiles = search::AxisTileConfigs(alignedN, detail::MAX_N_L0);
        const search::SplitSearch context{params, grid, nTiles, singleCoreM, alignedN, decision};
        for (const auto& mTile : search::AxisTileConfigs(alignedM, detail::MAX_M_L0)) {
            detail::MCache profiles{};
            std::tie(tile.mAl1, tile.mL0) = mTile;
            if (fullFloor > decision.Limit() + PRUNE_EPSILON_US &&
                search::FullMDominates(params, tile, profiles, singleCoreM)) {
                continue;
            }
            search::SearchNTiles(context, tile, profiles);
        }
    }
    return decision.Select(result) && IsValidTile(params, result, Derive(params, result));
}

} // namespace w5hd_mmode_9201
} // namespace conv_ops_tiling
} // namespace optiling
