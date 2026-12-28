/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "conv3d_v2_tm_tiling_cost.h"
#include <algorithm>
#include <iterator>

namespace optiling {
namespace conv_ops_tiling {
namespace w5hd_mmode_9201 {
namespace cost_model {
double CubeRate(const PlanParams& params)
{
    const double macs = params.weightDtype == ConvDtype::FLOAT32 ? (params.hf32 ? MACS_HF32 : MACS_FP32) : MACS_FP16;
    return macs * CYCLES_PER_US;
}

Rates::Rates(int64_t cores) : l1(L1_BYTES_PER_US / cores), l2(L2_BYTES_PER_US / cores), hbm(HBM_BYTES_PER_US / cores) {}

double AivTime(const PlanParams& params, const TileConfig& tile, const DerivedInfo& derived)
{
    constexpr double transposeBaseCycles = 34.2;
    constexpr double transposeRepeatCycles = 2.53;
    constexpr double burstCycles = 0.605;
    constexpr double descriptorCycles = 44.0;
    constexpr double zeroCycles = 20.06;
    constexpr double mte3CallUs = 0.104;
    constexpr double mte3Port = 128.0 * CYCLES_PER_US;
    const auto rows = CeilDiv(params.cout, params.cores);
    const auto ubK = std::max<int64_t>(1, derived.bUbKStep);
    const auto nLoops = CeilDiv(rows, std::max<int64_t>(1, derived.bUbNStep));
    // FP32 has K0=8 but UB transposition still groups 16 channels per invocation.
    const auto alignedCin = AlignUp(params.cin, params.K0());
    const auto depthStep = CeilDiv(ubK, AlignUp(params.cin, std::max(detail::TRANS_ALIGN, params.K0())));
    const auto ciStep = std::max<int64_t>(1, ubK / depthStep);
    const auto plane = alignedCin * detail::FILTER_HW;
    const auto chunks = CeilDiv(params.TotalK(), tile.kBl1);
    int64_t zeros = 0;
    int64_t copies = 0;
    int64_t trans = 0;
    for (int64_t chunk = 0; chunk < chunks; ++chunk) {
        int64_t depth = 1;
        int64_t span = alignedCin;
        if (tile.kBl1 >= plane) {
            const auto perChunk = tile.kBl1 / plane;
            depth = std::min(perChunk, detail::FILTER_DEPTH - chunk * perChunk);
        } else {
            const auto offset = (chunk * tile.kBl1 % plane) / detail::FILTER_HW;
            span = std::min(tile.kBl1 / detail::FILTER_HW, alignedCin - offset);
        }
        if (depth <= 0 || span <= 0) {
            continue;
        }
        const auto ciLoops = CeilDiv(span, ciStep);
        zeros += nLoops * CeilDiv(depth, depthStep) * ciLoops;
        copies += rows * depth * ciLoops;
        trans += rows * depth * CeilDiv(span, detail::TRANS_ALIGN);
    }
    const auto repeat = std::max<int64_t>(
        1, AlignUp(detail::FILTER_HW * params.elem, detail::ROW_BYTES) / (params.K0() * params.elem));
    const double in = (rows * detail::FILTER_DEPTH * params.cin * burstCycles + copies * descriptorCycles) /
                      CYCLES_PER_US;
    const double vec = (trans * (transposeBaseCycles + transposeRepeatCycles * repeat) + zeros * zeroCycles) /
                       CYCLES_PER_US;
    const double out = std::max(copies * mte3CallUs, rows * params.TotalK() * params.elem / mte3Port);
    return in + vec + out;
}

Loss InstructionLoss(const PlanParams& params, const TileConfig& tile, const DerivedInfo& derived, int64_t outputBytes)
{
    constexpr int64_t minCopyBytes = 4096;
    constexpr int64_t minStoreBytes = 65536;
    constexpr int64_t phaseBytes = 128;
    const int64_t inputSpan = derived.aL1InputSpan;
    const bool shortRow = inputSpan > 0 && inputSpan * params.elem < minCopyBytes;
    const bool splitRow = shortRow && (params.din * params.hin * params.win * params.elem) % phaseBytes != 0;
    const bool irregular = inputSpan >= detail::BLOCK && inputSpan <= MAX_IRREGULAR_ELEMENTS &&
                           (static_cast<uint64_t>(inputSpan) & static_cast<uint64_t>(inputSpan - 1)) != 0;
    const bool badFmap = (derived.firstFmapBytes > 0 && derived.firstFmapBytes < minCopyBytes) || splitRow || irregular;
    const bool avoidWeight = derived.firstWeightBytes < minCopyBytes ||
                             (tile.nBl1 <= MAX_SHORT_WEIGHT_N && tile.nBl1 * params.elem % phaseBytes != 0);
    const bool badLoad = badFmap || avoidWeight || derived.kTot * params.elem % phaseBytes != 0;
    const bool badStore = outputBytes < minStoreBytes || params.hout * params.wout * params.elem % phaseBytes != 0 ||
                          derived.nStepAlign % detail::BLOCK != 0 || tile.nL0 % detail::BLOCK != 0 ||
                          tile.mL0 % detail::BLOCK != 0;
    // Shape-only MTE2 penalties and the fixed 288-byte AIV store do not veto a candidate.
    return {badLoad ? BAD_FACTOR : 1.0, badStore ? BAD_FACTOR : 1.0, avoidWeight || badStore};
}

double Serialization(const std::array<double, BUFFER_COUNT>& costs, const TileConfig& tile)
{
    const std::array<bool, BUFFER_COUNT> db{tile.A1Db(), tile.B1Db(), tile.Al0Db(), tile.Bl0Db(), tile.Cl0Db()};
    double sum = 0.0;
    double correction = 0.0;
    for (std::size_t i = 0; i < costs.size(); ++i) {
        if (db[i]) {
            continue;
        }
        const double cost = costs[i];
        const double next = sum + cost;
        correction += sum >= cost ? (sum - next) + cost : (cost - next) + sum;
        sum = next;
    }
    return sum + correction;
}
} // namespace cost_model

double CalculateLowerBound(const PlanParams& params, const TileConfig& tile, const DerivedInfo& derived, double aivTime)
{
    const cost_model::Rates rates(params.cores);
    int64_t mte1 = derived.mte1Bytes;
    if (tile.kAl1 == derived.kTot && tile.kBl1 == derived.kTot) {
        mte1 = derived.mte1ABytes / derived.nL0ItersTotal * derived.nBl1Iters +
               derived.mte1BBytes / derived.mL0ItersTotal * derived.mAl1Iters + derived.biasBtBytes;
    }
    const double lower = std::max({derived.mmadMacs / cost_model::CubeRate(params),
                                   derived.mte2Bytes / std::max(rates.l2, rates.hbm), mte1 / rates.l1,
                                   derived.fixpipeBytes / rates.l2, aivTime});
    return cost_model::START_US + lower + cost_model::END_US;
}

CandidateTerms MakeCandidateTerms(const PlanParams& params, const TileConfig& tile, const DerivedInfo& derived,
                                  double aivTime)
{
    const cost_model::Rates rates(params.cores);
    const auto m0 = std::min(tile.mL0, derived.singleCoreM);
    const auto n0 = std::min(tile.nL0, derived.singleCoreN);
    const auto outputBytes = m0 * n0 * params.elem;
    const auto loss = cost_model::InstructionLoss(params, tile, derived, outputBytes);
    const double loadRate = std::min(rates.l2, cost_model::MTE2_PORT) * loss.mte2;
    const double storeRate = std::min(rates.l2, cost_model::FIXPIPE_PORT) * loss.fixpipe;
    const double restRate = derived.aL1InputSpan * params.elem < cost_model::SMALL_ROW_BYTES ? rates.hbm : rates.l2;
    const double loadA = derived.firstFmapBytes / loadRate + (derived.fmapBytes - derived.firstFmapBytes) / restRate;
    const double loadB = derived.firstWeightBytes / loadRate +
                         (derived.weightBytes - derived.firstWeightBytes) / rates.l2;
    const double bias = derived.firstBiasBytes / loadRate + (derived.biasBytes - derived.firstBiasBytes) / rates.l2;
    const double l0A = derived.mte1ABytes / rates.l1;
    const double l0B = derived.mte1BBytes / rates.l1;
    const double cubeRate = cost_model::CubeRate(params);
    const double cube = derived.mmadMacs / cubeRate;
    const double store = derived.fixpipeBytes / storeRate;
    // max_element keeps the Python tie order: MTE2, MTE1, Cube, Fixpipe, AIV.
    const std::array<double, static_cast<std::size_t>(cost_model::PipelineIndex::PIPELINE_COUNT)> times{
        loadA + loadB + bias, derived.mte1Bytes / rates.l1, cube, store, aivTime};
    const auto bound = std::max_element(times.begin(), times.end());
    const auto boundIndex = static_cast<cost_model::PipelineIndex>(std::distance(times.begin(), bound));
    CandidateTerms terms{};
    terms.base = cost_model::START_US + *bound + cost_model::END_US;
    if (boundIndex != cost_model::PipelineIndex::MTE2_INDEX) {
        terms.base += (derived.firstFmapBytes + derived.firstWeightBytes + derived.firstBiasBytes) / loadRate;
    }
    terms.addMte1 = boundIndex != cost_model::PipelineIndex::MTE1_INDEX;
    terms.l1Rate = rates.l1;
    terms.tileBytesPerK = (AlignUp(m0, detail::BLOCK) + AlignUp(n0, detail::BLOCK)) * params.elem;
    terms.firstBiasBytes = derived.firstBiasBtBytes;
    if (boundIndex != cost_model::PipelineIndex::CUBE_INDEX) {
        const auto m1 = AlignUp(std::min(tile.mAl1, derived.singleCoreM), detail::BLOCK);
        const auto n1 = AlignUp(std::min(tile.nBl1, derived.singleCoreN), detail::BLOCK);
        terms.cubeResidual = m1 * n1 * std::min({derived.kTot, tile.kAl1, tile.kBl1}) / cubeRate;
    }
    terms.fixResidual = boundIndex == cost_model::PipelineIndex::FIXPIPE_INDEX ? 0.0 : outputBytes / storeRate;
    terms.penalties = {std::min(loadA, l0A), std::min(loadB, l0B), std::min(l0A, cube), std::min(l0B, cube),
                       std::min(cube, store)};
    terms.avoid = loss.avoid;
    terms.totalK = derived.kTot;
    terms.stores = derived.mL0ItersTotal * derived.nL0ItersTotal * derived.doBatchIters;
    terms.loads = derived.fmapIters * derived.kAIters + derived.weightIters * derived.kBIters;
    if (params.biasSize != 0) {
        terms.loads += params.biasFull ? 1 : terms.stores;
    }
    return terms;
}

CandidateScore Evaluate(const CandidateTerms& terms, const TileConfig& tile)
{
    // Add residuals in reference order; changing kL0 affects both MTE1 fill and issue count.
    double time = terms.base;
    if (terms.addMte1) {
        time += (terms.tileBytesPerK * tile.kL0 + terms.firstBiasBytes) / terms.l1Rate;
    }
    time += terms.cubeResidual;
    time += terms.fixResidual;
    time += cost_model::Serialization(terms.penalties, tile);
    const auto iterations = terms.stores * CeilDiv(terms.totalK, tile.kL0);
    const double instructions = cost_model::SCALAR_ISSUE_PER_ITERATION * iterations +
                                cost_model::SCALAR_ISSUE_PER_LOAD * terms.loads +
                                cost_model::SCALAR_ISSUE_PER_STORE * terms.stores + cost_model::SCALAR_ISSUE_FIXED;
    return {time, instructions / (cost_model::INSTRUCTIONS_PER_CYCLE * cost_model::GHZ) / cost_model::NS_PER_US,
            terms.avoid};
}

} // namespace w5hd_mmode_9201
} // namespace conv_ops_tiling
} // namespace optiling
