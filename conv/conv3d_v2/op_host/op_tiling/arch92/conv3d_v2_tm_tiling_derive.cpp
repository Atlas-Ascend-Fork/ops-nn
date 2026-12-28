/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "conv3d_v2_tm_tiling_derive.h"
#include <algorithm>
#include "../arch35/conv3d_v2_api_tiling.h"

namespace optiling {
namespace conv_ops_tiling {
namespace w5hd_mmode_9201 {
namespace detail {

const MStats& MCache::Get(const PlanParams& params, const TileConfig& tile, const DerivedInfo& derived,
                          int64_t singleCoreM)
{
    MStats& cachedStats = stats[derived.kAl1Full ? 1 : 0];
    if (cachedStats.first.size != 0) {
        return cachedStats;
    }
    const auto stride = singleCoreM > tile.mAl1 ? GetRowStride(tile.mAl1, params.wout) : RowStride{};
    // Build both reuse modes in one pass. Without height padding, blocks
    // with equal row offset have identical profiles; reuse consecutive ones.
    const bool repeat = singleCoreM % params.wout == 0 && params.padTop == 0 &&
                        params.hout + detail::HALO_ROWS == params.hin;
    const auto add = [&singleCoreM](const MProfile& mProfile, int64_t start, MStats& out) {
        if (start == 0) {
            out.first = mProfile;
        } else if (mProfile.size < singleCoreM) {
            out.tail = mProfile;
        } else if (mProfile.rows > std::max(out.first.rows, out.peak.rows)) {
            out.peak = mProfile;
        }
    };
    for (int64_t i = 0; i < derived.mTotal;) {
        const auto size = std::min(singleCoreM, derived.mTotal - i);
        const auto copies = repeat && i == 0 && size == singleCoreM ? derived.mTotal / singleCoreM : 1;
        auto mProfile = ProfileM(params, tile, i, size, stride);
        add(mProfile, i, stats[1]);
        if (tile.mAl1 != tile.mL0) {
            const int64_t tail = (size - 1) % tile.mAl1 + 1;
            const int64_t loops = CeilDiv(std::min(size, tile.mAl1), tile.mL0);
            const int64_t extra = loops - CeilDiv(tail, tile.mL0);
            const int64_t last = (i + size - tail) / params.wout - params.padTop;
            const int64_t end = CeilDiv(i + size, params.wout) - params.padTop + detail::HALO_ROWS;
            mProfile.rows = mProfile.rows * loops - extra * Overlap(last, end, 0, params.hin);
        }
        add(mProfile, i, stats[0]);
        i += copies * singleCoreM;
    }
    return cachedStats;
}

RowHits RowStride::Hits(int64_t start, int64_t width, int64_t count) const
{
    // The spatial stride is bounded by UINT32_MAX before entering search.
    const auto offset = static_cast<uint32_t>(start) % static_cast<uint32_t>(width);
    if (gcd == 0 || period == 0 || offset % gcd != 0) {
        return {count + 1, 1};
    }
    const uint64_t rhs = (width - offset) / gcd;
    const int64_t residue = rhs * static_cast<uint64_t>(inverse) % period;
    return {residue == 0 ? period : residue, period};
}

int64_t RowHits::Prefix(int64_t count) const { return count < first || period == 0 ? 0 : 1 + (count - first) / period; }
int64_t Overlap(int64_t begin, int64_t end, int64_t lo, int64_t hi)
{
    return std::max<int64_t>(0, std::min(end, hi) - std::max(begin, lo));
}

RowStride GetRowStride(int64_t step, int64_t width)
{
    int64_t a = width;
    int64_t b = step % width;
    int64_t u = 0;
    int64_t v = 1;
    while (b != 0) {
        const int64_t q = a / b;
        const int64_t r = a % b;
        const int64_t next = u - q * v;
        a = b;
        b = r;
        u = v;
        v = next;
    }
    const int64_t period = width / a;
    return {a, period, u < 0 ? u + period : u};
}

MProfile ProfileM(const PlanParams& params, const TileConfig& tile, int64_t start, int64_t size,
                  const RowStride& stride)
{
    const int64_t count = (size - 1) / tile.mAl1;
    const int64_t tail = size - count * tile.mAl1;
    const int64_t loops = CeilDiv(std::min(size, tile.mAl1), tile.mL0);
    const int64_t lastLoops = CeilDiv(tail, tile.mL0);
    const int64_t begin = start / params.wout - params.padTop;
    const int64_t end = CeilDiv(start + size, params.wout) - params.padTop + detail::HALO_ROWS;
    const int64_t firstEnd = CeilDiv(start + std::min(tile.mAl1, size), params.wout) - params.padTop +
                             detail::HALO_ROWS;
    MProfile mProfile{size, count * loops + lastLoops, Overlap(begin, end, 0, params.hin),
                      Overlap(begin, firstEnd, 0, params.hin)};
    if (count > 0) {
        // Telescope consecutive windows. At x the overlap is rows floor(x / Wo) + {0,1}
        // and also +2 if x is inside a row. Clip each row independently against real input.
        const RowHits hits = stride.Hits(start, params.wout, count);
        if (begin >= 0 && end <= params.hin) {
            mProfile.rows = end - begin + FILTER_HEIGHT * count - hits.Prefix(count);
        } else {
            const auto before = [&params, start, count, &tile](int64_t row) {
                const int64_t pos = std::clamp<int64_t>(row, 0, params.hout) * params.wout;
                return pos <= start ? int64_t{0} : std::min(count, (pos - start - 1) / tile.mAl1);
            };
            for (int64_t j = 0; j < FILTER_HEIGHT; ++j) {
                const int64_t lo = before(params.padTop - j);
                const int64_t hi = before(params.padTop + params.hin - j);
                mProfile.rows += hi - lo;
                if (j == FILTER_HEIGHT - 1) {
                    mProfile.rows -= hits.Prefix(hi) - hits.Prefix(lo);
                }
            }
        }
    }
    return mProfile;
}

NProfile ProfileN(const TileConfig& tile, int64_t channels)
{
    const int64_t tail = channels % tile.nBl1;
    const int64_t chunks = channels / tile.nBl1;
    const int64_t count = CeilDiv(tile.nBl1, tile.nL0);
    const int64_t last = CeilDiv(tail, tile.nL0);
    return {channels, CeilDiv(channels, tile.nBl1), chunks * count + last, chunks * tile.nBl1 * count + tail * last};
}

void Accumulate(const PlanParams& params, const TileConfig& tile, const Core& core, const MProfile& mProfile,
                const NProfile& nProfile, DerivedInfo& derived)
{
    const int64_t mTiles = CeilDiv(mProfile.size, tile.mAl1);
    const int64_t nTiles = nProfile.tiles;
    const int64_t nLoops = nProfile.loops;
    const int64_t batchDepth = core.batch * core.depth;
    const bool mFirst = derived.iterateMnOrder == 0;
    const int64_t repeatA = derived.kAl1Full ? (mFirst ? nTiles : 1) : nLoops;
    const int64_t repeatB = derived.kBl1Full ? (mFirst ? 1 : batchDepth * mTiles) : batchDepth * mProfile.loops;
    const int64_t fmapBytes = mProfile.rows * repeatA * core.planes * core.batch * params.win * params.cin *
                              params.elem;
    const int64_t weightBytes = (derived.kBl1Full ? core.channels : nProfile.weighted) * repeatB * derived.kTot *
                                params.elem;
    const int64_t bias = core.channels * params.biasSize * (derived.biasFullLoadFlag ? 1 : mProfile.loops * batchDepth);
    const int64_t bytes = fmapBytes + weightBytes + bias;
    const int64_t output = mProfile.size * core.channels * batchDepth * params.elem;
    if (bytes < derived.mte2Bytes || (bytes == derived.mte2Bytes && output <= derived.fixpipeBytes)) {
        return;
    }
    derived.singleCoreM = mProfile.size;
    derived.singleCoreN = core.channels;
    derived.depthStart = core.start;
    derived.doBatchIters = batchDepth;
    derived.mAl1Iters = mTiles;
    derived.nBl1Iters = nTiles;
    derived.mL0ItersTotal = mProfile.loops;
    derived.nL0ItersTotal = nLoops;
    derived.aL1InputSpan = mProfile.first * params.win;
    derived.fmapBytes = fmapBytes;
    derived.weightBytes = weightBytes;
    derived.biasBytes = bias;
    derived.mte2Bytes = bytes;
    derived.fixpipeBytes = output;
    derived.firstBiasBytes = (derived.biasFullLoadFlag ? core.channels : std::min(core.channels, tile.nL0)) *
                             params.biasSize;
    derived.biasBtBytes = AlignUp(core.channels, BLOCK) * params.biasSize * mProfile.loops * batchDepth;
    derived.firstBiasBtBytes = AlignUp(std::min(core.channels, tile.nL0), BLOCK) * params.biasSize;
    derived.fmapIters = (derived.kAl1Full ? mTiles : mProfile.loops) * repeatA * batchDepth;
    derived.weightIters = (derived.kBl1Full ? nTiles : nLoops) * repeatB;
}

void Traffic(const PlanParams& params, const TileConfig& tile, int64_t singleCoreM, int64_t singleCoreN, MCache& cache,
             DerivedInfo& derived)
{
    const int64_t singleCoreBatch = CeilDiv(params.batch, tile.batchDim);
    const int64_t singleCoreDepth = CeilDiv(params.dout, tile.doDim);
    const auto& mStats = cache.Get(params, tile, derived, singleCoreM);
    const auto nProfile = ProfileN(tile, std::min(singleCoreN, params.cout));
    // Batch and N contributions are nondecreasing in their respective sizes;
    // equal traffic prefers more output. Only their largest blocks can win.
    Core first{};
    Core peak{};
    Core tail{};
    for (int64_t z = 0; z < params.dout; z += singleCoreDepth) {
        Core core{singleCoreBatch, std::min(singleCoreDepth, params.dout - z), z, 0, nProfile.size};
        for (int64_t kd = 0; kd < FILTER_DEPTH; ++kd) {
            core.planes += Overlap(z, z + core.depth, params.padHead - kd, params.din + params.padHead - kd);
        }
        if (z == 0) {
            first = core;
        } else if (core.depth < singleCoreDepth) {
            tail = core;
        } else if (core.planes > std::max(first.planes, peak.planes)) {
            peak = core;
        }
    }
    // Keep Python's D-then-M traversal order for exact score ties.
    for (const auto* core : {&first, &peak, &tail}) {
        if (core->depth == 0) {
            continue;
        }
        Accumulate(params, tile, *core, mStats.first, nProfile, derived);
        if (mStats.peak.size != 0) {
            Accumulate(params, tile, *core, mStats.peak, nProfile, derived);
        }
        if (mStats.tail.size != 0) {
            Accumulate(params, tile, *core, mStats.tail, nProfile, derived);
        }
    }
}

int64_t InferMaxHiL1(const PlanParams& params, const TileConfig& tile, int64_t singleCoreM)
{
    // M tiles may start and end inside a row. This path only accepts unit stride and dilation.
    const auto outputRows = std::min(params.hout, std::min(tile.mAl1, singleCoreM) / params.wout + HALO_ROWS);
    return static_cast<int64_t>(Conv3dCommon::InferHiL1(outputRows, params.hin, FILTER_HEIGHT, 1, 1));
}

void UbSteps(const PlanParams& params, DerivedInfo& derived)
{
    uint32_t ubKStep = 0;
    uint32_t ubNStep = 0;
    conv_tiling::CalcWeight5HDUbTiling(FILTER_HW, params.cin, params.cout, params.K0(), derived.kBl1,
                                       params.weightDtype, params.ubSize, params.cores, ubKStep, ubNStep);
    derived.bUbKStep = ubKStep;
    derived.bUbNStep = ubNStep;
}

// Mirror GetTemplateTilingKey (including ReSetTilingKeyPara) and the seven
// CONV3D_5HD_* selections. A full K alone does not imply a full L1 template.
bool IsRegisteredTile(const PlanParams& params, const TileConfig& tile, const DerivedInfo& derived)
{
    const auto singleCoreM = CeilDiv(AlignUp(params.hout * params.wout, detail::BLOCK), tile.mDim);
    const auto singleCoreN = AlignUp(CeilDiv(params.cout, tile.nDim), detail::BLOCK);
    const bool fullA = derived.kAl1Full && singleCoreM <= tile.mAl1;
    const bool fullB = derived.kBl1Full && singleCoreN == tile.nBl1;
    if (fullA && fullB) {
        return tile.l1Pingpong == DB_NONE;
    }
    if (fullA) {
        return !tile.A1Db() && tile.Bl0Db();
    }
    if (fullB) {
        return !tile.B1Db() && tile.Al0Db();
    }
    const bool onlyMN = !derived.kAl1Full && !derived.kBl1Full && singleCoreM <= tile.mAl1 && tile.mAl1 == tile.mL0 &&
                        tile.nL0 == singleCoreN;
    return onlyMN ? tile.l0Pingpong == DB_BOTH : tile.l0Pingpong != DB_NONE;
}
} // namespace detail

void Update(const PlanParams& params, const TileConfig& tile, DerivedInfo& derived)
{
    derived.l1Need = derived.biasL1Bytes + derived.aL1Bytes * (1 + static_cast<int64_t>(tile.A1Db())) +
                     derived.bL1Bytes * (1 + static_cast<int64_t>(tile.B1Db()));
    derived.l0aBytes = derived.mStepAlign * tile.kL0 * params.elem * (1 + static_cast<int64_t>(tile.Al0Db()));
    derived.l0bBytes = derived.nStepAlign * tile.kL0 * params.elem * (1 + static_cast<int64_t>(tile.Bl0Db()));
    derived.l0cBytes = derived.mStepAlign * derived.nStepAlign * detail::L0C_ELEM_BYTES * (1 + tile.l0cPingpong);
    const bool reuseA = derived.kAl1Full && derived.kTot == tile.kL0 && derived.iterateMnOrder == 1 && !tile.Al0Db();
    const bool reuseB = derived.kBl1Full && derived.kTot == tile.kL0 && derived.iterateMnOrder == 0 && !tile.Bl0Db();
    derived.mte1ABytes = AlignUp(derived.singleCoreM, detail::BLOCK) * derived.kTot * params.elem *
                         derived.doBatchIters * (reuseA ? derived.nBl1Iters : derived.nL0ItersTotal);
    derived.mte1BBytes = AlignUp(derived.singleCoreN, detail::BLOCK) * derived.kTot * params.elem *
                         derived.doBatchIters * (reuseB ? derived.mAl1Iters : derived.mL0ItersTotal);
    derived.mte1Bytes = derived.mte1ABytes + derived.mte1BBytes + derived.biasBtBytes;
}

void UpdateK(const PlanParams& params, const TileConfig& tile, DerivedInfo& derived)
{
    derived.kBl1 = tile.kBl1;
    derived.kAIters = CeilDiv(derived.kTot, tile.kAl1);
    derived.kBIters = CeilDiv(derived.kTot, tile.kBl1);
    const int64_t channelDepth = tile.kAl1 / detail::FILTER_HW;
    const int64_t depthSlices = std::max<int64_t>(1, channelDepth / AlignUp(params.cin, params.K0()));
    const int64_t inputChannels = channelDepth / depthSlices;
    derived.aL1Bytes = AlignUp(channelDepth * derived.maxAl1InputHeight * params.win * params.elem, detail::ROW_BYTES);
    derived.bL1Bytes = derived.kBl1 * tile.nBl1 * params.elem;
    const int64_t firstDepth = detail::Overlap(derived.depthStart, derived.depthStart + depthSlices, params.padHead,
                                               params.din + params.padHead);
    derived.firstFmapBytes = derived.aL1InputSpan * std::min(inputChannels, params.cin) * firstDepth * params.elem;
    derived.firstWeightBytes = std::min(derived.kBl1, derived.kTot) * std::min(derived.singleCoreN, tile.nBl1) *
                               params.elem;
    detail::UbSteps(params, derived);
    Update(params, tile, derived);
}

namespace {
void InitCoreShape(const PlanParams& params, const TileConfig& tile, DerivedInfo& derived)
{
    derived.kTot = params.TotalK();
    derived.mTotal = params.hout * params.wout;
    derived.kAl1Full = derived.kTot == tile.kAl1;
    derived.kBl1Full = derived.kTot == tile.kBl1;
    derived.iterateMnOrder = tile.iterateMnOrder;
    if (derived.iterateMnOrder == -1) {
        derived.iterateMnOrder = tile.IsSingleSidedL0() ? tile.SingleSidedOrder() :
                                                          static_cast<int64_t>(derived.kAl1Full && !derived.kBl1Full);
    }
}
} // namespace

DerivedInfo DeriveCore(const PlanParams& params, const TileConfig& tile, detail::MCache& cache)
{
    DerivedInfo derived{};
    InitCoreShape(params, tile, derived);
    const int64_t singleCoreM = CeilDiv(AlignUp(derived.mTotal, detail::BLOCK), tile.mDim);
    const int64_t singleCoreN = AlignUp(CeilDiv(AlignUp(params.cout, detail::BLOCK), tile.nDim), detail::BLOCK);
    // Allocate for the maximum core, not necessarily the heaviest actual core.
    derived.maxAl1InputHeight = detail::InferMaxHiL1(params, tile, singleCoreM);
    derived.biasFullLoadFlag = params.biasSize > 0 && params.biasFull;
    const int64_t biasN = derived.biasFullLoadFlag ? std::min(singleCoreN, AlignUp(params.cout, detail::BLOCK)) :
                                                     tile.nL0;
    derived.biasL1Bytes = AlignUp(biasN * params.biasSize, detail::ROW_BYTES);
    derived.mStepAlign = AlignUp(tile.mL0, detail::BLOCK);
    derived.nStepAlign = AlignUp(tile.nL0, detail::BLOCK);
    detail::Traffic(params, tile, singleCoreM, singleCoreN, cache, derived);
    derived.mmadMacs = AlignUp(derived.singleCoreM, detail::BLOCK) * AlignUp(derived.singleCoreN, detail::BLOCK) *
                       derived.kTot * derived.doBatchIters;
    return derived;
}

DerivedInfo Derive(const PlanParams& params, const TileConfig& tile, detail::MCache& cache)
{
    auto derived = DeriveCore(params, tile, cache);
    UpdateK(params, tile, derived);
    return derived;
}

DerivedInfo Derive(const PlanParams& params, const TileConfig& tile)
{
    detail::MCache cache{};
    return Derive(params, tile, cache);
}

bool IsValidTile(const PlanParams& params, const TileConfig& tile, const DerivedInfo& derived)
{
    const int64_t k0 = params.K0();
    const int64_t l1Unit = detail::FILTER_HW * k0;
    if (tile.mDim <= 0 || tile.nDim <= 0 || tile.mL0 <= 0 || tile.nL0 <= 0 || params.cin <= 0) {
        return false;
    }
    if (tile.kL0 <= 0 || tile.kL0 % k0 != 0 || tile.kAl1 % l1Unit != 0 || tile.kBl1 % l1Unit != 0) {
        return false;
    }
    if (tile.IsSingleSidedL0() &&
        (tile.kL0 != derived.kTot || tile.kAl1 != derived.kTot || tile.kBl1 != derived.kTot)) {
        return false;
    }
    if (derived.l1Need > params.l1Size || derived.l0aBytes > params.l0aSize || derived.l0bBytes > params.l0bSize ||
        derived.l0cBytes > params.l0cSize || tile.nBl1 % tile.nL0 != 0 || tile.mAl1 % tile.mL0 != 0 ||
        tile.kAl1 % tile.kL0 != 0 || tile.kBl1 % tile.kL0 != 0 || derived.bUbKStep <= 0 || derived.bUbNStep <= 0) {
        return false;
    }
    const int64_t transCi = AlignUp(params.cin, std::max(k0, detail::TRANS_ALIGN));
    const int64_t dk = CeilDiv(derived.bUbKStep, transCi);
    const int64_t ci = derived.bUbKStep / dk;
    const int64_t row = AlignUp(detail::FILTER_HW * params.elem, detail::ROW_BYTES);
    const int64_t ub = detail::DOUBLE_BUFFER * derived.bUbNStep * ci * dk * row;
    return (params.ubSize == 0 || ub <= params.ubSize) && detail::IsRegisteredTile(params, tile, derived);
}

} // namespace w5hd_mmode_9201
} // namespace conv_ops_tiling
} // namespace optiling
