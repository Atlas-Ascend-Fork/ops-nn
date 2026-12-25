/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "matmul_v3_emu_bf16x9_tiling.h"
#include "matmul_tiling_registry.h"
#include "matmul_v3_tiling_strategy.h"
#include "matmul_v3_tiling_key.h"
#include "error_util.h"
#include "matmul/common/op_host/math_util_nn.h"
#include <algorithm>
#include <limits>

namespace optiling {
namespace matmul_v3_advanced {
using namespace strategy;

// ====== Tiling registry ======
MM_REGISTER_TILING_TEMPLATE(MatMulV3, MatMulV3EmuBf16x9Tiling, DAV_3510, TO_EMU_BF16X9);

// ====== Capability: fp32 inputs on DAV_3510 with opImplMode select ======

bool MatMulV3EmuBf16x9Tiling::IsCapable()
{
    // Routing floor: small K or small min(M, N) stays on the vector templates (TO_MUL / FMA_MUL)
    if (args_.kValue < ROUTE_MIN_K || std::min(args_.mValue, args_.nValue) < ROUTE_MIN_MN) {
        return false;
    }
    // 未使能高精度模式
    if (!args_.isForceGrpAccForFp32) {
        return false;
    }
    // 非连续 outerSliceA/innerSliceA: scheduler按gmStride=k_硬算偏移会静默出错值, 与FMA/TO_MUL同款拦截
    if (args_.isOuterSliceA || args_.isInnerSliceA) {
        return false;
    }
    if (args_.aFormat != ge::FORMAT_ND || args_.bFormat != ge::FORMAT_ND) {
        return false;
    }
    if (args_.aType != ge::DT_FLOAT || args_.bType != ge::DT_FLOAT || args_.cType != ge::DT_FLOAT) {
        return false;
    }
    return true;
}

// ====== Tile geometry (rules on the emu kernel budgets) ======

// baseM/baseN: exhaustive search over the 16-multiples under the L0C
// ACC_COUNT-bucket area cap (no padding criterion). The kernel is
// MTE2-bound and has no tail split, so the wall time follows the per-round
// tile traffic times the number of core rounds:
// score = (baseM + baseN) * ceil(tiles / aic) with tiles = ceil(M/baseM) *
// ceil(N/baseN); ties go to the smaller padded area.
void MatMulV3EmuBf16x9Tiling::PickTileMN()
{
    const uint64_t cores = std::max(compileInfo_.aicNum, 1UL);
    const uint64_t areaCap = compileInfo_.l0CSize / ACC_COUNT / FP32_SIZE;
    const uint64_t mCap = std::min(ops::CeilAlign(args_.mValue, BASIC_BLOCK), TILE_CAP);
    const uint64_t nCap = std::min(ops::CeilAlign(args_.nValue, BASIC_BLOCK), TILE_CAP);
    uint64_t bestScore = std::numeric_limits<uint64_t>::max();
    uint64_t bestArea = std::numeric_limits<uint64_t>::max();
    baseM_ = BASIC_BLOCK;
    baseN_ = BASIC_BLOCK;
    for (uint64_t baseM = mCap; baseM >= BASIC_BLOCK; baseM -= BASIC_BLOCK) {
        const uint64_t mTiles = ops::CeilDiv(args_.mValue, baseM);
        const uint64_t nMax = std::min(nCap, ops::FloorAlign(areaCap / baseM, BASIC_BLOCK));
        for (uint64_t baseN = nMax; baseN >= BASIC_BLOCK; baseN -= BASIC_BLOCK) {
            const uint64_t tiles = mTiles * ops::CeilDiv(args_.nValue, baseN);
            const uint64_t score = (baseM + baseN) * ops::CeilDiv(tiles, cores);
            const uint64_t area = tiles * baseM * baseN;
            if (score < bestScore || (score == bestScore && area < bestArea)) {
                bestScore = score;
                bestArea = area;
                baseM_ = baseM;
                baseN_ = baseN;
            }
        }
    }
}

// baseK (K per L1 -> L0 beat): the ASWT GetBaseK rule on the 3 resident L0A/L0B
// slots (no double buffer) - l0 / 3 / bf16 / max(baseM, baseN), floor-aligned
// to 256B, else the first of {64, 32, 16} that fits; capped at BASEK_MAX,
// and a K that fits is one whole beat (CeilAlign(K, 16)).
uint64_t MatMulV3EmuBf16x9Tiling::PickBaseK() const
{
    const uint64_t l0Size = std::min(compileInfo_.l0ASize, compileInfo_.l0BSize);
    const uint64_t maxBaseK = l0Size / COMPONENT_COUNT / BF16_SIZE / std::max(baseM_, baseN_);
    const uint64_t kCeil = ops::CeilAlign(args_.kValue, BASIC_BLOCK);
    uint64_t baseK = 0UL;
    if (maxBaseK * BF16_SIZE >= BASEK_ALIGN_BYTES) {
        baseK = ops::FloorAlign(maxBaseK, BASEK_ALIGN_BYTES / BF16_SIZE);
    } else {
        for (const uint64_t candidate : BASEK_CANDIDATES) {
            if (maxBaseK >= candidate) {
                baseK = candidate;
                break;
            }
        }
    }
    return std::max(std::min({baseK, kCeil, BASEK_MAX}), BASIC_BLOCK);
}

// kL1 = baseK x stepK: as many beats (stepK) per L1 segment as the 6+6 L1
// double buffer, the prologue UB, the ASWT stepK cap and the KL1_MAX cap
// allow, never past the K tail rounded up to whole beats (no padded K
// beyond the last beat).
uint64_t MatMulV3EmuBf16x9Tiling::PickKL1(uint64_t baseK) const
{
    const uint64_t stepKL1 = compileInfo_.l1Size /
                             (DOUBLE_BUFFER * COMPONENT_COUNT * (baseM_ + baseN_) * baseK * BF16_SIZE);
    const uint64_t stepKUb = compileInfo_.ubSize / (PROLOGUE_BYTES_PER_ELEM * std::max(baseM_, baseN_) * baseK);
    const uint64_t stepKLen = ops::CeilDiv(ops::CeilAlign(args_.kValue, BASIC_BLOCK), baseK);
    return baseK * std::max(std::min({stepKL1, stepKUb, stepKLen, STEPK_MAX, KL1_MAX / baseK}), 1UL);
}

// singleCoreK: K elements accumulated in L0C per chunk before the fixpipe to
// GM. The chunked (two-level) summation bounds the fp32 accumulation error,
// with two sources pulling opposite ways: the within-chunk L0C rounding grows
// with the chunk, the GM atomic chain grows with the chunk count. singleCoreK
// is the smallest power of two >= 2*sqrt(groupK), where groupK is the K one
// (tile, group) unit accumulates; the trade-off sits near 2*sqrt(groupK),
// floor SINGLE_CORE_K_MIN, cap SINGLE_CORE_K_MAX.
void MatMulV3EmuBf16x9Tiling::CalcSingleKT()
{
    const uint64_t groupK = kLen_ * kL1_; // K per (tile, group) unit
    uint64_t singleCoreK = SINGLE_CORE_K_MIN;
    while (singleCoreK < SINGLE_CORE_K_MAX && singleCoreK * singleCoreK < CHUNK_K_FACTOR * CHUNK_K_FACTOR * groupK) {
        singleCoreK *= 2UL; // next power of two once 2*sqrt(groupK) > singleCoreK
    }
    singleKT_ = std::max(singleCoreK / kL1_, 1UL); // segments per chunk (clamped to the group in CalcChunkSchedule)
}

// L0C chunk schedule of the two group kinds (taken precomputed by the kernel):
// chunkSegs = singleKT clamped to the group's segment count, chunkCount =
// ceil(group segments / chunkSegs).
void MatMulV3EmuBf16x9Tiling::CalcChunkSchedule()
{
    chunkSegs_ = std::min(singleKT_, kLen_);
    lastChunkSegs_ = std::min(singleKT_, kLastLen_);
    chunkCount_ = ops::CeilDiv(kLen_, chunkSegs_);
    lastChunkCount_ = ops::CeilDiv(kLastLen_, lastChunkSegs_);
}

// accCnt: interleaved GM accumulator chains per (bucket, group, tile). Every
// chain carries only 1/accCnt of the chunk atomic-add rounding chain and the
// merge sums the chains exactly (TwoSum). The gain only pays off for long
// chains, so accCnt steps up with the chunk count of a K group, and the merge
// traffic (accCnt x region) stays within ACC_REGION_MAX.
uint64_t MatMulV3EmuBf16x9Tiling::CalcAccCnt() const
{
    const uint64_t chunks = chunkCount_;
    const uint64_t regionBytes = ACC_COUNT * gCnt_ * gSpan_ * FP32_SIZE;
    uint64_t accCnt = 1UL;
    if (chunks >= ACC_CNT_CHUNKS_2) {
        // 2 chains: chunk c goes to chain c % 2, each chain carries every 2nd chunk
        accCnt = 2UL;
    }
    if (chunks >= ACC_CNT_CHUNKS_4) {
        // 4 chains: chunk c goes to chain c % 4, each chain carries every 4th chunk
        accCnt = 4UL;
    }
    if (chunks >= ACC_CNT_CHUNKS_8) {
        // 8 chains: chunk c goes to chain c % 8, each chain carries every 8th chunk
        accCnt = 8UL;
    }
    accCnt = std::min(accCnt, ACC_CNT_MAX);
    while (accCnt > 1UL && accCnt * regionBytes > ACC_REGION_MAX) {
        accCnt /= ACC_CNT_HALVING; // halve the chain count until the region fits
    }
    return accCnt;
}

// Work-unit decode quantities of the kernel scheduler (the ops-tensor
// BlockSchedulerMatmulFp32EmuBf16 params, passed as-is):
//   mCnt = ceil(M/baseM); nCnt = ceil(N/baseN); kCnt = ceil(K/kL1)
//   K split: auto kSplit (reference auto policy) clamp(aicNum / cTileCount, 1, KSPLIT_MAX)
//     then clamp to kCnt; kLen = ceil(kCnt/kSplit) segments per group, gCnt = ceil(kCnt/kLen)
//     (the last group carries kLastLen segments and may be shorter)
//   teA = baseM*kL1; teB = kL1*baseN; teC = baseM*baseN
//   component region [A0 | A1 | A2 | B0 | B1 | B2] (bf16): A component c base = c*aRegion,
//     B component c base = COMPONENT_COUNT*aRegion + c*bRegion, aRegion = mCnt*kCnt*teA,
//     bRegion = kCnt*nCnt*teB (the scheduler adds c*compStride to the component-0 base)
//   gSpan = mCnt*nCnt*teC fp32 elements per (chain, group); the accumulator bucket bases
//     follow in CalcAccOffsets once accCnt is final
void MatMulV3EmuBf16x9Tiling::CalcLayout()
{
    mCnt_ = ops::CeilDiv(args_.mValue, baseM_);
    nCnt_ = ops::CeilDiv(args_.nValue, baseN_);
    kCnt_ = ops::CeilDiv(args_.kValue, kL1_);
    mTail_ = args_.mValue - (mCnt_ - 1UL) * baseM_;
    nTail_ = args_.nValue - (nCnt_ - 1UL) * baseN_;
    kTail_ = args_.kValue - (kCnt_ - 1UL) * kL1_;
    // IsCapable guarantees M, N >= ROUTE_MIN_MN, so the tile counts are never 0.
    uint64_t kSplit = std::max(compileInfo_.aicNum / (mCnt_ * nCnt_), 1UL);
    kSplit = std::min({kSplit, KSPLIT_MAX, kCnt_});
    kLen_ = ops::CeilDiv(kCnt_, kSplit);
    gCnt_ = ops::CeilDiv(kCnt_, kLen_);
    kLastLen_ = kCnt_ - (gCnt_ - 1UL) * kLen_;
    teA_ = baseM_ * kL1_;
    teB_ = kL1_ * baseN_;
    teC_ = baseM_ * baseN_;
    const uint64_t aRegion = mCnt_ * kCnt_ * teA_;
    const uint64_t bRegion = kCnt_ * nCnt_ * teB_;
    offA0_ = 0UL;
    offB0_ = COMPONENT_COUNT * aRegion;
    compStrideA_ = aRegion;
    compStrideB_ = bRegion;
    gSpan_ = mCnt_ * nCnt_ * teC_;
    chainSpan_ = gCnt_ * gSpan_;
    stripRows_ = baseM_ / MERGE_STRIPS_PER_TILE;
    stripElems_ = stripRows_ * baseN_;
    lastStrip0Rows_ = std::min(stripRows_, mTail_);
    lastStrip1Rows_ = (mTail_ > stripRows_) ? mTail_ - stripRows_ : 0UL;
}

// Accumulator bucket bases: the fp32 region starts at the component region bytes / 4,
// bucket j base = base + j*accCnt*gCnt*gSpan (needs the final accCnt).
void MatMulV3EmuBf16x9Tiling::CalcAccOffsets()
{
    const uint64_t compBytes = COMPONENT_COUNT * (mCnt_ * kCnt_ * teA_ + kCnt_ * nCnt_ * teB_) * BF16_SIZE;
    offAcc0_ = compBytes / FP32_SIZE;
    offAcc1_ = offAcc0_ + accCnt_ * gCnt_ * gSpan_;
    offAcc2_ = offAcc1_ + accCnt_ * gCnt_ * gSpan_;
}

uint64_t MatMulV3EmuBf16x9Tiling::CalcWorkspaceBytes() const
{
    const uint64_t aRegion = mCnt_ * kCnt_ * teA_;
    const uint64_t bRegion = kCnt_ * nCnt_ * teB_;
    const uint64_t compBytes = COMPONENT_COUNT * (aRegion + bRegion) * BF16_SIZE;
    const uint64_t accBytes = accCnt_ * gCnt_ * ACC_COUNT * gSpan_ * FP32_SIZE;
    return ops::CeilAlign(compBytes + accBytes, WORKSPACE_ALIGN);
}

// ====== DoOpTiling ======

ge::graphStatus MatMulV3EmuBf16x9Tiling::DoOpTiling()
{
    // Core policy: blockDim = full AIC count (SyncAll is a full-launch barrier);
    // the kernel derives its rank counts from GetBlockNum() (AIC) / 2*GetBlockNum()
    // (AIV lanes of the MIX_AIC_1_2 launch), no core count travels in the tiling data.
    PickTileMN();
    baseK_ = PickBaseK();
    kL1_ = PickKL1(baseK_);

    stepK_ = kL1_ / baseK_;
    CalcLayout();
    CalcSingleKT();
    CalcChunkSchedule();
    accCnt_ = CalcAccCnt();
    CalcAccOffsets();
    workspaceBytes_ = CalcWorkspaceBytes();
    runInfo_.baseM = baseM_;
    runInfo_.baseN = baseN_;
    runInfo_.baseK = baseK_;
    runInfo_.usedCoreNum = compileInfo_.aicNum;
    return ge::GRAPH_SUCCESS;
}

// ====== Tiling key ======

uint64_t MatMulV3EmuBf16x9Tiling::GetTilingKey() const
{
    MatMulV3TilingKey tmp = MatMulV3TilingKey();
    MatMulV3TilingKey& tilingKey = tilingKeyObj == nullptr ? tmp : *tilingKeyObj;
    return tilingKey.SetTrans(args_.isATrans, args_.isBTrans)
        .SetApiLevel(MatMulV3ApiLevel::TENSOR_LEVEL)
        .SetBatchModel(MatMulV3BatchModel::BATCH_MODEL)
        .SetModel(MatMulV3Model::EMU_BF16X9)
        .SetFullLoad(MatMulV3FullLoad::NONE_FULL_LOAD)
        .SetL0C2Out(MatMulV3L0C2Out::ON_THE_FLY)
        .GetTilingKey();
}

// ====== Tiling data ======

ge::graphStatus MatMulV3EmuBf16x9Tiling::GetTilingData(TilingResult& tiling) const
{
    return GetTilingDataImpl<MatMulEmuBf16x9TilingData>(tiling);
}

ge::graphStatus MatMulV3EmuBf16x9Tiling::GetTilingDataProcess(MatMulEmuBf16x9TilingData& tilingData) const
{
    MatMulV3BaseTiling::GetTilingDataProcess(tilingData);
    tilingData.kL1 = static_cast<uint32_t>(kL1_);
    tilingData.mCnt = static_cast<uint32_t>(mCnt_);
    tilingData.nCnt = static_cast<uint32_t>(nCnt_);
    tilingData.kCnt = static_cast<uint32_t>(kCnt_);
    tilingData.mTail = static_cast<uint32_t>(mTail_);
    tilingData.nTail = static_cast<uint32_t>(nTail_);
    tilingData.kTail = static_cast<uint32_t>(kTail_);
    tilingData.kLen = static_cast<uint32_t>(kLen_);
    tilingData.kLastLen = static_cast<uint32_t>(kLastLen_);
    tilingData.gCnt = static_cast<uint32_t>(gCnt_);
    tilingData.accCnt = static_cast<uint32_t>(accCnt_);
    tilingData.chunkSegs = static_cast<uint32_t>(chunkSegs_);
    tilingData.chunkCount = static_cast<uint32_t>(chunkCount_);
    tilingData.lastChunkSegs = static_cast<uint32_t>(lastChunkSegs_);
    tilingData.lastChunkCount = static_cast<uint32_t>(lastChunkCount_);
    tilingData.stripRows = static_cast<uint32_t>(stripRows_);
    tilingData.stripElems = stripElems_;
    tilingData.lastStrip0Rows = static_cast<uint32_t>(lastStrip0Rows_);
    tilingData.lastStrip1Rows = static_cast<uint32_t>(lastStrip1Rows_);
    tilingData.teA = teA_;
    tilingData.teB = teB_;
    tilingData.teC = teC_;
    tilingData.gSpan = gSpan_;
    tilingData.chainSpan = chainSpan_;
    tilingData.compStrideA = compStrideA_;
    tilingData.compStrideB = compStrideB_;
    tilingData.offA0 = offA0_;
    tilingData.offB0 = offB0_;
    tilingData.offAcc0 = offAcc0_;
    tilingData.offAcc1 = offAcc1_;
    tilingData.offAcc2 = offAcc2_;
    tilingData.stepK = static_cast<uint32_t>(stepK_);
    return ge::GRAPH_SUCCESS;
}

std::vector<size_t> MatMulV3EmuBf16x9Tiling::GetWorkspaceSize() const
{
    std::vector<size_t> workspaceSize{workspaceBytes_};
    return workspaceSize;
}

} // namespace matmul_v3_advanced
} // namespace optiling
