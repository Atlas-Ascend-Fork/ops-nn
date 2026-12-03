/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * ChunkLoss arch22 common: constants, workspace, scenario, Params, CV flags.
 */
#ifndef CHUNK_LOSS_COMMON_ARCH22_H_
#define CHUNK_LOSS_COMMON_ARCH22_H_

#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#include <cstdint>
#include <type_traits>

#include "kernel_operator.h"

// Device/host macros（AscendC）。CPU/kernel UT 用 __aicore__ inline；host 无 __forceinline__。
#ifndef CHUNK_LOSS_DEVICE
#define CHUNK_LOSS_DEVICE __aicore__ inline
#endif
#ifndef CHUNK_LOSS_HOST_DEVICE
#if defined(__CCE__) && !defined(__CCE_KT_TEST__)
#define CHUNK_LOSS_HOST_DEVICE __aicore__ inline
#else
#define CHUNK_LOSS_HOST_DEVICE inline
#endif
#endif
#ifndef CHUNK_LOSS_GLOBAL
#define CHUNK_LOSS_GLOBAL __global__ __aicore__
#endif

namespace NsChunkLoss {
constexpr uint32_t kTileMDefault = 128;
constexpr uint32_t kTileN = 256;
constexpr uint32_t kTileH = 256;
constexpr uint32_t kStages = 2; // Pass1 logit GM + Pass2 dZ GM double-buffer depth
// The arch22 Cube kernel exchanges logits and dZ with the vector cores in ND layout.
constexpr bool kWsNzDefault = false;
constexpr uint32_t kC0Size = 16;       // fractal C0 for fp16/bf16
constexpr uint32_t kUbBlockBytes = 32; // GM/UB DataCopy block alignment
// CrossCore / FFTS flag map（mode-2）。flag id 须 <=7；8/9/10 为 CrossCoreBarrier，不可复用。
// Pass2: 0=Temp(AIC->AIV), 1/2=AivFreeP2(AIV->AIC), 3/4=Remat(AIC->AIV);
// Pass1: 5=AicDone, 6/7=AivFree. Pass 2 consumes one TempReady credit per V tile.
constexpr uint16_t kFlagTempReady = 0;
constexpr uint16_t kFlagAivFreeP2_0 = 1;
constexpr uint16_t kFlagAivFreeP2_1 = 2;
constexpr uint16_t kFlagRemat0 = 3;
constexpr uint16_t kFlagRemat1 = 4;
constexpr uint16_t kFlagAicDone = 5;
constexpr uint16_t kFlagAivFree0 = 6;
constexpr uint16_t kFlagAivFree1 = 7;

CHUNK_LOSS_DEVICE uint16_t FlagAivFree(uint32_t stage) { return stage == 0u ? kFlagAivFree0 : kFlagAivFree1; }
CHUNK_LOSS_DEVICE uint16_t FlagAivFreeP2(uint32_t bank) { return bank == 0u ? kFlagAivFreeP2_0 : kFlagAivFreeP2_1; }
CHUNK_LOSS_DEVICE uint16_t FlagRemat(uint32_t bank) { return bank == 0u ? kFlagRemat0 : kFlagRemat1; }
CHUNK_LOSS_DEVICE uint16_t FlagTemp() { return kFlagTempReady; }
// TmSim runs AIC and AIV serially. CPU kernel tests cannot wait on cross-core signals.
template <pipe_t pipe>
CHUNK_LOSS_DEVICE void CcSet(uint16_t flagId)
{
#if defined(__CCE_KT_TEST__)
    (void)flagId;
#else
    AscendC::CrossCoreSetFlag<2, pipe>(flagId);
#endif
}

CHUNK_LOSS_DEVICE void CcWait(uint16_t flagId)
{
#if defined(__CCE_KT_TEST__)
    (void)flagId;
#else
    AscendC::CrossCoreWaitFlag(flagId);
#endif
}

CHUNK_LOSS_DEVICE void SoftSyncAll()
{
#if !defined(__CCE_KT_TEST__)
    AscendC::SyncAll();
#endif
}

CHUNK_LOSS_DEVICE void SetRemat(uint32_t bank) { CcSet<PIPE_FIX>(FlagRemat(bank)); }
CHUNK_LOSS_DEVICE void SetTempReady() { CcSet<PIPE_FIX>(FlagTemp()); }
CHUNK_LOSS_DEVICE void WaitAivFreeP2(uint32_t bank) { CcWait(FlagAivFreeP2(bank)); }
constexpr int32_t kNegInfBits = static_cast<int32_t>(0xFF800000);
constexpr float kPadLogit = -1.0e30f;
constexpr uint32_t kDataPerRepeat = 64;
constexpr int32_t kMaxReduceRepeat = 255;
constexpr uint32_t kPartialStride = 8;

// Pass1 ping-pong staging in Element (fp16/bf16).
CHUNK_LOSS_HOST_DEVICE uint64_t LogitElements(uint32_t aicNum, uint32_t tileM = kTileMDefault)
{
    return static_cast<uint64_t>(aicNum) * kStages * tileM * kTileN;
}

CHUNK_LOSS_HOST_DEVICE uint64_t PartialFloats(uint32_t aicNum)
{
    return static_cast<uint64_t>(aicNum) * kStages * kPartialStride;
}

CHUNK_LOSS_HOST_DEVICE uint64_t DhAccFloats(uint32_t aicNum, uint32_t h, uint32_t tileM = kTileMDefault)
{
    return static_cast<uint64_t>(aicNum) * tileM * h;
}

// The tile-major checkpoint stores a contiguous block per V tile for the second pass.
// Layout: [stripe][V tile][M tile rows][V tile columns].
CHUNK_LOSS_HOST_DEVICE uint32_t ZFullVPad(uint32_t v) { return ((v + kTileN - 1u) / kTileN) * kTileN; }

CHUNK_LOSS_HOST_DEVICE uint64_t ZFullElements(uint32_t aicNum, uint32_t v, uint32_t tileM = kTileMDefault,
                                              uint32_t mTiles = 0, uint32_t nSplit = 1, uint32_t rematZ = 0,
                                              uint32_t logitAsZ = 0)
{
    // Short-V paths either recompute logits or reread the first-pass slots. Both omit ZFull.
    if (rematZ != 0u || logitAsZ != 0u) {
        return 0;
    }
    uint32_t stripes = (nSplit > 1u && mTiles > 0u) ? mTiles : aicNum;
    return static_cast<uint64_t>(stripes) * tileM * ZFullVPad(v);
}

// Use the physical core index so uneven sibling groups cannot alias.
CHUNK_LOSS_HOST_DEVICE uint64_t DhAccBaseFloats(uint32_t core, uint32_t tileM, uint32_t h)
{
    return static_cast<uint64_t>(core) * kStages * tileM * h;
}

CHUNK_LOSS_HOST_DEVICE uint64_t StatePartialFloats(uint32_t aicNum, uint32_t tileM, uint32_t nSplit = 1)
{
    // Per-core max+sum partials for online logsumexp merge across N-siblings.
    if (nSplit <= 1u) {
        return 0;
    }
    return static_cast<uint64_t>(aicNum) * tileM * 2u;
}

CHUNK_LOSS_HOST_DEVICE uint64_t FloatWorkspaceFloats(uint32_t aicNum, uint32_t h, uint32_t tileM = kTileMDefault,
                                                     uint32_t /*mTiles*/ = 0, uint32_t nSplit = 1)
{
    uint64_t dhStripes = static_cast<uint64_t>(aicNum) * kStages;
    return static_cast<uint64_t>(dhStripes) * tileM * h + PartialFloats(aicNum) +
           StatePartialFloats(aicNum, tileM, nSplit);
}

CHUNK_LOSS_HOST_DEVICE uint64_t WorkspaceBytes(uint32_t aicNum, uint32_t h, uint32_t v, uint32_t elementBytes,
                                               uint32_t tileM = kTileMDefault, uint32_t m = 0, uint32_t nSplit = 1,
                                               uint32_t rematZ = 0, uint32_t logitAsZ = 0)
{
    uint32_t mTiles = 0;
    if (m > 0u && tileM > 0u) {
        mTiles = (m + tileM - 1u) / tileM;
        if (mTiles == 0) {
            mTiles = 1;
        }
    }
    uint64_t logit = LogitElements(aicNum, tileM) * sizeof(float);
    uint64_t floats = FloatWorkspaceFloats(aicNum, h, tileM, mTiles, nSplit) * sizeof(float);
    uint64_t zFull = ZFullElements(aicNum, v, tileM, mTiles, nSplit, rematZ, logitAsZ) * sizeof(float);
    uint64_t dZ = static_cast<uint64_t>(aicNum) * kStages * tileM * kTileN * elementBytes;
    return ((logit + floats + zFull + dZ) + 511u) & ~static_cast<uint64_t>(511);
}

// Byte offset of float region (dhAcc | partial | state).
CHUNK_LOSS_HOST_DEVICE uint64_t FloatBaseBytes(uint32_t aicNum, uint32_t tileM)
{
    return LogitElements(aicNum, tileM) * sizeof(float);
}

CHUNK_LOSS_HOST_DEVICE uint64_t DhAccOffsetFloats(uint32_t /*aicNum*/, uint32_t /*tileM*/ = kTileMDefault)
{
    return 0; // relative to float base
}

CHUNK_LOSS_HOST_DEVICE uint64_t PartialOffsetFloats(uint32_t aicNum, uint32_t h, uint32_t tileM = kTileMDefault,
                                                    uint32_t /*mTiles*/ = 0, uint32_t /*nSplit*/ = 1)
{
    uint64_t dhStripes = static_cast<uint64_t>(aicNum) * kStages;
    return static_cast<uint64_t>(dhStripes) * tileM * h;
}

CHUNK_LOSS_HOST_DEVICE uint64_t StatePartialOffsetFloats(uint32_t aicNum, uint32_t h, uint32_t tileM,
                                                         uint32_t mTiles = 0, uint32_t nSplit = 1)
{
    return PartialOffsetFloats(aicNum, h, tileM, mTiles, nSplit) + PartialFloats(aicNum);
}

CHUNK_LOSS_HOST_DEVICE uint64_t ZFullBytesOffset(uint32_t aicNum, uint32_t h, uint32_t tileM, uint32_t mTiles = 0,
                                                 uint32_t nSplit = 1)
{
    return FloatBaseBytes(aicNum, tileM) + FloatWorkspaceFloats(aicNum, h, tileM, mTiles, nSplit) * sizeof(float);
}

CHUNK_LOSS_HOST_DEVICE uint64_t DzBytesOffset(uint32_t aicNum, uint32_t h, uint32_t v, uint32_t tileM = kTileMDefault,
                                              uint32_t mTiles = 0, uint32_t nSplit = 1, uint32_t rematZ = 0,
                                              uint32_t logitAsZ = 0)
{
    return ZFullBytesOffset(aicNum, h, tileM, mTiles, nSplit) +
           ZFullElements(aicNum, v, tileM, mTiles, nSplit, rematZ, logitAsZ) * sizeof(float);
}

// 按 M/V 与 AIC 数选择 TileM：优先每核 1 个 M-tile；欠载且 V 适中时可放宽到 2。
CHUNK_LOSS_HOST_DEVICE uint32_t SelectTileM(uint32_t m, uint32_t aicNum, uint32_t v = 0)
{
    if (aicNum == 0) {
        aicNum = 1;
    }
    const uint32_t cands[3] = {32u, 64u, 128u};
    uint32_t nTiles = v == 0 ? 0u : (v + kTileN - 1u) / kTileN;
    uint32_t best = kTileMDefault;
    uint32_t bestUsed = 0;
    bool foundUnit = false;
    for (uint32_t i = 0; i < 3; ++i) {
        uint32_t tm = cands[i];
        uint32_t mTiles = (m + tm - 1u) / tm;
        if (mTiles == 0) {
            mTiles = 1;
        }
        uint32_t used = mTiles < aicNum ? mTiles : aicNum;
        uint32_t maxPer = (mTiles + aicNum - 1u) / aicNum;
        if (maxPer != 1u) {
            continue;
        }
        if (!foundUnit || used > bestUsed || (used == bestUsed && tm > best)) {
            best = tm;
            bestUsed = used;
            foundUnit = true;
        }
    }
    // V 适中时允许每核最多 2 个 M-tile，提高 AIC 利用率。
    constexpr uint32_t kAllowDoubleNTiles = 32u;
    if (foundUnit && bestUsed < aicNum && nTiles > 0u && nTiles <= kAllowDoubleNTiles) {
        for (uint32_t i = 0; i < 3; ++i) {
            uint32_t tm = cands[i];
            uint32_t mTiles = (m + tm - 1u) / tm;
            if (mTiles == 0) {
                mTiles = 1;
            }
            uint32_t used = mTiles < aicNum ? mTiles : aicNum;
            uint32_t maxPer = (mTiles + aicNum - 1u) / aicNum;
            if (maxPer > 2u) {
                continue;
            }
            if (used > bestUsed || (used == bestUsed && tm > best)) {
                best = tm;
                bestUsed = used;
            }
        }
        return best;
    }
    if (foundUnit) {
        return best;
    }
    uint32_t bestMaxPer = 0xffffffffu;
    best = kTileMDefault;
    bestUsed = 0;
    for (uint32_t i = 0; i < 3; ++i) {
        uint32_t tm = cands[i];
        uint32_t mTiles = (m + tm - 1u) / tm;
        if (mTiles == 0) {
            mTiles = 1;
        }
        uint32_t used = mTiles < aicNum ? mTiles : aicNum;
        uint32_t maxPer = (mTiles + aicNum - 1u) / aicNum;
        if (used > bestUsed || (used == bestUsed && maxPer < bestMaxPer) ||
            (used == bestUsed && maxPer == bestMaxPer && tm > best)) {
            best = tm;
            bestUsed = used;
            bestMaxPer = maxPer;
        }
    }
    return best;
}

// 场景模板：Small / ShortV / SingleN / Latency / Mid / Large / LargeLite。
enum class Scenario : uint32_t {
    SMALL = 0,
    MID = 1,
    LARGE = 2,
    LATENCY = 3,
    SHORT_V = 4,
    SINGLE_N = 5,
    LARGE_LITE = 6, // mid-V Large
};

struct ScenarioCfg {
    Scenario scenario = Scenario::LARGE;
    uint32_t tileM = kTileMDefault;
    uint32_t nSplit = 1; // >1: N-siblings per M-tile (ShortM/LongV Mid)
    uint32_t rematZ = 0; // 1: Pass2 rematerializes Z; skip ZFull HBM
    bool preloadZ = true;
    bool fullLoadH = true;
    bool callbackZ = false; // Latency：PreloadAsyncWithCallback
    bool batchZ = false;    // Latency：每 2 个 N-tile 合并一次 AicDone
    bool logitAsZ = false;  // SingleN：Pass2 直接读 logit GM，跳过 ZFull
};

CHUNK_LOSS_HOST_DEVICE ScenarioCfg SelectScenario(uint32_t m, uint32_t h, uint32_t v, uint32_t aicNum)
{
    ScenarioCfg cfg;
    if (aicNum == 0) {
        aicNum = 1;
    }
    uint32_t nTiles = (v + kTileN - 1u) / kTileN;
    uint32_t hTiles = (h + kTileH - 1u) / kTileH;
    uint32_t mTiles128 = (m + kTileMDefault - 1u) / kTileMDefault;
    if (mTiles128 == 0) {
        mTiles128 = 1;
    }
    cfg.tileM = SelectTileM(m, aicNum, v);
    cfg.nSplit = 1;
    cfg.rematZ = 0;
    cfg.callbackZ = false;
    cfg.batchZ = false;
    cfg.logitAsZ = false;
    cfg.fullLoadH = (hTiles > 1u);

    // M 饱和 AIC：Large；中小 V 走 LargeLite（Element dH / AtomicAdd）。
    constexpr uint32_t kLatencyMaxNTiles = 32u;
    constexpr uint32_t kLargeLiteMaxV = 4096u;
    if (mTiles128 >= aicNum) {
        const bool lite = (v <= kLargeLiteMaxV);
        cfg.scenario = lite ? Scenario::LARGE_LITE : Scenario::LARGE;
        cfg.tileM = kTileMDefault;
        cfg.nSplit = 1;
        cfg.rematZ = 0;
        // Large 用 Fixpipe Callback；LargeLite 用经典 Preload。
        cfg.callbackZ = !lite;
        cfg.batchZ = false;
        cfg.preloadZ = true;
        cfg.fullLoadH = true;
        return cfg;
    }

    uint64_t gemmElems = static_cast<uint64_t>(m) * static_cast<uint64_t>(h) * static_cast<uint64_t>(v);
    constexpr uint64_t kMidElems = 256ull * 1024ull * 1024ull;
    if (nTiles >= 16u || gemmElems >= kMidElems) {
        cfg.preloadZ = true;
        cfg.fullLoadH = true;
        cfg.nSplit = 1;
        uint32_t mTilesAdapt = (m + cfg.tileM - 1u) / cfg.tileM;
        if (mTilesAdapt == 0) {
            mTilesAdapt = 1;
        }
        uint32_t usedAdapt = mTilesAdapt < aicNum ? mTilesAdapt : aicNum;
        // 长 V Mid：Z checkpoint，nSplit=1；nTiles==kNSplitMinNTiles 时落到 Latency。
        constexpr uint32_t kNSplitMinNTiles = 32u;
        if ((mTiles128 == 1u || usedAdapt < aicNum) && nTiles > kNSplitMinNTiles) {
            cfg.scenario = Scenario::MID;
            cfg.nSplit = 1;
            cfg.tileM = kTileMDefault;
            cfg.rematZ = 0;
            cfg.preloadZ = true;
            cfg.fullLoadH = true;
            return cfg;
        }
        // 中 V 欠载或短 M 长 V：Latency / Mid。
        if (nTiles <= kLatencyMaxNTiles) {
            if (mTiles128 == 1u) {
                cfg.scenario = Scenario::MID;
                cfg.rematZ = 0;
                cfg.tileM = kTileMDefault;
                cfg.nSplit = 1;
                cfg.preloadZ = true;
                cfg.fullLoadH = true;
                return cfg;
            }
            // Latency: Callback Preload.
            cfg.scenario = Scenario::LATENCY;
            cfg.rematZ = 0;
            cfg.preloadZ = true;
            cfg.callbackZ = true;
            cfg.batchZ = false;
            cfg.nSplit = 1;
            return cfg;
        }
        cfg.scenario = Scenario::MID;
        return cfg;
    }

    // 单 N-tile 且 M 足够：SingleN + logitAsZ。
    if (nTiles == 1u && mTiles128 >= 4u) {
        cfg.scenario = Scenario::SINGLE_N;
        cfg.tileM = kTileMDefault;
        cfg.nSplit = 1;
        cfg.preloadZ = false;
        cfg.fullLoadH = (hTiles > 1u);
        cfg.callbackZ = false;
        cfg.logitAsZ = true;
        return cfg;
    }
    // 短 V：Pingpong + Element dH。
    if (nTiles <= 4u && mTiles128 < aicNum) {
        cfg.scenario = Scenario::SHORT_V;
        cfg.nSplit = 1;
        cfg.preloadZ = false;
        cfg.fullLoadH = (hTiles > 1u);
        cfg.callbackZ = false;
        cfg.batchZ = false;
        cfg.logitAsZ = (nTiles <= kStages);
        return cfg;
    }

    // Small：Pingpong；H 多 tile 时 FullLoadA。
    cfg.scenario = Scenario::SMALL;
    cfg.preloadZ = false;
    cfg.fullLoadH = (hTiles > 1u);
    return cfg;
}

struct Params {
    GM_ADDR hidden;
    GM_ADDR weight;
    GM_ADDR labels;
    GM_ADDR loss;
    GM_ADDR maxOut;
    GM_ADDR sumOut;
    GM_ADDR dH;
    GM_ADDR workspace;
    uint32_t m;
    uint32_t mTileRows = kTileMDefault;
    uint32_t h;
    uint32_t v;
    uint32_t aicNum;
    uint32_t nSplit;
    uint32_t rematZ;     // Recompute logits in the second pass and omit the full checkpoint.
    uint32_t skipMaxSum; // Skip writing the row maxima and sums.
    uint32_t logitAsZ;   // Reuse the first-pass staging slots as the second-pass checkpoint.
    uint32_t skipCe;     // 1: diagnostic — Z+StoreDz+dH only (no Online CE / BuildDz math)
    float alpha;
    int64_t ignoreIndex;
};

// Large FP32 checkpoints are streamed once in each pass. Keep L2 available for shared weights.
CHUNK_LOSS_HOST_DEVICE bool StreamZCheckpoint(const Params& params)
{
    constexpr uint64_t kStreamingElements = 16ull * 1024 * 1024;
    return params.nSplit > 1u && static_cast<uint64_t>(params.m) * params.v >= kStreamingElements;
}

struct VTileRange {
    uint32_t begin;
    uint32_t end;
    uint32_t step;
};

CHUNK_LOSS_HOST_DEVICE VTileRange SelectVTileRange(const Params& params, uint32_t ni, uint32_t siblings,
                                                   uint32_t nTiles)
{
    // Single M tiles and wide H benefit from contiguous FP32 checkpoint loads.
    if ((params.m > kTileMDefault && params.h < 4096u) || siblings <= 1u) {
        return {ni, nTiles, siblings};
    }
    const uint32_t tilesPerSibling = nTiles / siblings;
    const uint32_t extra = nTiles % siblings;
    const uint32_t begin = ni * tilesPerSibling + (ni < extra ? ni : extra);
    return {begin, begin + tilesPerSibling + static_cast<uint32_t>(ni < extra), 1u};
}

template <class Element>
CHUNK_LOSS_DEVICE Element ElementZero()
{
    return Element{};
}

} // namespace NsChunkLoss

#endif
