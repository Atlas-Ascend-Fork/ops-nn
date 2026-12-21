/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file chunk_loss_common.h
 * \brief ChunkLoss arch35 公共常量、workspace 布局与场景选择
 *
 * 定义 tile 尺寸、CrossCore flag、workspace 偏移，以及 SelectTileM / SelectScenario。
 */
#ifndef CHUNKLOSS_ARCH35_COMMON_ARCH35_H_
#define CHUNKLOSS_ARCH35_COMMON_ARCH35_H_

#include <cstdint>
#include "kernel_operator.h"

namespace NsChunkLoss {

#ifndef CHUNKLOSS_DEVICE
#define CHUNKLOSS_DEVICE __aicore__ inline
#endif

#ifndef CHUNKLOSS_SET_FLAG
#define CHUNKLOSS_SET_FLAG(trigger, waiter, e) AscendC::SetFlag<AscendC::HardEvent::trigger##_##waiter>((e))
#define CHUNKLOSS_WAIT_FLAG(trigger, waiter, e) AscendC::WaitFlag<AscendC::HardEvent::trigger##_##waiter>((e))
#endif

// Tile sizes for Ascend950 MIX_AIC_1_2.
constexpr uint32_t kTileMDefault = 128;
constexpr uint32_t kTileN = 256;
constexpr uint32_t kCubeAlign = 16;
constexpr uint32_t kUbBlockBytes = 32; // DataBlock size on UB (DAV_3510)
// Pass2: H-tile=256, L0K=64, dual L0C.
constexpr uint32_t kTileH = 256;
constexpr uint32_t kL0KPass2 = 64;
constexpr uint32_t kL1K = 256;
constexpr uint32_t kL0K = 64;
constexpr uint32_t kStages = 2;
constexpr float kPadLogit = -1.0e30f;
// Pass2 dZ GM ping-pong bank count; used only by Cube Pass2.
constexpr uint32_t kDzBanks = 3;
// Avoid the per-column vector loop for full vocabulary tiles with enough K work.
constexpr uint64_t kCubeOnlyMV = 1000000ull;
constexpr uint32_t kCubePreferV = 8192u;

CHUNKLOSS_DEVICE bool UseCubePass2Dh(uint32_t m, uint32_t h, uint32_t v, uint32_t nSplit)
{
    if (nSplit > 1u) {
        return true;
    }
    // Keep binary classification on the vector path: rounding both dZ terms
    // before their weighted difference can dominate a near-zero dH.
    if (v >= kCubePreferV || (v >= kTileN && h >= 32u) || (h >= 128u && v > 2u)) {
        return true;
    }
    return static_cast<uint64_t>(m) * static_cast<uint64_t>(v) >= kCubeOnlyMV;
}

// Multi-N V-tail: floor rem to 16-align for Cube; residual <16 uses a second
// backed-up aligned window with padLeft masked in Vec so LSE/dH do not double-count.
struct VTail {
    uint32_t n0{0};      // logical ownership start for this sub-window
    uint32_t actualN{0}; // logical ownership length
    uint32_t n0Cube{0};  // Cube GM window start
    uint32_t nCube{0};   // Cube window length; the first window may have an unaligned width
    uint32_t padLeft{0}; // n0 - n0Cube (overlap to mask)
};

CHUNKLOSS_DEVICE VTail MakeVTail(uint32_t nt, uint32_t v)
{
    VTail t;
    t.n0 = nt * kTileN;
    t.actualN = (v - t.n0 >= kTileN) ? kTileN : (v - t.n0);
    t.n0Cube = t.n0;
    t.nCube = t.actualN;
    t.padLeft = 0;
    if (t.n0 > 0u && t.actualN > 0u && (t.actualN % kCubeAlign) != 0u) {
        // Floor rem to 16-align; stub handled by MakeVTailStub in the N-loop.
        t.nCube = (t.actualN / kCubeAlign) * kCubeAlign;
        t.actualN = t.nCube;
        t.n0Cube = t.n0;
        t.padLeft = 0;
    }
    return t;
}

/** Final <16 stub after floored rem (backed-up 16-aligned Cube window). */
CHUNKLOSS_DEVICE bool MakeVTailStub(uint32_t nt, uint32_t v, VTail& stub)
{
    uint32_t n0 = nt * kTileN;
    uint32_t rem = (v - n0 >= kTileN) ? kTileN : (v - n0);
    if (!(n0 > 0u && rem > 0u && (rem % kCubeAlign) != 0u)) {
        return false;
    }
    uint32_t floored = (rem / kCubeAlign) * kCubeAlign;
    uint32_t stubN = rem - floored;
    if (stubN == 0u) {
        return false;
    }
    stub.n0 = n0 + floored;
    stub.actualN = stubN;
    stub.nCube = kCubeAlign;
    stub.padLeft = stub.nCube - stub.actualN;
    stub.n0Cube = stub.n0 - stub.padLeft;
    return stub.n0Cube + stub.nCube == v;
}

// Set the invalid suffix without issuing a Vector operation at an unaligned UB address.
CHUNKLOSS_DEVICE void FillLogitsSuffix(AscendC::LocalTensor<float>& logits, uint32_t rows, uint32_t validColumns,
                                       float value)
{
    const uint32_t blockElements = kUbBlockBytes / sizeof(float);
    const uint32_t aligned = (validColumns + blockElements - 1u) / blockElements * blockElements;
    if (aligned < kTileN) {
        for (uint32_t row = 0; row < rows; ++row) {
            AscendC::Duplicate(logits[row * kTileN + aligned], value, kTileN - aligned);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }
    if (validColumns != aligned) {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        for (uint32_t row = 0; row < rows; ++row) {
            for (uint32_t col = validColumns; col < aligned; ++col) {
                logits.SetValue(row * kTileN + col, value);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
    }
}

CHUNKLOSS_DEVICE void MaskPadLeftLogits(AscendC::LocalTensor<float>& logits, uint32_t rows, uint32_t padLeft)
{
    if (padLeft == 0u) {
        return;
    }
    // Prefer Duplicate on 32B-aligned prefix; remainder via SetValue.
    const uint32_t nAligned = (padLeft / 8u) * 8u;
    if (nAligned > 0u) {
        for (uint32_t r = 0; r < rows; ++r) {
            AscendC::Duplicate(logits[r * kTileN], kPadLogit, nAligned);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }
    if (nAligned < padLeft) {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t c = nAligned; c < padLeft; ++c) {
                logits.SetValue(r * kTileN + c, kPadLogit);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
    }
}

/** Expand one host N-tile into 1–2 Cube/Vec windows (floor rem + optional stub). */
CHUNKLOSS_DEVICE uint32_t CollectVTails(uint32_t nt, uint32_t v, VTail out[2])
{
    const VTail tile = MakeVTail(nt, v);
    uint32_t n = 0u;
    // A remainder smaller than one Cube block is handled entirely by the stub.
    if (tile.nCube > 0u) {
        out[n++] = tile;
    }
    VTail stub;
    if (MakeVTailStub(nt, v, stub)) {
        out[n++] = stub;
    }
    return n;
}

// CrossCore AIC↔AIV (mode 2). L0C→UB uses mode 4 with flagId+kFlagIdMax.
constexpr uint16_t kFlagAicDone = 5;
constexpr uint16_t kFlagAivFree0 = 6;
constexpr uint16_t kFlagAivFree1 = 7;
constexpr uint16_t kFlagAivFree2 = 10;
constexpr uint16_t kFlagTempReady = 8;
constexpr uint16_t kFlagTempReady1 = 9; // bank-1 TempReady (same semantics as kFlagTempReady)
constexpr uint16_t kFlagTempReady2 = 11;
// FullLoadA 后 GM dZ 提前回收（与 TempReady 分离，避免占用 10/11）。
constexpr uint16_t kFlagDzGmFree0 = 12;
constexpr uint16_t kFlagDzGmFree1 = 13;
constexpr uint16_t kFlagDzGmFree2 = 14;
constexpr uint16_t kFlagDhDone = 15;
constexpr uint16_t kFlagIdMax = 16;
constexpr uint16_t kSyncModeL0cUb = 4;

constexpr int32_t kNegInfBits = static_cast<int32_t>(0xFF800000);
constexpr uint32_t kDataPerRepeat = 64;
constexpr int32_t kMaxReduceRepeat = 255;
constexpr uint32_t kPartialStride = 8;

// Ascend950 / DAV_3510 on-chip sizes.
constexpr int32_t kL1Size = 512 * 1024;
constexpr int32_t kL0AbSize = 64 * 1024;
constexpr int32_t kL0CSize = 256 * 1024;
constexpr int32_t kUbSize = 248 * 1024;

CHUNKLOSS_DEVICE uint16_t FlagAivFree(uint32_t bank)
{
    const uint16_t kFlags[3] = {kFlagAivFree0, kFlagAivFree1, kFlagAivFree2};
    return kFlags[bank % 3u];
}
CHUNKLOSS_DEVICE uint16_t FlagDzConsumed(uint32_t bank)
{
    const uint16_t kFlags[3] = {kFlagTempReady, kFlagTempReady1, kFlagTempReady2};
    return kFlags[bank % 3u];
}
CHUNKLOSS_DEVICE uint16_t FlagDzGmFree(uint32_t bank)
{
    const uint16_t kFlags[3] = {kFlagDzGmFree0, kFlagDzGmFree1, kFlagDzGmFree2};
    return kFlags[bank % 3u];
}

CHUNKLOSS_DEVICE uint32_t RoundUp16(uint32_t x) { return (x + 15u) & ~15u; }

CHUNKLOSS_DEVICE uint64_t LogitElements(uint32_t aicNum, uint32_t tileM = kTileMDefault)
{
    return static_cast<uint64_t>(aicNum) * kStages * tileM * kTileN;
}

CHUNKLOSS_DEVICE uint64_t PartialFloats(uint32_t aicNum)
{
    return static_cast<uint64_t>(aicNum) * kStages * kPartialStride;
}

// 每核私有 stripe：nSplit worker 不做跨核 AtomicAdd。
CHUNKLOSS_DEVICE uint64_t DhAccStripes(uint32_t aicNum, uint32_t /*mTiles*/ = 0, uint32_t /*nSplit*/ = 1)
{
    return aicNum;
}

// Each M tile shares a checkpoint across its V splits.
CHUNKLOSS_DEVICE uint64_t ZFullStripes(uint32_t aicNum, uint32_t mTiles = 0, uint32_t nSplit = 1)
{
    return (nSplit > 1u && mTiles > 0u) ? mTiles : aicNum;
}

CHUNKLOSS_DEVICE uint64_t StatePartialFloats(uint32_t aicNum, uint32_t tileM, uint32_t nSplit = 1)
{
    if (nSplit <= 1u) {
        return 0;
    }
    return static_cast<uint64_t>(aicNum) * tileM * 2u;
}

// Round V up to the tile width for checkpoint indexing.
CHUNKLOSS_DEVICE uint64_t ZFullVPad(uint32_t v) { return ((static_cast<uint64_t>(v) + kTileN - 1u) / kTileN) * kTileN; }

// Use the compact checkpoint only for full vocabulary tiles.
CHUNKLOSS_DEVICE bool UseExpLogits(uint32_t v) { return v >= 65536u && v % kTileN == 0u; }

// Each checkpoint row requires one FP16 value per column and one FP32 maximum.
constexpr uint32_t kExpLogitRowBytes = kTileN * sizeof(half) + sizeof(float);
constexpr float kExpLogitScale = 32768.0f;

CHUNKLOSS_DEVICE uint64_t ZFullElements(uint32_t aicNum, uint32_t v, uint32_t tileM = kTileMDefault,
                                        uint32_t mTiles = 0, uint32_t nSplit = 1)
{
    uint32_t stripes = static_cast<uint32_t>(ZFullStripes(aicNum, mTiles, nSplit));
    return static_cast<uint64_t>(stripes) * tileM * ZFullVPad(v);
}

CHUNKLOSS_DEVICE uint64_t ZFullBytes(uint32_t aicNum, uint32_t v, uint32_t tileM = kTileMDefault, uint32_t mTiles = 0,
                                     uint32_t nSplit = 1)
{
    uint64_t elems = ZFullElements(aicNum, v, tileM, mTiles, nSplit);
    if (UseExpLogits(v)) {
        return elems / kTileN * kExpLogitRowBytes;
    }
    return elems * sizeof(float);
}

// A stripe holds TileM rows. For wide H, store [hTiles, TileM, kTileH] instead of
// [TileM, alignedH] so both Fixpipe and DMA byte strides fit in 32 bits.
CHUNKLOSS_DEVICE uint64_t DhWorkspaceStride(uint32_t h)
{
    const uint64_t alignedH = (static_cast<uint64_t>(h) + kCubeAlign - 1u) / kCubeAlign * kCubeAlign;
    return alignedH > UINT32_MAX / sizeof(float) ? (alignedH + kTileH - 1u) / kTileH * kTileH : alignedH;
}

CHUNKLOSS_DEVICE uint64_t FloatWorkspaceFloats(uint32_t aicNum, uint32_t h, uint32_t tileM = kTileMDefault,
                                               uint32_t mTiles = 0, uint32_t nSplit = 1)
{
    uint32_t dhStripes = static_cast<uint32_t>(DhAccStripes(aicNum, mTiles, nSplit));
    return static_cast<uint64_t>(dhStripes) * tileM * DhWorkspaceStride(h) + PartialFloats(aicNum) +
           StatePartialFloats(aicNum, tileM, nSplit);
}

// Pass1 ping-pong logits 为 fp32（Cube Fixpipe NoQuant），供 online LSE 使用。
CHUNKLOSS_DEVICE uint64_t LogitBytes(uint32_t aicNum, uint32_t tileM = kTileMDefault)
{
    return LogitElements(aicNum, tileM) * sizeof(float);
}

CHUNKLOSS_DEVICE uint64_t FloatBaseBytes(uint32_t aicNum, uint32_t /*elementBytes*/, uint32_t tileM = kTileMDefault)
{
    return LogitBytes(aicNum, tileM);
}

CHUNKLOSS_DEVICE uint64_t WorkspaceBytes(uint32_t aicNum, uint32_t h, uint32_t v, uint32_t elementBytes,
                                         uint32_t tileM = kTileMDefault, uint32_t m = 0, uint32_t nSplit = 1)
{
    uint32_t mTiles = 0;
    if (m > 0u && tileM > 0u) {
        mTiles = 1u + (m - 1u) / tileM;
        if (mTiles == 0) {
            mTiles = 1;
        }
    }
    uint64_t logit = LogitBytes(aicNum, tileM);
    uint64_t floats = FloatWorkspaceFloats(aicNum, h, tileM, mTiles, nSplit) * sizeof(float);
    uint64_t zFull = ZFullBytes(aicNum, v, tileM, mTiles, nSplit);
    // dZ workspace banks only when Cube Pass2 is selected.
    uint64_t dZ = 0;
    if (UseCubePass2Dh(m, h, v, nSplit)) {
        dZ = static_cast<uint64_t>(aicNum) * kDzBanks * tileM * kTileN * elementBytes;
    }
    return ((logit + floats + zFull + dZ) + 511u) & ~static_cast<uint64_t>(511);
}

CHUNKLOSS_DEVICE uint64_t DhAccOffsetFloats(uint32_t /*aicNum*/)
{
    return 0; // relative to float base
}

CHUNKLOSS_DEVICE uint64_t PartialOffsetFloats(uint32_t aicNum, uint32_t h, uint32_t tileM = kTileMDefault,
                                              uint32_t mTiles = 0, uint32_t nSplit = 1)
{
    uint32_t dhStripes = static_cast<uint32_t>(DhAccStripes(aicNum, mTiles, nSplit));
    return static_cast<uint64_t>(dhStripes) * tileM * DhWorkspaceStride(h);
}

CHUNKLOSS_DEVICE uint64_t StatePartialOffsetFloats(uint32_t aicNum, uint32_t h, uint32_t tileM, uint32_t mTiles = 0,
                                                   uint32_t nSplit = 1)
{
    return PartialOffsetFloats(aicNum, h, tileM, mTiles, nSplit) + PartialFloats(aicNum);
}

CHUNKLOSS_DEVICE uint64_t ZFullBytesOffset(uint32_t aicNum, uint32_t h, uint32_t elementBytes,
                                           uint32_t tileM = kTileMDefault, uint32_t mTiles = 0, uint32_t nSplit = 1)
{
    return FloatBaseBytes(aicNum, elementBytes, tileM) +
           FloatWorkspaceFloats(aicNum, h, tileM, mTiles, nSplit) * sizeof(float);
}

CHUNKLOSS_DEVICE uint64_t DzBytesOffset(uint32_t aicNum, uint32_t h, uint32_t v, uint32_t elementBytes,
                                        uint32_t tileM = kTileMDefault, uint32_t mTiles = 0, uint32_t nSplit = 1)
{
    return ZFullBytesOffset(aicNum, h, elementBytes, tileM, mTiles, nSplit) +
           ZFullBytes(aicNum, v, tileM, mTiles, nSplit);
}

// 按 M/V 与可用 AIC 数选择 TileM（32/64/128）。
CHUNKLOSS_DEVICE uint32_t SelectTileM(uint32_t m, uint32_t aicNum, uint32_t v = 0)
{
    if (aicNum == 0) {
        aicNum = 1;
    }
    const uint32_t cands[3] = {32u, 64u, 128u};
    uint32_t nTiles = v == 0 ? 0u : (v / kTileN + (v % kTileN != 0u));
    uint32_t best = kTileMDefault;
    uint32_t bestUsed = 0;
    bool foundUnit = false;
    for (uint32_t i = 0; i < 3; ++i) {
        uint32_t tm = cands[i];
        uint32_t mTiles = (m / tm + (m % tm != 0u));
        if (mTiles == 0) {
            mTiles = 1;
        }
        uint32_t used = mTiles < aicNum ? mTiles : aicNum;
        uint32_t maxPer = (mTiles + aicNum - 1u) / aicNum;
        if (maxPer != 1u) {
            continue;
        }
        if (!foundUnit || used > bestUsed || (used == bestUsed && tm < best)) {
            best = tm;
            bestUsed = used;
            foundUnit = true;
        }
    }
    // Modest-V: allow denser TileM only when core utilization gain is material.
    constexpr uint32_t kAllowDoubleNTiles = 32u;
    if (foundUnit && bestUsed < aicNum && nTiles > 0u && nTiles <= kAllowDoubleNTiles) {
        for (uint32_t i = 0; i < 3; ++i) {
            uint32_t tm = cands[i];
            uint32_t mTiles = (m / tm + (m % tm != 0u));
            if (mTiles == 0) {
                mTiles = 1;
            }
            uint32_t used = mTiles < aicNum ? mTiles : aicNum;
            uint32_t maxPer = (mTiles + aicNum - 1u) / aicNum;
            if (maxPer > 2u) {
                continue;
            }
            if (used > bestUsed) {
                uint32_t gain = used - bestUsed;
                if (gain * 3u >= aicNum) {
                    best = tm;
                    bestUsed = used;
                }
            } else if (used == bestUsed && tm < best) {
                best = tm;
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
        uint32_t mTiles = (m / tm + (m % tm != 0u));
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

struct ScenarioCfg {
    uint32_t tileM = kTileMDefault;
    uint32_t nSplit = 1;
    bool l0cToUb = false; // Pass1 L0C→UB when eligible (nSplit==1, enough M tiles)
};

CHUNKLOSS_DEVICE ScenarioCfg SelectScenario(uint32_t m, uint32_t v, uint32_t aicNum)
{
    ScenarioCfg cfg;
    if (aicNum == 0) {
        aicNum = 1;
    }
    uint32_t nTiles = (v / kTileN + (v % kTileN != 0u));
    uint32_t mTiles128 = (m / kTileMDefault + (m % kTileMDefault != 0u));
    if (mTiles128 == 0) {
        mTiles128 = 1;
    }
    cfg.tileM = SelectTileM(m, aicNum, v);
    cfg.nSplit = 1;
    cfg.l0cToUb = false;
    if (mTiles128 >= aicNum) {
        cfg.tileM = kTileMDefault;
        // L0C→UB only when M tiles are enough to fill AIC (tiny M stays on GM path).
        constexpr uint32_t kL0cMinMTiles = 28u;
        cfg.l0cToUb = (mTiles128 >= kL0cMinMTiles);
    } else {
        constexpr uint32_t kNSplitMinNTiles = 32u;
        constexpr uint32_t kLatencyMaxNTiles = 32u;
        constexpr uint32_t kShortMMaxSplit = 8u;
        if (nTiles > kNSplitMinNTiles) {
            uint32_t tm = kTileMDefault;
            uint32_t mt = (m / tm + (m % tm != 0u));
            if (mt == 0) {
                mt = 1;
            }
            if (mt < aicNum) {
                uint32_t ns = aicNum / mt;
                if (ns >= 2u && nTiles >= ns) {
                    cfg.tileM = tm;
                    cfg.nSplit = ns;
                    return cfg;
                }
            }
        } else if (mTiles128 == 1u && nTiles <= kLatencyMaxNTiles) {
            uint32_t ns = aicNum;
            if (ns > kShortMMaxSplit) {
                ns = kShortMMaxSplit;
            }
            if (ns >= 2u && nTiles >= ns) {
                cfg.tileM = kTileMDefault;
                cfg.nSplit = ns;
                return cfg;
            }
        } else {
            if (mTiles128 >= (aicNum * 2u / 3u) && nTiles <= kLatencyMaxNTiles) {
                cfg.tileM = 112u;
            }
        }
    }
    // Small M remainder uses GM Fixpipe (not unitFlag L0C→UB).
    {
        uint32_t rem = m % cfg.tileM;
        if (cfg.l0cToUb && m > cfg.tileM && rem != 0u && rem < 16u) {
            cfg.l0cToUb = false;
        }
    }
    // Prefer TileM with rem==0 or rem>=16 (unitFlag-safe remainder).
    {
        const uint32_t cands[4] = {32u, 64u, 112u, 128u};
        uint32_t rem = m % cfg.tileM;
        if (rem != 0u && rem < 16u) {
            for (uint32_t i = 0; i < 4; ++i) {
                uint32_t tm = cands[i];
                uint32_t r = m % tm;
                if (r == 0u || r >= 16u) {
                    cfg.tileM = tm;
                    break;
                }
            }
        }
    }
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
    uint32_t h;
    uint32_t v;
    uint32_t aicNum;
    uint32_t nSplit;
    float alpha;
    int64_t ignoreIndex;
};

} // namespace NsChunkLoss

#endif
