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
 * ChunkLoss arch22 CubeOp: Pass1 Z GEMM + Pass2 dH GEMM.
 * The first pass computes logits. The second multiplies the vector-produced dZ by W.
 */
#ifndef CHUNK_LOSS_CUBE_OP_ARCH22_H_
#define CHUNK_LOSS_CUBE_OP_ARCH22_H_

#include "chunk_loss_common_arch22.h"
#include "chunk_loss_hand_mmad.h"

namespace NsChunkLoss {

template <class Element, uint32_t TileM = kTileMDefault, bool kPreloadZ = true, bool kFullLoadH = true,
          bool kCallbackZ = false, bool kBatchZ = false, bool kWsNz = kWsNzDefault>
class CubeOp {
public:
    static constexpr uint32_t kTileM = TileM;
    static constexpr bool kUsePreloadZ = kPreloadZ;
    static constexpr bool kUseFullLoadH = kFullLoadH;
    static constexpr bool kUseCallbackZ = true;
    static constexpr bool kUseBatchZ = kBatchZ;
    static constexpr bool kUseWsNz = kWsNz;
    static_assert(!kWsNz, "arch22 hand cube currently ships ND workspace (kWsNzDefault=false)");

    // The CPU simulator cannot complete unit-flag Fixpipe before signaling AicDone.
#if defined(__CCE_KT_TEST__)
    static constexpr bool kUseUnitFlag = false;
#else
    static constexpr bool kUseUnitFlag = true;
#endif
    using HandZ = HandMmadZ<Element, TileM, kTileN, 256, 64, kUseUnitFlag>;
    using HandH = HandMmadH<Element, TileM, kTileH, 256, 64, kUseUnitFlag>;

    CHUNK_LOSS_DEVICE void Process(Params const& params)
    {
        CubeBuf cubeBuf;
        cubeBuf.Init();

        uint32_t nSplit = params.nSplit < 1u ? 1u : params.nSplit;
        uint32_t mTiles = (params.m + kTileM - 1) / kTileM;
        if (mTiles == 0) {
            mTiles = 1;
        }
        const uint32_t mTileRows = params.mTileRows == 0u || params.mTileRows > kTileM ? kTileM : params.mTileRows;
        uint32_t nTiles = (params.v + kTileN - 1) / kTileN;
        uint32_t hTiles = (params.h + kTileH - 1) / kTileH;

        AscendC::GlobalTensor<Element> gmX;
        AscendC::GlobalTensor<Element> gmW;
        AscendC::GlobalTensor<float> gmLogit;
        AscendC::GlobalTensor<float> gmZ;
        AscendC::GlobalTensor<Element> gmDz;
        AscendC::GlobalTensor<float> gmDhAcc;
        gmX.SetGlobalBuffer((__gm__ Element*)params.hidden);
        gmW.SetGlobalBuffer((__gm__ Element*)params.weight);
        gmLogit.SetGlobalBuffer((__gm__ float*)params.workspace);
        gmZ.SetGlobalBuffer(
            (__gm__ float*)(params.workspace + ZFullBytesOffset(params.aicNum, params.h, kTileM, mTiles, nSplit)));
        if (StreamZCheckpoint(params)) {
            gmZ.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        gmDz.SetGlobalBuffer(
            (__gm__ Element*)(params.workspace + DzBytesOffset(params.aicNum, params.h, params.v, kTileM, mTiles,
                                                               nSplit, params.rematZ, params.logitAsZ)));
        gmDhAcc.SetGlobalBuffer((__gm__ float*)(params.workspace + FloatBaseBytes(params.aicNum, kTileM)) +
                                DhAccOffsetFloats(params.aicNum, kTileM));

        uint32_t core = AscendC::GetBlockIdx();
        uint32_t mtBegin = 0;
        uint32_t mtStep = 1;
        uint32_t ni = 0;
        uint32_t ntStep = 1;
        if (nSplit > 1u) {
            if (core >= params.aicNum) {
                return;
            }
            mtBegin = core % mTiles;
            mtStep = mTiles;
            ni = core / mTiles;
            ntStep = nSplit + (mtBegin < params.aicNum - mTiles * nSplit ? 1u : 0u);
        } else {
            mtBegin = core;
            mtStep = params.aicNum;
            ni = 0;
            ntStep = 1;
        }

        const auto vRange = SelectVTileRange(params, ni, ntStep, nTiles);
        const bool useZFull = nSplit > 1u || (params.rematZ == 0u && params.logitAsZ == 0u);
        for (uint32_t mt = mtBegin; mt < mTiles; mt += mtStep) {
            uint32_t m0 = mt * mTileRows;
            uint32_t actualM = m0 + mTileRows <= params.m ? mTileRows : params.m - m0;
            uint64_t offX = static_cast<uint64_t>(m0) * params.h;
            uint64_t dhBase = DhAccBaseFloats(core, kTileM, params.h);

            // V-split cores share a checkpoint for the same M tile.
            const uint32_t zStripe = nSplit > 1u ? mt : core;
            const uint64_t zBase = static_cast<uint64_t>(zStripe) * kTileM * ZFullVPad(params.v);
            {
                HandZ blockZ(cubeBuf);
                uint32_t tileIter = 0;
                for (uint32_t nt = vRange.begin; nt < vRange.end; nt += vRange.step) {
                    uint32_t stage = tileIter & (kStages - 1u);
                    uint32_t n0 = nt * kTileN;
                    uint32_t actualN = n0 + kTileN <= params.v ? kTileN : params.v - n0;
                    uint64_t offW = static_cast<uint64_t>(n0) * params.h;
                    uint64_t slot = (static_cast<uint64_t>(core) * kStages + stage) * kTileM * kTileN;
                    bool hasNext = (nt + vRange.step < vRange.end);
                    uint32_t n0Next = hasNext ? (nt + vRange.step) * kTileN : n0;
                    uint32_t actualNNext = hasNext ? (n0Next + kTileN <= params.v ? kTileN : params.v - n0Next) :
                                                     actualN;
                    uint64_t offWNext = static_cast<uint64_t>(n0Next) * params.h;
                    // Reclaim the staging credit after MMAD so the next weight prefetch can overlap the wait.
                    bool waitAiv = (tileIter >= kStages);
                    // Publish each completed pair together, including a trailing singleton.
                    bool setAicDone = true;
                    if constexpr (kUseBatchZ) {
                        setAicDone = (!hasNext) || ((tileIter & 1u) == 1u);
                    }
                    const uint64_t zOffset = zBase + static_cast<uint64_t>(nt) * kTileM * kTileN;
                    const auto destination = useZFull ? gmZ[zOffset] : gmLogit[slot];
                    blockZ.Compute(gmX[offX], gmW[offW], destination, actualM, actualN, params.h, params.h, params.h,
                                   gmX[offX], gmW[offWNext], actualM, actualNNext, params.h, tileIter == 0u, hasNext,
                                   waitAiv, stage, setAicDone);
                    ++tileIter;
                }
                {
                    uint32_t pending = tileIter < kStages ? tileIter : kStages;
                    for (uint32_t i = 0; i < pending; ++i) {
                        uint32_t stage = (tileIter - pending + i) & (kStages - 1u);
                        CcWait(FlagAivFree(stage));
                    }
                }
            }

            uint64_t dzCore = static_cast<uint64_t>(core) * kStages * kTileM * kTileN;
            if (((nSplit > 1u && params.h >= 2048u) ||
                 (nSplit == 1u && params.h == 2048u && params.v >= 131072u && params.m >= kTileM)) &&
                vRange.begin + vRange.step < vRange.end) {
                ProcessPairedDh<true>(cubeBuf, params, gmW, gmDz, gmDhAcc, actualM, dhBase, dzCore, vRange.begin,
                                      vRange.step, vRange.end, hTiles);
            } else if (params.rematZ != 0u) {
                uint32_t tileIter = 0;
                for (uint32_t nt = vRange.begin; nt < vRange.end; nt += vRange.step) {
                    uint32_t n0 = nt * kTileN;
                    uint32_t actualN = n0 + kTileN <= params.v ? kTileN : params.v - n0;
                    uint32_t bank = tileIter & 1u;
                    uint64_t slot = (static_cast<uint64_t>(core) * kStages + bank) * kTileM * kTileN;
                    uint64_t dzSlot = dzCore + static_cast<uint64_t>(bank) * kTileM * kTileN;
                    uint64_t offW = static_cast<uint64_t>(n0) * params.h;
                    {
                        HandZ blockZ(cubeBuf);
                        blockZ.Compute(gmX[offX], gmW[offW], gmLogit[slot], actualM, actualN, params.h, params.h,
                                       params.h, gmX[offX], gmW[offW], actualM, actualN, params.h, true, false);
                        SetRemat(bank);
                    }
                    HandH blockH(cubeBuf);
                    {
                        uint64_t offWh0 = static_cast<uint64_t>(n0) * params.h;
                        uint32_t actualH0 = kTileH <= params.h ? kTileH : params.h;
                        blockH.PrefetchB(gmW[offWh0], actualH0, actualN, params.h);
                    }
                    WaitAivFreeP2(bank);
                    const bool useAtomic = tileIter > 0u;
                    if (useAtomic) {
                        AscendC::SetAtomicAdd<float>();
                    }
                    for (uint32_t ht = 0; ht < hTiles; ++ht) {
                        uint32_t h0 = ht * kTileH;
                        uint32_t actualH = h0 + kTileH <= params.h ? kTileH : params.h - h0;
                        uint64_t offWh = static_cast<uint64_t>(n0) * params.h + h0;
                        bool needLoadL1 = (!kUseFullLoadH) || (ht == 0);
                        bool hasNextH = (ht + 1u < hTiles);
                        uint32_t h0Next = hasNextH ? (ht + 1u) * kTileH : h0;
                        uint32_t actualHNext = hasNextH ? (h0Next + kTileH <= params.h ? kTileH : params.h - h0Next) :
                                                          actualH;
                        uint64_t offWhNext = static_cast<uint64_t>(n0) * params.h + h0Next;
                        blockH.Compute(gmDz[dzSlot], gmW[offWh], gmDhAcc[dhBase + h0], actualM, actualH, actualN,
                                       kTileN, params.h, params.h, needLoadL1, gmW[offWhNext], actualHNext, actualN,
                                       hasNextH);
                    }
                    if (useAtomic) {
                        AscendC::SetAtomicNone();
                    }
                    if (nt + vRange.step < vRange.end) {
                        FenceDhStores();
                    }
                    SetTempReady();
                    ++tileIter;
                }
            } else {
                uint32_t tileIter = 0;
                bool rematPosted = false;
                HandH blockH(cubeBuf);
                for (uint32_t nt = vRange.begin; nt < vRange.end; nt += vRange.step) {
                    uint32_t n0 = nt * kTileN;
                    uint32_t actualN = n0 + kTileN <= params.v ? kTileN : params.v - n0;
                    uint32_t bank = tileIter & (kStages - 1u);
                    uint64_t dzSlot = dzCore + static_cast<uint64_t>(bank) * kTileM * kTileN;
                    // The previous iteration may already have requested this dZ tile.
                    if (!rematPosted) {
                        SetRemat(bank);
                    }
                    rematPosted = false;
                    // Prefetch W before Wait so MTE2 overlaps AIV BuildDz (skip if prior N left B prefetched).
                    if (!blockH.HasPrefetchedB()) {
                        uint64_t offWh0 = static_cast<uint64_t>(n0) * params.h;
                        uint32_t actualH0 = kTileH <= params.h ? kTileH : params.h;
                        blockH.PrefetchB(gmW[offWh0], actualH0, actualN, params.h);
                    }
                    WaitAivFreeP2(bank);
                    if (tileIter > 0u) {
                        AscendC::SetAtomicAdd<float>();
                    }
                    bool hasNextN = (nt + vRange.step < vRange.end);
                    uint32_t n0Next = hasNextN ? (nt + vRange.step) * kTileN : n0;
                    uint32_t actualNNext = hasNextN ? (n0Next + kTileN <= params.v ? kTileN : params.v - n0Next) :
                                                      actualN;
                    // Release the vector core early when another dZ tile remains. Hold the last credit
                    // until the final FP32 gradient write so the vector core can safely cast dH.
                    if (hasNextN) {
                        SetRemat((bank + 1u) & (kStages - 1u));
                        rematPosted = true;
                        SetTempReady();
                    }
                    for (uint32_t ht = 0; ht < hTiles; ++ht) {
                        uint32_t h0 = ht * kTileH;
                        uint32_t actualH = h0 + kTileH <= params.h ? kTileH : params.h - h0;
                        uint64_t offWh = static_cast<uint64_t>(n0) * params.h + h0;
                        bool needLoadL1 = (!kUseFullLoadH) || (ht == 0);
                        bool hasNextH = (ht + 1u < hTiles);
                        bool prefetchNext = hasNextH || hasNextN;
                        uint32_t h0Next = hasNextH ? (ht + 1u) * kTileH : 0u;
                        uint32_t actualHNext = hasNextH ? (h0Next + kTileH <= params.h ? kTileH : params.h - h0Next) :
                                                          (kTileH <= params.h ? kTileH : params.h);
                        uint32_t nForNext = hasNextH ? actualN : actualNNext;
                        uint64_t offWhNext = hasNextH ? (static_cast<uint64_t>(n0) * params.h + h0Next) :
                                                        (static_cast<uint64_t>(n0Next) * params.h);
                        blockH.Compute(gmDz[dzSlot], gmW[offWh], gmDhAcc[dhBase + h0], actualM, actualH, actualN,
                                       kTileN, params.h, params.h, needLoadL1, gmW[offWhNext], actualHNext, nForNext,
                                       prefetchNext);
                    }
                    if (tileIter > 0u) {
                        AscendC::SetAtomicNone();
                    }
                    if (hasNextN) {
                        FenceDhStores();
                    } else {
                        SetTempReady();
                    }
                    ++tileIter;
                }
            }
            (void)kCallbackZ;
            (void)kBatchZ;
            (void)kUsePreloadZ;
        }
    }

private:
    // Finish this V tile's writes before the next tile can update the same private stripe.
    CHUNK_LOSS_DEVICE static void FenceDhStores()
    {
        if constexpr (kUseUnitFlag) {
            // Only FIX writes the stripe. Order its stores without stalling the next MMAD.
            AscendC::PipeBarrier<PIPE_FIX>();
        } else {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID7);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID7);
        }
    }

    template <bool kOverlapDz>
    CHUNK_LOSS_DEVICE static void ProcessPairedDh(CubeBuf& cubeBuf, const Params& params,
                                                  const AscendC::GlobalTensor<Element>& gmW,
                                                  const AscendC::GlobalTensor<Element>& gmDz,
                                                  const AscendC::GlobalTensor<float>& gmDhAcc, uint32_t actualM,
                                                  uint64_t dhBase, uint64_t dzCore, uint32_t firstTile, uint32_t ntStep,
                                                  uint32_t nTiles, uint32_t hTiles)
    {
        HandMmadH<Element, TileM, kTileH, 256, 64, kUseUnitFlag, true> blockH(cubeBuf);
        bool nextDzPosted = false;
        for (uint32_t nt = firstTile; nt < nTiles; nt += 2u * ntStep) {
            // The first store initializes the stripe. Later pairs add in local V order.
            if (nt == firstTile + 2u * ntStep) {
                AscendC::SetAtomicAdd<float>();
            }
            const bool paired = nt + ntStep < nTiles;
            const uint32_t n0 = nt * kTileN;
            const uint32_t n1 = paired ? (nt + ntStep) * kTileN : n0;
            const uint32_t k0 = detail::MinU(kTileN, params.v - n0);
            const uint32_t k1 = detail::MinU(kTileN, params.v - n1);
            const uint64_t w0 = static_cast<uint64_t>(n0) * params.h;
            const uint64_t w1 = static_cast<uint64_t>(n1) * params.h;
            const uint32_t nextNt = nt + 2u * ntStep;
            const bool nextPair = nextNt < nTiles;
            const uint32_t nNextPair = nextPair ? nextNt * kTileN : n0;
            const uint32_t kNextPair = detail::MinU(kTileN, params.v - nNextPair);
            const uint64_t wNextPair = static_cast<uint64_t>(nNextPair) * params.h;
            const uint64_t dz1 = dzCore + static_cast<uint64_t>(kTileM) * kTileN;

            const bool dzAlreadyPosted = nextDzPosted;
            nextDzPosted = false;
            if (!dzAlreadyPosted) {
                SetRemat(0);
            }
            if (!blockH.HasPrefetchedB()) {
                blockH.PrefetchB(gmW[w0], kTileH, k0, params.h);
            }
            WaitAivFreeP2(0);
            if (paired && !dzAlreadyPosted) {
                SetRemat(1);
                SetTempReady();
            }
            for (uint32_t ht = 0; ht < hTiles; ++ht) {
                const uint32_t h0 = ht * kTileH;
                const uint32_t actualH = detail::MinU(kTileH, params.h - h0);
                const bool nextH = ht + 1u < hTiles;
                const uint32_t hNext = nextH ? h0 + kTileH : h0;
                const uint32_t actualHNext = detail::MinU(kTileH, params.h - hNext);
                // Keep both dZ tiles in L1 across H tiles and write one FP32 result per H tile.
                blockH.Compute(gmDz[dzCore], gmW[w0 + h0], gmDhAcc[dhBase + h0], actualM, actualH, k0, kTileN, params.h,
                               params.h, ht == 0u, paired ? gmW[w1 + h0] : gmW[w0 + hNext],
                               paired ? actualH : actualHNext, paired ? k1 : k0, paired || nextH, false, !paired);
                if (paired) {
                    if (ht == 0u) {
                        WaitAivFreeP2(1);
                    }
                    blockH.Compute(gmDz[dz1], gmW[w1 + h0], gmDhAcc[dhBase + h0], actualM, actualH, k1, kTileN,
                                   params.h, params.h, ht == 0u, nextH ? gmW[w0 + hNext] : gmW[wNextPair],
                                   nextH ? actualHNext : kTileH, nextH ? k0 : kNextPair, nextH || nextPair, true);
                    if (kOverlapDz && ht == 0u && nextPair) {
                        // Once both operands are in L1, the vector core can refill their GM slots.
                        SetRemat(0);
                        SetTempReady();
                        if (nextNt + ntStep < nTiles) {
                            SetRemat(1);
                            SetTempReady();
                        }
                        nextDzPosted = true;
                    }
                }
            }
            if (nextPair) {
                FenceDhStores();
            }
            if (!nextDzPosted) {
                SetTempReady();
            }
        }
        AscendC::SetAtomicNone();
    }
};

} // namespace NsChunkLoss

#endif
