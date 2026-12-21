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
 * \file chunk_loss_kernel_arch35.h
 * \brief Ascend950 ChunkLoss kernel.
 *
 * Pass 1 computes logits and online softmax statistics. Pass 2 computes dZ and dH.
 */
#ifndef CHUNKLOSS_KERNEL_ARCH35_H_
#define CHUNKLOSS_KERNEL_ARCH35_H_

#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#include <cstdint>
#include "kernel_operator.h"
#include "chunk_loss_common_arch35.h"
#include "cube_op.h"
#include "vector_api/copy_z_dz.h"
#include "vector_api/vf_online_lse.h"
#include "vector_api/vf_build_dz.h"
#include "vector_api/vf_accum_dh.h"

namespace NsChunkLoss {

template <class Element, uint32_t TileM = kTileMDefault, bool kL0cToUb = false>
class KernelChunkLoss {
public:
    static constexpr uint32_t kHalfM = TileM / 2;
    static constexpr bool kUseL0cToUb = kL0cToUb;
    static constexpr uint32_t kUbLogitStageBytes = kHalfM * kTileN * static_cast<uint32_t>(sizeof(float));
    static constexpr uint32_t kUbLogitBytes = kStages * kUbLogitStageBytes;
    static constexpr uint32_t kTileHPass2 = kTileH;

    CHUNKLOSS_DEVICE static bool UseBatchedDh(uint32_t nSplit, const Params& p)
    {
        const bool privateLargeV = kUseL0cToUb && p.v >= 65536u && p.h % kTileHPass2 == 0u;
        return p.v % kTileN == 0u && (nSplit > 1u || privateLargeV);
    }

    // Reserve half of each vocabulary tile's checkpoint for each AIV sub-block.
    CHUNKLOSS_DEVICE static uint64_t ExpLogitOffset(uint64_t zBase, uint32_t sub, uint32_t n0)
    {
        return (zBase / kTileN + static_cast<uint64_t>(n0 / kTileN) * TileM + sub * kHalfM) * kExpLogitRowBytes;
    }

    CHUNKLOSS_DEVICE static uint32_t SiblingCount(uint32_t core, uint32_t blocks, uint32_t mTiles, uint32_t nSplit,
                                                  uint32_t nTiles)
    {
        const uint32_t regularBlocks = mTiles * nSplit;
        const uint32_t extra = blocks > regularBlocks ? blocks - regularBlocks : 0u;
        return nSplit + (extra < mTiles && nTiles > nSplit && core % mTiles < extra ? 1u : 0u);
    }

    CHUNKLOSS_DEVICE static bool UseTailBalancedSplit(const Params& p, uint32_t blocks, uint32_t tiles)
    {
        // The partial M tile uses the general transfer path. Its per-V-tile
        // cost is higher here, so give it the two unassigned mixed blocks.
        return TileM == 112u && tiles == 3u && blocks == 32u && p.nSplit == 10u && p.m % TileM > 16u &&
               p.m % TileM <= TileM / 2u && p.v >= 65536u && p.v % kTileN == 0u && p.h % kTileH == 0u;
    }

    CHUNKLOSS_DEVICE static void AssignTailBalancedSplit(uint32_t core, uint32_t& tile, uint32_t& rank, uint32_t& count)
    {
        tile = core < 20u ? core / 10u : 2u;
        rank = core - tile * 10u;
        count = tile == 2u ? 12u : 10u;
    }

    static constexpr uint32_t kDirectDzBanks = 4u;
    static constexpr uint32_t kL1ABytes = TileM * kL1K * sizeof(Element);
    static constexpr uint32_t kL1BBytes = kTileN * kL1K * sizeof(Element);
    static constexpr uint32_t kSharedL1Bytes = kDirectDzBanks * kL1ABytes + 2u * kL1BBytes;

    CHUNKLOSS_DEVICE static bool UseDirectDz(const Params& p)
    {
        const bool full = TileM == 128u && p.m % TileM == 0u && p.m <= 512u && p.h >= 4096u;
        const bool tailBalanced = UseTailBalancedSplit(p, p.aicNum, 1u + (p.m - 1u) / TileM);
        return (full || tailBalanced) && p.nSplit > 1u && p.h % kTileH == 0u && p.v >= 65536u && p.v % kTileN == 0u;
    }

    CHUNKLOSS_DEVICE static uint16_t DzL1Ready(uint32_t bank)
    {
        const uint16_t ids[kDirectDzBanks] = {6u, 7u, 10u, 12u};
        return ids[bank];
    }

    CHUNKLOSS_DEVICE static uint16_t DzL1Free(uint32_t bank)
    {
        const uint16_t ids[kDirectDzBanks] = {8u, 9u, 11u, 13u};
        return ids[bank];
    }

    CHUNKLOSS_DEVICE static void StoreDzL1(AscendC::TBuf<AscendC::TPosition::A1>& l1,
                                           const AscendC::LocalTensor<Element>& dz, uint32_t bank, uint32_t rowBegin,
                                           uint32_t rows, uint32_t actualM)
    {
        constexpr uint32_t c0 = 32u / sizeof(Element);
        constexpr uint32_t groups = kTileN / c0;
        const uint32_t offset = bank * kL1ABytes + (bank < 2u ? 0u : 2u * kL1BBytes);
        auto dst = l1.template GetWithOffset<Element>(kL1ABytes / sizeof(Element), offset);
        const uint16_t dstGap = static_cast<uint16_t>(CeilAlignU(actualM, kCubeBlock) - rows);
        const AscendC::DataCopyParams planes{groups, static_cast<uint16_t>(rows), 1u, dstGap};
        AscendC::DataCopy(dst[rowBegin * c0], dz, planes);
    }

    // Use compensated summation for both local loss and the final reduction.
    CHUNKLOSS_DEVICE static void AddLoss(float value, float& sum, float& correction)
    {
        // TwoSum keeps the low bits even when the new term dominates the running sum.
        const float next = sum + value;
        const float high = next - sum;
        correction += (sum - (next - high)) + (value - high);
        sum = next;
    }

    CHUNKLOSS_DEVICE KernelChunkLoss() {}

    CHUNKLOSS_DEVICE void operator()(Params const& params)
    {
#ifdef __CCE_KT_TEST__
        if (g_coreType == AscendC::AIC) {
#else
        if constexpr (g_coreType == AscendC::AIC) {
#endif
            RunCube(params);
        } else {
            RunVector(params);
        }
    }

    CHUNKLOSS_DEVICE void RunCube(Params const& params)
    {
        AscendC::TPipe pipe;
        CubeOp<Element, TileM, kL0cToUb> cube;
        cube.Init(&pipe);
        const bool enable = UseDirectDz(params) && params.h % kL1K == 0u && params.h >= 4096u && params.m % TileM == 0u;
        cube.SetReuseL0A(enable, enable);

        const bool directDz = UseDirectDz(params);
        uint32_t nSplit = params.nSplit < 1u ? 1u : params.nSplit;
        uint32_t mTiles = (params.m / TileM + (params.m % TileM != 0u));
        if (mTiles == 0) {
            mTiles = 1;
        }
        uint32_t nTiles = (params.v / kTileN + (params.v % kTileN != 0u));
        uint32_t hTiles = (params.h / kTileHPass2 + (params.h % kTileHPass2 != 0u));
        const uint64_t dhWorkspaceStride = DhWorkspaceStride(params.h);
        const bool wideDh = dhWorkspaceStride > UINT32_MAX / sizeof(float);
        const uint32_t rowStride = wideDh ? kTileHPass2 : static_cast<uint32_t>(dhWorkspaceStride);

        AscendC::GlobalTensor<Element> gmX, gmW, gmDz;
        AscendC::GlobalTensor<float> gmLogit, gmDhAcc;
        constexpr uint32_t kElemBytes = static_cast<uint32_t>(sizeof(Element));
        gmX.SetGlobalBuffer((__gm__ Element*)params.hidden);
        gmW.SetGlobalBuffer((__gm__ Element*)params.weight);
        gmLogit.SetGlobalBuffer((__gm__ float*)params.workspace);
        gmDz.SetGlobalBuffer((__gm__ Element*)(params.workspace + DzBytesOffset(params.aicNum, params.h, params.v,
                                                                                kElemBytes, TileM, mTiles, nSplit)));
        gmDhAcc.SetGlobalBuffer((__gm__ float*)(params.workspace + FloatBaseBytes(params.aicNum, kElemBytes, TileM)) +
                                DhAccOffsetFloats(params.aicNum));

        // The AIC and AIV views of the L0C-to-UB buffer must use matching offsets.
        AscendC::TBuf<AscendC::TPosition::VECCALC> ubLogitBuf;
        AscendC::LocalTensor<float> ubLogit0;
        AscendC::LocalTensor<float> ubLogit1;
        if constexpr (kL0cToUb) {
            pipe.InitBuffer(ubLogitBuf, kUbSize);
            ubLogit0 = ubLogitBuf.GetWithOffset<float>(kHalfM * kTileN, 0);
            ubLogit1 = ubLogitBuf.GetWithOffset<float>(kHalfM * kTileN, kUbLogitStageBytes);
        }

        uint32_t core = AscendC::GetBlockIdx();
        const uint32_t blockNum = AscendC::GetBlockNum();
        uint32_t mtBegin = 0;
        uint32_t mtStep = 1;
        uint32_t ni = 0;
        uint32_t ntStep = 1;
        const bool tailBalanced = UseTailBalancedSplit(params, blockNum, mTiles);
        if (tailBalanced) {
            AssignTailBalancedSplit(core, mtBegin, ni, nSplit);
            mtStep = mTiles;
            ntStep = nSplit;
        } else if (nSplit > 1u) {
            nSplit = SiblingCount(core, blockNum, mTiles, nSplit, nTiles);
            if (core >= mTiles * nSplit) {
                cube.Fini();
                return;
            }
            mtBegin = core % mTiles;
            mtStep = mTiles;
            ni = core / mTiles;
            ntStep = nSplit;
        } else {
            mtBegin = core;
            mtStep = blockNum;
            ni = 0;
            ntStep = 1;
        }

        for (uint32_t mt = mtBegin; mt < mTiles; mt += mtStep) {
            uint32_t m0 = mt * TileM;
            uint32_t actualM = params.m - m0 >= TileM ? TileM : params.m - m0;
            // Each AIC writes to a private dH stripe.
            uint64_t dhBase = static_cast<uint64_t>(core) * TileM * dhWorkspaceStride;
            AscendC::GlobalTensor<Element> gmXRow = gmX[static_cast<uint64_t>(m0) * params.h];

            uint32_t tileIter = 0;
            for (uint32_t nt = ni; nt < nTiles; nt += ntStep) {
                VTail vts[2];
                uint32_t nVt = CollectVTails(nt, params.v, vts);
                for (uint32_t vi = 0; vi < nVt; ++vi) {
                    uint32_t stage = tileIter & 1u;
                    if (tileIter >= kStages) {
                        uint16_t freeFlag = stage == 0 ? kFlagAivFree0 : kFlagAivFree1;
                        if constexpr (kL0cToUb) {
                            AscendC::CrossCoreWaitFlag<kSyncModeL0cUb, PIPE_FIX>(freeFlag);
                            AscendC::CrossCoreWaitFlag<kSyncModeL0cUb, PIPE_FIX>(freeFlag + kFlagIdMax);
                        } else {
                            AscendC::CrossCoreWaitFlag(freeFlag);
                        }
                    }
                    VTail vt = vts[vi];
                    uint64_t slot = (static_cast<uint64_t>(core) * kStages + stage) * TileM * kTileN;
                    bool hasNext = (vi + 1u < nVt) || (nt + ntStep < nTiles);
                    VTail vtNext = vt;
                    if (vi + 1u < nVt) {
                        vtNext = vts[vi + 1u];
                    } else if (nt + ntStep < nTiles) {
                        VTail nxt[2];
                        CollectVTails(nt + ntStep, params.v, nxt);
                        vtNext = nxt[0];
                    }
                    if constexpr (kL0cToUb) {
                        cube.SetUbDst(stage == 0 ? ubLogit0 : ubLogit1, kTileN);
                    }
                    cube.MatmulZW(gmXRow, gmW, gmLogit[slot], actualM, vt.nCube, params.h, vt.n0Cube, vtNext.n0Cube,
                                  vtNext.nCube, /*isFirst=*/(tileIter == 0), hasNext);
                    if constexpr (kL0cToUb) {
                        AscendC::CrossCoreSetFlag<kSyncModeL0cUb, PIPE_FIX>(kFlagAicDone);
                        AscendC::CrossCoreSetFlag<kSyncModeL0cUb, PIPE_FIX>(kFlagAicDone + kFlagIdMax);
                    } else {
                        AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kFlagAicDone);
                    }
                    ++tileIter;
                }
            }
            uint32_t pending = tileIter < kStages ? tileIter : kStages;
            for (uint32_t i = 0; i < pending; ++i) {
                uint32_t stage = (tileIter - pending + i) & 1u;
                uint16_t freeFlag = stage == 0 ? kFlagAivFree0 : kFlagAivFree1;
                if constexpr (kL0cToUb) {
                    AscendC::CrossCoreWaitFlag<kSyncModeL0cUb, PIPE_FIX>(freeFlag);
                    AscendC::CrossCoreWaitFlag<kSyncModeL0cUb, PIPE_FIX>(freeFlag + kFlagIdMax);
                } else {
                    AscendC::CrossCoreWaitFlag(freeFlag);
                }
            }
            if constexpr (kL0cToUb) {
                cube.ResetForPass2();
            }
            // The Fixpipe-to-M fence keeps FP32 accumulation order fixed.
            cube.SetPass2Fence(true);
            // Vector dH needs no Cube handshake in Pass 2.
            const bool useVecDh = NsChunkLoss::UseVecDh(params.m, params.h, params.v, nSplit);
            if (!useVecDh) {
                uint64_t dzCore = static_cast<uint64_t>(core) * kDzBanks * TileM * kTileN;
                tileIter = 0;
                const bool packedDh = wideDh || params.h % kTileHPass2 == 0u;
                const uint32_t dhStride = packedDh ? kTileHPass2 : rowStride;
                if (UseBatchedDh(nSplit, params)) {
                    // Fold consecutive local V tiles in L0C and write one FP32 result per H tile.
                    // Each core writes only its own stripe, with fixed batch and V ordering.
                    const bool releaseEarly = hTiles >= 16u || (params.v >= 65536u && params.h % kTileHPass2 == 0u);
                    const uint32_t batchLimit = (releaseEarly && !directDz) ? 4u : 2u;
                    const uint32_t hStart = releaseEarly ? ni % hTiles : 0u;
                    const uint32_t localTiles = CeilDivU(nTiles - ni, ntStep);
                    const uint32_t firstH = hStart * kTileHPass2;
                    const uint32_t firstHSize = params.h - firstH < kTileHPass2 ? params.h - firstH : kTileHPass2;
                    cube.PreloadDhWeight(gmW, ni * kTileN, firstH, firstHSize, params.h);
                    for (uint32_t first = 0; first < localTiles; first += batchLimit) {
                        const uint32_t left = localTiles - first;
                        const uint32_t batch = left < batchLimit ? left : batchLimit;
                        const uint32_t firstN = (ni + first * ntStep) * kTileN;
                        const bool moreBatches = first + batch < localTiles;
                        const uint32_t nextBatchN = firstN + batch * ntStep * kTileN;
                        for (uint32_t i = 0; i < batch; ++i) {
                            if (directDz) {
                                const uint16_t ready = DzL1Ready((first + i) % kDirectDzBanks);
                                AscendC::CrossCoreWaitFlag<kSyncModeL0cUb, PIPE_MTE1>(ready);
                                AscendC::CrossCoreWaitFlag<kSyncModeL0cUb, PIPE_MTE1>(ready + kFlagIdMax);
                            } else {
                                const uint32_t bank = (first + i) % kDzBanks;
                                const uint64_t slot = dzCore + static_cast<uint64_t>(bank) * TileM * kTileN;
                                AscendC::CrossCoreWaitFlag(FlagAivFree(bank));
                                cube.LoadDhBatchA(gmDz[slot], actualM, i, releaseEarly ? FlagDzConsumed(bank) : 0u);
                            }
                        }
                        if (first > 0u) {
                            AscendC::SetAtomicAdd<float>();
                        }
                        for (uint32_t ht = 0; ht < hTiles; ++ht) {
                            const uint32_t hRotated = hStart + ht;
                            const uint32_t hIndex = hRotated < hTiles ? hRotated : hRotated - hTiles;
                            const uint32_t h0 = hIndex * kTileHPass2;
                            const uint32_t actualH = params.h - h0 < kTileHPass2 ? params.h - h0 : kTileHPass2;
                            const uint32_t hNext = hIndex + 1u == hTiles ? 0u : h0 + kTileHPass2;
                            const uint32_t actualHNext = params.h - hNext < kTileHPass2 ? params.h - hNext :
                                                                                          kTileHPass2;
                            for (uint32_t i = 0; i < batch; ++i) {
                                const bool last = i + 1u == batch;
                                const uint32_t n0 = firstN + i * ntStep * kTileN;
                                if (i > 0u && params.v < 65536u) {
                                    AscendC::PipeBarrier<PIPE_M>();
                                }
                                cube.template MatmulDHOnce<true>(
                                    gmDz, gmW, gmDhAcc[dhBase + (packedDh ? static_cast<uint64_t>(h0) * TileM : h0)],
                                    actualM, kTileN, actualH, h0, n0, params.h, i == 0u, last, false,
                                    !last || ht + 1u < hTiles || moreBatches, last ? actualHNext : actualH,
                                    last ? hNext : h0, directDz ? (first + i) % kDirectDzBanks : i,
                                    !last ? n0 + ntStep * kTileN : (ht + 1u < hTiles ? firstN : nextBatchN), dhStride);
                            }
                        }
                        for (uint32_t i = 0; i < batch; ++i) {
                            if (directDz) {
                                const uint16_t free = DzL1Free((first + i) % kDirectDzBanks);
                                AscendC::CrossCoreSetFlag<kSyncModeL0cUb, PIPE_MTE1>(free);
                                AscendC::CrossCoreSetFlag<kSyncModeL0cUb, PIPE_MTE1>(free + kFlagIdMax);
                            } else {
                                if (!releaseEarly) {
                                    AscendC::CrossCoreSetFlag<2, PIPE_FIX>(FlagDzConsumed((first + i) % kDzBanks));
                                }
                                cube.ReleaseDhBatchA(i);
                            }
                        }
                        if (first > 0u) {
                            AscendC::SetAtomicNone();
                        }
                    }
                    if (releaseEarly) {
                        AscendC::CrossCoreSetFlag<2, PIPE_FIX>(kFlagDhDone);
                    }
                    if constexpr (kL0cToUb) {
                        if (nSplit == 1u && mt + mtStep < mTiles) {
                            // The next M tile reuses UB after both AIV writebacks.
                            AscendC::CrossCoreWaitFlag<kSyncModeL0cUb, PIPE_FIX>(kFlagDhDone);
                            AscendC::CrossCoreWaitFlag<kSyncModeL0cUb, PIPE_FIX>(kFlagDhDone + kFlagIdMax);
                        }
                    }
                    continue;
                }
                for (uint32_t nt = ni; nt < nTiles; nt += ntStep) {
                    VTail vts[2];
                    uint32_t nVt = CollectVTails(nt, params.v, vts);
                    for (uint32_t vi = 0; vi < nVt; ++vi) {
                        VTail vt = vts[vi];
                        uint32_t bank = tileIter % kDzBanks;
                        uint64_t dzSlot = dzCore + static_cast<uint64_t>(bank) * TileM * kTileN;
                        AscendC::CrossCoreWaitFlag(FlagAivFree(bank));
                        const bool useAtomic = tileIter > 0u;
                        if (useAtomic) {
                            AscendC::SetAtomicAdd<float>();
                        }
                        for (uint32_t ht = 0; ht < hTiles; ++ht) {
                            uint32_t h0 = ht * kTileHPass2;
                            uint32_t actualH = params.h - h0 >= kTileHPass2 ? kTileHPass2 : params.h - h0;
                            const bool loadA = (ht == 0u);
                            const bool hasNextH = (ht + 1u < hTiles);
                            uint32_t h0Next = 0u;
                            uint32_t actualHNext = 0u;
                            if (hasNextH) {
                                h0Next = (ht + 1u) * kTileHPass2;
                                actualHNext = params.h - h0Next >= kTileHPass2 ? kTileHPass2 : params.h - h0Next;
                            }
                            cube.MatmulDH(gmDz[dzSlot], gmW,
                                          gmDhAcc[dhBase + (wideDh ? static_cast<uint64_t>(h0) * TileM : h0)], actualM,
                                          vt.nCube, actualH, h0, vt.n0Cube, params.h, loadA, hasNextH, actualHNext,
                                          h0Next, rowStride);
                        }
                        AscendC::CrossCoreSetFlag<2, PIPE_FIX>(FlagDzConsumed(bank));
                        if (useAtomic) {
                            AscendC::SetAtomicNone();
                        }
                        cube.ReleaseDhA();
                        ++tileIter;
                    }
                }
            }
            if constexpr (kL0cToUb) {
                if (nSplit == 1u && mt + mtStep < mTiles) {
                    // The current AIV writeback still uses the UB banks for the next M tile.
                    AscendC::CrossCoreWaitFlag<kSyncModeL0cUb, PIPE_FIX>(kFlagDhDone);
                    AscendC::CrossCoreWaitFlag<kSyncModeL0cUb, PIPE_FIX>(kFlagDhDone + kFlagIdMax);
                }
            }
        }
        cube.Fini();
    }

    // With one partial V tile, loss is sensitive to rounding of the leading
    // and target logits. Use idle pass-2 storage for the dot products.
    static constexpr uint32_t kDotWidth = 4096u;
    static constexpr uint32_t kDotFloats = 4u * kDotWidth + 16u + kHalfM * 8u;

    CHUNKLOSS_DEVICE void RefineLongDots(const Params& params, AscendC::LocalTensor<float> logits,
                                         AscendC::LocalTensor<float> work, uint32_t first, uint32_t rows,
                                         const int64_t* labels, const bool* valid)
    {
        constexpr uint32_t width = kDotWidth;
        AscendC::GlobalTensor<Element> x, w;
        x.SetGlobalBuffer((__gm__ Element*)params.hidden);
        w.SetGlobalBuffer((__gm__ Element*)params.weight);
        auto xLow = work.template ReinterpretCast<Element>();
        auto wLow = xLow[width];
        auto a = work[width];
        auto b = work[2 * width];
        auto tmp = work[3 * width];
        auto partial = work[4 * width];
        // Each reduction returns the maximum and its lane index for 64 columns.
        auto peaks = work[4 * width + 16];
        auto lanes = peaks.template ReinterpretCast<uint32_t>();
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t start = 0; start < rows; start += 32u) {
            const uint32_t count = rows - start > 32u ? 32u : rows - start;
            AscendC::WholeReduceMax(peaks[start * 8u], logits[start * kTileN], static_cast<uint64_t>(kDataPerRepeat),
                                    count * 4u, 1, 1, 8);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        for (uint32_t r = 0; r < rows; ++r) {
            uint32_t best = r * 8u;
            for (uint32_t group = 1u; group * kDataPerRepeat < params.v; ++group) {
                uint32_t pos = r * 8u + group * 2u;
                if (peaks.GetValue(pos) > peaks.GetValue(best)) {
                    best = pos;
                }
            }
            // Refine the target once, and group maxima close enough to affect
            // the normalizer. For very long K keep the work bounded to two dots.
            const float peak = peaks.GetValue(best);
            const uint32_t groups = (params.v + kDataPerRepeat - 1u) / kDataPerRepeat;
            for (uint32_t term = 0; term <= groups; ++term) {
                uint32_t col;
                if (term == groups) {
                    if (!valid[r]) {
                        continue;
                    }
                    col = static_cast<uint32_t>(labels[r]);
                } else {
                    const uint32_t pos = r * 8u + term * 2u;
                    if (pos != best && (params.h > width || peaks.GetValue(pos) < peak - 8.0f)) {
                        continue;
                    }
                    col = term * kDataPerRepeat + lanes.GetValue(pos + 1u);
                    if (valid[r] && labels[r] == col) {
                        continue;
                    }
                }
                if (col >= params.v) {
                    continue;
                }
                float dot = 0.0f;
                float correction = 0.0f;
                for (uint64_t k = 0; k < params.h; k += width) {
                    uint32_t n = params.h - k < width ? static_cast<uint32_t>(params.h - k) : width;
                    AscendC::DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(Element)), 0, 0, 0};
                    AscendC::DataCopyPadExtParams<Element> pad{false, 0, 0, static_cast<Element>(0)};
                    AscendC::DataCopyPad(xLow, x[static_cast<uint64_t>(first + r) * params.h + k], copy, pad);
                    AscendC::DataCopyPad(wLow, w[static_cast<uint64_t>(col) * params.h + k], copy, pad);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    AscendC::Cast(a, xLow, AscendC::RoundMode::CAST_NONE, n);
                    AscendC::Cast(b, wLow, AscendC::RoundMode::CAST_NONE, n);
                    AscendC::Mul(a, a, b, n);
                    // Split products on a shared grid. The rounded high parts
                    // can be summed exactly for at most 4096 lanes, and the
                    // low parts retain cancellation in the original products.
                    AscendC::Abs(b, a, n);
                    AscendC::ReduceMax(partial, b, tmp, n, false);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                    const float bound = partial.GetValue(0);
                    const float shift = bound < 1.0e34f ? bound * static_cast<float>(4u * width) : 0.0f;
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                    AscendC::Adds(b, a, shift, n);
                    AscendC::Adds(b, b, -shift, n);
                    AscendC::Sub(a, a, b, n);
                    AscendC::ReduceSum(partial, b, tmp, n);
                    AscendC::ReduceSum(partial[8], a, tmp, n);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                    AddLoss(partial.GetValue(0), dot, correction);
                    AddLoss(partial.GetValue(8), dot, correction);
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
                }
                logits.SetValue(r * kTileN + col, dot + correction);
            }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    CHUNKLOSS_DEVICE void RunVector(Params const& params)
    {
        uint32_t sub = AscendC::GetSubBlockIdx();
        uint32_t core = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();

        // Match the AIC Fixpipe offsets when laying out the AIV buffer.
        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
        pipe.InitBuffer(ubBuf, kUbSize);
        AscendC::TBuf<AscendC::TPosition::A1> dzL1;
        if (UseDirectDz(params)) {
            pipe.InitBuffer(dzL1, kSharedL1Bytes);
        }

        // Pass2 RMW/cast reuses logits/dzUb; size to max(N, H tile).
        constexpr uint32_t kTileWide = kTileHPass2 > kTileN ? kTileHPass2 : kTileN;
        constexpr uint32_t kLogitRegion = kUseL0cToUb ? kUbLogitBytes :
                                                        (kHalfM * kTileWide * static_cast<uint32_t>(sizeof(float)));
        constexpr uint32_t kOffMax = kLogitRegion;
        constexpr uint32_t kMaxBytes = (kHalfM * kTileN / kDataPerRepeat) * 2u * sizeof(float);
        constexpr uint32_t kOffSum = kOffMax + kMaxBytes;
        constexpr uint32_t kOffBrcb = kOffSum + kMaxBytes;
        constexpr uint32_t kBrcbOneBytes = kHalfM * 8u * sizeof(float);
        constexpr uint32_t kBrcbBytes = kBrcbOneBytes * 2u;
        constexpr uint32_t kOffPreMax = kOffBrcb + kBrcbBytes;
        constexpr uint32_t kOffPreSum = kOffPreMax + kHalfM * sizeof(float);
        constexpr uint32_t kOffKeep = kOffPreSum + kHalfM * sizeof(float);
        constexpr uint32_t kOffScratch = kOffKeep + kHalfM * sizeof(float);
        constexpr uint32_t kOffDz = kOffScratch + 32u * sizeof(float);
        constexpr uint32_t kDzBytes = kHalfM * kTileWide * static_cast<uint32_t>(sizeof(Element));
        // dH reduction reuses the second dZ slot after the final dZ copy drains.
        constexpr uint32_t kOffDz1 = kOffDz + kDzBytes;
        constexpr uint32_t kOffDhTmp = kOffDz1;
        constexpr uint32_t kDhTmpBytes = kUseL0cToUb ? 0u :
                                                       (kHalfM * kTileHPass2 * static_cast<uint32_t>(sizeof(float)));
        constexpr uint32_t kUbTail = kUseL0cToUb ? kDzBytes : (kDhTmpBytes > kDzBytes ? kDhTmpBytes : kDzBytes);
        static_assert(kOffDz1 + kUbTail <= kUbSize, "AIV ub map OOB");

        AscendC::LocalTensor<float> logits = ubBuf.GetWithOffset<float>(kHalfM * kTileWide, 0);
        auto maxTensor = ubBuf.GetWithOffset<float>(kMaxBytes / sizeof(float), kOffMax);
        auto sumTensor = ubBuf.GetWithOffset<float>(kMaxBytes / sizeof(float), kOffSum);
        auto brcbMax = ubBuf.GetWithOffset<float>(kBrcbOneBytes / sizeof(float), kOffBrcb);
        auto brcbScale = ubBuf.GetWithOffset<float>(kBrcbOneBytes / sizeof(float), kOffBrcb + kBrcbOneBytes);
        auto preMax = ubBuf.GetWithOffset<float>(kHalfM, kOffPreMax);
        auto preSum = ubBuf.GetWithOffset<float>(kHalfM, kOffPreSum);
        auto keepMax = ubBuf.GetWithOffset<float>(kHalfM, kOffKeep);
        auto scratch = ubBuf.GetWithOffset<float>(32, kOffScratch);
        // The online exponent tile reuses both dZ slots during Pass1.
        static_assert(2u * kDzBytes >= kHalfM * kTileN * sizeof(float), "Online LSE scratch exceeds dZ slots");
        // Before exponentiation the tail of UB is free, including the pass-2 dZ and dH slots.
        static_assert(kOffDz + kDotFloats * sizeof(float) <= kUbSize, "Dot scratch exceeds UB");
        auto dotWork = ubBuf.GetWithOffset<float>(kDotFloats, kOffDz);
        auto expLogits = ubBuf.GetWithOffset<float>(kHalfM * kTileN, kOffDz);
        auto dzUb = ubBuf.GetWithOffset<Element>(kHalfM * kTileWide, kOffDz);
        auto dzUb1 = ubBuf.GetWithOffset<Element>(kHalfM * kTileWide, kOffDz1);
        auto dhTmp = kUseL0cToUb ? ubBuf.GetWithOffset<float>(kHalfM * kTileHPass2, kUbLogitStageBytes) :
                                   ubBuf.GetWithOffset<float>(kHalfM * kTileHPass2, kOffDhTmp);

        AscendC::GlobalTensor<float> gmLogit;
        AscendC::GlobalTensor<float> gmZf;
        AscendC::GlobalTensor<uint8_t> gmExp;
        AscendC::GlobalTensor<Element> gmDz;
        AscendC::GlobalTensor<float> gmDhAcc;
        AscendC::GlobalTensor<float> gmState;
        AscendC::GlobalTensor<int64_t> gmLabel;
        AscendC::GlobalTensor<float> gmPartial;
        AscendC::GlobalTensor<float> gmLoss;
        AscendC::GlobalTensor<float> gmMaxOut;
        AscendC::GlobalTensor<float> gmSumOut;
        AscendC::GlobalTensor<Element> gmDH;
        AscendC::GlobalTensor<Element> gmW;
        constexpr uint32_t kElemBytes = static_cast<uint32_t>(sizeof(Element));
        const bool directDz = UseDirectDz(params);
        uint32_t nSplit = params.nSplit < 1u ? 1u : params.nSplit;
        uint32_t mTiles = (params.m / TileM + (params.m % TileM != 0u));
        if (mTiles == 0) {
            mTiles = 1;
        }
        uint64_t floatBase = FloatBaseBytes(params.aicNum, kElemBytes, TileM);
        gmLogit.SetGlobalBuffer((__gm__ float*)params.workspace);
        uint64_t zOff = ZFullBytesOffset(params.aicNum, params.h, kElemBytes, TileM, mTiles, nSplit);
        // Both views start at the same checkpoint workspace offset.
        gmZf.SetGlobalBuffer((__gm__ float*)(params.workspace + zOff));
        gmExp.SetGlobalBuffer((__gm__ uint8_t*)(params.workspace + zOff));
        const bool cacheExp = NsChunkLoss::UseExpLogits(params.v);
        // Keep small checkpoints cacheable. Larger checkpoints can displace Cube weights.
        constexpr uint64_t kCacheableCheckpointElements = 16ull * 1024u * 1024u;
        if (cacheExp && static_cast<uint64_t>(params.m) * params.v > kCacheableCheckpointElements) {
            gmExp.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        gmDz.SetGlobalBuffer((__gm__ Element*)(params.workspace + DzBytesOffset(params.aicNum, params.h, params.v,
                                                                                kElemBytes, TileM, mTiles, nSplit)));
        gmDhAcc.SetGlobalBuffer((__gm__ float*)(params.workspace + floatBase) + DhAccOffsetFloats(params.aicNum));
        gmLabel.SetGlobalBuffer((__gm__ int64_t*)params.labels);
        gmPartial.SetGlobalBuffer((__gm__ float*)(params.workspace + floatBase) +
                                  PartialOffsetFloats(params.aicNum, params.h, TileM, mTiles, nSplit));
        gmState.SetGlobalBuffer((__gm__ float*)(params.workspace + floatBase) +
                                StatePartialOffsetFloats(params.aicNum, params.h, TileM, mTiles, nSplit));
        gmLoss.SetGlobalBuffer((__gm__ float*)params.loss);
        gmMaxOut.SetGlobalBuffer((__gm__ float*)params.maxOut);
        gmSumOut.SetGlobalBuffer((__gm__ float*)params.sumOut);
        gmDH.SetGlobalBuffer((__gm__ Element*)params.dH);
        gmW.SetGlobalBuffer((__gm__ Element*)params.weight);

        uint32_t nTiles = (params.v / kTileN + (params.v % kTileN != 0u));
        uint32_t hTiles = (params.h / kTileHPass2 + (params.h % kTileHPass2 != 0u));
        const uint64_t dhWorkspaceStride = DhWorkspaceStride(params.h);
        const bool wideDh = dhWorkspaceStride > UINT32_MAX / sizeof(float);
        const uint32_t rowStride = wideDh ? kTileHPass2 : static_cast<uint32_t>(dhWorkspaceStride);
        const bool useVecDh = NsChunkLoss::UseVecDh(params.m, params.h, params.v, nSplit);
        float alphaScale = params.alpha;
        // Cube scales dZ before its low-precision cast to preserve small probabilities.
        float dzScale = 1.0f;
        if (!useVecDh) {
            // A binary scale preserves rounding at normal FP16/BF16 magnitudes.
            constexpr uint32_t kDzScaleLimit = 32768u;
            uint32_t scale = 1u;
            while (scale < params.v && scale < kDzScaleLimit) {
                scale *= 2u;
            }
            dzScale = static_cast<float>(scale);
            // Apply the mantissa of alpha before casting dZ so the Cube sees
            // the same relative rounding as alpha * (softmax - one_hot).
            // Retain a power-of-two headroom factor for small probabilities.
            if (alphaScale >= 1.0f / 32768.0f && alphaScale <= 1.0f) {
                float mantissa = alphaScale;
                while (mantissa <= 0.5f) {
                    mantissa *= 2.0f;
                }
                dzScale *= mantissa;
            }
        }
        float dhScale = alphaScale / dzScale;
        float acc = 0.0f;
        float accCorrection = 0.0f;

        const uint32_t blockNum = AscendC::GetBlockNum();
        uint32_t mtBegin = 0;
        uint32_t mtStep = 1;
        uint32_t ni = 0;
        uint32_t ntStep = 1;
        bool active = true;
        // Every block participates on this shape. The first barrier has
        // published LSE inputs and each dZ transfer signals its own AIC.
        const bool advanceDz = nSplit > 1u && params.v >= 32768u && params.v % kTileN == 0u &&
                               (UseTailBalancedSplit(params, blockNum, mTiles) || blockNum == mTiles * nSplit);

        const bool tailBalanced = UseTailBalancedSplit(params, blockNum, mTiles);
        if (tailBalanced) {
            AssignTailBalancedSplit(core, mtBegin, ni, nSplit);
            mtStep = mTiles;
            ntStep = nSplit;
        } else if (nSplit > 1u) {
            nSplit = SiblingCount(core, blockNum, mTiles, nSplit, nTiles);
            if (core >= mTiles * nSplit) {
                active = false;
            } else {
                mtBegin = core % mTiles;
                mtStep = mTiles;
                ni = core / mTiles;
                ntStep = nSplit;
            }
        } else {
            mtBegin = core;
            mtStep = blockNum;
            ni = 0;
            ntStep = 1;
        }

        if (active) {
            for (uint32_t mt = mtBegin; mt < mTiles; mt += mtStep) {
                const uint32_t siblingFirst = tailBalanced ? mt * 10u : mt;
                const uint32_t siblingStride = tailBalanced ? 1u : mTiles;
                uint32_t m0 = mt * TileM;
                uint32_t actualM = params.m - m0 >= TileM ? TileM : params.m - m0;
                // L0C→UB SPLIT_M delivers CeilDiv(M,2) rows per AIV (HW); GM path keeps floor half.
                uint32_t half = kUseL0cToUb ? ((actualM + 1u) / 2u) : (actualM / 2u);
                uint32_t rowBegin = sub == 0 ? 0 : half;
                uint32_t rows = sub == 0 ? half : (actualM > half ? actualM - half : 0u);

                bool valid[kHalfM];
                bool got[kHalfM];
                float tgt[kHalfM];
                int64_t lab[kHalfM];
                for (uint32_t i = 0; i < kHalfM; ++i) {
                    valid[i] = false;
                    got[i] = false;
                    tgt[i] = 0.0f;
                    lab[i] = params.ignoreIndex;
                }
                if (rows > 0) {
                    AscendC::Duplicate(preMax.template ReinterpretCast<int32_t>(), kNegInfBits, rows);
                    AscendC::Duplicate(preSum, 0.0f, rows);
                    AscendC::Duplicate(brcbScale, 0.0f, rows);
                    for (uint32_t i = 0; i < rows; ++i) {
                        lab[i] = gmLabel.GetValue(m0 + rowBegin + i);
                        valid[i] = lab[i] != params.ignoreIndex && lab[i] >= 0 &&
                                   lab[i] < static_cast<int64_t>(params.v);
                    }
                }

                const uint64_t zVPad = NsChunkLoss::ZFullVPad(params.v);
                uint64_t zBase = (nSplit > 1u) ? static_cast<uint64_t>(mt) * TileM * zVPad :
                                                 static_cast<uint64_t>(core) * TileM * zVPad;
                uint32_t tileIter = 0;
                for (uint32_t nt = ni; nt < nTiles; nt += ntStep) {
                    VTail vts[2];
                    uint32_t nVt = CollectVTails(nt, params.v, vts);
                    for (uint32_t vi = 0; vi < nVt; ++vi) {
                        uint32_t stage = tileIter & 1u;
                        if constexpr (kUseL0cToUb) {
                            // Wait on the Vector pipe for the AIC Fixpipe write into UB.
                            AscendC::CrossCoreWaitFlag<kSyncModeL0cUb, PIPE_V>(kFlagAicDone);
                        } else {
                            AscendC::CrossCoreWaitFlag(kFlagAicDone);
                        }
                        VTail vt = vts[vi];
                        uint64_t slot = (static_cast<uint64_t>(core) * kStages + stage) * TileM * kTileN;
                        if (rows > 0) {
                            if (tileIter > 0u && !kUseL0cToUb) {
                                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                            }
                            if constexpr (kUseL0cToUb) {
                                logits = ubBuf.GetWithOffset<float>(kHalfM * kTileN, stage * kUbLogitStageBytes);
                                if (vt.nCube < kTileN) {
                                    NsChunkLoss::FillLogitsSuffix(logits, rows, vt.nCube, kPadLogit);
                                }
                            } else {
                                NsChunkLoss::CopyLogits(
                                    logits, gmLogit[slot + static_cast<uint64_t>(rowBegin) * kTileN], rows, vt.nCube);
                            }
                            if (params.h >= 128u && params.v < kTileN) {
                                RefineLongDots(params, logits, dotWork, m0 + rowBegin, rows, lab, valid);
                            }
                            NsChunkLoss::MaskPadLeftLogits(logits, rows, vt.padLeft);
                            if (!cacheExp) {
                                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                                if (vt.padLeft > 0u) {
                                    // Copy the overlapping tail through aligned UB scratch.
                                    const bool srcAligned = ((vt.padLeft * sizeof(float)) % 32u) == 0u;
                                    for (uint32_t r = 0; r < rows; ++r) {
                                        if (srcAligned) {
                                            uint32_t nCopy = ((vt.actualN + 7u) / 8u) * 8u;
                                            if (nCopy > 32u) {
                                                nCopy = 32u;
                                            }
                                            AscendC::Adds(scratch, logits[r * kTileN + vt.padLeft], 0.0f, nCopy);
                                        } else {
                                            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                                            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                                            for (uint32_t c = 0; c < vt.actualN; ++c) {
                                                scratch.SetValue(c, logits.GetValue(r * kTileN + vt.padLeft + c));
                                            }
                                            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                                            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                                        }
                                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                                        const uint64_t dst = NsChunkLoss::ZPackedAddr(zBase, TileM, rowBegin + r,
                                                                                      vt.n0);
                                        AscendC::DataCopyPad(
                                            gmZf[dst], scratch,
                                            {1, static_cast<uint32_t>(vt.actualN * sizeof(float)), 0, 0, 0});
                                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                                    }
                                } else {
                                    NsChunkLoss::StoreDzTile(gmZf, logits, zBase, rowBegin, rows, vt.n0, vt.actualN,
                                                             TileM, 0);
                                }
                                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                            }
                            int64_t nBegin = static_cast<int64_t>(vt.n0);
                            int64_t nCube0 = static_cast<int64_t>(vt.n0Cube);
                            bool targetReady = false;
                            for (uint32_t i = 0; i < rows; ++i) {
                                if (!valid[i] || got[i]) {
                                    continue;
                                }
                                int64_t y = lab[i];
                                if (y >= nBegin && y < nBegin + static_cast<int64_t>(vt.actualN)) {
                                    if (!targetReady) {
                                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                                        targetReady = true;
                                    }
                                    tgt[i] = logits.GetValue(i * kTileN + static_cast<uint32_t>(y - nCube0));
                                    got[i] = true;
                                }
                            }
                            NsChunkLoss::OnlineMax(logits, maxTensor, preMax, rows);
                            AscendC::Adds(keepMax, maxTensor, 0.0f, rows);
                            NsChunkLoss::OnlineSum(logits, expLogits, sumTensor, brcbMax, preMax, preSum, maxTensor,
                                                   rows, cacheExp, brcbScale);
                            AscendC::Adds(preMax, keepMax, 0.0f, rows);
                            AscendC::Adds(preSum, sumTensor, 0.0f, rows);
                            if (cacheExp) {
                                const uint64_t offset = ExpLogitOffset(zBase, sub, vt.n0);
                                NsChunkLoss::StoreExpLogits(gmExp, logits, keepMax, offset, rows, kUseL0cToUb);
                            }
                        }
                        uint16_t freeFlag = stage == 0 ? kFlagAivFree0 : kFlagAivFree1;
                        if constexpr (kUseL0cToUb) {
                            if (rows > 0u && cacheExp) {
                                // Release the UB slot on MTE3 after the checkpoint copy.
                                AscendC::CrossCoreSetFlag<kSyncModeL0cUb, PIPE_MTE3>(freeFlag);
                            } else {
                                if (rows > 0u) {
                                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                                }
                                AscendC::CrossCoreSetFlag<kSyncModeL0cUb, PIPE_V>(freeFlag);
                            }
                        } else {
                            AscendC::CrossCoreSetFlag<2, PIPE_MTE2>(freeFlag);
                        }
                        ++tileIter;
                    } // vi
                } // nt
                if (rows > 0 && tileIter > 0u && (!kUseL0cToUb || cacheExp)) {
                    if (kUseL0cToUb) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    }
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                }

                if (nSplit > 1u) {
                    if constexpr (kUseL0cToUb) {
                        logits = ubBuf.GetWithOffset<float>(kHalfM * kTileWide, 0);
                    }
                    if (rows > 0) {
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                        AscendC::DataCopyPad(gmState[static_cast<uint64_t>(core) * TileM + rowBegin], preMax,
                                             {1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0});
                        AscendC::DataCopyPad(gmState[static_cast<uint64_t>(blockNum) * TileM +
                                                     static_cast<uint64_t>(core) * TileM + rowBegin],
                                             preSum, {1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0});
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                    }
                    AscendC::SyncAll();
                    if (rows > 0) {
                        // Load sibling states in two strided copies and fold in fixed order.
                        auto siblingMax = logits;
                        auto siblingSum = logits[nSplit * kHalfM];
                        constexpr uint32_t kCopyAlign = 32u;
                        const uint32_t rowBytes = rows * sizeof(float);
                        const uint32_t paddedBytes = (rowBytes + kCopyAlign - 1u) / kCopyAlign * kCopyAlign;
                        const AscendC::DataCopyExtParams stateCopy{
                            static_cast<uint16_t>(nSplit), rowBytes,
                            (siblingStride * TileM - rows) * static_cast<uint32_t>(sizeof(float)),
                            (kHalfM * static_cast<uint32_t>(sizeof(float)) - paddedBytes) / kCopyAlign, 0};
                        const AscendC::DataCopyPadExtParams<float> statePad{false, 0, 0, 0.0f};
                        const uint64_t stateBase = static_cast<uint64_t>(siblingFirst) * TileM + rowBegin;
                        AscendC::DataCopyPad(siblingMax, gmState[stateBase], stateCopy, statePad);
                        AscendC::DataCopyPad(siblingSum, gmState[static_cast<uint64_t>(blockNum) * TileM + stateBase],
                                             stateCopy, statePad);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                        AscendC::Duplicate(preMax, kPadLogit, rows);
                        AscendC::Duplicate(preSum, 0.0f, rows);
                        AscendC::Duplicate(brcbScale, 0.0f, rows);
                        AscendC::PipeBarrier<PIPE_V>();
                        for (uint32_t c = 0; c < nSplit; ++c) {
                            AscendC::Max(preMax, preMax, siblingMax[c * kHalfM], rows);
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                        for (uint32_t c = 0; c < nSplit; ++c) {
                            const uint32_t offset = c * kHalfM;
                            AscendC::Sub(keepMax, siblingMax[offset], preMax, rows);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Exp(keepMax, keepMax, rows);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Mul(keepMax, keepMax, siblingSum[offset], rows);
                            AscendC::PipeBarrier<PIPE_V>();
                            // Kahan merge of the rescaled, per-core softmax sums.
                            AscendC::Sub(keepMax, keepMax, brcbScale, rows);
                            AscendC::Add(sumTensor, preSum, keepMax, rows);
                            AscendC::Sub(brcbScale, sumTensor, preSum, rows);
                            AscendC::Sub(brcbScale, brcbScale, keepMax, rows);
                            AscendC::Adds(preSum, sumTensor, 0.0f, rows);
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                    }
                }

                if (rows > 0) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    if (nSplit == 1u || ni == 0u) {
                        AscendC::DataCopyPad(gmMaxOut[m0 + rowBegin], preMax,
                                             {1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0});
                        AscendC::DataCopyPad(gmSumOut[m0 + rowBegin], preSum,
                                             {1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0});
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    if (!advanceDz) {
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                        for (uint32_t base = 0; base < rows; base += 8) {
                            uint32_t n = rows - base > 8 ? 8 : rows - base;
                            for (uint32_t i = 0; i < 8; ++i) {
                                scratch.SetValue(i, i < n ? preSum.GetValue(base + i) : 1.0f);
                            }
                            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                            AscendC::Ln(keepMax, scratch, 8);
                            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                            for (uint32_t i = 0; i < n; ++i) {
                                if (!valid[base + i] || !got[base + i]) {
                                    continue;
                                }
                                AddLoss(preMax.GetValue(base + i), acc, accCorrection);
                                AddLoss(-tgt[base + i], acc, accCorrection);
                                AddLoss(keepMax.GetValue(i), acc, accCorrection);
                            }
                        }
                    }
                }

                uint64_t dhBase = static_cast<uint64_t>(core) * TileM * dhWorkspaceStride;
                if (nSplit > 1u && !advanceDz) {
                    // Barrier only: each core writes a private stripe (no shared zero).
                    AscendC::SyncAll();
                }
                uint64_t dzCore = static_cast<uint64_t>(core) * kDzBanks * TileM * kTileN;
                uint32_t localTiles = 0;
                for (uint32_t nt = ni; nt < nTiles; nt += ntStep) {
                    VTail tmp[2];
                    localTiles += CollectVTails(nt, params.v, tmp);
                }
                auto brcbLabel = maxTensor.template ReinterpretCast<int32_t>();
                if (rows > 0) {
                    NsChunkLoss::PrepareDzScale(preMax, preSum, brcbMax, brcbScale, keepMax, valid, rows, dzScale);
                    if (cacheExp) {
                        auto labels = sumTensor.template ReinterpretCast<int32_t>();
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                        for (uint32_t r = 0; r < rows; ++r) {
                            labels.SetValue(r, valid[r] ? static_cast<int32_t>(lab[r]) : -1);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                        AscendC::Brcb(brcbLabel, labels, static_cast<uint8_t>((rows + 7u) / 8u), {1, 8});
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                }
                if (useVecDh) {
                    // Initialize the private dH stripe before the Vector accumulation.
                    if (rows > 0) {
                        for (uint32_t ht = 0; ht < hTiles; ++ht) {
                            uint32_t h0 = ht * kTileHPass2;
                            uint32_t actualH = params.h - h0 >= kTileHPass2 ? kTileHPass2 : params.h - h0;
                            const uint64_t tileBase = dhBase + (wideDh ? static_cast<uint64_t>(h0) * TileM : h0);
                            NsChunkLoss::ZeroDhTile(gmDhAcc, dhTmp, tileBase, rowBegin, rows, 0u, actualH, rowStride);
                        }
                        tileIter = 0;
                        for (uint32_t nt = ni; nt < nTiles; nt += ntStep) {
                            VTail vts[2];
                            uint32_t nVt = CollectVTails(nt, params.v, vts);
                            for (uint32_t vi = 0; vi < nVt; ++vi) {
                                VTail vt = vts[vi];
                                NsChunkLoss::LoadZAsLogits(logits, gmZf, zBase, rowBegin, rows, vt.n0Cube, vt.nCube,
                                                           TileM);
                                NsChunkLoss::MaskPadLeftLogits(logits, rows, vt.padLeft);
                                // Vector dH reads FP32 dZ from logits and uses dzUb for weight loads.
                                NsChunkLoss::BuildDz<Element>(logits, dzUb, brcbMax, brcbScale, valid, lab, rows,
                                                              vt.nCube, vt.n0Cube, dzScale, vt.padLeft, true);
                                for (uint32_t ht = 0; ht < hTiles; ++ht) {
                                    uint32_t h0 = ht * kTileHPass2;
                                    uint32_t actualH = params.h - h0 >= kTileHPass2 ? kTileHPass2 : params.h - h0;
                                    const uint64_t tileBase = dhBase +
                                                              (wideDh ? static_cast<uint64_t>(h0) * TileM : h0);
                                    NsChunkLoss::LoadDhTile(dhTmp, gmDhAcc, tileBase, rowBegin, rows, 0u, actualH,
                                                            rowStride);
                                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                                    NsChunkLoss::VecAccumDhTile<Element>(dhTmp, logits, dzUb, maxTensor, gmW, rows,
                                                                         vt.n0Cube, vt.nCube, h0, actualH, params.h);
                                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                                    NsChunkLoss::StoreDhTile(gmDhAcc, dhTmp, tileBase, rowBegin, rows, 0u, actualH,
                                                             rowStride);
                                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                                }
                                ++tileIter;
                            }
                        }
                    }
                } else {
                    // Prefetch only when the second logits slot is free from L1 transfer staging.
                    const bool preloadLogits = kUseL0cToUb && cacheExp && !directDz && params.m <= 2u * TileM;
                    tileIter = 0;
                    for (uint32_t nt = ni; nt < nTiles; nt += ntStep) {
                        VTail vts[2];
                        uint32_t nVt = CollectVTails(nt, params.v, vts);
                        for (uint32_t vi = 0; vi < nVt; ++vi) {
                            VTail vt = vts[vi];
                            uint32_t bank = tileIter % kDzBanks;
                            uint64_t dzSlot = dzCore + static_cast<uint64_t>(bank) * TileM * kTileN;
                            if (rows > 0) {
                                const uint32_t dzStage = tileIter & 1u;
                                auto dzCur = dzStage == 0u ? dzUb : dzUb1;
                                const AscendC::TEventID dzEv = dzStage == 0u ? EVENT_ID0 : EVENT_ID1;
                                if (tileIter >= 2u) {
                                    if (preloadLogits) {
                                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(dzEv);
                                    } else {
                                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(dzEv);
                                    }
                                }
                                if (preloadLogits) {
                                    auto current = ubBuf.GetWithOffset<float>(kHalfM * kTileN,
                                                                              dzStage * kUbLogitStageBytes);
                                    if (tileIter == 0u) {
                                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                                        const uint64_t offset = ExpLogitOffset(zBase, sub, vt.n0);
                                        NsChunkLoss::CopyExpLogits(current, gmExp, offset, rows, dzEv);
                                    }
                                    if (tileIter + 1u < localTiles) {
                                        const AscendC::TEventID nextEv = dzStage == 0u ? EVENT_ID1 : EVENT_ID0;
                                        if (tileIter > 0u) {
                                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(nextEv);
                                        }
                                        auto next = ubBuf.GetWithOffset<float>(kHalfM * kTileN,
                                                                               (1u - dzStage) * kUbLogitStageBytes);
                                        const uint64_t offset = ExpLogitOffset(zBase, sub, vt.n0 + ntStep * kTileN);
                                        NsChunkLoss::CopyExpLogits(next, gmExp, offset, rows, nextEv);
                                    }
                                    NsChunkLoss::DecodeExpDz(dzCur, current, brcbMax, brcbScale, brcbLabel, sumTensor,
                                                             vt.n0Cube, dzScale, rows, dzEv);
                                    if (tileIter + 2u < localTiles) {
                                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(dzEv);
                                    }
                                } else if (cacheExp) {
                                    const uint64_t offset = ExpLogitOffset(zBase, sub, vt.n0);
                                    NsChunkLoss::LoadExpDz(dzCur, logits, gmExp, brcbMax, brcbScale, brcbLabel,
                                                           sumTensor, offset, vt.n0Cube, dzScale, rows);
                                } else {
                                    NsChunkLoss::LoadZAsLogits(logits, gmZf, zBase, rowBegin, rows, vt.n0Cube, vt.nCube,
                                                               TileM);
                                    NsChunkLoss::MaskPadLeftLogits(logits, rows, vt.padLeft);
                                    NsChunkLoss::BuildDz<Element>(logits, dzCur, brcbMax, brcbScale, valid, lab, rows,
                                                                  vt.nCube, vt.n0Cube, dzScale, vt.padLeft, true);
                                }
                                constexpr uint32_t words = (kHalfM + 1u) * kTileN;
                                const uint32_t packOff = dzStage == 0u ?
                                                             kUbSize - words * sizeof(Element) :
                                                             (kUseL0cToUb ? kUbLogitStageBytes : kOffDz1 + kUbTail);
                                auto dzPacked = ubBuf.GetWithOffset<Element>(words, packOff);
                                if (directDz) {
                                    AscendC::PipeBarrier<PIPE_V>();
                                    NsChunkLoss::PackDzFractal((__ubuf__ uint16_t*)dzPacked.GetPhyAddr(),
                                                               (__ubuf__ uint16_t*)dzCur.GetPhyAddr(),
                                                               static_cast<uint16_t>(rows));
                                }
                                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(dzEv);
                                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(dzEv);
                                if (directDz) {
                                    const uint32_t l1Bank = tileIter % kDirectDzBanks;
                                    if (tileIter >= kDirectDzBanks) {
                                        AscendC::CrossCoreWaitFlag<kSyncModeL0cUb, PIPE_MTE3>(DzL1Free(l1Bank));
                                    }
                                    StoreDzL1(dzL1, dzPacked, l1Bank, rowBegin, rows, actualM);
                                    AscendC::CrossCoreSetFlag<kSyncModeL0cUb, PIPE_MTE3>(DzL1Ready(l1Bank));
                                } else {
                                    if (tileIter >= kDzBanks) {
                                        AscendC::CrossCoreWaitFlag(FlagDzConsumed(bank));
                                    }
                                    AscendC::DataCopyExtParams dzParams{static_cast<uint16_t>(rows),
                                                                        static_cast<uint32_t>(kTileN * sizeof(Element)),
                                                                        0, 0, 0};
                                    AscendC::DataCopyPad(gmDz[dzSlot + static_cast<uint64_t>(rowBegin) * kTileN], dzCur,
                                                         dzParams);
                                    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(FlagAivFree(bank));
                                }
                                if (preloadLogits) {
                                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(dzEv);
                                } else {
                                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(dzEv);
                                }
                            } else {
                                if (tileIter >= kDzBanks) {
                                    AscendC::CrossCoreWaitFlag(FlagDzConsumed(bank));
                                }
                                AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(FlagAivFree(bank));
                            }
                            ++tileIter;
                        } // vi
                    } // nt
                    if (rows > 0 && tileIter > 0u) {
                        uint32_t pendDz = tileIter < 2u ? tileIter : 2u;
                        for (uint32_t i = 0; i < pendDz; ++i) {
                            uint32_t st = (tileIter - pendDz + i) & 1u;
                            auto ev = st == 0u ? EVENT_ID0 : EVENT_ID1;
                            if (preloadLogits) {
                                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev);
                            } else {
                                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev);
                            }
                        }
                    }
                    if (advanceDz && rows > 0u) {
                        // PreMax/PreSum survive dZ production. Fold loss in
                        // identical row order while the AIC finishes dH.
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Ln(keepMax, preSum, rows);
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                        for (uint32_t r = 0; r < rows; ++r) {
                            if (valid[r] && got[r]) {
                                AddLoss(preMax.GetValue(r), acc, accCorrection);
                                AddLoss(-tgt[r], acc, accCorrection);
                                AddLoss(keepMax.GetValue(r), acc, accCorrection);
                            }
                        }
                    }
                    // Drain outstanding dZ transfers before reading dH.
                    if (directDz) {
                        const uint32_t count = localTiles < kDirectDzBanks ? localTiles : kDirectDzBanks;
                        for (uint32_t i = localTiles - count; i < localTiles; ++i) {
                            AscendC::CrossCoreWaitFlag<kSyncModeL0cUb, PIPE_MTE3>(DzL1Free(i % kDirectDzBanks));
                        }
                        AscendC::PipeBarrier<PIPE_MTE3>();
                    } else {
                        uint32_t pending = localTiles < kDzBanks ? localTiles : kDzBanks;
                        for (uint32_t i = 0; i < pending; ++i) {
                            uint32_t bank = (localTiles - pending + i) % kDzBanks;
                            AscendC::CrossCoreWaitFlag(FlagDzConsumed(bank));
                        }
                    }
                    if ((hTiles >= 16u || (params.v >= 65536u && params.h % kTileHPass2 == 0u)) &&
                        UseBatchedDh(nSplit, params)) {
                        AscendC::CrossCoreWaitFlag(kFlagDhDone);
                    }
                }

                if (nSplit > 1u) {
                    AscendC::SyncAll();
                }
                if (rows > 0) {
                    // Each sibling owns disjoint H tiles and folds all stripes in the same order.
                    const bool packedDh = wideDh || (UseBatchedDh(nSplit, params) && params.h % kTileHPass2 == 0u);
                    const uint32_t dhStride = packedDh ? kTileHPass2 : rowStride;
                    const uint64_t firstDhBase = nSplit > 1u ?
                                                     static_cast<uint64_t>(siblingFirst) * TileM * dhWorkspaceStride :
                                                     dhBase;
                    for (uint32_t ht = ni; ht < hTiles; ht += nSplit) {
                        uint32_t h0 = ht * kTileHPass2;
                        uint32_t actualH = params.h - h0 >= kTileHPass2 ? kTileHPass2 : params.h - h0;
                        const uint64_t dhOffset = packedDh ? static_cast<uint64_t>(h0) * TileM : 0u;
                        const uint32_t dhColumn = packedDh ? 0u : h0;
                        NsChunkLoss::LoadDhTile(logits, gmDhAcc, firstDhBase + dhOffset, rowBegin, rows, dhColumn,
                                                actualH, dhStride);
                        if (nSplit > 1u) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                            if (tailBalanced && packedDh) {
                                constexpr uint32_t kDhTileWords = kHalfM * kTileHPass2;
                                auto dhNext = ubBuf.GetWithOffset<float>(kDhTileWords,
                                                                         kUbSize - kDhTileWords * sizeof(float));
                                for (uint32_t c = 1u; c < nSplit; ++c) {
                                    const bool odd = (c & 1u) != 0u;
                                    const AscendC::TEventID ev = odd ? EVENT_ID0 : EVENT_ID1;
                                    auto tile = odd ? dhTmp : dhNext;
                                    if (c > 2u) {
                                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev);
                                    }
                                    const uint64_t base = static_cast<uint64_t>(siblingFirst + c) * TileM *
                                                          dhWorkspaceStride;
                                    NsChunkLoss::LoadDhTile(tile, gmDhAcc, base + dhOffset, rowBegin, rows, dhColumn,
                                                            actualH, dhStride);
                                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev);
                                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev);
                                    AscendC::Add(logits, logits, tile, rows * kTileHPass2);
                                    AscendC::PipeBarrier<PIPE_V>();
                                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev);
                                }
                                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                            } else {
                                for (uint32_t c = 1u; c < nSplit; ++c) {
                                    uint32_t sib = siblingFirst + c * siblingStride;
                                    uint64_t sibBase = static_cast<uint64_t>(sib) * TileM * dhWorkspaceStride;
                                    NsChunkLoss::LoadDhTile(dhTmp, gmDhAcc, sibBase + dhOffset, rowBegin, rows,
                                                            dhColumn, actualH, dhStride);
                                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                                    AscendC::Add(logits, logits, dhTmp, rows * kTileHPass2);
                                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                                }
                            }
                        } else {
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                        }
                        // Apply alpha and undo the dZ scale before casting dH to the output dtype.
                        AscendC::Muls(logits, logits, dhScale, rows * kTileHPass2);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Cast(dzUb, logits, AscendC::RoundMode::CAST_ROUND, rows * kTileHPass2);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                        NsChunkLoss::StoreDhElem(gmDH, dzUb, static_cast<uint64_t>(m0 + rowBegin) * params.h + h0, rows,
                                                 actualH, params.h);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
                    }
                }
                if constexpr (kUseL0cToUb) {
                    if (nSplit == 1u && mt + mtStep < mTiles) {
                        AscendC::CrossCoreSetFlag<kSyncModeL0cUb, PIPE_MTE2>(kFlagDhDone);
                    }
                }
            }
        } else if (nSplit > 1u) {
            AscendC::SyncAll();
            AscendC::SyncAll();
            AscendC::SyncAll();
        }

        AscendC::Duplicate(scratch, 0.0f, kPartialStride);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        scratch.SetValue(0, acc);
        scratch.SetValue(1, accCorrection);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::DataCopyExtParams partialParams{1, static_cast<uint32_t>(kPartialStride * sizeof(float)), 0, 0, 0};
        AscendC::DataCopyPad(gmPartial[(core * kStages + sub) * kPartialStride], scratch, partialParams);
        AscendC::SyncAll();
        if (core == 0 && sub == 0) {
            uint32_t nPartial = AscendC::GetBlockNum() * kStages;
            AscendC::DataCopyExtParams loadParams{1, static_cast<uint32_t>(nPartial * kPartialStride * sizeof(float)),
                                                  0, 0, 0};
            AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
            AscendC::DataCopyPad(logits, gmPartial, loadParams, pad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            float total = 0.0f;
            float totalCorrection = 0.0f;
            for (uint32_t i = 0; i < nPartial; ++i) {
                AddLoss(logits.GetValue(i * kPartialStride), total, totalCorrection);
                AddLoss(logits.GetValue(i * kPartialStride + 1u), total, totalCorrection);
            }
            scratch.SetValue(0, (total + totalCorrection) * params.alpha);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::DataCopyPad(gmLoss, scratch, {1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0});
        }
    }
};

} // namespace NsChunkLoss

#endif
