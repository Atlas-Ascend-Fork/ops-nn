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
 * CinSplitProcessor: cin-direction L1 split. fmap streams through a persistent
 * two-buffer L1 ping-pong, weight is loaded per cin-block, and all cin blocks
 * accumulate into one L0C tile per chunk. Keeps the FULL ops-nn feature set
 * (groups, NHWC in/out, inner-batch, N-split, dual-output).
 *
 * Mode-agnostic: the M-mode / HW-mode spatial iteration (partition, group
 * loop, chunk loop, prefetch targets, fixpipe geometry) is delegated to the
 * Scheme module, so this processor composes with either scheme.
 */
#ifndef CIN_SPLIT_PROCESSOR_H
#define CIN_SPLIT_PROCESSOR_H

#include "../conv2d_small_kernel_common.h"
#include "../conv2d_small_kernel_block_ctx.h"
#include "../conv2d_small_kernel_tile_ops.h"

namespace small_conv {

template <typename BlockCtx, typename TilingData>
struct CinState {
    using FmapT = typename BlockCtx::FmapT;
    using WeightT = typename BlockCtx::WeightT;
    GlobalTensor<FmapT> fmapGm;
    GlobalTensor<WeightT> filterGm;
    L1Layout l1;
    uint32_t cinL1;
    uint32_t cinL1Blocks;
    uint32_t n1Total;
    uint32_t n1PerCore;
    uint32_t al1BufBytes;
    uint32_t orgWin;
    uint32_t l1Pingpong;
    uint32_t l0pp;
    // A1 double-buffering switch. Cin-split derives al1BufBytes from chunk
    // geometry and always keeps it on; fm-partload (tiling-sized buffers)
    // mirrors the tiling's pBufferFlag bit3 (AL1_DB) into it.
    bool al1Db;
};

// Prefetch target issued at the last cin block of a chunk:
//   1) next N tile (same window), 2) next spatial chunk, 3) next batch's chunk 0.
struct NextUnitInfo {
    bool hasNextN;
    bool hasNextUnit;
    bool nextIsBatch;
    bool nextIsGroup = false; // cross-group leg: next unit is (g+1, b0)
    uint32_t nextGroupChanOff = 0;
    uint32_t nextBatchIdx;
    uint32_t nextHi;
    uint32_t nextHiLoadOff;
    uint32_t nextWi;
    uint32_t nextWiLoadOff;
};

template <typename BlockCtx, typename TilingData, typename Scheme, bool OneBatch = false, bool IsL0BFullLoad = false>
struct CinSplitProcessor {
    using FmapT = typename BlockCtx::FmapT;
    using WeightT = typename BlockCtx::WeightT;
    using BiasT = typename BlockCtx::BiasT;
    using OutputT = typename BlockCtx::OutputT;
    using Output1T = typename BlockCtx::Output1T;
    using L0cT = typename BlockCtx::L0cT;
    static constexpr uint32_t GK0 = BlockCtx::GK0;
    static constexpr uint32_t GK0Fmap = BlockCtx::GK0Fmap;
    static constexpr bool isL0BFullLoad = IsL0BFullLoad;
    using State = CinState<BlockCtx, TilingData>;

    Scheme scheme_;
    SetupGmTool<BlockCtx, TilingData> setupGm_;
    SetupFmapGmBatchTool<BlockCtx, TilingData> setupFmapGmBatch_;
    SetupLoad3DChunkTool<BlockCtx, TilingData> setupLoad3dChunk_;
    LoadFmapChunkTool<BlockCtx, TilingData> loadFmapChunk_;
    LoadWeightL1Tool<BlockCtx, TilingData> loadWeight_;
    LoadBiasScaleL1Tool<BlockCtx, TilingData> loadBiasScale_;
    LoadBiasToBTTool<BlockCtx, TilingData> loadBiasToBt_;
    LoadAL0Tool<BlockCtx> loadAl0_;
    LoadBL0Tool<BlockCtx> loadBl0_;
    LoadBL0FullTool<BlockCtx> loadBl0Full_;
    InitMmadParamsTool<BlockCtx, TilingData> initMmadParams_;
    CopyOutTool<BlockCtx, TilingData> copyOut_;

    // --------------------------------------------------------------- Init
    __aicore__ inline void InitState(const BlockCtx& blockCtx, const TilingData& tiling, State& state) const
    {
        // Transients stay local: they are not needed after the layout is built.
        uint32_t coutAligned = static_cast<uint32_t>(AlignB(tiling.cout, GN0));
        uint32_t k1Total = blockCtx.k1Total;
        state.n1Total = coutAligned / GN0;
        state.n1PerCore = blockCtx.n1PerCore;
        state.l1Pingpong = 0;
        state.l0pp = 0;
        // Self-splitting user of the chunk loop: the per-buffer size comes from
        // the chunk geometry, so the double buffer is always kept.
        state.al1Db = true;

        state.cinL1 = blockCtx.cinAligned;
        if (tiling.kernelHxkernelW == 1) {
            if (blockCtx.cinAligned >= CIN_L1_SPLIT_QUARTER * MIN_GK0_MULTIPLIER_PER_SPLIT_1X1 * GK0) {
                state.cinL1 = static_cast<uint32_t>(AlignB(blockCtx.cinAligned / CIN_L1_SPLIT_QUARTER, GK0));
            } else if (blockCtx.cinAligned >= CIN_L1_SPLIT_HALF * MIN_GK0_MULTIPLIER_PER_SPLIT_1X1 * GK0) {
                state.cinL1 = static_cast<uint32_t>(AlignB(blockCtx.cinAligned / CIN_L1_SPLIT_HALF, GK0));
            }
        } else {
            if (blockCtx.cinAligned >= CIN_L1_SPLIT_QUARTER * GK0) {
                state.cinL1 = static_cast<uint32_t>(AlignB(blockCtx.cinAligned / CIN_L1_SPLIT_QUARTER, GK0));
            } else if (blockCtx.cinAligned >= CIN_L1_SPLIT_HALF * GK0) {
                state.cinL1 = static_cast<uint32_t>(AlignB(blockCtx.cinAligned / CIN_L1_SPLIT_HALF, GK0));
            }
        }
        // Mode-specific L1 width (M-mode: full width; HW-mode: block W window)
        // and widest-chunk Ho span come from the scheme.
        FmapRange r = scheme_.ResolveBlockWindow(blockCtx, tiling);
        state.orgWin = r.orgWin;
        uint32_t maxHoRelEnd = scheme_.MaxChunkHoSpan(blockCtx, tiling);
        // Tight worst-chunk load bound (CalcHiWindow needHi, padTop = 0): pads never occupy A1
        // (Load3D padList) and the clamp is the real row count, keeping A1 within aL1SpaceSize.
        uint32_t maxHiL1 = maxHoRelEnd * tiling.strideH + tiling.dilationH * (tiling.kh - 1) + 1;
        if (maxHiL1 > static_cast<uint32_t>(tiling.hin)) {
            maxHiL1 = static_cast<uint32_t>(tiling.hin);
        }

        uint32_t bl1ElemCount = k1Total * state.n1PerCore * GN0 * GK0;
        uint32_t al1ElemPerBuf = maxHiL1 * state.orgWin * state.cinL1;
        ComputeL1LayoutTool<BlockCtx, TilingData> l1Layout;
        L1Layout l1Two = l1Layout(tiling, DOUBLE_BUFFER_NUM, al1ElemPerBuf, bl1ElemCount);
        // L1 overflow: shrink cinL1 in LCM(GK0, GK0Fmap) groups (both the Mmad and
        // A1/L0A fractal alignments must hold); skip shrinking when nothing fits —
        // it would only explode the cin-block count.
        constexpr uint32_t CIN_SPLIT_GCD = (GK0 < GK0Fmap) ? GK0 : GK0Fmap;
        constexpr uint32_t CIN_SPLIT_ALIGN = GK0 * GK0Fmap / CIN_SPLIT_GCD;
        if (l1Two.endBytes > TOTAL_L1_SIZE) {
            uint32_t bl1Bytes = l1Two.bl1ElemCount * sizeof(WeightT);
            uint32_t tailBytes = l1Two.endBytes - l1Two.bl1OffBytes - bl1Bytes;
            uint32_t cinAlignBytes = maxHiL1 * state.orgWin * CIN_SPLIT_ALIGN * sizeof(FmapT);
            uint32_t cinBudget = 0;
            if (bl1Bytes + tailBytes + ADDR_ALIGN_SIZE < TOTAL_L1_SIZE) {
                uint32_t al1Avail = (TOTAL_L1_SIZE - bl1Bytes - tailBytes - ADDR_ALIGN_SIZE) / DOUBLE_BUFFER_NUM;
                if (al1Avail >= cinAlignBytes) {
                    cinBudget = al1Avail / cinAlignBytes * CIN_SPLIT_ALIGN;
                }
            }
            if (cinBudget != 0 && cinBudget < state.cinL1) {
                state.cinL1 = cinBudget;
                al1ElemPerBuf = maxHiL1 * state.orgWin * state.cinL1;
                l1Two = l1Layout(tiling, DOUBLE_BUFFER_NUM, al1ElemPerBuf, bl1ElemCount);
            }
        }
        state.cinL1Blocks = static_cast<uint32_t>(CeilDiv(AlignB(tiling.singleCoreCi, GK0Fmap), state.cinL1));
        state.al1BufBytes = al1ElemPerBuf * sizeof(FmapT);
        state.l1 = l1Two;
    }

    // Largest factor of (cinL1*kernelHxW/GK0) not exceeding kL0/GK0, in K0 units.
    __aicore__ inline uint32_t CalcKL0(const TilingData& tiling, const State& state) const
    {
        uint32_t kL1OverK0 = state.cinL1 * tiling.kernelHxkernelW / GK0;
        constexpr uint32_t MIN_COFACTOR = 2; // largest proper factor <= n / MIN_COFACTOR
        uint32_t maxFactor = kL1OverK0 / MIN_COFACTOR;
        uint32_t maxAllowedFactor = tiling.kL0 / GK0;
        uint32_t upperBound = (maxFactor < maxAllowedFactor) ? maxFactor : maxAllowedFactor;
        for (uint32_t i = upperBound; i > 0; --i) {
            if (kL1OverK0 % i == 0)
                return i * GK0;
        }
        return GK0;
    }

    __aicore__ inline void LoadWeightL1Block(const BlockCtx& blockCtx, const TilingData& tiling, State& state,
                                             uint32_t kOff, uint32_t curK) const
    {
        uint32_t k1Block = static_cast<uint32_t>(CeilDiv(curK, GK0));
        uint32_t k1Start = kOff / GK0;
        uint32_t perK1 = state.n1PerCore * GN0 * GK0;
        uint32_t elemCount = k1Block * perK1;
        uint32_t l1ByteOff = state.l1.bl1OffBytes + k1Start * perK1 * sizeof(WeightT);
        LocalTensor<WeightT> bl1(TPosition::B1, l1ByteOff, elemCount);
        if (tiling.nDim == 1 && state.n1PerCore == state.n1Total) {
            uint32_t gmOff = k1Start * state.n1Total * GN0 * GK0;
            DataCopy(bl1, state.filterGm[gmOff], elemCount);
        } else {
            uint32_t n1Start = blockCtx.nIdx * tiling.singleCoreCo / GN0;
            uint32_t tileBytes = GN0 * GK0 * sizeof(WeightT);
            uint32_t srcGmOff = k1Start * state.n1Total * GN0 * GK0 + n1Start * GN0 * GK0;
            uint16_t blkLen = static_cast<uint16_t>((state.n1PerCore * tileBytes) / 32);
            uint16_t srcGap = static_cast<uint16_t>(((state.n1Total - state.n1PerCore) * tileBytes) / 32);
            DataCopyParams cp(static_cast<uint16_t>(k1Block), blkLen, srcGap, 0);
            DataCopy(bl1, state.filterGm[srcGmOff], cp);
        }
    }

    // The copy overwrites both L0B ping-pong halves: drain and re-arm the two M_MTE1 tokens.
    // SetFlag/WaitFlag kept: the K-loop-spanning token protocol is not expressible as section-scoped Lock/Unlock.
    __aicore__ inline void LoadL0BFull(const BlockCtx& blockCtx, LocalTensor<WeightT>& bl1) const
    {
        if constexpr (isL0BFullLoad) {
            WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
            WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
            LocalTensor<WeightT> bl0Full(TPosition::B2, 0, BlockCtx::BL0_FULL_ELEMS);
            loadBl0Full_(blockCtx, bl0Full, bl1);
            SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
            SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        }
    }

    __aicore__ inline void RunKL0Loop(const BlockCtx& blockCtx, const TilingData& tiling, State& state,
                                      LocalTensor<FmapT>& al1, LocalTensor<WeightT>& bl1, LocalTensor<L0cT>& cl0,
                                      MmadParams& mmadParams, uint32_t kOff, uint32_t curKL1Fmap, uint32_t kl1,
                                      uint32_t cinBlocks, uint32_t kL0, uint32_t kL0Iters, const Load3DCtx& ctx,
                                      event_t relEv, uint32_t nOff, uint32_t curN, bool& needLoadBias) const
    {
        const bool isNSplit = tiling.nL0 < tiling.nBL1;
        uint32_t kl0Start = kOff / kL0;
        uint32_t kl0End = static_cast<uint32_t>(CeilDiv(kOff + curKL1Fmap, kL0));
        if (kl0End > kL0Iters)
            kl0End = kL0Iters;
        for (uint32_t kl0 = kl0Start; kl0 < kl0End; kl0++) {
            uint32_t kOffInner = kl0 * kL0;
            uint32_t curKInner = kL0;
            uint32_t curKInnerKAL0 = kL0;
            if (kOffInner + curKInner > kOff + curKL1Fmap)
                curKInner = kOff + curKL1Fmap - kOffInner;
            if (kl0 == kl0End - 1) {
                // Tail K of this cin block: the block end is group-clamped (kTotalFmap overshoots tail groups).
                curKInnerKAL0 = (kOff + curKL1Fmap) % kL0;
                curKInnerKAL0 = (curKInnerKAL0 == 0) ? kL0 : curKInnerKAL0;
                curKInner = static_cast<uint32_t>(AlignB(curKInnerKAL0, GK0));
            }
            uint32_t lbuf = state.l0pp & 1;
            event_t lev = static_cast<event_t>(lbuf);
            LocalTensor<FmapT> al0(TPosition::A2, lbuf * AL0_BUF_BYTES, BlockCtx::AL0_BUF_ELEMS);
            uint32_t bl0OffBytes;
            uint32_t bl0Elems;
            if constexpr (isL0BFullLoad) {
                uint32_t bl0Off = L0BFullChunkOffset(blockCtx, kOffInner);
                bl0OffBytes = bl0Off * sizeof(WeightT);
                bl0Elems = BlockCtx::BL0_FULL_ELEMS - bl0Off;
            } else {
                bl0OffBytes = lbuf * BL0_BUF_BYTES;
                bl0Elems = BlockCtx::BL0_BUF_ELEMS;
            }
            LocalTensor<WeightT> bl0(TPosition::B2, bl0OffBytes, bl0Elems);

            WaitFlag<HardEvent::M_MTE1>(lev);
            loadAl0_(al1, al0, kOffInner - kOff, curKInnerKAL0, ctx);
            if constexpr (!isL0BFullLoad) {
                loadBl0_(blockCtx, bl0, bl1, kOffInner, curKInner, nOff, curN);
            }
            if (tiling.hasBias) {
                if (needLoadBias) {
                    WaitFlag<HardEvent::MTE2_MTE1>(EVT_BIAS_DONE);
                }
                if (kl1 == 0 && kl0 == kl0Start && (needLoadBias || isNSplit)) {
                    loadBiasToBt_(tiling, state.l1, nOff, curN);
                    if (needLoadBias && !isNSplit) {
                        SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
                    }
                }
            }
            needLoadBias = false;
            SetFlag<HardEvent::MTE1_M>(lev);
            WaitFlag<HardEvent::MTE1_M>(lev);
            if (kl0 == kl0End - 1) {
                SetFlag<HardEvent::MTE1_MTE2>(relEv);
            }

            bool isLast = (kl1 == cinBlocks - 1) && (kl0 == kl0End - 1);
            mmadParams.unitFlag = isLast ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY;
            mmadParams.k = curKInnerKAL0;
            Mmad(cl0, al0, bl0, mmadParams);
            mmadParams.cmatrixInitVal = false;
            mmadParams.cmatrixSource = false;
            SetFlag<HardEvent::M_MTE1>(lev);
            state.l0pp++;
        }
    }

    // One A1 chunk prefetch (next cin block or boundary block 0): waits for the
    // target buffer, streams the fmap chunk (optionally the matching weight L1
    // block), and notifies MTE1.
    __aicore__ inline void PrefetchAl1Chunk(const BlockCtx& blockCtx, const TilingData& tiling, State& state,
                                            uint32_t bufIdx, uint32_t cinOff, uint32_t curCinOri, uint32_t hi,
                                            uint32_t hiLoadOff, uint32_t wi, uint32_t wiLoadOff, bool withWeight,
                                            uint32_t kernelHxW) const
    {
        event_t ev = (bufIdx == 0) ? EVT_FMAP_BUF0 : EVT_FMAP_BUF1;
        WaitFlag<HardEvent::MTE1_MTE2>(ev);
        loadFmapChunk_(scheme_, tiling, state.fmapGm, state.al1BufBytes, bufIdx, hi, hiLoadOff, wi, wiLoadOff, cinOff,
                       curCinOri);
        if (withWeight) {
            LoadWeightL1Block(blockCtx, tiling, state, cinOff * kernelHxW,
                              static_cast<uint32_t>(AlignB(curCinOri, GK0Fmap)) * kernelHxW);
        }
        SetFlag<HardEvent::MTE2_MTE1>(ev);
    }

    // Runs the cin-block ping-pong for one output chunk / one N tile.
    __aicore__ inline void RunChunkCinBlocks(const BlockCtx& blockCtx, const TilingData& tiling, State& state,
                                             LocalTensor<L0cT>& cl0, const SpatialChunk& chunk, uint32_t kL0,
                                             uint32_t kL0Iters, bool loadWeight, bool firstCinPrefetched,
                                             const NextUnitInfo& nextUnit, GM_ADDR x, uint32_t curGroupChanOff,
                                             uint32_t nOff, uint32_t curN, bool& needLoadBias,
                                             const GlobalTensor<BiasT>& biasGm, const GlobalTensor<uint64_t>& scale0Gm,
                                             const GlobalTensor<uint64_t>& scale1Gm,
                                             const GlobalTensor<float>& reluWeight0Gm,
                                             const GlobalTensor<float>& reluWeight1Gm, bool& biasScaleLoaded) const
    {
        uint32_t kernelHxW = tiling.kh * tiling.kw;
        // Tail merged group: clamp the cin-block extents to the remaining channels.
        uint32_t groupCinAvail = tiling.singleCoreCi;
        if (curGroupChanOff + tiling.singleCoreCi > static_cast<uint32_t>(tiling.cin)) {
            groupCinAvail = static_cast<uint32_t>(tiling.cin) - curGroupChanOff;
        }
        uint32_t cinBlocks = state.cinL1Blocks;
        if (groupCinAvail < tiling.singleCoreCi) {
            cinBlocks = static_cast<uint32_t>(CeilDiv(groupCinAvail, state.cinL1));
        }
        uint32_t curMAlign = chunk.curMAlign;
        MmadParams mmadParams;
        initMmadParams_(tiling, mmadParams, curMAlign, static_cast<uint32_t>(AlignB(curN, GN0)));
        LocalTensor<WeightT> bl1Full(TPosition::B1, state.l1.bl1OffBytes, state.l1.bl1ElemCount);

        if (!firstCinPrefetched) {
            uint32_t b0 = state.al1Db ? (state.l1Pingpong & 1) : 0;
            uint32_t cin0 = (state.cinL1 > groupCinAvail) ? groupCinAvail : state.cinL1;
            PrefetchAl1Chunk(blockCtx, tiling, state, b0, 0, cin0, chunk.curHi, chunk.hiLoadOff, chunk.curWi,
                             chunk.wiLoadOff, loadWeight, kernelHxW);
        }

        if (!biasScaleLoaded) {
            // Deferred until the first AL1 (fmap/weight) DMA is queued, so the big GM->L1 traffic overlaps
            // the previous group's Fixpipe tail; FIX_MTE2 guards the single-buffered scale/relu L1.
            if (tiling.hasBias) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
            }
            WaitFlag<HardEvent::FIX_MTE2>(EVT_GROUP_SCALE_DONE);
            loadBiasScale_(blockCtx, tiling, biasGm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm, state.l1);
            SetFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
            WaitFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
            biasScaleLoaded = true;
        }

        for (uint32_t kl1 = 0; kl1 < cinBlocks; kl1++) {
            uint32_t cinOff = kl1 * state.cinL1;
            uint32_t curCinOri = state.cinL1;
            if (cinOff + curCinOri > groupCinAvail)
                curCinOri = groupCinAvail - cinOff;
            uint32_t curCin = static_cast<uint32_t>(AlignB(curCinOri, GK0Fmap));
            uint32_t curBuf = state.al1Db ? (state.l1Pingpong & 1) : 0;
            event_t curEv = (curBuf == 0) ? EVT_FMAP_BUF0 : EVT_FMAP_BUF1;

            // Prefetch target for this iteration: the next cin block of the chunk,
            // else (last block) the next N tile's block 0 or the next unit's block 0.
            bool pfNextBlock = (kl1 + 1 < cinBlocks);
            bool pfBoundaryN = !pfNextBlock && nextUnit.hasNextN;
            bool pfBoundaryUnit = !pfNextBlock && !nextUnit.hasNextN && nextUnit.hasNextUnit;
            uint32_t pfCinOff = pfNextBlock ? (kl1 + 1) * state.cinL1 : 0;
            uint32_t pfCurCinOri = (state.cinL1 > groupCinAvail) ? groupCinAvail : state.cinL1;
            if (pfNextBlock) {
                pfCurCinOri = state.cinL1;
                if (pfCinOff + pfCurCinOri > groupCinAvail)
                    pfCurCinOri = groupCinAvail - pfCinOff;
            }
            if (pfBoundaryUnit && nextUnit.nextIsGroup) {
                // Cross-group boundary block 0: clamp by the NEXT group's avail
                // (its chanOff differs from the current group's).
                uint32_t nextAvail = tiling.singleCoreCi;
                if (nextUnit.nextGroupChanOff + nextAvail > static_cast<uint32_t>(tiling.cin)) {
                    nextAvail = static_cast<uint32_t>(tiling.cin) - nextUnit.nextGroupChanOff;
                }
                pfCurCinOri = (state.cinL1 > nextAvail) ? nextAvail : state.cinL1;
            }
            uint32_t pfHi = chunk.curHi;
            uint32_t pfHiLoadOff = chunk.hiLoadOff;
            uint32_t pfWi = chunk.curWi;
            uint32_t pfWiLoadOff = chunk.wiLoadOff;
            if (pfBoundaryUnit) {
                pfHi = nextUnit.nextHi;
                pfHiLoadOff = nextUnit.nextHiLoadOff;
                pfWi = nextUnit.nextWi;
                pfWiLoadOff = nextUnit.nextWiLoadOff;
            }
            bool pfValid = pfNextBlock || pfBoundaryN || pfBoundaryUnit;
            // The prefetch target crosses the fmap GM base: re-bases for the
            // next batch (same group) or the next group's first batch.
            bool pfCrossGm = pfBoundaryUnit && (nextUnit.nextIsBatch || nextUnit.nextIsGroup);

            if (state.al1Db && pfValid) {
                // Double buffer: the next chunk streams into the alternate buffer
                // while MTE1/MMAD consume the current one (overlapped).
                uint32_t nBuf = (state.l1Pingpong + 1) & 1;
                if (pfCrossGm) {
                    if (nextUnit.nextIsGroup) {
                        setupFmapGmBatch_(tiling, x, blockCtx.batchStart, nextUnit.nextGroupChanOff, state.fmapGm);
                    } else {
                        setupFmapGmBatch_(tiling, x, nextUnit.nextBatchIdx, curGroupChanOff, state.fmapGm);
                    }
                }
                PrefetchAl1Chunk(blockCtx, tiling, state, nBuf, pfCinOff, pfCurCinOri, pfHi, pfHiLoadOff, pfWi,
                                 pfWiLoadOff, pfNextBlock && loadWeight, kernelHxW);
                if (pfCrossGm) {
                    setupFmapGmBatch_(tiling, x, blockCtx.curBatchIdx, curGroupChanOff, state.fmapGm);
                }
            }

            WaitFlag<HardEvent::MTE2_MTE1>(curEv);
            Load3DCtx ctx = setupLoad3dChunk_(tiling, chunk, curCin);
            uint32_t al1ElemCount = chunk.curHi * chunk.curWi * curCin;
            LocalTensor<FmapT> al1(TPosition::A1, curBuf * state.al1BufBytes, al1ElemCount);
            RunKL0Loop(blockCtx, tiling, state, al1, bl1Full, cl0, mmadParams, cinOff * kernelHxW, curCin * kernelHxW,
                       kl1, cinBlocks, kL0, kL0Iters, ctx, curEv, nOff, curN, needLoadBias);
            if (!state.al1Db && pfValid) {
                // Single A1 buffer (tiling pBufferFlag bit3 off): the preload must
                // wait until this L0 loop releases the buffer, so it is issued
                // after RunKL0Loop, serialized into buffer 0.
                if (pfCrossGm) {
                    if (nextUnit.nextIsGroup) {
                        setupFmapGmBatch_(tiling, x, blockCtx.batchStart, nextUnit.nextGroupChanOff, state.fmapGm);
                    } else {
                        setupFmapGmBatch_(tiling, x, nextUnit.nextBatchIdx, curGroupChanOff, state.fmapGm);
                    }
                }
                PrefetchAl1Chunk(blockCtx, tiling, state, 0, pfCinOff, pfCurCinOri, pfHi, pfHiLoadOff, pfWi,
                                 pfWiLoadOff, pfNextBlock && loadWeight, kernelHxW);
                if (pfCrossGm) {
                    setupFmapGmBatch_(tiling, x, blockCtx.curBatchIdx, curGroupChanOff, state.fmapGm);
                }
            }
            state.l1Pingpong++;
        }
    }

    // ---------------------------------------------------------------- entry
    __aicore__ inline void operator()(const BlockCtx& blockCtx, const TilingData& tiling, GM_ADDR x, GM_ADDR filter,
                                      GM_ADDR bias, GM_ADDR y, const ExtendParams* ep) const
    {
        if (!blockCtx.active || blockCtx.actualCo == 0 || blockCtx.singleCoreBatch == 0)
            return;
        State state;
        InitState(blockCtx, tiling, state);
        uint32_t kL0 = CalcKL0(tiling, state);
        uint32_t kL0Iters = static_cast<uint32_t>(CeilDiv(blockCtx.kTotalFmap, kL0));

        GlobalTensor<BiasT> biasGm;
        GlobalTensor<OutputT> outputGm;
        GlobalTensor<Output1T> output1Gm;
        GlobalTensor<uint64_t> scale0Gm, scale1Gm;
        GlobalTensor<float> reluWeight0Gm, reluWeight1Gm;

        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        SetFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF0);
        SetFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF1);
        GM_ADDR y1 = (tiling.dualOutput != 0) ? ep->y1 : y;

        Process(blockCtx, tiling, state, biasGm, outputGm, output1Gm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm,
                kL0, kL0Iters, y, y1, x, filter, bias, ep);

        WaitFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF0);
        WaitFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF1);
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
    }

    // Unified group-axis / inner-batch / spatial-chunk / N-tile loop. The group
    // protocol is identical for both schemes (HW-mode degenerates to the single
    // trivially-valid plan), so the event handshake stays balanced for every
    // bias / N-split combination:
    //   entry arm -> per-group wait(hasBias) -> in-tile re-arm(!nSplit) or
    //   group-end re-arm(nSplit) -> exit drain.
    __aicore__ inline void Process(const BlockCtx& blockCtx, const TilingData& tiling, State& state,
                                   GlobalTensor<BiasT>& biasGm, GlobalTensor<OutputT>& outputGm,
                                   GlobalTensor<Output1T>& output1Gm, GlobalTensor<uint64_t>& scale0Gm,
                                   GlobalTensor<uint64_t>& scale1Gm, GlobalTensor<float>& reluWeight0Gm,
                                   GlobalTensor<float>& reluWeight1Gm, uint32_t kL0, uint32_t kL0Iters, GM_ADDR y,
                                   GM_ADDR y1, GM_ADDR x, GM_ADDR filter, GM_ADDR bias, const ExtendParams* ep) const
    {
        bool needLoadBias = true;
        SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
        SetFlag<HardEvent::FIX_MTE2>(EVT_GROUP_SCALE_DONE);
        // BL1 is refilled per group, so MTE2 must wait for the previous group's BL1 readers.
        if constexpr (isL0BFullLoad) {
            SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_L1_DONE);
        }
        for (uint32_t groupIter = 0; groupIter < scheme_.GroupIters(blockCtx); groupIter++) {
            GroupPlan groupPlan = scheme_.GroupAt(blockCtx, tiling, groupIter);
            if (!groupPlan.valid) {
                continue;
            }
            // Per-iteration actual co (legacy CalcActualCoForGroupIter side
            // effect): downstream N loop bounds / bias loads / fixpipe nSize.
            blockCtx.actualCo = groupPlan.actualCo;
            setupGm_(blockCtx, tiling, x, filter, bias, y, ep, groupIter, groupPlan.groupCoutOff,
                     groupPlan.groupChanOff, scheme_.OutBaseOff(blockCtx, tiling), state.fmapGm, state.filterGm, biasGm,
                     outputGm, output1Gm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);
            // Per-group N stride for LoadWeightL1Block: each fweight only packs
            // groupCoutStep channels, not the whole cout (legacy n1Total_ update).
            state.n1Total = static_cast<uint32_t>(AlignB(blockCtx.groupCoutStep, GN0)) / GN0;

            if constexpr (isL0BFullLoad) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_L1_DONE);
                LocalTensor<WeightT> bl1Full(TPosition::B1, state.l1.bl1OffBytes, state.l1.bl1ElemCount);
                loadWeight_(blockCtx, tiling, state.filterGm, bl1Full);
                SetFlag<HardEvent::MTE2_MTE1>(EVT_CIN_WT_L1_DONE);
                WaitFlag<HardEvent::MTE2_MTE1>(EVT_CIN_WT_L1_DONE);
                LoadL0BFull(blockCtx, bl1Full);
            }

            constexpr bool weightWithFirstChunk = !isL0BFullLoad;
            bool biasScaleLoaded = false;
            if constexpr (OneBatch) {
                // BatchOne key: fmapGm is already based at batchStart (SetupGmTool) and
                // curBatchIdx was set by the scheduler; skip the loop and the re-base.
                ProcessOneBatch(blockCtx, tiling, state, biasGm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm, kL0,
                                kL0Iters, y, y1, x, groupPlan.groupCoutOff, groupPlan.groupChanOff, 0,
                                weightWithFirstChunk, needLoadBias, biasScaleLoaded);
            } else {
                for (uint32_t batchIdx = 0; batchIdx < blockCtx.singleCoreBatch; batchIdx++) {
                    blockCtx.curBatchIdx = blockCtx.batchStart + batchIdx;
                    setupFmapGmBatch_(tiling, x, blockCtx.curBatchIdx, groupPlan.groupChanOff, state.fmapGm);
                    ProcessOneBatch(blockCtx, tiling, state, biasGm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm,
                                    kL0, kL0Iters, y, y1, x, groupPlan.groupCoutOff, groupPlan.groupChanOff, batchIdx,
                                    weightWithFirstChunk, needLoadBias, biasScaleLoaded);
                }
            }
            if (tiling.hasBias && tiling.nL0 < tiling.nBL1) {
                SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
            }
            if constexpr (isL0BFullLoad) {
                SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_L1_DONE);
            }
            SetFlag<HardEvent::FIX_MTE2>(EVT_GROUP_SCALE_DONE);
            needLoadBias = true;
        }
        WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
        WaitFlag<HardEvent::FIX_MTE2>(EVT_GROUP_SCALE_DONE);
        if constexpr (isL0BFullLoad) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_L1_DONE);
        }
    }

    // One inner batch: scheme-driven spatial chunk loop x N-tile loop. Shared
    // by the cin-split processor and the fm-partload processor, which differ
    // only in weightWithFirstChunk (cin-split streams the weight with the first
    // chunk's cin blocks; fm-partload weight-loads once up front).
    __aicore__ inline void ProcessOneBatch(const BlockCtx& blockCtx, const TilingData& tiling, State& state,
                                           const GlobalTensor<BiasT>& biasGm, GlobalTensor<uint64_t>& scale0Gm,
                                           GlobalTensor<uint64_t>& scale1Gm, GlobalTensor<float>& reluWeight0Gm,
                                           GlobalTensor<float>& reluWeight1Gm, uint32_t kL0, uint32_t kL0Iters,
                                           GM_ADDR y, GM_ADDR y1, GM_ADDR x, uint32_t groupCoutOff,
                                           uint32_t groupChanOff, uint32_t batchIdx, bool weightWithFirstChunk,
                                           bool& needLoadBias, bool& biasScaleLoaded, bool firstCinPrefetched = false,
                                           const NextUnitInfo* groupTailUnit = nullptr) const
    {
        bool hasNextBatch = (batchIdx + 1 < blockCtx.singleCoreBatch);
        uint32_t nextBatchIdx = blockCtx.batchStart + batchIdx + 1;
        typename Scheme::ChunkIter chunkIter;
        SpatialChunk chunk;
        bool firstChunk = true;
        for (bool more = scheme_.ChunkFirst(blockCtx, tiling, chunkIter, chunk); more;
             more = scheme_.ChunkNext(blockCtx, tiling, chunkIter, chunk)) {
            ChunkPeek peek;
            bool hasNextChunk = scheme_.PeekNextWindow(blockCtx, tiling, chunkIter, peek);
            for (uint32_t nOff = 0; nOff < blockCtx.actualCo; nOff += tiling.nL0) {
                uint32_t curN = tiling.nL0;
                if (nOff + curN > blockCtx.actualCo)
                    curN = blockCtx.actualCo - nOff;
                LocalTensor<L0cT> cl0(TPosition::CO1, 0, BlockCtx::L0C_ELEMS);
                // Chunk-0 weight preload: only the first unit of the whole core
                // (cin-split streams the weight with the first chunk's cin blocks).
                bool loadWeight = weightWithFirstChunk && firstChunk && (batchIdx == 0) && (nOff == 0);
                bool chunkPrefetched = firstCinPrefetched || !firstChunk || (nOff > 0) || (batchIdx > 0);
                NextUnitInfo nextUnit;
                nextUnit.hasNextN = (nOff + curN < blockCtx.actualCo);
                // The k/n/batch next() chain's final leg: when the group's last
                // chunk/N/batch is consumed, the next unit is (g+1, b0) -- the
                // group tail supplied by the caller (fm_partload's group loop).
                bool crossGroup = (groupTailUnit != nullptr) && !hasNextChunk && !hasNextBatch;
                nextUnit.hasNextUnit = hasNextChunk || hasNextBatch || crossGroup;
                nextUnit.nextIsBatch = !hasNextChunk && hasNextBatch;
                nextUnit.nextIsGroup = crossGroup;
                nextUnit.nextBatchIdx = nextBatchIdx;
                if (hasNextChunk) {
                    nextUnit.nextHi = peek.curHi;
                    nextUnit.nextHiLoadOff = peek.hiLoadOff;
                    nextUnit.nextWi = peek.curWi;
                    nextUnit.nextWiLoadOff = peek.wiLoadOff;
                } else if (hasNextBatch) {
                    ChunkPeek first;
                    scheme_.FirstChunkWindow(blockCtx, tiling, first);
                    nextUnit.nextHi = first.curHi;
                    nextUnit.nextHiLoadOff = first.hiLoadOff;
                    nextUnit.nextWi = first.curWi;
                    nextUnit.nextWiLoadOff = first.wiLoadOff;
                } else if (crossGroup) {
                    nextUnit.nextGroupChanOff = groupTailUnit->nextGroupChanOff;
                    nextUnit.nextHi = groupTailUnit->nextHi;
                    nextUnit.nextHiLoadOff = groupTailUnit->nextHiLoadOff;
                    nextUnit.nextWi = groupTailUnit->nextWi;
                    nextUnit.nextWiLoadOff = groupTailUnit->nextWiLoadOff;
                }
                RunChunkCinBlocks(blockCtx, tiling, state, cl0, chunk, kL0, kL0Iters, loadWeight, chunkPrefetched,
                                  nextUnit, x, groupChanOff, nOff, curN, needLoadBias, biasGm, scale0Gm, scale1Gm,
                                  reluWeight0Gm, reluWeight1Gm, biasScaleLoaded);
                firstChunk = false;
                firstCinPrefetched = hasNextChunk;

                copyOut_.template DoCopyOut<OutputT, 0>(blockCtx, tiling, y, cl0, state.l1, chunk.outOff, chunk.fpMSize,
                                                        chunk.curMAlign, curN, chunk.fpDnNum, chunk.fpDstDnStride, nOff,
                                                        groupCoutOff, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);
                if (tiling.dualOutput) {
                    copyOut_.template DoCopyOut<Output1T, 1>(blockCtx, tiling, y1, cl0, state.l1, chunk.outOff,
                                                             chunk.fpMSize, chunk.curMAlign, curN, chunk.fpDnNum,
                                                             chunk.fpDstDnStride, nOff, groupCoutOff, scale0Gm,
                                                             scale1Gm, reluWeight0Gm, reluWeight1Gm);
                }
            }
        }
    }
};

} // namespace small_conv

#endif // CIN_SPLIT_PROCESSOR_H
