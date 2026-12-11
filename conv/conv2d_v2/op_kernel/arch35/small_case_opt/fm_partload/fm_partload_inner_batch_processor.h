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
 * FmPartloadInnerBatchProcessor: fmap-partload fold flow. Unlike weight-partload
 * the weight is ONE-SHOT FULLY RESIDENT in L1 and the whole N fits BL1, so there
 * is no weight K block walk and no BL1 N split; N is still tiled at L0 by nL0
 * (the L0B/L0C tile), and the only streamed operand is the fmap over Cin. The core's maps are folded into groups of
 * tiling.innerBatch (M of each map fully resident, only the batch axis iterates); the fold group's fmap Cin chunks
 * ping-pong through the two A1 buffers, with the next fold group's first chunk prefetched at the last Cin block so the
 * group switch is not cold. Bias and its L1->BT copy are loaded once per core (groups are excluded by tiling).
 */
#ifndef FM_PARTLOAD_INNER_BATCH_PROCESSOR_H
#define FM_PARTLOAD_INNER_BATCH_PROCESSOR_H

#include "fm_partload_processor.h"
#include "../conv2d_inner_batch_tile_ops.h"

namespace small_conv {

template <typename BlockCtx, typename TilingData, typename Scheme, bool OneBatch, int8_t InnerBatchMode,
          bool IsL0BFullLoad = false>
struct FmPartloadInnerBatchProcessor : FmPartloadProcessor<BlockCtx, TilingData, Scheme, OneBatch, IsL0BFullLoad> {
    using Base = FmPartloadProcessor<BlockCtx, TilingData, Scheme, OneBatch, IsL0BFullLoad>;
    using FmapT = typename BlockCtx::FmapT;
    using WeightT = typename BlockCtx::WeightT;
    using BiasT = typename BlockCtx::BiasT;
    using OutputT = typename BlockCtx::OutputT;
    using Output1T = typename BlockCtx::Output1T;
    using L0cT = typename BlockCtx::L0cT;
    using State = CinState<BlockCtx, TilingData>;
    static constexpr bool isKernel1x1InnerBatch = InnerBatchMode ==
                                                  static_cast<int8_t>(ConvInnerBatch::KERNEL_1X1_MULTI_BATCH);
    static constexpr bool isL0BFullLoad = IsL0BFullLoad;

    LoadFmapChunkInnerBatchTool<BlockCtx, TilingData, InnerBatchMode> loadFmapIb_;
    LoadAL0InnerBatchTool<BlockCtx, InnerBatchMode> loadAl0Ib_;
    CopyOutInnerBatchTool<BlockCtx, TilingData, InnerBatchMode> copyOutIb_;

    static constexpr uint32_t L0C_BUF_ELEMS = BlockCtx::L0C_ELEMS / DOUBLE_BUFFER_NUM;
    static constexpr uint32_t L0C_BUF_BYTES = static_cast<uint32_t>(ASC_L0C_SIZE) / DOUBLE_BUFFER_NUM;
    mutable uint32_t l0cPp_ = 0;
    mutable bool l0cPpOn_ = false;

    __aicore__ inline void operator()(const BlockCtx& blockCtx, const TilingData& tiling, GM_ADDR x, GM_ADDR filter,
                                      GM_ADDR bias, GM_ADDR y, const ExtendParams* ep) const
    {
        if (!blockCtx.active || blockCtx.actualCo == 0 || blockCtx.singleCoreBatch == 0)
            return;
        State state;
        this->InitStateFm(blockCtx, tiling, state);

        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        SetFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF0);
        SetFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF1);
        SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
        SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_L1_DONE);
        SetFlag<HardEvent::FIX_MTE2>(EVT_GROUP_SCALE_DONE);
        // unitFlag is disabled in the fold flow, so drive the L0C M<->FIX handshake
        // manually. Use two L0C halves to overlap the next Mmad with the previous
        // Fixpipe when the folded output tile fits half of L0C; else single buffer.
        const uint32_t ibMax = (static_cast<uint32_t>(tiling.innerBatch) > 1) ?
                                   static_cast<uint32_t>(tiling.innerBatch) :
                                   1;
        const uint32_t hoL0 = static_cast<uint32_t>(blockCtx.hoL0);
        const uint32_t mActual = isKernel1x1InnerBatch ? static_cast<uint32_t>(AlignB(ibMax * hoL0, GM0)) :
                                                         ibMax * static_cast<uint32_t>(AlignB(hoL0, GM0));
        const uint32_t l0cN = static_cast<uint32_t>(
            AlignB(((tiling.nL0 < blockCtx.actualCo) ? static_cast<uint32_t>(tiling.nL0) : blockCtx.actualCo), GN0));
        l0cPpOn_ = static_cast<uint64_t>(mActual) * l0cN * sizeof(L0cT) <=
                   static_cast<uint64_t>(ASC_L0C_SIZE) / DOUBLE_BUFFER_NUM;
        l0cPp_ = 0;
        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
        if (l0cPpOn_) {
            SetFlag<HardEvent::FIX_M>(static_cast<event_t>(1));
        }

        Process(blockCtx, tiling, state, x, filter, bias, y, ep);

        WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
        WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_L1_DONE);
        WaitFlag<HardEvent::FIX_MTE2>(EVT_GROUP_SCALE_DONE);
        WaitFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF0);
        WaitFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF1);
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
        if (l0cPpOn_) {
            WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(1));
        }
    }

private:
    __aicore__ inline void Process(const BlockCtx& blockCtx, const TilingData& tiling, State& state, GM_ADDR x,
                                   GM_ADDR filter, GM_ADDR bias, GM_ADDR y, const ExtendParams* ep) const
    {
        GM_ADDR y1 = (tiling.dualOutput != 0) ? ep->y1 : y;
        // Groups are excluded for innerBatch by the host/SEL, so this loop runs once.
        // Single conv group (NORMAL_CONV => groups==1): all group offsets are zero and
        // blockCtx.actualCo is already set by the scheduler.
        {
            GlobalTensor<BiasT> biasGm;
            GlobalTensor<uint64_t> scale0Gm;
            GlobalTensor<uint64_t> scale1Gm;
            GlobalTensor<float> reluWeight0Gm;
            GlobalTensor<float> reluWeight1Gm;
            GlobalTensor<OutputT> outputGm;
            GlobalTensor<Output1T> output1Gm;
            this->setupGm_(blockCtx, tiling, x, filter, bias, y, ep, 0, 0, 0,
                           this->scheme_.OutBaseOff(blockCtx, tiling), state.fmapGm, state.filterGm, biasGm, outputGm,
                           output1Gm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);
            state.n1Total = static_cast<uint32_t>(AlignB(blockCtx.groupCoutStep, GN0)) / GN0;

            if (tiling.hasBias) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
            }
            WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_L1_DONE);

            // Weight one-shot full load (fm-partload contract), once per core.
            LocalTensor<WeightT> bl1Full(TPosition::B1, state.l1.bl1OffBytes, state.l1.bl1ElemCount);
            this->loadWeight_(blockCtx, tiling, state.filterGm, bl1Full);
            SetFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
            WaitFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
            if constexpr (isL0BFullLoad) {
                this->base_.LoadL0BFull(blockCtx, bl1Full);
            }

            // Bias/scale L1 and L1->BT copies are deferred to just after the first
            // AL1 (fmap) DMA is issued (RunChunkCinBlocksFold); the scale/relu L1
            // write-after-read guard (EVT_GROUP_SCALE_DONE) is waited there too.
            bool fixParamPending = false;
            bool biasL1Loaded = false;
            bool biasL1Waited = false;

            const uint32_t innerBatchTotal = (static_cast<uint32_t>(tiling.innerBatch) > 1) ?
                                                 static_cast<uint32_t>(tiling.innerBatch) :
                                                 1;
            const uint32_t loopBatch = static_cast<uint32_t>(
                CeilDiv(static_cast<uint32_t>(blockCtx.singleCoreBatch), innerBatchTotal));
            const uint32_t tail = static_cast<uint32_t>(blockCtx.singleCoreBatch) - (loopBatch - 1) * innerBatchTotal;
            uint32_t firstCinPrefetched = 0;
            for (uint32_t batchGroupIdx = 0; batchGroupIdx < loopBatch; batchGroupIdx++) {
                blockCtx.curInnerBatch = (batchGroupIdx + 1 == loopBatch) ? tail : innerBatchTotal;
                blockCtx.curBatchIdx = blockCtx.batchStart + batchGroupIdx * innerBatchTotal;
                this->setupFmapGmBatch_(tiling, x, blockCtx.curBatchIdx, 0, state.fmapGm);

                const bool hasNextGroup = (batchGroupIdx + 1 < loopBatch);
                const uint32_t nextBatchIdx = blockCtx.curBatchIdx + blockCtx.curInnerBatch;
                const bool nextGroupIsTail = (batchGroupIdx + DOUBLE_BUFFER_NUM == loopBatch);
                const uint32_t nextInnerBatch = nextGroupIsTail ? tail : innerBatchTotal;

                ProcessBatchGroup(blockCtx, tiling, state, biasGm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm, x,
                                  y, y1, 0, 0, batchGroupIdx, hasNextGroup, nextBatchIdx, nextInnerBatch,
                                  firstCinPrefetched, bl1Full, biasL1Loaded, biasL1Waited, fixParamPending);
                firstCinPrefetched = 1;
            }
            if (tiling.hasBias) {
                SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
            }
            SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_L1_DONE);
            SetFlag<HardEvent::FIX_MTE2>(EVT_GROUP_SCALE_DONE);
        }
    }

    // One fold group: N tiles (L0-sized) x the Cin chunk walk.
    __aicore__ inline void ProcessBatchGroup(const BlockCtx& blockCtx, const TilingData& tiling, State& state,
                                             GlobalTensor<BiasT>& biasGm, GlobalTensor<uint64_t>& scale0Gm,
                                             GlobalTensor<uint64_t>& scale1Gm, GlobalTensor<float>& reluWeight0Gm,
                                             GlobalTensor<float>& reluWeight1Gm, GM_ADDR x, GM_ADDR y, GM_ADDR y1,
                                             uint32_t groupCoutOff, uint32_t groupChanOff, uint32_t batchGroupIdx,
                                             bool hasNextGroup, uint32_t nextBatchIdx, uint32_t nextInnerBatch,
                                             uint32_t& firstCinPrefetched, LocalTensor<WeightT>& bl1Full,
                                             bool& biasL1Loaded, bool& biasL1Waited, bool& fixParamPending) const
    {
        typename Scheme::ChunkIter chunkIter;
        SpatialChunk chunk;
        bool firstChunk = true;
        for (bool more = this->scheme_.ChunkFirst(blockCtx, tiling, chunkIter, chunk); more;
             more = this->scheme_.ChunkNext(blockCtx, tiling, chunkIter, chunk)) {
            ChunkPeek peek;
            bool hasNextChunk = this->scheme_.PeekNextWindow(blockCtx, tiling, chunkIter, peek);
            uint32_t btLoadedNOff = ~0u;
            for (uint32_t nOff = 0; nOff < blockCtx.actualCo; nOff += static_cast<uint32_t>(tiling.nL0)) {
                uint32_t curN = static_cast<uint32_t>(tiling.nL0);
                if (nOff + curN > blockCtx.actualCo) {
                    curN = blockCtx.actualCo - nOff;
                }
                uint32_t n1Tile = static_cast<uint32_t>(AlignB(curN, GN0)) / GN0;

                NextUnitInfo nextUnit;
                nextUnit.hasNextN = (nOff + curN < blockCtx.actualCo);
                nextUnit.hasNextUnit = hasNextChunk || hasNextGroup;
                nextUnit.nextIsBatch = !hasNextChunk && hasNextGroup;
                nextUnit.nextBatchIdx = nextBatchIdx;
                if (hasNextChunk) {
                    nextUnit.nextHi = peek.curHi;
                    nextUnit.nextHiLoadOff = peek.hiLoadOff;
                    nextUnit.nextWi = peek.curWi;
                    nextUnit.nextWiLoadOff = peek.wiLoadOff;
                } else if (hasNextGroup) {
                    ChunkPeek first;
                    this->scheme_.FirstChunkWindow(blockCtx, tiling, first);
                    nextUnit.nextHi = first.curHi;
                    nextUnit.nextHiLoadOff = first.hiLoadOff;
                    nextUnit.nextWi = first.curWi;
                    nextUnit.nextWiLoadOff = first.wiLoadOff;
                }

                const uint32_t cbuf = l0cPpOn_ ? (l0cPp_ & 1) : 0;
                l0cPp_++;
                const event_t cev = static_cast<event_t>(cbuf);
                LocalTensor<L0cT> cl0(TPosition::CO1, cbuf * (l0cPpOn_ ? L0C_BUF_BYTES : 0),
                                      l0cPpOn_ ? L0C_BUF_ELEMS : BlockCtx::L0C_ELEMS);
                MmadParams mmadParams;
                if constexpr (isKernel1x1InnerBatch) {
                    this->base_.initMmadParams_(tiling, mmadParams, chunk.curM, n1Tile * GN0, blockCtx.curInnerBatch,
                                                true);
                } else {
                    this->base_.initMmadParams_(tiling, mmadParams, chunk.curMAlign, n1Tile * GN0,
                                                blockCtx.curInnerBatch, false);
                    mmadParams.m = chunk.curMAlign;
                }
                mmadParams.unitFlag = UNIT_FLAG_DISABLE;
                WaitFlag<HardEvent::FIX_M>(cev);

                uint32_t chunkPrefetched = firstCinPrefetched || (!firstChunk) || (nOff > 0) || (batchGroupIdx > 0);
                RunChunkCinBlocksFold(blockCtx, tiling, state, biasGm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm,
                                      cl0, chunk, nextUnit, nextInnerBatch, x, groupChanOff, chunkPrefetched, nOff,
                                      curN, mmadParams, bl1Full, biasL1Loaded, biasL1Waited, btLoadedNOff,
                                      fixParamPending);

                if (fixParamPending) {
                    WaitFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
                    fixParamPending = false;
                }
                SetFlag<HardEvent::M_FIX>(cev);
                WaitFlag<HardEvent::M_FIX>(cev);

                uint64_t hwOut = static_cast<uint64_t>(tiling.hout) * tiling.wout;
                uint64_t effectiveCout = (tiling.strideWriteDstStride != 0) ? tiling.total_shape_cout : tiling.cout;
                uint32_t fpDnNum = blockCtx.curInnerBatch;
                uint32_t fpDstDnStride = BlockCtx::isNHWCout ? static_cast<uint32_t>(hwOut) :
                                                               static_cast<uint32_t>(hwOut * effectiveCout);
                copyOutIb_.template DoCopyOut<OutputT, 0>(
                    blockCtx, tiling, y, cl0, state.l1, chunk.outOff, chunk.fpMSize, chunk.curMAlign, curN, fpDnNum,
                    fpDstDnStride, nOff, groupCoutOff, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);
                if (tiling.dualOutput) {
                    copyOutIb_.template DoCopyOut<Output1T, 1>(
                        blockCtx, tiling, y1, cl0, state.l1, chunk.outOff, chunk.fpMSize, chunk.curMAlign, curN,
                        fpDnNum, fpDstDnStride, nOff, groupCoutOff, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);
                }
                SetFlag<HardEvent::FIX_M>(cev);
                firstChunk = false;
                firstCinPrefetched = hasNextChunk ? 1 : 0;
            }
        }
    }

    __aicore__ inline void PrefetchAl1ChunkFold(const BlockCtx& blockCtx, const TilingData& tiling, State& state,
                                                uint32_t bufIdx, uint32_t cinOff, uint32_t curCinOri, uint32_t hi,
                                                uint32_t hiLoadOff, uint32_t wi, uint32_t wiLoadOff) const
    {
        event_t ev = (bufIdx == 0) ? EVT_FMAP_BUF0 : EVT_FMAP_BUF1;
        WaitFlag<HardEvent::MTE1_MTE2>(ev);
        uint32_t al1ElemsPerBuf = state.al1BufBytes / sizeof(FmapT);
        loadFmapIb_(blockCtx, tiling, state.fmapGm, state.al1BufBytes, al1ElemsPerBuf, bufIdx, hi, hiLoadOff, wi,
                    wiLoadOff, cinOff, curCinOri);
        SetFlag<HardEvent::MTE2_MTE1>(ev);
    }

    // Cin-block ping-pong for one fold group; prefetches the next Cin block, or the
    // next fold group's first chunk at the last block (the only cross-group preload).
    __aicore__ inline void RunChunkCinBlocksFold(const BlockCtx& blockCtx, const TilingData& tiling, State& state,
                                                 GlobalTensor<BiasT>& biasGm, GlobalTensor<uint64_t>& scale0Gm,
                                                 GlobalTensor<uint64_t>& scale1Gm, GlobalTensor<float>& reluWeight0Gm,
                                                 GlobalTensor<float>& reluWeight1Gm, LocalTensor<L0cT>& cl0,
                                                 const SpatialChunk& chunk, const NextUnitInfo& nextUnit,
                                                 uint32_t nextInnerBatch, GM_ADDR x, uint32_t curGroupChanOff,
                                                 uint32_t firstCinPrefetched, uint32_t nOff, uint32_t curN,
                                                 MmadParams& mmadParams, LocalTensor<WeightT>& bl1Full,
                                                 bool& biasL1Loaded, bool& biasL1Waited, uint32_t& btLoadedNOff,
                                                 bool& fixParamPending) const
    {
        uint32_t groupCinAvail = tiling.singleCoreCi;
        if (curGroupChanOff + tiling.singleCoreCi > static_cast<uint32_t>(tiling.cin)) {
            groupCinAvail = static_cast<uint32_t>(tiling.cin) - curGroupChanOff;
        }
        uint32_t cinBlocks = state.cinL1Blocks;
        if (groupCinAvail < tiling.singleCoreCi) {
            cinBlocks = static_cast<uint32_t>(CeilDiv(groupCinAvail, state.cinL1));
        }
        const uint32_t curMAlign = chunk.curMAlign;

        if (firstCinPrefetched == 0) {
            uint32_t b0 = state.al1Db ? (state.l1Pingpong & 1) : 0;
            uint32_t cin0 = (state.cinL1 > groupCinAvail) ? groupCinAvail : state.cinL1;
            PrefetchAl1ChunkFold(blockCtx, tiling, state, b0, 0, cin0, chunk.curHi, chunk.hiLoadOff, chunk.curWi,
                                 chunk.wiLoadOff);
        }
        if (!biasL1Loaded) {
            // Bias/scale L1 copy after the first AL1 (fmap) DMA is queued; guard the
            // scale/relu L1 write against the previous group's still-running Fixpipe.
            // Only the MTE2_FIX arm is set here, the wait is deferred to before the
            // first Fixpipe (fixParamPending). Loaded once per core.
            WaitFlag<HardEvent::FIX_MTE2>(EVT_GROUP_SCALE_DONE);
            this->base_.loadBiasScale_(blockCtx, tiling, biasGm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm,
                                       state.l1);
            SetFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
            biasL1Loaded = true;
            fixParamPending = true;
        }
        for (uint32_t kl1 = 0; kl1 < cinBlocks; kl1++) {
            uint32_t cinOff = kl1 * state.cinL1;
            uint32_t curCinOri = state.cinL1;
            if (cinOff + curCinOri > groupCinAvail)
                curCinOri = groupCinAvail - cinOff;
            uint32_t curCin = static_cast<uint32_t>(AlignB(curCinOri, BlockCtx::GK0Fmap));
            uint32_t curBuf = state.al1Db ? (state.l1Pingpong & 1) : 0;
            event_t curEv = (curBuf == 0) ? EVT_FMAP_BUF0 : EVT_FMAP_BUF1;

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
            bool pfBatchGm = pfBoundaryUnit && nextUnit.nextIsBatch;

            if (state.al1Db && pfValid) {
                uint32_t nBuf = (state.l1Pingpong + 1) & 1;
                BlockCtx bcPre = blockCtx;
                if (pfBatchGm) {
                    bcPre.curInnerBatch = nextInnerBatch;
                    this->setupFmapGmBatch_(tiling, x, nextUnit.nextBatchIdx, curGroupChanOff, state.fmapGm);
                }
                PrefetchAl1ChunkFold(bcPre, tiling, state, nBuf, pfCinOff, pfCurCinOri, pfHi, pfHiLoadOff, pfWi,
                                     pfWiLoadOff);
                if (pfBatchGm) {
                    this->setupFmapGmBatch_(tiling, x, blockCtx.curBatchIdx, curGroupChanOff, state.fmapGm);
                }
            }

            Load3DCtx ctx = MakeInnerBatchChunk3DCtx<TilingData, InnerBatchMode>(
                tiling, chunk, static_cast<uint32_t>(AlignB(curCinOri, BlockCtx::GK0Fmap)), blockCtx.curInnerBatch);
            uint32_t al1ElemsPerBuf = state.al1BufBytes / sizeof(FmapT);
            LocalTensor<FmapT> al1(TPosition::A1, curBuf * state.al1BufBytes, al1ElemsPerBuf);
            uint32_t mapAl1Elems = 0;
            if constexpr (!isKernel1x1InnerBatch) {
                mapAl1Elems = static_cast<uint32_t>(AlignB(curCinOri, BlockCtx::GK0Fmap)) * chunk.curHi * chunk.curWi;
            }
            RunKL0LoopFold(blockCtx, tiling, state, al1, bl1Full, cl0, mmadParams,
                           cinOff * (static_cast<uint32_t>(tiling.kh) * tiling.kw),
                           curCin * (static_cast<uint32_t>(tiling.kh) * tiling.kw), kl1, cinBlocks, ctx, curEv,
                           curMAlign, mapAl1Elems, nOff, curN, biasL1Waited, btLoadedNOff);
            if (!state.al1Db && pfValid) {
                BlockCtx bcPre = blockCtx;
                if (pfBatchGm) {
                    bcPre.curInnerBatch = nextInnerBatch;
                    this->setupFmapGmBatch_(tiling, x, nextUnit.nextBatchIdx, curGroupChanOff, state.fmapGm);
                }
                PrefetchAl1ChunkFold(bcPre, tiling, state, 0, pfCinOff, pfCurCinOri, pfHi, pfHiLoadOff, pfWi,
                                     pfWiLoadOff);
                if (pfBatchGm) {
                    this->setupFmapGmBatch_(tiling, x, blockCtx.curBatchIdx, curGroupChanOff, state.fmapGm);
                }
            }
            state.l1Pingpong++;
        }
    }

    __aicore__ inline void RunKL0LoopFold(const BlockCtx& blockCtx, const TilingData& tiling, State& state,
                                          LocalTensor<FmapT>& al1, LocalTensor<WeightT>& bl1, LocalTensor<L0cT>& cl0,
                                          MmadParams& mmadParams, uint32_t kOff, uint32_t curKL1Fmap, uint32_t kl1,
                                          uint32_t cinBlocks, const Load3DCtx& ctx, event_t relEv, uint32_t curMAlign,
                                          uint32_t mapAl1Elems, uint32_t nOff, uint32_t curN, bool& biasL1Waited,
                                          uint32_t& btLoadedNOff) const
    {
        uint32_t kl0Start = kOff / static_cast<uint32_t>(tiling.kL0);
        uint32_t kl0End = static_cast<uint32_t>(CeilDiv(kOff + curKL1Fmap, static_cast<uint32_t>(tiling.kL0)));
        if (kl0End > (static_cast<uint32_t>(CeilDiv(blockCtx.kTotalFmap, static_cast<uint32_t>(tiling.kL0)))))
            kl0End = (static_cast<uint32_t>(CeilDiv(blockCtx.kTotalFmap, static_cast<uint32_t>(tiling.kL0))));
        for (uint32_t kl0 = kl0Start; kl0 < kl0End; kl0++) {
            uint32_t kOffInner = kl0 * static_cast<uint32_t>(tiling.kL0);
            uint32_t curKInner = static_cast<uint32_t>(tiling.kL0);
            uint32_t curKInnerKAL0 = static_cast<uint32_t>(tiling.kL0);
            if (kOffInner + curKInner > kOff + curKL1Fmap)
                curKInner = kOff + curKL1Fmap - kOffInner;
            if (kl0 == kl0End - 1) {
                curKInnerKAL0 = (kOff + curKL1Fmap) % static_cast<uint32_t>(tiling.kL0);
                curKInnerKAL0 = (curKInnerKAL0 == 0) ? static_cast<uint32_t>(tiling.kL0) : curKInnerKAL0;
                curKInner = static_cast<uint32_t>(AlignB(curKInnerKAL0, BlockCtx::GK0));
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
            // B0 does not depend on the fmap DMA: the weight was fully loaded and
            // synced once after loadWeight_, so only the A0 load waits for the AL1
            // chunk (once per Cin chunk, at its first K0 step).
            if constexpr (!isL0BFullLoad) {
                this->base_.loadBl0_(blockCtx, bl0, bl1, kOffInner, curKInner, nOff, curN);
            }
            if (kl0 == kl0Start) {
                WaitFlag<HardEvent::MTE2_MTE1>(relEv);
            }
            loadAl0Ib_(al1, al0, kOffInner - kOff, curKInnerKAL0, ctx, blockCtx.curInnerBatch, curMAlign, mapAl1Elems,
                       static_cast<uint32_t>(tiling.kL0));
            // Bias L1->BT after the L0 loads (avoids stalling AL0/BL0 on the BT copy's
            // scale move + M_MTE1 sync); still before the first Mmad.
            if (tiling.hasBias && btLoadedNOff != nOff) {
                if (!biasL1Waited) {
                    WaitFlag<HardEvent::MTE2_MTE1>(EVT_BIAS_DONE);
                    biasL1Waited = true;
                }
                this->base_.loadBiasToBt_(tiling, state.l1, nOff, curN);
                btLoadedNOff = nOff;
            }
            SetFlag<HardEvent::MTE1_M>(lev);
            WaitFlag<HardEvent::MTE1_M>(lev);
            if (kl0 == kl0End - 1) {
                SetFlag<HardEvent::MTE1_MTE2>(relEv);
            }

            mmadParams.k = curKInnerKAL0;
            if constexpr (isKernel1x1InnerBatch) {
                Mmad(cl0, al0, bl0, mmadParams); // one Mmad on the merged group matrix
            } else {
                const uint32_t srcBatchStride = curMAlign * static_cast<uint32_t>(tiling.kL0);
                const uint32_t dstBatchStride = curMAlign * mmadParams.n;
                for (uint32_t b = 0; b < blockCtx.curInnerBatch; b++) {
                    Mmad(cl0[b * dstBatchStride], al0[b * srcBatchStride], bl0, mmadParams);
                }
            }
            mmadParams.cmatrixInitVal = false;
            mmadParams.cmatrixSource = false;
            SetFlag<HardEvent::M_MTE1>(lev);
            state.l0pp++;
        }
    }
};

} // namespace small_conv

#endif // FM_PARTLOAD_INNER_BATCH_PROCESSOR_H
