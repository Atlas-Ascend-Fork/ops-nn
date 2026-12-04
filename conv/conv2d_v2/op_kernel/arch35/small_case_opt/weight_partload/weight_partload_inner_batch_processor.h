/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef WEIGHT_PARTLOAD_INNER_BATCH_PROCESSOR_H
#define WEIGHT_PARTLOAD_INNER_BATCH_PROCESSOR_H

#include "weight_partload_processor.h"
#include "../conv2d_inner_batch_tile_ops.h"

namespace small_conv {

template <typename BlockCtx, typename TilingData, typename Scheme, FmapLoadMode FmMode, bool OneBatch,
          int8_t InnerBatchMode>
struct WeightPartloadInnerBatchProcessor : WeightPartloadProcessor<BlockCtx, TilingData, Scheme, FmMode, OneBatch> {
    using Base = WeightPartloadProcessor<BlockCtx, TilingData, Scheme, FmMode, OneBatch>;
    using FmapT = typename BlockCtx::FmapT;
    using WeightT = typename BlockCtx::WeightT;
    using BiasT = typename BlockCtx::BiasT;
    using OutputT = typename BlockCtx::OutputT;
    using Output1T = typename BlockCtx::Output1T;
    using L0cT = typename BlockCtx::L0cT;
    using GroupCtx = WpGroupCtx<BlockCtx>;

    using Base::Bl1ElemPerBuf;
    using Base::CalcFmChunk;
    using Base::CinL1;
    using Base::FmBufCnt;
    using Base::FmBufOf;
    using Base::FmEv;
    using Base::FmTag;
    using Base::GK0;
    using Base::GK0Fmap;
    using Base::initMmadParams_;
    using Base::KBlkCnt;
    using Base::KStepFm;
    using Base::l1Layout_;
    using Base::loadBiasScale_;
    using Base::loadBiasToBt_;
    using Base::loadBl0Block_;
    using Base::loadWeightBlock_;
    using Base::LoadWeightBlockTo;
    using Base::NTileStep;
    using Base::scheme_;
    using Base::setupFmapGmBatch_;
    using Base::setupGm_;
    using Base::WEv;
    using Base::WtBufCnt;

    static constexpr bool isKernel1x1InnerBatch = InnerBatchMode ==
                                                  static_cast<int8_t>(ConvInnerBatch::KERNEL_1X1_MULTI_BATCH);

    LoadFmapChunkInnerBatchTool<BlockCtx, TilingData, InnerBatchMode> loadFmapChunkIb_;
    LoadAL0InnerBatchTool<BlockCtx, InnerBatchMode> loadAl0Ib_;
    CopyOutInnerBatchTool<BlockCtx, TilingData, InnerBatchMode> copyOut_;

    __aicore__ inline uint32_t Al1ElemPerBuf(const BlockCtx& blockCtx, const TilingData& tiling) const
    {
        FmapRange blockWindow = scheme_.ResolveBlockWindow(blockCtx, tiling);
        uint32_t innerBatchSlots = (static_cast<uint32_t>(tiling.innerBatch) > 1) ?
                                       static_cast<uint32_t>(tiling.innerBatch) :
                                       1;
        if constexpr (FmMode == FmapLoadMode::FULL) {
            return innerBatchSlots * blockWindow.curHi * blockWindow.orgWin * CinL1(blockCtx, tiling);
        } else {
            uint32_t maxHoRelEnd = scheme_.MaxChunkHoSpan(blockCtx, tiling);
            uint32_t maxHiL1 = maxHoRelEnd * tiling.strideH + tiling.dilationH * (tiling.kh - 1) + 1;
            uint32_t hinFull = static_cast<uint32_t>(tiling.hin) + tiling.padTop + tiling.padBottom;
            if (maxHiL1 > hinFull) {
                maxHiL1 = hinFull;
            }
            return innerBatchSlots * maxHiL1 * blockWindow.orgWin * CinL1(blockCtx, tiling);
        }
    }

    __aicore__ inline L1Layout MakeL1(const BlockCtx& blockCtx, const TilingData& tiling) const
    {
        return l1Layout_(tiling, FmBufCnt(tiling), Al1ElemPerBuf(blockCtx, tiling), Bl1ElemPerBuf(tiling),
                         WtBufCnt(tiling));
    }

    __aicore__ inline void operator()(const BlockCtx& blockCtx, const TilingData& tiling, GM_ADDR x, GM_ADDR filter,
                                      GM_ADDR bias, GM_ADDR y, const ExtendParams* ep) const
    {
        if (!blockCtx.active || blockCtx.actualCo == 0 || blockCtx.singleCoreBatch == 0) {
            return;
        }
        L1Layout l1 = this->MakeL1(blockCtx, tiling);

        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        SetFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF0);
        if (this->FmBufCnt(tiling) == DOUBLE_BUFFER_NUM) {
            SetFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF1);
        }
        SetFlag<HardEvent::MTE1_MTE2>(EVT_WP_W0);
        if (this->WtBufCnt(tiling) == DOUBLE_BUFFER_NUM) {
            SetFlag<HardEvent::MTE1_MTE2>(EVT_WP_W1);
        }

        uint32_t l0pp = 0;
        bool btUsed = false;
        SetFlag<HardEvent::FIX_M>(EVT_CL0_DONE);

        Process(blockCtx, tiling, l1, x, filter, bias, y, ep, l0pp, btUsed);

        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        WaitFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF0);
        if (this->FmBufCnt(tiling) == DOUBLE_BUFFER_NUM) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF1);
        }
        WaitFlag<HardEvent::MTE1_MTE2>(EVT_WP_W0);
        if (this->WtBufCnt(tiling) == DOUBLE_BUFFER_NUM) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVT_WP_W1);
        }
        WaitFlag<HardEvent::FIX_M>(EVT_CL0_DONE);
    }

protected:
    __aicore__ inline void Process(const BlockCtx& blockCtx, const TilingData& tiling, const L1Layout& l1, GM_ADDR x,
                                   GM_ADDR filter, GM_ADDR bias, GM_ADDR y, const ExtendParams* ep, uint32_t& l0pp,
                                   bool& btUsed) const
    {
        SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
        SetFlag<HardEvent::FIX_MTE2>(EVT_GROUP_SCALE_DONE);
        {
            GroupCtx gm;
            gm.y = y;
            gm.y1 = (tiling.dualOutput != 0) ? ep->y1 : y;
            gm.groupCoutOff = 0;
            gm.n1Total = static_cast<uint32_t>(AlignB(blockCtx.groupCoutStep, GN0)) / GN0;
            GlobalTensor<OutputT> outputGm;
            GlobalTensor<Output1T> output1Gm;
            this->setupGm_(blockCtx, tiling, x, filter, bias, y, ep, 0, 0, 0,
                           this->scheme_.OutBaseOff(blockCtx, tiling), gm.fmapGm, gm.filterGm, gm.biasGm, outputGm,
                           output1Gm, gm.scale0Gm, gm.scale1Gm, gm.reluWeight0Gm, gm.reluWeight1Gm);

            if (tiling.hasBias) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
            }
            bool biasL1Waited = false;
            bool needLoadBias = true;
            bool fixParamPending = false;

            WpFmCache fmCache = {
                {WP_INVALID_IDX, WP_INVALID_IDX}, {false, false}, {{}, {}}, {WP_INVALID_IDX, WP_INVALID_IDX}, 0};
            const uint32_t innerBatchTotal = (static_cast<uint32_t>(tiling.innerBatch) > 1) ?
                                                 static_cast<uint32_t>(tiling.innerBatch) :
                                                 1;
            const uint32_t loopBatch = static_cast<uint32_t>(
                CeilDiv(static_cast<uint32_t>(blockCtx.singleCoreBatch), innerBatchTotal));
            const uint32_t tail = static_cast<uint32_t>(blockCtx.singleCoreBatch) - (loopBatch - 1) * innerBatchTotal;
            bool weight0Ready = false;
            for (uint32_t batchGroupIdx = 0; batchGroupIdx < loopBatch; batchGroupIdx++) {
                blockCtx.curInnerBatch = (batchGroupIdx + 1 == loopBatch) ? tail : innerBatchTotal;
                blockCtx.curBatchIdx = blockCtx.batchStart + batchGroupIdx * innerBatchTotal;
                this->setupFmapGmBatch_(tiling, x, blockCtx.curBatchIdx, 0, gm.fmapGm);
                this->ProcessChunks(blockCtx, tiling, l1, gm, x, 0, batchGroupIdx, fmCache, l0pp, btUsed, biasL1Waited,
                                    needLoadBias, fixParamPending, weight0Ready);
            }
            if (tiling.hasBias) {
                SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
            }
            SetFlag<HardEvent::FIX_MTE2>(EVT_GROUP_SCALE_DONE);
        }
        WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
        WaitFlag<HardEvent::FIX_MTE2>(EVT_GROUP_SCALE_DONE);
    }

    __aicore__ inline void IssueFmLoad(const BlockCtx& blockCtx, const TilingData& tiling, const GroupCtx& gm,
                                       const L1Layout& l1, uint32_t buf, uint32_t fmChunk, uint32_t curHi,
                                       uint32_t hiLoadOff, uint32_t curWi, uint32_t wiLoadOff) const
    {
        uint32_t cinOff;
        uint32_t curCinOri;
        CalcFmChunk(tiling, CinL1(blockCtx, tiling), fmChunk, cinOff, curCinOri);
        LoadFmapChunk(blockCtx, tiling, gm.fmapGm, l1, buf, curHi, hiLoadOff, curWi, wiLoadOff, cinOff, curCinOri);
        SetFlag<HardEvent::MTE2_MTE1>(FmEv(buf));
    }

    __aicore__ inline void LoadFmapChunk(const BlockCtx& blockCtx, const TilingData& tiling,
                                         const GlobalTensor<FmapT>& fmapGm, const L1Layout& l1, uint32_t buf,
                                         uint32_t curHi, uint32_t hiLoadOff, uint32_t curWi, uint32_t wiLoadOff,
                                         uint32_t cinOff, uint32_t curCin) const
    {
        loadFmapChunkIb_(blockCtx, tiling, fmapGm, l1.al1BufBytes, l1.al1ElemCount / FmBufCnt(tiling), buf, curHi,
                         hiLoadOff, curWi, wiLoadOff, cinOff, curCin);
    }

    __aicore__ inline void ProcessChunks(const BlockCtx& blockCtx, const TilingData& tiling, const L1Layout& l1,
                                         GroupCtx& gm, GM_ADDR x, uint32_t groupChanOff, uint32_t batchIdx,
                                         WpFmCache& fmCache, uint32_t& l0pp, bool& btUsed, bool& biasL1Waited,
                                         bool& needLoadBias, bool& fixParamPending, bool& weight0Ready) const
    {
        if constexpr (FmMode == FmapLoadMode::FULL) {
            FmapRange blockWindow = scheme_.ResolveBlockWindow(blockCtx, tiling);
            WaitFlag<HardEvent::MTE1_MTE2>(FmEv(0));
            IssueFmLoad(blockCtx, tiling, gm, l1, 0, 0, blockWindow.curHi, blockWindow.hiStart, blockWindow.curWi,
                        blockWindow.wiStart);
            fmCache.loaded[0] = FmTag(fmCache.gen, 0);
            fmCache.pend[0] = true;
        }
        typename Scheme::ChunkIter chunkIter;
        SpatialChunk chunk;
        for (bool more = scheme_.ChunkFirst(blockCtx, tiling, chunkIter, chunk); more;
             more = scheme_.ChunkNext(blockCtx, tiling, chunkIter, chunk)) {
            WpNextUnit nextUnit = {false, false, 0, 0, 0, 0, 0, 1};
            if constexpr (FmMode != FmapLoadMode::FULL) {
                if (FmBufCnt(tiling) == DOUBLE_BUFFER_NUM) {
                    ChunkPeek peek;
                    if (scheme_.PeekNextWindow(blockCtx, tiling, chunkIter, peek)) {
                        nextUnit = {true,           false,      blockCtx.curBatchIdx, peek.curHi,
                                    peek.hiLoadOff, peek.curWi, peek.wiLoadOff,       blockCtx.curInnerBatch};
                    } else {
                        uint32_t nextBatch = 0;
                        uint32_t nextInnerBatch = 1;
                        bool hasNext = false;
                        const uint32_t innerBatchTotal = (static_cast<uint32_t>(tiling.innerBatch) > 1) ?
                                                             static_cast<uint32_t>(tiling.innerBatch) :
                                                             1;
                        const uint32_t loopBatch = static_cast<uint32_t>(
                            CeilDiv(static_cast<uint32_t>(blockCtx.singleCoreBatch), innerBatchTotal));
                        if (batchIdx + 1 < loopBatch) {
                            hasNext = true;
                            nextBatch = blockCtx.curBatchIdx + blockCtx.curInnerBatch;
                            const uint32_t tail = static_cast<uint32_t>(blockCtx.singleCoreBatch) -
                                                  (loopBatch - 1) * innerBatchTotal;
                            nextInnerBatch = (batchIdx + 2 == loopBatch) ? tail : innerBatchTotal;
                        }
                        if (hasNext) {
                            ChunkPeek first;
                            scheme_.FirstChunkWindow(blockCtx, tiling, first);
                            nextUnit = {true,
                                        true,
                                        nextBatch,
                                        first.curHi,
                                        first.hiLoadOff,
                                        first.curWi,
                                        first.wiLoadOff,
                                        nextInnerBatch};
                        }
                    }
                }
            }

            ProcessTiles(blockCtx, tiling, l1, gm, x, groupChanOff, chunk, nextUnit, fmCache, l0pp, btUsed,
                         biasL1Waited, needLoadBias, fixParamPending, weight0Ready);
            fmCache.gen++;
        }
        if constexpr (FmMode == FmapLoadMode::FULL) {
            SetFlag<HardEvent::MTE1_MTE2>(FmEv(0));
            fmCache.loaded[0] = WP_INVALID_IDX;
        }
    }

    __aicore__ inline void ProcessTiles(const BlockCtx& blockCtx, const TilingData& tiling, const L1Layout& l1,
                                        GroupCtx& gm, GM_ADDR x, uint32_t groupChanOff, const SpatialChunk& chunk,
                                        const WpNextUnit& nextUnit, WpFmCache& fmCache, uint32_t& l0pp, bool& btUsed,
                                        bool& biasL1Waited, bool& needLoadBias, bool& fixParamPending,
                                        bool& weight0Ready) const
    {
        const uint64_t fpDnStrideHwOut = static_cast<uint64_t>(tiling.hout) * tiling.wout;
        const uint64_t fpEffectiveCout = (tiling.strideWriteDstStride != 0) ? tiling.total_shape_cout : tiling.cout;
        const uint32_t fpDnNum = blockCtx.curInnerBatch;
        const uint32_t fpDstDnStride = BlockCtx::isNHWCout ? static_cast<uint32_t>(fpDnStrideHwOut) :
                                                             static_cast<uint32_t>(fpDnStrideHwOut * fpEffectiveCout);
        const uint32_t maxMAlign = static_cast<uint32_t>(AlignB(static_cast<uint32_t>(blockCtx.hoL0), GM0));
        uint32_t nTileStep = NTileStep(tiling);
        if (blockCtx.curInnerBatch > 0 && maxMAlign > 0) {
            uint32_t nCap = static_cast<uint32_t>(BlockCtx::L0C_ELEMS) / (blockCtx.curInnerBatch * maxMAlign);
            nCap = (nCap / GN0) * GN0;
            if (nCap < GN0) {
                nCap = GN0;
            }
            if (nTileStep > nCap) {
                nTileStep = nCap;
            }
        }
        for (uint32_t nBlkIdx = 0;
             nBlkIdx < (static_cast<uint32_t>(CeilDiv(blockCtx.actualCo, static_cast<uint32_t>(tiling.nBL1))));
             nBlkIdx++) {
            uint32_t nBlkStart = nBlkIdx * static_cast<uint32_t>(tiling.nBL1);
            uint32_t curNBlk = blockCtx.actualCo - nBlkStart;
            if (curNBlk > static_cast<uint32_t>(tiling.nBL1)) {
                curNBlk = static_cast<uint32_t>(tiling.nBL1);
            }
            for (uint32_t nTileOff = 0; nTileOff < curNBlk; nTileOff += nTileStep) {
                uint32_t curN = curNBlk - nTileOff;
                if (curN > nTileStep) {
                    curN = nTileStep;
                }
                uint32_t nOff = nBlkStart + nTileOff;
                uint32_t n1Tile = static_cast<uint32_t>(AlignB(curN, GN0)) / GN0;
                bool lastTile = (nBlkIdx + 1 == (static_cast<uint32_t>(
                                                    CeilDiv(blockCtx.actualCo, static_cast<uint32_t>(tiling.nBL1))))) &&
                                (nTileOff + nTileStep >= curNBlk);

                LocalTensor<L0cT> cl0(TPosition::CO1, 0, BlockCtx::L0C_ELEMS);
                MmadParams mmadParams;
                if constexpr (isKernel1x1InnerBatch) {
                    initMmadParams_(tiling, mmadParams, chunk.curM, n1Tile * GN0, blockCtx.curInnerBatch, true);
                } else {
                    initMmadParams_(tiling, mmadParams, chunk.curMAlign, n1Tile * GN0, blockCtx.curInnerBatch, false);
                    mmadParams.m = chunk.curMAlign;
                }
                mmadParams.unitFlag = UNIT_FLAG_DISABLE;
                WaitFlag<HardEvent::FIX_M>(EVT_CL0_DONE);

                uint32_t wLoaded[DOUBLE_BUFFER_NUM] = {WP_INVALID_IDX, WP_INVALID_IDX};
                bool wPend[DOUBLE_BUFFER_NUM] = {false, false};
                if (weight0Ready && nBlkIdx == 0 && nTileOff == 0) {
                    wLoaded[0] = 0;
                    wPend[0] = true;
                    weight0Ready = false;
                }

                for (uint32_t kBlk = 0; kBlk < KBlkCnt(blockCtx, tiling); kBlk++) {
                    uint32_t kBlkOff = kBlk * static_cast<uint32_t>(tiling.kBL1);
                    uint32_t curKBlk = blockCtx.kTotalFmap - kBlkOff;
                    if (curKBlk > static_cast<uint32_t>(tiling.kBL1)) {
                        curKBlk = static_cast<uint32_t>(tiling.kBL1);
                    }
                    uint32_t wbuf = kBlk % WtBufCnt(tiling);
                    if (wLoaded[wbuf] != kBlk) {
                        WaitFlag<HardEvent::MTE1_MTE2>(WEv(wbuf));
                        LoadWeightBlockTo(blockCtx, tiling, gm, l1, kBlkOff, curKBlk, nOff, n1Tile, wbuf);
                        SetFlag<HardEvent::MTE2_MTE1>(WEv(wbuf));
                        wLoaded[wbuf] = kBlk;
                        wPend[wbuf] = true;
                    }
                    if (needLoadBias) {
                        WaitFlag<HardEvent::FIX_MTE2>(EVT_GROUP_SCALE_DONE);
                        loadBiasScale_(blockCtx, tiling, gm.biasGm, gm.scale0Gm, gm.scale1Gm, gm.reluWeight0Gm,
                                       gm.reluWeight1Gm, l1);
                        SetFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
                        needLoadBias = false;
                        fixParamPending = true;
                    }
                    if (WtBufCnt(tiling) == DOUBLE_BUFFER_NUM && kBlk + 1 < KBlkCnt(blockCtx, tiling) &&
                        wLoaded[(kBlk + 1) & 1] != kBlk + 1) {
                        uint32_t nextOff = (kBlk + 1) * static_cast<uint32_t>(tiling.kBL1);
                        uint32_t nextK = blockCtx.kTotalFmap - nextOff;
                        if (nextK > static_cast<uint32_t>(tiling.kBL1)) {
                            nextK = static_cast<uint32_t>(tiling.kBL1);
                        }
                        WaitFlag<HardEvent::MTE1_MTE2>(WEv((kBlk + 1) & 1));
                        LoadWeightBlockTo(blockCtx, tiling, gm, l1, nextOff, nextK, nOff, n1Tile, (kBlk + 1) & 1);
                        SetFlag<HardEvent::MTE2_MTE1>(WEv((kBlk + 1) & 1));
                        wLoaded[(kBlk + 1) & 1] = kBlk + 1;
                        wPend[(kBlk + 1) & 1] = true;
                    }

                    uint32_t kCur = kBlkOff;
                    uint32_t kEnd = kBlkOff + curKBlk;
                    while (kCur < kEnd) {
                        uint32_t fmChunk = 0;
                        uint32_t chunkEnd = blockCtx.kTotalFmap;
                        if constexpr (FmMode != FmapLoadMode::FULL) {
                            fmChunk = kCur / KStepFm(blockCtx, tiling);
                            chunkEnd = (fmChunk + 1) * KStepFm(blockCtx, tiling);
                            if (chunkEnd > blockCtx.kTotalFmap) {
                                chunkEnd = blockCtx.kTotalFmap;
                            }
                        }
                        uint32_t runEnd = chunkEnd < kEnd ? chunkEnd : kEnd;
                        uint32_t fbuf = FmBufOf(tiling, fmChunk);
                        uint32_t tag = FmTag(fmCache.gen, fmChunk);
                        if constexpr (FmMode != FmapLoadMode::FULL) {
                            if (fmCache.loaded[fbuf] != tag) {
                                WaitFlag<HardEvent::MTE1_MTE2>(FmEv(fbuf));
                                IssueFmLoad(blockCtx, tiling, gm, l1, fbuf, fmChunk, chunk.curHi, chunk.hiLoadOff,
                                            chunk.curWi, chunk.wiLoadOff);
                                fmCache.loaded[fbuf] = tag;
                                fmCache.pend[fbuf] = true;
                            }
                            if (FmBufCnt(tiling) == DOUBLE_BUFFER_NUM && runEnd < blockCtx.kTotalFmap) {
                                uint32_t nextChunk = runEnd / KStepFm(blockCtx, tiling);
                                uint32_t nextBuf = FmBufOf(tiling, nextChunk);
                                uint32_t nextTag = FmTag(fmCache.gen, nextChunk);
                                if (fmCache.loaded[nextBuf] != nextTag) {
                                    WaitFlag<HardEvent::MTE1_MTE2>(FmEv(nextBuf));
                                    IssueFmLoad(blockCtx, tiling, gm, l1, nextBuf, nextChunk, chunk.curHi,
                                                chunk.hiLoadOff, chunk.curWi, chunk.wiLoadOff);
                                    fmCache.loaded[nextBuf] = nextTag;
                                    fmCache.pend[nextBuf] = true;
                                }
                            }
                        }
                        uint32_t cinOff;
                        uint32_t curCinOri;
                        CalcFmChunk(tiling, CinL1(blockCtx, tiling), fmChunk, cinOff, curCinOri);
                        if (fmCache.ctxTag[fbuf] != tag) {
                            if constexpr (FmMode == FmapLoadMode::FULL) {
                                FmapRange blockWindow = scheme_.ResolveBlockWindow(blockCtx, tiling);
                                uint8_t padList[PAD_LIST_NUM] = {static_cast<uint8_t>(blockWindow.padLeft),
                                                                 static_cast<uint8_t>(blockWindow.padRight),
                                                                 static_cast<uint8_t>(blockWindow.padTop),
                                                                 static_cast<uint8_t>(PAD_BOTTOM_VALUE)};
                                uint32_t fmatHi = blockWindow.curHi;
                                uint32_t mExt = chunk.curMAlign;
                                if constexpr (isKernel1x1InnerBatch) {
                                    fmatHi = blockWindow.curHi * blockCtx.curInnerBatch;
                                    mExt = static_cast<uint32_t>(AlignB(blockCtx.curInnerBatch * chunk.curM, GM0));
                                }
                                Load3DSetFMatrixCal(fmatHi, blockWindow.orgWin, padList);
                                Load3DSetPaddingCal(tiling.offsetx);
                                Load3DCtx ctx;
                                UnionDataXt xt;
                                xt.n = static_cast<uint64_t>(tiling.unionDataXt);
                                xt.bf.channelSize = AlignB(curCinOri, GK0Fmap);
                                ctx.xtBase = xt.n;
                                UnionDataXm xm;
                                xm.n = 0;
                                xm.bf.mExtension_ = mExt;
                                xm.bf.mStartPt_ = chunk.blockWinPosM;
                                ctx.xmTmp = xm.n;
                                SetLoadDataRepeatWithStride(
                                    LoadDataRepeatParamWithStride(0, 1, 0, static_cast<uint16_t>(mExt / GM0)));
                                fmCache.ctx[fbuf] = ctx;
                            } else {
                                fmCache.ctx[fbuf] = MakeInnerBatchChunk3DCtx<TilingData, InnerBatchMode>(
                                    tiling, chunk, AlignB(curCinOri, GK0Fmap), blockCtx.curInnerBatch);
                            }
                            fmCache.ctxTag[fbuf] = tag;
                        }

                        LocalTensor<FmapT> al1(TPosition::A1, fbuf * l1.al1BufBytes,
                                               l1.al1ElemCount / FmBufCnt(tiling));
                        LocalTensor<WeightT> bl1(TPosition::B1,
                                                 l1.bl1OffBytes + wbuf * Bl1ElemPerBuf(tiling) * sizeof(WeightT),
                                                 Bl1ElemPerBuf(tiling));
                        bool releaseFm = (FmMode != FmapLoadMode::FULL) && (runEnd == chunkEnd) &&
                                         (lastTile ||
                                          (static_cast<uint32_t>(CeilDiv(
                                              blockCtx.kTotalFmap, KStepFm(blockCtx, tiling)))) > FmBufCnt(tiling));
                        bool releaseW = (runEnd == kEnd);
                        bool isFirstRun = (kBlk == 0) && (kCur == kBlkOff);
                        bool isWalkEnd = (runEnd == blockCtx.kTotalFmap);
                        uint32_t mapAl1Elems = 0;
                        if constexpr (!isKernel1x1InnerBatch) {
                            uint32_t mRows;
                            if constexpr (FmMode == FmapLoadMode::FULL) {
                                FmapRange bw = scheme_.ResolveBlockWindow(blockCtx, tiling);
                                mRows = bw.curHi * bw.orgWin;
                            } else {
                                mRows = chunk.curHi * chunk.curWi;
                            }
                            mapAl1Elems = static_cast<uint32_t>(AlignB(curCinOri, GK0Fmap)) * mRows;
                        }
                        MmadAccumulateTile(tiling, l1, al1, bl1, cl0, mmadParams, fmCache.ctx[fbuf],
                                           kCur - fmChunk * KStepFm(blockCtx, tiling), kCur - kBlkOff, runEnd - kCur,
                                           nOff, curN, n1Tile, isFirstRun, isWalkEnd, l0pp, btUsed, biasL1Waited,
                                           blockCtx.curInnerBatch, chunk.curMAlign, mapAl1Elems, fbuf, wbuf,
                                           fmCache.pend[fbuf], wPend[wbuf]);
                        if (releaseFm) {
                            SetFlag<HardEvent::MTE1_MTE2>(FmEv(fbuf));
                            fmCache.loaded[fbuf] = WP_INVALID_IDX;
                        }
                        if (releaseW) {
                            SetFlag<HardEvent::MTE1_MTE2>(WEv(wbuf));
                            wLoaded[wbuf] = WP_INVALID_IDX;
                        }
                        if (isWalkEnd && lastTile && nextUnit.isBatch && WtBufCnt(tiling) == DOUBLE_BUFFER_NUM) {
                            uint32_t firstK = blockCtx.kTotalFmap < static_cast<uint32_t>(tiling.kBL1) ?
                                                  blockCtx.kTotalFmap :
                                                  static_cast<uint32_t>(tiling.kBL1);
                            uint32_t nextCurN = nTileStep < blockCtx.actualCo ? nTileStep : blockCtx.actualCo;
                            uint32_t nextN1Tile = static_cast<uint32_t>(AlignB(nextCurN, GN0)) / GN0;
                            WaitFlag<HardEvent::MTE1_MTE2>(WEv(0));
                            LoadWeightBlockTo(blockCtx, tiling, gm, l1, 0, firstK, 0, nextN1Tile, 0);
                            SetFlag<HardEvent::MTE2_MTE1>(WEv(0));
                            weight0Ready = true;
                        }
                        if (isWalkEnd && lastTile && nextUnit.valid) {
                            uint32_t nextTag = FmTag(fmCache.gen + 1, 0);
                            if (fmCache.loaded[0] != nextTag) {
                                BlockCtx bcPre = blockCtx;
                                bcPre.curInnerBatch = nextUnit.nextInnerBatch;
                                bcPre.curBatchIdx = nextUnit.nextBatchIdx;
                                if (nextUnit.isBatch) {
                                    setupFmapGmBatch_(tiling, x, nextUnit.nextBatchIdx, groupChanOff, gm.fmapGm);
                                }
                                WaitFlag<HardEvent::MTE1_MTE2>(FmEv(0));
                                uint32_t cinOff;
                                uint32_t curCinOri;
                                CalcFmChunk(tiling, CinL1(blockCtx, tiling), 0, cinOff, curCinOri);
                                LoadFmapChunk(bcPre, tiling, gm.fmapGm, l1, 0, nextUnit.curHi, nextUnit.hiLoadOff,
                                              nextUnit.curWi, nextUnit.wiLoadOff, cinOff, curCinOri);
                                SetFlag<HardEvent::MTE2_MTE1>(FmEv(0));
                                if (nextUnit.isBatch) {
                                    setupFmapGmBatch_(tiling, x, blockCtx.curBatchIdx, groupChanOff, gm.fmapGm);
                                }
                                fmCache.loaded[0] = nextTag;
                                fmCache.pend[0] = true;
                            }
                        }
                        kCur = runEnd;
                    }
                }

                if (fixParamPending) {
                    WaitFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
                    fixParamPending = false;
                }

                SetFlag<HardEvent::M_FIX>(EVT_CL0_DONE);
                WaitFlag<HardEvent::M_FIX>(EVT_CL0_DONE);
                copyOut_.template DoCopyOut<OutputT, 0>(
                    blockCtx, tiling, gm.y, cl0, l1, chunk.outOff, chunk.fpMSize, chunk.curMAlign, curN, fpDnNum,
                    fpDstDnStride, nOff, gm.groupCoutOff, gm.scale0Gm, gm.scale1Gm, gm.reluWeight0Gm, gm.reluWeight1Gm);
                if (tiling.dualOutput) {
                    copyOut_.template DoCopyOut<Output1T, 1>(blockCtx, tiling, gm.y1, cl0, l1, chunk.outOff,
                                                             chunk.fpMSize, chunk.curMAlign, curN, fpDnNum,
                                                             fpDstDnStride, nOff, gm.groupCoutOff, gm.scale0Gm,
                                                             gm.scale1Gm, gm.reluWeight0Gm, gm.reluWeight1Gm);
                }
                SetFlag<HardEvent::FIX_M>(EVT_CL0_DONE);
            }
        }
    }

    __aicore__ inline void MmadAccumulateTile(const TilingData& tiling, const L1Layout& l1, LocalTensor<FmapT>& al1,
                                              LocalTensor<WeightT>& bl1, LocalTensor<L0cT>& cl0, MmadParams& mmadParams,
                                              const Load3DCtx& ctx, uint32_t relKOff, uint32_t bRelKOff, uint32_t kLen,
                                              uint32_t nOff, uint32_t curN, uint32_t n1Tile, bool isFirstRun,
                                              bool isLastRun, uint32_t& l0pp, bool& btUsed, bool& biasL1Waited,
                                              uint32_t innerBatch, uint32_t curMAlign, uint32_t mapAl1Elems,
                                              uint32_t fbuf, uint32_t wbuf, bool& fmPend, bool& wPend) const
    {
        uint32_t kL0 = static_cast<uint32_t>(tiling.kL0);
        if (curMAlign > 0 && innerBatch > 0) {
            uint32_t al0Cap = static_cast<uint32_t>(BlockCtx::AL0_BUF_ELEMS) / (innerBatch * curMAlign);
            al0Cap = (al0Cap / GK0) * GK0;
            if (al0Cap < GK0) {
                al0Cap = GK0;
            }
            if (kL0 > al0Cap) {
                kL0 = al0Cap;
            }
        }
        const uint32_t kl0Iters = static_cast<uint32_t>(CeilDiv(kLen, kL0));
        const bool aPp = (tiling.pBufferFlag & WP_L0A_PP_FLAG) != 0;
        const bool bPp = (tiling.pBufferFlag & WP_L0B_PP_FLAG) != 0;
        const bool anyPp = aPp || bPp;
        for (uint32_t kl0Iter = 0; kl0Iter < kl0Iters; kl0Iter++) {
            uint32_t kOff = kl0Iter * kL0;
            uint32_t curKInner = (kOff + kL0 > kLen) ? (kLen - kOff) : kL0;
            uint32_t curKAL0 = curKInner;
            if (isLastRun && kl0Iter + 1 == kl0Iters) {
                curKAL0 = kLen - kOff;
                curKInner = static_cast<uint32_t>(AlignB(curKAL0, GK0));
            }

            uint32_t pp = l0pp & 1;
            event_t ev = anyPp ? static_cast<event_t>(pp) : static_cast<event_t>(L0_SYBC_DB_CLOSE);
            LocalTensor<FmapT> al0(TPosition::A2, aPp ? pp * AL0_BUF_BYTES : 0,
                                   aPp ? BlockCtx::AL0_BUF_ELEMS : static_cast<uint32_t>(ASC_L0A_SIZE) / sizeof(FmapT));
            LocalTensor<WeightT> bl0(
                TPosition::B2, bPp ? pp * BL0_BUF_BYTES : 0,
                bPp ? BlockCtx::BL0_BUF_ELEMS : static_cast<uint32_t>(ASC_L0B_SIZE) / sizeof(WeightT));

            WaitFlag<HardEvent::M_MTE1>(ev);
            if (!aPp) {
                if (anyPp) {
                    event_t e = static_cast<event_t>(pp ^ 1);
                    WaitFlag<HardEvent::M_MTE1>(e);
                    SetFlag<HardEvent::M_MTE1>(e);
                }
            }
            if (fmPend) {
                WaitFlag<HardEvent::MTE2_MTE1>(FmEv(fbuf));
                fmPend = false;
            }
            loadAl0Ib_(al1, al0, relKOff + kOff, curKAL0, ctx, innerBatch, curMAlign, mapAl1Elems, kL0);
            if (!bPp) {
                if (anyPp) {
                    event_t e = static_cast<event_t>(pp ^ 1);
                    WaitFlag<HardEvent::M_MTE1>(e);
                    SetFlag<HardEvent::M_MTE1>(e);
                }
            }
            if (wPend) {
                WaitFlag<HardEvent::MTE2_MTE1>(WEv(wbuf));
                wPend = false;
            }
            loadBl0Block_(bl0, bl1, bRelKOff + kOff, curKInner, n1Tile);
            if (tiling.hasBias) {
                if (!biasL1Waited) {
                    WaitFlag<HardEvent::MTE2_MTE1>(EVT_BIAS_DONE);
                    biasL1Waited = true;
                }
                if (isFirstRun && kl0Iter == 0) {
                    if (btUsed) {
                        SetFlag<HardEvent::M_MTE1>(EVT_WP_BT_SYNC);
                        WaitFlag<HardEvent::M_MTE1>(EVT_WP_BT_SYNC);
                    }
                    loadBiasToBt_(tiling, l1, nOff, curN);
                    btUsed = true;
                }
            }
            SetFlag<HardEvent::MTE1_M>(ev);
            WaitFlag<HardEvent::MTE1_M>(ev);

            mmadParams.k = curKAL0;
            mmadParams.unitFlag = UNIT_FLAG_DISABLE;
            if constexpr (isKernel1x1InnerBatch) {
                Mmad(cl0, al0, bl0, mmadParams); // one Mmad on the merged matrix
            } else {
                const uint32_t srcBatchStride = curMAlign * kL0;
                const uint32_t dstBatchStride = curMAlign * mmadParams.n;
                for (uint32_t b = 0; b < innerBatch; b++) {
                    Mmad(cl0[b * dstBatchStride], al0[b * srcBatchStride], bl0, mmadParams);
                }
            }
            mmadParams.cmatrixInitVal = false;
            mmadParams.cmatrixSource = false;
            SetFlag<HardEvent::M_MTE1>(ev);
            l0pp++;
        }
    }
};

} // namespace small_conv

#endif
