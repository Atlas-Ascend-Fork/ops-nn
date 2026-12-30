/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// UB fusion variant of the smallkernel fm_partload template of this chip.
#ifndef FM_PARTLOAD_PIPELINE_UB_5162_H
#define FM_PARTLOAD_PIPELINE_UB_5162_H

#include "fm_partload_pipeline_5162.h"
#include "../conv2d_small_kernel_ub_flow_5162.h"
#include "fm_partload_common_5162.h"

namespace small_conv_5162_ub {
using namespace small_conv_5162;
using small_conv_5162_fm::FmPartloadProcessor5162;

using namespace AscendC;
using namespace conv;

using small_conv::ChunkPeek;
using small_conv::FmapRange;
using small_conv::GN0;
using small_conv::GroupPlan;
using small_conv::LoadChannelWiseL1FullLoad;
using small_conv::LoadWeightL1Tool;
using small_conv::SetupFmapGmBatchTool;
using small_conv::SetupGmTool;
using small_conv::SpatialChunk;

template <typename BlockCtx, typename TilingData, typename Scheme, bool EnableUbPost = false>
struct FmPartloadProcessorUb5162 : public FmPartloadProcessor5162<BlockCtx, TilingData, Scheme>,
                                   public UbFlowBase5162<BlockCtx, TilingData, Scheme, EnableUbPost>,
                                   public FmPartloadCommon5162<BlockCtx, TilingData, Scheme> {
    using Base = FmPartloadProcessor5162<BlockCtx, TilingData, Scheme>;
    using Base::copyOut_;
    using Base::GK0;
    using Base::GK0Fmap;
    using Base::loadBiasToBt_;
    using Base::loadBl0_;
    using Base::loadWeight_;
    using Base::scheme_;
    using Base::setupFmapGmBatch_;
    using Base::setupGm_;
    using typename Base::BiasT;
    using typename Base::FmapT;
    using typename Base::L0cT;
    using typename Base::Output1T;
    using typename Base::OutputT;
    using typename Base::WeightT;
    using UbFlowBase5162<BlockCtx, TilingData, Scheme, EnableUbPost>::compute_;
    using UbFlowBase5162<BlockCtx, TilingData, Scheme, EnableUbPost>::initConvFix_;
    using FmCommon = FmPartloadCommon5162<BlockCtx, TilingData, Scheme>;
    using FmCommon::A1FreeEv;
    using FmCommon::A1ReadyEv;
    using FmCommon::AdvanceA1BufferAfterTile;
    using FmCommon::ChunkRange;
    using FmCommon::ConfigPpbForTile;
    using FmCommon::EnsureA1Block0Loaded;
    using FmCommon::InitScalarPostProc;
    using FmCommon::IssueBtCopyForTile;
    using FmCommon::IssuePpbCopiesForTile;
    using FmCommon::PrefetchFmapBlock;
    using FmCommon::PrefetchNextA1BlockAfterStep;
    using FmCommon::PrefetchNextUnitA1AfterTiles;
    using FmCommon::PrefetchNextUnitRows;
    using FmCommon::PrelaunchUbPostAdd;
    using FmCommon::ReleaseA1BlockAfterStep;
    using FmCommon::ReloadSingleBufferA1Block;
    __aicore__ inline void SetL0CStride(uint32_t curHo, uint32_t curWo, bool isLast) const
    {
        uint32_t factor = isLast ? 1u : static_cast<uint32_t>(sizeof(L0cT) / sizeof(UbFp16T));
        ConvStrideBitModeParams strideParams;
        strideParams.SetLoop3DstStride(curWo * factor);
        strideParams.SetLoop4DstStride(curHo * curWo * factor);
        SetConvStridePara(strideParams);
    }

    __aicore__ inline bool LoadGroupL1(uint32_t groupIter, const BlockCtx& blockCtx, const TilingData& tiling,
                                       GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y, const ExtendParams* ep,
                                       bool& vecQuant, bool& vecRelu, bool& vecQuant1, bool& vecRelu1,
                                       LocalTensor<WeightT>& bl1, LocalTensor<BiasT>& biasL1,
                                       LocalTensor<uint64_t>& scaleL1, LocalTensor<float>& reluL1,
                                       LocalTensor<uint64_t>& scale1L1, LocalTensor<float>& relu1L1,
                                       GroupPlan& groupPlan, GlobalTensor<FmapT>& fmapGm, bool& hasBias) const
    {
        groupPlan = scheme_.GroupAt(blockCtx, tiling, groupIter);
        if (!groupPlan.valid) {
            return false;
        }
        blockCtx.actualCo = groupPlan.actualCo;
        if (blockCtx.actualCo == 0) {
            return false;
        }
        GlobalTensor<WeightT> filterGm;
        GlobalTensor<BiasT> biasGm;
        GlobalTensor<OutputT> outputGm;
        GlobalTensor<Output1T> output1Gm;
        GlobalTensor<uint64_t> scale0Gm;
        GlobalTensor<uint64_t> scale1Gm;
        GlobalTensor<float> reluWeight0Gm;
        GlobalTensor<float> reluWeight1Gm;
        setupGm_(blockCtx, tiling, x, filter, bias, y, ep, groupIter, groupPlan.groupCoutOff, groupPlan.groupChanOff,
                 scheme_.OutBaseOff(blockCtx, tiling), fmapGm, filterGm, biasGm, outputGm, output1Gm, scale0Gm,
                 scale1Gm, reluWeight0Gm, reluWeight1Gm);
        loadWeight_(blockCtx, tiling, filterGm, bl1);
        SetFlag<HardEvent::MTE2_MTE1>(EVT5162_BL1_DONE);
        if (hasBias) {
            LoadChannelWiseL1FullLoad<BiasT>(biasL1, biasGm[0], blockCtx.actualCo);
        }
        if (vecQuant) {
            LoadChannelWiseL1FullLoad<uint64_t>(scaleL1, scale0Gm[0], blockCtx.actualCo);
        }
        if (vecRelu) {
            LoadChannelWiseL1FullLoad<float>(reluL1, reluWeight0Gm[0], blockCtx.actualCo);
        }
        if (vecQuant1) {
            LoadChannelWiseL1FullLoad<uint64_t>(scale1L1, scale1Gm[0], blockCtx.actualCo);
        }
        if (vecRelu1) {
            LoadChannelWiseL1FullLoad<float>(relu1L1, reluWeight1Gm[0], blockCtx.actualCo);
        }
        if (hasBias || vecQuant || vecRelu || vecQuant1 || vecRelu1) {
            SetFlag<HardEvent::MTE2_MTE1>(EVT5162_BIAS_L1_DONE);
        }
        return true;
    }

    __aicore__ inline void BeginBatch(uint32_t batchIdx, const BlockCtx& blockCtx, const TilingData& tiling, GM_ADDR x,
                                      GroupPlan& groupPlan, GlobalTensor<FmapT>& fmapGm) const
    {
        blockCtx.curBatchIdx = blockCtx.batchStart + batchIdx;
        setupFmapGmBatch_(tiling, x, blockCtx.curBatchIdx, groupPlan.groupChanOff, fmapGm);
    }

    __aicore__ inline void BeginChunk(const BlockCtx& blockCtx, const TilingData& tiling, uint32_t& windowElems,
                                      typename Scheme::ChunkIter& chunkIter, SpatialChunk& chunk, uint32_t& curHo,
                                      uint32_t& curWo) const
    {
        curHo = blockCtx.hoL0;
        if (chunkIter.hoOff + curHo > blockCtx.actualHo) {
            curHo = blockCtx.actualHo - chunkIter.hoOff;
        }
        curWo = blockCtx.woL0;
        if (chunkIter.woOff + curWo > blockCtx.actualWo) {
            curWo = blockCtx.actualWo - chunkIter.woOff;
        }
        initConvFix_.SetFMatrixWindow(ChunkRange(blockCtx, tiling, chunk, chunkIter, curHo), tiling);
        initConvFix_.SetChunkStepPos(curHo, curWo, 0, 0, tiling);
        windowElems = chunk.curHi * chunk.curWi;
    }

    __aicore__ inline void BeginNTile(uint32_t nOff, uint32_t batchIdx, const BlockCtx& blockCtx,
                                      const TilingData& tiling, typename Scheme::ChunkIter& chunkIter, uint32_t& curN,
                                      bool& firstNTile, bool& lastNTile, bool& hasNextN, ChunkPeek& nextChunkPeek,
                                      bool& hasNextChunk, bool& hasNextBatch, bool& hasNextUnit) const
    {
        curN = tiling.nL0;
        if (nOff + curN > blockCtx.actualCo) {
            curN = blockCtx.actualCo - nOff;
        }
        firstNTile = (nOff == 0);
        lastNTile = (nOff + tiling.nL0 >= blockCtx.actualCo);
        hasNextN = !lastNTile;
        hasNextChunk = scheme_.PeekNextWindow(blockCtx, tiling, chunkIter, nextChunkPeek);
        hasNextBatch = (batchIdx + 1 < blockCtx.singleCoreBatch);
        hasNextUnit = hasNextN || hasNextChunk || hasNextBatch;
    }

    __aicore__ inline void PrefetchA1(uint32_t batchIdx, uint32_t nOff, const BlockCtx& blockCtx,
                                      const TilingData& tiling, GM_ADDR x, GroupPlan& groupPlan,
                                      GlobalTensor<FmapT>& fmapGm, SpatialChunk& chunk, uint32_t& cinL1,
                                      uint32_t& al1Elems, LocalTensor<FmapT>& al1Base, uint32_t& al1Block0Buf,
                                      bool& al1Block0Loaded, bool& a1FullK, bool& a1NextPartPending,
                                      uint32_t& a1NextPartBuf, uint32_t& a1NextPartStart, uint32_t& a1NextPartHi,
                                      uint32_t& a1NextPartHiOff, uint32_t& a1NextPartWi, uint32_t& a1NextPartWiOff,
                                      bool& a1NextPartNextBatch, bool& a1NextStarted, bool& firstNTile,
                                      ChunkPeek& nextChunkPeek, bool& hasNextChunk, bool& hasNextBatch) const
    {
        if (a1FullK) {
            if (firstNTile) {
                if (!al1Block0Loaded) {
                    WaitFlag<HardEvent::M_MTE2>(A1FreeEv(al1Block0Buf));
                    PrefetchFmapBlock(tiling, fmapGm, al1Base, al1Block0Buf, 0, al1Elems, cinL1, chunk.curHi,
                                      chunk.hiLoadOff, chunk.curWi, chunk.wiLoadOff);
                    SetFlag<HardEvent::MTE2_M>(A1ReadyEv(al1Block0Buf));
                    al1Block0Loaded = true;
                }
                if (hasNextChunk || hasNextBatch) {
                    uint32_t nextBuf = al1Block0Buf ^ 1u;
                    a1NextPartNextBatch = !hasNextChunk;
                    if (hasNextChunk) {
                        a1NextPartHi = nextChunkPeek.curHi;
                        a1NextPartHiOff = nextChunkPeek.hiLoadOff;
                        a1NextPartWi = nextChunkPeek.curWi;
                        a1NextPartWiOff = nextChunkPeek.wiLoadOff;
                    } else {
                        ChunkPeek firstChunkPeek;
                        scheme_.FirstChunkWindow(blockCtx, tiling, firstChunkPeek);
                        a1NextPartHi = firstChunkPeek.curHi;
                        a1NextPartHiOff = firstChunkPeek.hiLoadOff;
                        a1NextPartWi = firstChunkPeek.curWi;
                        a1NextPartWiOff = firstChunkPeek.wiLoadOff;
                    }
                    WaitFlag<HardEvent::M_MTE2>(A1FreeEv(nextBuf));
                    uint32_t rows0 = (a1NextPartHi + 1U) / 2U;
                    PrefetchNextUnitRows(x, blockCtx.curBatchIdx, blockCtx.batchStart + batchIdx + 1,
                                         groupPlan.groupChanOff, tiling, fmapGm, al1Base, nextBuf, al1Elems, cinL1,
                                         a1NextPartHi, a1NextPartHiOff, a1NextPartWi, a1NextPartWiOff,
                                         a1NextPartNextBatch, 0, rows0);
                    a1NextPartBuf = nextBuf;
                    a1NextPartStart = rows0;
                    a1NextPartPending = (rows0 < a1NextPartHi);
                    if (!a1NextPartPending) {
                        SetFlag<HardEvent::MTE2_M>(A1ReadyEv(nextBuf));
                    }
                    a1NextStarted = true;
                }
            } else if (nOff == tiling.nL0 && a1NextPartPending) {
                PrefetchNextUnitRows(x, blockCtx.curBatchIdx, blockCtx.batchStart + batchIdx + 1,
                                     groupPlan.groupChanOff, tiling, fmapGm, al1Base, a1NextPartBuf, al1Elems, cinL1,
                                     a1NextPartHi, a1NextPartHiOff, a1NextPartWi, a1NextPartWiOff, a1NextPartNextBatch,
                                     a1NextPartStart, a1NextPartHi - a1NextPartStart);
                SetFlag<HardEvent::MTE2_M>(A1ReadyEv(a1NextPartBuf));
                a1NextPartPending = false;
            }
        } else if (!al1Block0Loaded) {
            WaitFlag<HardEvent::M_MTE2>(A1FreeEv(al1Block0Buf));
            PrefetchFmapBlock(tiling, fmapGm, al1Base, al1Block0Buf, 0, al1Elems, cinL1, chunk.curHi, chunk.hiLoadOff,
                              chunk.curWi, chunk.wiLoadOff);
            SetFlag<HardEvent::MTE2_M>(A1ReadyEv(al1Block0Buf));
            al1Block0Loaded = true;
        }
    }

    __aicore__ inline void ConfigTile(const TilingData& tiling, const ExtendParams* ep, bool& dualOutput,
                                      UbFlowState& ubFlow, bool& singleUbQuant, bool& ubPost, SpatialChunk& chunk,
                                      uint32_t& curN, bool& dualUbFlow, bool& ubPostDoubleBuf) const
    {
        initConvFix_.SetKernel(tiling, curN);
        dualUbFlow = (tiling.reluMode0 == tiling.reluMode1) &&
                     (ubPost || ((ep != nullptr && ep->FusedRequantEnabled()) &&
                                 ((dualOutput && UbFlowTraits5162<OutputT, Output1T, EnableUbPost>::dualUbSupported) ||
                                  singleUbQuant)));
        ubPostDoubleBuf = false;
        if (dualUbFlow && ubPost) {
            ubPostDoubleBuf = AscendC::IsSameType<OutputT, int8_t>::value ?
                                  UbPostIsDoubleBuffered<false>(ubFlow, tiling, ep, chunk.fpMSize, chunk.fpDnNum,
                                                                curN) :
                                  UbPostIsDoubleBuffered<true>(ubFlow, tiling, ep, chunk.fpMSize, chunk.fpDnNum, curN);
        }
    }

    __aicore__ inline void LoadBl0Tile(uint32_t nOff, const BlockCtx& blockCtx, LocalTensor<WeightT>& bl1,
                                       uint32_t& bl0HalfElems, uint32_t& bl0HalfTurn, bool& bl0Prefetched,
                                       uint32_t& bl0PrefetchedHalf, uint32_t& curN, LocalTensor<WeightT>& bl0,
                                       uint32_t& khkw, uint32_t& cinL1, uint32_t& cinAlignedFmap, uint32_t& kL0,
                                       bool& firstTile, uint32_t& blk0Iters, uint32_t& firstCurK,
                                       uint32_t& bl0CurHalf) const
    {
        uint32_t blk0Aligned = (cinL1 < cinAlignedFmap) ? cinL1 : cinAlignedFmap;
        uint32_t blk0KExtent = blk0Aligned * khkw;
        blk0Iters = static_cast<uint32_t>(CeilDiv(blk0KExtent, kL0));
        uint32_t firstCurKAL0 = (kL0 < blk0KExtent) ? kL0 : blk0KExtent;
        firstCurK = static_cast<uint32_t>(AlignB(firstCurKAL0, GK0));
        LocalTensor<WeightT> bl0CurTensor;
        if (!bl0Prefetched) {
            bl0CurHalf = bl0HalfTurn & 1u;
            WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(bl0CurHalf));
            if (firstTile) {
                WaitFlag<HardEvent::MTE2_MTE1>(EVT5162_BL1_DONE);
            }
            bl0CurTensor = bl0[bl0CurHalf * bl0HalfElems];
            loadBl0_(blockCtx, bl0CurTensor, bl1, 0, firstCurK, nOff, curN);
            bl0HalfTurn++;
        } else {
            bl0CurHalf = bl0PrefetchedHalf;
            bl0Prefetched = false;
        }
    }

    __aicore__ inline void LoadBtPpbAndConfig(
        uint32_t nOff, const BlockCtx& blockCtx, const ExtendParams* ep, bool& vecQuant, bool& vecRelu,
        bool& dualOutput, LocalTensor<BiasT>& biasL1, LocalTensor<uint64_t>& scaleL1, LocalTensor<float>& reluL1,
        uint32_t& ppbPath0Pend, bool& path1OwnsPpbConfig, bool& ubVecQuant, bool& ubVecRelu, bool& ubUsesPpb,
        LocalTensor<uint64_t>& ubScaleL1, LocalTensor<float>& ubReluL1, uint32_t& curN, bool& dualUbFlow,
        LocalTensor<L0cT>& biasBT, bool& hasBias, bool& fullBt, bool& fullPpbScale, bool& fullPpbRelu, bool& firstTile,
        bool& biasPpbPrefetched, uint32_t& bl0CurHalf, LocalTensor<L0cT>& biasForTile) const
    {
        biasForTile = biasBT;
        if (firstTile && (hasBias || vecQuant || vecRelu)) {
            WaitFlag<HardEvent::MTE2_MTE1>(EVT5162_BIAS_L1_DONE);
        }
        if (!biasPpbPrefetched) {
            if (hasBias) {
                IssueBtCopyForTile(biasL1, biasBT, nOff, curN, blockCtx.actualCo, fullBt, firstTile);
            }
            if (dualUbFlow) {
                if (ep != nullptr && ubUsesPpb) {
                    IssuePpbCopiesForTile(ubScaleL1, ubReluL1, nOff, curN, blockCtx.actualCo, ubVecQuant, ubVecRelu,
                                          false, false, firstTile);
                }
            } else if (ep != nullptr && (vecQuant || vecRelu)) {
                if (dualOutput) {
                    DualOutputWaitPpbPath0Ready(ppbPath0Pend);
                }
                IssuePpbCopiesForTile(scaleL1, reluL1, nOff, curN, blockCtx.actualCo, vecQuant, vecRelu, fullPpbScale,
                                      fullPpbRelu, firstTile);
            }
        } else {
            biasPpbPrefetched = false;
        }
        if (hasBias) {
            biasForTile = fullBt ? biasBT[nOff] : biasBT;
        }
        if (dualUbFlow) {
            if (ubUsesPpb) {
                ConfigPpbForTile(nOff, curN, ubVecQuant, ubVecRelu, false, false);
            } else {
                initConvFix_.template SetFixPipeConfigFB<L0cT>(false, 0, false, 0);
            }
        } else if (ep != nullptr && (vecQuant || vecRelu)) {
            ConfigPpbForTile(nOff, curN, vecQuant, vecRelu, fullPpbScale, fullPpbRelu);
        } else if (!path1OwnsPpbConfig) {
            initConvFix_.template SetFixPipeConfigFB<L0cT>(false, 0, false, 0);
        }
        SetFlag<HardEvent::MTE1_M>(static_cast<event_t>(bl0CurHalf));
    }

    __aicore__ inline void PrefetchA1Next(uint32_t kl1, uint32_t nOff, uint32_t batchIdx, const BlockCtx& blockCtx,
                                          const TilingData& tiling, GM_ADDR x, const ExtendParams* ep,
                                          UbFlowState& ubFlow, bool& ubPost, GroupPlan& groupPlan,
                                          GlobalTensor<FmapT>& fmapGm, SpatialChunk& chunk, uint32_t& curN,
                                          bool& dualUbFlow, bool& ubPostDoubleBuf, uint32_t& cinL1, uint32_t& cinBlocks,
                                          uint32_t& al1Elems, LocalTensor<FmapT>& al1Base, uint32_t& al1Block0Buf,
                                          bool& a1FullK, bool& firstNTile, bool& hasNextN, ChunkPeek& nextChunkPeek,
                                          bool& hasNextChunk, bool& hasNextUnit, uint32_t& al1CurBuf) const
    {
        if (!a1FullK || firstNTile) {
            WaitFlag<HardEvent::MTE2_M>(A1ReadyEv(al1CurBuf));
        }
        bool prelaunchAdd = (!a1FullK && kl1 == cinBlocks - 1 && dualUbFlow && ubPost);
        if (prelaunchAdd && ubPostDoubleBuf) {
            PrelaunchUbPostAdd(blockCtx, tiling, ep, ubFlow, chunk.outOff, chunk.fpMSize, chunk.fpDnNum,
                               chunk.fpDstDnStride, curN, nOff, groupPlan.groupCoutOff);
        }
        if (!a1FullK) {
            if (kl1 + 1 < cinBlocks) {
                uint32_t al1NextBuf = (al1Block0Buf + kl1 + 1) & 1u;
                WaitFlag<HardEvent::M_MTE2>(A1FreeEv(al1NextBuf));
                PrefetchFmapBlock(tiling, fmapGm, al1Base, al1NextBuf, kl1 + 1, al1Elems, cinL1, chunk.curHi,
                                  chunk.hiLoadOff, chunk.curWi, chunk.wiLoadOff);
                SetFlag<HardEvent::MTE2_M>(A1ReadyEv(al1NextBuf));
            } else if (hasNextUnit) {
                uint32_t al1NextBuf = (al1Block0Buf + cinBlocks) & 1u;
                WaitFlag<HardEvent::M_MTE2>(A1FreeEv(al1NextBuf));
                if (hasNextN) {
                    PrefetchFmapBlock(tiling, fmapGm, al1Base, al1NextBuf, 0, al1Elems, cinL1, chunk.curHi,
                                      chunk.hiLoadOff, chunk.curWi, chunk.wiLoadOff);
                } else if (hasNextChunk) {
                    PrefetchFmapBlock(tiling, fmapGm, al1Base, al1NextBuf, 0, al1Elems, cinL1, nextChunkPeek.curHi,
                                      nextChunkPeek.hiLoadOff, nextChunkPeek.curWi, nextChunkPeek.wiLoadOff);
                } else {
                    ChunkPeek firstChunkPeek;
                    scheme_.FirstChunkWindow(blockCtx, tiling, firstChunkPeek);
                    setupFmapGmBatch_(tiling, x, blockCtx.batchStart + batchIdx + 1, groupPlan.groupChanOff, fmapGm);
                    PrefetchFmapBlock(tiling, fmapGm, al1Base, al1NextBuf, 0, al1Elems, cinL1, firstChunkPeek.curHi,
                                      firstChunkPeek.hiLoadOff, firstChunkPeek.curWi, firstChunkPeek.wiLoadOff);
                    setupFmapGmBatch_(tiling, x, blockCtx.curBatchIdx, groupPlan.groupChanOff, fmapGm);
                }
                SetFlag<HardEvent::MTE2_M>(A1ReadyEv(al1NextBuf));
            }
        }
        if (prelaunchAdd && !ubPostDoubleBuf) {
            PrelaunchUbPostAdd(blockCtx, tiling, ep, ubFlow, chunk.outOff, chunk.fpMSize, chunk.fpDnNum,
                               chunk.fpDstDnStride, curN, nOff, groupPlan.groupCoutOff);
        }
    }

    __aicore__ inline void LoadBl0Step(uint32_t nOff, const BlockCtx& blockCtx, LocalTensor<WeightT>& bl1,
                                       uint32_t& bl0HalfElems, uint32_t& bl0HalfTurn, uint32_t& curN,
                                       LocalTensor<WeightT>& bl0, uint32_t& kOffInner, uint32_t& khkw,
                                       uint32_t& bl0CurHalf, uint32_t& blockCinStart, uint32_t& curK, bool& firstK,
                                       LocalTensor<WeightT>& bl0StepHalf, uint32_t& bl0UsedHalf) const
    {
        if (firstK) {
            bl0UsedHalf = bl0CurHalf;
            bl0StepHalf = bl0[bl0CurHalf * bl0HalfElems];
        } else {
            bl0UsedHalf = bl0HalfTurn & 1u;
            WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(bl0UsedHalf));
            bl0StepHalf = bl0[bl0UsedHalf * bl0HalfElems];
            uint32_t kOffGlobal = blockCinStart * khkw + kOffInner;
            loadBl0_(blockCtx, bl0StepHalf, bl1, kOffGlobal, curK, nOff, curN);
            SetFlag<HardEvent::MTE1_M>(static_cast<event_t>(bl0UsedHalf));
            bl0HalfTurn++;
        }
    }

    __aicore__ inline void ConvFixStep(const TilingData& tiling, uint32_t& windowElems, uint32_t& l1ResFactor,
                                       bool& vecQuant, bool& dualOutput, LocalTensor<L0cT>& wholeCl0,
                                       LocalTensor<OutputT>& wholeL1Res, bool& ubSrcIsPath1, bool& ubVecQuant,
                                       uint8_t& ubReluMode, bool& singleKWhole, uint32_t& curHo, uint32_t& curWo,
                                       bool& dualUbFlow, LocalTensor<FmapT>& lastASlice, LocalTensor<WeightT>& lastBl0,
                                       uint16_t& lastCin, bool& isLast, uint32_t& curKAL0, uint32_t& kOffInner,
                                       uint32_t& khkw, bool& hasBias, uint32_t& co1HalfElems, uint32_t& al1Elems,
                                       LocalTensor<FmapT>& al1Base, uint32_t& l0cResultTurn, bool (&l0cHalfPending)[2],
                                       LocalTensor<L0cT>& biasForTile, uint32_t& lastL0bHalf, uint32_t& al1CurBuf,
                                       bool& firstK, LocalTensor<WeightT>& bl0StepHalf, uint32_t& bl0UsedHalf) const
    {
        SetL0CStride(curHo, curWo, isLast);
        uint32_t processCin = 0;
        ConvFixBitModeParams convFixParams = this->MakeConvFixParams(hasBias, firstK, singleKWhole, isLast, curKAL0,
                                                                     khkw, processCin, tiling, vecQuant, dualUbFlow);
        WaitFlag<HardEvent::MTE1_M>(static_cast<event_t>(bl0UsedHalf));
        uint32_t aOff = (kOffInner / khkw) * windowElems;
        uint32_t resultHalf = l0cResultTurn & 1u;
        if (l0cHalfPending[resultHalf]) {
            WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(resultHalf));
            l0cHalfPending[resultHalf] = false;
        }
        uint32_t prevAccumHalf = (l0cResultTurn + 1u) & 1u;
        uint32_t resultHalfOff = resultHalf * co1HalfElems;
        uint32_t prevAccumHalfOff = prevAccumHalf * co1HalfElems;
        LocalTensor<FmapT> aSlice = al1Base[al1CurBuf * al1Elems + aOff];
        LocalTensor<L0cT> cl0Dst = wholeCl0[resultHalfOff];
        LocalTensor<L0cT> cl0Src = wholeCl0[prevAccumHalfOff];
        LocalTensor<OutputT> resDst = wholeL1Res[resultHalfOff * l1ResFactor];
        if (!isLast) {
            if (firstK) {
                if (hasBias) {
                    compute_.ConvFixAccum(cl0Dst, aSlice, bl0StepHalf, biasForTile, convFixParams);
                } else {
                    compute_.ConvFixZeroInit(cl0Dst, aSlice, bl0StepHalf, convFixParams);
                }
            } else {
                compute_.ConvFixAccum(cl0Dst, aSlice, bl0StepHalf, cl0Src, convFixParams);
            }
        } else if (dualUbFlow) {
            compute_.template SetTailPostProc<UbFp16T>(convFixParams, ubVecQuant, ubReluMode,
                                                       ubSrcIsPath1 ? 0 : static_cast<uint8_t>(tiling.actType));
            LocalTensor<UbFp16T> ubResDst(TPosition::CO1, resultHalfOff * sizeof(L0cT), co1HalfElems);
            if (singleKWhole) {
                compute_.template ConvFixSingleFor<UbFp16T>(ubResDst, aSlice, bl0StepHalf, biasForTile, hasBias,
                                                            convFixParams);
            } else {
                compute_.template ConvFixFinalFor<UbFp16T>(ubResDst, aSlice, bl0StepHalf, cl0Src, convFixParams);
            }
        } else {
            if (singleKWhole) {
                compute_.ConvFixSingle(resDst, aSlice, bl0StepHalf, biasForTile, hasBias, convFixParams);
            } else {
                compute_.ConvFixFinal(resDst, aSlice, bl0StepHalf, cl0Src, convFixParams);
            }
        }
        if (isLast) {
            lastASlice = aSlice;
            lastBl0 = bl0StepHalf;
            lastCin = static_cast<uint16_t>(processCin);
        }
        l0cResultTurn++;
        if (dualOutput && !dualUbFlow && isLast) {
            lastL0bHalf = bl0UsedHalf;
        } else {
            SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(bl0UsedHalf));
        }
    }

    __aicore__ inline void ReleaseA1Block(uint32_t kl1, bool& dualOutput, bool& dualUbFlow, uint32_t& cinBlocks,
                                          bool& a1FullK, uint32_t& lastAl1Buf, bool& a1FreeDeferred,
                                          uint32_t& al1CurBuf) const
    {
        if (!a1FullK) {
            if (dualOutput && !dualUbFlow && kl1 == cinBlocks - 1) {
                lastAl1Buf = al1CurBuf;
                a1FreeDeferred = true;
            } else {
                SetFlag<HardEvent::M_MTE2>(A1FreeEv(al1CurBuf));
            }
        }
    }

    __aicore__ inline void ReleaseA1Tile(bool& dualOutput, bool& dualUbFlow, uint32_t& cinBlocks,
                                         uint32_t& al1Block0Buf, bool& al1Block0Loaded, bool& a1FullK,
                                         bool& a1NextStarted, bool& lastNTile, uint32_t& lastAl1Buf,
                                         bool& a1FreeDeferred) const
    {
        if (a1FullK) {
            if (lastNTile) {
                if (dualOutput && !dualUbFlow) {
                    lastAl1Buf = al1Block0Buf;
                    a1FreeDeferred = true;
                } else {
                    SetFlag<HardEvent::M_MTE2>(A1FreeEv(al1Block0Buf));
                }
                al1Block0Buf ^= 1u;
                al1Block0Loaded = a1NextStarted;
                a1NextStarted = false;
            }
        } else {
            al1Block0Buf = (al1Block0Buf + cinBlocks) & 1u;
            al1Block0Loaded = true;
        }
    }

    __aicore__ inline void PrefetchBl0NextTile(uint32_t nOff, const BlockCtx& blockCtx, const TilingData& tiling,
                                               const ExtendParams* ep, bool& vecQuant, bool& vecRelu, bool& dualOutput,
                                               LocalTensor<WeightT>& bl1, LocalTensor<BiasT>& biasL1,
                                               LocalTensor<uint64_t>& scaleL1, LocalTensor<float>& reluL1,
                                               uint32_t& bl0HalfElems, uint32_t& bl0HalfTurn, bool& bl0Prefetched,
                                               uint32_t& bl0PrefetchedHalf, LocalTensor<WeightT>& bl0,
                                               LocalTensor<L0cT>& biasBT, bool& hasBias, bool& fullBt,
                                               bool& fullPpbScale, bool& fullPpbRelu, bool& biasPpbPrefetched,
                                               bool& hasNextN, uint32_t& firstCurK) const
    {
        if (hasNextN) {
            bl0PrefetchedHalf = bl0HalfTurn & 1u;
            WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(bl0PrefetchedHalf));
            uint32_t nextNOff = nOff + tiling.nL0;
            uint32_t nextCurN = tiling.nL0;
            if (nextNOff + nextCurN > blockCtx.actualCo) {
                nextCurN = blockCtx.actualCo - nextNOff;
            }
            LocalTensor<WeightT> bl0PrefetchTensor = bl0[bl0PrefetchedHalf * bl0HalfElems];
            loadBl0_(blockCtx, bl0PrefetchTensor, bl1, 0, firstCurK, nextNOff, nextCurN);
            bl0HalfTurn++;
            bl0Prefetched = true;
            if (!dualOutput && ((hasBias && !fullBt) ||
                                (ep != nullptr && ((vecQuant && !fullPpbScale) || (vecRelu && !fullPpbRelu))))) {
                if (hasBias) {
                    IssueBtCopyForTile(biasL1, biasBT, nextNOff, nextCurN, blockCtx.actualCo, fullBt, false);
                }
                if (ep != nullptr && (vecQuant || vecRelu)) {
                    IssuePpbCopiesForTile(scaleL1, reluL1, nextNOff, nextCurN, blockCtx.actualCo, vecQuant, vecRelu,
                                          fullPpbScale, fullPpbRelu, false);
                }
                biasPpbPrefetched = true;
            }
        }
    }

    __aicore__ inline void FinishTile(uint32_t nOff, const BlockCtx& blockCtx, const TilingData& tiling, GM_ADDR y,
                                      const ExtendParams* ep, uint32_t& l1ResFactor1, bool& vecQuant, bool& vecRelu,
                                      bool& dualOutput, bool& vecQuant1, bool& vecRelu1,
                                      LocalTensor<uint64_t>& scale1L1, LocalTensor<float>& relu1L1,
                                      LocalTensor<uint64_t>& scale1Fb, LocalTensor<float>& relu1Fb,
                                      LocalTensor<L0cT>& wholeCl0, LocalTensor<OutputT>& wholeL1Res,
                                      LocalTensor<Output1T>& wholeL1Res1, uint32_t& ppbPath0Pend, UbFlowState& ubFlow,
                                      bool& path0UsesPpb, bool& path1UsesPpb, bool& path1OwnsPpbConfig, bool& ubPost,
                                      GroupPlan& groupPlan, bool& singleKWhole, SpatialChunk& chunk, uint32_t& curN,
                                      bool& dualUbFlow, LocalTensor<FmapT>& lastASlice, LocalTensor<WeightT>& lastBl0,
                                      uint16_t& lastCin, bool& hasBias, uint32_t& co1HalfElems, uint32_t& l0cResultTurn,
                                      bool (&l0cHalfPending)[2], LocalTensor<L0cT>& biasForTile, uint32_t& lastL0bHalf,
                                      uint32_t& lastAl1Buf, bool& a1FreeDeferred) const
    {
        SetFlag<HardEvent::M_FIX>(EVT5162_M_FIX);
        WaitFlag<HardEvent::M_FIX>(EVT5162_M_FIX);
        uint32_t resHalf = (l0cResultTurn & 1u) ^ 1u;
        LocalTensor<UbFp16T> ubResHalf(TPosition::CO1, resHalf * co1HalfElems * sizeof(L0cT), co1HalfElems);
        this->template WriteTileOutputs<false>(nOff, resHalf, co1HalfElems, ubResHalf, blockCtx, tiling, y, ep,
                                               vecQuant, vecRelu, dualOutput, wholeL1Res, ubFlow, path1UsesPpb, ubPost,
                                               groupPlan, chunk, curN, dualUbFlow);
        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(resHalf));
        if (resHalf == 0) {
            l0cHalfPending[0] = true;
        } else {
            l0cHalfPending[1] = true;
        }
        if (dualOutput && !dualUbFlow) {
            uint32_t ringPend[2] = {l0cHalfPending[0] ? 1U : 0U, l0cHalfPending[1] ? 1U : 0U};
            DualOutputTailArgs5162 tailArgs;
            tailArgs.resHalf = resHalf;
            tailArgs.halfElems = co1HalfElems;
            tailArgs.resFactor1 = l1ResFactor1;
            tailArgs.nOff = nOff;
            tailArgs.curN = curN;
            tailArgs.outOff = chunk.outOff;
            tailArgs.fpMSize = chunk.fpMSize;
            tailArgs.curM = chunk.curM;
            tailArgs.fpDnNum = chunk.fpDnNum;
            tailArgs.fpDstDnStride = chunk.fpDstDnStride;
            tailArgs.groupCoutOff = groupPlan.groupCoutOff;
            tailArgs.singleK = singleKWhole;
            tailArgs.lastCin = lastCin;
            tailArgs.hasBias = hasBias;
            tailArgs.path0UsesPpb = path0UsesPpb;
            tailArgs.path1UsesPpb = path1UsesPpb;
            tailArgs.path1OwnsPpbConfig = path1OwnsPpbConfig;
            tailArgs.vecQuant1 = vecQuant1;
            tailArgs.vecRelu1 = vecRelu1;
            tailArgs.reluMode1 = static_cast<uint8_t>(tiling.reluMode1);
            tailArgs.resRingId[0] = static_cast<event_t>(0);
            tailArgs.resRingId[1] = static_cast<event_t>(1);
            RunDualOutputTail5162(copyOut_, compute_, initConvFix_, blockCtx, tiling, (ep != nullptr) ? ep->y1 : 0,
                                  tailArgs, wholeL1Res1, wholeCl0, scale1L1, relu1L1, scale1Fb, relu1Fb, lastASlice,
                                  lastBl0, biasForTile, ringPend, ppbPath0Pend);
            l0cHalfPending[0] = (ringPend[0] > 0);
            l0cHalfPending[1] = (ringPend[1] > 0);
            SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(lastL0bHalf));
            if (a1FreeDeferred) {
                SetFlag<HardEvent::M_MTE2>(A1FreeEv(lastAl1Buf));
            }
        }
    }

    __aicore__ inline void FlushA1Next(uint32_t batchIdx, const BlockCtx& blockCtx, const TilingData& tiling, GM_ADDR x,
                                       GroupPlan& groupPlan, GlobalTensor<FmapT>& fmapGm, uint32_t& cinL1,
                                       uint32_t& al1Elems, LocalTensor<FmapT>& al1Base, bool& a1FullK,
                                       bool& a1NextPartPending, uint32_t& a1NextPartBuf, uint32_t& a1NextPartStart,
                                       uint32_t& a1NextPartHi, uint32_t& a1NextPartHiOff, uint32_t& a1NextPartWi,
                                       uint32_t& a1NextPartWiOff, bool& a1NextPartNextBatch) const
    {
        if (a1FullK && a1NextPartPending) {
            PrefetchNextUnitRows(x, blockCtx.curBatchIdx, blockCtx.batchStart + batchIdx + 1, groupPlan.groupChanOff,
                                 tiling, fmapGm, al1Base, a1NextPartBuf, al1Elems, cinL1, a1NextPartHi, a1NextPartHiOff,
                                 a1NextPartWi, a1NextPartWiOff, a1NextPartNextBatch, a1NextPartStart,
                                 a1NextPartHi - a1NextPartStart);
            SetFlag<HardEvent::MTE2_M>(A1ReadyEv(a1NextPartBuf));
            a1NextPartPending = false;
        }
    }

    __aicore__ inline void Drain(uint32_t& ppbPath0Pend, UbFlowState& ubFlow, uint32_t& ubPpbPend,
                                 bool (&l0cHalfPending)[2]) const
    {
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        WaitFlag<HardEvent::M_MTE2>(EVT5162_FM_A1_FREE0);
        WaitFlag<HardEvent::M_MTE2>(EVT5162_FM_A1_FREE1);
        if (l0cHalfPending[0]) {
            WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
        }
        if (l0cHalfPending[1]) {
            WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(1));
        }
        this->template DrainUbFlow<static_cast<event_t>(0)>(ppbPath0Pend, ubFlow, ubPpbPend);
    }

    __aicore__ inline void operator()(const BlockCtx& blockCtx, const TilingData& tiling, GM_ADDR x, GM_ADDR filter,
                                      GM_ADDR bias, GM_ADDR y, const ExtendParams* ep) const
    {
        uint32_t windowElems;
        LocalTensor<uint64_t> scaleFb;
        LocalTensor<float> reluFb;
        uint32_t ubPpbPend;
        bool path0UsesPpb;
        bool path1UsesPpb;
        bool path1OwnsPpbConfig;
        bool singleUbQuant;
        bool ubPost;
        bool ubSrcIsPath1;
        bool ubVecQuant;
        bool ubVecRelu;
        uint8_t ubReluMode;
        bool ubUsesPpb;
        LocalTensor<uint64_t> ubScaleFb;
        LocalTensor<float> ubReluFb;
        LocalTensor<uint64_t> ubScaleL1;
        LocalTensor<float> ubReluL1;
        GroupPlan groupPlan;
        bool singleKWhole;
        GlobalTensor<FmapT> fmapGm;
        typename Scheme::ChunkIter chunkIter;
        SpatialChunk chunk;
        uint32_t curHo;
        uint32_t curWo;
        uint32_t curN;
        bool dualUbFlow;
        LocalTensor<FmapT> lastASlice;
        LocalTensor<WeightT> lastBl0;
        uint16_t lastCin;
        bool isLast;
        uint32_t curKAL0;
        bool ubPostDoubleBuf;
        uint32_t kOffInner;
        bool l0cHalfPending[2] = {true, true};
        bool firstNTile;
        bool lastNTile;
        bool hasNextN;
        ChunkPeek nextChunkPeek;
        bool hasNextChunk;
        bool hasNextBatch;
        bool hasNextUnit;
        uint32_t blk0Iters;
        uint32_t firstCurK;
        uint32_t bl0CurHalf;
        LocalTensor<L0cT> biasForTile;
        uint32_t lastL0bHalf;
        uint32_t lastAl1Buf;
        bool a1FreeDeferred;
        uint32_t al1CurBuf;
        uint32_t blockCinStart;
        uint32_t curK;
        bool firstK;
        LocalTensor<WeightT> bl0StepHalf;
        uint32_t bl0UsedHalf;
        constexpr auto l1PoolBytes = L1_POOL_BYTES_5162;
        constexpr auto dualUbSrcIsPath1 = UbFlowTraits5162<OutputT, Output1T, EnableUbPost>::dualUbSrcIsPath1;
        if (!blockCtx.active || blockCtx.actualCo == 0 || blockCtx.singleCoreBatch == 0) {
            return;
        }
        uint32_t khkw = tiling.kernelHxkernelW;
        uint32_t cinL1 = static_cast<uint32_t>(tiling.cinAInCore);
        if (cinL1 == 0 || khkw == 0) {
            return;
        }
        uint32_t cinAlignedFmap = blockCtx.cinAlignedFmap;
        uint32_t cinBlocks = static_cast<uint32_t>(CeilDiv(cinAlignedFmap, cinL1));
        uint32_t kL0 = static_cast<uint32_t>(tiling.kL0);
        if (kL0 == 0) {
            return;
        }
        uint32_t l1ResFactor = sizeof(L0cT) / sizeof(OutputT);
        bool hasBias = tiling.hasBias != 0;
        bool vecQuant = tiling.quantMode0 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT);
        bool vecRelu = tiling.reluMode0 == static_cast<uint8_t>(ReluMode::VECTOR_RELU);
        bool dualOutput = (tiling.dualOutput != 0);
        bool vecQuant1 = dualOutput &&
                         (static_cast<uint8_t>(tiling.quantMode1) == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT));
        bool vecRelu1 = dualOutput &&
                        (static_cast<uint8_t>(tiling.reluMode1) == static_cast<uint8_t>(ReluMode::VECTOR_RELU));
        uint32_t btElemsFull = static_cast<uint32_t>(AlignB(tiling.singleCoreCo * sizeof(L0cT), BT_ALIGN_5162) /
                                                     sizeof(L0cT));
        bool fullBt = hasBias && (static_cast<uint64_t>(btElemsFull) * sizeof(L0cT) <= BT_BYTES_5162);
        bool fullPpbScale = vecQuant &&
                            (static_cast<uint64_t>(tiling.singleCoreCo) * sizeof(uint64_t) <= PPB_HALF_BYTES_5162);
        bool fullPpbRelu = vecRelu &&
                           (static_cast<uint64_t>(tiling.singleCoreCo) * sizeof(float) <= PPB_HALF_BYTES_5162);
        if (dualOutput) {
            fullPpbScale = false;
            fullPpbRelu = false;
        }
        uint32_t maxHi = (blockCtx.hoL0 - 1) * tiling.strideH + tiling.dilationH * (tiling.kh - 1) + 1;
        if (maxHi > static_cast<uint32_t>(tiling.hin)) {
            maxHi = static_cast<uint32_t>(tiling.hin);
        }
        uint32_t maxWi = (blockCtx.woL0 - 1) * tiling.strideW + tiling.dilationW * (tiling.kw - 1) + 1;
        if (maxWi > static_cast<uint32_t>(tiling.win)) {
            maxWi = static_cast<uint32_t>(tiling.win);
        }
        uint32_t al1DataElems = maxHi * maxWi * cinL1;
        uint32_t al1BufBytes = al1DataElems * sizeof(FmapT);
        uint32_t bl1Elems = blockCtx.k1Total * blockCtx.n1PerCore * GN0 * GK0;
        uint32_t al1TotalBytes = 2 * al1BufBytes;
        uint32_t bl1Bytes = static_cast<uint32_t>(bl1Elems * sizeof(WeightT));
        uint32_t co1HalfElems = static_cast<uint32_t>(AlignB(blockCtx.hoL0 * blockCtx.woL0, small_conv::GN0)) * GN0 *
                                (CeilDiv(tiling.nL0, GN0));
        uint32_t al1OffTight = 2 * co1HalfElems * sizeof(L0cT);
        uint32_t al1Off = al1OffTight;
        uint32_t bl1Off = static_cast<uint32_t>(AlignB(al1OffTight + al1TotalBytes, ADDR_ALIGN_SIZE));
        uint32_t biasStep = hasBias ? BiasL1ReservedBytes(tiling.singleCoreCo, sizeof(BiasT), ADDR_ALIGN_SIZE) : 0;
        uint32_t biasOff = static_cast<uint32_t>(AlignB(bl1Off + bl1Bytes, ADDR_ALIGN_SIZE));
        uint32_t scaleStep = vecQuant ? static_cast<uint32_t>(
                                            AlignB(tiling.singleCoreCo * sizeof(uint64_t), ADDR_ALIGN_SIZE)) :
                                        0;
        uint32_t scaleOff = static_cast<uint32_t>(AlignB(biasOff + biasStep, ADDR_ALIGN_SIZE));
        uint32_t reluOff = static_cast<uint32_t>(AlignB(scaleOff + scaleStep, ADDR_ALIGN_SIZE));
        uint32_t reluStep = vecRelu ?
                                static_cast<uint32_t>(AlignB(tiling.singleCoreCo * sizeof(float), ADDR_ALIGN_SIZE)) :
                                0;
        uint32_t scale1Step = vecQuant1 ? static_cast<uint32_t>(
                                              AlignB(tiling.singleCoreCo * sizeof(uint64_t), ADDR_ALIGN_SIZE)) :
                                          0;
        uint32_t scale1Off = static_cast<uint32_t>(AlignB(reluOff + reluStep, ADDR_ALIGN_SIZE));
        uint32_t relu1Off = static_cast<uint32_t>(AlignB(scale1Off + scale1Step, ADDR_ALIGN_SIZE));
        uint32_t relu1Step = vecRelu1 ?
                                 static_cast<uint32_t>(AlignB(tiling.singleCoreCo * sizeof(float), ADDR_ALIGN_SIZE)) :
                                 0;
        uint32_t l1EndBytes = relu1Off + relu1Step;
        uint32_t stridePad = static_cast<uint32_t>(AlignB(al1BufBytes, L1_BANK_ALIGN_5162)) - al1BufBytes;
        uint32_t al1OffBank = static_cast<uint32_t>(AlignB(al1OffTight, L1_BANK_ALIGN_5162)) + L1_BANK_STAGGER_5162;
        uint32_t offPad = al1OffBank - al1OffTight;
        uint32_t al1EndBank = al1OffBank + 2 * al1BufBytes + stridePad;
        uint32_t bl1OffPad = static_cast<uint32_t>(AlignB(al1EndBank, L1_BANK_ALIGN_5162)) + L1_BANK_STAGGER_5162 -
                             static_cast<uint32_t>(AlignB(al1EndBank, ADDR_ALIGN_SIZE));
        bool alignOff = (l1EndBytes + stridePad + offPad + bl1OffPad <= l1PoolBytes);
        bool alignStride = alignOff || (l1EndBytes + stridePad <= l1PoolBytes);
        uint32_t shiftBytes = (alignStride ? stridePad : 0) + (alignOff ? offPad + bl1OffPad : 0);
        if (alignStride) {
            al1TotalBytes = 2 * al1BufBytes + stridePad;
        }
        if (alignOff) {
            al1Off = al1OffBank;
        }
        bl1Off += shiftBytes;
        biasOff += shiftBytes;
        scaleOff += shiftBytes;
        reluOff += shiftBytes;
        scale1Off += shiftBytes;
        relu1Off += shiftBytes;
        uint32_t al1Elems = (al1BufBytes + (alignStride ? stridePad : 0)) / static_cast<uint32_t>(sizeof(FmapT));
        LocalTensor<WeightT> bl0(TPosition::B2, 0, static_cast<uint32_t>(L1B_SIZE_5162 / sizeof(WeightT)));
        uint32_t bl0HalfElems = static_cast<uint32_t>((L1B_SIZE_5162 / 2) / sizeof(WeightT));
        LocalTensor<L0cT> wholeCl0(TPosition::CO1, 0, static_cast<uint32_t>(L1C_SIZE_5162 / sizeof(L0cT)));
        LocalTensor<OutputT> wholeL1Res(TPosition::CO1, 0, static_cast<uint32_t>(L1C_SIZE_5162 / sizeof(OutputT)));
        LocalTensor<FmapT> al1Base(TPosition::A1, al1Off, al1Elems + al1DataElems);
        LocalTensor<WeightT> bl1(TPosition::B1, bl1Off, bl1Elems);
        uint32_t btElems = fullBt ?
                               btElemsFull :
                               static_cast<uint32_t>(AlignB(tiling.nL0 * sizeof(L0cT), BT_ALIGN_5162) / sizeof(L0cT));
        LocalTensor<L0cT> biasBT(TPosition::C2, 0, btElems);
        LocalTensor<BiasT> biasL1;
        if (hasBias) {
            biasL1 = LocalTensor<BiasT>(TPosition::B1, biasOff, static_cast<uint32_t>(tiling.singleCoreCo));
        }
        LocalTensor<uint64_t> scaleL1;
        if (vecQuant) {
            scaleL1 = LocalTensor<uint64_t>(TPosition::B1, scaleOff, static_cast<uint32_t>(tiling.singleCoreCo));
        }
        LocalTensor<float> reluL1;
        if (vecRelu) {
            reluL1 = LocalTensor<float>(TPosition::B1, reluOff, static_cast<uint32_t>(tiling.singleCoreCo));
        }
        LocalTensor<uint64_t> scale1L1;
        LocalTensor<float> relu1L1;
        LocalTensor<uint64_t> scale1Fb;
        LocalTensor<float> relu1Fb;
        uint32_t nL0AlignPpb = static_cast<uint32_t>(AlignB(tiling.nL0, GN0));
        if (vecQuant1) {
            scale1L1 = LocalTensor<uint64_t>(TPosition::B1, scale1Off, static_cast<uint32_t>(tiling.singleCoreCo));
            scale1Fb = LocalTensor<uint64_t>(TPosition::C2PIPE2GM, 0, nL0AlignPpb);
        }
        if (vecRelu1) {
            relu1L1 = LocalTensor<float>(TPosition::B1, relu1Off, static_cast<uint32_t>(tiling.singleCoreCo));
            // PRE_RELU is relative to the start of PPB memory block1, not a byte offset into block0.
            relu1Fb = LocalTensor<float>(TPosition::C2PIPE2GM, 0, nL0AlignPpb);
        }
        LocalTensor<Output1T> wholeL1Res1(TPosition::CO1, 0, static_cast<uint32_t>(L1C_SIZE_5162 / sizeof(Output1T)));
        uint32_t l1ResFactor1 = sizeof(L0cT) / sizeof(Output1T);
        SetFixpipePreQuantFlag(DEQ_SCALAR_ONE);
        InitScalarPostProc(tiling, ep);
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        SetFlag<HardEvent::M_MTE2>(EVT5162_FM_A1_FREE0);
        SetFlag<HardEvent::M_MTE2>(EVT5162_FM_A1_FREE1);
        uint32_t l0cResultTurn = 0;
        uint32_t bl0HalfTurn = 0;
        uint32_t al1Block0Buf = 0;
        bool al1Block0Loaded = false;
        bool firstTile = true;
        bool a1FullK = (cinBlocks == 1);
        bool a1NextPartPending = false;
        uint32_t a1NextPartBuf = 0;
        uint32_t a1NextPartStart = 0;
        uint32_t a1NextPartHi = 0;
        uint32_t a1NextPartHiOff = 0;
        uint32_t a1NextPartWi = 0;
        uint32_t a1NextPartWiOff = 0;
        bool a1NextPartNextBatch = false;
        bool a1NextStarted = false;
        bool bl0Prefetched = false;
        uint32_t bl0PrefetchedHalf = 0;
        bool biasPpbPrefetched = false;
        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(1));
        uint32_t ppbPath0Pend = 0;
        UbFlowState ubFlow;
        this->InitUbFlowPpbFlags(tiling, vecQuant, vecRelu, dualOutput, vecQuant1, vecRelu1, path0UsesPpb, path1UsesPpb,
                                 path1OwnsPpbConfig);
        this->InitUbFlowSelection(tiling, vecQuant, vecRelu, dualOutput, vecQuant1, vecRelu1, scaleL1, reluL1, scaleFb,
                                  reluFb, scale1L1, relu1L1, scale1Fb, relu1Fb, path0UsesPpb, path1UsesPpb,
                                  singleUbQuant, ubPost, ubSrcIsPath1, ubVecQuant, ubVecRelu, ubReluMode, ubUsesPpb,
                                  ubScaleFb, ubReluFb, ubScaleL1, ubReluL1);
        if (path1OwnsPpbConfig) {
            initConvFix_.template SetFixPipeConfigFB<L0cT>(false, 0, false, 0);
        }

        for (uint32_t groupIter = 0; groupIter < scheme_.GroupIters(blockCtx); groupIter++) {
            if (!LoadGroupL1(groupIter, blockCtx, tiling, x, filter, bias, y, ep, vecQuant, vecRelu, vecQuant1,
                             vecRelu1, bl1, biasL1, scaleL1, reluL1, scale1L1, relu1L1, groupPlan, fmapGm, hasBias)) {
                continue;
            }
            for (uint32_t batchIdx = 0; batchIdx < blockCtx.singleCoreBatch; batchIdx++) {
                BeginBatch(batchIdx, blockCtx, tiling, x, groupPlan, fmapGm);
                for (bool more = scheme_.ChunkFirst(blockCtx, tiling, chunkIter, chunk); more;
                     more = scheme_.ChunkNext(blockCtx, tiling, chunkIter, chunk)) {
                    BeginChunk(blockCtx, tiling, windowElems, chunkIter, chunk, curHo, curWo);
                    for (uint32_t nOff = 0; nOff < blockCtx.actualCo; nOff += tiling.nL0) {
                        BeginNTile(nOff, batchIdx, blockCtx, tiling, chunkIter, curN, firstNTile, lastNTile, hasNextN,
                                   nextChunkPeek, hasNextChunk, hasNextBatch, hasNextUnit);
                        PrefetchA1(batchIdx, nOff, blockCtx, tiling, x, groupPlan, fmapGm, chunk, cinL1, al1Elems,
                                   al1Base, al1Block0Buf, al1Block0Loaded, a1FullK, a1NextPartPending, a1NextPartBuf,
                                   a1NextPartStart, a1NextPartHi, a1NextPartHiOff, a1NextPartWi, a1NextPartWiOff,
                                   a1NextPartNextBatch, a1NextStarted, firstNTile, nextChunkPeek, hasNextChunk,
                                   hasNextBatch);
                        ConfigTile(tiling, ep, dualOutput, ubFlow, singleUbQuant, ubPost, chunk, curN, dualUbFlow,
                                   ubPostDoubleBuf);
                        LoadBl0Tile(nOff, blockCtx, bl1, bl0HalfElems, bl0HalfTurn, bl0Prefetched, bl0PrefetchedHalf,
                                    curN, bl0, khkw, cinL1, cinAlignedFmap, kL0, firstTile, blk0Iters, firstCurK,
                                    bl0CurHalf);
                        LoadBtPpbAndConfig(nOff, blockCtx, ep, vecQuant, vecRelu, dualOutput, biasL1, scaleL1, reluL1,
                                           ppbPath0Pend, path1OwnsPpbConfig, ubVecQuant, ubVecRelu, ubUsesPpb,
                                           ubScaleL1, ubReluL1, curN, dualUbFlow, biasBT, hasBias, fullBt, fullPpbScale,
                                           fullPpbRelu, firstTile, biasPpbPrefetched, bl0CurHalf, biasForTile);
                        singleKWhole = (cinBlocks == 1) && (blk0Iters == 1);
                        lastCin = 0;
                        lastL0bHalf = 0;
                        lastAl1Buf = 0;
                        a1FreeDeferred = false;
                        for (uint32_t kl1 = 0; kl1 < cinBlocks; kl1++) {
                            al1CurBuf = (al1Block0Buf + kl1) & 1u;
                            blockCinStart = kl1 * cinL1;
                            uint32_t curCinAligned = cinAlignedFmap - blockCinStart;
                            if (curCinAligned > cinL1) {
                                curCinAligned = cinL1;
                            }
                            PrefetchA1Next(kl1, nOff, batchIdx, blockCtx, tiling, x, ep, ubFlow, ubPost, groupPlan,
                                           fmapGm, chunk, curN, dualUbFlow, ubPostDoubleBuf, cinL1, cinBlocks, al1Elems,
                                           al1Base, al1Block0Buf, a1FullK, firstNTile, hasNextN, nextChunkPeek,
                                           hasNextChunk, hasNextUnit, al1CurBuf);
                            uint32_t kExtent = curCinAligned * khkw;
                            uint32_t kIters = static_cast<uint32_t>(CeilDiv(kExtent, kL0));
                            for (uint32_t kl0 = 0; kl0 < kIters; kl0++) {
                                kOffInner = kl0 * kL0;
                                curKAL0 = kExtent - kOffInner;
                                if (curKAL0 > kL0) {
                                    curKAL0 = kL0;
                                }
                                curK = static_cast<uint32_t>(AlignB(curKAL0, GK0));
                                isLast = (kl1 == cinBlocks - 1) && (kl0 == kIters - 1);
                                firstK = (kl1 == 0) && (kl0 == 0);
                                LoadBl0Step(nOff, blockCtx, bl1, bl0HalfElems, bl0HalfTurn, curN, bl0, kOffInner, khkw,
                                            bl0CurHalf, blockCinStart, curK, firstK, bl0StepHalf, bl0UsedHalf);
                                ConvFixStep(tiling, windowElems, l1ResFactor, vecQuant, dualOutput, wholeCl0,
                                            wholeL1Res, ubSrcIsPath1, ubVecQuant, ubReluMode, singleKWhole, curHo,
                                            curWo, dualUbFlow, lastASlice, lastBl0, lastCin, isLast, curKAL0, kOffInner,
                                            khkw, hasBias, co1HalfElems, al1Elems, al1Base, l0cResultTurn,
                                            l0cHalfPending, biasForTile, lastL0bHalf, al1CurBuf, firstK, bl0StepHalf,
                                            bl0UsedHalf);
                            }
                            ReleaseA1Block(kl1, dualOutput, dualUbFlow, cinBlocks, a1FullK, lastAl1Buf, a1FreeDeferred,
                                           al1CurBuf);
                        }
                        ReleaseA1Tile(dualOutput, dualUbFlow, cinBlocks, al1Block0Buf, al1Block0Loaded, a1FullK,
                                      a1NextStarted, lastNTile, lastAl1Buf, a1FreeDeferred);
                        PrefetchBl0NextTile(nOff, blockCtx, tiling, ep, vecQuant, vecRelu, dualOutput, bl1, biasL1,
                                            scaleL1, reluL1, bl0HalfElems, bl0HalfTurn, bl0Prefetched,
                                            bl0PrefetchedHalf, bl0, biasBT, hasBias, fullBt, fullPpbScale, fullPpbRelu,
                                            biasPpbPrefetched, hasNextN, firstCurK);
                        FinishTile(nOff, blockCtx, tiling, y, ep, l1ResFactor1, vecQuant, vecRelu, dualOutput,
                                   vecQuant1, vecRelu1, scale1L1, relu1L1, scale1Fb, relu1Fb, wholeCl0, wholeL1Res,
                                   wholeL1Res1, ppbPath0Pend, ubFlow, path0UsesPpb, path1UsesPpb, path1OwnsPpbConfig,
                                   ubPost, groupPlan, singleKWhole, chunk, curN, dualUbFlow, lastASlice, lastBl0,
                                   lastCin, hasBias, co1HalfElems, l0cResultTurn, l0cHalfPending, biasForTile,
                                   lastL0bHalf, lastAl1Buf, a1FreeDeferred);
                        firstTile = false;
                    }
                    FlushA1Next(batchIdx, blockCtx, tiling, x, groupPlan, fmapGm, cinL1, al1Elems, al1Base, a1FullK,
                                a1NextPartPending, a1NextPartBuf, a1NextPartStart, a1NextPartHi, a1NextPartHiOff,
                                a1NextPartWi, a1NextPartWiOff, a1NextPartNextBatch);
                }
            }
        }
        Drain(ppbPath0Pend, ubFlow, ubPpbPend, l0cHalfPending);
    }
};

template <typename FmapT, typename WeightT, typename BiasT, typename OutputT, typename Output1T, bool IsNHWCin,
          bool IsNHWCout, small_conv::ConvFormat WeightFmt, typename TilingData, bool EnableUbPost = false>
struct FmPartloadPipelineUb5162 {
    using Traits = SmallTraits5162<FmapT, WeightT, BiasT, OutputT, Output1T>;
    using BlockCtxT = small_conv::BlockCtx<Traits, IsNHWCin, IsNHWCout, WeightFmt>;
    using Scheme = small_conv::HwScheme<BlockCtxT, TilingData>;

    __aicore__ inline void operator()(const TilingData& tiling, GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y,
                                      const ExtendParams* ep) const
    {
        small_conv::BlockScheduler<BlockCtxT, TilingData, Scheme> scheduler;
        BlockCtxT blockCtx = scheduler(tiling);
        if (!blockCtx.active || blockCtx.actualCo == 0) {
            return;
        }
        FmPartloadProcessorUb5162<BlockCtxT, TilingData, Scheme, EnableUbPost> processor;
        processor(blockCtx, tiling, x, filter, bias, y, ep);
    }
};
} // namespace small_conv_5162_ub

#endif // FM_PARTLOAD_PIPELINE_UB_5162_H
