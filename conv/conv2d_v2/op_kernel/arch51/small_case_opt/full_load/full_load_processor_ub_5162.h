/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// UB fusion variant of the smallkernel full_load template of this chip.
#ifndef FULL_LOAD_PROCESSOR_UB_5162_H
#define FULL_LOAD_PROCESSOR_UB_5162_H

#include "full_load_processor_5162.h"
#include "../conv2d_small_kernel_ub_flow_5162.h"

namespace small_conv_5162_ub {
using namespace small_conv_5162;

using small_conv::FmapRange;
using small_conv::GroupPlan;
using small_conv::LoadChannelWiseL1FullLoad;
using small_conv::LoadWeightL1Tool;
using small_conv::SetupFmapGmBatchTool;
using small_conv::SetupGmTool;
using small_conv::SpatialChunk;

template <typename BlockCtx, typename TilingData, typename Scheme, bool EnableUbPost = false>
struct FullLoadProcessorUb5162 : public FullLoadProcessor5162<BlockCtx, TilingData, Scheme>,
                                 public UbFlowBase5162<BlockCtx, TilingData, Scheme, EnableUbPost> {
    using Base = FullLoadProcessor5162<BlockCtx, TilingData, Scheme>;
    using Base::GK0;
    using Base::GK0Fmap;
    using typename Base::BiasT;
    using typename Base::FmapT;
    using typename Base::L0cT;
    using typename Base::Output1T;
    using typename Base::OutputT;
    using typename Base::WeightT;
    static constexpr uint32_t BAND_ROWS_PER_BAND = 2;
    using Base::loadBl0_;
    using Base::loadWeight_;
    using Base::scheme_;
    using Base::setupFmapGmBatch_;
    using Base::setupGm_;
    LoadFmapWindowBandTool5162<BlockCtx, TilingData> loadBand_;
    using Base::copyOut_;
    using Base::loadBiasToBt_;
    using UbFlowBase5162<BlockCtx, TilingData, Scheme, EnableUbPost>::compute_;
    using UbFlowBase5162<BlockCtx, TilingData, Scheme, EnableUbPost>::initConvFix_;
    __aicore__ inline uint32_t BandReadEnd(const TilingData& tiling, const FmapRange& w, uint32_t hoOff,
                                           uint32_t curHo) const
    {
        uint32_t dilatedKH = 1 + (static_cast<uint32_t>(tiling.kh) - 1) * static_cast<uint32_t>(tiling.dilationH);
        uint32_t end = hoOff * static_cast<uint32_t>(tiling.strideH) +
                       (curHo - 1) * static_cast<uint32_t>(tiling.strideH) + dilatedKH;
        if (end > static_cast<uint32_t>(w.curHi)) {
            end = static_cast<uint32_t>(w.curHi);
        }
        return end;
    }

    __aicore__ inline bool LoadGroupL1(uint32_t groupIter, const BlockCtx& blockCtx, const TilingData& tiling,
                                       GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y, const ExtendParams* ep,
                                       bool& vecQuant, bool& vecRelu, bool& vecQuant1, bool& vecRelu1,
                                       LocalTensor<WeightT>& bl1, LocalTensor<BiasT>& biasL1,
                                       LocalTensor<uint64_t>& scaleL1, LocalTensor<float>& reluL1,
                                       LocalTensor<uint64_t>& scale1L1, LocalTensor<float>& relu1L1,
                                       bool& l0bSingleSlot, uint32_t& bl0HalfElems, GroupPlan& groupPlan,
                                       uint32_t& curGroupCin, uint32_t& kTotalCur, bool& singleKWhole,
                                       GlobalTensor<FmapT>& fmapGm, uint32_t& kL0Chunk, uint32_t& kIters,
                                       bool& bl1Waited, bool& biasWaited, bool& scaleWaited, bool& reluWaited) const
    {
        groupPlan = scheme_.GroupAt(blockCtx, tiling, groupIter);
        if (!groupPlan.valid) {
            return false;
        }
        blockCtx.actualCo = groupPlan.actualCo;
        if (blockCtx.actualCo == 0) {
            return false;
        }
        curGroupCin = blockCtx.groupCinStep;
        if (groupPlan.groupChanOff + blockCtx.groupCinStep > static_cast<uint32_t>(tiling.cin)) {
            curGroupCin = static_cast<uint32_t>(tiling.cin) - groupPlan.groupChanOff;
        }
        kTotalCur = blockCtx.kTotalFmap;
        if (curGroupCin < blockCtx.groupCinStep) {
            kTotalCur = static_cast<uint32_t>(AlignB(curGroupCin, GK0Fmap)) * tiling.kh * tiling.kw;
        }
        kL0Chunk = static_cast<uint32_t>(tiling.kL0);
        kIters = static_cast<uint32_t>(CeilDiv(kTotalCur, kL0Chunk));
        singleKWhole = (kIters == 1);
        uint32_t bl0LoadK = singleKWhole ? static_cast<uint32_t>(AlignB(kTotalCur, GK0)) :
                                           static_cast<uint32_t>(AlignB(kL0Chunk, GK0));
        uint32_t bl0StepElems = bl0LoadK * static_cast<uint32_t>(AlignB(static_cast<uint32_t>(tiling.nL0), GN0));
        l0bSingleSlot = bl0StepElems > (L1B_SIZE_5162 / 2 / sizeof(WeightT));
        bl0HalfElems = l0bSingleSlot ? (L1B_SIZE_5162 / sizeof(WeightT)) : (L1B_SIZE_5162 / 2 / sizeof(WeightT));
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
        SetFlag<HardEvent::MTE2_MTE1>(FL_BL1_L1_DONE);
        if (tiling.hasBias && blockCtx.actualCo > 0) {
            LoadChannelWiseL1FullLoad<BiasT>(biasL1, biasGm[0], blockCtx.actualCo);
            SetFlag<HardEvent::MTE2_MTE1>(FL_BIAS_L1_DONE);
        }
        if (vecQuant && blockCtx.actualCo > 0) {
            LoadChannelWiseL1FullLoad<uint64_t>(scaleL1, scale0Gm[0], blockCtx.actualCo);
            SetFlag<HardEvent::MTE2_MTE1>(FL_SCALE_L1_DONE);
        }
        if (vecRelu && blockCtx.actualCo > 0) {
            LoadChannelWiseL1FullLoad<float>(reluL1, reluWeight0Gm[0], blockCtx.actualCo);
            SetFlag<HardEvent::MTE2_MTE1>(FL_RELU_L1_DONE);
        }
        if (vecQuant1 && blockCtx.actualCo > 0) {
            LoadChannelWiseL1FullLoad<uint64_t>(scale1L1, scale1Gm[0], blockCtx.actualCo);
        }
        if (vecRelu1 && blockCtx.actualCo > 0) {
            LoadChannelWiseL1FullLoad<float>(relu1L1, reluWeight1Gm[0], blockCtx.actualCo);
        }
        bl1Waited = false;
        biasWaited = false;
        scaleWaited = false;
        reluWaited = false;
        return true;
    }

    __aicore__ inline void LoadA1FirstBand(uint32_t batchIdx, const BlockCtx& blockCtx, const TilingData& tiling,
                                           GM_ADDR x, FmapRange& blockWindow, uint32_t& windowElems,
                                           LocalTensor<FmapT>& al1, GroupPlan& groupPlan, uint32_t& curGroupCin,
                                           GlobalTensor<FmapT>& fmapGm) const
    {
        blockCtx.curBatchIdx = blockCtx.batchStart + batchIdx;
        setupFmapGmBatch_(tiling, x, blockCtx.curBatchIdx, groupPlan.groupChanOff, fmapGm);
        uint32_t band0Rows = blockCtx.hoL0;
        if (band0Rows > blockCtx.actualHo) {
            band0Rows = blockCtx.actualHo;
        }
        uint32_t band0End = BandReadEnd(tiling, blockWindow, 0, band0Rows);
        loadBand_(tiling, fmapGm, al1, 0, band0End, blockWindow.orgWin, windowElems, blockWindow.hiStart,
                  blockWindow.wiStart, curGroupCin);
        SetFlag<HardEvent::MTE2_MTE1>(EVT5162_L1_LOAD_DONE);
        initConvFix_.SetFMatrixWindow(blockWindow, tiling);
    }

    __aicore__ inline void BeginChunk(const BlockCtx& blockCtx, const TilingData& tiling,
                                      typename Scheme::ChunkIter& chunkIter, uint32_t& curHo, uint32_t& curWo,
                                      uint32_t& nextBandHoOff, bool& bandGatePending) const
    {
        curHo = blockCtx.hoL0;
        if (chunkIter.hoOff + curHo > blockCtx.actualHo) {
            curHo = blockCtx.actualHo - chunkIter.hoOff;
        }
        curWo = blockCtx.woL0;
        if (chunkIter.woOff + curWo > blockCtx.actualWo) {
            curWo = blockCtx.actualWo - chunkIter.woOff;
        }
        bandGatePending = (chunkIter.hoOff == nextBandHoOff);
        initConvFix_.SetChunkStepPos(curHo, curWo, chunkIter.hoOff, chunkIter.woOff, tiling);
    }

    __aicore__ inline void BeginNTile(uint32_t nOff, const BlockCtx& blockCtx, const TilingData& tiling,
                                      const ExtendParams* ep, FmapRange& blockWindow, uint32_t& windowElems,
                                      bool& vecQuant, bool& vecRelu, bool& dualOutput, LocalTensor<FmapT>& al1,
                                      LocalTensor<uint64_t>& scaleFb, LocalTensor<float>& reluFb,
                                      uint32_t& nL0AlignScale, uint32_t& nL0AlignRelu, uint32_t& btPp,
                                      bool& path0UsesPpb, bool& path1OwnsPpbConfig, bool& singleUbQuant, bool& ubPost,
                                      bool& ubVecQuant, bool& ubVecRelu, bool& ubUsesPpb,
                                      LocalTensor<uint64_t>& ubScaleFb, LocalTensor<float>& ubReluFb,
                                      uint32_t& curGroupCin, GlobalTensor<FmapT>& fmapGm, uint32_t& curN,
                                      bool& dualUbFlow, bool& pendingBand, uint32_t& pendingBandStart,
                                      uint32_t& pendingBandRows, uint32_t& bandTilesSinceGate) const
    {
        curN = tiling.nL0;
        if (nOff + curN > blockCtx.actualCo) {
            curN = blockCtx.actualCo - nOff;
        }
        if (pendingBand && bandTilesSinceGate == 1) {
            loadBand_(tiling, fmapGm, al1, pendingBandStart, pendingBandRows, blockWindow.orgWin, windowElems,
                      blockWindow.hiStart, blockWindow.wiStart, curGroupCin);
            SetFlag<HardEvent::MTE2_MTE1>(EVT5162_L1_LOAD_DONE);
            pendingBand = false;
        }
        bandTilesSinceGate++;
        initConvFix_.SetKernel(tiling, curN);
        dualUbFlow = (tiling.reluMode0 == tiling.reluMode1) &&
                     (ubPost || ((ep != nullptr && ep->FusedRequantEnabled()) &&
                                 ((dualOutput && UbFlowTraits5162<OutputT, Output1T, EnableUbPost>::dualUbSupported) ||
                                  singleUbQuant)));
        this->ConfigFixpipeForTile(vecQuant, vecRelu, dualOutput, scaleFb, reluFb, nL0AlignScale, nL0AlignRelu, btPp,
                                   path0UsesPpb, path1OwnsPpbConfig, ubVecQuant, ubVecRelu, ubUsesPpb, ubScaleFb,
                                   ubReluFb, dualUbFlow);
    }

    __aicore__ inline void LoadBl0Tile(
        uint32_t nOff, const BlockCtx& blockCtx, const TilingData& tiling, bool& vecQuant, bool& vecRelu,
        bool& dualOutput, LocalTensor<WeightT>& bl1, LocalTensor<BiasT>& biasL1, LocalTensor<uint64_t>& scaleL1,
        LocalTensor<float>& reluL1, LocalTensor<uint64_t>& scaleFb, LocalTensor<float>& reluFb, uint32_t& nL0AlignScale,
        uint32_t& nL0AlignRelu, bool& l0bSingleSlot, uint32_t& bl0HalfElems, LocalTensor<WeightT>& wholeBl0,
        uint32_t& btHalfElems, LocalTensor<L0cT>& wholeBT, uint32_t& btPp, uint32_t& bl0HalfTurn, bool& bl0Prefetched,
        uint32_t& bl0PrefetchedHalf, uint32_t& ppbPath0Pend, uint32_t& ubPpbPend, bool& ubVecQuant, bool& ubVecRelu,
        bool& ubUsesPpb, LocalTensor<uint64_t>& ubScaleFb, LocalTensor<float>& ubReluFb,
        LocalTensor<uint64_t>& ubScaleL1, LocalTensor<float>& ubReluL1, uint32_t& kTotalCur, bool& singleKWhole,
        uint32_t& curN, bool& dualUbFlow, LocalTensor<WeightT>& bl0, LocalTensor<L0cT>& biasBT, uint32_t& kL0Chunk,
        bool& bl1Waited, bool& biasWaited, bool& scaleWaited, bool& reluWaited, uint32_t& bl0Slot) const
    {
        biasBT = wholeBT[(btPp & 1) * btHalfElems];
        if (!bl0Prefetched) {
            bl0Slot = l0bSingleSlot ? 0 : (bl0HalfTurn & 1u);
            WaitFlag<HardEvent::M_MTE1>(bl0Slot ? FL_L0B_RING1 : FL_L0B_RING0);
            if (!bl1Waited) {
                WaitFlag<HardEvent::MTE2_MTE1>(FL_BL1_L1_DONE);
                bl1Waited = true;
            }
            bl0 = wholeBl0[bl0Slot * bl0HalfElems];
            uint32_t bl0CurK0 = kL0Chunk;
            if (singleKWhole) {
                bl0CurK0 = static_cast<uint32_t>(AlignB(kTotalCur, GK0));
            }
            loadBl0_(blockCtx, bl0, bl1, 0, bl0CurK0, nOff, curN);
            bl0HalfTurn++;
            if (tiling.hasBias && !biasWaited) {
                WaitFlag<HardEvent::MTE2_MTE1>(FL_BIAS_L1_DONE);
                biasWaited = true;
            }
            if (tiling.hasBias) {
                loadBiasToBt_(biasBT, biasL1, nOff, curN);
            }
            DualOutputWaitPpbPath0Ready(ppbPath0Pend);
            if (vecQuant && !scaleWaited) {
                WaitFlag<HardEvent::MTE2_MTE1>(FL_SCALE_L1_DONE);
                scaleWaited = true;
            }
            if (vecQuant && !dualUbFlow) {
                LocalTensor<uint64_t>
                    scaleFbDst = scaleFb[(dualOutput ? 0 : (btPp & 1)) * (nL0AlignScale / sizeof(uint64_t))];
                LocalTensor<uint64_t> scaleL1Src = scaleL1[nOff];
                initConvFix_.template LoadChannelWiseFB<uint64_t>(scaleFbDst, scaleL1Src, curN,
                                                                  PostProcBufBlockMode::PRE_QUANT);
            }
            if (vecRelu && !reluWaited) {
                WaitFlag<HardEvent::MTE2_MTE1>(FL_RELU_L1_DONE);
                reluWaited = true;
            }
            if (vecRelu && !dualUbFlow) {
                LocalTensor<float> reluFbDst = reluFb[(dualOutput ? 0 : (btPp & 1)) * (nL0AlignRelu / sizeof(float))];
                LocalTensor<float> reluL1Src = reluL1[nOff];
                initConvFix_.template LoadChannelWiseFB<float>(reluFbDst, reluL1Src, curN,
                                                               PostProcBufBlockMode::PRE_RELU);
            }
            if (dualUbFlow && ubUsesPpb) {
                this->template LoadUbPpb<EVT5162_PPB_READ_DONE>(nOff, curN, ubPpbPend, ubVecQuant, ubVecRelu, ubScaleFb,
                                                                ubReluFb, ubScaleL1, ubReluL1);
            }
            if (!dualUbFlow && (vecQuant || vecRelu)) {
                SetFlag<HardEvent::MTE1_FIX>((btPp & 1U) ? EVT5162_FIX_M_RING1 : EVT5162_FIX_M_RING0);
            }
        } else {
            bl0Slot = bl0PrefetchedHalf;
            bl0 = wholeBl0[bl0Slot * bl0HalfElems];
            bl0Prefetched = false;
        }
        btPp++;
    }

    __aicore__ inline void StartKTiles(bool& dualOutput, uint32_t& l1ResPp, bool& dualUbFlow, uint16_t& lastCin,
                                       uint32_t& dualStartHalf, uint32_t& lastBl0Slot) const
    {
        if (dualOutput && !dualUbFlow) {
            l1ResPp = (l1ResPp & ~1U) | dualStartHalf;
        }
        lastBl0Slot = 0;
        lastCin = 0;
    }

    __aicore__ inline void GateA1Band(uint32_t nOff, uint32_t kl0, const BlockCtx& blockCtx, const TilingData& tiling,
                                      FmapRange& blockWindow, uint32_t& windowElems, LocalTensor<FmapT>& al1,
                                      uint32_t& curGroupCin, GlobalTensor<FmapT>& fmapGm,
                                      typename Scheme::ChunkIter& chunkIter, uint32_t& nextBandHoOff, bool& pendingBand,
                                      uint32_t& pendingBandStart, uint32_t& pendingBandRows,
                                      uint32_t& bandTilesSinceGate, bool& bandGatePending) const
    {
        if (bandGatePending && nOff == 0 && kl0 == 0) {
            WaitFlag<HardEvent::MTE2_MTE1>(EVT5162_L1_LOAD_DONE);
            uint32_t curBandRows = (chunkIter.hoOff == 0) ? blockCtx.hoL0 : BAND_ROWS_PER_BAND * blockCtx.hoL0;
            uint32_t nextHoOff = chunkIter.hoOff + curBandRows;
            if (nextHoOff < blockCtx.actualHo) {
                uint32_t nextRows = BAND_ROWS_PER_BAND * blockCtx.hoL0;
                if (nextHoOff + nextRows > blockCtx.actualHo) {
                    nextRows = blockCtx.actualHo - nextHoOff;
                }
                pendingBandStart = BandReadEnd(tiling, blockWindow, chunkIter.hoOff, curBandRows);
                pendingBandRows = BandReadEnd(tiling, blockWindow, nextHoOff, nextRows) - pendingBandStart;
                uint32_t rows0 = (pendingBandRows + 1U) / 2U;
                loadBand_(tiling, fmapGm, al1, pendingBandStart, rows0, blockWindow.orgWin, windowElems,
                          blockWindow.hiStart, blockWindow.wiStart, curGroupCin);
                pendingBandStart += rows0;
                pendingBandRows -= rows0;
                if (pendingBandRows == 0) {
                    SetFlag<HardEvent::MTE2_MTE1>(EVT5162_L1_LOAD_DONE);
                } else {
                    pendingBand = true;
                }
                bandTilesSinceGate = 0;
            }
            nextBandHoOff = nextHoOff;
            bandGatePending = false;
        }
    }

    __aicore__ inline void LoadBl0Step(uint32_t kl0, uint32_t nOff, const BlockCtx& blockCtx, LocalTensor<WeightT>& bl1,
                                       bool& l0bSingleSlot, uint32_t& bl0HalfElems, LocalTensor<WeightT>& wholeBl0,
                                       uint32_t& bl0HalfTurn, uint32_t& kTotalCur, uint32_t& curN,
                                       LocalTensor<WeightT>& bl0, bool& isLast, uint32_t& curKAL0, uint32_t& kL0Chunk,
                                       uint32_t& kIters, uint32_t& bl0Slot, uint32_t& kOff) const
    {
        kOff = kl0 * kL0Chunk;
        isLast = (kl0 == kIters - 1);
        curKAL0 = kL0Chunk;
        uint32_t curK = kL0Chunk;
        if (isLast) {
            curKAL0 = kTotalCur - kOff;
            curK = static_cast<uint32_t>(AlignB(curKAL0, GK0));
        }
        if (kl0 > 0) {
            bl0Slot = l0bSingleSlot ? 0 : (bl0HalfTurn & 1u);
            WaitFlag<HardEvent::M_MTE1>(bl0Slot ? FL_L0B_RING1 : FL_L0B_RING0);
            bl0 = wholeBl0[bl0Slot * bl0HalfElems];
            loadBl0_(blockCtx, bl0, bl1, kOff, curK, nOff, curN);
            bl0HalfTurn++;
            SetFlag<HardEvent::MTE1_M>(bl0Slot ? FL_L0B_RING1 : FL_L0B_RING0);
        }
    }

    __aicore__ inline void ConvFixStep(uint32_t kl0, const TilingData& tiling, uint32_t& windowElems,
                                       uint32_t& l1ResFactor, bool& vecQuant, bool& dualOutput, LocalTensor<FmapT>& al1,
                                       LocalTensor<L0cT>& wholeCl0, LocalTensor<OutputT>& wholeL1Res, uint32_t& l1ResPp,
                                       uint32_t (&ringPend)[2], uint32_t& ubPpbPend, bool& ubSrcIsPath1,
                                       bool& ubVecQuant, uint8_t& ubReluMode, bool& ubUsesPpb, uint32_t& curHo,
                                       uint32_t& curWo, bool& dualUbFlow, LocalTensor<WeightT>& bl0,
                                       LocalTensor<L0cT>& biasBT, LocalTensor<FmapT>& lastASlice,
                                       LocalTensor<WeightT>& lastBl0, uint16_t& lastCin, bool& isLast,
                                       uint32_t& curKAL0, uint32_t& kIters, uint32_t& bl0Slot, uint32_t& lastBl0Slot,
                                       uint32_t& kOff) const
    {
        initConvFix_.SetL0CStridePara(curHo, curWo, isLast);
        bool firstK = (kl0 == 0);
        bool singleK = (kIters == 1);
        uint32_t processCin = 0;
        ConvFixBitModeParams convFixParams = this->MakeConvFixParams(tiling.hasBias != 0, firstK, singleK, isLast,
                                                                     curKAL0, tiling.kernelHxkernelW, processCin,
                                                                     tiling, vecQuant, dualUbFlow);
        bool l0cGate = dualOutput ? (ringPend[l1ResPp & 1] > 0) :
                                    ((kIters == 1) ? (l1ResPp > 1) : (kl0 == 1 && l1ResPp >= kIters));
        if (l0cGate) {
            event_t l0cRingId = (l1ResPp & 1) ? EVT5162_FIX_M_RING1 : EVT5162_FIX_M_RING0;
            WaitFlag<HardEvent::FIX_M>(l0cRingId);
            ringPend[l1ResPp & 1]--;
        }
        WaitFlag<HardEvent::MTE1_M>(bl0Slot ? FL_L0B_RING1 : FL_L0B_RING0);
        uint32_t aOff = (kOff / tiling.kernelHxkernelW) * windowElems;
        uint32_t half = l1ResPp & 1;
        uint32_t preHalf = (l1ResPp + 1) & 1;
        uint32_t halfOff = half * L1C_HALF_ELEMS;
        uint32_t preOff = preHalf * L1C_HALF_ELEMS;
        LocalTensor<FmapT> aSlice = al1[aOff];
        LocalTensor<L0cT> cl0Dst = wholeCl0[halfOff];
        LocalTensor<L0cT> cl0Src = wholeCl0[preOff];
        LocalTensor<OutputT> resDst = wholeL1Res[halfOff * l1ResFactor];
        this->template IssueConvFixStep<EVT5162_PPB_READ_DONE>(
            convFixParams, aSlice, bl0, biasBT, tiling.hasBias != 0, cl0Dst, cl0Src, resDst, firstK, isLast, singleK,
            half, tiling, ubPpbPend, ubSrcIsPath1, ubVecQuant, ubReluMode, ubUsesPpb, dualUbFlow);
        l1ResPp++;
        if (isLast && dualOutput && !dualUbFlow) {
            lastASlice = aSlice;
            lastBl0 = bl0;
            lastBl0Slot = bl0Slot;
            lastCin = static_cast<uint16_t>(processCin);
        } else {
            SetFlag<HardEvent::M_MTE1>(bl0Slot ? FL_L0B_RING1 : FL_L0B_RING0);
        }
    }

    __aicore__ inline void PrefetchBl0NextTile(
        uint32_t nOff, const BlockCtx& blockCtx, const TilingData& tiling, bool& vecQuant, bool& vecRelu,
        bool& dualOutput, LocalTensor<WeightT>& bl1, LocalTensor<BiasT>& biasL1, LocalTensor<uint64_t>& scaleL1,
        LocalTensor<float>& reluL1, LocalTensor<uint64_t>& scaleFb, LocalTensor<float>& reluFb, uint32_t& nL0AlignScale,
        uint32_t& nL0AlignRelu, bool& l0bSingleSlot, uint32_t& bl0HalfElems, LocalTensor<WeightT>& wholeBl0,
        uint32_t& btHalfElems, LocalTensor<L0cT>& wholeBT, uint32_t& btPp, uint32_t& bl0HalfTurn, bool& bl0Prefetched,
        uint32_t& bl0PrefetchedHalf, uint32_t& kTotalCur, bool& singleKWhole, bool& dualUbFlow,
        uint32_t& kL0Chunk) const
    {
        if (!dualOutput && !dualUbFlow && nOff + tiling.nL0 < blockCtx.actualCo) {
            uint32_t nextNOff = nOff + tiling.nL0;
            uint32_t nextCurN = tiling.nL0;
            if (nextNOff + nextCurN > blockCtx.actualCo) {
                nextCurN = blockCtx.actualCo - nextNOff;
            }
            bl0PrefetchedHalf = l0bSingleSlot ? 0 : (bl0HalfTurn & 1u);
            WaitFlag<HardEvent::M_MTE1>(bl0PrefetchedHalf ? FL_L0B_RING1 : FL_L0B_RING0);
            uint32_t nextCurK0 = kL0Chunk;
            if (singleKWhole) {
                nextCurK0 = static_cast<uint32_t>(AlignB(kTotalCur, GK0));
            }
            LocalTensor<WeightT> bl0PrefetchTensor = wholeBl0[bl0PrefetchedHalf * bl0HalfElems];
            loadBl0_(blockCtx, bl0PrefetchTensor, bl1, 0, nextCurK0, nextNOff, nextCurN);
            bl0HalfTurn++;
            if (tiling.hasBias) {
                LocalTensor<L0cT> nextBt = wholeBT[(btPp & 1) * btHalfElems];
                loadBiasToBt_(nextBt, biasL1, nextNOff, nextCurN);
            }
            if (vecQuant) {
                LocalTensor<uint64_t> nextScaleFbDst = scaleFb[(btPp & 1) * (nL0AlignScale / sizeof(uint64_t))];
                LocalTensor<uint64_t> nextScaleL1Src = scaleL1[nextNOff];
                initConvFix_.template LoadChannelWiseFB<uint64_t>(nextScaleFbDst, nextScaleL1Src, nextCurN,
                                                                  PostProcBufBlockMode::PRE_QUANT);
            }
            if (vecRelu) {
                LocalTensor<float> nextReluFbDst = reluFb[(btPp & 1) * (nL0AlignRelu / sizeof(float))];
                LocalTensor<float> nextReluL1Src = reluL1[nextNOff];
                initConvFix_.template LoadChannelWiseFB<float>(nextReluFbDst, nextReluL1Src, nextCurN,
                                                               PostProcBufBlockMode::PRE_RELU);
            }
            if (vecQuant || vecRelu) {
                SetFlag<HardEvent::MTE1_FIX>((btPp & 1U) ? EVT5162_FIX_M_RING1 : EVT5162_FIX_M_RING0);
            }
            bl0Prefetched = true;
        }
    }

    __aicore__ inline void FinishTile(
        uint32_t nOff, const BlockCtx& blockCtx, const TilingData& tiling, GM_ADDR y, const ExtendParams* ep,
        uint32_t& l1ResFactor1, bool& vecQuant, bool& vecRelu, bool& dualOutput, bool& vecQuant1, bool& vecRelu1,
        LocalTensor<uint64_t>& scale1L1, LocalTensor<float>& relu1L1, LocalTensor<uint64_t>& scale1Fb,
        LocalTensor<float>& relu1Fb, LocalTensor<L0cT>& wholeCl0, LocalTensor<OutputT>& wholeL1Res,
        LocalTensor<Output1T>& wholeL1Res1, uint32_t& l1ResPp, uint32_t (&ringPend)[2], uint32_t& ppbPath0Pend,
        UbFlowState& ubFlow, bool& path0UsesPpb, bool& path1UsesPpb, bool& path1OwnsPpbConfig, bool& ubPost,
        GroupPlan& groupPlan, bool& singleKWhole, SpatialChunk& chunk, uint32_t& curN, bool& dualUbFlow,
        LocalTensor<L0cT>& biasBT, LocalTensor<FmapT>& lastASlice, LocalTensor<WeightT>& lastBl0, uint16_t& lastCin,
        uint32_t& dualStartHalf, uint32_t& lastBl0Slot, uint32_t btPp) const
    {
        SetFlag<HardEvent::M_FIX>(EVT5162_M_FIX);
        WaitFlag<HardEvent::M_FIX>(EVT5162_M_FIX);
        uint32_t resHalf = (l1ResPp & 1) ^ 1;
        LocalTensor<UbFp16T> ubResHalf(TPosition::CO1, resHalf * L1C_HALF_SIZE_5162, L1C_HALF_ELEMS);
        this->template WriteTileOutputs<true>(nOff, resHalf, L1C_HALF_ELEMS, ubResHalf, blockCtx, tiling, y, ep,
                                              vecQuant, vecRelu, dualOutput, wholeL1Res, ubFlow, path1UsesPpb, ubPost,
                                              groupPlan, chunk, curN, dualUbFlow,
                                              (btPp & 1U) ? EVT5162_FIX_M_RING0 : EVT5162_FIX_M_RING1);
        SetFlag<HardEvent::FIX_M>((resHalf & 1) ? EVT5162_FIX_M_RING1 : EVT5162_FIX_M_RING0);
        ringPend[resHalf & 1]++;
        if (dualOutput && !dualUbFlow) {
            dualStartHalf = resHalf;
            this->template RunDualOutputTail<EVT5162_FIX_M_RING0, EVT5162_FIX_M_RING1>(
                nOff, resHalf, singleKWhole, blockCtx, tiling, ep, l1ResFactor1, vecQuant1, vecRelu1, scale1L1, relu1L1,
                scale1Fb, relu1Fb, wholeCl0, wholeL1Res1, ringPend, ppbPath0Pend, path0UsesPpb, path1UsesPpb,
                path1OwnsPpbConfig, groupPlan, chunk, curN, biasBT, lastASlice, lastBl0, lastCin);
            SetFlag<HardEvent::M_MTE1>(lastBl0Slot ? FL_L0B_RING1 : FL_L0B_RING0);
        }
    }

    __aicore__ inline void FlushPendingBand(const TilingData& tiling, FmapRange& blockWindow, uint32_t& windowElems,
                                            LocalTensor<FmapT>& al1, uint32_t& curGroupCin, GlobalTensor<FmapT>& fmapGm,
                                            typename Scheme::ChunkIter& chunkIter, uint32_t& curHo,
                                            uint32_t& nextBandHoOff, bool& pendingBand, uint32_t& pendingBandStart,
                                            uint32_t& pendingBandRows) const
    {
        if (pendingBand && chunkIter.hoOff + curHo == nextBandHoOff) {
            loadBand_(tiling, fmapGm, al1, pendingBandStart, pendingBandRows, blockWindow.orgWin, windowElems,
                      blockWindow.hiStart, blockWindow.wiStart, curGroupCin);
            SetFlag<HardEvent::MTE2_MTE1>(EVT5162_L1_LOAD_DONE);
            pendingBand = false;
        }
    }

    __aicore__ inline void Drain(uint32_t (&ringPend)[2], uint32_t& ppbPath0Pend, UbFlowState& ubFlow,
                                 uint32_t& ubPpbPend, uint32_t& a1BatchFreePend) const
    {
        if (a1BatchFreePend > 0) {
            WaitFlag<HardEvent::M_MTE2>(EVT5162_A1_BATCH_FREE);
            a1BatchFreePend--;
        }

        if (ringPend[0] > 0) {
            WaitFlag<HardEvent::FIX_M>(EVT5162_FIX_M_RING0);
        }
        if (ringPend[1] > 0) {
            WaitFlag<HardEvent::FIX_M>(EVT5162_FIX_M_RING1);
        }
        WaitFlag<HardEvent::M_MTE1>(FL_L0B_RING0);
        WaitFlag<HardEvent::M_MTE1>(FL_L0B_RING1);
        this->template DrainUbFlow<EVT5162_PPB_READ_DONE>(ppbPath0Pend, ubFlow, ubPpbPend);
    }

    __aicore__ inline void operator()(const BlockCtx& blockCtx, const TilingData& tiling, GM_ADDR x, GM_ADDR filter,
                                      GM_ADDR bias, GM_ADDR y, const ExtendParams* ep) const
    {
        uint32_t ringPend[2] = {0, 0};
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
        uint32_t curGroupCin;
        uint32_t kTotalCur;
        bool singleKWhole;
        GlobalTensor<FmapT> fmapGm;
        typename Scheme::ChunkIter chunkIter;
        SpatialChunk chunk;
        uint32_t curHo;
        uint32_t curWo;
        uint32_t curN;
        bool dualUbFlow;
        LocalTensor<WeightT> bl0;
        LocalTensor<L0cT> biasBT;
        LocalTensor<FmapT> lastASlice;
        LocalTensor<WeightT> lastBl0;
        uint16_t lastCin;
        bool isLast;
        uint32_t curKAL0;
        uint32_t kL0Chunk;
        uint32_t kIters;
        bool bl1Waited;
        bool biasWaited;
        bool scaleWaited;
        bool reluWaited;
        uint32_t nextBandHoOff;
        bool pendingBand;
        uint32_t pendingBandStart;
        uint32_t pendingBandRows;
        uint32_t bandTilesSinceGate;
        bool bandGatePending;
        uint32_t bl0Slot;
        uint32_t lastBl0Slot;
        uint32_t kOff;
        constexpr auto dualUbSrcIsPath1 = UbFlowTraits5162<OutputT, Output1T, EnableUbPost>::dualUbSrcIsPath1;
        FmapRange blockWindow = scheme_.ResolveBlockWindow(blockCtx, tiling);
        uint32_t windowElems = blockWindow.curHi * blockWindow.orgWin;
        uint32_t al1Elems = windowElems * blockCtx.cinAlignedFmap;
        uint32_t bl1Elems = blockCtx.k1Total * blockCtx.n1PerCore * GN0 * GK0;
        if (al1Elems == 0 || bl1Elems == 0 || blockCtx.kTotalFmap == 0) {
            return;
        }
        uint32_t l1ResFactor = sizeof(L0cT) / sizeof(OutputT);
        uint32_t l1ResFactor1 = sizeof(L0cT) / sizeof(Output1T);
        uint32_t co1Bytes = L1C_SIZE_5162;
        uint32_t al1Bytes = al1Elems * sizeof(FmapT);
        uint32_t al1OffBytes = static_cast<uint32_t>(AlignB(co1Bytes, L1_BANK_ALIGN_5162)) + L1_BANK_STAGGER_5162;
        uint32_t bl1Bytes = bl1Elems * sizeof(WeightT);
        uint32_t bl1OffBytes = static_cast<uint32_t>(AlignB(al1OffBytes + al1Bytes, ADDR_ALIGN_SIZE));
        uint32_t afterBl1 = bl1OffBytes + bl1Bytes;
        uint32_t biasL1Bytes = tiling.hasBias ? BiasL1ReservedBytes(tiling.singleCoreCo, sizeof(BiasT), BT_ALIGN_5162) :
                                                0;
        uint32_t biasL1OffBytes = static_cast<uint32_t>(AlignB(afterBl1, ADDR_ALIGN_SIZE));
        uint32_t afterBias = tiling.hasBias ? biasL1OffBytes + biasL1Bytes : afterBl1;
        bool vecQuant = (static_cast<uint8_t>(tiling.quantMode0) == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT));
        bool vecRelu = (static_cast<uint8_t>(tiling.reluMode0) == static_cast<uint8_t>(ReluMode::VECTOR_RELU));
        uint32_t scaleL1Bytes = vecQuant ? ChannelWiseL1Bytes5162<uint64_t>(tiling.singleCoreCo, tiling.nL0,
                                                                            PostProcBufBlockMode::PRE_QUANT) :
                                           0;
        uint32_t scaleL1OffBytes = static_cast<uint32_t>(AlignB(afterBias, ADDR_ALIGN_SIZE));
        uint32_t afterScale = vecQuant ? scaleL1OffBytes + scaleL1Bytes : afterBias;
        uint32_t reluL1Bytes = vecRelu ? ChannelWiseL1Bytes5162<float>(tiling.singleCoreCo, tiling.nL0,
                                                                       PostProcBufBlockMode::PRE_RELU) :
                                         0;
        uint32_t reluL1OffBytes = static_cast<uint32_t>(AlignB(afterScale, ADDR_ALIGN_SIZE));
        uint32_t afterRelu = vecRelu ? reluL1OffBytes + reluL1Bytes : afterScale;
        bool dualOutput = (tiling.dualOutput != 0);
        bool vecQuant1 = dualOutput &&
                         (static_cast<uint8_t>(tiling.quantMode1) == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT));
        bool vecRelu1 = dualOutput &&
                        (static_cast<uint8_t>(tiling.reluMode1) == static_cast<uint8_t>(ReluMode::VECTOR_RELU));
        uint32_t scale1L1Bytes = vecQuant1 ? ChannelWiseL1Bytes5162<uint64_t>(tiling.singleCoreCo, tiling.nL0,
                                                                              PostProcBufBlockMode::PRE_QUANT) :
                                             0;
        uint32_t scale1L1OffBytes = static_cast<uint32_t>(AlignB(afterRelu, ADDR_ALIGN_SIZE));
        uint32_t afterScale1 = vecQuant1 ? scale1L1OffBytes + scale1L1Bytes : afterRelu;
        uint32_t relu1L1Bytes = vecRelu1 ? ChannelWiseL1Bytes5162<float>(tiling.singleCoreCo, tiling.nL0,
                                                                         PostProcBufBlockMode::PRE_RELU) :
                                           0;
        uint32_t relu1L1OffBytes = static_cast<uint32_t>(AlignB(afterScale1, ADDR_ALIGN_SIZE));
        uint32_t l1EndBytes = relu1L1OffBytes + relu1L1Bytes;
        uint32_t bl1OffBankBytes = static_cast<uint32_t>(AlignB(al1OffBytes + al1Bytes, L1_BANK_ALIGN_5162)) +
                                   L1_BANK_STAGGER_5162;
        uint32_t bl1PadBytes = bl1OffBankBytes - bl1OffBytes;
        if (l1EndBytes + bl1PadBytes <= co1Bytes + L1_SIZE_5162) {
            bl1OffBytes = bl1OffBankBytes;
            biasL1OffBytes += bl1PadBytes;
            scaleL1OffBytes += bl1PadBytes;
            reluL1OffBytes += bl1PadBytes;
            scale1L1OffBytes += bl1PadBytes;
            relu1L1OffBytes += bl1PadBytes;
            l1EndBytes += bl1PadBytes;
        }
        if (l1EndBytes > co1Bytes + L1_SIZE_5162) {
            return;
        }
        LocalTensor<FmapT> al1 = LocalTensor<FmapT>(TPosition::A1, al1OffBytes, al1Elems);
        LocalTensor<WeightT> bl1 = LocalTensor<WeightT>(TPosition::B1, bl1OffBytes, bl1Elems);
        LocalTensor<BiasT> biasL1;
        if (tiling.hasBias) {
            biasL1 = LocalTensor<BiasT>(TPosition::B1, biasL1OffBytes, static_cast<uint32_t>(tiling.singleCoreCo));
        }
        LocalTensor<uint64_t> scaleL1;
        LocalTensor<float> reluL1;
        LocalTensor<uint64_t> scaleFb;
        LocalTensor<float> reluFb;
        uint32_t nL0AlignScale = static_cast<uint32_t>(AlignB(tiling.nL0 * sizeof(uint64_t), C0_SIZE));
        uint32_t nL0AlignRelu = static_cast<uint32_t>(AlignB(tiling.nL0 * sizeof(float), BT_ALIGN_5162));
        if (vecQuant) {
            scaleL1 = LocalTensor<uint64_t>(TPosition::B1, scaleL1OffBytes, scaleL1Bytes / sizeof(uint64_t));
            scaleFb = LocalTensor<uint64_t>(TPosition::C2PIPE2GM, 0, nL0AlignScale * 2 / sizeof(uint64_t));
        }
        if (vecRelu) {
            reluL1 = LocalTensor<float>(TPosition::B1, reluL1OffBytes, reluL1Bytes / sizeof(float));
            reluFb = LocalTensor<float>(TPosition::C2PIPE2GM, 0, nL0AlignRelu * 2 / sizeof(float));
        }
        LocalTensor<uint64_t> scale1L1;
        LocalTensor<float> relu1L1;
        LocalTensor<uint64_t> scale1Fb;
        LocalTensor<float> relu1Fb;
        if (vecQuant1) {
            scale1L1 = LocalTensor<uint64_t>(TPosition::B1, scale1L1OffBytes, scale1L1Bytes / sizeof(uint64_t));
            scale1Fb = LocalTensor<uint64_t>(TPosition::C2PIPE2GM, 0, nL0AlignScale / sizeof(uint64_t));
        }
        if (vecRelu1) {
            relu1L1 = LocalTensor<float>(TPosition::B1, relu1L1OffBytes, relu1L1Bytes / sizeof(float));
            relu1Fb = LocalTensor<float>(TPosition::C2PIPE2GM, 0, nL0AlignRelu / sizeof(float));
        }
        bool l0bSingleSlot = false;
        uint32_t bl0HalfElems = L1B_SIZE_5162 / 2 / sizeof(WeightT);
        LocalTensor<WeightT> wholeBl0 = LocalTensor<WeightT>(TPosition::B2, 0, L1B_SIZE_5162 / sizeof(WeightT));
        LocalTensor<L0cT> wholeCl0 = LocalTensor<L0cT>(TPosition::CO1, 0, L1C_SIZE_5162 / sizeof(L0cT));
        LocalTensor<OutputT> wholeL1Res = LocalTensor<OutputT>(TPosition::CO1, 0, L1C_SIZE_5162 / sizeof(OutputT));
        LocalTensor<Output1T> wholeL1Res1 = LocalTensor<Output1T>(TPosition::CO1, 0, L1C_SIZE_5162 / sizeof(Output1T));
        uint32_t btHalfElems = static_cast<uint32_t>(AlignB(tiling.nL0 * sizeof(L0cT), BT_ALIGN_5162)) / sizeof(L0cT);
        LocalTensor<L0cT> wholeBT = LocalTensor<L0cT>(TPosition::C2, 0, btHalfElems * 2);
        this->InitFixpipeScalars(tiling, ep);
        uint32_t l1ResPp = 0;
        uint32_t btPp = 0;
        SetFlag<HardEvent::M_MTE1>(FL_L0B_RING0);
        SetFlag<HardEvent::M_MTE1>(FL_L0B_RING1);
        uint32_t bl0HalfTurn = 0;
        bool bl0Prefetched = false;
        uint32_t bl0PrefetchedHalf = 0;
        uint32_t dualStartHalf = 0;
        uint32_t ppbPath0Pend = 0;
        UbFlowState ubFlow;
        uint32_t ubPpbPend = 0;
        this->InitUbFlowPpbFlags(tiling, vecQuant, vecRelu, dualOutput, vecQuant1, vecRelu1, path0UsesPpb, path1UsesPpb,
                                 path1OwnsPpbConfig);
        if (path1OwnsPpbConfig) {
            initConvFix_.template SetFixPipeConfigForRestore<L0cT>();
        }
        this->InitUbFlowSelection(tiling, vecQuant, vecRelu, dualOutput, vecQuant1, vecRelu1, scaleL1, reluL1, scaleFb,
                                  reluFb, scale1L1, relu1L1, scale1Fb, relu1Fb, path0UsesPpb, path1UsesPpb,
                                  singleUbQuant, ubPost, ubSrcIsPath1, ubVecQuant, ubVecRelu, ubReluMode, ubUsesPpb,
                                  ubScaleFb, ubReluFb, ubScaleL1, ubReluL1);

        uint32_t a1BatchFreePend = 0;
        for (uint32_t groupIter = 0; groupIter < scheme_.GroupIters(blockCtx); groupIter++) {
            if (!LoadGroupL1(groupIter, blockCtx, tiling, x, filter, bias, y, ep, vecQuant, vecRelu, vecQuant1,
                             vecRelu1, bl1, biasL1, scaleL1, reluL1, scale1L1, relu1L1, l0bSingleSlot, bl0HalfElems,
                             groupPlan, curGroupCin, kTotalCur, singleKWhole, fmapGm, kL0Chunk, kIters, bl1Waited,
                             biasWaited, scaleWaited, reluWaited)) {
                continue;
            }
            for (uint32_t batchIdx = 0; batchIdx < blockCtx.singleCoreBatch; batchIdx++) {
                if (a1BatchFreePend > 0) {
                    WaitFlag<HardEvent::M_MTE2>(EVT5162_A1_BATCH_FREE);
                    a1BatchFreePend--;
                }
                LoadA1FirstBand(batchIdx, blockCtx, tiling, x, blockWindow, windowElems, al1, groupPlan, curGroupCin,
                                fmapGm);
                nextBandHoOff = 0;
                pendingBand = false;
                pendingBandStart = 0;
                pendingBandRows = 0;
                bandTilesSinceGate = 0;
                for (bool more = scheme_.ChunkFirst(blockCtx, tiling, chunkIter, chunk); more;
                     more = scheme_.ChunkNext(blockCtx, tiling, chunkIter, chunk)) {
                    BeginChunk(blockCtx, tiling, chunkIter, curHo, curWo, nextBandHoOff, bandGatePending);
                    for (uint32_t nOff = 0; nOff < blockCtx.actualCo; nOff += tiling.nL0) {
                        BeginNTile(nOff, blockCtx, tiling, ep, blockWindow, windowElems, vecQuant, vecRelu, dualOutput,
                                   al1, scaleFb, reluFb, nL0AlignScale, nL0AlignRelu, btPp, path0UsesPpb,
                                   path1OwnsPpbConfig, singleUbQuant, ubPost, ubVecQuant, ubVecRelu, ubUsesPpb,
                                   ubScaleFb, ubReluFb, curGroupCin, fmapGm, curN, dualUbFlow, pendingBand,
                                   pendingBandStart, pendingBandRows, bandTilesSinceGate);
                        LoadBl0Tile(nOff, blockCtx, tiling, vecQuant, vecRelu, dualOutput, bl1, biasL1, scaleL1, reluL1,
                                    scaleFb, reluFb, nL0AlignScale, nL0AlignRelu, l0bSingleSlot, bl0HalfElems, wholeBl0,
                                    btHalfElems, wholeBT, btPp, bl0HalfTurn, bl0Prefetched, bl0PrefetchedHalf,
                                    ppbPath0Pend, ubPpbPend, ubVecQuant, ubVecRelu, ubUsesPpb, ubScaleFb, ubReluFb,
                                    ubScaleL1, ubReluL1, kTotalCur, singleKWhole, curN, dualUbFlow, bl0, biasBT,
                                    kL0Chunk, bl1Waited, biasWaited, scaleWaited, reluWaited, bl0Slot);
                        StartKTiles(dualOutput, l1ResPp, dualUbFlow, lastCin, dualStartHalf, lastBl0Slot);
                        for (uint32_t kl0 = 0; kl0 < kIters; kl0++) {
                            GateA1Band(nOff, kl0, blockCtx, tiling, blockWindow, windowElems, al1, curGroupCin, fmapGm,
                                       chunkIter, nextBandHoOff, pendingBand, pendingBandStart, pendingBandRows,
                                       bandTilesSinceGate, bandGatePending);
                            if (kl0 == 0) {
                                SetFlag<HardEvent::MTE1_M>(bl0Slot ? FL_L0B_RING1 : FL_L0B_RING0);
                            }
                            LoadBl0Step(kl0, nOff, blockCtx, bl1, l0bSingleSlot, bl0HalfElems, wholeBl0, bl0HalfTurn,
                                        kTotalCur, curN, bl0, isLast, curKAL0, kL0Chunk, kIters, bl0Slot, kOff);
                            ConvFixStep(kl0, tiling, windowElems, l1ResFactor, vecQuant, dualOutput, al1, wholeCl0,
                                        wholeL1Res, l1ResPp, ringPend, ubPpbPend, ubSrcIsPath1, ubVecQuant, ubReluMode,
                                        ubUsesPpb, curHo, curWo, dualUbFlow, bl0, biasBT, lastASlice, lastBl0, lastCin,
                                        isLast, curKAL0, kIters, bl0Slot, lastBl0Slot, kOff);
                        }
                        PrefetchBl0NextTile(nOff, blockCtx, tiling, vecQuant, vecRelu, dualOutput, bl1, biasL1, scaleL1,
                                            reluL1, scaleFb, reluFb, nL0AlignScale, nL0AlignRelu, l0bSingleSlot,
                                            bl0HalfElems, wholeBl0, btHalfElems, wholeBT, btPp, bl0HalfTurn,
                                            bl0Prefetched, bl0PrefetchedHalf, kTotalCur, singleKWhole, dualUbFlow,
                                            kL0Chunk);
                        FinishTile(nOff, blockCtx, tiling, y, ep, l1ResFactor1, vecQuant, vecRelu, dualOutput,
                                   vecQuant1, vecRelu1, scale1L1, relu1L1, scale1Fb, relu1Fb, wholeCl0, wholeL1Res,
                                   wholeL1Res1, l1ResPp, ringPend, ppbPath0Pend, ubFlow, path0UsesPpb, path1UsesPpb,
                                   path1OwnsPpbConfig, ubPost, groupPlan, singleKWhole, chunk, curN, dualUbFlow, biasBT,
                                   lastASlice, lastBl0, lastCin, dualStartHalf, lastBl0Slot, btPp);
                    }
                    FlushPendingBand(tiling, blockWindow, windowElems, al1, curGroupCin, fmapGm, chunkIter, curHo,
                                     nextBandHoOff, pendingBand, pendingBandStart, pendingBandRows);
                }
                SetFlag<HardEvent::M_MTE2>(EVT5162_A1_BATCH_FREE);
                a1BatchFreePend = 1;
            }
        }
        Drain(ringPend, ppbPath0Pend, ubFlow, ubPpbPend, a1BatchFreePend);
    }
};

template <typename FmapT, typename WeightT, typename BiasT, typename OutputT, typename Output1T, bool IsNHWCin,
          bool IsNHWCout, ConvFormat WeightFmt, typename TilingData, bool EnableUbPost = false>
struct FullLoadPipelineUb5162 {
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
        FullLoadProcessorUb5162<BlockCtxT, TilingData, Scheme, EnableUbPost> processor;
        processor(blockCtx, tiling, x, filter, bias, y, ep);
    }
};
} // namespace small_conv_5162_ub

#endif // FULL_LOAD_PROCESSOR_UB_5162_H
