/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// UB fusion variant of the smallkernel weight_partload template of this chip.
#ifndef WEIGHT_PARTLOAD_PROCESSOR_UB_5162_H
#define WEIGHT_PARTLOAD_PROCESSOR_UB_5162_H

#include "weight_partload_processor_5162.h"
#include "../conv2d_small_kernel_ub_flow_5162.h"

namespace small_conv_5162_ub {
using namespace small_conv_5162;

using small_conv::FmapRange;
using small_conv::GroupPlan;
using small_conv::LoadChannelWiseL1FullLoad;
using small_conv::LoadWeightBlockTool;
using small_conv::SetupFmapGmBatchTool;
using small_conv::SetupGmTool;
using small_conv::SpatialChunk;

constexpr uint32_t PPB_SLOT_NUM = 2;

template <typename BlockCtx, typename TilingData, typename Scheme, bool EnableUbPost = false>
struct WeightPartloadProcessorUb5162 : public WeightPartloadProcessor5162<BlockCtx, TilingData, Scheme>,
                                       public UbFlowBase5162<BlockCtx, TilingData, Scheme, EnableUbPost> {
    using Base = WeightPartloadProcessor5162<BlockCtx, TilingData, Scheme>;
    using Base::copyOut_;
    using Base::GK0;
    using Base::GK0Fmap;
    using Base::loadBiasToBt_;
    using Base::loadBl0Block_;
    using Base::loadWeightBlock_;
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
    __aicore__ inline uint32_t K1BlkCap(const BlockCtx& blockCtx, const TilingData& tiling, uint32_t a1Bytes,
                                        uint32_t channelWiseBytes) const
    {
        uint32_t k1Blk = static_cast<uint32_t>(tiling.kBL1) / GK0;
        uint32_t nTileStep = NTileStep(tiling);
        uint32_t n1Tile = static_cast<uint32_t>(AlignB(nTileStep, GN0)) / GN0;
        uint32_t sliceBytes = k1Blk * n1Tile * GN0 * GK0 * sizeof(WeightT);
        uint32_t biasBytes = tiling.hasBias ?
                                 static_cast<uint32_t>(AlignB(tiling.singleCoreCo * sizeof(BiasT), BT_ALIGN_5162)) :
                                 0;
        uint64_t total = static_cast<uint64_t>(a1Bytes) + 2 * sliceBytes + biasBytes + channelWiseBytes;
        if (total <= L1_SIZE_5162) {
            return k1Blk;
        }
        uint64_t avail = L1_SIZE_5162 - a1Bytes - biasBytes - channelWiseBytes;
        uint32_t rowBytes = n1Tile * GN0 * GK0 * sizeof(WeightT);
        if (rowBytes == 0 || avail < 2 * rowBytes) {
            return 1;
        }
        uint32_t k1Cap = static_cast<uint32_t>(avail / (2 * rowBytes));
        return k1Cap < k1Blk ? (k1Cap > 0 ? k1Cap : 1) : k1Blk;
    }

    static __aicore__ inline uint32_t NTileStep(const TilingData& tiling)
    {
        return tiling.nL0 < tiling.nBL1 ? static_cast<uint32_t>(tiling.nL0) : static_cast<uint32_t>(tiling.nBL1);
    }

    __aicore__ inline void PrelaunchUbPostAdd(const BlockCtx& blockCtx, const TilingData& tiling,
                                              const ExtendParams* ep, UbFlowState& st, uint32_t outOff,
                                              uint32_t fpMSize, uint32_t fpDnNum, uint32_t fpDstDnStride, uint32_t curN,
                                              uint32_t nOff, uint32_t groupCoutOff) const
    {
        GM_ADDR addAddr = (ep != nullptr) ? ep->FusedV2().x2 : nullptr;
        if (AscendC::IsSameType<OutputT, int8_t>::value) {
            UbPostPrelaunchAdd5162<false>(blockCtx, tiling, ep, addAddr, st, outOff, fpMSize, fpDnNum, fpDstDnStride,
                                          curN, nOff, groupCoutOff);
        } else {
            UbPostPrelaunchAdd5162<true>(blockCtx, tiling, ep, addAddr, st, outOff, fpMSize, fpDnNum, fpDstDnStride,
                                         curN, nOff, groupCoutOff);
        }
    }

    static __aicore__ inline uint32_t NBlkCnt(const BlockCtx& blockCtx, const TilingData& tiling)
    {
        return static_cast<uint32_t>(CeilDiv(blockCtx.actualCo, tiling.nBL1));
    }

    __aicore__ inline bool LoadGroupL1(uint32_t groupIter, const BlockCtx& blockCtx, const TilingData& tiling,
                                       GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y, const ExtendParams* ep,
                                       bool& vecQuant, bool& vecRelu, bool& vecQuant1, bool& vecRelu1,
                                       LocalTensor<BiasT>& biasL1, LocalTensor<uint64_t>& scaleL1,
                                       LocalTensor<float>& reluL1, LocalTensor<uint64_t>& scale1L1,
                                       LocalTensor<float>& relu1L1, GroupPlan& groupPlan, uint32_t& curGroupCin,
                                       uint32_t& kTotalCur, GlobalTensor<FmapT>& fmapGm, uint32_t& kBL1Eff,
                                       uint32_t& kBlkCnt, uint32_t& nBlk, uint32_t& nBlkCnt,
                                       GlobalTensor<WeightT>& filterGm, uint32_t& n1Total) const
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
        if (curGroupCin < blockCtx.groupCinStep) {
            kTotalCur = static_cast<uint32_t>(AlignB(curGroupCin, GK0Fmap)) * tiling.kh * tiling.kw;
            kBlkCnt = static_cast<uint32_t>(CeilDiv(kTotalCur, kBL1Eff));
        }
        nBlkCnt = static_cast<uint32_t>(CeilDiv(blockCtx.actualCo, nBlk));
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
        n1Total = static_cast<uint32_t>(AlignB(blockCtx.groupCoutStep, GN0)) / GN0;
        if (tiling.hasBias && blockCtx.actualCo > 0) {
            LoadChannelWiseL1FullLoad<BiasT>(biasL1, biasGm[0], blockCtx.actualCo);
        }
        if (vecQuant && blockCtx.actualCo > 0) {
            LoadChannelWiseL1FullLoad<uint64_t>(scaleL1, scale0Gm[0], blockCtx.actualCo);
        }
        if (vecRelu && blockCtx.actualCo > 0) {
            LoadChannelWiseL1FullLoad<float>(reluL1, reluWeight0Gm[0], blockCtx.actualCo);
        }
        if (vecQuant1 && blockCtx.actualCo > 0) {
            LoadChannelWiseL1FullLoad<uint64_t>(scale1L1, scale1Gm[0], blockCtx.actualCo);
        }
        if (vecRelu1 && blockCtx.actualCo > 0) {
            LoadChannelWiseL1FullLoad<float>(relu1L1, reluWeight1Gm[0], blockCtx.actualCo);
        }
        return true;
    }

    __aicore__ inline void LoadA1Window(uint32_t batchIdx, const BlockCtx& blockCtx, const TilingData& tiling,
                                        GM_ADDR x, FmapRange& blockWindow, LocalTensor<FmapT>& al1,
                                        GroupPlan& groupPlan, uint32_t& curGroupCin, GlobalTensor<FmapT>& fmapGm) const
    {
        blockCtx.curBatchIdx = blockCtx.batchStart + batchIdx;
        setupFmapGmBatch_(tiling, x, blockCtx.curBatchIdx, groupPlan.groupChanOff, fmapGm);
        scheme_.LoadFmapWindow(tiling, fmapGm, al1, blockWindow.curHi, blockWindow.hiStart, blockWindow.curWi,
                               blockWindow.wiStart, 0, curGroupCin);
        SetFlag<HardEvent::MTE2_MTE1>(EVT5162_L1_LOAD_DONE_V2);
        WaitFlag<HardEvent::MTE2_MTE1>(EVT5162_L1_LOAD_DONE_V2);
        initConvFix_.SetFMatrixWindow(blockWindow, tiling);
    }

    __aicore__ inline void BeginChunk(const BlockCtx& blockCtx, const TilingData& tiling,
                                      typename Scheme::ChunkIter& chunkIter, uint32_t& curHo, uint32_t& curWo) const
    {
        curHo = blockCtx.hoL0;
        if (chunkIter.hoOff + curHo > blockCtx.actualHo) {
            curHo = blockCtx.actualHo - chunkIter.hoOff;
        }
        curWo = blockCtx.woL0;
        if (chunkIter.woOff + curWo > blockCtx.actualWo) {
            curWo = blockCtx.actualWo - chunkIter.woOff;
        }
        initConvFix_.SetChunkStepPos(curHo, curWo, chunkIter.hoOff, chunkIter.woOff, tiling);
    }

    __aicore__ inline void BeginNTile(const TilingData& tiling, const ExtendParams* ep, bool& vecQuant, bool& vecRelu,
                                      bool& dualOutput, LocalTensor<uint64_t>& scaleFb, LocalTensor<float>& reluFb,
                                      uint32_t& nL0AlignScale, uint32_t& nL0AlignRelu, uint32_t& btHalfElems,
                                      LocalTensor<L0cT>& wholeBT, uint32_t& btPp, UbFlowState& ubFlow,
                                      bool& path0UsesPpb, bool& path1OwnsPpbConfig, bool& singleUbQuant, bool& ubPost,
                                      bool& ubVecQuant, bool& ubVecRelu, bool& ubUsesPpb,
                                      LocalTensor<uint64_t>& ubScaleFb, LocalTensor<float>& ubReluFb,
                                      SpatialChunk& chunk, uint32_t& curN, bool& dualUbFlow, LocalTensor<L0cT>& biasBT,
                                      bool& ubPostDoubleBuf, bool& bl0K0Loaded, bool& bl0K0Prefetched) const
    {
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
        bl0K0Prefetched = bl0K0Loaded;
        bl0K0Loaded = false;
        biasBT = wholeBT[(btPp & 1) * btHalfElems];
        initConvFix_.SetKernel(tiling, curN);
        this->ConfigFixpipeForTile(vecQuant, vecRelu, dualOutput, scaleFb, reluFb, nL0AlignScale, nL0AlignRelu, btPp,
                                   path0UsesPpb, path1OwnsPpbConfig, ubVecQuant, ubVecRelu, ubUsesPpb, ubScaleFb,
                                   ubReluFb, dualUbFlow);
    }

    __aicore__ inline void LoadBtPpbForTile(const TilingData& tiling, bool& vecQuant, bool& vecRelu, bool& dualOutput,
                                            LocalTensor<BiasT>& biasL1, LocalTensor<uint64_t>& scaleL1,
                                            LocalTensor<float>& reluL1, LocalTensor<uint64_t>& scaleFb,
                                            LocalTensor<float>& reluFb, uint32_t& nL0AlignScale, uint32_t& nL0AlignRelu,
                                            uint32_t& btPp, uint32_t& curN, bool& dualUbFlow, LocalTensor<L0cT>& biasBT,
                                            uint32_t& nOff, bool& bl0K0Prefetched,
                                            uint32_t (&ppbPend)[PPB_SLOT_NUM]) const
    {
        if (!bl0K0Prefetched) {
            if (tiling.hasBias) {
                loadBiasToBt_(biasBT, biasL1, nOff, curN);
            }
            if (!dualOutput && !dualUbFlow) {
                const uint32_t ppbSlot = btPp & 1U;
                // The path-0 PPB slot is rewritten only after the copy-out that read it has finished.
                if ((vecQuant || vecRelu) && ppbPend[ppbSlot] > 0) {
                    WaitFlag<HardEvent::FIX_MTE1>(ppbSlot ? EVT5162_FIX_MTE1_PPB1 : EVT5162_FIX_MTE1_PPB0);
                    ppbPend[ppbSlot]--;
                }
                if (vecQuant) {
                    LocalTensor<uint64_t> scaleFbDst = scaleFb[ppbSlot * (nL0AlignScale / sizeof(uint64_t))];
                    LocalTensor<uint64_t> scaleL1Src = scaleL1[nOff];
                    initConvFix_.template LoadChannelWiseFB<uint64_t>(scaleFbDst, scaleL1Src, curN,
                                                                      PostProcBufBlockMode::PRE_QUANT);
                }
                if (vecRelu) {
                    LocalTensor<float> reluFbDst = reluFb[ppbSlot * (nL0AlignRelu / sizeof(float))];
                    LocalTensor<float> reluL1Src = reluL1[nOff];
                    initConvFix_.template LoadChannelWiseFB<float>(reluFbDst, reluL1Src, curN,
                                                                   PostProcBufBlockMode::PRE_RELU);
                }
                if (vecQuant || vecRelu) {
                    SetFlag<HardEvent::MTE1_FIX>(ppbSlot ? WP_L0C_RING1 : WP_L0C_RING0);
                }
            }
        }
    }

    __aicore__ inline void LoadBl1Slice(uint32_t kBlk, const BlockCtx& blockCtx, const TilingData& tiling,
                                        LocalTensor<WeightT>& bl1, uint32_t& bl1ElemPerSlice, bool& prefetchNextTile,
                                        uint32_t& b1Pp, GlobalTensor<WeightT>& filterGm, uint32_t& n1Total,
                                        uint32_t& nOff, uint32_t& n1TileCur, bool& bl0K0Prefetched, uint32_t& kBlkOff,
                                        uint32_t& curKBlk, LocalTensor<WeightT>& bl1Half,
                                        LocalTensor<WeightT>& bl1Next) const
    {
        bl1Half = bl1[((b1Pp + kBlk) & 1) * bl1ElemPerSlice];
        bl1Next = bl1[((b1Pp + kBlk + 1) & 1) * bl1ElemPerSlice];
        if (kBlk == 0 && bl0K0Prefetched) {
        } else if (kBlk == 0 && prefetchNextTile) {
            WaitFlag<HardEvent::MTE2_MTE1>(EVT5162_BL1_SLICE_READY);
            prefetchNextTile = false;
        } else if (kBlk == 0) {
            LoadWeightSliceSync5162<EVT5162_BL1_SLICE_FREE, EVT5162_BL1_SLICE_READY>(
                loadWeightBlock_, blockCtx, tiling, filterGm, bl1Half, kBlkOff, curKBlk, nOff, n1TileCur, n1Total);
        } else {
            WaitFlag<HardEvent::MTE2_MTE1>(EVT5162_BL1_SLICE_READY);
        }
    }

    __aicore__ inline void PrefetchBl1Next(uint32_t kl0, uint32_t kBlk, const BlockCtx& blockCtx,
                                           const TilingData& tiling, uint32_t& kTotalCur, uint32_t& kBL1Eff,
                                           GlobalTensor<WeightT>& filterGm, uint32_t& n1Total, uint32_t& nOff,
                                           uint32_t& n1TileCur, bool& isLastKBlk, LocalTensor<WeightT>& bl1Next,
                                           uint32_t& kl0Iters) const
    {
        if (kl0 == kl0Iters / 2 && !isLastKBlk) {
            uint32_t nextKBlkOff = (kBlk + 1) * kBL1Eff;
            uint32_t nextKBlk = kTotalCur - nextKBlkOff;
            if (nextKBlk > kBL1Eff) {
                nextKBlk = kBL1Eff;
            }
            LoadWeightSliceAsync5162<EVT5162_BL1_SLICE_FREE, EVT5162_BL1_SLICE_READY>(
                loadWeightBlock_, blockCtx, tiling, filterGm, bl1Next, nextKBlkOff, nextKBlk, nOff, n1TileCur, n1Total);
        }
    }

    __aicore__ inline void PrefetchBl1NextTile(
        uint32_t kl0, uint32_t nTileOff, uint32_t nBlkIdx, const BlockCtx& blockCtx, const TilingData& tiling,
        const ExtendParams* ep, LocalTensor<WeightT>& bl1, UbFlowState& ubFlow, bool& ubPost, GroupPlan& groupPlan,
        uint32_t& kTotalCur, SpatialChunk& chunk, uint32_t& curN, bool& dualUbFlow, bool& ubPostDoubleBuf,
        uint32_t& kBL1Eff, uint32_t& kBlkCnt, uint32_t& nTileStep, uint32_t& nBlk, uint32_t& nBlkCnt,
        uint32_t& bl1ElemPerSlice, bool& prefetchNextTile, uint32_t& b1Pp, GlobalTensor<WeightT>& filterGm,
        uint32_t& n1Total, uint32_t& curNBlk, uint32_t& nOff, bool& isLastKBlk, uint32_t& kl0Iters) const
    {
        if (kl0 == kl0Iters / 2 && isLastKBlk) {
            bool prelaunchAdd = (dualUbFlow && ubPost);
            if (prelaunchAdd && ubPostDoubleBuf) {
                PrelaunchUbPostAdd(blockCtx, tiling, ep, ubFlow, chunk.outOff, chunk.fpMSize, chunk.fpDnNum,
                                   chunk.fpDstDnStride, curN, nOff, groupPlan.groupCoutOff);
            }
            uint32_t nextNOff = 0;
            uint32_t nextCurN = 0;
            bool hasNextTile = false;
            if (nTileOff + nTileStep < curNBlk) {
                nextNOff = nOff + nTileStep;
                nextCurN = curNBlk - (nTileOff + nTileStep);
                if (nextCurN > nTileStep) {
                    nextCurN = nTileStep;
                }
                hasNextTile = true;
            } else if (nBlkIdx + 1 < nBlkCnt) {
                uint32_t nextNBlkStart = (nBlkIdx + 1) * nBlk;
                nextNOff = nextNBlkStart;
                nextCurN = blockCtx.actualCo - nextNBlkStart;
                if (nextCurN > nTileStep) {
                    nextCurN = nTileStep;
                }
                hasNextTile = nextCurN > 0;
            }
            if (hasNextTile) {
                uint32_t nextN1Tile = static_cast<uint32_t>(AlignB(nextCurN, GN0)) / GN0;
                uint32_t nextKBlk0 = kTotalCur > kBL1Eff ? kBL1Eff : kTotalCur;
                LocalTensor<WeightT> bl1NextTile = bl1[((b1Pp + kBlkCnt) & 1) * bl1ElemPerSlice];
                LoadWeightSliceAsync5162<EVT5162_BL1_SLICE_FREE, EVT5162_BL1_SLICE_READY>(
                    loadWeightBlock_, blockCtx, tiling, filterGm, bl1NextTile, 0, nextKBlk0, nextNOff, nextN1Tile,
                    n1Total);
                prefetchNextTile = true;
            }
            if (prelaunchAdd && !ubPostDoubleBuf) {
                PrelaunchUbPostAdd(blockCtx, tiling, ep, ubFlow, chunk.outOff, chunk.fpMSize, chunk.fpDnNum,
                                   chunk.fpDstDnStride, curN, nOff, groupPlan.groupCoutOff);
            }
        }
    }

    __aicore__ inline void LoadBl0Step(uint32_t kBlk, uint32_t kl0, bool& l0bSingleSlot, uint32_t& bl0HalfElems,
                                       LocalTensor<WeightT>& wholeBl0, uint32_t& l1ResPp, uint32_t& bl0PrefetchedHalf,
                                       LocalTensor<WeightT>& bl0, uint32_t& kOffInner, uint32_t (&l0bPend)[2],
                                       uint32_t& n1TileCur, bool& bl0K0Prefetched, LocalTensor<WeightT>& bl1Half,
                                       uint32_t& curKInner, uint32_t& l0bSlot, event_t& l0bId) const
    {
        bool bl0Here = true;
        if (kBlk == 0 && kl0 == 0 && bl0K0Prefetched) {
            l0bSlot = bl0PrefetchedHalf;
            bl0Here = false;
        } else {
            l0bSlot = l0bSingleSlot ? 0 : (l1ResPp & 1);
            if (l0bPend[l0bSlot] > 0) {
                WaitFlag<HardEvent::M_MTE1>(l0bSlot ? WP_L0B_RING1 : WP_L0B_RING0);
                l0bPend[l0bSlot]--;
            }
        }
        l0bId = l0bSlot ? WP_L0B_RING1 : WP_L0B_RING0;
        bl0 = wholeBl0[l0bSlot * bl0HalfElems];
        if (bl0Here) {
            loadBl0Block_(bl0, bl1Half, kOffInner, curKInner, n1TileCur);
            SetFlag<HardEvent::MTE1_M>(l0bId);
        }
    }

    __aicore__ inline void LoadPpbForStep(bool& vecQuant, bool& vecRelu, bool& dualOutput,
                                          LocalTensor<uint64_t>& scaleL1, LocalTensor<float>& reluL1,
                                          LocalTensor<uint64_t>& scaleFb, LocalTensor<float>& reluFb,
                                          uint32_t& ppbPath0Pend, uint32_t& ubPpbPend, bool& path0UsesPpb,
                                          bool& ubVecQuant, bool& ubVecRelu, bool& ubUsesPpb,
                                          LocalTensor<uint64_t>& ubScaleFb, LocalTensor<float>& ubReluFb,
                                          LocalTensor<uint64_t>& ubScaleL1, LocalTensor<float>& ubReluL1,
                                          uint32_t& curN, bool& dualUbFlow, uint32_t& nOff, bool& isLastStep) const
    {
        if (dualOutput && !dualUbFlow && path0UsesPpb && isLastStep) {
            DualOutputWaitPpbPath0Ready(ppbPath0Pend);
            if (vecQuant) {
                LocalTensor<uint64_t> scaleFbDst = scaleFb[0];
                LocalTensor<uint64_t> scaleL1Src = scaleL1[nOff];
                initConvFix_.template LoadChannelWiseFB<uint64_t>(scaleFbDst, scaleL1Src, curN,
                                                                  PostProcBufBlockMode::PRE_QUANT);
            }
            if (vecRelu) {
                LocalTensor<float> reluFbDst = reluFb[0];
                LocalTensor<float> reluL1Src = reluL1[nOff];
                initConvFix_.template LoadChannelWiseFB<float>(reluFbDst, reluL1Src, curN,
                                                               PostProcBufBlockMode::PRE_RELU);
            }
            SetFlag<HardEvent::MTE1_FIX>(EVT5162_PPB_READY_FIX);
        }
        if (dualUbFlow && ubUsesPpb && isLastStep) {
            this->template LoadUbPpb<WP_PPB_READ_DONE>(nOff, curN, ubPpbPend, ubVecQuant, ubVecRelu, ubScaleFb,
                                                       ubReluFb, ubScaleL1, ubReluL1);
        }
    }

    __aicore__ inline void ConvFixStep(uint32_t kBlk, uint32_t kl0, const TilingData& tiling, uint32_t& windowElems,
                                       uint32_t& l1ResFactor, bool& vecQuant, bool& dualOutput, LocalTensor<FmapT>& al1,
                                       LocalTensor<L0cT>& wholeCl0, LocalTensor<OutputT>& wholeL1Res, uint32_t& l1ResPp,
                                       uint32_t (&ringPend)[2], uint32_t& ubPpbPend, bool& ubSrcIsPath1,
                                       bool& ubVecQuant, uint8_t& ubReluMode, bool& ubUsesPpb, uint32_t& curHo,
                                       uint32_t& curWo, bool& dualUbFlow, LocalTensor<WeightT>& bl0,
                                       LocalTensor<L0cT>& biasBT, LocalTensor<FmapT>& lastASlice,
                                       LocalTensor<WeightT>& lastBl0, uint16_t& lastCin, uint32_t& curKAL0,
                                       uint32_t& kOffInner, uint32_t (&l0bPend)[2], uint32_t& kStepInTile,
                                       bool& lastSingleK, event_t& lastL0bId, uint32_t& lastL0bSlot,
                                       bool& lastL0bFreeDeferred, uint32_t& kBlkOff, bool& singleK, bool& isLastStep,
                                       uint32_t& l0bSlot, event_t& l0bId) const
    {
        initConvFix_.SetL0CStridePara(curHo, curWo, isLastStep);
        bool firstK = (kBlk == 0) && (kl0 == 0);
        uint32_t processCin = 0;
        ConvFixBitModeParams convFixParams = this->MakeConvFixParams(tiling.hasBias != 0, firstK, singleK, isLastStep,
                                                                     curKAL0, tiling.kernelHxkernelW, processCin,
                                                                     tiling, vecQuant, dualUbFlow);
        bool l0cGateStep = dualOutput ? true : (singleK ? (kStepInTile == 0) : (kStepInTile == 1));
        if (l0cGateStep && ringPend[l1ResPp & 1] > 0) {
            WaitFlag<HardEvent::FIX_M>((l1ResPp & 1) ? WP_L0C_RING1 : WP_L0C_RING0);
            ringPend[l1ResPp & 1]--;
        }
        WaitFlag<HardEvent::MTE1_M>(l0bId);
        uint32_t aOff = ((kBlkOff + kOffInner) / tiling.kernelHxkernelW) * windowElems;
        uint32_t half = l1ResPp & 1;
        uint32_t preHalf = (l1ResPp + 1) & 1;
        uint32_t halfOff = half * L1C_HALF_ELEMS;
        uint32_t preOff = preHalf * L1C_HALF_ELEMS;
        LocalTensor<FmapT> aSlice = al1[aOff];
        LocalTensor<L0cT> cl0Dst = wholeCl0[halfOff];
        LocalTensor<L0cT> cl0Src = wholeCl0[preOff];
        LocalTensor<OutputT> resDst = wholeL1Res[halfOff * l1ResFactor];
        this->template IssueConvFixStep<WP_PPB_READ_DONE>(
            convFixParams, aSlice, bl0, biasBT, tiling.hasBias != 0, cl0Dst, cl0Src, resDst, firstK, isLastStep,
            singleK, half, tiling, ubPpbPend, ubSrcIsPath1, ubVecQuant, ubReluMode, ubUsesPpb, dualUbFlow);
        if (isLastStep) {
            lastASlice = aSlice;
            lastBl0 = bl0;
            lastCin = static_cast<uint16_t>(processCin);
            lastSingleK = singleK;
        }
        l1ResPp++;
        kStepInTile++;
        if (dualOutput && !dualUbFlow && isLastStep) {
            lastL0bId = l0bId;
            lastL0bSlot = l0bSlot;
            lastL0bFreeDeferred = true;
        } else {
            SetFlag<HardEvent::M_MTE1>(l0bId);
            l0bPend[l0bSlot]++;
        }
    }

    __aicore__ inline void PrefetchBl0NextTile(
        uint32_t nTileOff, uint32_t nBlkIdx, const BlockCtx& blockCtx, const TilingData& tiling, bool& vecQuant,
        bool& vecRelu, bool& dualOutput, LocalTensor<WeightT>& bl1, LocalTensor<BiasT>& biasL1,
        LocalTensor<uint64_t>& scaleL1, LocalTensor<float>& reluL1, LocalTensor<uint64_t>& scaleFb,
        LocalTensor<float>& reluFb, uint32_t& nL0AlignScale, uint32_t& nL0AlignRelu, bool& l0bSingleSlot,
        uint32_t& bl0HalfElems, LocalTensor<WeightT>& wholeBl0, uint32_t& btHalfElems, LocalTensor<L0cT>& wholeBT,
        uint32_t& l1ResPp, uint32_t& btPp, uint32_t& bl0PrefetchedHalf, uint32_t& kTotalCur, bool& dualUbFlow,
        uint32_t& kBL1Eff, uint32_t& kBlkCnt, uint32_t& nTileStep, uint32_t& nBlk, uint32_t& bl1ElemPerSlice,
        uint32_t (&l0bPend)[2], bool& bl0K0Loaded, bool& prefetchNextTile, uint32_t& b1Pp, uint32_t& curNBlk,
        uint32_t& nOff, uint32_t (&ppbPend)[PPB_SLOT_NUM]) const
    {
        if (prefetchNextTile && !dualOutput && !dualUbFlow) {
            WaitFlag<HardEvent::MTE2_MTE1>(EVT5162_BL1_SLICE_READY);
            prefetchNextTile = false;
            const uint32_t nextPpbSlot = btPp & 1U;
            // btPp already points at the next tile here; wait until its previous PPB reader has finished.
            if ((vecQuant || vecRelu) && ppbPend[nextPpbSlot] > 0) {
                WaitFlag<HardEvent::FIX_MTE1>(nextPpbSlot ? EVT5162_FIX_MTE1_PPB1 : EVT5162_FIX_MTE1_PPB0);
                ppbPend[nextPpbSlot]--;
            }
            uint32_t nextNOff = nOff;
            uint32_t nextCurN = curNBlk - (nTileOff + nTileStep);
            if (nextCurN > nTileStep) {
                nextCurN = nTileStep;
            }
            if (nTileOff + nTileStep < curNBlk) {
                nextNOff = nOff + nTileStep;
            } else {
                nextNOff = (nBlkIdx + 1) * nBlk;
                nextCurN = blockCtx.actualCo - nextNOff;
                if (nextCurN > nTileStep) {
                    nextCurN = nTileStep;
                }
            }
            uint32_t nextN1Tile = static_cast<uint32_t>(AlignB(nextCurN, GN0)) / GN0;
            bl0PrefetchedHalf = l0bSingleSlot ? 0 : (l1ResPp & 1);
            if (l0bPend[bl0PrefetchedHalf] > 0) {
                WaitFlag<HardEvent::M_MTE1>(bl0PrefetchedHalf ? WP_L0B_RING1 : WP_L0B_RING0);
                l0bPend[bl0PrefetchedHalf]--;
            }
            uint32_t nextKBlk0 = kTotalCur > kBL1Eff ? kBL1Eff : kTotalCur;
            uint32_t nextCurK0 = static_cast<uint32_t>(tiling.kL0);
            if (nextKBlk0 <= nextCurK0) {
                nextCurK0 = static_cast<uint32_t>(AlignB(nextKBlk0, GK0));
            }
            LocalTensor<WeightT> bl0PrefetchTensor = wholeBl0[bl0PrefetchedHalf * bl0HalfElems];
            LocalTensor<WeightT> bl1NextTile = bl1[((b1Pp + kBlkCnt) & 1) * bl1ElemPerSlice];
            loadBl0Block_(bl0PrefetchTensor, bl1NextTile, 0, nextCurK0, nextN1Tile);
            if (tiling.hasBias) {
                LocalTensor<L0cT> nextBt = wholeBT[nextPpbSlot * btHalfElems];
                loadBiasToBt_(nextBt, biasL1, nextNOff, nextCurN);
            }
            if (vecQuant) {
                LocalTensor<uint64_t> nextScaleFbDst = scaleFb[nextPpbSlot * (nL0AlignScale / sizeof(uint64_t))];
                LocalTensor<uint64_t> nextScaleL1Src = scaleL1[nextNOff];
                initConvFix_.template LoadChannelWiseFB<uint64_t>(nextScaleFbDst, nextScaleL1Src, nextCurN,
                                                                  PostProcBufBlockMode::PRE_QUANT);
            }
            if (vecRelu) {
                LocalTensor<float> nextReluFbDst = reluFb[nextPpbSlot * (nL0AlignRelu / sizeof(float))];
                LocalTensor<float> nextReluL1Src = reluL1[nextNOff];
                initConvFix_.template LoadChannelWiseFB<float>(nextReluFbDst, nextReluL1Src, nextCurN,
                                                               PostProcBufBlockMode::PRE_RELU);
            }
            if (vecQuant || vecRelu) {
                SetFlag<HardEvent::MTE1_FIX>(nextPpbSlot ? WP_L0C_RING1 : WP_L0C_RING0);
            }
            SetFlag<HardEvent::MTE1_M>(bl0PrefetchedHalf ? WP_L0B_RING1 : WP_L0B_RING0);
            bl0K0Loaded = true;
        }
    }

    __aicore__ inline void FinishTile(
        const BlockCtx& blockCtx, const TilingData& tiling, GM_ADDR y, const ExtendParams* ep, uint32_t& l1ResFactor1,
        bool& vecQuant, bool& vecRelu, bool& dualOutput, bool& vecQuant1, bool& vecRelu1,
        LocalTensor<uint64_t>& scale1L1, LocalTensor<float>& relu1L1, LocalTensor<uint64_t>& scale1Fb,
        LocalTensor<float>& relu1Fb, LocalTensor<L0cT>& wholeCl0, LocalTensor<OutputT>& wholeL1Res,
        LocalTensor<Output1T>& wholeL1Res1, uint32_t& l1ResPp, uint32_t (&ringPend)[2], uint32_t& ppbPath0Pend,
        UbFlowState& ubFlow, bool& path0UsesPpb, bool& path1UsesPpb, bool& path1OwnsPpbConfig, bool& ubPost,
        GroupPlan& groupPlan, SpatialChunk& chunk, uint32_t& curN, bool& dualUbFlow, LocalTensor<L0cT>& biasBT,
        LocalTensor<FmapT>& lastASlice, LocalTensor<WeightT>& lastBl0, uint16_t& lastCin, uint32_t (&l0bPend)[2],
        uint32_t& nOff, bool& lastSingleK, event_t& lastL0bId, uint32_t& lastL0bSlot, bool& lastL0bFreeDeferred,
        uint32_t btPp, uint32_t (&ppbPend)[PPB_SLOT_NUM]) const
    {
        SetFlag<HardEvent::M_FIX>(EVT5162_M_FIX);
        WaitFlag<HardEvent::M_FIX>(EVT5162_M_FIX);
        uint32_t resHalf = (l1ResPp & 1) ^ 1;
        LocalTensor<UbFp16T> ubResHalf(TPosition::CO1, resHalf * L1C_HALF_SIZE_5162, L1C_HALF_ELEMS);
        this->template WriteTileOutputs<true>(nOff, resHalf, L1C_HALF_ELEMS, ubResHalf, blockCtx, tiling, y, ep,
                                              vecQuant, vecRelu, dualOutput, wholeL1Res, ubFlow, path1UsesPpb, ubPost,
                                              groupPlan, chunk, curN, dualUbFlow,
                                              (btPp & 1U) ? WP_L0C_RING0 : WP_L0C_RING1);
        SetFlag<HardEvent::FIX_M>((resHalf & 1) ? WP_L0C_RING1 : WP_L0C_RING0);
        ringPend[resHalf & 1]++;
        if (!dualOutput && !dualUbFlow && (vecQuant || vecRelu)) {
            // btPp has already advanced for this tile: slot 0 leaves it odd, slot 1 leaves it even.
            const uint32_t ppbSlot = (btPp & 1U) ? 0U : 1U;
            SetFlag<HardEvent::FIX_MTE1>(ppbSlot ? EVT5162_FIX_MTE1_PPB1 : EVT5162_FIX_MTE1_PPB0);
            ppbPend[ppbSlot]++;
        }
        if (dualOutput && !dualUbFlow) {
            this->template RunDualOutputTail<WP_L0C_RING0, WP_L0C_RING1>(
                nOff, resHalf, lastSingleK, blockCtx, tiling, ep, l1ResFactor1, vecQuant1, vecRelu1, scale1L1, relu1L1,
                scale1Fb, relu1Fb, wholeCl0, wholeL1Res1, ringPend, ppbPath0Pend, path0UsesPpb, path1UsesPpb,
                path1OwnsPpbConfig, groupPlan, chunk, curN, biasBT, lastASlice, lastBl0, lastCin);
            if (lastL0bFreeDeferred) {
                SetFlag<HardEvent::M_MTE1>(lastL0bId);
                l0bPend[lastL0bSlot]++;
                lastL0bFreeDeferred = false;
            }
        }
    }

    __aicore__ inline void Drain(uint32_t (&ringPend)[2], uint32_t& ppbPath0Pend, UbFlowState& ubFlow,
                                 uint32_t& ubPpbPend, uint32_t (&l0bPend)[2], uint32_t& a1BatchFreePend,
                                 uint32_t (&ppbPend)[PPB_SLOT_NUM]) const
    {
        if (a1BatchFreePend > 0) {
            WaitFlag<HardEvent::M_MTE2>(EVT5162_A1_BATCH_FREE);
            a1BatchFreePend--;
        }

        if (ringPend[0] > 0) {
            WaitFlag<HardEvent::FIX_M>(WP_L0C_RING0);
        }
        if (ringPend[1] > 0) {
            WaitFlag<HardEvent::FIX_M>(WP_L0C_RING1);
        }
        if (l0bPend[0] > 0) {
            WaitFlag<HardEvent::M_MTE1>(WP_L0B_RING0);
        }
        if (l0bPend[1] > 0) {
            WaitFlag<HardEvent::M_MTE1>(WP_L0B_RING1);
        }
        for (uint32_t slot = 0; slot < PPB_SLOT_NUM; slot++) {
            if (ppbPend[slot] > 0) {
                WaitFlag<HardEvent::FIX_MTE1>(slot ? EVT5162_FIX_MTE1_PPB1 : EVT5162_FIX_MTE1_PPB0);
            }
        }
        this->template DrainUbFlow<WP_PPB_READ_DONE>(ppbPath0Pend, ubFlow, ubPpbPend);
    }

    __aicore__ inline void operator()(const BlockCtx& blockCtx, const TilingData& tiling, GM_ADDR x, GM_ADDR filter,
                                      GM_ADDR bias, GM_ADDR y, const ExtendParams* ep) const
    {
        uint32_t ringPend[2] = {0, 0};
        uint32_t ppbPend[PPB_SLOT_NUM] = {0, 0};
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
        uint32_t curKAL0;
        bool ubPostDoubleBuf;
        uint32_t kOffInner;
        uint32_t l0bPend[2] = {0, 0};
        GlobalTensor<WeightT> filterGm;
        uint32_t n1Total;
        uint32_t curNBlk;
        uint32_t nOff;
        uint32_t n1TileCur;
        bool bl0K0Prefetched;
        uint32_t kStepInTile;
        bool lastSingleK;
        event_t lastL0bId;
        uint32_t lastL0bSlot;
        bool lastL0bFreeDeferred;
        uint32_t kBlkOff;
        uint32_t curKBlk;
        bool isLastKBlk;
        LocalTensor<WeightT> bl1Half;
        LocalTensor<WeightT> bl1Next;
        uint32_t kl0Iters;
        bool singleK;
        uint32_t curKInner;
        bool isLastStep;
        uint32_t l0bSlot;
        event_t l0bId;
        constexpr auto dualUbSrcIsPath1 = UbFlowTraits5162<OutputT, Output1T, EnableUbPost>::dualUbSrcIsPath1;
        if (!blockCtx.active || blockCtx.actualCo == 0 || blockCtx.singleCoreBatch == 0) {
            return;
        }
        FmapRange blockWindow = scheme_.ResolveBlockWindow(blockCtx, tiling);
        uint32_t windowElems = blockWindow.curHi * blockWindow.orgWin;
        uint32_t al1Elems = windowElems * blockCtx.cinAlignedFmap;
        uint32_t a1Bytes = al1Elems * sizeof(FmapT);
        if (al1Elems == 0 || blockCtx.kTotalFmap == 0) {
            return;
        }
        uint32_t l1ResFactor = sizeof(L0cT) / sizeof(OutputT);
        uint32_t l1ResFactor1 = sizeof(L0cT) / sizeof(Output1T);
        uint32_t kTotalCur = blockCtx.kTotalFmap;
        bool vecQuant = (static_cast<uint8_t>(tiling.quantMode0) == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT));
        bool vecRelu = (static_cast<uint8_t>(tiling.reluMode0) == static_cast<uint8_t>(ReluMode::VECTOR_RELU));
        bool l0bSingleSlot = false;
        {
            uint32_t n0Align = static_cast<uint32_t>(AlignB(static_cast<uint32_t>(tiling.nL0), GN0));
            uint32_t bl0StepElems = static_cast<uint32_t>(tiling.kL0) * n0Align;
            l0bSingleSlot = bl0StepElems > (L1B_SIZE_5162 / 2 / sizeof(WeightT));
        }
        uint32_t bl0HalfElems = l0bSingleSlot ? (L1B_SIZE_5162 / sizeof(WeightT)) :
                                                (L1B_SIZE_5162 / 2 / sizeof(WeightT));
        uint32_t co1Bytes = L1C_SIZE_5162;
        uint32_t al1OffBytes = static_cast<uint32_t>(AlignB(co1Bytes, L1_BANK_ALIGN_5162)) + L1_BANK_STAGGER_5162;
        uint32_t afterA1 = al1OffBytes + a1Bytes;
        uint32_t biasL1Bytes = tiling.hasBias ? BiasL1ReservedBytes(tiling.singleCoreCo, sizeof(BiasT), BT_ALIGN_5162) :
                                                0;
        uint32_t biasL1OffBytes = static_cast<uint32_t>(AlignB(afterA1, ADDR_ALIGN_SIZE));
        uint32_t afterBias = tiling.hasBias ? biasL1OffBytes + biasL1Bytes : afterA1;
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
        uint32_t afterRelu1 = vecRelu1 ? relu1L1OffBytes + relu1L1Bytes : afterScale1;
        LocalTensor<FmapT> al1 = LocalTensor<FmapT>(TPosition::A1, al1OffBytes,
                                                    a1Bytes / static_cast<uint32_t>(sizeof(FmapT)));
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
        uint32_t btHalfElems = static_cast<uint32_t>(AlignB(tiling.nL0 * sizeof(L0cT), BT_ALIGN_5162)) / sizeof(L0cT);
        LocalTensor<WeightT> wholeBl0 = LocalTensor<WeightT>(TPosition::B2, 0, L1B_SIZE_5162 / sizeof(WeightT));
        LocalTensor<L0cT> wholeCl0 = LocalTensor<L0cT>(TPosition::CO1, 0, L1C_SIZE_5162 / sizeof(L0cT));
        LocalTensor<OutputT> wholeL1Res = LocalTensor<OutputT>(TPosition::CO1, 0, L1C_SIZE_5162 / sizeof(OutputT));
        LocalTensor<Output1T> wholeL1Res1 = LocalTensor<Output1T>(TPosition::CO1, 0, L1C_SIZE_5162 / sizeof(Output1T));
        LocalTensor<L0cT> wholeBT = LocalTensor<L0cT>(TPosition::C2, 0, btHalfElems * 2);
        uint32_t channelWiseBytes = 0;
        if (vecQuant) {
            channelWiseBytes += ChannelWiseL1Bytes5162<uint64_t>(tiling.singleCoreCo, tiling.nL0,
                                                                 PostProcBufBlockMode::PRE_QUANT);
        }
        if (vecRelu) {
            channelWiseBytes += ChannelWiseL1Bytes5162<float>(tiling.singleCoreCo, tiling.nL0,
                                                              PostProcBufBlockMode::PRE_RELU);
        }
        if (vecQuant1) {
            channelWiseBytes += ChannelWiseL1Bytes5162<uint64_t>(tiling.singleCoreCo, tiling.nL0,
                                                                 PostProcBufBlockMode::PRE_QUANT);
        }
        if (vecRelu1) {
            channelWiseBytes += ChannelWiseL1Bytes5162<float>(tiling.singleCoreCo, tiling.nL0,
                                                              PostProcBufBlockMode::PRE_RELU);
        }
        uint32_t bl1OffTightBytes = static_cast<uint32_t>(AlignB(afterRelu1, ADDR_ALIGN_SIZE));
        uint32_t bl1OffBankBytes = static_cast<uint32_t>(AlignB(afterRelu1, L1_BANK_ALIGN_5162)) + L1_BANK_STAGGER_5162;
        uint32_t bl1OffBytes = bl1OffTightBytes;
        uint32_t bl1PadBytes = 0;
        uint32_t bl1RowBytes = static_cast<uint32_t>(AlignB(NTileStep(tiling), GN0) / GN0) * GN0 * GK0 *
                               sizeof(WeightT);
        if (bl1OffBankBytes + 2 * bl1RowBytes <= co1Bytes + L1_SIZE_5162) {
            bl1OffBytes = bl1OffBankBytes;
            bl1PadBytes = bl1OffBankBytes - bl1OffTightBytes;
        }
        uint32_t k1BlkCap = K1BlkCap(blockCtx, tiling, a1Bytes + bl1PadBytes, channelWiseBytes);
        uint32_t kBL1Eff = k1BlkCap * GK0;
        uint32_t khkw = static_cast<uint32_t>(tiling.kernelHxkernelW);
        if (khkw > 1) {
            kBL1Eff = (kBL1Eff / khkw) * khkw;
            if (kBL1Eff == 0) {
                kBL1Eff = khkw;
            }
        }
        uint32_t kBlkCnt = static_cast<uint32_t>(CeilDiv(kTotalCur, kBL1Eff));
        uint32_t nTileStep = NTileStep(tiling);
        uint32_t nBlk = static_cast<uint32_t>(tiling.nBL1);
        uint32_t nBlkCnt = NBlkCnt(blockCtx, tiling);
        uint32_t n1Tile = static_cast<uint32_t>(AlignB(nTileStep, GN0)) / GN0;
        uint32_t bl1ElemPerSlice = k1BlkCap * n1Tile * GN0 * GK0;
        uint32_t bl1TotalBytes = static_cast<uint32_t>(bl1ElemPerSlice * sizeof(WeightT) * 2);
        uint32_t l1EndBytes = bl1OffBytes + bl1TotalBytes;
        if (l1EndBytes > co1Bytes + L1_SIZE_5162) {
            return;
        }
        LocalTensor<WeightT> bl1 = LocalTensor<WeightT>(TPosition::B1, bl1OffBytes, bl1ElemPerSlice * 2);
        this->InitFixpipeScalars(tiling, ep);
        uint32_t l1ResPp = 0;
        uint32_t btPp = 0;
        bool bl0K0Loaded = false;
        uint32_t bl0PrefetchedHalf = 0;
        uint32_t ppbPath0Pend = 0;
        this->InitUbFlowPpbFlags(tiling, vecQuant, vecRelu, dualOutput, vecQuant1, vecRelu1, path0UsesPpb, path1UsesPpb,
                                 path1OwnsPpbConfig);
        if (path1OwnsPpbConfig) {
            initConvFix_.template SetFixPipeConfigForRestore<L0cT>();
        }
        UbFlowState ubFlow;
        uint32_t ubPpbPend = 0;
        this->InitUbFlowSelection(tiling, vecQuant, vecRelu, dualOutput, vecQuant1, vecRelu1, scaleL1, reluL1, scaleFb,
                                  reluFb, scale1L1, relu1L1, scale1Fb, relu1Fb, path0UsesPpb, path1UsesPpb,
                                  singleUbQuant, ubPost, ubSrcIsPath1, ubVecQuant, ubVecRelu, ubReluMode, ubUsesPpb,
                                  ubScaleFb, ubReluFb, ubScaleL1, ubReluL1);
        bool prefetchNextTile = false;
        uint32_t b1Pp = 0;

        uint32_t a1BatchFreePend = 0;
        for (uint32_t groupIter = 0; groupIter < scheme_.GroupIters(blockCtx); groupIter++) {
            if (!LoadGroupL1(groupIter, blockCtx, tiling, x, filter, bias, y, ep, vecQuant, vecRelu, vecQuant1,
                             vecRelu1, biasL1, scaleL1, reluL1, scale1L1, relu1L1, groupPlan, curGroupCin, kTotalCur,
                             fmapGm, kBL1Eff, kBlkCnt, nBlk, nBlkCnt, filterGm, n1Total)) {
                continue;
            }
            for (uint32_t batchIdx = 0; batchIdx < blockCtx.singleCoreBatch; batchIdx++) {
                if (a1BatchFreePend > 0) {
                    WaitFlag<HardEvent::M_MTE2>(EVT5162_A1_BATCH_FREE);
                    a1BatchFreePend--;
                }
                LoadA1Window(batchIdx, blockCtx, tiling, x, blockWindow, al1, groupPlan, curGroupCin, fmapGm);
                for (bool more = scheme_.ChunkFirst(blockCtx, tiling, chunkIter, chunk); more;
                     more = scheme_.ChunkNext(blockCtx, tiling, chunkIter, chunk)) {
                    BeginChunk(blockCtx, tiling, chunkIter, curHo, curWo);
                    for (uint32_t nBlkIdx = 0; nBlkIdx < nBlkCnt; nBlkIdx++) {
                        uint32_t nBlkStart = nBlkIdx * nBlk;
                        curNBlk = blockCtx.actualCo - nBlkStart;
                        if (curNBlk > nBlk) {
                            curNBlk = nBlk;
                        }
                        for (uint32_t nTileOff = 0; nTileOff < curNBlk; nTileOff += nTileStep) {
                            curN = curNBlk - nTileOff;
                            if (curN > nTileStep) {
                                curN = nTileStep;
                            }
                            nOff = nBlkStart + nTileOff;
                            n1TileCur = static_cast<uint32_t>(AlignB(curN, GN0)) / GN0;
                            BeginNTile(tiling, ep, vecQuant, vecRelu, dualOutput, scaleFb, reluFb, nL0AlignScale,
                                       nL0AlignRelu, btHalfElems, wholeBT, btPp, ubFlow, path0UsesPpb,
                                       path1OwnsPpbConfig, singleUbQuant, ubPost, ubVecQuant, ubVecRelu, ubUsesPpb,
                                       ubScaleFb, ubReluFb, chunk, curN, dualUbFlow, biasBT, ubPostDoubleBuf,
                                       bl0K0Loaded, bl0K0Prefetched);
                            LoadBtPpbForTile(tiling, vecQuant, vecRelu, dualOutput, biasL1, scaleL1, reluL1, scaleFb,
                                             reluFb, nL0AlignScale, nL0AlignRelu, btPp, curN, dualUbFlow, biasBT, nOff,
                                             bl0K0Prefetched, ppbPend);
                            btPp++;
                            kStepInTile = 0;
                            lastCin = 0;
                            lastSingleK = false;
                            lastL0bId = WP_L0B_RING0;
                            lastL0bSlot = 0;
                            lastL0bFreeDeferred = false;
                            for (uint32_t kBlk = 0; kBlk < kBlkCnt; kBlk++) {
                                kBlkOff = kBlk * kBL1Eff;
                                curKBlk = kTotalCur - kBlkOff;
                                if (curKBlk > kBL1Eff) {
                                    curKBlk = kBL1Eff;
                                }
                                isLastKBlk = (kBlk == kBlkCnt - 1);
                                LoadBl1Slice(kBlk, blockCtx, tiling, bl1, bl1ElemPerSlice, prefetchNextTile, b1Pp,
                                             filterGm, n1Total, nOff, n1TileCur, bl0K0Prefetched, kBlkOff, curKBlk,
                                             bl1Half, bl1Next);
                                uint32_t kL0Chunk = static_cast<uint32_t>(tiling.kL0);
                                kl0Iters = static_cast<uint32_t>(CeilDiv(curKBlk, kL0Chunk));
                                singleK = (kBlkCnt == 1) && (kl0Iters == 1);
                                for (uint32_t kl0 = 0; kl0 < kl0Iters; kl0++) {
                                    kOffInner = kl0 * kL0Chunk;
                                    curKInner = kL0Chunk;
                                    curKAL0 = kL0Chunk;
                                    if (kl0 == kl0Iters - 1) {
                                        curKAL0 = curKBlk - kOffInner;
                                        curKInner = static_cast<uint32_t>(AlignB(curKAL0, GK0));
                                    }
                                    isLastStep = isLastKBlk && (kl0 == kl0Iters - 1);
                                    PrefetchBl1Next(kl0, kBlk, blockCtx, tiling, kTotalCur, kBL1Eff, filterGm, n1Total,
                                                    nOff, n1TileCur, isLastKBlk, bl1Next, kl0Iters);
                                    PrefetchBl1NextTile(kl0, nTileOff, nBlkIdx, blockCtx, tiling, ep, bl1, ubFlow,
                                                        ubPost, groupPlan, kTotalCur, chunk, curN, dualUbFlow,
                                                        ubPostDoubleBuf, kBL1Eff, kBlkCnt, nTileStep, nBlk, nBlkCnt,
                                                        bl1ElemPerSlice, prefetchNextTile, b1Pp, filterGm, n1Total,
                                                        curNBlk, nOff, isLastKBlk, kl0Iters);
                                    LoadBl0Step(kBlk, kl0, l0bSingleSlot, bl0HalfElems, wholeBl0, l1ResPp,
                                                bl0PrefetchedHalf, bl0, kOffInner, l0bPend, n1TileCur, bl0K0Prefetched,
                                                bl1Half, curKInner, l0bSlot, l0bId);
                                    LoadPpbForStep(vecQuant, vecRelu, dualOutput, scaleL1, reluL1, scaleFb, reluFb,
                                                   ppbPath0Pend, ubPpbPend, path0UsesPpb, ubVecQuant, ubVecRelu,
                                                   ubUsesPpb, ubScaleFb, ubReluFb, ubScaleL1, ubReluL1, curN,
                                                   dualUbFlow, nOff, isLastStep);
                                    ConvFixStep(kBlk, kl0, tiling, windowElems, l1ResFactor, vecQuant, dualOutput, al1,
                                                wholeCl0, wholeL1Res, l1ResPp, ringPend, ubPpbPend, ubSrcIsPath1,
                                                ubVecQuant, ubReluMode, ubUsesPpb, curHo, curWo, dualUbFlow, bl0,
                                                biasBT, lastASlice, lastBl0, lastCin, curKAL0, kOffInner, l0bPend,
                                                kStepInTile, lastSingleK, lastL0bId, lastL0bSlot, lastL0bFreeDeferred,
                                                kBlkOff, singleK, isLastStep, l0bSlot, l0bId);
                                }
                            }
                            PrefetchBl0NextTile(nTileOff, nBlkIdx, blockCtx, tiling, vecQuant, vecRelu, dualOutput, bl1,
                                                biasL1, scaleL1, reluL1, scaleFb, reluFb, nL0AlignScale, nL0AlignRelu,
                                                l0bSingleSlot, bl0HalfElems, wholeBl0, btHalfElems, wholeBT, l1ResPp,
                                                btPp, bl0PrefetchedHalf, kTotalCur, dualUbFlow, kBL1Eff, kBlkCnt,
                                                nTileStep, nBlk, bl1ElemPerSlice, l0bPend, bl0K0Loaded,
                                                prefetchNextTile, b1Pp, curNBlk, nOff, ppbPend);
                            FinishTile(blockCtx, tiling, y, ep, l1ResFactor1, vecQuant, vecRelu, dualOutput, vecQuant1,
                                       vecRelu1, scale1L1, relu1L1, scale1Fb, relu1Fb, wholeCl0, wholeL1Res,
                                       wholeL1Res1, l1ResPp, ringPend, ppbPath0Pend, ubFlow, path0UsesPpb, path1UsesPpb,
                                       path1OwnsPpbConfig, ubPost, groupPlan, chunk, curN, dualUbFlow, biasBT,
                                       lastASlice, lastBl0, lastCin, l0bPend, nOff, lastSingleK, lastL0bId, lastL0bSlot,
                                       lastL0bFreeDeferred, btPp, ppbPend);
                            b1Pp = (b1Pp + kBlkCnt) & 1;
                        }
                    }
                }
                SetFlag<HardEvent::M_MTE2>(EVT5162_A1_BATCH_FREE);
                a1BatchFreePend = 1;
            }
        }
        Drain(ringPend, ppbPath0Pend, ubFlow, ubPpbPend, l0bPend, a1BatchFreePend, ppbPend);
    }
};

template <typename FmapT, typename WeightT, typename BiasT, typename OutputT, typename Output1T, bool IsNHWCin,
          bool IsNHWCout, small_conv::ConvFormat WeightFmt, typename TilingData, bool EnableUbPost = false>
struct WeightPartloadPipelineUb5162 {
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
        WeightPartloadProcessorUb5162<BlockCtxT, TilingData, Scheme, EnableUbPost> processor;
        processor(blockCtx, tiling, x, filter, bias, y, ep);
    }
};
} // namespace small_conv_5162_ub

#endif // WEIGHT_PARTLOAD_PROCESSOR_UB_5162_H
