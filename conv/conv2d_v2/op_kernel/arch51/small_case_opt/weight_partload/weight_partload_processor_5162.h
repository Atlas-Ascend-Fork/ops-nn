/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Smallkernel weight_partload template of this chip.
#ifndef WEIGHT_PARTLOAD_PROCESSOR_5162_H
#define WEIGHT_PARTLOAD_PROCESSOR_5162_H

#include "../conv2d_small_kernel_tile_ops_5162.h"

namespace small_conv_5162 {

using small_conv::DOUBLE_BUFFER_NUM;
using small_conv::FmapRange;
using small_conv::GroupPlan;
using small_conv::LoadChannelWiseL1FullLoad;
using small_conv::LoadWeightBlockTool;
using small_conv::SetupFmapGmBatchTool;
using small_conv::SetupGmTool;
using small_conv::SpatialChunk;

template <typename BlockCtx, typename TilingData, typename Scheme>
struct WeightPartloadProcessor5162 {
    using FmapT = typename BlockCtx::FmapT;
    using WeightT = typename BlockCtx::WeightT;
    using BiasT = typename BlockCtx::BiasT;
    using OutputT = typename BlockCtx::OutputT;
    using Output1T = typename BlockCtx::Output1T;
    using L0cT = typename BlockCtx::L0cT;
    static constexpr uint32_t GK0 = BlockCtx::GK0;
    static constexpr uint32_t GK0Fmap = BlockCtx::GK0Fmap;

    Scheme scheme_;
    SetupGmTool<BlockCtx, TilingData> setupGm_;
    SetupFmapGmBatchTool<BlockCtx, TilingData> setupFmapGmBatch_;
    LoadWeightBlockTool<BlockCtx, TilingData> loadWeightBlock_;
    small_conv::LoadBL0BlockTool<BlockCtx> loadBl0Block_;
    InitConvFixParamsTool5162<BlockCtx, TilingData> initConvFix_;
    ComputeTool5162<BlockCtx, TilingData> compute_;
    LoadBiasBTTool5162<BlockCtx, TilingData> loadBiasToBt_;
    CopyOutTool5162<BlockCtx, TilingData> copyOut_;

    // Largest kBL1, in units of GK0, for which A1, two B1 slices, bias and channelWiseBytes fit in L1.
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
        uint64_t total = static_cast<uint64_t>(a1Bytes) + DOUBLE_BUFFER_NUM * sliceBytes + biasBytes + channelWiseBytes;
        if (total <= L1_SIZE_5162) {
            return k1Blk;
        }
        uint64_t avail = L1_SIZE_5162 - a1Bytes - biasBytes - channelWiseBytes;
        uint32_t rowBytes = n1Tile * GN0 * GK0 * sizeof(WeightT);
        if (rowBytes == 0 || avail < DOUBLE_BUFFER_NUM * rowBytes) {
            return 1;
        }
        uint32_t k1Cap = static_cast<uint32_t>(avail / (DOUBLE_BUFFER_NUM * rowBytes));
        return k1Cap < k1Blk ? (k1Cap > 0 ? k1Cap : 1) : k1Blk;
    }

    static __aicore__ inline uint32_t NTileStep(const TilingData& tiling)
    {
        return tiling.nL0 < tiling.nBL1 ? static_cast<uint32_t>(tiling.nL0) : static_cast<uint32_t>(tiling.nBL1);
    }

    static __aicore__ inline uint32_t NBlkCnt(const BlockCtx& blockCtx, const TilingData& tiling)
    {
        return static_cast<uint32_t>(CeilDiv(blockCtx.actualCo, tiling.nBL1));
    }

    __aicore__ inline void operator()(const BlockCtx& blockCtx, const TilingData& tiling, GM_ADDR x, GM_ADDR filter,
                                      GM_ADDR bias, GM_ADDR y, const ExtendParams* ep) const
    {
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
        uint32_t kTotalCur = blockCtx.kTotalFmap;

        // B1 comes last because its size is known only after K1BlkCap.
        bool vecQuant = (static_cast<uint8_t>(tiling.quantMode0) == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT));
        bool vecRelu = (static_cast<uint8_t>(tiling.reluMode0) == static_cast<uint8_t>(ReluMode::VECTOR_RELU));
        bool l0bSingleSlot = false;
        // Only slot 0 is used when one step does not fit in half of L0B.
        {
            uint32_t n0Align = static_cast<uint32_t>(AlignB(static_cast<uint32_t>(tiling.nL0), GN0));
            uint32_t bl0StepElems = static_cast<uint32_t>(tiling.kL0) * n0Align;
            l0bSingleSlot = bl0StepElems > (L1B_SIZE_5162 / DOUBLE_BUFFER_NUM / sizeof(WeightT));
        }
        uint32_t bl0HalfElems = l0bSingleSlot ? (L1B_SIZE_5162 / sizeof(WeightT)) :
                                                (L1B_SIZE_5162 / DOUBLE_BUFFER_NUM / sizeof(WeightT));
        uint32_t co1Bytes = L1C_SIZE_5162;
        uint32_t al1OffBytes = co1Bytes;
        uint32_t afterA1 = al1OffBytes + a1Bytes;
        uint32_t biasL1Bytes = tiling.hasBias ?
                                   static_cast<uint32_t>(AlignB(tiling.singleCoreCo * sizeof(BiasT), BT_ALIGN_5162)) :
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

        LocalTensor<FmapT> al1 = LocalTensor<FmapT>(TPosition::A1, al1OffBytes,
                                                    a1Bytes / static_cast<uint32_t>(sizeof(FmapT)));
        LocalTensor<BiasT> biasL1;
        if (tiling.hasBias) {
            biasL1 = LocalTensor<BiasT>(TPosition::B1, biasL1OffBytes, static_cast<uint32_t>(tiling.singleCoreCo));
        }
        // The PPB has two slots because fixpipe reads it about two tiles behind the cube.
        LocalTensor<uint64_t> scaleL1;
        LocalTensor<float> reluL1;
        LocalTensor<uint64_t> scaleFb;
        LocalTensor<float> reluFb;
        uint32_t nL0AlignScale = static_cast<uint32_t>(AlignB(tiling.nL0 * sizeof(uint64_t), C0_SIZE));
        uint32_t nL0AlignRelu = static_cast<uint32_t>(AlignB(tiling.nL0 * sizeof(float), BT_ALIGN_5162));
        if (vecQuant) {
            scaleL1 = LocalTensor<uint64_t>(TPosition::B1, scaleL1OffBytes, scaleL1Bytes / sizeof(uint64_t));
            scaleFb = LocalTensor<uint64_t>(TPosition::C2PIPE2GM, 0,
                                            nL0AlignScale * DOUBLE_BUFFER_NUM / sizeof(uint64_t));
        }
        if (vecRelu) {
            reluL1 = LocalTensor<float>(TPosition::B1, reluL1OffBytes, reluL1Bytes / sizeof(float));
            reluFb = LocalTensor<float>(TPosition::C2PIPE2GM, 0, nL0AlignRelu * DOUBLE_BUFFER_NUM / sizeof(float));
        }
        // BT has a single buffer, and a copy into it always starts at its base. It is refilled after the cube has
        // finished the tile that read it.
        uint32_t btElems = static_cast<uint32_t>(AlignB(tiling.nL0 * sizeof(L0cT), BT_ALIGN_5162)) / sizeof(L0cT);
        LocalTensor<WeightT> wholeBl0 = LocalTensor<WeightT>(TPosition::B2, 0, L1B_SIZE_5162 / sizeof(WeightT));
        LocalTensor<L0cT> wholeCl0 = LocalTensor<L0cT>(TPosition::CO1, 0, L1C_SIZE_5162 / sizeof(L0cT));
        LocalTensor<OutputT> wholeL1Res = LocalTensor<OutputT>(TPosition::CO1, 0, L1C_SIZE_5162 / sizeof(OutputT));
        LocalTensor<L0cT> wholeBT = LocalTensor<L0cT>(TPosition::C2, 0, btElems);

        uint32_t channelWiseBytes = 0;
        if (vecQuant) {
            channelWiseBytes += ChannelWiseL1Bytes5162<uint64_t>(tiling.singleCoreCo, tiling.nL0,
                                                                 PostProcBufBlockMode::PRE_QUANT);
        }
        if (vecRelu) {
            channelWiseBytes += ChannelWiseL1Bytes5162<float>(tiling.singleCoreCo, tiling.nL0,
                                                              PostProcBufBlockMode::PRE_RELU);
        }
        uint32_t k1BlkCap = K1BlkCap(blockCtx, tiling, a1Bytes, channelWiseBytes);
        uint32_t kBL1Eff = k1BlkCap * GK0;
        // A K block must end on an input channel boundary, because aOff is computed from kOff / kernelHxW.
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
        uint32_t bl1TotalBytes = static_cast<uint32_t>(bl1ElemPerSlice * sizeof(WeightT) * DOUBLE_BUFFER_NUM);
        uint32_t bl1OffBytes = static_cast<uint32_t>(AlignB(afterRelu, ADDR_ALIGN_SIZE));
        uint32_t l1EndBytes = bl1OffBytes + bl1TotalBytes;
        if (l1EndBytes > co1Bytes + L1_SIZE_5162) {
            return;
        }
        LocalTensor<WeightT> bl1 = LocalTensor<WeightT>(TPosition::B1, bl1OffBytes,
                                                        bl1ElemPerSlice * DOUBLE_BUFFER_NUM);

        // The register must also be set for vector quantization, which needs the default value of 1.0.
        uint8_t quantMode0 = static_cast<uint8_t>(tiling.quantMode0);
        bool scalarQuant = (quantMode0 == static_cast<uint8_t>(QuantModeType::SCALAR_QUANT));
        if (scalarQuant && ep != nullptr && ep->scale0 != nullptr) {
            GlobalTensor<uint64_t> scaleScalarGm;
            scaleScalarGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(ep->scale0), 1);
            SetFixpipePreQuantFlag(scaleScalarGm.GetValue(0));
        } else {
            SetFixpipePreQuantFlag(DEQ_SCALAR_ONE);
        }
        if (static_cast<uint8_t>(tiling.reluMode0) == static_cast<uint8_t>(ReluMode::SCALAR_RELU) && ep != nullptr &&
            ep->reluWeight0 != nullptr) {
            GlobalTensor<float> reluScalarGm;
            reluScalarGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ep->reluWeight0), 1);
            float reluAlpha = reluScalarGm.GetValue(0);
            uint64_t reluAlphaBits = 0;
            reinterpret_cast<float&>(reluAlphaBits) = reluAlpha;
            FixPipeReluAlphaBitModeParams leakyReluParam;
            leakyReluParam.SetPreValue(static_cast<uint32_t>(reluAlphaBits));
            SetFixPipeReluAlphaCal(leakyReluParam);
        }

        uint32_t l1ResPp = 0;
        uint32_t btPp = 0;
        // The L0C half ring uses ids 4 and 0. Ids 6 and 7 are taken by the B1 slice events.
        uint32_t ringPend[DOUBLE_BUFFER_NUM] = {0, 0};
        constexpr event_t WP_L0C_RING0 = static_cast<event_t>(4);
        constexpr event_t WP_L0C_RING1 = static_cast<event_t>(0);
        // Copy-outs of a channel-wise slot not waited for yet. Ids dedicated to FIX -> MTE1.
        uint32_t ppbPend[DOUBLE_BUFFER_NUM] = {0, 0};
        // L0B ring, two slots. FREE and DONE share one id per slot: Wait<FREE(p)>, L0B load, Set<DONE(p)>,
        // Wait<DONE(p)>, ConvFix, Set<FREE(p)>. l0bPend[p] counts the Sets of FREE(p) not consumed yet.
        uint32_t l0bPend[DOUBLE_BUFFER_NUM] = {0, 0};
        constexpr event_t WP_L0B_RING0 = static_cast<event_t>(5);
        constexpr event_t WP_L0B_RING1 = static_cast<event_t>(6);
        constexpr event_t EVT5162_L1_LOAD_DONE_V2 = static_cast<event_t>(5);
        // b1Pp is advanced by kBlkCnt per tile, so the slice prefetched for the next tile never lands in the
        // half that the last block of the current tile still reads.
        bool prefetchNextTile = false;
        uint32_t b1Pp = 0;
        // BT keeps the bias of the tile loaded last. It is reloaded only when the bias of the tile differs from it
        // or the bias in L1 has been reloaded for a new group.
        uint32_t biasNOff = 0;
        uint32_t biasCurN = 0;
        bool biasLoaded = false;

        for (uint32_t groupIter = 0; groupIter < scheme_.GroupIters(blockCtx); groupIter++) {
            GroupPlan groupPlan = scheme_.GroupAt(blockCtx, tiling, groupIter);
            if (!groupPlan.valid) {
                continue;
            }
            blockCtx.actualCo = groupPlan.actualCo;
            if (blockCtx.actualCo == 0) {
                continue;
            }
            uint32_t curGroupCin = blockCtx.groupCinStep;
            if (groupPlan.groupChanOff + blockCtx.groupCinStep > static_cast<uint32_t>(tiling.cin)) {
                curGroupCin = static_cast<uint32_t>(tiling.cin) - groupPlan.groupChanOff;
            }
            if (curGroupCin < blockCtx.groupCinStep) {
                kTotalCur = static_cast<uint32_t>(AlignB(curGroupCin, GK0Fmap)) * tiling.kh * tiling.kw;
                kBlkCnt = static_cast<uint32_t>(CeilDiv(kTotalCur, kBL1Eff));
            }
            nBlkCnt = static_cast<uint32_t>(CeilDiv(blockCtx.actualCo, nBlk));

            GlobalTensor<FmapT> fmapGm;
            GlobalTensor<WeightT> filterGm;
            GlobalTensor<BiasT> biasGm;
            GlobalTensor<OutputT> outputGm;
            GlobalTensor<Output1T> output1Gm;
            GlobalTensor<uint64_t> scale0Gm;
            GlobalTensor<uint64_t> scale1Gm;
            GlobalTensor<float> reluWeight0Gm;
            GlobalTensor<float> reluWeight1Gm;
            setupGm_(blockCtx, tiling, x, filter, bias, y, ep, groupIter, groupPlan.groupCoutOff,
                     groupPlan.groupChanOff, scheme_.OutBaseOff(blockCtx, tiling), fmapGm, filterGm, biasGm, outputGm,
                     output1Gm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);
            uint32_t n1Total = static_cast<uint32_t>(AlignB(blockCtx.groupCoutStep, GN0)) / GN0;

            if (tiling.hasBias && blockCtx.actualCo > 0) {
                LoadChannelWiseL1FullLoad<BiasT>(biasL1, biasGm[0], blockCtx.actualCo);
            }
            if (vecQuant && blockCtx.actualCo > 0) {
                LoadChannelWiseL1FullLoad<uint64_t>(scaleL1, scale0Gm[0], blockCtx.actualCo);
            }
            if (vecRelu && blockCtx.actualCo > 0) {
                LoadChannelWiseL1FullLoad<float>(reluL1, reluWeight0Gm[0], blockCtx.actualCo);
            }
            // The bias in L1 belongs to this group, so BT must be loaded again.
            biasLoaded = false;

            // A1 is loaded once per batch. Loading it again for another batch must wait for the ConvFix steps
            // of this batch, which read A1 asynchronously.
            for (uint32_t batchIdx = 0; batchIdx < blockCtx.singleCoreBatch; batchIdx++) {
                blockCtx.curBatchIdx = blockCtx.batchStart + batchIdx;
                setupFmapGmBatch_(tiling, x, blockCtx.curBatchIdx, groupPlan.groupChanOff, fmapGm);
                scheme_.LoadFmapWindow(tiling, fmapGm, al1, blockWindow.curHi, blockWindow.hiStart, blockWindow.curWi,
                                       blockWindow.wiStart, 0, curGroupCin);
                // The wait cannot be a PipeBarrier: it does not block across pipes.
                SetFlag<HardEvent::MTE2_MTE1>(EVT5162_L1_LOAD_DONE_V2);
                WaitFlag<HardEvent::MTE2_MTE1>(EVT5162_L1_LOAD_DONE_V2);
                initConvFix_.SetFMatrixWindow(blockWindow, tiling);

                typename Scheme::ChunkIter chunkIter;
                SpatialChunk chunk;
                for (bool more = scheme_.ChunkFirst(blockCtx, tiling, chunkIter, chunk); more;
                     more = scheme_.ChunkNext(blockCtx, tiling, chunkIter, chunk)) {
                    uint32_t curHo = blockCtx.hoL0;
                    if (chunkIter.hoOff + curHo > blockCtx.actualHo) {
                        curHo = blockCtx.actualHo - chunkIter.hoOff;
                    }
                    uint32_t curWo = blockCtx.woL0;
                    if (chunkIter.woOff + curWo > blockCtx.actualWo) {
                        curWo = blockCtx.actualWo - chunkIter.woOff;
                    }
                    initConvFix_.SetChunkStepPos(curHo, curWo, chunkIter.hoOff, chunkIter.woOff, tiling);

                    for (uint32_t nBlkIdx = 0; nBlkIdx < nBlkCnt; nBlkIdx++) {
                        uint32_t nBlkStart = nBlkIdx * nBlk;
                        uint32_t curNBlk = blockCtx.actualCo - nBlkStart;
                        if (curNBlk > nBlk) {
                            curNBlk = nBlk;
                        }
                        for (uint32_t nTileOff = 0; nTileOff < curNBlk; nTileOff += nTileStep) {
                            uint32_t curN = curNBlk - nTileOff;
                            if (curN > nTileStep) {
                                curN = nTileStep;
                            }
                            uint32_t nOff = nBlkStart + nTileOff;
                            uint32_t n1TileCur = static_cast<uint32_t>(AlignB(curN, GN0)) / GN0;
                            initConvFix_.SetKernel(tiling, curN);
                            uint32_t ppbSlot = btPp & 1;
                            // The slot is rewritten only after the copy-out that read it has finished.
                            if ((vecQuant || vecRelu) && ppbPend[ppbSlot] > 0) {
                                WaitFlag<HardEvent::FIX_MTE1>(ppbSlot ? EVT5162_FIX_MTE1_PPB1 : EVT5162_FIX_MTE1_PPB0);
                                ppbPend[ppbSlot]--;
                            }
                            if (vecQuant || vecRelu) {
                                LocalTensor<uint64_t> scaleFbTile;
                                LocalTensor<float> reluFbTile;
                                if (vecQuant) {
                                    scaleFbTile = scaleFb[ppbSlot * (nL0AlignScale / sizeof(uint64_t))];
                                }
                                if (vecRelu) {
                                    reluFbTile = reluFb[ppbSlot * (nL0AlignRelu / sizeof(float))];
                                }
                                initConvFix_.template SetFixPipeConfigForRestore<L0cT>(scaleFbTile, reluFbTile);
                            } else {
                                initConvFix_.template SetFixPipeConfigForRestore<L0cT>();
                            }
                            LocalTensor<L0cT> biasBT = wholeBT;
                            bool loadBias = tiling.hasBias && (!biasLoaded || biasNOff != nOff || biasCurN != curN);
                            if (vecQuant) {
                                LocalTensor<uint64_t>
                                    scaleFbDst = scaleFb[ppbSlot * (nL0AlignScale / sizeof(uint64_t))];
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
                            // The id is shared with RING0 of the L0C half ring. They are on different pipe pairs.
                            if (vecQuant || vecRelu) {
                                SetFlag<HardEvent::MTE1_FIX>(WP_L0C_RING0);
                            }
                            btPp++;

                            uint32_t kStepInTile = 0;
                            for (uint32_t kBlk = 0; kBlk < kBlkCnt; kBlk++) {
                                uint32_t kBlkOff = kBlk * kBL1Eff;
                                uint32_t curKBlk = kTotalCur - kBlkOff;
                                if (curKBlk > kBL1Eff) {
                                    curKBlk = kBL1Eff;
                                }
                                bool isLastKBlk = (kBlk == kBlkCnt - 1);
                                LocalTensor<WeightT> bl1Half = bl1[((b1Pp + kBlk) & 1) * bl1ElemPerSlice];
                                LocalTensor<WeightT> bl1Next = bl1[((b1Pp + kBlk + 1) & 1) * bl1ElemPerSlice];

                                if (kBlk == 0 && prefetchNextTile) {
                                    WaitFlag<HardEvent::MTE2_MTE1>(EVT5162_BL1_SLICE_READY);
                                    prefetchNextTile = false;
                                } else if (kBlk == 0) {
                                    SetFlag<HardEvent::MTE1_MTE2>(EVT5162_BL1_SLICE_FREE);
                                    WaitFlag<HardEvent::MTE1_MTE2>(EVT5162_BL1_SLICE_FREE);
                                    loadWeightBlock_(blockCtx, tiling, filterGm, bl1Half, kBlkOff, curKBlk, nOff,
                                                     n1TileCur, n1Total);
                                    SetFlag<HardEvent::MTE2_MTE1>(EVT5162_BL1_SLICE_READY);
                                    WaitFlag<HardEvent::MTE2_MTE1>(EVT5162_BL1_SLICE_READY);
                                } else {
                                    WaitFlag<HardEvent::MTE2_MTE1>(EVT5162_BL1_SLICE_READY);
                                }

                                uint32_t kL0Chunk = static_cast<uint32_t>(tiling.kL0);
                                uint32_t kl0Iters = static_cast<uint32_t>(CeilDiv(curKBlk, kL0Chunk));
                                // With a single K step every step uses one id: the steps of a two-slot ring
                                // would be two tiles apart and a Set could overtake its Wait.
                                bool singleK = (kBlkCnt == 1) && (kl0Iters == 1);
                                for (uint32_t kl0 = 0; kl0 < kl0Iters; kl0++) {
                                    uint32_t kOffInner = kl0 * kL0Chunk;
                                    uint32_t curKInner = kL0Chunk;
                                    uint32_t curKAL0 = kL0Chunk;
                                    if (kl0 == kl0Iters - 1) {
                                        curKAL0 = curKBlk - kOffInner;
                                        curKInner = static_cast<uint32_t>(AlignB(curKAL0, GK0));
                                    }
                                    bool isLastStep = isLastKBlk && (kl0 == kl0Iters - 1);

                                    if (kl0 == kl0Iters / DOUBLE_BUFFER_NUM && !isLastKBlk) {
                                        uint32_t nextKBlkOff = (kBlk + 1) * kBL1Eff;
                                        uint32_t nextKBlk = kTotalCur - nextKBlkOff;
                                        if (nextKBlk > kBL1Eff) {
                                            nextKBlk = kBL1Eff;
                                        }
                                        SetFlag<HardEvent::MTE1_MTE2>(EVT5162_BL1_SLICE_FREE);
                                        WaitFlag<HardEvent::MTE1_MTE2>(EVT5162_BL1_SLICE_FREE);
                                        loadWeightBlock_(blockCtx, tiling, filterGm, bl1Next, nextKBlkOff, nextKBlk,
                                                         nOff, n1TileCur, n1Total);
                                        SetFlag<HardEvent::MTE2_MTE1>(EVT5162_BL1_SLICE_READY);
                                    }

                                    // The prefetch goes to the half that the next tile reads first. It is never
                                    // the half used by the last block of the current tile.
                                    if (kl0 == kl0Iters / DOUBLE_BUFFER_NUM && isLastKBlk) {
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
                                            SetFlag<HardEvent::MTE1_MTE2>(EVT5162_BL1_SLICE_FREE);
                                            WaitFlag<HardEvent::MTE1_MTE2>(EVT5162_BL1_SLICE_FREE);
                                            LocalTensor<WeightT>
                                                bl1NextTile = bl1[((b1Pp + kBlkCnt) & 1) * bl1ElemPerSlice];
                                            loadWeightBlock_(blockCtx, tiling, filterGm, bl1NextTile, 0, nextKBlk0,
                                                             nextNOff, nextN1Tile, n1Total);
                                            SetFlag<HardEvent::MTE2_MTE1>(EVT5162_BL1_SLICE_READY);
                                            prefetchNextTile = true;
                                        }
                                    }

                                    // L0B gate: wait for the FREE Set of the previous step on this slot, if any.
                                    event_t l0bId = singleK ? WP_L0B_RING0 :
                                                              ((l1ResPp & 1) ? WP_L0B_RING1 : WP_L0B_RING0);
                                    uint32_t l0bSlot = singleK ? 0 : (l1ResPp & 1);
                                    if (l0bPend[l0bSlot] > 0) {
                                        WaitFlag<HardEvent::M_MTE1>(l0bId);
                                        l0bPend[l0bSlot]--;
                                    }
                                    // From the second tile on, the gate above has made sure that the cube no longer
                                    // reads the bias of the previous tile, so BT can be refilled.
                                    if (kBlk == 0 && kl0 == 0 && loadBias) {
                                        loadBiasToBt_(biasBT, biasL1, nOff, curN);
                                        biasNOff = nOff;
                                        biasCurN = curN;
                                        biasLoaded = true;
                                    }
                                    LocalTensor<WeightT>
                                        bl0 = wholeBl0[(l0bSingleSlot ? 0 : (l1ResPp & 1)) * bl0HalfElems];
                                    loadBl0Block_(bl0, bl1Half, kOffInner, curKInner, n1TileCur);
                                    // Wait<DONE(p)> must come after the wait of the L0C half ring. Otherwise it can
                                    // consume the previous Set<FREE(p)> before MTE1 does.
                                    SetFlag<HardEvent::MTE1_M>(l0bId);

                                    initConvFix_.SetL0CStridePara(curHo, curWo, isLastStep);

                                    bool firstK = (kBlk == 0) && (kl0 == 0);
                                    ConvFixBitModeParams convFixParams = compute_.MakeParams(tiling.hasBias != 0,
                                                                                             firstK, singleK);
                                    uint32_t processCin = curKAL0 / tiling.kernelHxkernelW;
                                    if (isLastStep && processCin > 0) {
                                        // Only the remaining input channels are computed.
                                        uint32_t modValue = static_cast<uint32_t>(tiling.orgCi) % processCin;
                                        if (modValue > 0) {
                                            processCin = modValue;
                                        }
                                    }
                                    convFixParams.SetCin(static_cast<uint16_t>(processCin));
                                    if (isLastStep) {
                                        compute_.template SetTailPostProc<OutputT>(
                                            convFixParams, vecQuant, static_cast<uint8_t>(tiling.reluMode0));
                                    }

                                    // L0C half ring. The Wait is issued only if a copy-out of this half is pending.
                                    bool l0cGateStep = singleK ? (kStepInTile == 0) : (kStepInTile == 1);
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
                                    if (!isLastStep) {
                                        if (firstK && tiling.hasBias) {
                                            compute_.ConvFixAccum(cl0Dst, aSlice, bl0, biasBT, convFixParams);
                                        } else {
                                            compute_.ConvFixAccum(cl0Dst, aSlice, bl0, cl0Src, convFixParams);
                                        }
                                    } else {
                                        if (singleK) {
                                            compute_.ConvFixSingle(resDst, aSlice, bl0, biasBT, tiling.hasBias != 0,
                                                                   convFixParams);
                                        } else {
                                            compute_.ConvFixFinal(resDst, aSlice, bl0, cl0Src, convFixParams);
                                        }
                                    }
                                    l1ResPp++;
                                    kStepInTile++;
                                    SetFlag<HardEvent::M_MTE1>(l0bId);
                                    l0bPend[l0bSlot]++;
                                }
                            }

                            SetFlag<HardEvent::M_FIX>(EVT5162_M_FIX);
                            WaitFlag<HardEvent::M_FIX>(EVT5162_M_FIX);
                            if (vecQuant || vecRelu) {
                                WaitFlag<HardEvent::MTE1_FIX>(WP_L0C_RING0);
                            }
                            uint32_t resHalf = (l1ResPp & 1) ^ 1;
                            copyOut_.template DoCopyOut<OutputT, L0cT>(
                                blockCtx, tiling, y, wholeL1Res, resHalf, L1C_HALF_ELEMS, chunk.outOff, chunk.fpMSize,
                                chunk.curM, curN, chunk.fpDnNum, chunk.fpDstDnStride, nOff, groupPlan.groupCoutOff);
                            SetFlag<HardEvent::FIX_M>((resHalf & 1) ? WP_L0C_RING1 : WP_L0C_RING0);
                            ringPend[resHalf & 1]++;
                            if (vecQuant || vecRelu) {
                                SetFlag<HardEvent::FIX_MTE1>(ppbSlot ? EVT5162_FIX_MTE1_PPB1 : EVT5162_FIX_MTE1_PPB0);
                                ppbPend[ppbSlot]++;
                            }
                            // b1Pp is advanced together with the cross-tile prefetch.
                            b1Pp = (b1Pp + kBlkCnt) & 1;
                        }
                    }
                }
            }
        }

        if (ringPend[0] > 0) {
            WaitFlag<HardEvent::FIX_M>(WP_L0C_RING0);
        }
        if (ringPend[1] > 0) {
            WaitFlag<HardEvent::FIX_M>(WP_L0C_RING1);
        }
        for (uint32_t slot = 0; slot < DOUBLE_BUFFER_NUM; slot++) {
            if (ppbPend[slot] > 0) {
                WaitFlag<HardEvent::FIX_MTE1>(slot ? EVT5162_FIX_MTE1_PPB1 : EVT5162_FIX_MTE1_PPB0);
            }
        }
        if (l0bPend[0] > 0) {
            WaitFlag<HardEvent::M_MTE1>(WP_L0B_RING0);
        }
        if (l0bPend[1] > 0) {
            WaitFlag<HardEvent::M_MTE1>(WP_L0B_RING1);
        }
    }
};

} // namespace small_conv_5162

#endif // WEIGHT_PARTLOAD_PROCESSOR_5162_H
