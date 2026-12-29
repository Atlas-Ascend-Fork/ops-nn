/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Smallkernel full_load template of this chip.
#ifndef FULL_LOAD_PROCESSOR_5162_H
#define FULL_LOAD_PROCESSOR_5162_H

#include "../conv2d_small_kernel_tile_ops_5162.h"

namespace small_conv_5162 {

using small_conv::DOUBLE_BUFFER_NUM;
using small_conv::FmapRange;
using small_conv::GroupPlan;
using small_conv::LoadChannelWiseL1FullLoad;
using small_conv::LoadWeightL1Tool;
using small_conv::SetupFmapGmBatchTool;
using small_conv::SetupGmTool;
using small_conv::SpatialChunk;

template <typename BlockCtx, typename TilingData, typename Scheme>
struct FullLoadProcessor5162 {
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
    LoadWeightL1Tool<BlockCtx, TilingData> loadWeight_;
    LoadBL0Tool5162<BlockCtx> loadBl0_;
    A1BandLoader5162<BlockCtx, TilingData> bandLoader_;
    InitConvFixParamsTool5162<BlockCtx, TilingData> initConvFix_;
    ComputeTool5162<BlockCtx, TilingData> compute_;
    LoadBiasBTTool5162<BlockCtx, TilingData> loadBiasToBt_;
    CopyOutTool5162<BlockCtx, TilingData> copyOut_;

    __aicore__ inline void operator()(const BlockCtx& blockCtx, const TilingData& tiling, GM_ADDR x, GM_ADDR filter,
                                      GM_ADDR bias, GM_ADDR y, const ExtendParams* ep) const
    {
        FmapRange blockWindow = scheme_.ResolveBlockWindow(blockCtx, tiling);
        uint32_t windowElems = blockWindow.curHi * blockWindow.orgWin;
        uint32_t al1Elems = windowElems * blockCtx.cinAlignedFmap;
        uint32_t bl1Elems = blockCtx.k1Total * blockCtx.n1PerCore * GN0 * GK0;
        if (al1Elems == 0 || bl1Elems == 0 || blockCtx.kTotalFmap == 0) {
            return;
        }
        uint32_t l1ResFactor = sizeof(L0cT) / sizeof(OutputT);

        // CO1 must start at the base of the pool: ConvFix writes L0C there.
        // TPipe is not used: its constructor leaves a Set on ids 0-2 of the M -> MTE1 pair.
        uint32_t co1Bytes = L1C_SIZE_5162;
        uint32_t al1Bytes = al1Elems * sizeof(FmapT);
        uint32_t al1OffBytes = co1Bytes;
        uint32_t bl1Bytes = bl1Elems * sizeof(WeightT);
        uint32_t bl1OffBytes = static_cast<uint32_t>(AlignB(al1OffBytes + al1Bytes, ADDR_ALIGN_SIZE));
        uint32_t afterBl1 = bl1OffBytes + bl1Bytes;
        uint32_t biasL1Bytes = tiling.hasBias ?
                                   static_cast<uint32_t>(AlignB(tiling.singleCoreCo * sizeof(BiasT), BT_ALIGN_5162)) :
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
        uint32_t l1EndBytes = reluL1OffBytes + reluL1Bytes;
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
            scaleFb = LocalTensor<uint64_t>(TPosition::C2PIPE2GM, 0,
                                            nL0AlignScale * DOUBLE_BUFFER_NUM / sizeof(uint64_t));
        }
        if (vecRelu) {
            reluL1 = LocalTensor<float>(TPosition::B1, reluL1OffBytes, reluL1Bytes / sizeof(float));
            reluFb = LocalTensor<float>(TPosition::C2PIPE2GM, 0, nL0AlignRelu * DOUBLE_BUFFER_NUM / sizeof(float));
        }

        // Only slot 0 is used when one step does not fit in half of L0B.
        uint32_t bl0StepElems = static_cast<uint32_t>(tiling.kL0) *
                                static_cast<uint32_t>(AlignB(static_cast<uint32_t>(tiling.nL0), GN0));
        bool l0bSingleSlot = bl0StepElems > (L1B_SIZE_5162 / DOUBLE_BUFFER_NUM / sizeof(WeightT));
        uint32_t bl0HalfElems = l0bSingleSlot ? (L1B_SIZE_5162 / sizeof(WeightT)) :
                                                (L1B_SIZE_5162 / DOUBLE_BUFFER_NUM / sizeof(WeightT));
        LocalTensor<WeightT> wholeBl0 = LocalTensor<WeightT>(TPosition::B2, 0, L1B_SIZE_5162 / sizeof(WeightT));
        LocalTensor<L0cT> wholeCl0 = LocalTensor<L0cT>(TPosition::CO1, 0, L1C_SIZE_5162 / sizeof(L0cT));
        LocalTensor<OutputT> wholeL1Res = LocalTensor<OutputT>(TPosition::CO1, 0, L1C_SIZE_5162 / sizeof(OutputT));
        // BT has a single buffer, and a copy into it always starts at its base. It is refilled after the cube has
        // finished the tile that read it.
        uint32_t btElems = static_cast<uint32_t>(AlignB(tiling.nL0 * sizeof(L0cT), BT_ALIGN_5162)) / sizeof(L0cT);
        LocalTensor<L0cT> wholeBT = LocalTensor<L0cT>(TPosition::C2, 0, btElems);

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
        if (tiling.actType == static_cast<uint8_t>(ActType::SILU)) {
            FixPipeReluAlphaBitModeParams lutAlphaParam;
            lutAlphaParam.SetLut(lut_mode_t::Silu);
            lutAlphaParam.SetPreValue(0);
            SetFixPipeReluAlphaCal(lutAlphaParam);
        }

        uint32_t l1ResPp = 0;
        uint32_t btPp = 0;
        uint32_t ringPend[DOUBLE_BUFFER_NUM] = {0, 0};
        // Copy-outs of a channel-wise slot not waited for yet.
        uint32_t ppbPend[DOUBLE_BUFFER_NUM] = {0, 0};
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
            uint32_t kTotalCur = blockCtx.kTotalFmap;
            if (curGroupCin < blockCtx.groupCinStep) {
                kTotalCur = static_cast<uint32_t>(AlignB(curGroupCin, GK0Fmap)) * tiling.kh * tiling.kw;
            }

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

            // The Set after the first band also confirms the loads issued before it: MTE2 copies in order.
            if (tiling.hasBias && blockCtx.actualCo > 0) {
                LoadChannelWiseL1FullLoad<BiasT>(biasL1, biasGm[0], blockCtx.actualCo);
            }
            // The bias in L1 belongs to this group, so BT must be loaded again.
            biasLoaded = false;
            if (vecQuant && blockCtx.actualCo > 0) {
                LoadChannelWiseL1FullLoad<uint64_t>(scaleL1, scale0Gm[0], blockCtx.actualCo);
            }
            if (vecRelu && blockCtx.actualCo > 0) {
                LoadChannelWiseL1FullLoad<float>(reluL1, reluWeight0Gm[0], blockCtx.actualCo);
            }
            loadWeight_(blockCtx, tiling, filterGm, bl1);

            // A1 is loaded once per batch. Loading it again for another batch must wait for the ConvFix steps
            // of this batch, which read A1 asynchronously.
            for (uint32_t batchIdx = 0; batchIdx < blockCtx.singleCoreBatch; batchIdx++) {
                blockCtx.curBatchIdx = blockCtx.batchStart + batchIdx;
                setupFmapGmBatch_(tiling, x, blockCtx.curBatchIdx, groupPlan.groupChanOff, fmapGm);
                bandLoader_.IssueFirstBand(blockCtx, tiling, fmapGm, al1, blockWindow, windowElems, curGroupCin);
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
                    // One wait per band: all W chunks of an Ho row read the same band.
                    if (chunkIter.woOff == 0) {
                        bandLoader_.WaitAndIssueNext(blockCtx, tiling, fmapGm, al1, blockWindow, windowElems,
                                                     curGroupCin, chunkIter.hoOff, curHo);
                    }
                    initConvFix_.SetChunkStepPos(curHo, curWo, chunkIter.hoOff, chunkIter.woOff, tiling);

                    for (uint32_t nOff = 0; nOff < blockCtx.actualCo; nOff += tiling.nL0) {
                        uint32_t curN = tiling.nL0;
                        if (nOff + curN > blockCtx.actualCo) {
                            curN = blockCtx.actualCo - nOff;
                        }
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
                        // MTE1_FIX uses the L0C ring ids on a different pipe pair; alternate them per tile.
                        const event_t ppbReadyId = (btPp & 1U) ? EVT5162_FIX_M_RING1 : EVT5162_FIX_M_RING0;
                        if (vecQuant || vecRelu) {
                            SetFlag<HardEvent::MTE1_FIX>(ppbReadyId);
                        }
                        btPp++;

                        uint32_t kL0Chunk = static_cast<uint32_t>(tiling.kL0);
                        uint32_t kIters = static_cast<uint32_t>(CeilDiv(kTotalCur, kL0Chunk));
                        for (uint32_t kl0 = 0; kl0 < kIters; kl0++) {
                            uint32_t kOff = kl0 * kL0Chunk;
                            bool isLast = (kl0 == kIters - 1);
                            uint32_t curKAL0 = kL0Chunk;
                            uint32_t curK = kL0Chunk;
                            if (isLast) {
                                curKAL0 = kTotalCur - kOff;
                                curK = static_cast<uint32_t>(AlignB(curKAL0, GK0));
                            }
                            // L0B gate. Keep this pair: without it, the M_FIX events of the tile tail can be set
                            // twice before the first one is consumed.
                            SetFlag<HardEvent::M_MTE1>(EVT5162_M_FIX);
                            WaitFlag<HardEvent::M_MTE1>(EVT5162_M_FIX);
                            // The gate above has made sure that the cube no longer reads the bias of the previous
                            // tile, so BT can be refilled.
                            if (kl0 == 0 && loadBias) {
                                loadBiasToBt_(biasBT, biasL1, nOff, curN);
                                biasNOff = nOff;
                                biasCurN = curN;
                                biasLoaded = true;
                            }
                            LocalTensor<WeightT> bl0 = wholeBl0[(l0bSingleSlot ? 0 : (l1ResPp & 1)) * bl0HalfElems];
                            loadBl0_(blockCtx, bl0, bl1, kOff, curK, nOff, curN);
                            SetFlag<HardEvent::MTE1_M>(EVT5162_BL0_DONE);
                            WaitFlag<HardEvent::MTE1_M>(EVT5162_BL0_DONE);
                            initConvFix_.SetL0CStridePara(curHo, curWo, isLast);

                            bool firstK = (kl0 == 0);
                            bool singleK = (kIters == 1);
                            ConvFixBitModeParams convFixParams = compute_.MakeParams(tiling.hasBias != 0, firstK,
                                                                                     singleK);
                            uint32_t processCin = isLast ? curKAL0 / tiling.kernelHxkernelW :
                                                           kL0Chunk / tiling.kernelHxkernelW;
                            if (isLast && processCin > 0) {
                                // Only the remaining input channels are computed. The padding of cin is not part
                                // of the convolution.
                                uint32_t modValue = static_cast<uint32_t>(tiling.orgCi) % processCin;
                                if (modValue > 0) {
                                    processCin = modValue;
                                }
                            }
                            convFixParams.SetCin(static_cast<uint16_t>(processCin));
                            if (isLast) {
                                compute_.template SetTailPostProc<OutputT>(convFixParams, vecQuant,
                                                                           static_cast<uint8_t>(tiling.reluMode0),
                                                                           static_cast<uint8_t>(tiling.actType));
                            }

                            // L0C half ring: wait for the copy-out that read this half before it is overwritten.
                            bool l0cGate = (kIters == 1) ? (l1ResPp > 1) : (kl0 == 1 && l1ResPp >= kIters);
                            if (l0cGate) {
                                event_t l0cRingId = (l1ResPp & 1) ? EVT5162_FIX_M_RING1 : EVT5162_FIX_M_RING0;
                                WaitFlag<HardEvent::FIX_M>(l0cRingId);
                                ringPend[l1ResPp & 1]--;
                            }

                            uint32_t aOff = (kOff / tiling.kernelHxkernelW) * windowElems;
                            uint32_t half = l1ResPp & 1;
                            uint32_t preHalf = (l1ResPp + 1) & 1;
                            uint32_t halfOff = half * L1C_HALF_ELEMS;
                            uint32_t preOff = preHalf * L1C_HALF_ELEMS;
                            LocalTensor<FmapT> aSlice = al1[aOff];
                            LocalTensor<L0cT> cl0Dst = wholeCl0[halfOff];
                            LocalTensor<L0cT> cl0Src = wholeCl0[preOff];
                            LocalTensor<OutputT> resDst = wholeL1Res[halfOff * l1ResFactor];
                            if (!isLast) {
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
                        }

                        SetFlag<HardEvent::M_FIX>(EVT5162_M_FIX);
                        WaitFlag<HardEvent::M_FIX>(EVT5162_M_FIX);
                        if (vecQuant || vecRelu) {
                            WaitFlag<HardEvent::MTE1_FIX>(ppbReadyId);
                        }
                        uint32_t resHalf = (l1ResPp & 1) ^ 1;
                        copyOut_.template DoCopyOut<OutputT, L0cT>(
                            blockCtx, tiling, y, wholeL1Res, resHalf, L1C_HALF_ELEMS, chunk.outOff, chunk.fpMSize,
                            chunk.curM, curN, chunk.fpDnNum, chunk.fpDstDnStride, nOff, groupPlan.groupCoutOff);
                        SetFlag<HardEvent::FIX_M>((resHalf & 1) ? EVT5162_FIX_M_RING1 : EVT5162_FIX_M_RING0);
                        ringPend[resHalf & 1]++;
                        if (vecQuant || vecRelu) {
                            // Ids dedicated to this direction, which shares its pair with MTE1 -> FIX.
                            SetFlag<HardEvent::FIX_MTE1>(ppbSlot ? EVT5162_FIX_MTE1_PPB1 : EVT5162_FIX_MTE1_PPB0);
                            ppbPend[ppbSlot]++;
                        }
                    }
                }
            }
        }

        if (ringPend[0] > 0) {
            WaitFlag<HardEvent::FIX_M>(EVT5162_FIX_M_RING0);
        }
        if (ringPend[1] > 0) {
            WaitFlag<HardEvent::FIX_M>(EVT5162_FIX_M_RING1);
        }
        for (uint32_t slot = 0; slot < DOUBLE_BUFFER_NUM; slot++) {
            if (ppbPend[slot] > 0) {
                WaitFlag<HardEvent::FIX_MTE1>(slot ? EVT5162_FIX_MTE1_PPB1 : EVT5162_FIX_MTE1_PPB0);
            }
        }
    }
};

} // namespace small_conv_5162

#endif // FULL_LOAD_PROCESSOR_5162_H
