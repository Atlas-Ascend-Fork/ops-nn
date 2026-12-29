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
 * \file cut_k_full_processor_5162.h
 * \brief Cut-k template with the whole fmap window and whole weight resident in L1.
 */

#ifndef CUT_K_FULL_PROCESSOR_5162_H
#define CUT_K_FULL_PROCESSOR_5162_H

#include "cut_k_common_5162.h"
#include "../fm_partload/fm_partload_common_5162.h"
#include "../weight_partload/weight_full_load_5162.h"
#include "../fm_partload/fm_band_load_5162.h"
#include "../weight_partload/weight_partload_common_5162.h"

namespace small_conv_5162_ub {

template <typename BlockCtx, typename TilingData, typename Scheme, bool EnableUbPost = false>
struct CutKFullProcessor5162 {
    using FmapT = typename BlockCtx::FmapT;
    using WeightT = typename BlockCtx::WeightT;
    using BiasT = typename BlockCtx::BiasT;
    using OutputT = typename BlockCtx::OutputT;
    using Output1T = typename BlockCtx::Output1T;
    using L0cT = typename BlockCtx::L0cT;
    static constexpr uint32_t GK0 = BlockCtx::GK0;
    static constexpr uint32_t GK0Fmap = BlockCtx::GK0Fmap;
    // A1 is loaded in bands: the first band is one hoL0 row chunk so that the cube starts early.

    Scheme scheme_;
    SetupGmTool<BlockCtx, TilingData> setupGm_;
    SetupFmapGmBatchTool<BlockCtx, TilingData> setupFmapGmBatch_;
    LoadWeightL1Tool<BlockCtx, TilingData> loadWeight_;
    LoadBL0Tool5162<BlockCtx> loadBl0_;
    FmBandLoad5162<BlockCtx, TilingData> fmBandLoad_;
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
        // Path 1 of the dual output is written to CO1 as Output1T with the conversion factor of path 0.
        uint32_t l1ResFactor1 = sizeof(L0cT) / sizeof(Output1T);
        // Cut kernel (khConv): the kernel is split into H-row groups, each group is one ConvFix accumulation into L0C.
        KernelSplitPlan5162<TilingData> splitPlan(tiling);
        const bool kernelSplit = splitPlan.enabled;

        // Buffer address layout by manual offsets (same approach as the arch35 small kernel, no TPipe).

        uint32_t co1Bytes = L1C_SIZE_5162;
        uint32_t al1Bytes = al1Elems * sizeof(FmapT);
        // CO1 and A1 / B1 share the 768KB unified pool: the A1 base is staggered against the CO1 bank phase.

        constexpr uint32_t L1_BANK_STAGGER_5162 = 64;
        uint32_t al1OffBytes = co1Bytes + L1_BANK_STAGGER_5162;
        uint32_t bl1Bytes = bl1Elems * sizeof(WeightT);
        uint32_t bl1OffBytes = static_cast<uint32_t>(AlignB(al1OffBytes + al1Bytes, ADDR_ALIGN_SIZE));
        uint32_t afterBl1 = bl1OffBytes + bl1Bytes;
        // Channels are aligned to N0 groups: the tail block is copied into BT by whole groups (LoadBiasBTTool5162).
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
        // Capacity check of the unified pool (replaces the bounds check of TPipe).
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

        // L0B double buffer: each half is L1B_SIZE / 2, K step i uses slot (i & 1).

        bool l0bSingleSlot = false;
        uint32_t bl0HalfElems = L1B_SIZE_5162 / 2 / sizeof(WeightT);
        LocalTensor<WeightT> wholeBl0 = LocalTensor<WeightT>(TPosition::B2, 0, L1B_SIZE_5162 / sizeof(WeightT));
        LocalTensor<L0cT> wholeCl0 = LocalTensor<L0cT>(TPosition::CO1, 0, L1C_SIZE_5162 / sizeof(L0cT));
        LocalTensor<OutputT> wholeL1Res = LocalTensor<OutputT>(TPosition::CO1, 0, L1C_SIZE_5162 / sizeof(OutputT));
        LocalTensor<Output1T> wholeL1Res1 = LocalTensor<Output1T>(TPosition::CO1, 0, L1C_SIZE_5162 / sizeof(Output1T));
        // BT double buffer: the end of the M instruction does not mean that the cube has finished reading BT.

        uint32_t btHalfElems = static_cast<uint32_t>(AlignB(tiling.nL0 * sizeof(L0cT), BT_ALIGN_5162)) / sizeof(L0cT);
        LocalTensor<L0cT> wholeBT = LocalTensor<L0cT>(TPosition::C2, 0, btHalfElems * 2);

        // Synchronisation primitives: M_MTE1 / BL0_DONE / M_FIX / L1_LOAD_DONE are adjacent pairs.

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
        // conv+swish/silu (actType == SWISH/SILU): alpha register of the LUT Act(Silu), the value is always 0.

        if (tiling.actType == static_cast<uint8_t>(ActType::SILU)) {
            FixPipeReluAlphaBitModeParams lutAlphaParam;
            lutAlphaParam.SetLut(lut_mode_t::Silu);
            lutAlphaParam.SetPreValue(0);
            SetFixPipeReluAlphaCal(lutAlphaParam);
        }

        uint32_t l1ResPp = 0;
        uint32_t btPp = 0;
        // Pending Set count of the L0C half ring: +1 at Set after CopyOut, consumed by the Wait before ConvFix.

        uint32_t ringPend[2] = {0, 0};
        // L0B half ping-pong ring (same three-event, same-id structure as weight_partload and the legacy kernel).

        SetFlag<HardEvent::M_MTE1>(FL_L0B_RING0);
        SetFlag<HardEvent::M_MTE1>(FL_L0B_RING1);
        // L0B half counter and tile-end prefetch state: bl0HalfTurn advances with every load.

        uint32_t bl0HalfTurn = 0;
        bool bl0Prefetched = false;
        uint32_t bl0PrefetchedHalf = 0;
        // Dual output: a tile starts to write in the half that holds the path-0 result of the previous tile.
        uint32_t dualStartHalf = 0;
        // Dual output: pending Set count of PPB_PATH0_READY, +1 at Set after CopyOut 2.
        uint32_t ppbPath0Pend = 0;

        UbFlowState ubFlow;
        uint32_t ubPpbPend = 0;

        bool path0UsesPpb = vecQuant || vecRelu;
        bool path1UsesPpb = dualOutput && (vecQuant1 || vecRelu1);
        // Dual output: both paths use slot 0 of the PPB, the PPB address does not change between them.

        bool path1OwnsPpbConfig = dualOutput && !path0UsesPpb && path1UsesPpb;
        if (path1OwnsPpbConfig) {
            initConvFix_.template SetFixPipeConfigForRestore<L0cT>();
        }
        // Dual output, UB flow: ConvFix computes the fp16 path, the vector unit the int8 path.

        constexpr bool dualUbSrcIsPath1 = AscendC::IsSameType<Output1T, half>::value;
        constexpr bool dualUbSupported = EnableUbPost &&
                                         (dualUbSrcIsPath1 ? AscendC::IsSameType<OutputT, int8_t>::value :
                                                             (AscendC::IsSameType<OutputT, half>::value &&
                                                              AscendC::IsSameType<Output1T, int8_t>::value));
        // Single-output UB quantization (conv + swish + AscendQuant, the fp16 swish result is not written out).

        const bool singleUbQuant = EnableUbPost && !dualOutput && AscendC::IsSameType<OutputT, int8_t>::value;
        // UB post-processing of conv + add (+relu) (+AscendQuant): the addend comes in through x2.

        const bool ubPost = EnableUbPost && FuseTypeHasAdd(GetFuseType(tiling));

        const bool ubSrcIsPath1 = !singleUbQuant && !ubPost && dualUbSrcIsPath1;
        // Only the ConvFix of the fp16 path reads the PPB in the UB flow.
        const bool ubVecQuant = ubSrcIsPath1 ? vecQuant1 : vecQuant;
        const bool ubVecRelu = ubSrcIsPath1 ? vecRelu1 : vecRelu;
        const uint8_t ubReluMode = ubSrcIsPath1 ? static_cast<uint8_t>(tiling.reluMode1) :
                                                  static_cast<uint8_t>(tiling.reluMode0);
        const bool ubUsesPpb = ubSrcIsPath1 ? path1UsesPpb : path0UsesPpb;
        LocalTensor<uint64_t>& ubScaleFb = ubSrcIsPath1 ? scale1Fb : scaleFb;
        LocalTensor<float>& ubReluFb = ubSrcIsPath1 ? relu1Fb : reluFb;
        LocalTensor<uint64_t>& ubScaleL1 = ubSrcIsPath1 ? scale1L1 : scaleL1;
        LocalTensor<float>& ubReluL1 = ubSrcIsPath1 ? relu1L1 : reluL1;

        uint32_t a1BatchFreePend = 0;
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

            uint32_t kL0Chunk = static_cast<uint32_t>(tiling.kL0);
            uint32_t kIters = static_cast<uint32_t>(CeilDiv(kTotalCur, kL0Chunk));
            // Cut kernel: a K step is split into khConv row groups, so ConvFixSingle cannot be used.
            bool singleKWhole = (kIters == 1) && !kernelSplit;
            // L0B single / double slot is decided by the amount this group loads.

            uint32_t bl0LoadK = singleKWhole ? static_cast<uint32_t>(AlignB(kTotalCur, GK0)) :
                                               static_cast<uint32_t>(AlignB(kL0Chunk, GK0));
            uint32_t bl0StepElems = bl0LoadK * static_cast<uint32_t>(AlignB(static_cast<uint32_t>(tiling.nL0), GN0));
            l0bSingleSlot = bl0StepElems > (L1B_SIZE_5162 / 2 / sizeof(WeightT));
            bl0HalfElems = l0bSingleSlot ? (L1B_SIZE_5162 / sizeof(WeightT)) : (L1B_SIZE_5162 / 2 / sizeof(WeightT));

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

            // L1 load order (heaviest first): weight (BL1) -> bias -> scale / relu -> scale1 / relu1.

            LoadFullWeightGroup5162(loadWeight_, blockCtx, tiling, filterGm, bl1, biasL1, scaleL1, reluL1, scale1L1,
                                    relu1L1, biasGm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm, vecQuant,
                                    vecRelu, vecQuant1, vecRelu1);
            // L1 segment wait ledger: each segment event is consumed exactly once.

            bool bl1Waited = false;
            bool biasWaited = false;
            bool scaleWaited = false;
            bool reluWaited = false;

            // B = 1 hard gate (GetSmallKernelValFor5162 forces singleCoreBatch == 1).

            for (uint32_t batchIdx = 0; batchIdx < blockCtx.singleCoreBatch; batchIdx++) {
                if (a1BatchFreePend > 0) {
                    WaitFlag<HardEvent::M_MTE2>(EVT5162_A1_BATCH_FREE);
                    a1BatchFreePend--;
                }
                blockCtx.curBatchIdx = blockCtx.batchStart + batchIdx;
                setupFmapGmBatch_(tiling, x, blockCtx.curBatchIdx, groupPlan.groupChanOff, fmapGm);
                // A1 band loading: the first band is the read window of the first row chunk.

                fmBandLoad_.LoadFirstBand(tiling, blockCtx, blockWindow, fmapGm, al1, windowElems, curGroupCin);
                // The Wait is consumed by the first K step of the first tile of the first chunk of this band.

                initConvFix_.SetFMatrixWindow(blockWindow, tiling);

                typename Scheme::ChunkIter chunkIter;
                SpatialChunk chunk;

                uint32_t nextBandHoOff = 0;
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
                    // A1 band gate: the band boundary is recorded at the chunk head.

                    bool bandGatePending = (chunkIter.hoOff == nextBandHoOff);

                    initConvFix_.SetChunkStepPos(curHo, curWo, chunkIter.hoOff, chunkIter.woOff, tiling);

                    for (uint32_t nOff = 0; nOff < blockCtx.actualCo; nOff += tiling.nL0) {
                        uint32_t curN = tiling.nL0;
                        if (nOff + curN > blockCtx.actualCo) {
                            curN = blockCtx.actualCo - nOff;
                        }
                        const event_t ppbReadyId = (btPp & 1U) ? EVT5162_FIX_M_RING1 : EVT5162_FIX_M_RING0;
                        // Tile entry.

                        initConvFix_.SetKernel(tiling, curN);
                        // Two UB flows: quantization (fused_type has quant) and add post-processing.

                        bool dualUbFlow = (tiling.reluMode0 == tiling.reluMode1) &&
                                          (ubPost || ((ep != nullptr && ep->FusedRequantEnabled()) &&
                                                      ((dualOutput && dualUbSupported) || singleUbQuant)));
                        // Quantization cases set the PPB address per tile (double buffer by the parity of btPp).

                        if (dualUbFlow) {
                            if (ubUsesPpb) {
                                LocalTensor<uint64_t> ubScaleFbTile;
                                LocalTensor<float> ubReluFbTile;
                                if (ubVecQuant) {
                                    ubScaleFbTile = ubScaleFb;
                                }
                                if (ubVecRelu) {
                                    ubReluFbTile = ubReluFb;
                                }
                                initConvFix_.template SetFixPipeConfigForRestore<L0cT>(ubScaleFbTile, ubReluFbTile);
                            } else {
                                initConvFix_.template SetFixPipeConfigForRestore<L0cT>();
                            }
                        } else if (path0UsesPpb) {
                            LocalTensor<uint64_t> scaleFbTile;
                            LocalTensor<float> reluFbTile;
                            // Dual output uses PPB slot 0 only; single output double buffers by the parity of btPp.
                            uint32_t ppbSlot = dualOutput ? 0 : (btPp & 1);
                            if (vecQuant) {
                                scaleFbTile = scaleFb[ppbSlot * (nL0AlignScale / sizeof(uint64_t))];
                            }
                            if (vecRelu) {
                                reluFbTile = reluFb[ppbSlot * (nL0AlignRelu / sizeof(float))];
                            }
                            initConvFix_.template SetFixPipeConfigForRestore<L0cT>(scaleFbTile, reluFbTile);
                        } else if (!path1OwnsPpbConfig) {
                            initConvFix_.template SetFixPipeConfigForRestore<L0cT>();
                        }
                        // ---- L0 load order: FREE ring gates first, then the prefetched whole batch ----

                        uint32_t bl0Slot;
                        LocalTensor<WeightT> bl0;

                        LocalTensor<L0cT> biasBT = wholeBT[(btPp & 1) * btHalfElems];
                        if (!bl0Prefetched) {
                            // W<FREE>(slot) must be queued on MTE1 before the BL1 segment wait.

                            LoadWholeTileBl0_5162(loadBl0_, blockCtx, tiling, kernelSplit, l0bSingleSlot, singleKWhole,
                                                  kTotalCur, kL0Chunk, nOff, curN, bl0HalfElems, wholeBl0, bl1, bl0Slot,
                                                  bl0, bl1Waited, bl0HalfTurn);
                            // bias L1 -> BT double buffer: this tile copies into BT[btPp & 1].

                            if (tiling.hasBias && !biasWaited) {
                                WaitFlag<HardEvent::MTE2_MTE1>(FL_BIAS_L1_DONE);
                                biasWaited = true;
                            }
                            if (tiling.hasBias) {
                                loadBiasToBt_(biasBT, biasL1, nOff, curN);
                            }
                            // Dual output: CopyOut 2 of the previous tile reads the operands saved here.

                            DualOutputWaitPpbPath0Ready(ppbPath0Pend);

                            if (vecQuant && !scaleWaited) {
                                WaitFlag<HardEvent::MTE2_MTE1>(FL_SCALE_L1_DONE);
                                scaleWaited = true;
                            }
                            // The scale / relu copy of path 0 only runs outside the UB flow; the UB flow does it below.

                            if (vecQuant && !dualUbFlow) {
                                LocalTensor<uint64_t> scaleFbDst = scaleFb[(dualOutput ? 0 : (btPp & 1)) *
                                                                           (nL0AlignScale / sizeof(uint64_t))];
                                LocalTensor<uint64_t> scaleL1Src = scaleL1[nOff];
                                initConvFix_.template LoadChannelWiseFB<uint64_t>(scaleFbDst, scaleL1Src, curN,
                                                                                  PostProcBufBlockMode::PRE_QUANT);
                            }
                            if (vecRelu && !reluWaited) {
                                WaitFlag<HardEvent::MTE2_MTE1>(FL_RELU_L1_DONE);
                                reluWaited = true;
                            }
                            if (vecRelu && !dualUbFlow) {
                                LocalTensor<float>
                                    reluFbDst = reluFb[(dualOutput ? 0 : (btPp & 1)) * (nL0AlignRelu / sizeof(float))];
                                LocalTensor<float> reluL1Src = reluL1[nOff];
                                initConvFix_.template LoadChannelWiseFB<float>(reluFbDst, reluL1Src, curN,
                                                                               PostProcBufBlockMode::PRE_RELU);
                            }
                            // UB flow: only the scale / relu of the fp16 path is written to the PPB.

                            if (dualUbFlow && ubUsesPpb) {
                                if (ubPpbPend > 0) {
                                    WaitFlag<HardEvent::M_MTE1>(EVT5162_PPB_READ_DONE);
                                    ubPpbPend--;
                                }
                                if (ubVecQuant) {
                                    LocalTensor<uint64_t> ubScaleL1Src = ubScaleL1[nOff];
                                    initConvFix_.template LoadChannelWiseFB<uint64_t>(ubScaleFb, ubScaleL1Src, curN,
                                                                                      PostProcBufBlockMode::PRE_QUANT);
                                }
                                if (ubVecRelu) {
                                    LocalTensor<float> ubReluL1Src = ubReluL1[nOff];
                                    initConvFix_.template LoadChannelWiseFB<float>(ubReluFb, ubReluL1Src, curN,
                                                                                   PostProcBufBlockMode::PRE_RELU);
                                }
                                SetFlag<HardEvent::MTE1_M>(EVT5162_PPB_PATH1_DONE);
                            }
                            // PPB ready gate: the Set is queued on MTE1 after the copy.

                            if (!dualUbFlow && (vecQuant || vecRelu)) {
                                SetFlag<HardEvent::MTE1_FIX>(ppbReadyId);
                            }
                        } else {
                            bl0Slot = bl0PrefetchedHalf;
                            bl0 = wholeBl0[bl0Slot * bl0HalfElems];
                            bl0Prefetched = false;
                        }
                        // S<DONE> of BL0(k=0) is not sent here, see kl0 == 0 in the K loop (after the band gate).

                        btPp++;

                        // Dual output: a tile writes into the half of the path-0 result of the previous tile.

                        if (dualOutput && !dualUbFlow) {
                            l1ResPp = (l1ResPp & ~1U) | dualStartHalf;
                        }
                        // Dual output: operands of the last K step (aSlice / bl0 live inside the K step loop).

                        LocalTensor<FmapT> lastASlice;
                        LocalTensor<WeightT> lastBl0;
                        uint32_t lastBl0Slot = 0;
                        uint16_t lastCin = 0;

                        for (uint32_t kl0 = 0; kl0 < kIters; kl0++) {
                            // A1 band ready gate: consumed by the first K step of the first tile of this band.

                            if (!kernelSplit && bandGatePending && nOff == 0 && kl0 == 0) {
                                fmBandLoad_.GateNextBand(tiling, blockCtx, blockWindow, fmapGm, al1, windowElems,
                                                         curGroupCin, chunkIter.hoOff, nextBandHoOff, bandGatePending);
                            }
                            // BL0(k=0) DONE must be queued on MTE1 after the band gate Wait.

                            if (kl0 == 0 && !kernelSplit) {
                                SetFlag<HardEvent::MTE1_M>(bl0Slot ? FL_L0B_RING1 : FL_L0B_RING0);
                            }
                            uint32_t kOff = kl0 * kL0Chunk;
                            bool isLast = (kl0 == kIters - 1);
                            uint32_t curKAL0 = kL0Chunk;
                            uint32_t curK = kL0Chunk;
                            if (isLast) {
                                curKAL0 = kTotalCur - kOff;
                                curK = static_cast<uint32_t>(AlignB(curKAL0, GK0));
                            }

                            if (kl0 > 0 && !kernelSplit) {
                                bl0Slot = l0bSingleSlot ? 0 : (bl0HalfTurn & 1u);
                                WaitFlag<HardEvent::M_MTE1>(bl0Slot ? FL_L0B_RING1 : FL_L0B_RING0);
                                bl0 = wholeBl0[bl0Slot * bl0HalfElems];
                                loadBl0_(blockCtx, bl0, bl1, kOff, curK, nOff, curN);
                                bl0HalfTurn++;
                                SetFlag<HardEvent::MTE1_M>(bl0Slot ? FL_L0B_RING1 : FL_L0B_RING0);
                            }
                            uint32_t processCin = isLast ? curKAL0 / tiling.kernelHxkernelW :
                                                           kL0Chunk / tiling.kernelHxkernelW;
                            if (isLast && processCin > 0) {
                                uint32_t modValue = static_cast<uint32_t>(tiling.orgCi) % processCin;
                                if (modValue > 0) {
                                    processCin = modValue;
                                }
                            }
                            // Cut kernel: each K step is split into khConv row groups (chunkCount = 1: old path).

                            for (uint32_t khIdx = 0; khIdx < splitPlan.chunkCount; ++khIdx) {
                                const bool isTailChunk = isLast && (khIdx + 1 == splitPlan.chunkCount);
                                const bool firstK = (kl0 == 0) && (khIdx == 0);
                                if (kernelSplit) {
                                    uint32_t currentKh = splitPlan.ChunkKh(khIdx);
                                    bl0Slot = 0;
                                    WaitFlag<HardEvent::M_MTE1>(FL_L0B_RING0);
                                    bl0 = wholeBl0[0];
                                    uint32_t chunkKOff = kOff + splitPlan.WeightKOff(khIdx, GK0);
                                    uint32_t chunkK = splitPlan.WeightKElems(khIdx, GK0);
                                    loadBl0_(blockCtx, bl0, bl1, chunkKOff, chunkK, nOff, curN);
                                    bl0HalfTurn++;
                                    // Band gate of the cut kernel: the first micro step issues its load first.

                                    if (bandGatePending && nOff == 0 && kl0 == 0) {
                                        fmBandLoad_.GateNextBand(tiling, blockCtx, blockWindow, fmapGm, al1,
                                                                 windowElems, curGroupCin, chunkIter.hoOff,
                                                                 nextBandHoOff, bandGatePending);
                                    }
                                    SetFlag<HardEvent::MTE1_M>(FL_L0B_RING0);
                                    // ConvFix registers of the group: HKernel = group rows, HStartPos += rowStart.
                                    initConvFix_.SetKernel(tiling, curN, currentKh);
                                    initConvFix_.SetChunkStepPos(curHo, curWo, chunkIter.hoOff, chunkIter.woOff, tiling,
                                                                 splitPlan.RowStart(khIdx));
                                }
                                // L0C stride: intermediate steps keep the accumulation factor, the tail drops it.
                                initConvFix_.SetL0CStridePara(curHo, curWo, isTailChunk);

                                bool singleK = singleKWhole;
                                ConvFixBitModeParams convFixParams = compute_.MakeParams(tiling.hasBias != 0, firstK,
                                                                                         singleK);
                                convFixParams.SetCin(static_cast<uint16_t>(processCin));
                                if (isTailChunk && !dualUbFlow) {
                                    compute_.template SetTailPostProc<OutputT>(convFixParams, vecQuant,
                                                                               static_cast<uint8_t>(tiling.reluMode0),
                                                                               static_cast<uint8_t>(tiling.actType));
                                }

                                // L0C half gate: ConvFix micro steps per tile = kIters * chunkCount.

                                bool l0cGate = (kernelSplit || dualOutput) ?
                                                   (ringPend[l1ResPp & 1] > 0) :
                                                   ((kIters == 1) ? (l1ResPp > 1) : (kl0 == 1 && l1ResPp >= kIters));
                                if (l0cGate) {
                                    event_t l0cRingId = (l1ResPp & 1) ? EVT5162_FIX_M_RING1 : EVT5162_FIX_M_RING0;
                                    WaitFlag<HardEvent::FIX_M>(l0cRingId);
                                    ringPend[l1ResPp & 1]--;
                                }

                                // W<DONE(p)>: the BL0 load of this micro step has completed.
                                WaitFlag<HardEvent::MTE1_M>(bl0Slot ? FL_L0B_RING1 : FL_L0B_RING0);

                                // A operand: all kh groups share the A window of the same input channel block.

                                uint32_t aOff = (kOff / tiling.kernelHxkernelW) * windowElems;
                                uint32_t half = l1ResPp & 1;
                                uint32_t preHalf = (l1ResPp + 1) & 1;
                                uint32_t halfOff = half * L1C_HALF_ELEMS;
                                uint32_t preOff = preHalf * L1C_HALF_ELEMS;
                                LocalTensor<FmapT> aSlice = al1[aOff];
                                LocalTensor<L0cT> cl0Dst = wholeCl0[halfOff];
                                LocalTensor<L0cT> cl0Src = wholeCl0[preOff];
                                LocalTensor<OutputT> resDst = wholeL1Res[halfOff * l1ResFactor];
                                if (!isTailChunk) {
                                    if (firstK && tiling.hasBias) {
                                        compute_.ConvFixAccum(cl0Dst, aSlice, bl0, biasBT, convFixParams);
                                    } else {
                                        compute_.ConvFixAccum(cl0Dst, aSlice, bl0, cl0Src, convFixParams);
                                    }
                                } else if (dualUbFlow) {
                                    // Last tail block, UB flow: produces the fp16 path.
                                    if (ubUsesPpb) {
                                        WaitFlag<HardEvent::MTE1_M>(EVT5162_PPB_PATH1_DONE);
                                    }
                                    compute_.template SetTailPostProc<UbFp16T>(
                                        convFixParams, ubVecQuant, ubReluMode,
                                        ubSrcIsPath1 ? 0 : static_cast<uint8_t>(tiling.actType));
                                    LocalTensor<UbFp16T> ubResDst(TPosition::CO1, half * L1C_HALF_SIZE_5162,
                                                                  L1C_HALF_ELEMS);
                                    if (singleK) {
                                        compute_.template ConvFixSingleFor<UbFp16T>(ubResDst, aSlice, bl0, biasBT,
                                                                                    tiling.hasBias != 0, convFixParams);
                                    } else {
                                        compute_.template ConvFixFinalFor<UbFp16T>(ubResDst, aSlice, bl0, cl0Src,
                                                                                   convFixParams);
                                    }
                                    if (ubUsesPpb) {
                                        SetFlag<HardEvent::M_MTE1>(EVT5162_PPB_READ_DONE);
                                        ubPpbPend++;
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
                                if (isTailChunk && dualOutput && !dualUbFlow) {
                                    lastASlice = aSlice;
                                    lastBl0 = bl0;
                                    lastBl0Slot = bl0Slot;
                                    lastCin = static_cast<uint16_t>(processCin);
                                } else {
                                    SetFlag<HardEvent::M_MTE1>(bl0Slot ? FL_L0B_RING1 : FL_L0B_RING0);
                                }
                            }
                        }

                        // Before the M_FIX barrier at the tile end: prefetch the whole batch of the next tile.

                        if (!kernelSplit && !dualOutput && !dualUbFlow && nOff + tiling.nL0 < blockCtx.actualCo) {
                            PrefetchNextTileWholeBl0_5162(
                                loadBl0_, loadBiasToBt_, initConvFix_, blockCtx, tiling, nOff, wholeBl0, bl1, wholeBT,
                                biasL1, scaleL1, reluL1, scaleFb, reluFb, vecQuant, vecRelu, nL0AlignScale,
                                nL0AlignRelu, kL0Chunk, kTotalCur, singleKWhole, l0bSingleSlot, bl0HalfElems,
                                btHalfElems, btPp, bl0HalfTurn, bl0Prefetched, bl0PrefetchedHalf);
                        }

                        // Before CopyOut: wait for the tail ConvFix to finish writing the L0C half of this tile.

                        SetFlag<HardEvent::M_FIX>(EVT5162_M_FIX);
                        WaitFlag<HardEvent::M_FIX>(EVT5162_M_FIX);
                        // Result half written by this tile.
                        uint32_t resHalf = (l1ResPp & 1) ^ 1;
                        if (dualUbFlow) {
                            // ---- Dual output: UB quantization flow ----

                            LocalTensor<UbFp16T> ubResHalf(TPosition::CO1, resHalf * L1C_HALF_SIZE_5162,
                                                           L1C_HALF_ELEMS);
                            if (ubPost) {
                                GM_ADDR addAddr = (ep != nullptr) ? ep->FusedV2().x2 : nullptr;
                                if constexpr (AscendC::IsSameType<OutputT, int8_t>::value) {
                                    RunUbPostTail5162<false>(blockCtx, tiling, ep, addAddr, y, 0, ubResHalf, ubFlow,
                                                             chunk.outOff, chunk.fpMSize, chunk.fpDnNum,
                                                             chunk.fpDstDnStride, chunk.curM, curN, nOff,
                                                             groupPlan.groupCoutOff);
                                } else {
                                    // fp16 output: written for single-output fp16 and for dual output fp16 + int8.

                                    RunUbPostTail5162<true>(blockCtx, tiling, ep, addAddr, y,
                                                            (dualOutput && ep != nullptr) ? ep->FusedV2().yReq : 0,
                                                            ubResHalf, ubFlow, chunk.outOff, chunk.fpMSize,
                                                            chunk.fpDnNum, chunk.fpDstDnStride, chunk.curM, curN, nOff,
                                                            groupPlan.groupCoutOff);
                                }
                            } else if (dualOutput) {
                                RunDualOutputUbTail5162<dualUbSrcIsPath1, true>(
                                    blockCtx, tiling, ep, y, (ep != nullptr) ? ep->FusedV2().yReq : 0, ubResHalf,
                                    ubFlow, chunk.outOff, chunk.fpMSize, chunk.fpDnNum, chunk.fpDstDnStride, chunk.curM,
                                    curN, nOff, groupPlan.groupCoutOff);
                            } else {
                                RunDualOutputUbTail5162<false, false>(
                                    blockCtx, tiling, ep, y, 0, ubResHalf, ubFlow, chunk.outOff, chunk.fpMSize,
                                    chunk.fpDnNum, chunk.fpDstDnStride, chunk.curM, curN, nOff, groupPlan.groupCoutOff);
                            }
                        } else {
                            // Dual output: path 0 has read the PPB, signal MTE1 to write the PPB of path 1.

                            DualOutputSignalPpbPath1Ready(path1UsesPpb);
                            // PPB ready gate: wait for the scale / relu PPB copy of this tile.
                            if (vecQuant || vecRelu) {
                                WaitFlag<HardEvent::MTE1_FIX>(ppbReadyId);
                            }

                            copyOut_.template DoCopyOut<OutputT, L0cT>(
                                blockCtx, tiling, y, wholeL1Res, resHalf, L1C_HALF_ELEMS, chunk.outOff, chunk.fpMSize,
                                chunk.curM, curN, chunk.fpDnNum, chunk.fpDstDnStride, nOff, groupPlan.groupCoutOff);
                        }

                        // L0C half ring Set: queued on FIX after the fixpipe that read this half.

                        SetFlag<HardEvent::FIX_M>((resHalf & 1) ? EVT5162_FIX_M_RING1 : EVT5162_FIX_M_RING0);
                        ringPend[resHalf & 1]++;

                        if (dualOutput && !dualUbFlow) {
                            // ---- Dual output: path 1, tile tail shared by the three templates ----

                            dualStartHalf = resHalf;
                            DualOutputTailArgs5162 tailArgs;
                            tailArgs.resHalf = resHalf;
                            tailArgs.halfElems = L1C_HALF_ELEMS;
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
                            tailArgs.hasBias = tiling.hasBias != 0;
                            tailArgs.path0UsesPpb = path0UsesPpb;
                            tailArgs.path1UsesPpb = path1UsesPpb;
                            tailArgs.path1OwnsPpbConfig = path1OwnsPpbConfig;
                            tailArgs.vecQuant1 = vecQuant1;
                            tailArgs.vecRelu1 = vecRelu1;
                            tailArgs.reluMode1 = static_cast<uint8_t>(tiling.reluMode1);
                            tailArgs.resRingId[0] = EVT5162_FIX_M_RING0;
                            tailArgs.resRingId[1] = EVT5162_FIX_M_RING1;
                            RunDualOutputTail5162(copyOut_, compute_, initConvFix_, blockCtx, tiling,
                                                  (ep != nullptr) ? ep->y1 : 0, tailArgs, wholeL1Res1, wholeCl0,
                                                  scale1L1, relu1L1, scale1Fb, relu1Fb, lastASlice, lastBl0, biasBT,
                                                  ringPend, ppbPath0Pend);
                            // Delayed release of the L0B slot of the last step.

                            SetFlag<HardEvent::M_MTE1>(lastBl0Slot ? FL_L0B_RING1 : FL_L0B_RING0);
                        }
                    }
                }
                SetFlag<HardEvent::M_MTE2>(EVT5162_A1_BATCH_FREE);
                a1BatchFreePend = 1;
            }
        }

        // A1 of the last batch: consume the pending free signal.
        if (a1BatchFreePend > 0) {
            WaitFlag<HardEvent::M_MTE2>(EVT5162_A1_BATCH_FREE);
            a1BatchFreePend--;
        }

        // Exit: consume the pending Sets of the L0C half ring (at most one per id).

        if (ringPend[0] > 0) {
            WaitFlag<HardEvent::FIX_M>(EVT5162_FIX_M_RING0);
        }
        if (ringPend[1] > 0) {
            WaitFlag<HardEvent::FIX_M>(EVT5162_FIX_M_RING1);
        }
        // Exit: drain the pending S<FREE> of the L0B half ring.

        WaitFlag<HardEvent::M_MTE1>(FL_L0B_RING0);
        WaitFlag<HardEvent::M_MTE1>(FL_L0B_RING1);
        // Dual output: consume the PPB_PATH0_READY signalled after the last CopyOut 2.
        DualOutputDrainPpbPath0(ppbPath0Pend);

        if (ubFlow.started) {
            // Consume the pending signals and wait for MTE3 to write the last batch.
            UbFlowDrain5162(ubFlow);
        }
        // Consume the PPB_READ_DONE signalled after the ConvFix of the last tile.
        if (ubPpbPend > 0) {
            WaitFlag<HardEvent::M_MTE1>(EVT5162_PPB_READ_DONE);
            ubPpbPend--;
        }
    }
};

} // namespace small_conv_5162_ub

#endif // CUT_K_FULL_PROCESSOR_5162_H
