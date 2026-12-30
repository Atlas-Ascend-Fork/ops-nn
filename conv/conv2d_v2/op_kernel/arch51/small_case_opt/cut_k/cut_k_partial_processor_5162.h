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
 * \file cut_k_partial_processor_5162.h
 * \brief Cut-k template with fmap and weight loaded per step (not fully resident).
 */

#ifndef CUT_K_PARTIAL_PROCESSOR_5162_H
#define CUT_K_PARTIAL_PROCESSOR_5162_H

#include "cut_k_common_5162.h"
#include "../fm_partload/fm_partload_common_5162.h"
#include "../weight_partload/weight_full_load_5162.h"
#include "../fm_partload/fm_band_load_5162.h"
#include "../weight_partload/weight_partload_common_5162.h"

namespace small_conv_5162_cutk {

using namespace AscendC;
using namespace conv;

using small_conv::LoadBL0BlockTool;
using small_conv::LoadWeightBlockTool;
using small_conv_5162::CopyOutTool5162;
using small_conv_5162::LoadBiasBTTool5162;
using small_conv_5162::LoadBL0Tool5162;
using small_conv_5162::SmallTraits5162;
// Helpers shared by the three templates: the dual-output tile tail, its arguments and the PPB gate.
using small_conv_5162::ComputeTool5162;
using small_conv_5162::InitConvFixParamsTool5162;
using small_conv_5162_ub::BT_BYTES_5162;
using small_conv_5162_ub::DualOutputDrainPpbPath0;
using small_conv_5162_ub::DualOutputSignalPpbPath1Ready;
using small_conv_5162_ub::DualOutputTailArgs5162;
using small_conv_5162_ub::DualOutputWaitPpbPath0Ready;
using small_conv_5162_ub::EVT5162_AL1_DONE;
using small_conv_5162_ub::EVT5162_BIAS_L1_DONE;
using small_conv_5162_ub::EVT5162_BL1_DONE;
using small_conv_5162_ub::EVT5162_BL1_SLICE_DONE;
using small_conv_5162_ub::EVT5162_BT_REUSE;
using small_conv_5162_ub::EVT5162_FM_A1_FREE0;
using small_conv_5162_ub::EVT5162_FM_A1_FREE1;
using small_conv_5162_ub::EVT5162_FM_A1_READY0;
using small_conv_5162_ub::EVT5162_FM_A1_READY1;
using small_conv_5162_ub::EVT_CUTK_BL1_FREE;
using small_conv_5162_ub::EVT_CUTK_BL1_READY;
using small_conv_5162_ub::KernelSplitPlan5162;
using small_conv_5162_ub::PPB_BYTES_5162;
using small_conv_5162_ub::PPB_HALF_BYTES_5162;
using small_conv_5162_ub::RunDualOutputTail5162;
// UB flow shared by the templates: the tile tail, the fp16 result type alias and the event ids.
using small_conv_5162::ConsumeWeightSliceAndPrefetchNext5162;
using small_conv_5162::FuseTypeHasAdd;
using small_conv_5162::FuseTypeHasRelu;
using small_conv_5162::GetFuseType;
using small_conv_5162::LoadTileHeadBl0Partial5162;
using small_conv_5162::LoadWeightSliceAsync5162;
using small_conv_5162::LoadWeightSliceSync5162;
using small_conv_5162::PrepareFirstWeightSlice5162;
using small_conv_5162::WeightPartloadPlan5162;
using small_conv_5162_ub::FmPartloadCommon5162;
using small_conv_5162_ub::RunDualOutputUbTail5162;
using small_conv_5162_ub::RunUbPostTail5162;
using small_conv_5162_ub::UbFlowDrain5162;
using small_conv_5162_ub::UbFlowState;
using small_conv_5162_ub::UbFp16T;
using small_conv_5162_ub::UbPostPrelaunchAdd5162;
// Event ids and buffer sizes come from conv2d_small_kernel_traits_ub_5162.h.
using small_conv_5162::EVT5162_BL0_DONE;
using small_conv_5162::EVT5162_M_FIX;
using small_conv_5162_ub::EVT5162_FIX_M;
using small_conv_5162_ub::EVT5162_L0B_FREE;

using small_conv_5162::BT_ALIGN_5162;
using small_conv_5162::L1_SIZE_5162;
using small_conv_5162::L1B_SIZE_5162;
using small_conv_5162::L1C_HALF_ELEMS;
using small_conv_5162::L1C_SIZE_5162;
using small_conv_5162_ub::BiasL1ReservedBytes;
using small_conv_5162_ub::L1_BANK_ALIGN_5162;
using small_conv_5162_ub::L1_BANK_STAGGER_5162;

// Common constants of the arch35 small kernel (GN0 = BLOCK_L0_N = 16).
using small_conv::ChunkPeek;
using small_conv::FmapRange;
using small_conv::GN0;
using small_conv::GroupPlan;
using small_conv::LoadChannelWiseL1FullLoad;
using small_conv::LoadWeightL1Tool;
using small_conv::SetupFmapGmBatchTool;
using small_conv::SetupGmTool;
using small_conv::SpatialChunk;

// A1 double buffer events (M <-> MTE2 pair, id per half; independent of the M <-> MTE1 id space).

template <typename BlockCtx, typename TilingData, typename Scheme, bool EnableUbPost = false>
struct CutKPartialProcessor5162 : public FmPartloadCommon5162<BlockCtx, TilingData, Scheme> {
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
    LoadWeightBlockTool<BlockCtx, TilingData> loadWeightBlock_;
    LoadBL0BlockTool<BlockCtx> loadBl0Block_;
    InitConvFixParamsTool5162<BlockCtx, TilingData> initConvFix_;
    ComputeTool5162<BlockCtx, TilingData> compute_;
    LoadBiasBTTool5162<BlockCtx, TilingData> loadBiasToBt_;
    CopyOutTool5162<BlockCtx, TilingData> copyOut_;

    __aicore__ inline void operator()(const BlockCtx& blockCtx, const TilingData& tiling, GM_ADDR x, GM_ADDR filter,
                                      GM_ADDR bias, GM_ADDR y, const ExtendParams* ep) const
    {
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

        // BT / PPB are loaded once when they fit the physical capacity and reused by nOff, otherwise sliced per tile.
        uint32_t btElemsFull = static_cast<uint32_t>(AlignB(tiling.singleCoreCo * sizeof(L0cT), BT_ALIGN_5162) /
                                                     sizeof(L0cT));
        bool fullBt = hasBias && (static_cast<uint64_t>(btElemsFull) * sizeof(L0cT) <= BT_BYTES_5162);
        // The 2KB PPB is split into halves: scale (PRE_QUANT) and relu (PRE_RELU), 1KB each.
        bool fullPpbScale = vecQuant &&
                            (static_cast<uint64_t>(tiling.singleCoreCo) * sizeof(uint64_t) <= PPB_HALF_BYTES_5162);
        bool fullPpbRelu = vecRelu &&
                           (static_cast<uint64_t>(tiling.singleCoreCo) * sizeof(float) <= PPB_HALF_BYTES_5162);
        // Dual output: both paths use the same PPB position, path 0 is sliced per tile as well.

        if (dualOutput) {
            fullPpbScale = false;
            fullPpbRelu = false;
        }

        // ---- Capacity of each A1 buffer (largest chunk window x cinL1) ----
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
        // Weight slicing plan (nTile / B1 ping-pong / slice layout) comes from the weight_partload template.
        const WeightPartloadPlan5162<BlockCtx, TilingData> weightPlan(blockCtx, tiling);
        const bool& weightPartial = weightPlan.weightPartial;
        const uint32_t& nTile = weightPlan.nTile;
        const uint32_t& weightN1Total = weightPlan.weightN1Total;
        const bool& weightSliceDouble = weightPlan.weightSliceDouble;
        const bool& a1PingPong = weightPlan.a1PingPong;
        const uint32_t& bl1SliceElems = weightPlan.bl1SliceElems;
        const uint32_t& bl1Elems = weightPlan.bl1Elems;

        // ---- Manual address layout (bank aligned as fm_partload, no TPipe) ----

        uint32_t al1TotalBytes = (a1PingPong ? 2U : 1U) * al1BufBytes;
        uint32_t bl1Bytes = static_cast<uint32_t>(bl1Elems * sizeof(WeightT));
        // CO1 alias avoidance: on this chip L0C (CO1) and L1 are a 1:1 alias of the unified pool.

        uint32_t co1HalfElems = static_cast<uint32_t>(AlignB(blockCtx.hoL0 * blockCtx.woL0, small_conv::GN0)) * GN0 *
                                (CeilDiv(nTile, GN0));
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

        uint32_t al1Elems = al1DataElems;
        if (a1PingPong) {
            // Bank alignment: the two A1 blocks are 32KB apart and start at a 32KB boundary + 64B.

            constexpr uint32_t L1_POOL_BYTES_5162 = L1C_SIZE_5162 + L1_SIZE_5162;
            uint32_t stridePad = static_cast<uint32_t>(AlignB(al1BufBytes, L1_BANK_ALIGN_5162)) - al1BufBytes;
            uint32_t al1OffBank = static_cast<uint32_t>(AlignB(al1OffTight, L1_BANK_ALIGN_5162)) + L1_BANK_STAGGER_5162;
            uint32_t offPad = al1OffBank - al1OffTight;
            uint32_t al1EndBank = al1OffBank + 2 * al1BufBytes + stridePad;
            uint32_t bl1OffPad = static_cast<uint32_t>(AlignB(al1EndBank, L1_BANK_ALIGN_5162)) + L1_BANK_STAGGER_5162 -
                                 static_cast<uint32_t>(AlignB(al1EndBank, ADDR_ALIGN_SIZE));
            bool alignOff = (l1EndBytes + stridePad + offPad + bl1OffPad <= L1_POOL_BYTES_5162);
            bool alignStride = alignOff || (l1EndBytes + stridePad <= L1_POOL_BYTES_5162);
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
            // Block distance in elements: the second A1 block starts at the first one + al1Elems.
            al1Elems = (al1BufBytes + (alignStride ? stridePad : 0)) / static_cast<uint32_t>(sizeof(FmapT));
        }

        // Base offsets of B2 (L0B) / CO1 (L0C) / BT / FB (ppbuf) are all 0.
        LocalTensor<WeightT> bl0(TPosition::B2, 0, static_cast<uint32_t>(L1B_SIZE_5162 / sizeof(WeightT)));
        uint32_t bl0HalfElems = static_cast<uint32_t>((L1B_SIZE_5162 / 2) / sizeof(WeightT));
        LocalTensor<L0cT> wholeCl0(TPosition::CO1, 0, static_cast<uint32_t>(L1C_SIZE_5162 / sizeof(L0cT)));
        LocalTensor<OutputT> wholeL1Res(TPosition::CO1, 0, static_cast<uint32_t>(L1C_SIZE_5162 / sizeof(OutputT)));
        // Double buffer: the two A1 blocks occupy the block distance + the valid length of the second block.
        LocalTensor<FmapT> al1Base(TPosition::A1, al1Off,
                                   a1PingPong ? static_cast<uint32_t>(al1Elems + al1DataElems) : al1DataElems);
        LocalTensor<WeightT> bl1(TPosition::B1, bl1Off, bl1Elems);
        uint32_t btElems = fullBt ? btElemsFull :
                                    static_cast<uint32_t>(AlignB(nTile * sizeof(L0cT), BT_ALIGN_5162) / sizeof(L0cT));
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
        // L1 / PPB buffers of path 1: the PPB slice shares its start address with the slice of path 0.

        LocalTensor<uint64_t> scale1L1;
        LocalTensor<float> relu1L1;
        LocalTensor<uint64_t> scale1Fb;
        LocalTensor<float> relu1Fb;
        uint32_t nL0AlignPpb = static_cast<uint32_t>(AlignB(nTile, GN0));
        if (vecQuant1) {
            scale1L1 = LocalTensor<uint64_t>(TPosition::B1, scale1Off, static_cast<uint32_t>(tiling.singleCoreCo));
            scale1Fb = LocalTensor<uint64_t>(TPosition::C2PIPE2GM, 0, nL0AlignPpb);
        }
        if (vecRelu1) {
            relu1L1 = LocalTensor<float>(TPosition::B1, relu1Off, static_cast<uint32_t>(tiling.singleCoreCo));
            // PRE_RELU is relative to the start of PPB memory block1, not a byte offset into block0.
            relu1Fb = LocalTensor<float>(TPosition::C2PIPE2GM, 0, nL0AlignPpb);
        }
        // Result view of path 1: the same CO1 memory as wholeL1Res, interpreted as the output type of path 1.
        LocalTensor<Output1T> wholeL1Res1(TPosition::CO1, 0, static_cast<uint32_t>(L1C_SIZE_5162 / sizeof(Output1T)));
        uint32_t l1ResFactor1 = sizeof(L0cT) / sizeof(Output1T);

        KernelSplitPlan5162<TilingData> splitPlan(tiling);
        const bool kernelSplit = splitPlan.enabled;
        // B2 (L0B) slots and events are decided by bit1 (pbBL0) of tiling.pBufferFlag.

        const bool l0bPingPong = (static_cast<uint32_t>(tiling.pBufferFlag) & 0x02U) != 0;
        const uint32_t maxSplitBl0Elems = splitPlan.khConv * splitPlan.kW * GK0 *
                                          static_cast<uint32_t>(AlignB(nTile, GN0));
        const bool splitSingleSlot = kernelSplit &&
                                     (!l0bPingPong ||
                                      maxSplitBl0Elems > static_cast<uint32_t>(L1B_SIZE_5162 / 2 / sizeof(WeightT)));
        if (splitSingleSlot) {
            bl0HalfElems = static_cast<uint32_t>(L1B_SIZE_5162 / sizeof(WeightT));
        }

        // Scalar quantization / activation (read once); deq = 1.0 without quantization.
        SetFixpipePreQuantFlag(DEQ_SCALAR_ONE);
        InitScalarPostProc(tiling, ep);

        // Entry arm: the two halves of B2 (L0B) ping-pong, events 0 / 1 are the free ring of the halves.

        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        SetFlag<HardEvent::M_MTE2>(EVT5162_FM_A1_FREE0);
        SetFlag<HardEvent::M_MTE2>(EVT5162_FM_A1_FREE1);

        uint32_t l0cResultTurn = 0;
        uint32_t bl0HalfTurn = 0;
        uint32_t al1Block0Buf = 0;
        bool al1Block0Loaded = false;
        bool firstTile = true;
        // A1FullK (cinBlocks == 1): all N tiles of the unit reuse the same A1 block.

        bool a1FullK = (cinBlocks == 1);
        // B2 half: at the tile end (before the M_FIX barrier) the first block of the next N tile is prefetched.

        bool bl0Prefetched = false;
        uint32_t bl0PrefetchedHalf = 0;
        // B1 double buffer ledger for weight slicing: weightSliceTurn increases globally per K step.

        uint32_t weightSliceTurn = 0;
        bool weightSliceReadyPending = false;

        bool biasPpbPrefetched = false;

        // Two-stage pipeline of the L0C result halves: each half keeps a pending count.

        bool l0cHalfPending[2] = {true, true};
        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(1));

        uint32_t ppbPath0Pend = 0;
        // Dual output, UB flow: state carried across tiles (batches done, per-batch plan, pending signals).

        UbFlowState ubFlow;
        bool path0UsesPpb = vecQuant || vecRelu;
        bool path1UsesPpb = dualOutput && (vecQuant1 || vecRelu1);
        bool path1OwnsPpbConfig = dualOutput && !path0UsesPpb && path1UsesPpb;

        constexpr bool dualUbSrcIsPath1 = AscendC::IsSameType<Output1T, half>::value;
        constexpr bool dualUbSupported = EnableUbPost &&
                                         (dualUbSrcIsPath1 ? AscendC::IsSameType<OutputT, int8_t>::value :
                                                             (AscendC::IsSameType<OutputT, half>::value &&
                                                              AscendC::IsSameType<Output1T, int8_t>::value));

        const bool singleUbQuant = EnableUbPost && !dualOutput && AscendC::IsSameType<OutputT, int8_t>::value;

        const bool ubPost = EnableUbPost && FuseTypeHasAdd(GetFuseType(tiling));

        const bool ubSrcIsPath1 = !singleUbQuant && !ubPost && dualUbSrcIsPath1;
        // Quantization mode, relu mode and scale / relu weights of the path (fp16) computed by ConvFix.

        const bool ubVecQuant = ubSrcIsPath1 ? vecQuant1 : vecQuant;
        const bool ubVecRelu = ubSrcIsPath1 ? vecRelu1 : vecRelu;
        const uint8_t ubReluMode = ubSrcIsPath1 ? static_cast<uint8_t>(tiling.reluMode1) :
                                                  static_cast<uint8_t>(tiling.reluMode0);
        const bool ubUsesPpb = ubSrcIsPath1 ? path1UsesPpb : path0UsesPpb;
        LocalTensor<uint64_t>& ubScaleL1 = ubSrcIsPath1 ? scale1L1 : scaleL1;
        LocalTensor<float>& ubReluL1 = ubSrcIsPath1 ? relu1L1 : reluL1;
        if (path1OwnsPpbConfig) {
            initConvFix_.template SetFixPipeConfigFB<L0cT>(false, 0, false, 0);
        }

        for (uint32_t groupIter = 0; groupIter < scheme_.GroupIters(blockCtx); groupIter++) {
            GroupPlan groupPlan = scheme_.GroupAt(blockCtx, tiling, groupIter);
            if (!groupPlan.valid) {
                continue;
            }
            blockCtx.actualCo = groupPlan.actualCo;
            if (blockCtx.actualCo == 0) {
                continue;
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

            // ---- L1 load (weight first; bias / scale / relu before the fmap) ----

            if (!weightPartial) {
                loadWeight_(blockCtx, tiling, filterGm, bl1);
                SetFlag<HardEvent::MTE2_MTE1>(EVT5162_BL1_DONE);
            }
            // bias / scale / relu dependency chain: LoadBiasBT / MOVL1_TP_PPB only wait for these L1 loads.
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

            for (uint32_t batchIdx = 0; batchIdx < blockCtx.singleCoreBatch; batchIdx++) {
                blockCtx.curBatchIdx = blockCtx.batchStart + batchIdx;
                setupFmapGmBatch_(tiling, x, blockCtx.curBatchIdx, groupPlan.groupChanOff, fmapGm);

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
                    // FMatrix and step start 0 of the chunk window (A1 only holds this chunk window).

                    initConvFix_.SetFMatrixWindow(ChunkRange(blockCtx, tiling, chunk, chunkIter, curHo), tiling);
                    initConvFix_.SetChunkStepPos(curHo, curWo, 0, 0, tiling);
                    uint32_t windowElems = chunk.curHi * chunk.curWi;

                    // As in the old 5162 kernel: ReduceK only when loadAL1Flag || !kAL1fullload.

                    for (uint32_t nOff = 0; nOff < blockCtx.actualCo; nOff += nTile) {
                        uint32_t curN = nTile;
                        if (nOff + curN > blockCtx.actualCo) {
                            curN = blockCtx.actualCo - nOff;
                        }
                        bool firstNTile = (nOff == 0);
                        bool lastNTile = (nOff + nTile >= blockCtx.actualCo);
                        bool hasNextN = !lastNTile;
                        ChunkPeek nextChunkPeek;
                        bool hasNextChunk = scheme_.PeekNextWindow(blockCtx, tiling, chunkIter, nextChunkPeek);
                        bool hasNextBatch = (batchIdx + 1 < blockCtx.singleCoreBatch);
                        // Mode B: block0 of the next N tile / chunk / batch is prefetched.
                        bool hasNextUnit = hasNextN || hasNextChunk || hasNextBatch;
                        // ---- A1 (only the load is issued, the wait is deferred to the cin block loop) ----

                        EnsureA1Block0Loaded(tiling, fmapGm, al1Base, al1Block0Buf, al1Elems, cinL1, chunk, a1FullK,
                                             firstNTile, al1Block0Loaded);
                        initConvFix_.SetKernel(tiling, curN);
                        // UB quantization flow (fused_type has quantization, for example conv + swish + AscendQuant).

                        bool dualUbFlow = (tiling.reluMode0 == tiling.reluMode1) &&
                                          (ubPost || ((ep != nullptr && ep->FusedRequantEnabled()) &&
                                                      ((dualOutput && dualUbSupported) || singleUbQuant)));

                        // ---- L0 order: LoadBL0, LoadBiasBT, MOVL1_TP_PPB, then the MTE1_M signal ----

                        uint32_t blk0Iters = 0;
                        uint32_t firstCurK = 0;
                        uint32_t bl0CurHalf = 0;
                        LocalTensor<WeightT> bl0CurTensor;
                        LoadTileHeadBl0Partial5162(loadBl0_, blockCtx, tiling, bl0, bl1, cinL1, cinAlignedFmap, khkw,
                                                   kL0, nOff, curN, bl0HalfElems, firstTile, weightPartial, kernelSplit,
                                                   bl0Prefetched, bl0HalfTurn, bl0PrefetchedHalf, blk0Iters, firstCurK,
                                                   bl0CurHalf, bl0CurTensor);

                        // BT / PPB slice: prefetched at the end of the previous tile, only registers are set here.

                        LocalTensor<L0cT> biasForTile = biasBT;
                        if (firstTile && (hasBias || vecQuant || vecRelu)) {
                            // bias / scale / relu L1 is waited for once here; B2 only waits for the weight.
                            WaitFlag<HardEvent::MTE2_MTE1>(EVT5162_BIAS_L1_DONE);
                        }
                        if (!biasPpbPrefetched) {
                            if (hasBias) {
                                IssueBtCopyForTile(biasL1, biasBT, nOff, curN, blockCtx.actualCo, fullBt, firstTile);
                            }
                            if (dualUbFlow) {
                                // UB flow: only the scale / relu of the fp16 path goes to the PPB.

                                if (ep != nullptr && ubUsesPpb) {
                                    IssuePpbCopiesForTile(ubScaleL1, ubReluL1, nOff, curN, blockCtx.actualCo,
                                                          ubVecQuant, ubVecRelu, false, false, firstTile);
                                }
                            } else if (ep != nullptr && (vecQuant || vecRelu)) {
                                // Dual output: same PPB position, write after CopyOut 2 of the previous tile.

                                if (dualOutput) {
                                    DualOutputWaitPpbPath0Ready(ppbPath0Pend);
                                }
                                IssuePpbCopiesForTile(scaleL1, reluL1, nOff, curN, blockCtx.actualCo, vecQuant, vecRelu,
                                                      fullPpbScale, fullPpbRelu, firstTile);
                            }
                        } else {
                            biasPpbPrefetched = false;
                        }
                        if (hasBias) {
                            biasForTile = fullBt ? biasBT[nOff] : biasBT;
                        }

                        if (dualUbFlow) {
                            // UB flow: address of the fp16-path slice; scale in the first half, relu in the second.

                            if (ubUsesPpb) {
                                ConfigPpbForTile(nOff, curN, ubVecQuant, ubVecRelu, false, false);
                            } else {
                                initConvFix_.template SetFixPipeConfigFB<L0cT>(false, 0, false, 0);
                            }
                        } else if (ep != nullptr && (vecQuant || vecRelu)) {
                            ConfigPpbForTile(nOff, curN, vecQuant, vecRelu, fullPpbScale, fullPpbRelu);
                        } else if (!path1OwnsPpbConfig) {
                            // Only path 1 uses the PPB: the configuration is written by path 1 at the tile tail.
                            initConvFix_.template SetFixPipeConfigFB<L0cT>(false, 0, false, 0);
                        }
                        if (!kernelSplit) {
                            SetFlag<HardEvent::MTE1_M>(static_cast<event_t>(bl0CurHalf));
                        }

                        bool singleKWhole = (cinBlocks == 1) && (blk0Iters == 1) && !kernelSplit;

                        // Dual output: operands of the last step, for the path-1 tail of the tile.

                        LocalTensor<FmapT> lastASlice;
                        LocalTensor<WeightT> lastBl0;
                        uint16_t lastCin = 0;
                        uint32_t lastL0bHalf = 0;
                        uint32_t lastAl1Buf = 0;
                        bool a1FreeDeferred = false;

                        // ---- cin block double buffer main loop (two A1 blocks ping-pong) ----
                        for (uint32_t kl1 = 0; kl1 < cinBlocks; kl1++) {
                            // With pbAL1 off there is only one A1 block, every cin block lands in buffer 0.
                            uint32_t al1CurBuf = a1PingPong ? ((al1Block0Buf + kl1) & 1u) : 0u;
                            uint32_t blockCinStart = kl1 * cinL1;
                            uint32_t curCinAligned = cinAlignedFmap - blockCinStart;
                            if (curCinAligned > cinL1) {
                                curCinAligned = cinL1;
                            }

                            // Single buffer mode B: block0 loads at the tile head, the next block waits.

                            ReloadSingleBufferA1Block(tiling, fmapGm, al1Base, al1Elems, cinL1, kl1, a1FullK,
                                                      a1PingPong, chunk);
                            // A1 ready wait: mode A consumes READY only once, at the first tile of a unit.

                            if (!a1FullK || firstNTile) {
                                WaitFlag<HardEvent::MTE2_M>(A1ReadyEv(al1CurBuf));
                            }
                            // conv + add UB post-processing: mode B prelaunches the addend before the last block.

                            if (!a1FullK && kl1 == cinBlocks - 1 && dualUbFlow && ubPost) {
                                PrelaunchUbPostAdd(blockCtx, tiling, ep, ubFlow, chunk.outOff, chunk.fpMSize,
                                                   chunk.fpDnNum, chunk.fpDstDnStride, curN, nOff,
                                                   groupPlan.groupCoutOff);
                            }
                            // Weight slice double buffer: the first slice is synchronized if not prefetched.

                            PrepareFirstWeightSlice5162<EVT_CUTK_BL1_FREE, EVT_CUTK_BL1_READY>(
                                loadWeightBlock_, blockCtx, tiling, filterGm, bl1, weightSliceDouble,
                                weightSliceReadyPending, weightSliceTurn, bl1SliceElems, curCinAligned, khkw, kL0,
                                blockCinStart, nOff, curN, weightN1Total);
                            PrefetchNextA1BlockAfterStep(blockCtx, tiling, x, fmapGm, al1Base, al1Block0Buf, kl1,
                                                         cinBlocks, al1Elems, cinL1, chunk, nextChunkPeek, hasNextN,
                                                         hasNextChunk, hasNextBatch, hasNextUnit, batchIdx,
                                                         groupPlan.groupChanOff, a1FullK, a1PingPong);
                            uint32_t kExtent = curCinAligned * khkw;
                            uint32_t kIters = static_cast<uint32_t>(CeilDiv(kExtent, kL0));
                            for (uint32_t kl0 = 0; kl0 < kIters; kl0++) {
                                uint32_t kOffInner = kl0 * kL0;
                                uint32_t curKAL0 = kExtent - kOffInner;
                                if (curKAL0 > kL0) {
                                    curKAL0 = kL0;
                                }
                                uint32_t curK = static_cast<uint32_t>(AlignB(curKAL0, GK0));
                                bool isLast = (kl1 == cinBlocks - 1) && (kl0 == kIters - 1);
                                bool firstK = (kl1 == 0) && (kl0 == 0);
                                uint32_t processCin = curKAL0 / khkw;
                                if (isLast && processCin > 0) {
                                    uint32_t modValue = static_cast<uint32_t>(tiling.orgCi) % processCin;
                                    if (modValue > 0) {
                                        processCin = modValue;
                                    }
                                }

                                // B2 halves ping-pong: the first block was loaded at the tile head or prefetched.

                                ConsumeWeightSliceAndPrefetchNext5162<EVT_CUTK_BL1_FREE, EVT_CUTK_BL1_READY>(
                                    loadWeightBlock_, blockCtx, tiling, filterGm, bl1, weightPartial, weightSliceDouble,
                                    weightSliceReadyPending, weightSliceTurn, bl1SliceElems, weightN1Total, kL0, kl0,
                                    kIters, kExtent, curK, kOffInner, kl1, cinBlocks, cinAlignedFmap, cinL1, khkw,
                                    blockCinStart, nOff, curN, nTile, hasNextN, hasNextChunk, hasNextBatch);
                                for (uint32_t khIdx = 0; khIdx < splitPlan.chunkCount; ++khIdx) {
                                    const bool isTailChunk = isLast && (khIdx + 1 == splitPlan.chunkCount);
                                    const bool firstAccum = firstK && (khIdx == 0);
                                    LocalTensor<WeightT> bl0StepHalf;
                                    uint32_t bl0UsedHalf;
                                    if (!kernelSplit && firstK) {
                                        bl0UsedHalf = bl0CurHalf;
                                        bl0StepHalf = bl0[bl0CurHalf * bl0HalfElems];
                                    } else {
                                        // Single slot: the address is always the start of the whole L0B.

                                        bl0UsedHalf = splitSingleSlot ? 0u : (bl0HalfTurn & 1u);
                                        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(bl0UsedHalf));
                                        bl0StepHalf = bl0[bl0UsedHalf * bl0HalfElems];
                                        if (kernelSplit) {
                                            uint32_t chunkK = splitPlan.WeightKElems(khIdx, GK0);
                                            if (weightPartial) {
                                                // B1 is the compact K step slice of the current N tile.
                                                uint32_t kOffSlice = splitPlan.WeightKOff(khIdx, GK0);
                                                uint32_t n1TileCur = static_cast<uint32_t>(CeilDiv(curN, GN0));
                                                if (weightSliceDouble) {
                                                    LocalTensor<WeightT>
                                                        sliceCur = bl1[(weightSliceTurn & 1u) * bl1SliceElems];
                                                    loadBl0Block_(bl0StepHalf, sliceCur, kOffSlice, chunkK, n1TileCur);
                                                } else {
                                                    loadBl0Block_(bl0StepHalf, bl1, kOffSlice, chunkK, n1TileCur);
                                                }
                                            } else {
                                                uint32_t kOffGlobal = blockCinStart * khkw + kOffInner +
                                                                      splitPlan.WeightKOff(khIdx, GK0);
                                                loadBl0_(blockCtx, bl0StepHalf, bl1, kOffGlobal, chunkK, nOff, curN);
                                            }
                                        } else {
                                            uint32_t kOffGlobal = blockCinStart * khkw + kOffInner;
                                            loadBl0_(blockCtx, bl0StepHalf, bl1, kOffGlobal, curK, nOff, curN);
                                        }
                                        SetFlag<HardEvent::MTE1_M>(static_cast<event_t>(bl0UsedHalf));
                                        bl0HalfTurn++;
                                    }
                                    if (kernelSplit) {
                                        uint32_t currentKh = splitPlan.ChunkKh(khIdx);
                                        initConvFix_.SetKernel(tiling, curN, currentKh);
                                        initConvFix_.SetChunkStepPos(curHo, curWo, 0, 0, tiling,
                                                                     splitPlan.RowStart(khIdx));
                                    }
                                    // L0C accumulates in int32, the stride factor uses the int32 / half L1C_STRIDE.

                                    initConvFix_.SetL0CStridePara(curHo, curWo, isTailChunk);

                                    ConvFixBitModeParams convFixParams = compute_.MakeParams(hasBias, firstAccum,
                                                                                             singleKWhole);
                                    convFixParams.SetCin(static_cast<uint16_t>(processCin));
                                    if (isTailChunk) {
                                        compute_.template SetTailPostProc<OutputT>(
                                            convFixParams, vecQuant, static_cast<uint8_t>(tiling.reluMode0),
                                            static_cast<uint8_t>(tiling.actType));
                                    }

                                    // Delayed wait: first the B2 (+BT/PPB) barrier, then the L0C half pending.
                                    WaitFlag<HardEvent::MTE1_M>(static_cast<event_t>(bl0UsedHalf));
                                    uint32_t aOff = (kOffInner / khkw) * windowElems;
                                    uint32_t resultHalf = l0cResultTurn & 1u;
                                    // Before writing this half: wait for its fixpipe if one is still pending.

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
                                    if (!isTailChunk) {
                                        if (firstAccum) {
                                            if (hasBias) {
                                                compute_.ConvFixAccum(cl0Dst, aSlice, bl0StepHalf, biasForTile,
                                                                      convFixParams);
                                            } else {
                                                // Without bias the first step must zero L0C, not read the other half.
                                                compute_.ConvFixZeroInit(cl0Dst, aSlice, bl0StepHalf, convFixParams);
                                            }
                                        } else {
                                            compute_.ConvFixAccum(cl0Dst, aSlice, bl0StepHalf, cl0Src, convFixParams);
                                        }
                                    } else if (dualUbFlow) {
                                        // Last step, UB flow: the result tail block is the fp16 path.

                                        compute_.template SetTailPostProc<UbFp16T>(
                                            convFixParams, ubVecQuant, ubReluMode,
                                            ubSrcIsPath1 ? 0 : static_cast<uint8_t>(tiling.actType));

                                        LocalTensor<UbFp16T> ubResDst(TPosition::CO1, resultHalfOff * sizeof(L0cT),
                                                                      co1HalfElems);
                                        if (singleKWhole) {
                                            compute_.template ConvFixSingleFor<UbFp16T>(
                                                ubResDst, aSlice, bl0StepHalf, biasForTile, hasBias, convFixParams);
                                        } else {
                                            compute_.template ConvFixFinalFor<UbFp16T>(ubResDst, aSlice, bl0StepHalf,
                                                                                       cl0Src, convFixParams);
                                        }
                                    } else {
                                        if (singleKWhole) {
                                            compute_.ConvFixSingle(resDst, aSlice, bl0StepHalf, biasForTile, hasBias,
                                                                   convFixParams);
                                        } else {
                                            compute_.ConvFixFinal(resDst, aSlice, bl0StepHalf, cl0Src, convFixParams);
                                        }
                                    }
                                    if (isTailChunk) {
                                        lastASlice = aSlice;
                                        lastBl0 = bl0StepHalf;
                                        lastCin = static_cast<uint16_t>(processCin);
                                    }
                                    l0cResultTurn++;
                                    // Dual output: the last-step L0B is read by path 1, released at the tile tail.

                                    if (dualOutput && !dualUbFlow && isTailChunk) {
                                        lastL0bHalf = bl0UsedHalf;
                                    } else {
                                        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(bl0UsedHalf));
                                    }
                                }
                                if (weightSliceDouble) {
                                    weightSliceTurn++;
                                }
                            }
                            // Release of the A1 half of this cin block (consumed by ConvFix on M).

                            ReleaseA1BlockAfterStep(a1FullK, dualOutput, dualUbFlow, kl1, cinBlocks, al1CurBuf,
                                                    lastAl1Buf, a1FreeDeferred);
                        }

                        // A1 buffer advance: mode B rotates block0 per tile, mode A flips at the end of a unit.

                        AdvanceA1BufferAfterTile(a1FullK, lastNTile, dualOutput, dualUbFlow, a1PingPong, cinBlocks,
                                                 al1Block0Buf, al1Block0Loaded, lastAl1Buf, a1FreeDeferred);

                        // Before the M_FIX barrier at the tile end: prefetch the B2 of the next N tile.

                        if (hasNextN && !kernelSplit) {
                            bl0PrefetchedHalf = bl0HalfTurn & 1u;
                            WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(bl0PrefetchedHalf));
                            uint32_t nextNOff = nOff + nTile;
                            uint32_t nextCurN = nTile;
                            if (nextNOff + nextCurN > blockCtx.actualCo) {
                                nextCurN = blockCtx.actualCo - nextNOff;
                            }
                            LocalTensor<WeightT> bl0PrefetchTensor = bl0[bl0PrefetchedHalf * bl0HalfElems];
                            loadBl0_(blockCtx, bl0PrefetchTensor, bl1, 0, firstCurK, nextNOff, nextCurN);
                            bl0HalfTurn++;
                            bl0Prefetched = true;
                            // BT / PPB slice of the next tile (same window) is issued early after the BT_REUSE drain.

                            if (!dualOutput &&
                                ((hasBias && !fullBt) ||
                                 (ep != nullptr && ((vecQuant && !fullPpbScale) || (vecRelu && !fullPpbRelu))))) {
                                if (hasBias) {
                                    IssueBtCopyForTile(biasL1, biasBT, nextNOff, nextCurN, blockCtx.actualCo, fullBt,
                                                       false);
                                }
                                if (ep != nullptr && (vecQuant || vecRelu)) {
                                    IssuePpbCopiesForTile(scaleL1, reluL1, nextNOff, nextCurN, blockCtx.actualCo,
                                                          vecQuant, vecRelu, fullPpbScale, fullPpbRelu, false);
                                }
                                biasPpbPrefetched = true;
                            }
                        }

                        // M_FIX barrier (CopyOut needs the tail ConvFix), placed after the B2 prefetch.

                        SetFlag<HardEvent::M_FIX>(EVT5162_M_FIX);
                        WaitFlag<HardEvent::M_FIX>(EVT5162_M_FIX);

                        uint32_t resHalf = (l0cResultTurn & 1u) ^ 1u;
                        if (dualUbFlow) {
                            LocalTensor<UbFp16T> ubResHalf(TPosition::CO1, resHalf * co1HalfElems * sizeof(L0cT),
                                                           co1HalfElems);
                            if (ubPost) {
                                GM_ADDR addAddr = (ep != nullptr) ? ep->FusedV2().x2 : nullptr;
                                if constexpr (AscendC::IsSameType<OutputT, int8_t>::value) {
                                    RunUbPostTail5162<false>(blockCtx, tiling, ep, addAddr, y, 0, ubResHalf, ubFlow,
                                                             chunk.outOff, chunk.fpMSize, chunk.fpDnNum,
                                                             chunk.fpDstDnStride, chunk.curM, curN, nOff,
                                                             groupPlan.groupCoutOff);
                                } else {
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
                            DualOutputSignalPpbPath1Ready(path1UsesPpb);

                            // ---- CopyOut ----

                            copyOut_.template DoCopyOut<OutputT, L0cT>(
                                blockCtx, tiling, y, wholeL1Res, resHalf, co1HalfElems, chunk.outOff, chunk.fpMSize,
                                chunk.curM, curN, chunk.fpDnNum, chunk.fpDstDnStride, nOff, groupPlan.groupCoutOff);
                        }
                        // Half done signal: on the FIX pipeline, raised after the fixpipe that read this half.

                        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(resHalf));
                        if (resHalf == 0) {
                            l0cHalfPending[0] = true;
                        } else {
                            l0cHalfPending[1] = true;
                        }
                        if (dualOutput && !dualUbFlow) {
                            // ---- Dual output: path 1, tile tail shared by the three templates ----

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
                            RunDualOutputTail5162(copyOut_, compute_, initConvFix_, blockCtx, tiling,
                                                  (ep != nullptr) ? ep->y1 : 0, tailArgs, wholeL1Res1, wholeCl0,
                                                  scale1L1, relu1L1, scale1Fb, relu1Fb, lastASlice, lastBl0,
                                                  biasForTile, ringPend, ppbPath0Pend);
                            l0cHalfPending[0] = (ringPend[0] > 0);
                            l0cHalfPending[1] = (ringPend[1] > 0);
                            // Deferred release signals: the last-step L0B and the A1 buffer of the last cin block.

                            SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(lastL0bHalf));
                            if (a1FreeDeferred) {
                                SetFlag<HardEvent::M_MTE2>(A1FreeEv(lastAl1Buf));
                            }
                        }
                        firstTile = false;
                    }
                    // Mode A: the A1 block of the next unit is prefetched after the last tile of this unit.

                    PrefetchNextUnitA1AfterTiles(blockCtx, tiling, x, fmapGm, al1Base, al1Elems, cinL1, chunkIter,
                                                 batchIdx, groupPlan.groupChanOff, al1Block0Buf, a1FullK,
                                                 al1Block0Loaded);
                }
            }
        }

        // B2 event drain (pairs with the entry prime); the cut kernel uses only id0.

        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        // A1 double buffer drain (pairs with the entry prime).
        WaitFlag<HardEvent::M_MTE2>(EVT5162_FM_A1_FREE0);
        WaitFlag<HardEvent::M_MTE2>(EVT5162_FM_A1_FREE1);
        if (l0cHalfPending[0]) {
            WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
        }
        if (l0cHalfPending[1]) {
            WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(1));
        }

        DualOutputDrainPpbPath0(ppbPath0Pend);

        if (ubFlow.started) {
            UbFlowDrain5162(ubFlow);
        }
    }
};

} // namespace small_conv_5162_cutk

#endif // CUT_K_PARTIAL_PROCESSOR_5162_H
