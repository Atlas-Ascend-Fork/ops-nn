/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Whole-weight-resident (full-load) L1/L0B loading and next-tile prefetch used by the cut-k full processor.
// The full weight group is loaded once into B1; each tile loads the whole L0B batch or prefetches the next tile.
#ifndef WEIGHT_FULL_LOAD_5162_H
#define WEIGHT_FULL_LOAD_5162_H

#include "../conv2d_small_kernel_traits_ub_5162.h"

namespace small_conv_5162_ub {
using namespace small_conv_5162;
using small_conv::LoadChannelWiseL1FullLoad;

// Load the whole weight (B1) and the channel-wise bias / scale / relu parameters of one group into L1.
template <typename BlockCtx, typename TilingData>
__aicore__ inline void LoadFullWeightGroup5162(
    const small_conv::LoadWeightL1Tool<BlockCtx, TilingData>& loadWeight, const BlockCtx& blockCtx,
    const TilingData& tiling, GlobalTensor<typename BlockCtx::WeightT>& filterGm,
    LocalTensor<typename BlockCtx::WeightT>& bl1, LocalTensor<typename BlockCtx::BiasT>& biasL1,
    LocalTensor<uint64_t>& scaleL1, LocalTensor<float>& reluL1, LocalTensor<uint64_t>& scale1L1,
    LocalTensor<float>& relu1L1, GlobalTensor<typename BlockCtx::BiasT>& biasGm, GlobalTensor<uint64_t>& scale0Gm,
    GlobalTensor<uint64_t>& scale1Gm, GlobalTensor<float>& reluWeight0Gm, GlobalTensor<float>& reluWeight1Gm,
    bool vecQuant, bool vecRelu, bool vecQuant1, bool vecRelu1)
{
    using BiasT = typename BlockCtx::BiasT;
    loadWeight(blockCtx, tiling, filterGm, bl1);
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
}

// Whole L0B batch load at tile head: wait for the BL0 slot ring and the BL1 segment, then load all K of the tile.
// In kernel-split mode only the BL1 segment is waited; the L0B rows are loaded per khConv group by the caller.
template <typename BlockCtx, typename TilingData>
__aicore__ inline void LoadWholeTileBl0_5162(const LoadBL0Tool5162<BlockCtx>& loadBl0, const BlockCtx& blockCtx,
                                             const TilingData& tiling, bool kernelSplit, bool l0bSingleSlot,
                                             bool singleKWhole, uint32_t kTotalCur, uint32_t kL0Chunk, uint32_t nOff,
                                             uint32_t curN, uint32_t bl0HalfElems,
                                             LocalTensor<typename BlockCtx::WeightT>& wholeBl0,
                                             LocalTensor<typename BlockCtx::WeightT>& bl1, uint32_t& bl0Slot,
                                             LocalTensor<typename BlockCtx::WeightT>& bl0, bool& bl1Waited,
                                             uint32_t& bl0HalfTurn)
{
    using WeightT = typename BlockCtx::WeightT;
    using L0cT = typename BlockCtx::L0cT;
    using BiasT = typename BlockCtx::BiasT;
    bl0Slot = l0bSingleSlot ? 0 : (bl0HalfTurn & 1u);
    if (!kernelSplit) {
        WaitFlag<HardEvent::M_MTE1>(bl0Slot ? FL_L0B_RING1 : FL_L0B_RING0);
        if (!bl1Waited) {
            WaitFlag<HardEvent::MTE2_MTE1>(FL_BL1_L1_DONE);
            bl1Waited = true;
        }
        bl0 = wholeBl0[bl0Slot * bl0HalfElems];
        uint32_t bl0CurK0 = kL0Chunk;
        if (singleKWhole) {
            bl0CurK0 = static_cast<uint32_t>(AlignB(kTotalCur, BlockCtx::GK0));
        }
        loadBl0(blockCtx, bl0, bl1, 0, bl0CurK0, nOff, curN);
        bl0HalfTurn++;
    } else if (!bl1Waited) {
        // Cut kernel: the whole K does not fit into L0B, loaded per khConv row group.

        WaitFlag<HardEvent::MTE2_MTE1>(FL_BL1_L1_DONE);
        bl1Waited = true;
    }
}

// Prefetch the whole L0B batch, bias BT slice and channel-wise PPB slices of the next N tile before the tile end.
template <typename BlockCtx, typename TilingData>
__aicore__ inline void PrefetchNextTileWholeBl0_5162(
    const LoadBL0Tool5162<BlockCtx>& loadBl0, const LoadBiasBTTool5162<BlockCtx, TilingData>& loadBiasToBt,
    const InitConvFixParamsTool5162<BlockCtx, TilingData>& initConvFix, const BlockCtx& blockCtx,
    const TilingData& tiling, uint32_t nOff, LocalTensor<typename BlockCtx::WeightT>& wholeBl0,
    LocalTensor<typename BlockCtx::WeightT>& bl1, LocalTensor<typename BlockCtx::L0cT>& wholeBT,
    LocalTensor<typename BlockCtx::BiasT>& biasL1, LocalTensor<uint64_t>& scaleL1, LocalTensor<float>& reluL1,
    LocalTensor<uint64_t>& scaleFb, LocalTensor<float>& reluFb, bool vecQuant, bool vecRelu, uint32_t nL0AlignScale,
    uint32_t nL0AlignRelu, uint32_t kL0Chunk, uint32_t kTotalCur, bool singleKWhole, uint32_t l0bSingleSlot,
    uint32_t bl0HalfElems, uint32_t btHalfElems, uint32_t btPp, uint32_t& bl0HalfTurn, bool& bl0Prefetched,
    uint32_t& bl0PrefetchedHalf)
{
    using WeightT = typename BlockCtx::WeightT;
    using L0cT = typename BlockCtx::L0cT;
    uint32_t nextNOff = nOff + tiling.nL0;
    uint32_t nextCurN = tiling.nL0;
    if (nextNOff + nextCurN > blockCtx.actualCo) {
        nextCurN = blockCtx.actualCo - nextNOff;
    }
    bl0PrefetchedHalf = l0bSingleSlot ? 0 : (bl0HalfTurn & 1u);
    WaitFlag<HardEvent::M_MTE1>(bl0PrefetchedHalf ? FL_L0B_RING1 : FL_L0B_RING0);
    uint32_t nextCurK0 = kL0Chunk;
    if (singleKWhole) {
        nextCurK0 = static_cast<uint32_t>(AlignB(kTotalCur, BlockCtx::GK0));
    }
    LocalTensor<WeightT> bl0PrefetchTensor = wholeBl0[bl0PrefetchedHalf * bl0HalfElems];
    loadBl0(blockCtx, bl0PrefetchTensor, bl1, 0, nextCurK0, nextNOff, nextCurN);
    bl0HalfTurn++;
    if (tiling.hasBias) {
        LocalTensor<L0cT> nextBt = wholeBT[(btPp & 1) * btHalfElems];
        loadBiasToBt(nextBt, biasL1, nextNOff, nextCurN);
    }
    if (vecQuant) {
        LocalTensor<uint64_t> nextScaleFbDst = scaleFb[(btPp & 1) * (nL0AlignScale / sizeof(uint64_t))];
        LocalTensor<uint64_t> nextScaleL1Src = scaleL1[nextNOff];
        initConvFix.template LoadChannelWiseFB<uint64_t>(nextScaleFbDst, nextScaleL1Src, nextCurN,
                                                         PostProcBufBlockMode::PRE_QUANT);
    }
    if (vecRelu) {
        LocalTensor<float> nextReluFbDst = reluFb[(btPp & 1) * (nL0AlignRelu / sizeof(float))];
        LocalTensor<float> nextReluL1Src = reluL1[nextNOff];
        initConvFix.template LoadChannelWiseFB<float>(nextReluFbDst, nextReluL1Src, nextCurN,
                                                      PostProcBufBlockMode::PRE_RELU);
    }
    if (vecQuant || vecRelu) {
        SetFlag<HardEvent::MTE1_FIX>((btPp & 1U) ? EVT5162_FIX_M_RING1 : EVT5162_FIX_M_RING0);
    }
    bl0Prefetched = true;
}

} // namespace small_conv_5162_ub

#endif // WEIGHT_FULL_LOAD_5162_H
