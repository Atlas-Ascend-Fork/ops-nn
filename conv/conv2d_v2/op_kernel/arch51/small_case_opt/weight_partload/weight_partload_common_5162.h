/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Weight-partload slice helpers of this chip shared by the weight_partload templates and the cut-k partial processor:
// the tiling-derived slice plan and the B1 (L1 weight) slice load with its MTE1/MTE2 free/ready handshake.
#ifndef WEIGHT_PARTLOAD_COMMON_5162_H
#define WEIGHT_PARTLOAD_COMMON_5162_H

#include "../conv2d_small_kernel_tile_ops_5162.h"
#include "../conv2d_small_kernel_traits_ub_5162.h"

namespace small_conv_5162 {
using small_conv::GN0;
using small_conv::LoadWeightBlockTool;

// Tiling-derived weight slicing plan of the partial (weight not fully resident) path.
template <typename BlockCtx, typename TilingData>
struct WeightPartloadPlan5162 {
    bool weightPartial = false;
    uint32_t nTile = 0;
    uint32_t weightMaxNTiles = 0;
    uint32_t weightN1Total = 0;
    bool b1PingPong = false;
    bool weightSliceDouble = false;
    bool a1PingPong = false;
    uint32_t bl1SliceElems = 0;
    uint32_t bl1Elems = 0;

    __aicore__ inline WeightPartloadPlan5162(const BlockCtx& blockCtx, const TilingData& tiling)
    {
        // Weight not fully loaded: B1 only keeps one K step weight slice of the current N tile.
        weightPartial = (static_cast<uint64_t>(tiling.kBL1) < blockCtx.kTotalFmap) ||
                        (static_cast<uint64_t>(tiling.nBL1) < static_cast<uint64_t>(AlignB(tiling.singleCoreCo, GN0)));
        // N-direction tile step: with weight slicing it is min(nL0, nBL1), as in weight_partload.
        nTile = weightPartial ? static_cast<uint32_t>(tiling.nL0 < tiling.nBL1 ? tiling.nL0 : tiling.nBL1) :
                                static_cast<uint32_t>(tiling.nL0);
        weightMaxNTiles = static_cast<uint32_t>(CeilDiv(nTile, GN0));
        // The N1 span of the FZ weight GM is the output channel count of the whole feature map, not of this core.
        weightN1Total = static_cast<uint32_t>(AlignB(blockCtx.groupCoutStep, GN0) / GN0);
        // B1 (L1) ping-pong: pBufferFlag bit4 = pbBL1.
        b1PingPong = (static_cast<uint32_t>(tiling.pBufferFlag) & 0x10U) != 0;
        weightSliceDouble = weightPartial && b1PingPong;
        // A1 (L1 fmap) ping-pong: pBufferFlag bit3 = pbAL1.
        a1PingPong = (static_cast<uint32_t>(tiling.pBufferFlag) & 0x08U) != 0;
        bl1SliceElems = static_cast<uint32_t>(tiling.kL0) * weightMaxNTiles * GN0;
        bl1Elems = weightPartial ? ((weightSliceDouble ? 2U : 1U) * bl1SliceElems) :
                                   (blockCtx.k1Total * blockCtx.n1PerCore * GN0 * BlockCtx::GK0);
    }
};

// Issue one GM -> L1 weight slice load after waiting for the previous reader to release the slice, then signal
// MTE2 -> MTE1 ready. The caller owns the matching READY wait.
template <event_t EV_FREE, event_t EV_READY, typename BlockCtx, typename TilingData>
__aicore__ inline void LoadWeightSliceAsync5162(const LoadWeightBlockTool<BlockCtx, TilingData>& loadWeightBlock,
                                                const BlockCtx& blockCtx, const TilingData& tiling,
                                                const GlobalTensor<typename BlockCtx::WeightT>& filterGm,
                                                LocalTensor<typename BlockCtx::WeightT>& dst, uint32_t kOff,
                                                uint32_t curK, uint32_t nOff, uint32_t n1TileCur, uint32_t n1Total)
{
    SetFlag<HardEvent::MTE1_MTE2>(EV_FREE);
    WaitFlag<HardEvent::MTE1_MTE2>(EV_FREE);
    loadWeightBlock(blockCtx, tiling, filterGm, dst, kOff, curK, nOff, n1TileCur, n1Total);
    SetFlag<HardEvent::MTE2_MTE1>(EV_READY);
}

// Synchronous single-slot variant: same load handshake followed by the READY wait.
template <event_t EV_FREE, event_t EV_READY, typename BlockCtx, typename TilingData>
__aicore__ inline void LoadWeightSliceSync5162(const LoadWeightBlockTool<BlockCtx, TilingData>& loadWeightBlock,
                                               const BlockCtx& blockCtx, const TilingData& tiling,
                                               const GlobalTensor<typename BlockCtx::WeightT>& filterGm,
                                               LocalTensor<typename BlockCtx::WeightT>& dst, uint32_t kOff,
                                               uint32_t curK, uint32_t nOff, uint32_t n1TileCur, uint32_t n1Total)
{
    LoadWeightSliceAsync5162<EV_FREE, EV_READY>(loadWeightBlock, blockCtx, tiling, filterGm, dst, kOff, curK, nOff,
                                                n1TileCur, n1Total);
    WaitFlag<HardEvent::MTE2_MTE1>(EV_READY);
}

// Prepare the first B1 weight slice of a tile when double buffering is enabled and it was not prefetched.
template <event_t EV_FREE, event_t EV_READY, typename BlockCtx, typename TilingData>
__aicore__ inline void PrepareFirstWeightSlice5162(const LoadWeightBlockTool<BlockCtx, TilingData>& loadWeightBlock,
                                                   const BlockCtx& blockCtx, const TilingData& tiling,
                                                   const GlobalTensor<typename BlockCtx::WeightT>& filterGm,
                                                   LocalTensor<typename BlockCtx::WeightT>& bl1, bool weightSliceDouble,
                                                   bool& weightSliceReadyPending, uint32_t weightSliceTurn,
                                                   uint32_t bl1SliceElems, uint32_t curCinAligned, uint32_t khkw,
                                                   uint32_t kL0, uint32_t blockCinStart, uint32_t nOff, uint32_t curN,
                                                   uint32_t weightN1Total)
{
    if (weightSliceDouble && !weightSliceReadyPending) {
        uint32_t sliceFirstKAL0 = kL0;
        uint32_t sliceFirstExtent = curCinAligned * khkw;
        if (sliceFirstExtent < sliceFirstKAL0) {
            sliceFirstKAL0 = sliceFirstExtent;
        }
        uint32_t sliceFirstK = static_cast<uint32_t>(AlignB(sliceFirstKAL0, BlockCtx::GK0));
        LocalTensor<typename BlockCtx::WeightT> sliceCur = bl1[(weightSliceTurn & 1u) * bl1SliceElems];
        uint32_t n1TileCur = static_cast<uint32_t>(CeilDiv(curN, GN0));
        // As in weight_partload: the FREE pair protects B1 from early overwrite.

        LoadWeightSliceAsync5162<EV_FREE, EV_READY>(loadWeightBlock, blockCtx, tiling, filterGm, sliceCur,
                                                    blockCinStart * khkw, sliceFirstK, nOff, n1TileCur, weightN1Total);
        weightSliceReadyPending = true;
    }
}

// Wait for the ready weight slice of this K step and prefetch the next slice into the other B1 half (double buffer),
// or synchronously load the single-slot slice when pbBL1 is off. Also handles the next K step, cin block and tile.
template <event_t EV_FREE, event_t EV_READY, typename BlockCtx, typename TilingData>
__aicore__ inline void ConsumeWeightSliceAndPrefetchNext5162(
    const LoadWeightBlockTool<BlockCtx, TilingData>& loadWeightBlock, const BlockCtx& blockCtx,
    const TilingData& tiling, const GlobalTensor<typename BlockCtx::WeightT>& filterGm,
    LocalTensor<typename BlockCtx::WeightT>& bl1, bool weightPartial, bool weightSliceDouble,
    bool& weightSliceReadyPending, uint32_t weightSliceTurn, uint32_t bl1SliceElems, uint32_t weightN1Total,
    uint32_t kL0, uint32_t kl0, uint32_t kIters, uint32_t kExtent, uint32_t curK, uint32_t kOffInner, uint32_t kl1,
    uint32_t cinBlocks, uint32_t cinAlignedFmap, uint32_t cinL1, uint32_t khkw, uint32_t blockCinStart, uint32_t nOff,
    uint32_t curN, uint32_t nTile, bool hasNextN, bool hasNextChunk, bool hasNextBatch)
{
    if (weightSliceDouble) {
        // The K step slice is ready (READY signalled by the sync or the previous prefetch).

        WaitFlag<HardEvent::MTE2_MTE1>(EV_READY);
        weightSliceReadyPending = false;

        bool hasNextWeightSlice = false;
        uint32_t nextSliceKOff = 0;
        uint32_t nextSliceCurK = kL0;
        uint32_t nextSliceNOff = nOff;
        uint32_t nextSliceCurN = curN;
        if (kl0 + 1 < kIters) {
            uint32_t nextOffInner = (kl0 + 1) * kL0;
            uint32_t nextKAL0 = kExtent - nextOffInner;
            if (nextKAL0 > kL0) {
                nextKAL0 = kL0;
            }
            nextSliceCurK = static_cast<uint32_t>(AlignB(nextKAL0, BlockCtx::GK0));
            nextSliceKOff = blockCinStart * khkw + nextOffInner;
            hasNextWeightSlice = true;
        } else if (kl1 + 1 < cinBlocks) {
            uint32_t nextBlockStart = (kl1 + 1) * cinL1;
            uint32_t nextCinAligned = cinAlignedFmap - nextBlockStart;
            if (nextCinAligned > cinL1) {
                nextCinAligned = cinL1;
            }
            uint32_t nextKExtent = nextCinAligned * khkw;
            uint32_t nextKAL0 = (nextKExtent < kL0) ? nextKExtent : kL0;
            nextSliceCurK = static_cast<uint32_t>(AlignB(nextKAL0, BlockCtx::GK0));
            nextSliceKOff = nextBlockStart * khkw;
            hasNextWeightSlice = true;
        } else if (hasNextN || hasNextChunk || hasNextBatch) {
            if (hasNextN) {
                nextSliceNOff = nOff + nTile;
                nextSliceCurN = blockCtx.actualCo - nextSliceNOff;
                if (nextSliceCurN > nTile) {
                    nextSliceCurN = nTile;
                }
            } else {
                nextSliceNOff = 0;
                nextSliceCurN = (blockCtx.actualCo < nTile) ? blockCtx.actualCo : nTile;
            }
            uint32_t nextCinAligned = (cinAlignedFmap < cinL1) ? cinAlignedFmap : cinL1;
            uint32_t nextKExtent = nextCinAligned * khkw;
            uint32_t nextKAL0 = (nextKExtent < kL0) ? nextKExtent : kL0;
            nextSliceCurK = static_cast<uint32_t>(AlignB(nextKAL0, BlockCtx::GK0));
            nextSliceKOff = 0;
            hasNextWeightSlice = true;
        }
        if (hasNextWeightSlice) {
            LocalTensor<typename BlockCtx::WeightT> sliceNext = bl1[((weightSliceTurn + 1u) & 1u) * bl1SliceElems];
            uint32_t nextN1Tile = static_cast<uint32_t>(CeilDiv(nextSliceCurN, GN0));
            // The FREE Set is queued after the BL0 loads of the previous slice.

            LoadWeightSliceAsync5162<EV_FREE, EV_READY>(loadWeightBlock, blockCtx, tiling, filterGm, sliceNext,
                                                        nextSliceKOff, nextSliceCurK, nextSliceNOff, nextN1Tile,
                                                        weightN1Total);
            weightSliceReadyPending = true;
        }
    } else if (weightPartial) {
        // pbBL1 off (single slot): the weight slice is loaded synchronously per K step.

        uint32_t kOffSlice = blockCinStart * khkw + kOffInner;
        uint32_t n1TileCur = static_cast<uint32_t>(CeilDiv(curN, GN0));
        LoadWeightSliceSync5162<EV_FREE, EV_READY>(loadWeightBlock, blockCtx, tiling, filterGm, bl1, kOffSlice, curK,
                                                   nOff, n1TileCur, weightN1Total);
    }
}

// Tile-head L0B load of the partial path: derive the first K step of the tile, then either prefetch-consume or load
// the whole L0B batch of the tile (kernel-split only waits for the BL1 segment, L0B rows are loaded per khConv group).
template <typename BlockCtx, typename TilingData>
__aicore__ inline void LoadTileHeadBl0Partial5162(
    const LoadBL0Tool5162<BlockCtx>& loadBl0, const BlockCtx& blockCtx, const TilingData& tiling,
    LocalTensor<typename BlockCtx::WeightT>& bl0, LocalTensor<typename BlockCtx::WeightT>& bl1, uint32_t cinL1,
    uint32_t cinAlignedFmap, uint32_t khkw, uint32_t kL0, uint32_t nOff, uint32_t curN, uint32_t bl0HalfElems,
    bool firstTile, bool weightPartial, bool kernelSplit, bool& bl0Prefetched, uint32_t& bl0HalfTurn,
    uint32_t bl0PrefetchedHalf, uint32_t& blk0Iters, uint32_t& firstCurK, uint32_t& bl0CurHalf,
    LocalTensor<typename BlockCtx::WeightT>& bl0CurTensor)
{
    uint32_t blk0Aligned = (cinL1 < cinAlignedFmap) ? cinL1 : cinAlignedFmap;
    uint32_t blk0KExtent = blk0Aligned * khkw;
    blk0Iters = static_cast<uint32_t>(CeilDiv(blk0KExtent, kL0));
    uint32_t firstCurKAL0 = (kL0 < blk0KExtent) ? kL0 : blk0KExtent;
    firstCurK = static_cast<uint32_t>(AlignB(firstCurKAL0, BlockCtx::GK0));
    if (!bl0Prefetched) {
        bl0CurHalf = bl0HalfTurn & 1u;
        if (firstTile && !weightPartial) {
            WaitFlag<HardEvent::MTE2_MTE1>(small_conv_5162_ub::EVT5162_BL1_DONE);
        }
        if (!kernelSplit) {
            WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(bl0CurHalf));
            bl0CurTensor = bl0[bl0CurHalf * bl0HalfElems];
            loadBl0(blockCtx, bl0CurTensor, bl1, 0, firstCurK, nOff, curN);
            bl0HalfTurn++;
        }
    } else {
        bl0CurHalf = bl0PrefetchedHalf;
        bl0Prefetched = false;
    }
}

} // namespace small_conv_5162

#endif // WEIGHT_PARTLOAD_COMMON_5162_H
