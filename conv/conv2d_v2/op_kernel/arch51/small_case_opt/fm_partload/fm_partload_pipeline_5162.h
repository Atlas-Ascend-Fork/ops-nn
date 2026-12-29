/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Smallkernel fm_partload template of this chip, with its entry in the same file.
#ifndef FM_PARTLOAD_5162_H
#define FM_PARTLOAD_5162_H

#include "kernel_operator.h"
#include "../../../arch35/small_case_opt/conv2d_small_kernel_common.h"
#include "../../../arch35/small_case_opt/conv2d_small_kernel_block_ctx.h"
#include "../../../arch35/small_case_opt/spatial/spatial_scheme.h"
#include "../../../arch35/small_case_opt/spatial/hw_scheme.h"
#include "../../../arch35/small_case_opt/conv2d_small_kernel_tile_ops.h"
#include "../conv2d_small_kernel_traits_5162.h"
#include "../conv2d_small_kernel_tile_ops_5162.h"

namespace small_conv_5162_fm {

using namespace AscendC;
using namespace conv;

using small_conv_5162::BT_ALIGN_5162;
using small_conv_5162::ChannelWiseL1Bytes5162;
using small_conv_5162::ComputeTool5162;
using small_conv_5162::CopyOutTool5162;
using small_conv_5162::CP_BLK_BYTES_5162;
using small_conv_5162::EVT5162_M_FIX;
using small_conv_5162::InitConvFixParamsTool5162;
using small_conv_5162::L1_SIZE_5162;
using small_conv_5162::L1B_SIZE_5162;
using small_conv_5162::L1C_HALF_ELEMS;
using small_conv_5162::L1C_SIZE_5162;
using small_conv_5162::L1C_STRIDE_FACTOR;
using small_conv_5162::LoadBiasBTTool5162;
using small_conv_5162::LoadBL0Tool5162;
using small_conv_5162::QUANT_PRE_FACTOR_5162;
using small_conv_5162::SmallTraits5162;

constexpr uint32_t BT_BYTES_5162 = 1024;

// The scale and the relu weight have separate address spaces in the fixpipe buffer, and both start at address 0.
constexpr uint32_t PPB_QUANT_WINDOW_BYTES_5162 = 2048;
constexpr uint32_t PPB_RELU_WINDOW_BYTES_5162 = 1024;

// L0B ring, two halves with one id each, used in both directions:
//   Wait<M_MTE1>(p), L0B load, Set<MTE1_M>(p), Wait<MTE1_M>(p), ConvFix, Set<M_MTE1>(p)
constexpr event_t EVT5162_BT_REUSE = static_cast<event_t>(2);
// MTE2 -> MTE1 (id 5): the weights are loaded into B1.
constexpr event_t EVT5162_BL1_DONE = static_cast<event_t>(5);
// MTE2 -> MTE1 (id 6): bias, scale and relu weight are loaded into L1.
constexpr event_t EVT5162_BIAS_L1_DONE = static_cast<event_t>(6);

using small_conv::ChunkPeek;
using small_conv::DOUBLE_BUFFER_NUM;
using small_conv::FmapRange;
using small_conv::GN0;
using small_conv::GroupPlan;
using small_conv::LoadChannelWiseL1FullLoad;
using small_conv::LoadWeightL1Tool;
using small_conv::SetupFmapGmBatchTool;
using small_conv::SetupGmTool;
using small_conv::SpatialChunk;

// A1 double buffer. One id per A1 buffer, for FREE (M -> MTE2) and READY (MTE2 -> M).
constexpr event_t EVT5162_FM_A1_FREE0 = static_cast<event_t>(0);
constexpr event_t EVT5162_FM_A1_FREE1 = static_cast<event_t>(1);
constexpr event_t EVT5162_FM_A1_READY0 = static_cast<event_t>(0);
constexpr event_t EVT5162_FM_A1_READY1 = static_cast<event_t>(1);

template <typename BlockCtx, typename TilingData, typename Scheme>
struct FmPartloadProcessor5162 {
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
    InitConvFixParamsTool5162<BlockCtx, TilingData> initConvFix_;
    ComputeTool5162<BlockCtx, TilingData> compute_;
    LoadBiasBTTool5162<BlockCtx, TilingData> loadBiasToBt_;
    CopyOutTool5162<BlockCtx, TilingData> copyOut_;

    __aicore__ inline event_t A1FreeEv(uint32_t bufferIndex) const
    {
        return (bufferIndex == 0) ? EVT5162_FM_A1_FREE0 : EVT5162_FM_A1_FREE1;
    }
    __aicore__ inline event_t A1ReadyEv(uint32_t bufferIndex) const
    {
        return (bufferIndex == 0) ? EVT5162_FM_A1_READY0 : EVT5162_FM_A1_READY1;
    }

    __aicore__ inline void SetL0CStride(uint32_t curHo, uint32_t curWo, bool isLast) const
    {
        // The accumulate steps always store int32, whatever the output type is.
        uint32_t factor = isLast ? 1u : L1C_STRIDE_FACTOR;
        ConvStrideBitModeParams strideParams;
        strideParams.SetLoop3DstStride(curWo * factor);
        strideParams.SetLoop4DstStride(curHo * curWo * factor);
        SetConvStridePara(strideParams);
    }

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

        uint32_t btElemsFull = static_cast<uint32_t>(AlignB(tiling.singleCoreCo * sizeof(L0cT), BT_ALIGN_5162) /
                                                     sizeof(L0cT));
        bool fullBt = hasBias && (static_cast<uint64_t>(btElemsFull) * sizeof(L0cT) <= BT_BYTES_5162);
        bool fullPpbScale = vecQuant && (static_cast<uint64_t>(tiling.singleCoreCo) * sizeof(uint64_t) <=
                                         PPB_QUANT_WINDOW_BYTES_5162);
        bool fullPpbRelu = vecRelu &&
                           (static_cast<uint64_t>(tiling.singleCoreCo) * sizeof(float) <= PPB_RELU_WINDOW_BYTES_5162);

        uint32_t maxHi = (blockCtx.hoL0 - 1) * tiling.strideH + tiling.dilationH * (tiling.kh - 1) + 1;
        if (maxHi > static_cast<uint32_t>(tiling.hin)) {
            maxHi = static_cast<uint32_t>(tiling.hin);
        }
        uint32_t maxWi = (blockCtx.woL0 - 1) * tiling.strideW + tiling.dilationW * (tiling.kw - 1) + 1;
        if (maxWi > static_cast<uint32_t>(tiling.win)) {
            maxWi = static_cast<uint32_t>(tiling.win);
        }
        uint32_t al1Elems = maxHi * maxWi * cinL1;
        uint32_t al1BufBytes = al1Elems * sizeof(FmapT);
        uint32_t bl1Elems = blockCtx.k1Total * blockCtx.n1PerCore * GN0 * GK0;

        uint32_t al1TotalBytes = DOUBLE_BUFFER_NUM * al1BufBytes;
        uint32_t bl1Bytes = static_cast<uint32_t>(bl1Elems * sizeof(WeightT));
        // A1 and B1 are placed after the two L0C halves: L0C is written from the start of the pool.
        uint32_t co1HalfElems = static_cast<uint32_t>(AlignB(blockCtx.hoL0 * blockCtx.woL0, small_conv::GN0)) * GN0 *
                                (CeilDiv(tiling.nL0, GN0));
        uint32_t al1Off = DOUBLE_BUFFER_NUM * co1HalfElems * sizeof(L0cT);
        uint32_t bl1Off = static_cast<uint32_t>(AlignB(al1Off + al1TotalBytes, ADDR_ALIGN_SIZE));
        // Whole 16-channel groups: the copy into BT is made in such groups.
        uint32_t biasStep = hasBias ?
                                static_cast<uint32_t>(AlignB(tiling.singleCoreCo * sizeof(BiasT), BT_ALIGN_5162)) :
                                0;
        uint32_t biasOff = static_cast<uint32_t>(AlignB(bl1Off + bl1Bytes, ADDR_ALIGN_SIZE));
        // The scale copy of the last tile is aligned to 128 bytes: the segment covers the padded channels too.
        uint32_t scaleStep = vecQuant ? ChannelWiseL1Bytes5162<uint64_t>(tiling.singleCoreCo, tiling.nL0,
                                                                         PostProcBufBlockMode::PRE_QUANT) :
                                        0;
        uint32_t scaleOff = static_cast<uint32_t>(AlignB(biasOff + biasStep, ADDR_ALIGN_SIZE));
        uint32_t reluOff = static_cast<uint32_t>(AlignB(scaleOff + scaleStep, ADDR_ALIGN_SIZE));

        LocalTensor<WeightT> bl0(TPosition::B2, 0, static_cast<uint32_t>(L1B_SIZE_5162 / sizeof(WeightT)));
        uint32_t bl0HalfElems = static_cast<uint32_t>((L1B_SIZE_5162 / DOUBLE_BUFFER_NUM) / sizeof(WeightT));
        LocalTensor<L0cT> wholeCl0(TPosition::CO1, 0, static_cast<uint32_t>(L1C_SIZE_5162 / sizeof(L0cT)));
        LocalTensor<OutputT> wholeL1Res(TPosition::CO1, 0, static_cast<uint32_t>(L1C_SIZE_5162 / sizeof(OutputT)));
        LocalTensor<FmapT> al1Base(TPosition::A1, al1Off, static_cast<uint32_t>(DOUBLE_BUFFER_NUM * al1Elems));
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

        SetFixpipePreQuantFlag(DEQ_SCALAR_ONE);
        InitScalarPostProc(tiling, ep);

        // The L0B ring and the A1 double buffer are armed here and drained at the exit.
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        SetFlag<HardEvent::M_MTE2>(EVT5162_FM_A1_FREE0);
        SetFlag<HardEvent::M_MTE2>(EVT5162_FM_A1_FREE1);

        uint32_t l0cResultTurn = 0;
        uint32_t bl0HalfTurn = 0;
        uint32_t al1Block0Buf = 0;
        bool al1Block0Loaded = false;
        bool firstTile = true;
        // A unit is a chunk with a single cin block (mode A), or a tile with several cin blocks (mode B).
        bool a1FullK = (cinBlocks == 1);
        bool al1NextPrefetched = false;
        bool bl0Prefetched = false;
        uint32_t bl0PrefetchedHalf = 0;
        bool biasPpbPrefetched = false;

        // l0cHalfPending[h]: a copy-out of half h is still pending.
        bool l0cHalfPending[DOUBLE_BUFFER_NUM] = {true, true};
        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(0));
        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(1));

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
            if (hasBias || vecQuant || vecRelu) {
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
                    initConvFix_.SetFMatrixWindow(ChunkRange(blockCtx, tiling, chunk, chunkIter, curHo), tiling);
                    initConvFix_.SetChunkStepPos(curHo, curWo, 0, 0, tiling);
                    uint32_t windowElems = chunk.curHi * chunk.curWi;

                    for (uint32_t nOff = 0; nOff < blockCtx.actualCo; nOff += tiling.nL0) {
                        uint32_t curN = tiling.nL0;
                        if (nOff + curN > blockCtx.actualCo) {
                            curN = blockCtx.actualCo - nOff;
                        }
                        bool firstNTile = (nOff == 0);
                        bool lastNTile = (nOff + tiling.nL0 >= blockCtx.actualCo);
                        bool hasNextN = !lastNTile;
                        ChunkPeek nextChunkPeek;
                        bool hasNextChunk = scheme_.PeekNextWindow(blockCtx, tiling, chunkIter, nextChunkPeek);
                        bool hasNextBatch = (batchIdx + 1 < blockCtx.singleCoreBatch);
                        bool hasNextUnit = hasNextN || hasNextChunk || hasNextBatch;
                        bool hasNextUnitFullK = hasNextChunk || hasNextBatch;

                        if (a1FullK) {
                            if (firstNTile) {
                                if (!al1Block0Loaded) {
                                    WaitFlag<HardEvent::M_MTE2>(A1FreeEv(al1Block0Buf));
                                    PrefetchFmapBlock(tiling, fmapGm, al1Base, al1Block0Buf, 0, al1Elems, cinL1,
                                                      chunk.curHi, chunk.hiLoadOff, chunk.curWi, chunk.wiLoadOff);
                                    SetFlag<HardEvent::MTE2_M>(A1ReadyEv(al1Block0Buf));
                                    al1Block0Loaded = true;
                                }
                                if (hasNextUnitFullK) {
                                    uint32_t al1NextBuf = al1Block0Buf ^ 1u;
                                    WaitFlag<HardEvent::M_MTE2>(A1FreeEv(al1NextBuf));
                                    if (hasNextChunk) {
                                        PrefetchFmapBlock(tiling, fmapGm, al1Base, al1NextBuf, 0, al1Elems, cinL1,
                                                          nextChunkPeek.curHi, nextChunkPeek.hiLoadOff,
                                                          nextChunkPeek.curWi, nextChunkPeek.wiLoadOff);
                                    } else {
                                        ChunkPeek firstChunkPeek;
                                        scheme_.FirstChunkWindow(blockCtx, tiling, firstChunkPeek);
                                        setupFmapGmBatch_(tiling, x, blockCtx.batchStart + batchIdx + 1,
                                                          groupPlan.groupChanOff, fmapGm);
                                        PrefetchFmapBlock(tiling, fmapGm, al1Base, al1NextBuf, 0, al1Elems, cinL1,
                                                          firstChunkPeek.curHi, firstChunkPeek.hiLoadOff,
                                                          firstChunkPeek.curWi, firstChunkPeek.wiLoadOff);
                                        setupFmapGmBatch_(tiling, x, blockCtx.curBatchIdx, groupPlan.groupChanOff,
                                                          fmapGm);
                                    }
                                    SetFlag<HardEvent::MTE2_M>(A1ReadyEv(al1NextBuf));
                                    al1NextPrefetched = true;
                                }
                            }
                        } else if (!al1Block0Loaded) {
                            WaitFlag<HardEvent::M_MTE2>(A1FreeEv(al1Block0Buf));
                            PrefetchFmapBlock(tiling, fmapGm, al1Base, al1Block0Buf, 0, al1Elems, cinL1, chunk.curHi,
                                              chunk.hiLoadOff, chunk.curWi, chunk.wiLoadOff);
                            SetFlag<HardEvent::MTE2_M>(A1ReadyEv(al1Block0Buf));
                            al1Block0Loaded = true;
                        }

                        initConvFix_.SetKernel(tiling, curN);

                        uint32_t blk0Aligned = (cinL1 < cinAlignedFmap) ? cinL1 : cinAlignedFmap;
                        uint32_t blk0KExtent = blk0Aligned * khkw;
                        uint32_t blk0Iters = static_cast<uint32_t>(CeilDiv(blk0KExtent, kL0));
                        uint32_t firstCurKAL0 = (kL0 < blk0KExtent) ? kL0 : blk0KExtent;
                        uint32_t firstCurK = static_cast<uint32_t>(AlignB(firstCurKAL0, GK0));
                        uint32_t bl0CurHalf;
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

                        // The copies wait on BT_REUSE for the ConvFix steps of the previous tile, which read
                        // BT and the PPB.
                        LocalTensor<L0cT> biasForTile = biasBT;
                        if (firstTile && (hasBias || vecQuant || vecRelu)) {
                            WaitFlag<HardEvent::MTE2_MTE1>(EVT5162_BIAS_L1_DONE);
                        }
                        if (!biasPpbPrefetched) {
                            if (hasBias) {
                                IssueBtCopyForTile(biasL1, biasBT, nOff, curN, blockCtx.actualCo, fullBt, firstTile);
                            }
                            if (ep != nullptr && (vecQuant || vecRelu)) {
                                IssuePpbCopiesForTile(scaleL1, reluL1, nOff, curN, blockCtx.actualCo, vecQuant, vecRelu,
                                                      fullPpbScale, fullPpbRelu, firstTile);
                            }
                        } else {
                            biasPpbPrefetched = false;
                        }
                        if (hasBias) {
                            biasForTile = fullBt ? biasBT[nOff] : biasBT;
                        }
                        if (ep != nullptr && (vecQuant || vecRelu)) {
                            ConfigPpbForTile(nOff, curN, vecQuant, vecRelu, fullPpbScale, fullPpbRelu);
                        } else {
                            initConvFix_.template SetFixPipeConfigFB<L0cT>(false, 0, false, 0);
                        }
                        SetFlag<HardEvent::MTE1_M>(static_cast<event_t>(bl0CurHalf));

                        bool singleKWhole = (cinBlocks == 1) && (blk0Iters == 1);

                        for (uint32_t kl1 = 0; kl1 < cinBlocks; kl1++) {
                            uint32_t al1CurBuf = (al1Block0Buf + kl1) & 1u;
                            uint32_t blockCinStart = kl1 * cinL1;
                            uint32_t curCinAligned = cinAlignedFmap - blockCinStart;
                            if (curCinAligned > cinL1) {
                                curCinAligned = cinL1;
                            }

                            if (!a1FullK || firstNTile) {
                                WaitFlag<HardEvent::MTE2_M>(A1ReadyEv(al1CurBuf));
                            }
                            if (!a1FullK) {
                                if (kl1 + 1 < cinBlocks) {
                                    uint32_t al1NextBuf = (al1Block0Buf + kl1 + 1) & 1u;
                                    WaitFlag<HardEvent::M_MTE2>(A1FreeEv(al1NextBuf));
                                    PrefetchFmapBlock(tiling, fmapGm, al1Base, al1NextBuf, kl1 + 1, al1Elems, cinL1,
                                                      chunk.curHi, chunk.hiLoadOff, chunk.curWi, chunk.wiLoadOff);
                                    SetFlag<HardEvent::MTE2_M>(A1ReadyEv(al1NextBuf));
                                } else if (hasNextUnit) {
                                    uint32_t al1NextBuf = (al1Block0Buf + cinBlocks) & 1u;
                                    WaitFlag<HardEvent::M_MTE2>(A1FreeEv(al1NextBuf));
                                    if (hasNextN) {
                                        PrefetchFmapBlock(tiling, fmapGm, al1Base, al1NextBuf, 0, al1Elems, cinL1,
                                                          chunk.curHi, chunk.hiLoadOff, chunk.curWi, chunk.wiLoadOff);
                                    } else if (hasNextChunk) {
                                        PrefetchFmapBlock(tiling, fmapGm, al1Base, al1NextBuf, 0, al1Elems, cinL1,
                                                          nextChunkPeek.curHi, nextChunkPeek.hiLoadOff,
                                                          nextChunkPeek.curWi, nextChunkPeek.wiLoadOff);
                                    } else {
                                        ChunkPeek firstChunkPeek;
                                        scheme_.FirstChunkWindow(blockCtx, tiling, firstChunkPeek);
                                        setupFmapGmBatch_(tiling, x, blockCtx.batchStart + batchIdx + 1,
                                                          groupPlan.groupChanOff, fmapGm);
                                        PrefetchFmapBlock(tiling, fmapGm, al1Base, al1NextBuf, 0, al1Elems, cinL1,
                                                          firstChunkPeek.curHi, firstChunkPeek.hiLoadOff,
                                                          firstChunkPeek.curWi, firstChunkPeek.wiLoadOff);
                                        setupFmapGmBatch_(tiling, x, blockCtx.curBatchIdx, groupPlan.groupChanOff,
                                                          fmapGm);
                                    }
                                    SetFlag<HardEvent::MTE2_M>(A1ReadyEv(al1NextBuf));
                                }
                            }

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

                                LocalTensor<WeightT> bl0StepHalf;
                                uint32_t bl0UsedHalf;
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
                                SetL0CStride(curHo, curWo, isLast);

                                ConvFixBitModeParams convFixParams = compute_.MakeParams(hasBias, firstK, singleKWhole);
                                uint32_t processCin = curKAL0 / khkw;
                                if (isLast && processCin > 0) {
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
                                            compute_.ConvFixAccum(cl0Dst, aSlice, bl0StepHalf, biasForTile,
                                                                  convFixParams);
                                        } else {
                                            compute_.ConvFixZeroInit(cl0Dst, aSlice, bl0StepHalf, convFixParams);
                                        }
                                    } else {
                                        compute_.ConvFixAccum(cl0Dst, aSlice, bl0StepHalf, cl0Src, convFixParams);
                                    }
                                } else {
                                    if (singleKWhole) {
                                        compute_.ConvFixSingle(resDst, aSlice, bl0StepHalf, biasForTile, hasBias,
                                                               convFixParams);
                                    } else {
                                        compute_.ConvFixFinal(resDst, aSlice, bl0StepHalf, cl0Src, convFixParams);
                                    }
                                }
                                l0cResultTurn++;
                                SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(bl0UsedHalf));
                            }
                            if (!a1FullK) {
                                SetFlag<HardEvent::M_MTE2>(A1FreeEv(al1CurBuf));
                            }
                        }

                        if (a1FullK) {
                            if (lastNTile) {
                                SetFlag<HardEvent::M_MTE2>(A1FreeEv(al1Block0Buf));
                                al1Block0Buf ^= 1u;
                                al1Block0Loaded = al1NextPrefetched;
                                al1NextPrefetched = false;
                            }
                        } else {
                            al1Block0Buf = (al1Block0Buf + cinBlocks) & 1u;
                            al1Block0Loaded = true;
                        }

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
                            if ((hasBias && !fullBt) ||
                                (ep != nullptr && ((vecQuant && !fullPpbScale) || (vecRelu && !fullPpbRelu)))) {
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

                        SetFlag<HardEvent::M_FIX>(EVT5162_M_FIX);
                        WaitFlag<HardEvent::M_FIX>(EVT5162_M_FIX);

                        uint32_t resHalf = (l0cResultTurn & 1u) ^ 1u;
                        copyOut_.template DoCopyOut<OutputT, L0cT>(
                            blockCtx, tiling, y, wholeL1Res, resHalf, co1HalfElems, chunk.outOff, chunk.fpMSize,
                            chunk.curM, curN, chunk.fpDnNum, chunk.fpDstDnStride, nOff, groupPlan.groupCoutOff);
                        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(resHalf));
                        if (resHalf == 0) {
                            l0cHalfPending[0] = true;
                        } else {
                            l0cHalfPending[1] = true;
                        }
                        firstTile = false;
                    }
                }
            }
        }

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
    }

private:
    __aicore__ inline FmapRange ChunkRange(const BlockCtx& blockCtx, const TilingData& tiling,
                                           const SpatialChunk& chunk, typename Scheme::ChunkIter& it,
                                           uint32_t curHo) const
    {
        FmapRange w;
        w.curHi = chunk.curHi;
        w.padTop = chunk.padTop;
        w.hiStart = chunk.hiLoadOff;
        w.curWi = chunk.curWi;
        w.padLeft = chunk.padLeft;
        w.padRight = chunk.padRight;
        w.wiStart = chunk.wiLoadOff;
        w.orgWin = chunk.curWi;
        uint32_t hiEnd = (blockCtx.hoIdxStart + it.hoOff + curHo - 1) * tiling.strideH +
                         tiling.dilationH * (tiling.kh - 1);
        uint32_t bottom = static_cast<uint32_t>(tiling.hin) + tiling.padTop;
        w.padBottom = (hiEnd >= bottom) ? (hiEnd - bottom + 1) : 0;
        return w;
    }

    __aicore__ inline void PrefetchFmapBlock(const TilingData& tiling, const GlobalTensor<FmapT>& fmapGm,
                                             LocalTensor<FmapT>& al1Base, uint32_t al1CurBuf, uint32_t blkIdx,
                                             uint32_t al1Elems, uint32_t cinL1, uint32_t curHi, uint32_t hiLoadOff,
                                             uint32_t curWi, uint32_t wiLoadOff) const
    {
        uint32_t cinOff = blkIdx * cinL1;
        uint32_t curCinOri = static_cast<uint32_t>(tiling.singleCoreCi) - cinOff;
        if (curCinOri > cinL1) {
            curCinOri = cinL1;
        }
        LocalTensor<FmapT> dst = al1Base[al1CurBuf * al1Elems];
        scheme_.LoadFmapWindow(tiling, fmapGm, dst, curHi, hiLoadOff, curWi, wiLoadOff, cinOff, curCinOri);
    }

    __aicore__ inline void IssueBtCopyForTile(LocalTensor<BiasT>& biasL1, LocalTensor<L0cT>& biasBT, uint32_t nOff,
                                              uint32_t curN, uint32_t actualCo, bool fullBt, bool firstTile) const
    {
        if (fullBt) {
            if (firstTile) {
                loadBiasToBt_(biasBT, biasL1, 0, actualCo);
            }
            return;
        }
        SetFlag<HardEvent::M_MTE1>(EVT5162_BT_REUSE);
        WaitFlag<HardEvent::M_MTE1>(EVT5162_BT_REUSE);
        loadBiasToBt_(biasBT, biasL1, nOff, curN);
    }

    __aicore__ inline void InitScalarPostProc(const TilingData& tiling, const ExtendParams* ep) const
    {
        if (ep != nullptr) {
            if (tiling.quantMode0 == static_cast<uint8_t>(QuantModeType::SCALAR_QUANT)) {
                GlobalTensor<uint64_t> scaleGm;
                scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(ep->scale0));
                SetFixpipePreQuantFlag(scaleGm.GetValue(0));
            }
            if (tiling.reluMode0 == static_cast<uint8_t>(ReluMode::SCALAR_RELU)) {
                GlobalTensor<float> reluGm;
                reluGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ep->reluWeight0));
                FixPipeReluAlphaBitModeParams reluAlpha;
                // Pass the float bit pattern, not the truncated value.
                float alpha = reluGm.GetValue(0);
                reluAlpha.SetPreValue(reinterpret_cast<uint32_t&>(alpha));
                SetFixPipeReluAlpha(reluAlpha);
            }
        }
        if (tiling.actType == static_cast<uint8_t>(ActType::SILU)) {
            FixPipeReluAlphaBitModeParams lutAlpha;
            lutAlpha.SetLut(lut_mode_t::Silu);
            lutAlpha.SetPreValue(0);
            SetFixPipeReluAlpha(lutAlpha);
        }
    }

    __aicore__ inline void IssuePpbCopiesForTile(const LocalTensor<uint64_t>& scaleL1, const LocalTensor<float>& reluL1,
                                                 uint32_t nOff, uint32_t curN, uint32_t actualCo, bool vecQuant,
                                                 bool vecRelu, bool fullScale, bool fullRelu, bool firstTile) const
    {
        bool perTileSlice = (vecQuant && !fullScale) || (vecRelu && !fullRelu);
        bool fullCopy = firstTile && ((vecQuant && fullScale) || (vecRelu && fullRelu));
        if (!perTileSlice && !fullCopy) {
            return;
        }
        SetFlag<HardEvent::M_MTE1>(EVT5162_BT_REUSE);
        WaitFlag<HardEvent::M_MTE1>(EVT5162_BT_REUSE);
        uint32_t curNAlign = static_cast<uint32_t>(AlignB(curN, GN0));
        if (vecQuant) {
            if (!fullScale) {
                LocalTensor<uint64_t> scalePpb(TPosition::C2PIPE2GM, 0, curNAlign);
                DataCopyParams sp;
                sp.blockCount = 1;
                sp.blockLen = static_cast<uint16_t>(
                    AlignB(CeilDiv(curNAlign * sizeof(uint64_t), CP_BLK_BYTES_5162), QUANT_PRE_FACTOR_5162));
                sp.srcStride = 0;
                sp.dstStride = 0;
                sp.postProcBufBlock = static_cast<uint8_t>(PostProcBufBlockMode::PRE_QUANT);
                DataCopy<uint64_t>(scalePpb, scaleL1[nOff], sp);
            } else if (firstTile) {
                LocalTensor<uint64_t> scalePpb(TPosition::C2PIPE2GM, 0, actualCo);
                DataCopyParams sp;
                sp.blockCount = 1;
                sp.blockLen = static_cast<uint16_t>(
                    AlignB(CeilDiv(actualCo * sizeof(uint64_t), CP_BLK_BYTES_5162), QUANT_PRE_FACTOR_5162));
                sp.srcStride = 0;
                sp.dstStride = 0;
                sp.postProcBufBlock = static_cast<uint8_t>(PostProcBufBlockMode::PRE_QUANT);
                DataCopy<uint64_t>(scalePpb, scaleL1[0], sp);
            }
        }
        if (vecRelu) {
            if (!fullRelu) {
                LocalTensor<float> reluPpb(TPosition::C2PIPE2GM, 0, curNAlign);
                DataCopyParams rp;
                rp.blockCount = 1;
                rp.blockLen = static_cast<uint16_t>(CeilDiv(curNAlign * sizeof(float), CP_BLK_BYTES_5162));
                rp.srcStride = 0;
                rp.dstStride = 0;
                rp.postProcBufBlock = static_cast<uint8_t>(PostProcBufBlockMode::PRE_RELU);
                DataCopy<float>(reluPpb, reluL1[nOff], rp);
            } else if (firstTile) {
                LocalTensor<float> reluPpb(TPosition::C2PIPE2GM, 0, actualCo);
                DataCopyParams rp;
                rp.blockCount = 1;
                rp.blockLen = static_cast<uint16_t>(CeilDiv(actualCo * sizeof(float), CP_BLK_BYTES_5162));
                rp.srcStride = 0;
                rp.dstStride = 0;
                rp.postProcBufBlock = static_cast<uint8_t>(PostProcBufBlockMode::PRE_RELU);
                DataCopy<float>(reluPpb, reluL1[0], rp);
            }
        }
    }

    __aicore__ inline void ConfigPpbForTile(uint32_t nOff, uint32_t curN, bool vecQuant, bool vecRelu, bool fullScale,
                                            bool fullRelu) const
    {
        uint32_t curNAlign = static_cast<uint32_t>(AlignB(curN, GN0));
        uint64_t quantAddr = 0;
        uint64_t reluAddr = 0;
        if (vecQuant) {
            uint32_t scaleOff = fullScale ? nOff * sizeof(uint64_t) : 0;
            LocalTensor<uint64_t> scaleTile(TPosition::C2PIPE2GM, scaleOff, curNAlign);
            quantAddr = CeilDiv(scaleTile.GetPhyAddr(), DST_MEM_BLOCK_PRE_QUANT_UINT);
        }
        if (vecRelu) {
            // A fully loaded weight is read from the first channel of the tile.
            uint32_t reluOff = fullRelu ? nOff * sizeof(float) : 0;
            LocalTensor<float> reluTile(TPosition::C2PIPE2GM, reluOff, curNAlign);
            reluAddr = CeilDiv(reluTile.GetPhyAddr(), DST_MEM_BLOCK_PRE_RELU_UINT);
        }
        initConvFix_.template SetFixPipeConfigFB<L0cT>(vecQuant, quantAddr, vecRelu, reluAddr);
    }
};

template <typename FmapT, typename WeightT, typename BiasT, typename OutputT, typename Output1T, bool IsNHWCin,
          bool IsNHWCout, small_conv::ConvFormat WeightFmt, typename TilingData>
struct FmPartloadPipeline5162 {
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
        FmPartloadProcessor5162<BlockCtxT, TilingData, Scheme> processor;
        processor(blockCtx, tiling, x, filter, bias, y, ep);
    }
};

} // namespace small_conv_5162_fm

// The dispatch code refers to the pipeline as small_conv_5162::FmPartloadPipeline5162.
namespace small_conv_5162 {
using small_conv_5162_fm::FmPartloadPipeline5162;
} // namespace small_conv_5162

#endif // FM_PARTLOAD_5162_H
