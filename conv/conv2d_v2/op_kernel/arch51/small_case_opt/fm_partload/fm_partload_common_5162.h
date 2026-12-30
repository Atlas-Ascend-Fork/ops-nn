/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Helpers shared by the UB fm_partload template and the cut-k partial processor of this chip: A1 (fmap) block
// prefetch, bias/PPB setup and scalar post-processing. Kept here so cut-k does not duplicate fm_partload code.
#ifndef FM_PARTLOAD_COMMON_5162_H
#define FM_PARTLOAD_COMMON_5162_H

#include "../conv2d_small_kernel_tile_ops_ub_5162.h"

namespace small_conv_5162_ub {
using namespace small_conv_5162;

using small_conv::ChunkPeek;
using small_conv::FmapRange;
using small_conv::GN0;
using small_conv::SetupFmapGmBatchTool;
using small_conv::SpatialChunk;

template <typename BlockCtx, typename TilingData, typename Scheme>
struct FmPartloadCommon5162 {
    using FmapT = typename BlockCtx::FmapT;
    using BiasT = typename BlockCtx::BiasT;
    using L0cT = typename BlockCtx::L0cT;
    using OutputT = typename BlockCtx::OutputT;

    Scheme fmScheme_;
    SetupFmapGmBatchTool<BlockCtx, TilingData> fmSetupFmapGmBatch_;
    LoadBiasBTTool5162<BlockCtx, TilingData> fmLoadBiasToBt_;
    InitConvFixParamsTool5162<BlockCtx, TilingData> fmInitConvFix_;

    __aicore__ inline event_t A1FreeEv(uint32_t bufferIndex) const
    {
        return (bufferIndex == 0) ? EVT5162_FM_A1_FREE0 : EVT5162_FM_A1_FREE1;
    }

    __aicore__ inline event_t A1ReadyEv(uint32_t bufferIndex) const
    {
        return (bufferIndex == 0) ? EVT5162_FM_A1_READY0 : EVT5162_FM_A1_READY1;
    }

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
        fmScheme_.LoadFmapWindow(tiling, fmapGm, dst, curHi, hiLoadOff, curWi, wiLoadOff, cinOff, curCinOri);
    }

    __aicore__ inline void PrefetchNextUnitRows(GM_ADDR x, uint32_t curBatchIdx, uint32_t nextBatchIdx,
                                                uint32_t groupChanOff, const TilingData& tiling,
                                                GlobalTensor<FmapT>& fmapGm, LocalTensor<FmapT>& al1Base,
                                                uint32_t al1CurBuf, uint32_t al1Elems, uint32_t cinL1, uint32_t curHi,
                                                uint32_t hiLoadOff, uint32_t curWi, uint32_t wiLoadOff, bool nextBatch,
                                                uint32_t rStart, uint32_t rows) const
    {
        if (nextBatch) {
            fmSetupFmapGmBatch_(tiling, x, nextBatchIdx, groupChanOff, fmapGm);
        }
        uint32_t curCinOri = static_cast<uint32_t>(tiling.singleCoreCi);
        if (curCinOri > cinL1) {
            curCinOri = cinL1;
        }
        LocalTensor<FmapT> dst = al1Base[al1CurBuf * al1Elems];
        LoadFmapWindowBandTool5162<BlockCtx, TilingData>()(tiling, fmapGm, dst, rStart, rows, curWi, curHi * curWi,
                                                           hiLoadOff, wiLoadOff, curCinOri);
        if (nextBatch) {
            fmSetupFmapGmBatch_(tiling, x, curBatchIdx, groupChanOff, fmapGm);
        }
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

    __aicore__ inline void IssueBtCopyForTile(LocalTensor<BiasT>& biasL1, LocalTensor<L0cT>& biasBT, uint32_t nOff,
                                              uint32_t curN, uint32_t actualCo, bool fullBt, bool firstTile) const
    {
        if (fullBt) {
            if (firstTile) {
                fmLoadBiasToBt_(biasBT, biasL1, 0, actualCo);
            }
            return;
        }
        SetFlag<HardEvent::M_MTE1>(EVT5162_BT_REUSE);
        WaitFlag<HardEvent::M_MTE1>(EVT5162_BT_REUSE);
        fmLoadBiasToBt_(biasBT, biasL1, nOff, curN);
    }

    __aicore__ inline void InitScalarPostProc(const TilingData& tiling, const ExtendParams* ep) const
    {
        if (tiling.actType == static_cast<uint8_t>(ActType::SILU)) {
            FixPipeReluAlphaBitModeParams lutAlpha;
            lutAlpha.SetLut(lut_mode_t::Silu);
            lutAlpha.SetPreValue(0);
            SetFixPipeReluAlpha(lutAlpha);
        }
        if (ep == nullptr) {
            return;
        }
        if (tiling.quantMode0 == static_cast<uint8_t>(QuantModeType::SCALAR_QUANT)) {
            GlobalTensor<uint64_t> scaleGm;
            scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(ep->scale0));
            SetFixpipePreQuantFlag(scaleGm.GetValue(0));
        }
        if (tiling.reluMode0 == static_cast<uint8_t>(ReluMode::SCALAR_RELU)) {
            GlobalTensor<float> reluGm;
            reluGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ep->reluWeight0));
            FixPipeReluAlphaBitModeParams reluAlpha;
            float alpha = reluGm.GetValue(0);
            reluAlpha.SetPreValue(reinterpret_cast<uint32_t&>(alpha));
            SetFixPipeReluAlpha(reluAlpha);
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
        // PRE_RELU lives in the independent PPB memory block1 (256 x 4B); its relative address starts at 0,
        // the same as full_load and the non-UB fm_partload pipeline.
        uint32_t reluElemOff = 0;
        if (vecQuant) {
            if (!fullScale) {
                LocalTensor<uint64_t> scalePpb(TPosition::C2PIPE2GM, 0, curNAlign);
                DataCopyParams sp;
                sp.blockCount = 1;
                sp.blockLen = static_cast<uint16_t>(AlignB(CeilDiv(curNAlign * sizeof(uint64_t), 32), 4));
                sp.srcStride = 0;
                sp.dstStride = 0;
                sp.postProcBufBlock = static_cast<uint8_t>(PostProcBufBlockMode::PRE_QUANT);
                DataCopy<uint64_t>(scalePpb, scaleL1[nOff], sp);
            } else if (firstTile) {
                LocalTensor<uint64_t> scalePpb(TPosition::C2PIPE2GM, 0, actualCo);
                DataCopyParams sp;
                sp.blockCount = 1;
                sp.blockLen = static_cast<uint16_t>(AlignB(CeilDiv(actualCo * sizeof(uint64_t), 32), 4));
                sp.srcStride = 0;
                sp.dstStride = 0;
                sp.postProcBufBlock = static_cast<uint8_t>(PostProcBufBlockMode::PRE_QUANT);
                DataCopy<uint64_t>(scalePpb, scaleL1[0], sp);
            }
        }
        if (vecRelu) {
            if (!fullRelu) {
                LocalTensor<float> reluPpb(TPosition::C2PIPE2GM, reluElemOff, curNAlign);
                DataCopyParams rp;
                rp.blockCount = 1;
                rp.blockLen = static_cast<uint16_t>(CeilDiv(curNAlign * sizeof(float), 32));
                rp.srcStride = 0;
                rp.dstStride = 0;
                rp.postProcBufBlock = static_cast<uint8_t>(PostProcBufBlockMode::PRE_RELU);
                DataCopy<float>(reluPpb, reluL1[nOff], rp);
            } else if (firstTile) {
                LocalTensor<float> reluPpb(TPosition::C2PIPE2GM, reluElemOff, actualCo);
                DataCopyParams rp;
                rp.blockCount = 1;
                rp.blockLen = static_cast<uint16_t>(CeilDiv(actualCo * sizeof(float), 32));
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
        uint32_t reluElemOff = 0;
        uint64_t quantAddr = 0;
        uint64_t reluAddr = 0;
        if (vecQuant) {
            uint32_t scaleOff = fullScale ? nOff * sizeof(uint64_t) : 0;
            LocalTensor<uint64_t> scaleTile(TPosition::C2PIPE2GM, scaleOff, curNAlign);
            quantAddr = CeilDiv(scaleTile.GetPhyAddr(), 128);
        }
        if (vecRelu) {
            uint32_t reluOff = reluElemOff + (fullRelu ? nOff * sizeof(float) : 0);
            LocalTensor<float> reluTile(TPosition::C2PIPE2GM, reluOff, curNAlign);
            reluAddr = CeilDiv(reluTile.GetPhyAddr(), 64);
        }
        fmInitConvFix_.template SetFixPipeConfigFB<L0cT>(vecQuant, quantAddr, vecRelu, reluAddr);
    }

    // Tile-head A1 block0 load (mode A once per unit, mode B once per tile until loaded).
    __aicore__ inline void EnsureA1Block0Loaded(const TilingData& tiling, const GlobalTensor<FmapT>& fmapGm,
                                                LocalTensor<FmapT>& al1Base, uint32_t al1Block0Buf, uint32_t al1Elems,
                                                uint32_t cinL1, const SpatialChunk& chunk, bool a1FullK,
                                                bool firstNTile, bool& al1Block0Loaded) const
    {
        if (a1FullK) {
            if (firstNTile && !al1Block0Loaded) {
                WaitFlag<HardEvent::M_MTE2>(A1FreeEv(al1Block0Buf));
                PrefetchFmapBlock(tiling, fmapGm, al1Base, al1Block0Buf, 0, al1Elems, cinL1, chunk.curHi,
                                  chunk.hiLoadOff, chunk.curWi, chunk.wiLoadOff);
                SetFlag<HardEvent::MTE2_M>(A1ReadyEv(al1Block0Buf));
                al1Block0Loaded = true;
            }
        } else if (!al1Block0Loaded) {
            WaitFlag<HardEvent::M_MTE2>(A1FreeEv(al1Block0Buf));
            PrefetchFmapBlock(tiling, fmapGm, al1Base, al1Block0Buf, 0, al1Elems, cinL1, chunk.curHi, chunk.hiLoadOff,
                              chunk.curWi, chunk.wiLoadOff);
            SetFlag<HardEvent::MTE2_M>(A1ReadyEv(al1Block0Buf));
            al1Block0Loaded = true;
        }
    }

    // Single-buffer mode B: reload the A1 block of each cin block after the previous reader releases it.
    __aicore__ inline void ReloadSingleBufferA1Block(const TilingData& tiling, const GlobalTensor<FmapT>& fmapGm,
                                                     LocalTensor<FmapT>& al1Base, uint32_t al1Elems, uint32_t cinL1,
                                                     uint32_t kl1, bool a1FullK, bool a1PingPong,
                                                     const SpatialChunk& chunk) const
    {
        if (!a1PingPong && !a1FullK && kl1 > 0) {
            WaitFlag<HardEvent::M_MTE2>(A1FreeEv(0));
            PrefetchFmapBlock(tiling, fmapGm, al1Base, 0, kl1, al1Elems, cinL1, chunk.curHi, chunk.hiLoadOff,
                              chunk.curWi, chunk.wiLoadOff);
            SetFlag<HardEvent::MTE2_M>(A1ReadyEv(0));
        }
    }

    // A1 ping-pong prefetch: next cin block of this tile, or block0 of the next N tile / chunk / batch.
    __aicore__ inline void PrefetchNextA1BlockAfterStep(const BlockCtx& blockCtx, const TilingData& tiling, GM_ADDR x,
                                                        GlobalTensor<FmapT>& fmapGm, LocalTensor<FmapT>& al1Base,
                                                        uint32_t al1Block0Buf, uint32_t kl1, uint32_t cinBlocks,
                                                        uint32_t al1Elems, uint32_t cinL1, const SpatialChunk& chunk,
                                                        const ChunkPeek& nextChunkPeek, bool hasNextN,
                                                        bool hasNextChunk, bool hasNextBatch, bool hasNextUnit,
                                                        uint32_t batchIdx, uint32_t groupChanOff, bool a1FullK,
                                                        bool a1PingPong) const
    {
        if (!a1FullK && a1PingPong) {
            if (kl1 + 1 < cinBlocks) {
                // Prefetch the next cin block of this tile.
                uint32_t al1NextBuf = (al1Block0Buf + kl1 + 1) & 1u;
                WaitFlag<HardEvent::M_MTE2>(A1FreeEv(al1NextBuf));
                PrefetchFmapBlock(tiling, fmapGm, al1Base, al1NextBuf, kl1 + 1, al1Elems, cinL1, chunk.curHi,
                                  chunk.hiLoadOff, chunk.curWi, chunk.wiLoadOff);
                SetFlag<HardEvent::MTE2_M>(A1ReadyEv(al1NextBuf));
            } else if (hasNextUnit) {
                // Last block: prefetch block0 of the next unit across tiles.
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
                    fmScheme_.FirstChunkWindow(blockCtx, tiling, firstChunkPeek);
                    fmSetupFmapGmBatch_(tiling, x, blockCtx.batchStart + batchIdx + 1, groupChanOff, fmapGm);
                    PrefetchFmapBlock(tiling, fmapGm, al1Base, al1NextBuf, 0, al1Elems, cinL1, firstChunkPeek.curHi,
                                      firstChunkPeek.hiLoadOff, firstChunkPeek.curWi, firstChunkPeek.wiLoadOff);
                    fmSetupFmapGmBatch_(tiling, x, blockCtx.curBatchIdx, groupChanOff, fmapGm);
                }
                SetFlag<HardEvent::MTE2_M>(A1ReadyEv(al1NextBuf));
            }
        }
    }

    // Release the A1 half of this cin block (consumed by ConvFix on M); dual output defers the last one.
    __aicore__ inline void ReleaseA1BlockAfterStep(bool a1FullK, bool dualOutput, bool dualUbFlow, uint32_t kl1,
                                                   uint32_t cinBlocks, uint32_t al1CurBuf, uint32_t& lastAl1Buf,
                                                   bool& a1FreeDeferred) const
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

    // A1 buffer advance: mode B rotates block0 per tile, mode A flips at the end of a unit.
    __aicore__ inline void AdvanceA1BufferAfterTile(bool a1FullK, bool lastNTile, bool dualOutput, bool dualUbFlow,
                                                    bool a1PingPong, uint32_t cinBlocks, uint32_t& al1Block0Buf,
                                                    bool& al1Block0Loaded, uint32_t& lastAl1Buf,
                                                    bool& a1FreeDeferred) const
    {
        if (a1FullK) {
            if (lastNTile) {
                // Dual output: path 1 reads this A1 block at the last tile, released at the tail.

                if (dualOutput && !dualUbFlow) {
                    lastAl1Buf = al1Block0Buf;
                    a1FreeDeferred = true;
                } else {
                    SetFlag<HardEvent::M_MTE2>(A1FreeEv(al1Block0Buf));
                }
                if (a1PingPong) {
                    al1Block0Buf ^= 1u;
                }
                al1Block0Loaded = false;
            }
        } else {
            if (a1PingPong) {
                al1Block0Buf = (al1Block0Buf + cinBlocks) & 1u;
                al1Block0Loaded = true;
            } else {
                // Single buffer mode B has no cross-tile prefetch: wait for FREE at the tile head.
                al1Block0Buf = 0;
                al1Block0Loaded = false;
            }
        }
    }

    // Mode A: prefetch the A1 block0 of the next unit (next chunk window or next batch) after the last tile.
    __aicore__ inline void PrefetchNextUnitA1AfterTiles(const BlockCtx& blockCtx, const TilingData& tiling, GM_ADDR x,
                                                        GlobalTensor<FmapT>& fmapGm, LocalTensor<FmapT>& al1Base,
                                                        uint32_t al1Elems, uint32_t cinL1,
                                                        typename Scheme::ChunkIter& chunkIter, uint32_t batchIdx,
                                                        uint32_t groupChanOff, uint32_t al1Block0Buf, bool a1FullK,
                                                        bool& al1Block0Loaded) const
    {
        if (a1FullK) {
            ChunkPeek nextChunkPeekAfter;
            bool hasNextChunkAfter = fmScheme_.PeekNextWindow(blockCtx, tiling, chunkIter, nextChunkPeekAfter);
            bool hasNextBatchAfter = (batchIdx + 1 < blockCtx.singleCoreBatch);
            if (hasNextChunkAfter || hasNextBatchAfter) {
                uint32_t al1NextBuf = al1Block0Buf;
                WaitFlag<HardEvent::M_MTE2>(A1FreeEv(al1NextBuf));
                if (hasNextChunkAfter) {
                    PrefetchFmapBlock(tiling, fmapGm, al1Base, al1NextBuf, 0, al1Elems, cinL1, nextChunkPeekAfter.curHi,
                                      nextChunkPeekAfter.hiLoadOff, nextChunkPeekAfter.curWi,
                                      nextChunkPeekAfter.wiLoadOff);
                } else {
                    ChunkPeek firstChunkPeek;
                    fmScheme_.FirstChunkWindow(blockCtx, tiling, firstChunkPeek);
                    fmSetupFmapGmBatch_(tiling, x, blockCtx.batchStart + batchIdx + 1, groupChanOff, fmapGm);
                    PrefetchFmapBlock(tiling, fmapGm, al1Base, al1NextBuf, 0, al1Elems, cinL1, firstChunkPeek.curHi,
                                      firstChunkPeek.hiLoadOff, firstChunkPeek.curWi, firstChunkPeek.wiLoadOff);
                    fmSetupFmapGmBatch_(tiling, x, blockCtx.curBatchIdx, groupChanOff, fmapGm);
                }
                SetFlag<HardEvent::MTE2_M>(A1ReadyEv(al1NextBuf));
                al1Block0Loaded = true;
            }
        }
    }
};

} // namespace small_conv_5162_ub

#endif // FM_PARTLOAD_COMMON_5162_H
