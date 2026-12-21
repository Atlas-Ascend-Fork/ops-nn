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
 * ChunkLoss arch22 VecOp: Pass1 online LSE/loss + Pass2 BuildDz + dH cast (AscendC Vector).
 */
#ifndef CHUNK_LOSS_VEC_OP_ARCH22_H_
#define CHUNK_LOSS_VEC_OP_ARCH22_H_

#include "chunk_loss_common_arch22.h"

namespace NsChunkLoss {

template <class Element, uint32_t TileM = kTileMDefault, bool kPreloadZ = true, bool kFullLoadH = true,
          bool kCallbackZ = false, bool kBatchZ = false, bool kWsNz = kWsNzDefault>
class VecOp {
public:
    static constexpr uint32_t kTileM = TileM;
    static constexpr uint32_t kHalfM = TileM / 2u;
    static constexpr bool kUsePreloadZ = kPreloadZ;
    static constexpr bool kUseFullLoadH = kFullLoadH;
    static constexpr bool kUseCallbackZ = true; // Pass1 uses callback-style AicDone
    static constexpr bool kUseBatchZ = kBatchZ;
    static constexpr bool kUseWsNz = kWsNz;
    // FAG-style NZ helpers: elems per 32B block / C0 fractal.
    static constexpr uint32_t kElePerBlk = kUbBlockBytes / static_cast<uint32_t>(sizeof(Element));
    static constexpr uint32_t kVecRepeat = 8u;

    // NZ GM row pitch is C0 (fractal), ND pitch is TileN.
    CHUNK_LOSS_DEVICE
    static uint64_t WsRowOff(uint32_t rowBegin)
    {
        if constexpr (kUseWsNz) {
            return static_cast<uint64_t>(rowBegin) * kC0Size;
        }
        return static_cast<uint64_t>(rowBegin) * kTileN;
    }

    CHUNK_LOSS_DEVICE
    void Process(Params const& params)
    {
        uint32_t sub = AscendC::GetSubBlockIdx();
        uint32_t core = AscendC::GetBlockIdx() / AscendC::GetSubBlockNum();
        uint32_t nSplit = params.nSplit < 1u ? 1u : params.nSplit;
        uint32_t mTiles = (params.m + kTileM - 1) / kTileM;
        if (mTiles == 0) {
            mTiles = 1;
        }
        const uint32_t mTileRows = params.mTileRows == 0u || params.mTileRows > kTileM ? kTileM : params.mTileRows;
        uint32_t nTiles = (params.v + kTileN - 1) / kTileN;
        uint32_t hTiles = (params.h + kTileH - 1) / kTileH;
        float invAlpha = params.alpha; // scale factor: loss/dZ *= alpha
        float acc = 0.0f;
        float accCorrection = 0.0f;

        // 单一 UB 池：logits | reduce(max/sum) | brcb | preMax/preSum/keep | scratch | dz
        constexpr uint32_t kReduceFloats = (kHalfM * kTileN / kDataPerRepeat) * 2u;
        constexpr uint32_t kOffMax = kHalfM * kTileN;
        constexpr uint32_t kOffSum = kOffMax + kReduceFloats;
        constexpr uint32_t kOffBrcb = kOffSum + kReduceFloats;
        constexpr uint32_t kOffPreMax = kOffBrcb + kHalfM * 8u;
        constexpr uint32_t kOffPreSum = kOffPreMax + kHalfM;
        constexpr uint32_t kOffKeep = kOffPreSum + kHalfM;
        constexpr uint32_t kOffScratch = kOffKeep + kHalfM;
        constexpr uint32_t kOffDzBytes = (kOffScratch + 32u) * static_cast<uint32_t>(sizeof(float));
        constexpr uint32_t kOffScaleBytes = kOffDzBytes + kHalfM * kTileN * static_cast<uint32_t>(sizeof(Element));
        constexpr uint32_t kUbBytes = kOffScaleBytes + kHalfM * kUbBlockBytes;

        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECCALC> bufUb;
        pipe.InitBuffer(bufUb, kUbBytes);

        auto logits = bufUb.GetWithOffset<float>(kHalfM * kTileN, 0);
        auto maxTensor = bufUb.GetWithOffset<float>(kReduceFloats, kOffMax * sizeof(float));
        auto sumTensor = bufUb.GetWithOffset<float>(kReduceFloats, kOffSum * sizeof(float));
        auto brcbMax = bufUb.GetWithOffset<float>(kHalfM * 8u, kOffBrcb * sizeof(float));
        auto preMax = bufUb.GetWithOffset<float>(kHalfM, kOffPreMax * sizeof(float));
        auto preSum = bufUb.GetWithOffset<float>(kHalfM, kOffPreSum * sizeof(float));
        auto keepMax = bufUb.GetWithOffset<float>(kHalfM, kOffKeep * sizeof(float));
        auto scratch = bufUb.GetWithOffset<float>(32u, kOffScratch * sizeof(float));
        auto dzUb = bufUb.GetWithOffset<Element>(kHalfM * kTileN, kOffDzBytes);
        auto brcbScale = bufUb.GetWithOffset<float>(kHalfM * 8u, kOffScaleBytes);

        AscendC::GlobalTensor<float> gmLogit;
        AscendC::GlobalTensor<float> gmZ;
        AscendC::GlobalTensor<Element> gmDz;
        AscendC::GlobalTensor<float> gmDhAcc;
        AscendC::GlobalTensor<int64_t> gmLabel;
        AscendC::GlobalTensor<float> gmPartial;
        AscendC::GlobalTensor<float> gmState;
        AscendC::GlobalTensor<float> gmLoss;
        AscendC::GlobalTensor<float> gmMaxOut;
        AscendC::GlobalTensor<float> gmSumOut;
        AscendC::GlobalTensor<Element> gmDH;
        uint64_t floatBase = FloatBaseBytes(params.aicNum, kTileM);
        gmLogit.SetGlobalBuffer((__gm__ float*)params.workspace);
        gmZ.SetGlobalBuffer(
            (__gm__ float*)(params.workspace + ZFullBytesOffset(params.aicNum, params.h, kTileM, mTiles, nSplit)));
        if (StreamZCheckpoint(params)) {
            gmZ.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        gmDz.SetGlobalBuffer(
            (__gm__ Element*)(params.workspace + DzBytesOffset(params.aicNum, params.h, params.v, kTileM, mTiles,
                                                               nSplit, params.rematZ, params.logitAsZ)));
        gmDhAcc.SetGlobalBuffer((__gm__ float*)(params.workspace + floatBase) +
                                DhAccOffsetFloats(params.aicNum, kTileM));
        gmLabel.SetGlobalBuffer((__gm__ int64_t*)params.labels);
        gmPartial.SetGlobalBuffer((__gm__ float*)(params.workspace + floatBase) +
                                  PartialOffsetFloats(params.aicNum, params.h, kTileM, mTiles, nSplit));
        gmState.SetGlobalBuffer((__gm__ float*)(params.workspace + floatBase) +
                                StatePartialOffsetFloats(params.aicNum, params.h, kTileM, mTiles, nSplit));
        gmLoss.SetGlobalBuffer((__gm__ float*)params.loss);
        gmMaxOut.SetGlobalBuffer((__gm__ float*)params.maxOut);
        gmSumOut.SetGlobalBuffer((__gm__ float*)params.sumOut);
        gmDH.SetGlobalBuffer((__gm__ Element*)params.dH);

        uint32_t mtBegin = 0;
        uint32_t mtStep = 1;
        uint32_t ni = 0;
        uint32_t ntStep = 1;
        bool active = true;
        if (nSplit > 1u) {
            if (core >= params.aicNum) {
                active = false;
            } else {
                mtBegin = core % mTiles;
                mtStep = mTiles;
                ni = core / mTiles;
                ntStep = nSplit + (mtBegin < params.aicNum - mTiles * nSplit ? 1u : 0u);
            }
        } else {
            mtBegin = core;
            mtStep = params.aicNum;
            ni = 0;
            ntStep = 1;
        }

        const auto vRange = SelectVTileRange(params, ni, ntStep, nTiles);
        if (active) {
            for (uint32_t mt = mtBegin; mt < mTiles; mt += mtStep) {
                uint32_t m0 = mt * mTileRows;
                uint32_t actualM = m0 + mTileRows <= params.m ? mTileRows : params.m - m0;
                // Give the first vector subcore the extra row so it stays active for M=1.
                uint32_t half = (actualM + 1u) / 2u;
                uint32_t rowBegin = sub == 0 ? 0 : half;
                uint32_t rows = sub == 0 ? half : (actualM - half);
                // The second-level sum reduction splits the repeats on 32-byte boundaries.
                // An odd row count needs one initialized padding row in UB.
                const uint32_t reduceRows = (rows + 1u) & ~1u;

                bool valid[kHalfM];
                bool gotTarget[kHalfM];
                float targetLogit[kHalfM];
                int64_t labelIds[kHalfM];
                uint32_t targetRows[kHalfM];
                uint32_t targetCount = 0u;
                uint32_t targetCursor = 0u;
                for (uint32_t i = 0; i < kHalfM; ++i) {
                    valid[i] = false;
                    gotTarget[i] = false;
                    targetLogit[i] = 0.0f;
                    labelIds[i] = params.ignoreIndex;
                }
                if (rows > 0) {
                    AscendC::Duplicate(preMax.template ReinterpretCast<int32_t>(), kNegInfBits, reduceRows);
                    AscendC::Duplicate(preSum, 0.0f, reduceRows);
                    // GM labels: DataCopyPad → UB, then once-per-row Local GetValue (no GM GetValue).
                    AscendC::LocalTensor<int64_t> labUb = maxTensor.template ReinterpretCast<int64_t>();
                    AscendC::DataCopyPadExtParams<int64_t> labPad{false, 0, 0, static_cast<int64_t>(0)};
                    AscendC::DataCopyPad(labUb, gmLabel[m0 + rowBegin],
                                         {1, static_cast<uint32_t>(rows * sizeof(int64_t)), 0, 0, 0}, labPad);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                    for (uint32_t i = 0; i < rows; ++i) {
                        labelIds[i] = labUb.GetValue(i);
                        valid[i] = labelIds[i] != params.ignoreIndex && labelIds[i] >= 0 &&
                                   labelIds[i] < static_cast<int64_t>(params.v);
                        if (valid[i]) {
                            const uint32_t nt = static_cast<uint32_t>(labelIds[i]) / kTileN;
                            if (nt >= vRange.begin && nt < vRange.end && (nt - vRange.begin) % vRange.step == 0u) {
                                uint32_t pos = targetCount++;
                                while (pos > 0u && labelIds[targetRows[pos - 1u]] > labelIds[i]) {
                                    targetRows[pos] = targetRows[pos - 1u];
                                    --pos;
                                }
                                targetRows[pos] = i;
                            }
                        }
                    }
                }

                const bool useZFull = nSplit > 1u || (params.rematZ == 0u && params.logitAsZ == 0u);
                uint32_t vPad = ZFullVPad(params.v);
                uint64_t zBase = (nSplit > 1u) ? static_cast<uint64_t>(mt) * kTileM * vPad :
                                                 static_cast<uint64_t>(core) * kTileM * vPad;
                uint32_t tileIter = 0;
                for (uint32_t nt = vRange.begin; nt < vRange.end; nt += vRange.step) {
                    uint32_t stage = tileIter & (kStages - 1u);
                    // In batched mode one flag publishes two logits tiles or the final singleton.
                    if constexpr (kUseBatchZ) {
                        if ((tileIter & 1u) == 0u) {
                            CcWait(kFlagAicDone);
                        }
                    } else {
                        CcWait(kFlagAicDone);
                    }
                    uint32_t n0 = nt * kTileN;
                    uint32_t actualN = n0 + kTileN <= params.v ? kTileN : params.v - n0;
                    uint64_t slot = (static_cast<uint64_t>(core) * kStages + stage) * kTileM * kTileN;
                    if (rows > 0) {
                        const uint64_t rowOffset = static_cast<uint64_t>(rowBegin) * kTileN;
                        const uint64_t zOffset = zBase + static_cast<uint64_t>(nt) * kTileM * kTileN;
                        const auto source = useZFull ? gmZ[zOffset + rowOffset] : gmLogit[slot + rowOffset];
                        CopyLogits(logits, source, rows, actualN);
                        CcSet<PIPE_MTE2>(FlagAivFree(stage));
                        if (params.skipCe == 0u) {
                            const uint32_t firstTarget = targetCursor;
                            const int64_t tileEnd = static_cast<int64_t>(n0) + actualN;
                            while (targetCursor < targetCount && labelIds[targetRows[targetCursor]] < tileEnd) {
                                ++targetCursor;
                            }
                            if (firstTarget != targetCursor) {
                                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                                for (uint32_t k = firstTarget; k < targetCursor; ++k) {
                                    const uint32_t row = targetRows[k];
                                    const uint32_t col = static_cast<uint32_t>(labelIds[row]) - n0;
                                    targetLogit[row] = logits.GetValue(row * kTileN + col);
                                    gotTarget[row] = true;
                                }
                            }
                            if (reduceRows != rows) {
                                AscendC::Duplicate(logits[rows * kTileN], 0.0f, kTileN);
                                AscendC::PipeBarrier<PIPE_V>();
                            }
                            OnlineMax(logits, maxTensor, preMax, reduceRows);
                            AscendC::Adds(keepMax, maxTensor, 0.0f, reduceRows);
                            OnlineSum(logits, sumTensor, brcbMax, preMax, preSum, maxTensor, reduceRows);
                            AscendC::Adds(preMax, keepMax, 0.0f, reduceRows);
                            AscendC::Adds(preSum, sumTensor, 0.0f, reduceRows);
                        }
                    } else {
                        CcSet<PIPE_MTE2>(FlagAivFree(stage));
                    }
                    ++tileIter;
                }
                // Publish each V shard's softmax state before the cross-core merge.
                if (nSplit > 1u) {
                    if (params.skipCe == 0u && rows > 0) {
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                        AscendC::DataCopyPad(gmState[static_cast<uint64_t>(core) * kTileM + rowBegin], preMax,
                                             {1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0});
                        AscendC::DataCopyPad(gmState[static_cast<uint64_t>(params.aicNum) * kTileM +
                                                     static_cast<uint64_t>(core) * kTileM + rowBegin],
                                             preSum, {1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0});
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                    }
                    SoftSyncAll();
                }
                if (params.skipCe == 0u && nSplit > 1u) {
                    if (rows > 0) {
                        // logits UB: [nSplit][kHalfM] max | [nSplit][kHalfM] sum
                        // Fits while 2*nSplit*kHalfM <= kHalfM*kTileN (host caps nSplit <= TileN/2).
                        AscendC::LocalTensor<float> mBuf = logits;
                        AscendC::LocalTensor<float> sBuf = logits[ntStep * kHalfM];
                        AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
                        for (uint32_t c = 0; c < ntStep; ++c) {
                            uint32_t sib = mt + c * mTiles;
                            AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0};
                            AscendC::DataCopyPad(mBuf[c * kHalfM],
                                                 gmState[static_cast<uint64_t>(sib) * kTileM + rowBegin], cp, pad);
                            AscendC::DataCopyPad(sBuf[c * kHalfM],
                                                 gmState[static_cast<uint64_t>(params.aicNum) * kTileM +
                                                         static_cast<uint64_t>(sib) * kTileM + rowBegin],
                                                 cp, pad);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                        // Rescale each sibling's sum to the merged maximum before accumulation.
                        AscendC::LocalTensor<float> t0 = keepMax;
                        AscendC::LocalTensor<float> t1 = maxTensor;
                        AscendC::Adds(preMax, mBuf, 0.0f, rows);
                        AscendC::Adds(preSum, sBuf, 0.0f, rows);
                        AscendC::PipeBarrier<PIPE_V>();
                        for (uint32_t c = 1; c < ntStep; ++c) {
                            AscendC::Max(t1, preMax, mBuf[c * kHalfM], rows);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Sub(t0, preMax, t1, rows);
                            AscendC::Sub(preMax, mBuf[c * kHalfM], t1, rows);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Exp(t0, t0, rows);
                            AscendC::Exp(preMax, preMax, rows);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Mul(t0, preSum, t0, rows);
                            AscendC::Mul(preMax, sBuf[c * kHalfM], preMax, rows);
                            AscendC::PipeBarrier<PIPE_V>();
                            AscendC::Add(preSum, t0, preMax, rows);
                            AscendC::Adds(preMax, t1, 0.0f, rows);
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                    }
                }

                if (params.skipCe == 0u && rows > 0) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    // The first V sibling writes the merged maxima and sums.
                    if (params.skipMaxSum == 0u && (nSplit == 1u || ni == 0u)) {
                        AscendC::DataCopyPad(gmMaxOut[m0 + rowBegin], preMax,
                                             {1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0});
                        AscendC::DataCopyPad(gmSumOut[m0 + rowBegin], preSum,
                                             {1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0});
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    // Vector Ln + masked nll reduce. Clamp non-positive preSum before Ln
                    // so ignore_index / empty rows do not produce -inf (preSum itself kept).
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                    for (uint32_t i = 0; i < rows; ++i) {
                        float s = preSum.GetValue(i);
                        keepMax.SetValue(i, (valid[i] && s > 0.0f) ? s : 1.0f);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                    AscendC::Ln(keepMax, keepMax, rows);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(maxTensor, preMax, keepMax, rows);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Duplicate(sumTensor, 0.0f, rows);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                    for (uint32_t i = 0; i < rows; ++i) {
                        if (valid[i] && gotTarget[i]) {
                            sumTensor.SetValue(i, targetLogit[i]);
                        }
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                    AscendC::Sub(maxTensor, maxTensor, sumTensor, rows);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                    for (uint32_t i = 0; i < rows; ++i) {
                        if (!valid[i] || !gotTarget[i]) {
                            maxTensor.SetValue(i, 0.0f);
                        }
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                    AscendC::WholeReduceSum(scratch, maxTensor, static_cast<uint64_t>(rows), 1, 1, 1, 8);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
                    AddLoss(scratch.GetValue(0), acc, accCorrection);
                }

                if (params.skipCe == 0u && rows > 0) {
                    PackDzRowScale(keepMax, preSum, valid, rows, invAlpha);
                    const auto repeats = static_cast<uint8_t>((rows + 7u) / 8u);
                    AscendC::Brcb(brcbMax, preMax, repeats, {1, 8});
                    AscendC::Brcb(brcbScale, keepMax, repeats, {1, 8});
                    AscendC::PipeBarrier<PIPE_V>();
                }
                targetCursor = 0u;

                uint64_t dzCore = static_cast<uint64_t>(core) * kStages * kTileM * kTileN;
                tileIter = 0;
                if (params.rematZ != 0u) {
                    // RematZ: Wait AIC remat into logit banks; no ZFull LoadZ.
                    for (uint32_t nt = vRange.begin; nt < vRange.end; nt += vRange.step) {
                        uint32_t n0 = nt * kTileN;
                        uint32_t actualN = n0 + kTileN <= params.v ? kTileN : params.v - n0;
                        uint32_t bank = tileIter & 1u;
                        uint64_t dzSlot = dzCore + static_cast<uint64_t>(bank) * kTileM * kTileN;
                        uint64_t slot = (static_cast<uint64_t>(core) * kStages + bank) * kTileM * kTileN;
                        CcWait(FlagRemat(bank));
                        if (rows > 0) {
                            CopyLogits(logits, gmLogit[slot + static_cast<uint64_t>(rowBegin) * kTileN], rows, actualN);
                            BuildDz(logits, dzUb, brcbMax, brcbScale, valid, labelIds, targetRows, targetCount,
                                    targetCursor, rows, actualN, n0, invAlpha);
                            StoreDz(gmDz, dzUb, logits, dzSlot + WsRowOff(rowBegin), rows, actualN);
                        }
                        CcSet<PIPE_MTE3>(FlagAivFreeP2(bank));
                        // 每 N-tile drain Temp，避免 nTiles 较大时 FFTS credit 溢出。
                        CcWait(FlagTemp());
                        ++tileIter;
                    }
                } else if (params.logitAsZ != 0u) {
                    // Read the FP32 logits from the first-pass staging slots before releasing each dZ bank.
                    for (uint32_t nt = vRange.begin; nt < vRange.end; nt += vRange.step) {
                        uint32_t n0 = nt * kTileN;
                        uint32_t actualN = n0 + kTileN <= params.v ? kTileN : params.v - n0;
                        uint32_t bank = tileIter & (kStages - 1u);
                        uint64_t dzSlot = dzCore + static_cast<uint64_t>(bank) * kTileM * kTileN;
                        uint64_t slot = (static_cast<uint64_t>(core) * kStages + bank) * kTileM * kTileN;
                        CcWait(FlagRemat(bank));
                        if (rows > 0) {
                            // Pass1 CE/NLL 会覆盖 UB，此处重新加载 logits。
                            CopyLogits(logits, gmLogit[slot + static_cast<uint64_t>(rowBegin) * kTileN], rows, actualN);
                            BuildDz(logits, dzUb, brcbMax, brcbScale, valid, labelIds, targetRows, targetCount,
                                    targetCursor, rows, actualN, n0, invAlpha);
                            StoreDz(gmDz, dzUb, logits, dzSlot + WsRowOff(rowBegin), rows, actualN);
                        }
                        CcSet<PIPE_MTE3>(FlagAivFreeP2(bank));
                        CcWait(FlagTemp());
                        ++tileIter;
                    }
                } else {
                    // Read each tile from the FP32 checkpoint and publish dZ through the rotating banks.
                    for (uint32_t nt = vRange.begin; nt < vRange.end; nt += vRange.step) {
                        uint32_t n0 = nt * kTileN;
                        uint32_t actualN = n0 + kTileN <= params.v ? kTileN : params.v - n0;
                        uint32_t bank = tileIter & (kStages - 1u);
                        uint64_t dzSlot = dzCore + static_cast<uint64_t>(bank) * kTileM * kTileN;
                        if (rows > 0) {
                            const uint64_t zOffset = zBase + (static_cast<uint64_t>(nt) * kTileM + rowBegin) * kTileN;
                            const bool buildDz = params.skipCe == 0u;
                            CopyLogits(logits, gmZ[zOffset], rows, actualN, buildDz ? kPadLogit : 0.0f);
                            if (buildDz) {
                                BuildDz(logits, dzUb, brcbMax, brcbScale, valid, labelIds, targetRows, targetCount,
                                        targetCursor, rows, actualN, n0, invAlpha);
                            } else {
                                // The diagnostic path feeds the logits to the gradient GEMM.
                                AscendC::Cast(dzUb, logits, AscendC::RoundMode::CAST_RINT, rows * kTileN);
                                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                            }
                        }
                        // The checkpoint is immutable. Build dZ before taking the GM slot credit.
                        if (tileIter != 0u) {
                            CcWait(FlagTemp());
                        }
                        CcWait(FlagRemat(bank));
                        if (rows > 0) {
                            StoreDz(gmDz, dzUb, logits, dzSlot + WsRowOff(rowBegin), rows, actualN);
                        }
                        CcSet<PIPE_MTE3>(FlagAivFreeP2(bank));
                        ++tileIter;
                    }
                    if (tileIter != 0u) {
                        CcWait(FlagTemp());
                    }
                }
                if (nSplit > 1u) {
                    SoftSyncAll();
                }
                if (rows > 0) {
                    if (nSplit == 1u) {
                        StoreReducedDh<kTileH>(params, gmDhAcc, gmDH, logits, dzUb, core, 0u, 1u, 0u, m0, rowBegin,
                                               rows);
                    } else if (ntStep * (kTileH / 2u) > params.h) {
                        // Give each V sibling an output tile when H is small.
                        StoreReducedDh<kTileH / 4u>(params, gmDhAcc, gmDH, logits, dzUb, mt, mTiles, ntStep, ni, m0,
                                                    rowBegin, rows);
                    } else {
                        StoreReducedDh<kTileH / 2u>(params, gmDhAcc, gmDH, logits, dzUb, mt, mTiles, ntStep, ni, m0,
                                                    rowBegin, rows);
                    }
                }
            }
        } else if (nSplit > 1u) {
            // Idle vector cores still participate in both barriers used by the active cores.
            SoftSyncAll(); // after publishing the Pass1 softmax state
            SoftSyncAll(); // before dH store
        }

        AscendC::Duplicate(scratch, 0.0f, kPartialStride);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        // Deterministic loss: private partial + SyncAll + core0 fixed-index reduce (no AtomicAdd).
        scratch.SetValue(0, acc);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::DataCopy(gmPartial[(core * kStages + sub) * kPartialStride], scratch, kPartialStride);
        SoftSyncAll();
        if (core == 0 && sub == 0) {
            uint32_t nPartial = params.aicNum * kStages;
            AscendC::DataCopy(logits, gmPartial, nPartial * kPartialStride);
            const float total = ReduceLossPartials(logits, sumTensor, nPartial);
            scratch.SetValue(0, total * params.alpha);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::DataCopyPad(gmLoss, scratch, {1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0});
        }
    }

private:
    // Compensate for the roundoff in the fixed-order loss reductions.
    CHUNK_LOSS_DEVICE static void AddLoss(float value, float& sum, float& correction)
    {
        const float corrected = value - correction;
        const float next = sum + corrected;
        correction = (next - sum) - corrected;
        sum = next;
    }

    CHUNK_LOSS_DEVICE static float ReduceLossPartials(const AscendC::LocalTensor<float>& partials,
                                                      AscendC::LocalTensor<float>& groups, uint32_t count)
    {
        // A single AIC has two partials. One FP32 addition rounds their sum once.
        if (count == kStages) {
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            return partials.GetValue(0) + partials.GetValue(kPartialStride);
        }

        // Each partial occupies one UB block with zeros after its first element.
        // Reduce four blocks per vector repeat, then sum the group totals in fixed order.
        constexpr uint32_t kPartialsPerGroup = 4u;
        constexpr uint32_t kGroupFloats = kPartialsPerGroup * kPartialStride;
        const uint32_t fullGroups = count / kPartialsPerGroup;
        const uint32_t tail = count % kPartialsPerGroup;
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        if (fullGroups != 0u) {
            AscendC::WholeReduceSum(groups, partials, static_cast<uint64_t>(kGroupFloats), fullGroups, 1, 1,
                                    kPartialsPerGroup);
        }
        if (tail != 0u) {
            AscendC::WholeReduceSum(groups[fullGroups], partials[fullGroups * kGroupFloats],
                                    static_cast<uint64_t>(tail * kPartialStride), 1, 1, 1, kPartialsPerGroup);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        float total = 0.0f;
        float correction = 0.0f;
        const uint32_t groupCount = fullGroups + static_cast<uint32_t>(tail != 0u);
        for (uint32_t i = 0; i < groupCount; ++i) {
            AddLoss(groups.GetValue(i), total, correction);
        }
        return total;
    }

    template <uint32_t TileH>
    CHUNK_LOSS_DEVICE static void StoreReducedDh(Params const& params, const AscendC::GlobalTensor<float>& gmDhAcc,
                                                 const AscendC::GlobalTensor<Element>& gmDH,
                                                 AscendC::LocalTensor<float>& sum,
                                                 AscendC::LocalTensor<Element>& output, uint32_t firstCore,
                                                 uint32_t coreStep, uint32_t siblings, uint32_t ni, uint32_t m0,
                                                 uint32_t rowBegin, uint32_t rows)
    {
        const uint64_t first = DhAccBaseFloats(firstCore, kTileM, params.h);
        const uint64_t coreStride = DhAccBaseFloats(coreStep, kTileM, params.h);
        for (uint64_t h0 = static_cast<uint64_t>(ni) * TileH; h0 < params.h; h0 += siblings * TileH) {
            const uint32_t actualH = static_cast<uint32_t>(params.h - h0 < TileH ? params.h - h0 : TileH);
            const uint32_t count = rows * TileH;
            LoadDhTile<TileH>(sum, gmDhAcc, first, rowBegin, rows, h0, actualH, params.h);
            if constexpr (TileH == kTileH) {
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            } else {
                // Load two partials per fence. Reuse the cast buffer as temporary FP32 storage.
                auto partial = sum[kHalfM * TileH];
                auto next = output.template ReinterpretCast<float>();
                for (uint32_t si = 1u; si < siblings; si += 2u) {
                    const uint64_t base = first + si * coreStride;
                    const bool hasNext = si + 1u < siblings;
                    LoadDhTile<TileH>(partial, gmDhAcc, base, rowBegin, rows, h0, actualH, params.h);
                    if (hasNext) {
                        LoadDhTile<TileH>(next, gmDhAcc, base + coreStride, rowBegin, rows, h0, actualH, params.h);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::Add(sum, sum, partial, count);
                    if (hasNext) {
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add(sum, sum, next, count);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                }
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(output, sum, AscendC::RoundMode::CAST_RINT, count);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            StoreDhElem<TileH>(gmDH, output, static_cast<uint64_t>(m0 + rowBegin) * params.h + h0, rows, actualH,
                               params.h);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
        }
    }

    template <uint32_t TileH>
    CHUNK_LOSS_DEVICE static void LoadDhTile(AscendC::LocalTensor<float>& ub, AscendC::GlobalTensor<float> gmDhAcc,
                                             uint64_t dhBase, uint32_t rowBegin, uint32_t rows, uint64_t h0,
                                             uint32_t actualH, uint32_t h)
    {
        AscendC::GlobalTensor<float> src = gmDhAcc[dhBase + static_cast<uint64_t>(rowBegin) * h + h0];
        if (actualH == TileH && h == TileH) {
            AscendC::DataCopy(ub, src, rows * TileH);
            return;
        }
        if (h - actualH > UINT32_MAX / sizeof(float)) {
            AscendC::DataCopyPadExtParams<float> noPad{false, 0, 0, 0.0f};
            for (uint32_t r = 0; r < rows; ++r) {
                AscendC::DataCopyPad(ub[r * TileH], src[static_cast<uint64_t>(r) * h],
                                     {1, static_cast<uint32_t>(actualH * sizeof(float)), 0, 0, 0}, noPad);
            }
            return;
        }
        uint32_t dstGapBlocks = ((TileH - actualH) * sizeof(float)) / kUbBlockBytes;
        AscendC::DataCopyExtParams params{static_cast<uint16_t>(rows), static_cast<uint32_t>(actualH * sizeof(float)),
                                          static_cast<uint32_t>((h - actualH) * sizeof(float)), dstGapBlocks, 0};
        AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
        AscendC::DataCopyPad(ub, src, params, pad);
    }

    template <uint32_t TileH>
    CHUNK_LOSS_DEVICE static void StoreDhElem(AscendC::GlobalTensor<Element> gmDH, AscendC::LocalTensor<Element>& ub,
                                              uint64_t gmOffset, uint32_t rows, uint32_t actualH, uint32_t h)
    {
        AscendC::GlobalTensor<Element> dst = gmDH[gmOffset];
        if (actualH == TileH && h == TileH) {
            AscendC::DataCopy(dst, ub, rows * TileH);
            return;
        }
        bool srcAligned = ((TileH - actualH) * sizeof(Element)) % kUbBlockBytes == 0;
        if (srcAligned && h - actualH <= UINT32_MAX / sizeof(Element)) {
            uint32_t srcGapBlocks = ((TileH - actualH) * sizeof(Element)) / kUbBlockBytes;
            AscendC::DataCopyExtParams params{static_cast<uint16_t>(rows),
                                              static_cast<uint32_t>(actualH * sizeof(Element)), srcGapBlocks,
                                              static_cast<uint32_t>((h - actualH) * sizeof(Element)), 0};
            AscendC::DataCopyPad(dst, ub, params);
            return;
        }
        for (uint32_t r = 0; r < rows; ++r) {
            AscendC::DataCopyPad(dst[static_cast<uint64_t>(r) * h], ub[r * TileH],
                                 {1, static_cast<uint32_t>(actualH * sizeof(Element)), 0, 0, 0});
        }
    }

    // FAG-style: UB NZ (with gaps) → GM NZ (tight). srcStride=1 skips UB gaps.
    CHUNK_LOSS_DEVICE
    static void NzCopyOut(AscendC::GlobalTensor<Element> dst, AscendC::LocalTensor<Element>& src, uint32_t s1,
                          uint32_t s2Align, uint32_t s1InnerAlign)
    {
        AscendC::DataCopyParams p;
        p.blockCount = static_cast<uint16_t>(s2Align / kC0Size);
        p.blockLen = static_cast<uint16_t>(s1 * kC0Size / kElePerBlk);
        p.srcStride = 1;
        p.dstStride = static_cast<uint16_t>(s1InnerAlign * kC0Size / kElePerBlk - p.blockLen);
        AscendC::DataCopy(dst, src, p);
    }

    // ND UB → NZ UB (FAG ND2NZ). dst=nz, src=nd.
    CHUNK_LOSS_DEVICE
    static void Nd2Nz(AscendC::LocalTensor<Element>& dstNz, AscendC::LocalTensor<Element>& srcNd, uint32_t s1,
                      uint32_t s2Align)
    {
        AscendC::CopyRepeatParams rp;
        rp.dstStride = static_cast<uint16_t>(s1 * kC0Size / kElePerBlk + 1);
        rp.srcStride = static_cast<uint16_t>(kC0Size / kElePerBlk);
        rp.dstRepeatSize = static_cast<uint16_t>(kC0Size / kElePerBlk);
        rp.srcRepeatSize = static_cast<uint16_t>(s2Align / kElePerBlk);
        uint16_t c1Repeat = static_cast<uint16_t>(s2Align / kC0Size / kVecRepeat);
        uint16_t c1Remain = static_cast<uint16_t>(s2Align / kC0Size % kVecRepeat);
        // Element is 2B (fp16/bf16); reuse half view for Copy width like FAG.
        auto dstH = dstNz.template ReinterpretCast<half>();
        auto srcH = srcNd.template ReinterpretCast<half>();
        for (uint16_t j = 0; j < c1Repeat; ++j) {
            AscendC::Copy(dstH[j * 8 * (s1 + 1) * kC0Size], srcH[j * 128],
                          static_cast<uint64_t>(kVecRepeat * kElePerBlk), static_cast<uint16_t>(s1), rp);
        }
        if (c1Remain > 0) {
            AscendC::Copy(dstH[c1Repeat * 8 * (s1 + 1) * kC0Size], srcH[c1Repeat * 128],
                          static_cast<uint64_t>(kElePerBlk * c1Remain), static_cast<uint16_t>(s1), rp);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    CHUNK_LOSS_DEVICE
    static uint32_t NzAlignN(uint32_t actualN) { return (actualN + kC0Size - 1u) / kC0Size * kC0Size; }

    CHUNK_LOSS_DEVICE
    static void CopyLogits(AscendC::LocalTensor<float>& logits, AscendC::GlobalTensor<float> gmRows, uint32_t rows,
                           uint32_t actualN, float padValue = kPadLogit)
    {
        // The preceding vector calculation may still access this UB tile.
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        if (actualN == kTileN) {
            AscendC::DataCopy(logits, gmRows, rows * kTileN);
        } else {
            const uint32_t rowBytes = actualN * sizeof(float);
            const uint32_t gapBytes = (kTileN - actualN) * sizeof(float);
            const AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
            if (gapBytes % kUbBlockBytes == 0) {
                AscendC::DataCopyPad(logits, gmRows,
                                     {static_cast<uint16_t>(rows), rowBytes, gapBytes, gapBytes / kUbBlockBytes, 0},
                                     pad);
            } else {
                for (uint32_t row = 0; row < rows; ++row) {
                    AscendC::DataCopyPad(logits[row * kTileN], gmRows[row * kTileN], {1, rowBytes, 0, 0, 0}, pad);
                }
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        if (actualN < kTileN) {
            FillPadLogit(logits, rows, actualN, padValue);
        }
    }

    // 列 pad 为 kPadLogit：32B 对齐处 Duplicate；非对齐先标量补齐到 align8。
    CHUNK_LOSS_DEVICE
    static void FillPadLogit(AscendC::LocalTensor<float>& logits, uint32_t rows, uint32_t actualN, float padValue)
    {
        if (actualN >= kTileN) {
            return;
        }
        uint32_t align0 = (actualN + 7u) & ~7u;
        if (align0 > kTileN) {
            align0 = kTileN;
        }
        if (align0 > actualN) {
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            for (uint32_t r = 0; r < rows; ++r) {
                for (uint32_t c = actualN; c < align0; ++c) {
                    logits.SetValue(r * kTileN + c, padValue);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
        }
        if (align0 < kTileN) {
            uint32_t pad = kTileN - align0;
            for (uint32_t r = 0; r < rows; ++r) {
                AscendC::Duplicate(logits[r * kTileN + align0], padValue, pad);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    // Zero pad cols (BuildDz). Same hybrid align rule as FillPadLogit.
    // Caller must have drained PIPE_V→S before entry when using the scalar head path.
    CHUNK_LOSS_DEVICE
    static void FillPadZero(AscendC::LocalTensor<float>& logits, uint32_t rows, uint32_t actualN, bool const* valid)
    {
        if (actualN >= kTileN) {
            return;
        }
        uint32_t align0 = (actualN + 7u) & ~7u;
        if (align0 > kTileN) {
            align0 = kTileN;
        }
        if (align0 > actualN) {
            for (uint32_t r = 0; r < rows; ++r) {
                if (!valid[r]) {
                    continue;
                }
                for (uint32_t c = actualN; c < align0; ++c) {
                    logits.SetValue(r * kTileN + c, 0.0f);
                }
            }
        }
        if (align0 < kTileN) {
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
            uint32_t pad = kTileN - align0;
            for (uint32_t r = 0; r < rows; ++r) {
                if (!valid[r]) {
                    continue;
                }
                AscendC::Duplicate(logits[r * kTileN + align0], 0.0f, pad);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
    }

    // logits already hold exp(z-m) from OnlineSum (SingleN even-row full tile).
    // brcbMax/keepMax: same Brcb-scale scratch as BuildDz (caller passes reduce temps).
    CHUNK_LOSS_DEVICE
    static void BuildDzFromExp(AscendC::LocalTensor<float>& logits, AscendC::LocalTensor<Element>& dzUb,
                               AscendC::LocalTensor<float>& preSum, AscendC::LocalTensor<float>& brcbMax,
                               AscendC::LocalTensor<float>& keepMax, bool const* valid, int64_t const* labelIds,
                               uint32_t rows, uint32_t actualN, uint32_t n0, float invAlpha)
    {
        PackDzRowScale(keepMax, preSum, valid, rows, invAlpha);
        uint8_t repeatSub = static_cast<uint8_t>(rows);
        AscendC::BinaryRepeatParams rp{1, 1, 0, 32, 32, 1};
        AscendC::Brcb(brcbMax, keepMax, static_cast<uint8_t>((rows + 7) / 8), {1, 8});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(logits, logits, brcbMax, static_cast<uint64_t>(kDataPerRepeat), repeatSub, rp);
        AscendC::Mul(logits[kDataPerRepeat], logits[kDataPerRepeat], brcbMax, static_cast<uint64_t>(kDataPerRepeat),
                     repeatSub, rp);
        AscendC::Mul(logits[kDataPerRepeat * 2], logits[kDataPerRepeat * 2], brcbMax,
                     static_cast<uint64_t>(kDataPerRepeat), repeatSub, rp);
        AscendC::Mul(logits[kDataPerRepeat * 3], logits[kDataPerRepeat * 3], brcbMax,
                     static_cast<uint64_t>(kDataPerRepeat), repeatSub, rp);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        // Sparse onehot — ≤1 col/row; Adds(count=1) needs 32B align → keep Get/SetValue.
        for (uint32_t r = 0; r < rows; ++r) {
            if (!valid[r]) {
                continue;
            }
            int64_t y = labelIds[r];
            int64_t nBegin = static_cast<int64_t>(n0);
            if (y >= nBegin && y < nBegin + static_cast<int64_t>(actualN)) {
                uint32_t col = static_cast<uint32_t>(y - nBegin);
                float v = logits.GetValue(r * kTileN + col);
                logits.SetValue(r * kTileN + col, v - invAlpha);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
        AscendC::Cast(dzUb, logits, AscendC::RoundMode::CAST_RINT, rows * kTileN);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    }

    // keepMax[r] = (valid[r] && preSum[r] > 0) ? invAlpha / preSum[r] : 0
    CHUNK_LOSS_DEVICE
    static void PackDzRowScale(AscendC::LocalTensor<float>& keepMax, AscendC::LocalTensor<float>& preSum,
                               bool const* valid, uint32_t rows, float invAlpha)
    {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        for (uint32_t r = 0; r < rows; ++r) {
            float s = preSum.GetValue(r);
            float scale = (valid[r] && s > 0.0f) ? (invAlpha / s) : 0.0f;
            keepMax.SetValue(r, scale);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
    }

    CHUNK_LOSS_DEVICE
    static void BuildDz(AscendC::LocalTensor<float>& logits, AscendC::LocalTensor<Element>& dzUb,
                        AscendC::LocalTensor<float>& brcbMax, AscendC::LocalTensor<float>& brcbScale, const bool* valid,
                        const int64_t* labelIds, const uint32_t* targetRows, uint32_t targetCount,
                        uint32_t& targetCursor, uint32_t rows, uint32_t actualN, uint32_t n0, float invAlpha)
    {
        // dZ = alpha * ((exp(z - m) / s) - onehot)  on valid rows; else 0.
        uint8_t repeatSub = static_cast<uint8_t>(rows);
        AscendC::BinaryRepeatParams rp{1, 1, 0, 32, 32, 1};
        AscendC::Sub(logits, logits, brcbMax, static_cast<uint64_t>(kDataPerRepeat), repeatSub, rp);
        AscendC::Sub(logits[kDataPerRepeat], logits[kDataPerRepeat], brcbMax, static_cast<uint64_t>(kDataPerRepeat),
                     repeatSub, rp);
        AscendC::Sub(logits[kDataPerRepeat * 2], logits[kDataPerRepeat * 2], brcbMax,
                     static_cast<uint64_t>(kDataPerRepeat), repeatSub, rp);
        AscendC::Sub(logits[kDataPerRepeat * 3], logits[kDataPerRepeat * 3], brcbMax,
                     static_cast<uint64_t>(kDataPerRepeat), repeatSub, rp);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(logits, logits, rows * kTileN);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(logits, logits, brcbScale, static_cast<uint64_t>(kDataPerRepeat), repeatSub, rp);
        AscendC::Mul(logits[kDataPerRepeat], logits[kDataPerRepeat], brcbScale, static_cast<uint64_t>(kDataPerRepeat),
                     repeatSub, rp);
        AscendC::Mul(logits[kDataPerRepeat * 2], logits[kDataPerRepeat * 2], brcbScale,
                     static_cast<uint64_t>(kDataPerRepeat), repeatSub, rp);
        AscendC::Mul(logits[kDataPerRepeat * 3], logits[kDataPerRepeat * 3], brcbScale,
                     static_cast<uint64_t>(kDataPerRepeat), repeatSub, rp);
        const int64_t tileEnd = static_cast<int64_t>(n0) + actualN;
        const uint32_t firstTarget = targetCursor;
        while (targetCursor < targetCount && labelIds[targetRows[targetCursor]] < tileEnd) {
            ++targetCursor;
        }
        if (actualN < kTileN) {
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
            FillPadZero(logits, rows, actualN, valid);
        }
        if (firstTarget != targetCursor) {
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
            for (uint32_t k = firstTarget; k < targetCursor; ++k) {
                const uint32_t row = targetRows[k];
                const uint32_t col = static_cast<uint32_t>(labelIds[row]) - n0;
                const uint32_t off = row * kTileN + col;
                // For two classes the derivatives are exact opposites. Avoid cancellation
                // in p_target - 1 before rounding dZ. A two-column tail is not binary.
                const float gradient = (n0 == 0u && actualN == 2u) ? -logits.GetValue(row * kTileN + (1u - col)) :
                                                                     logits.GetValue(off) - invAlpha;
                logits.SetValue(off, gradient);
            }
        }
        if (actualN < kTileN || firstTarget != targetCursor) {
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(dzUb, logits, AscendC::RoundMode::CAST_RINT, rows * kTileN);
        // Hand off to MTE3 store: caller WaitFlag(V_MTE3) then DataCopy (cast∥prep overlap).
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    }

    CHUNK_LOSS_DEVICE
    static void StoreDz(AscendC::GlobalTensor<Element>& gmDz, AscendC::LocalTensor<Element>& dzUb,
                        AscendC::LocalTensor<float>& logitsTmp, uint64_t dzOff, uint32_t rows, uint32_t actualN)
    {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        if constexpr (kUseWsNz) {
            // ND in dzUb → ND2NZ into logits tmp (fits gaps) → NzCopyOut strips gaps to GM.
            uint32_t s2 = (actualN >= kTileN) ? kTileN : NzAlignN(actualN);
            auto tmpNz = logitsTmp.template ReinterpretCast<Element>();
            Nd2Nz(tmpNz, dzUb, rows, s2);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            NzCopyOut(gmDz[dzOff], tmpNz, rows, s2, kTileM);
        } else {
            (void)logitsTmp;
            (void)actualN;
            uint32_t dzCount = ((rows * kTileN * sizeof(Element) + 31u) / kUbBlockBytes) * 32u / sizeof(Element);
            AscendC::DataCopy(gmDz[dzOff], dzUb, dzCount);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }

    CHUNK_LOSS_DEVICE
    static void OnlineMax(AscendC::LocalTensor<float>& logits, AscendC::LocalTensor<float>& maxTensor,
                          AscendC::LocalTensor<float>& preMax, uint32_t rows)
    {
        int32_t repeatTimes = static_cast<int32_t>(rows * kTileN / kDataPerRepeat);
        if (repeatTimes > kMaxReduceRepeat) {
            int32_t first = (repeatTimes / 2 + 7) / 8 * 8;
            int32_t second = repeatTimes - first;
            AscendC::WholeReduceMax(maxTensor, logits, static_cast<uint64_t>(kDataPerRepeat), first, 1, 1, 8);
            AscendC::WholeReduceMax(maxTensor[first * 2], logits[first * kDataPerRepeat],
                                    static_cast<uint64_t>(kDataPerRepeat), second, 1, 1, 8);
        } else {
            AscendC::WholeReduceMax(maxTensor, logits, static_cast<uint64_t>(kDataPerRepeat), repeatTimes, 1, 1, 8);
        }
        AscendC::PipeBarrier<PIPE_V>();
        uint8_t dupRepeat = static_cast<uint8_t>((rows * 8 + kDataPerRepeat - 1) / kDataPerRepeat);
        uint64_t dupMask[2] = {0b1010101010101010101010101010101010101010101010101010101010101010u, 0};
        AscendC::Duplicate(maxTensor.template ReinterpretCast<int32_t>(), kNegInfBits, dupMask, dupRepeat, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BlockReduceMax(maxTensor, maxTensor, dupRepeat, static_cast<uint64_t>(kDataPerRepeat), 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Max(maxTensor, maxTensor, preMax, rows);
    }

    CHUNK_LOSS_DEVICE
    static void OnlineSum(AscendC::LocalTensor<float>& logits, AscendC::LocalTensor<float>& sumTensor,
                          AscendC::LocalTensor<float>& brcbMax, AscendC::LocalTensor<float>& preMax,
                          AscendC::LocalTensor<float>& preSum, AscendC::LocalTensor<float>& maxTensor, uint32_t rows)
    {
        uint8_t brcbRepeat = static_cast<uint8_t>((rows + 7) / 8);
        AscendC::Brcb(brcbMax, maxTensor, brcbRepeat, {1, 8});
        AscendC::Sub(preMax, preMax, maxTensor, rows);
        // Zero sum early: overlaps Brcb/Sub(preMax); drops a later PipeBarrier.
        AscendC::Duplicate(sumTensor, 0.0f, rows * 8);
        AscendC::PipeBarrier<PIPE_V>();
        uint8_t repeatSub = static_cast<uint8_t>(rows);
        AscendC::BinaryRepeatParams repeatParams{1, 1, 0, 32, 32, 1};
        AscendC::Sub(logits, logits, brcbMax, static_cast<uint64_t>(kDataPerRepeat), repeatSub, repeatParams);
        AscendC::Sub(logits[kDataPerRepeat], logits[kDataPerRepeat], brcbMax, static_cast<uint64_t>(kDataPerRepeat),
                     repeatSub, repeatParams);
        AscendC::Sub(logits[kDataPerRepeat * 2], logits[kDataPerRepeat * 2], brcbMax,
                     static_cast<uint64_t>(kDataPerRepeat), repeatSub, repeatParams);
        AscendC::Sub(logits[kDataPerRepeat * 3], logits[kDataPerRepeat * 3], brcbMax,
                     static_cast<uint64_t>(kDataPerRepeat), repeatSub, repeatParams);
        // Exp(preMax) ∥ Exp(logits) — independent dst; Mul(preSum) only needs preMax.
        AscendC::Exp(preMax, preMax, rows);
        AscendC::Exp(logits, logits, rows * kTileN);
        AscendC::Mul(preSum, preSum, preMax, rows);
        AscendC::PipeBarrier<PIPE_V>();
        int32_t halfRepeat = static_cast<int32_t>(rows * 2);
        AscendC::WholeReduceSum(sumTensor, logits, static_cast<uint64_t>(kDataPerRepeat), halfRepeat, 2, 1, 8);
        AscendC::WholeReduceSum(sumTensor[halfRepeat * 2], logits[halfRepeat * kDataPerRepeat],
                                static_cast<uint64_t>(kDataPerRepeat), halfRepeat, 2, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(sumTensor, sumTensor, static_cast<uint64_t>(8), static_cast<int32_t>(rows), 1, 1, 1);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(sumTensor, preSum, sumTensor, rows);
    }
};

} // namespace NsChunkLoss

#endif
