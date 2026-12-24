/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MAX_POOL_V3_SMALL_KERNEL_DMA_ARCH51_H
#define MAX_POOL_V3_SMALL_KERNEL_DMA_ARCH51_H

#include "kernel_operator.h"
#include "../arch35/max_pool_v3_common.h"
#include "pool_utils/arch35/data_move/pool_2d_nchw_small_kernel_data_move.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)

namespace MaxPoolV3 {

constexpr int32_t GATHER_DMA_MODE = 4; // tilingData.gatherMode 专用值，host 侧 5162 门控设置
constexpr uint32_t GATHER_DMA_BUF_NUM = 2;
constexpr uint32_t GATHER_DMA_PHASE_NUM = 2; // DINTLV 双相因子：槽元素 = 2×组输出（host GATHER_DMA_PHASE_NUM 同值）
constexpr uint32_t CHUNK_RL = 8;
constexpr int32_t GATHER_DMA_EDGE_COLS = 2; // 首窗图像内列数下限（host 成对同值）

template <typename T, bool IS_PAD = false>
class MaxPoolV3SmallKernelDma {
public:
    __aicore__ inline MaxPoolV3SmallKernelDma(AscendC::TPipe* pipe, const MaxPoolV3SmallKernelTilingData* tilingData)
        : pipe_(pipe), tilingData_(tilingData){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y)
    {
        xGm_.SetGlobalBuffer((__gm__ T*)x);
        maxGm_.SetGlobalBuffer((__gm__ T*)y);

        kW_ = static_cast<uint16_t>(tilingData_->kW);
        kH_ = static_cast<uint16_t>(tilingData_->kH);
        sW_ = static_cast<uint16_t>(tilingData_->sW);
        sH_ = static_cast<uint16_t>(tilingData_->sH);
        wIn_ = static_cast<int32_t>(tilingData_->wInDim);
        if constexpr (IS_PAD) {
            tPad_ = static_cast<int32_t>(tilingData_->tPad);
            lPad_ = static_cast<int32_t>(tilingData_->lPad);
        }

        outPerRound_ = AscendC::VECTOR_REG_WIDTH / sizeof(T); // 32（b8 专用路径，host 门控）
        uint32_t outUbFactorW = static_cast<uint32_t>(tilingData_->outUbFactorW);
        if constexpr (IS_PAD) {
            j0_ = (lPad_ + sW_ - 1) / sW_; // nopad TU 编译期不生成
        }
        int64_t interiorCnt = static_cast<int64_t>(outUbFactorW) - j0_;
        groups_ = static_cast<uint16_t>((interiorCnt + outPerRound_ - 1) / outPerRound_);
        if (groups_ == 0) {
            groups_ = 1;
        }
        tailCnt_ = static_cast<uint16_t>(interiorCnt - static_cast<int64_t>(groups_ - 1) * outPerRound_);
        if (tailCnt_ == 0) {
            tailCnt_ = outPerRound_;
        }

        slotElms_ = GATHER_DMA_PHASE_NUM * outPerRound_;

        uint32_t mainPairSpans = static_cast<uint32_t>(kH_) * (kW_ >> 1);
        uint32_t mainTailSpans = static_cast<uint32_t>(kH_) * (kW_ & 1U);
        mainSpanSlots_ = mainPairSpans + mainTailSpans;
        if constexpr (IS_PAD) {
            uint32_t g0PairSpans = static_cast<uint32_t>(kH_) * ((kW_ - 1) >> 1);
            uint32_t g0TailSpans = static_cast<uint32_t>(kH_) * ((kW_ & 1U) == 0U ? 1U : 0U);
            g0SpanSlots_ = static_cast<uint32_t>(kH_) + g0PairSpans + g0TailSpans;
            rowSpanSlots_ = g0SpanSlots_ + (groups_ - 1) * mainSpanSlots_;
        } else {
            g0SpanSlots_ = mainSpanSlots_; // nopad 无 g0 特式（值同主通路，不参与）
            rowSpanSlots_ = groups_ * mainSpanSlots_;
        }
        entriesPerUnit_ = static_cast<uint32_t>(CHUNK_RL) * rowSpanSlots_;
        gatherBytesPerBuf_ = entriesPerUnit_ * slotElms_ * sizeof(T);
        pipe_->InitBuffer(offsetBuf_,
                          Ops::Base::CeilAlign(TABLE_CNT * entriesPerUnit_ * static_cast<uint32_t>(sizeof(int32_t)),
                                               Ops::Base::GetUbBlockSize()));
        pipe_->InitBuffer(gatherQue_, GATHER_DMA_BUF_NUM, gatherBytesPerBuf_);
        pipe_->InitBuffer(maxUBOutput_, GATHER_DMA_BUF_NUM, (tilingData_->outUbSize + outPerRound_) * sizeof(T));

        GenOffsetTable();
    }

    __aicore__ inline void Process()
    {
        int64_t startIdx = 0;
        int64_t endIdx = 0;
        int64_t prevDstOffset = 0;
        int64_t prevN = 0;
        int64_t prevRows = 0;
        int64_t prevCols = 0;
        if (GetBlockIdx() < tilingData_->blockTail) {
            startIdx = GetBlockIdx() * (tilingData_->blockFactor + 1);
            endIdx = startIdx + tilingData_->blockFactor + 1;
        } else {
            startIdx = GetBlockIdx() * tilingData_->blockFactor + tilingData_->blockTail;
            endIdx = startIdx + tilingData_->blockFactor;
        }

        // 表已在 Init 生成（跨 tile/chunk 复用），Process 无表逻辑
        for (int64_t idx = startIdx; idx < endIdx; idx++) {
            int64_t nIdx = idx / (tilingData_->hLoop * tilingData_->wLoop);
            int64_t hIdx = (idx - nIdx * tilingData_->hLoop * tilingData_->wLoop) / tilingData_->wLoop;
            int64_t wIdx = idx % tilingData_->wLoop;
            int64_t n = nIdx == tilingData_->nLoop - 1 ? tilingData_->nOutDim - nIdx * tilingData_->ubFactorN :
                                                         tilingData_->ubFactorN;
            int64_t rows = hIdx == tilingData_->hLoop - 1 ? tilingData_->hOutDim - hIdx * tilingData_->outUbFactorH :
                                                            tilingData_->outUbFactorH;
            int64_t cols = wIdx == tilingData_->wLoop - 1 ? tilingData_->wOutDim - wIdx * tilingData_->outUbFactorW :
                                                            tilingData_->outUbFactorW;
            int64_t rowStart = hIdx * sH_ * tilingData_->outUbFactorH;
            int64_t colStart = wIdx * sW_ * tilingData_->outUbFactorW;

            int64_t srcOffset = nIdx * tilingData_->ubFactorN * tilingData_->hInDim * tilingData_->wInDim +
                                rowStart * tilingData_->wInDim + colStart;
            int64_t dstOffset = nIdx * tilingData_->ubFactorN * tilingData_->hOutDim * tilingData_->wOutDim +
                                hIdx * tilingData_->outUbFactorH * tilingData_->wOutDim +
                                wIdx * tilingData_->outUbFactorW;
            int64_t batchElementsIn = tilingData_->hInDim * tilingData_->wInDim;

            AscendC::LocalTensor<T> maxOutLocal = maxUBOutput_.AllocTensor<T>();
            __ubuf__ T* outBase = (__ubuf__ T*)maxOutLocal.GetPhyAddr();

            // flat 发射流：单元 = 8 行 chunk × 全部组，发射/消费同序 FIFO
            uint32_t nChunks = static_cast<uint32_t>((rows + CHUNK_RL - 1) / CHUNK_RL);
            int64_t issuedChan = 0;
            uint32_t issuedChunk = 0;
            int32_t inflight = 0;
            for (int64_t c = 0; c < n; c++) {
                __ubuf__ T* outChan = outBase + c * rows * cols;
                for (uint32_t nc = 0; nc < nChunks; nc++) {
                    // 本 chunk 实际行数（末 chunk 可能不满 8 行）
                    uint32_t rowsRemain = (static_cast<int64_t>(nc) + 1) * static_cast<int64_t>(CHUNK_RL) <= rows ?
                                              static_cast<uint32_t>(CHUNK_RL) :
                                              static_cast<uint32_t>(rows - static_cast<int64_t>(nc) * CHUNK_RL);
                    IssueFill(n, nChunks, rows, srcOffset, batchElementsIn, issuedChan, issuedChunk, inflight);
                    // 消费一个 chunk（全部行 × 全部组）
                    ComputeChunk(outChan + static_cast<int64_t>(nc) * CHUNK_RL * cols, cols, nc, rowsRemain);
                    inflight -= 1;
                }
            }
            maxUBOutput_.EnQue<T>(maxOutLocal);
            // 延迟 CopyMaxOut：本 tile MTE3 写出与下 tile VEC 计算重叠
            if (idx > startIdx) {
                PoolUtils::DataMove::CopyMaxOut(maxUBOutput_, maxGm_, prevDstOffset, prevN, prevRows, prevCols);
            }
            prevDstOffset = dstOffset;
            prevN = n;
            prevRows = rows;
            prevCols = cols;
        }
        if (endIdx > startIdx) {
            PoolUtils::DataMove::CopyMaxOut(maxUBOutput_, maxGm_, prevDstOffset, prevN, prevRows, prevCols);
        }
    }

private:
    static constexpr uint32_t TABLE_CNT = IS_PAD ? 2U : 1U; // 表份数：IS_PAD 双表（A/B）、nopad 单表

    __aicore__ inline int64_t TapRowIdx(uint16_t rl, uint16_t kn, bool clampRow) const
    {
        int64_t rowIdx = static_cast<int64_t>(rl) * sH_ + kn;
        if constexpr (IS_PAD) {
            if (clampRow) {
                rowIdx -= tPad_;
                if (rowIdx < 0) {
                    return 0;
                }
            }
        }
        return rowIdx;
    }

    __aicore__ inline void GenOffsetTable()
    {
        AscendC::LocalTensor<int32_t> offsetLocal = offsetBuf_.Get<int32_t>();
        __ubuf__ int32_t* offsetAddr = (__ubuf__ int32_t*)offsetLocal.GetPhyAddr();
        int32_t rowBaseBytes = wIn_ * static_cast<int32_t>(sizeof(T));
        int32_t elemSize = static_cast<int32_t>(sizeof(T));
        int32_t delta = 0;
        if constexpr (IS_PAD) {
            delta = static_cast<int32_t>(j0_) * static_cast<int32_t>(sW_) - lPad_;
        }
        // span 形态参数（与 Init 同式；VEC 消费侧按同值切槽区）
        const uint16_t mainPairs = static_cast<uint16_t>(kW_ >> 1);
        const uint16_t mainTail = static_cast<uint16_t>(kW_ & 1U);
        const uint16_t g0Pairs = static_cast<uint16_t>((kW_ - 1) >> 1);
        const uint16_t g0Tail = static_cast<uint16_t>((kW_ & 1U) == 0U ? 1U : 0U);
        __ubuf__ int32_t* dst = offsetAddr;
        for (uint32_t tbl = 0; tbl < TABLE_CNT; tbl++) {
            const bool clampRow = (tbl == 0); // 表 A 钳位（chunk 0 上 pad）/表 B 不钳
            for (uint16_t rl = 0; rl < static_cast<uint16_t>(CHUNK_RL); rl++) {
                if constexpr (IS_PAD) {
                    // g0 相位 1：tap0 单 span（起点列 0，lb 骑行）
                    for (uint16_t kn = 0; kn < kH_; kn++) {
                        *dst = static_cast<int32_t>(TapRowIdx(rl, kn, clampRow) * rowBaseBytes); // 列 0
                        dst++;
                    }
                    // g0 相位 2a：pair spans (taps (2s+1, 2s+2))，[kn][s] flat
                    for (uint16_t kn = 0; kn < kH_; kn++) {
                        int32_t rowOff = static_cast<int32_t>(TapRowIdx(rl, kn, clampRow) * rowBaseBytes);
                        for (uint16_t s = 0; s < g0Pairs; s++) {
                            *dst = rowOff + (delta + 1 + GATHER_DMA_PHASE_NUM * static_cast<int32_t>(s)) * elemSize;
                            dst++;
                        }
                    }
                    // g0 相位 2b：尾 tap 单 span（kW 偶，tap kW-1，原式起点 kW-1）
                    for (uint16_t kn = 0; kn < kH_; kn++) {
                        int32_t rowOff = static_cast<int32_t>(TapRowIdx(rl, kn, clampRow) * rowBaseBytes);
                        for (uint16_t t = 0; t < g0Tail; t++) {
                            *dst = rowOff + static_cast<int32_t>(kW_ - 1) * elemSize;
                            dst++;
                        }
                    }
                }
                uint16_t gBegin = 0;
                if constexpr (IS_PAD) {
                    gBegin = 1; // pad：g0 组已按特式发射；nopad：g0 走通用原式
                }
                for (uint16_t g = gBegin; g < groups_; g++) {
                    // 主通路 pair spans (taps (2p, 2p+1))，[kn][p] flat
                    for (uint16_t kn = 0; kn < kH_; kn++) {
                        int32_t rowOff = static_cast<int32_t>(TapRowIdx(rl, kn, clampRow) * rowBaseBytes);
                        for (uint16_t p = 0; p < mainPairs; p++) {
                            int32_t colTotal = static_cast<int32_t>(g) * static_cast<int32_t>(outPerRound_) *
                                                   static_cast<int32_t>(sW_) +
                                               GATHER_DMA_PHASE_NUM * static_cast<int32_t>(p);
                            if constexpr (IS_PAD) {
                                colTotal += static_cast<int32_t>(j0_) * static_cast<int32_t>(sW_) - lPad_;
                            }
                            *dst = rowOff + colTotal * elemSize;
                            dst++;
                        }
                    }
                    // 主通路尾 tap 单 span（kW 奇，tap kW-1，偶相承载）
                    for (uint16_t kn = 0; kn < kH_; kn++) {
                        int32_t rowOff = static_cast<int32_t>(TapRowIdx(rl, kn, clampRow) * rowBaseBytes);
                        for (uint16_t t = 0; t < mainTail; t++) {
                            int32_t colTotal = static_cast<int32_t>(g) * static_cast<int32_t>(outPerRound_) *
                                                   static_cast<int32_t>(sW_) +
                                               static_cast<int32_t>(kW_ - 1);
                            if constexpr (IS_PAD) {
                                colTotal += static_cast<int32_t>(j0_) * static_cast<int32_t>(sW_) - lPad_;
                            }
                            *dst = rowOff + colTotal * elemSize;
                            dst++;
                        }
                    }
                }
            }
        }
        // 表写入（标量）→ gather（MTE2）同步
        event_t evt = static_cast<event_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_MTE2));
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(evt);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(evt);
    }

    __aicore__ inline bool IssueNextUnit(int64_t n, uint32_t nChunks, int64_t rows, int64_t srcOffset,
                                         int64_t batchElementsIn, int64_t& issuedChan, uint32_t& issuedChunk)
    {
        if (issuedChan >= n) {
            return false;
        }
        CopyInGatherUnit(srcOffset + issuedChan * batchElementsIn, issuedChunk, rows);
        if (++issuedChunk >= nChunks) {
            issuedChunk = 0;
            issuedChan++;
        }
        return true;
    }

    __aicore__ inline void IssueFill(int64_t n, uint32_t nChunks, int64_t rows, int64_t srcOffset,
                                     int64_t batchElementsIn, int64_t& issuedChan, uint32_t& issuedChunk,
                                     int32_t& inflight)
    {
        while (inflight < static_cast<int32_t>(GATHER_DMA_BUF_NUM) &&
               IssueNextUnit(n, nChunks, rows, srcOffset, batchElementsIn, issuedChan, issuedChunk)) {
            inflight++;
        }
    }

    __aicore__ inline void CopyInGatherUnit(int64_t chanOff, uint32_t nc, int64_t rows)
    {
        AscendC::LocalTensor<T> gatherLocal = gatherQue_.AllocTensor<T>();
        AscendC::LocalTensor<int32_t> offsetLocal = offsetBuf_.Get<int32_t>();
        uint32_t burstBytes = GATHER_DMA_PHASE_NUM * outPerRound_ * sizeof(T); // 64B，32B 对齐 ✓
        uint32_t slotBytes = slotElms_ * sizeof(T);
        uint32_t rowsRemain = (static_cast<int64_t>(nc) + 1) * CHUNK_RL <= rows ?
                                  CHUNK_RL :
                                  static_cast<uint32_t>(rows - static_cast<int64_t>(nc) * CHUNK_RL);
        AscendC::GatherParams gatherParams{static_cast<uint16_t>(rowsRemain * rowSpanSlots_), burstBytes, slotBytes};
        T negInf = GetNegInf<T>();
        AscendC::GatherPadParams<T> gatherPadParams{AscendC::GatherPaddingMode::CONSTANT_PADDING_MODE, negInf};
        AscendC::GlobalTensor<T> roundGm;
        uint32_t tableBase = 0;
        int64_t rowBase = static_cast<int64_t>(nc) * CHUNK_RL * sH_ * wIn_;
        if constexpr (IS_PAD) {
            if (nc > 0) {
                tableBase = entriesPerUnit_;
                rowBase -= static_cast<int64_t>(tPad_) * wIn_;
            }
        }
        roundGm.SetGlobalBuffer((__gm__ T*)xGm_.GetPhyAddr() + chanOff + rowBase);
        AscendC::GatherDataCopy(gatherLocal, roundGm, offsetLocal[tableBase], gatherParams, gatherPadParams);
        gatherQue_.EnQue<T>(gatherLocal);
    }

    __aicore__ inline void ComputeChunk(__ubuf__ T* outChan, int64_t cols, uint32_t nc, uint32_t rowsRemain)
    {
        AscendC::LocalTensor<T> gatherLocal = gatherQue_.DeQue<T>();
        __ubuf__ T* gatherAddr = (__ubuf__ T*)gatherLocal.GetPhyAddr();
        if constexpr (IS_PAD) {
            int32_t delta = static_cast<int32_t>(j0_) * static_cast<int32_t>(sW_) - lPad_;
            bool needOdd = (static_cast<int32_t>(kW_) - lPad_ >= GATHER_DMA_EDGE_COLS); // 首窗图像内列数 ≥ 2（⊇ {0,1}）
            bool hasLb = (j0_ > 0); // 左边界输出存在（j0==0 → lb 整体剪枝）
            if (hasLb) {
                if ((delta & 1) == 0) {
                    if (needOdd) {
                        ComputeChunkBody<false, true, true>(outChan, gatherAddr, cols, rowsRemain);
                    } else {
                        ComputeChunkBody<false, false, true>(outChan, gatherAddr, cols, rowsRemain);
                    }
                } else {
                    if (needOdd) {
                        ComputeChunkBody<true, true, true>(outChan, gatherAddr, cols, rowsRemain);
                    } else {
                        ComputeChunkBody<true, false, true>(outChan, gatherAddr, cols, rowsRemain);
                    }
                }
            } else {
                if ((delta & 1) == 0) {
                    ComputeChunkBody<false, false, false>(outChan, gatherAddr, cols, rowsRemain);
                } else {
                    ComputeChunkBody<true, false, false>(outChan, gatherAddr, cols, rowsRemain);
                }
            }
        } else {
            // nopad TU：单一主通路体（pair 循环双相全消费 + 尾 tap 循环）。
            __VEC_SCOPE__
            {
                Reg::RegTensor<T> acc;
                Reg::RegTensor<T> vEven;
                Reg::RegTensor<T> vOdd;
                Reg::MaskReg maskAll = Reg::CreateMask<T, Reg::MaskPattern::ALL>();
                Reg::UnalignRegForStore u0;
                uint16_t groupsU16 = groups_;
                uint16_t rowsU16 = static_cast<uint16_t>(rowsRemain);
                for (uint16_t g = 0; g < groupsU16; g++) {
                    uint32_t cnt = (g + 1 < groups_) ? outPerRound_ : tailCnt_;
                    // 行/组基址循环携带累加器（rl*cols 乘法强度削减，数值与乘法原式逐位一致）
                    const uint32_t rowStride = rowSpanSlots_ * slotElms_; // groupBase 每行步进
                    __ubuf__ T* rowOutCur = outChan;
                    __ubuf__ T* groupBaseCur = gatherAddr + static_cast<uint32_t>(g) * mainSpanSlots_ * slotElms_;
                    for (uint16_t rl = 0; rl < rowsU16; rl++) {
                        __ubuf__ T* rowOut = rowOutCur;
                        __ubuf__ T* groupBase = groupBaseCur;
                        T negInf = GetNegInf<T>();
                        Reg::Duplicate(acc, negInf);
                        // tap 对合并消费（槽序 [kn][p] pair ++ [kn] 尾，表生成同序）
                        uint16_t pairNum = static_cast<uint16_t>(kH_ * (kW_ >> 1));
                        uint16_t tailNum = static_cast<uint16_t>(kH_ * (kW_ & 1U));
                        for (uint16_t pIdx = 0; pIdx < pairNum; pIdx++) {
                            Reg::AddrReg pairOff = Reg::CreateAddrReg<T>(pIdx, slotElms_);
                            if constexpr (sizeof(T) == 1) {
                                Reg::LoadAlign<T, Reg::LoadDist::DIST_DINTLV_B8>(vEven, vOdd, groupBase, pairOff);
                            } else {
                                Reg::LoadAlign<T, Reg::LoadDist::DIST_DINTLV_B16>(vEven, vOdd, groupBase, pairOff);
                            }
                            Reg::Max(acc, vEven, acc, maskAll);
                            Reg::Max(acc, vOdd, acc, maskAll);
                        }
                        __ubuf__ T* tailBase = groupBase + static_cast<uint32_t>(pairNum) * slotElms_;
                        for (uint16_t tIdx = 0; tIdx < tailNum; tIdx++) {
                            Reg::AddrReg tailOff = Reg::CreateAddrReg<T>(tIdx, slotElms_);
                            if constexpr (sizeof(T) == 1) {
                                Reg::LoadAlign<T, Reg::LoadDist::DIST_DINTLV_B8>(vEven, vOdd, tailBase, tailOff);
                            } else {
                                Reg::LoadAlign<T, Reg::LoadDist::DIST_DINTLV_B16>(vEven, vOdd, tailBase, tailOff);
                            }
                            Reg::Max(acc, vEven, acc, maskAll);
                        }
                        // 主通路输出：lane j ↔ 输出 g*GO+j（nopad 无 j0 偏移）
                        __ubuf__ T* storeAddr = rowOut + g * outPerRound_;
                        Reg::StoreUnAlign(storeAddr, acc, u0, cnt);
                        Reg::StoreUnAlignPost(storeAddr, u0, 0);
                        rowOutCur += cols;
                        groupBaseCur += rowStride;
                    }
                }
            }
        }
        gatherQue_.FreeTensor<T>(gatherLocal);
    }

    template <bool ODD_PHASE, bool NEED_ODD, bool HAS_LB = true>
    __aicore__ inline void ComputeChunkBody(__ubuf__ T* outChan, __ubuf__ T* gatherAddr, int64_t cols,
                                            uint32_t rowsRemain)
    {
        __VEC_SCOPE__
        {
            Reg::RegTensor<T> acc;
            Reg::RegTensor<T> lbAcc;
            Reg::RegTensor<T> vEven;
            Reg::RegTensor<T> vOdd;
            Reg::MaskReg maskAll = Reg::CreateMask<T, Reg::MaskPattern::ALL>();
            Reg::MaskReg maskLane0;
            if constexpr (HAS_LB) {
                uint32_t laneOne = 1U;
                maskLane0 = Reg::UpdateMask<T>(laneOne);
            }
            Reg::UnalignRegForStore u0;
            uint16_t kHU16 = kH_;
            uint16_t rowsU16 = static_cast<uint16_t>(rowsRemain);
            // g0 相位 2 pair/尾槽数（与 Init/表生成同式）
            uint16_t g0PairNum = static_cast<uint16_t>(kH_ * ((kW_ - 1) >> 1));
            uint16_t g0TailNum = static_cast<uint16_t>(kH_ * ((kW_ & 1U) == 0U ? 1U : 0U));
            uint32_t cnt0 = (groups_ > 1) ? outPerRound_ : tailCnt_; // g0 输出宽度
            // 行/组基址循环携带累加器（rl*cols 乘法强度削减，数值与乘法原式逐位一致）
            const uint32_t g0RowStride = rowSpanSlots_ * slotElms_; // g0Base 每行步进（元素）
            __ubuf__ T* rowOutCur = outChan;
            __ubuf__ T* g0BaseCur = gatherAddr;
            for (uint16_t rl = 0; rl < rowsU16; rl++) {
                __ubuf__ T* rowOut = rowOutCur;
                __ubuf__ T* g0Base = g0BaseCur;
                T negInf = GetNegInf<T>();
                Reg::Duplicate(acc, negInf);
                if constexpr (HAS_LB) {
                    Reg::Duplicate(lbAcc, negInf);
                }
                for (uint16_t kn = 0; kn < kHU16; kn++) {
                    Reg::AddrReg kw0Off = Reg::CreateAddrReg<T>(kn, slotElms_);
                    if constexpr (sizeof(T) == 1) {
                        Reg::LoadAlign<T, Reg::LoadDist::DIST_DINTLV_B8>(vEven, vOdd, g0Base, kw0Off);
                    } else {
                        Reg::LoadAlign<T, Reg::LoadDist::DIST_DINTLV_B16>(vEven, vOdd, g0Base, kw0Off);
                    }
                    if constexpr (ODD_PHASE) {
                        Reg::Max(acc, vOdd, acc, maskAll);
                    } else {
                        Reg::Max(acc, vEven, acc, maskAll);
                    }
                    if constexpr (HAS_LB) {
                        Reg::Max(lbAcc, vEven, lbAcc, maskLane0);
                        if constexpr (NEED_ODD) {
                            Reg::Max(lbAcc, vOdd, lbAcc, maskLane0);
                        }
                    }
                }
                __ubuf__ T* src = g0Base + static_cast<uint32_t>(kHU16) * slotElms_;
                for (uint16_t t = 0; t < g0PairNum; t++) {
                    if constexpr (sizeof(T) == 1) {
                        Reg::LoadAlign<T, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B8>(
                            vEven, vOdd, src, static_cast<int32_t>(slotElms_));
                    } else {
                        Reg::LoadAlign<T, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B16>(
                            vEven, vOdd, src, static_cast<int32_t>(slotElms_));
                    }
                    Reg::Max(acc, vEven, acc, maskAll);
                    Reg::Max(acc, vOdd, acc, maskAll);
                }
                __ubuf__ T* srcTail = g0Base +
                                      (static_cast<uint32_t>(kHU16) + static_cast<uint32_t>(g0PairNum)) * slotElms_;
                for (uint16_t t = 0; t < g0TailNum; t++) {
                    if constexpr (sizeof(T) == 1) {
                        Reg::LoadAlign<T, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B8>(
                            vEven, vOdd, srcTail, static_cast<int32_t>(slotElms_));
                    } else {
                        Reg::LoadAlign<T, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B16>(
                            vEven, vOdd, srcTail, static_cast<int32_t>(slotElms_));
                    }
                    if constexpr (ODD_PHASE) {
                        Reg::Max(acc, vOdd, acc, maskAll);
                    } else {
                        Reg::Max(acc, vEven, acc, maskAll);
                    }
                }
                if constexpr (HAS_LB) {
                    __ubuf__ T* storeRef = rowOut;
                    Reg::StoreUnAlign(storeRef, lbAcc, u0, 1);
                    Reg::StoreUnAlign(storeRef, acc, u0, cnt0);
                    Reg::StoreUnAlignPost(storeRef, u0, 0);
                } else {
                    __ubuf__ T* storeAddr = rowOut;
                    Reg::StoreUnAlign(storeAddr, acc, u0, cnt0);
                    Reg::StoreUnAlignPost(storeAddr, u0, 0);
                }
                rowOutCur += cols;
                g0BaseCur += g0RowStride;
            }
            if (groups_ > 1) {
                uint16_t groupsU16 = groups_;
                const uint32_t rowStride = rowSpanSlots_ * slotElms_; // groupBase 每行步进
                for (uint16_t g = 1; g < groupsU16; g++) {
                    uint32_t cnt = (g + 1 < groups_) ? outPerRound_ : tailCnt_;
                    __ubuf__ T* mRowOutCur = outChan;
                    // g≥1 组槽区基址：g0 槽区（g0SpanSlots_）后第 (g-1) 个主通路组
                    __ubuf__ T* mGroupBaseCur = gatherAddr +
                                                (g0SpanSlots_ + (static_cast<uint32_t>(g) - 1) * mainSpanSlots_) *
                                                    slotElms_;
                    for (uint16_t rl = 0; rl < rowsU16; rl++) {
                        __ubuf__ T* rowOut = mRowOutCur;
                        __ubuf__ T* groupBase = mGroupBaseCur;
                        T negInf = GetNegInf<T>();
                        Reg::Duplicate(acc, negInf);
                        // tap 对合并消费（槽序与表生成同序）；negInf 须在 g 循环内声明（外提致劣化）
                        uint16_t pairNum = static_cast<uint16_t>(kH_ * (kW_ >> 1));
                        uint16_t tailNum = static_cast<uint16_t>(kH_ * (kW_ & 1U));
                        for (uint16_t pIdx = 0; pIdx < pairNum; pIdx++) {
                            Reg::AddrReg pairOff = Reg::CreateAddrReg<T>(pIdx, slotElms_);
                            if constexpr (sizeof(T) == 1) {
                                Reg::LoadAlign<T, Reg::LoadDist::DIST_DINTLV_B8>(vEven, vOdd, groupBase, pairOff);
                            } else {
                                Reg::LoadAlign<T, Reg::LoadDist::DIST_DINTLV_B16>(vEven, vOdd, groupBase, pairOff);
                            }
                            Reg::Max(acc, vEven, acc, maskAll);
                            Reg::Max(acc, vOdd, acc, maskAll);
                        }
                        __ubuf__ T* tailBase = groupBase + static_cast<uint32_t>(pairNum) * slotElms_;
                        for (uint16_t tIdx = 0; tIdx < tailNum; tIdx++) {
                            Reg::AddrReg tailOff = Reg::CreateAddrReg<T>(tIdx, slotElms_);
                            if constexpr (sizeof(T) == 1) {
                                Reg::LoadAlign<T, Reg::LoadDist::DIST_DINTLV_B8>(vEven, vOdd, tailBase, tailOff);
                            } else {
                                Reg::LoadAlign<T, Reg::LoadDist::DIST_DINTLV_B16>(vEven, vOdd, tailBase, tailOff);
                            }
                            Reg::Max(acc, vEven, acc, maskAll);
                        }
                        // 主通路输出
                        __ubuf__ T* storeAddr = rowOut + g * outPerRound_ + j0_;
                        Reg::StoreUnAlign(storeAddr, acc, u0, cnt);
                        Reg::StoreUnAlignPost(storeAddr, u0, 0);
                        mRowOutCur += cols;
                        mGroupBaseCur += rowStride;
                    }
                }
            }
        }
    }

    AscendC::TPipe* pipe_;
    const MaxPoolV3SmallKernelTilingData* tilingData_;
    AscendC::TQue<AscendC::QuePosition::VECIN, GATHER_DMA_BUF_NUM> gatherQue_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, GATHER_DMA_BUF_NUM> maxUBOutput_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> offsetBuf_;
    AscendC::GlobalTensor<T> xGm_;
    AscendC::GlobalTensor<T> maxGm_;
    uint16_t kW_;
    uint16_t kH_;
    uint16_t sW_;
    uint16_t sH_;
    int32_t wIn_;
    int32_t tPad_ = 0;           // IS_PAD TU 在 Init 读取；nopad TU 不写，保持默认 0
    int32_t lPad_ = 0;           // 同上
    int32_t j0_ = 0;             // 左边界输出数 ceil(lPad/sW)，host 门控 ≤ 1（nopad TU 恒 0）
    uint32_t outPerRound_;       // 32（b8）
    uint16_t groups_;            // 列组数（含尾组）
    uint16_t tailCnt_;           // 尾组有效输出数
    uint32_t slotElms_;          // 槽元素数 = 2*outPerRound_（b8 = 64，全槽等长）
    uint32_t mainSpanSlots_;     // 主通路每 (rl,g) 槽数 = kH*(kW/2 + kW&1)（tap 对合并）
    uint32_t g0SpanSlots_;       // pad g0 每 rl 槽数 = kH*(1+(kW-1)/2+(kW 偶))；nopad 同主通路
    uint32_t rowSpanSlots_;      // 每 rl 总槽数（g0 + (G-1)*主通路；行步进基数）
    uint32_t entriesPerUnit_;    // 表项数 = 8*rowSpanSlots_
    uint32_t gatherBytesPerBuf_; // 每 gather 缓冲字节数
};

} // namespace MaxPoolV3

#endif // __NPU_ARCH__ == 5162

#endif // MAX_POOL_V3_SMALL_KERNEL_DMA_ARCH51_H
