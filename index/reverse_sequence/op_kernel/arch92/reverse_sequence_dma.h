/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file reverse_sequence_dma.h
 * \brief arch92 (ascend960dt) 专属 Scatter DMA 模板:
 *        BSA/SBA/A1SBA 行级反转形态, 连续搬入 + SIMD 生成目标偏移 + ScatterDataCopy 离散写出,
 *        替代 arch35 的 UB 内 Reg::Gather/多段 DataCopyPad 重排路径.
 *        ScatterParams/ScatterDataCopy 为 arch92 专属 API, 仅可在 arch92 入口的编译单元内使用.
 *        offset 生成全部为 int64 dual 域纯公式, 与 arch92 scatter 系列已验证调用形式逐字对齐;
 *        ScatterDataCopy 的 dst/src 均传左值 tensor, GM 基址并入 offset 数组.
 */
#ifndef REVERSE_SEQUENCE_DMA_KERNEL_H_
#define REVERSE_SEQUENCE_DMA_KERNEL_H_

#include "kernel_operator.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "../arch35/reverse_sequence_struct.h"

namespace ReverseSequence {

using namespace AscendC;

static constexpr int64_t DMA_BUFFER_NUM = 2;
static constexpr int64_t UB_BLOCK_BYTES = 32;
// 单次 ScatterDataCopy 偏移行数上限(uint16_t), 与 scatter 系列约束一致
static constexpr int64_t SCATTER_DMA_MAX_BLOCK = 4095;

using OffsetRegType = Reg::RegTensor<int64_t, Reg::RegTraitNumTwo>;

// kernel 侧无 host 库的 Ops::Base::CeilAlign, 使用本地对齐算术
__aicore__ inline int64_t DmaCeilAlign32(int64_t bytes)
{
    return (bytes + UB_BLOCK_BYTES - 1) / UB_BLOCK_BYTES * UB_BLOCK_BYTES;
}

template <typename T, typename SeqType>
class ReverseSequenceBSAScatterDMA {
public:
    __aicore__ inline ReverseSequenceBSAScatterDMA(TPipe* pipe, const ReverseSequenceBSADmaTilingData* tilingData)
        : pipe_(pipe), tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR seqLengths, GM_ADDR y);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t bIdx, int64_t sStart, int64_t rows);
    __aicore__ inline void ScatterReverse(int64_t baseBytes, int64_t sStart, int64_t revRows, int64_t seqLen,
                                          LocalTensor<T> xLocal);
    __aicore__ inline void ScatterPassThrough(int64_t baseBytes, int64_t passStart, int64_t copyRows,
                                              LocalTensor<T> xLocal);

    TPipe* pipe_;
    const ReverseSequenceBSADmaTilingData* tilingData_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, DMA_BUFFER_NUM> dataQueue_;
    TQue<QuePosition::VECCALC, DMA_BUFFER_NUM> offsetQue_;
    GlobalTensor<T> xGm_;
    GlobalTensor<SeqType> seqGm_;
    GlobalTensor<T> yGm_;
};

template <typename T, typename SeqType>
__aicore__ inline void ReverseSequenceBSAScatterDMA<T, SeqType>::Init(GM_ADDR x, GM_ADDR seqLengths, GM_ADDR y)
{
    xGm_.SetGlobalBuffer((__gm__ T*)x);
    seqGm_.SetGlobalBuffer((__gm__ SeqType*)seqLengths);
    yGm_.SetGlobalBuffer((__gm__ T*)y);
    pipe_->InitBuffer(dataQueue_, DMA_BUFFER_NUM, tilingData_->dataUbBytes);
    pipe_->InitBuffer(offsetQue_, DMA_BUFFER_NUM, tilingData_->offsetUbBytes);
}

template <typename T, typename SeqType>
__aicore__ inline void ReverseSequenceBSAScatterDMA<T, SeqType>::CopyIn(int64_t bIdx, int64_t sStart, int64_t rows)
{
    LocalTensor<T> xLocal = dataQueue_.AllocTensor<T>();
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyExtParams copyExtParams;
    copyExtParams.blockCount = rows;
    copyExtParams.blockLen = tilingData_->aLenBytes;
    copyExtParams.srcStride = 0;
    copyExtParams.dstStride = (tilingData_->srcStrideBytes - DmaCeilAlign32(tilingData_->aLenBytes)) / 32;
    DataCopyPad(xLocal, xGm_[bIdx * tilingData_->sDim * tilingData_->aDim + sStart * tilingData_->aDim], copyExtParams,
                padParams);
    dataQueue_.EnQue<T>(xLocal);
}

// 反转段偏移: out_s = seqLen - 1 - s (反转段内 s < seqLen 恒成立, 无需比较选择)
// offset = out_s * aLenBytes + baseBytes, 全 int64 dual 域, 与 arch92 scatter 同构
__simd_vf__ inline void GenBsaReverseOffsetImpl(__ubuf__ int64_t* offsetAddr, int64_t seqLen, int64_t sStart,
                                                int64_t revRows, int64_t aLenBytes, int64_t baseBytes, uint32_t vfLen)
{
    OffsetRegType idxReg, lenReg, outReg;
    Reg::MaskReg preg;
    for (uint32_t base = 0; base < static_cast<uint32_t>(revRows); base += vfLen) {
        uint32_t dataLen = static_cast<uint32_t>(revRows) - base;
        dataLen = dataLen < vfLen ? dataLen : vfLen;
        preg = Reg::UpdateMask<int64_t, Reg::RegTraitNumTwo>(dataLen);
        Reg::Arange(idxReg, static_cast<int64_t>(sStart + base));
        Reg::Duplicate(lenReg, seqLen - 1, preg);
        Reg::Sub(outReg, lenReg, idxReg, preg);
        Reg::Muls(outReg, outReg, aLenBytes, preg);
        Reg::Adds(outReg, outReg, baseBytes, preg);
        Reg::StoreAlign(offsetAddr + base, outReg, preg);
    }
}

// 直通段偏移: out_s = s (s >= seqLen 区域原位直通), offset = out_s * aLenBytes + baseBytes
__simd_vf__ inline void GenBsaPassOffsetImpl(__ubuf__ int64_t* offsetAddr, int64_t passStart, int64_t passRows,
                                             int64_t aLenBytes, int64_t baseBytes, uint32_t vfLen)
{
    OffsetRegType idxReg, outReg;
    Reg::MaskReg preg;
    for (uint32_t base = 0; base < static_cast<uint32_t>(passRows); base += vfLen) {
        uint32_t dataLen = static_cast<uint32_t>(passRows) - base;
        dataLen = dataLen < vfLen ? dataLen : vfLen;
        preg = Reg::UpdateMask<int64_t, Reg::RegTraitNumTwo>(dataLen);
        Reg::Arange(idxReg, static_cast<int64_t>(passStart + base));
        Reg::Muls(outReg, idxReg, aLenBytes, preg);
        Reg::Adds(outReg, outReg, baseBytes, preg);
        Reg::StoreAlign(offsetAddr + base, outReg, preg);
    }
}

template <typename T, typename SeqType>
__aicore__ inline void ReverseSequenceBSAScatterDMA<T, SeqType>::ScatterReverse(int64_t baseBytes, int64_t sStart,
                                                                                int64_t revRows, int64_t seqLen,
                                                                                LocalTensor<T> xLocal)
{
    LocalTensor<int64_t> offsetLocal = offsetQue_.AllocTensor<int64_t>();
    uint32_t vfLen = platform::GetVRegSize() / sizeof(int64_t);
    GenBsaReverseOffsetImpl((__ubuf__ int64_t*)offsetLocal.GetPhyAddr(), seqLen, sStart, revRows,
                            tilingData_->aLenBytes, baseBytes, vfLen);

    event_t eventV2MT3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventV2MT3);
    WaitFlag<HardEvent::V_MTE3>(eventV2MT3);

    ScatterParams scatterParams(static_cast<uint16_t>(revRows), static_cast<uint32_t>(tilingData_->aLenBytes),
                                static_cast<uint32_t>(tilingData_->srcStrideBytes));
    ScatterDataCopy(yGm_, xLocal, offsetLocal, scatterParams);

    event_t eventMTE32V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    SetFlag<HardEvent::MTE3_V>(eventMTE32V);
    WaitFlag<HardEvent::MTE3_V>(eventMTE32V);
    offsetQue_.FreeTensor(offsetLocal);
}

template <typename T, typename SeqType>
__aicore__ inline void ReverseSequenceBSAScatterDMA<T, SeqType>::ScatterPassThrough(int64_t baseBytes,
                                                                                    int64_t passStart, int64_t copyRows,
                                                                                    LocalTensor<T> xLocal)
{
    LocalTensor<int64_t> offsetLocal = offsetQue_.AllocTensor<int64_t>();
    uint32_t vfLen = platform::GetVRegSize() / sizeof(int64_t);
    GenBsaPassOffsetImpl((__ubuf__ int64_t*)offsetLocal.GetPhyAddr(), passStart, copyRows, tilingData_->aLenBytes,
                         baseBytes, vfLen);

    event_t eventV2MT3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventV2MT3);
    WaitFlag<HardEvent::V_MTE3>(eventV2MT3);

    ScatterParams scatterParams(static_cast<uint16_t>(copyRows), static_cast<uint32_t>(tilingData_->aLenBytes),
                                static_cast<uint32_t>(tilingData_->srcStrideBytes));
    ScatterDataCopy(yGm_, xLocal, offsetLocal, scatterParams);

    event_t eventMTE32V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    SetFlag<HardEvent::MTE3_V>(eventMTE32V);
    WaitFlag<HardEvent::MTE3_V>(eventMTE32V);
    offsetQue_.FreeTensor(offsetLocal);
}

template <typename T, typename SeqType>
__aicore__ inline void ReverseSequenceBSAScatterDMA<T, SeqType>::Process()
{
    if (GetBlockIdx() >= tilingData_->usedCoreNum) {
        return;
    }
    int64_t startIdx = 0;
    int64_t endIdx = 0;
    if (GetBlockIdx() < tilingData_->blockTail) {
        startIdx = GetBlockIdx() * (tilingData_->blockFactor + 1);
        endIdx = startIdx + tilingData_->blockFactor + 1;
    } else {
        startIdx = GetBlockIdx() * tilingData_->blockFactor + tilingData_->blockTail;
        endIdx = startIdx + tilingData_->blockFactor;
    }
    for (int64_t loopIdx = startIdx; loopIdx < endIdx; loopIdx++) {
        int64_t bIdx = loopIdx / tilingData_->sLoop;
        int64_t sIdx = loopIdx % tilingData_->sLoop;
        int64_t sStart = sIdx * tilingData_->ubFactorS;
        int64_t rows = tilingData_->ubFactorS;
        int64_t tail = tilingData_->sDim - sStart;
        if (rows > tail) {
            rows = tail;
        }
        int64_t seqLen = static_cast<int64_t>(seqGm_.GetValue(bIdx));
        if (seqLen <= 1) {
            seqLen = 0;
        }
        if (seqLen > tilingData_->sDim) {
            seqLen = tilingData_->sDim;
        }
        int64_t revRows = seqLen - sStart;
        if (revRows < 0) {
            revRows = 0;
        }
        if (revRows > rows) {
            revRows = rows;
        }
        int64_t copyRows = rows - revRows;
        int64_t baseBytes = bIdx * tilingData_->sDim * tilingData_->aDim * sizeof(T);

        CopyIn(bIdx, sStart, rows);
        LocalTensor<T> xLocal = dataQueue_.DeQue<T>();
        if (revRows > 0) {
            ScatterReverse(baseBytes, sStart, revRows, seqLen, xLocal);
        }
        if (copyRows > 0) {
            ScatterPassThrough(baseBytes, sStart + revRows, copyRows,
                               xLocal[revRows * tilingData_->srcStrideBytes / sizeof(T)]);
        }
        dataQueue_.FreeTensor(xLocal);
    }
}

// SBA 形态: 按 b 标量拆分, 每 b 依 seqLen 分反转/直通两段纯公式 offset 后 ScatterDataCopy,
// offset 生成全 int64 dual 域(与 arch92 scatter 同构, 无 int32 域算子/比较选择)
template <typename T, typename SeqType>
class ReverseSequenceSBAScatterDMA {
public:
    __aicore__ inline ReverseSequenceSBAScatterDMA(TPipe* pipe, const ReverseSequenceSBADmaTilingData* tilingData)
        : pipe_(pipe), tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR seqLengths, GM_ADDR y);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t a1Idx, int64_t sStart, int64_t rows);
    __aicore__ inline void ScatterSeg(int64_t segRows, LocalTensor<T> srcLocal, LocalTensor<int64_t> offsetLocal);

    TPipe* pipe_;
    const ReverseSequenceSBADmaTilingData* tilingData_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, DMA_BUFFER_NUM> dataQueue_;
    TQue<QuePosition::VECCALC, DMA_BUFFER_NUM> offsetQue_;
    GlobalTensor<T> xGm_;
    GlobalTensor<SeqType> seqGm_;
    GlobalTensor<T> yGm_;
};

// SBA 反转段偏移: offset = ((seqLen - 1 - s) * bDim + b) * aLenBytes + a1BaseBytes
__simd_vf__ inline void GenSbaRevOffsetImpl(__ubuf__ int64_t* offsetAddr, int64_t seqLen, int64_t sStart,
                                            int64_t revRows, int64_t b, int64_t bDim, int64_t aLenBytes,
                                            int64_t a1BaseBytes, uint32_t vfLen)
{
    OffsetRegType idxReg, lenReg, outReg, bReg;
    Reg::MaskReg preg;
    for (uint32_t base = 0; base < static_cast<uint32_t>(revRows); base += vfLen) {
        uint32_t dataLen = static_cast<uint32_t>(revRows) - base;
        dataLen = dataLen < vfLen ? dataLen : vfLen;
        preg = Reg::UpdateMask<int64_t, Reg::RegTraitNumTwo>(dataLen);
        Reg::Arange(idxReg, static_cast<int64_t>(sStart + base));
        Reg::Duplicate(lenReg, seqLen - 1, preg);
        Reg::Sub(outReg, lenReg, idxReg, preg);
        Reg::Muls(outReg, outReg, bDim, preg);
        Reg::Duplicate(bReg, b, preg);
        Reg::Add(outReg, outReg, bReg, preg);
        Reg::Muls(outReg, outReg, aLenBytes, preg);
        Reg::Adds(outReg, outReg, a1BaseBytes, preg);
        Reg::StoreAlign(offsetAddr + base, outReg, preg);
    }
}

// SBA 直通段偏移: offset = (s * bDim + b) * aLenBytes + a1BaseBytes
__simd_vf__ inline void GenSbaPassOffsetImpl(__ubuf__ int64_t* offsetAddr, int64_t passStart, int64_t passRows,
                                             int64_t b, int64_t bDim, int64_t aLenBytes, int64_t a1BaseBytes,
                                             uint32_t vfLen)
{
    OffsetRegType idxReg, outReg, bReg;
    Reg::MaskReg preg;
    for (uint32_t base = 0; base < static_cast<uint32_t>(passRows); base += vfLen) {
        uint32_t dataLen = static_cast<uint32_t>(passRows) - base;
        dataLen = dataLen < vfLen ? dataLen : vfLen;
        preg = Reg::UpdateMask<int64_t, Reg::RegTraitNumTwo>(dataLen);
        Reg::Arange(idxReg, static_cast<int64_t>(passStart + base));
        Reg::Muls(outReg, idxReg, bDim, preg);
        Reg::Duplicate(bReg, b, preg);
        Reg::Add(outReg, outReg, bReg, preg);
        Reg::Muls(outReg, outReg, aLenBytes, preg);
        Reg::Adds(outReg, outReg, a1BaseBytes, preg);
        Reg::StoreAlign(offsetAddr + base, outReg, preg);
    }
}

template <typename T, typename SeqType>
__aicore__ inline void ReverseSequenceSBAScatterDMA<T, SeqType>::Init(GM_ADDR x, GM_ADDR seqLengths, GM_ADDR y)
{
    xGm_.SetGlobalBuffer((__gm__ T*)x);
    seqGm_.SetGlobalBuffer((__gm__ SeqType*)seqLengths);
    yGm_.SetGlobalBuffer((__gm__ T*)y);
    pipe_->InitBuffer(dataQueue_, DMA_BUFFER_NUM, tilingData_->dataUbBytes);
    pipe_->InitBuffer(offsetQue_, DMA_BUFFER_NUM, tilingData_->offsetUbBytes);
}

template <typename T, typename SeqType>
__aicore__ inline void ReverseSequenceSBAScatterDMA<T, SeqType>::CopyIn(int64_t a1Idx, int64_t sStart, int64_t rows)
{
    LocalTensor<T> xLocal = dataQueue_.AllocTensor<T>();
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyExtParams copyExtParams;
    copyExtParams.blockCount = rows * tilingData_->bDim;
    copyExtParams.blockLen = tilingData_->aLenBytes;
    copyExtParams.srcStride = 0;
    copyExtParams.dstStride = (tilingData_->srcStrideBytes - DmaCeilAlign32(tilingData_->aLenBytes)) / 32;
    int64_t gmOffset = a1Idx * tilingData_->sDim * tilingData_->bDim * tilingData_->aDim +
                       sStart * tilingData_->bDim * tilingData_->aDim;
    DataCopyPad(xLocal, xGm_[gmOffset], copyExtParams, padParams);
    dataQueue_.EnQue<T>(xLocal);
}

template <typename T, typename SeqType>
__aicore__ inline void ReverseSequenceSBAScatterDMA<T, SeqType>::ScatterSeg(int64_t segRows, LocalTensor<T> srcLocal,
                                                                            LocalTensor<int64_t> offsetLocal)
{
    event_t eventV2MT3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventV2MT3);
    WaitFlag<HardEvent::V_MTE3>(eventV2MT3);

    ScatterParams scatterParams(static_cast<uint16_t>(segRows), static_cast<uint32_t>(tilingData_->aLenBytes),
                                static_cast<uint32_t>(tilingData_->bDim * tilingData_->srcStrideBytes));
    ScatterDataCopy(yGm_, srcLocal, offsetLocal, scatterParams);

    event_t eventMTE32V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    SetFlag<HardEvent::MTE3_V>(eventMTE32V);
    WaitFlag<HardEvent::MTE3_V>(eventMTE32V);
}

template <typename T, typename SeqType>
__aicore__ inline void ReverseSequenceSBAScatterDMA<T, SeqType>::Process()
{
    if (GetBlockIdx() >= tilingData_->usedCoreNum) {
        return;
    }
    int64_t startIdx = 0;
    int64_t endIdx = 0;
    if (GetBlockIdx() < tilingData_->blockTail) {
        startIdx = GetBlockIdx() * (tilingData_->blockFactor + 1);
        endIdx = startIdx + tilingData_->blockFactor + 1;
    } else {
        startIdx = GetBlockIdx() * tilingData_->blockFactor + tilingData_->blockTail;
        endIdx = startIdx + tilingData_->blockFactor;
    }
    uint32_t vfLen = platform::GetVRegSize() / sizeof(int64_t);
    int64_t srcStrideElems = tilingData_->srcStrideBytes / sizeof(T);
    for (int64_t loopIdx = startIdx; loopIdx < endIdx; loopIdx++) {
        int64_t a1Idx = loopIdx / tilingData_->sLoop;
        int64_t sIdx = loopIdx % tilingData_->sLoop;
        int64_t sStart = sIdx * tilingData_->ubFactorS;
        int64_t rows = tilingData_->ubFactorS;
        int64_t tail = tilingData_->sDim - sStart;
        if (rows > tail) {
            rows = tail;
        }
        int64_t a1BaseBytes = a1Idx * tilingData_->sDim * tilingData_->bDim * tilingData_->aLenBytes;

        CopyIn(a1Idx, sStart, rows);
        LocalTensor<T> xLocal = dataQueue_.DeQue<T>();
        for (int64_t b = 0; b < tilingData_->bDim; b++) {
            int64_t seqLen = static_cast<int64_t>(seqGm_.GetValue(b));
            if (seqLen <= 1) {
                seqLen = 0;
            }
            if (seqLen > tilingData_->sDim) {
                seqLen = tilingData_->sDim;
            }
            int64_t revRows = seqLen - sStart;
            if (revRows < 0) {
                revRows = 0;
            }
            if (revRows > rows) {
                revRows = rows;
            }
            int64_t passRows = rows - revRows;
            LocalTensor<T> srcRev = xLocal[b * srcStrideElems];
            LocalTensor<T> srcPass = xLocal[(b + revRows * tilingData_->bDim) * srcStrideElems];
            if (revRows > 0) {
                LocalTensor<int64_t> offsetLocal = offsetQue_.AllocTensor<int64_t>();
                GenSbaRevOffsetImpl((__ubuf__ int64_t*)offsetLocal.GetPhyAddr(), seqLen, sStart, revRows, b,
                                    tilingData_->bDim, tilingData_->aLenBytes, a1BaseBytes, vfLen);
                ScatterSeg(revRows, srcRev, offsetLocal);
                offsetQue_.FreeTensor(offsetLocal);
            }
            if (passRows > 0) {
                LocalTensor<int64_t> offsetLocal = offsetQue_.AllocTensor<int64_t>();
                GenSbaPassOffsetImpl((__ubuf__ int64_t*)offsetLocal.GetPhyAddr(), sStart + revRows, passRows, b,
                                     tilingData_->bDim, tilingData_->aLenBytes, a1BaseBytes, vfLen);
                ScatterSeg(passRows, srcPass, offsetLocal);
                offsetQue_.FreeTensor(offsetLocal);
            }
        }
        dataQueue_.FreeTensor(xLocal);
    }
}

} // namespace ReverseSequence

#endif // REVERSE_SEQUENCE_DMA_KERNEL_H_
