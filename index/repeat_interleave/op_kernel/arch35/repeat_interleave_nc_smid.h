/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef REPEAT_INTERLEAVE_NC_SMID_H
#define REPEAT_INTERLEAVE_NC_SMID_H

#include "op_kernel/platform_util.h"
#include "kernel_operator.h"
#include "op_kernel/math_util.h"
#include "repeat_interleave.h"
#include "repeat_interleave_small.h"
#include "cum_sum_exclusive.h"

namespace RepeatInterleave {
using namespace AscendC;

constexpr int64_t SMID_PREFIX_KEY_SCAN = 104;
constexpr int64_t SMID_PREFIX_KEY_UB_TABLE = 105;

constexpr int64_t MTE_ALIGN_BYTES = 32;
constexpr int64_t UB_ALIGN_ELEMS = 32;

constexpr int64_t SMID_READER_MAX_DIM = 3;

template <typename T, typename U, int64_t kPrefixKey>
class RepeatInterleaveNcImpl {
public:
    __aicore__ inline RepeatInterleaveNcImpl(const RepeatInterleaveTilingKernelDataNc& tilingData, TPipe& pipe)
        : tilingData_(tilingData), pipe_(pipe)
    {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR repeats, GM_ADDR y, GM_ADDR workspace);

    __aicore__ inline void Process();

private:
    __aicore__ inline void LoadRow(const AscendC::LocalTensor<T>& dst, int64_t rowBase, int64_t colStart,
                                   int64_t copyElemCount);
    __aicore__ inline void EmitNddma1Layer(const AscendC::LocalTensor<T>& dst, int64_t gmElemOffset,
                                           int64_t partialDimIdx, int64_t partialElemCount);
    __aicore__ inline void EmitNddma2Layer(const AscendC::LocalTensor<T>& dst, int64_t gmElemOffset,
                                           int64_t partialDimIdx, int64_t partialElemCount);
    __aicore__ inline void EmitNddma3Layer(const AscendC::LocalTensor<T>& dst, int64_t gmElemOffset,
                                           int64_t partialDimIdx, int64_t partialElemCount);
    __aicore__ inline void LoadRepeatsChunk(int64_t chunkStart);
    __aicore__ inline int64_t GetRepeatValue(int64_t axisIdx);
    __aicore__ inline void ScanPrefixUb();
    __aicore__ inline int64_t GetInclPrefix(int64_t axisIdx);
    __aicore__ inline int64_t GetOuterBase(int64_t outerIdx);
    __aicore__ inline void ProcessRow(int64_t gmRowBase, int64_t colTileStart, int64_t tileElemCount,
                                      int64_t repeatTimes, int64_t outElemBase);
    __aicore__ inline void ProcessFill(int64_t gmRowBase, int64_t colStart, int64_t copyElemCount, int64_t repeatTimes,
                                       int64_t outElemBase);
    __aicore__ inline void WriteOut(const LocalTensor<T>& xInLocal, int64_t repeatCopies, int64_t copyElemCount,
                                    int64_t dstElemOffset);

    TPipe& pipe_;
    AscendC::GlobalTensor<T> xGm_;
    AscendC::GlobalTensor<U> repeatsGm_;
    AscendC::GlobalTensor<T> yGm_;
    AscendC::GlobalTensor<int64_t> prefixGm_;

    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, DOUBLE_BUFFER> dataQueue_;
    TQue<QuePosition::VECIN, 1> repeatsQueue_;

    const RepeatInterleaveTilingKernelDataNc& tilingData_;

    bool repeatChunkValid_{false};
    int64_t repeatChunkHead_{0};
    int64_t repeatChunkTail_{0};
    LocalTensor<U> repeatChunkLocal_;
    AscendC::TBuf<TPosition::VECCALC> prefixScanTmpBuf_;
    AscendC::TBuf<TPosition::VECCALC> prefixCastBuf_;
    int64_t partialDimSpan_{1};
    int64_t rowElemCount_{1};
};

template <typename T, typename U, int64_t kPrefixKey>
__aicore__ inline void RepeatInterleaveNcImpl<T, U, kPrefixKey>::Init(GM_ADDR x, GM_ADDR repeats, GM_ADDR y,
                                                                      GM_ADDR workspace)
{
    xGm_.SetGlobalBuffer((__gm__ T*)x);
    repeatsGm_.SetGlobalBuffer((__gm__ U*)repeats);
    yGm_.SetGlobalBuffer((__gm__ T*)y);
    prefixGm_.SetGlobalBuffer((__gm__ int64_t*)workspace);

    partialDimSpan_ = 1;
    if (tilingData_.tailDimNum > 0) {
        for (int64_t i = tilingData_.tailDimNum - tilingData_.dmaLevel; i < tilingData_.tailDimNum; ++i) {
            partialDimSpan_ *= tilingData_.tailDimSize[i];
        }
    }

    rowElemCount_ = 1;
    for (int64_t i = 0; i < tilingData_.tailDimNum; ++i) {
        rowElemCount_ *= tilingData_.tailDimSize[i];
    }

    pipe_.InitBuffer(repeatsQueue_, 1, tilingData_.repeatCapacity * sizeof(U));
    const int64_t xInCapacity = Ops::Base::CeilDiv(tilingData_.copyBlockSize, UB_ALIGN_ELEMS) * UB_ALIGN_ELEMS;
    pipe_.InitBuffer(dataQueue_, DOUBLE_BUFFER, xInCapacity * sizeof(T));

    if constexpr (kPrefixKey == SMID_PREFIX_KEY_UB_TABLE) {
        const int64_t scanBytes = Ops::Base::CeilDiv(tilingData_.axisLen * static_cast<int64_t>(sizeof(int64_t)),
                                                     MTE_ALIGN_BYTES) *
                                      MTE_ALIGN_BYTES +
                                  MTE_ALIGN_BYTES;
        pipe_.InitBuffer(prefixScanTmpBuf_, static_cast<uint32_t>(scanBytes));
        if constexpr (!std::is_same_v<U, int64_t>) {
            pipe_.InitBuffer(prefixCastBuf_, static_cast<uint32_t>(scanBytes));
        }
    }
}

template <typename T, typename U, int64_t kPrefixKey>
__aicore__ inline void RepeatInterleaveNcImpl<T, U, kPrefixKey>::LoadRepeatsChunk(int64_t chunkStart)
{
    if (repeatChunkValid_) {
        repeatsQueue_.FreeTensor(repeatChunkLocal_);
        repeatChunkValid_ = false;
    }
    int64_t chunkElemCount = min(tilingData_.repeatCapacity, tilingData_.axisLen - chunkStart);
    DataCopyExtParams inParams = {1, static_cast<uint32_t>(chunkElemCount * sizeof(U)), 0, 0, 0};
    DataCopyPadExtParams<U> padParams = {false, 0, 0, 0};
    LocalTensor<U> repeatChunkTensor = repeatsQueue_.AllocTensor<U>();
    DataCopyPad(repeatChunkTensor, repeatsGm_[chunkStart], inParams, padParams);
    repeatsQueue_.EnQue(repeatChunkTensor);
    repeatChunkLocal_ = repeatsQueue_.DeQue<U>();
    event_t eventIdMte2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    SetFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
    WaitFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
    repeatChunkHead_ = chunkStart;
    repeatChunkTail_ = chunkStart + chunkElemCount;
    repeatChunkValid_ = true;
}

template <typename T, typename U, int64_t kPrefixKey>
__aicore__ inline int64_t RepeatInterleaveNcImpl<T, U, kPrefixKey>::GetRepeatValue(int64_t axisIdx)
{
    if (tilingData_.repeatScalarValue > -1) {
        return tilingData_.repeatScalarValue;
    }
    if constexpr (kPrefixKey == SMID_PREFIX_KEY_UB_TABLE && std::is_same_v<U, int64_t>) {
        int64_t cur = repeatChunkLocal_.GetValue(static_cast<uint32_t>(axisIdx));
        int64_t prev = (axisIdx == 0) ? 0 : repeatChunkLocal_.GetValue(static_cast<uint32_t>(axisIdx - 1));
        return cur - prev;
    }
    if (!repeatChunkValid_ || axisIdx < repeatChunkHead_ || axisIdx >= repeatChunkTail_) {
        LoadRepeatsChunk(axisIdx);
    }
    return static_cast<int64_t>(repeatChunkLocal_.GetValue(static_cast<uint32_t>(axisIdx - repeatChunkHead_)));
}

template <typename T, typename U, int64_t kPrefixKey>
__aicore__ inline void RepeatInterleaveNcImpl<T, U, kPrefixKey>::ScanPrefixUb()
{
    LoadRepeatsChunk(0);
    auto vWaitMteEventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(vWaitMteEventID);
    WaitFlag<HardEvent::MTE2_V>(vWaitMteEventID);
    __ubuf__ U* repeatsAddr = (__ubuf__ U*)repeatChunkLocal_.GetPhyAddr();
    __ubuf__ int64_t* prefixAddr = nullptr;
    if constexpr (std::is_same_v<U, int64_t>) {
        prefixAddr = reinterpret_cast<__ubuf__ int64_t*>(repeatsAddr);
    } else {
        prefixAddr = (__ubuf__ int64_t*)prefixCastBuf_.Get<int64_t>().GetPhyAddr();
    }
    __ubuf__ int64_t* tmpAddr = (__ubuf__ int64_t*)prefixScanTmpBuf_.Get<int64_t>().GetPhyAddr();

    uint32_t vfLen = Ops::Base::GetVRegSize() / sizeof(int32_t);
    uint32_t vfLenB64 = Ops::Base::GetVRegSize() / sizeof(int64_t);
    uint32_t dataLen = static_cast<uint32_t>(tilingData_.axisLen);
    uint32_t rows = vfLen;
    uint32_t cols = (dataLen + vfLen - 1) / vfLen;
    uint16_t loopB64 = static_cast<uint16_t>((dataLen + vfLenB64 - 1) / vfLenB64);
    uint16_t size0 = static_cast<uint16_t>(cols);
    uint16_t size1 = static_cast<uint16_t>(cols / vfLen);
    uint16_t tailSize1 = static_cast<uint16_t>(cols - size1 * vfLen);
    if (tailSize1 == 0) {
        size1--;
        tailSize1 = static_cast<uint16_t>(vfLen);
    }
    ComputeSingleLoopPrefixSumVf<U, int64_t>(repeatsAddr, prefixAddr, tmpAddr, vfLen, rows, cols, size0, size1,
                                             tailSize1, vfLenB64, loopB64);
    auto sWaitVEventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(sWaitVEventID);
    WaitFlag<HardEvent::V_S>(sWaitVEventID);
}

template <typename T, typename U, int64_t kPrefixKey>
__aicore__ inline int64_t RepeatInterleaveNcImpl<T, U, kPrefixKey>::GetInclPrefix(int64_t axisIdx)
{
    if constexpr (std::is_same_v<U, int64_t>) {
        return repeatChunkLocal_.GetValue(static_cast<uint32_t>(axisIdx));
    } else {
        return prefixCastBuf_.Get<int64_t>().GetValue(static_cast<uint32_t>(axisIdx));
    }
}

template <typename T, typename U, int64_t kPrefixKey>
__aicore__ inline void RepeatInterleaveNcImpl<T, U, kPrefixKey>::LoadRow(const AscendC::LocalTensor<T>& dst,
                                                                         int64_t rowBase, int64_t colStart,
                                                                         int64_t copyElemCount)
{
    int64_t innerDimProd[SMID_READER_MAX_DIM] = {1, 1, 1};
    for (int64_t i = tilingData_.tailDimNum - 2; i >= 0; --i) {
        innerDimProd[i] = innerDimProd[i + 1] * tilingData_.tailDimSize[i + 1];
    }

    const int64_t partialDimIdx = tilingData_.tailDimNum - tilingData_.dmaLevel;
    const int64_t innerFullElemCount = innerDimProd[partialDimIdx];
    const int64_t partialElemCount = copyElemCount / innerFullElemCount;

    int64_t coord[SMID_READER_MAX_DIM] = {0, 0, 0};
    for (int64_t i = 0; i <= partialDimIdx; ++i) {
        coord[i] = (colStart / innerDimProd[i]) % tilingData_.tailDimSize[i];
    }
    int64_t gmElemOffset = rowBase;
    for (int64_t i = 0; i <= partialDimIdx; ++i) {
        gmElemOffset += coord[i] * tilingData_.tailDimStride[i];
    }
    NdDmaDci();
    if (tilingData_.dmaLevel == 1) {
        EmitNddma1Layer(dst, gmElemOffset, partialDimIdx, partialElemCount);
    } else if (tilingData_.dmaLevel == 2) {
        EmitNddma2Layer(dst, gmElemOffset, partialDimIdx, partialElemCount);
    } else {
        EmitNddma3Layer(dst, gmElemOffset, partialDimIdx, partialElemCount);
    }
}

template <typename T, typename U, int64_t kPrefixKey>
__aicore__ inline int64_t RepeatInterleaveNcImpl<T, U, kPrefixKey>::GetOuterBase(int64_t outerIdx)
{
    int64_t base = 0;
    int64_t rem = outerIdx;
    for (int64_t i = tilingData_.outerDimNum - 1; i >= 0; --i) {
        int64_t dimSize = tilingData_.outerDimSize[i];
        base += (rem % dimSize) * tilingData_.outerDimStride[i];
        rem /= dimSize;
    }
    return base;
}

template <typename T, typename U, int64_t kPrefixKey>
__aicore__ inline void RepeatInterleaveNcImpl<T, U, kPrefixKey>::Process()
{
    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if (blockIdx >= tilingData_.usedCoreNum) {
        return;
    }
    int64_t rowCount = tilingData_.axisLen;
    for (int64_t i = 0; i < tilingData_.outerDimNum; ++i) {
        rowCount *= tilingData_.outerDimSize[i];
    }
    const int64_t colTileNumPerRow = Ops::Base::CeilDiv(rowElemCount_, tilingData_.colTileElemCount);
    const int64_t rowStartIdx = (blockIdx / colTileNumPerRow) * tilingData_.rowsPerCore;
    const int64_t rowEndIdx = min(rowStartIdx + tilingData_.rowsPerCore, rowCount);
    const int64_t colTileIdx = blockIdx % colTileNumPerRow;
    const int64_t colTileStart = colTileIdx * tilingData_.colTileElemCount;
    if (colTileStart >= rowElemCount_) {
        return;
    }
    const int64_t tileElemCount = min(tilingData_.colTileElemCount, rowElemCount_ - colTileStart);

    int64_t outerIdx = rowStartIdx / tilingData_.axisLen;
    int64_t axisIdx = rowStartIdx - outerIdx * tilingData_.axisLen;
    int64_t gmOuterBase = GetOuterBase(outerIdx);
    int64_t prefixBefore = 0;
    if (tilingData_.repeatScalarValue > -1) {
        prefixBefore = axisIdx * tilingData_.repeatScalarValue;
    } else if constexpr (kPrefixKey == SMID_PREFIX_KEY_SCAN) {
        LoadRepeatsChunk(0);
        prefixBefore = 0;
        for (int64_t k = 0; k < axisIdx; ++k) {
            prefixBefore += GetRepeatValue(k);
        }
    } else if constexpr (kPrefixKey == SMID_PREFIX_KEY_UB_TABLE) {
        ScanPrefixUb();
        prefixBefore = (axisIdx == 0) ? 0 : GetInclPrefix(axisIdx - 1);
    } else {
        prefixBefore = prefixGm_.GetValue(axisIdx);
    }
    int64_t outElemCursor = outerIdx * tilingData_.totalOutAxis * rowElemCount_ + prefixBefore * rowElemCount_;
    for (int64_t rowIdx = rowStartIdx; rowIdx < rowEndIdx; ++rowIdx) {
        int64_t repeatTimes = GetRepeatValue(axisIdx);
        if (repeatTimes > 0) {
            ProcessRow(gmOuterBase + axisIdx * tilingData_.axisStride, colTileStart, tileElemCount, repeatTimes,
                       outElemCursor);
        }
        outElemCursor += repeatTimes * rowElemCount_;
        ++axisIdx;
        if (axisIdx == tilingData_.axisLen) {
            axisIdx = 0;
            ++outerIdx;
            if (rowIdx + 1 < rowEndIdx) {
                gmOuterBase = GetOuterBase(outerIdx);
            }
        }
    }
}

template <typename T, typename U, int64_t kPrefixKey>
__aicore__ inline void RepeatInterleaveNcImpl<T, U, kPrefixKey>::ProcessRow(int64_t gmRowBase, int64_t colTileStart,
                                                                            int64_t tileElemCount, int64_t repeatTimes,
                                                                            int64_t outElemBase)
{
    const int64_t colTileEnd = colTileStart + tileElemCount;
    const int64_t copyBlockSize = tilingData_.copyBlockSize;
    int64_t colStart = colTileStart;
    while (colStart < colTileEnd) {
        int64_t segEnd = colStart + (partialDimSpan_ - colStart % partialDimSpan_);
        if (segEnd > colTileEnd) {
            segEnd = colTileEnd;
        }
        for (int64_t fillStart = colStart; fillStart < segEnd; fillStart += copyBlockSize) {
            int64_t copyElemCount = min(copyBlockSize, segEnd - fillStart);
            ProcessFill(gmRowBase, fillStart, copyElemCount, repeatTimes, outElemBase);
        }
        colStart = segEnd;
    }
}

template <typename T, typename U, int64_t kPrefixKey>
__aicore__ inline void RepeatInterleaveNcImpl<T, U, kPrefixKey>::ProcessFill(int64_t gmRowBase, int64_t colStart,
                                                                             int64_t copyElemCount, int64_t repeatTimes,
                                                                             int64_t outElemBase)
{
    LocalTensor<T> xInAlloc = dataQueue_.AllocTensor<T>();
    LoadRow(xInAlloc, gmRowBase, colStart, copyElemCount);
    dataQueue_.EnQue(xInAlloc);
    LocalTensor<T> xInLocal = dataQueue_.DeQue<T>();
    constexpr int64_t loop1SizeLimit = (1LL << 21) - 1;
    int64_t copiesRemaining = repeatTimes;
    int64_t copiesDone = 0;
    while (copiesRemaining > 0) {
        int64_t repeatCopies = min(copiesRemaining, loop1SizeLimit);
        WriteOut(xInLocal, repeatCopies, copyElemCount, outElemBase + copiesDone * rowElemCount_ + colStart);
        copiesRemaining -= repeatCopies;
        copiesDone += repeatCopies;
    }
    dataQueue_.FreeTensor(xInLocal);
}

template <typename T, typename U, int64_t kPrefixKey>
__aicore__ inline void RepeatInterleaveNcImpl<T, U, kPrefixKey>::WriteOut(const LocalTensor<T>& xInLocal,
                                                                          int64_t repeatCopies, int64_t copyElemCount,
                                                                          int64_t dstElemOffset)
{
    LoopModeParams loopParams;
    loopParams.loop1Size = static_cast<uint32_t>(repeatCopies);
    loopParams.loop2Size = 1;
    loopParams.loop1SrcStride = 0;
    loopParams.loop2SrcStride = 0;
    loopParams.loop1DstStride = static_cast<uint64_t>(rowElemCount_ * sizeof(T));
    loopParams.loop2DstStride = 0;
    SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);
    DataCopyExtParams outParams;
    outParams.blockCount = 1;
    outParams.blockLen = static_cast<uint32_t>(copyElemCount * sizeof(T));
    outParams.srcStride = 0;
    outParams.dstStride = 0;
    DataCopyPad<T, PaddingMode::Compact>(yGm_[dstElemOffset], xInLocal, outParams);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
}
template <typename T, typename U, int64_t kPrefixKey>
__aicore__ inline void RepeatInterleaveNcImpl<T, U, kPrefixKey>::EmitNddma1Layer(const AscendC::LocalTensor<T>& dst,
                                                                                 int64_t gmElemOffset,
                                                                                 int64_t partialDimIdx,
                                                                                 int64_t partialElemCount)
{
    static constexpr NdDmaConfig nddmaCfg = {};
    NdDmaLoopInfo<1> li{};
    li.loopSize[0] = static_cast<uint32_t>(partialElemCount);
    li.loopSrcStride[0] = static_cast<uint64_t>(tilingData_.tailDimStride[partialDimIdx]);
    li.loopDstStride[0] = 1;
    NdDmaParams<T, 1> param{li, (T)0};
    DataCopy<T, 1, nddmaCfg>(dst, xGm_[gmElemOffset], param);
}

template <typename T, typename U, int64_t kPrefixKey>
__aicore__ inline void RepeatInterleaveNcImpl<T, U, kPrefixKey>::EmitNddma2Layer(const AscendC::LocalTensor<T>& dst,
                                                                                 int64_t gmElemOffset,
                                                                                 int64_t partialDimIdx,
                                                                                 int64_t partialElemCount)
{
    static constexpr NdDmaConfig nddmaCfg = {};
    NdDmaLoopInfo<2> li{};
    li.loopSize[0] = static_cast<uint32_t>(tilingData_.tailDimSize[tilingData_.tailDimNum - 1]);
    li.loopSrcStride[0] = static_cast<uint64_t>(tilingData_.tailDimStride[tilingData_.tailDimNum - 1]);
    li.loopDstStride[0] = 1;
    li.loopSize[1] = static_cast<uint32_t>(partialElemCount);
    li.loopSrcStride[1] = static_cast<uint64_t>(tilingData_.tailDimStride[partialDimIdx]);
    li.loopDstStride[1] = static_cast<uint32_t>(tilingData_.tailDimSize[tilingData_.tailDimNum - 1]);
    NdDmaParams<T, 2> param{li, (T)0};
    DataCopy<T, 2, nddmaCfg>(dst, xGm_[gmElemOffset], param);
}

template <typename T, typename U, int64_t kPrefixKey>
__aicore__ inline void RepeatInterleaveNcImpl<T, U, kPrefixKey>::EmitNddma3Layer(const AscendC::LocalTensor<T>& dst,
                                                                                 int64_t gmElemOffset,
                                                                                 int64_t partialDimIdx,
                                                                                 int64_t partialElemCount)
{
    static constexpr NdDmaConfig nddmaCfg = {};
    NdDmaLoopInfo<3> li{};
    li.loopSize[0] = static_cast<uint32_t>(tilingData_.tailDimSize[tilingData_.tailDimNum - 1]);
    li.loopSrcStride[0] = static_cast<uint64_t>(tilingData_.tailDimStride[tilingData_.tailDimNum - 1]);
    li.loopDstStride[0] = 1;
    li.loopSize[1] = static_cast<uint32_t>(tilingData_.tailDimSize[tilingData_.tailDimNum - 2]);
    li.loopSrcStride[1] = static_cast<uint64_t>(tilingData_.tailDimStride[tilingData_.tailDimNum - 2]);
    li.loopDstStride[1] = static_cast<uint32_t>(tilingData_.tailDimSize[tilingData_.tailDimNum - 1]);
    li.loopSize[2] = static_cast<uint32_t>(partialElemCount);
    li.loopSrcStride[2] = static_cast<uint64_t>(tilingData_.tailDimStride[partialDimIdx]);
    li.loopDstStride[2] = static_cast<uint32_t>(tilingData_.tailDimSize[tilingData_.tailDimNum - 1] *
                                                tilingData_.tailDimSize[tilingData_.tailDimNum - 2]);
    NdDmaParams<T, 3> param{li, (T)0};
    DataCopy<T, 3, nddmaCfg>(dst, xGm_[gmElemOffset], param);
}

} // namespace RepeatInterleave
#endif // REPEAT_INTERLEAVE_NC_SMID_H
