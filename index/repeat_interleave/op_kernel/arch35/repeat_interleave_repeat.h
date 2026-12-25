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
 * \file repeat_interleave.h
 * \brief
 */

#ifndef REPEAT_INTERLEAVE_REPEAT_H
#define REPEAT_INTERLEAVE_REPEAT_H

#include "op_kernel/platform_util.h"
#include "kernel_operator.h"
#include "op_kernel/math_util.h"
#include "repeat_interleave_base.h"

namespace RepeatInterleave {
using namespace AscendC;

constexpr uint32_t UB_REPEAT_NUM_BUFFER = 16384;
constexpr uint32_t CP_AXIS = 2;
constexpr uint32_t REPEAT_AXIS = 1;

template <bool SINGLE_REG, typename T>
__simd_callee__ inline void CopyCpRows(__ubuf__ T*& src, __ubuf__ T*& dst, AscendC::Reg::UnalignRegForStore& uOut,
                                       uint16_t rows, uint16_t repeats, uint16_t size, uint16_t stride, uint16_t tail)
{
    AscendC::Reg::UnalignRegForLoad uIn;
    AscendC::Reg::RegTensor<T> data;
    for (uint16_t row = 0; row < rows; ++row) {
        if constexpr (SINGLE_REG) {
            // 单个寄存器能容纳整行时，只加载一次。
            AscendC::Reg::LoadUnAlignPre(uIn, src);
            AscendC::Reg::LoadUnAlign<T, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(data, uIn, src, tail);
            for (uint16_t j = 0; j < repeats; ++j) {
                AscendC::Reg::StoreUnAlign(dst, data, uOut, tail);
            }
        } else {
            __ubuf__ T* rowStart = src;
            for (uint16_t j = 0; j < repeats; ++j) {
                src = rowStart;
                AscendC::Reg::LoadUnAlignPre(uIn, src);
                for (uint16_t i = 0; i < size; ++i) {
                    AscendC::Reg::LoadUnAlign<T, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(data, uIn, src, stride);
                    AscendC::Reg::StoreUnAlign(dst, data, uOut, stride);
                }
                AscendC::Reg::LoadUnAlign<T, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(data, uIn, src, tail);
                AscendC::Reg::StoreUnAlign(dst, data, uOut, tail);
            }
        }
    }
}

// 首尾残行和完整行共用游标，整个输出块只刷一次非对齐尾部。
template <bool SINGLE_REG, typename T>
__simd_vf__ inline void CopyCpToRepeatOutUnalignVf(__ubuf__ T* src, __ubuf__ T* dst, uint16_t size, uint16_t stride,
                                                   uint16_t strideTail, uint16_t headRows, uint16_t head, uint16_t rows,
                                                   uint16_t repeats, uint16_t tailRows, uint16_t tail)
{
    AscendC::Reg::UnalignRegForStore uOut;
    CopyCpRows<SINGLE_REG>(src, dst, uOut, headRows, head, size, stride, strideTail);
    CopyCpRows<SINGLE_REG>(src, dst, uOut, rows, repeats, size, stride, strideTail);
    CopyCpRows<SINGLE_REG>(src, dst, uOut, tailRows, tail, size, stride, strideTail);
    AscendC::Reg::StoreUnAlignPost(dst, uOut, 0);
}

template <typename X_T, typename Y_SIZE_T, typename REPEAT_T, typename CAST_T, bool IS_SINGLE_REPEAT = false>
class RepeatInterleaveRepeatImpl {
public:
    __aicore__ inline RepeatInterleaveRepeatImpl(const RepeatInterleaveTilingKernelRepeat& tilingData, TPipe& pipe)
        : tilingData_(tilingData), pipe_(pipe){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR repeats, GM_ADDR y, GM_ADDR workspace);
    __aicore__ inline void CopyInX(Y_SIZE_T handleStartCpIdx, Y_SIZE_T blockCount, Y_SIZE_T dataCount);
    __aicore__ inline Y_SIZE_T GetCurRepeatNum(Y_SIZE_T row);
    __aicore__ inline void CopyCpToRepeatOut(const LocalTensor<X_T>& in, LocalTensor<X_T>& out, Y_SIZE_T row,
                                             Y_SIZE_T head, Y_SIZE_T rows, Y_SIZE_T repeats, Y_SIZE_T tail);
    __aicore__ inline void CopyXToMatchOut(Y_SIZE_T startCpIdx, Y_SIZE_T cpCount);
    __aicore__ inline void CopyMatchOutToY(LocalTensor<X_T> xOutLocal);
    __aicore__ inline void CopyOneSliceToOut(Y_SIZE_T yOffset, Y_SIZE_T curRepeatNum, Y_SIZE_T dataCount);
    __aicore__ inline void CopyOneSliceInX(Y_SIZE_T xOffset, Y_SIZE_T dataCount);
    __aicore__ inline Y_SIZE_T GetTotalProcessCp();
    __aicore__ inline void ProcessCpSplitMatchToUb();
    __aicore__ inline void ProcessSplitCpForKernel();
    __aicore__ inline void ProcessCpMatchToUb();
    __aicore__ inline void ProcessWholeCp();
    __aicore__ inline void GetRepeatIdxAndReverse(int64_t repeatsStart, int64_t repeatsEnd);
    __aicore__ inline void Process();

private:
    __aicore__ inline Y_SIZE_T GetUbCapacity() const
    {
        return min(tilingData_.cpCountInUb, static_cast<int64_t>(UINT16_MAX));
    }

    __aicore__ inline bool CanBatchCopy(Y_SIZE_T capacity) const
    {
        if constexpr (IS_SINGLE_REPEAT) {
            return tilingData_.repeatsCount > 0 && tilingData_.repeatsCount <= capacity;
        }
        return false;
    }

    __aicore__ inline void CopyRowInChunks(const LocalTensor<X_T>& in, LocalTensor<X_T>& out, Y_SIZE_T row,
                                           Y_SIZE_T remain, Y_SIZE_T capacity);
    __aicore__ inline void CopyRowsIndividually(const LocalTensor<X_T>& in, Y_SIZE_T startCpIdx, Y_SIZE_T cpCount,
                                                Y_SIZE_T capacity);
    __aicore__ inline void CopyXToMatchOutSingleBatch(const LocalTensor<X_T>& in, Y_SIZE_T startCpIdx, Y_SIZE_T cpCount,
                                                      Y_SIZE_T capacity);

    TPipe& pipe_;
    AscendC::GlobalTensor<X_T> xGm_;
    AscendC::GlobalTensor<REPEAT_T> repeatsGm_;
    AscendC::GlobalTensor<X_T> yGm_;
    AscendC::GlobalTensor<CAST_T> prefixSumGm_;

    TQue<QuePosition::VECIN, DOUBLE_BUFFER> xInQueue_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, DOUBLE_BUFFER> xInOutQueue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> xOutQueue_;
    TBuf<QuePosition::VECCALC> repeatBuf_;
    TBuf<QuePosition::VECCALC> tmpBuf_;
    const RepeatInterleaveTilingKernelRepeat& tilingData_;

    Y_SIZE_T copyToMatchOutNum_{0};
    Y_SIZE_T copyToGmNum_{0};
    Y_SIZE_T outStartOffset_{0};
    Y_SIZE_T curRepeatHeadPos_{0};
    Y_SIZE_T firstRow_{0};
    Y_SIZE_T lastRow_{0};
    Y_SIZE_T startRepeatIdx_{0};
    Y_SIZE_T endRepeatIdx_{0};
    Y_SIZE_T startRepeatIdxRemain_{0};
    Y_SIZE_T endRepeatIdxRemain_{0};
    Y_SIZE_T repeatOffsetBase_{0};
    Y_SIZE_T curRepeatSize_{0};
    Y_SIZE_T endBatchIdx_{0};
    Y_SIZE_T startBatchIdx_{0};
};

template <typename X_T, typename Y_SIZE_T, typename REPEAT_T, typename CAST_T, bool IS_SINGLE_REPEAT>
__aicore__ inline void RepeatInterleaveRepeatImpl<X_T, Y_SIZE_T, REPEAT_T, CAST_T, IS_SINGLE_REPEAT>::Init(
    GM_ADDR x, GM_ADDR repeats, GM_ADDR y, GM_ADDR workspace)
{
    xGm_.SetGlobalBuffer((__gm__ X_T*)x);
    yGm_.SetGlobalBuffer((__gm__ X_T*)y);
    if constexpr (!IS_SINGLE_REPEAT) {
        repeatsGm_.SetGlobalBuffer((__gm__ REPEAT_T*)repeats);
        pipe_.InitBuffer(repeatBuf_, UB_REPEAT_NUM_BUFFER);
        pipe_.InitBuffer(tmpBuf_, platform::GetUbBlockSize());
        prefixSumGm_.SetGlobalBuffer((__gm__ CAST_T*)workspace);
    }
    if (tilingData_.isSplitCPForKernel) {
        pipe_.InitBuffer(xInOutQueue_, DOUBLE_BUFFER,
                         ops::Aligned(static_cast<uint64_t>((tilingData_.eachCoreCpCount + 1) * sizeof(X_T)),
                                      static_cast<uint64_t>(platform::GetUbBlockSize())));
    } else if (tilingData_.isSplitCP) {
        pipe_.InitBuffer(xInOutQueue_, DOUBLE_BUFFER,
                         tilingData_.cpCountInUb * tilingData_.cpSliceFactorAlign * sizeof(X_T));
    } else {
        pipe_.InitBuffer(
            xInQueue_, DOUBLE_BUFFER,
            ops::Aligned(static_cast<uint64_t>(tilingData_.cpCountInUb * tilingData_.mergedDims[CP_AXIS] * sizeof(X_T)),
                         static_cast<uint64_t>(platform::GetUbBlockSize())));
        pipe_.InitBuffer(
            xOutQueue_, DOUBLE_BUFFER,
            ops::Aligned(static_cast<uint64_t>(tilingData_.cpCountInUb * tilingData_.mergedDims[CP_AXIS] * sizeof(X_T)),
                         static_cast<uint64_t>(platform::GetUbBlockSize())));
    }
}

template <typename X_T, typename Y_SIZE_T, typename REPEAT_T, typename CAST_T, bool IS_SINGLE_REPEAT>
__aicore__ inline void RepeatInterleaveRepeatImpl<X_T, Y_SIZE_T, REPEAT_T, CAST_T, IS_SINGLE_REPEAT>::CopyMatchOutToY(
    LocalTensor<X_T> xOutLocal)
{
    xOutQueue_.EnQue(xOutLocal);
    xOutLocal = xOutQueue_.DeQue<X_T>();
    DataCopyExtParams outParams;
    outParams.blockCount = static_cast<uint16_t>(1);
    outParams.blockLen = static_cast<uint32_t>(copyToMatchOutNum_ * tilingData_.mergedDims[CP_AXIS]) * sizeof(X_T);
    outParams.srcStride = 0;
    outParams.dstStride = 0;
    DataCopyPad(yGm_[outStartOffset_ + copyToGmNum_], xOutLocal, outParams);
    copyToGmNum_ += copyToMatchOutNum_ * static_cast<Y_SIZE_T>(tilingData_.mergedDims[CP_AXIS]);
    copyToMatchOutNum_ = 0;
    xOutQueue_.FreeTensor(xOutLocal);
}

template <typename X_T, typename Y_SIZE_T, typename REPEAT_T, typename CAST_T, bool IS_SINGLE_REPEAT>
__aicore__ inline void RepeatInterleaveRepeatImpl<X_T, Y_SIZE_T, REPEAT_T, CAST_T, IS_SINGLE_REPEAT>::CopyCpToRepeatOut(
    const LocalTensor<X_T>& in, LocalTensor<X_T>& out, Y_SIZE_T row, Y_SIZE_T head, Y_SIZE_T rows, Y_SIZE_T repeats,
    Y_SIZE_T tail)
{
    const uint32_t cpBytes = tilingData_.mergedDims[CP_AXIS] * sizeof(X_T);
    __ubuf__ int8_t* src = (__ubuf__ int8_t*)in.GetPhyAddr() + row * cpBytes;
    __ubuf__ int8_t* dst = (__ubuf__ int8_t*)out.GetPhyAddr() + copyToMatchOutNum_ * cpBytes;
    const uint16_t stride = Ops::Base::GetVRegSize();
    const uint16_t size = (cpBytes - 1) / stride;
    const uint16_t strideTail = cpBytes - size * stride;
    if (size == 0) {
        CopyCpToRepeatOutUnalignVf<true>(src, dst, size, stride, strideTail, head != 0, head, rows, repeats, tail != 0,
                                         tail);
    } else {
        CopyCpToRepeatOutUnalignVf<false>(src, dst, size, stride, strideTail, head != 0, head, rows, repeats, tail != 0,
                                          tail);
    }
    copyToMatchOutNum_ += head + rows * repeats + tail;
}

template <typename X_T, typename Y_SIZE_T, typename REPEAT_T, typename CAST_T, bool IS_SINGLE_REPEAT>
__aicore__ inline Y_SIZE_T
RepeatInterleaveRepeatImpl<X_T, Y_SIZE_T, REPEAT_T, CAST_T, IS_SINGLE_REPEAT>::GetCurRepeatNum(Y_SIZE_T row)
{
    if (row == firstRow_) {
        return startRepeatIdxRemain_;
    }
    if (row == lastRow_) {
        return endRepeatIdxRemain_;
    }
    if constexpr (IS_SINGLE_REPEAT) {
        return static_cast<Y_SIZE_T>(tilingData_.repeatsCount);
    } else {
        const Y_SIZE_T axis = static_cast<Y_SIZE_T>(tilingData_.mergedDims[REPEAT_AXIS]);
        const Y_SIZE_T curRepeatIdx = row % axis;
        // UB中没有所需索引，需重新拷贝
        if (curRepeatIdx >= repeatOffsetBase_ + curRepeatSize_ || curRepeatIdx < repeatOffsetBase_) {
            const Y_SIZE_T curBatchIdx = row / axis;
            Y_SIZE_T copyLen = 0;
            // blockFactorUbRepeat 不从 tiling获取，这里直接定义
            if (static_cast<Y_SIZE_T>(UB_REPEAT_NUM_BUFFER / sizeof(REPEAT_T)) >=
                static_cast<Y_SIZE_T>(tilingData_.mergedDims[REPEAT_AXIS])) {
                // 拷贝全部索引
                if (endBatchIdx_ == curBatchIdx) {
                    copyLen = endRepeatIdx_ - curRepeatIdx + 1;
                    curRepeatHeadPos_ = curRepeatIdx;
                } else if ((endBatchIdx_ == curBatchIdx + 1) && (endRepeatIdx_ < curRepeatIdx)) {
                    copyLen = static_cast<Y_SIZE_T>(tilingData_.mergedDims[REPEAT_AXIS]) - curRepeatIdx;
                    curRepeatHeadPos_ = curRepeatIdx;
                } else {
                    copyLen = static_cast<Y_SIZE_T>(tilingData_.mergedDims[REPEAT_AXIS]);
                    curRepeatHeadPos_ = 0;
                }
            } else {
                // 拷贝部分索引
                if (endBatchIdx_ == curBatchIdx) {
                    copyLen = min((endRepeatIdx_ - curRepeatIdx + 1),
                                  static_cast<Y_SIZE_T>(UB_REPEAT_NUM_BUFFER / sizeof(REPEAT_T)));
                    curRepeatHeadPos_ = curRepeatIdx;
                } else {
                    copyLen = min(static_cast<Y_SIZE_T>(tilingData_.mergedDims[REPEAT_AXIS]) - curRepeatIdx,
                                  static_cast<Y_SIZE_T>(UB_REPEAT_NUM_BUFFER / sizeof(REPEAT_T)));
                    curRepeatHeadPos_ = curRepeatIdx;
                }
            }

            curRepeatSize_ = copyLen;
            repeatOffsetBase_ = curRepeatHeadPos_;
            DataCopyExtParams inParams = {1, static_cast<uint32_t>(copyLen * sizeof(REPEAT_T)), 0, 0, 0};
            DataCopyPadExtParams<REPEAT_T> padParams = {false, 0, 0, 0};
            LocalTensor<REPEAT_T> tempLocal = repeatBuf_.Get<REPEAT_T>();
            DataCopyPad(tempLocal, repeatsGm_[curRepeatHeadPos_], inParams, padParams);

            event_t eventIdMTE2toS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
            SetFlag<HardEvent::MTE2_S>(eventIdMTE2toS);
            WaitFlag<HardEvent::MTE2_S>(eventIdMTE2toS);
        }
        LocalTensor<REPEAT_T> repeatLocal = repeatBuf_.Get<REPEAT_T>();
        return static_cast<Y_SIZE_T>(repeatLocal.GetValue(curRepeatIdx - curRepeatHeadPos_));
    }
}

template <typename X_T, typename Y_SIZE_T, typename REPEAT_T, typename CAST_T, bool IS_SINGLE_REPEAT>
__aicore__ inline void RepeatInterleaveRepeatImpl<X_T, Y_SIZE_T, REPEAT_T, CAST_T, IS_SINGLE_REPEAT>::CopyRowInChunks(
    const LocalTensor<X_T>& in, LocalTensor<X_T>& out, Y_SIZE_T row, Y_SIZE_T remain, Y_SIZE_T capacity)
{
    while (remain > 0) {
        // 一行能完整放下时，不为填充上一个输出块而拆分 VF。
        const Y_SIZE_T take = min(remain, capacity);
        if (copyToMatchOutNum_ + take > capacity) {
            CopyMatchOutToY(out);
            out = xOutQueue_.AllocTensor<X_T>();
        }
        CopyCpToRepeatOut(in, out, row, 0, 1, take, 0);
        remain -= take;
    }
}

template <typename X_T, typename Y_SIZE_T, typename REPEAT_T, typename CAST_T, bool IS_SINGLE_REPEAT>
__aicore__ inline void
RepeatInterleaveRepeatImpl<X_T, Y_SIZE_T, REPEAT_T, CAST_T, IS_SINGLE_REPEAT>::CopyRowsIndividually(
    const LocalTensor<X_T>& in, Y_SIZE_T startCpIdx, Y_SIZE_T cpCount, Y_SIZE_T capacity)
{
    LocalTensor<X_T> out = xOutQueue_.AllocTensor<X_T>();
    for (Y_SIZE_T i = 0; i < cpCount; ++i) {
        CopyRowInChunks(in, out, i, GetCurRepeatNum(startCpIdx + i), capacity);
    }
    if (copyToMatchOutNum_ > 0) {
        CopyMatchOutToY(out);
    } else {
        xOutQueue_.FreeTensor(out);
    }
}

template <typename X_T, typename Y_SIZE_T, typename REPEAT_T, typename CAST_T, bool IS_SINGLE_REPEAT>
__aicore__ inline void
RepeatInterleaveRepeatImpl<X_T, Y_SIZE_T, REPEAT_T, CAST_T, IS_SINGLE_REPEAT>::CopyXToMatchOutSingleBatch(
    const LocalTensor<X_T>& in, Y_SIZE_T startCpIdx, Y_SIZE_T cpCount, Y_SIZE_T capacity)
{
    const Y_SIZE_T repeat = static_cast<Y_SIZE_T>(tilingData_.repeatsCount);
    // 只有本核的首尾行可能不完整。首尾落在同一输入行时只计一次。
    const bool hasHead = startCpIdx == firstRow_ && startRepeatIdxRemain_ < repeat;
    const bool hasTail = startCpIdx + cpCount - 1 == lastRow_ && endRepeatIdxRemain_ < repeat &&
                         !(hasHead && cpCount == 1);
    Y_SIZE_T head = hasHead ? startRepeatIdxRemain_ : 0;
    const Y_SIZE_T tail = hasTail ? endRepeatIdxRemain_ : 0;
    Y_SIZE_T remaining = cpCount - hasHead - hasTail;
    const Y_SIZE_T rowsPerTile = capacity / repeat;
    Y_SIZE_T row = 0;
    bool fitsTail;
    do {
        const Y_SIZE_T limit = head == 0 ? rowsPerTile : (capacity - head) / repeat;
        const Y_SIZE_T middle = min(remaining, limit);
        fitsTail = middle == remaining && head + middle * repeat + tail <= capacity;
        LocalTensor<X_T> out = xOutQueue_.AllocTensor<X_T>();
        CopyCpToRepeatOut(in, out, row, head, middle, repeat, fitsTail ? tail : 0);
        CopyMatchOutToY(out);
        row += (head != 0) + middle;
        remaining -= middle;
        head = 0;
    } while (!fitsTail);
}

template <typename X_T, typename Y_SIZE_T, typename REPEAT_T, typename CAST_T, bool IS_SINGLE_REPEAT>
__aicore__ inline void RepeatInterleaveRepeatImpl<X_T, Y_SIZE_T, REPEAT_T, CAST_T, IS_SINGLE_REPEAT>::CopyXToMatchOut(
    Y_SIZE_T startCpIdx, Y_SIZE_T cpCount)
{
    LocalTensor<X_T> xInLocal = xInQueue_.DeQue<X_T>();
    const Y_SIZE_T capacity = GetUbCapacity();
    if (CanBatchCopy(capacity)) {
        CopyXToMatchOutSingleBatch(xInLocal, startCpIdx, cpCount, capacity);
    } else {
        CopyRowsIndividually(xInLocal, startCpIdx, cpCount, capacity);
    }
    xInQueue_.FreeTensor(xInLocal);
}

template <typename X_T, typename Y_SIZE_T, typename REPEAT_T, typename CAST_T, bool IS_SINGLE_REPEAT>
__aicore__ inline void RepeatInterleaveRepeatImpl<X_T, Y_SIZE_T, REPEAT_T, CAST_T, IS_SINGLE_REPEAT>::CopyOneSliceToOut(
    Y_SIZE_T yOffset, Y_SIZE_T curRepeatNum, Y_SIZE_T dataCount)
{
    LocalTensor<X_T> xInLocal = xInOutQueue_.DeQue<X_T>();
    DataCopyExtParams outParams;
    outParams.blockCount = 1;
    outParams.blockLen = static_cast<uint32_t>(dataCount) * sizeof(X_T);
    outParams.srcStride = 0;
    outParams.dstStride = 0;
    for (Y_SIZE_T yOffIdx = 0; yOffIdx < curRepeatNum; yOffIdx++) {
        DataCopyPad(yGm_[yOffset + yOffIdx * static_cast<Y_SIZE_T>(tilingData_.mergedDims[CP_AXIS])], xInLocal,
                    outParams);
    }
    xInOutQueue_.FreeTensor(xInLocal);
    return;
}

template <typename X_T, typename Y_SIZE_T, typename REPEAT_T, typename CAST_T, bool IS_SINGLE_REPEAT>
__aicore__ inline void RepeatInterleaveRepeatImpl<X_T, Y_SIZE_T, REPEAT_T, CAST_T, IS_SINGLE_REPEAT>::CopyOneSliceInX(
    Y_SIZE_T xOffset, Y_SIZE_T dataCount)
{
    Y_SIZE_T dataLen = dataCount * sizeof(X_T);

    DataCopyExtParams inParams = {1, static_cast<uint32_t>(dataLen), 0, 0, 0};
    DataCopyPadExtParams<X_T> padParams = {false, 0, 0, 0};
    LocalTensor<X_T> xInLocal = xInOutQueue_.AllocTensor<X_T>();
    DataCopyPad(xInLocal, xGm_[xOffset], inParams, padParams);
    xInOutQueue_.EnQue(xInLocal);
}

template <typename X_T, typename Y_SIZE_T, typename REPEAT_T, typename CAST_T, bool IS_SINGLE_REPEAT>
__aicore__ inline void RepeatInterleaveRepeatImpl<X_T, Y_SIZE_T, REPEAT_T, CAST_T, IS_SINGLE_REPEAT>::CopyInX(
    Y_SIZE_T handleStartCpIdx, Y_SIZE_T blockCount, Y_SIZE_T dataCount)
{
    /* 源数据的偏移 */
    Y_SIZE_T xOffset = handleStartCpIdx * static_cast<Y_SIZE_T>(tilingData_.mergedDims[CP_AXIS]);
    Y_SIZE_T dataLen = dataCount * sizeof(X_T);

    DataCopyExtParams inParams = {static_cast<uint16_t>(blockCount), static_cast<uint32_t>(dataLen), 0, 0, 0};
    DataCopyPadExtParams<X_T> padParams = {false, 0, 0, 0};
    LocalTensor<X_T> xInLocal = xInQueue_.AllocTensor<X_T>();
    DataCopyPad<X_T, PaddingMode::Compact>(xInLocal, xGm_[xOffset], inParams, padParams);
    xInQueue_.EnQue(xInLocal);
}

template <typename X_T, typename Y_SIZE_T, typename REPEAT_T, typename CAST_T, bool IS_SINGLE_REPEAT>
__aicore__ inline Y_SIZE_T
RepeatInterleaveRepeatImpl<X_T, Y_SIZE_T, REPEAT_T, CAST_T, IS_SINGLE_REPEAT>::GetTotalProcessCp()
{
    return lastRow_ - firstRow_ + 1;
}

template <typename X_T, typename Y_SIZE_T, typename REPEAT_T, typename CAST_T, bool IS_SINGLE_REPEAT>
__aicore__ inline void
RepeatInterleaveRepeatImpl<X_T, Y_SIZE_T, REPEAT_T, CAST_T, IS_SINGLE_REPEAT>::ProcessCpMatchToUb()
{
    const Y_SIZE_T total = GetTotalProcessCp();
    const Y_SIZE_T capacity = GetUbCapacity();
    const Y_SIZE_T cp = static_cast<Y_SIZE_T>(tilingData_.mergedDims[CP_AXIS]);
    for (Y_SIZE_T offset = 0; offset < total;) {
        const Y_SIZE_T rows = min(total - offset, capacity);
        CopyInX(firstRow_ + offset, 1, rows * cp);
        CopyXToMatchOut(firstRow_ + offset, rows);
        offset += rows;
    }
}

template <typename X_T, typename Y_SIZE_T, typename REPEAT_T, typename CAST_T, bool IS_SINGLE_REPEAT>
__aicore__ inline void
RepeatInterleaveRepeatImpl<X_T, Y_SIZE_T, REPEAT_T, CAST_T, IS_SINGLE_REPEAT>::ProcessCpSplitMatchToUb()
{
    Y_SIZE_T totalProCp = GetTotalProcessCp();
    for (Y_SIZE_T loopIdx = 0; loopIdx < totalProCp; loopIdx++) {
        const Y_SIZE_T handleStartCpIdx = firstRow_ + loopIdx;
        const Y_SIZE_T curRepeatNum = GetCurRepeatNum(handleStartCpIdx);
        if (curRepeatNum == 0) {
            continue;
        }
        for (Y_SIZE_T cpSliceIdx = 0; cpSliceIdx < static_cast<Y_SIZE_T>(tilingData_.cpSliceNum); cpSliceIdx++) {
            Y_SIZE_T cpSliceFactor = static_cast<Y_SIZE_T>(tilingData_.cpSliceFactorAlign);
            if (cpSliceIdx == tilingData_.cpSliceNum - 1) {
                cpSliceFactor = static_cast<Y_SIZE_T>(tilingData_.cpSliceFactorTail);
            }
            Y_SIZE_T xOffset = handleStartCpIdx * static_cast<Y_SIZE_T>(tilingData_.mergedDims[CP_AXIS]) +
                               cpSliceIdx * static_cast<Y_SIZE_T>(tilingData_.cpSliceFactorAlign);
            CopyOneSliceInX(xOffset, cpSliceFactor);
            Y_SIZE_T yOffset = outStartOffset_ + copyToGmNum_ +
                               cpSliceIdx * static_cast<Y_SIZE_T>(tilingData_.cpSliceFactorAlign);
            CopyOneSliceToOut(yOffset, curRepeatNum, cpSliceFactor);
        }
        copyToGmNum_ += curRepeatNum * static_cast<Y_SIZE_T>(tilingData_.mergedDims[CP_AXIS]);
    }
}

template <typename X_T, typename Y_SIZE_T, typename REPEAT_T, typename CAST_T, bool IS_SINGLE_REPEAT>
__aicore__ inline void RepeatInterleaveRepeatImpl<X_T, Y_SIZE_T, REPEAT_T, CAST_T, IS_SINGLE_REPEAT>::ProcessWholeCp()
{
    Y_SIZE_T curCoreCpCount = 0;
    Y_SIZE_T startCpCount = 0;
    Y_SIZE_T endCpCount = 0;
    if (static_cast<Y_SIZE_T>(GetBlockIdx()) < static_cast<Y_SIZE_T>(tilingData_.tailCoreCpCount)) {
        curCoreCpCount = static_cast<Y_SIZE_T>(tilingData_.eachCoreCpCount) + 1;
        startCpCount = static_cast<Y_SIZE_T>(GetBlockIdx()) * (static_cast<Y_SIZE_T>(tilingData_.eachCoreCpCount) + 1);
    } else {
        curCoreCpCount = tilingData_.eachCoreCpCount;
        startCpCount = static_cast<Y_SIZE_T>(GetBlockIdx()) * static_cast<Y_SIZE_T>(tilingData_.eachCoreCpCount) +
                       static_cast<Y_SIZE_T>(tilingData_.tailCoreCpCount);
    }
    endCpCount = startCpCount + curCoreCpCount - 1;
    outStartOffset_ = startCpCount * static_cast<Y_SIZE_T>(tilingData_.mergedDims[CP_AXIS]);

    startBatchIdx_ = startCpCount / static_cast<Y_SIZE_T>(tilingData_.totalRepeatSum);
    Y_SIZE_T startRepeatNumIdx = startCpCount % static_cast<Y_SIZE_T>(tilingData_.totalRepeatSum);
    endBatchIdx_ = endCpCount / static_cast<Y_SIZE_T>(tilingData_.totalRepeatSum);
    Y_SIZE_T endRepeatNumIdx = endCpCount % static_cast<Y_SIZE_T>(tilingData_.totalRepeatSum);
    GetRepeatIdxAndReverse(startRepeatNumIdx, endRepeatNumIdx);
    const Y_SIZE_T axis = static_cast<Y_SIZE_T>(tilingData_.mergedDims[REPEAT_AXIS]);
    firstRow_ = startBatchIdx_ * axis + startRepeatIdx_;
    lastRow_ = endBatchIdx_ * axis + endRepeatIdx_;
    if (tilingData_.isSplitCP) {
        ProcessCpSplitMatchToUb();
        return;
    }
    ProcessCpMatchToUb();
    return;
}

template <typename X_T, typename Y_SIZE_T, typename REPEAT_T, typename CAST_T, bool IS_SINGLE_REPEAT>
__aicore__ inline void RepeatInterleaveRepeatImpl<X_T, Y_SIZE_T, REPEAT_T, CAST_T,
                                                  IS_SINGLE_REPEAT>::GetRepeatIdxAndReverse(int64_t repeatsStart,
                                                                                            int64_t repeatsEnd)
{
    if (GetBlockIdx() >= tilingData_.usedCoreNum) {
        return;
    }
    int64_t repeatsNum = repeatsEnd - repeatsStart + 1;
    // 如果跨batch，则取最大值，保证一定取到正确的未处理repeatNum
    if (startBatchIdx_ < endBatchIdx_) {
        repeatsNum = tilingData_.totalRepeatSum;
    }

    if constexpr (IS_SINGLE_REPEAT) {
        // repeats仅有一个值（广播场景）：输出位置与输入位置满足 outPos = inputPos * r + q（r=repeatsCount），
        // 输入axis下标由整除得出（startBatchIdx_ = outPos / totalRepeatSum为batch、repeatsStart / r为axis下标），
        // 起止输入元素内的剩余次数直接取余计算，无需cumsum前缀和与二分搜索
        startRepeatIdx_ = repeatsStart / tilingData_.repeatsCount;
        endRepeatIdx_ = repeatsEnd / tilingData_.repeatsCount;
        int64_t startRemain = tilingData_.repeatsCount - repeatsStart % tilingData_.repeatsCount;
        int64_t endRemain = repeatsEnd % tilingData_.repeatsCount + 1;

        startRepeatIdxRemain_ = static_cast<Y_SIZE_T>(startRemain < repeatsNum ? startRemain : repeatsNum);
        endRepeatIdxRemain_ = static_cast<Y_SIZE_T>(endRemain < repeatsNum ? endRemain : repeatsNum);
        return;
    } else {
        LocalTensor<CAST_T> tmpLocal = tmpBuf_.Get<CAST_T>();

        asc_vf_call<SimtSearchStartEnd<REPEAT_T, CAST_T, CAST_T>>(
            dim3(SEARCH_THREAD_NUM), tilingData_.mergedDims[REPEAT_AXIS], tilingData_.totalRepeatSum, repeatsNum,
            repeatsStart, repeatsEnd, (__ubuf__ CAST_T*)(tmpLocal.GetPhyAddr()),
            (__gm__ CAST_T*)(prefixSumGm_.GetPhyAddr()));

        auto sWiatVEventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(sWiatVEventID);
        WaitFlag<HardEvent::V_S>(sWiatVEventID);

        startRepeatIdx_ = tmpLocal.GetValue(0);
        startRepeatIdxRemain_ = tmpLocal.GetValue(1);
        endRepeatIdx_ = tmpLocal.GetValue(2);
        endRepeatIdxRemain_ = tmpLocal.GetValue(3);
    }
}

// 此场景下，每个核只会处理单行数据，且一定会单次搬运完毕
template <typename X_T, typename Y_SIZE_T, typename REPEAT_T, typename CAST_T, bool IS_SINGLE_REPEAT>
__aicore__ inline void
RepeatInterleaveRepeatImpl<X_T, Y_SIZE_T, REPEAT_T, CAST_T, IS_SINGLE_REPEAT>::ProcessSplitCpForKernel()
{
    Y_SIZE_T blockRow = static_cast<Y_SIZE_T>(GetBlockIdx()) / static_cast<Y_SIZE_T>(tilingData_.cpSplitBlocks);
    Y_SIZE_T blockCol = static_cast<Y_SIZE_T>(GetBlockIdx()) % static_cast<Y_SIZE_T>(tilingData_.cpSplitBlocks);
    startBatchIdx_ = blockRow / static_cast<Y_SIZE_T>(tilingData_.totalRepeatSum);
    Y_SIZE_T startRepeatNumIdx = blockRow % static_cast<Y_SIZE_T>(tilingData_.totalRepeatSum);
    Y_SIZE_T curCoreCpCount = 0;
    Y_SIZE_T cpOffset = 0;
    if (blockCol < static_cast<Y_SIZE_T>(tilingData_.tailCoreCpCount)) {
        curCoreCpCount = static_cast<Y_SIZE_T>(tilingData_.eachCoreCpCount) + 1;
        cpOffset = blockCol * (static_cast<Y_SIZE_T>(tilingData_.eachCoreCpCount) + 1);
    } else {
        cpOffset = blockCol * static_cast<Y_SIZE_T>(tilingData_.eachCoreCpCount) +
                   static_cast<Y_SIZE_T>(tilingData_.tailCoreCpCount);
        curCoreCpCount = static_cast<Y_SIZE_T>(tilingData_.eachCoreCpCount);
    }
    outStartOffset_ = blockRow * static_cast<Y_SIZE_T>(tilingData_.mergedDims[CP_AXIS]) + cpOffset;
    endBatchIdx_ = startBatchIdx_;
    GetRepeatIdxAndReverse(startRepeatNumIdx, startRepeatNumIdx);
    Y_SIZE_T xOffset = (startBatchIdx_ * static_cast<Y_SIZE_T>(tilingData_.mergedDims[REPEAT_AXIS]) + startRepeatIdx_) *
                           static_cast<Y_SIZE_T>(tilingData_.mergedDims[CP_AXIS]) +
                       cpOffset;
    const Y_SIZE_T curRepeatNum = startRepeatIdxRemain_;
    if (curRepeatNum == 0) {
        return;
    }
    CopyOneSliceInX(xOffset, curCoreCpCount);
    event_t eventIdSToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
    SetFlag<HardEvent::S_MTE3>(eventIdSToMTE3);
    WaitFlag<HardEvent::S_MTE3>(eventIdSToMTE3);
    CopyOneSliceToOut(outStartOffset_, curRepeatNum, curCoreCpCount);
}

template <typename X_T, typename Y_SIZE_T, typename REPEAT_T, typename CAST_T, bool IS_SINGLE_REPEAT>
__aicore__ inline void RepeatInterleaveRepeatImpl<X_T, Y_SIZE_T, REPEAT_T, CAST_T, IS_SINGLE_REPEAT>::Process()
{
    if (GetBlockIdx() >= tilingData_.usedCoreNum) {
        return;
    }
    if (tilingData_.isSplitCPForKernel) {
        ProcessSplitCpForKernel();
    } else {
        ProcessWholeCp();
    }
}
} // namespace RepeatInterleave

#endif // REPEAT_INTERLEAVE_REPEAT_H
