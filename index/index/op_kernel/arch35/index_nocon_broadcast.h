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
 * \file index_nocon_broadcast.h
 * \brief Ascendc index kernel for strided view x indices broadcast (only for Index,
 *        IS_NOCON=1 && IS_BROADCAST=1, dim <= 4)
 */

#ifndef ASCENDC_NOCON_BROADCAST_INDEX_SIMT_H_
#define ASCENDC_NOCON_BROADCAST_INDEX_SIMT_H_

#include "index_no_continuous.h"

template <typename T>
struct noConBcCalcParams {
    uint64_t indexBcStride_[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
    uint64_t indexList_[4] = {0, 0, 0, 0};
    uint64_t usedIndexInputShape[4] = {0, 0, 0, 0};
    T inputShift_[4];
    T inputM_[4];
    T indexShift_[4];
    T indexM_[4];
    T inputPara[4] = {0, 0, 0, 0};
    T indexPara[4] = {0, 0, 0, 0};
    uint64_t usedIndexStride_[4] = {0, 0, 0, 0};
    uint64_t nonIndexStride_[4] = {0, 0, 0, 0};
    // Magic numbers and shifts for cumulative strides and their quotients.
    T indexParaM_[Index::NOCON_PARAM_DIM_NUM];
    T indexParaShift_[Index::NOCON_PARAM_DIM_NUM];
    T indexParaDivM_[Index::NOCON_PARAM_DIM_NUM];
    T indexParaDivShift_[Index::NOCON_PARAM_DIM_NUM];
    T inputParaM_[Index::NOCON_PARAM_DIM_NUM];
    T inputParaShift_[Index::NOCON_PARAM_DIM_NUM];
    T inputParaDiv_[Index::NOCON_PARAM_DIM_NUM] = {};
    T inputParaDivM_[Index::NOCON_PARAM_DIM_NUM];
    T inputParaDivShift_[Index::NOCON_PARAM_DIM_NUM];
    // Row parameters.
    T indexParaRow_[Index::NOCON_PARAM_DIM_NUM] = {};
    T indexParaRowM_[Index::NOCON_PARAM_DIM_NUM];
    T indexParaRowShift_[Index::NOCON_PARAM_DIM_NUM];
    T indexParaDivRowM_[Index::NOCON_PARAM_DIM_NUM];
    T indexParaDivRowShift_[Index::NOCON_PARAM_DIM_NUM];
    T inputParaRow_[Index::NOCON_PARAM_DIM_NUM] = {};
    T inputParaRowM_[Index::NOCON_PARAM_DIM_NUM];
    T inputParaRowShift_[Index::NOCON_PARAM_DIM_NUM];
    T inputParaDivRowM_[Index::NOCON_PARAM_DIM_NUM];
    T inputParaDivRowShift_[Index::NOCON_PARAM_DIM_NUM];
    T chunksPerRowM_{0};
    T chunksPerRowShift_{0};
    T tailLen_{0};            // Zero disables the row path.
    T tailStride_{1};         // Tail stride in elements.
    T tailRemain_{0};         // Elements in the partial chunk.
    T fullChunksPerRow_{0};   // Full chunks per row.
    uint32_t fastDivSafe_{0}; // Zero selects ordinary division.
};

namespace Index {
using namespace AscendC;

#define NOCON_BC_VF_CALL(IdxCount, BcDim, InputDim)                                                      \
    asc_vf_call<SimtComputeNoConBroadcast<T, F, P, IdxCount, BcDim, InputDim, T2>>(                      \
        dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, (__gm__ T*)outputGm_.GetPhyAddr(), \
        (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_)

// Element-wise fallback for values outside the fast division range.
template <typename T, typename F, typename P, int IdxCount, int BcDim, int InputDim, typename T2>
__simt_callee__ __aicore__ inline void NoConBcElemLoopSlow(uint32_t blockId_, uint64_t outputLength_,
                                                           uint32_t blockNums_, __gm__ T* outputGm_,
                                                           __gm__ T* inputXGm_,
                                                           __ubuf__ const noConBcCalcParams<T2>* calcParamsPtr_)
{
    const __gm__ P* localIndexList[IdxCount];
    uint64_t indexFactor[BcDim];

    for (uint32_t i = 0; i < IdxCount; ++i) {
        localIndexList[i] = (__gm__ P*)calcParamsPtr_->indexList_[i];
    }

    for (T2 i = blockId_ * blockDim.x + threadIdx.x; i < outputLength_; i = i + blockNums_ * blockDim.x) {
        T2 inputIndex = 0;
        T2 length = i;

        for (uint32_t j = 0; j < BcDim; j++) {
            T2 lastIdx = length / calcParamsPtr_->indexPara[j];
            T2 remLength = length - lastIdx * calcParamsPtr_->indexPara[j];
            T2 mulFactor = AscendC::Simt::UintDiv(calcParamsPtr_->indexPara[j], calcParamsPtr_->indexM_[j],
                                                  calcParamsPtr_->indexShift_[j]);
            indexFactor[j] = remLength / mulFactor;
        }

        int64_t indexValue = 0;
        for (uint16_t j = 0; j < IdxCount; j++) {
            T2 idx = 0;
            for (uint32_t k = 0; k < BcDim; k++) {
                idx += indexFactor[k] * calcParamsPtr_->indexBcStride_[j][k];
            }
            indexValue = localIndexList[j][idx];
            if (indexValue < 0) {
                indexValue += calcParamsPtr_->usedIndexInputShape[j];
            }
            inputIndex += indexValue * calcParamsPtr_->usedIndexStride_[j];
        }

        for (int32_t j = 0; j < InputDim - IdxCount; j++) {
            T2 lastIdx = length / calcParamsPtr_->inputPara[j];
            T2 remLength = length - lastIdx * calcParamsPtr_->inputPara[j];
            T2 mulFactor = AscendC::Simt::UintDiv(calcParamsPtr_->inputPara[j], calcParamsPtr_->inputM_[j],
                                                  calcParamsPtr_->inputShift_[j]);
            indexValue = remLength / mulFactor;
            inputIndex += indexValue * calcParamsPtr_->nonIndexStride_[j];
        }

        F()(outputGm_, inputXGm_, i, inputIndex);
    }
}

// Element-wise path with fast division.
template <typename T, typename F, typename P, int IdxCount, int BcDim, int InputDim, typename T2>
__simt_callee__ __aicore__ inline void NoConBcElemLoopFast(uint32_t blockId_, uint64_t outputLength_,
                                                           uint32_t blockNums_, __gm__ T* outputGm_,
                                                           __gm__ T* inputXGm_,
                                                           __ubuf__ const noConBcCalcParams<T2>* calcParamsPtr_)
{
    const __gm__ P* localIndexList[IdxCount];
    uint64_t indexFactor[BcDim];

    for (uint32_t i = 0; i < IdxCount; ++i) {
        localIndexList[i] = (__gm__ P*)calcParamsPtr_->indexList_[i];
    }

    for (T2 i = blockId_ * blockDim.x + threadIdx.x; i < outputLength_; i = i + blockNums_ * blockDim.x) {
        T2 inputIndex = 0;
        T2 length = i;

        for (uint32_t j = 0; j < BcDim; j++) {
            T2 lastIdx = AscendC::Simt::UintDiv(length, calcParamsPtr_->indexParaM_[j],
                                                calcParamsPtr_->indexParaShift_[j]);
            T2 remLength = length - lastIdx * calcParamsPtr_->indexPara[j];
            indexFactor[j] = AscendC::Simt::UintDiv(remLength, calcParamsPtr_->indexParaDivM_[j],
                                                    calcParamsPtr_->indexParaDivShift_[j]);
        }

        int64_t indexValue = 0;
        for (uint16_t j = 0; j < IdxCount; j++) {
            T2 idx = 0;
            for (uint32_t k = 0; k < BcDim; k++) {
                idx += indexFactor[k] * calcParamsPtr_->indexBcStride_[j][k];
            }
            indexValue = localIndexList[j][idx];
            if (indexValue < 0) {
                indexValue += calcParamsPtr_->usedIndexInputShape[j];
            }
            inputIndex += indexValue * calcParamsPtr_->usedIndexStride_[j];
        }
        for (int32_t j = 0; j < InputDim - IdxCount; j++) {
            T2 lastIdx = AscendC::Simt::UintDiv(length, calcParamsPtr_->inputParaM_[j],
                                                calcParamsPtr_->inputParaShift_[j]);
            T2 remLength = length - lastIdx * calcParamsPtr_->inputPara[j];
            indexValue = AscendC::Simt::UintDiv(remLength, calcParamsPtr_->inputParaDivM_[j],
                                                calcParamsPtr_->inputParaDivShift_[j]);
            inputIndex += indexValue * calcParamsPtr_->nonIndexStride_[j];
        }

        F()(outputGm_, inputXGm_, i, inputIndex);
    }
}

// Each thread decodes the row once for up to NOCON_ROW_CHUNK elements.
template <typename T, typename F, typename P, int IdxCount, int BcDim, int InputDim, typename T2>
__simt_callee__ __aicore__ inline void NoConBcRowLoop(uint32_t blockId_, uint64_t outputLength_, uint32_t blockNums_,
                                                      __gm__ T* outputGm_, __gm__ T* inputXGm_,
                                                      __ubuf__ const noConBcCalcParams<T2>* calcParamsPtr_)
{
    const __gm__ P* localIndexList[IdxCount];
    uint64_t indexFactor[BcDim];

    for (uint32_t i = 0; i < IdxCount; ++i) {
        localIndexList[i] = (__gm__ P*)calcParamsPtr_->indexList_[i];
    }

    const T2 fullChunks = calcParamsPtr_->fullChunksPerRow_;
    const T2 tailRemain = calcParamsPtr_->tailRemain_;
    const T2 tailStride = calcParamsPtr_->tailStride_;
    const T2 tailLen = calcParamsPtr_->tailLen_;
    const T2 chunksPerRow = fullChunks + (tailRemain != 0 ? 1 : 0);
    const T2 chunksTotal = (outputLength_ / tailLen) * chunksPerRow;
    for (T2 c = blockId_ * blockDim.x + threadIdx.x; c < chunksTotal; c = c + blockNums_ * blockDim.x) {
        T2 rowIdx = AscendC::Simt::UintDiv(c, calcParamsPtr_->chunksPerRowM_, calcParamsPtr_->chunksPerRowShift_);
        const T2 chunkInRow = c - rowIdx * chunksPerRow;
        T2 tailOff = chunkInRow * NOCON_ROW_CHUNK;
        T2 inputIndex = 0;
        T2 length = rowIdx;

        // Decode the row coordinates.
        for (uint32_t j = 0; j < BcDim; j++) {
            T2 lastIdx = AscendC::Simt::UintDiv(length, calcParamsPtr_->indexParaRowM_[j],
                                                calcParamsPtr_->indexParaRowShift_[j]);
            T2 remLength = length - lastIdx * calcParamsPtr_->indexParaRow_[j];
            indexFactor[j] = AscendC::Simt::UintDiv(remLength, calcParamsPtr_->indexParaDivRowM_[j],
                                                    calcParamsPtr_->indexParaDivRowShift_[j]);
        }

        // Load all indices before normalizing negative values and accumulating offsets.
        int64_t indexValues[IdxCount];
        for (uint16_t j = 0; j < IdxCount; j++) {
            T2 idx = 0;
            for (uint32_t k = 0; k < BcDim; k++) {
                idx += indexFactor[k] * calcParamsPtr_->indexBcStride_[j][k];
            }
            indexValues[j] = localIndexList[j][idx];
        }
        for (uint16_t j = 0; j < IdxCount; j++) {
            int64_t indexValue = indexValues[j];
            if (indexValue < 0) {
                indexValue += calcParamsPtr_->usedIndexInputShape[j];
            }
            inputIndex += indexValue * calcParamsPtr_->usedIndexStride_[j];
        }
        int64_t indexValue = 0;
        // Skip the tail axis when decoding the non-indexed dimensions.
        for (int32_t j = 0; j < InputDim - IdxCount - 1; j++) {
            T2 lastIdx = AscendC::Simt::UintDiv(length, calcParamsPtr_->inputParaRowM_[j],
                                                calcParamsPtr_->inputParaRowShift_[j]);
            T2 remLength = length - lastIdx * calcParamsPtr_->inputParaRow_[j];
            indexValue = AscendC::Simt::UintDiv(remLength, calcParamsPtr_->inputParaDivRowM_[j],
                                                calcParamsPtr_->inputParaDivRowShift_[j]);
            inputIndex += indexValue * calcParamsPtr_->nonIndexStride_[j];
        }

        // Use linear addressing for complete, unit-stride chunks.
        if (tailRemain == 0 && tailStride == 1) {
            T2 outBase = c * NOCON_ROW_CHUNK;
            T2 inBase = inputIndex + tailOff;
#pragma unroll
            for (uint32_t k = 0; k < NOCON_ROW_CHUNK; ++k) {
                F()(outputGm_, inputXGm_, outBase + k, inBase + k);
            }
        } else {
            T2 outBase = rowIdx * tailLen + tailOff;
            T2 inBase = inputIndex + tailOff * tailStride;
            // Only the final chunk can be shorter than NOCON_ROW_CHUNK.
            const T2 nElem = chunkInRow >= fullChunks ? tailRemain : static_cast<T2>(NOCON_ROW_CHUNK);
            if (tailStride == 1) {
                for (T2 k = 0; k < nElem; ++k) {
                    F()(outputGm_, inputXGm_, outBase + k, inBase + k);
                }
            } else {
                for (T2 k = 0; k < nElem; ++k) {
                    F()(outputGm_, inputXGm_, outBase + k, inBase + k * tailStride);
                }
            }
        }
    }
}

template <typename T, typename F, typename P, int IdxCount, int BcDim, int InputDim, typename T2>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_DIM_LAUNCH_BOUND) inline void SimtComputeNoConBroadcast(
    uint32_t blockId_, uint64_t outputLength_, uint32_t blockNums_, __gm__ T* outputGm_, __gm__ T* inputXGm_,
    __ubuf__ const noConBcCalcParams<T2>* calcParamsPtr_)
{
    if (calcParamsPtr_->tailLen_ != 0) {
        NoConBcRowLoop<T, F, P, IdxCount, BcDim, InputDim, T2>(blockId_, outputLength_, blockNums_, outputGm_,
                                                               inputXGm_, calcParamsPtr_);
        return;
    }
    if (calcParamsPtr_->fastDivSafe_ != 0) {
        NoConBcElemLoopFast<T, F, P, IdxCount, BcDim, InputDim, T2>(blockId_, outputLength_, blockNums_, outputGm_,
                                                                    inputXGm_, calcParamsPtr_);
        return;
    }
    NoConBcElemLoopSlow<T, F, P, IdxCount, BcDim, InputDim, T2>(blockId_, outputLength_, blockNums_, outputGm_,
                                                                inputXGm_, calcParamsPtr_);
}

template <typename T, typename F, typename P, typename T2>
class KernelIndexNoConBroadcast {
public:
    __aicore__ inline KernelIndexNoConBroadcast(){};
    __aicore__ inline void Init(GM_ADDR output, GM_ADDR inputX, GM_ADDR indexedSizes, GM_ADDR indexedStrides,
                                GM_ADDR indices, IndexNoConBroadcastTilingData tilingData);
    __aicore__ inline void ComputeParameter(IndexNoConBroadcastTilingData tilingData);
    // Prepare fast division parameters.
    __aicore__ inline void ComputeFastDiv(IndexNoConBroadcastTilingData tilingData);
    // Prepare row parameters.
    __aicore__ inline void ComputeRowPath(IndexNoConBroadcastTilingData tilingData);

    __aicore__ inline void Process();
    __aicore__ inline __gm__ P* GetInputTensorAddr(uint16_t index);

private:
    TPipe pipe;
    AscendC::GlobalTensor<T> outputGm_;
    AscendC::GlobalTensor<T> inputXGm_;
    AscendC::GlobalTensor<int64_t> indexedSizeGm_;
    TBuf<TPosition::VECCALC> Buf_;

    GM_ADDR inTensorPtr_ = nullptr;

    uint64_t outputLength_{1};
    uint32_t broadcastDimNum_{1};
    uint32_t inputDimNum_{1};
    uint32_t blockId_;
    uint32_t blockNums_;
    uint32_t firstIndexedDim_{0};
    uint32_t indexedNum_{0};
    uint32_t indexContinue_{1};
    uint32_t indexedSizesNum_{0};
    bool paramsReady_{false};
    uint32_t nonIdxNum_{0};
    int64_t nonIdxShape_[NOCON_PARAM_DIM_NUM]{}; // Non-indexed sizes in input order.

    __ubuf__ noConBcCalcParams<T2>* calcParamsPtr_;
};

template <typename T, typename F, typename P, typename T2>
__aicore__ inline void KernelIndexNoConBroadcast<T, F, P, T2>::Init(GM_ADDR output, GM_ADDR inputX,
                                                                    GM_ADDR indexedSizes, GM_ADDR indexedStrides,
                                                                    GM_ADDR indices,
                                                                    IndexNoConBroadcastTilingData tilingData)
{
    inputXGm_.SetGlobalBuffer((__gm__ T*)(inputX));
    outputGm_.SetGlobalBuffer((__gm__ T*)(output));
    indexedSizeGm_.SetGlobalBuffer((__gm__ int64_t*)(indexedSizes));
    pipe.InitBuffer(Buf_, sizeof(noConBcCalcParams<T2>));
    LocalTensor<int64_t> calcParamsUb = Buf_.Get<int64_t>();
    calcParamsPtr_ = (__ubuf__ noConBcCalcParams<T2>*)calcParamsUb.GetPhyAddr();

    inTensorPtr_ = indices;
    outputLength_ = tilingData.outputLength;
    broadcastDimNum_ = tilingData.broadcastDimNum;
    inputDimNum_ = tilingData.inputDimNum;
    indexedNum_ = tilingData.indexedDimNum;
    indexedSizesNum_ = tilingData.indexedSizesNum;
    blockId_ = GetBlockIdx();
    blockNums_ = GetBlockNum();

    if (inputDimNum_ > NOCON_PARAM_DIM_NUM || broadcastDimNum_ > NOCON_PARAM_DIM_NUM || indexedNum_ > inputDimNum_ ||
        indexedSizesNum_ > inputDimNum_ || outputLength_ == 0) {
        return;
    }
    ComputeParameter(tilingData);
    if (!paramsReady_) {
        return;
    }
    for (size_t i = 0; i < indexedNum_; ++i) {
        calcParamsPtr_->indexList_[i] = (uint64_t)GetInputTensorAddr(i);
    }
}

template <typename T, typename F, typename P, typename T2>
__aicore__ inline void KernelIndexNoConBroadcast<T, F, P, T2>::ComputeParameter(
    IndexNoConBroadcastTilingData tilingData)
{
    T2 m;
    T2 shift;
    T2 factor;
    uint32_t nonContinueNum = 0;

    for (int32_t i = inputDimNum_ - 1; i >= 0; --i) {
        if (i < indexedSizesNum_ && indexedSizeGm_(i) != 0) {
            firstIndexedDim_ = i;
            if (i == tilingData.inputDimNum - 1 || (i + 1 >= indexedSizesNum_) || !indexedSizeGm_(i + 1)) {
                ++nonContinueNum;
            }
        }
    }

    if (nonContinueNum > 1) {
        indexContinue_ = 0;
    }

    for (uint16_t i = 0; i < broadcastDimNum_; i++) {
        calcParamsPtr_->indexBcStride_[0][i] = tilingData.indexBcStride[0][i];
        calcParamsPtr_->indexBcStride_[1][i] = tilingData.indexBcStride[1][i];
        calcParamsPtr_->indexBcStride_[2][i] = tilingData.indexBcStride[2][i];
        calcParamsPtr_->indexBcStride_[3][i] = tilingData.indexBcStride[3][i];
        if (tilingData.broadcastShape[i] <= 0 || static_cast<T2>(tilingData.broadcastShape[i]) == 0) {
            return;
        }
        factor = tilingData.broadcastShape[i];
        GetUintDivMagicAndShift(m, shift, factor);
        calcParamsPtr_->indexM_[i] = m;
        calcParamsPtr_->indexShift_[i] = shift;
    }

    T2 mulFactor = outputLength_;
    uint32_t idN{0};
    uint32_t nonIdN{0};
    if (indexContinue_ == 0) {
        for (uint16_t i = 0; i < broadcastDimNum_; i++) {
            calcParamsPtr_->indexPara[i] = mulFactor;
            mulFactor /= tilingData.broadcastShape[i];
        }
    }
    for (uint16_t i = 0; i < inputDimNum_; i++) {
        if (indexContinue_ != 0 && i == firstIndexedDim_) {
            for (uint16_t j = 0; j < broadcastDimNum_; j++) {
                calcParamsPtr_->indexPara[j] = mulFactor;
                mulFactor /= tilingData.broadcastShape[j];
            }
        }
        if (i >= indexedSizesNum_ || indexedSizeGm_(i) == 0) {
            calcParamsPtr_->inputPara[nonIdN] = mulFactor;
            if (tilingData.xShape[i] <= 0 || static_cast<T2>(tilingData.xShape[i]) == 0) {
                return;
            }
            mulFactor /= tilingData.xShape[i];
            factor = tilingData.xShape[i];
            GetUintDivMagicAndShift(m, shift, factor);
            calcParamsPtr_->inputM_[nonIdN] = m;
            calcParamsPtr_->inputShift_[nonIdN] = shift;
            calcParamsPtr_->nonIndexStride_[nonIdN] = tilingData.xStride[i];
            nonIdxShape_[nonIdN] = tilingData.xShape[i];
            nonIdN++;
        } else {
            calcParamsPtr_->usedIndexStride_[idN] = tilingData.xStride[i];
            calcParamsPtr_->usedIndexInputShape[idN] = tilingData.xShape[i];
            idN++;
        }
    }

    if (idN != indexedNum_) {
        return;
    }
    nonIdxNum_ = nonIdN;
    ComputeFastDiv(tilingData);
    ComputeRowPath(tilingData);
    paramsReady_ = true;
}

// Use the broadcast shape to compute fast division parameters.
template <typename T, typename F, typename P, typename T2>
__aicore__ inline void KernelIndexNoConBroadcast<T, F, P, T2>::ComputeFastDiv(IndexNoConBroadcastTilingData tilingData)
{
    if (outputLength_ == 0) { // No threads enter the loop for an empty output.
        calcParamsPtr_->fastDivSafe_ = 1;
        return;
    }
    const T2 divLimit = sizeof(T2) == sizeof(uint32_t) ? static_cast<T2>(INT32_MAX) : static_cast<T2>(INT64_MAX);
    uint32_t safe = outputLength_ <= divLimit ? 1 : 0;
    for (uint16_t i = 0; i < broadcastDimNum_; i++) {
        T2 para = calcParamsPtr_->indexPara[i];
        safe = safe & static_cast<uint32_t>(
                          PrepareDivParams(para, para / static_cast<T2>(tilingData.broadcastShape[i]), divLimit,
                                           calcParamsPtr_->indexParaM_[i], calcParamsPtr_->indexParaShift_[i],
                                           calcParamsPtr_->indexParaDivM_[i], calcParamsPtr_->indexParaDivShift_[i]));
    }
    const uint32_t nonIdxNum = nonIdxNum_;
    for (uint32_t i = 0; i < nonIdxNum; i++) {
        T2 para = calcParamsPtr_->inputPara[i];
        calcParamsPtr_->inputParaDiv_[i] = para / static_cast<T2>(nonIdxShape_[i]);
        safe = safe & static_cast<uint32_t>(
                          PrepareDivParams(para, calcParamsPtr_->inputParaDiv_[i], divLimit,
                                           calcParamsPtr_->inputParaM_[i], calcParamsPtr_->inputParaShift_[i],
                                           calcParamsPtr_->inputParaDivM_[i], calcParamsPtr_->inputParaDivShift_[i]));
    }
    calcParamsPtr_->fastDivSafe_ = safe;
}

// Leave tailLen_ at zero when the row path is unavailable.
template <typename T, typename F, typename P, typename T2>
__aicore__ inline void KernelIndexNoConBroadcast<T, F, P, T2>::ComputeRowPath(IndexNoConBroadcastTilingData tilingData)
{
    calcParamsPtr_->tailLen_ = 0;
    if (outputLength_ <= NOCON_ELEMENT_LIMIT || calcParamsPtr_->fastDivSafe_ == 0) {
        return;
    }
    const uint32_t nonIdxNum = nonIdxNum_;
    if (nonIdxNum < 1) {
        return;
    }
    uint32_t tailSlot = nonIdxNum - 1;
    int64_t tailShape = nonIdxShape_[tailSlot];
    // The row path requires a positive tail stride.
    if (tailShape <= 1 || calcParamsPtr_->inputParaDiv_[tailSlot] != 1 ||
        static_cast<int64_t>(calcParamsPtr_->nonIndexStride_[tailSlot]) < 1) {
        return;
    }
    const T2 divLimit = sizeof(T2) == sizeof(uint32_t) ? static_cast<T2>(INT32_MAX) : static_cast<T2>(INT64_MAX);
    T2 tailLen = static_cast<T2>(tailShape);
    // Check that each stride covers a whole number of rows.
    for (uint32_t i = 0; i < tailSlot; i++) {
        if (calcParamsPtr_->inputPara[i] % tailLen != 0) {
            return;
        }
    }
    uint32_t safe = 1;
    T2 m;
    T2 shift;
    for (uint16_t i = 0; i < broadcastDimNum_; i++) {
        T2 para = calcParamsPtr_->indexPara[i];
        // A trailing singleton index group always has coordinate zero.
        if (para % tailLen != 0) {
            para = 1;
        } else {
            para /= tailLen;
        }
        calcParamsPtr_->indexParaRow_[i] = para;
        safe = safe & static_cast<uint32_t>(PrepareDivParams(
                          para, para / static_cast<T2>(tilingData.broadcastShape[i]), divLimit,
                          calcParamsPtr_->indexParaRowM_[i], calcParamsPtr_->indexParaRowShift_[i],
                          calcParamsPtr_->indexParaDivRowM_[i], calcParamsPtr_->indexParaDivRowShift_[i]));
    }
    for (uint32_t i = 0; i < tailSlot; i++) {
        T2 para = calcParamsPtr_->inputPara[i] / tailLen;
        calcParamsPtr_->inputParaRow_[i] = para;
        safe = safe & static_cast<uint32_t>(PrepareDivParams(
                          para, para / static_cast<T2>(nonIdxShape_[i]), divLimit, calcParamsPtr_->inputParaRowM_[i],
                          calcParamsPtr_->inputParaRowShift_[i], calcParamsPtr_->inputParaDivRowM_[i],
                          calcParamsPtr_->inputParaDivRowShift_[i]));
    }
    if (safe == 0) {
        return;
    }
    // Count one extra chunk for a partial tail.
    const T2 fullChunks = tailLen / NOCON_ROW_CHUNK;
    const T2 tailRemain = tailLen - fullChunks * NOCON_ROW_CHUNK;
    T2 chunksPerRow = fullChunks + (tailRemain != 0 ? 1 : 0);
    GetUintDivMagicAndShift(m, shift, chunksPerRow);
    calcParamsPtr_->chunksPerRowM_ = m;
    calcParamsPtr_->chunksPerRowShift_ = shift;
    calcParamsPtr_->fullChunksPerRow_ = fullChunks;
    calcParamsPtr_->tailRemain_ = tailRemain;
    calcParamsPtr_->tailStride_ = static_cast<T2>(calcParamsPtr_->nonIndexStride_[tailSlot]);
    calcParamsPtr_->tailLen_ = tailLen;
}

template <typename T, typename F, typename P, typename T2>
__aicore__ inline __gm__ P* KernelIndexNoConBroadcast<T, F, P, T2>::GetInputTensorAddr(uint16_t index)
{
    __gm__ uint64_t* dataAddr = reinterpret_cast<__gm__ uint64_t*>(inTensorPtr_);
    uint64_t tensorPtrOffset = *dataAddr;
    __gm__ uint64_t* tensorPtr = dataAddr + (tensorPtrOffset >> OFFSET);
    return reinterpret_cast<__gm__ P*>(*(tensorPtr + index));
}

template <typename T, typename F, typename P, typename T2>
__aicore__ inline void KernelIndexNoConBroadcast<T, F, P, T2>::Process()
{
    if (!paramsReady_) {
        return;
    }
    DataSyncBarrier<MemDsbT::UB>();
    if (indexedNum_ == NOCON_COUNT_NUMS_ONE && broadcastDimNum_ == NOCON_DIM_NUMS_ONE &&
        inputDimNum_ == NOCON_DIM_NUMS_ONE) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_ONE);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && broadcastDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_TWO) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_TWO);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && broadcastDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_THREE);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && broadcastDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_FOUR);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && broadcastDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_ONE) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_ONE);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && broadcastDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_TWO) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_TWO);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && broadcastDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_THREE);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && broadcastDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_FOUR);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && broadcastDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_ONE) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_ONE);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && broadcastDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_TWO) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_TWO);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && broadcastDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_THREE);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && broadcastDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_FOUR);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && broadcastDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_ONE) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_ONE);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && broadcastDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_TWO) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_TWO);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && broadcastDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_THREE);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && broadcastDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_FOUR);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && broadcastDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_TWO) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_TWO);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && broadcastDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_THREE);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && broadcastDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_FOUR);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && broadcastDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_TWO) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_TWO);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && broadcastDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_THREE);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && broadcastDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_FOUR);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && broadcastDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_TWO) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_TWO);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && broadcastDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_THREE);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && broadcastDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_FOUR);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && broadcastDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_TWO) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_TWO);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && broadcastDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_THREE);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && broadcastDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_FOUR);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_THREE && broadcastDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_THREE, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_THREE);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_THREE && broadcastDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_THREE, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_FOUR);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_THREE && broadcastDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_THREE, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_THREE);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_THREE && broadcastDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_THREE, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_FOUR);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_THREE && broadcastDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_THREE, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_THREE);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_THREE && broadcastDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_THREE, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_FOUR);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_THREE && broadcastDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_THREE, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_THREE);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_THREE && broadcastDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_THREE, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_FOUR);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_FOUR && broadcastDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_FOUR, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_FOUR);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_FOUR && broadcastDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_FOUR, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_FOUR);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_FOUR && broadcastDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_FOUR, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_FOUR);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_FOUR && broadcastDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        NOCON_BC_VF_CALL(NOCON_COUNT_NUMS_FOUR, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_FOUR);
    }
}

} // namespace Index

#endif // ASCENDC_NOCON_BROADCAST_INDEX_SIMT_H_
