/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file index_no_continuous.h
 * \brief Ascendc index kernel
 */

#ifndef ASCENDC_NOCONTINUOUS_INDEX_SIMT_H_
#define ASCENDC_NOCONTINUOUS_INDEX_SIMT_H_

#include <cstdint>

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "op_kernel/platform_util.h"
#include "index_tiling_data.h"
#include "index_row_config.h"

template <typename T>
struct noConcalcParams {
    uint64_t indexedDimStride_[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
    uint64_t indexList_[4] = {0, 0, 0, 0};
    uint64_t usedIndexInputShape[4] = {0, 0, 0, 0};
    T inputShift_[4];
    T inputM_[4];
    T indexShift_[4];
    T indexM_[4];
    T valueShift_[8];
    T valueM_[8];
    T inputPara[4] = {0, 0, 0, 0};
    T indexPara[4] = {0, 0, 0, 0};
    uint64_t usedIndexStride_[4] = {0, 0, 0, 0};
    uint64_t nonIndexStride_[4] = {0, 0, 0, 0};
    uint64_t valueStride_[8] = {0, 0, 0, 0};
    uint64_t valueViewStride_[8] = {0, 0, 0, 0};
    bool isIndexPut_{false};
    int32_t valueDimNum_{0};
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

constexpr uint32_t NOCON_DIM_NUMS_ONE = 1;
constexpr uint32_t NOCON_DIM_NUMS_TWO = 2;
constexpr uint32_t NOCON_DIM_NUMS_THREE = 3;
constexpr uint32_t NOCON_DIM_NUMS_FOUR = 4;
constexpr uint32_t NOCON_COUNT_NUMS_ONE = 1;
constexpr uint32_t NOCON_COUNT_NUMS_TWO = 2;
constexpr uint32_t NOCON_COUNT_NUMS_THREE = 3;
constexpr uint32_t NOCON_COUNT_NUMS_FOUR = 4;
constexpr uint32_t OFFSET = 3;
// Prepare fast division by the cumulative stride and its quotient by the dimension size.
template <typename T2, typename R>
__aicore__ inline bool PrepareDivParams(T2 para, T2 div, T2 divLimit, R& paraM, R& paraShift, R& divM, R& divShift)
{
    T2 m;
    T2 shift;
    // Use a nonzero divisor when computing magic numbers.
    GetUintDivMagicAndShift(m, shift, para >= 1 ? para : 1);
    paraM = m;
    paraShift = shift;
    GetUintDivMagicAndShift(m, shift, div >= 1 ? div : 1);
    divM = m;
    divShift = shift;
    return para <= divLimit && div <= divLimit;
}

// Element-wise fallback for values outside the fast division range.
template <typename T, typename F, typename P, int IdxCount, int IdxDim, int InputDim, typename T2>
__simt_callee__ __aicore__ inline void NoconElemLoopSlow(uint32_t blockId_, uint64_t outputLength_, uint32_t blockNums_,
                                                         __gm__ T* outputGm_, __gm__ T* inputXGm_,
                                                         __ubuf__ const noConcalcParams<T2>* calcParamsPtr_)
{
    const __gm__ P* localIndexList[IdxCount];
    uint64_t indexFactor[IdxDim];

    for (uint32_t i = 0; i < IdxCount; ++i) {
        localIndexList[i] = (__gm__ P*)calcParamsPtr_->indexList_[i];
    }

    for (T2 i = blockId_ * blockDim.x + threadIdx.x; i < outputLength_; i = i + blockNums_ * blockDim.x) {
        T2 inputIndex = 0;
        T2 length = i;
        T2 index = calcParamsPtr_->isIndexPut_ == false ? i : 0;

        for (uint32_t j = 0; j < IdxDim; j++) {
            T2 lastIdx = length / calcParamsPtr_->indexPara[j];
            T2 remLength = length - lastIdx * calcParamsPtr_->indexPara[j];
            T2 mulFactor = AscendC::Simt::UintDiv(calcParamsPtr_->indexPara[j], calcParamsPtr_->indexM_[j],
                                                  calcParamsPtr_->indexShift_[j]);
            indexFactor[j] = remLength / mulFactor;
        }

        int64_t indexValue = 0;
        for (uint16_t j = 0; j < IdxCount; j++) {
            T2 idx = 0;
            for (uint32_t k = 0; k < IdxDim; k++) {
                idx += indexFactor[k] * calcParamsPtr_->indexedDimStride_[j][k];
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

        if (calcParamsPtr_->isIndexPut_) {
            for (uint32_t j = 0; j < calcParamsPtr_->valueDimNum_; j++) {
                T2 valueFactor = AscendC::Simt::UintDiv(length, calcParamsPtr_->valueM_[j],
                                                        calcParamsPtr_->valueShift_[j]);
                length = length - calcParamsPtr_->valueViewStride_[j] * valueFactor;
                index += valueFactor * calcParamsPtr_->valueStride_[j];
            }
        }
        F()(outputGm_, inputXGm_, index, inputIndex);
    }
}

// Element-wise path with fast division.
template <typename T, typename F, typename P, int IdxCount, int IdxDim, int InputDim, typename T2>
__simt_callee__ __aicore__ inline void NoconElemLoopFast(uint32_t blockId_, uint64_t outputLength_, uint32_t blockNums_,
                                                         __gm__ T* outputGm_, __gm__ T* inputXGm_,
                                                         __ubuf__ const noConcalcParams<T2>* calcParamsPtr_)
{
    const __gm__ P* localIndexList[IdxCount];
    uint64_t indexFactor[IdxDim];

    for (uint32_t i = 0; i < IdxCount; ++i) {
        localIndexList[i] = (__gm__ P*)calcParamsPtr_->indexList_[i];
    }

    for (T2 i = blockId_ * blockDim.x + threadIdx.x; i < outputLength_; i = i + blockNums_ * blockDim.x) {
        T2 inputIndex = 0;
        T2 length = i;
        T2 index = calcParamsPtr_->isIndexPut_ == false ? i : 0;

        for (uint32_t j = 0; j < IdxDim; j++) {
            T2 lastIdx = AscendC::Simt::UintDiv(length, calcParamsPtr_->indexParaM_[j],
                                                calcParamsPtr_->indexParaShift_[j]);
            T2 remLength = length - lastIdx * calcParamsPtr_->indexPara[j];
            indexFactor[j] = AscendC::Simt::UintDiv(remLength, calcParamsPtr_->indexParaDivM_[j],
                                                    calcParamsPtr_->indexParaDivShift_[j]);
        }

        int64_t indexValue = 0;
        for (uint16_t j = 0; j < IdxCount; j++) {
            T2 idx = 0;
            for (uint32_t k = 0; k < IdxDim; k++) {
                idx += indexFactor[k] * calcParamsPtr_->indexedDimStride_[j][k];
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

        if (calcParamsPtr_->isIndexPut_) {
            for (uint32_t j = 0; j < calcParamsPtr_->valueDimNum_; j++) {
                T2 valueFactor = AscendC::Simt::UintDiv(length, calcParamsPtr_->valueM_[j],
                                                        calcParamsPtr_->valueShift_[j]);
                length = length - calcParamsPtr_->valueViewStride_[j] * valueFactor;
                index += valueFactor * calcParamsPtr_->valueStride_[j];
            }
        }
        F()(outputGm_, inputXGm_, index, inputIndex);
    }
}

// Each thread decodes the row once for up to NOCON_ROW_CHUNK elements.
template <typename T, typename F, typename P, int IdxCount, int IdxDim, int InputDim, typename T2>
__simt_callee__ __aicore__ inline void NoconRowLoop(uint32_t blockId_, uint64_t outputLength_, uint32_t blockNums_,
                                                    __gm__ T* outputGm_, __gm__ T* inputXGm_,
                                                    __ubuf__ const noConcalcParams<T2>* calcParamsPtr_)
{
    const __gm__ P* localIndexList[IdxCount];
    uint64_t indexFactor[IdxDim];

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
        for (uint32_t j = 0; j < IdxDim; j++) {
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
            for (uint32_t k = 0; k < IdxDim; k++) {
                idx += indexFactor[k] * calcParamsPtr_->indexedDimStride_[j][k];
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

template <typename T, typename F, typename P, int IdxCount, int IdxDim, int InputDim, typename T2>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_DIM_LAUNCH_BOUND) inline void SimtComputeNoContinuous(
    uint32_t blockId_, uint64_t outputLength_, uint32_t blockNums_, uint32_t firstIndexedDim_, __gm__ T* outputGm_,
    __gm__ T* inputXGm_, __ubuf__ const noConcalcParams<T2>* calcParamsPtr_)
{
    if (calcParamsPtr_->tailLen_ != 0) {
        NoconRowLoop<T, F, P, IdxCount, IdxDim, InputDim, T2>(blockId_, outputLength_, blockNums_, outputGm_, inputXGm_,
                                                              calcParamsPtr_);
        return;
    }
    if (calcParamsPtr_->fastDivSafe_ != 0) {
        NoconElemLoopFast<T, F, P, IdxCount, IdxDim, InputDim, T2>(blockId_, outputLength_, blockNums_, outputGm_,
                                                                   inputXGm_, calcParamsPtr_);
        return;
    }
    NoconElemLoopSlow<T, F, P, IdxCount, IdxDim, InputDim, T2>(blockId_, outputLength_, blockNums_, outputGm_,
                                                               inputXGm_, calcParamsPtr_);
}

template <typename T, typename F, typename P, typename T2>
class KernelIndexNoContiguous {
public:
    __aicore__ inline KernelIndexNoContiguous(){};
    __aicore__ inline void Init(GM_ADDR output, GM_ADDR inputX, GM_ADDR indexedSizes, GM_ADDR indexedStrides,
                                GM_ADDR indices, IndexNonContinuousTilingData tilingData, GM_ADDR value = nullptr);
    __aicore__ inline void ComputeParameter(IndexNonContinuousTilingData tilingData);
    // Prepare fast division parameters.
    __aicore__ inline void ComputeFastDiv(IndexNonContinuousTilingData tilingData);
    // Prepare row parameters.
    __aicore__ inline void ComputeRowPath(IndexNonContinuousTilingData tilingData);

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
    uint32_t indexedDimNum_{1};
    uint32_t inputDimNum_{1};
    uint32_t valueDimNum_{1};
    uint32_t blockId_;
    uint32_t blockNums_;
    uint32_t firstIndexedDim_{0};
    uint32_t indexedNum_{0};
    uint32_t indexContinue_{1};
    uint32_t indexedSizesNum_{0};
    bool isIndexPut_{false};
    bool paramsReady_{false};
    uint32_t nonIdxNum_{0};
    int64_t nonIdxShape_[NOCON_PARAM_DIM_NUM]{}; // Non-indexed sizes in input order.

    __ubuf__ noConcalcParams<T2>* calcParamsPtr_;
};

template <typename T, typename F, typename P, typename T2>
__aicore__ inline void KernelIndexNoContiguous<T, F, P, T2>::Init(GM_ADDR output, GM_ADDR inputX, GM_ADDR indexedSizes,
                                                                  GM_ADDR indexedStrides, GM_ADDR indices,
                                                                  IndexNonContinuousTilingData tilingData,
                                                                  GM_ADDR value)
{
    if (value != nullptr) {
        isIndexPut_ = true;
        inputXGm_.SetGlobalBuffer((__gm__ T*)(value));
        outputGm_.SetGlobalBuffer((__gm__ T*)(output));
    } else {
        inputXGm_.SetGlobalBuffer((__gm__ T*)(inputX));
        outputGm_.SetGlobalBuffer((__gm__ T*)(output));
    }
    indexedSizeGm_.SetGlobalBuffer((__gm__ int64_t*)(indexedSizes));
    pipe.InitBuffer(Buf_, sizeof(noConcalcParams<T2>));
    LocalTensor<int64_t> calcParamsUb = Buf_.Get<int64_t>();
    calcParamsPtr_ = (__ubuf__ noConcalcParams<T2>*)calcParamsUb.GetPhyAddr();

    calcParamsPtr_->isIndexPut_ = false;
    inTensorPtr_ = indices;
    outputLength_ = tilingData.outputLength;
    indexedDimNum_ = tilingData.indexedDimNum;
    inputDimNum_ = tilingData.inputDimNum;
    indexedNum_ = tilingData.indexSize;
    indexedSizesNum_ = tilingData.indexedSizesNum;
    valueDimNum_ = tilingData.valueDimNum;
    blockId_ = GetBlockIdx();
    blockNums_ = GetBlockNum();

    if (inputDimNum_ > NOCON_PARAM_DIM_NUM || indexedDimNum_ > NOCON_PARAM_DIM_NUM || indexedNum_ > inputDimNum_ ||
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
__aicore__ inline void KernelIndexNoContiguous<T, F, P, T2>::ComputeParameter(IndexNonContinuousTilingData tilingData)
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

    for (uint16_t i = 0; i < indexedDimNum_; i++) {
        calcParamsPtr_->indexedDimStride_[0][i] = tilingData.indexStride1[i];
        calcParamsPtr_->indexedDimStride_[1][i] = tilingData.indexStride2[i];
        calcParamsPtr_->indexedDimStride_[2][i] = tilingData.indexStride3[i];
        calcParamsPtr_->indexedDimStride_[3][i] = tilingData.indexStride4[i];
        if (tilingData.indexShape[i] <= 0 || static_cast<T2>(tilingData.indexShape[i]) == 0) {
            return;
        }
        factor = tilingData.indexShape[i];
        GetUintDivMagicAndShift(m, shift, factor);
        calcParamsPtr_->indexM_[i] = m;
        calcParamsPtr_->indexShift_[i] = shift;
    }

    T2 mulFactor = outputLength_;
    uint32_t idN{0};
    uint32_t nonIdN{0};
    if (indexContinue_ == 0) {
        for (uint16_t i = 0; i < indexedDimNum_; i++) {
            calcParamsPtr_->indexPara[i] = mulFactor;
            mulFactor /= tilingData.indexShape[i];
        }
    }
    for (uint16_t i = 0; i < inputDimNum_; i++) {
        if (indexContinue_ != 0 && i == firstIndexedDim_) {
            for (uint16_t j = 0; j < indexedDimNum_; j++) {
                calcParamsPtr_->indexPara[j] = mulFactor;
                mulFactor /= tilingData.indexShape[j];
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

    if (isIndexPut_) {
        T2 viewStride = 1;
        calcParamsPtr_->isIndexPut_ = true;
        calcParamsPtr_->valueDimNum_ = valueDimNum_;
        for (int32_t i = valueDimNum_ - 1; i >= 0; --i) {
            factor = viewStride;
            calcParamsPtr_->valueViewStride_[i] = viewStride;
            GetUintDivMagicAndShift(m, shift, factor);
            calcParamsPtr_->valueM_[i] = m;
            calcParamsPtr_->valueShift_[i] = shift;
            viewStride *= tilingData.valueShape[i];
            calcParamsPtr_->valueStride_[i] = tilingData.valueStride[i];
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

// Fall back to ordinary division when a dividend or divisor exceeds the supported range.
template <typename T, typename F, typename P, typename T2>
__aicore__ inline void KernelIndexNoContiguous<T, F, P, T2>::ComputeFastDiv(IndexNonContinuousTilingData tilingData)
{
    if (outputLength_ == 0) { // No threads enter the loop for an empty output.
        calcParamsPtr_->fastDivSafe_ = 1;
        return;
    }
    const T2 divLimit = sizeof(T2) == sizeof(uint32_t) ? static_cast<T2>(INT32_MAX) : static_cast<T2>(INT64_MAX);
    uint32_t safe = outputLength_ <= divLimit ? 1 : 0;
    for (uint16_t i = 0; i < indexedDimNum_; i++) {
        T2 para = calcParamsPtr_->indexPara[i];
        safe = safe & static_cast<uint32_t>(
                          PrepareDivParams(para, para / static_cast<T2>(tilingData.indexShape[i]), divLimit,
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
// Divide element strides by the tail length to obtain row strides.
template <typename T, typename F, typename P, typename T2>
__aicore__ inline void KernelIndexNoContiguous<T, F, P, T2>::ComputeRowPath(IndexNonContinuousTilingData tilingData)
{
    calcParamsPtr_->tailLen_ = 0;
    if (isIndexPut_ || outputLength_ <= NOCON_ELEMENT_LIMIT || calcParamsPtr_->fastDivSafe_ == 0) {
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
    for (uint16_t i = 0; i < indexedDimNum_; i++) {
        T2 para = calcParamsPtr_->indexPara[i];
        // A trailing singleton index group always has coordinate zero.
        if (para % tailLen != 0) {
            para = 1;
        } else {
            para /= tailLen;
        }
        calcParamsPtr_->indexParaRow_[i] = para;
        safe = safe & static_cast<uint32_t>(PrepareDivParams(
                          para, para / static_cast<T2>(tilingData.indexShape[i]), divLimit,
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
__aicore__ inline __gm__ P* KernelIndexNoContiguous<T, F, P, T2>::GetInputTensorAddr(uint16_t index)
{
    __gm__ uint64_t* dataAddr = reinterpret_cast<__gm__ uint64_t*>(inTensorPtr_);
    uint64_t tensorPtrOffset = *dataAddr; // The offset of the data address from the first address.
    // Moving 3 bits to the right means dividing by sizeof(uint64 t).
    __gm__ uint64_t* tensorPtr = dataAddr + (tensorPtrOffset >> OFFSET);
    return reinterpret_cast<__gm__ P*>(*(tensorPtr + index));
}

template <typename T, typename F, typename P, typename T2>
__aicore__ inline void KernelIndexNoContiguous<T, F, P, T2>::Process()
{
    if (!paramsReady_) {
        return;
    }
    DataSyncBarrier<MemDsbT::UB>();
    if (indexedNum_ == NOCON_COUNT_NUMS_ONE && indexedDimNum_ == NOCON_DIM_NUMS_ONE &&
        inputDimNum_ == NOCON_DIM_NUMS_ONE) {
        asc_vf_call<SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_ONE, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && indexedDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_TWO) {
        asc_vf_call<SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_TWO, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && indexedDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_THREE, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && indexedDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_FOUR, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && indexedDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_ONE) {
        asc_vf_call<SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_ONE, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && indexedDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_TWO) {
        asc_vf_call<SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_TWO, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && indexedDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_THREE, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && indexedDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_FOUR, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && indexedDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_ONE) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_ONE, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && indexedDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_TWO) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_TWO, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && indexedDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_THREE, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && indexedDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_FOUR, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && indexedDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_ONE) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_ONE, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && indexedDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_TWO) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_TWO, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && indexedDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_THREE, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_ONE && indexedDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_ONE, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_FOUR, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && indexedDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_TWO) {
        asc_vf_call<SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_TWO, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && indexedDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_THREE, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && indexedDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_FOUR, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && indexedDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_TWO) {
        asc_vf_call<SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_TWO, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && indexedDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_THREE, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && indexedDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_FOUR, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && indexedDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_TWO) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_TWO, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && indexedDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_THREE, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && indexedDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_FOUR, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && indexedDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_TWO) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_TWO, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && indexedDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_THREE, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_TWO && indexedDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_TWO, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_FOUR, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_THREE && indexedDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_THREE, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_THREE, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_THREE && indexedDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_THREE, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_FOUR, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_THREE && indexedDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_THREE, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_THREE, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_THREE && indexedDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_THREE, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_FOUR, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_THREE && indexedDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_THREE, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_THREE, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_THREE && indexedDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_THREE, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_FOUR, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_THREE && indexedDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_THREE) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_THREE, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_THREE, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_THREE && indexedDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_THREE, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_FOUR, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_FOUR && indexedDimNum_ == NOCON_DIM_NUMS_ONE &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_FOUR, NOCON_DIM_NUMS_ONE, NOCON_DIM_NUMS_FOUR, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_FOUR && indexedDimNum_ == NOCON_DIM_NUMS_TWO &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_FOUR, NOCON_DIM_NUMS_TWO, NOCON_DIM_NUMS_FOUR, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_FOUR && indexedDimNum_ == NOCON_DIM_NUMS_THREE &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_FOUR, NOCON_DIM_NUMS_THREE, NOCON_DIM_NUMS_FOUR, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    } else if (indexedNum_ == NOCON_COUNT_NUMS_FOUR && indexedDimNum_ == NOCON_DIM_NUMS_FOUR &&
               inputDimNum_ == NOCON_DIM_NUMS_FOUR) {
        asc_vf_call<
            SimtComputeNoContinuous<T, F, P, NOCON_COUNT_NUMS_FOUR, NOCON_DIM_NUMS_FOUR, NOCON_DIM_NUMS_FOUR, T2>>(
            dim3{NONCON_THREAD_DIM}, blockId_, outputLength_, blockNums_, firstIndexedDim_,
            (__gm__ T*)outputGm_.GetPhyAddr(), (__gm__ T*)inputXGm_.GetPhyAddr(), calcParamsPtr_);
    }
}

} // namespace Index

#endif
