/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 * Authors (accounts):
 * - Cao Xiaojuan
 * - Su Tonghua <@sutonghua>
 */
/*!
 * \file gather_elements_v3.h
 * \brief
 */
#ifndef __GATHER_ELEMENTS_V3_H__
#define __GATHER_ELEMENTS_V3_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "gather_elements_v3_tiling_data.h"
#include "gather_elements_v3_tiling_key.h"

namespace NsGatherElementsV3 {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t ALIGN_BYTES = 32;

template <typename T>
class GatherElementsV3 {
public:
    __aicore__ inline GatherElementsV3(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR idx, GM_ADDR y, const GatherElementsV3TilingData* t);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint32_t idxDataOffset, uint32_t curDataNum);
    __aicore__ inline void CopyOut(uint32_t yDataOffset, uint32_t curDataNum);
    __aicore__ inline void Compute(uint64_t xBase, uint32_t postStart, uint32_t len);
    __aicore__ inline uint64_t GetPreInputOffset(uint32_t preIdx) const;
    __aicore__ inline uint64_t GetPostInputOffset(uint32_t postIdx) const;

private:
    TPipe pipe;
    uint64_t xPreDim_;
    uint32_t xGatherDim_;
    uint64_t xPostDim_;
    uint32_t idxPreDim_;
    uint32_t idxGatherDim_;
    uint32_t idxPostDim_;
    uint32_t preDimNum_;
    uint32_t postDimNum_;
    uint32_t idxPreDims_[GATHER_ELEMENTS_V3_MAX_DIM];
    uint64_t xPreStrides_[GATHER_ELEMENTS_V3_MAX_DIM];
    uint32_t idxPostDims_[GATHER_ELEMENTS_V3_MAX_DIM];
    uint64_t xPostStrides_[GATHER_ELEMENTS_V3_MAX_DIM];
    uint32_t tileSize_;
    uint32_t coreId_;
    uint32_t coreNum_;
    GlobalTensor<T> xGm_;
    GlobalTensor<int32_t> idxGm_;
    GlobalTensor<T> yGm_;

    TQue<TPosition::VECIN, BUFFER_NUM> idxInQue_;
    TQue<TPosition::VECOUT, BUFFER_NUM> yOutQue_;
};

template <typename T>
__aicore__ inline void GatherElementsV3<T>::Init(GM_ADDR x, GM_ADDR idx, GM_ADDR y, const GatherElementsV3TilingData* t)
{
    xPreDim_ = t->xPreDim;
    xGatherDim_ = t->xGatherDim;
    xPostDim_ = t->xPostDim;
    idxPreDim_ = t->idxPreDim;
    idxGatherDim_ = t->idxGatherDim;
    idxPostDim_ = t->idxPostDim;
    preDimNum_ = t->preDimNum;
    postDimNum_ = t->postDimNum;
    for (uint32_t i = 0; i < preDimNum_ && i < GATHER_ELEMENTS_V3_MAX_DIM; ++i) {
        idxPreDims_[i] = t->idxPreDims[i];
        xPreStrides_[i] = t->xPreStrides[i];
    }
    for (uint32_t i = 0; i < postDimNum_ && i < GATHER_ELEMENTS_V3_MAX_DIM; ++i) {
        idxPostDims_[i] = t->idxPostDims[i];
        xPostStrides_[i] = t->xPostStrides[i];
    }
    tileSize_ = t->tileSize;

    coreId_ = GetBlockIdx();
    ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
    coreNum_ = GetBlockNum();

    xGm_.SetGlobalBuffer((__gm__ T*)x);
    idxGm_.SetGlobalBuffer((__gm__ int32_t*)idx);
    yGm_.SetGlobalBuffer((__gm__ T*)y);

    uint32_t idxByteSize = tileSize_ * sizeof(int32_t);
    uint32_t yByteSize = tileSize_ * sizeof(T);

    uint32_t idxAllocSize = (idxByteSize + ALIGN_BYTES - 1) / ALIGN_BYTES * ALIGN_BYTES;
    uint32_t yAllocSize = (yByteSize + ALIGN_BYTES - 1) / ALIGN_BYTES * ALIGN_BYTES;

    pipe.InitBuffer(idxInQue_, BUFFER_NUM, idxAllocSize);
    pipe.InitBuffer(yOutQue_, BUFFER_NUM, yAllocSize);
}

template <typename T>
__aicore__ inline void GatherElementsV3<T>::CopyIn(uint32_t idxDataOffset, uint32_t curDataNum)
{
    LocalTensor<int32_t> idxLocal = idxInQue_.AllocTensor<int32_t>();

    DataCopyExtParams idxCopyParams{1, static_cast<uint32_t>(sizeof(int32_t) * curDataNum), 0, 0, 0};
    DataCopyPadExtParams<int32_t> idxPadParams{true, 0, 0, 0};

    DataCopyPad(idxLocal, idxGm_[idxDataOffset], idxCopyParams, idxPadParams);

    idxInQue_.EnQue(idxLocal);
}

template <typename T>
__aicore__ inline void GatherElementsV3<T>::CopyOut(uint32_t yDataOffset, uint32_t curDataNum)
{
    LocalTensor<T> yLocal = yOutQue_.DeQue<T>();

    DataCopyExtParams yCopyParams{1, static_cast<uint32_t>(sizeof(T) * curDataNum), 0, 0, 0};
    DataCopyPad(yGm_[yDataOffset], yLocal, yCopyParams);

    yOutQue_.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline uint64_t GatherElementsV3<T>::GetPreInputOffset(uint32_t preIdx) const
{
    uint64_t offset = 0;
    uint32_t rem = preIdx;
    for (int32_t axis = static_cast<int32_t>(preDimNum_) - 1; axis >= 0; --axis) {
        const uint32_t dimSize = idxPreDims_[axis];
        if (dimSize == 0) {
            return offset;
        }
        const uint32_t coord = rem % dimSize;
        rem /= dimSize;
        offset += static_cast<uint64_t>(coord) * xPreStrides_[axis];
    }
    return offset;
}

template <typename T>
__aicore__ inline uint64_t GatherElementsV3<T>::GetPostInputOffset(uint32_t postIdx) const
{
    uint64_t offset = 0;
    uint32_t rem = postIdx;
    for (int32_t axis = static_cast<int32_t>(postDimNum_) - 1; axis >= 0; --axis) {
        const uint32_t dimSize = idxPostDims_[axis];
        if (dimSize == 0) {
            return offset;
        }
        const uint32_t coord = rem % dimSize;
        rem /= dimSize;
        offset += static_cast<uint64_t>(coord) * xPostStrides_[axis];
    }
    return offset;
}

template <typename T>
__aicore__ inline void GatherElementsV3<T>::Compute(uint64_t xBase, uint32_t postStart, uint32_t len)
{
    {
        LocalTensor<int32_t> idxLocal = idxInQue_.DeQue<int32_t>();
        LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();

        for (uint32_t i = 0; i < len; ++i) {
            int64_t indexVal = idxLocal.GetValue(i);

            // 处理负索引并校验归一化后的范围，避免越界读取 xGm
            if (indexVal < 0)
                indexVal += static_cast<int64_t>(xGatherDim_);
            if (indexVal < 0 || indexVal >= static_cast<int64_t>(xGatherDim_)) {
                // 越界索引不受支持；写入确定值，避免未初始化数据被 CopyOut 带到 GM
                yLocal.SetValue(i, static_cast<T>(0));
                continue;
            }

            uint64_t xRealOffset = xBase + static_cast<uint64_t>(indexVal) * xPostDim_ +
                                   GetPostInputOffset(postStart + i);

            T xVal = xGm_.GetValue(xRealOffset);
            yLocal.SetValue(i, xVal);
        }

        idxInQue_.FreeTensor(idxLocal);
        yOutQue_.EnQue(yLocal);
    }
}

template <typename T>
__aicore__ inline void GatherElementsV3<T>::Process()
{
    uint32_t totalRows = idxPreDim_ * idxGatherDim_;

    for (uint32_t rowId = coreId_; rowId < totalRows; rowId += coreNum_) {
        uint32_t preIdx = rowId / idxGatherDim_;
        uint32_t gatherIdx = rowId % idxGatherDim_;

        uint32_t idxBase = preIdx * idxGatherDim_ * idxPostDim_ + gatherIdx * idxPostDim_;
        uint64_t xBase = GetPreInputOffset(preIdx);
        uint32_t yBase = idxBase;

        for (uint32_t colOffset = 0; colOffset < idxPostDim_; colOffset += tileSize_) {
            uint32_t len = tileSize_ < (idxPostDim_ - colOffset) ? tileSize_ : (idxPostDim_ - colOffset);
            CopyIn(idxBase + colOffset, len);
            Compute(xBase, colOffset, len);
            CopyOut(yBase + colOffset, len);
        }
    }
}

} // namespace NsGatherElementsV3
#endif // GATHER_ELEMENTS_V3_H
