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
 * \file index_tiling_simd.cpp
 * \brief SIMD tiling implementation for Index operator
 */

#include <algorithm>
#include "log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "platform/platform_info.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "../../op_kernel/arch35/index_tiling_key.h"
#include "index_tiling.h"
#include "index_tiling_simd.h"

using namespace Index;
namespace optiling {
static constexpr size_t X_INPUT_IDX = 0;
static constexpr size_t MASK_INPUT_IDX = 1;
static constexpr size_t INDICES_IDX = 3;
static constexpr size_t Y_OUTPUT_IDX = 0;
static constexpr uint32_t MAX_DIM = 8;
static constexpr int32_t INDICES_SIZE = 8192;
static constexpr int32_t BUFFER_NUM = 2;
static constexpr uint64_t SIMD_THRES = 256;
static constexpr int32_t NUM_TWO = 2;
static constexpr int32_t NUM_ZERO = 0;
static constexpr int32_t NUM_ONE = 1;
static constexpr int32_t NUM_EIGHT = 8;
static constexpr uint32_t MERGE_OUTPUT_SHAPE_DIM = 3;
static constexpr uint32_t GATHER_TILE_BYTES = 64 * 1024;
static constexpr uint32_t GATHER_ROWS_PER_CORE = 8;
static constexpr uint32_t BATCH_MAX_ROW_BYTES = 16 * 1024;
static constexpr int64_t FAST_ALIGN_MASK = 31;
static constexpr uint64_t WIDE_GATHER_MAX_ROWS = 128;
static constexpr int64_t BATCH_GATHER_MIN_ROW_BYTES = 256;
static constexpr int64_t ROW_GATHER_MIN_ROW_BYTES = 128;
static constexpr int64_t ROW_GATHER_MAX_TOTAL_BYTES = 2 * 1024 * 1024;
static constexpr uint64_t ROW_GATHER_MIN_CORES = 16;
static constexpr uint64_t ROW_GATHER_MIN_UB_BYTES = 196608;
static constexpr uint64_t WIDE_GATHER_MAX_CORES = 28;
static constexpr int64_t ROW_GATHER_SMALL_TOTAL_BYTES = 128 * 1024;
static constexpr uint64_t ROW_GATHER_SMALL_MIN_CORES = 8;
static constexpr uint64_t ROW_GATHER_LARGE_MIN_CORES = 16;
static constexpr uint64_t ROW_GATHER_SPLIT_MAX_ROWS = 8;
static constexpr int64_t ROW_GATHER_SPLIT_ALIGN_BYTES = 64;
static constexpr uint32_t ROW_GATHER_SPLIT_SLICES = 2;

ge::graphStatus IndexTilingSimd::CheckShapeInfo()
{
    auto xInputShape = context_->GetInputShape(X_INPUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xInputShape);
    inputShapes_ = Ops::NN::OpTiling::EnsureNotScalar(GetIndexShape(xInputShape, context_->InputIsView(X_INPUT_IDX)));
    if (inputShapes_.GetDimNum() > INDEX_MAX_DIM) {
        OP_LOGE_FOR_INVALID_VALUE(context_->GetNodeName(), "inputRank",
                                  std::to_string(inputShapes_.GetDimNum()).c_str(), "<= 8");
        return ge::GRAPH_FAILED;
    }
    auto maskInputShape = context_->GetInputShape(MASK_INPUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, maskInputShape);
    maskShape_ = Ops::NN::OpTiling::EnsureNotScalar(maskInputShape->GetStorageShape());
    auto yOutputShape = context_->GetOutputShape(Y_OUTPUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, yOutputShape);
    auto outputShape = Ops::NN::OpTiling::EnsureNotScalar(yOutputShape->GetStorageShape());
    outputLength_ = outputShape.GetShapeSize();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IndexTilingSimd::GetShapeDtypeSize()
{
    auto xInput = context_->GetInputDesc(X_INPUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xInput);
    inputDtypeSize_ = ge::GetSizeByDataType(xInput->GetDataType());

    for (size_t i = 0; i < MAX_DIM; ++i) {
        auto curTensor = context_->GetDynamicInputTensor(INDICES_IDX, i);
        if (curTensor == nullptr) {
            // the num of dims that are indexed
            indexedDimNum_ = i;
            break;
        } else {
            auto curIndexShape = context_->GetDynamicInputShape(INDICES_IDX, i);
            OP_CHECK_NULL_WITH_CONTEXT(context_, curIndexShape);
            auto indexShape = Ops::NN::OpTiling::EnsureNotScalar(
                GetIndexShape(curIndexShape, context_->InputIsView(INDICES_IDX + i)));
            indexSize_ = indexShape.GetShapeSize();
        }
    }
    if (context_->GetDynamicInputTensor(INDICES_IDX, NUM_ZERO) != nullptr && indexedDimNum_ == 0) {
        indexedDimNum_ = MAX_DIM;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IndexTilingSimd::GetShapeAttrsInfo()
{
    if (CheckShapeInfo() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (GetShapeDtypeSize() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    maskTensor_ = context_->GetInputTensor(MASK_INPUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, maskTensor_);
    OP_CHECK_NULL_WITH_CONTEXT(context_, maskTensor_->GetData<int64_t>());
    return ge::GRAPH_SUCCESS;
}

bool IndexTilingSimd::MergeInputAxis()
{
    const int64_t* maskData = maskTensor_ != nullptr ? maskTensor_->GetData<int64_t>() : nullptr;
    if (maskData == nullptr || inputShapes_.GetDimNum() > INDEX_MAX_DIM) {
        OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "invalid mask data or input rank > 8.");
        return false;
    }
    int64_t mergeSize = NUM_ONE;
    uint32_t mergeIdx = NUM_ZERO;
    bool noIndex = false;
    for (uint32_t dim = 0; dim < static_cast<uint32_t>(inputShapes_.GetDimNum()); dim++) {
        if (dim >= static_cast<uint32_t>(maskShape_.GetDim(0)) || !maskData[dim]) {
            mergeSize *= inputShapes_[dim];
            noIndex = true;
        } else {
            if (noIndex) {
                if (mergeIdx >= INDEX_MAX_DIM) {
                    return false;
                }
                mergeInputShape_[mergeIdx++] = static_cast<uint64_t>(mergeSize);
                mergeSize = 1;
                noIndex = false;
            }
            if (mergeIdx >= INDEX_MAX_DIM) {
                return false;
            }
            mergeInputIndexed_[mergeIdx] = 1;
            mergeInputShape_[mergeIdx++] = inputShapes_[dim];
        }
    }
    if (noIndex) {
        if (mergeIdx >= INDEX_MAX_DIM) {
            return false;
        }
        mergeInputShape_[mergeIdx++] = static_cast<uint64_t>(mergeSize);
    }
    mergeInputShapeDim_ = mergeIdx;
    return true;
}

bool IndexTilingSimd::SelectFastGather()
{
    if (!IsAscend950() || indexedDimNum_ == 0 || indexedDimNum_ > 2 || indexSize_ == 0 || indexSize_ > UINT32_MAX ||
        inputDtypeSize_ == 0 || mergeInputShapeDim_ < indexedDimNum_ || mergeInputShapeDim_ > indexedDimNum_ + 1) {
        return false;
    }
    for (uint32_t i = 0; i < indexedDimNum_; ++i) {
        auto shape = context_->GetDynamicInputShape(INDICES_IDX, i);
        if (!mergeInputIndexed_[i] || !mergeInputShape_[i] || shape == nullptr ||
            GetIndexShape(shape, context_->InputIsView(INDICES_IDX + i)).GetShapeSize() !=
                static_cast<int64_t>(indexSize_)) {
            return false;
        }
    }

    if (indexedDimNum_ == mergeInputShapeDim_) {
        auto dtype = context_->GetInputDesc(X_INPUT_IDX)->GetDataType();
        if (outputLength_ != indexSize_ || !CanGatherPoints(dtype, indexSize_)) {
            return false;
        }
        fastMode_ = kModePointGather;
        return true;
    }

    // After merging, the unindexed suffix is one contiguous payload.
    if (mergeInputIndexed_[indexedDimNum_] || outputLength_ != indexSize_ * mergeInputShape_[indexedDimNum_]) {
        return false;
    }
    fastRowBytes_ = static_cast<int64_t>(mergeInputShape_[indexedDimNum_]) * inputDtypeSize_;
    if (indexedDimNum_ == 1 && fastRowBytes_ >= GATHER_TILE_BYTES && (fastRowBytes_ & FAST_ALIGN_MASK) == 0 &&
        indexSize_ <= WIDE_GATHER_MAX_ROWS) {
        fastMode_ = kModeWideGather;
        return true;
    }
    if (indexedDimNum_ == 1 && indexSize_ > coreNum_ * GATHER_ROWS_PER_CORE &&
        fastRowBytes_ >= BATCH_GATHER_MIN_ROW_BYTES && fastRowBytes_ <= BATCH_MAX_ROW_BYTES &&
        (fastRowBytes_ & FAST_ALIGN_MASK) == 0) {
        fastMode_ = kModeBatchGather;
        return true;
    }
    if (fastRowBytes_ >= ROW_GATHER_MIN_ROW_BYTES && fastRowBytes_ <= GATHER_TILE_BYTES &&
        indexSize_ <= coreNum_ * GATHER_ROWS_PER_CORE &&
        static_cast<int64_t>(indexSize_) * fastRowBytes_ <= ROW_GATHER_MAX_TOTAL_BYTES &&
        coreNum_ >= ROW_GATHER_MIN_CORES && ubSize_ >= ROW_GATHER_MIN_UB_BYTES) {
        fastMode_ = kModeRowGather;
        return true;
    }
    return false;
}

bool IndexTilingSimd::IsCapable()
{
    if (!MergeInputAxis()) {
        OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "merge input shape error!");
        return false;
    }
    if (mergeInputShapeDim_ == 0) {
        return false;
    }
    if (SelectFastGather()) {
        return true;
    }
    if (!(mergeInputIndexed_[static_cast<int32_t>(mergeInputShapeDim_ - 1)] != static_cast<uint32_t>(1) &&
          mergeInputShape_[static_cast<int32_t>(mergeInputShapeDim_ - 1)] >= SIMD_THRES &&
          ubSize_ >= NUM_TWO * static_cast<uint64_t>(indexedDimNum_) * static_cast<uint64_t>(INDICES_SIZE) &&
          indexSize_ >= coreNum_ / static_cast<uint64_t>(NUM_TWO))) {
        return false;
    }
    return true;
}

void IndexTilingSimd::CalcSimdTiling()
{
    int64_t blockFactor = static_cast<int64_t>(outputLength_) /
                          static_cast<int64_t>(mergeOutputShape_[mergeOutputShapeDim_ - 1]) /
                          static_cast<int64_t>(coreNum_);
    int64_t tailBlockFactor = static_cast<int64_t>(outputLength_) /
                                  static_cast<int64_t>(mergeOutputShape_[mergeOutputShapeDim_ - 1]) -
                              blockFactor * static_cast<int64_t>(coreNum_);
    int64_t ubBlockSize = static_cast<int64_t>(Ops::Base::GetUbBlockSize(context_));
    int64_t ubAvailable = (static_cast<int64_t>(ubSize_) - static_cast<int64_t>(indexedDimNum_) * INDICES_SIZE) /
                          ubBlockSize * ubBlockSize / static_cast<int64_t>(inputDtypeSize_) / BUFFER_NUM;
    needCoreNum_ = tailBlockFactor;
    if (blockFactor > 0) {
        needCoreNum_ = static_cast<int64_t>(coreNum_);
    }

    simdTilingData_->needCoreNum = needCoreNum_;
    simdTilingData_->perCoreElements = blockFactor;
    simdTilingData_->lastCoreElements = tailBlockFactor;
    simdTilingData_->maxElement = ubAvailable;
    simdTilingData_->indiceUbSize = indexedDimNum_ * INDICES_SIZE;
    simdTilingData_->inputDtypeSize = inputDtypeSize_;
    simdTilingData_->indexedDimNum = indexedDimNum_;
    for (int i = 0; i < NUM_EIGHT; i++) {
        simdTilingData_->mergeInputShape[i] = mergeInputShape_[i];
        simdTilingData_->mergeInputIndexed[i] = mergeInputIndexed_[i];
        simdTilingData_->mergeOutputShape[i] = mergeOutputShape_[i];
        simdTilingData_->mergeOutToInput[i] = mergeOutToInput_[i];
        simdTilingData_->indicesToInput[i] = indicesToInput_[i];
    }
    simdTilingData_->mergeInputShapeDim = mergeInputShapeDim_;
    simdTilingData_->mergeOutputShapeDim = mergeOutputShapeDim_;
    simdTilingData_->isZeroOneZero = isZeroOneZero_;
    simdTilingData_->indexSize = indexSize_;
}

bool IndexTilingSimd::IsIndexContinue()
{
    const int64_t* maskData = maskTensor_ != nullptr ? maskTensor_->GetData<int64_t>() : nullptr;
    if (maskData == nullptr) {
        return false;
    }
    int32_t firstIndexedDim = -1;
    int32_t lastIndexedDim = -1;
    for (int32_t dim = 0; dim < static_cast<int32_t>(maskShape_.GetDim(0)); dim++) {
        if (maskData[dim] == 1) {
            if (firstIndexedDim == -1) {
                firstIndexedDim = dim;
            }
            lastIndexedDim = dim;
        }
    }
    if (firstIndexedDim < 0) {
        return true;
    }
    for (int32_t dim = firstIndexedDim; dim <= lastIndexedDim; dim++) {
        if (maskData[dim] == 0) {
            return false;
        }
    }
    return true;
}

/**
 * 合轴是对输入轴和输出轴进行合轴，要使用输出索引通过除法获取每个轴上的偏移，然后针对indices轴的偏移计算indices的值，与非indices轴偏移相加最终得到搬运位置。
 * marge axis
 * indices: [gather_size]
 * x:       [..., no_indices, indices, inner_size]
 * 判断indices是否连续，连续如下：
 * out:     [other_size, gather_size, inner_size]
 * 不连续，则：out:     [gather_size, ..., other_size, ..., inner_size]
 */
ge::graphStatus IndexTilingSimd::MergeOutputAxis()
{
    const int64_t* maskData = maskTensor_ != nullptr ? maskTensor_->GetData<int64_t>() : nullptr;
    OP_CHECK_NULL_WITH_CONTEXT(context_, maskData);
    bool isIndexContinue = IsIndexContinue();
    uint32_t indicesToInputDim = 0;
    const bool leadingIndexed = maskShape_.GetDim(0) > 0 && maskData[0] != 0;
    if ((isIndexContinue && leadingIndexed) || !isIndexContinue) {
        mergeOutputShape_[0] = indexSize_;
        uint32_t mergeOutDim = 1;
        for (uint32_t idx = 0; idx < mergeInputShapeDim_; idx++) {
            if (mergeInputIndexed_[idx] != static_cast<uint32_t>(NUM_ONE)) {
                mergeOutputShape_[mergeOutDim] = mergeInputShape_[idx];
                mergeOutToInput_[mergeOutDim++] = static_cast<int32_t>(idx);
            } else {
                indicesToInput_[indicesToInputDim++] = static_cast<int32_t>(idx);
            }
        }
        mergeOutputShapeDim_ = mergeOutDim;
    } else {
        mergeOutputShape_[0] = mergeInputShape_[0];
        mergeOutToInput_[0] = NUM_ZERO;
        mergeOutputShape_[1] = indexSize_;
        for (uint32_t idx = 0; idx < mergeInputShapeDim_; idx++) {
            if (mergeInputIndexed_[idx] == static_cast<uint32_t>(NUM_ONE)) {
                indicesToInput_[indicesToInputDim++] = static_cast<int32_t>(idx);
            }
        }
        mergeOutputShape_[NUM_TWO] = mergeInputShape_[static_cast<int32_t>(mergeInputShapeDim_) - 1];
        mergeOutToInput_[NUM_TWO] = static_cast<int32_t>(mergeInputShapeDim_ - 1);
        mergeOutputShapeDim_ = MERGE_OUTPUT_SHAPE_DIM;
        isZeroOneZero_ = 1;
    }

    uint64_t curShapeSum = 1;
    for (int32_t idx = static_cast<int32_t>(mergeOutputShapeDim_) - 2; idx > 0; idx--) {
        curShapeSum *= mergeOutputShape_[idx];
        mergeOutputShape_[idx] = curShapeSum;
    }
    return ge::GRAPH_SUCCESS;
}

bool IndexTilingSimd::IsMultiTileGather() const
{
    return fastMode_ == kModeWideGather || fastMode_ == kModeBatchGather;
}

ge::graphStatus IndexTilingSimd::CalcFastTiling()
{
    auto data = context_->GetTilingData<IndexFastTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, data);
    data->mode = fastMode_;
    data->extent = mergeInputShape_[0];
    data->width = indexedDimNum_ == 2 ? mergeInputShape_[1] : 0;
    data->rowBytes = fastRowBytes_;
    data->rows = indexSize_;
    data->slices = 1;
    data->tilesPerRow = 0;
    data->tileBytes = IsMultiTileGather() ? GATHER_TILE_BYTES : 0;
    if (fastMode_ == kModePointGather) {
        needCoreNum_ = std::min(coreNum_, (indexSize_ + kPointThreads - 1) / kPointThreads);
    } else if (fastMode_ == kModeBatchGather) {
        needCoreNum_ = coreNum_;
    } else if (fastMode_ == kModeWideGather) {
        data->tilesPerRow = 1 + (fastRowBytes_ - 1) / data->tileBytes;
        const uint64_t cores = std::min<uint64_t>(WIDE_GATHER_MAX_CORES, coreNum_);
        needCoreNum_ = std::min(cores, indexSize_ * data->tilesPerRow);
    } else {
        // Keep a short gather to one DMA wave, with a small group of rows on each core.
        const uint64_t minCores = fastRowBytes_ * static_cast<int64_t>(indexSize_) <= ROW_GATHER_SMALL_TOTAL_BYTES ?
                                      ROW_GATHER_SMALL_MIN_CORES :
                                      ROW_GATHER_LARGE_MIN_CORES;
        const uint64_t desired = std::max(minCores, (indexSize_ + GATHER_ROWS_PER_CORE - 1) / GATHER_ROWS_PER_CORE);
        needCoreNum_ = std::min({desired, coreNum_, indexSize_});
        if (indexSize_ <= ROW_GATHER_SPLIT_MAX_ROWS && fastRowBytes_ > BATCH_MAX_ROW_BYTES &&
            fastRowBytes_ % ROW_GATHER_SPLIT_ALIGN_BYTES == 0) {
            data->slices = ROW_GATHER_SPLIT_SLICES;
            needCoreNum_ = indexSize_ * data->slices;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IndexTilingSimd::DoOpTiling()
{
    if (fastMode_ != 0) {
        return CalcFastTiling();
    }

    // 获取 tiling 数据
    simdTilingData_ = context_->GetTilingData<IndexSimdTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, simdTilingData_);
    OP_CHECK_IF(memset_s(simdTilingData_, sizeof(IndexSimdTilingData), 0, sizeof(IndexSimdTilingData)) != EOK,
                OP_LOGE(context_->GetNodeName(), "set tiling data error"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(MergeOutputAxis() != ge::GRAPH_SUCCESS, OP_LOGE(context_->GetNodeName(), "Merge axis error!"),
                return ge::GRAPH_FAILED);
    CalcSimdTiling();
    return ge::GRAPH_SUCCESS;
}

uint64_t IndexTilingSimd::GetTilingKey() const
{
    const uint32_t elementBytes = fastMode_ == kModePointGather ? inputDtypeSize_ : 0;
    const bool multiTile = IsMultiTileGather();
    return GET_TPL_TILING_KEY(elementBytes, 0, fastMode_ != 0, 1, 0, 0, multiTile, 0);
}

ge::graphStatus IndexTilingSimd::PostTiling()
{
    context_->SetBlockDim(needCoreNum_);
    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetRawTilingData());
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(Index, IndexTilingSimd, 20);
} // namespace optiling
