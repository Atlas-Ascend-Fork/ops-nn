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
 * \file repeat_interleave_tiling_base.cpp
 * \brief
 */

#include "repeat_interleave_tiling_base.h"
#include "repeat_interleave_tiling_arch35.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"

#include <algorithm>

namespace optiling {
static constexpr uint32_t INDEX_X_INPUT = 0;
static constexpr uint32_t INDEX_REPEATS_INPUT = 1;
static constexpr uint32_t AXIS_DEFAULT_VALUE = 1000;
static constexpr int64_t CUMSUM_COMPUTE_THRESHOLD = 16384; // repeats字节数小于16K时，单核算前缀和
static constexpr int64_t INT32_MAX_LIM = 2147483647;
static constexpr int64_t DOUBLE = 2;
static const std::set<ge::DataType> SUPPORTED_DTYPE = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_UINT8, ge::DT_INT8,
                                                       ge::DT_BOOL,  ge::DT_BF16,    ge::DT_INT16, ge::DT_UINT16,
                                                       ge::DT_INT32, ge::DT_UINT32,  ge::DT_INT64, ge::DT_UINT64};

bool RepeatInterleaveBaseTiling::IsCapable() { return true; }
ge::graphStatus RepeatInterleaveBaseTiling::GetPlatformInfo()
{
    auto compileInfo = reinterpret_cast<const RepeatInterleaveCompileInfo*>(context_->GetCompileInfo());
    OP_CHECK_IF(compileInfo == nullptr, OP_LOGE(context_, "Missing compile information"), return ge::GRAPH_FAILED);
    totalCoreNum_ = compileInfo->coreNumAscendc;
    ubSize_ = compileInfo->ubSizeAscendc;
    return ge::GRAPH_SUCCESS;
}

int64_t RepeatInterleaveBaseTiling::MergeDimExceptAxis(const gert::Shape& input, int64_t axis)
{
    int64_t result = 1;
    for (int64_t i = 0; i < static_cast<int64_t>(input.GetDimNum()); i++) {
        if (i != axis) {
            result *= input.GetDim(i);
        }
    }
    return result;
}

ge::graphStatus RepeatInterleaveBaseTiling::CheckDtype()
{
    auto outputYPtr = context_->GetOutputDesc(0);
    OP_CHECK_IF(outputYPtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(Ops::Base::GetOpInfo(context_), "output y"),
                return ge::GRAPH_FAILED);
    auto yDtype = outputYPtr->GetDataType();

    if (!IsSupportDtype(SUPPORTED_DTYPE, inputDtype_)) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            context_->GetNodeName(), "x", std::to_string(static_cast<int32_t>(inputDtype_)).c_str(),
            "the dtype only supports float, float16, bfloat16, int8, int16, int32, int64, uint8, uint16, uint32, "
            "uint64, bool currently");
        return ge::GRAPH_FAILED;
    }

    if (inputDtype_ != yDtype) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            context_->GetNodeName(), "x, y",
            (std::to_string(static_cast<int32_t>(inputDtype_)) + ", " + std::to_string(static_cast<int32_t>(yDtype)))
                .c_str(),
            "x and y must have the same dtype");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RepeatInterleaveBaseTiling::CheckShape()
{
    int64_t inputDimMerge = MergeDimExceptAxis(inputShape_, axis_);
    int64_t outputDimMerge = MergeDimExceptAxis(yShape_, axis_);

    if ((!isDefaultAxis_) && (axis_ < 0 || axis_ >= static_cast<int64_t>(inputShape_.GetDimNum()))) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context_->GetNodeName(), "axis", std::to_string(axis_).c_str(),
            ("axis must be in [0, " + std::to_string(inputShape_.GetDimNum()) + ")").c_str());
        return ge::GRAPH_FAILED;
    }

    if (inputShape_.GetDim(axis_) == 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "Dimension value of input x at axis", "0",
                                              "the input x shape of axis dim must be nonzero");
        return ge::GRAPH_FAILED;
    }

    if (inputShape_.GetShapeSize() <= 0) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context_->GetNodeName(), "x",
                                                  std::to_string(inputShape_.GetShapeSize()).c_str(),
                                                  "shapeSize of x must be greater than 0");
        return ge::GRAPH_FAILED;
    }

    if (repeatShape_.GetDimNum() > 1) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "repeats",
                                                 std::to_string(repeatShape_.GetDimNum()).c_str(),
                                                 "the input repeats should be 1D tensor or a scalar");
        return ge::GRAPH_FAILED;
    }

    if (repeatShape_.GetShapeSize() <= 0) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context_->GetNodeName(), "repeats",
                                                  std::to_string(repeatShape_.GetShapeSize()).c_str(),
                                                  "shapeSize of repeats must be greater than 0");
        return ge::GRAPH_FAILED;
    }

    if ((repeatShape_.GetDimNum() != 0 && repeatShape_.GetDim(0) != 1) &&
        (repeatShape_.GetDim(0) != inputShape_.GetDim(axis_))) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            context_->GetNodeName(), "repeats, x",
            (Ops::Base::ToString(repeatShape_) + ", " + Ops::Base::ToString(inputShape_)).c_str(),
            ("repeats must have length 1 or match the size of x on axis " + std::to_string(axis_)).c_str());
        return ge::GRAPH_FAILED;
    }

    if ((!isDefaultAxis_) && (inputShape_.GetDimNum() != yShape_.GetDimNum())) {
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            context_->GetNodeName(), "x, y",
            (std::to_string(inputShape_.GetDimNum()) + ", " + std::to_string(yShape_.GetDimNum())).c_str(),
            "the input dim and output dim should be the same when axis isn't none");
        return ge::GRAPH_FAILED;
    }

    if ((!isDefaultAxis_) && (inputDimMerge != outputDimMerge)) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            context_->GetNodeName(), "x, y",
            (Ops::Base::ToString(inputShape_) + ", " + Ops::Base::ToString(yShape_)).c_str(),
            ("x and y must have equal element counts outside axis " + std::to_string(axis_)).c_str());
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RepeatInterleaveBaseTiling::NormalizeDefaultAxis()
{
    isDefaultAxis_ = true;
    axis_ = rank_ - 1;
    if (yShape_.GetDimNum() != 1) {
        // Preserve callers that already expanded the last dimension for a scalar repeat.
        OP_CHECK_IF(rank_ == 0 || yShape_.GetDimNum() != inputShape_.GetDimNum(),
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "y",
                                                             std::to_string(yShape_.GetDimNum()).c_str(),
                                                             "Expected a flat output or the expanded input rank"),
                    return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    }

    const int64_t total = inputShape_.GetShapeSize();
    OP_CHECK_IF(total <= 0,
                OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context_->GetNodeName(), "x", std::to_string(total).c_str(),
                                                          "The flattened input length must be positive"),
                return ge::GRAPH_FAILED);
    if (isView_ && rank_ > 1) {
        OP_CHECK_IF(
            rank_ > REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM,
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "x", std::to_string(rank_).c_str(),
                                                     "The flattened view kernel supports rank up to 4"),
            return ge::GRAPH_FAILED);
        if (repeatShape_.GetShapeSize() == 1) {
            // Keep the original strides. Uniform repetition along the last axis has the same linear order.
            const int64_t copies = yShape_.GetDim(0) / total;
            yShape_ = inputShape_;
            yShape_.SetDim(axis_, inputShape_.GetDim(axis_) * copies);
            return ge::GRAPH_SUCCESS;
        }
        // A flattened vector repeat can use the view kernel only with a single linear stride.
        int64_t stride = 0;
        int64_t inner = 1;
        for (int64_t i = rank_ - 1; i >= 0; --i) {
            if (inputShape_.GetDim(i) == 1) {
                continue;
            }
            if (inner == 1) {
                stride = xStrides_[i];
            } else if (xStrides_[i] / inner != stride || xStrides_[i] % inner != 0) {
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "x",
                                                         "The flattened view must have a uniform stride");
                return ge::GRAPH_FAILED;
            }
            inner *= inputShape_.GetDim(i);
        }
        xStrides_[0] = stride;
    }
    inputShape_.SetDimNum(1);
    inputShape_.SetDim(0, total);
    rank_ = 1;
    axis_ = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RepeatInterleaveBaseTiling::GetShapeAttrsInfo()
{
    auto xShapePtr = context_->GetRequiredInputShape(INDEX_X_INPUT);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShapePtr);

    isView_ = context_->InputIsView(INDEX_X_INPUT);
    auto xStridePtr = context_->GetInputStride(INDEX_X_INPUT);
    auto shapePtr = context_->GetRequiredInputShape(INDEX_X_INPUT);
    if (isView_ && xStridePtr != nullptr && shapePtr != nullptr && xStridePtr->GetDimNum() != 0) {
        inputShape_ = xShapePtr->GetShape();
        rank_ = static_cast<int64_t>(inputShape_.GetDimNum());
        for (int64_t i = 0; i < rank_ && i < REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM; i++) {
            xStrides_[i] = xStridePtr->GetStride(static_cast<size_t>(i));
        }
    } else {
        isView_ = false;
        inputShape_ = xShapePtr->GetStorageShape();
        rank_ = static_cast<int64_t>(inputShape_.GetDimNum());
    }

    auto repeatShapePtr = context_->GetRequiredInputShape(INDEX_REPEATS_INPUT);
    OP_CHECK_IF(repeatShapePtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "repeats"),
                return ge::GRAPH_FAILED);
    repeatShape_ = repeatShapePtr->GetStorageShape();

    auto yShapePtr = context_->GetOutputShape(0);
    OP_CHECK_IF(yShapePtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(Ops::Base::GetOpInfo(context_), "output y"),
                return ge::GRAPH_FAILED);
    yShape_ = yShapePtr->GetStorageShape();

    auto* attrs = context_->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OP_LOGE(context_, "Missing runtime attributes"), return ge::GRAPH_FAILED);

    auto* attrAxis = attrs->GetAttrPointer<int64_t>(0);
    OP_CHECK_IF(attrAxis == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "axis"),
                return ge::GRAPH_FAILED);
    axis_ = *attrAxis;

    if (axis_ == AXIS_DEFAULT_VALUE) {
        if (NormalizeDefaultAxis() != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    } else if (axis_ < 0) {
        axis_ += rank_;
    }

    auto inputXPtr = context_->GetRequiredInputDesc(INDEX_X_INPUT);
    OP_CHECK_IF(inputXPtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "x"),
                return ge::GRAPH_FAILED);
    inputDtype_ = inputXPtr->GetDataType();

    auto repeatsPtr = context_->GetRequiredInputDesc(INDEX_REPEATS_INPUT);
    OP_CHECK_IF(repeatsPtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "repeats"),
                return ge::GRAPH_FAILED);
    repeatDtype_ = repeatsPtr->GetDataType();

    const auto ret = CheckShape();
    return ret == ge::GRAPH_SUCCESS ? CheckDtype() : ret;
}

ge::graphStatus RepeatInterleaveBaseTiling::DoOpTiling() { return ge::GRAPH_SUCCESS; }

ge::graphStatus RepeatInterleaveBaseTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

uint64_t RepeatInterleaveBaseTiling::GetTilingKey() const { return 0; }

ge::graphStatus RepeatInterleaveBaseTiling::GetWorkspaceSize() { return ge::GRAPH_SUCCESS; }

ge::graphStatus RepeatInterleaveBaseTiling::PostTiling() { return ge::GRAPH_SUCCESS; }

void RepeatInterleaveBaseTiling::MergDimForTensor()
{
    int64_t n = 1;
    int64_t cp = 1;
    for (uint32_t i = 0; i < axis_; i++) {
        n *= inputShape_.GetDim(i);
    }

    for (uint32_t i = axis_ + 1; i < inputShape_.GetDimNum(); i++) {
        cp *= inputShape_.GetDim(i);
    }
    mergedDim_[0] = n;
    mergedDim_[1] = inputShape_.GetDim(axis_);
    mergedDim_[REPEAT_INTERLEAVE_MERGED_DIM_LENGTH - 1] = cp;
    return;
}

void RepeatInterleaveBaseTiling::MergDimForScalar()
{
    int64_t n = 1;
    int64_t cp = 1;
    for (uint32_t i = 0; i <= axis_; i++) {
        n *= inputShape_.GetDim(i);
    }
    for (uint32_t i = axis_ + 1; i < inputShape_.GetDimNum(); i++) {
        cp *= inputShape_.GetDim(i);
    }
    mergedDim_[0] = n;
    mergedDim_[1] = 1;
    mergedDim_[REPEAT_INTERLEAVE_MERGED_DIM_LENGTH - 1] = cp;
    return;
}

void RepeatInterleaveBaseTiling::MergDim()
{
    if (repeatShape_.GetDimNum() == 0 || repeatShape_.GetDim(0) == 1) {
        MergDimForScalar();
    } else {
        MergDimForTensor();
    }
    return;
}

void RepeatInterleaveBaseTiling::CumSumTiling()
{
    int64_t availableUbSize = ubSize_;
    auto ubBlock = Ops::Base::GetUbBlockSize(context_);

    totalRepeatSum_ = yShape_.GetDim(axis_);
    if (repeatDtype_ == ge::DT_INT32 && totalRepeatSum_ > INT32_MAX) {
        isCumSumCast_ = true;
    }

    int64_t repeatsShape = repeatShape_.GetDimNum() == 0 ? 1 : repeatShape_.GetDim(0);
    /* repeats小于16K时，只开一个核算前缀和*/
    if (repeatsShape * ge::GetSizeByDataType(repeatDtype_) < CUMSUM_COMPUTE_THRESHOLD) {
        // availableUbSize -= ubBlock;  // 偏移一个block
        cumSumNormalCoreRepeatsCount_ = repeatsShape;
        cumSumCoreNum_ = 1;
        cumSumTailCoreRepeatsCount_ = repeatsShape;
    } else {
        cumSumNormalCoreRepeatsCount_ = Ops::Base::CeilDiv(repeatsShape, totalCoreNum_);
        cumSumCoreNum_ = Ops::Base::CeilDiv(repeatsShape, cumSumNormalCoreRepeatsCount_);
        cumSumTailCoreRepeatsCount_ = repeatsShape - cumSumNormalCoreRepeatsCount_ * (cumSumCoreNum_ - 1);
    }

    if (isCumSumCast_) {
        const int64_t repeatBytes = static_cast<int64_t>(ge::GetSizeByDataType(repeatDtype_));
        const int64_t prefixBytes = static_cast<int64_t>(sizeof(int64_t));
        const int64_t fixedBytes = (DOUBLE + DOUBLE) * static_cast<int64_t>(ubBlock);
        const int64_t perElementBytes = DOUBLE * repeatBytes + DOUBLE * prefixBytes;
        ubFactor_ = std::max<int64_t>(0, (availableUbSize - fixedBytes) / perElementBytes);

        // The cast kernel has two repeat buffers of U and one temporary plus one
        // prefix buffer of V.  Keep each allocation block-aligned when proving
        // that the selected tile fits in the post-reservation UB capacity.
        const auto alignBytes = [ubBlock](int64_t bytes) {
            const int64_t alignment = static_cast<int64_t>(ubBlock);
            return ((bytes + alignment - 1) / alignment) * alignment;
        };
        const int64_t inputBytes = static_cast<int64_t>(ge::GetSizeByDataType(repeatDtype_));
        while (ubFactor_ > 0 && (DOUBLE * alignBytes(ubFactor_ * inputBytes) +
                                     DOUBLE * alignBytes(ubFactor_ * prefixBytes) + fixedBytes >
                                 availableUbSize)) {
            --ubFactor_;
        }
    } else {
        availableUbSize -= DOUBLE * ubBlock; // 放两个元素：0：curCoreSum   1：核内前缀和的第0号位置哨兵0
        ubFactor_ = (availableUbSize - DOUBLE * ubBlock - ubBlock) /
                    ((DOUBLE + 1) * ge::GetSizeByDataType(repeatDtype_));
    }
    cumSumNormalCoreLoops_ = Ops::Base::CeilDiv(cumSumNormalCoreRepeatsCount_, ubFactor_);
    cumSumNormalUbFactors_ = Ops::Base::CeilDiv(cumSumNormalCoreRepeatsCount_, cumSumNormalCoreLoops_);
    cumSumNormalCoreTailUbFactors_ = cumSumNormalCoreRepeatsCount_ -
                                     cumSumNormalUbFactors_ * (cumSumNormalCoreLoops_ - 1);

    cumSumTailCoreLoops_ = Ops::Base::CeilDiv(cumSumTailCoreRepeatsCount_, cumSumNormalUbFactors_);
    cumSumTailCoreTailUbFactors_ = cumSumTailCoreRepeatsCount_ - cumSumNormalUbFactors_ * (cumSumTailCoreLoops_ - 1);
}

void RepeatInterleaveBaseTiling::UseInt64()
{
    if (repeatDtype_ == ge::DataType::DT_INT64 || yShape_.GetShapeSize() > INT32_MAX_LIM) {
        isUseInt64_ = 1;
    }
    return;
}

} // namespace optiling
