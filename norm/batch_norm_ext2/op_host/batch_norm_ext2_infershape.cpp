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
 * \file batch_norm_ext2_infershape.cpp
 * \brief
 */
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "op_api/runtime2_util_nn.h"
#include "util/shape_util.h"

#include <string>

using namespace ge;
namespace ops {
static constexpr int64_t X_INPUT_IDX = 0;
static constexpr int64_t SCALE_INPUT_IDX = 1;
static constexpr int64_t OFFSET_INPUT_IDX = 2;
static constexpr int64_t MEAN_INPUT_IDX = 3;
static constexpr int64_t VARIANCE_INPUT_IDX = 4;
static constexpr int64_t Y_OUTPUT_IDX = 0;
static constexpr int64_t MEAN_OUTPUT_IDX = 1;
static constexpr int64_t VARIANCE_OUTPUT_IDX = 2;
static constexpr int64_t RESERVE_SPACE_1_OUTPUT_IDX = 3;
static constexpr int64_t RESERVE_SPACE_2_OUTPUT_IDX = 4;
// def 属性顺序: epsilon(0) / data_format(1) / is_training(2)
static constexpr int64_t IS_TRAINING_ATTR_IDX = 2;

// 空张量判定: 任一维为 0 即视作空张量。未知维(-1)与未知秩(-2)不参与该判定。
static bool HasZeroDim(const gert::Shape* shape)
{
    if (shape == nullptr) {
        return false;
    }
    for (size_t i = 0; i < shape->GetDimNum(); ++i) {
        if (shape->GetDim(i) == 0) {
            return true;
        }
    }
    return false;
}

static ge::graphStatus BatchNormExt2InferShape(gert::InferShapeContext* context)
{
    // 训练模式下 input_mean/input_variance 必须为空,传入即报错。
    // 校验放 infershape(形状/参数校验层),tiling 不重复拦截。
    const gert::Shape* meanInShape = context->GetOptionalInputShape(MEAN_INPUT_IDX);
    const gert::Shape* varianceInShape = context->GetOptionalInputShape(VARIANCE_INPUT_IDX);
    bool isTraining = true; // def 默认 true
    if (context->GetAttrs() != nullptr) {
        const bool* isTrainingPtr = context->GetAttrs()->GetBool(IS_TRAINING_ATTR_IDX);
        if (isTrainingPtr != nullptr) {
            isTraining = *isTrainingPtr;
        }
    }
    if (isTraining && (meanInShape != nullptr || varianceInShape != nullptr)) {
        const std::string actualValues = std::string(meanInShape != nullptr ? "provided" : "none") + ", " +
                                         std::string(varianceInShape != nullptr ? "provided" : "none");
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(context->GetNodeName(), "input_mean, input_variance",
                                               actualValues.c_str(),
                                               "both must be omitted in training mode; only the inference mode "
                                               "accepts them");
        return GRAPH_FAILED;
    }

    const gert::Shape* xShape = context->GetInputShape(X_INPUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    const gert::Shape* scaleShape = context->GetInputShape(SCALE_INPUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, scaleShape);
    gert::Shape* yShape = context->GetOutputShape(Y_OUTPUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    gert::Shape* meanShape = context->GetOutputShape(MEAN_OUTPUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, meanShape);
    gert::Shape* varianceShape = context->GetOutputShape(VARIANCE_OUTPUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, varianceShape);
    gert::Shape* reserveSpace1Shape = context->GetOutputShape(RESERVE_SPACE_1_OUTPUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, reserveSpace1Shape);
    gert::Shape* reserveSpace2Shape = context->GetOutputShape(RESERVE_SPACE_2_OUTPUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, reserveSpace2Shape);

    // 空张量校验: README 声明不支持空张量。x 任一维为 0、1D 参数长度为 0 均拒绝。
    // 未知维(-1)/未知秩(-2)不参与该判定（未知秩在下方早退）。
    if (HasZeroDim(xShape)) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(context->GetNodeName(), "input_x", Ops::Base::ToString(*xShape).c_str(),
                                               "empty tensors are not supported; every dim of input_x must be greater "
                                               "than 0");
        return GRAPH_FAILED;
    }
    const gert::Shape* offsetShape = context->GetInputShape(OFFSET_INPUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, offsetShape);
    // 逐参数定位空张量, 一次故障只上报一个参数名
    const char* const paramNames[] = {"input_scale", "input_offset", "input_mean", "input_variance"};
    const gert::Shape* const paramShapes[] = {scaleShape, offsetShape, meanInShape, varianceInShape};
    for (size_t i = 0; i < sizeof(paramShapes) / sizeof(paramShapes[0]); ++i) {
        if (HasZeroDim(paramShapes[i])) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(context->GetNodeName(), paramNames[i],
                                                   Ops::Base::ToString(*paramShapes[i]).c_str(),
                                                   "empty tensors are not supported; every dim must be greater than 0");
            return GRAPH_FAILED;
        }
    }

    // 动态 rank(-2):输出 shape 随输入传递未知 rank,避免把 -2 标记值推成非法形状
    if (Ops::Base::IsUnknownRank(*xShape)) {
        Ops::Base::SetUnknownRank(*yShape);
        Ops::Base::SetUnknownRank(*meanShape);
        Ops::Base::SetUnknownRank(*varianceShape);
        Ops::Base::SetUnknownRank(*reserveSpace1Shape);
        Ops::Base::SetUnknownRank(*reserveSpace2Shape);
        return GRAPH_SUCCESS;
    }
    if (Ops::Base::IsUnknownRank(*scaleShape)) {
        Ops::Base::SetUnknownRank(*meanShape);
        Ops::Base::SetUnknownRank(*varianceShape);
        Ops::Base::SetUnknownRank(*reserveSpace1Shape);
        Ops::Base::SetUnknownRank(*reserveSpace2Shape);
    }

    *yShape = *xShape;
    *meanShape = *scaleShape;
    *varianceShape = *scaleShape;
    *reserveSpace1Shape = *scaleShape;
    *reserveSpace2Shape = *scaleShape;

    return GRAPH_SUCCESS;
}

static ge::graphStatus BatchNormExt2InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    const ge::DataType xDtype = context->GetInputDataType(X_INPUT_IDX);
    context->SetOutputDataType(Y_OUTPUT_IDX, xDtype);
    context->SetOutputDataType(MEAN_OUTPUT_IDX, ge::DT_FLOAT);
    context->SetOutputDataType(VARIANCE_OUTPUT_IDX, ge::DT_FLOAT);
    context->SetOutputDataType(RESERVE_SPACE_1_OUTPUT_IDX, ge::DT_FLOAT);
    context->SetOutputDataType(RESERVE_SPACE_2_OUTPUT_IDX, ge::DT_FLOAT);

    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(BatchNormExt2).InferShape(BatchNormExt2InferShape).InferDataType(BatchNormExt2InferDataType);
} // namespace ops
