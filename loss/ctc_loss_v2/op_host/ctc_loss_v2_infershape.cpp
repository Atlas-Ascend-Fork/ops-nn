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
 * \file ctc_loss_v2_infershape.cpp
 * \brief
 */
#include "log/log.h"
#include "error_util.h"
#include "util/shape_util.h"
#include "register/op_impl_registry.h"
#include "op_api/op_util.h"

namespace {
constexpr char OP_NAME[] = "CTCLossV2";
constexpr int64_t LOG_ALPHA_LEN = 3;
constexpr int64_t STEP_INFO_IDX = 1;
constexpr int64_t LABEL_INFO_IDX = 2;
constexpr int64_t LABEL_COE = 2;
constexpr int64_t NUM_ALIGN = 8;
constexpr int64_t NEG_LOG_LIKELIHOOD_IDX = 0;
constexpr int64_t LOG_ALPHA_IDX = 1;
constexpr int64_t INPUT_TARGETS_IDX = 1;
constexpr int64_t INPUT_LENGTHS_IDX = 2;
constexpr int64_t TARGET_LENGTHS_IDX = 3;
constexpr int64_t EXPECTED_LOG_PROBS_DIM_NUM = 3;
constexpr int64_t EXPECTED_TARGETS_DIM_NUM_1D = 1;
constexpr int64_t EXPECTED_TARGETS_DIM_NUM_2D = 2;
} // namespace
using namespace ge;
namespace ops {
template <typename T>
static void GetMaxValueAndSumFromTensor(const T* value, const int64_t batchSize, int64_t& maxLength,
                                        int64_t& targetLengthsSum)
{
    for (int64_t i = 0; i < batchSize; i++) {
        T currentValue = value[i];
        maxLength = maxLength > currentValue ? maxLength : currentValue;
        targetLengthsSum = targetLengthsSum + currentValue;
    }
}

static void GetMaxTargetLengths(const gert::Tensor* targetLengthsTensor, const int64_t batchSize, int64_t& maxLength,
                                int64_t& targetLengthsSum)
{
    if (targetLengthsTensor->GetDataType() == ge::DT_INT32) {
        const int32_t* value = targetLengthsTensor->GetData<int32_t>();
        GetMaxValueAndSumFromTensor<int32_t>(value, batchSize, maxLength, targetLengthsSum);
    } else {
        const int64_t* value = targetLengthsTensor->GetData<int64_t>();
        GetMaxValueAndSumFromTensor<int64_t>(value, batchSize, maxLength, targetLengthsSum);
    }
}

static ge::graphStatus CheckTensorAndBlankValid(const gert::InferShapeContext* context,
                                                const gert::Shape* logProbsShape)
{
    const char* nodeName = context->GetNodeName() != nullptr ? context->GetNodeName() : OP_NAME;
    int64_t logProbsDimNum = logProbsShape->GetDimNum();
    if (logProbsDimNum != EXPECTED_LOG_PROBS_DIM_NUM) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(nodeName, "log_probs", std::to_string(logProbsDimNum).c_str(), "3");
        return ge::GRAPH_FAILED;
    }
    int64_t const symbolSet = logProbsShape->GetDim(2); // symbol set size info
    OP_CHECK_IF(symbolSet == 0,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(nodeName, "log_probs", Shape2String(*logProbsShape).c_str(),
                                                      "dim 2 of log_probs (symbol set size) cannot be 0"),
                return GRAPH_FAILED);
    auto const targetsShape = context->GetInputShape(INPUT_TARGETS_IDX);
    OP_CHECK_IF(targetsShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "targets"), return ge::GRAPH_FAILED);
    int64_t targetsDimNum = targetsShape->GetDimNum();
    if ((targetsDimNum != EXPECTED_TARGETS_DIM_NUM_1D) && (targetsDimNum != EXPECTED_TARGETS_DIM_NUM_2D)) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(nodeName, "targets", std::to_string(targetsDimNum).c_str(),
                                                 "the dim num of targets should be 1 or 2");
        return ge::GRAPH_FAILED;
    }

    auto const attrs = context->GetAttrs();
    const int64_t* blank = attrs->GetAttrPointer<int64_t>(0);
    OP_CHECK_IF(blank == nullptr, OP_LOGE_WITH_INVALID_ATTR(nodeName, "blank", "empty", "not empty"),
                return ge::GRAPH_FAILED);
    if (*blank < 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(nodeName, "blank", std::to_string(*blank).c_str(),
                                              "blank must be greater than or equal to 0");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckTarget(const gert::InferShapeContext* context, int64_t targetLengthsSum)
{
    const char* nodeName = context->GetNodeName() != nullptr ? context->GetNodeName() : OP_NAME;
    auto const targetsShape = context->GetInputShape(INPUT_TARGETS_IDX);
    if ((targetsShape->GetDimNum() == 1) && (targetsShape->GetShapeSize() != targetLengthsSum) &&
        (targetsShape->GetShapeSize() >= 0)) {
        std::string const reason = "the size of 1-D targets must equal the sum of target_lengths values, which is " +
                                   std::to_string(targetLengthsSum);
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(nodeName, "targets, target_lengths", Shape2String(*targetsShape).c_str(),
                                               reason.c_str());
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckLengthsShape(const gert::InferShapeContext* context, int64_t batchSize)
{
    const char* nodeName = context->GetNodeName() != nullptr ? context->GetNodeName() : OP_NAME;
    auto const inputLengthsShape = context->GetInputShape(INPUT_LENGTHS_IDX);
    OP_CHECK_IF(inputLengthsShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "input_lengths"),
                return ge::GRAPH_FAILED);
    auto const targetLengthsShape = context->GetInputShape(TARGET_LENGTHS_IDX);
    OP_CHECK_IF(targetLengthsShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "target_lengths"),
                return ge::GRAPH_FAILED);

    // Check input_lengths: must be 1-D with first dimension equal to batchSize
    if (!Ops::Base::IsUnknownRank(*inputLengthsShape)) {
        if (inputLengthsShape->GetDimNum() != 1) {
            OP_LOGE_FOR_INVALID_SHAPEDIM(nodeName, "input_lengths",
                                         std::to_string(inputLengthsShape->GetDimNum()).c_str(), "1");
            return ge::GRAPH_FAILED;
        }
        int64_t inputLengthsSize = inputLengthsShape->GetDim(0);
        if ((inputLengthsSize >= 0) && (batchSize >= 0) && (inputLengthsSize != batchSize)) {
            std::string const reason = "the first dimension of input_lengths must equal the batch size (dim 1 of "
                                       "log_probs), which is " +
                                       std::to_string(batchSize);
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(nodeName, "input_lengths, log_probs",
                                                   Shape2String(*inputLengthsShape).c_str(), reason.c_str());
            return ge::GRAPH_FAILED;
        }
    }

    // Check target_lengths: must be 1-D with first dimension equal to batchSize
    if (!Ops::Base::IsUnknownRank(*targetLengthsShape)) {
        if (targetLengthsShape->GetDimNum() != 1) {
            OP_LOGE_FOR_INVALID_SHAPEDIM(nodeName, "target_lengths",
                                         std::to_string(targetLengthsShape->GetDimNum()).c_str(), "1");
            return ge::GRAPH_FAILED;
        }
        int64_t targetLengthsSize = targetLengthsShape->GetDim(0);
        if ((targetLengthsSize >= 0) && (batchSize >= 0) && (targetLengthsSize != batchSize)) {
            std::string const reason = "the first dimension of target_lengths must equal the batch size (dim 1 of "
                                       "log_probs), which is " +
                                       std::to_string(batchSize);
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(nodeName, "target_lengths, log_probs",
                                                   Shape2String(*targetLengthsShape).c_str(), reason.c_str());
            return ge::GRAPH_FAILED;
        }
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CTCLossV2InferShapeFunc(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "CTCLossV2InferShape run.");
    const char* nodeName = context->GetNodeName() != nullptr ? context->GetNodeName() : OP_NAME;
    auto const logProbsShape = context->GetInputShape(0);
    OP_CHECK_IF(logProbsShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "log_probs"), return ge::GRAPH_FAILED);

    auto negLossShape = context->GetOutputShape(0);
    OP_CHECK_IF(negLossShape == nullptr,
                OP_LOGE_WITHOUT_REPORT(nodeName, "failed to get the output shape of neg_log_likelihood from the infer "
                                                 "shape context"),
                return ge::GRAPH_FAILED);
    auto logAlphaShape = context->GetOutputShape(1);
    OP_CHECK_IF(logAlphaShape == nullptr,
                OP_LOGE_WITHOUT_REPORT(nodeName, "failed to get the output shape of log_alpha from the infer shape "
                                                 "context"),
                return ge::GRAPH_FAILED);

    if (Ops::Base::IsUnknownRank(*logProbsShape)) {
        OP_LOGD(context->GetNodeName(), "log_probs shape is UnknownRank, set neg_loss and log_alpha shape to -2");
        Ops::Base::SetUnknownRank(*negLossShape);
        Ops::Base::SetUnknownRank(*logAlphaShape);
        return ge::GRAPH_SUCCESS;
    }

    if (CheckTensorAndBlankValid(context, logProbsShape) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    int64_t const timeStep = logProbsShape->GetDim(0);  // time step size info
    int64_t const batchSize = logProbsShape->GetDim(1); // batch size size info
    // Validate lengths tensors before reading their data
    if (CheckLengthsShape(context, batchSize) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    negLossShape->SetDimNum(1);
    negLossShape->SetDim(0, batchSize);
    OP_LOGD(context->GetNodeName(), "negLossShape: %s.", Shape2String(*negLossShape).c_str());

    logAlphaShape->SetDimNum(LOG_ALPHA_LEN);
    auto targetLengthsTensor = context->GetInputTensor(TARGET_LENGTHS_IDX);
    OP_CHECK_IF(targetLengthsTensor == nullptr, OP_LOGE_WITH_INVALID_INPUT(nodeName, "target_lengths"),
                return ge::GRAPH_FAILED);

    if (Ops::Nn::IsConstTensor(targetLengthsTensor)) {
        logAlphaShape->SetDim(0, batchSize);
        logAlphaShape->SetDim(STEP_INFO_IDX, timeStep);
        int64_t labelLen = -1;
        int64_t targetLengthsSum = 0;
        GetMaxTargetLengths(targetLengthsTensor, batchSize, labelLen, targetLengthsSum);

        if (CheckTarget(context, targetLengthsSum) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }

        int64_t alphaTailSizeAlign = (labelLen * LABEL_COE + 1 + NUM_ALIGN - 1) / NUM_ALIGN * NUM_ALIGN;
        alphaTailSizeAlign = labelLen < 0 ? -1 : alphaTailSizeAlign;
        logAlphaShape->SetDim(LABEL_INFO_IDX, alphaTailSizeAlign);
        OP_LOGD(context->GetNodeName(), "logAlphaShape: %s.", Shape2String(*logAlphaShape).c_str());
        return ge::GRAPH_SUCCESS;
    } else {
        OP_LOGD(context->GetNodeName(), "target_lengths is not ConstTensor, set log_alpha shape to -1");
        logAlphaShape->SetDim(0, -1);
        logAlphaShape->SetDim(STEP_INFO_IDX, -1);
        logAlphaShape->SetDim(LABEL_INFO_IDX, -1);
        return ge::GRAPH_SUCCESS;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CTCLossV2InferDataTypeFunc(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "CTCLossV2InferDataTypeFunc begin");
    auto inputDtype = context->GetInputDataType(0);
    OP_LOGD(context->GetNodeName(), "log_probs dtype: %s", Ops::Base::ToString(inputDtype).c_str());
    context->SetOutputDataType(NEG_LOG_LIKELIHOOD_IDX, inputDtype);
    context->SetOutputDataType(LOG_ALPHA_IDX, inputDtype);
    OP_LOGD(context->GetNodeName(), "neg_log_likelihood dtype: %s",
            Ops::Base::ToString(context->GetOutputDataType(NEG_LOG_LIKELIHOOD_IDX)).c_str());
    OP_LOGD(context->GetNodeName(), "log_alpha dtype: %s",
            Ops::Base::ToString(context->GetOutputDataType(LOG_ALPHA_IDX)).c_str());
    OP_LOGD(context->GetNodeName(), "CTCLossV2InferDataTypeFunc end");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(CTCLossV2)
    .InferShape(CTCLossV2InferShapeFunc)
    .InferDataType(CTCLossV2InferDataTypeFunc)
    .InputsDataDependency({INPUT_LENGTHS_IDX, TARGET_LENGTHS_IDX});
} // namespace ops
