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
 * \file sparse_softmax_cross_entropy_with_logits_infershape.cpp
 * \brief
 */
#include <string>
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "util/shape_util.h"
#include "util/math_util.h"
#include "error_util.h"

using namespace ge;
constexpr uint64_t INPUT_FEATURES_IDX = 0;
constexpr uint64_t INPUT_LABLES_IDX = 1;
constexpr uint64_t OUTPUT_LOSS_IDX = 0;
constexpr uint64_t OUTPUT_BACKPROP_IDX = 1;
constexpr uint32_t DIM_0 = 0;
constexpr uint32_t DIM_1 = 1;
constexpr uint32_t DIM_NUM_1 = 1;
constexpr uint32_t DIM_NUM_2 = 2;

namespace ops {
static graphStatus InferShape4SparseSoftmaxCrossEntropyWithLogits(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin to do InferShape4SparseSoftmaxCrossEntropyWithLogits.");
    const gert::Shape* featuresShape = context->GetInputShape(INPUT_FEATURES_IDX);
    OP_CHECK_NULL_WITH_INVALID_INPUT(context, featuresShape, "features");
    const gert::Shape* labelsShape = context->GetInputShape(INPUT_LABLES_IDX);
    OP_CHECK_NULL_WITH_INVALID_INPUT(context, labelsShape, "labels");

    gert::Shape* lossShape = context->GetOutputShape(OUTPUT_LOSS_IDX);
    OP_CHECK_NULL_WITH_INVALID_INPUT(context, lossShape, "loss");
    gert::Shape* backpropShape = context->GetOutputShape(OUTPUT_BACKPROP_IDX);
    OP_CHECK_NULL_WITH_INVALID_INPUT(context, backpropShape, "backprop");

    if (!Ops::Base::IsUnknownRank(*featuresShape) && featuresShape->GetDimNum() < DIM_NUM_2) {
        std::string dimMsg = std::to_string(featuresShape->GetDimNum());
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "features", dimMsg.c_str(),
                                                 "The shape dim of input features must be at least 2 [N, C]");
        return ge::GRAPH_FAILED;
    }
    if (!Ops::Base::IsUnknownRank(*featuresShape) && !Ops::Base::IsUnknownRank(*labelsShape)) {
        if (labelsShape->GetDimNum() != (featuresShape->GetDimNum() - 1)) {
            std::string dimNumMsg = std::to_string(labelsShape->GetDimNum()) + " and " +
                                    std::to_string(featuresShape->GetDimNum());
            OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                context->GetNodeName(), "labels and features", dimNumMsg.c_str(),
                "The shape dim of input labels must be one less than that of input features");
            return ge::GRAPH_FAILED;
        }

        for (uint32_t i = 0; i < featuresShape->GetDimNum() - 1; i++) {
            if (featuresShape->GetDim(i) != UNKNOWN_DIM && labelsShape->GetDim(i) != UNKNOWN_DIM &&
                featuresShape->GetDim(i) != labelsShape->GetDim(i)) {
                std::string shapeMsg = Ops::Base::ToString(*labelsShape) + " and " +
                                       Ops::Base::ToString(*featuresShape);
                std::string reasonMsg = "The shape of input labels must equal the shape of input features except "
                                        "for the last dim, mismatch at dim " +
                                        std::to_string(i) + ": " + std::to_string(labelsShape->GetDim(i)) + " vs " +
                                        std::to_string(featuresShape->GetDim(i));
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "labels and features", shapeMsg.c_str(),
                                                       reasonMsg.c_str());
                return ge::GRAPH_FAILED;
            }
        }
    }
    *lossShape = *labelsShape;
    *backpropShape = *featuresShape;
    OP_LOGD(context, "InferShapeForSparseSoftmaxCrossEntropyWithLogits End.");
    return ge::GRAPH_SUCCESS;
}

static graphStatus InferDataTypeForSparseSoftmaxCrossEntropyWithLogits(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "InferDataTypeForSparseSoftmaxCrossEntropyWithLogits Begin.");
    context->SetOutputDataType(OUTPUT_LOSS_IDX, context->GetInputDataType(INPUT_FEATURES_IDX));
    context->SetOutputDataType(OUTPUT_BACKPROP_IDX, context->GetInputDataType(INPUT_FEATURES_IDX));
    OP_LOGD(context, "InferDataTypeForSparseSoftmaxCrossEntropyWithLogits End.");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SparseSoftmaxCrossEntropyWithLogits)
    .InferShape(InferShape4SparseSoftmaxCrossEntropyWithLogits)
    .InferDataType(InferDataTypeForSparseSoftmaxCrossEntropyWithLogits);
} // namespace ops
