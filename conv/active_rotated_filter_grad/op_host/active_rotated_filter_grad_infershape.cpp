/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../active_rotated_filter/op_host/active_rotated_filter_shape.h"

namespace {
const int INPUT_INDEX_Y_GRAD = 0;
const int INPUT_INDEX_INDICES = 1;
const int OUTPUT_INDEX_X_GRAD = 0;
const int IDX_HEIGHT_Y_GRAD = 2;
const int IDX_WIDTH_Y_GRAD = 3;
const int IDX_ORIENTATIONS_INDICES = 0;
const int IDX_HEIGHT_INDICES = 1;
const int IDX_WIDTH_INDICES = 2;
const int IDX_ROTATIONS_INDICES = 3;
const int IDX_ORIENTATIONS_X_GRAD = 2;
const int IDX_HEIGHT_X_GRAD = 3;
const int IDX_WIDTH_X_GRAD = 4;

} // namespace

namespace ops {
static ge::graphStatus InferShape4ActiveRotatedFilterGrad(gert::InferShapeContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    auto const yGradShape = context->GetInputShape(INPUT_INDEX_Y_GRAD);
    OP_CHECK_NULL_WITH_CONTEXT(context, yGradShape);
    auto const indicesShape = context->GetInputShape(INPUT_INDEX_INDICES);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesShape);
    auto xGradShape = context->GetOutputShape(OUTPUT_INDEX_X_GRAD);
    OP_CHECK_NULL_WITH_CONTEXT(context, xGradShape);

    const char* node = context->GetNodeName();
    if (!rotated_filter::ValidateInput(node, "y_grad", *yGradShape, rotated_filter::ROTATED_RANK) ||
        !rotated_filter::ValidateInput(node, "indices", *indicesShape, rotated_filter::INDICES_RANK)) {
        return ge::GRAPH_FAILED;
    }
    if (Ops::Base::IsUnknownRank(*yGradShape) || Ops::Base::IsUnknownRank(*indicesShape)) {
        xGradShape->SetDimNum(rotated_filter::FILTER_RANK);
        for (size_t i = 0; i < rotated_filter::FILTER_RANK; ++i) {
            xGradShape->SetDim(i, ge::UNKNOWN_DIM);
        }
        return ge::GRAPH_SUCCESS;
    }
    if (!rotated_filter::Match(yGradShape->GetDim(IDX_HEIGHT_Y_GRAD), indicesShape->GetDim(IDX_HEIGHT_INDICES)) ||
        !rotated_filter::Match(yGradShape->GetDim(IDX_WIDTH_Y_GRAD), indicesShape->GetDim(IDX_WIDTH_INDICES))) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            node, "y_grad, indices", Ops::Base::ToString(*yGradShape) + ", " + Ops::Base::ToString(*indicesShape),
            "Height and width must match between y_grad and indices");
        return ge::GRAPH_FAILED;
    }
    const int64_t numOrientations = indicesShape->GetDim(IDX_ORIENTATIONS_INDICES);
    const int64_t numRotations = indicesShape->GetDim(IDX_ROTATIONS_INDICES);
    const int64_t divisors[] = {numRotations, numOrientations};
    xGradShape->SetDimNum(rotated_filter::FILTER_RANK);
    for (size_t i = 0; i < IDX_ORIENTATIONS_X_GRAD; ++i) {
        const int64_t channels = yGradShape->GetDim(i);
        const int64_t divisor = divisors[i];
        if (channels == ge::UNKNOWN_DIM || divisor == ge::UNKNOWN_DIM) {
            xGradShape->SetDim(i, ge::UNKNOWN_DIM);
            continue;
        }
        if (channels % divisor != 0) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                node, "y_grad, indices", Ops::Base::ToString(*yGradShape) + ", " + Ops::Base::ToString(*indicesShape),
                "Dimension " + std::to_string(i) + " of y_grad must be divisible by " + std::to_string(divisor));
            return ge::GRAPH_FAILED;
        }
        xGradShape->SetDim(i, channels / divisor);
    }
    xGradShape->SetDim(IDX_ORIENTATIONS_X_GRAD, numOrientations);
    xGradShape->SetDim(IDX_HEIGHT_X_GRAD, indicesShape->GetDim(IDX_HEIGHT_INDICES));
    xGradShape->SetDim(IDX_WIDTH_X_GRAD, indicesShape->GetDim(IDX_WIDTH_INDICES));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ActiveRotatedFilterGrad).InferShape(InferShape4ActiveRotatedFilterGrad);
} // namespace ops
