/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "active_rotated_filter_shape.h"

namespace {
const int INPUT_INDEX_X = 0;
const int INPUT_INDEX_INDICES = 1;
const int OUTPUT_INDEX_Y = 0;
const int IDX_ORIENTATIONS_INDICES = 0;
const int IDX_HEIGHT_INDICES = 1;
const int IDX_WIDTH_INDICES = 2;
const int IDX_WIDTH_X = 4;
const int IDX_HEIGHT_X = 3;
const int IDX_ROTATIONS = 3;
const int IDX_ORIENTATIONS = 2;
const int IDX_WIDTH_Y = 3;
const int IDX_HEIGHT_Y = 2;
} // namespace

namespace ops {
static ge::graphStatus InferShape4ActiveRotatedFilter(gert::InferShapeContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    auto const xShape = context->GetInputShape(INPUT_INDEX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    auto const indicesShape = context->GetInputShape(INPUT_INDEX_INDICES);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesShape);
    auto yShape = context->GetOutputShape(OUTPUT_INDEX_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    const char* node = context->GetNodeName();
    if (!rotated_filter::ValidateInput(node, "x", *xShape, rotated_filter::FILTER_RANK) ||
        !rotated_filter::ValidateInput(node, "indices", *indicesShape, rotated_filter::INDICES_RANK)) {
        return ge::GRAPH_FAILED;
    }
    yShape->SetDimNum(rotated_filter::ROTATED_RANK);

    if (Ops::Base::IsUnknownRank(*xShape) || Ops::Base::IsUnknownRank(*indicesShape)) {
        for (size_t i = 0; i < rotated_filter::ROTATED_RANK; ++i) {
            yShape->SetDim(i, ge::UNKNOWN_DIM);
        }
        return ge::GRAPH_SUCCESS;
    }
    int64_t const numOutputPlanes = xShape->GetDim(0);
    int64_t const numInputPlanes = xShape->GetDim(1);
    int64_t const numOrientations = xShape->GetDim(IDX_ORIENTATIONS);
    int64_t const height = xShape->GetDim(IDX_HEIGHT_X);
    int64_t const width = xShape->GetDim(IDX_WIDTH_X);
    int64_t const numRotations = indicesShape->GetDim(IDX_ROTATIONS);

    if (!rotated_filter::Match(numOrientations, indicesShape->GetDim(IDX_ORIENTATIONS_INDICES)) ||
        !rotated_filter::Match(height, indicesShape->GetDim(IDX_HEIGHT_INDICES)) ||
        !rotated_filter::Match(width, indicesShape->GetDim(IDX_WIDTH_INDICES))) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(node, "x, indices",
                                               Ops::Base::ToString(*xShape) + ", " + Ops::Base::ToString(*indicesShape),
                                               "Orientation, height and width must match between x and indices");
        return ge::GRAPH_FAILED;
    }
    if (numOutputPlanes == ge::UNKNOWN_DIM || numRotations == ge::UNKNOWN_DIM) {
        yShape->SetDim(0, ge::UNKNOWN_DIM);
    } else {
        int64_t planes;
        if (__builtin_mul_overflow(numOutputPlanes, numRotations, &planes)) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                node, "x, indices", Ops::Base::ToString(*xShape) + ", " + Ops::Base::ToString(*indicesShape),
                "Output planes times rotations exceeds the int64 range");
            return ge::GRAPH_FAILED;
        }
        yShape->SetDim(0, planes);
    }

    if (numInputPlanes == ge::UNKNOWN_DIM || numOrientations == ge::UNKNOWN_DIM) {
        yShape->SetDim(1, ge::UNKNOWN_DIM);
    } else {
        int64_t planes;
        if (__builtin_mul_overflow(numInputPlanes, numOrientations, &planes)) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(node, "x", Ops::Base::ToString(*xShape),
                                                  "Input planes times orientations exceeds the int64 range.");
            return ge::GRAPH_FAILED;
        }
        yShape->SetDim(1, planes);
    }

    yShape->SetDim(IDX_HEIGHT_Y, height);
    yShape->SetDim(IDX_WIDTH_Y, width);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ActiveRotatedFilter).InferShape(InferShape4ActiveRotatedFilter);
} // namespace ops
