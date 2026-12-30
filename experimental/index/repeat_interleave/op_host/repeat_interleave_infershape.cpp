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
 * \file repeat_interleave_infershape.cpp
 * \brief
 */
#include <limits>
#include "log/log.h"
#include "util/shape_util.h"
#include "register/op_impl_registry.h"

using namespace gert;
using namespace ge;
namespace {
constexpr int64_t AXIS_DEFAULT_VALUE = 1000;
constexpr size_t ATTR_AXIS_IDX = 0;
constexpr size_t INPUT_X_ID = 0;
constexpr size_t INPUT_REPEATS_ID = 1;
constexpr size_t OUTPUT_Y_ID = 0;
} // namespace
namespace ops {
template <typename T>
static graphStatus GetOutputAxisLen(gert::InferShapeContext* context, const gert::Tensor* repeats, int64_t count,
                                    int64_t axisLen, int64_t& outputLen)
{
    const T* values = repeats->GetData<T>();
    OP_CHECK_IF(count > 0 && values == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(Ops::Base::GetOpInfo(context), "repeats",
                                                         "Non-empty constant repeats has no data"),
                return ge::GRAPH_FAILED);

    constexpr int64_t maxLen = std::numeric_limits<int64_t>::max();
    if (count == 1) {
        const int64_t copies = values[0];
        if (copies < 0 || (copies > 0 && axisLen > maxLen / copies)) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                context->GetNodeName(), "repeats", "Repeat count must be nonnegative and output length must fit int64");
            return ge::GRAPH_FAILED;
        }
        outputLen = axisLen == ge::UNKNOWN_DIM && copies != 0 ? ge::UNKNOWN_DIM : axisLen * copies;
        return ge::GRAPH_SUCCESS;
    }

    outputLen = 0;
    for (int64_t i = 0; i < count; ++i) {
        if (values[i] < 0 || values[i] > maxLen - outputLen) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "repeats",
                                                     "Repeat counts must be nonnegative and their sum must fit int64");
            return ge::GRAPH_FAILED;
        }
        outputLen += values[i];
    }
    return ge::GRAPH_SUCCESS;
}

static graphStatus InferAxisLength(gert::InferShapeContext* context, const gert::Shape& repeatsShape,
                                   const gert::Tensor* repeats, gert::Shape& output, int64_t axis, bool flatten)
{
    const int64_t axisLen = output.GetDim(axis);
    const bool unknownRepeats = Ops::Base::IsUnknownRank(repeatsShape) || Ops::Base::IsUnknownShape(repeatsShape);
    const int64_t count = unknownRepeats ? ge::UNKNOWN_DIM : repeatsShape.GetShapeSize();
    if (flatten && (repeatsShape.GetDimNum() > 1 || (count >= 0 && axisLen >= 0 && count != 1 && count != axisLen))) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "repeats",
                                                 "Expected a scalar, a singleton, or one count per element of x");
        return ge::GRAPH_FAILED;
    }

    if (unknownRepeats || (count > 0 && repeats->GetAddr() == nullptr) || (!flatten && axisLen == ge::UNKNOWN_DIM)) {
        if (flatten) {
            output.SetDim(0, ge::UNKNOWN_DIM);
        } else {
            Ops::Base::SetUnknownRank(output);
        }
        return ge::GRAPH_SUCCESS;
    }

    int64_t outputLen = 0;
    graphStatus status;
    switch (repeats->GetDataType()) {
        case DT_INT32:
            status = GetOutputAxisLen<int32_t>(context, repeats, count, axisLen, outputLen);
            break;
        case DT_INT64:
            status = GetOutputAxisLen<int64_t>(context, repeats, count, axisLen, outputLen);
            break;
        default:
            OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "repeats",
                                      Ops::Base::ToString(repeats->GetDataType()).c_str(), "int32_t or int64_t");
            return ge::GRAPH_FAILED;
    }
    if (status == ge::GRAPH_SUCCESS) {
        output.SetDim(axis, outputLen);
    }
    return status;
}

static graphStatus InferShape4RepeatInterleave(gert::InferShapeContext* context)
{
    OP_LOGI(context->GetNodeName(), "Enter RepeatInterleaveInferShape");

    const gert::Shape* xShape = context->GetInputShape(INPUT_X_ID);
    OP_CHECK_IF(xShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "x"), return ge::GRAPH_FAILED);

    const gert::Shape* repeatsShape = context->GetInputShape(INPUT_REPEATS_ID);
    OP_CHECK_IF(repeatsShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "repeats"),
                return ge::GRAPH_FAILED);

    gert::Shape* yShape = context->GetOutputShape(OUTPUT_Y_ID);
    OP_CHECK_IF(yShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(Ops::Base::GetOpInfo(context), "output y"),
                return ge::GRAPH_FAILED);

    const auto repeatsInput = context->GetInputTensor(INPUT_REPEATS_ID);
    OP_CHECK_IF(repeatsInput == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "repeats"),
                return ge::GRAPH_FAILED);

    const RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OP_LOGE(context, "Missing runtime attributes"), return ge::GRAPH_FAILED);

    const int64_t* axis = attrs->GetAttrPointer<int64_t>(ATTR_AXIS_IDX);
    OP_CHECK_IF(axis == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "axis"), return ge::GRAPH_FAILED);

    if (*axis == AXIS_DEFAULT_VALUE) {
        // Flatten has rank one even when the input rank or element count is unknown.
        const bool unknownSize = Ops::Base::IsUnknownRank(*xShape) || Ops::Base::IsUnknownShape(*xShape);
        const int64_t total = unknownSize ? ge::UNKNOWN_DIM : xShape->GetShapeSize();
        OP_CHECK_IF(!unknownSize && total < 0,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "x",
                                                             "The flattened input length must fit int64"),
                    return ge::GRAPH_FAILED);
        yShape->SetDimNum(1);
        yShape->SetDim(0, total);
        return InferAxisLength(context, *repeatsShape, repeatsInput, *yShape, 0, true);
    }

    if (Ops::Base::IsUnknownRank(*xShape)) {
        OP_LOGD(context->GetNodeName(), "input shape is UnknownRank, set output shape to -2");
        Ops::Base::SetUnknownRank(*yShape);
        return ge::GRAPH_SUCCESS;
    }

    int64_t xDimNum = xShape->GetDimNum();
    int64_t axisAttr = *axis;
    if (axisAttr < -xDimNum || axisAttr >= xDimNum) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context->GetNodeName(), "axis", std::to_string(axisAttr).c_str(),
            ("axis must be in [" + std::to_string(-xDimNum) + ", " + std::to_string(xDimNum) + ")").c_str());
        return ge::GRAPH_FAILED;
    }
    if (axisAttr < 0) {
        axisAttr = *axis + xDimNum;
    }

    *yShape = *xShape;
    return InferAxisLength(context, *repeatsShape, repeatsInput, *yShape, axisAttr, false);
}

IMPL_OP_INFERSHAPE(RepeatInterleave).InferShape(InferShape4RepeatInterleave).InputsDataDependency({INPUT_REPEATS_ID});
} // namespace ops
