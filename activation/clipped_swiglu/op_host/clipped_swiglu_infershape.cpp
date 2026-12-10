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
 * \file clipped_swiglu_infershape.cpp
 * \brief
 */

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "error_util.h"
#include "util/shape_util.h"
#include <string>
#include <vector>
#include "base/err_msg.h"

using namespace ge;

namespace {
constexpr size_t GLU_IN_X = 0;
constexpr size_t GLU_OUT_Y = 0;
constexpr size_t GLU_ATTR_DIM = 0;
const size_t SPLIT_NUM = 2;

const char* GetInferShapeNodeName(const gert::InferShapeContext* context)
{
    return (context == nullptr || context->GetNodeName() == nullptr) ? "clipped_swiglu" : context->GetNodeName();
}

void ReportInferShapeError(gert::InferShapeContext* context, const std::string& msgReason)
{
    const std::string msgOpName = std::string(GetInferShapeNodeName(context));
    OP_LOGE_WITHOUT_REPORT(msgOpName.c_str(), "%s", msgReason.c_str());
    REPORT_PREDEFINED_ERR_MSG("EZ1014", (std::vector<const char*>{"opName", "reason"}),
                              (std::vector<const char*>{msgOpName.c_str(), msgReason.c_str()}));
}

ge::graphStatus GetInferShapeInputs(gert::InferShapeContext* context, const gert::Shape*& xShape, gert::Shape*& yShape,
                                    const int64_t*& splitDimPtr)
{
    xShape = context->GetInputShape(GLU_IN_X);
    OP_CHECK_IF(xShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(GetInferShapeNodeName(context), "x"),
                return ge::GRAPH_FAILED);
    yShape = context->GetOutputShape(GLU_OUT_Y);
    if (yShape == nullptr) {
        ReportInferShapeError(context,
                              "InferShape framework object yShape is unavailable; check the operator registration and "
                              "context construction.");
        return ge::GRAPH_FAILED;
    };
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        ReportInferShapeError(context,
                              "InferShape framework object attrs is unavailable; check the operator registration and "
                              "context construction.");
        return ge::GRAPH_FAILED;
    };

    splitDimPtr = attrs->GetAttrPointer<int64_t>(GLU_ATTR_DIM);
    if (splitDimPtr == nullptr) {
        ReportInferShapeError(context, "InferShape framework object splitDimPtr is unavailable; check the operator "
                                       "registration and context construction.");
        return ge::GRAPH_FAILED;
    };
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace ops {
static ge::graphStatus InferShapeForClippedSwiglu(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeForClippedSwiglu");
    const gert::Shape* xShape = nullptr;
    gert::Shape* yShape = nullptr;
    const int64_t* splitDimPtr = nullptr;
    if (GetInferShapeInputs(context, xShape, yShape, splitDimPtr) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (Ops::Base::IsUnknownRank(*xShape)) {
        Ops::Base::SetUnknownRank(*yShape);
        return ge::GRAPH_SUCCESS;
    }
    const auto rank = static_cast<int64_t>(xShape->GetDimNum());
    if (rank == 0) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            "ClippedSwiglu", "x", "0", "Input x must have at least one dimension; scalars are not supported.");
        return ge::GRAPH_FAILED;
    }
    const int64_t dim = *splitDimPtr;
    if (dim < -rank || dim >= rank) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            "ClippedSwiglu", "dim", std::to_string(dim),
            ("The value of attr [dim] must be in the range [" + std::to_string(-rank) + ", " +
             std::to_string(rank - 1) + "], but got [" + std::to_string(dim) + "]."));
        return GRAPH_FAILED;
    }
    const int64_t splitDim = dim < 0 ? dim + rank : dim;
    OP_LOGD(context->GetNodeName(), "Begin to generate yShape");
    *yShape = *xShape;
    // dynamic shape
    if (xShape->GetDim(splitDim) == -1) {
        return ge::GRAPH_SUCCESS;
    }
    const int64_t splitDimSize = xShape->GetDim(splitDim);
    if (splitDimSize < 0 || splitDimSize % SPLIT_NUM != 0) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            "ClippedSwiglu", "x", Ops::Base::ToString(*xShape),
            ("The size of x on split axis [" + std::to_string(splitDim) + "] is " + std::to_string(splitDimSize) +
             ", but it must be a non-negative even number."));
        return ge::GRAPH_FAILED;
    }

    yShape->SetDim(splitDim, xShape->GetDim(splitDim) / SPLIT_NUM);
    OP_LOGD(context->GetNodeName(), "End to do InferShapeForClippedSwiglu");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForClippedSwiglu(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeForClippedSwiglu");
    const ge::DataType dtype = context->GetInputDataType(0);
    ge::graphStatus ret = context->SetOutputDataType(0, dtype);
    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeForClippedSwiglu");
    return ret;
}

IMPL_OP_INFERSHAPE(ClippedSwiglu).InferShape(InferShapeForClippedSwiglu).InferDataType(InferDataTypeForClippedSwiglu);
} // namespace ops
