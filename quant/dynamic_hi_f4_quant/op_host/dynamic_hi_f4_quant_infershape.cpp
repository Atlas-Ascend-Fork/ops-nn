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
 * \file dynamic_hi_f4_quant_infershape.cpp
 * \brief
 */

#include "graph/utils/type_utils.h"
#include "runtime/infer_shape_context.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/shape_util.h"
#include "util/math_util.h"
#include "../../../common/inc/op_host/op_const_def_nn.h"

using namespace ge;
namespace ops {

template <typename T>
std::string Shape2String(const T& shape)
{
    std::ostringstream oss;
    oss << "[";
    if (shape.GetDimNum() > 0) {
        for (size_t i = 0; i < shape.GetDimNum() - 1; ++i) {
            oss << shape.GetDim(i) << ", ";
        }
        oss << shape.GetDim(shape.GetDimNum() - 1);
    }
    oss << "]";
    return oss.str();
}

constexpr int64_t UNKNOWN_DIM_VALUE_ = -1;
constexpr size_t INDEX_ATTR_AXIS = 0;
constexpr int64_t ALIGN_NUM_FOR_HIFLOAT4 = 1;
constexpr size_t MAX_DIM_NUM = 7;
constexpr size_t MIN_DIM_NUM = 2;
constexpr int64_t BLOCKSIZE4HIFLOAT4 = 64;
static const std::initializer_list<ge::DataType> Y_SUPPORT_DTYPE_SET = {ge::DT_HIFLOAT4};

graphStatus InferShapeForDynamicHiF4Quant(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeForDynamicHiF4Quant");
    const gert::Shape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    gert::Shape* yShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    gert::Shape* scaleShape = context->GetOutputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, scaleShape);

    if (Ops::Base::IsUnknownRank(*xShape)) {
        OP_LOGD(context->GetNodeName(), "x shape is UnknownRank, set y, scale shape to (-2, )");
        Ops::Base::SetUnknownRank(*yShape);
        Ops::Base::SetUnknownRank(*scaleShape);
        return ge::GRAPH_SUCCESS;
    }

    OP_CHECK_IF(xShape->GetDimNum() < MIN_DIM_NUM || xShape->GetDimNum() > MAX_DIM_NUM,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x",
                                                         std::to_string(xShape->GetDimNum()).c_str(),
                                                         "The rank of x must be in range [2, 7]"),
                return ge::GRAPH_FAILED);

    *yShape = *xShape;
    auto attrsPtr = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrsPtr);
    const int32_t* axis = attrsPtr->GetAttrPointer<int32_t>(INDEX_ATTR_AXIS);
    OP_CHECK_NULL_WITH_CONTEXT(context, axis);
    const int64_t dimNum = static_cast<int64_t>(xShape->GetDimNum());
    const int64_t normalizedAxis = (*axis >= 0) ? static_cast<int64_t>(*axis) : static_cast<int64_t>(*axis) + dimNum;
    OP_CHECK_IF(normalizedAxis < 0 || normalizedAxis >= dimNum,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "axis", std::to_string(*axis).c_str(),
                                                      "axis must be in range [-xDimNum, xDimNum - 1]"),
                return ge::GRAPH_FAILED);
    size_t dim = static_cast<size_t>(normalizedAxis);

    int64_t dimSize = 0;
    if (xShape->GetDim(dim) == UNKNOWN_DIM_VALUE_) {
        dimSize = UNKNOWN_DIM_VALUE_;
    } else {
        dimSize = Ops::Base::CeilDiv(xShape->GetDim(dim), BLOCKSIZE4HIFLOAT4);
    }

    *scaleShape = *xShape;
    scaleShape->SetDim(dim, dimSize);
    scaleShape->AppendDim(ALIGN_NUM_FOR_HIFLOAT4);

    OP_LOGD(context->GetNodeName(), "x shape is : %s, scale shape is %s.", Shape2String(*xShape).c_str(),
            Shape2String(*scaleShape).c_str());
    OP_LOGD(context->GetNodeName(), "End to do InferShapeForDynamicHiF4Quant");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeForDynamicHiF4Quant(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeForDynamicHiF4Quant");
    context->SetOutputDataType(0, ge::DT_HIFLOAT4);
    context->SetOutputDataType(1, Ops::NN::DT_HIFLOAT4_SCALE);

    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeForDynamicHiF4Quant");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(DynamicHiF4Quant)
    .InferShape(InferShapeForDynamicHiF4Quant)
    .InferDataType(InferDataTypeForDynamicHiF4Quant);
} // namespace ops
