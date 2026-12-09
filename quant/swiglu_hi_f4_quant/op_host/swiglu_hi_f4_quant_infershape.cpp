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
 * \file swiglu_hi_f4_quant_infershape.cpp
 * \brief
 */

#include <sstream>
#include "graph/utils/type_utils.h"
#include "runtime/infer_shape_context.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "error_util.h"
#include "util/shape_util.h"
#include "util/math_util.h"
#include "../../../common/inc/op_host/op_const_def_nn.h"

using namespace ge;

namespace ops {
constexpr int64_t UNKNOWN_DIM_VALUE = -1;
constexpr int64_t UNKNOWN_RANK_DIM = -2;
constexpr size_t INDEX_INPUT_X = 0;
constexpr size_t INDEX_INPUT_GROUP_INDEX = 1;
constexpr size_t INDEX_OUTPUT_Y = 0;
constexpr size_t INDEX_OUTPUT_SCALE = 1;

constexpr size_t INDEX_ATTR_ACTIVATE_DIM = 0;
constexpr size_t INDEX_ATTR_AXIS = 6;

constexpr int64_t SPLIT_NUM = 2;
constexpr int64_t HIF4_BLOCK_SIZE = 64;
constexpr size_t MAX_DIM_NUM = 7;

static const std::initializer_list<ge::DataType> Y_SUPPORT_DTYPE_SET = {Ops::NN::DT_HIFLOAT4};

template <typename T>
static std::string Shape2String(const T& shape)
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

static std::string RankToString(int64_t dimNum) { return std::to_string(dimNum) + "D"; }

graphStatus ComputeShapeForSwigluHiF4Quant(gert::InferShapeContext* context, const gert::Shape* xShape,
                                           gert::Shape* yShape, gert::Shape* scaleShape)
{
    auto attrsPtr = context->GetAttrs();
    OP_CHECK_NULL_EXEC_FAILURE(context, attrsPtr, "attrs is null");

    const int64_t* activateDim = attrsPtr->GetAttrPointer<int64_t>(INDEX_ATTR_ACTIVATE_DIM);
    OP_CHECK_NULL_EXEC_FAILURE(context, activateDim, "attr activate_dim is null");
    const int64_t* axis = attrsPtr->GetAttrPointer<int64_t>(INDEX_ATTR_AXIS);
    OP_CHECK_NULL_EXEC_FAILURE(context, axis, "attr axis is null");

    int64_t xRank = xShape->GetDimNum();
    OP_CHECK_IF(xRank <= 1,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x", RankToString(xRank).c_str(),
                                                         "rank of x must be greater than 1"),
                return ge::GRAPH_FAILED);
    int64_t activateDimNorm = (*activateDim >= 0) ? static_cast<int64_t>(*activateDim) :
                                                    static_cast<int64_t>(*activateDim + xRank);
    int64_t axisNorm = (*axis >= 0) ? static_cast<int64_t>(*axis) : static_cast<int64_t>(*axis + xRank);
    OP_CHECK_IF(activateDimNorm >= xRank,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context->GetNodeName(), "activate_dim", std::to_string(*activateDim),
                    std::string("activate_dim must be smaller than rank(x), rank(x) is ") + std::to_string(xRank)),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(axisNorm >= xRank,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context->GetNodeName(), "axis", std::to_string(*axis),
                    std::string("axis must be smaller than rank(x), rank(x) is ") + std::to_string(xRank)),
                return ge::GRAPH_FAILED);

    if (xShape->GetDim(activateDimNorm) != UNKNOWN_DIM_VALUE && xShape->GetDim(activateDimNorm) % SPLIT_NUM != 0) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "x", Shape2String(*xShape),
                                              std::string("dim[") + std::to_string(activateDimNorm) +
                                                  "] of x (activate_dim) must be divisible by 2, but is " +
                                                  std::to_string(xShape->GetDim(activateDimNorm)));
        return ge::GRAPH_FAILED;
    }

    *yShape = *xShape;
    if (xShape->GetDim(activateDimNorm) != UNKNOWN_DIM_VALUE) {
        yShape->SetDim(activateDimNorm, xShape->GetDim(activateDimNorm) / SPLIT_NUM);
    }

    const gert::Shape* groupIndexShape = context->GetOptionalInputShape(INDEX_INPUT_GROUP_INDEX);
    bool hasGroup = (groupIndexShape != nullptr);
    OP_CHECK_IF(hasGroup && groupIndexShape->GetDimNum() != 1,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "group_index",
                                                         RankToString(groupIndexShape->GetDimNum()).c_str(),
                                                         "rank of group_index must be 1"),
                return ge::GRAPH_FAILED);

    int64_t yAxisSize = 0;
    if (yShape->GetDim(axisNorm) == UNKNOWN_DIM_VALUE) {
        yAxisSize = UNKNOWN_DIM_VALUE;
    } else {
        int64_t yDim = yShape->GetDim(axisNorm);
        yAxisSize = Ops::Base::CeilDiv(yDim, HIF4_BLOCK_SIZE);
    }

    *scaleShape = *yShape;
    scaleShape->SetDim(axisNorm, yAxisSize);
    scaleShape->AppendDim(1);
    OP_LOGI(context->GetNodeName(), "End to do InferShapeForSwigluHiF4Quant");
    return ge::GRAPH_SUCCESS;
}

graphStatus InferShapeForSwigluHiF4Quant(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeForSwigluHiF4Quant");
    const gert::Shape* xShape = context->GetInputShape(INDEX_INPUT_X);
    OP_CHECK_NULL_WITH_INVALID_INPUT(context, xShape, "x");

    gert::Shape* yShape = context->GetOutputShape(INDEX_OUTPUT_Y);
    OP_CHECK_NULL_WITH_INVALID_INPUT(context, yShape, "y");

    gert::Shape* scaleShape = context->GetOutputShape(INDEX_OUTPUT_SCALE);
    OP_CHECK_NULL_WITH_INVALID_INPUT(context, scaleShape, "scale");

    OP_CHECK_IF(
        xShape->GetDimNum() < 1 || xShape->GetDimNum() > MAX_DIM_NUM,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x", RankToString(xShape->GetDimNum()).c_str(),
                                                 "rank of x must be in [1, 7]"),
        return ge::GRAPH_FAILED);

    if (Ops::Base::IsUnknownRank(*xShape)) {
        OP_LOGD(context->GetNodeName(), "x shape is UnknownRank, set y, scale shape to (-2, )");
        Ops::Base::SetUnknownRank(*yShape);
        Ops::Base::SetUnknownRank(*scaleShape);
        return ge::GRAPH_SUCCESS;
    }
    return ComputeShapeForSwigluHiF4Quant(context, xShape, yShape, scaleShape);
}

ge::graphStatus InferDataTypeForSwigluHiF4Quant(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeForSwigluHiF4Quant");
    context->SetOutputDataType(INDEX_OUTPUT_Y, Ops::NN::DT_HIFLOAT4);
    context->SetOutputDataType(INDEX_OUTPUT_SCALE, Ops::NN::DT_HIFLOAT4_SCALE);
    OP_LOGI(context->GetNodeName(), "End to do InferDataTypeForSwigluHiF4Quant");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SwigluHiF4Quant)
    .InferShape(InferShapeForSwigluHiF4Quant)
    .InferDataType(InferDataTypeForSwigluHiF4Quant);
} // namespace ops
