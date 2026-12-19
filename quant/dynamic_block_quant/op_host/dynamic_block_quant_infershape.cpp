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
 * \file dynamic_block_quant.cc
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/math_util.h"
#include "util/shape_util.h"
#include "error_util.h"

using namespace ge;
namespace ops {
// 内部状态类失败统一走 OP_LOGE 自带的 EZ9999 内部错误码上报, 不占用用户错误码段
// (EZ1014 注册项缺 Possible Cause/Symptom, 用户无法闭环)。
static void ReportInferShapeStageError(const char* opName, const std::string& reason)
{
    OP_LOGE(opName != nullptr ? opName : "DynamicBlockQuant", "%s", reason.c_str());
}

constexpr size_t INDEX_ATTR_DST_TYPE = 2;
constexpr size_t INDEX_ATTR_ROW_BLOCK_SIZE = 3;
constexpr size_t INDEX_ATTR_COL_BLOCK_SIZE = 4;
constexpr size_t INPUT_DIM_NUM_TOW = 2;
constexpr size_t INPUT_DIM_NUM_THREE = 3;
constexpr int64_t UNKNOWN_DIM_VALUE = -1;
constexpr int64_t DIGIT_ZERO = 0;
constexpr int64_t DIGIT_ONE = 1;
constexpr int64_t DIGIT_TWO = 2;
// Optional attribute defaults from dynamic_block_quant_def.cpp (OpDef contract).
constexpr int32_t BLOCK_QUANT_DEFAULT_DST_TYPE = 35;
constexpr int32_t DEFAULT_BLOCK_SIZE_ROW = 1;
constexpr int32_t DEFAULT_BLOCK_SIZE_COL = 128;

graphStatus CheckShape(gert::InferShapeContext* context, const gert::Shape* inputXShape, gert::Shape* scaleShape,
                       gert::Shape* outputShape, const int32_t* rowBlockSize, const int32_t* colBlockSize)
{
    if (inputXShape->GetDimNum() == INPUT_DIM_NUM_TOW) {
        int64_t dim0 = inputXShape->GetDim(DIGIT_ZERO);
        int64_t dim1 = inputXShape->GetDim(DIGIT_ONE);

        OP_LOGD(context, "DynamicBlockQuant input shape is (%ld, %ld), rowBlockSize is %d, colBlockSize is %d", dim0,
                dim1, *rowBlockSize, *colBlockSize);

        *outputShape = *inputXShape;
        scaleShape->SetDimNum(INPUT_DIM_NUM_TOW);
        if (dim0 == UNKNOWN_DIM_VALUE) {
            scaleShape->SetDim(DIGIT_ZERO, UNKNOWN_DIM_VALUE);
        } else {
            scaleShape->SetDim(DIGIT_ZERO, Ops::Base::CeilDiv(dim0, static_cast<int64_t>(*rowBlockSize)));
        }
        if (dim1 == UNKNOWN_DIM_VALUE) {
            scaleShape->SetDim(DIGIT_ONE, UNKNOWN_DIM_VALUE);
        } else {
            scaleShape->SetDim(DIGIT_ONE, Ops::Base::CeilDiv(dim1, static_cast<int64_t>(*colBlockSize)));
        }
    } else if (inputXShape->GetDimNum() == INPUT_DIM_NUM_THREE) {
        int64_t dim0 = inputXShape->GetDim(DIGIT_ZERO);
        int64_t dim1 = inputXShape->GetDim(DIGIT_ONE);
        int64_t dim2 = inputXShape->GetDim(DIGIT_TWO);
        OP_LOGD(context, "DynamicBlockQuant input shape is (%ld, %ld, %ld), rowBlockSize is %d, colBlockSize is %d",
                dim0, dim1, dim2, *rowBlockSize, *colBlockSize);

        *outputShape = *inputXShape;
        scaleShape->SetDimNum(INPUT_DIM_NUM_THREE);

        if (dim0 == UNKNOWN_DIM_VALUE) {
            scaleShape->SetDim(DIGIT_ZERO, UNKNOWN_DIM_VALUE);
        } else {
            scaleShape->SetDim(DIGIT_ZERO, dim0);
        }

        if (dim1 == UNKNOWN_DIM_VALUE) {
            scaleShape->SetDim(DIGIT_ONE, UNKNOWN_DIM_VALUE);
        } else {
            scaleShape->SetDim(DIGIT_ONE, Ops::Base::CeilDiv(dim1, static_cast<int64_t>(*rowBlockSize)));
        }

        if (dim2 == UNKNOWN_DIM_VALUE) {
            scaleShape->SetDim(DIGIT_TWO, UNKNOWN_DIM_VALUE);
        } else {
            scaleShape->SetDim(DIGIT_TWO, Ops::Base::CeilDiv(dim2, static_cast<int64_t>(*colBlockSize)));
        }
    } else {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x", std::to_string(inputXShape->GetDimNum()),
                                                 "The shape dim of x must be within the range [2, 3]");
        return ge::GRAPH_FAILED;
    }

    OP_LOGD(context, "End to do InferShapeForDynamicBlockQuant");
    return ge::GRAPH_SUCCESS;
}

graphStatus InferShapeForDynamicBlockQuant(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin to do InferShapeForDynamicBlockQuant");
    const gert::Shape* inputXShape = context->GetInputShape(0);
    OP_CHECK_IF(
        inputXShape == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "x",
                                                 "the input shape of required input x is missing in the infer-shape "
                                                 "context; check that the graph node provides all required inputs"),
        return ge::GRAPH_FAILED);

    auto attrs = context->GetAttrs();
    OP_CHECK_IF(
        attrs == nullptr,
        ReportInferShapeStageError(context->GetNodeName(),
                                   "InferShape: GetAttrs() returned null; check the InferShapeContext construction"),
        return ge::GRAPH_FAILED);
    const int32_t* rowBlockSize = attrs->GetAttrPointer<int32_t>(INDEX_ATTR_ROW_BLOCK_SIZE);
    const int32_t* colBlockSize = attrs->GetAttrPointer<int32_t>(INDEX_ATTR_COL_BLOCK_SIZE);

    gert::Shape* outputShape = context->GetOutputShape(0);
    OP_CHECK_IF(outputShape == nullptr,
                ReportInferShapeStageError(context->GetNodeName(),
                                           "the output shape container of y (output index 0) is missing in the "
                                           "infer-shape context; check the InferShapeContext construction"),
                return ge::GRAPH_FAILED);
    gert::Shape* scaleShape = context->GetOutputShape(1);
    OP_CHECK_IF(scaleShape == nullptr,
                ReportInferShapeStageError(context->GetNodeName(),
                                           "the output shape container of scale (output index 1) is missing in the "
                                           "infer-shape context; check the InferShapeContext construction"),
                return ge::GRAPH_FAILED);

    if (rowBlockSize == nullptr || colBlockSize == nullptr) {
        rowBlockSize = rowBlockSize == nullptr ? &DEFAULT_BLOCK_SIZE_ROW : rowBlockSize;
        colBlockSize = colBlockSize == nullptr ? &DEFAULT_BLOCK_SIZE_COL : colBlockSize;
        OP_LOGD(context, "rowBlockSize or colBlockSize is missing; using OpDef defaults (%d, %d)",
                DEFAULT_BLOCK_SIZE_ROW, DEFAULT_BLOCK_SIZE_COL);
    }

    if ((*rowBlockSize) <= 0 || (*colBlockSize) <= 0) {
        OP_LOGD(context, "rowBlockSize or colBlockSize is invalid, please check!");
        return ge::GRAPH_FAILED;
    }

    if (Ops::Base::IsUnknownRank(*inputXShape)) {
        OP_LOGD(context, "input shape is UnknownRank, set y, scale shape to (-2, )");
        Ops::Base::SetUnknownRank(*outputShape);
        Ops::Base::SetUnknownRank(*scaleShape);
        return ge::GRAPH_SUCCESS;
    }

    return CheckShape(context, inputXShape, scaleShape, outputShape, rowBlockSize, colBlockSize);
}

ge::graphStatus InferDataTypeForDynamicBlockQuant(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Begin to do InferDataTypeForDynamicBlockQuant");
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int32_t* dstDtype = attrs->GetAttrPointer<int32_t>(INDEX_ATTR_DST_TYPE);
    int32_t dstDtypeValue = BLOCK_QUANT_DEFAULT_DST_TYPE;
    if (dstDtype != nullptr) {
        dstDtypeValue = *dstDtype;
    } else {
        OP_LOGD(context, "dst_type is missing; using OpDef default %d", BLOCK_QUANT_DEFAULT_DST_TYPE);
    }
    ge::DataType outDtype = static_cast<ge::DataType>(dstDtypeValue);
    context->SetOutputDataType(0, outDtype);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    OP_LOGD(context, "End to do InferDataTypeForDynamicBlockQuant");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(DynamicBlockQuant)
    .InferShape(InferShapeForDynamicBlockQuant)
    .InferDataType(InferDataTypeForDynamicBlockQuant);
} // namespace ops
