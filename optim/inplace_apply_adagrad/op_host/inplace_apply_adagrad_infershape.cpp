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
 * \file inplace_apply_adagrad_infershape.cpp
 * \brief InplaceApplyAdagrad infershape.
 */

#include "log/log.h"
#include "op_common/op_host/util/shape_util.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {
constexpr size_t INPUT_VAR_IDX = 0;
constexpr size_t INPUT_ACCUM_IDX = 1;
constexpr size_t INPUT_LR_IDX = 2;
constexpr size_t INPUT_GRAD_IDX = 3;
constexpr size_t INPUT_NUM = 4;
constexpr size_t OUTPUT_NUM = 2;
// FORMAT_ND 公开契约 rank 0..8
constexpr size_t MAX_TENSOR_RANK = 8;
constexpr const char* INPUT_NAMES[INPUT_NUM] = {"var", "accum", "lr", "grad"};
constexpr const char* OUTPUT_NAMES[OUTPUT_NUM] = {"var", "accum"};

inline ge::graphStatus CopyShapeInputToOutputWithIdx(gert::InferShapeContext* context, int64_t inputIdx,
                                                     int64_t outputIdx)
{
    auto inShape = context->GetInputShape(inputIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, inShape);
    auto outShape = context->GetOutputShape(outputIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);
    if (Ops::Base::IsUnknownRank(*inShape)) {
        Ops::Base::SetUnknownRank(*outShape);
        return ge::GRAPH_SUCCESS;
    }
    *outShape = *inShape;
    return ge::GRAPH_SUCCESS;
}

// 必选输入/输出存在性校验: 缺失 IO 的 GetInputShape/GetOutputShape 返回空指针
static ge::graphStatus CheckRequiredIoExist(gert::InferShapeContext* context)
{
    for (size_t i = 0; i < INPUT_NUM; ++i) {
        OP_CHECK_IF(context->GetInputShape(i) == nullptr,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), INPUT_NAMES[i], "nullptr",
                                                          "Required input shape must not be null"),
                    return ge::GRAPH_FAILED);
    }
    for (size_t i = 0; i < OUTPUT_NUM; ++i) {
        OP_CHECK_IF(context->GetOutputShape(i) == nullptr,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), OUTPUT_NAMES[i], "nullptr",
                                                          "Required output shape must not be null"),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

// 张量输入 rank 上限: FORMAT_ND 公开契约 rank 0..8
static ge::graphStatus CheckTensorRank(gert::InferShapeContext* context)
{
    constexpr size_t TENSOR_INPUT_IDX[INPUT_NUM - 1] = {INPUT_VAR_IDX, INPUT_ACCUM_IDX, INPUT_GRAD_IDX};
    for (size_t i = 0; i < INPUT_NUM - 1; ++i) {
        const gert::Shape* tensorShape = context->GetInputShape(TENSOR_INPUT_IDX[i]);
        OP_CHECK_IF(tensorShape->GetDimNum() > MAX_TENSOR_RANK,
                    OP_LOGE_FOR_INVALID_SHAPE(context->GetNodeName(), INPUT_NAMES[TENSOR_INPUT_IDX[i]],
                                              Ops::Base::ToString(*tensorShape).c_str(), "rank 0..8"),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

// 动态 shape 标记(未知维): 图构造期无法判定关系, 该输入的关系校验留给 tiling 以绑定后 shape 把关
static bool HasUnknownDim(const gert::Shape& shape)
{
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        if (shape.GetDim(i) < 0) {
            return true;
        }
    }
    return false;
}

// 张量输入 accum/grad 的 shape 必须与 var 一致; 任一侧含未知维时不做判定
static ge::graphStatus CheckTensorShapesConsistent(gert::InferShapeContext* context)
{
    const gert::Shape* varShape = context->GetInputShape(INPUT_VAR_IDX);
    const bool varUnknown = HasUnknownDim(*varShape);
    constexpr size_t PEER_INPUT_IDX[INPUT_NUM - 2] = {INPUT_ACCUM_IDX, INPUT_GRAD_IDX};
    for (size_t i = 0; i < INPUT_NUM - 2; ++i) {
        const gert::Shape* peerShape = context->GetInputShape(PEER_INPUT_IDX[i]);
        OP_CHECK_IF(!varUnknown && !HasUnknownDim(*peerShape) && *peerShape != *varShape,
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        context->GetNodeName(), INPUT_NAMES[PEER_INPUT_IDX[i]],
                        (Ops::Base::ToString(*peerShape) + " and " + Ops::Base::ToString(*varShape)).c_str(),
                        "The shape of accum/grad must be the same as var"),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

// 标量双形态: 0-D (TF API 原生契约) 或 [1] (kernel 模式用例契约), 与 tiling CheckIsScalar 一致;
// 含未知维时同样留给 tiling 校验
static bool IsScalarShape(const gert::Shape& shape)
{
    return shape.GetDimNum() == 0 || (shape.GetDimNum() == 1 && shape.GetDim(0) == 1);
}

static ge::graphStatus CheckLrScalar(gert::InferShapeContext* context)
{
    const gert::Shape* lrShape = context->GetInputShape(INPUT_LR_IDX);
    OP_CHECK_IF(!HasUnknownDim(*lrShape) && !IsScalarShape(*lrShape),
                OP_LOGE_FOR_INVALID_SHAPE(context->GetNodeName(), "lr", Ops::Base::ToString(*lrShape).c_str(),
                                          "rank-0 scalar or shape {1}"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShape4InplaceApplyAdagrad(gert::InferShapeContext* context)
{
    if (CheckRequiredIoExist(context) != ge::GRAPH_SUCCESS || CheckTensorRank(context) != ge::GRAPH_SUCCESS ||
        CheckTensorShapesConsistent(context) != ge::GRAPH_SUCCESS || CheckLrScalar(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(CopyShapeInputToOutputWithIdx(context, INPUT_VAR_IDX, INPUT_VAR_IDX) != ge::GRAPH_SUCCESS,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "var output", "copy shape failed",
                                                      "Copy input var shape to output var failed"),
                return ge::GRAPH_FAILED);
    return CopyShapeInputToOutputWithIdx(context, INPUT_ACCUM_IDX, INPUT_ACCUM_IDX);
}

IMPL_OP_INFERSHAPE(InplaceApplyAdagrad).InferShape(InferShape4InplaceApplyAdagrad);

} // namespace ops
