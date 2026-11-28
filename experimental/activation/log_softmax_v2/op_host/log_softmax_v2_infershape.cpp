/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr size_t IDX_INPUT = 0; // input
static constexpr size_t IDX_OUT = 0;   // out

static ge::graphStatus InferShapeLogSoftmaxV2(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeLogSoftmaxV2");
    const gert::Shape* inputShape = context->GetInputShape(IDX_INPUT);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);

    gert::Shape* outShape = context->GetOutputShape(IDX_OUT);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);
    *outShape = *inputShape;
    OP_LOGD(context->GetNodeName(), "End to do InferShapeLogSoftmaxV2");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeLogSoftmaxV2(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeLogSoftmaxV2");
    ge::DataType inDtype = context->GetInputDataType(IDX_INPUT);
    context->SetOutputDataType(IDX_OUT, inDtype);
    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeLogSoftmaxV2");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(LogSoftmaxV2).InferShape(InferShapeLogSoftmaxV2).InferDataType(InferDataTypeLogSoftmaxV2);
} // namespace ops
