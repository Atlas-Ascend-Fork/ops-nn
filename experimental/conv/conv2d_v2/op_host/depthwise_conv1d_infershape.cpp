/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_impl_registry.h"
#include "log/log.h"
#include "depthwise_conv1d_shape.h"

namespace ops {
static ge::graphStatus InferShape4DepthwiseConv1d(gert::InferShapeContext* context)
{
    const auto* xShape = context->GetInputShape(0);
    const auto* wShape = context->GetInputShape(1);
    auto* yShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, wShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetInputDesc(0));
    const auto attrs = depthwise_conv1d::ReadAttributes(context->GetAttrs());
    const auto* bias = attrs.hasBias ? context->GetInputShape(2) : nullptr;
    int64_t outLength = 0;
    if (!depthwise_conv1d::ValidateInputs(*xShape, *wShape, bias, attrs, context->GetInputDesc(0)->GetDataType(), true,
                                          outLength)) {
        OP_LOGE(context->GetNodeName(),
                "DepthwiseConv1d InferShape validation failed (dtype=%d, pad=%ld, dilation=%ld, has_bias=%ld, "
                "is_nlc=%ld, out_len=%ld).",
                static_cast<int>(context->GetInputDesc(0)->GetDataType()), attrs.pad, attrs.dilation, attrs.hasBias,
                attrs.isNlc, outLength);
        return ge::GRAPH_FAILED;
    }
    if (depthwise_conv1d::UnknownRank(*xShape) || depthwise_conv1d::UnknownRank(*wShape)) {
        yShape->SetDimNum(1);
        yShape->SetDim(0, ge::UNKNOWN_DIM_NUM);
        return ge::GRAPH_SUCCESS;
    }
    yShape->SetDimNum(3);
    yShape->SetDim(0, xShape->GetDim(0));
    yShape->SetDim(1, xShape->GetDim(1));
    yShape->SetDim(2, outLength);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(DepthwiseConv1d).InferShape(InferShape4DepthwiseConv1d);
} // namespace ops
