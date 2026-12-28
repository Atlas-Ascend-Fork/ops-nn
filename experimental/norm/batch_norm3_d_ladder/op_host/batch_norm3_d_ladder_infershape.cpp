/**
 * Copyright (c) 2026 Chenxiupang and dhltat.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file batch_norm3_d_ladder_infershape.cpp
 * \brief BatchNorm3DLadder 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeBatchNorm3DLadder(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    const gert::Shape* scaleShape = context->GetInputShape(1);
    gert::Shape* yShape = context->GetOutputShape(0);
    gert::Shape* meanShape = context->GetOutputShape(1);
    gert::Shape* varianceShape = context->GetOutputShape(2);
    if (xShape == nullptr || scaleShape == nullptr || yShape == nullptr || meanShape == nullptr ||
        varianceShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *yShape = *xShape;
    *meanShape = *scaleShape;
    *varianceShape = *scaleShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(BatchNorm3DLadder).InferShape(InferShapeBatchNorm3DLadder);

} // namespace ops
