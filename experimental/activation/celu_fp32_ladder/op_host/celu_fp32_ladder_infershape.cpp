/**
 * Copyright (c) 2026 sohnkee and dhltat.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file celu_fp32_ladder_infershape.cpp
 * \brief CeluFp32Ladder 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "error_util.h"

namespace ops {
static ge::graphStatus InferShapeCeluFp32Ladder(gert::InferShapeContext* context)
{
    const auto* input = context->GetInputShape(0);
    OP_CHECK_NULL_EXEC_FAILURE(context, input, "x shape is null");
    auto* output = context->GetOutputShape(0);
    OP_CHECK_NULL_EXEC_FAILURE(context, output, "y shape is null");
    *output = *input;
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(CeluFp32Ladder).InferShape(InferShapeCeluFp32Ladder);
} // namespace ops
