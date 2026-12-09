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
 * \file hardmax_infershape.cpp
 * \brief InferShape registration for HardMax: output shape follows input x.
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "graph/types.h"
#include "log/log.h"

namespace ops {

static ge::graphStatus InferShape4HardMax(gert::InferShapeContext* context)
{
    const gert::Shape* x_shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);

    gert::Shape* y_shape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, y_shape);

    *y_shape = *x_shape;
    OP_LOGI(context->GetNodeName(), "[InferShape] HardMax output0 dim_num=%zu", y_shape->GetDimNum());

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(HardMax).InferShape(InferShape4HardMax);

} // namespace ops
