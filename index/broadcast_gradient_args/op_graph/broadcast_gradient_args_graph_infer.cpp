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
 * \file broadcast_gradient_args_graph_infer.cpp
 * \brief BroadcastGradientArgs graph InferDataType implementation
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

namespace ops {
static constexpr size_t BROADCASTGRADIENTARGS_IN_IDX_X1 = 0;
static constexpr size_t BROADCASTGRADIENTARGS_IN_IDX_X2 = 1;
static constexpr size_t BROADCASTGRADIENTARGS_OUT_IDX_Y1 = 0;
static constexpr size_t BROADCASTGRADIENTARGS_OUT_IDX_Y2 = 1;

ge::graphStatus InferDataType4BroadcastGradientArgs(gert::InferDataTypeContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    auto y1_dtype = context->GetInputDataType(BROADCASTGRADIENTARGS_IN_IDX_X1);
    auto y2_dtype = context->GetInputDataType(BROADCASTGRADIENTARGS_IN_IDX_X2);
    context->SetOutputDataType(BROADCASTGRADIENTARGS_OUT_IDX_Y1, y1_dtype);
    context->SetOutputDataType(BROADCASTGRADIENTARGS_OUT_IDX_Y2, y2_dtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(BroadcastGradientArgs).InferDataType(InferDataType4BroadcastGradientArgs);
} // namespace ops
