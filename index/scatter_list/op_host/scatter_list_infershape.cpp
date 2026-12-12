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
 * \file scatter_list_infershape.cpp
 * \brief
 */
#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;
namespace ops {
static graphStatus InferDataType4ScatterList(gert::InferDataTypeContext* context)
{
    auto var_dtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, var_dtype);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferShape4ScatterList(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do Infershape of ScatterList.");
    auto output_num = context->GetComputeNodeOutputNum();
    for (size_t i = 0U; i < output_num; ++i) {
        auto x_shape = context->GetInputShape(i);
        auto y_shape = context->GetOutputShape(i);
        if ((x_shape == nullptr) || (y_shape == nullptr)) {
            return ge::GRAPH_FAILED;
        }
        *y_shape = *x_shape;
    }
    OP_LOGD(context->GetNodeName(), "End to do Infershape of ScatterList.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ScatterList).InferShape(InferShape4ScatterList).InferDataType(InferDataType4ScatterList);
} // namespace ops
