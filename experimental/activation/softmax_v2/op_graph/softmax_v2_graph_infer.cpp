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
 * \file softmax_v2_graph_infer.cpp
 * \brief Graph-mode dtype inference for SoftmaxV2.
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

namespace ops {
static constexpr int64_t IDX_0 = 0;

ge::graphStatus InferDataTypeSoftmaxV2(gert::InferDataTypeContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeSoftmaxV2");
    constexpr size_t HALF_TO_FLOAT_INDEX = 1;
    const auto* attrs = context->GetAttrs();
    const auto dtype = context->GetInputDataType(IDX_0);
    const bool* promote = (attrs != nullptr && attrs->GetAttrNum() > HALF_TO_FLOAT_INDEX) ?
                              attrs->GetBool(HALF_TO_FLOAT_INDEX) :
                              nullptr;
    context->SetOutputDataType(IDX_0,
                               (dtype == ge::DT_FLOAT16 && promote != nullptr && *promote) ? ge::DT_FLOAT : dtype);
    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeSoftmaxV2");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(SoftmaxV2).InferDataType(InferDataTypeSoftmaxV2);
} // namespace ops
