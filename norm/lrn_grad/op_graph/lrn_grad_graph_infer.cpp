/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file lrn_grad_graph_infer.cpp
 * \brief Graph-side dtype inference of the LRNGrad operator (separate IMPL_OP chain)
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

namespace ops {
using namespace ge;

static constexpr int64_t IDX_0 = 0;

static ge::graphStatus InferDataTypeLRNGrad(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeLRNGrad");

    const ge::graphStatus ret = context->SetOutputDataType(IDX_0, context->GetInputDataType(IDX_0));

    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeLRNGrad");
    return ret;
}

IMPL_OP(LRNGrad).InferDataType(InferDataTypeLRNGrad);

}; // namespace ops
