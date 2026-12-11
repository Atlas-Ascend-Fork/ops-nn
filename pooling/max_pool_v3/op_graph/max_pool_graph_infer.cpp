/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "log/log.h"
#include "register/op_impl_registry.h"

namespace ops {
ge::graphStatus InferDataTypeForMaxPoolGraph(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MaxPool", "Graph infer-dtype context is null.");
        return ge::GRAPH_FAILED;
    }
    // MaxPool's output inherits the input dtype, as in MaxPoolV2 and MaxPoolV3.
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(MaxPool).InferDataType(InferDataTypeForMaxPoolGraph);
} // namespace ops
