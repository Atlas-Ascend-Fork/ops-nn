/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "op_common/log/log.h"
#include "register/op_impl_registry.h"
#include "l2_normalize_grad_graph_infer.h"

using namespace ge;

namespace ops {
ge::graphStatus InferDataType4L2NormalizeGrad(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return GRAPH_FAILED;
    }
    const DataType xDataType = context->GetInputDataType(0);
    if (xDataType != DT_FLOAT16 && xDataType != DT_FLOAT) {
        OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "x", Ops::Base::ToString(xDataType).c_str(),
                                  "float16 or float32");
        return GRAPH_FAILED;
    }
    const DataType yDataType = context->GetInputDataType(1);
    const DataType dyDataType = context->GetInputDataType(2);
    if (yDataType != xDataType || dyDataType != xDataType) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context->GetNodeName(), "x, y, dy",
                                               (Ops::Base::ToString(xDataType) + ", " + Ops::Base::ToString(yDataType) +
                                                ", " + Ops::Base::ToString(dyDataType))
                                                   .c_str(),
                                               "the dtypes of x, y and dy must all be the same");
        return GRAPH_FAILED;
    }
    if (context->SetOutputDataType(0, xDataType) != GRAPH_SUCCESS) {
        OP_LOGE(context, "Failed to set L2NormalizeGrad dx output dtype.");
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}

IMPL_OP(L2NormalizeGrad).InferDataType(InferDataType4L2NormalizeGrad);
} // namespace ops
