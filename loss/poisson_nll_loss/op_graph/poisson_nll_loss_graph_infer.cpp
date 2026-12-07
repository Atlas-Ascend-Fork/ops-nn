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
 * \file poisson_nll_loss_graph_infer.cpp
 * \brief PoissonNllLoss 算子输出数据类型推导
 *
 * 输出 loss 与 input_x 同类型，target 必须与 input_x 同类型。
 * 使用 IMPL_OP(PoissonNllLoss) 独立注册 InferDataType，
 * 与 op_host 侧 IMPL_OP_INFERSHAPE 的 InferShape 注册并列存在、互不冲突。
 */
#include "op_common/log/log.h"
#include "register/op_impl_registry.h"
#include "poisson_nll_loss_graph_infer.h"

using namespace ge;

namespace ops {
ge::graphStatus InferDataType4PoissonNllLoss(gert::InferDataTypeContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE_WITH_INVALID_INPUT("PoissonNllLoss", "context"), return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "InferDataType4PoissonNllLoss enter");
    const DataType inputDtype = context->GetInputDataType(0);
    const DataType targetDtype = context->GetInputDataType(1);
    if (inputDtype != DT_FLOAT16 && inputDtype != DT_FLOAT) {
        OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "input_x", Ops::Base::ToString(inputDtype).c_str(),
                                  "float16 or float32");
        return ge::GRAPH_FAILED;
    }
    if (targetDtype != inputDtype) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            context->GetNodeName(), "input_x, target",
            (Ops::Base::ToString(inputDtype) + ", " + Ops::Base::ToString(targetDtype)).c_str(),
            "the dtype of target must be the same as input_x");
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, inputDtype);
    OP_LOGD(context->GetNodeName(), "InferDataType4PoissonNllLoss end");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(PoissonNllLoss).InferDataType(InferDataType4PoissonNllLoss);
} // namespace ops
