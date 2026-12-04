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
 * \file hard_sigmoid_graph_infer.cpp
 * \brief HardSigmoid graph infer resource.
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

namespace ops {
using namespace ge;

static constexpr int64_t IDX_0 = 0;

ge::graphStatus InferDataTypeHardSigmoid(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeHardSigmoid");
    const ge::DataType dtype = context->GetInputDataType(IDX_0);
    OP_CHECK_IF(dtype != DT_FLOAT && dtype != DT_FLOAT16 && dtype != DT_BF16 && dtype != DT_INT32,
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "input_x", Ops::Base::ToString(dtype).c_str(),
                                          "DT_FLOAT, DT_FLOAT16, DT_BF16, DT_INT32"),
                return GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeHardSigmoid");
    return context->SetOutputDataType(IDX_0, dtype);
}

IMPL_OP(HardSigmoid).InferDataType(InferDataTypeHardSigmoid);

} // namespace ops
