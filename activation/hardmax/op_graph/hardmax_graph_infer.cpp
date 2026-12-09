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
 * \file hardmax_graph_infer.cpp
 * \brief HardMax InferDataType: output dtype follows input x, input dtype only supports float16 and float32.
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "graph/types.h"
#include "log/log.h"
#include "util/shape_util.h"

namespace ops {

ge::graphStatus InferDataType4HardMax(gert::InferDataTypeContext* context)
{
    const ge::DataType x_dtype = context->GetInputDataType(0);
    if (x_dtype != ge::DT_FLOAT16 && x_dtype != ge::DT_FLOAT) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "x", Ops::Base::ToString(x_dtype),
                                              "x only supports DT_FLOAT16 and DT_FLOAT");
        return ge::GRAPH_FAILED;
    }
    if (context->SetOutputDataType(0, x_dtype) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "failed to set output0 dtype=%d", static_cast<int>(x_dtype));
        return ge::GRAPH_FAILED;
    }
    OP_LOGI(context->GetNodeName(), "[InferDataType] HardMax output0 dtype=%d", static_cast<int>(x_dtype));

    return ge::GRAPH_SUCCESS;
}

IMPL_OP(HardMax).InferDataType(InferDataType4HardMax);

} // namespace ops
