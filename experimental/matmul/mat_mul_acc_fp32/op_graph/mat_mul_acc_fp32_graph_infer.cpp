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
 * \file mat_mul_acc_fp32_graph_infer.cpp
 * \brief graph-mode dtype inference: the accumulator is always fp32 regardless of the fp16 inputs.
 *
 * Dtype inference only. Shape inference lives in op_host/mat_mul_acc_fp32_infershape.cpp, so the
 * InferShape callback is deliberately not registered here.
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

namespace ops {

static ge::graphStatus InferDataType4MatMulAccFp32(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "InferDataType4MatMulAccFp32 enter");
    // The accumulator is always fp32 regardless of the fp16 inputs.
    context->SetOutputDataType(0, ge::DT_FLOAT);
    OP_LOGD(context->GetNodeName(), "InferDataType4MatMulAccFp32 end");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(MatMulAccFp32).InferDataType(InferDataType4MatMulAccFp32);

} // namespace ops
