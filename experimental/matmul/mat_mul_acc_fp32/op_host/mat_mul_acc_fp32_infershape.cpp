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
 * \file mat_mul_acc_fp32_infershape.cpp
 * \brief acc = [M, N]: M from a's rows, N from b's columns.
 *
 * Shape inference only. The dtype inference lives in op_graph/mat_mul_acc_fp32_graph_infer.cpp
 * (op_graph is the mandated location for dtype inference). Both files must exist, but they must not
 * register the same callback twice: registering both shape and dtype inference from both
 * translation units is a duplicate registration for the same Op.
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;
namespace ops {

static graphStatus InferShape4MatMulAccFp32(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "InferShape4MatMulAccFp32 enter");
    const gert::Shape* aShape = context->GetInputShape(0);
    const gert::Shape* bShape = context->GetInputShape(1);
    gert::Shape* accShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, aShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, bShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, accShape);

    // a: [M, K], b: [K, N] -> acc: [M, N]
    const size_t rankA = aShape->GetDimNum();
    const size_t rankB = bShape->GetDimNum();
    OP_CHECK_IF(rankA != 2 || rankB != 2,
                OP_LOGE(context->GetNodeName(), "a/b must be 2-D, got rank %zu / %zu", rankA, rankB),
                return GRAPH_FAILED);
    const int64_t m = aShape->GetDim(0);
    const int64_t n = bShape->GetDim(1);
    accShape->SetDimNum(2);
    accShape->SetDim(0, m);
    accShape->SetDim(1, n);
    OP_LOGD(context->GetNodeName(), "InferShape4MatMulAccFp32 end");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MatMulAccFp32).InferShape(InferShape4MatMulAccFp32);

} // namespace ops
