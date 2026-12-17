/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "mat_mul_acc_fp32.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/make_op_executor.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(MatMulAccFp32);

static const aclTensor* MatMulAccFp32AiCore(const aclTensor* a, const aclTensor* b, const aclTensor* acc,
                                            aclOpExecutor* executor)
{
    L0_DFX(MatMulAccFp32AiCore, a, b, acc);
    // MatMulAccFp32 is the op type; a/b are inputs, acc is the fp32 accumulator output.
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(MatMulAccFp32, OP_INPUT(a, b), OP_OUTPUT(acc));
    OP_CHECK(ret == ACLNN_SUCCESS,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "MatMulAccFp32AiCore ADD_TO_LAUNCHER_LIST_AICORE failed."),
             return nullptr);
    return acc;
}

const aclTensor* MatMulAccFp32(const aclTensor* a, const aclTensor* b, aclOpExecutor* executor)
{
    // acc shape is [M, N]: M = a.dim0, N = b.dim1. dtype is always fp32.
    op::Shape accShape;
    accShape.AppendDim(a->GetViewShape().GetDim(0));
    accShape.AppendDim(b->GetViewShape().GetDim(1));
    const aclTensor* acc = executor->AllocTensor(accShape, ge::DT_FLOAT);
    if (acc == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "MatMulAccFp32 alloc output failed.");
        return nullptr;
    }
    return MatMulAccFp32AiCore(a, b, acc, executor);
}

} // namespace l0op
