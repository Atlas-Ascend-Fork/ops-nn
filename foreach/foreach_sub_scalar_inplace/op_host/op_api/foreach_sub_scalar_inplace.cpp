/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "foreach_sub_scalar_inplace.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(ForeachSubScalarInplace);

const aclTensorList* ForeachSubScalarInplace(const aclTensorList* x, const aclTensor* scalar, aclOpExecutor* executor)
{
    L0_DFX(ForeachSubScalarInplace, x, scalar);
    // In-place: x serves as both the input and the output.
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(ForeachSubScalarInplace, OP_INPUT(x, scalar), OP_OUTPUT(x));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID,
                               "ForeachSubScalarInplace ADD_TO_LAUNCHER_LIST_AICORE failed, ret=%d.",
                               static_cast<int32_t>(ret));
        return nullptr;
    }
    return x;
}
} // namespace l0op
