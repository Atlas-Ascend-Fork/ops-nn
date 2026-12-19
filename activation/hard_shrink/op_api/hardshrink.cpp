/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "hardshrink.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/data_type_utils.h"
#include "aclnn_kernels/common/op_error_check.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(HardShrink);

const aclTensor* HardShrink(const aclTensor* input, float lambd, aclOpExecutor* executor)
{
    L0_DFX(HardShrink, input, lambd);

    auto output = executor->AllocTensor(input->GetViewShape(), input->GetDataType(), Format::FORMAT_ND);
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(HardShrink, OP_INPUT(input), OP_OUTPUT(output), OP_ATTR(lambd));
    // LCOV_EXCL_START: UT 环境的 CreatAiCoreKernelLauncher stub 恒返回 ACLNN_SUCCESS，该防御分支 UT 不可达
    OP_CHECK(ret == ACL_SUCCESS,
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "HardShrinkAiCore ADD_TO_LAUNCHER_LIST_AICORE failed."),
             return nullptr);
    // LCOV_EXCL_STOP
    return output;
}
} // namespace l0op
