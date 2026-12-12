/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef COMMON_NN_MSDA_ACLNN_UTIL_H
#define COMMON_NN_MSDA_ACLNN_UTIL_H

#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/op_executor.h"

namespace Ops {
namespace NN {
namespace AclnnUtil {
struct MsdaContiguousInputs {
    const aclTensor* value;
    const aclTensor* spatialShape;
    const aclTensor* levelStartIndex;
    const aclTensor* location;
    const aclTensor* attnWeight;
};

inline static aclnnStatus MakeMsdaInputsContiguous(const aclTensor* value, const aclTensor* spatialShape,
                                                   const aclTensor* levelStartIndex, const aclTensor* location,
                                                   const aclTensor* attnWeight, aclOpExecutor* executor,
                                                   MsdaContiguousInputs& outputs)
{
    outputs.value = l0op::Contiguous(value, executor);
    CHECK_RET(outputs.value != nullptr, ACLNN_ERR_INNER_NULLPTR);
    outputs.spatialShape = l0op::Contiguous(spatialShape, executor);
    CHECK_RET(outputs.spatialShape != nullptr, ACLNN_ERR_INNER_NULLPTR);
    outputs.levelStartIndex = l0op::Contiguous(levelStartIndex, executor);
    CHECK_RET(outputs.levelStartIndex != nullptr, ACLNN_ERR_INNER_NULLPTR);
    outputs.location = l0op::Contiguous(location, executor);
    CHECK_RET(outputs.location != nullptr, ACLNN_ERR_INNER_NULLPTR);
    outputs.attnWeight = l0op::Contiguous(attnWeight, executor);
    CHECK_RET(outputs.attnWeight != nullptr, ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}
} // namespace AclnnUtil
} // namespace NN
} // namespace Ops

#endif // COMMON_NN_MSDA_ACLNN_UTIL_H
