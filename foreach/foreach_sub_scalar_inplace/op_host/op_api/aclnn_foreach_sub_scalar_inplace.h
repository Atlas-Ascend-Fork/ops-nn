/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OP_API_INC_ACLNN_FOREACH_SUB_SCALAR_INPLACE_H_
#define OP_API_INC_ACLNN_FOREACH_SUB_SCALAR_INPLACE_H_

#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnForeachSubScalarInplace的第一段接口，根据具体的计算流程，计算workspace大小。
 * 功能描述：原地更新输入张量列表，对每个张量逐元素减去同一个标量。
 * 计算公式：x_{i}=x_{i}-scalar
 * @domain aclnnop_math
 * @param [in]   xRef            输入/输出Tensor列表，数据类型支持FLOAT，FLOAT16，INT32，BFLOAT16。数据格式支持ND。
 * @param [in]   scalar          输入Scalar Tensor，元素个数为1。
 *                               数据类型与xRef的对应关系：xRef为FLOAT/FLOAT16/INT32时保持一致，xRef为BFLOAT16时为FLOAT。
 * @param [out]  workspaceSize   返回用户需要在npu device侧申请的workspace大小。
 * @param [out]  executor        返回op执行器，包含了算子计算流程。
 * @return       aclnnStatus     返回状态码
 */
ACLNN_API aclnnStatus aclnnForeachSubScalarInplaceGetWorkspaceSize(aclTensorList* xRef, const aclTensor* scalar,
                                                                   uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnForeachSubScalarInplace的第二段接口，用于执行计算。
 */
ACLNN_API aclnnStatus aclnnForeachSubScalarInplace(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                                   aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_ACLNN_FOREACH_SUB_SCALAR_INPLACE_H_
