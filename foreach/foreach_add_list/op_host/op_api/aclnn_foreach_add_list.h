/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OP_API_INC_ACLNN_FOREACH_ADD_LIST_H_
#define OP_API_INC_ACLNN_FOREACH_ADD_LIST_H_

#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnForeachAddList的第一段接口，根据具体的计算流程，计算workspace大小。
 * 功能描述：对两个输入张量列表按alpha系数相加后输出。
 * 计算公式：out_{i}=x1_{i}+alpha*x2_{i}
 * @domain aclnnop_math
 * @param [in]   x1              输入张量列表，数据格式为ND。
 *                               支持FLOAT、FLOAT16、BFLOAT16、INT32、INT16、INT8、UINT8。
 *                               Ascend 350、Ascend 950PR&950DT、Ascend 960DT和Ascend 960PR系列产品还支持INT64。
 * @param [in]   x2              输入张量列表，数据类型和各张量的形状与x1一致。
 * @param [in]   alpha           单元素张量，支持FLOAT、FLOAT16、INT32、INT64。
 *                               当x1为INT64时，alpha支持INT32和INT64，按INT64参与计算。
 * @param [in]   out             输出张量列表，数据类型和各张量的形状与x1一致。
 * @param [out]  workspaceSize   返回用户需要在npu device侧申请的workspace大小。
 * @param [out]  executor        返回op执行器，包含了算子计算流程。
 * @return       aclnnStatus     返回状态码
 */
ACLNN_API aclnnStatus aclnnForeachAddListGetWorkspaceSize(const aclTensorList* x1, const aclTensorList* x2,
                                                          const aclTensor* alpha, aclTensorList* out,
                                                          uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnForeachAddList的第二段接口，用于执行计算。
 */
ACLNN_API aclnnStatus aclnnForeachAddList(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                          aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_ACLNN_FOREACH_ADD_LIST_H_
