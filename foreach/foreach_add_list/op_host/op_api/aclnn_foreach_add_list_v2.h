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
 * \file aclnn_foreach_add_list_v2.h
 * \brief
 */

#ifndef OP_API_INC_ACLNN_FOREACH_ADD_LIST_V2_H_
#define OP_API_INC_ACLNN_FOREACH_ADD_LIST_V2_H_

#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnForeachAddListV2的第一段接口，根据具体的计算流程，计算workspace大小。
 * 功能描述：两个Tensor列表中的元素逐个相加，并返回一个新的Tensor列表。可以通过设置alpha参数来调整相加的系数。
 * 计算公式：
 * out_{i}=x1_{i}+x2_{i}*alpha
 * @domain aclnnop_math
 * 参数描述：
 * @param [in]   x1              输入张量列表，数据格式为ND。
 *                               支持FLOAT、FLOAT16、BFLOAT16、INT32、INT16、INT8、UINT8。
 *                               Ascend 350、Ascend 950PR&950DT、Ascend 960DT和Ascend 960PR系列产品还支持INT64。
 * @param [in]   x2              输入张量列表，数据类型和各张量的形状与x1一致。
 * @param [in]   alpha           标量，支持FLOAT、FLOAT16、INT32、DOUBLE、INT64。
 *                               当x1为INT64时，alpha支持INT32和INT64，按INT64参与计算。
 * @param [in]   out             输出张量列表，数据类型和各张量的形状与x1一致。
 * @param [out]  workspaceSize   返回用户需要在npu device侧申请的workspace大小。
 * @param [out]  executor         返回op执行器，包含了算子计算流程。
 * @return       aclnnStatus      返回状态码
 */
ACLNN_API aclnnStatus aclnnForeachAddListV2GetWorkspaceSize(const aclTensorList* x1, const aclTensorList* x2,
                                                            const aclScalar* alpha, aclTensorList* out,
                                                            uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnForeachAddListV2的第二段接口，用于执行计算。
 * 功能描述：两个Tensor列表中的元素逐个相加，并返回一个新的Tensor列表。可以通过设置alpha参数来调整相加的系数。
 * 计算公式：
 * out_{i}=x1_{i}+x2_{i}*alpha
 * @domain aclnnop_math
 * 参数描述：
 * param [in] workspace: 在npu device侧申请的workspace内存起址。
 * param [in] workspaceSize: 在npu device侧申请的workspace大小，由第一段接口aclnnForeachAddListV2GetWorkspaceSize获取。
 * param [in] stream: acl stream流。
 * param [in] executor: op执行器，包含了算子计算流程。
 * return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnForeachAddListV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                            aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
