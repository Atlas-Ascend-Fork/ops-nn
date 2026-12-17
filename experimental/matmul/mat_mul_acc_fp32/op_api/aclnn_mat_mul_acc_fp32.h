/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_LEVEL2_ACLNN_MAT_MUL_ACC_FP32_H_
#define OP_API_INC_LEVEL2_ACLNN_MAT_MUL_ACC_FP32_H_

#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnMatMulAccFp32 的第一段接口，根据具体的计算流程，计算 workspace 大小。
 * @domain aclnn_math
 * 算子功能：fp16 输入、fp32 累加器输出的矩阵乘。
 * 计算公式：
 * $$ acc[M, N] = a[M, K] \times b[K, N] $$
 *
 * @param [in] a: 输入矩阵，npu device 侧 aclTensor，数据类型 FLOAT16，数据格式 ND，维度=2。
 * @param [in] b: 输入矩阵，npu device 侧 aclTensor，数据类型 FLOAT16，数据格式 ND，维度=2。
 * @param [in] acc: fp32 累加器输出，npu device 侧 aclTensor，数据类型 FLOAT，数据格式 ND，shape=[M, N]。
 * @param [out] workspaceSize: 返回用户需要在 npu device 侧申请的 workspace 大小。
 * @param [out] executor: 返回 op 执行器，包括算子计算流程。
 * @return aclnnStatus: 返回状态码
 */
ACLNN_API aclnnStatus aclnnMatMulAccFp32GetWorkspaceSize(const aclTensor* a, const aclTensor* b, aclTensor* acc,
                                                         uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnMatMulAccFp32 的第二段接口，用于执行计算。
 * @param [in] workspace: 在 npu device 侧申请的 workspace 内存起址。
 * @param [in] workspaceSize: 在 npu device 侧申请的 workspace 大小，由第一段接口获取。
 * @param [in] executor: op 执行器，包含了算子计算流程。
 * @param [in] stream: acl stream 流。
 * @return aclnnStatus: 返回状态码
 */
ACLNN_API aclnnStatus aclnnMatMulAccFp32(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                         const aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_LEVEL2_ACLNN_MAT_MUL_ACC_FP32_H_
