/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_CHUNK_LOSS_H_
#define OP_API_INC_CHUNK_LOSS_H_

#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnChunkLoss的第一段接口，根据计算流程计算workspace大小并生成执行器。
 * @domain aclnn_ops_train
 * 算子功能：融合计算语言模型头线性变换与稀疏交叉熵，并返回对隐状态的梯度（不计算weight梯度）。
 *
 * @param [in] hidden(const aclTensor*): 一个chunk的隐状态。数据类型支持FLOAT16、BFLOAT16，数据格式支持ND，
 * shape为[M, H]，支持非连续Tensor。
 * @param [in] weight(const aclTensor*): 语言模型头投影权重。数据类型与hidden一致，数据格式支持ND，shape为[V, H]，
 * 支持非连续Tensor；最后一维须与hidden最后一维相等，不包含bias。
 * @param [in] labels(const aclTensor*): 已与hidden对齐的目标token索引。数据类型支持INT64，数据格式支持ND，
 * shape为[M]，支持非连续Tensor。等于ignoreIndex的元素不计入loss且对应dH行为0；其余元素取值范围为[0, V)。
 * @param [in] alpha(double): 损失归一化系数。须为有限正数，转换为FLOAT32后仍须为有限数且大于0。
 * @param [in] ignoreIndex(int64_t): 不参与loss与dH计算的标签值。
 * @param [out] loss(aclTensor*): 标量损失。数据类型支持FLOAT，数据格式支持ND，shape仅支持零维标量[]，
 * 支持非连续Tensor。
 * @param [out] maxOut(aclTensor*): 逐token词表得分最大值（online softmax状态）。数据类型支持FLOAT，
 * 数据格式支持ND，shape为[M]，支持非连续Tensor。
 * @param [out] sumOut(aclTensor*): 逐token稳定化指数和（online softmax状态）。数据类型支持FLOAT，
 * 数据格式支持ND，shape为[M]，支持非连续Tensor。
 * @param [out] dH(aclTensor*): 对hidden的梯度。数据类型与hidden一致，数据格式支持ND，shape为[M, H]，
 * 支持非连续Tensor。
 * @param [out] workspaceSize(uint64_t*): 返回用户需要在NPU Device侧申请的workspace大小。
 * @param [out] executor(aclOpExecutor**): 返回算子执行器，包含算子计算流程。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnChunkLossGetWorkspaceSize(const aclTensor* hidden, const aclTensor* weight,
                                                     const aclTensor* labels, double alpha, int64_t ignoreIndex,
                                                     aclTensor* loss, aclTensor* maxOut, aclTensor* sumOut,
                                                     aclTensor* dH, uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnChunkLoss的第二段接口，用于执行计算。
 * @param [in] workspace(void*): 在NPU Device侧申请的workspace内存地址。
 * @param [in] workspaceSize(uint64_t): 在NPU Device侧申请的workspace大小，由第一段接口获取。
 * @param [in] executor(aclOpExecutor*): 算子执行器，包含算子计算流程。
 * @param [in] stream(aclrtStream): ACL Stream流。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnChunkLoss(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                     aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_CHUNK_LOSS_H_
