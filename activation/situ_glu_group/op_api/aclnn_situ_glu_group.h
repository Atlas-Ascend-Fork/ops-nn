/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_LEVEL2_ACLNN_SITU_GLU_GROUP_H_
#define OP_API_INC_LEVEL2_ACLNN_SITU_GLU_GROUP_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnSituGluGroup的第一段接口，根据具体的计算流程，计算workspace大小。
 * @domain aclnn_ops_infer
 *
 * 算子功能：SiTU门控线性单元（SiTU Gated Linear Unit）激活。对输入x沿dim切分为门控（gate）与上路径（up），
 *           按SiTU公式计算输出，可选逐行乘weight并按groupIndex截断写出。
 *
 * 公式（activateLeft=true 时 gate 为前半、up 为后半；false 时相反）：
 *   situ_a = beta * tanh(gate / beta) * sigmoid(gate)
 *   up'    = linearBeta * tanh(up / linearBeta)   （linearBeta > 0 时，否则 up' = up）
 *   y      = situ_a * up'
 *
 * @param [in] x: 输入张量，dtype FLOAT/FLOAT16/BFLOAT16，ND，支持非连续；dim轴大小必须为偶数。
 * @param [in] weightOptional: 可选输入，逐行权重标量，dtype FLOAT；元素个数须等于x在dim轴之前各维的乘积。可传nullptr。
 * @param [in] groupIndexOptional: 可选输入，分组token数，dtype INT64，1维非空；语义由groupListType指定。可传nullptr。
 * @param [in] dim: 沿x切分的维度，取值范围[-x.dim(), x.dim()-1]。
 * @param [in] beta: SiTU门控缩放系数，float，必须为有限非零值。
 * @param [in] linearBeta: up路径线性tanh缩放系数，float，必须为有限值；<=0时up路径不做变换。
 * @param [in] activateLeft: 切分x时gate是否为前半部分。
 * @param [in] groupListType: groupIndex语义，0=cumsum模式，1=count模式。
 * @param [out] out:
 * 输出张量，dtype与x一致，dim轴大小为x的一半，其余维度与x一致；必须为连续Tensor，非连续out返回ACLNN_ERR_PARAM_INVALID(161002)。
 * @param [out] workspaceSize: 返回需要在Device侧申请的workspace大小。
 * @param [out] executor: 返回op执行器，包含算子计算流程。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnSituGluGroupGetWorkspaceSize(const aclTensor* x, const aclTensor* weightOptional,
                                                        const aclTensor* groupIndexOptional, int64_t dim, float beta,
                                                        float linearBeta, bool activateLeft, int64_t groupListType,
                                                        const aclTensor* out, uint64_t* workspaceSize,
                                                        aclOpExecutor** executor);

/**
 * @brief aclnnSituGluGroup的第二段接口，用于执行计算。
 * @param [in] workspace: 在Device侧申请的workspace内存起址。
 * @param [in] workspaceSize: 在Device侧申请的workspace大小，由第一段接口获取。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @param [in] stream: acl stream流。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnSituGluGroup(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                        aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_LEVEL2_ACLNN_SITU_GLU_GROUP_H_
