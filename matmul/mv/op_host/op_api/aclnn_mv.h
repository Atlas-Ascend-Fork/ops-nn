/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_LEVEL2_ACLNN_MV_H_
#define OP_API_INC_LEVEL2_ACLNN_MV_H_

#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnMv的第一段接口，根据具体的计算流程，计算workspace大小。
 * @domain aclnn_ops_infer
 *
 * 算子功能： 计算矩阵input与向量vec的乘积
 * @param [in] self: npu device侧的aclTensor，数据类型支持FLOAT16、BFLOAT16、FLOAT类型。支持
 * [非连续的Tensor](#)，shape为n*m的二维张量，数据格式支持ND([参考](#))。
 * @param [in] vec: npu device侧的aclTensor。数据类型支持FLOAT16、BFLOAT16、FLOAT类型，且数据类型与
 * self保持一致。支持[非连续的Tensor](#)，shape为长度为m的一维张量，数据格式支持ND([参考](#))。
 * @param [in] out: npu
 * device侧的aclTensor，数据类型支持FLOAT16、BFLOAT16、FLOAT类型，且数据类型与self
 * 保持一致。支持[非连续的Tensor](#)，shape为长度为n的一维张量，数据格式支持ND([参考](#))。
 * @param [in] cubeMathType(INT8, 计算输入)：INT8类型的枚举值，用于指定Cube单元的计算逻辑。支持的枚举值如下：
 * 0：KEEP_DTYPE，保持输入数据类型进行计算。
 * 1：ALLOW_FP32_DOWN_PRECISION，允许将输入数据降精度计算。
 * 2：USE_FP16，支持将输入降精度至FLOAT16计算。
 * 3：USE_HF32，支持将输入降精度至HFLOAT32计算。
 * 4：USE_FP32_ADD，使用FLOAT32累加计算。
 * 芯片差异化约束：
 * Atlas训练系列产品、Atlas推理系列产品：不支持BFLOAT16；输入为FLOAT32时不支持0；不支持3；
 * 不支持4；输入为FLOAT32时1转换为FLOAT16计算，输入为其他数据类型时不做处理。
 * Atlas A2系列产品、Atlas A3系列产品、Ascend 950PR&950DT系列产品：输入为BFLOAT16时不支持2；
 * 输入非FLOAT32时不支持3；输入为FLOAT32时1转换为HFLOAT32计算，输入为其他数据类型时不做处理。
 * Atlas A2系列产品、Atlas A3系列产品：4内部按0（KEEP_DTYPE）处理，计算结果与0一致。
 * @param [out] workspaceSize: 返回用户需要在npu device侧申请的workspace大小。
 * @param [out] executor: 返回op执行器，包含算子计算流程。
 * @return aclnnStatus: 返回状态码
 */
ACLNN_API aclnnStatus aclnnMvGetWorkspaceSize(const aclTensor* self, const aclTensor* vec, aclTensor* out,
                                              int8_t cubeMathType, uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief: aclnnMv的第二段接口，用于执行计算
 *
 * 算子功能： 计算矩阵input与向量vec的乘积
 * @param [in] workspace: 在npu device侧申请的workspace内存地址。
 * @param [in] workspaceSize: 在npu device侧申请的workspace大小，由第一段接口aclnnMvGetWorkspaceSize获取。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @param [in] stream: acl stream流。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnMv(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_LEVEL2_ACLNN_MV_H_
