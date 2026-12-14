/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file flat_quant.cpp
 * \brief l0op wrapper for the FlatQuant operator (output allocation and AICore launch).
 */

#include "flat_quant.h"
#include "common/inc/op_host/op_const_def_nn.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/op_log.h"
#include "opdev/op_executor.h"
#include "opdev/make_op_executor.h"
#include "opdev/shape_utils.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "log/log.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(FlatQuant);

static std::tuple<aclTensor*, aclTensor*> FlatQuantAICore(const aclTensor* x, const aclTensor* kroneckerP1,
                                                          const aclTensor* kroneckerP2,
                                                          const aclTensor* groupListOptional, float clipRatio,
                                                          int64_t dstDtype, float dstTypeMax, int64_t groupListType,
                                                          aclTensor* out, aclTensor* quantScale,
                                                          aclOpExecutor* executor)
{
    L0_DFX(FlatQuantAICore, x, kroneckerP1, kroneckerP2, groupListOptional, clipRatio, dstDtype, dstTypeMax,
           groupListType, out, quantScale);
    auto retAicore = ADD_TO_LAUNCHER_LIST_AICORE(FlatQuant, OP_INPUT(x, kroneckerP1, kroneckerP2, groupListOptional),
                                                 OP_OUTPUT(out, quantScale),
                                                 OP_ATTR(clipRatio, dstDtype, dstTypeMax, groupListType));
    if (retAicore != ACLNN_SUCCESS) {
        OP_LOGE(retAicore, "FlatQuant add to aicore launch list failed.");
        return std::tuple(nullptr, nullptr);
    }
    return std::tie(out, quantScale);
}

const std::tuple<aclTensor*, aclTensor*> FlatQuant(const aclTensor* x, const aclTensor* kroneckerP1,
                                                   const aclTensor* kroneckerP2, const aclTensor* groupListOptional,
                                                   float clipRatio, int64_t dstDtype, float dstTypeMax,
                                                   int64_t groupListType, aclTensor* out, aclTensor* quantScale,
                                                   aclOpExecutor* executor)
{
    if (dstDtype != DataType::DT_FLOAT4_E2M1 && dstDtype != Ops::NN::DT_HIFLOAT4) {
        const bool isInt8Out = (dstDtype == DataType::DT_INT8);
        out = executor->AllocTensor(x->GetViewShape(), isInt8Out ? DataType::DT_INT8 : DataType::DT_INT4,
                                    x->GetViewFormat());
        if (out == nullptr) {
            // AllocTensor失败属执行期资源错误, 不复用EZ0004入参语义; 上报EZ1009(执行失败),
            // reason同步给出失败原因与用户侧处理动作, 支撑用户自闭环
            const std::vector<const char*> ez1009Key = {"opName", "reason"};
            const std::vector<const char*> ez1009Value = {
                "FlatQuant", "memory allocation for the output tensor failed; check the device memory usage, reduce "
                             "the tensor size or release unused device memory, then retry"};
            REPORT_PREDEFINED_ERR_MSG("EZ1009", ez1009Key, ez1009Value);
            return std::tuple(nullptr, nullptr);
        }
        int64_t dimM = x->GetViewShape().GetDim(0);
        if (!isInt8Out) {
            dstDtype = DataType::DT_INT32;
        }
        quantScale = executor->AllocTensor(op::Shape({dimM}), op::DataType::DT_FLOAT, op::Format::FORMAT_ND);
        if (quantScale == nullptr) {
            // AllocTensor失败属执行期资源错误, 不复用EZ0004入参语义; 上报EZ1009(执行失败),
            // reason同步给出失败原因与用户侧处理动作, 支撑用户自闭环
            const std::vector<const char*> ez1009Key = {"opName", "reason"};
            const std::vector<const char*> ez1009Value = {
                "FlatQuant", "memory allocation for quantScale failed; check the device memory usage, reduce the "
                             "tensor size or release unused device memory, then retry"};
            REPORT_PREDEFINED_ERR_MSG("EZ1009", ez1009Key, ez1009Value);
            return std::tuple(nullptr, nullptr);
        }
    }
    return FlatQuantAICore(x, kroneckerP1, kroneckerP2, groupListOptional, clipRatio, dstDtype, dstTypeMax,
                           groupListType, out, quantScale, executor);
}

} // namespace l0op
