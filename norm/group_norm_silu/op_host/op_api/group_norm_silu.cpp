/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "group_norm_silu.h"
#include "aclnn_kernels/cast.h"
#include "opdev/platform.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/op_log.h"
#include "opdev/op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/make_op_executor.h"
#include "opdev/shape_utils.h"
#include "opdev/op_def.h"
#include "op_api/aclnn_util_nn.h"
#include "aclnn_kernels/common/op_error_check.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(GroupNormSilu);
OP_TYPE_REGISTER(GroupNormSwish);

const std::tuple<aclTensor*, aclTensor*, aclTensor*> GroupNormSilu(const aclTensor* x, const aclTensor* gamma,
                                                                   const aclTensor* beta, int64_t numGroups, float eps,
                                                                   bool activateSilu, aclOpExecutor* executor)
{
    L0_DFX(GroupNormSilu, x, gamma, beta, numGroups, eps, activateSilu);
    auto y = executor->AllocTensor(x->GetViewShape(), x->GetDataType(), x->GetViewFormat());
    auto nNum = (x->GetViewShape())[0];
    auto dtypeOut1 = x->GetDataType();
    const static NpuArch SOC_VERSION = GetCurrentPlatformInfo().GetCurNpuArch();
    // A2/A3 的 GroupNormSwish 用中心化方差，避免大均值下两个二阶矩相减产生负值。
    // 关闭激活时为普通组归一化，激活系数为 1 时与 SiLU 相同。
    const bool useSwish = SOC_VERSION == NpuArch::DAV_2201 && gamma != nullptr && beta != nullptr &&
                          x->GetViewShape().GetDimNum() <= 8 &&
                          (gamma->GetDataType() == x->GetDataType() || gamma->GetDataType() == DataType::DT_FLOAT) &&
                          (beta->GetDataType() == x->GetDataType() || beta->GetDataType() == DataType::DT_FLOAT);
    if (useSwish && (gamma->GetDataType() == DataType::DT_FLOAT || beta->GetDataType() == DataType::DT_FLOAT)) {
        dtypeOut1 = DataType::DT_FLOAT;
    }
    if (Ops::NN::AclnnUtil::IsRegbase(SOC_VERSION)) {
        if (gamma != nullptr) {
            dtypeOut1 = gamma->GetDataType();
        } else if (beta != nullptr) {
            dtypeOut1 = beta->GetDataType();
        }
    }
    auto mean = executor->AllocTensor(op::Shape({nNum, numGroups}), dtypeOut1, op::Format::FORMAT_ND);
    auto rstd = executor->AllocTensor(op::Shape({nNum, numGroups}), dtypeOut1, op::Format::FORMAT_ND);
    if (y == nullptr || mean == nullptr || rstd == nullptr) {
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "alloc output tensor failed.");
        return std::tie(y, mean, rstd);
    }
    if (useSwish) {
        // 对齐两个仿射参数的精度，以匹配 GroupNormSwish 的输入输出组合。
        auto weight = gamma->GetDataType() == dtypeOut1 ? gamma : l0op::Cast(gamma, dtypeOut1, executor);
        auto bias = beta->GetDataType() == dtypeOut1 ? beta : l0op::Cast(beta, dtypeOut1, executor);
        if (weight == nullptr || bias == nullptr) {
            return std::tuple(nullptr, nullptr, nullptr);
        }
        const char* dataFormat = "NCHW";
        const auto ret = ADD_TO_LAUNCHER_LIST_AICORE(GroupNormSwish, OP_INPUT(x, weight, bias),
                                                     OP_OUTPUT(y, mean, rstd),
                                                     OP_ATTR(numGroups, dataFormat, eps, activateSilu, 1.0F));
        OP_CHECK_ADD_TO_LAUNCHER_LIST_AICORE(ret != ACLNN_SUCCESS, return std::tuple(nullptr, nullptr, nullptr),
                                             "GroupNormSwish 加入执行队列失败。");
        if (dtypeOut1 != x->GetDataType()) {
            // 保持 A2/A3 公开接口的统计量类型不变。
            mean = const_cast<aclTensor*>(l0op::Cast(mean, x->GetDataType(), executor));
            rstd = const_cast<aclTensor*>(l0op::Cast(rstd, x->GetDataType(), executor));
        }
        return std::tie(y, mean, rstd);
    }
    auto retAicore = ADD_TO_LAUNCHER_LIST_AICORE(GroupNormSilu, OP_INPUT(x, gamma, beta), OP_OUTPUT(y, mean, rstd),
                                                 OP_ATTR(numGroups, eps, activateSilu));
    OP_CHECK_ADD_TO_LAUNCHER_LIST_AICORE(retAicore != ACLNN_SUCCESS, return std::tuple(nullptr, nullptr, nullptr),
                                         "GroupNormSilu add to aicore launch list failed.");
    return std::tie(y, mean, rstd);
}

} // namespace l0op
