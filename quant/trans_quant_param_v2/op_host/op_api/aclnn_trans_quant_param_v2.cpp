/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <acl/acl.h>
#include <dlfcn.h>

#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/tensor_view_utils.h"
#include "op_api/aclnn_util_nn.h"
#include "aclnn_trans_quant_param_v3.h"
#include "aclnn_trans_quant_param_v2.h"
#include "aclnnInner_trans_quant_param_v2.h"
#include "log/log.h"
#include "../trans_quant_param_v2_shape_utils.h"

using namespace op;

namespace {
// aclnn op_api层空指针失败出口统一上报EZ1011(nnopbase注册码, Arglist={functionName,paraName})。
// op_api编译单元带-DOP_LOG_LIBOPAPI_ONLY, log/log.h内OP_LOGE_WITHOUT_REPORT(opName版)不可见,
// 日志走始终可见的OP_LOGE_LIBOPAPI_REPORT。
void ReportNullPointerError(const char* functionName, const char* paraName)
{
    std::string funcName = functionName;
    std::string paramName = paraName;
    std::string msg = funcName + " failed because " + paramName + " cannot be a NULL pointer.";
    OP_LOGE_LIBOPAPI_REPORT(funcName.c_str(), "%s", msg.c_str());
    const std::vector<const char*> msgKey = {"functionName", "paraName"};
    const std::vector<const char*> msgValue = {funcName.c_str(), paramName.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1011", msgKey, msgValue);
}
} // namespace
#ifdef __cplusplus
extern "C" {
#endif

static const std::initializer_list<op::DataType> SCALE_TYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT};
static const std::initializer_list<op::DataType> OUT_TYPE_SUPPORT_LIST = {op::DataType::DT_UINT64,
                                                                          op::DataType::DT_INT64};

namespace {
static inline bool CheckNotNull(const aclTensor* scale, const aclTensor* out)
{
    OP_CHECK(scale != nullptr, ReportNullPointerError(__func__, "scale"), return false);
    OP_CHECK(out != nullptr, ReportNullPointerError(__func__, "out"), return false);
    return true;
}

static inline bool CheckDtypeValid(const aclTensor* scale, const aclTensor* offset, const aclTensor* out)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(scale, SCALE_TYPE_SUPPORT_LIST, return false);
    if (offset != nullptr) {
        OP_CHECK_DTYPE_NOT_MATCH(offset, op::DataType::DT_FLOAT, return false);
    }
    OP_CHECK_DTYPE_NOT_SUPPORT(out, OUT_TYPE_SUPPORT_LIST, return false);
    return true;
}
static inline bool CheckFormat(const aclTensor* scale, const aclTensor* offset, const aclTensor* out)
{
    bool formatValid = scale->GetStorageFormat() == op::Format::FORMAT_ND &&
                       out->GetStorageFormat() == op::Format::FORMAT_ND;
    if (offset != nullptr) {
        formatValid = formatValid && offset->GetStorageFormat() == op::Format::FORMAT_ND;
    }
    return formatValid;
}

static inline bool CheckShape(const aclTensor* scale, const aclTensor* offset, int64_t roundMode)
{
    bool isScaleVaild = (scale->GetViewShape().GetDimNum() == 1 && scale->GetViewShape().GetDim(0) > 0);
    if (Ops::NN::AclnnUtil::IsRegbase()) {
        // 2是scale的shape维度，此时shape为(g, n), (1, n), g为gmm的分组数，n为matmul的右矩阵的n
        if (!(isScaleVaild || (scale->GetViewShape().GetDimNum() == 2 && scale->GetViewShape().GetDim(0) > 0 &&
                               scale->GetViewShape().GetDim(1) > 0))) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON("aclnnTransQuantParamV2", "scale",
                                                  op::ToString(scale->GetViewShape()).GetString(),
                                                  "dim values of scale should be greater than 0");
            return false;
        }
    } else {
        // 2是scale的shape维度，此时shape为(1, n)，n为matmul的右矩阵的n
        if (!(isScaleVaild || (scale->GetViewShape().GetDimNum() == 2 && scale->GetViewShape().GetDim(0) == 1 &&
                               scale->GetViewShape().GetDim(1) > 0))) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON("aclnnTransQuantParamV2", "scale",
                                                  op::ToString(scale->GetViewShape()).GetString(),
                                                  "shape of scale only supports (n,) and (1,n)");
            return false;
        }
    }
    uint32_t scaleLength = 0;
    OP_CHECK(Ops::NN::TransQuantParamV2::GetCheckedElementCount(scale->GetViewShape(), scaleLength),
             OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON("aclnnTransQuantParamV2", "scale",
                                                   op::ToString(scale->GetViewShape()).GetString(),
                                                   "the element count must be in [1, UINT32_MAX]"),
             return false);
    if (offset != nullptr) {
        bool isOffsetVaild = (offset->GetViewShape().GetDimNum() == 1 && offset->GetViewShape().GetDim(0) > 0) ||
                             (offset->GetViewShape().GetDimNum() == 2 && offset->GetViewShape().GetDim(0) == 1 &&
                              offset->GetViewShape().GetDim(1) > 0);
        if (isOffsetVaild == false) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON("aclnnTransQuantParamV2", "offset",
                                                  op::ToString(offset->GetViewShape()).GetString(),
                                                  "shape of offset only supports (n,) and (1,n)");
            return false;
        }
        uint32_t offsetLength = 0;
        OP_CHECK(Ops::NN::TransQuantParamV2::GetCheckedElementCount(offset->GetViewShape(), offsetLength),
                 OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON("aclnnTransQuantParamV2", "offset",
                                                       op::ToString(offset->GetViewShape()).GetString(),
                                                       "the element count must be in [1, UINT32_MAX]"),
                 return false);
        if (offset->GetViewShape().GetDimNum() == 1) {
            int64_t scaleDimValue = scale->GetViewShape().GetDim(0);
            int64_t offsetDimValue = offset->GetViewShape().GetDim(0);
            if (scaleDimValue > 1 && offsetDimValue > 1 && scaleDimValue != offsetDimValue) {
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    "aclnnTransQuantParamV2", "scale", std::to_string(scaleDimValue).c_str(),
                    "scale and offset should be the same when both are greater than 1");
                return false;
            }
        }
    }
    if (roundMode != 0 && roundMode != 1) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnTransQuantParamV2", "roundMode", std::to_string(roundMode).c_str(),
                                              "roundMode only supports 0 and 1");
        return false;
    }
    return true;
}

static aclnnStatus CheckParams(const aclTensor* scale, const aclTensor* offset, int64_t roundMode, const aclTensor* out)
{
    // 1. 检查参数是否为空指针
    OP_CHECK(CheckNotNull(scale, out),
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_NULLPTR, "Check CheckNotNull(scale, out) failed in %s.", __func__),
             return ACLNN_ERR_PARAM_NULLPTR);

    // 2. 检查输入的数据类型是否在API支持的数据类型范围之内，需要根据api定义校验
    OP_CHECK(CheckDtypeValid(scale, offset, out),
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "Check CheckDtypeValid(scale, offset, out) failed in %s.",
                                    __func__),
             return ACLNN_ERR_PARAM_INVALID);

    // 3. 检查format是否符合要求
    OP_CHECK(CheckFormat(scale, offset, out),
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "Check CheckFormat(scale, offset, out) failed in %s.",
                                    __func__),
             return ACLNN_ERR_PARAM_INVALID);

    // 4. 检查shape是否符合要求
    OP_CHECK(CheckShape(scale, offset, roundMode),
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "Check CheckShape(scale, offset, roundMode) failed in %s.",
                                    __func__),
             return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(IsContiguous(out), OP_LOGE(ACLNN_ERR_PARAM_INVALID, "out must be a contiguous tensor."),
             return ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}
} // namespace

aclnnStatus aclnnTransQuantParamV2GetWorkspaceSize(const aclTensor* scale, const aclTensor* offset,
                                                   const aclTensor* out, uint64_t* workspaceSize,
                                                   aclOpExecutor** executor)
{
    auto ret = CheckParams(scale, offset, 0, out);
    OP_CHECK(ret == ACLNN_SUCCESS,
             OP_LOGE_WITHOUT_REPORT(ret, "Check ret == ACLNN_SUCCESS failed after CheckParams() in %s.", __func__),
             return ret);
    auto outX = const_cast<aclTensor*>(out);
    outX->SetDataType(op::DataType::DT_UINT64);
    return aclnnInnerTransQuantParamV2GetWorkspaceSize(scale, offset, 0, outX, workspaceSize, executor);
}

aclnnStatus aclnnTransQuantParamV3GetWorkspaceSize(const aclTensor* scale, const aclTensor* offset, int64_t roundMode,
                                                   const aclTensor* out, uint64_t* workspaceSize,
                                                   aclOpExecutor** executor)
{
    auto ret = CheckParams(scale, offset, roundMode, out);
    OP_CHECK(ret == ACLNN_SUCCESS,
             OP_LOGE_WITHOUT_REPORT(ret, "Check ret == ACLNN_SUCCESS failed after CheckParams() in %s.", __func__),
             return ret);
    auto outX = const_cast<aclTensor*>(out);
    outX->SetDataType(op::DataType::DT_UINT64);
    return aclnnInnerTransQuantParamV2GetWorkspaceSize(scale, offset, roundMode, outX, workspaceSize, executor);
}

aclnnStatus aclnnTransQuantParamV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                   const aclrtStream stream)
{
    return aclnnInnerTransQuantParamV2(workspace, workspaceSize, executor, stream);
}

aclnnStatus aclnnTransQuantParamV3(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                   const aclrtStream stream)
{
    return aclnnInnerTransQuantParamV2(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
