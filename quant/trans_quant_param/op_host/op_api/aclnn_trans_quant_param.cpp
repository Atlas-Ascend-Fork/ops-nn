/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclnn_trans_quant_param.h"

#include <limits>
#include <vector>

#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "quant_util.h"
#include "log/log.h"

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

namespace {
static const size_t ALIGN_NUM = 16;

static aclnnStatus CheckQuantParam(const float* offsetArray, uint64_t offsetSize, const float* scaleArray,
                                   uint64_t scaleSize)
{
    if (offsetArray != nullptr) {
        if (offsetSize < 1) {
            OP_LOGE_FOR_INVALID_LISTSIZE("aclnnTransQuantParam", "offsetSize", std::to_string(offsetSize).c_str(),
                                         "at least 1");
            return ACLNN_ERR_PARAM_INVALID;
        }
    } else {
        if (offsetSize != 0) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnTransQuantParam", "offsetSize",
                                                  std::to_string(offsetSize).c_str(),
                                                  "when offsetArray is nullptr, offsetSize must be 0");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    if (scaleArray != nullptr) {
        if (scaleSize < 1) {
            OP_LOGE_FOR_INVALID_LISTSIZE("aclnnTransQuantParam", "scaleSize", std::to_string(scaleSize).c_str(),
                                         "at least 1");
            return ACLNN_ERR_PARAM_INVALID;
        }
    } else {
        ReportNullPointerError(__func__, "scaleArray");
        return ACLNN_ERR_PARAM_NULLPTR;
    }

    if (scaleSize == 0 && offsetSize == 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnTransQuantParam", "scaleSize/offsetSize", "0",
                                              "offsetSize and scaleSize must not both be 0");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}
}; // namespace

aclnnStatus aclnnTransQuantParam(const float* scaleArray, uint64_t scaleSize, const float* offsetArray,
                                 uint64_t offsetSize, uint64_t** quantParam, uint64_t* quantParamSize)
{
    // 空指针等内部失败码透传, 不被外层统一覆盖为161002, 保证返回码与EZ1011上报语义一致
    aclnnStatus ret = CheckQuantParam(offsetArray, offsetSize, scaleArray, scaleSize);
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }
    OP_CHECK(quantParam != nullptr, ReportNullPointerError(__func__, "quantParam"), return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK(quantParamSize != nullptr, ReportNullPointerError(__func__, "quantParamSize"),
             return ACLNN_ERR_PARAM_NULLPTR);

    constexpr uint64_t maxAlignedSize = (std::numeric_limits<size_t>::max() / sizeof(uint64_t) / ALIGN_NUM) * ALIGN_NUM;
    const uint64_t outputSize = scaleSize > offsetSize ? scaleSize : offsetSize;
    OP_CHECK(outputSize <= maxAlignedSize,
             OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnTransQuantParam", "scaleSize/offsetSize",
                                                   std::to_string(outputSize).c_str(),
                                                   "the aligned output byte count exceeds the addressable range"),
             return ACLNN_ERR_PARAM_INVALID);

    // align
    *quantParamSize = outputSize;
    if (*quantParamSize != 1) {
        auto remainder = *quantParamSize % ALIGN_NUM;
        if (remainder != 0) {
            *quantParamSize = *quantParamSize + ALIGN_NUM - remainder;
        }
    }
    *quantParam = (uint64_t*)calloc(*quantParamSize, sizeof(uint64_t));

    if (*quantParam == nullptr) {
        // calloc失败属内部资源错误, 不占用用户错误码段(EZ1009注册项缺Possible Cause/Solution, 用户无法闭环);
        // op_api层内部失败只写日志(cf8458bf3e先例), 保持原返回值
        OP_LOGE_LIBOPAPI_REPORT("aclnnTransQuantParam", "%s",
                                "memory allocation for quantParam failed (out of memory)");
        *quantParamSize = 0;
        return ACLNN_ERR_INNER_NULLPTR;
    }

    if (scaleArray != nullptr) {
        TransQuantScaleToM1(scaleArray, scaleSize, quantParam);
    }

    if (offsetArray != nullptr) {
        TransQuantOffsetToToM1(offsetArray, offsetSize, quantParam);
    }

    if (*quantParam == nullptr) {
        // calloc失败属内部资源错误, 不占用用户错误码段(EZ1009注册项缺Possible Cause/Solution, 用户无法闭环);
        // op_api层内部失败只写日志(cf8458bf3e先例), 保持原返回值
        OP_LOGE_LIBOPAPI_REPORT("aclnnTransQuantParam", "%s",
                                "memory allocation for quantParam failed (out of memory)");
        *quantParamSize = 0;
        return ACLNN_ERR_INNER_NULLPTR;
    }

    return ACLNN_SUCCESS;
}

#ifdef __cplusplus
}
#endif
