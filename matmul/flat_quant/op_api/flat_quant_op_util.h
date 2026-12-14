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
 * \file flat_quant_op_util.h
 * \brief flat_quant 系列op_api文件共用的错误上报工具
 */
#ifndef FLAT_QUANT_OP_UTIL_H_
#define FLAT_QUANT_OP_UTIL_H_

#include <string>
#include <vector>
#include "log/log.h"

namespace flat_quant_util {
// aclnn op_api层空指针失败出口统一上报EZ0004(注册码, Arglist={param_name,op_name})。
// 注册项Solution为"Check whether the required parameters of the operator are correctly set."，
// 报错文案指明必传入参与接口名，用户可按提示自查入参并修正后重试，形成自闭环。
// op_api编译单元带-DOP_LOG_LIBOPAPI_ONLY, log/log.h内OP_LOGE_WITHOUT_REPORT(opName版)不可见,
// 日志走始终可见的OP_LOGE_LIBOPAPI_REPORT。
inline void ReportNullPointerError(const char* opName, const char* paraName)
{
    const std::string msg = std::string(opName) + ": the required parameter " + paraName + " is a NULL pointer.";
    OP_LOGE_LIBOPAPI_REPORT(opName, "%s", msg.c_str());
    const std::vector<const char*> msgKey = {"param_name", "op_name"};
    const std::vector<const char*> msgValue = {paraName, opName};
    REPORT_PREDEFINED_ERR_MSG("EZ0004", msgKey, msgValue);
}
} // namespace flat_quant_util

#endif // FLAT_QUANT_OP_UTIL_H_
