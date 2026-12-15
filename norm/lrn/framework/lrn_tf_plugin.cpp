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
 * \file lrn_tf_plugin.cpp
 * \brief TensorFlow parser of the LRN operator.
 */
#include <cstdint>
#include <string>

#include "register/register.h"
#include "framework/plugin_util.h"

extern "C" {
typedef int32_t rtError_t;
static const int32_t RT_ERROR_NONE = 0;
rtError_t rtGetSocVersion(char* version, const uint32_t maxLen);
}

namespace domi {
static bool IsRegBasePlatform()
{
    char socVersion[256] = {0};
    if (rtGetSocVersion(socVersion, sizeof(socVersion)) != RT_ERROR_NONE) {
        OP_LOGE("LRN", "Get soc version failed, data_format keeps NCHW.");
        return false;
    }
    const std::string socStr(socVersion);
    const bool isRegbase = socStr.find("Ascend950") != std::string::npos;
    OP_LOGD("LRN", "IsRegBasePlatform check: soc_version=%s, is_regbase=%d.", socStr.c_str(),
            static_cast<int>(isRegbase));
    return isRegbase;
}

static Status ParseParamsLRN(const google::protobuf::Message* op_src, ge::Operator& op)
{
    if (AutoMappingFn(op_src, op) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "auto mapping failed.");
        return FAILED;
    }

    if (IsRegBasePlatform()) {
        (void)op.SetAttr("data_format", std::string("NHWC"));
        auto tensorIn = op.GetInputDesc(static_cast<uint32_t>(0));
        tensorIn.SetOriginFormat(ge::FORMAT_NHWC);
        tensorIn.SetFormat(ge::FORMAT_NHWC);
        if (op.UpdateInputDesc(static_cast<uint32_t>(0), tensorIn) != ge::GRAPH_SUCCESS) {
            OP_LOGE(GetOpName(op).c_str(), "update input format failed.");
            return FAILED;
        }
        auto tensorOut = op.GetOutputDesc(static_cast<uint32_t>(0));
        tensorOut.SetOriginFormat(ge::FORMAT_NHWC);
        tensorOut.SetFormat(ge::FORMAT_NHWC);
        if (op.UpdateOutputDesc(static_cast<uint32_t>(0), tensorOut) != ge::GRAPH_SUCCESS) {
            OP_LOGE(GetOpName(op).c_str(), "update output format failed.");
            return FAILED;
        }
    }
    return SUCCESS;
}

REGISTER_CUSTOM_OP("LRN")
    .FrameworkType(TENSORFLOW)
    .OriginOpType("LRN")
    .ParseParamsFn(ParseParamsLRN)
    .ImplyType(ImplyType::TVM);
} // namespace domi
