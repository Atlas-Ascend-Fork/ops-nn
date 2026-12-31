/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file onnx_common.h
 * \brief
 */

#ifndef MATH_COMMON_ONNX_COMMON_H
#define MATH_COMMON_ONNX_COMMON_H

#include <map>
#include <cerrno>
#include <cstdlib>
#include <string>
#include <vector>

#include "stub_ops.h"
#include "register/register.h"
#include "graph/operator.h"
#include "graph/graph.h"
#include "base/err_msg.h"
#include "log/log.h"
#include "plugin_util.h"
#include "nn_onnx_plugin_util.h"
#include "onnx/proto/ge_onnx.pb.h"

namespace domi {

inline int64_t GetEnableUncacheFromNode(const ge::onnx::NodeProto* node)
{
    for (const auto& attr : node->attribute()) {
        if (attr.name() == "enable_uncache" && attr.type() == ge::onnx::AttributeProto::INT) {
            return attr.i();
        }
    }
    return 0;
}
} // namespace domi

#endif //  MATH_COMMON_ONNX_COMMON_H
