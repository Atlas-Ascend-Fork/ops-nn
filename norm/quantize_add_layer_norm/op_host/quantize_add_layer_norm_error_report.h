/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef QUANTIZE_ADD_LAYER_NORM_ERROR_REPORT_H_
#define QUANTIZE_ADD_LAYER_NORM_ERROR_REPORT_H_

#include <string>
#include "log/log.h"

namespace Ops::NN::ErrorReport {
inline void ReportQuantizeAddLayerNormError(const char* opName, const std::string& reason)
{
    const char* name = opName != nullptr ? opName : "QuantizeAddLayerNorm";
    OP_LOGE(name, "%s failed. %s", name, reason.c_str());
}
} // namespace Ops::NN::ErrorReport

#endif // QUANTIZE_ADD_LAYER_NORM_ERROR_REPORT_H_
