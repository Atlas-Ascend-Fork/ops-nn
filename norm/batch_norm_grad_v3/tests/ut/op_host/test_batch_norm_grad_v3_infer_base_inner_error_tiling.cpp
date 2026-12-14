/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <string>
#include <gtest/gtest.h>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
// 该头与 batch_norm_grad_v3_base_tiling.h 存在同名常量，不能放进同一翻译单元，本文件只包含它
#include "../../../op_host/batch_norm_grad_v3_tiling_infer_base.h"

namespace {
class ExposedInferBase : public optiling::BatchNormGradV3InferBase {
public:
    using optiling::BatchNormGradV3InferBase::BatchNormGradV3InferBase;
    ge::graphStatus CallGetShapeAttrsInfo() { return GetShapeAttrsInfo(); }
};
} // namespace

TEST(BatchNormGradV3InferBaseInnerError, nullContextReportsInnerError)
{
    (void)ErrorManager::GetInstance().Init();
    (void)ErrorManager::GetInstance().GetRawErrorMessages();
    ExposedInferBase tiling(nullptr);
    EXPECT_EQ(tiling.CallGetShapeAttrsInfo(), ge::GRAPH_FAILED);
    std::string text;
    for (const auto& e : ErrorManager::GetInstance().GetRawErrorMessages()) {
        std::cout << "[inner-error ut] error_id=" << e.error_id << " message=" << e.error_message << std::endl;
        if (e.error_id == "EZ9999") {
            text += e.error_message;
        }
    }
    EXPECT_NE(text.find("TilingContext is null"), std::string::npos) << text;
}
