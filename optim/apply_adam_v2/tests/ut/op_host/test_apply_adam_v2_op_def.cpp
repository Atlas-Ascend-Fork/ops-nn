/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <set>
#include <string>

#include <gtest/gtest.h>

#include "register/op_def_factory.h"

TEST(ApplyAdamV2OpDef, AutoContiguousIsDeclaredForStateAndGradientInputs)
{
    auto definition = ops::OpDefFactory::OpDefCreate("ApplyAdamV2");
    std::set<std::string> pending{"var", "m", "v", "grad"};
    for (auto& input : definition.GetInputs()) {
        const std::string name = input.GetParamName().GetString();
        SCOPED_TRACE(name);
        EXPECT_EQ(input.GetAutoContiguous(), pending.erase(name) == 1);
        EXPECT_FALSE(input.GetIgnoreContiguous());
    }
    EXPECT_TRUE(pending.empty());
}
