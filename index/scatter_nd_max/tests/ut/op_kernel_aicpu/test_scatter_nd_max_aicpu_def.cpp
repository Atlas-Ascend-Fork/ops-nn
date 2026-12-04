/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <gtest/gtest.h>

#define private public
#include "register/op_def_registry.h"
#undef private

#include "../../../op_kernel_aicpu/scatter_nd_max_aicpu_def.cpp"

namespace {
void ExpectBoolAndBfloat16(ops::OpParamDef& param)
{
    const auto& data_types = param.GetDataTypes();
    EXPECT_NE(std::find(data_types.begin(), data_types.end(), ge::DT_BOOL), data_types.end());
    EXPECT_NE(std::find(data_types.begin(), data_types.end(), ge::DT_BF16), data_types.end());
}

TEST(SCATTER_ND_MAX_AICPU_DEF_UT, BOOL_AND_BFLOAT16_ARE_REGISTERED)
{
    auto op_def = ops::OpDefFactory::OpDefCreate("ScatterNdMax");
    ASSERT_EQ(op_def.GetOpType(), "ScatterNdMax");
    ExpectBoolAndBfloat16(op_def.Input("var"));
    ExpectBoolAndBfloat16(op_def.Input("updates"));
    ExpectBoolAndBfloat16(op_def.Output("var"));
}
} // namespace
