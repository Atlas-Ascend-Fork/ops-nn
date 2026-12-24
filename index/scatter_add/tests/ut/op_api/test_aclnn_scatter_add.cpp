/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <vector>
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/make_op_executor.h"
#include "../../../op_api/scatter_add.cpp"

using namespace op;

TEST(l0opScatterAddTest, scatter_add_with_axis)
{
    auto self = TensorDesc({4, 8}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    auto index = TensorDesc({2, 1}, ACL_INT64, ACL_FORMAT_ND).ToAclType();
    auto src = TensorDesc({2, 1, 8}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    UniqueExecutor executor = CREATE_EXECUTOR();
    auto out = l0op::ScatterAddWithAxis(self.get(), 0, index.get(), src.get(), executor.get());
    EXPECT_EQ(out, self.get());
}
