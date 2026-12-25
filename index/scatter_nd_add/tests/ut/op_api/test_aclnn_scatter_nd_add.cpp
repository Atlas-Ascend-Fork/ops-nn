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
#include <memory>
#include "index/common/op_api/scatter_nd_add.h"
#include "../../../op_api/scatter_nd_add.cpp"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_executor.h"
#include "opdev/platform.h"

using namespace op;

class ScatterNdAddOpApiTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ScatterNdAddOpApiTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ScatterNdAddOpApiTest TearDown" << std::endl; }
};

static bool RunScatterNdAdd(aclDataType dtype)
{
    auto selfDesc = TensorDesc({4, 4}, dtype, ACL_FORMAT_ND);
    auto indicesDesc = TensorDesc({2, 1}, ACL_INT64, ACL_FORMAT_ND);
    auto updatesDesc = TensorDesc({2, 4}, dtype, ACL_FORMAT_ND);
    auto self = selfDesc.ToAclType();
    auto indices = indicesDesc.ToAclType();
    auto updates = updatesDesc.ToAclType();
    if (self == nullptr || indices == nullptr || updates == nullptr) {
        return false;
    }
    auto executor = CREATE_EXECUTOR();
    if (executor.get() == nullptr) {
        return false;
    }
    const aclTensor* out = l0op::ScatterNdAdd(self.get(), indices.get(), updates.get(), false, executor.get());
    const bool valid = (out != nullptr) && (out == self.get());
    aclOpExecutor* raw = nullptr;
    executor.ReleaseTo(&raw);
    delete raw;
    return valid;
}

TEST_F(ScatterNdAddOpApiTest, regbase_aicore_int64_returns_self)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    EXPECT_TRUE(RunScatterNdAdd(ACL_INT64));
}

TEST_F(ScatterNdAddOpApiTest, regbase_aicpu_uint8_returns_self)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    EXPECT_TRUE(RunScatterNdAdd(ACL_UINT8));
}

TEST_F(ScatterNdAddOpApiTest, non_regbase_aicore_float_returns_self)
{
    op::NpuArchManager archManager(NpuArch::DAV_2201);
    EXPECT_TRUE(RunScatterNdAdd(ACL_FLOAT));
}

TEST_F(ScatterNdAddOpApiTest, non_regbase_aicpu_double_returns_self)
{
    op::NpuArchManager archManager(NpuArch::DAV_2201);
    EXPECT_TRUE(RunScatterNdAdd(ACL_DOUBLE));
}
