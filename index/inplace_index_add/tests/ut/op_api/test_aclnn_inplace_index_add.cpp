/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#include <memory>
#include "index/common/op_api/inplace_index_add.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/op_executor.h"

using namespace op;

namespace {
class InplaceIndexAddApiTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "InplaceIndexAddApiTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "InplaceIndexAddApiTest TearDown" << std::endl; }
};
} // namespace

TEST_F(InplaceIndexAddApiTest, test_aicore_launch)
{
    auto self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    auto index = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND).ToAclType();
    auto source = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    auto alpha = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();

    UniqueExecutor executor("ut_aicore");
    auto* raw = executor.get();
    ASSERT_NE(raw, nullptr);
    auto* out = l0op::InplaceIndexAddAiCore(self.get(), 1, index.get(), source.get(), alpha.get(), raw);
    EXPECT_EQ(out, self.get());
    aclOpExecutor* released = nullptr;
    executor.ReleaseTo(&released);
    std::unique_ptr<aclOpExecutor> releasedGuard(released);
}

TEST_F(InplaceIndexAddApiTest, test_aicpu_launch)
{
    auto self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    auto index = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND).ToAclType();
    auto source = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    auto alpha = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();

    UniqueExecutor executor("ut_aicpu");
    auto* raw = executor.get();
    ASSERT_NE(raw, nullptr);
    auto* out = l0op::InplaceIndexAddAiCpu(self.get(), 0, index.get(), source.get(), alpha.get(), raw);
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->GetDataType(), self->GetDataType());
    aclOpExecutor* released = nullptr;
    executor.ReleaseTo(&released);
    std::unique_ptr<aclOpExecutor> releasedGuard(released);
}

TEST_F(InplaceIndexAddApiTest, test_with_sorted_launch)
{
    auto self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    auto sortedIndices = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND).ToAclType();
    auto pos = TensorDesc({2}, ACL_INT64, ACL_FORMAT_ND).ToAclType();
    auto value = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    auto alpha = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();

    UniqueExecutor executor("ut_sorted");
    auto* raw = executor.get();
    ASSERT_NE(raw, nullptr);
    auto* out = l0op::InplaceIndexAddWithSorted(self.get(), 1, sortedIndices.get(), pos.get(), value.get(), alpha.get(),
                                                raw);
    EXPECT_EQ(out, self.get());
    aclOpExecutor* released = nullptr;
    executor.ReleaseTo(&released);
    std::unique_ptr<aclOpExecutor> releasedGuard(released);
}
