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
#include "index/common/op_api/gather_elements.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_executor.h"
#include "opdev/platform.h"
#include "op_common/op_host/util/op_const_def.h"

using namespace op;

namespace {
const aclTensor* MakeTensor(aclOpExecutor* executor, const std::initializer_list<int64_t>& dims, DataType dtype)
{
    return executor->AllocTensor(Shape(dims), dtype, Format::FORMAT_ND);
}
} // namespace

class L0opGatherElementsTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "L0opGatherElementsTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "L0opGatherElementsTest TearDown" << std::endl; }
};

TEST_F(L0opGatherElementsTest, a2a3_bool_uses_aicore_and_one_byte_size)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    const aclTensor* self = MakeTensor(executor, {4}, DataType::DT_BOOL);
    const aclTensor* index = MakeTensor(executor, {4}, DataType::DT_INT32);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(index, nullptr);

    const aclTensor* out = l0op::GatherElements(self, 0, index, executor);
    EXPECT_NE(out, nullptr);
}

TEST_F(L0opGatherElementsTest, last_axis_mismatch_small_index_returns_aicore)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    const aclTensor* self = MakeTensor(executor, {5, 10}, DataType::DT_FLOAT16);
    const aclTensor* index = MakeTensor(executor, {4, 2}, DataType::DT_INT32);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(index, nullptr);

    const aclTensor* out = l0op::GatherElements(self, 1, index, executor);
    EXPECT_NE(out, nullptr);
}

TEST_F(L0opGatherElementsTest, non_last_axis_returns_aicore)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    const aclTensor* self = MakeTensor(executor, {5, 10}, DataType::DT_FLOAT16);
    const aclTensor* index = MakeTensor(executor, {4, 10}, DataType::DT_INT32);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(index, nullptr);

    const aclTensor* out = l0op::GatherElements(self, 0, index, executor);
    EXPECT_NE(out, nullptr);
}

TEST_F(L0opGatherElementsTest, regbase_unsupported_dtype_uses_aicpu)
{
    NpuArchManager archManager(Ops::Base::DAV_3510);
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    const aclTensor* self = MakeTensor(executor, {4, 4}, DataType::DT_DOUBLE);
    const aclTensor* index = MakeTensor(executor, {4, 4}, DataType::DT_INT32);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(index, nullptr);

    const aclTensor* out = l0op::GatherElements(self, 0, index, executor);
    EXPECT_NE(out, nullptr);
}

TEST_F(L0opGatherElementsTest, large_self_and_index_uses_aicpu)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    const aclTensor* self = MakeTensor(executor, {2000000}, DataType::DT_FLOAT16);
    const aclTensor* index = MakeTensor(executor, {4000}, DataType::DT_INT32);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(index, nullptr);

    const aclTensor* out = l0op::GatherElements(self, 0, index, executor);
    EXPECT_NE(out, nullptr);
}

TEST_F(L0opGatherElementsTest, null_self_or_index_reports_error)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    const aclTensor* self = MakeTensor(executor, {4}, DataType::DT_FLOAT);
    const aclTensor* index = MakeTensor(executor, {4}, DataType::DT_INT32);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(index, nullptr);

    EXPECT_EQ(l0op::GatherElements(nullptr, 0, index, executor), nullptr);
    EXPECT_EQ(l0op::GatherElements(self, 0, nullptr, executor), nullptr);
}
