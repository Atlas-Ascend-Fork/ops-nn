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
 * \file test_aclnn_scatter_add_with_sorted.cpp
 * \brief Coverage oriented tests for l0op::ScatterAddWithSorted.
 */
#include <gtest/gtest.h>

#include "opdev/make_op_executor.h"
#include "opdev/platform.h"
#include "op_common/op_host/util/op_const_def.h"
#include "../../../op_host/op_api/scatter_add_with_sorted.h"

using namespace op;

class ScatterAddWithSortedOpApiTest : public testing::Test {};

TEST_F(ScatterAddWithSortedOpApiTest, unsupported_arch_returns_null)
{
    NpuArchManager archManager(Ops::Base::DAV_3102);
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    auto self = executor->AllocTensor(Shape({4, 4}), DataType::DT_FLOAT, Format::FORMAT_ND);
    auto value = executor->AllocTensor(Shape({2, 4}), DataType::DT_FLOAT, Format::FORMAT_ND);
    auto index = executor->AllocTensor(Shape({2}), DataType::DT_INT32, Format::FORMAT_ND);
    auto pos = executor->AllocTensor(Shape({2}), DataType::DT_INT32, Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(value, nullptr);
    ASSERT_NE(index, nullptr);
    ASSERT_NE(pos, nullptr);

    const aclTensor* result = l0op::ScatterAddWithSorted(self, value, index, pos, "add", executor.get());
    EXPECT_EQ(result, nullptr);
    auto logInfo = executor->GetLogInfo();
    EXPECT_STREQ(logInfo.l0Name, "ScatterAddWithSorted");
}

TEST_F(ScatterAddWithSortedOpApiTest, regbase_arch_returns_self)
{
    NpuArchManager archManager(Ops::Base::DAV_3510);
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    auto self = executor->AllocTensor(Shape({4, 4}), DataType::DT_FLOAT, Format::FORMAT_ND);
    auto value = executor->AllocTensor(Shape({2, 4}), DataType::DT_FLOAT, Format::FORMAT_ND);
    auto index = executor->AllocTensor(Shape({2}), DataType::DT_INT32, Format::FORMAT_ND);
    auto pos = executor->AllocTensor(Shape({2}), DataType::DT_INT32, Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(value, nullptr);
    ASSERT_NE(index, nullptr);
    ASSERT_NE(pos, nullptr);

    const aclTensor* result = l0op::ScatterAddWithSorted(self, value, index, pos, "add", executor.get());
    ASSERT_NE(result, nullptr);
    EXPECT_EQ(result, self);
    EXPECT_EQ(result->GetViewShape().GetDimNum(), self->GetViewShape().GetDimNum());
    EXPECT_EQ(result->GetDataType(), self->GetDataType());
    auto logInfo = executor->GetLogInfo();
    EXPECT_STREQ(logInfo.l0Name, "ScatterAddWithSorted");
}

TEST_F(ScatterAddWithSortedOpApiTest, ascend910b_arch_returns_self)
{
    NpuArchManager archManager(Ops::Base::DAV_2201);
    auto executor = CREATE_EXECUTOR();
    ASSERT_NE(executor.get(), nullptr);
    auto self = executor->AllocTensor(Shape({4, 4}), DataType::DT_FLOAT, Format::FORMAT_ND);
    auto value = executor->AllocTensor(Shape({2, 4}), DataType::DT_FLOAT, Format::FORMAT_ND);
    auto index = executor->AllocTensor(Shape({2}), DataType::DT_INT32, Format::FORMAT_ND);
    auto pos = executor->AllocTensor(Shape({2}), DataType::DT_INT32, Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(value, nullptr);
    ASSERT_NE(index, nullptr);
    ASSERT_NE(pos, nullptr);

    const aclTensor* result = l0op::ScatterAddWithSorted(self, value, index, pos, "add", executor.get());
    ASSERT_NE(result, nullptr);
    EXPECT_EQ(result, self);
    EXPECT_EQ(result->GetViewShape().GetDimNum(), self->GetViewShape().GetDimNum());
    EXPECT_EQ(result->GetDataType(), self->GetDataType());
    auto logInfo = executor->GetLogInfo();
    EXPECT_STREQ(logInfo.l0Name, "ScatterAddWithSorted");
}
