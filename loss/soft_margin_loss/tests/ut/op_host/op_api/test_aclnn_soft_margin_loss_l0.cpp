/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "gtest/gtest.h"

#include "../../../../op_api/soft_margin_loss.h"

#include "opdev/make_op_executor.h"
#include "opdev/op_executor.h"

using namespace op;

// l0op::SoftMarginLoss 在正式库中为 hidden 符号，按仓内白盒 UT 先例直接编入私有命名空间，
// 用于覆盖 aclnn 参数校验之后的 l0op 广播方向校验分支。
#pragma GCC visibility push(hidden)
namespace soft_margin_loss_l0_whitebox {
#include "../../../../op_api/soft_margin_loss.cpp"
} // namespace soft_margin_loss_l0_whitebox
#pragma GCC visibility pop

class l0_soft_margin_loss_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "l0_soft_margin_loss_test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "l0_soft_margin_loss_test TearDown" << std::endl; }
};

// target broadcast shape exceeds self shape must be rejected by l0op
TEST_F(l0_soft_margin_loss_test, target_larger_than_self_returns_nullptr)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    const aclTensor* self = executor->AllocTensor(Shape({2, 1}), DataType::DT_FLOAT, Format::FORMAT_ND);
    const aclTensor* target = executor->AllocTensor(Shape({2, 2}), DataType::DT_FLOAT, Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(target, nullptr);

    EXPECT_EQ(soft_margin_loss_l0_whitebox::l0op::SoftMarginLoss(self, target, "none", executor), nullptr);
}

// incompatible self and target shapes must be rejected by l0op
TEST_F(l0_soft_margin_loss_test, incompatible_shapes_return_nullptr)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    const aclTensor* self = executor->AllocTensor(Shape({2, 2}), DataType::DT_FLOAT, Format::FORMAT_ND);
    const aclTensor* target = executor->AllocTensor(Shape({3, 2}), DataType::DT_FLOAT, Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(target, nullptr);

    EXPECT_EQ(soft_margin_loss_l0_whitebox::l0op::SoftMarginLoss(self, target, "none", executor), nullptr);
}

// target broadcastable to self is accepted and output follows self shape
TEST_F(l0_soft_margin_loss_test, target_broadcast_to_self_returns_output)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);
    auto* executor = uniqueExecutor.get();
    const aclTensor* self = executor->AllocTensor(Shape({2, 2}), DataType::DT_FLOAT, Format::FORMAT_ND);
    const aclTensor* target = executor->AllocTensor(Shape({2, 1}), DataType::DT_FLOAT, Format::FORMAT_ND);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(target, nullptr);

    const aclTensor* out = soft_margin_loss_l0_whitebox::l0op::SoftMarginLoss(self, target, "none", executor);
    ASSERT_NE(out, nullptr);
    EXPECT_EQ(out->GetViewShape(), Shape({2, 2}));
}
