/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <cstdint>
#include "Eigen/Core"
#include "gtest/gtest.h"
#include "cpu_kernel_utils.h"
#include "cpu_kernel_register.h"
#include "node_def_builder.h"

namespace {
constexpr int64_t kValueCount = 3;
constexpr int64_t kUpdateCount = 2;

template <typename T>
void CheckRepeatedIndex(aicpu::DataType dtype, std::array<T, kValueCount> var, std::array<T, kUpdateCount> updates,
                        const std::array<T, kValueCount>& expected)
{
    std::array<int64_t, kUpdateCount> indices = {1, 1};
    std::array<T, kValueCount> output{};
    auto node = aicpu::CpuKernelUtils::CreateNodeDef();
    ASSERT_NE(node, nullptr);
    aicpu::NodeDefBuilder(node.get(), "ScatterNdMin", "ScatterNdMin")
        .Input({"var", dtype, {kValueCount}, var.data()})
        .Input({"indices", aicpu::DT_INT64, {kUpdateCount, 1}, indices.data()})
        .Input({"updates", dtype, {kUpdateCount}, updates.data()})
        .Output({"var", dtype, {kValueCount}, output.data()});

    aicpu::CpuKernelContext ctx(aicpu::HOST);
    ASSERT_EQ(ctx.Init(node.get()), aicpu::KERNEL_STATUS_OK);
    ASSERT_EQ(aicpu::CpuKernelRegister::Instance().RunCpuKernel(ctx), aicpu::KERNEL_STATUS_OK);
    EXPECT_EQ(var, expected);
    EXPECT_EQ(output, expected);
}

TEST(ScatterNdMinKernelTest, BoolWithRepeatedInt64Indices)
{
    CheckRepeatedIndex<bool>(aicpu::DT_BOOL, {true, true, false}, {false, true}, {true, false, false});
}

TEST(ScatterNdMinKernelTest, Bfloat16WithRepeatedInt64Indices)
{
    using Bf16 = Eigen::bfloat16;
    CheckRepeatedIndex<Bf16>(aicpu::DT_BFLOAT16, {Bf16(2.5f), Bf16(-0.5f), Bf16(0.25f)}, {Bf16(-3.0f), Bf16(1.5f)},
                             {Bf16(2.5f), Bf16(-3.0f), Bf16(0.25f)});
}
} // namespace
