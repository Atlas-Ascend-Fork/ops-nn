/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include "gtest/gtest.h"
#include "cpu_kernel.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"
#include "Eigen/Core"

namespace {
using namespace aicpu;
constexpr size_t kCapacity = 8;

template <typename T>
struct Sample {
    std::vector<int64_t> shape{2, 2};
    std::vector<int64_t> maskShape{2, 2};
    std::vector<int64_t> updatesShape{2};
    T x[kCapacity] = {T(0), T(1), T(0), T(1)};
    bool mask[kCapacity] = {true, false, false, true};
    T updates[kCapacity] = {T(1), T(0)};
    T y[kCapacity + 1] = {};
    DataType maskType = DT_BOOL;

    uint32_t Run(DataType dtype = DT_INT32, bool badUpdates = false, bool badOutput = false, bool badShape = false)
    {
        auto node = CpuKernelUtils::CreateNodeDef();
        NodeDefBuilder(node.get(), "MaskedScatter", "MaskedScatter")
            .Input({"x", dtype, shape, x})
            .Input({"mask", maskType, maskShape, mask})
            .Input({"updates", badUpdates ? DT_FLOAT : dtype, updatesShape, updates})
            .Output({"y", badOutput ? DT_FLOAT : dtype, badShape ? std::vector<int64_t>{4} : shape, y});
        CpuKernelContext ctx(HOST);
        if (ctx.Init(node.get()) != KERNEL_STATUS_OK) {
            ADD_FAILURE() << "Failed to initialize MaskedScatter test context";
            return KERNEL_STATUS_INNER_ERROR;
        }
        return CpuKernelRegister::Instance().RunCpuKernel(ctx);
    }
};

template <typename T>
void CheckType(DataType dtype)
{
    Sample<T> sample;
    ASSERT_EQ(sample.Run(dtype), KERNEL_STATUS_OK);
    const T expected[] = {T(1), T(1), T(0), T(0)};
    for (size_t i = 0; i < 4; ++i) {
        EXPECT_EQ(sample.y[i], expected[i]);
    }
    sample.updatesShape = {1};
    EXPECT_EQ(sample.Run(dtype), KERNEL_STATUS_PARAM_INVALID);
    sample.maskShape = {2};
    EXPECT_EQ(sample.Run(dtype), KERNEL_STATUS_PARAM_INVALID);
}

TEST(MaskedScatterTest, Float16) { CheckType<Eigen::half>(DT_FLOAT16); }

TEST(MaskedScatterTest, Float) { CheckType<float>(DT_FLOAT); }

TEST(MaskedScatterTest, Bfloat16) { CheckType<Eigen::bfloat16>(DT_BFLOAT16); }

TEST(MaskedScatterTest, Double) { CheckType<double>(DT_DOUBLE); }

TEST(MaskedScatterTest, Int8) { CheckType<int8_t>(DT_INT8); }

TEST(MaskedScatterTest, Int16) { CheckType<int16_t>(DT_INT16); }

TEST(MaskedScatterTest, Int32) { CheckType<int32_t>(DT_INT32); }

TEST(MaskedScatterTest, Int64) { CheckType<int64_t>(DT_INT64); }

TEST(MaskedScatterTest, Uint8) { CheckType<uint8_t>(DT_UINT8); }

TEST(MaskedScatterTest, Bool) { CheckType<bool>(DT_BOOL); }

TEST(MaskedScatterTest, BroadcastWithSingletonAxis)
{
    Sample<int32_t> sample;
    sample.shape = {2, 2, 2};
    sample.maskShape = {2, 1, 2};
    sample.updatesShape = {2, 2};
    for (size_t i = 0; i < kCapacity; ++i) {
        sample.x[i] = static_cast<int32_t>(i);
        sample.updates[i] = static_cast<int32_t>(10 + i);
    }
    sample.y[kCapacity] = -1;
    ASSERT_EQ(sample.Run(), KERNEL_STATUS_OK);
    const int32_t expected[] = {10, 1, 11, 3, 4, 12, 6, 13, -1};
    for (size_t i = 0; i <= kCapacity; ++i) {
        EXPECT_EQ(sample.y[i], expected[i]);
    }
}

TEST(MaskedScatterTest, BroadcastLeadingAxisWithExtraUpdates)
{
    Sample<int32_t> sample;
    sample.maskShape = {2};
    sample.updatesShape = {3};
    sample.updates[0] = 10;
    sample.updates[1] = 20;
    sample.updates[2] = 30;
    ASSERT_EQ(sample.Run(), KERNEL_STATUS_OK);
    const int32_t expected[] = {10, 1, 20, 1};
    for (size_t i = 0; i < 4; ++i) {
        EXPECT_EQ(sample.y[i], expected[i]);
    }
}

TEST(MaskedScatterTest, ScalarMask)
{
    Sample<int32_t> sample;
    sample.maskShape = {};
    sample.mask[0] = false;
    ASSERT_EQ(sample.Run(), KERNEL_STATUS_OK);
    for (size_t i = 0; i < 4; ++i) {
        EXPECT_EQ(sample.y[i], sample.x[i]);
    }
    sample.mask[0] = true;
    sample.updatesShape = {4};
    ASSERT_EQ(sample.Run(), KERNEL_STATUS_OK);
    for (size_t i = 0; i < 4; ++i) {
        EXPECT_EQ(sample.y[i], sample.updates[i]);
    }
}

TEST(MaskedScatterTest, MissingUpdates)
{
    Sample<int32_t> sample;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node.get(), "MaskedScatter", "MaskedScatter")
        .Input({"x", DT_INT32, sample.shape, sample.x})
        .Input({"mask", DT_BOOL, sample.maskShape, sample.mask})
        .Output({"y", DT_INT32, sample.shape, sample.y});
    CpuKernelContext ctx(HOST);
    ASSERT_EQ(ctx.Init(node.get()), KERNEL_STATUS_OK);
    EXPECT_EQ(CpuKernelRegister::Instance().RunCpuKernel(ctx), KERNEL_STATUS_PARAM_INVALID);
}

TEST(MaskedScatterTest, InvalidShapes)
{
    Sample<int32_t> sample;
    EXPECT_EQ(sample.Run(DT_INT32, false, false, true), KERNEL_STATUS_PARAM_INVALID);
    sample.maskShape = {1, 2, 2};
    EXPECT_EQ(sample.Run(), KERNEL_STATUS_PARAM_INVALID);
    sample.maskShape = {3, 1};
    EXPECT_EQ(sample.Run(), KERNEL_STATUS_PARAM_INVALID);
    sample.maskShape = {0};
    EXPECT_EQ(sample.Run(), KERNEL_STATUS_PARAM_INVALID);
}

TEST(MaskedScatterTest, InvalidTypes)
{
    Sample<int32_t> sample;
    EXPECT_EQ(sample.Run(DT_UINT32), KERNEL_STATUS_PARAM_INVALID);
    EXPECT_EQ(sample.Run(DT_INT32, true), KERNEL_STATUS_PARAM_INVALID);
    EXPECT_EQ(sample.Run(DT_INT32, false, true), KERNEL_STATUS_PARAM_INVALID);
    sample.maskType = DT_UINT8;
    EXPECT_EQ(sample.Run(), KERNEL_STATUS_PARAM_INVALID);
}
} // namespace
