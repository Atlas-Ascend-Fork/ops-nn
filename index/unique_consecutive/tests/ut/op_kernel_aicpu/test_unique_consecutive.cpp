/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <complex>
#include <vector>
#include "gtest/gtest.h"
#include "cpu_kernel.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"
#include "Eigen/Core"

namespace {
using namespace aicpu;
constexpr size_t kIndices = 1;
constexpr size_t kCounts = 2;

template <typename T, typename Index = int64_t, size_t Capacity = 4>
struct Sample {
    std::vector<int64_t> shape{4};
    T x[Capacity] = {T(3), T(3), T(1), T(3)};
    T y[Capacity] = {};
    Index indices[Capacity + 1] = {-1, -1, -1, -1, -1};
    Index counts[Capacity + 1] = {-1, -1, -1, -1, -1};
    DataType dtype = DT_INT32;
    DataType indexType = sizeof(Index) == sizeof(int32_t) ? DT_INT32 : DT_INT64;
    bool omitCounts = false;
    bool nullCounts = false;
    bool nullIndices = false;
    bool inverse = true;
    bool count = true;
    int64_t axis = 1000;
    std::vector<int64_t> yShape;
    std::vector<int64_t> indexShape;
    std::vector<int64_t> countShape;

    uint32_t Run(bool mismatch = false, bool badValue = false)
    {
        auto node = CpuKernelUtils::CreateNodeDef();
        NodeDefBuilder builder(node.get(), "UniqueConsecutive", "UniqueConsecutive");
        builder.Input({"x", dtype, shape, x})
            .Output({"y", badValue ? DT_FLOAT : dtype, {Capacity}, y})
            .Output({"idx", indexType, {Capacity}, indices});
        if (!omitCounts) {
            builder.Output({"count", mismatch ? DT_INT32 : indexType, {Capacity}, counts});
        }
        builder.Attr("return_idx", inverse).Attr("return_counts", count).Attr("axis", axis);
        CpuKernelContext ctx(HOST);
        if (ctx.Init(node.get()) != KERNEL_STATUS_OK) {
            ADD_FAILURE() << "Failed to initialize test context";
            return KERNEL_STATUS_INNER_ERROR;
        }
        if (nullIndices) {
            ctx.Output(kIndices)->SetData(nullptr);
        }
        if (nullCounts && !omitCounts) {
            ctx.Output(kCounts)->GetTensorShape()->SetDimSizes({});
            ctx.Output(kCounts)->SetData(nullptr);
        }
        const auto status = CpuKernelRegister::Instance().RunCpuKernel(ctx);
        if (status == KERNEL_STATUS_OK) {
            yShape = ctx.Output(0)->GetTensorShape()->GetDimSizes();
            indexShape = ctx.Output(kIndices)->GetTensorShape()->GetDimSizes();
            if (!omitCounts) {
                countShape = ctx.Output(kCounts)->GetTensorShape()->GetDimSizes();
            }
        }
        return status;
    }
};

TEST(UniqueConsecutiveTest, InvalidOutputs)
{
    Sample<int32_t> s;
    EXPECT_EQ(s.Run(true), KERNEL_STATUS_PARAM_INVALID);
    EXPECT_EQ(s.Run(false, true), KERNEL_STATUS_PARAM_INVALID);
    s.indexType = DT_FLOAT;
    EXPECT_EQ(s.Run(), KERNEL_STATUS_PARAM_INVALID);
    EXPECT_EQ(s.y[0], 0);
}

TEST(UniqueConsecutiveTest, UnsupportedInput)
{
    Sample<int32_t> s;
    s.dtype = DT_STRING;
    EXPECT_EQ(s.Run(), KERNEL_STATUS_PARAM_INVALID);
}

TEST(UniqueConsecutiveTest, FlattenComplex)
{
    Sample<std::complex<double>> s;
    s.dtype = DT_COMPLEX128;
    s.shape = {2, 2};
    ASSERT_EQ(s.Run(), KERNEL_STATUS_OK);
    EXPECT_EQ(s.yShape, (std::vector<int64_t>{3}));
    EXPECT_EQ(s.indexShape, s.shape);
    EXPECT_EQ(s.countShape, (std::vector<int64_t>{3}));
    EXPECT_EQ(s.y[0], std::complex<double>(3));
    EXPECT_EQ(s.y[1], std::complex<double>(1));
    EXPECT_EQ(s.y[2], std::complex<double>(3));
    EXPECT_EQ((std::vector<int64_t>(s.indices, s.indices + 4)), (std::vector<int64_t>{0, 0, 1, 2}));
    EXPECT_EQ((std::vector<int64_t>(s.counts, s.counts + 3)), (std::vector<int64_t>{2, 1, 1}));
}

TEST(UniqueConsecutiveTest, NegativeAxis)
{
    Sample<int32_t, int32_t> s;
    s.shape = {2, 2};
    s.axis = -1;
    s.x[3] = 1;
    ASSERT_EQ(s.Run(), KERNEL_STATUS_OK);
    EXPECT_EQ(s.yShape, (std::vector<int64_t>{2, 1}));
    EXPECT_EQ(s.y[0], 3);
    EXPECT_EQ(s.y[1], 1);
    EXPECT_EQ(s.indices[1], 0);
    EXPECT_EQ(s.counts[0], 2);
    EXPECT_EQ(s.counts[1], -1);
}

TEST(UniqueConsecutiveTest, AxisZeroWithCountsOnly)
{
    Sample<int8_t, int32_t> s;
    s.dtype = DT_INT8;
    s.shape = {2, 2};
    s.axis = 0;
    s.inverse = false;
    ASSERT_EQ(s.Run(), KERNEL_STATUS_OK);
    EXPECT_EQ(s.y[2], 1);
    EXPECT_EQ(s.counts[1], 1);
    EXPECT_EQ(s.indices[0], -1);
}

TEST(UniqueConsecutiveTest, MiddleAxisComparesAllRows)
{
    Sample<int32_t, int64_t, 12> s;
    s.shape = {2, 3, 2};
    s.axis = 1;
    const std::vector<int32_t> input{1, 2, 1, 2, 1, 2, 3, 4, 3, 4, 3, 5};
    std::copy(input.begin(), input.end(), s.x);
    ASSERT_EQ(s.Run(), KERNEL_STATUS_OK);
    EXPECT_EQ(s.yShape, (std::vector<int64_t>{2, 2, 2}));
    EXPECT_EQ((std::vector<int32_t>(s.y, s.y + 8)), (std::vector<int32_t>{1, 2, 1, 2, 3, 4, 3, 5}));
    EXPECT_EQ(s.indexShape, (std::vector<int64_t>{3}));
    EXPECT_EQ((std::vector<int64_t>(s.indices, s.indices + 3)), (std::vector<int64_t>{0, 0, 1}));
    EXPECT_EQ(s.countShape, (std::vector<int64_t>{2}));
    EXPECT_EQ((std::vector<int64_t>(s.counts, s.counts + 2)), (std::vector<int64_t>{2, 1}));
}

TEST(UniqueConsecutiveTest, ScalarAndEmpty)
{
    Sample<int32_t> s;
    s.shape = {};
    ASSERT_EQ(s.Run(), KERNEL_STATUS_OK);
    EXPECT_EQ(s.y[0], 3);
    EXPECT_EQ(s.yShape, (std::vector<int64_t>{1}));
    EXPECT_EQ(s.indexShape, (std::vector<int64_t>{0}));
    EXPECT_EQ(s.indices[0], -1);
    EXPECT_EQ(s.countShape, (std::vector<int64_t>{1}));
    EXPECT_EQ(s.counts[0], 1);
    s.axis = 0;
    EXPECT_EQ(s.Run(), KERNEL_STATUS_PARAM_INVALID);
    s.shape = {0};
    ASSERT_EQ(s.Run(), KERNEL_STATUS_OK);
    EXPECT_EQ(s.yShape, (std::vector<int64_t>{0}));
    EXPECT_EQ(s.indexShape, (std::vector<int64_t>{0}));
    EXPECT_EQ(s.countShape, (std::vector<int64_t>{0}));
}

TEST(UniqueConsecutiveTest, InvalidAxisOrDimensions)
{
    Sample<int32_t> s;
    s.axis = -2;
    EXPECT_EQ(s.Run(), KERNEL_STATUS_PARAM_INVALID);
    s.axis = 1;
    EXPECT_EQ(s.Run(), KERNEL_STATUS_PARAM_INVALID);
    s.shape = {0, 2};
    EXPECT_EQ(s.Run(), KERNEL_STATUS_PARAM_INVALID);
    s.shape = {0, 0};
    EXPECT_EQ(s.Run(), KERNEL_STATUS_PARAM_INVALID);
}

template <typename T>
void CheckType(DataType dtype)
{
    Sample<T> sample;
    sample.dtype = dtype;
    sample.x[0] = T(0);
    sample.x[1] = T(0);
    sample.x[2] = T(1);
    sample.x[3] = T(1);
    ASSERT_EQ(sample.Run(), KERNEL_STATUS_OK);
    EXPECT_EQ(sample.yShape, (std::vector<int64_t>{2}));
    EXPECT_TRUE(sample.y[0] == T(0));
    EXPECT_TRUE(sample.y[1] == T(1));
    EXPECT_EQ((std::vector<int64_t>(sample.indices, sample.indices + 4)), (std::vector<int64_t>{0, 0, 1, 1}));
    EXPECT_EQ(sample.counts[0], 2);
    EXPECT_EQ(sample.counts[1], 2);
}

TEST(UniqueConsecutiveTest, RegisteredInputTypes)
{
    CheckType<bool>(DT_BOOL);
    CheckType<int8_t>(DT_INT8);
    CheckType<int16_t>(DT_INT16);
    CheckType<int32_t>(DT_INT32);
    CheckType<int64_t>(DT_INT64);
    CheckType<uint8_t>(DT_UINT8);
    CheckType<uint16_t>(DT_UINT16);
    CheckType<uint32_t>(DT_UINT32);
    CheckType<uint64_t>(DT_UINT64);
    CheckType<Eigen::half>(DT_FLOAT16);
    CheckType<Eigen::bfloat16>(DT_BFLOAT16);
    CheckType<float>(DT_FLOAT);
    CheckType<double>(DT_DOUBLE);
    CheckType<std::complex<float>>(DT_COMPLEX64);
    CheckType<std::complex<double>>(DT_COMPLEX128);
}

TEST(UniqueConsecutiveTest, MissingOutputs)
{
    int32_t data = 1;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node.get(), "UniqueConsecutive", "UniqueConsecutive")
        .Input({"x", DT_INT32, {1}, &data})
        .Output({"y", DT_INT32, {1}, &data});
    CpuKernelContext ctx(HOST);
    ASSERT_EQ(ctx.Init(node.get()), KERNEL_STATUS_OK);
    EXPECT_EQ(CpuKernelRegister::Instance().RunCpuKernel(ctx), KERNEL_STATUS_PARAM_INVALID);
}

TEST(UniqueConsecutiveTest, InverseOnly)
{
    Sample<int32_t> sample;
    sample.count = false;
    ASSERT_EQ(sample.Run(), KERNEL_STATUS_OK);
    EXPECT_EQ(sample.indices[0], 0);
    EXPECT_EQ(sample.indices[2], 1);
    EXPECT_EQ(sample.counts[0], -1);
}

TEST(UniqueConsecutiveTest, OptionalBuffers)
{
    Sample<int32_t> s;
    s.nullIndices = true;
    EXPECT_EQ(s.Run(), KERNEL_STATUS_PARAM_INVALID);
    s.inverse = false;
    ASSERT_EQ(s.Run(), KERNEL_STATUS_OK);
    EXPECT_EQ(s.counts[0], 2);
    s.nullCounts = true;
    EXPECT_EQ(s.Run(), KERNEL_STATUS_PARAM_INVALID);
    s.count = false;
    ASSERT_EQ(s.Run(), KERNEL_STATUS_OK);
    EXPECT_EQ(s.yShape, (std::vector<int64_t>{3}));
    s.nullIndices = false;
    s.inverse = true;
    ASSERT_EQ(s.Run(), KERNEL_STATUS_OK);
    EXPECT_EQ(s.indices[2], 1);
    s.omitCounts = true;
    EXPECT_EQ(s.Run(), KERNEL_STATUS_PARAM_INVALID);
}
} // namespace
