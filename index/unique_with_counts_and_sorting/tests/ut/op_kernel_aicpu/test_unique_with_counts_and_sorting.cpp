/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <complex>
#include <limits>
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

template <typename T, typename Index = int64_t>
struct Sample {
    std::vector<int64_t> shape{4};
    T x[4] = {T(3), T(3), T(1), T(3)};
    T y[4] = {};
    Index indices[5] = {-1, -1, -1, -1, -1};
    Index counts[5] = {-1, -1, -1, -1, -1};
    DataType dtype = DT_INT32;
    DataType indexType = sizeof(Index) == sizeof(int32_t) ? DT_INT32 : DT_INT64;
    bool omitCounts = false;
    bool nullCounts = false;
    bool nullIndices = false;
    bool inverse = true;
    bool count = true;
    bool sorted = true;
    std::vector<int64_t> yShape;
    std::vector<int64_t> indexShape;
    std::vector<int64_t> countShape;

    uint32_t Run(bool mismatch = false, bool badValue = false)
    {
        auto node = CpuKernelUtils::CreateNodeDef();
        NodeDefBuilder builder(node.get(), "UniqueWithCountsAndSorting", "UniqueWithCountsAndSorting");
        builder.Input({"x", dtype, shape, x})
            .Output({"y", badValue ? DT_FLOAT : dtype, {4}, y})
            .Output({"indices", indexType, {4}, indices});
        if (!omitCounts) {
            builder.Output({"counts", mismatch ? DT_INT32 : indexType, {4}, counts});
        }
        builder.Attr("return_inverse", inverse).Attr("return_counts", count).Attr("sorted", sorted);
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

TEST(UniqueWithCountsAndSortingTest, InvalidOutputs)
{
    Sample<int32_t> s;
    EXPECT_EQ(s.Run(true), KERNEL_STATUS_PARAM_INVALID);
    EXPECT_EQ(s.Run(false, true), KERNEL_STATUS_PARAM_INVALID);
    s.indexType = DT_FLOAT;
    EXPECT_EQ(s.Run(), KERNEL_STATUS_PARAM_INVALID);
    EXPECT_EQ(s.y[0], 0);
}

TEST(UniqueWithCountsAndSortingTest, UnsupportedInput)
{
    Sample<int32_t> s;
    s.dtype = DT_STRING;
    EXPECT_EQ(s.Run(), KERNEL_STATUS_PARAM_INVALID);
}

TEST(UniqueWithCountsAndSortingTest, SortedInt32AndGuardElements)
{
    Sample<int32_t, int32_t> s;
    ASSERT_EQ(s.Run(), KERNEL_STATUS_OK);
    EXPECT_EQ(s.yShape, (std::vector<int64_t>{2}));
    EXPECT_EQ(s.indexShape, s.shape);
    EXPECT_EQ(s.countShape, (std::vector<int64_t>{2}));
    EXPECT_EQ(s.y[0], 1);
    EXPECT_EQ(s.y[1], 3);
    EXPECT_EQ((std::vector<int32_t>(s.indices, s.indices + 5)), (std::vector<int32_t>{1, 1, 0, 1, -1}));
    EXPECT_EQ((std::vector<int32_t>(s.counts, s.counts + 3)), (std::vector<int32_t>{1, 3, -1}));
}

TEST(UniqueWithCountsAndSortingTest, UnsortedCountsOnly)
{
    Sample<int16_t> s;
    s.dtype = DT_INT16;
    s.sorted = false;
    s.inverse = false;
    ASSERT_EQ(s.Run(), KERNEL_STATUS_OK);
    EXPECT_EQ(s.y[0], 3);
    EXPECT_EQ(s.y[1], 1);
    EXPECT_EQ(s.indices[2], 1);
    EXPECT_EQ(s.counts[0], 3);
    EXPECT_EQ(s.counts[1], 1);
}

TEST(UniqueWithCountsAndSortingTest, DoubleValuesOnly)
{
    Sample<double> s;
    s.dtype = DT_DOUBLE;
    s.inverse = false;
    s.count = false;
    ASSERT_EQ(s.Run(), KERNEL_STATUS_OK);
    EXPECT_EQ(s.y[0], 1.0);
    EXPECT_EQ(s.y[1], 3.0);
    EXPECT_EQ(s.indices[0], -1);
    EXPECT_EQ(s.counts[0], -1);
}

TEST(UniqueWithCountsAndSortingTest, DistinctNanAndSignedZeros)
{
    Sample<float> s;
    s.dtype = DT_FLOAT;
    s.x[0] = s.x[2] = std::numeric_limits<float>::quiet_NaN();
    s.x[1] = -0.0F;
    s.x[3] = 0.0F;
    ASSERT_EQ(s.Run(), KERNEL_STATUS_OK);
    EXPECT_EQ(s.y[0], 0.0F);
    EXPECT_TRUE(std::isnan(s.y[1]));
    EXPECT_TRUE(std::isnan(s.y[2]));
    EXPECT_EQ(s.counts[0], 2);
    EXPECT_EQ(s.counts[1], 1);
    EXPECT_EQ(s.counts[2], 1);
    EXPECT_EQ(s.indices[0], 1);
    EXPECT_EQ(s.indices[2], 2);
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

TEST(UniqueWithCountsAndSortingTest, RegisteredInputTypes)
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
}

TEST(UniqueWithCountsAndSortingTest, MissingOutputs)
{
    int32_t data = 1;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node.get(), "UniqueWithCountsAndSorting", "UniqueWithCountsAndSorting")
        .Input({"x", DT_INT32, {1}, &data})
        .Output({"y", DT_INT32, {1}, &data});
    CpuKernelContext ctx(HOST);
    ASSERT_EQ(ctx.Init(node.get()), KERNEL_STATUS_OK);
    EXPECT_EQ(CpuKernelRegister::Instance().RunCpuKernel(ctx), KERNEL_STATUS_PARAM_INVALID);
}

TEST(UniqueWithCountsAndSortingTest, InverseOnly)
{
    Sample<int32_t> sample;
    sample.count = false;
    ASSERT_EQ(sample.Run(), KERNEL_STATUS_OK);
    EXPECT_EQ(sample.indices[0], 1);
    EXPECT_EQ(sample.indices[2], 0);
    EXPECT_EQ(sample.counts[0], -1);
}

TEST(UniqueWithCountsAndSortingTest, TwoOutputs)
{
    Sample<int32_t> s;
    s.omitCounts = true;
    EXPECT_EQ(s.Run(), KERNEL_STATUS_PARAM_INVALID);
    s.count = false;
    ASSERT_EQ(s.Run(), KERNEL_STATUS_OK);
    EXPECT_EQ(s.yShape, (std::vector<int64_t>{2}));
    EXPECT_EQ((std::vector<int64_t>(s.indices, s.indices + 4)), (std::vector<int64_t>{1, 1, 0, 1}));
}

TEST(UniqueWithCountsAndSortingTest, DisabledScalarCounts)
{
    Sample<int32_t> s;
    s.nullCounts = true;
    EXPECT_EQ(s.Run(), KERNEL_STATUS_PARAM_INVALID);
    s.count = false;
    ASSERT_EQ(s.Run(), KERNEL_STATUS_OK);
    EXPECT_EQ(s.indices[0], 1);
    EXPECT_TRUE(s.countShape.empty());
    s.nullIndices = true;
    EXPECT_EQ(s.Run(), KERNEL_STATUS_PARAM_INVALID);
}

template <typename T>
void CheckDisabledShapes(DataType type, bool sorted)
{
    Sample<T> s;
    s.dtype = type;
    s.sorted = sorted;
    s.inverse = false;
    s.count = false;
    s.nullIndices = true;
    ASSERT_EQ(s.Run(), KERNEL_STATUS_OK);
    EXPECT_EQ(s.indexShape, s.shape);
    EXPECT_EQ(s.countShape, s.shape);
    EXPECT_EQ(s.counts[0], -1);
}

TEST(UniqueWithCountsAndSortingTest, PreserveDisabledShapes)
{
    CheckDisabledShapes<double>(DT_DOUBLE, true);
    CheckDisabledShapes<double>(DT_DOUBLE, false);
    CheckDisabledShapes<float>(DT_FLOAT, true);
}
} // namespace
