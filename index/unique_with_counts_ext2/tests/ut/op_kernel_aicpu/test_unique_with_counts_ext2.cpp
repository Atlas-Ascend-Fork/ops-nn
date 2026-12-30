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
#include <limits>
#include <vector>
#include "gtest/gtest.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"
#include "Eigen/Core"

namespace {
using namespace aicpu;
constexpr size_t kIdx = 1;
constexpr size_t kCount = 2;
constexpr size_t kInverse = 3;

template <typename T, typename Index = int64_t, typename Axis = int64_t>
struct Sample {
    DataType dtype = DT_INT32;
    DataType axisType = sizeof(Axis) == sizeof(int32_t) ? DT_INT32 : DT_INT64;
    DataType indexType = sizeof(Index) == sizeof(int32_t) ? DT_INT32 : DT_INT64;
    std::vector<int64_t> shape{2, 3};
    T x[6] = {T(2), T(1), T(2), T(4), T(3), T(4)};
    Axis axis = -1;
    T y[6] = {};
    Index idx[6] = {};
    Index counts[6] = {};
    Index inverse[6] = {-1, -1, -1, -1, -1, -1};
    bool returnInverse = true;
    bool sorted = false;
    std::vector<int64_t> outputShapes[4];

    uint32_t Run(bool defaults = false, bool mismatch = false, bool missing = false)
    {
        auto node = CpuKernelUtils::CreateNodeDef();
        NodeDefBuilder builder(node.get(), "UniqueWithCountsExt2", "UniqueWithCountsExt2");
        builder.Input({"x", dtype, shape, x})
            .Input({"axis", axisType, {1}, &axis})
            .Output({"y", dtype, shape, y})
            .Output({"idx", indexType, {6}, idx})
            .Output({"count", mismatch ? DT_INT32 : indexType, {6}, counts});
        if (!missing) {
            builder.Output({"inverse_idx", indexType, {returnInverse ? 6 : 0}, inverse});
        }
        if (!defaults) {
            builder.Attr("out_idx", static_cast<int64_t>(indexType))
                .Attr("sorted", sorted)
                .Attr("return_inverse", returnInverse);
        }
        CpuKernelContext ctx(HOST);
        if (ctx.Init(node.get()) != KERNEL_STATUS_OK) {
            ADD_FAILURE() << "Cannot initialize UniqueWithCountsExt2 context";
            return KERNEL_STATUS_INNER_ERROR;
        }
        const auto status = CpuKernelRegister::Instance().RunCpuKernel(ctx);
        if (status == KERNEL_STATUS_OK) {
            for (size_t i = 0; i < 4; ++i) {
                outputShapes[i] = ctx.Output(i)->GetTensorShape()->GetDimSizes();
            }
        }
        return status;
    }
};

template <typename T>
void CheckSlices(DataType dtype)
{
    Sample<T> s;
    s.dtype = dtype;
    ASSERT_EQ(s.Run(), KERNEL_STATUS_OK);
    EXPECT_EQ(s.outputShapes[0], (std::vector<int64_t>{2, 2}));
    EXPECT_EQ(s.outputShapes[kIdx], (std::vector<int64_t>{2}));
    EXPECT_EQ(s.outputShapes[kCount], (std::vector<int64_t>{2}));
    EXPECT_EQ(s.outputShapes[kInverse], (std::vector<int64_t>{3}));
    EXPECT_EQ(std::vector<T>(s.y, s.y + 4), (std::vector<T>{T(1), T(2), T(3), T(4)}));
    EXPECT_EQ(std::vector<int64_t>(s.idx, s.idx + 2), (std::vector<int64_t>{1, 0}));
    EXPECT_EQ(std::vector<int64_t>(s.counts, s.counts + 2), (std::vector<int64_t>{1, 2}));
    EXPECT_EQ(std::vector<int64_t>(s.inverse, s.inverse + 3), (std::vector<int64_t>{1, 0, 1}));
}

TEST(UniqueWithCountsExt2Test, NegativeAxis)
{
    CheckSlices<double>(DT_DOUBLE);
    CheckSlices<float>(DT_FLOAT);
    CheckSlices<Eigen::half>(DT_FLOAT16);
    CheckSlices<Eigen::bfloat16>(DT_BFLOAT16);
    CheckSlices<int8_t>(DT_INT8);
    CheckSlices<int16_t>(DT_INT16);
    CheckSlices<int32_t>(DT_INT32);
    CheckSlices<int64_t>(DT_INT64);
    CheckSlices<uint8_t>(DT_UINT8);
    CheckSlices<uint16_t>(DT_UINT16);
    CheckSlices<uint32_t>(DT_UINT32);
    CheckSlices<uint64_t>(DT_UINT64);
}

TEST(UniqueWithCountsExt2Test, AxisZeroInt32)
{
    Sample<int32_t, int32_t, int32_t> s;
    s.shape = {3, 2};
    s.axis = 0;
    s.sorted = true;
    s.x[4] = 2;
    s.x[5] = 1;
    ASSERT_EQ(s.Run(), KERNEL_STATUS_OK);
    EXPECT_EQ(s.outputShapes[0], (std::vector<int64_t>{2, 2}));
    EXPECT_EQ(std::vector<int32_t>(s.y, s.y + 4), (std::vector<int32_t>{2, 1, 2, 4}));
    EXPECT_EQ(std::vector<int32_t>(s.idx, s.idx + 2), (std::vector<int32_t>{0, 1}));
    EXPECT_EQ(std::vector<int32_t>(s.counts, s.counts + 2), (std::vector<int32_t>{2, 1}));
    EXPECT_EQ(std::vector<int32_t>(s.inverse, s.inverse + 3), (std::vector<int32_t>{0, 1, 0}));
}

TEST(UniqueWithCountsExt2Test, BoolVectorDefaults)
{
    Sample<bool> s;
    s.dtype = DT_BOOL;
    s.shape = {3};
    s.x[1] = false;
    s.returnInverse = false;
    ASSERT_EQ(s.Run(true), KERNEL_STATUS_OK);
    EXPECT_FALSE(s.y[0]);
    EXPECT_TRUE(s.y[1]);
    EXPECT_EQ(s.idx[0], 1);
    EXPECT_EQ(s.counts[1], 2);
    EXPECT_EQ(s.inverse[1], -1);
    EXPECT_EQ(s.outputShapes[kInverse], (std::vector<int64_t>{0}));
}

TEST(UniqueWithCountsExt2Test, DisabledInverse)
{
    Sample<int32_t> s;
    s.returnInverse = false;
    ASSERT_EQ(s.Run(), KERNEL_STATUS_OK);
    EXPECT_EQ(s.y[0], 1);
    EXPECT_EQ(s.counts[1], 2);
    EXPECT_EQ(std::vector<int64_t>(s.inverse, s.inverse + 6), std::vector<int64_t>(6, -1));
    EXPECT_EQ(s.outputShapes[kInverse], (std::vector<int64_t>{0}));
}

TEST(UniqueWithCountsExt2Test, MiddleAxis)
{
    Sample<int32_t> s;
    s.shape = {1, 3, 2};
    s.axis = 1;
    s.x[4] = 2;
    s.x[5] = 1;
    ASSERT_EQ(s.Run(), KERNEL_STATUS_OK);
    EXPECT_EQ(s.outputShapes[0], (std::vector<int64_t>{1, 2, 2}));
    EXPECT_EQ(std::vector<int32_t>(s.y, s.y + 4), (std::vector<int32_t>{2, 1, 2, 4}));
    EXPECT_EQ(s.counts[0], 2);
    EXPECT_EQ(s.inverse[2], 0);
}

TEST(UniqueWithCountsExt2Test, DisabledInverseAxisZero)
{
    Sample<int32_t> s;
    s.shape = {2, 3};
    s.axis = 0;
    s.returnInverse = false;
    ASSERT_EQ(s.Run(), KERNEL_STATUS_OK);
    EXPECT_EQ(s.idx[0], 0);
    EXPECT_EQ(s.counts[0], 1);
    EXPECT_EQ(s.inverse[0], -1);
    EXPECT_EQ(s.outputShapes[kInverse], (std::vector<int64_t>{0}));
}

TEST(UniqueWithCountsExt2Test, NanSlicesRemainDistinct)
{
    Sample<float> s;
    s.dtype = DT_FLOAT;
    s.shape = {3};
    s.x[0] = s.x[2] = std::numeric_limits<float>::quiet_NaN();
    ASSERT_EQ(s.Run(), KERNEL_STATUS_OK);
    EXPECT_EQ(s.y[0], 1);
    EXPECT_TRUE(std::isnan(s.y[1]));
    EXPECT_TRUE(std::isnan(s.y[2]));
    EXPECT_EQ(s.counts[2], 1);
}

TEST(UniqueWithCountsExt2Test, EmptyAxis)
{
    Sample<int32_t> s;
    s.shape = {2, 0};
    ASSERT_EQ(s.Run(), KERNEL_STATUS_OK);
    EXPECT_EQ(s.outputShapes[0], s.shape);
    EXPECT_EQ(s.outputShapes[kCount], (std::vector<int64_t>{0}));
    EXPECT_EQ(s.inverse[0], -1);
}

TEST(UniqueWithCountsExt2Test, InvalidAxis)
{
    Sample<int32_t> s;
    s.axis = 2;
    EXPECT_EQ(s.Run(), KERNEL_STATUS_PARAM_INVALID);
    s.axis = -3;
    EXPECT_EQ(s.Run(), KERNEL_STATUS_PARAM_INVALID);
    s.axis = 0;
    s.axisType = DT_FLOAT;
    EXPECT_EQ(s.Run(), KERNEL_STATUS_PARAM_INVALID);
}

TEST(UniqueWithCountsExt2Test, EmptySlices)
{
    Sample<int32_t> s;
    s.axis = 0;
    s.shape = {2, 0};
    ASSERT_EQ(s.Run(), KERNEL_STATUS_OK);
    EXPECT_EQ(s.outputShapes[0], (std::vector<int64_t>{0, 0}));
    EXPECT_EQ(s.outputShapes[kIdx], (std::vector<int64_t>{0}));
    EXPECT_EQ(s.outputShapes[kCount], (std::vector<int64_t>{0}));
    EXPECT_EQ(s.outputShapes[kInverse], (std::vector<int64_t>{2}));
    EXPECT_EQ(s.inverse[0], 0);
    EXPECT_EQ(s.inverse[1], 0);

    s.axis = 1;
    s.shape = {0, 2};
    ASSERT_EQ(s.Run(), KERNEL_STATUS_OK);
    EXPECT_EQ(s.outputShapes[0], (std::vector<int64_t>{0, 1}));
    EXPECT_EQ(s.outputShapes[kIdx], (std::vector<int64_t>{1}));
    EXPECT_EQ(s.idx[0], 0);
    EXPECT_EQ(s.counts[0], 2);
    EXPECT_EQ(s.inverse[1], 0);
}

TEST(UniqueWithCountsExt2Test, InvalidTypesAndArity)
{
    Sample<int32_t> s;
    EXPECT_EQ(s.Run(false, true), KERNEL_STATUS_PARAM_INVALID);
    EXPECT_EQ(s.Run(false, false, true), KERNEL_STATUS_PARAM_INVALID);
    s.indexType = DT_FLOAT;
    EXPECT_EQ(s.Run(), KERNEL_STATUS_PARAM_INVALID);
    s.indexType = DT_INT64;
    s.dtype = DT_STRING;
    EXPECT_EQ(s.Run(), KERNEL_STATUS_PARAM_INVALID);
}
} // namespace
