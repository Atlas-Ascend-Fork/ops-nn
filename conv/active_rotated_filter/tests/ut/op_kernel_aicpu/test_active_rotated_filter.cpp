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
#include <vector>
#include "utils/aicpu_test_utils.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"

using namespace aicpu;
using std::string;
namespace {
template <typename T, typename Index>
void CheckFilter(DataType dtype, DataType indexType, Index first, uint32_t expectedStatus)
{
    T input[] = {T(1), T(2), T(3), T(4)};
    Index indices[] = {first, 2, 2, 1};
    T output[8] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "ActiveRotatedFilter", "ActiveRotatedFilter");
    builder.Input({"x", dtype, {1, 2, 1, 1, 2}, input})
        .Input({"indices", indexType, {1, 1, 2, 2}, indices})
        .Output({"y", dtype, {2, 2, 1, 2}, output});
    RUN_KERNEL(node, HOST, expectedStatus);
    if (expectedStatus == KERNEL_STATUS_OK) {
        const T expected[] = {T(1), T(2), T(3), T(4), T(2), T(1), T(4), T(3)};
        for (size_t i = 0; i < 8; ++i) {
            EXPECT_EQ(output[i], expected[i]);
        }
    }
}
TEST(ActiveRotatedFilterAicpu, FloatInt32) { CheckFilter<float, int32_t>(DT_FLOAT, DT_INT32, 1, KERNEL_STATUS_OK); }
TEST(ActiveRotatedFilterAicpu, HalfInt64)
{
    CheckFilter<Eigen::half, int64_t>(DT_FLOAT16, DT_INT64, 1, KERNEL_STATUS_OK);
}
TEST(ActiveRotatedFilterAicpu, Int32Int64) { CheckFilter<int32_t, int64_t>(DT_INT32, DT_INT64, 1, KERNEL_STATUS_OK); }
TEST(ActiveRotatedFilterAicpu, OutOfBounds)
{
    CheckFilter<float, int64_t>(DT_FLOAT, DT_INT64, 3, KERNEL_STATUS_PARAM_INVALID);
}
TEST(ActiveRotatedFilterAicpu, ZeroIndex)
{
    CheckFilter<float, int32_t>(DT_FLOAT, DT_INT32, 0, KERNEL_STATUS_PARAM_INVALID);
}
TEST(ActiveRotatedFilterAicpu, DuplicateIndex)
{
    CheckFilter<float, int32_t>(DT_FLOAT, DT_INT32, 2, KERNEL_STATUS_PARAM_INVALID);
}
TEST(ActiveRotatedFilterAicpu, InvalidIndexType)
{
    CheckFilter<float, float>(DT_FLOAT, DT_FLOAT, 1, KERNEL_STATUS_PARAM_INVALID);
}
TEST(ActiveRotatedFilterAicpu, UnsupportedType)
{
    CheckFilter<double, int32_t>(DT_DOUBLE, DT_INT32, 1, KERNEL_STATUS_PARAM_INVALID);
}

TEST(ActiveRotatedFilterAicpu, ParallelMultipleOrientations)
{
    constexpr int64_t planes = 20001;
    std::vector<float> input(planes * 2);
    std::vector<float> output(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(i);
    }
    int32_t indices[] = {2, 1};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "ActiveRotatedFilter", "ActiveRotatedFilter");
    builder.Input({"x", DT_FLOAT, {planes, 1, 2, 1, 1}, input.data()})
        .Input({"indices", DT_INT32, {2, 1, 1, 1}, indices})
        .Output({"y", DT_FLOAT, {planes, 2, 1, 1}, output.data()});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    for (size_t i = 0; i < output.size(); i += 2) {
        ASSERT_EQ(output[i], input[i + 1]);
        ASSERT_EQ(output[i + 1], input[i]);
    }
}

} // namespace
