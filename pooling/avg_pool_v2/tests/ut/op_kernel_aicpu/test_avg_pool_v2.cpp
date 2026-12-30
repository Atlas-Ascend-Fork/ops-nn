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
#include <cstdint>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#define private public
#define protected public
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"
#undef protected
#undef private
#include "utils/aicpu_test_utils.h"

namespace {
using namespace aicpu;
using std::string;

template <typename Real>
void CheckAvgPool(DataType dtype, int64_t stride = 1)
{
    Real x[] = {Real(1), Real(3), Real(5), Real(7)};
    Real y = Real(0);
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node.get(), "AvgPoolV2", "AvgPoolV2")
        .Input({"x", dtype, {1, 1, 2, 2}, x})
        .Output({"y", dtype, {1, 1, 1, 1}, &y})
        .Attr("ksize", std::vector<int64_t>{1, 1, 2, 2})
        .Attr("strides", std::vector<int64_t>{1, 1, stride, stride})
        .Attr("data_format", string("NCHW"));
    if (stride == 0) {
        RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
        return;
    }
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(static_cast<double>(y), 4.0);
}

TEST(AvgPoolV2Aicpu, Float) { CheckAvgPool<float>(DT_FLOAT); }

TEST(AvgPoolV2Aicpu, Double) { CheckAvgPool<double>(DT_DOUBLE); }

TEST(AvgPoolV2Aicpu, RejectsZeroSpatialStride) { CheckAvgPool<float>(DT_FLOAT, 0); }

TEST(AvgPoolV2Aicpu, PreservesNhwcChannelOrder)
{
    float x[] = {1, 10, 3, 20, 5, 30, 7, 40};
    float y[2] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node.get(), "AvgPoolV2", "AvgPoolV2")
        .Input({"x", DT_FLOAT, {1, 2, 2, 2}, x})
        .Output({"y", DT_FLOAT, {1, 1, 1, 2}, y})
        .Attr("ksize", std::vector<int64_t>{1, 2, 2, 1})
        .Attr("strides", std::vector<int64_t>{1, 1, 1, 1})
        .Attr("data_format", string("NHWC"));
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_FLOAT_EQ(y[0], 4);
    EXPECT_FLOAT_EQ(y[1], 25);
}

TEST(AvgPoolV2Aicpu, UsesAsymmetricSamePadding)
{
    float x[] = {1, 2, 3, 4};
    float y[4] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node.get(), "AvgPoolV2", "AvgPoolV2")
        .Input({"x", DT_FLOAT, {1, 1, 2, 2}, x})
        .Output({"y", DT_FLOAT, {1, 1, 2, 2}, y})
        .Attr("ksize", std::vector<int64_t>{1, 1, 2, 2})
        .Attr("strides", std::vector<int64_t>{1, 1, 1, 1})
        .Attr("padding_mode", string("SAME"))
        .Attr("exclusive", false);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_FLOAT_EQ(y[0], 2.5);
    EXPECT_FLOAT_EQ(y[1], 1.5);
    EXPECT_FLOAT_EQ(y[2], 1.75);
    EXPECT_FLOAT_EQ(y[3], 1);
}

TEST(AvgPoolV2Aicpu, GlobalSameProducesSingleValue)
{
    float x[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    // Guard the three extra positions a 2x2 sliding output would overwrite.
    float y[] = {0, -99, -99, -99};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node.get(), "AvgPoolV2", "AvgPoolV2")
        .Input({"x", DT_FLOAT, {1, 1, 4, 4}, x})
        .Output({"y", DT_FLOAT, {1, 1, 1, 1}, y})
        .Attr("ksize", std::vector<int64_t>{1, 1, 2, 2})
        .Attr("strides", std::vector<int64_t>{1, 1, 2, 2})
        .Attr("data_format", string("NCHW"))
        .Attr("padding_mode", string("SAME"))
        .Attr("global_pooling", true)
        .Attr("exclusive", true);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_FLOAT_EQ(y[0], 8.5F);
    EXPECT_FLOAT_EQ(y[1], -99);
    EXPECT_FLOAT_EQ(y[2], -99);
    EXPECT_FLOAT_EQ(y[3], -99);
}

TEST(AvgPoolV2Aicpu, ValidWindowLargerThanInputLeavesEmptyOutput)
{
    float x[12] = {};
    float guard = -99;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node.get(), "AvgPoolV2", "AvgPoolV2")
        .Input({"x", DT_FLOAT, {1, 1, 3, 4}, x})
        .Output({"y", DT_FLOAT, {1, 1, 0, 1}, &guard})
        .Attr("ksize", std::vector<int64_t>{1, 1, 4, 4})
        .Attr("strides", std::vector<int64_t>{1, 1, 2, 2})
        .Attr("padding_mode", string("VALID"))
        .Attr("ceil_mode", false);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_FLOAT_EQ(guard, -99);
}

TEST(AvgPoolV2Aicpu, HonorsDivisorOverride)
{
    float x[] = {1, 3, 5, 7};
    float y = 0;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node.get(), "AvgPoolV2", "AvgPoolV2")
        .Input({"x", DT_FLOAT, {1, 1, 2, 2}, x})
        .Output({"y", DT_FLOAT, {1, 1, 1, 1}, &y})
        .Attr("ksize", std::vector<int64_t>{1, 1, 2, 2})
        .Attr("strides", std::vector<int64_t>{1, 1, 1, 1})
        .Attr("divisor_override", int64_t{2});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_FLOAT_EQ(y, 8);
}
} // namespace
