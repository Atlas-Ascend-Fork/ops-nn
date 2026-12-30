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

template <typename Index>
void CheckNllLossGrad(DataType indexType, const string& reduction, Index lastTarget, float expectedFirst,
                      float expectedLast, uint32_t expectedStatus)
{
    float x[] = {-1, -2, -3, -4};
    float upstream[] = {2, 4};
    Index targets[] = {0, lastTarget};
    float weights[] = {1, 3};
    float totalWeight = 4;
    float grad[] = {1, 1, 1, 1};
    const std::vector<int64_t> upstreamShape = {reduction == "none" ? 2 : 1};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node.get(), "NLLLossGrad", "NLLLossGrad")
        .Input({"x", DT_FLOAT, {2, 2}, x})
        .Input({"y_grad", DT_FLOAT, upstreamShape, upstream})
        .Input({"target", indexType, {2}, targets})
        .Input({"weight", DT_FLOAT, {2}, weights})
        .Input({"total_weight", DT_FLOAT, {1}, &totalWeight})
        .Output({"x_grad", DT_FLOAT, {2, 2}, grad})
        .Attr("reduction", reduction);
    RUN_KERNEL(node, HOST, expectedStatus);
    if (expectedStatus == KERNEL_STATUS_OK) {
        EXPECT_FLOAT_EQ(grad[0], expectedFirst);
        EXPECT_FLOAT_EQ(grad[1], 0);
        EXPECT_FLOAT_EQ(grad[2], 0);
        EXPECT_FLOAT_EQ(grad[3], expectedLast);
    }
}

TEST(NLLLossGradAicpu, WeightedMeanInt32)
{
    CheckNllLossGrad<int32_t>(DT_INT32, "mean", 1, -0.5F, -1.5F, KERNEL_STATUS_OK);
}

TEST(NLLLossGradAicpu, UnreducedInt64) { CheckNllLossGrad<int64_t>(DT_INT64, "none", 1, -2, -12, KERNEL_STATUS_OK); }

TEST(NLLLossGradAicpu, RejectsOutOfRangeTarget)
{
    CheckNllLossGrad<int64_t>(DT_INT64, "mean", 2, 0, 0, KERNEL_STATUS_PARAM_INVALID);
}

TEST(NLLLossGradAicpu, IgnoresSentinelInBatchedInput)
{
    CheckNllLossGrad<int64_t>(DT_INT64, "none", -100, -2, 0, KERNEL_STATUS_OK);
}
} // namespace
