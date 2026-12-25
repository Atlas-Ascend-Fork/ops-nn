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
#include <limits>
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

template <typename Real, typename Index>
void CheckCtcLoss(DataType realType, DataType indexType, int64_t blank = 0)
{
    const Real logHalf = std::log(Real{0.5});
    Real probabilities[] = {logHalf, logHalf};
    Index target = 1;
    Index length = 1;
    Real loss = 0;
    Real alpha[3] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node.get(), "CTCLossV2", "CTCLossV2")
        .Input({"log_probs", realType, {1, 1, 2}, probabilities})
        .Input({"targets", indexType, {1}, &target})
        .Input({"input_lengths", indexType, {1}, &length})
        .Input({"target_lengths", indexType, {1}, &length})
        .Output({"neg_log_likelihood", realType, {1}, &loss})
        .Output({"log_alpha", realType, {1, 1, 3}, alpha})
        .Attr("blank", blank);
    if (blank < 0) {
        RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
        return;
    }
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_NEAR(loss, -logHalf, 1e-6);
    EXPECT_NEAR(alpha[0], logHalf, 1e-6);
    EXPECT_NEAR(alpha[1], logHalf, 1e-6);
    EXPECT_EQ(alpha[2], -std::numeric_limits<Real>::infinity());
}

TEST(CTCLossV2Aicpu, FloatInt32) { CheckCtcLoss<float, int32_t>(DT_FLOAT, DT_INT32); }

TEST(CTCLossV2Aicpu, DoubleInt64) { CheckCtcLoss<double, int64_t>(DT_DOUBLE, DT_INT64); }

TEST(CTCLossV2Aicpu, RejectsNegativeBlank) { CheckCtcLoss<float, int32_t>(DT_FLOAT, DT_INT32, -1); }

TEST(CTCLossV2Aicpu, FloatInt64) { CheckCtcLoss<float, int64_t>(DT_FLOAT, DT_INT64); }

TEST(CTCLossV2Aicpu, DoubleInt32) { CheckCtcLoss<double, int32_t>(DT_DOUBLE, DT_INT32); }

TEST(CTCLossV2Aicpu, TwoTimeStepsWithPaddedTarget)
{
    // Three paths collapse to label 1: [0, 1], [1, 0] and [1, 1].
    const double p = std::log(0.5);
    double probabilities[] = {p, p, p, p, p, p};
    int32_t targets[] = {1, 0};
    int32_t inputLength = 2;
    int32_t targetLength = 1;
    double loss = 0;
    double alpha[3][8] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node.get(), "CTCLossV2", "CTCLossV2")
        .Input({"log_probs", DT_DOUBLE, {3, 1, 2}, probabilities})
        .Input({"targets", DT_INT32, {1, 2}, targets})
        .Input({"input_lengths", DT_INT32, {1}, &inputLength})
        .Input({"target_lengths", DT_INT32, {1}, &targetLength})
        .Output({"neg_log_likelihood", DT_DOUBLE, {1}, &loss})
        .Output({"log_alpha", DT_DOUBLE, {1, 3, 8}, alpha});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_NEAR(loss, -std::log(0.75), 1e-6);
    EXPECT_NEAR(alpha[1][0], 2 * p, 1e-6);
    EXPECT_NEAR(alpha[1][1], p, 1e-6);
    EXPECT_NEAR(alpha[1][2], 2 * p, 1e-6);
    // Only two time steps and three states are valid. Check both padding dimensions.
    const double negInf = -std::numeric_limits<double>::infinity();
    for (int t = 0; t < 3; ++t) {
        for (int s = 0; s < 8; ++s) {
            if (t >= inputLength || s >= 2 * targetLength + 1) {
                EXPECT_EQ(alpha[t][s], negInf) << "t=" << t << ", s=" << s;
            }
        }
    }
}
} // namespace
