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
void CheckCtcLossGrad(DataType realType, DataType indexType, int64_t blank = 0)
{
    const Real logHalf = std::log(Real{0.5});
    Real probabilities[] = {logHalf, logHalf};
    Real alpha[] = {logHalf, logHalf, -std::numeric_limits<Real>::infinity()};
    Real loss = -logHalf;
    Real upstream = 1;
    Index target = 1;
    Index length = 1;
    Real grad[2] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node.get(), "CTCLossV2Grad", "CTCLossV2Grad")
        .Input({"grad_out", realType, {1}, &upstream})
        .Input({"log_probs", realType, {1, 1, 2}, probabilities})
        .Input({"targets", indexType, {1}, &target})
        .Input({"input_lengths", indexType, {1}, &length})
        .Input({"target_lengths", indexType, {1}, &length})
        .Input({"neg_log_likelihood", realType, {1}, &loss})
        .Input({"log_alpha", realType, {1, 1, 3}, alpha})
        .Output({"grad", realType, {1, 1, 2}, grad})
        .Attr("blank", blank);
    if (blank < 0) {
        RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
        return;
    }
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_NEAR(grad[0], 0.5, 1e-6);
    EXPECT_NEAR(grad[1], -0.5, 1e-6);
}

TEST(CTCLossV2GradAicpu, FloatInt32) { CheckCtcLossGrad<float, int32_t>(DT_FLOAT, DT_INT32); }

TEST(CTCLossV2GradAicpu, DoubleInt64) { CheckCtcLossGrad<double, int64_t>(DT_DOUBLE, DT_INT64); }

TEST(CTCLossV2GradAicpu, RejectsNegativeBlank) { CheckCtcLossGrad<float, int32_t>(DT_FLOAT, DT_INT32, -1); }

TEST(CTCLossV2GradAicpu, FloatInt64) { CheckCtcLossGrad<float, int64_t>(DT_FLOAT, DT_INT64); }

TEST(CTCLossV2GradAicpu, DoubleInt32) { CheckCtcLossGrad<double, int32_t>(DT_DOUBLE, DT_INT32); }

void CheckMixedLengths(DataType targetType, DataType inputLengthType, DataType targetLengthType)
{
    // Two samples expose an incorrect stride when an int64 length is read as int32.
    int32_t narrow[] = {1, 1};
    int64_t wide[] = {1, 1};
    auto data = [&](DataType type) -> void* { return type == DT_INT32 ? static_cast<void*>(narrow) : wide; };
    const double logHalf = std::log(0.5);
    const double negInf = -std::numeric_limits<double>::infinity();
    double upstream[] = {1, 2};
    double probabilities[] = {logHalf, logHalf, logHalf, logHalf};
    double loss[] = {-logHalf, -logHalf};
    double alpha[] = {logHalf, logHalf, negInf, logHalf, logHalf, negInf};
    double grad[4] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node.get(), "CTCLossV2Grad", "CTCLossV2Grad")
        .Input({"grad_out", DT_DOUBLE, {2}, upstream})
        .Input({"log_probs", DT_DOUBLE, {1, 2, 2}, probabilities})
        .Input({"targets", targetType, {2}, data(targetType)})
        .Input({"input_lengths", inputLengthType, {2}, data(inputLengthType)})
        .Input({"target_lengths", targetLengthType, {2}, data(targetLengthType)})
        .Input({"neg_log_likelihood", DT_DOUBLE, {2}, loss})
        .Input({"log_alpha", DT_DOUBLE, {2, 1, 3}, alpha})
        .Output({"grad", DT_DOUBLE, {1, 2, 2}, grad});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_NEAR(grad[0], 0.5, 1e-6);
    EXPECT_NEAR(grad[1], -0.5, 1e-6);
    EXPECT_NEAR(grad[2], 1.0, 1e-6);
    EXPECT_NEAR(grad[3], -1.0, 1e-6);
}

TEST(CTCLossV2GradAicpu, MixedLengthsWithInt32Targets)
{
    CheckMixedLengths(DT_INT32, DT_INT64, DT_INT64);
    CheckMixedLengths(DT_INT32, DT_INT32, DT_INT64);
    CheckMixedLengths(DT_INT32, DT_INT64, DT_INT32);
}

TEST(CTCLossV2GradAicpu, MixedLengthsWithInt64Targets)
{
    CheckMixedLengths(DT_INT64, DT_INT32, DT_INT32);
    CheckMixedLengths(DT_INT64, DT_INT32, DT_INT64);
    CheckMixedLengths(DT_INT64, DT_INT64, DT_INT32);
}

TEST(CTCLossV2GradAicpu, TwoTimeStepsWithPaddedTarget)
{
    // Three paths collapse to label 1: [0, 1], [1, 0] and [1, 1].
    const double p = std::log(0.5);
    double probabilities[] = {p, p, p, p};
    int32_t targets[] = {1, 0};
    int32_t inputLength = 2;
    int32_t targetLength = 1;
    double upstream = 1;
    double loss = -std::log(0.75);
    double alpha[] = {p, p, -std::numeric_limits<double>::infinity(), 2 * p, p, 2 * p};
    double grad[4] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node.get(), "CTCLossV2Grad", "CTCLossV2Grad")
        .Input({"grad_out", DT_DOUBLE, {1}, &upstream})
        .Input({"log_probs", DT_DOUBLE, {2, 1, 2}, probabilities})
        .Input({"targets", DT_INT32, {1, 2}, targets})
        .Input({"input_lengths", DT_INT32, {1}, &inputLength})
        .Input({"target_lengths", DT_INT32, {1}, &targetLength})
        .Input({"neg_log_likelihood", DT_DOUBLE, {1}, &loss})
        .Input({"log_alpha", DT_DOUBLE, {1, 2, 3}, alpha})
        .Output({"grad", DT_DOUBLE, {2, 1, 2}, grad});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    for (int t = 0; t < 2; ++t) {
        EXPECT_NEAR(grad[2 * t], 1.0 / 6, 1e-6);
        EXPECT_NEAR(grad[2 * t + 1], -1.0 / 6, 1e-6);
    }
}
} // namespace
