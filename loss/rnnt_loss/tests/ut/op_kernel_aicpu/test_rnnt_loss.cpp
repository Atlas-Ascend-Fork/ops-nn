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

void CheckSingleLabel(int32_t label)
{
    const float logHalf = std::log(0.5F);
    float acts[] = {logHalf, logHalf, logHalf, logHalf};
    int32_t length = 1;
    float cost = 0;
    float grads[4] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node.get(), "RNNTLoss", "RNNTLoss")
        .Input({"acts", DT_FLOAT, {1, 1, 2, 2}, acts})
        .Input({"labels", DT_INT32, {1, 1}, &label})
        .Input({"input_lengths", DT_INT32, {1}, &length})
        .Input({"label_lengths", DT_INT32, {1}, &length})
        .Output({"costs", DT_FLOAT, {1}, &cost})
        .Output({"grads", DT_FLOAT, {1, 1, 2, 2}, grads});
    if (label == 2) {
        RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
        return;
    }
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_NEAR(cost, -2 * logHalf, 1e-6);
    EXPECT_NEAR(grads[0], 0, 1e-6);
    EXPECT_NEAR(grads[1], -1, 1e-6);
    EXPECT_NEAR(grads[2], -1, 1e-6);
    EXPECT_NEAR(grads[3], 0, 1e-6);
}

TEST(RNNTLossAicpu, SingleLabelSingleTimeStep) { CheckSingleLabel(1); }

TEST(RNNTLossAicpu, RejectsOutOfRangeLabel) { CheckSingleLabel(2); }

TEST(RNNTLossAicpu, RejectsInvalidLabelShapesWithEnoughElements)
{
    float acts[72] = {};
    int32_t labels[9] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
    int32_t inputLengths[] = {2, 3};
    int32_t labelLengths[] = {1, 3};
    float costs[2] = {};
    float grads[72] = {};
    const std::vector<std::vector<int64_t>> shapes{{2, 4}, {3, 3}, {2, 1, 3}};
    for (const auto& shape : shapes) {
        auto node = CpuKernelUtils::CreateNodeDef();
        NodeDefBuilder(node.get(), "RNNTLoss", "RNNTLoss")
            .Input({"acts", DT_FLOAT, {2, 3, 4, 3}, acts})
            .Input({"labels", DT_INT32, shape, labels})
            .Input({"input_lengths", DT_INT32, {2}, inputLengths})
            .Input({"label_lengths", DT_INT32, {2}, labelLengths})
            .Output({"costs", DT_FLOAT, {2}, costs})
            .Output({"grads", DT_FLOAT, {2, 3, 4, 3}, grads});
        RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
    }
}

void CheckLargeInputGolden(const std::vector<int64_t>& labelShape)
{
    const float logits[] = {0.065357F, 0.787530F, 0.081592F, 0.529716F, 0.750675F, 0.754135F, 0.609764F, 0.868140F,
                            0.622532F, 0.668522F, 0.858039F, 0.164539F, 0.989780F, 0.944298F, 0.603168F, 0.946783F,
                            0.666203F, 0.286882F, 0.094184F, 0.366674F, 0.736168F, 0.166680F, 0.714154F, 0.399400F,
                            0.535982F, 0.291821F, 0.612642F, 0.324241F, 0.800764F, 0.524106F, 0.779195F, 0.183314F,
                            0.113745F, 0.240222F, 0.339470F, 0.134160F, 0.505562F, 0.051597F, 0.640290F, 0.430733F,
                            0.829473F, 0.177467F, 0.320700F, 0.042883F, 0.302803F, 0.675178F, 0.569537F, 0.558474F,
                            0.083132F, 0.060165F, 0.107958F, 0.748615F, 0.943918F, 0.486356F, 0.418199F, 0.652408F,
                            0.024243F, 0.134582F, 0.366342F, 0.295830F, 0.923670F, 0.689929F, 0.741898F, 0.250005F,
                            0.603430F, 0.987289F, 0.592606F, 0.884672F, 0.543450F, 0.660770F, 0.377128F, 0.358021F};
    const float expectedCosts[] = {4.2806528590890736F, 3.9384369822503591F};
    const float expectedGrads[] = {
        -0.432226F, -0.567774F, 0.0F, -0.365650F, 0.0F,       -0.202123F, -0.202123F, 0.0F, 0.0F,
        -0.165217F, -0.267010F, 0.0F, -0.394365F, 0.0F,       -0.238294F, -0.440418F, 0.0F, 0.0F,
        -0.052130F, -0.113087F, 0.0F, -0.183138F, 0.0F,       -0.324314F, -0.764732F, 0.0F, 0.0F,
        0.0F,       -0.052130F, 0.0F, 0.0F,       0.0F,       -0.235268F, -1.0F,      0.0F, 0.0F,
        -0.716142F, -0.283858F, 0.0F, -0.183829F, -0.100028F, 0.0F,       -0.100028F, 0.0F, 0.0F,
        -0.411218F, -0.304924F, 0.0F, -0.329576F, -0.159178F, 0.0F,       -0.259206F, 0.0F, 0.0F,
        -0.116076F, -0.295142F, 0.0F, -0.286533F, -0.338184F, 0.0F,       -0.597390F, 0.0F, 0.0F,
        0.0F,       -0.116076F, 0.0F, 0.0F,       -0.402610F, 0.0F,       -1.0F,      0.0F, 0.0F};

    constexpr int kClassCount = 3;
    float acts[72];
    for (int i = 0; i < 72; i += kClassCount) {
        const float logSum = std::log(std::exp(logits[i]) + std::exp(logits[i + 1]) + std::exp(logits[i + 2]));
        for (int c = 0; c < kClassCount; ++c) {
            acts[i + c] = logits[i + c] - logSum;
        }
    }

    int32_t labels[] = {1, 2, 1, 1};
    int32_t inputLengths[] = {4, 4};
    int32_t labelLengths[] = {2, 2};
    float costs[2] = {};
    float grads[72] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node.get(), "RNNTLoss", "RNNTLoss")
        .Input({"acts", DT_FLOAT, {2, 4, 3, 3}, acts})
        .Input({"labels", DT_INT32, labelShape, labels})
        .Input({"input_lengths", DT_INT32, {2}, inputLengths})
        .Input({"label_lengths", DT_INT32, {2}, labelLengths})
        .Output({"costs", DT_FLOAT, {2}, costs})
        .Output({"grads", DT_FLOAT, {2, 4, 3, 3}, grads});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);

    for (int i = 0; i < 2; ++i) {
        EXPECT_NEAR(costs[i], expectedCosts[i], 1e-5) << "cost index " << i;
    }
    for (int i = 0; i < 72; ++i) {
        EXPECT_NEAR(grads[i], expectedGrads[i], 1e-5) << "gradient index " << i;
    }
}

TEST(RNNTLossAicpu, MatchesCanndevLargeInputGolden) { CheckLargeInputGolden({2, 2}); }

TEST(RNNTLossAicpu, MatchesCanndevLargeInputGoldenWithFlatLabels) { CheckLargeInputGolden({4}); }
} // namespace
