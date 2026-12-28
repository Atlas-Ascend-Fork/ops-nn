/**
 * Copyright (c) 2026 dhltat.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>
#include "acl_op_runner.h"

namespace {
void CheckValues(const std::vector<float>& actual, const std::vector<double>& expected)
{
    if (actual.size() != expected.size()) {
        throw std::runtime_error("Output length mismatch");
    }
    for (size_t i = 0; i < actual.size(); ++i) {
        const double tolerance = 1.0e-4 + 1.0e-4 * std::abs(expected[i]);
        if (!std::isfinite(actual[i]) || std::abs(actual[i] - expected[i]) > tolerance) {
            throw std::runtime_error("Numerical mismatch at element " + std::to_string(i));
        }
    }
}

void CheckNorm(example::Runtime& runtime, int64_t groups)
{
    constexpr int64_t batch = 2;
    constexpr int64_t channels = 4;
    constexpr int64_t spatial = 30;
    constexpr float epsilon = 1.0e-5F;
    const std::vector<int64_t> shape = {batch, channels, 2, 3, 5};
    std::vector<float> input(batch * channels * spatial);
    std::vector<float> scale(channels), offset(channels);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(static_cast<int>(i % 41) - 20) / 7.0F;
    }
    for (int64_t c = 0; c < channels; ++c) {
        scale[c] = 0.5F * static_cast<float>(c + 1);
        offset[c] = 0.25F * static_cast<float>(c - 2);
    }
    std::vector<double> expected(input.size()), expectedMean(channels), expectedVariance(channels);

    (void)groups;
    const double count = static_cast<double>(batch * spatial);
    for (int64_t c = 0; c < channels; ++c) {
        double sum = 0.0;
        for (int64_t n = 0; n < batch; ++n) {
            for (int64_t s = 0; s < spatial; ++s) {
                sum += input[(n * channels + c) * spatial + s];
            }
        }
        const double mean = sum / count;
        double variance = 0.0;
        for (int64_t n = 0; n < batch; ++n) {
            for (int64_t s = 0; s < spatial; ++s) {
                const double delta = input[(n * channels + c) * spatial + s] - mean;
                variance += delta * delta;
            }
        }
        variance /= count;
        expectedMean[c] = mean;
        expectedVariance[c] = variance;
        for (int64_t n = 0; n < batch; ++n) {
            for (int64_t s = 0; s < spatial; ++s) {
                const int64_t i = (n * channels + c) * spatial + s;
                expected[i] = (input[i] - mean) / std::sqrt(variance + epsilon) * scale[c] + offset[c];
            }
        }
    }

    example::Tensor x, gamma, beta, y;
    x.Init(ACL_FLOAT, shape, input.size() * sizeof(float), input.data());
    gamma.Init(ACL_FLOAT, {channels}, channels * sizeof(float), scale.data());
    beta.Init(ACL_FLOAT, {channels}, channels * sizeof(float), offset.data());
    y.Init(ACL_FLOAT, shape, input.size() * sizeof(float));
    example::Tensor mean, variance;
    mean.Init(ACL_FLOAT, {channels}, channels * sizeof(float));
    variance.Init(ACL_FLOAT, {channels}, channels * sizeof(float));
    example::Attributes attrs;
    example::Check(aclopSetAttrFloat(attrs.value, "epsilon", epsilon), "epsilon");

    const aclTensorDesc* inputDesc[] = {x.desc, gamma.desc, beta.desc};
    const aclDataBuffer* inputBuffers[] = {x.buffer, gamma.buffer, beta.buffer};
    const aclTensorDesc* outputDesc[] = {y.desc, mean.desc, variance.desc};
    aclDataBuffer* outputBuffers[] = {y.buffer, mean.buffer, variance.buffer};
    example::Check(aclopCompileAndExecute("BatchNorm3DLadder", 3, inputDesc, inputBuffers, 3, outputDesc, outputBuffers,
                                          attrs.value, ACL_ENGINE_AICORE, ACL_COMPILE_SYS, nullptr, runtime.stream),
                   "BatchNorm3DLadder");
    example::Check(aclrtSynchronizeStream(runtime.stream), "synchronize");
    std::vector<float> actual(input.size());
    y.Read(actual.data(), actual.size() * sizeof(float));
    CheckValues(actual, expected);
    std::vector<float> meanActual(channels), varianceActual(channels);
    mean.Read(meanActual.data(), channels * sizeof(float));
    variance.Read(varianceActual.data(), channels * sizeof(float));
    CheckValues(meanActual, expectedMean);
    CheckValues(varianceActual, expectedVariance);
}
void Run(example::Runtime& runtime)
{
    for (const int64_t groups : {1}) {
        CheckNorm(runtime, groups);
    }
}

} // namespace
int main(int argc, char** argv)
{
    example::Runtime runtime;
    try {
        runtime.Init(argc > 1 ? std::stoi(argv[1]) : 0);
        Run(runtime);
        std::cout << "BatchNorm3DLadder device numerical smoke passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
