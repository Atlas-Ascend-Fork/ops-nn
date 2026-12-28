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
#include <limits>
#include <vector>
#include "../../../common/examples/acl_op_runner.h"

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

void CheckActivation(example::Runtime& runtime, size_t length, float alpha)
{
    std::vector<float> input(length);
    std::vector<double> expected(length);
    for (size_t i = 0; i < length; ++i) {
        input[i] = static_cast<float>(static_cast<int>(i % 37) - 18) / 4.0F;
        const double value = input[i];
        expected[i] = value >= 0.0 ? value : static_cast<double>(alpha) * std::expm1(value / alpha);
    }
    example::Tensor x, y;
    x.Init(ACL_FLOAT, {static_cast<int64_t>(length)}, length * sizeof(float), input.data());
    y.Init(ACL_FLOAT, {static_cast<int64_t>(length)}, length * sizeof(float));
    example::Attributes attrs;
    example::Check(aclopSetAttrFloat(attrs.value, "alpha", alpha), "alpha");
    const aclTensorDesc* inputDesc[] = {x.desc};
    const aclDataBuffer* inputBuffers[] = {x.buffer};
    const aclTensorDesc* outputDesc[] = {y.desc};
    aclDataBuffer* outputBuffers[] = {y.buffer};
    example::Check(aclopCompileAndExecute("CeluFp32Ladder", 1, inputDesc, inputBuffers, 1, outputDesc, outputBuffers,
                                          attrs.value, ACL_ENGINE_AICORE, ACL_COMPILE_SYS, nullptr, runtime.stream),
                   "CeluFp32Ladder");
    example::Check(aclrtSynchronizeStream(runtime.stream), "synchronize");
    std::vector<float> actual(length);
    y.Read(actual.data(), actual.size() * sizeof(float));
    CheckValues(actual, expected);
}
void Run(example::Runtime& runtime)
{
    // The 37-element sweep includes x = -1, 0, 1 and samples on both sides of -alpha/16.
    for (float alpha :
         {1.0e-40F, std::numeric_limits<float>::min(), 4.0F, 1.0e4F, 1.0e8F, std::numeric_limits<float>::max()}) {
        CheckActivation(runtime, 37U, alpha);
    }
    for (const size_t length : {1U, 2U, 7U, 8U, 15U, 16U, 17U, 257U, 8193U, 262145U}) {
        for (const float alpha : {0.1F, 0.5F, 1.0F, 2.0F, 3.5F}) {
            CheckActivation(runtime, length, alpha);
        }
    }
}

} // namespace
int main(int argc, char** argv)
{
    example::Runtime runtime;
    try {
        runtime.Init(argc > 1 ? std::stoi(argv[1]) : 0);
        Run(runtime);
        std::cout << "CeluFp32Ladder device numerical smoke passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
