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
void Run(example::Runtime& runtime)
{
    const std::vector<int32_t> labels = {0, 0, 1, 2, 2, 1, 0, 2, 1, 1, 0, 2, 0, 1, 2, 2, 0};
    const std::vector<int32_t> predictions = {0, 1, 1, 2, 1, 0, 0, 0, 2, 1, 2, 2, 0, 2, 1, 0, 1};
    std::vector<int32_t> weights(labels.size()), expected(9, 0);
    for (size_t i = 0; i < labels.size(); ++i) {
        weights[i] = static_cast<int32_t>(i % 3) + 1;
        expected[labels[i] * 3 + predictions[i]] += weights[i];
    }
    example::Tensor labelTensor, predictionTensor, weightTensor, output;
    const std::vector<int64_t> shape = {static_cast<int64_t>(labels.size())};
    labelTensor.Init(ACL_INT32, shape, labels.size() * sizeof(int32_t), labels.data());
    predictionTensor.Init(ACL_INT32, shape, predictions.size() * sizeof(int32_t), predictions.data());
    weightTensor.Init(ACL_INT32, shape, weights.size() * sizeof(int32_t), weights.data());
    output.Init(ACL_INT32, {3, 3}, expected.size() * sizeof(int32_t));
    example::Attributes attrs;
    example::Check(aclopSetAttrInt(attrs.value, "num_classes", 3), "num_classes");
    example::Check(aclopSetAttrString(attrs.value, "dtype", "int32"), "dtype");
    const aclTensorDesc* inputDesc[] = {labelTensor.desc, predictionTensor.desc, weightTensor.desc};
    const aclDataBuffer* inputBuffers[] = {labelTensor.buffer, predictionTensor.buffer, weightTensor.buffer};
    const aclTensorDesc* outputDesc[] = {output.desc};
    aclDataBuffer* outputBuffers[] = {output.buffer};
    example::Check(
        aclopCompileAndExecute("ConfusionMatrixLadder", 3, inputDesc, inputBuffers, 1, outputDesc, outputBuffers,
                               attrs.value, ACL_ENGINE_AICORE, ACL_COMPILE_SYS, nullptr, runtime.stream),
        "ConfusionMatrixLadder");
    example::Check(aclrtSynchronizeStream(runtime.stream), "synchronize");
    std::vector<int32_t> actual(expected.size());
    output.Read(actual.data(), actual.size() * sizeof(int32_t));
    if (actual != expected) {
        throw std::runtime_error("Weighted confusion counts mismatch");
    }
}

} // namespace
int main(int argc, char** argv)
{
    example::Runtime runtime;
    try {
        runtime.Init(argc > 1 ? std::stoi(argv[1]) : 0);
        Run(runtime);
        std::cout << "ConfusionMatrixLadder device numerical smoke passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
