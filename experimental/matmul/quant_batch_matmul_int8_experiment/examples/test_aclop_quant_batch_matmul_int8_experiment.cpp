/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * Copyright (c) 2026 dhltat.
 */

#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include "../../../common/examples/acl_op_runner.h"

int main(int argc, char** argv)
{
    example::Runtime runtime;
    try {
        runtime.Init(argc > 1 ? std::stoi(argv[1]) : 0);
        std::array<int8_t, 64> x1Values;
        std::array<int8_t, 128> x2Values;
        x1Values.fill(1);
        x2Values.fill(1);
        const std::array<float, 4> scaleValues = {0.25F, 0.5F, 1.0F, 2.0F};
        const std::array<float, 2> perTokenValues = {1.0F, 2.0F};
        example::Tensor x1, x2, scale, perToken, output;
        x1.Init(ACL_INT8, {2, 32}, sizeof(x1Values), x1Values.data());
        x2.Init(ACL_INT8, {32, 4}, sizeof(x2Values), x2Values.data());
        scale.Init(ACL_FLOAT, {4}, sizeof(scaleValues), scaleValues.data());
        perToken.Init(ACL_FLOAT, {2}, sizeof(perTokenValues), perTokenValues.data());
        output.Init(ACL_BF16, {2, 4}, 8 * sizeof(uint16_t));
        example::Attributes attrs;
        example::Check(aclopSetAttrBool(attrs.value, "transpose_x1", 0), "transpose_x1");
        example::Check(aclopSetAttrBool(attrs.value, "transpose_x2", 0), "transpose_x2");
        const aclTensorDesc* inputDesc[] = {x1.desc, x2.desc, scale.desc, perToken.desc};
        const aclDataBuffer* inputBuffers[] = {x1.buffer, x2.buffer, scale.buffer, perToken.buffer};
        const aclTensorDesc* outputDesc[] = {output.desc};
        aclDataBuffer* outputBuffers[] = {output.buffer};
        example::Check(aclopCompileAndExecute("QuantBatchMatmulInt8Experiment", 4, inputDesc, inputBuffers, 1,
                                              outputDesc, outputBuffers, attrs.value, ACL_ENGINE_AICORE,
                                              ACL_COMPILE_SYS, nullptr, runtime.stream),
                       "QuantBatchMatmulInt8Experiment");
        example::Check(aclrtSynchronizeStream(runtime.stream), "synchronize");
        std::array<uint16_t, 8> actual{};
        output.Read(actual.data(), sizeof(actual));
        for (size_t row = 0; row < 2; ++row) {
            for (size_t column = 0; column < 4; ++column) {
                const uint32_t bits = static_cast<uint32_t>(actual[row * 4 + column]) << 16U;
                float value = 0;
                std::memcpy(&value, &bits, sizeof(value));
                const float expected = 32 * scaleValues[column] * perTokenValues[row];
                if (!std::isfinite(value) || value != expected) {
                    throw std::runtime_error("QuantBatchMatmulInt8Experiment output does not match scaled dot product");
                }
            }
        }
        std::cout << "QuantBatchMatmulInt8Experiment example passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
