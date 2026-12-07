/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include "gtest/gtest.h"
#include "../../../op_host/op_api/aclnn_ada_layer_norm_backward.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"

namespace {
struct OptionalShapeCase {
    const char* name;
    std::vector<int64_t> weightShape;
    std::vector<int64_t> biasShape;
    bool weightPresent;
    bool biasPresent;
    aclnnStatus expected;
};

class AdaLayerNormOptionalShapeTest : public testing::TestWithParam<OptionalShapeCase> {};

TEST_P(AdaLayerNormOptionalShapeTest, RejectMismatchedAffineShapesBeforeGraphConstruction)
{
    const auto& testCase = GetParam();
    auto input = TensorDesc({2, 4, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto stats = TensorDesc({2, 4, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scale = TensorDesc({2, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto normalizedShape = IntArrayDesc({8});
    auto weight = TensorDesc(testCase.weightShape, ACL_FLOAT, ACL_FORMAT_ND);
    auto bias = TensorDesc(testCase.biasShape, ACL_FLOAT, ACL_FORMAT_ND);
    // Keep output shapes valid; otherwise an unrelated output check can hide the missing input check.
    auto affineGrad = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto check = [&](const auto& weightArg, const auto& biasArg) {
        {
            SCOPED_TRACE("all outputs present");
            auto ut = OP_API_UT(aclnnAdaLayerNormBackward,
                                INPUT(input, input, normalizedShape, stats, stats, scale, scale, weightArg, biasArg),
                                OUTPUT(input, scale, scale, affineGrad, affineGrad));
            uint64_t workspaceSize = 0;
            EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), testCase.expected);
        }
        {
            SCOPED_TRACE("all outputs omitted");
            auto ut = OP_API_UT(aclnnAdaLayerNormBackward,
                                INPUT(input, input, normalizedShape, stats, stats, scale, scale, weightArg, biasArg),
                                OUTPUT(nullptr, nullptr, nullptr, nullptr, nullptr));
            uint64_t workspaceSize = 0;
            EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), testCase.expected);
        }
    };
    if (testCase.weightPresent && testCase.biasPresent) {
        check(weight, bias);
    } else if (testCase.weightPresent) {
        check(weight, nullptr);
    } else if (testCase.biasPresent) {
        check(nullptr, bias);
    } else {
        check(nullptr, nullptr);
    }
}

INSTANTIATE_TEST_SUITE_P(
    AffineInputs, AdaLayerNormOptionalShapeTest,
    testing::Values(OptionalShapeCase{"BothPresent", {8}, {8}, true, true, ACLNN_SUCCESS},
                    OptionalShapeCase{"WeightOnly", {8}, {8}, true, false, ACLNN_SUCCESS},
                    OptionalShapeCase{"BiasOnly", {8}, {8}, false, true, ACLNN_SUCCESS},
                    OptionalShapeCase{"NeitherPresent", {8}, {8}, false, false, ACLNN_SUCCESS},
                    OptionalShapeCase{"ShortWeight", {4}, {8}, true, true, ACLNN_ERR_PARAM_INVALID},
                    OptionalShapeCase{"LongWeight", {16}, {8}, true, true, ACLNN_ERR_PARAM_INVALID},
                    OptionalShapeCase{"EmptyWeight", {0}, {8}, true, true, ACLNN_ERR_PARAM_INVALID},
                    OptionalShapeCase{"ShortBias", {8}, {4}, true, true, ACLNN_ERR_PARAM_INVALID},
                    OptionalShapeCase{"LongBias", {8}, {16}, true, true, ACLNN_ERR_PARAM_INVALID},
                    OptionalShapeCase{"EmptyBias", {8}, {0}, true, true, ACLNN_ERR_PARAM_INVALID},
                    OptionalShapeCase{"BothMismatched", {4}, {16}, true, true, ACLNN_ERR_PARAM_INVALID},
                    OptionalShapeCase{"ShortWeightWithoutBias", {4}, {8}, true, false, ACLNN_ERR_PARAM_INVALID},
                    OptionalShapeCase{"ShortBiasWithoutWeight", {8}, {4}, false, true, ACLNN_ERR_PARAM_INVALID},
                    OptionalShapeCase{"WrongWeightRank", {1, 8}, {8}, true, true, ACLNN_ERR_PARAM_INVALID},
                    OptionalShapeCase{"WrongBiasRank", {8}, {1, 8}, true, true, ACLNN_ERR_PARAM_INVALID}),
    [](const testing::TestParamInfo<OptionalShapeCase>& info) { return info.param.name; });
} // namespace
