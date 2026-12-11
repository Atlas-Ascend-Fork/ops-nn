/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#include <vector>
#include "base/context_builder/op_infer_shape_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"

namespace {
struct MaxPoolShapeCase {
    const char* name;
    std::vector<int64_t> input;
    std::vector<int64_t> expected;
    const char* padding = "SAME";
    ge::Format origin = ge::FORMAT_NCHW;
    const char* format = "NCHW";
    std::vector<int64_t> kernel{1, 1, 3, 2};
    std::vector<int64_t> stride{1, 1, 2, 3};
    bool success = true;
};

std::vector<MaxPoolShapeCase> MaxPoolCases()
{
    std::vector<MaxPoolShapeCase> cases{
        {"same", {2, 3, 11, 13}, {2, 3, 6, 5}},
        {"valid", {2, 3, 11, 13}, {2, 3, 5, 4}, "VALID"},
        {"unknown_batch", {-1, 3, 11, 13}, {-1, 3, 6, 5}},
        {"unknown_channel", {2, -1, 11, 13}, {2, -1, 6, 5}},
        {"unknown_height", {2, 3, -1, 13}, {2, 3, -1, 5}},
        {"unknown_width", {2, 3, 11, -1}, {2, 3, 6, -1}},
        {"unknown_spatial", {-1, 3, -1, -1}, {-1, 3, -1, -1}, "VALID"},
        {"unknown_rank", {-2}, {-1, -1, -1, -1}},
        {"blocked", {2, 3, 11, 13, 16}, {2, 3, 6, 5, 16}, "SAME", ge::FORMAT_NC1HWC0},
        {"nhwc", {2, 11, 13, 3}, {2, 6, 5, 3}, "SAME", ge::FORMAT_NHWC, "NHWC", {1, 3, 2, 1}, {1, 2, 3, 1}},
        // Input origin and attribute layouts choose their axes independently.
        {"independent_layouts", {2, 11, 13, 3}, {2, 6, 5, 3}, "SAME", ge::FORMAT_NHWC},
        {"global", {2, 3, 11, 13}, {2, 3, 1, 1}, "VALID", ge::FORMAT_NCHW, "NCHW", {1, 1, -1, -1}},
        {"global_unknown_height", {2, 3, -1, 13}, {2, 3, -1, 1}, "VALID", ge::FORMAT_NCHW, "NCHW", {1, 1, -1, -1}}};
    for (const auto* name : {"zero_stride", "zero_kernel", "short_kernel", "bad_padding", "bad_rank"}) {
        MaxPoolShapeCase invalid{name, {2, 3, 11, 13}, {}};
        invalid.success = false;
        const std::string kind(name);
        if (kind == "zero_stride")
            invalid.stride[2] = 0;
        if (kind == "zero_kernel")
            invalid.kernel[2] = 0;
        if (kind == "short_kernel")
            invalid.kernel.pop_back();
        if (kind == "bad_padding")
            invalid.padding = "INVALID";
        if (kind == "bad_rank")
            invalid.input = {11, 13};
        cases.push_back(invalid);
    }
    return cases;
}

class MaxPoolStandaloneShape : public testing::TestWithParam<MaxPoolShapeCase> {};

TEST_P(MaxPoolStandaloneShape, PreservesLegacyShapeSemantics)
{
    const auto& param = GetParam();
    const auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    const auto* impl = registry->GetOpImpl("MaxPool");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    gert::Tensor input;
    input.SetDataType(ge::DT_FLOAT);
    input.SetOriginFormat(param.origin);
    input.SetStorageFormat(param.origin);
    for (const auto dim : param.input) {
        input.MutableOriginShape().AppendDim(dim);
        input.MutableStorageShape().AppendDim(dim);
    }
    auto holder = gert::OpInferShapeContextBuilder()
                      .OpType("MaxPool")
                      .OpName(param.name)
                      .IONum(1, 1)
                      .InputTensors({&input})
                      .OutputTensorDesc(0, ge::DT_FLOAT, param.origin, param.origin)
                      .AppendAttr(param.kernel)
                      .AppendAttr(param.stride)
                      .AppendAttr(ge::AscendString(param.padding))
                      .AppendAttr(ge::AscendString(param.format))
                      .Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(impl->infer_shape(context), param.success ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED);
    if (!param.success)
        return;
    const auto* actual = context->GetOutputShape(0);
    ASSERT_NE(actual, nullptr);
    ASSERT_EQ(actual->GetDimNum(), param.expected.size());
    for (size_t i = 0; i < param.expected.size(); ++i)
        EXPECT_EQ(actual->GetDim(i), param.expected[i]);
}

INSTANTIATE_TEST_SUITE_P(ShapeAndValidation, MaxPoolStandaloneShape, testing::ValuesIn(MaxPoolCases()),
                         [](const testing::TestParamInfo<MaxPoolShapeCase>& info) { return info.param.name; });
} // namespace
