/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#include <vector>
#include "base/context_builder/op_infer_shape_context_builder.h"
#include "base/context_builder/op_infer_datatype_context_builder.h"

namespace ops {
ge::graphStatus InferShapeMaxPoolWithArgmaxV1(gert::InferShapeContext* context);
ge::graphStatus InferDataTypeMaxPoolWithArgmaxV1(gert::InferDataTypeContext* context);
} // namespace ops

namespace {
struct ShapeCase {
    const char* name;
    std::vector<int64_t> input;
    std::vector<int64_t> expected;
    std::vector<int64_t> maskExpected{};
    ge::Format format = ge::FORMAT_NCHW;
    ge::DataType indexType = ge::DT_INT32;
    std::vector<int64_t> kernel{1, 3, 2, 1};
    std::vector<int64_t> stride{1, 2, 2, 1};
    std::vector<int64_t> pad{1, 1, 0, 1};
    std::vector<int64_t> dilation{1, 2, 2, 1};
    bool ceilMode = false;
    bool success = true;
};

std::vector<ShapeCase> ShapeCases()
{
    std::vector<ShapeCase> cases{
        {"static_dilation", {1, 2, 11, 13}, {1, 2, 5, 6}},
        {"batch_unknown", {-1, 2, 11, 13}, {-1, 2, 5, 6}},
        {"channel_unknown", {1, -1, 11, 13}, {1, -1, 5, 6}},
        {"height_unknown", {1, 2, -1, 13}, {1, 2, -1, 6}},
        {"width_unknown", {1, 2, 11, -1}, {1, 2, 5, -1}},
        {"spatial_unknown", {-1, 2, -1, -1}, {-1, 2, -1, -1}},
        {"chw", {2, 11, 13}, {2, 5, 6}},
        {"rank_unknown", {-2}, {-2}},
        {"mask", {1, 2, 11, 13, 16}, {1, 2, 5, 6, 16}, {1, 2, 6, 3, 16}, ge::FORMAT_NC1HWC0, ge::DT_UINT16},
        {"mask_unknown_h", {1, 2, -1, 13, 16}, {1, 2, -1, 6, 16}, {1, 2, 6, -1, 16}, ge::FORMAT_NC1HWC0, ge::DT_UINT16},
        {"mask_unknown_w",
         {1, 2, 11, -1, 16},
         {1, 2, 5, -1, 16},
         {1, 2, 6, -1, 16},
         ge::FORMAT_NC1HWC0,
         ge::DT_UINT16}};
    ShapeCase ceilCase{"ceil_tail", {1, 2, 12, 14}, {1, 2, 4, 6}};
    ceilCase.kernel = {1, 2, 3, 1};
    ceilCase.stride = {1, 3, 2, 1};
    ceilCase.pad = {1, 0, 1, 1};
    ceilCase.dilation = {1, 1, 3, 1};
    ceilCase.ceilMode = true;
    cases.push_back(ceilCase);
    for (const auto* name :
         {"zero_stride", "zero_kernel", "zero_dilation", "negative_pad", "short_attr", "bad_rank", "nhwc"}) {
        ShapeCase invalid{name, {1, 2, 11, 13}, {}};
        invalid.success = false;
        const std::string kind(name);
        if (kind == "zero_stride")
            invalid.stride[1] = 0;
        if (kind == "zero_kernel")
            invalid.kernel[1] = 0;
        if (kind == "zero_dilation")
            invalid.dilation[1] = 0;
        if (kind == "negative_pad")
            invalid.pad[1] = -1;
        if (kind == "short_attr")
            invalid.kernel.pop_back();
        if (kind == "bad_rank")
            invalid.input = {11, 13};
        if (kind == "nhwc")
            invalid.format = ge::FORMAT_NHWC;
        cases.push_back(invalid);
    }
    return cases;
}

class MaxPoolV1ShapeMigration : public testing::TestWithParam<ShapeCase> {};
TEST_P(MaxPoolV1ShapeMigration, LegacySemanticsOnCurrentContext)
{
    const auto& param = GetParam();
    gert::Tensor input;
    input.SetDataType(ge::DT_FLOAT);
    input.SetOriginFormat(param.format);
    input.SetStorageFormat(param.format);
    for (auto dim : param.input) {
        input.MutableOriginShape().AppendDim(dim);
        input.MutableStorageShape().AppendDim(dim);
    }
    auto holder = gert::OpInferShapeContextBuilder()
                      .OpType("MaxPoolWithArgmaxV1")
                      .OpName(param.name)
                      .IONum(1, 2)
                      .InputTensors({&input})
                      .OutputTensorDesc(0, ge::DT_FLOAT, param.format, param.format)
                      .OutputTensorDesc(1, param.indexType, param.format, param.format)
                      .AppendAttr(param.kernel)
                      .AppendAttr(param.stride)
                      .AppendAttr(param.pad)
                      .AppendAttr(int64_t{3})
                      .AppendAttr(param.dilation)
                      .AppendAttr(param.ceilMode)
                      .Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferShapeMaxPoolWithArgmaxV1(context), param.success ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED);
    if (!param.success)
        return;
    for (size_t output = 0; output < 2; ++output) {
        const auto& expected = output == 1 && !param.maskExpected.empty() ? param.maskExpected : param.expected;
        const auto* actual = context->GetOutputShape(output);
        ASSERT_NE(actual, nullptr);
        ASSERT_EQ(actual->GetDimNum(), expected.size());
        for (size_t dim = 0; dim < expected.size(); ++dim)
            EXPECT_EQ(actual->GetDim(dim), expected[dim]);
    }
}
INSTANTIATE_TEST_SUITE_P(ShapesAndValidation, MaxPoolV1ShapeMigration, testing::ValuesIn(ShapeCases()),
                         [](const testing::TestParamInfo<ShapeCase>& info) { return info.param.name; });

TEST(MaxPoolV1DtypeReuse, RetainsIndependentIndexAndMaskRegistration)
{
    for (auto inputType : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        for (auto storageFormat : {ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0}) {
            for (int64_t attr : {3, 9}) {
                auto holder = gert::OpInferDataTypeContextBuilder()
                                  .OpType("MaxPoolWithArgmaxV1")
                                  .OpName("v1_dtype_reuse")
                                  .IONum(1, 2)
                                  .InputTensorDesc(0, inputType, ge::FORMAT_NCHW, storageFormat)
                                  .OutputTensorDesc(0, ge::FORMAT_NCHW, storageFormat)
                                  .OutputTensorDesc(1, ge::FORMAT_NCHW, storageFormat)
                                  .AppendAttr(std::vector<int64_t>{1, 3, 2, 1})
                                  .AppendAttr(std::vector<int64_t>{1, 2, 2, 1})
                                  .AppendAttr(std::vector<int64_t>{1, 1, 0, 1})
                                  .AppendAttr(attr)
                                  .Build();
                auto* context = holder.GetContext();
                ASSERT_NE(context, nullptr);
                ASSERT_EQ(ops::InferDataTypeMaxPoolWithArgmaxV1(context), ge::GRAPH_SUCCESS);
                EXPECT_EQ(context->GetOutputDataType(0), inputType);
                EXPECT_EQ(context->GetOutputDataType(1), storageFormat == ge::FORMAT_NC1HWC0 ?
                                                             ge::DT_UINT16 :
                                                             (attr == 3 ? ge::DT_INT32 : ge::DT_INT64));
            }
        }
    }
}

TEST(MaxPoolV1DtypeReuse, RejectsNullContexts)
{
    EXPECT_EQ(ops::InferShapeMaxPoolWithArgmaxV1(nullptr), ge::GRAPH_FAILED);
    EXPECT_EQ(ops::InferDataTypeMaxPoolWithArgmaxV1(nullptr), ge::GRAPH_FAILED);
}
} // namespace
