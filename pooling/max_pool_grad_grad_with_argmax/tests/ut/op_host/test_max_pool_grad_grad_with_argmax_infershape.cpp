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
#include <iostream>
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "log/log.h"
#include "base/context_builder/op_infer_datatype_context_builder.h"

using namespace ge;

class MaxPoolGradGradWithArgmaxInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MaxPoolGradGradWithArgmaxInfershape SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "MaxPoolGradGradWithArgmaxInfershape TearDown" << std::endl; }
};

TEST_F(MaxPoolGradGradWithArgmaxInfershape, max_pool_grad_grad_with_argmax_unknown_shape)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolGradGradWithArgmax")->infer_shape;
    gert::StorageShape xShape = {{-1, -1, -1, -1}, {-1, -1, -1, -1}};
    gert::StorageShape gradShape = {{-1, -1, -1, -1}, {-1, -1, -1, -1}};
    gert::StorageShape argmaxShape = {{-1, -1, -1, -1}, {-1, -1, -1, -1}};
    gert::StorageShape yShape = {{}, {}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 2, 2, 1})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 2, 2, 1})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("SAME")}})
                      .InputShapes({&xShape, &gradShape, &argmaxShape})
                      .OutputShapes({&yShape})
                      .Build();
    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    gert::Shape* output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    gert::Shape expectedOutputShape = {-1, -1, -1, -1};
    ASSERT_EQ(Ops::Base::ToString(*output), Ops::Base::ToString(expectedOutputShape));
}

TEST_F(MaxPoolGradGradWithArgmaxInfershape, max_pool_grad_grad_with_argmax_partial_unknown_shape)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolGradGradWithArgmax")->infer_shape;
    gert::StorageShape xShape = {{1, -1, 4, 1}, {1, -1, 4, 1}};
    gert::StorageShape gradShape = {{1, -1, 4, 1}, {1, -1, 4, 1}};
    gert::StorageShape argmaxShape = {{1, -1, 2, 1}, {1, -1, 2, 1}};
    gert::StorageShape yShape = {{}, {}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 2, 2, 1})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 2, 2, 1})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("SAME")}})
                      .InputShapes({&xShape, &gradShape, &argmaxShape})
                      .OutputShapes({&yShape})
                      .Build();
    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    gert::Shape* output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    gert::Shape expectedOutputShape = {1, -1, 2, 1};
    ASSERT_EQ(Ops::Base::ToString(*output), Ops::Base::ToString(expectedOutputShape));
}

TEST_F(MaxPoolGradGradWithArgmaxInfershape, max_pool_grad_grad_with_argmax_unknown_rank)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolGradGradWithArgmax")->infer_shape;
    gert::StorageShape xShape = {{-2}, {}};
    gert::StorageShape gradShape = {{-2}, {}};
    gert::StorageShape argmaxShape = {{-2}, {}};
    gert::StorageShape yShape = {{}, {}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 2, 2, 1})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 2, 2, 1})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("SAME")}})
                      .InputShapes({&xShape, &gradShape, &argmaxShape})
                      .OutputShapes({&yShape})
                      .Build();
    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    gert::Shape* output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    // 与rt1.0一致：argmax未知rank时输出固定4维全未知（保留rank=4信息）
    gert::Shape expectedOutputShape = {-1, -1, -1, -1};
    ASSERT_EQ(Ops::Base::ToString(*output), Ops::Base::ToString(expectedOutputShape));
}

namespace {
static gert::StorageShape MakeShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (auto d : dims) {
        shape.MutableOriginShape().AppendDim(d);
        shape.MutableStorageShape().AppendDim(d);
    }
    return shape;
}

static gert::KernelRunContextHolder MakeInferShapeContext(
    gert::StorageShape& xShape, gert::StorageShape& gradShape, gert::StorageShape& argmaxShape,
    gert::StorageShape& yShape, const std::vector<int64_t>& ksize, const std::vector<int64_t>& strides,
    const std::string& padding, ge::Format originFormat = ge::FORMAT_ND, ge::Format storageFormat = ge::FORMAT_ND)
{
    return gert::InferShapeContextFaker()
        .NodeIoNum(3, 1)
        .IrInstanceNum({1, 1, 1})
        .NodeInputTd(0, ge::DT_FLOAT, originFormat, storageFormat)
        .NodeInputTd(1, ge::DT_FLOAT, originFormat, storageFormat)
        .NodeInputTd(2, ge::DT_INT64, originFormat, storageFormat)
        .NodeOutputTd(0, ge::DT_FLOAT, originFormat, storageFormat)
        .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(ksize)},
                    {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(strides)},
                    {"padding", Ops::NN::AnyValue::CreateFrom<std::string>(padding)}})
        .InputShapes({&xShape, &gradShape, &argmaxShape})
        .OutputShapes({&yShape})
        .Build();
}

ge::graphStatus RunMaxPoolGradGradInfer(const std::vector<int64_t>& x, const std::vector<int64_t>& grad,
                                        const std::vector<int64_t>& argmax, const std::vector<int64_t>& ksize,
                                        const std::vector<int64_t>& strides, const std::string& padding,
                                        ge::Format originFormat = ge::FORMAT_ND,
                                        ge::Format storageFormat = ge::FORMAT_ND)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolGradGradWithArgmax")->infer_shape;
    gert::StorageShape xShape = MakeShape(x);
    gert::StorageShape gradShape = MakeShape(grad);
    gert::StorageShape argmaxShape = MakeShape(argmax);
    gert::StorageShape yShape = {{}, {}};
    auto holder = MakeInferShapeContext(xShape, gradShape, argmaxShape, yShape, ksize, strides, padding, originFormat,
                                        storageFormat);
    return inferShapeFunc(holder.GetContext<gert::InferShapeContext>());
}
} // namespace

TEST_F(MaxPoolGradGradWithArgmaxInfershape, invalid_x_format_rejected)
{
    EXPECT_EQ(RunMaxPoolGradGradInfer({1, 1, 4, 4}, {1, 1, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 1}, {1, 2, 2, 1}, "SAME",
                                      ge::FORMAT_NCHW, ge::FORMAT_NCHW),
              ge::GRAPH_FAILED);
}

TEST_F(MaxPoolGradGradWithArgmaxInfershape, invalid_ksize_length_rejected)
{
    EXPECT_EQ(RunMaxPoolGradGradInfer({1, 1, 4, 4}, {1, 1, 2, 2}, {1, 1, 2, 2}, {1, 2, 2}, {1, 2, 2, 1}, "SAME"),
              ge::GRAPH_FAILED);
}

TEST_F(MaxPoolGradGradWithArgmaxInfershape, invalid_strides_length_rejected)
{
    EXPECT_EQ(RunMaxPoolGradGradInfer({1, 1, 4, 4}, {1, 1, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 1}, {1, 2, 2}, "SAME"),
              ge::GRAPH_FAILED);
}

TEST_F(MaxPoolGradGradWithArgmaxInfershape, invalid_batch_channel_ksize_rejected)
{
    EXPECT_EQ(RunMaxPoolGradGradInfer({1, 1, 4, 4}, {1, 1, 2, 2}, {1, 1, 2, 2}, {2, 2, 2, 1}, {1, 2, 2, 1}, "SAME"),
              ge::GRAPH_FAILED);
}

TEST_F(MaxPoolGradGradWithArgmaxInfershape, invalid_padding_rejected)
{
    EXPECT_EQ(
        RunMaxPoolGradGradInfer({1, 1, 4, 4}, {1, 1, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 1}, {1, 2, 2, 1}, "CALCULATED"),
        ge::GRAPH_FAILED);
}

TEST_F(MaxPoolGradGradWithArgmaxInfershape, invalid_width_ksize_rejected)
{
    EXPECT_EQ(RunMaxPoolGradGradInfer({1, 1, 4, 4}, {1, 1, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}, {1, 2, 2, 1}, "SAME"),
              ge::GRAPH_FAILED);
}

TEST_F(MaxPoolGradGradWithArgmaxInfershape, invalid_strides_zero_rejected)
{
    EXPECT_EQ(RunMaxPoolGradGradInfer({1, 1, 4, 4}, {1, 1, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 1}, {1, 0, 2, 1}, "SAME"),
              ge::GRAPH_FAILED);
}

TEST_F(MaxPoolGradGradWithArgmaxInfershape, argmax_rank_invalid_rejected)
{
    EXPECT_EQ(RunMaxPoolGradGradInfer({1, 1, 4, 4}, {1, 1, 2, 2}, {1, 2}, {1, 2, 2, 1}, {1, 2, 2, 1}, "SAME"),
              ge::GRAPH_FAILED);
}

TEST_F(MaxPoolGradGradWithArgmaxInfershape, x_grad_unknown_rank_copy_argmax)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolGradGradWithArgmax")->infer_shape;
    gert::StorageShape xShape = {{-2}, {}};
    gert::StorageShape gradShape = {{-2}, {}};
    gert::StorageShape argmaxShape = {{1, 1, 2, 2}, {1, 1, 2, 2}};
    gert::StorageShape yShape = {{}, {}};
    auto holder = MakeInferShapeContext(xShape, gradShape, argmaxShape, yShape, {1, 2, 2, 1}, {1, 2, 2, 1}, "SAME");
    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    gert::Shape expected = {1, 1, 2, 2};
    EXPECT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0)),
              Ops::Base::ToString(expected));
}

TEST_F(MaxPoolGradGradWithArgmaxInfershape, x_grad_partial_unknown_shape_copy_argmax)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolGradGradWithArgmax")->infer_shape;
    gert::StorageShape xShape = {{1, -1, 4, 1}, {1, -1, 4, 1}};
    gert::StorageShape gradShape = {{1, -1, 4, 1}, {1, -1, 4, 1}};
    gert::StorageShape argmaxShape = {{1, 1, 2, 1}, {1, 1, 2, 1}};
    gert::StorageShape yShape = {{}, {}};
    auto holder = MakeInferShapeContext(xShape, gradShape, argmaxShape, yShape, {1, 2, 2, 1}, {1, 2, 2, 1}, "SAME");
    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    gert::Shape expected = {1, 1, 2, 1};
    EXPECT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0)),
              Ops::Base::ToString(expected));
}

TEST_F(MaxPoolGradGradWithArgmaxInfershape, known_shapes_copy_argmax)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolGradGradWithArgmax")->infer_shape;
    gert::StorageShape xShape = {{1, 4, 4, 1}, {1, 4, 4, 1}};
    gert::StorageShape gradShape = {{1, 4, 4, 1}, {1, 4, 4, 1}};
    gert::StorageShape argmaxShape = {{1, 2, 2, 1}, {1, 2, 2, 1}};
    gert::StorageShape yShape = {{}, {}};
    auto holder = MakeInferShapeContext(xShape, gradShape, argmaxShape, yShape, {1, 2, 2, 1}, {1, 2, 2, 1}, "SAME");
    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    gert::Shape expected = {1, 2, 2, 1};
    EXPECT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0)),
              Ops::Base::ToString(expected));
}

TEST_F(MaxPoolGradGradWithArgmaxInfershape, infer_datatype_mismatch_rejected)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolGradGradWithArgmax");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_datatype, nullptr);
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("MaxPoolGradGradWithArgmax").OpName("MaxPoolGradGradWithArgmax");
    builder.IONum(3, 1);
    builder.InputTensorDesc(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    ASSERT_NE(holder.GetContext(), nullptr);
    EXPECT_EQ(opImpl->infer_datatype(holder.GetContext()), ge::GRAPH_FAILED);
}

TEST_F(MaxPoolGradGradWithArgmaxInfershape, infer_datatype_match_success)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolGradGradWithArgmax");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_datatype, nullptr);
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("MaxPoolGradGradWithArgmax").OpName("MaxPoolGradGradWithArgmax");
    builder.IONum(3, 1);
    builder.InputTensorDesc(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    ASSERT_NE(holder.GetContext(), nullptr);
    EXPECT_EQ(opImpl->infer_datatype(holder.GetContext()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(holder.GetContext()->GetOutputDataType(0), ge::DT_FLOAT);
}
