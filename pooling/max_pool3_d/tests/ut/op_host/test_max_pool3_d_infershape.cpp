/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <iostream>
#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "../../../op_graph/max_pool3_d_proto.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "../../../../../tests/ut/common/any_value.h"

namespace {
class MaxPool3DUT : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MaxPool3DUT Proto Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "MaxPool3DUT Proto Test TearDown" << std::endl; }
};

TEST_F(MaxPool3DUT, InferShapeOk)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D"), nullptr);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;
    ASSERT_NE(infer_shape_func, nullptr);

    gert::StorageShape x_shape = {{2, 2, 5, 2, 7}, {2, 2, 5, 2, 7}};

    std::vector<gert::StorageShape> output_shapes(1);
    std::vector<void*> output_shapes_ref(1);
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_shapes_ref[i] = &output_shapes[i];
    }

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes(output_shapes_ref)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 3, 1, 1})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 4, 2, 4})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("SAME")},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1})},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({5, 2, 4, 5, 2})},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

// ======================== VALID Padding ========================

TEST_F(MaxPool3DUT, InferShapeValid)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;

    gert::StorageShape x_shape = {{2, 2, 8, 8, 7}, {2, 2, 8, 8, 7}};
    std::vector<gert::StorageShape> output_shapes(1);
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes(output_shapes_ref)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("VALID")},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

// ======================== VALID Padding with Dilation ========================

static void InferShapeValidWithDilation(const std::vector<int64_t>& input_shape, const std::vector<int64_t>& ksize,
                                        const std::vector<int64_t>& strides, const std::vector<int64_t>& dilation,
                                        const std::string& data_format, const std::vector<int64_t>& expect_shape)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;
    ASSERT_NE(infer_shape_func, nullptr);

    gert::StorageShape x_shape;
    for (auto dim : input_shape) {
        x_shape.MutableOriginShape().AppendDim(dim);
        x_shape.MutableStorageShape().AppendDim(dim);
    }
    std::vector<gert::StorageShape> output_shapes(1);
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    ge::Format format = data_format == "NDHWC" ? ge::FORMAT_NDHWC : ge::FORMAT_NCDHW;
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes(output_shapes_ref)
                      .NodeInputTd(0, ge::DT_FLOAT, format, format)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(ksize)},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(strides)},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("VALID")},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(dilation)},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(data_format)}})
                      .Build();

    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(infer_shape_func(context), ge::GRAPH_SUCCESS);
    ASSERT_EQ(context->GetOutputShape(0)->GetDimNum(), expect_shape.size());
    for (size_t i = 0; i < expect_shape.size(); i++) {
        EXPECT_EQ(context->GetOutputShape(0)->GetDim(i), expect_shape[i]) << "Expect dim " << i << " mismatch.";
    }
}

// issue #6227: effective kernel is dilation * (ksize - 1) + 1, not ksize alone
TEST_F(MaxPool3DUT, InferShapeValidUsesDilation)
{
    InferShapeValidWithDilation({1, 1, 8, 8, 8}, {1, 1, 3, 3, 3}, {1, 1, 1, 1, 1}, {1, 1, 2, 2, 2}, "NCDHW",
                                {1, 1, 4, 4, 4});
}

TEST_F(MaxPool3DUT, InferShapeValidUnitDilationControl)
{
    InferShapeValidWithDilation({1, 1, 8, 8, 8}, {1, 1, 3, 3, 3}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, "NCDHW",
                                {1, 1, 6, 6, 6});
}

TEST_F(MaxPool3DUT, InferShapeValidDilationWithStride)
{
    InferShapeValidWithDilation({1, 1, 10, 10, 10}, {1, 1, 3, 3, 3}, {1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}, "NCDHW",
                                {1, 1, 3, 3, 3});
}

TEST_F(MaxPool3DUT, InferShapeValidDilationNdhwc)
{
    InferShapeValidWithDilation({1, 8, 8, 8, 1}, {1, 3, 3, 3, 1}, {1, 1, 1, 1, 1}, {1, 2, 2, 2, 1}, "NDHWC",
                                {1, 4, 4, 4, 1});
}

TEST_F(MaxPool3DUT, InferShapeFailValidDilationLength)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;

    gert::StorageShape x_shape = {{2, 2, 5, 2, 7}, {2, 2, 5, 2, 7}};
    std::vector<gert::StorageShape> output_shapes(1);
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes(output_shapes_ref)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("VALID")},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1})},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// ======================== CALCULATED Padding ========================

TEST_F(MaxPool3DUT, InferShapeCalculated)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;

    gert::StorageShape x_shape = {{2, 2, 8, 8, 7}, {2, 2, 8, 8, 7}};
    std::vector<gert::StorageShape> output_shapes(1);
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes(output_shapes_ref)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("CALCULATED")},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(MaxPool3DUT, InferShapeCalculatedCeilMode)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;

    gert::StorageShape x_shape = {{2, 2, 7, 7, 7}, {2, 2, 7, 7, 7}};
    std::vector<gert::StorageShape> output_shapes(1);
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes(output_shapes_ref)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 3, 3, 3})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("CALCULATED")},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

// ======================== NDHWC Format ========================

TEST_F(MaxPool3DUT, InferShapeNdhwc)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;

    gert::StorageShape x_shape = {{2, 8, 8, 7, 2}, {2, 8, 8, 7, 2}};
    std::vector<gert::StorageShape> output_shapes(1);
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes(output_shapes_ref)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 2, 2, 2, 1})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 2, 2, 2, 1})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("VALID")},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NDHWC")}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

// ======================== Unknown Shape / Unknown Rank ========================

TEST_F(MaxPool3DUT, InferShapeUnknownRank)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;

    gert::StorageShape x_shape = {{-2}, {}};
    std::vector<gert::StorageShape> output_shapes(1);
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes(output_shapes_ref)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("VALID")},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(MaxPool3DUT, InferShapeUnknownShape)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;

    gert::StorageShape x_shape = {{2, -1, -1, 8, 7}, {}};
    std::vector<gert::StorageShape> output_shapes(1);
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes(output_shapes_ref)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("VALID")},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

// ======================== Failure Cases ========================

TEST_F(MaxPool3DUT, InferShapeFailInvalidPadding)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;

    gert::StorageShape x_shape = {{2, 2, 5, 2, 7}, {2, 2, 5, 2, 7}};
    std::vector<gert::StorageShape> output_shapes(1);
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes(output_shapes_ref)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("INVALID")},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(MaxPool3DUT, InferShapeFailValidKsizeLength)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;

    gert::StorageShape x_shape = {{2, 2, 5, 2, 7}, {2, 2, 5, 2, 7}};
    std::vector<gert::StorageShape> output_shapes(1);
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes(output_shapes_ref)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("VALID")},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(MaxPool3DUT, InferShapeFailValidStridesLength)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;

    gert::StorageShape x_shape = {{2, 2, 5, 2, 7}, {2, 2, 5, 2, 7}};
    std::vector<gert::StorageShape> output_shapes(1);
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes(output_shapes_ref)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("VALID")},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(MaxPool3DUT, InferShapeFailStridesZero)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;

    gert::StorageShape x_shape = {{2, 2, 5, 2, 7}, {2, 2, 5, 2, 7}};
    std::vector<gert::StorageShape> output_shapes(1);
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes(output_shapes_ref)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 0, 2, 2})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("VALID")},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(MaxPool3DUT, InferShapeFailCalculatedPadsLength)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;

    gert::StorageShape x_shape = {{2, 2, 5, 2, 7}, {2, 2, 5, 2, 7}};
    std::vector<gert::StorageShape> output_shapes(1);
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes(output_shapes_ref)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("CALCULATED")},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0})},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(MaxPool3DUT, InferShapeFailCalculatedStridesZero)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;

    gert::StorageShape x_shape = {{2, 2, 5, 2, 7}, {2, 2, 5, 2, 7}};
    std::vector<gert::StorageShape> output_shapes(1);
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes(output_shapes_ref)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 0, 2, 2})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("CALCULATED")},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(MaxPool3DUT, InferShapeFailSAMEStridesZero)
{
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;

    gert::StorageShape x_shape = {{2, 2, 5, 2, 7}, {2, 2, 5, 2, 7}};
    std::vector<gert::StorageShape> output_shapes(1);
    std::vector<void*> output_shapes_ref(1);
    output_shapes_ref[0] = &output_shapes[0];

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes(output_shapes_ref)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 2, 2, 2})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 0, 2, 2})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>("SAME")},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0, 0, 0})},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1, 1})},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")}})
                      .Build();

    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

static ge::graphStatus RunMaxPool3DInferShape(gert::StorageShape xShape, const std::vector<int64_t>& ksize,
                                              const std::vector<int64_t>& strides, const std::string& padding,
                                              const std::vector<int64_t>& pads, const std::vector<int64_t>& dilation)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3D")->infer_shape;
    gert::StorageShape yShape;
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape})
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(ksize)},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(strides)},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>(padding)},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(pads)},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(dilation)},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")}})
                      .Build();
    return inferShapeFunc(holder.GetContext<gert::InferShapeContext>());
}

TEST_F(MaxPool3DUT, InferShapeFailCalculatedKsizeExceedInt32Max)
{
    EXPECT_EQ(RunMaxPool3DInferShape({{2, 2, 8, 8, 8}, {2, 2, 8, 8, 8}}, {1, 1, 2147483648LL, 2, 2}, {1, 1, 2, 2, 2},
                                     "CALCULATED", {0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}),
              ge::GRAPH_FAILED);
}

TEST_F(MaxPool3DUT, InferShapeFailCalculatedDilationExceedInt32Max)
{
    EXPECT_EQ(RunMaxPool3DInferShape({{2, 2, 8, 8, 8}, {2, 2, 8, 8, 8}}, {1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}, "CALCULATED",
                                     {0, 0, 0, 0, 0, 0}, {1, 1, 2147483648LL, 1, 1}),
              ge::GRAPH_FAILED);
}

TEST_F(MaxPool3DUT, InferShapeFailCalculatedNegativePads)
{
    EXPECT_EQ(RunMaxPool3DInferShape({{2, 2, 8, 8, 8}, {2, 2, 8, 8, 8}}, {1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}, "CALCULATED",
                                     {-1, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}),
              ge::GRAPH_FAILED);
}

TEST_F(MaxPool3DUT, InferShapeFailCalculatedOutDimOverflowInt64)
{
    EXPECT_EQ(
        RunMaxPool3DInferShape({{1, 1, 9223372036854775807LL, 1, 1}, {1, 1, 9223372036854775807LL, 1, 1}},
                               {1, 1, 1, 1, 1}, {1, 1, 2, 1, 1}, "CALCULATED", {0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}),
        ge::GRAPH_FAILED);
}

TEST_F(MaxPool3DUT, InferShapeFailValidDilationExceedInt32Max)
{
    EXPECT_EQ(RunMaxPool3DInferShape({{2, 2, 8, 8, 8}, {2, 2, 8, 8, 8}}, {1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}, "VALID",
                                     {0, 0, 0, 0, 0, 0}, {1, 1, 2147483648LL, 1, 1}),
              ge::GRAPH_FAILED);
}

} // namespace
