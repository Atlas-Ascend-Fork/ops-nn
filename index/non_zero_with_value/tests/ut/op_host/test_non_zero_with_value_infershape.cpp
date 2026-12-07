/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <gtest/gtest.h>
#include <iostream>
#include "log/log.h"
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "platform/platform_info.h"
#include "../../../op_graph/non_zero_with_value_proto.h"

class NonZeroWithValueProtoTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "NonZeroWithValueProtoTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "NonZeroWithValueProtoTest TearDown" << std::endl; }
};

// 静态 max-size:value=[numel], index=[2*numel], count=[1]
TEST_F(NonZeroWithValueProtoTest, infershape_static_2d)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("NonZeroWithValue"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("NonZeroWithValue")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape x_shape = {4, 8}; // numel = 32
    gert::Shape value_shape = {};
    gert::Shape index_shape = {};
    gert::Shape count_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 3)
                      .IrInputNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes({&value_shape, &index_shape, &count_shape})
                      .NodeAttrs({{"transpose", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(3)}})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto ctx = holder.GetContext<gert::InferShapeContext>();
    gert::Shape expected_value = {32};
    gert::Shape expected_index = {64};
    gert::Shape expected_count = {1};
    ASSERT_EQ(Ops::Base::ToString(*ctx->GetOutputShape(0)), Ops::Base::ToString(expected_value));
    ASSERT_EQ(Ops::Base::ToString(*ctx->GetOutputShape(1)), Ops::Base::ToString(expected_index));
    ASSERT_EQ(Ops::Base::ToString(*ctx->GetOutputShape(2)), Ops::Base::ToString(expected_count));
}

// Unknown dimensions must stay unknown rather than enter max-size arithmetic.
TEST_F(NonZeroWithValueProtoTest, infershape_dynamic_and_zero_dimensions)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("NonZeroWithValue");
    ASSERT_NE(opImpl, nullptr);
    auto inferShapeFunc = opImpl->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    struct ShapeCase {
        gert::Shape input;
        gert::Shape value;
        gert::Shape index;
    };
    const ShapeCase cases[] = {
        {{6500, -1}, {-1}, {-1}},
        {{1256, -1}, {-1}, {-1}},
        {{-1, 3106}, {-1}, {-1}},
        {{-1, -1}, {-1}, {-1}},
        {{0, -1}, {-1}, {-1}},
        {{-1, 0}, {-1}, {-1}},
        {{0, 8}, {0}, {0}},
        {{4, 0}, {0}, {0}},
        {{0, 0}, {0}, {0}},
        {{65536, 65536}, {int64_t{1} << 32}, {int64_t{1} << 33}},
        {{1, INT64_MAX / 2}, {INT64_MAX / 2}, {INT64_MAX - 1}},
        {{INT64_MAX, 0}, {0}, {0}},
    };
    const gert::Shape expectedCount = {1};
    for (auto shapeCase : cases) {
        SCOPED_TRACE(Ops::Base::ToString(shapeCase.input));
        gert::Shape valueShape;
        gert::Shape indexShape;
        gert::Shape countShape;
        auto holder = gert::InferShapeContextFaker()
                          .NodeIoNum(1, 3)
                          .IrInputNum({1})
                          .InputShapes({&shapeCase.input})
                          .OutputShapes({&valueShape, &indexShape, &countShape})
                          .NodeAttrs({{"transpose", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                      {"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(3)}})
                          .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                          .Build();
        auto context = holder.GetContext<gert::InferShapeContext>();
        ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
        EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(0)), Ops::Base::ToString(shapeCase.value));
        EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(1)), Ops::Base::ToString(shapeCase.index));
        EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(2)), Ops::Base::ToString(expectedCount));
    }
}

TEST_F(NonZeroWithValueProtoTest, infershape_rejects_invalid_size)
{
    const auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("NonZeroWithValue");
    ASSERT_NE(opImpl, nullptr);
    auto inferShapeFunc = opImpl->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape invalidShapes[] = {
        {int64_t{1} << 31, int64_t{1} << 31},
        {INT64_MAX, 2},
        {-2, INT64_MAX},
    };
    for (auto& inputShape : invalidShapes) {
        SCOPED_TRACE(Ops::Base::ToString(inputShape));
        gert::Shape valueShape;
        gert::Shape indexShape;
        gert::Shape countShape;
        auto holder = gert::InferShapeContextFaker()
                          .NodeIoNum(1, 3)
                          .IrInputNum({1})
                          .InputShapes({&inputShape})
                          .OutputShapes({&valueShape, &indexShape, &countShape})
                          .Build();
        EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
    }
}

// unknown rank → 三个输出都设为 unknown rank
TEST_F(NonZeroWithValueProtoTest, infershape_unknown_rank)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("NonZeroWithValue")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape x_shape = {-2};
    gert::Shape value_shape = {};
    gert::Shape index_shape = {};
    gert::Shape count_shape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 3)
                      .IrInputNum({1})
                      .InputShapes({&x_shape})
                      .OutputShapes({&value_shape, &index_shape, &count_shape})
                      .NodeAttrs({{"transpose", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(3)}})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

// 非 2D 输入 → 失败
TEST_F(NonZeroWithValueProtoTest, infershape_rank3_fail)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("NonZeroWithValue")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape invalidShapes[] = {{}, {3}, {2, 3, 4}};
    for (auto& x_shape : invalidShapes) {
        SCOPED_TRACE(x_shape.GetDimNum());
        gert::Shape value_shape = {};
        gert::Shape index_shape = {};
        gert::Shape count_shape = {};

        auto holder = gert::InferShapeContextFaker()
                          .NodeIoNum(1, 3)
                          .IrInputNum({1})
                          .InputShapes({&x_shape})
                          .OutputShapes({&value_shape, &index_shape, &count_shape})
                          .NodeAttrs({{"transpose", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                      {"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(3)}})
                          .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                          .Build();

        ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
    }
}

// InferDataType:value=float, index=int32(由 attr dtype), count=int32
TEST_F(NonZeroWithValueProtoTest, inferdatatype_basic)
{
    auto inferDataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("NonZeroWithValue")->infer_datatype;
    ASSERT_NE(inferDataTypeFunc, nullptr);

    auto holder = gert::InferDataTypeContextFaker()
                      .IrInputNum(1)
                      .NodeIoNum(1, 3)
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"transpose", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(3)}})
                      .Build();

    auto context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(inferDataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_INT32);
    EXPECT_EQ(context->GetOutputDataType(2), ge::DT_INT32);
}

TEST_F(NonZeroWithValueProtoTest, inferdatatype_invalid_dtype)
{
    auto inferDataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("NonZeroWithValue")->infer_datatype;
    ASSERT_NE(inferDataTypeFunc, nullptr);

    const int64_t invalidDtypes[] = {ge::DT_FLOAT, (int64_t{1} << 32) + ge::DT_INT32};
    for (const int64_t dtype : invalidDtypes) {
        SCOPED_TRACE(dtype);
        auto holder = gert::InferDataTypeContextFaker()
                          .IrInputNum(1)
                          .NodeIoNum(1, 3)
                          .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(1, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(2, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeAttrs({{"transpose", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                      {"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(dtype)}})
                          .Build();
        auto context = holder.GetContext<gert::InferDataTypeContext>();
        ASSERT_NE(context, nullptr);
        const auto indexDtypeBefore = context->GetOutputDataType(1);
        EXPECT_EQ(inferDataTypeFunc(context), ge::GRAPH_FAILED);
        EXPECT_EQ(context->GetOutputDataType(1), indexDtypeBefore);
    }
}

TEST_F(NonZeroWithValueProtoTest, inferdatatype_nullptr)
{
    auto inferDataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("NonZeroWithValue")->infer_datatype;
    ASSERT_NE(inferDataTypeFunc, nullptr);
    ASSERT_EQ(inferDataTypeFunc(nullptr), ge::GRAPH_FAILED);
}

TEST_F(NonZeroWithValueProtoTest, registered_optional_attribute_defaults)
{
    ge::op::NonZeroWithValue implicit("implicit_defaults");
    ge::op::NonZeroWithValue explicitDefaults("explicit_defaults");
    explicitDefaults.set_attr_transpose(false).set_attr_dtype(ge::DT_INT32);
    EXPECT_FALSE(implicit.get_attr_transpose());
    EXPECT_EQ(implicit.get_attr_dtype(), ge::DT_INT32);
    EXPECT_EQ(implicit.get_attr_transpose(), explicitDefaults.get_attr_transpose());
    EXPECT_EQ(implicit.get_attr_dtype(), explicitDefaults.get_attr_dtype());
}
