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
#include "register/op_impl_registry.h"
#include "infershape_test_util.h"
#include "infer_shape_context_faker.h"
#include "infer_shaperange_context_faker.h"
#include "op_common/op_host/util/shape_util.h"
#include "ut_op_common.h"
#include "../../../op_graph/centralization_proto.h"

TEST(CentralizationInferShape, CopyInputShape)
{
    ge::op::Centralization op;
    auto input = create_desc_with_ori({2, 3, 4}, ge::DT_FLOAT, ge::FORMAT_ND, {2, 3, 4}, ge::FORMAT_ND);
    op.UpdateInputDesc("x", input);
    op.SetAttr("axes", std::vector<int64_t>{1});
    ASSERT_EQ(InferShapeTest(op, Runtime2TestParam{{"axes"}}), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDescByName("y").GetShape().GetDims(), std::vector<int64_t>({2, 3, 4}));
}

TEST(CentralizationInferShape, CopyInputShapeAndTypeFp16)
{
    ge::op::Centralization op;
    auto input = create_desc_with_ori({2, 3, 4}, ge::DT_FLOAT16, ge::FORMAT_ND, {2, 3, 4}, ge::FORMAT_ND);
    op.UpdateInputDesc("x", input);
    op.SetAttr("axes", std::vector<int64_t>{1});
    ASSERT_EQ(InferShapeTest(op, Runtime2TestParam{{"axes"}}), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDescByName("y").GetShape().GetDims(), std::vector<int64_t>({2, 3, 4}));
    ASSERT_EQ(InferDataTypeTest(op, Runtime2TestParam{{"axes"}}), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDescByName("y").GetDataType(), ge::DT_FLOAT16);
}

TEST(CentralizationInferShape, InfersFloat16OverDeclaredBoolOutput)
{
    ge::op::Centralization op;
    const ge::Shape shape({2, 3});
    ASSERT_EQ(op.UpdateInputDesc("x", ge::TensorDesc(shape, ge::FORMAT_ND, ge::DT_FLOAT16)), ge::GRAPH_SUCCESS);
    ASSERT_EQ(op.UpdateOutputDesc("y", ge::TensorDesc(shape, ge::FORMAT_ND, ge::DT_BOOL)), ge::GRAPH_SUCCESS);
    ASSERT_EQ(op.GetOutputDescByName("y").GetDataType(), ge::DT_BOOL);
    ASSERT_EQ(InferDataTypeTest(op, Runtime2TestParam{{"axes"}}), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDescByName("y").GetDataType(), ge::DT_FLOAT16);
}

TEST(CentralizationInferShape, CopyDynamicDimensionAndShapeRange)
{
    ge::op::Centralization op;
    const std::vector<std::pair<int64_t, int64_t>> shapeRange = {{2, 8}, {100, 200}, {4, 16}};
    auto input = create_desc_shape_range({-1, 100, 4}, ge::DT_FLOAT, ge::FORMAT_ND, {2, 100, 4}, ge::FORMAT_ND,
                                         shapeRange);
    op.UpdateInputDesc("x", input);
    op.SetAttr("axes", std::vector<int64_t>{1});

    ASSERT_EQ(InferShapeTest(op, Runtime2TestParam{{"axes"}}), ge::GRAPH_SUCCESS);
    const auto output = op.GetOutputDescByName("y");
    EXPECT_EQ(output.GetShape().GetDims(), std::vector<int64_t>({-1, 100, 4}));
    ASSERT_EQ(InferDataTypeTest(op, Runtime2TestParam{{"axes"}}), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDescByName("y").GetDataType(), ge::DT_FLOAT);
}

TEST(CentralizationInferShape, CopyUnknownRank)
{
    ge::op::Centralization op;
    auto input = create_desc_with_ori({-2}, ge::DT_FLOAT16, ge::FORMAT_ND, {-2}, ge::FORMAT_ND);
    op.UpdateInputDesc("x", input);
    op.SetAttr("axes", std::vector<int64_t>{-1});

    ASSERT_EQ(InferShapeTest(op, Runtime2TestParam{{"axes"}}), ge::GRAPH_SUCCESS);
    ASSERT_EQ(InferDataTypeTest(op, Runtime2TestParam{{"axes"}}), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDescByName("y").GetShape().GetDims(), std::vector<int64_t>({-2}));
    EXPECT_EQ(op.GetOutputDescByName("y").GetDataType(), ge::DT_FLOAT16);
}

TEST(CentralizationInferShape, CopyShapeRange)
{
    const auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("Centralization");
    ASSERT_NE(opImpl, nullptr);
    const auto inferShapeRangeFunc = opImpl->infer_shape_range;
    ASSERT_NE(inferShapeRangeFunc, nullptr);

    gert::Shape inputMin{2, 100, 4};
    gert::Shape inputMax{8, 200, 16};
    gert::Range<gert::Shape> inputRange(&inputMin, &inputMax);
    auto holder = gert::InferShapeRangeContextFaker()
                      .NodeIoNum(1, 1)
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputShapeRanges({&inputRange})
                      .OutputShapeRanges({nullptr})
                      .Build();
    auto context = holder.GetContext<gert::InferShapeRangeContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(inferShapeRangeFunc(context), ge::GRAPH_SUCCESS);
    const auto* outputRange = context->GetOutputShapeRange(0);
    ASSERT_NE(outputRange, nullptr);
    ASSERT_NE(outputRange->GetMin(), nullptr);
    ASSERT_NE(outputRange->GetMax(), nullptr);
    ASSERT_EQ(outputRange->GetMin()->GetDimNum(), inputMin.GetDimNum());
    ASSERT_EQ(outputRange->GetMax()->GetDimNum(), inputMax.GetDimNum());
    for (size_t dim = 0; dim < inputMin.GetDimNum(); ++dim) {
        EXPECT_EQ(outputRange->GetMin()->GetDim(dim), inputMin.GetDim(dim));
        EXPECT_EQ(outputRange->GetMax()->GetDim(dim), inputMax.GetDim(dim));
    }
}

TEST(CentralizationInferShape, InferDataTypeRegistered)
{
    const auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("Centralization");
    ASSERT_NE(opImpl, nullptr);
    EXPECT_NE(opImpl->infer_datatype, nullptr);
}

TEST(CentralizationInferShape, RejectRank0)
{
    ge::op::Centralization op;
    auto input = create_desc_with_ori({}, ge::DT_FLOAT, ge::FORMAT_ND, {}, ge::FORMAT_ND);
    op.UpdateInputDesc("x", input);
    op.SetAttr("axes", std::vector<int64_t>{-1});
    EXPECT_EQ(InferShapeTest(op, Runtime2TestParam{{"axes"}}), ge::GRAPH_FAILED);
}

TEST(CentralizationInferShape, CopiesHighRankShape)
{
    ge::op::Centralization op;
    const ge::Shape shape({2, 3, 4, 5, 6, 7, 8, 9, 10});
    ge::TensorDesc input(shape, ge::FORMAT_ND, ge::DT_FLOAT);
    input.SetOriginShape(shape);
    input.SetOriginFormat(ge::FORMAT_ND);
    ASSERT_EQ(op.UpdateInputDesc("x", input), ge::GRAPH_SUCCESS);
    op.SetAttr("axes", std::vector<int64_t>{8});
    ASSERT_EQ(InferShapeTest(op, Runtime2TestParam{{"axes"}}), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.GetOutputDescByName("y").GetShape().GetDims(), shape.GetDims());
}

TEST(CentralizationInferShape, ChecksCapacityBeforeCopyingRuntimeShape)
{
    const auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("Centralization");
    ASSERT_NE(opImpl, nullptr);
    const auto infer = opImpl->infer_shape;
    ASSERT_NE(infer, nullptr);
    gert::Shape shape{1};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputShapes({&shape})
                      .OutputShapes(std::vector<gert::Shape*>{nullptr})
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    auto* input = const_cast<gert::Shape*>(context->GetInputShape(0));
    auto* output = context->GetOutputShape(0);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(output, nullptr);
    constexpr size_t capacity = gert::Shape::kMaxDimNum;
    input->SetDimNum(capacity);
    for (size_t i = 0; i < capacity; ++i) {
        input->SetDim(i, static_cast<int64_t>(i + 1));
    }
    ASSERT_EQ(infer(context), ge::GRAPH_SUCCESS);
    ASSERT_EQ(output->GetDimNum(), capacity);
    EXPECT_EQ(*output, *input);

    const gert::Shape sentinel{7};
    *output = sentinel;
    // Some SDK versions retain the previous rank when the requested rank exceeds capacity.
    input->SetDimNum(capacity + 1);
    if (input->GetDimNum() == capacity + 1) {
        EXPECT_EQ(infer(context), ge::GRAPH_FAILED);
        input->SetDimNum(capacity);
        EXPECT_EQ(*output, sentinel);
    } else {
        ASSERT_EQ(input->GetDimNum(), capacity);
        ASSERT_EQ(infer(context), ge::GRAPH_SUCCESS);
        EXPECT_EQ(*output, *input);
    }
}

TEST(CentralizationInferShape, RejectsEitherRangeBoundBeforeUpdatingOutput)
{
    const auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("Centralization");
    ASSERT_NE(opImpl, nullptr);
    const auto infer = opImpl->infer_shape_range;
    ASSERT_NE(infer, nullptr);
    gert::Shape min{2};
    gert::Shape max{3};
    gert::Range<gert::Shape> range(&min, &max);
    auto holder = gert::InferShapeRangeContextFaker()
                      .NodeIoNum(1, 1)
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputShapeRanges({&range})
                      .OutputShapeRanges({nullptr})
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeRangeContext>();
    ASSERT_NE(context, nullptr);
    const auto* input = context->GetInputShapeRange(0);
    auto* output = context->GetOutputShapeRange(0);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(output, nullptr);
    ASSERT_NE(output->GetMin(), nullptr);
    ASSERT_NE(output->GetMax(), nullptr);
    const gert::Shape sentinelMin{7};
    const gert::Shape sentinelMax{11};
    constexpr size_t requestedRank = gert::Shape::kMaxDimNum + 1;
    for (const auto* bound : {input->GetMin(), input->GetMax()}) {
        ASSERT_NE(bound, nullptr);
        *output->GetMin() = sentinelMin;
        *output->GetMax() = sentinelMax;
        auto* shape = const_cast<gert::Shape*>(bound);
        shape->SetDimNum(requestedRank);
        if (shape->GetDimNum() == requestedRank) {
            EXPECT_EQ(infer(context), ge::GRAPH_FAILED);
            shape->SetDimNum(1);
            EXPECT_EQ(*output->GetMin(), sentinelMin);
            EXPECT_EQ(*output->GetMax(), sentinelMax);
        } else {
            ASSERT_EQ(shape->GetDimNum(), 1U);
            ASSERT_EQ(infer(context), ge::GRAPH_SUCCESS);
            EXPECT_EQ(*output->GetMin(), gert::Shape{2});
            EXPECT_EQ(*output->GetMax(), gert::Shape{3});
        }
    }
}
