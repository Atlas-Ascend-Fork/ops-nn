/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "test_cube_util.h"
#include "runtime/infer_shape_range_context.h"
#include "kernel_run_context_facker.h"
#include "log/log.h"

namespace ge {

class TestSparse4to2QuantMatmulInferShape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "TestSparse4to2QuantMatmulInferShape Proto Test SetUp" << std::endl; }

    static void TearDownTestCase()
    {
        std::cout << "TestSparse4to2QuantMatmulInferShape Proto Test TearDown" << std::endl;
    }
};

TEST_F(TestSparse4to2QuantMatmulInferShape, Sparse4to2QuantMatmul_InferShapeCheck)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("Sparse4to2QuantMatmul"), nullptr);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("Sparse4to2QuantMatmul")->infer_shape;
    ASSERT_NE(infer_shape_func, nullptr);

    gert::Shape x1 = {64, 512};
    gert::Shape x2 = {256, 256};
    gert::Shape outputShape = {64, 256};
    int64_t dtype = static_cast<int64_t>(ge::DT_BF16);
    auto context_holder = gert::InferShapeContextFaker()
                              .NodeIoNum(2, 1)
                              .IrInstanceNum({1, 1})
                              .InputShapes({&x1, &x2})
                              .OutputShapes({&outputShape})
                              .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(dtype)},
                                          {"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                          {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(true)}})
                              .Build();
    ASSERT_EQ(infer_shape_func(context_holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

TEST_F(TestSparse4to2QuantMatmulInferShape, Sparse4to2QuantMatmul_WrongDimCase)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("Sparse4to2QuantMatmul"), nullptr);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("Sparse4to2QuantMatmul")->infer_shape;
    ASSERT_NE(infer_shape_func, nullptr);

    gert::Shape x1 = {64, 512};
    gert::Shape x2 = {16, 8, 16, 32};
    gert::Shape outputShape = {64, 256};
    int64_t dtype = static_cast<int64_t>(ge::DT_BF16);
    auto context_holder = gert::InferShapeContextFaker()
                              .NodeIoNum(2, 1)
                              .IrInstanceNum({1, 1})
                              .InputShapes({&x1, &x2})
                              .OutputShapes({&outputShape})
                              .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(dtype)},
                                          {"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                          {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(true)}})
                              .Build();
    ASSERT_EQ(infer_shape_func(context_holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(TestSparse4to2QuantMatmulInferShape, UnknownRankDefersKValidation)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("Sparse4to2QuantMatmul");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);

    auto check = [&](gert::Shape x, gert::Shape weight) {
        gert::Shape output = {0};
        auto holder = gert::InferShapeContextFaker()
                          .NodeIoNum(2, 1)
                          .IrInstanceNum({1, 1})
                          .InputShapes({&x, &weight})
                          .OutputShapes({&output})
                          .Build();
        auto* context = holder.GetContext<gert::InferShapeContext>();
        ASSERT_NE(context, nullptr);
        ASSERT_EQ(impl->infer_shape(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context->GetOutputShape(0), nullptr);
        EXPECT_EQ(*context->GetOutputShape(0), gert::Shape({-2}));
    };
    check({64, 65535}, {-2});
    check({64, 65536}, {-2});
    check({-2}, {256, 32768});
    check({-2}, {256, 32772});
    check({-2}, {256});
}

TEST_F(TestSparse4to2QuantMatmulInferShape, UnknownKPreservesOuterDimensions)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("Sparse4to2QuantMatmul");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    const int64_t cases[][4] = {{64, -1, 256, -1}, {64, -1, 256, 256}, {64, 512, 256, -1},
                                {-1, -1, 256, -1}, {64, -1, -1, 256},  {-1, -1, -1, -1}};
    for (const auto& dims : cases) {
        SCOPED_TRACE(testing::Message() << "x=[" << dims[0] << "," << dims[1] << "], weight=[" << dims[2] << ","
                                        << dims[3] << "]");
        gert::Shape x = {dims[0], dims[1]};
        gert::Shape weight = {dims[2], dims[3]};
        gert::Shape output = {0};
        auto holder = gert::InferShapeContextFaker()
                          .NodeIoNum(2, 1)
                          .IrInstanceNum({1, 1})
                          .InputShapes({&x, &weight})
                          .OutputShapes({&output})
                          .Build();
        auto* context = holder.GetContext<gert::InferShapeContext>();
        ASSERT_NE(context, nullptr);
        ASSERT_EQ(impl->infer_shape(context), ge::GRAPH_SUCCESS);
        const auto* inferredShape = context->GetOutputShape(0);
        ASSERT_NE(inferredShape, nullptr);
        ASSERT_EQ(inferredShape->GetDimNum(), 2);
        EXPECT_EQ(inferredShape->GetDim(0), dims[0]);
        EXPECT_EQ(inferredShape->GetDim(1), dims[2]);
    }
}

TEST_F(TestSparse4to2QuantMatmulInferShape, KnownKStillRequiresAlignedMatch)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("Sparse4to2QuantMatmul");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    const int64_t cases[][3] = {{7, 4, true},
                                {9, 8, true},
                                {9, 4, false},
                                {512, 128, false},
                                {0, 0, false},
                                {-8, -4, false},
                                {65535, 32768, true},
                                {65536, 32768, false},
                                {65536, -1, true},
                                {-1, 32768, true},
                                {-1, 32772, true},
                                {-1, 5, true},
                                {2147483647LL, 1073741824LL, false},
                                {2147483648LL, 1073741824LL, false},
                                {9223372036854775807LL, 4, false},
                                {-1, 2147483648LL, true}};
    for (const auto& dims : cases) {
        SCOPED_TRACE(testing::Message() << "k of x = " << dims[0] << ", k of sparseWeight = " << dims[1]);
        gert::Shape x = {64, dims[0]};
        gert::Shape weight = {256, dims[1]};
        gert::Shape output = {0};
        auto holder = gert::InferShapeContextFaker()
                          .NodeIoNum(2, 1)
                          .IrInstanceNum({1, 1})
                          .InputShapes({&x, &weight})
                          .OutputShapes({&output})
                          .Build();
        EXPECT_EQ(impl->infer_shape(holder.GetContext<gert::InferShapeContext>()),
                  dims[2] ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED);
    }
}

} // namespace ge
