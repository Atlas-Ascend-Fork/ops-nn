/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_lrn_grad_infershape.cpp
 * \brief LRNGrad InferShape UT: the output shape copies grads (ELMTWISE semantics), including dynamic dims and unknown
 * rank
 */
#include <gtest/gtest.h>

#include <utility>
#include <vector>

#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "ut_op_common.h"
#include "exe_graph/runtime/storage_shape.h"

using namespace ge;

namespace {
const char* OP_TYPE = "LRNGrad";

std::vector<std::pair<std::string, Ops::NN::AnyValue>> MakeAttrs(int64_t depthRadius, float bias, float alpha,
                                                                 float beta)
{
    return {{"depth_radius", Ops::NN::AnyValue::CreateFrom<int64_t>(depthRadius)},
            {"bias", Ops::NN::AnyValue::CreateFrom<float>(bias)},
            {"alpha", Ops::NN::AnyValue::CreateFrom<float>(alpha)},
            {"beta", Ops::NN::AnyValue::CreateFrom<float>(beta)}};
}

std::vector<int64_t> DimsOf(const gert::Shape* shape)
{
    std::vector<int64_t> dims;
    if (shape == nullptr) {
        return dims;
    }
    for (size_t i = 0; i < shape->GetDimNum(); ++i) {
        dims.push_back(shape->GetDim(i));
    }
    return dims;
}

auto GetInferShapeFunc()
{
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl(OP_TYPE);
    if (impl == nullptr) {
        return decltype(impl->infer_shape){nullptr};
    }
    return impl->infer_shape;
}
} // namespace

class LRNGradInferShapeTest : public testing::Test {
protected:
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
};

TEST_F(LRNGradInferShapeTest, infershape_alexnet_norm2)
{
    auto inferShapeFunc = GetInferShapeFunc();
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape grads = {1, 256, 13, 13};
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType(OP_TYPE)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&grads, &grads, &grads})
                      .NodeAttrs(MakeAttrs(2, 2.0f, 1e-4f, 0.75f))
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(DimsOf(context->GetOutputShape(0)), (std::vector<int64_t>{1, 256, 13, 13}));
}

TEST_F(LRNGradInferShapeTest, infershape_googlenet_norm1)
{
    auto inferShapeFunc = GetInferShapeFunc();
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape grads = {2, 64, 56, 56};
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType(OP_TYPE)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&grads, &grads, &grads})
                      .NodeAttrs(MakeAttrs(2, 1.0f, 1e-4f, 0.75f))
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(DimsOf(context->GetOutputShape(0)), (std::vector<int64_t>{2, 64, 56, 56}));
}

// Dynamic dims (-1) are passed through unchanged
TEST_F(LRNGradInferShapeTest, infershape_dynamic_dim)
{
    auto inferShapeFunc = GetInferShapeFunc();
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape grads = {-1, 256, 13, 13};
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType(OP_TYPE)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&grads, &grads, &grads})
                      .NodeAttrs(MakeAttrs(2, 1.0f, 1e-4f, 0.75f))
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(DimsOf(context->GetOutputShape(0)), (std::vector<int64_t>{-1, 256, 13, 13}));
}

// Unknown rank (-2): inference does not restrict it and validity is checked by tiling
TEST_F(LRNGradInferShapeTest, infershape_unknown_rank)
{
    auto inferShapeFunc = GetInferShapeFunc();
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::Shape grads = {-2};
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType(OP_TYPE)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&grads, &grads, &grads})
                      .NodeAttrs(MakeAttrs(2, 1.0f, 1e-4f, 0.75f))
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(DimsOf(context->GetOutputShape(0)), (std::vector<int64_t>{-2}));
}
