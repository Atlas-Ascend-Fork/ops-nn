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
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"

namespace {
void RunInferShapeCase(gert::Shape inputShape)
{
    gert::Shape outputShape;
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&inputShape})
                      .OutputShapes({&outputShape})
                      .Build();

    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("HardSigmoid");
    ASSERT_NE(impl, nullptr);
    auto inferShape = impl->infer_shape;
    ASSERT_NE(inferShape, nullptr);
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(inferShape(context), ge::GRAPH_SUCCESS);
    const auto* inferredShape = context->GetOutputShape(0);
    ASSERT_NE(inferredShape, nullptr);
    EXPECT_EQ(*inferredShape, inputShape);
}

} // namespace

TEST(HardSigmoidInferShapeTest, TensorShape) { RunInferShapeCase({2, 3, 5, 7}); }

TEST(HardSigmoidInferShapeTest, ScalarShape) { RunInferShapeCase({}); }

TEST(HardSigmoidInferShapeTest, EmptyShape) { RunInferShapeCase({0, 4}); }

TEST(HardSigmoidInferShapeTest, UnknownRank) { RunInferShapeCase({-2}); }

TEST(HardSigmoidInferShapeTest, UnknownDim) { RunInferShapeCase({-1, 4}); }

TEST(HardSigmoidInferShapeTest, MissingRequiredOutputReportsParameterErrorOnce)
{
    gert::Shape inputShape{2, 3};
    gert::Shape outputShape;
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&inputShape})
                      .OutputShapes({&outputShape})
                      .Build();
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("HardSigmoid");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    auto* output = holder.GetContext<gert::KernelContext>()->GetOutput(0);
    ASSERT_NE(output, nullptr);
    output->Set(nullptr, nullptr);
    ASSERT_EQ(context->GetOutputShape(0), nullptr);

    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    (void)manager.GetRawErrorMessages();
    EXPECT_EQ(impl->infer_shape(context), ge::GRAPH_FAILED);
    const auto errors = manager.GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ0004");
    EXPECT_NE(errors[0].error_message.find("output_y"), std::string::npos);
}

TEST(HardSigmoidInferShapeTest, RejectsMoreThanEightDimensions)
{
    gert::Shape inputShape = {1, 1, 1, 1, 1, 1, 1, 1, 1};
    gert::Shape outputShape;
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&inputShape})
                      .OutputShapes({&outputShape})
                      .Build();
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("HardSigmoid");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    EXPECT_EQ(impl->infer_shape(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}
