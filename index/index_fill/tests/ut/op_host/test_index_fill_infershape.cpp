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
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "ut_op_util.h"

using namespace ge;

class IndexFillInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "IndexFillInfershape SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "IndexFillInfershape TearDown" << std::endl; }
};

TEST_F(IndexFillInfershape, infershape_and_inferdtype_pass_through)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("IndexFill");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_shape, nullptr);
    ASSERT_NE(opImpl->infer_datatype, nullptr);

    gert::Shape xShape = {2, 3, 4};
    gert::Shape yShape = {};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, &xShape, &xShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                      .Build();
    auto* shapeContext = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(shapeContext, nullptr);
    EXPECT_EQ(opImpl->infer_shape(shapeContext), ge::GRAPH_SUCCESS);
    auto* outputShape = shapeContext->GetOutputShape(0);
    ASSERT_NE(outputShape, nullptr);
    ASSERT_EQ(outputShape->GetDimNum(), 3U);
    EXPECT_EQ(outputShape->GetDim(0), 2);
    EXPECT_EQ(outputShape->GetDim(1), 3);
    EXPECT_EQ(outputShape->GetDim(2), 4);

    ge::DataType inputDtype = ge::DT_FLOAT16;
    ge::DataType outputDtype = ge::DT_FLOAT;
    auto dtypeHolder = gert::InferDataTypeContextFaker()
                           .NodeIoNum(3, 1)
                           .IrInstanceNum({1, 1, 1})
                           .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                           .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                           .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                           .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                           .InputDataTypes({&inputDtype})
                           .OutputDataTypes({&outputDtype})
                           .Build();
    auto* dtypeContext = dtypeHolder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(dtypeContext, nullptr);
    EXPECT_EQ(opImpl->infer_datatype(dtypeContext), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtypeContext->GetOutputDataType(0), ge::DT_FLOAT16);
}

TEST_F(IndexFillInfershape, infershape_rejects_null_input_shape)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("IndexFill");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_shape, nullptr);

    gert::Shape xShape = {2, 3};
    gert::Shape indicesShape = {1};
    gert::Shape valueShape = {1};
    gert::Shape yShape = {};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&xShape, &indicesShape, &valueShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    auto* inputSlot = reinterpret_cast<gert::KernelContext*>(context)->MutableInput(0);
    ASSERT_NE(inputSlot, nullptr);
    inputSlot->Set(nullptr, nullptr);
    ASSERT_EQ(context->GetInputShape(0), nullptr);
    EXPECT_EQ(opImpl->infer_shape(context), ge::GRAPH_FAILED);
}

TEST_F(IndexFillInfershape, infershape_rejects_null_output_shape)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("IndexFill");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_shape, nullptr);

    gert::Shape xShape = {2, 3};
    gert::Shape indicesShape = {1};
    gert::Shape valueShape = {1};
    gert::Shape yShape = {};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&xShape, &indicesShape, &valueShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    reinterpret_cast<gert::KernelContext*>(context)->GetOutput(0)->Set(nullptr, nullptr);
    ASSERT_EQ(context->GetOutputShape(0), nullptr);
    EXPECT_EQ(opImpl->infer_shape(context), ge::GRAPH_FAILED);
}
