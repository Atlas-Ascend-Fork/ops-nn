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
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "op_common/op_host/util/shape_util.h"

class InplaceIndexAddWithSortedInfershape : public testing::Test {
protected:
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
};

TEST_F(InplaceIndexAddWithSortedInfershape, infershape_known_shape)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("InplaceIndexAddWithSorted");
    ASSERT_NE(impl, nullptr);
    auto inferShapeFunc = impl->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    gert::Shape varShape = {4, 8};
    gert::Shape outShape = {};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1}, {1})
                      .InputShapes({&varShape})
                      .OutputShapes({&outShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    const auto* outputShape = context->GetOutputShape(0);
    ASSERT_NE(outputShape, nullptr);
    ASSERT_EQ(outputShape->GetDimNum(), 2U);
    EXPECT_EQ(outputShape->GetDim(0), 4);
    EXPECT_EQ(outputShape->GetDim(1), 8);
}

TEST_F(InplaceIndexAddWithSortedInfershape, infershape_unknown_rank)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("InplaceIndexAddWithSorted");
    ASSERT_NE(impl, nullptr);
    auto inferShapeFunc = impl->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    gert::Shape varShape = {-2};
    gert::Shape outShape = {};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1}, {1})
                      .InputShapes({&varShape})
                      .OutputShapes({&outShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    const auto* outputShape = context->GetOutputShape(0);
    ASSERT_NE(outputShape, nullptr);
    ASSERT_EQ(outputShape->GetDimNum(), 1U);
    EXPECT_EQ(outputShape->GetDim(0), -2);
}

TEST_F(InplaceIndexAddWithSortedInfershape, create_compile_info)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("InplaceIndexAddWithSorted");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->compile_info_creator, nullptr);
    void* info = impl->compile_info_creator();
    ASSERT_NE(info, nullptr);
    impl->compile_info_deleter(info);
}

TEST_F(InplaceIndexAddWithSortedInfershape, infershape_null_output_shape)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("InplaceIndexAddWithSorted");
    ASSERT_NE(impl, nullptr);
    auto inferShapeFunc = impl->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    gert::Shape varShape = {4, 8};
    std::vector<gert::Shape*> emptyOutputs;
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 0)
                      .IrInstanceNum({1}, {0})
                      .InputShapes({&varShape})
                      .OutputShapes(emptyOutputs)
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_FAILED);
}
