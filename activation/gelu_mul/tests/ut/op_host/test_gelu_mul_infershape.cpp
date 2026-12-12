/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h> // NOLINT
#include <iostream>
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "../../../op_graph/gelu_mul_proto.h"
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/kernel_context.h"
#include "base/registry/op_impl_space_registry_v2.h"
class GeluMul : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "GeluMul SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "GeluMul TearDown" << std::endl; }
};

TEST_F(GeluMul, GeluMul_infershape_case_0)
{
    ge::op::GeluMul op;
    op.UpdateInputDesc("x", create_desc({4, 1, 1280}, ge::DT_FLOAT16));

    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);
    EXPECT_EQ(InferDataTypeTest(op), ge::GRAPH_SUCCESS);
}
// 输出 shape 描述缺失（框架对象为空）时应返回失败（内部错误路径）
TEST_F(GeluMul, GeluMul_infershape_output_shape_unavailable)
{
    gert::Shape input{4, 1, 1280};
    gert::Shape output;
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInputNum(1)
                      .InputShapes({&input})
                      .OutputShapes({&output})
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    reinterpret_cast<gert::KernelContext*>(context)->GetOutput(0)->Set(nullptr, nullptr);
    ASSERT_EQ(context->GetOutputShape(0), nullptr);

    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr);
    auto* impl = spaceRegistry->GetOpImpl("GeluMul");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    EXPECT_EQ(impl->infer_shape(context), ge::GRAPH_FAILED);
}
