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
#include "log/log.h"
#include "ut_op_common.h"
#include "register/op_impl_registry.h"

using namespace ge;

class ReverseV2Infershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ReverseV2Infershape SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ReverseV2Infershape TearDown" << std::endl; }
};

static void RunReverseV2InferShape(gert::Shape& xShape, const gert::Shape& expectedShape)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ReverseV2");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);

    gert::Shape axisShape = {1};
    gert::Shape outputShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1}, {1})
                      .InputShapes({&xShape, &axisShape})
                      .OutputShapes({&outputShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(impl->infer_shape(context), ge::GRAPH_SUCCESS);
    auto* output = context->GetOutputShape(0);
    ASSERT_NE(output, nullptr);
    ASSERT_EQ(Ops::Base::ToString(*output), Ops::Base::ToString(expectedShape));
}

TEST_F(ReverseV2Infershape, normal_shape_passthrough)
{
    gert::Shape xShape = {4, 8};
    gert::Shape expectedShape = {4, 8};
    RunReverseV2InferShape(xShape, expectedShape);
}

TEST_F(ReverseV2Infershape, unknown_rank_passthrough)
{
    gert::Shape xShape = {-2};
    gert::Shape expectedShape = {-2};
    RunReverseV2InferShape(xShape, expectedShape);
}
