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
#include "register/op_impl_registry.h"
#include "ut_op_common.h"

using namespace ge;

class ScatterNdAddInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ScatterNdAddInfershape SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ScatterNdAddInfershape TearDown" << std::endl; }
};

static void RunScatterNdAddInferShape(gert::Shape& varShape, const gert::Shape& expectedShape)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterNdAdd");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    gert::Shape indicesShape = {2, 1};
    gert::Shape updatesShape = {2, 4};
    gert::Shape outputShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&varShape, &indicesShape, &updatesShape})
                      .OutputShapes({&outputShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(impl->infer_shape(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto* output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(Ops::Base::ToString(*output), Ops::Base::ToString(expectedShape));
}

TEST_F(ScatterNdAddInfershape, scatter_nd_add_infershape_normal)
{
    gert::Shape varShape = {4, 8};
    gert::Shape expectedShape = {4, 8};
    RunScatterNdAddInferShape(varShape, expectedShape);
}

TEST_F(ScatterNdAddInfershape, scatter_nd_add_infershape_partial_unknown)
{
    gert::Shape varShape = {2, -1};
    gert::Shape expectedShape = {2, -1};
    RunScatterNdAddInferShape(varShape, expectedShape);
}

TEST_F(ScatterNdAddInfershape, scatter_nd_add_infershape_unknown_rank)
{
    gert::Shape varShape = {-2};
    gert::Shape expectedShape = {-2};
    RunScatterNdAddInferShape(varShape, expectedShape);
}
