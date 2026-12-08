/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_lp_loss_infershape.cpp
 * \brief
 */

#include <gtest/gtest.h>
#include <iostream>
#include "log/log.h"
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "platform/platform_info.h"

#include "../../../op_graph/lp_loss_proto.h"

class LpLossTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "lp_loss SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "lp_loss TearDown" << std::endl; }
};

TEST_F(LpLossTest, lp_loss_test_case01_rt2_sum)
{
    ge::op::LpLoss lp_loss_op;
    ge::TensorDesc tensorDesc;
    ge::Shape shape({10, 200});
    tensorDesc.SetDataType(ge::DT_FLOAT16);
    tensorDesc.SetShape(shape);
    tensorDesc.SetOriginShape(shape);

    lp_loss_op.UpdateInputDesc("predict", tensorDesc);
    lp_loss_op.UpdateInputDesc("label", tensorDesc);
    lp_loss_op.SetAttr("p", 1);
    lp_loss_op.SetAttr("reduction", "sum");
    std::vector<int64_t> expected_output_shape = {};

    auto ret_Verify = lp_loss_op.VerifyAllAttr(true);
    EXPECT_EQ(ret_Verify, ge::GRAPH_SUCCESS);

    Runtime2TestParam param{{"p", "reduction"}};
    EXPECT_EQ(InferShapeTest(lp_loss_op, param), ge::GRAPH_SUCCESS);
    auto output0_desc = lp_loss_op.GetOutputDesc(0);
    EXPECT_EQ(output0_desc.GetShape().GetDims(), expected_output_shape);
}

TEST_F(LpLossTest, lp_loss_test_case02_rt2_none)
{
    ge::op::LpLoss lp_loss_op;
    ge::TensorDesc tensorDesc;
    ge::Shape shape({10, 200});
    tensorDesc.SetDataType(ge::DT_FLOAT16);
    tensorDesc.SetShape(shape);
    tensorDesc.SetOriginShape(shape);

    lp_loss_op.UpdateInputDesc("predict", tensorDesc);
    lp_loss_op.UpdateInputDesc("label", tensorDesc);
    lp_loss_op.SetAttr("p", 1);
    lp_loss_op.SetAttr("reduction", "none");
    std::vector<int64_t> expected_output_shape = {10, 200};

    auto ret_Verify = lp_loss_op.VerifyAllAttr(true);
    EXPECT_EQ(ret_Verify, ge::GRAPH_SUCCESS);

    Runtime2TestParam param{{"p", "reduction"}};
    EXPECT_EQ(InferShapeTest(lp_loss_op, param), ge::GRAPH_SUCCESS);
    auto output0_desc = lp_loss_op.GetOutputDesc(0);
    EXPECT_EQ(output0_desc.GetShape().GetDims(), expected_output_shape);
}

// 新增 errcode 分支覆盖：infershape 输出描述符为空，走 ReportTilingExecutionFailure(EZ1008)
TEST_F(LpLossTest, lp_loss_infershape_outshape_nullptr)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("LpLoss")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    auto holder = gert::InferShapeContextFaker().NodeIoNum(2, 1).Build();
    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// 新增 errcode 分支覆盖：infershape attrs 为空，走 ReportTilingExecutionFailure(EZ1008)
TEST_F(LpLossTest, lp_loss_infershape_attrs_nullptr)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("LpLoss")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// 新增 errcode 分支覆盖：infershape reduction 属性缺失，走 ReportTilingExecutionFailure(EZ1008)
TEST_F(LpLossTest, lp_loss_infershape_reduction_nullptr)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("LpLoss")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"p", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}})
                      .Build();
    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// 新增 errcode 分支覆盖：infershape reduction 为 none 且输入 shape 为空，走 ReportTilingExecutionFailure(EZ1008)
TEST_F(LpLossTest, lp_loss_infershape_input_shape_nullptr)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("LpLoss")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"p", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("none")}})
                      .Build();
    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}
