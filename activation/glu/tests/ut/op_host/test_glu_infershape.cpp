/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 *
 * @file test_glu_infershape.cpp
 *
 * @brief
 *
 * @version 1.0
 *
 */
#include <gtest/gtest.h>
#include <iostream>
#include <string>
#include <vector>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "infer_shape_context_faker.h"
#include "infershape_test_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_common.h"
#include "../../../op_graph/glu_proto.h"

class GLU : public testing::Test {
protected:
    static void SetUpTestCase() {}

    static void TearDownTestCase() {}
};

TEST_F(GLU, GLU_infershape_diff_test_legal_input)
{
    ge::op::GLU op;
    op.UpdateInputDesc("x", create_desc({4, 4, 4}, ge::DT_FLOAT16));
    op.SetAttr("dim", -1);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto output_y_desc = op.GetOutputDesc(0);
    std::vector<int64_t> expected_output_shape = {4, 4, 2};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_output_shape);
}

TEST_F(GLU, GLU_infershape_dim_out_of_range)
{
    ge::op::GLU op;
    op.UpdateInputDesc("x", create_desc({4, 4, 4}, ge::DT_FLOAT16));
    op.SetAttr("dim", 5);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_FAILED);
}

TEST_F(GLU, GLU_infershape_scalar_input)
{
    ge::op::GLU op;
    op.UpdateInputDesc("x", create_desc({}, ge::DT_FLOAT16));
    op.SetAttr("dim", -1);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_FAILED);
}

TEST_F(GLU, GLU_infershape_unknown_rank)
{
    ge::op::GLU op;
    op.UpdateInputDesc("x", create_desc({-2}, ge::DT_FLOAT16));
    op.SetAttr("dim", -1);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
}

namespace {
gert::Shape MakeGluShape(const std::vector<int64_t>& dims)
{
    gert::Shape shape;
    shape.SetDimNum(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
        shape.SetDim(i, dims[i]);
    }
    return shape;
}

std::vector<ErrorManager::ErrorItem> RunGluInferShapeAndCollectErrors(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        ADD_FAILURE() << "InferShapeContext is nullptr";
        return {};
    }
    EXPECT_EQ(ErrorManager::GetInstance().Init(), 0);
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("GLU");
    if (impl == nullptr || impl->infer_shape == nullptr) {
        ADD_FAILURE() << "GLU infer_shape is not registered";
        return {};
    }
    auto& manager = ErrorManager::GetInstance();
    (void)manager.GetRawErrorMessages();
    EXPECT_EQ(impl->infer_shape(context), ge::GRAPH_FAILED);
    return manager.GetRawErrorMessages();
}

void ExpectSingleReportWithReason(const std::vector<ErrorManager::ErrorItem>& reports, const std::string& reason)
{
    ASSERT_EQ(reports.size(), 1U);
    EXPECT_NE(reports[0].args_map.at("reason").find(reason), std::string::npos) << reports[0].args_map.at("reason");
}
} // namespace

TEST_F(GLU, GLU_infershape_reports_unreadable_output_shape)
{
    gert::Shape inputShape = MakeGluShape({4, 4, 4});
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("GLU")
                      .NodeIoNum(1, 1)
                      .IrInstanceNum(std::vector<uint32_t>{1}, std::vector<uint32_t>{0})
                      .InputShapes({&inputShape})
                      .NodeAttrs({{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)}})
                      .Build();
    const auto reports = RunGluInferShapeAndCollectErrors(holder.GetContext<gert::InferShapeContext>());
    ExpectSingleReportWithReason(reports, "could not store the shape of output 0");
}

TEST_F(GLU, GLU_infershape_reports_unreadable_dim_attr)
{
    gert::Shape inputShape = MakeGluShape({4, 4, 4});
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("GLU")
                      .NodeIoNum(1, 1)
                      .IrInstanceNum(std::vector<uint32_t>{1}, std::vector<uint32_t>{1})
                      .InputShapes({&inputShape})
                      .NodeAttrs({})
                      .Build();
    const auto reports = RunGluInferShapeAndCollectErrors(holder.GetContext<gert::InferShapeContext>());
    ExpectSingleReportWithReason(reports, "could not read the required attribute dim");
}
