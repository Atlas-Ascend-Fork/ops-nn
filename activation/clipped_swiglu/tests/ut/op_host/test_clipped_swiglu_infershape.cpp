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
#include <string>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "log/log.h"
#include "../../../op_graph/clipped_swiglu_proto.h"

class ClippedSwigluTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ClippedSwigluTest Proto Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ClippedSwigluTest Proto Test TearDown" << std::endl; }
};

TEST_F(ClippedSwigluTest, ClippedSwiglu_infershape_diff_test_legal_input)
{
    ge::op::ClippedSwiglu op;
    op.UpdateInputDesc("x", create_desc({4, 4}, ge::DT_FLOAT16));
    op.SetAttr("dim", -1);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto output_y_desc = op.GetOutputDesc(0);
    std::vector<int64_t> expected_output_shape = {4, 2};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_output_shape);
}

TEST_F(ClippedSwigluTest, ClippedSwiglu_infershape_diff_test_dynamic_input)
{
    ge::op::ClippedSwiglu op;
    op.UpdateInputDesc("x", create_desc({-1, -1}, ge::DT_FLOAT16));
    op.SetAttr("dim", -1);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto output_y_desc = op.GetOutputDesc(0);
    std::vector<int64_t> expected_output_shape = {-1, -1};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_output_shape);
}

TEST_F(ClippedSwigluTest, ClippedSwiglu_infershape_diff_test_illegal_input)
{
    ge::op::ClippedSwiglu op;
    op.UpdateInputDesc("x", create_desc({1, 3}, ge::DT_FLOAT16));
    op.SetAttr("dim", -1);
    Runtime2TestParam param{{"dim"}, {}, {}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_FAILED);
}

TEST_F(ClippedSwigluTest, InferShapeReportsScalarInput)
{
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    for (int64_t dim : {0, -1}) {
        SCOPED_TRACE(dim);
        ge::op::ClippedSwiglu op;
        op.UpdateInputDesc("x", create_desc({}, ge::DT_FLOAT16));
        op.SetAttr("dim", dim);
        manager.GetRawErrorMessages();
        ASSERT_EQ(InferShapeTest(op, {{"dim"}, {}, {}}), ge::GRAPH_FAILED);
        const auto errors = manager.GetRawErrorMessages();
        ASSERT_EQ(errors.size(), 1U);
        EXPECT_EQ(errors[0].args_map.at("param_name"), "x");
        EXPECT_NE(errors[0].args_map.at("reason").find("at least one dimension"), std::string::npos);
    }
}

TEST_F(ClippedSwigluTest, InferShapeReportsOriginalOutOfRangeDim)
{
    ge::op::ClippedSwiglu op;
    op.UpdateInputDesc("x", create_desc({4, 4}, ge::DT_FLOAT16));
    op.SetAttr("dim", -3);
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    manager.GetRawErrorMessages();
    ASSERT_EQ(InferShapeTest(op, {{"dim"}, {}, {}}), ge::GRAPH_FAILED);
    const auto errors = manager.GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].args_map.at("param_name"), "dim");
    EXPECT_EQ(errors[0].args_map.at("incorrect_value"), "-3");
    const auto& reason = errors[0].args_map.at("reason");
    EXPECT_NE(reason.find("[-2, 1]"), std::string::npos);
    EXPECT_NE(reason.find("got [-3]"), std::string::npos);
}

TEST_F(ClippedSwigluTest, InferShapeNamesSplitAxisSizeInsteadOfWholeShape)
{
    // dim=0 keeps the last axis even, so only the split axis violates the even-size constraint.
    ge::op::ClippedSwiglu op;
    op.UpdateInputDesc("x", create_desc({3, 8}, ge::DT_FLOAT16));
    op.SetAttr("dim", static_cast<int64_t>(0));
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    manager.GetRawErrorMessages();
    ASSERT_EQ(InferShapeTest(op, {{"dim"}, {}, {}}), ge::GRAPH_FAILED);
    const auto errors = manager.GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ0009");
    EXPECT_EQ(errors[0].args_map.at("param_name"), "x");
    const auto& reason = errors[0].args_map.at("reason");
    EXPECT_NE(reason.find("split axis [0] is 3"), std::string::npos) << reason;
    EXPECT_NE(reason.find("non-negative even number"), std::string::npos) << reason;
}

TEST_F(ClippedSwigluTest, InferShapeKeepsDynamicSplitAxisUnchecked)
{
    // 动态split轴(-1)仍须成功返回且不产生错误上报，避免文案整改误伤动态shape分支。
    ge::op::ClippedSwiglu op;
    op.UpdateInputDesc("x", create_desc({4, -1}, ge::DT_FLOAT16));
    op.SetAttr("dim", static_cast<int64_t>(-1));
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    manager.GetRawErrorMessages();
    ASSERT_EQ(InferShapeTest(op, {{"dim"}, {}, {}}), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(manager.GetRawErrorMessages().empty());
    std::vector<int64_t> expected = {4, -1};
    EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), expected);
}
TEST_F(ClippedSwigluTest, ClippedSwiglu_infer_dtype_test)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ClippedSwiglu"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("ClippedSwiglu")->infer_datatype;

    if (data_type_func != nullptr) {
        ge::DataType input_ref = ge::DT_FLOAT;
        ge::DataType output_ref = ge::DT_FLOAT;
        auto context_holder = gert::InferDataTypeContextFaker()
                                  .IrInputNum(1)
                                  .NodeIoNum(1, 1)
                                  .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .InputDataTypes({&input_ref})
                                  .OutputDataTypes({&output_ref})
                                  .Build();
        auto context = context_holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(context->GetInputDataType(0), input_ref);
        EXPECT_EQ(context->GetOutputDataType(0), output_ref);
    }
}
