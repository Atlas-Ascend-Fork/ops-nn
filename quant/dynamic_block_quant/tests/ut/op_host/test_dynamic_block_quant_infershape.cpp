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
 * \file test_dynamic_block_quant_infershape.cpp
 * \brief
 */
#include <gtest/gtest.h>
#include <vector>
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "log/log.h"
#include "base/err_mgr.h"
#include "../../../op_graph/dynamic_block_quant_proto.h"

using namespace ge;

class DynamicBlockQuantTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "dynamic_block_quant test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "dynamic_block_quant test TearDown" << std::endl; }
};

TEST_F(DynamicBlockQuantTest, dynamic_block_quant_infershape_test_case_1)
{
    ge::op::DynamicBlockQuant quant_op;
    ge::TensorDesc XDesc;
    ge::Shape xShape({128, 128});
    XDesc.SetDataType(ge::DT_FLOAT16);
    XDesc.SetShape(xShape);
    XDesc.SetOriginShape(xShape);
    quant_op.UpdateInputDesc("x", XDesc);

    Runtime2TestParam param{
        {"min_scale", "round_mode", "dst_type", "row_block_size", "col_block_size", "dst_type_max"}};
    EXPECT_EQ(InferShapeTest(quant_op, param), ge::GRAPH_SUCCESS);

    auto output_y_desc = quant_op.GetOutputDesc(0);
    auto output_scale_desc = quant_op.GetOutputDesc(1);
    std::vector<int64_t> expected_y_shape = {128, 128};
    std::vector<int64_t> expected_scale_shape = {128, 1};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_scale_desc.GetShape().GetDims(), expected_scale_shape);
}

TEST_F(DynamicBlockQuantTest, dynamic_block_quant_infershape_test_case_2)
{
    ge::op::DynamicBlockQuant quant_op;
    ge::TensorDesc XDesc;
    ge::Shape xShape({1, 128});
    XDesc.SetDataType(ge::DT_FLOAT16);
    XDesc.SetShape(xShape);
    XDesc.SetOriginShape(xShape);
    quant_op.UpdateInputDesc("x", XDesc);

    Runtime2TestParam param{
        {"min_scale", "round_mode", "dst_type", "row_block_size", "col_block_size", "dst_type_max"}};
    EXPECT_EQ(InferShapeTest(quant_op, param), ge::GRAPH_SUCCESS);

    auto output_y_desc = quant_op.GetOutputDesc(0);
    auto output_scale_desc = quant_op.GetOutputDesc(1);
    std::vector<int64_t> expected_y_shape = {1, 128};
    std::vector<int64_t> expected_scale_shape = {1, 1};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_scale_desc.GetShape().GetDims(), expected_scale_shape);
}

TEST_F(DynamicBlockQuantTest, dynamic_block_quant_infershape_test_case_3)
{
    ge::op::DynamicBlockQuant quant_op;
    ge::TensorDesc XDesc;
    ge::Shape xShape({2, 1, 128});
    XDesc.SetDataType(ge::DT_FLOAT16);
    XDesc.SetShape(xShape);
    XDesc.SetOriginShape(xShape);
    quant_op.UpdateInputDesc("x", XDesc);

    Runtime2TestParam param{
        {"min_scale", "round_mode", "dst_type", "row_block_size", "col_block_size", "dst_type_max"}};
    EXPECT_EQ(InferShapeTest(quant_op, param), ge::GRAPH_SUCCESS);

    auto output_y_desc = quant_op.GetOutputDesc(0);
    auto output_scale_desc = quant_op.GetOutputDesc(1);
    std::vector<int64_t> expected_y_shape = {2, 1, 128};
    std::vector<int64_t> expected_scale_shape = {2, 1, 1};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_scale_desc.GetShape().GetDims(), expected_scale_shape);
}

TEST_F(DynamicBlockQuantTest, dynamic_block_quant_infershape_test_case_4)
{
    ge::op::DynamicBlockQuant quant_op;
    ge::TensorDesc XDesc;
    ge::Shape xShape({2, 1, 256});
    XDesc.SetDataType(ge::DT_FLOAT16);
    XDesc.SetShape(xShape);
    XDesc.SetOriginShape(xShape);
    quant_op.UpdateInputDesc("x", XDesc);

    Runtime2TestParam param{
        {"min_scale", "round_mode", "dst_type", "row_block_size", "col_block_size", "dst_type_max"}};
    EXPECT_EQ(InferShapeTest(quant_op, param), ge::GRAPH_SUCCESS);

    auto output_y_desc = quant_op.GetOutputDesc(0);
    auto output_scale_desc = quant_op.GetOutputDesc(1);
    std::vector<int64_t> expected_y_shape = {2, 1, 256};
    std::vector<int64_t> expected_scale_shape = {2, 1, 2};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_scale_desc.GetShape().GetDims(), expected_scale_shape);
}

TEST_F(DynamicBlockQuantTest, dynamic_block_quant_infershape_fail_test_case)
{
    ge::op::DynamicBlockQuant quant_op;
    ge::TensorDesc XDesc;
    ge::Shape xShape({4, 2, 1, 128});
    XDesc.SetDataType(ge::DT_FLOAT16);
    XDesc.SetShape(xShape);
    XDesc.SetOriginShape(xShape);
    quant_op.UpdateInputDesc("x", XDesc);

    Runtime2TestParam param{
        {"min_scale", "round_mode", "dst_type", "row_block_size", "col_block_size", "dst_type_max"}};
    EXPECT_EQ(InferShapeTest(quant_op, param), ge::GRAPH_FAILED);
}

TEST_F(DynamicBlockQuantTest, dynamic_block_quant_infershape_scale_output_missing_ez9999)
{
    // 输出 shape 容器 scale(索引 1)缺失属框架契约失败, 走 OP_LOGE 自带的 EZ9999 内部错误码,
    // 不占用用户错误码段(EZ1014 注册项缺 Possible Cause/Symptom, 用户无法闭环)。
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("DynamicBlockQuant")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages(); // 清除上一用例残留捕获

    gert::StorageShape xShape = {{128, 128}, {128, 128}};
    gert::StorageShape yShape = {{}, {}};
    // 只声明 1 个输出(y): scale 的输出 shape 容器(索引 1)缺失, 触发框架契约失败分支
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("DynamicBlockQuant")
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputShapes({&xShape})
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_FAILED);

    const auto errors = error_message::GetErrMgrRawErrorMessages();
    ASSERT_FALSE(errors.empty());
    bool hasEz9999 = false;
    for (const auto& e : errors) {
        if (e.error_id != nullptr && std::string(e.error_id.get()) == "EZ9999") {
            hasEz9999 = true;
        }
    }
    EXPECT_TRUE(hasEz9999);
}

TEST_F(DynamicBlockQuantTest, missing_optional_shape_attrs_use_op_def_defaults)
{
    ge::op::DynamicBlockQuant quant_op;
    ge::TensorDesc xDesc;
    ge::Shape xShape({128, 128});
    xDesc.SetDataType(ge::DT_FLOAT16);
    xDesc.SetShape(xShape);
    xDesc.SetOriginShape(xShape);
    quant_op.UpdateInputDesc("x", xDesc);

    Runtime2TestParam param;
    ASSERT_EQ(InferShapeTest(quant_op, param), ge::GRAPH_SUCCESS);
    EXPECT_EQ(quant_op.GetOutputDesc(0).GetShape().GetDims(), (std::vector<int64_t>{128, 128}));
    EXPECT_EQ(quant_op.GetOutputDesc(1).GetShape().GetDims(), (std::vector<int64_t>{128, 1}));
}

TEST_F(DynamicBlockQuantTest, explicit_shape_attrs_are_read_instead_of_defaults)
{
    ge::op::DynamicBlockQuant quant_op;
    ge::TensorDesc xDesc;
    ge::Shape xShape({128, 128});
    xDesc.SetDataType(ge::DT_FLOAT16);
    xDesc.SetShape(xShape);
    xDesc.SetOriginShape(xShape);
    quant_op.UpdateInputDesc("x", xDesc);
    quant_op.SetAttr("row_block_size", static_cast<int64_t>(2));
    quant_op.SetAttr("col_block_size", static_cast<int64_t>(64));

    Runtime2TestParam param{
        {"min_scale", "round_mode", "dst_type", "row_block_size", "col_block_size", "dst_type_max"}};
    ASSERT_EQ(InferShapeTest(quant_op, param), ge::GRAPH_SUCCESS);
    EXPECT_EQ(quant_op.GetOutputDesc(0).GetShape().GetDims(), (std::vector<int64_t>{128, 128}));
    EXPECT_EQ(quant_op.GetOutputDesc(1).GetShape().GetDims(), (std::vector<int64_t>{64, 2}));
}

TEST_F(DynamicBlockQuantTest, missing_optional_dst_type_defaults_in_infer_data_type)
{
    ge::op::DynamicBlockQuant quant_op;
    ge::TensorDesc xDesc;
    ge::Shape xShape({128, 128});
    xDesc.SetDataType(ge::DT_FLOAT16);
    xDesc.SetShape(xShape);
    xDesc.SetOriginShape(xShape);
    quant_op.UpdateInputDesc("x", xDesc);

    Runtime2TestParam param;
    ASSERT_EQ(InferDataTypeTest(quant_op, param), ge::GRAPH_SUCCESS);
    EXPECT_EQ(quant_op.GetOutputDesc(0).GetDataType(), ge::DT_FLOAT8_E5M2);
    EXPECT_EQ(quant_op.GetOutputDesc(1).GetDataType(), ge::DT_FLOAT);
}
