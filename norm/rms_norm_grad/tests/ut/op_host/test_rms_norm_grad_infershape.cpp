/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <gtest/gtest.h>
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "../../../op_graph/rms_norm_grad_proto.h"

class RmsNormGrad : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "RmsNormGrad Proto Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "RmsNormGrad Proto Test TearDown" << std::endl; }
};

TEST_F(RmsNormGrad, RmsNormGrad_infershape_case_0)
{
    ge::op::RmsNormGrad op;

    op.UpdateInputDesc("dy", create_desc({4, 1, 8}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({4, 1, 8}, ge::DT_FLOAT16));
    op.UpdateInputDesc("rstd", create_desc({4}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({8}, ge::DT_FLOAT16));
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);
}

// x rank-9 应在 Host 推理门被拒绝
TEST_F(RmsNormGrad, RmsNormGrad_infershape_err_x_rank9)
{
    ge::op::RmsNormGrad op;
    op.UpdateInputDesc("dy", create_desc({1, 1, 1, 1, 1, 1, 1, 1, 8}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({1, 1, 1, 1, 1, 1, 1, 1, 8}, ge::DT_FLOAT16));
    op.UpdateInputDesc("rstd", create_desc({1}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({8}, ge::DT_FLOAT16));
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_FAILED);
}

// dy 与 x 形状不一致应被拒绝
TEST_F(RmsNormGrad, RmsNormGrad_infershape_err_dy_x_mismatch)
{
    ge::op::RmsNormGrad op;
    op.UpdateInputDesc("dy", create_desc({4, 2, 8}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({4, 1, 8}, ge::DT_FLOAT16));
    op.UpdateInputDesc("rstd", create_desc({4}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({8}, ge::DT_FLOAT16));
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_FAILED);
}

// gamma 后缀与 x 尾维不一致应被拒绝
TEST_F(RmsNormGrad, RmsNormGrad_infershape_err_gamma_suffix_mismatch)
{
    ge::op::RmsNormGrad op;
    op.UpdateInputDesc("dy", create_desc({4, 8}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({4, 8}, ge::DT_FLOAT16));
    op.UpdateInputDesc("rstd", create_desc({4}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({7}, ge::DT_FLOAT16));
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_FAILED);
}

// rstd 元素数与行数不符应被拒绝
TEST_F(RmsNormGrad, RmsNormGrad_infershape_err_rstd_numel_mismatch)
{
    ge::op::RmsNormGrad op;
    op.UpdateInputDesc("dy", create_desc({4, 8}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({4, 8}, ge::DT_FLOAT16));
    op.UpdateInputDesc("rstd", create_desc({3}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({8}, ge::DT_FLOAT16));
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_FAILED);
}

// gamma rank 超过 x rank 应被拒绝
TEST_F(RmsNormGrad, RmsNormGrad_infershape_err_gamma_rank_exceeds_x)
{
    ge::op::RmsNormGrad op;
    op.UpdateInputDesc("dy", create_desc({8}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({8}, ge::DT_FLOAT16));
    op.UpdateInputDesc("rstd", create_desc({1}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({2, 8}, ge::DT_FLOAT16));
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_FAILED);
}

// 动态维（-1）跳过数值比较，仅校验 rank 关系
TEST_F(RmsNormGrad, RmsNormGrad_infershape_dynamic_dims_pass)
{
    ge::op::RmsNormGrad op;
    op.UpdateInputDesc("dy", create_desc({-1, 8}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({-1, 8}, ge::DT_FLOAT16));
    op.UpdateInputDesc("rstd", create_desc({-1}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({8}, ge::DT_FLOAT16));
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);
}

// 8 维恰在上界内应通过（守护 >= 误写）
TEST_F(RmsNormGrad, RmsNormGrad_infershape_eight_dims_pass)
{
    ge::op::RmsNormGrad op;
    op.UpdateInputDesc("dy", create_desc({1, 1, 1, 1, 1, 1, 4, 8}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({1, 1, 1, 1, 1, 1, 4, 8}, ge::DT_FLOAT16));
    op.UpdateInputDesc("rstd", create_desc({4}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({8}, ge::DT_FLOAT16));
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);
}

// rank 0（标量）应被拒绝
TEST_F(RmsNormGrad, RmsNormGrad_infershape_err_rank_zero)
{
    ge::op::RmsNormGrad op;
    op.UpdateInputDesc("dy", create_desc({8}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({}, ge::DT_FLOAT16));
    op.UpdateInputDesc("rstd", create_desc({1}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({8}, ge::DT_FLOAT16));
    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_FAILED);
}

// 引用入参：InputDataTypes 持有调用方局部变量的地址，须超出 Build() 生命周期
static void BuildInferDtypeContext(gert::InferDataTypeContextFaker& faker, ge::DataType& dy, ge::DataType& x,
                                   ge::DataType& rstd, ge::DataType& gamma)
{
    faker.IrInputNum(4)
        .NodeIoNum(4, 2)
        .NodeInputTd(0, dy, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, x, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, rstd, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, gamma, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, dy, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DataType::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .InputDataTypes({&dy, &x, &rstd, &gamma})
        .OutputDataTypes({&dy, &rstd});
}

TEST_F(RmsNormGrad, RmsNormGrad_InferDtype_case_0)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormGrad"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormGrad")->infer_datatype;

    if (data_type_func != nullptr) {
        ge::DataType input_ref = ge::DT_FLOAT16;
        ge::DataType x_ref = ge::DT_FLOAT16;
        ge::DataType rstd_ref = ge::DT_FLOAT;
        ge::DataType gamma_ref = ge::DT_FLOAT16;
        gert::InferDataTypeContextFaker faker;
        BuildInferDtypeContext(faker, input_ref, x_ref, rstd_ref, gamma_ref);
        auto context_holder = faker.Build();
        auto context = context_holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(context->GetInputDataType(0), input_ref);
        EXPECT_EQ(context->GetOutputDataType(0), input_ref);
        EXPECT_EQ(context->GetOutputDataType(1), rstd_ref);
    }
}

// gamma=FLOAT、dy=FLOAT16 合法组合（tiling 同口径）应放行
TEST_F(RmsNormGrad, RmsNormGrad_InferDtype_gamma_float_dy_fp16)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormGrad"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormGrad")->infer_datatype;
    ASSERT_NE(data_type_func, nullptr);
    ge::DataType dy_ref = ge::DT_FLOAT16;
    ge::DataType x_ref = ge::DT_FLOAT16;
    ge::DataType rstd_ref = ge::DT_FLOAT;
    ge::DataType gamma_ref = ge::DT_FLOAT;
    gert::InferDataTypeContextFaker faker;
    BuildInferDtypeContext(faker, dy_ref, x_ref, rstd_ref, gamma_ref);
    auto context_holder = faker.Build();
    auto context = context_holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
}

// gamma=INT32（既非 FLOAT 也异于 dy）应拒绝
TEST_F(RmsNormGrad, RmsNormGrad_InferDtype_err_gamma_int32)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormGrad"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormGrad")->infer_datatype;
    ASSERT_NE(data_type_func, nullptr);
    ge::DataType dy_ref = ge::DT_FLOAT16;
    ge::DataType x_ref = ge::DT_FLOAT16;
    ge::DataType rstd_ref = ge::DT_FLOAT;
    ge::DataType gamma_ref = ge::DT_INT32;
    gert::InferDataTypeContextFaker faker;
    BuildInferDtypeContext(faker, dy_ref, x_ref, rstd_ref, gamma_ref);
    auto context_holder = faker.Build();
    auto context = context_holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(data_type_func(context), ge::GRAPH_FAILED);
}

// 域外 dtype（dy int32）应在 Host 推理门被拒绝
TEST_F(RmsNormGrad, RmsNormGrad_InferDtype_err_dy_out_of_domain)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormGrad"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormGrad")->infer_datatype;
    ASSERT_NE(data_type_func, nullptr);
    ge::DataType dy_ref = ge::DT_INT32;
    ge::DataType x_ref = ge::DT_INT32;
    ge::DataType rstd_ref = ge::DataType::DT_FLOAT;
    ge::DataType gamma_ref = ge::DT_INT32;
    gert::InferDataTypeContextFaker faker;
    BuildInferDtypeContext(faker, dy_ref, x_ref, rstd_ref, gamma_ref);
    auto context_holder = faker.Build();
    auto context = context_holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(data_type_func(context), ge::GRAPH_FAILED);
}

// x 与 dy dtype 不一致应被拒绝
TEST_F(RmsNormGrad, RmsNormGrad_InferDtype_err_x_dy_mismatch)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormGrad"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormGrad")->infer_datatype;
    ASSERT_NE(data_type_func, nullptr);
    ge::DataType dy_ref = ge::DT_FLOAT16;
    ge::DataType x_ref = ge::DT_FLOAT;
    ge::DataType rstd_ref = ge::DT_FLOAT;
    ge::DataType gamma_ref = ge::DT_FLOAT16;
    gert::InferDataTypeContextFaker faker;
    BuildInferDtypeContext(faker, dy_ref, x_ref, rstd_ref, gamma_ref);
    auto context_holder = faker.Build();
    auto context = context_holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(data_type_func(context), ge::GRAPH_FAILED);
}

// rstd 非 FLOAT 应被拒绝
TEST_F(RmsNormGrad, RmsNormGrad_InferDtype_err_rstd_not_float)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormGrad"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormGrad")->infer_datatype;
    ASSERT_NE(data_type_func, nullptr);
    ge::DataType dy_ref = ge::DT_FLOAT16;
    ge::DataType x_ref = ge::DT_FLOAT16;
    ge::DataType rstd_ref = ge::DT_FLOAT16;
    ge::DataType gamma_ref = ge::DT_FLOAT16;
    gert::InferDataTypeContextFaker faker;
    BuildInferDtypeContext(faker, dy_ref, x_ref, rstd_ref, gamma_ref);
    auto context_holder = faker.Build();
    auto context = context_holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(data_type_func(context), ge::GRAPH_FAILED);
}
