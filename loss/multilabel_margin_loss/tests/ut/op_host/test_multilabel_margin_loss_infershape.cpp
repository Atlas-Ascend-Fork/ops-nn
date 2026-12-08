/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_multilabel_margin_loss_infershape.cpp
 * \brief MultilabelMarginLoss graph infershape UT (faker-based). 覆盖 none/mean/sum × 2D/1D + 动态 shape(-1) + 动态
 * rank(-2)。 y: none+2D->(N); none+1D 或 mean/sum->标量; is_target == x shape。动态 rank 不分 SoC：
 * none->(-1)，mean/sum->标量（对齐基线）。
 */

#include <gtest/gtest.h>
#include <iostream>
#include <string>
#include <utility>
#include <vector>
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_info.h"

using namespace ut_util;
using namespace ge;

namespace {
static std::vector<int64_t> ShapeToVec(const gert::Shape& s)
{
    std::vector<int64_t> v;
    for (size_t i = 0; i < s.GetDimNum(); i++) {
        v.push_back(s.GetDim(i));
    }
    return v;
}

// withReductionAttr=false: 不下发 reduction 属性。
static ge::graphStatus RunInfer(const gert::Shape& x, const std::string& reduction, gert::Shape& y, gert::Shape& isTgt,
                                bool withReductionAttr = true)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("MultilabelMarginLoss");
    EXPECT_NE(opImpl, nullptr);
    if (opImpl == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto fn = opImpl->infer_shape;
    EXPECT_NE(fn, nullptr);
    if (fn == nullptr) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape target = x;
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({const_cast<gert::Shape*>(&x), &target})
                      .OutputShapes({&y, &isTgt})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs(withReductionAttr ?
                                     std::vector<std::pair<std::string, Ops::NN::AnyValue>>{
                                         {"reduction", Ops::NN::AnyValue::CreateFrom<std::string>(reduction)}} :
                                     std::vector<std::pair<std::string, Ops::NN::AnyValue>>{})
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    auto ret = fn(context);
    if (ret == ge::GRAPH_SUCCESS) {
        y = *context->GetOutputShape(0);
        isTgt = *context->GetOutputShape(1);
    }
    return ret;
}
} // namespace

class MultilabelMarginLossInferShapeTest : public testing::Test {};

// 不下发 reduction 属性时 infershape 必须失败, 不得自行假定 "mean"。
TEST_F(MultilabelMarginLossInferShapeTest, reduction_attr_absent_must_fail)
{
    gert::Shape y, isTgt;
    const gert::Shape x{8, 16};
    EXPECT_EQ(RunInfer(x, "mean", y, isTgt, false), ge::GRAPH_FAILED);
}

TEST_F(MultilabelMarginLossInferShapeTest, none_2d_y_eq_n_istarget_eq_x)
{
    gert::Shape x = {4, 8}, y, it;
    ASSERT_EQ(RunInfer(x, "none", y, it), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ShapeToVec(y), (std::vector<int64_t>{4}));
    EXPECT_EQ(ShapeToVec(it), (std::vector<int64_t>{4, 8}));
}

TEST_F(MultilabelMarginLossInferShapeTest, mean_2d_y_scalar)
{
    gert::Shape x = {8, 16}, y, it;
    ASSERT_EQ(RunInfer(x, "mean", y, it), ge::GRAPH_SUCCESS);
    EXPECT_EQ(y.GetDimNum(), 0u); // scalar
    EXPECT_EQ(ShapeToVec(it), (std::vector<int64_t>{8, 16}));
}

TEST_F(MultilabelMarginLossInferShapeTest, none_1d_y_scalar)
{
    gert::Shape x = {16}, y, it;
    ASSERT_EQ(RunInfer(x, "none", y, it), ge::GRAPH_SUCCESS);
    EXPECT_EQ(y.GetDimNum(), 0u);
    EXPECT_EQ(ShapeToVec(it), (std::vector<int64_t>{16}));
}

// 动态 shape(-1):N 未知时 y 的 N 维透传 -1；is_target 随 x。
TEST_F(MultilabelMarginLossInferShapeTest, dynamic_dim_minus1)
{
    gert::Shape x = {-1, 8}, y, it;
    ASSERT_EQ(RunInfer(x, "none", y, it), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ShapeToVec(y), (std::vector<int64_t>{-1}));
    EXPECT_EQ(ShapeToVec(it), (std::vector<int64_t>{-1, 8}));
}

// 动态 rank(-2, UNKNOWN_RANK)：不分 SoC，对齐基线 -2 shape 段——none -> y = (-1)（批维未知），mean / sum -> 标量；
// is_target == x 形状（即 (-2)）。
// 平台 mock：infershape 不查询平台信息，mock 不改变执行路径；保留它是为了在重新引入 SoC 门控时让用例失败。
static void MockSoc(const std::string& soc)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.str_info.short_soc_version = soc;
    optiCompilationInfo.soc_version = soc;
    fe::PlatformInfoManager::Instance().platform_info_map_[soc] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);
}

class MultilabelMarginLossUnknownRankTest : public testing::TestWithParam<std::string> {};

INSTANTIATE_TEST_SUITE_P(Soc, MultilabelMarginLossUnknownRankTest,
                         testing::Values("Ascend950", "Ascend350", "Ascend910B"));

TEST_P(MultilabelMarginLossUnknownRankTest, none_y_minus1)
{
    MockSoc(GetParam());
    gert::Shape x = {-2}, y, it;
    ASSERT_EQ(RunInfer(x, "none", y, it), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ShapeToVec(y), (std::vector<int64_t>{-1}));
    EXPECT_EQ(ShapeToVec(it), (std::vector<int64_t>{-2}));
}

TEST_P(MultilabelMarginLossUnknownRankTest, mean_y_scalar)
{
    MockSoc(GetParam());
    gert::Shape x = {-2}, y, it;
    ASSERT_EQ(RunInfer(x, "mean", y, it), ge::GRAPH_SUCCESS);
    EXPECT_EQ(y.GetDimNum(), 0u);
    EXPECT_EQ(ShapeToVec(it), (std::vector<int64_t>{-2}));
}

TEST_P(MultilabelMarginLossUnknownRankTest, sum_y_scalar)
{
    MockSoc(GetParam());
    gert::Shape x = {-2}, y, it;
    ASSERT_EQ(RunInfer(x, "sum", y, it), ge::GRAPH_SUCCESS);
    EXPECT_EQ(y.GetDimNum(), 0u);
    EXPECT_EQ(ShapeToVec(it), (std::vector<int64_t>{-2}));
}

// 未知秩 + 不下发 reduction：属性读取先于未知秩分支（与基线同序），必须失败（mock 950：修前 950
// 路径不读属性即返回成功）。
TEST_F(MultilabelMarginLossInferShapeTest, unknown_rank_attr_absent_fail)
{
    MockSoc("Ascend950");
    gert::Shape x = {-2}, y, it;
    EXPECT_EQ(RunInfer(x, "mean", y, it, false), ge::GRAPH_FAILED);
}

TEST_F(MultilabelMarginLossInferShapeTest, multilabelmarginloss_infer_datatype)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MultilabelMarginLoss"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MultilabelMarginLoss")->infer_datatype;
    ASSERT_NE(dataTypeFunc, nullptr);
    ge::DataType in0 = ge::DT_FLOAT;
    ge::DataType in1 = ge::DT_INT32;
    ge::DataType expOut0 = ge::DT_FLOAT;
    ge::DataType expOut1 = ge::DT_INT32;
    auto contextHolder = gert::InferDataTypeContextFaker()
                             .NodeIoNum(2, 2)
                             .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputDataTypes({&in0, &in1})
                             .OutputDataTypes({&expOut0, &expOut1})
                             .Build();
    auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_INT32);
}
