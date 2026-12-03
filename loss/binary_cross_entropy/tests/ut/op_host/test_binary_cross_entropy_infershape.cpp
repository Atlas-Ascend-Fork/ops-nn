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
#include "infershape_test_util.h"
#include "platform/platform_info.h"

class binary_cross_entropy : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "binary_cross_entropy Proto Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "binary_cross_entropy Proto Test TearDown" << std::endl; }
};

TEST_F(binary_cross_entropy, binary_cross_entropy_infershape_diff_test)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BinaryCrossEntropy")->infer_shape;
    gert::StorageShape xShape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape yShape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape weightShape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape outputShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&xShape, &yShape, &weightShape})
                      .OutputShapes({&outputShape})
                      .NodeAttrs({{"reduction", Ops::NN::AnyValue::CreateFrom<string>("mean")}})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto outputDesc = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    gert::Shape expectedOutputShape = {};
    ASSERT_EQ(Ops::Base::ToString(*outputDesc), Ops::Base::ToString(expectedOutputShape));
}

// 负向：reduction != "none" 时输出实例数置 0，GetOutputShape(0) 返回空指针须报错
TEST_F(binary_cross_entropy, binary_cross_entropy_infershape_mean_with_null_output_failed)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BinaryCrossEntropy")->infer_shape;
    gert::StorageShape xShape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape yShape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape weightShape = {{16, 8, 375}, {16, 8, 375}};

    auto holder = gert::InferShapeContextFaker()
                      .IrInstanceNum({1, 1, 1}, {0})
                      .InputShapes({&xShape, &yShape, &weightShape})
                      .NodeAttrs({{"reduction", Ops::NN::AnyValue::CreateFrom<string>("mean")}})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    gert::InferShapeContext* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(context->GetOutputShape(0), nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_FAILED);
}

TEST_F(binary_cross_entropy, binary_cross_entropy_infershape_diff_test_none)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optiCompilationInfo;
    platformInfo.soc_info.ai_core_cnt = 64;
    platformInfo.str_info.short_soc_version = "Ascend950";
    optiCompilationInfo.soc_version = "Ascend950";
    fe::PlatformInfoManager::Instance().platform_info_map_["Ascend950"] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optiCompilationInfo);

    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BinaryCrossEntropy")->infer_shape;
    gert::StorageShape xShape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape yShape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape weightShape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape outputShape = {};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&xShape, &yShape, &weightShape})
                      .OutputShapes({&outputShape})
                      .NodeAttrs({{"reduction", Ops::NN::AnyValue::CreateFrom<string>("none")}})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto outputDesc = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    gert::Shape expectedOutputShape = {16, 8, 375};
    ASSERT_EQ(Ops::Base::ToString(*outputDesc), Ops::Base::ToString(expectedOutputShape));
}

static void DoBceInferDataTypeCase(ge::DataType xDtype, ge::DataType yDtype, ge::DataType weightDtype, bool hasWeight,
                                   ge::graphStatus expectedStatus)
{
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BinaryCrossEntropy")->infer_datatype;
    ASSERT_NE(dataTypeFunc, nullptr);
    ge::DataType outputDtype = xDtype;

    auto holder = gert::InferDataTypeContextFaker()
                      .IrInputNum(hasWeight ? 3 : 2)
                      .NodeIoNum(hasWeight ? 3 : 2, 1)
                      .NodeInputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, yDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, outputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes(hasWeight ? std::vector<void*>{&xDtype, &yDtype, &weightDtype} :
                                                  std::vector<void*>{&xDtype, &yDtype})
                      .OutputDataTypes({&outputDtype})
                      .Build();
    gert::InferDataTypeContext* context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(dataTypeFunc(context), expectedStatus);
}

// 正向：x/y/weight dtype 一致，输出 dtype 传播 x
TEST_F(binary_cross_entropy, binary_cross_entropy_inferdatatype_consistent_success)
{
    DoBceInferDataTypeCase(ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, true, ge::GRAPH_SUCCESS);
}

// 正向：weight 未连接（IrInputNum=2）时跳过 weight 校验
TEST_F(binary_cross_entropy, binary_cross_entropy_inferdatatype_no_weight_success)
{
    DoBceInferDataTypeCase(ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, false, ge::GRAPH_SUCCESS);
}

// 负向：x 与 y dtype 不一致应被 InferDataType 拒绝（GE 图路径入口）
TEST_F(binary_cross_entropy, binary_cross_entropy_inferdatatype_mismatch_x_y)
{
    DoBceInferDataTypeCase(ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, false, ge::GRAPH_FAILED);
}

// 负向：weight dtype 与 x 不一致应被 InferDataType 拒绝
TEST_F(binary_cross_entropy, binary_cross_entropy_inferdatatype_mismatch_weight)
{
    DoBceInferDataTypeCase(ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, true, ge::GRAPH_FAILED);
}
