/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#include <iostream>
#include "log/log.h"
#include "ut_op_common.h"
#include "infershape_case_executor.h"
#include "register/op_impl_registry.h"
#include "base/context_builder/op_infer_shape_context_builder.h"
#include "kernel_run_context_facker.h"

using namespace ge;
using namespace gert;

class ScatterNdUpdateInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ScatterNdUpdateInfershape SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ScatterNdUpdateInfershape TearDown" << std::endl; }
};

static void RunScatterNdUpdateCase(const std::vector<std::vector<int64_t>>& inShapes,
                                   const std::vector<ge::DataType>& inDtypes,
                                   const std::vector<std::vector<int64_t>>& expectOut)
{
    std::vector<InfershapeContextPara::TensorDescription> inputs;
    for (size_t i = 0; i < inShapes.size(); i++) {
        gert::StorageShape s;
        for (int64_t d : inShapes[i]) {
            s.MutableOriginShape().AppendDim(d);
            s.MutableStorageShape().AppendDim(d);
        }
        inputs.emplace_back(s, inDtypes[i], ge::FORMAT_ND);
    }
    std::vector<InfershapeContextPara::TensorDescription> outputs;
    for (size_t i = 0; i < expectOut.size(); i++) {
        outputs.emplace_back(gert::StorageShape(), inDtypes[0], ge::FORMAT_ND);
    }
    InfershapeContextPara para("ScatterNdUpdate", inputs, outputs);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOut);
}

// 常规场景
TEST_F(ScatterNdUpdateInfershape, scatter_nd_update_infershape_test_1)
{
    RunScatterNdUpdateCase({{8, 4}, {2, 1}, {2, 4}}, {ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT}, {{8, 4}});
}

// K=8（indices末维==var.rank，元素级更新，GE图模式场景）：infershape仅透传var shape，无rank拦截
TEST_F(ScatterNdUpdateInfershape, scatter_nd_update_infershape_rank8)
{
    RunScatterNdUpdateCase({{2, 3, 2, 4, 3, 2, 3, 2}, {640, 8}, {640}}, {ge::DT_FLOAT16, ge::DT_INT32, ge::DT_FLOAT16},
                           {{2, 3, 2, 4, 3, 2, 3, 2}});
}

// 部分未知shape（-1）场景：输出透传
TEST_F(ScatterNdUpdateInfershape, scatter_nd_update_infershape_partial_unknown)
{
    RunScatterNdUpdateCase({{-1, 4}, {2, 1}, {2, 4}}, {ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT}, {{-1, 4}});
}

// 全未知shape（-1）场景
TEST_F(ScatterNdUpdateInfershape, scatter_nd_update_infershape_all_unknown_dim)
{
    RunScatterNdUpdateCase({{-1, -1}, {-1, 1}, {-1, 4}}, {ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT}, {{-1, -1}});
}

// 未知rank（-2）场景
TEST_F(ScatterNdUpdateInfershape, scatter_nd_update_infershape_unknown_rank)
{
    RunScatterNdUpdateCase({{
                                -2,
                            },
                            {
                                -2,
                            },
                            {
                                -2,
                            }},
                           {ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT},
                           {{
                               -2,
                           }});
}

TEST_F(ScatterNdUpdateInfershape, scatter_nd_update_inferdatatype)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterNdUpdate"), nullptr);
    auto inferDtypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterNdUpdate")->infer_datatype;
    ASSERT_NE(inferDtypeFunc, nullptr);
    ge::DataType varType = ge::DT_FLOAT;
    ge::DataType indicesType = ge::DT_INT32;
    ge::DataType updatesType = ge::DT_FLOAT;
    ge::DataType outputType = ge::DT_UNDEFINED;
    auto holder = gert::InferDataTypeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInputNum(3)
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes({&varType, &indicesType, &updatesType})
                      .OutputDataTypes({&outputType})
                      .Build();
    auto context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferDtypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}

TEST_F(ScatterNdUpdateInfershape, scatter_nd_update_infershape_input_shape_unavailable)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterNdUpdate"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterNdUpdate")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    gert::OpInferShapeContextBuilder builder;
    builder.OpType("ScatterNdUpdate").OpName("scatter_nd_update_input_unavailable");
    builder.IONum(3, 1);
    builder.OutputTensorDesc(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->GetInputShape(0), nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_FAILED);
}

TEST_F(ScatterNdUpdateInfershape, scatter_nd_update_infershape_output_shape_unavailable)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterNdUpdate"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterNdUpdate")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    gert::Tensor inputTensor;
    gert::OpInferShapeContextBuilder builder;
    builder.OpType("ScatterNdUpdate").OpName("scatter_nd_update_output_unavailable");
    builder.IOInstanceNum(std::vector<uint32_t>{1, 1, 1}, std::vector<uint32_t>{0});
    builder.InputTensors({&inputTensor, &inputTensor, &inputTensor});
    auto holder = builder.Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->GetOutputShape(0), nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_FAILED);
}
