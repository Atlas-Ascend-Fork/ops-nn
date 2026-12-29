/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h> // NOLINT
#include <array>
#include <iostream>
#include <vector>
#include "infershape_test_util.h"         // NOLINT
#include "infer_datatype_context_faker.h" // NOLINT
#include "ut_op_common.h"
#include "../../../op_graph/apply_adam_w_v2_proto.h"

class ApplyAdamWV2 : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ApplyAdamWV2 SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ApplyAdamWV2 TearDown" << std::endl; }
};

TEST_F(ApplyAdamWV2, ApplyAdamWV2_infershape_case_0)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyAdamWV2"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyAdamWV2")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    gert::StorageShape varShape = {{96, 256}, {96, 256}};
    gert::StorageShape mShape = {{96, 256}, {96, 256}};
    gert::StorageShape vShape = {{96, 256}, {96, 256}};
    gert::StorageShape gradShape = {{96, 256}, {96, 256}};
    gert::StorageShape stepShape = {{1}, {1}};
    gert::StorageShape max_grad_normShape = {{96, 256}, {96, 256}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(6, 4)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1})
                      .InputShapes({&varShape, &mShape, &vShape, &gradShape, &stepShape, &max_grad_normShape})
                      .OutputShapes({&varShape, &mShape, &vShape, &max_grad_normShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}

// 推形阶段仅校验必选输入存在性，shape 合法性交由 tiling 阶段基于具体 shape 校验
static ge::graphStatus RunInferShape(const std::array<gert::StorageShape*, 6>& shapes)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyAdamWV2")->infer_shape;
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(6, 4)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1})
                      .InputShapes({shapes[0], shapes[1], shapes[2], shapes[3], shapes[4], shapes[5]})
                      .OutputShapes({shapes[0], shapes[1], shapes[2], shapes[5]})
                      .Build();
    return inferShapeFunc(holder.GetContext<gert::InferShapeContext>());
}

// var 首维为动态维（-1）、其余输入为具体 shape 时，推形阶段不应返回 GRAPH_FAILED
TEST_F(ApplyAdamWV2, infershape_pass_dynamic_shape)
{
    gert::StorageShape varShape = {{-1, 256}, {-1, 256}};
    gert::StorageShape mShape = {{48, 256}, {48, 256}};
    gert::StorageShape vShape = {{48, 256}, {48, 256}};
    gert::StorageShape gradShape = {{48, 256}, {48, 256}};
    gert::StorageShape stepShape = {{1}, {1}};
    gert::StorageShape mgnShape = {{-1, 256}, {-1, 256}};
    EXPECT_EQ(RunInferShape({&varShape, &mShape, &vShape, &gradShape, &stepShape, &mgnShape}), ge::GRAPH_SUCCESS);
}

// 输入为动态 rank（-2）时，推形阶段不应返回 GRAPH_FAILED
TEST_F(ApplyAdamWV2, infershape_pass_dynamic_rank)
{
    gert::StorageShape varShape = {{-2}, {-2}};
    gert::StorageShape mShape = {{-2}, {-2}};
    gert::StorageShape vShape = {{48, 256}, {48, 256}};
    gert::StorageShape gradShape = {{-2}, {-2}};
    gert::StorageShape stepShape = {{1}, {1}};
    gert::StorageShape mgnShape = {{-2}, {-2}};
    EXPECT_EQ(RunInferShape({&varShape, &mShape, &vShape, &gradShape, &stepShape, &mgnShape}), ge::GRAPH_SUCCESS);
}

// step 长度未知（-1）或为动态 rank（-2）时，推形阶段不应返回 GRAPH_FAILED
TEST_F(ApplyAdamWV2, infershape_pass_dynamic_step)
{
    gert::StorageShape varShape = {{96, 256}, {96, 256}};
    gert::StorageShape mShape = {{96, 256}, {96, 256}};
    gert::StorageShape vShape = {{96, 256}, {96, 256}};
    gert::StorageShape gradShape = {{96, 256}, {96, 256}};
    gert::StorageShape mgnShape = {{96, 256}, {96, 256}};
    gert::StorageShape stepShapeUnknownDim = {{-1}, {-1}};
    EXPECT_EQ(RunInferShape({&varShape, &mShape, &vShape, &gradShape, &stepShapeUnknownDim, &mgnShape}),
              ge::GRAPH_SUCCESS);
    gert::StorageShape stepShapeUnknownRank = {{-2}, {-2}};
    EXPECT_EQ(RunInferShape({&varShape, &mShape, &vShape, &gradShape, &stepShapeUnknownRank, &mgnShape}),
              ge::GRAPH_SUCCESS);
}

// m/v/grad/max_grad_norm 与 var 不同形、step 非单元素时，推形阶段放行，由 tiling 阶段拒绝
TEST_F(ApplyAdamWV2, infershape_pass_shape_mismatch_deferred_to_tiling)
{
    gert::StorageShape varShape = {{96, 256}, {96, 256}};
    gert::StorageShape mShape = {{96, 256}, {96, 256}};
    gert::StorageShape vShape = {{96, 256}, {96, 256}};
    gert::StorageShape gradShape = {{97, 256}, {97, 256}};
    gert::StorageShape stepShape = {{2}, {2}};
    gert::StorageShape mgnShape = {{97, 256}, {97, 256}};
    EXPECT_EQ(RunInferShape({&varShape, &mShape, &vShape, &gradShape, &stepShape, &mgnShape}), ge::GRAPH_SUCCESS);
}

// SEQ23: 必选输入 shape 为空（GetInputShape 返回空指针）时应返回 GRAPH_FAILED
TEST_F(ApplyAdamWV2, infershape_reject_null_input_shape)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyAdamWV2");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_shape, nullptr);
    gert::StorageShape varShape = {{96, 256}, {96, 256}};
    gert::StorageShape vShape = {{96, 256}, {96, 256}};
    gert::StorageShape gradShape = {{96, 256}, {96, 256}};
    gert::StorageShape stepShape = {{1}, {1}};
    gert::StorageShape mgnShape = {{96, 256}, {96, 256}};

    // 输入1(m) 缺失：faker 会为 InputShapes 的 nullptr 槽位补默认 shape，需在 Build 后清空实际输入槽位
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(6, 4)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1})
                      .InputShapes({&varShape, nullptr, &vShape, &gradShape, &stepShape, &mgnShape})
                      .OutputShapes({&varShape, &vShape, &gradShape, &mgnShape})
                      .Build();
    gert::InferShapeContext* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    auto kernelContext = holder.GetContext<gert::KernelContext>();
    ASSERT_NE(kernelContext->MutableInput(1), nullptr);
    kernelContext->MutableInput(1)->Set(nullptr, nullptr);
    ASSERT_EQ(context->GetInputShape(1), nullptr);

    EXPECT_EQ(opImpl->infer_shape(context), ge::GRAPH_FAILED);
}

// SEQ23: m/v/grad 与 var dtype 一致时 InferDataType 应返回 GRAPH_SUCCESS
TEST_F(ApplyAdamWV2, inferdatatype_pass_consistent_dtype)
{
    auto inferDataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyAdamWV2")->infer_datatype;
    ASSERT_NE(inferDataTypeFunc, nullptr);

    ge::DataType varDtype = ge::DT_FLOAT;
    ge::DataType stepDtype = ge::DT_INT64;
    ge::DataType outputDtype = ge::DT_UNDEFINED;
    auto holder = gert::InferDataTypeContextFaker()
                      .NodeIoNum(6, 4)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1})
                      .NodeInputTd(0, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, stepDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes({&varDtype, &varDtype, &varDtype, &varDtype, &stepDtype, &varDtype})
                      .OutputDataTypes({&outputDtype, &outputDtype, &outputDtype, &outputDtype})
                      .Build();

    gert::InferDataTypeContext* context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferDataTypeFunc(context), ge::GRAPH_SUCCESS);
}

// SEQ23: m 或 v 的 dtype 与 var 不一致时 InferDataType 应返回 GRAPH_FAILED
static void RunInferDataTypeMismatchCase(size_t mismatchInputIdx)
{
    auto inferDataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ApplyAdamWV2")->infer_datatype;
    ASSERT_NE(inferDataTypeFunc, nullptr);

    std::array<ge::DataType, 6> inputDtypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                                               ge::DT_FLOAT, ge::DT_INT64, ge::DT_FLOAT};
    inputDtypes[mismatchInputIdx] = ge::DT_FLOAT16;
    ge::DataType outputDtype = ge::DT_UNDEFINED;
    auto holder = gert::InferDataTypeContextFaker()
                      .NodeIoNum(6, 4)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1})
                      .NodeInputTd(0, inputDtypes[0], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, inputDtypes[1], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, inputDtypes[2], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, inputDtypes[3], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, inputDtypes[4], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, inputDtypes[5], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputDataTypes({&inputDtypes[0], &inputDtypes[1], &inputDtypes[2], &inputDtypes[3],
                                       &inputDtypes[4], &inputDtypes[5]})
                      .OutputDataTypes({&outputDtype, &outputDtype, &outputDtype, &outputDtype})
                      .Build();

    gert::InferDataTypeContext* context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(inferDataTypeFunc(context), ge::GRAPH_FAILED);
}

TEST_F(ApplyAdamWV2, inferdatatype_reject_dtype_mismatch)
{
    RunInferDataTypeMismatchCase(1); // m 与 var dtype 不一致
    RunInferDataTypeMismatchCase(2); // v 与 var dtype 不一致
}
