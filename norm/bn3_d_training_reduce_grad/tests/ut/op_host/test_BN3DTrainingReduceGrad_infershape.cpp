/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>

#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "log/log.h"
#include "base/context_builder/op_infer_shape_context_builder.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "ut_op_util.h"
#include "../../../op_graph/bn3_d_training_reduce_grad_proto.h"

using namespace std;
using namespace ge;

class BN3DTrainingReduceGradInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "BN3DTrainingReduceGradInfershapeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "BN3DTrainingReduceGradInfershapeTest TearDown" << std::endl; }
};

// ============================================================================
// InferShape — 常规 5D 正例：y.shape = grads.shape
// ============================================================================
TEST_F(BN3DTrainingReduceGradInfershapeTest, y_shape_equals_grads)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("BN3DTrainingReduceGrad"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BN3DTrainingReduceGrad")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape gradsShape = {{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}};
    gert::StorageShape xShape = {{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}};
    gert::StorageShape paramShape = {{3}, {3}};
    gert::StorageShape yShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(7, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes(
                          {&gradsShape, &xShape, &paramShape, &paramShape, &paramShape, &paramShape, &paramShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto* outputDesc = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(outputDesc->GetDimNum(), 5u);
    ASSERT_EQ(outputDesc->GetDim(0), 2);
    ASSERT_EQ(outputDesc->GetDim(1), 3);
    ASSERT_EQ(outputDesc->GetDim(2), 4);
    ASSERT_EQ(outputDesc->GetDim(3), 5);
    ASSERT_EQ(outputDesc->GetDim(4), 6);
}

// ============================================================================
// InferShape — grads 与 x shape 不一致：GRAPH_FAILED
// ============================================================================
TEST_F(BN3DTrainingReduceGradInfershapeTest, grads_x_shape_mismatch)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BN3DTrainingReduceGrad")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape gradsShape = {{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}};
    gert::StorageShape xShape = {{2, 3, 4, 5, 7}, {2, 3, 4, 5, 7}};
    gert::StorageShape paramShape = {{3}, {3}};
    gert::StorageShape yShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(7, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes(
                          {&gradsShape, &xShape, &paramShape, &paramShape, &paramShape, &paramShape, &paramShape})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// ============================================================================
// InferShape — 参数张量长度 != C：GRAPH_FAILED
// ============================================================================
TEST_F(BN3DTrainingReduceGradInfershapeTest, param_len_not_equal_channel)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BN3DTrainingReduceGrad")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape gradsShape = {{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}};
    gert::StorageShape xShape = {{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}};
    gert::StorageShape paramShape = {{4}, {4}}; // C = 3（dim1）或 6（dim4），4 均不匹配
    gert::StorageShape yShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(7, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes(
                          {&gradsShape, &xShape, &paramShape, &paramShape, &paramShape, &paramShape, &paramShape})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// ============================================================================
// InferShape — 通道轴按 origin format 判定（A4 参数长度歧义）
//   NCDHW: C=dim1=3，param_len=6（恰为 dim4）必须拒绝；param_len=3 通过。
//   NDHWC: C=dim4=6，param_len=3（恰为 dim1）必须拒绝；param_len=6 通过。
// ============================================================================
namespace {
void RunParamLenCase(ge::Format format, int64_t paramLen, ge::graphStatus expect)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BN3DTrainingReduceGrad")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape gradsShape = {{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}};
    gert::StorageShape xShape = {{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}};
    gert::StorageShape paramShape = {{paramLen}, {paramLen}};
    gert::StorageShape yShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(7, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes(
                          {&gradsShape, &xShape, &paramShape, &paramShape, &paramShape, &paramShape, &paramShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT, format, format)
                      .NodeInputTd(1, ge::DT_FLOAT, format, format)
                      .Build();
    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), expect);
}
} // namespace

TEST_F(BN3DTrainingReduceGradInfershapeTest, param_len_uses_other_axis_ncdhw_rejected)
{
    RunParamLenCase(ge::FORMAT_NCDHW, 6, ge::GRAPH_FAILED); // dim4 值，非通道轴
}

TEST_F(BN3DTrainingReduceGradInfershapeTest, param_len_uses_other_axis_ndhwc_rejected)
{
    RunParamLenCase(ge::FORMAT_NDHWC, 3, ge::GRAPH_FAILED); // dim1 值，非通道轴
}

TEST_F(BN3DTrainingReduceGradInfershapeTest, param_len_channel_ncdhw_ok)
{
    RunParamLenCase(ge::FORMAT_NCDHW, 3, ge::GRAPH_SUCCESS);
}

TEST_F(BN3DTrainingReduceGradInfershapeTest, param_len_channel_ndhwc_ok)
{
    RunParamLenCase(ge::FORMAT_NDHWC, 6, ge::GRAPH_SUCCESS);
}

// ============================================================================
// InferShape — rank 非法（grads 4D）：GRAPH_FAILED
// ============================================================================
TEST_F(BN3DTrainingReduceGradInfershapeTest, invalid_rank)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BN3DTrainingReduceGrad")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape gradsShape = {{2, 3, 4, 5}, {2, 3, 4, 5}};
    gert::StorageShape xShape = {{2, 3, 4, 5}, {2, 3, 4, 5}};
    gert::StorageShape paramShape = {{3}, {3}};
    gert::StorageShape yShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(7, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes(
                          {&gradsShape, &xShape, &paramShape, &paramShape, &paramShape, &paramShape, &paramShape})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// ============================================================================
// InferShape — 空 tensor（任一维为 0）：GRAPH_FAILED
// ============================================================================
TEST_F(BN3DTrainingReduceGradInfershapeTest, zero_dim_input)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BN3DTrainingReduceGrad")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape gradsShape = {{2, 0, 4, 5, 6}, {2, 0, 4, 5, 6}};
    gert::StorageShape xShape = {{2, 0, 4, 5, 6}, {2, 0, 4, 5, 6}};
    gert::StorageShape paramShape = {{3}, {3}};
    gert::StorageShape yShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(7, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes(
                          {&gradsShape, &xShape, &paramShape, &paramShape, &paramShape, &paramShape, &paramShape})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// ============================================================================
// InferShape — 空 tensor 逐轴枚举（0 依次置于 dim0..dim4）：GRAPH_FAILED
// ============================================================================
TEST_F(BN3DTrainingReduceGradInfershapeTest, zero_dim_each_axis)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BN3DTrainingReduceGrad")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    for (int axis = 0; axis < 5; ++axis) {
        int64_t dims[5] = {2, 3, 4, 5, 6};
        dims[axis] = 0;
        gert::StorageShape gradsShape = {{dims[0], dims[1], dims[2], dims[3], dims[4]},
                                         {dims[0], dims[1], dims[2], dims[3], dims[4]}};
        gert::StorageShape xShape = gradsShape;
        gert::StorageShape paramShape = {{3}, {3}};
        gert::StorageShape yShape = {{}, {}};

        auto holder = gert::InferShapeContextFaker()
                          .NodeIoNum(7, 1)
                          .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                          .InputShapes(
                              {&gradsShape, &xShape, &paramShape, &paramShape, &paramShape, &paramShape, &paramShape})
                          .OutputShapes({&yShape})
                          .Build();

        ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED) << "axis=" << axis;
    }
}

// ============================================================================
// InferShape — 多轴同时为 0（空 tensor 任一维为 0 即拒）：GRAPH_FAILED
// ============================================================================
TEST_F(BN3DTrainingReduceGradInfershapeTest, zero_dim_multi_axis)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BN3DTrainingReduceGrad")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape gradsShape = {{0, 0, 4, 5, 6}, {0, 0, 4, 5, 6}};
    gert::StorageShape xShape = {{0, 0, 4, 5, 6}, {0, 0, 4, 5, 6}};
    gert::StorageShape paramShape = {{3}, {3}};
    gert::StorageShape yShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(7, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes(
                          {&gradsShape, &xShape, &paramShape, &paramShape, &paramShape, &paramShape, &paramShape})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// ============================================================================
// InferShape — 参数张量 (0,)（长度 0 ≠ C）：GRAPH_FAILED
// ============================================================================
TEST_F(BN3DTrainingReduceGradInfershapeTest, param_shape_zero)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BN3DTrainingReduceGrad")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape gradsShape = {{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}};
    gert::StorageShape xShape = {{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}};
    gert::StorageShape paramShape = {{0}, {0}}; // 参数张量为空，长度 0 != C
    gert::StorageShape yShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(7, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes(
                          {&gradsShape, &xShape, &paramShape, &paramShape, &paramShape, &paramShape, &paramShape})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// ============================================================================
// InferShape — 未知秩输入：输出传播 UNKNOWN_RANK
// ============================================================================
TEST_F(BN3DTrainingReduceGradInfershapeTest, unknown_rank_propagate)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BN3DTrainingReduceGrad")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape gradsShape = {{-2}, {-2}}; // UNKNOWN_RANK：dim_num==1 且 dim0==UNKNOWN_DIM_NUM
    gert::StorageShape xShape = {{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}};
    gert::StorageShape paramShape = {{3}, {3}};
    gert::StorageShape yShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(7, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes(
                          {&gradsShape, &xShape, &paramShape, &paramShape, &paramShape, &paramShape, &paramShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto* outputDesc = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(outputDesc->GetDimNum(), 1u);
    ASSERT_EQ(outputDesc->GetDim(0), -2);
}

// ============================================================================
// InferShape — 部分未知维（-1）：输出透传 grads（含-1）
// ============================================================================
TEST_F(BN3DTrainingReduceGradInfershapeTest, partial_unknown_dim_propagate)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BN3DTrainingReduceGrad")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape gradsShape = {{2, 3, -1, 5, 6}, {2, 3, -1, 5, 6}};
    gert::StorageShape xShape = {{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}};
    gert::StorageShape paramShape = {{3}, {3}};
    gert::StorageShape yShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(7, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes(
                          {&gradsShape, &xShape, &paramShape, &paramShape, &paramShape, &paramShape, &paramShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);

    auto* outputDesc = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(outputDesc->GetDimNum(), 5u);
    ASSERT_EQ(outputDesc->GetDim(0), 2);
    ASSERT_EQ(outputDesc->GetDim(2), -1);
}

TEST_F(BN3DTrainingReduceGradInfershapeTest, output_shape_unavailable)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("BN3DTrainingReduceGrad"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BN3DTrainingReduceGrad")->infer_shape;

    gert::Tensor inputTensor;
    gert::OpInferShapeContextBuilder builder;
    builder.OpType("BN3DTrainingReduceGrad").OpName("bn3_d_training_reduce_grad_infershape_output_unavailable");
    builder.IOInstanceNum(std::vector<uint32_t>{1, 1, 1, 1, 1, 1, 1}, std::vector<uint32_t>{0});
    builder.InputTensors(
        {&inputTensor, &inputTensor, &inputTensor, &inputTensor, &inputTensor, &inputTensor, &inputTensor});
    auto holder = builder.Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->GetOutputShape(0), nullptr);

    (void)ErrorManager::GetInstance().GetRawErrorMessages();

    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_FAILED);

    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ1014");
}

// ============================================================================
// Proto — REG_OP 构造与 OperatorFactory creator 注册链覆盖
// ============================================================================
TEST_F(BN3DTrainingReduceGradInfershapeTest, proto_factory_create)
{
    ASSERT_TRUE(ge::OperatorFactory::IsExistOp("BN3DTrainingReduceGrad"));
    ge::Operator factoryOp = ge::OperatorFactory::CreateOperator("bn3d_ut_factory", "BN3DTrainingReduceGrad");
    ASSERT_FALSE(factoryOp.IsEmpty());

    ge::op::BN3DTrainingReduceGrad directOp("bn3d_ut_direct");
    EXPECT_FALSE(directOp.IsEmpty());
}

// ============================================================================
// InferShape — grads 输入 shape 对象不可达（IO 实例为空）：GRAPH_FAILED
// ============================================================================
TEST_F(BN3DTrainingReduceGradInfershapeTest, grads_shape_unavailable)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BN3DTrainingReduceGrad")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::OpInferShapeContextBuilder builder;
    builder.OpType("BN3DTrainingReduceGrad").OpName("bn3d_grads_shape_unavailable");
    builder.IONum(7, 1);
    builder.OutputTensorDesc(0, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW);
    auto holder = builder.Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->GetInputShape(0), nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_FAILED);
}

// ============================================================================
// InferShape — x / 参数输入 shape 槽位不可达：GRAPH_FAILED
// ============================================================================
namespace {
void RunMissingInputShapeCase(int nullSlot)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BN3DTrainingReduceGrad")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape gradsShape = {{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}};
    gert::StorageShape xShape = {{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}};
    gert::StorageShape paramShape = {{3}, {3}};
    gert::StorageShape yShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(7, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes(
                          {&gradsShape, &xShape, &paramShape, &paramShape, &paramShape, &paramShape, &paramShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .Build();
    auto* kernel = holder.GetContext<gert::KernelContext>();
    ASSERT_NE(kernel, nullptr);
    ASSERT_NE(kernel->MutableInput(nullSlot), nullptr);
    kernel->MutableInput(nullSlot)->Set(nullptr, nullptr);

    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->GetInputShape(nullSlot), nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_FAILED);
}
} // namespace

TEST_F(BN3DTrainingReduceGradInfershapeTest, x_shape_unavailable) { RunMissingInputShapeCase(1); }

TEST_F(BN3DTrainingReduceGradInfershapeTest, param_shape_unavailable) { RunMissingInputShapeCase(2); }

// ============================================================================
// InferShape — 参数张量未知秩（UNKNOWN_RANK）：跳过 1D 校验，输出仍推导
// ============================================================================
TEST_F(BN3DTrainingReduceGradInfershapeTest, param_unknown_rank_skipped)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BN3DTrainingReduceGrad")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape gradsShape = {{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}};
    gert::StorageShape xShape = {{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}};
    gert::StorageShape unknownRankParam = {{-2}, {-2}};
    gert::StorageShape yShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(7, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&gradsShape, &xShape, &unknownRankParam, &unknownRankParam, &unknownRankParam,
                                    &unknownRankParam, &unknownRankParam})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto* outputDesc = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_NE(outputDesc, nullptr);
    EXPECT_EQ(outputDesc->GetDimNum(), 5u);
    EXPECT_EQ(outputDesc->GetDim(1), 3);
}

// ============================================================================
// InferShape — 参数长度维为动态维（-1）：跳过数值比较
// ============================================================================
TEST_F(BN3DTrainingReduceGradInfershapeTest, param_unknown_dim_skipped)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BN3DTrainingReduceGrad")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape gradsShape = {{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}};
    gert::StorageShape xShape = {{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}};
    gert::StorageShape dynamicParam = {{-1}, {-1}};
    gert::StorageShape yShape = {{}, {}};

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(7, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&gradsShape, &xShape, &dynamicParam, &dynamicParam, &dynamicParam, &dynamicParam,
                                    &dynamicParam})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
}
