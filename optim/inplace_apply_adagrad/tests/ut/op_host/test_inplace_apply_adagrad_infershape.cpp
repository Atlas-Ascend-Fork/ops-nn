/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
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
#include "array_ops.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "../../../../../tests/ut/common/any_value.h"
// op_host UT 二进制不链接 op_graph 模块, InferDataType 的注册位于
// op_graph/inplace_apply_adagrad_graph_infer.cpp; 在此处引入源文件以使
// GetOpImpl("InplaceApplyAdagrad")->infer_datatype 在 UT 中可用
// (生产交付中 infershape/graph_infer/optiling 以多注册器方式合并同一 op 类型, 语义一致)。
#include "../../../op_graph/inplace_apply_adagrad_graph_infer.cpp"

class InplaceApplyAdagradTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "InplaceApplyAdagrad SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "InplaceApplyAdagrad TearDown" << std::endl; }
};

static void RunInferShapeCase(gert::StorageShape& var, gert::StorageShape& lr, ge::DataType dtype,
                              const gert::Shape& expectedShape)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("InplaceApplyAdagrad")->infer_shape;
    gert::StorageShape varShape = {{}, {}};
    gert::StorageShape accumShape = {{}, {}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({4, 1})
                      .InputShapes({&var, &var, &lr, &var})
                      .OutputShapes({&varShape, &accumShape})
                      .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"update_slots", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto context = holder.GetContext<gert::InferShapeContext>();
    auto output_desc = context->GetOutputShape(0);
    auto accum_desc = context->GetOutputShape(1);
    ASSERT_EQ(Ops::Base::ToString(*output_desc), Ops::Base::ToString(expectedShape));
    ASSERT_EQ(Ops::Base::ToString(*accum_desc), Ops::Base::ToString(expectedShape));
}

TEST_F(InplaceApplyAdagradTest, inplace_apply_adagrad_infer_shape_fp16_1d)
{
    gert::StorageShape var = {{64}, {-1}};
    gert::StorageShape lr = {{1}, {-1}};
    gert::Shape expectedOutputShape = {64};
    RunInferShapeCase(var, lr, ge::DT_FLOAT16, expectedOutputShape);
}

TEST_F(InplaceApplyAdagradTest, inplace_apply_adagrad_infer_shape_bf16_2d)
{
    gert::StorageShape var = {{8, 16}, {-1, -1}};
    gert::StorageShape lr = {{1}, {-1}};
    gert::Shape expectedOutputShape = {8, 16};
    RunInferShapeCase(var, lr, ge::DT_BF16, expectedOutputShape);
}

TEST_F(InplaceApplyAdagradTest, inplace_apply_adagrad_infer_shape_scalar)
{
    gert::StorageShape var = {{}, {}};
    gert::StorageShape lr = {{}, {}};
    gert::Shape expectedOutputShape = {};
    RunInferShapeCase(var, lr, ge::DT_FLOAT, expectedOutputShape);
}

TEST_F(InplaceApplyAdagradTest, inplace_apply_adagrad_infer_shape_unknown_rank)
{
    gert::StorageShape var = {{-2}, {-2}};
    gert::StorageShape lr = {{1}, {-1}};
    gert::Shape expectedOutputShape = {-2};
    RunInferShapeCase(var, lr, ge::DT_FLOAT, expectedOutputShape);
}

namespace {
// 构建 InferShape 上下文: inputs/outputs 为全部 IO 的 shape 指针(数量决定节点 IO 数), dtype 统一为参数 dtype。
static gert::KernelRunContextHolder MakeHolder(const std::vector<gert::Shape*>& inputs,
                                               const std::vector<gert::Shape*>& outputs, ge::DataType dtype)
{
    gert::InferShapeContextFaker faker;
    faker.NodeIoNum(inputs.size(), outputs.size()).InputShapes(inputs).OutputShapes(outputs);
    for (size_t i = 0; i < inputs.size(); ++i) {
        faker.NodeInputTd(i, dtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
        faker.NodeOutputTd(i, dtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    return faker.Build();
}

static ge::graphStatus RunInferShape(const std::vector<gert::Shape*>& inputs, const std::vector<gert::Shape*>& outputs)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("InplaceApplyAdagrad")->infer_shape;
    auto holder = MakeHolder(inputs, outputs, ge::DT_FLOAT);
    return inferShapeFunc(holder.GetContext<gert::InferShapeContext>());
}

// 标准合法输入: var 为 varShape, accum/grad 与 var 同 shape, lr 为 lrShape。
static std::vector<gert::Shape*> StandardInputs(gert::Shape* varShape, gert::Shape* lrShape,
                                                gert::Shape* overrideShape = nullptr, size_t overrideIndex = 0)
{
    std::vector<gert::Shape*> inputs = {varShape, varShape, lrShape, varShape};
    if (overrideShape != nullptr && overrideIndex < inputs.size()) {
        inputs[overrideIndex] = overrideShape;
    }
    return inputs;
}
} // namespace

TEST_F(InplaceApplyAdagradTest, infer_shape_missing_grad_reject)
{
    gert::Shape varShape = {128};
    gert::Shape lrShape = {1};
    gert::Shape outVar = {};
    gert::Shape outAccum = {};
    // 仅 3 个输入: grad 缺失, GetInputShape(3) 返回空指针
    EXPECT_EQ(RunInferShape({&varShape, &varShape, &lrShape}, {&outVar, &outAccum}), ge::GRAPH_FAILED);
}

TEST_F(InplaceApplyAdagradTest, infer_shape_missing_lr_grad_reject)
{
    gert::Shape varShape = {128};
    gert::Shape outVar = {};
    gert::Shape outAccum = {};
    // 仅 2 个输入: lr/grad 缺失
    EXPECT_EQ(RunInferShape({&varShape, &varShape}, {&outVar, &outAccum}), ge::GRAPH_FAILED);
}

TEST_F(InplaceApplyAdagradTest, infer_shape_missing_output_reject)
{
    gert::Shape varShape = {128};
    gert::Shape lrShape = {1};
    gert::Shape outVar = {};
    // 仅 1 个输出: accum 输出缺失
    EXPECT_EQ(RunInferShape(StandardInputs(&varShape, &lrShape), {&outVar}), ge::GRAPH_FAILED);
}

TEST_F(InplaceApplyAdagradTest, infer_shape_accum_mismatch_reject)
{
    gert::Shape varShape = {128};
    gert::Shape wrongShape = {128, 2};
    gert::Shape lrShape = {1};
    gert::Shape outVar = {};
    gert::Shape outAccum = {};
    EXPECT_EQ(RunInferShape(StandardInputs(&varShape, &lrShape, &wrongShape, 1), {&outVar, &outAccum}),
              ge::GRAPH_FAILED);
}

TEST_F(InplaceApplyAdagradTest, infer_shape_grad_mismatch_reject)
{
    gert::Shape varShape = {128};
    gert::Shape wrongShape = {256};
    gert::Shape lrShape = {1};
    gert::Shape outVar = {};
    gert::Shape outAccum = {};
    EXPECT_EQ(RunInferShape(StandardInputs(&varShape, &lrShape, &wrongShape, 3), {&outVar, &outAccum}),
              ge::GRAPH_FAILED);
}

TEST_F(InplaceApplyAdagradTest, infer_shape_dynamic_dim_accepted)
{
    // 任一侧含未知维(-1/-2)时图构造期不做关系判定, 留给 tiling 校验
    gert::Shape varShape = {128, -1};
    gert::Shape peerShape = {128, 2};
    gert::Shape lrShape = {1};
    gert::Shape outVar = {};
    gert::Shape outAccum = {};
    EXPECT_EQ(RunInferShape(StandardInputs(&varShape, &lrShape, &peerShape, 1), {&outVar, &outAccum}),
              ge::GRAPH_SUCCESS);
    gert::Shape unknownRankVar = {-2};
    gert::Shape unknownRankPeer = {-2};
    EXPECT_EQ(RunInferShape(StandardInputs(&unknownRankVar, &lrShape, &unknownRankPeer, 3), {&outVar, &outAccum}),
              ge::GRAPH_SUCCESS);
}

TEST_F(InplaceApplyAdagradTest, infer_shape_lr_non_scalar_reject)
{
    gert::Shape varShape = {128};
    gert::Shape lrShape = {1};
    gert::Shape wrongLr = {2};
    gert::Shape wrongLrRank2 = {1, 1};
    gert::Shape outVar = {};
    gert::Shape outAccum = {};
    EXPECT_EQ(RunInferShape(StandardInputs(&varShape, &lrShape, &wrongLr, 2), {&outVar, &outAccum}), ge::GRAPH_FAILED);
    EXPECT_EQ(RunInferShape(StandardInputs(&varShape, &lrShape, &wrongLrRank2, 2), {&outVar, &outAccum}),
              ge::GRAPH_FAILED);
}

TEST_F(InplaceApplyAdagradTest, infer_shape_lr_rank0_and_one_element_accepted)
{
    gert::Shape varShape = {128};
    gert::Shape lrRank0 = {};
    gert::Shape lrOneElement = {1};
    gert::Shape lrUnknownDim = {-1};
    gert::Shape outVar = {};
    gert::Shape outAccum = {};
    EXPECT_EQ(RunInferShape(StandardInputs(&varShape, &lrRank0), {&outVar, &outAccum}), ge::GRAPH_SUCCESS);
    EXPECT_EQ(RunInferShape(StandardInputs(&varShape, &lrOneElement), {&outVar, &outAccum}), ge::GRAPH_SUCCESS);
    EXPECT_EQ(RunInferShape(StandardInputs(&varShape, &lrUnknownDim), {&outVar, &outAccum}), ge::GRAPH_SUCCESS);
}

TEST_F(InplaceApplyAdagradTest, infer_shape_rank9_reject)
{
    gert::Shape varRank9 = {2, 3, 4, 5, 6, 7, 8, 9, 10};
    gert::Shape lrShape = {1};
    gert::Shape outVar = {};
    gert::Shape outAccum = {};
    // FORMAT_ND 公开契约 rank 0..8, rank-9 在 Host 推理阶段拒绝
    EXPECT_EQ(RunInferShape(StandardInputs(&varRank9, &lrShape), {&outVar, &outAccum}), ge::GRAPH_FAILED);
    gert::Shape peerRank9 = {2, 3, 4, 5, 6, 7, 8, 9, 10};
    gert::Shape varRank1 = {128};
    EXPECT_EQ(RunInferShape(StandardInputs(&varRank1, &lrShape, &peerRank9, 1), {&outVar, &outAccum}),
              ge::GRAPH_FAILED);
    EXPECT_EQ(RunInferShape(StandardInputs(&varRank1, &lrShape, &peerRank9, 3), {&outVar, &outAccum}),
              ge::GRAPH_FAILED);
}

TEST_F(InplaceApplyAdagradTest, infer_shape_rank8_accepted)
{
    gert::Shape varRank8 = {2, 3, 4, 5, 6, 7, 8, 9};
    gert::Shape lrShape = {1};
    gert::Shape outVar = {};
    gert::Shape outAccum = {};
    EXPECT_EQ(RunInferShape(StandardInputs(&varRank8, &lrShape), {&outVar, &outAccum}), ge::GRAPH_SUCCESS);
}

namespace {
static gert::KernelRunContextHolder MakeDataTypeHolder(const std::vector<ge::DataType>& inputs,
                                                       std::vector<ge::DataType>& outputs)
{
    std::vector<ge::DataType> inputTypes = inputs;
    std::vector<void*> inputPtrs;
    std::vector<void*> outputPtrs;
    for (auto& dtype : inputTypes) {
        inputPtrs.push_back(&dtype);
    }
    for (auto& dtype : outputs) {
        outputPtrs.push_back(&dtype);
    }
    gert::InferDataTypeContextFaker faker;
    faker.NodeIoNum(inputTypes.size(), outputs.size()).InputDataTypes(inputPtrs).OutputDataTypes(outputPtrs);
    for (size_t i = 0; i < inputTypes.size(); ++i) {
        faker.NodeInputTd(i, inputTypes[i], ge::FORMAT_ND, ge::FORMAT_ND);
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
        faker.NodeOutputTd(i, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    return faker.Build();
}

static ge::graphStatus RunInferDataType(ge::DataType varDtype, ge::DataType overrideDtype = ge::DT_UNDEFINED,
                                        size_t overrideIndex = 0)
{
    std::vector<ge::DataType> inputs(4, varDtype);
    if (overrideDtype != ge::DT_UNDEFINED && overrideIndex < inputs.size()) {
        inputs[overrideIndex] = overrideDtype;
    }
    std::vector<ge::DataType> outputs = {ge::DT_UNDEFINED, ge::DT_UNDEFINED};
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("InplaceApplyAdagrad")->infer_datatype;
    auto holder = MakeDataTypeHolder(inputs, outputs);
    return dataTypeFunc(holder.GetContext<gert::InferDataTypeContext>());
}
} // namespace

TEST_F(InplaceApplyAdagradTest, infer_data_type_supported_dtype_accepted)
{
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        std::vector<ge::DataType> inputs(4, dtype);
        std::vector<ge::DataType> outputs = {ge::DT_UNDEFINED, ge::DT_UNDEFINED};
        auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("InplaceApplyAdagrad")->infer_datatype;
        auto holder = MakeDataTypeHolder(inputs, outputs);
        auto context = holder.GetContext<gert::InferDataTypeContext>();
        ASSERT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS) << "dtype " << dtype;
        EXPECT_EQ(context->GetOutputDataType(0), dtype);
        EXPECT_EQ(context->GetOutputDataType(1), dtype);
    }
}

TEST_F(InplaceApplyAdagradTest, infer_data_type_unsupported_dtype_reject)
{
    // 四输入同为域外 dtype 时, 仅做等值检查会误放行, 必须校验合法域 {float16, bfloat16, float32}
    for (auto dtype : {ge::DT_BOOL, ge::DT_DOUBLE, ge::DT_COMPLEX128}) {
        EXPECT_EQ(RunInferDataType(dtype), ge::GRAPH_FAILED) << "dtype " << dtype;
    }
}

TEST_F(InplaceApplyAdagradTest, infer_data_type_mismatch_reject)
{
    for (size_t i = 1; i < 4; ++i) {
        EXPECT_EQ(RunInferDataType(ge::DT_FLOAT, ge::DT_FLOAT16, i), ge::GRAPH_FAILED) << "input index " << i;
    }
}
