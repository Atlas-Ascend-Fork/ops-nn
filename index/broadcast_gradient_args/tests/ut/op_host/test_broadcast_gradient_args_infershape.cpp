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
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include <iostream>
#include <memory>
#include <vector>
#include "exe_graph/runtime/storage_shape.h"
#include "infershape_test_util.h"
#include "kernel_run_context_facker.h"
#include "ut_op_common.h"
#include "log/log.h"
#include "../../../op_graph/broadcast_gradient_args_proto.h"

using namespace ge;

class BroadcastGradientArgsOpUT : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "BroadcastGradientArgs Proto Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "BroadcastGradientArgs Proto Test TearDown" << std::endl; }
};

namespace {
template <typename T>
gert::Tensor* CreateConstTensor(const gert::Shape& shape, const std::vector<T>& data, ge::DataType dataType,
                                std::unique_ptr<uint8_t[]>& tensorHolder)
{
    size_t totalSize = 0;
    tensorHolder = gert::Tensor::CreateFollowing(static_cast<int64_t>(data.size()), dataType, totalSize);
    auto tensor = reinterpret_cast<gert::Tensor*>(tensorHolder.get());
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        auto dim = shape.GetDim(i);
        tensor->MutableStorageShape().AppendDim(dim);
        tensor->MutableOriginShape().AppendDim(dim);
    }
    tensor->SetOriginFormat(ge::FORMAT_ND);
    tensor->SetStorageFormat(ge::FORMAT_ND);
    (void)memcpy_s(tensor->GetData<uint8_t>(), totalSize - sizeof(gert::Tensor), data.data(), data.size() * sizeof(T));
    return tensor;
}

gert::InferShapeContext* BuildContext(const gert::Shape& x1Shape, const std::vector<int32_t>& x1Data,
                                      const gert::Shape& x2Shape, const std::vector<int32_t>& x2Data,
                                      std::unique_ptr<uint8_t[]>& x1TensorHolder,
                                      std::unique_ptr<uint8_t[]>& x2TensorHolder, gert::KernelRunContextHolder& holder)
{
    auto x1Tensor = CreateConstTensor(x1Shape, x1Data, ge::DT_INT32, x1TensorHolder);
    auto x2Tensor = CreateConstTensor(x2Shape, x2Data, ge::DT_INT32, x2TensorHolder);
    auto x1OutputShape = gert::Shape{};
    auto x2OutputShape = gert::Shape{};

    holder = gert::InferShapeContextFaker()
                 .SetOpType("BroadcastGradientArgs")
                 .NodeIoNum(2, 2)
                 .IrInstanceNum({1, 1})
                 .InputShapes(std::vector<void*>{static_cast<void*>(x1Tensor), static_cast<void*>(x2Tensor)})
                 .OutputShapes({&x1OutputShape, &x2OutputShape})
                 .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                 .Build();
    return holder.GetContext<gert::InferShapeContext>();
}
} // namespace

TEST_F(BroadcastGradientArgsOpUT, BroadcastGradientArgs_rank_one_inputs)
{
    auto x1_shape = gert::Shape{2};
    auto x2_shape = gert::Shape{2};
    std::vector<int32_t> x1_value = {2, 1};
    std::vector<int32_t> x2_value = {1, 2};
    std::unique_ptr<uint8_t[]> x1_tensor_holder;
    std::unique_ptr<uint8_t[]> x2_tensor_holder;
    gert::KernelRunContextHolder holder;

    auto context = BuildContext(x1_shape, x1_value, x2_shape, x2_value, x1_tensor_holder, x2_tensor_holder, holder);
    ASSERT_NE(context, nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BroadcastGradientArgs")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(0)), "[1]");
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(1)), "[1]");
}

TEST_F(BroadcastGradientArgsOpUT, BroadcastGradientArgs_rank_zero_inputs)
{
    auto x1_shape = gert::Shape{};
    auto x2_shape = gert::Shape{2};
    std::vector<int32_t> x1_value = {1};
    std::vector<int32_t> x2_value = {1, 2};
    std::unique_ptr<uint8_t[]> x1_tensor_holder;
    std::unique_ptr<uint8_t[]> x2_tensor_holder;
    gert::KernelRunContextHolder holder;

    auto context = BuildContext(x1_shape, x1_value, x2_shape, x2_value, x1_tensor_holder, x2_tensor_holder, holder);
    ASSERT_NE(context, nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BroadcastGradientArgs")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(0)), "[2]");
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(1)), "[1]");
}

TEST_F(BroadcastGradientArgsOpUT, BroadcastGradientArgs_x1_rank_not_one)
{
    auto x1_shape = gert::Shape{2, 1};
    auto x2_shape = gert::Shape{2};
    std::vector<int32_t> x1_value = {2, 1};
    std::vector<int32_t> x2_value = {1, 2};
    std::unique_ptr<uint8_t[]> x1_tensor_holder;
    std::unique_ptr<uint8_t[]> x2_tensor_holder;
    gert::KernelRunContextHolder holder;

    auto context = BuildContext(x1_shape, x1_value, x2_shape, x2_value, x1_tensor_holder, x2_tensor_holder, holder);
    ASSERT_NE(context, nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BroadcastGradientArgs")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_FAILED);
}

TEST_F(BroadcastGradientArgsOpUT, BroadcastGradientArgs_x2_rank_not_one)
{
    auto x1_shape = gert::Shape{2};
    auto x2_shape = gert::Shape{2, 1};
    std::vector<int32_t> x1_value = {2, 1};
    std::vector<int32_t> x2_value = {1, 2};
    std::unique_ptr<uint8_t[]> x1_tensor_holder;
    std::unique_ptr<uint8_t[]> x2_tensor_holder;
    gert::KernelRunContextHolder holder;

    auto context = BuildContext(x1_shape, x1_value, x2_shape, x2_value, x1_tensor_holder, x2_tensor_holder, holder);
    ASSERT_NE(context, nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BroadcastGradientArgs")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_FAILED);
}

// 仅 shape、无数据绑定时应返回未知形状
TEST_F(BroadcastGradientArgsOpUT, BroadcastGradientArgs_shape_only_inputs_no_data)
{
    gert::Tensor x1_tensor;
    x1_tensor.MutableOriginShape().AppendDim(3);
    gert::Tensor x2_tensor;
    x2_tensor.MutableOriginShape().AppendDim(3);
    auto y1_shape = gert::Shape{};
    auto y2_shape = gert::Shape{};

    gert::KernelRunContextHolder holder;
    holder = gert::InferShapeContextFaker()
                 .SetOpType("BroadcastGradientArgs")
                 .NodeIoNum(2, 2)
                 .IrInstanceNum({1, 1})
                 .InputShapes(std::vector<void*>{static_cast<void*>(&x1_tensor), static_cast<void*>(&x2_tensor)})
                 .OutputShapes({&y1_shape, &y2_shape})
                 .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                 .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                 .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->GetInputTensor(0)->GetAddr(), nullptr);
    ASSERT_EQ(context->GetInputTensor(1)->GetAddr(), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BroadcastGradientArgs")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(0)), "[-1]");
    EXPECT_EQ(Ops::Base::ToString(*context->GetOutputShape(1)), "[-1]");
}

// TEST_F(BroadcastGradientArgsOpUT, BroadcastGradientArgs_zero_shape) {
//   // input info
//   auto x1_shape = std::vector<int64_t>({0});
//   auto x1_dtype = DT_INT64;
//   auto x2_shape = std::vector<int64_t>({0});
//   auto x2_dtype = DT_INT64;
//   std::vector<int64_t> x1_value = {};
//   std::vector<int64_t> x2_value = {};
//   // expect result info
//   std::vector<int64_t> expected_y1_shape = {0};
//   std::vector<int64_t> expected_y2_shape = {0};

//   auto test_op = op::BroadcastGradientArgs("BroadcastGradientArgs");

//   TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(test_op, x1, x1_shape, x1_dtype, FORMAT_ND, x1_value);
//   TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(test_op, x2, x2_shape, x2_dtype, FORMAT_ND, x2_value);

//   Runtime2TestParam mp_param;
//   mp_param.input_const = {true, true};
//   EXPECT_EQ(InferShapeTest(test_op, mp_param), ge::GRAPH_SUCCESS);
//   auto output0_desc1 = test_op.GetOutputDesc(0);
//   EXPECT_EQ(output0_desc1.GetShape().GetDims(), expected_y1_shape);
//   auto output0_desc2 = test_op.GetOutputDesc(1);
//   EXPECT_EQ(output0_desc2.GetShape().GetDims(), expected_y2_shape);
// }

TEST_F(BroadcastGradientArgsOpUT, rt2_shaperange_test)
{
    gert::Shape x1_in_min{
        2,
    };
    gert::Shape x1_in_max{
        2,
    };
    gert::Shape x2_in_min{
        5,
    };
    gert::Shape x2_in_max{
        5,
    };
    gert::Shape null1{};
    gert::Shape null2{};

    gert::Range<gert::Shape> x1_range(&x1_in_min, &x1_in_max);
    gert::Range<gert::Shape> x2_range(&x2_in_min, &x2_in_max);
    gert::Range<gert::Shape> out_shape_range(&null1, &null2);

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("BroadcastGradientArgs"), nullptr);
    auto shape_range_func = gert::OpImplRegistry::GetInstance().GetOpImpl("BroadcastGradientArgs")->infer_shape_range;
    ASSERT_NE(shape_range_func, nullptr);

    auto context_holder = gert::InferShapeRangeContextFaker()
                              .IrInputNum(2)
                              .NodeIoNum(2, 2)
                              .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .InputShapeRanges({&x1_range, &x2_range})
                              .OutputShapeRanges({&out_shape_range, &out_shape_range})
                              .Build();

    auto context = context_holder.GetContext<gert::InferShapeRangeContext>();
    EXPECT_EQ(shape_range_func(context), ge::GRAPH_SUCCESS);

    EXPECT_EQ(context->GetOutputShapeRange(0)->GetMin()->GetDim(0), 0);
    EXPECT_EQ(context->GetOutputShapeRange(1)->GetMin()->GetDim(0), 0);
    EXPECT_EQ(context->GetOutputShapeRange(0)->GetMax()->GetDim(0), 5);
    EXPECT_EQ(context->GetOutputShapeRange(1)->GetMax()->GetDim(0), 5);
}

// rank-0 range 输入：GetDim(0) 读到的是未初始化/残留值，必须按 0 处理
// 通过 SetDim(0, 999) 在 rank-0 shape 上注入残留 dim（dim_num_ 仍为 0），
// 模拟真实运行时 range 缓冲区脏内存：修复前 outMax 会被未初始化值污染，修复后取 x2 的 5
TEST_F(BroadcastGradientArgsOpUT, rt2_shaperange_test_rank_zero)
{
    gert::Shape x1_in_min{};
    gert::Shape x1_in_max{};
    x1_in_max.SetDim(0, 999); // 注入残留 dims_[0]=999，rank 仍为 0
    ASSERT_EQ(x1_in_max.GetDimNum(), 0U);
    gert::Shape x2_in_min{5};
    gert::Shape x2_in_max{5};
    gert::Shape null1{};
    gert::Shape null2{};

    gert::Range<gert::Shape> x1_range(&x1_in_min, &x1_in_max);
    gert::Range<gert::Shape> x2_range(&x2_in_min, &x2_in_max);
    gert::Range<gert::Shape> out_shape_range(&null1, &null2);

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("BroadcastGradientArgs"), nullptr);
    auto shape_range_func = gert::OpImplRegistry::GetInstance().GetOpImpl("BroadcastGradientArgs")->infer_shape_range;
    ASSERT_NE(shape_range_func, nullptr);

    auto context_holder = gert::InferShapeRangeContextFaker()
                              .IrInputNum(2)
                              .NodeIoNum(2, 2)
                              .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .InputShapeRanges({&x1_range, &x2_range})
                              .OutputShapeRanges({&out_shape_range, &out_shape_range})
                              .Build();

    auto context = context_holder.GetContext<gert::InferShapeRangeContext>();
    EXPECT_EQ(shape_range_func(context), ge::GRAPH_SUCCESS);

    EXPECT_EQ(context->GetOutputShapeRange(0)->GetMin()->GetDim(0), 0);
    EXPECT_EQ(context->GetOutputShapeRange(1)->GetMin()->GetDim(0), 0);
    EXPECT_EQ(context->GetOutputShapeRange(0)->GetMax()->GetDim(0), 5);
    EXPECT_EQ(context->GetOutputShapeRange(1)->GetMax()->GetDim(0), 5);
}

namespace {
// 组装 x1/x2 的 [min, max] 长度 range 并执行 infer_shape_range，回读两个输出 range 的 min/max
void RunShapeRangeCase(const int64_t x1Min, const int64_t x1Max, const int64_t x2Min, const int64_t x2Max,
                       int64_t& y1Min, int64_t& y1Max, int64_t& y2Min, int64_t& y2Max)
{
    gert::Shape x1InMin{x1Min};
    gert::Shape x1InMax{x1Max};
    gert::Shape x2InMin{x2Min};
    gert::Shape x2InMax{x2Max};
    gert::Shape y1OutMin{};
    gert::Shape y1OutMax{};
    gert::Shape y2OutMin{};
    gert::Shape y2OutMax{};

    gert::Range<gert::Shape> x1Range(&x1InMin, &x1InMax);
    gert::Range<gert::Shape> x2Range(&x2InMin, &x2InMax);
    gert::Range<gert::Shape> y1Range(&y1OutMin, &y1OutMax);
    gert::Range<gert::Shape> y2Range(&y2OutMin, &y2OutMax);

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("BroadcastGradientArgs"), nullptr);
    auto shapeRangeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BroadcastGradientArgs")->infer_shape_range;
    ASSERT_NE(shapeRangeFunc, nullptr);

    auto contextHolder = gert::InferShapeRangeContextFaker()
                             .IrInputNum(2)
                             .NodeIoNum(2, 2)
                             .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputShapeRanges({&x1Range, &x2Range})
                             .OutputShapeRanges({&y1Range, &y2Range})
                             .Build();

    auto context = contextHolder.GetContext<gert::InferShapeRangeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(shapeRangeFunc(context), ge::GRAPH_SUCCESS);

    y1Min = context->GetOutputShapeRange(0)->GetMin()->GetDim(0);
    y1Max = context->GetOutputShapeRange(0)->GetMax()->GetDim(0);
    y2Min = context->GetOutputShapeRange(1)->GetMin()->GetDim(0);
    y2Max = context->GetOutputShapeRange(1)->GetMax()->GetDim(0);
}
} // namespace

// issue 6355：输入长度上界为 UNKNOWN_DIM(-1，无有限上界) 时，修复前 outMax 直接取数值
// 最大值，max(-1, 3) == 3，把无界输出错误收窄为有限值。修复后任一侧无界即输出无界；
// 固定长度对照（5/3 → 5）不受影响。两种输入顺序均覆盖。
TEST_F(BroadcastGradientArgsOpUT, rt2_shaperange_preserves_unknown_dim)
{
    int64_t y1Min = 0;
    int64_t y1Max = 0;
    int64_t y2Min = 0;
    int64_t y2Max = 0;

    // 固定长度对照：x1=[5,5]、x2=[3,3] → 输出上界取有限最大值 5
    RunShapeRangeCase(5, 5, 3, 3, y1Min, y1Max, y2Min, y2Max);
    EXPECT_EQ(y1Min, 0);
    EXPECT_EQ(y2Min, 0);
    EXPECT_EQ(y1Max, 5);
    EXPECT_EQ(y2Max, 5);

    // x1 上界未知、x2 固定：输出上界必须保持 UNKNOWN_DIM
    RunShapeRangeCase(1, UNKNOWN_DIM, 3, 3, y1Min, y1Max, y2Min, y2Max);
    EXPECT_EQ(y1Max, UNKNOWN_DIM);
    EXPECT_EQ(y2Max, UNKNOWN_DIM);

    // 交换输入顺序：x1 固定、x2 上界未知，结论相同
    RunShapeRangeCase(3, 3, 1, UNKNOWN_DIM, y1Min, y1Max, y2Min, y2Max);
    EXPECT_EQ(y1Max, UNKNOWN_DIM);
    EXPECT_EQ(y2Max, UNKNOWN_DIM);
}

// 未知 rank 的输入（一维 {UNKNOWN_DIM_NUM(-2)}，见 Ops::Base::IsUnknownRank）可能是任意长度的
// 1-D 向量，输出上界同样应保持 UNKNOWN_DIM：修复前 x1Max 读到 -2，-2 不等于 UNKNOWN_DIM(-1)，
// 数值 max(-2, 有限值) 仍会被收窄为另一侧有限值。两种输入顺序均覆盖。
TEST_F(BroadcastGradientArgsOpUT, rt2_shaperange_preserves_unknown_rank)
{
    int64_t y1Min = 0;
    int64_t y1Max = 0;
    int64_t y2Min = 0;
    int64_t y2Max = 0;

    // x1 未知 rank、x2 固定：输出上界必须保持 UNKNOWN_DIM
    RunShapeRangeCase(UNKNOWN_DIM_NUM, UNKNOWN_DIM_NUM, 3, 3, y1Min, y1Max, y2Min, y2Max);
    EXPECT_EQ(y1Max, UNKNOWN_DIM);
    EXPECT_EQ(y2Max, UNKNOWN_DIM);

    // 交换输入顺序：x1 固定、x2 未知 rank，结论相同
    RunShapeRangeCase(3, 3, UNKNOWN_DIM_NUM, UNKNOWN_DIM_NUM, y1Min, y1Max, y2Min, y2Max);
    EXPECT_EQ(y1Max, UNKNOWN_DIM);
    EXPECT_EQ(y2Max, UNKNOWN_DIM);
}

TEST_F(BroadcastGradientArgsOpUT, rt2_dtype_test)
{
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("BroadcastGradientArgs")->infer_datatype;

    if (data_type_func != nullptr) {
        ge::DataType input_ref = ge::DT_INT32;
        ge::DataType output_ref = ge::DT_INT64;
        auto context_holder = gert::InferDataTypeContextFaker()
                                  .NodeIoNum(2, 2)
                                  .IrInstanceNum({1, 1})
                                  .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                                  .InputDataTypes({&input_ref, &input_ref})
                                  .OutputDataTypes({&output_ref, &output_ref})
                                  .Build();
        auto context = context_holder.GetContext<gert::InferDataTypeContext>();
        EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
        ASSERT_NE(context, nullptr);
        EXPECT_EQ(context->GetOutputDataType(0), ge::DT_INT32);
        EXPECT_EQ(context->GetOutputDataType(1), ge::DT_INT32);
    }
}

// TEST_F(BroadcastGradientArgsOpUT, BroadcastGradientArgs_int32_normal) {
//   // input info
//   auto x1_shape = std::vector<int64_t>({8});
//   auto x1_dtype = DT_INT32;
//   auto x2_shape = std::vector<int64_t>({8});
//   auto x2_dtype = DT_INT32;
//   std::vector<int32_t> x1_value = {1, 2, 3, 4, 5, 6, 7, 8};
//   std::vector<int32_t> x2_value = {1, 2, 1, 4, 1, 6, 1, 8};
//   // expect result info
//   std::vector<int64_t> expected_y1_shape = {1};
//   std::vector<int64_t> expected_y2_shape = {4};

//   auto test_op = op::BroadcastGradientArgs("BroadcastGradientArgs");

//   TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(test_op, x1, x1_shape, x1_dtype, FORMAT_ND, x1_value);
//   TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(test_op, x2, x2_shape, x2_dtype, FORMAT_ND, x2_value);

//   Runtime2TestParam mp_param;
//   mp_param.input_const = {true, true};
//   EXPECT_EQ(InferShapeTest(test_op, mp_param), ge::GRAPH_SUCCESS);
//   auto output0_desc1 = test_op.GetOutputDesc(0);
//   EXPECT_EQ(output0_desc1.GetShape().GetDims(), expected_y1_shape);
//   auto output0_desc2 = test_op.GetOutputDesc(1);
//   EXPECT_EQ(output0_desc2.GetShape().GetDims(), expected_y2_shape);
// }

// TEST_F(BroadcastGradientArgsOpUT, BroadcastGradientArgs_int64_normal) {
//   // input info
//   auto x1_shape = std::vector<int64_t>({8});
//   auto x1_dtype = DT_INT64;
//   auto x2_shape = std::vector<int64_t>({8});
//   auto x2_dtype = DT_INT64;
//   std::vector<int64_t> x1_value = {1, 2, 3, 4, 5, 6, 7, 8};
//   std::vector<int64_t> x2_value = {1, 2, 1, 4, 1, 6, 1, 8};
//   // expect result info
//   std::vector<int64_t> expected_y1_shape = {1};
//   std::vector<int64_t> expected_y2_shape = {4};

//   auto test_op = op::BroadcastGradientArgs("BroadcastGradientArgs");

//   TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(test_op, x1, x1_shape, x1_dtype, FORMAT_ND, x1_value);
//   TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(test_op, x2, x2_shape, x2_dtype, FORMAT_ND, x2_value);

//   Runtime2TestParam mp_param;
//   mp_param.input_const = {true, true};
//   EXPECT_EQ(InferShapeTest(test_op, mp_param), ge::GRAPH_SUCCESS);
//   auto output0_desc1 = test_op.GetOutputDesc(0);
//   EXPECT_EQ(output0_desc1.GetShape().GetDims(), expected_y1_shape);
//   auto output0_desc2 = test_op.GetOutputDesc(1);
//   EXPECT_EQ(output0_desc2.GetShape().GetDims(), expected_y2_shape);
// }

// TEST_F(BroadcastGradientArgsOpUT, BroadcastGradientArgs_dtype_not_equal) {
//   // input info
//   auto x1_shape = std::vector<int64_t>({8});
//   auto x1_dtype = DT_INT64;
//   auto x2_shape = std::vector<int64_t>({8});
//   auto x2_dtype = DT_INT32;
//   std::vector<int64_t> x1_value = {1, 2, 3, 4, 5, 6, 7, 8};
//   std::vector<int32_t> x2_value = {1, 2, 1, 4, 1, 6, 1, 8};

//   auto test_op = op::BroadcastGradientArgs("BroadcastGradientArgs");

//   TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(test_op, x1, x1_shape, x1_dtype, FORMAT_ND, x1_value);
//   TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(test_op, x2, x2_shape, x2_dtype, FORMAT_ND, x2_value);

//   Runtime2TestParam mp_param;
//   mp_param.input_const = {true, true};
//   EXPECT_EQ(InferShapeTest(test_op, mp_param), ge::GRAPH_FAILED);
// }

// TEST_F(BroadcastGradientArgsOpUT, BroadcastGradientArgs_x1len_less_x2len) {
//   // input info
//   auto x1_shape = std::vector<int64_t>({7});
//   auto x1_dtype = DT_INT32;
//   auto x2_shape = std::vector<int64_t>({8});
//   auto x2_dtype = DT_INT32;
//   std::vector<int32_t> x1_value = {2, 3, 4, 5, 6, 7, 8};
//   std::vector<int32_t> x2_value = {1, 2, 1, 4, 1, 6, 1, 8};
//   // expect result info
//   std::vector<int64_t> expected_y1_shape = {1};
//   std::vector<int64_t> expected_y2_shape = {4};

//   auto test_op = op::BroadcastGradientArgs("BroadcastGradientArgs");
//   TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(test_op, x1, x1_shape, x1_dtype, FORMAT_ND, x1_value);
//   TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(test_op, x2, x2_shape, x2_dtype, FORMAT_ND, x2_value);

//   Runtime2TestParam mp_param;
//   mp_param.input_const = {true, true};
//   EXPECT_EQ(InferShapeTest(test_op, mp_param), ge::GRAPH_SUCCESS);
//   auto output0_desc1 = test_op.GetOutputDesc(0);
//   EXPECT_EQ(output0_desc1.GetShape().GetDims(), expected_y1_shape);
//   auto output0_desc2 = test_op.GetOutputDesc(1);
//   EXPECT_EQ(output0_desc2.GetShape().GetDims(), expected_y2_shape);

// }

// TEST_F(BroadcastGradientArgsOpUT, BroadcastGradientArgs_all_equal) {
//   // input info
//   auto x1_shape = std::vector<int64_t>({8});
//   auto x1_dtype = DT_INT32;
//   auto x2_shape = std::vector<int64_t>({8});
//   auto x2_dtype = DT_INT32;
//   std::vector<int32_t> x1_value = {1, 2, 1, 4, 1, 6, 1, 8};
//   std::vector<int32_t> x2_value = {1, 2, 1, 4, 1, 6, 1, 8};
//   // expect result info
//   std::vector<int64_t> expected_y1_shape = {0};
//   std::vector<int64_t> expected_y2_shape = {0};

//   auto test_op = op::BroadcastGradientArgs("BroadcastGradientArgs");

//   TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(test_op, x1, x1_shape, x1_dtype, FORMAT_ND, x1_value);
//   TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(test_op, x2, x2_shape, x2_dtype, FORMAT_ND, x2_value);

//   Runtime2TestParam mp_param;
//   mp_param.input_const = {true, true};
//   EXPECT_EQ(InferShapeTest(test_op, mp_param), ge::GRAPH_SUCCESS);
//   auto output0_desc1 = test_op.GetOutputDesc(0);
//   EXPECT_EQ(output0_desc1.GetShape().GetDims(), expected_y1_shape);
//   auto output0_desc2 = test_op.GetOutputDesc(1);
//   EXPECT_EQ(output0_desc2.GetShape().GetDims(), expected_y2_shape);
// }

namespace {
class BroadcastGradientArgsErrorCode : public testing::TestWithParam<int> {};

TEST_P(BroadcastGradientArgsErrorCode, RejectsInvalidValuesWithSpecificError)
{
    // Exercise both template types and both rank-length comparison branches.
    const int scenario = GetParam();
    const bool useInt64 = scenario >= 2 && scenario < 4;
    const bool shorterFirst = scenario % 2 == 0;
    const bool mismatchedTypes = scenario >= 4;
    const ge::DataType firstType = useInt64 || mismatchedTypes ? ge::DT_INT64 : ge::DT_INT32;
    const ge::DataType secondType = mismatchedTypes ? ge::DT_INT32 : firstType;
    const std::vector<int64_t> first = shorterFirst ? std::vector<int64_t>{2} : std::vector<int64_t>{3, 2};
    const std::vector<int64_t> second = shorterFirst ? std::vector<int64_t>{3, 4} : std::vector<int64_t>{4};
    std::unique_ptr<uint8_t[]> firstHolder;
    std::unique_ptr<uint8_t[]> secondHolder;
    auto makeTensor = [](const std::vector<int64_t>& values, ge::DataType type, std::unique_ptr<uint8_t[]>& owner) {
        const gert::Shape shape{static_cast<int64_t>(values.size())};
        if (type == ge::DT_INT64) {
            return CreateConstTensor(shape, values, type, owner);
        }
        const std::vector<int32_t> values32(values.begin(), values.end());
        return CreateConstTensor(shape, values32, type, owner);
    };
    auto* firstTensor = makeTensor(first, firstType, firstHolder);
    auto* secondTensor = makeTensor(second, secondType, secondHolder);
    ASSERT_NE(firstTensor, nullptr);
    ASSERT_NE(secondTensor, nullptr);
    gert::Shape output0;
    gert::Shape output1;
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("BroadcastGradientArgs")
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes(std::vector<void*>{firstTensor, secondTensor})
                      .OutputShapes({&output0, &output1})
                      .NodeInputTd(0, firstType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, secondType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, firstType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, firstType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("BroadcastGradientArgs");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    (void)manager.GetRawErrorMessages();
    EXPECT_EQ(impl->infer_shape(context), ge::GRAPH_FAILED);
    const auto errors = manager.GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, mismatchedTypes ? "EZ0021" : "EZ0010");
}

INSTANTIATE_TEST_SUITE_P(Int32Int64AndDtype, BroadcastGradientArgsErrorCode, testing::Values(0, 1, 2, 3, 4));
} // namespace

// 覆盖 dtype 校验负向分支的用例（对应维测日志整改 PR，规则 3.1.14）
TEST_F(BroadcastGradientArgsOpUT, BroadcastGradientArgs_dtype_not_support)
{
    auto x1_shape = gert::Shape{2};
    auto x2_shape = gert::Shape{2};
    std::vector<float> x1_value = {2.0f, 1.0f};
    std::vector<float> x2_value = {1.0f, 2.0f};
    std::unique_ptr<uint8_t[]> x1_tensor_holder;
    std::unique_ptr<uint8_t[]> x2_tensor_holder;

    auto x1Tensor = CreateConstTensor(x1_shape, x1_value, ge::DT_FLOAT, x1_tensor_holder);
    auto x2Tensor = CreateConstTensor(x2_shape, x2_value, ge::DT_FLOAT, x2_tensor_holder);
    auto x1OutputShape = gert::Shape{};
    auto x2OutputShape = gert::Shape{};

    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("BroadcastGradientArgs")
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes(std::vector<void*>{static_cast<void*>(x1Tensor), static_cast<void*>(x2Tensor)})
                      .OutputShapes({&x1OutputShape, &x2OutputShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BroadcastGradientArgs")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_FAILED);
}

TEST_F(BroadcastGradientArgsOpUT, BroadcastGradientArgs_dtype_not_equal)
{
    auto x1_shape = gert::Shape{2};
    auto x2_shape = gert::Shape{2};
    std::vector<int32_t> x1_value = {2, 1};
    std::vector<int64_t> x2_value = {1, 2};
    std::unique_ptr<uint8_t[]> x1_tensor_holder;
    std::unique_ptr<uint8_t[]> x2_tensor_holder;

    auto x1Tensor = CreateConstTensor(x1_shape, x1_value, ge::DT_INT32, x1_tensor_holder);
    auto x2Tensor = CreateConstTensor(x2_shape, x2_value, ge::DT_INT64, x2_tensor_holder);
    auto x1OutputShape = gert::Shape{};
    auto x2OutputShape = gert::Shape{};

    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("BroadcastGradientArgs")
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes(std::vector<void*>{static_cast<void*>(x1Tensor), static_cast<void*>(x2Tensor)})
                      .OutputShapes({&x1OutputShape, &x2OutputShape})
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("BroadcastGradientArgs")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_FAILED);
}
