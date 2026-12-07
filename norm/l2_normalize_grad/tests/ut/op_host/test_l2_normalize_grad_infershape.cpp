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
 * \file test_l2_normalize_grad_infershape.cpp
 * \brief
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "infershape_test_util.h"
#include "../../../op_graph/l2_normalize_grad_proto.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "log/log.h"
#include "ut_op_common.h"
#include "platform/platform_info.h"
#include "../../../../../tests/ut/common/any_value.h"

class L2NormalizeGradTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "L2NormalizeGrad Proto Test SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "L2NormalizeGrad Proto Test TearDown" << std::endl; }
};

TEST_F(L2NormalizeGradTest, l2_normalize_grad_infer_shape_test1)
{
    ge::op::L2NormalizeGrad op;

    ge::DataType dtype = ge::DT_FLOAT;
    ge::Format format = ge::FORMAT_ND;

    auto input_tensor = create_desc_with_ori({32, 512}, dtype, format, {32, 512}, format);
    op.UpdateInputDesc("x", input_tensor);
    op.UpdateInputDesc("y", input_tensor);
    op.UpdateInputDesc("dy", input_tensor);

    op.SetAttr("dim", std::vector<int64_t>{1});
    op.SetAttr("eps", 1e-4f);
    Runtime2TestParam param{{"dim", "eps"}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto output_desc = op.GetOutputDescByName("dx");
    EXPECT_EQ(output_desc.GetShape().GetDimNum(), 2);
    EXPECT_EQ(output_desc.GetShape().GetDim(0), 32);
    EXPECT_EQ(output_desc.GetShape().GetDim(1), 512);
}

// -2 UNKNOWN_RANK：红线 R4 点名的必验项。dx 是 x 的整体拷贝，unknown-rank 应原样透传。
TEST_F(L2NormalizeGradTest, l2_normalize_grad_infer_shape_unknown_rank)
{
    ge::op::L2NormalizeGrad op;
    op.UpdateInputDesc("x", create_desc({-2}, ge::DT_FLOAT));
    op.UpdateInputDesc("y", create_desc({-2}, ge::DT_FLOAT));
    op.UpdateInputDesc("dy", create_desc({-2}, ge::DT_FLOAT));
    op.SetAttr("dim", std::vector<int64_t>{1});
    op.SetAttr("eps", 1e-4f);
    Runtime2TestParam param{{"dim", "eps"}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
    std::vector<int64_t> expected{-2};
    EXPECT_EQ(op.GetOutputDescByName("dx").GetShape().GetDims(), expected);
}

TEST_F(L2NormalizeGradTest, l2_normalize_grad_infer_shape_partial_unknown_dim)
{
    ge::op::L2NormalizeGrad op;

    ge::DataType dtype = ge::DT_FLOAT;
    ge::Format format = ge::FORMAT_ND;

    auto input_tensor = create_desc_with_ori({32, -1}, dtype, format, {32, -1}, format);
    op.UpdateInputDesc("x", input_tensor);
    op.UpdateInputDesc("y", input_tensor);
    op.UpdateInputDesc("dy", input_tensor);

    op.SetAttr("dim", std::vector<int64_t>{1});
    op.SetAttr("eps", 1e-4f);
    Runtime2TestParam param{{"dim", "eps"}};
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);

    auto output_desc = op.GetOutputDescByName("dx");
    EXPECT_EQ(output_desc.GetShape().GetDimNum(), 2);
    EXPECT_EQ(output_desc.GetShape().GetDim(0), 32);
    EXPECT_EQ(output_desc.GetShape().GetDim(1), -1);
}

// ---------------- 推断层支持面校验 ----------------
// 直接构造 InferShapeContext：秩越界、形状不一致、必需输入缺失都应在推断门拒收，而不是放行到 tiling。

static ge::graphStatus RunInferShapeCtx(gert::StorageShape& x, gert::StorageShape& y, gert::StorageShape& dy,
                                        gert::StorageShape& dx, const std::vector<int64_t>& dim,
                                        gert::Shape* actualDx = nullptr)
{
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("L2NormalizeGrad");
    EXPECT_NE(opImpl, nullptr);
    auto inferShapeFunc = opImpl->infer_shape;
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&x, &y, &dy})
                      .OutputShapes({&dx})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"dim", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(dim)},
                                  {"eps", Ops::NN::AnyValue::CreateFrom<float>(1e-4f)}})
                      .Build();
    auto* ctx = holder.GetContext<gert::InferShapeContext>();
    const ge::graphStatus ret = inferShapeFunc(ctx);
    if (actualDx != nullptr) {
        *actualDx = *ctx->GetOutputShape(0);
    }
    return ret;
}

static gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape s;
    for (auto d : dims) {
        s.MutableOriginShape().AppendDim(d);
        s.MutableStorageShape().AppendDim(d);
    }
    return s;
}

// 任一输入为动态秩(-2)时跳过校验，dx 的秩置为未知。
TEST_F(L2NormalizeGradTest, infer_any_unknown_rank_sets_dx_unknown)
{
    auto known = MakeStorageShape({32, 64});
    gert::StorageShape unknown;
    unknown.MutableOriginShape().AppendDim(-2);
    unknown.MutableStorageShape().AppendDim(-2);
    gert::StorageShape dx;
    gert::Shape actualDx;
    EXPECT_EQ(RunInferShapeCtx(known, unknown, known, dx, {1}, &actualDx), ge::GRAPH_SUCCESS);
    EXPECT_EQ(actualDx.GetDimNum(), 1);
    EXPECT_EQ(actualDx.GetDim(0), -2);
    EXPECT_EQ(RunInferShapeCtx(known, known, unknown, dx, {1}, &actualDx), ge::GRAPH_SUCCESS);
    EXPECT_EQ(actualDx.GetDim(0), -2);
}

TEST_F(L2NormalizeGradTest, infer_rank9_rejected)
{
    auto rank9 = MakeStorageShape({1, 1, 1, 1, 1, 1, 1, 1, 1});
    gert::StorageShape dx;
    EXPECT_EQ(RunInferShapeCtx(rank9, rank9, rank9, dx, {1}), ge::GRAPH_FAILED);
}

TEST_F(L2NormalizeGradTest, infer_rank0_rejected)
{
    gert::StorageShape scalar;
    gert::StorageShape dx;
    EXPECT_EQ(RunInferShapeCtx(scalar, scalar, scalar, dx, {}), ge::GRAPH_FAILED);
}

TEST_F(L2NormalizeGradTest, infer_rank8_accepted)
{
    auto rank8 = MakeStorageShape({2, 2, 2, 2, 2, 2, 2, 2});
    gert::StorageShape dx;
    gert::Shape actualDx;
    EXPECT_EQ(RunInferShapeCtx(rank8, rank8, rank8, dx, {0, 1, 2, 3, 4, 5, 6, 7}, &actualDx), ge::GRAPH_SUCCESS);
    EXPECT_EQ(actualDx.GetDimNum(), 8);
}

TEST_F(L2NormalizeGradTest, infer_shape_mismatch_rejected)
{
    auto x = MakeStorageShape({32, 64});
    auto y = MakeStorageShape({32, 128}); // 与 x 不一致
    auto dy = MakeStorageShape({32, 64});
    gert::StorageShape dx;
    EXPECT_EQ(RunInferShapeCtx(x, y, dy, dx, {1}), ge::GRAPH_FAILED);
}

TEST_F(L2NormalizeGradTest, infer_rank_mismatch_rejected)
{
    auto x = MakeStorageShape({32, 64});
    auto dy = MakeStorageShape({32}); // 秩 1 vs 秩 2
    gert::StorageShape dx;
    EXPECT_EQ(RunInferShapeCtx(x, x, dy, dx, {1}), ge::GRAPH_FAILED);
}

// y/dy 为必需输入：回调只拿到 2 个输入时应拒收。
TEST_F(L2NormalizeGradTest, infer_required_input_missing_rejected)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("L2NormalizeGrad")->infer_shape;
    auto x = MakeStorageShape({32, 64});
    gert::StorageShape dx;
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&x, &x})
                      .OutputShapes({&dx})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"dim", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1})},
                                  {"eps", Ops::NN::AnyValue::CreateFrom<float>(1e-4f)}})
                      .Build();
    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

// dim 越界 / 超长 / 非连续：与 tiling 同规则，在推断门拒收。
TEST_F(L2NormalizeGradTest, infer_dim_out_of_range_rejected)
{
    auto s = MakeStorageShape({32, 64});
    gert::StorageShape dx;
    EXPECT_EQ(RunInferShapeCtx(s, s, s, dx, {2}), ge::GRAPH_FAILED);
    EXPECT_EQ(RunInferShapeCtx(s, s, s, dx, {-3}), ge::GRAPH_FAILED);
}

TEST_F(L2NormalizeGradTest, infer_dim_too_long_rejected)
{
    auto s = MakeStorageShape({32, 64});
    gert::StorageShape dx;
    std::vector<int64_t> tooLong(21, 0);
    EXPECT_EQ(RunInferShapeCtx(s, s, s, dx, tooLong), ge::GRAPH_FAILED);
}

TEST_F(L2NormalizeGradTest, infer_dim_non_contiguous_rejected)
{
    auto s = MakeStorageShape({4, 8, 16, 32});
    gert::StorageShape dx;
    EXPECT_EQ(RunInferShapeCtx(s, s, s, dx, {0, 2}), ge::GRAPH_FAILED);
}

TEST_F(L2NormalizeGradTest, infer_dim_contiguous_with_duplicates_accepted)
{
    auto s = MakeStorageShape({4, 8, 16, 32});
    gert::StorageShape dx;
    EXPECT_EQ(RunInferShapeCtx(s, s, s, dx, {1, 1, 2, -3}), ge::GRAPH_SUCCESS);
}
