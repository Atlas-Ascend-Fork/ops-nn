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
#include <gtest/gtest.h>
#include "ut_op_common.h"
#include "ut_op_util.h"

using ut_util::ToVector;

namespace {

ge::graphStatus RunInferShape(gert::StorageShape& predict, gert::StorageShape& label, gert::StorageShape& dout,
                              gert::StorageShape& out)
{
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("SoftMarginLossGrad")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&predict, &label, &dout})
                      .OutputShapes({&out})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("none")}})
                      .Build();
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("SoftMarginLossGrad");
    if (impl == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto* context = holder.GetContext<gert::InferShapeContext>();
    auto status = impl->infer_shape(context);
    if (status == ge::GRAPH_SUCCESS) {
        out.MutableOriginShape() = *context->GetOutputShape(0);
    }
    return status;
}

} // namespace

class SoftMarginLossGradInferShape : public testing::Test {};

TEST_F(SoftMarginLossGradInferShape, static_known_rank_keeps_broadcast_shape)
{
    gert::StorageShape predict = {{2, 3}, {2, 3}};
    gert::StorageShape label = {{2, 3}, {2, 3}};
    gert::StorageShape dout = {{2, 3}, {2, 3}};
    gert::StorageShape out;
    ASSERT_EQ(RunInferShape(predict, label, dout, out), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ToVector(out.GetShape()), (std::vector<int64_t>{2, 3}));
}

TEST_F(SoftMarginLossGradInferShape, predict_unknown_rank_propagates_full_unknown_rank)
{
    gert::StorageShape predict = {{-2}, {-2}};
    gert::StorageShape label = {{2, 3}, {2, 3}};
    gert::StorageShape dout = {{}, {}};
    gert::StorageShape out;
    ASSERT_EQ(RunInferShape(predict, label, dout, out), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ToVector(out.GetShape()), (std::vector<int64_t>{-2}));
}

TEST_F(SoftMarginLossGradInferShape, label_unknown_rank_propagates_full_unknown_rank)
{
    gert::StorageShape predict = {{2, 3}, {2, 3}};
    gert::StorageShape label = {{-2}, {-2}};
    gert::StorageShape dout = {{}, {}};
    gert::StorageShape out;
    ASSERT_EQ(RunInferShape(predict, label, dout, out), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ToVector(out.GetShape()), (std::vector<int64_t>{-2}));
}

TEST_F(SoftMarginLossGradInferShape, dout_unknown_rank_propagates_full_unknown_rank)
{
    gert::StorageShape predict = {{2, 3}, {2, 3}};
    gert::StorageShape label = {{2, 3}, {2, 3}};
    gert::StorageShape dout = {{-2}, {-2}};
    gert::StorageShape out;
    ASSERT_EQ(RunInferShape(predict, label, dout, out), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ToVector(out.GetShape()), (std::vector<int64_t>{-2}));
}

TEST_F(SoftMarginLossGradInferShape, all_unknown_rank_propagates_full_unknown_rank)
{
    gert::StorageShape predict = {{-2}, {-2}};
    gert::StorageShape label = {{-2}, {-2}};
    gert::StorageShape dout = {{-2}, {-2}};
    gert::StorageShape out;
    ASSERT_EQ(RunInferShape(predict, label, dout, out), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ToVector(out.GetShape()), (std::vector<int64_t>{-2}));
}

TEST_F(SoftMarginLossGradInferShape, dynamic_dim_minus_one_keeps_original_result)
{
    gert::StorageShape predict = {{-1}, {-1}};
    gert::StorageShape label = {{2, 3}, {2, 3}};
    gert::StorageShape dout = {{}, {}};
    gert::StorageShape out;
    ASSERT_EQ(RunInferShape(predict, label, dout, out), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ToVector(out.GetShape()), (std::vector<int64_t>{2, -1}));
}

TEST_F(SoftMarginLossGradInferShape, incompatible_broadcast_still_fails)
{
    gert::StorageShape predict = {{2, 3}, {2, 3}};
    gert::StorageShape label = {{2, 4}, {2, 4}};
    gert::StorageShape dout = {{2, 3}, {2, 3}};
    gert::StorageShape out;
    EXPECT_EQ(RunInferShape(predict, label, dout, out), ge::GRAPH_FAILED);
}

TEST_F(SoftMarginLossGradInferShape, empty_tensor_keeps_shape_and_passes_shape_check)
{
    gert::StorageShape predict = {{0, 3}, {0, 3}};
    gert::StorageShape label = {{0, 3}, {0, 3}};
    gert::StorageShape dout = {{0, 3}, {0, 3}};
    gert::StorageShape out;
    ASSERT_EQ(RunInferShape(predict, label, dout, out), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ToVector(out.GetShape()), (std::vector<int64_t>{0, 3}));
}
