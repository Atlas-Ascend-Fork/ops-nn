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
#include "base/context_builder/op_infer_datatype_context_builder.h"
#include "../../../op_graph/poisson_nll_loss_graph_infer.h"

namespace {
void CheckDtype(ge::DataType inputDtype, ge::DataType targetDtype, ge::graphStatus expected)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("PoissonNllLoss").OpName("poisson_nll_loss_dtype").IONum(2, 1);
    builder.InputTensorDesc(0, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, targetDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    ASSERT_NE(holder.GetContext(), nullptr);
    ASSERT_EQ(holder.GetContext()->SetOutputDataType(0, ge::DT_UNDEFINED), ge::GRAPH_SUCCESS);
    ASSERT_EQ(ops::InferDataType4PoissonNllLoss(holder.GetContext()), expected);
    if (expected == ge::GRAPH_SUCCESS) {
        EXPECT_EQ(holder.GetContext()->GetOutputDataType(0), inputDtype);
    }
}
} // namespace

TEST(PoissonNllLossGraphInfer, infer_datatype_consistent_accepted)
{
    CheckDtype(ge::DT_FLOAT, ge::DT_FLOAT, ge::GRAPH_SUCCESS);
    CheckDtype(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::GRAPH_SUCCESS);
}

TEST(PoissonNllLossGraphInfer, infer_datatype_mismatch_rejected)
{
    CheckDtype(ge::DT_FLOAT, ge::DT_FLOAT16, ge::GRAPH_FAILED);
    CheckDtype(ge::DT_FLOAT16, ge::DT_FLOAT, ge::GRAPH_FAILED);
}

TEST(PoissonNllLossGraphInfer, infer_datatype_unsupported_rejected)
{
    CheckDtype(ge::DT_INT32, ge::DT_INT32, ge::GRAPH_FAILED);
}

TEST(PoissonNllLossGraphInfer, null_context_rejected)
{
    EXPECT_EQ(ops::InferDataType4PoissonNllLoss(nullptr), ge::GRAPH_FAILED);
}
