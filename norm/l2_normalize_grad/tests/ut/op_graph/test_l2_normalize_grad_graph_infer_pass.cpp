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
 * \file test_l2_normalize_grad_graph_infer_pass.cpp
 * \brief L2NormalizeGrad InferDataType UT: x/y/dy dtype 一致且属于支持集合。
 */

#include <gtest/gtest.h>
#include "base/context_builder/op_infer_datatype_context_builder.h"
#include "../../../op_graph/l2_normalize_grad_graph_infer.h"

namespace {
void CheckDtype(ge::DataType x, ge::DataType y, ge::DataType dy, ge::graphStatus expected)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("L2NormalizeGrad").OpName("l2_normalize_grad_dtype").IONum(3, 1);
    builder.InputTensorDesc(0, x, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, y, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(2, dy, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    ASSERT_NE(holder.GetContext(), nullptr);
    ASSERT_EQ(holder.GetContext()->SetOutputDataType(0, ge::DT_UNDEFINED), ge::GRAPH_SUCCESS);
    ASSERT_EQ(ops::InferDataType4L2NormalizeGrad(holder.GetContext()), expected);
    if (expected == ge::GRAPH_SUCCESS) {
        EXPECT_EQ(holder.GetContext()->GetOutputDataType(0), x);
    }
}
} // namespace

TEST(L2NormalizeGradGraphInfer, PreservesMatchingInputDataTypes)
{
    CheckDtype(ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::GRAPH_SUCCESS);
    CheckDtype(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::GRAPH_SUCCESS);
}

// y、dy 的 dtype 与 x 不一致时，InferDataType 应拒收，而不是只把 x 的 dtype 复制给 dx。
TEST(L2NormalizeGradGraphInfer, RejectsMismatchedInputDataTypes)
{
    CheckDtype(ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT, ge::GRAPH_FAILED);
    CheckDtype(ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, ge::GRAPH_FAILED);
    CheckDtype(ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::GRAPH_FAILED);
}

TEST(L2NormalizeGradGraphInfer, RejectsUnsupportedInputDataType)
{
    CheckDtype(ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::GRAPH_FAILED);
    CheckDtype(ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::GRAPH_FAILED);
}
