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

#include "op_infer_datatype_context_builder.h"

namespace ops {
ge::graphStatus InferDataTypeChunkLoss(gert::InferDataTypeContext* context);
} // namespace ops

namespace {
void CheckInferDataType(ge::DataType hiddenDtype)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("ChunkLoss").OpName("ChunkLoss").IONum(3, 4);
    builder.InputTensorDesc(0, hiddenDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, hiddenDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(1, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(2, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(3, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);

    EXPECT_EQ(ops::InferDataTypeChunkLoss(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_FLOAT);
    EXPECT_EQ(context->GetOutputDataType(2), ge::DT_FLOAT);
    EXPECT_EQ(context->GetOutputDataType(3), hiddenDtype);
}
} // namespace

TEST(ChunkLossGraphInfer, InferDataTypeFp16) { CheckInferDataType(ge::DT_FLOAT16); }

TEST(ChunkLossGraphInfer, InferDataTypeBf16) { CheckInferDataType(ge::DT_BF16); }
