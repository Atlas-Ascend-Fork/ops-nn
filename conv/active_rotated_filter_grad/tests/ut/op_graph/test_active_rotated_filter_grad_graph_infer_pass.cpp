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

namespace ops {
ge::graphStatus InferDataTypeActiveRotatedFilterGrad(gert::InferDataTypeContext* context);
} // namespace ops

class ActiveRotatedFilterGradInferDataTypeTest : public testing::TestWithParam<ge::DataType> {};

TEST_P(ActiveRotatedFilterGradInferDataTypeTest, PropagatesInputType)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("ActiveRotatedFilterGrad").OpName("ActiveRotatedFilterGrad").IONum(2, 1);
    builder.InputTensorDesc(0, GetParam(), ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->SetOutputDataType(0, ge::DT_UNDEFINED), ge::GRAPH_SUCCESS);
    ASSERT_EQ(ops::InferDataTypeActiveRotatedFilterGrad(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), GetParam());
}

INSTANTIATE_TEST_SUITE_P(ActiveRotatedFilterGradTypes, ActiveRotatedFilterGradInferDataTypeTest,
                         testing::Values(ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT32));
