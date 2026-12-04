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
ge::graphStatus InferDataTypeHardSigmoid(gert::InferDataTypeContext* context);
} // namespace ops

namespace {
void CheckInferDataType(ge::DataType inputDtype, ge::graphStatus expectedStatus, ge::DataType expectedOutput)
{
    SCOPED_TRACE(static_cast<int>(inputDtype));
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("HardSigmoid").OpName("hard_sigmoid").IONum(1, 1);
    builder.InputTensorDesc(0, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->SetOutputDataType(0, ge::DT_UNDEFINED), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ops::InferDataTypeHardSigmoid(context), expectedStatus);
    EXPECT_EQ(context->GetOutputDataType(0), expectedOutput);
}

TEST(HardSigmoidGraphInfer, PropagatesSupportedDtypes)
{
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_INT32}) {
        CheckInferDataType(dtype, ge::GRAPH_SUCCESS, dtype);
    }
}

TEST(HardSigmoidGraphInfer, RejectsUnsupportedDtypesBeforeSettingOutput)
{
    for (auto dtype : {ge::DT_BOOL, ge::DT_COMPLEX128, ge::DT_INT8}) {
        CheckInferDataType(dtype, ge::GRAPH_FAILED, ge::DT_UNDEFINED);
    }
}
} // namespace
