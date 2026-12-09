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
 * \file test_hardmax_graph_infer_pass.cpp
 * \brief HardMax graph InferDataType UT
 */

#include <gtest/gtest.h>
#include "base/context_builder/op_infer_datatype_context_builder.h"

namespace ops {
ge::graphStatus InferDataType4HardMax(gert::InferDataTypeContext* context);
} // namespace ops

namespace {

class HardMaxGraphInferDataTypeTest : public testing::TestWithParam<ge::DataType> {};

} // namespace

// 输出 dtype 跟随输入 x，float16 / float32 均推导成功
TEST_P(HardMaxGraphInferDataTypeTest, inferdtypeFollowsInput)
{
    ge::DataType x_dtype = GetParam();
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("HardMax").OpName("hardmax_dtype").IONum(1, 1);
    builder.InputTensorDesc(0, x_dtype, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    ASSERT_NE(holder.GetContext(), nullptr);
    ASSERT_EQ(holder.GetContext()->SetOutputDataType(0, ge::DT_UNDEFINED), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ops::InferDataType4HardMax(holder.GetContext()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(holder.GetContext()->GetOutputDataType(0), x_dtype);
}

INSTANTIATE_TEST_SUITE_P(HardMaxGraphInferDataTypeSuite, HardMaxGraphInferDataTypeTest,
                         testing::Values(ge::DT_FLOAT16, ge::DT_FLOAT));

// 输入 dtype 不在 float16 / float32 白名单内时推导失败
class HardMaxGraphInferDataTypeUnsupportedTest : public testing::TestWithParam<ge::DataType> {};

TEST_P(HardMaxGraphInferDataTypeUnsupportedTest, inferdtypeUnsupportedDtypeFailed)
{
    ge::DataType x_dtype = GetParam();
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("HardMax").OpName("hardmax_dtype").IONum(1, 1);
    builder.InputTensorDesc(0, x_dtype, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    ASSERT_NE(holder.GetContext(), nullptr);
    EXPECT_EQ(ops::InferDataType4HardMax(holder.GetContext()), ge::GRAPH_FAILED);
}

INSTANTIATE_TEST_SUITE_P(HardMaxGraphInferDataTypeUnsupportedSuite, HardMaxGraphInferDataTypeUnsupportedTest,
                         testing::Values(ge::DT_INT32, ge::DT_BF16));
