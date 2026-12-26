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
#include "base/registry/op_impl_space_registry_v2.h"

namespace {
void CheckDataType(const gert::OpImplKernelRegistry::OpImplFunctionsV2* impl, ge::DataType x1Dtype,
                   ge::DataType x2Dtype)
{
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_datatype, nullptr);
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("BroadcastGradientArgs").OpName("broadcast_gradient_args_dtype").IONum(2, 2);
    builder.IOInstanceNum({1, 1}, {1, 1});
    builder.InputTensorDesc(0, x1Dtype, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, x2Dtype, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(1, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->SetOutputDataType(0, ge::DT_UNDEFINED), ge::GRAPH_SUCCESS);
    ASSERT_EQ(context->SetOutputDataType(1, ge::DT_UNDEFINED), ge::GRAPH_SUCCESS);
    ASSERT_EQ(impl->infer_datatype(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), x1Dtype);
    EXPECT_EQ(context->GetOutputDataType(1), x2Dtype);
}
} // namespace

TEST(BroadcastGradientArgsInferDataTypeTest, inferDataType)
{
    gert::OpImplSpaceRegistryV2 registry;
    gert::OppSoDesc graphSo({ge::AscendString(BROADCAST_GRADIENT_ARGS_GRAPH_REGISTRY_SO)},
                            "broadcast_gradient_args_graph_ut");
    ASSERT_EQ(registry.AddSoToRegistry(graphSo), ge::GRAPH_SUCCESS);
    const auto* impl = registry.GetOpImpl("BroadcastGradientArgs");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_datatype, nullptr);
    CheckDataType(impl, ge::DT_INT32, ge::DT_INT32);
    CheckDataType(impl, ge::DT_INT64, ge::DT_INT64);
}
