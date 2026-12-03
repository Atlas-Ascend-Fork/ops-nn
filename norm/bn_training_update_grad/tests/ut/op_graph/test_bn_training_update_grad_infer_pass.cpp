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
 * \file test_bn_training_update_grad_infer_pass.cpp
 * \brief BNTrainingUpdateGrad InferDataType UT (op_graph)
 */

#include <gtest/gtest.h>
#include "base/context_builder/op_infer_datatype_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"

namespace ops {
ge::graphStatus BNTrainingUpdateGradInferDataType(gert::InferDataTypeContext* context);
}

namespace {
void CheckStatisticsTypes(ge::DataType meanType, ge::DataType varianceType, ge::graphStatus expected)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("BNTrainingUpdateGrad");
    builder.OpName("BNTrainingUpdateGrad");
    builder.IONum(4, 2);
    builder.InputTensorDesc(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(2, meanType, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(3, varianceType, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(1, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::BNTrainingUpdateGradInferDataType(context), expected);
    if (expected == ge::GRAPH_SUCCESS) {
        EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
        EXPECT_EQ(context->GetOutputDataType(1), ge::DT_FLOAT);
    }
}
} // namespace

TEST(BNTrainingUpdateGradGraphInfer, AcceptFloat32Statistics)
{
    CheckStatisticsTypes(ge::DT_FLOAT, ge::DT_FLOAT, ge::GRAPH_SUCCESS);
}

TEST(BNTrainingUpdateGradGraphInfer, RejectFloat16Mean)
{
    CheckStatisticsTypes(ge::DT_FLOAT16, ge::DT_FLOAT, ge::GRAPH_FAILED);
}

TEST(BNTrainingUpdateGradGraphInfer, RejectFloat16Variance)
{
    CheckStatisticsTypes(ge::DT_FLOAT, ge::DT_FLOAT16, ge::GRAPH_FAILED);
}

TEST(BNTrainingUpdateGradGraphInfer, RegisteredInferDataType)
{
    auto registry = std::make_shared<gert::OpImplSpaceRegistryV2>();
    gert::OppSoDesc graphSo({ge::AscendString(BN_TRAINING_UPDATE_GRAD_GRAPH_REGISTRY_SO)},
                            "bn_training_update_grad_graph_ut");
    ASSERT_EQ(registry->AddSoToRegistry(graphSo), ge::GRAPH_SUCCESS);
    const auto* impl = registry->GetOpImpl("BNTrainingUpdateGrad");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_datatype, nullptr);
}
