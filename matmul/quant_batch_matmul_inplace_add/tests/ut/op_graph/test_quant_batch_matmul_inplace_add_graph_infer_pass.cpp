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
 * \file test_quant_batch_matmul_inplace_add_graph_infer_pass.cpp
 * \brief QuantBatchMatmulInplaceAdd InferDataType UT (op_graph)
 */

#include <gtest/gtest.h>

#include "base/context_builder/op_infer_datatype_context_builder.h"
#include "op_impl_registry.h"
#include "graph/operator_factory.h"
#include "../../../op_graph/quant_batch_matmul_inplace_add_proto.h"

namespace ops {
ge::graphStatus InferDataTypeForQuantBatchMatmulInplaceAdd(gert::InferDataTypeContext* context);
}

namespace {
constexpr const char* kOpType = "QuantBatchMatmulInplaceAdd";

const auto* GetOpImpl() { return gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType); }

TEST(QuantBatchMatmulInplaceAddGraphInfer, RegistersShapeInference)
{
    const auto* opImpl = GetOpImpl();
    ASSERT_NE(opImpl, nullptr);
    EXPECT_NE(opImpl->infer_shape, nullptr);
}

TEST(QuantBatchMatmulInplaceAddGraphInfer, RegistersYAsBothInputAndOutput)
{
    auto node = ge::OperatorFactory::CreateOperator("inplace_add", kOpType);
    ge::TensorDesc desc(ge::Shape({16, 32}), ge::FORMAT_ND, ge::DT_FLOAT);
    ASSERT_EQ(node.UpdateInputDesc("y", desc), ge::GRAPH_SUCCESS);
    ASSERT_EQ(node.UpdateOutputDesc("y", desc), ge::GRAPH_SUCCESS);
    EXPECT_EQ(node.GetOutputsSize(), 1U);
    EXPECT_EQ(node.GetInputDesc(3U).GetShape().GetDims(), desc.GetShape().GetDims());
    EXPECT_EQ(node.GetOutputDesc(0U).GetShape().GetDims(), desc.GetShape().GetDims());
    EXPECT_EQ(node.GetOutputDesc(0U).GetDataType(), ge::DT_FLOAT);
}

TEST(QuantBatchMatmulInplaceAddGraphInfer, SetsOutputDataTypeToFloat32)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType(kOpType).OpName("qbmmia_infer_dtype");
    builder.IONum(5, 1);
    builder.IOInstanceNum({1, 1, 1, 1, 1}, {1});
    builder.InputTensorDesc(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(2, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(4, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);

    auto holder = builder.Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->SetOutputDataType(0, ge::DT_INT16), ge::GRAPH_SUCCESS);

    ASSERT_EQ(ops::InferDataTypeForQuantBatchMatmulInplaceAdd(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}

TEST(QuantBatchMatmulInplaceAddGraphInfer, RejectsNullContext)
{
    EXPECT_EQ(ops::InferDataTypeForQuantBatchMatmulInplaceAdd(nullptr), ge::GRAPH_FAILED);
}

TEST(QuantBatchMatmulInplaceAddGraphInfer, RejectsContextWithNoWritableOutput)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType(kOpType).OpName("qbmmia_missing_output");
    builder.IONum(1, 1);
    builder.InputTensorDesc(0, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    auto* rawContext = reinterpret_cast<gert::KernelContext*>(context)->GetContext();
    const auto outputSize = rawContext->output_size;
    rawContext->output_size = 0;
    EXPECT_EQ(ops::InferDataTypeForQuantBatchMatmulInplaceAdd(context), ge::GRAPH_FAILED);
    rawContext->output_size = outputSize;
}
} // namespace
