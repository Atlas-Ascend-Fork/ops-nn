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
#include <dlfcn.h>
#include "base/context_builder/op_infer_datatype_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"

namespace {

constexpr const char* OP_TYPE = "BN3DTrainingReduceGrad";
constexpr ge::graphStatus ENV_FAILURE_STATUS = static_cast<ge::graphStatus>(ge::GRAPH_FAILED - 1U);
constexpr ge::graphStatus CONTEXT_FAILURE_STATUS = static_cast<ge::graphStatus>(ge::GRAPH_FAILED - 2U);

const gert::OpImplKernelRegistry::OpImplFunctionsV2* GetRegisteredImpl()
{
    static void* soPin = dlopen(BN3_D_TRAINING_REDUCE_GRAD_GRAPH_REGISTRY_SO, RTLD_NOW | RTLD_NODELETE);
    static std::shared_ptr<gert::OpImplSpaceRegistryV2> registryHolder = [] {
        auto registry = std::make_shared<gert::OpImplSpaceRegistryV2>();
        gert::OppSoDesc graphSo({ge::AscendString(BN3_D_TRAINING_REDUCE_GRAD_GRAPH_REGISTRY_SO)},
                                "bn3_d_training_reduce_grad_graph_ut");
        if (registry->AddSoToRegistry(graphSo) != ge::GRAPH_SUCCESS) {
            return std::shared_ptr<gert::OpImplSpaceRegistryV2>();
        }
        return registry;
    }();
    if (registryHolder == nullptr || soPin == nullptr) {
        return nullptr;
    }
    return registryHolder->GetOpImpl(OP_TYPE);
}

ge::graphStatus RunInferDataType(ge::DataType gradsDtype, ge::DataType xDtype, ge::DataType paramDtype,
                                 ge::DataType* outDtype, bool withOutput = true)
{
    const auto* impl = GetRegisteredImpl();
    if (impl == nullptr || impl->infer_datatype == nullptr) {
        return ENV_FAILURE_STATUS;
    }
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType(OP_TYPE).OpName("bn3_d_training_reduce_grad_dtype");
    if (withOutput) {
        builder.IONum(7, 1);
    } else {
        builder.IOInstanceNum({1, 1, 1, 1, 1, 1, 1}, {0});
    }
    builder.InputTensorDesc(0, gradsDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, xDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    for (size_t i = 2; i < 7; ++i) {
        builder.InputTensorDesc(i, paramDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    if (withOutput) {
        builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    auto holder = builder.Build();
    auto* context = holder.GetContext();
    if (context == nullptr) {
        return CONTEXT_FAILURE_STATUS;
    }
    const auto ret = static_cast<ge::graphStatus>(impl->infer_datatype(context));
    if (outDtype != nullptr && withOutput) {
        *outDtype = context->GetOutputDataType(0);
    }
    return ret;
}

} // namespace

TEST(BN3DTrainingReduceGradGraphInfer, RegisteredInferDataType)
{
    const auto* impl = GetRegisteredImpl();
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_datatype, nullptr);
}

TEST(BN3DTrainingReduceGradGraphInfer, SameDtypeFp16OutputsFp16)
{
    ge::DataType out = ge::DT_UNDEFINED;
    ASSERT_EQ(RunInferDataType(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, &out), ge::GRAPH_SUCCESS);
    EXPECT_EQ(out, ge::DT_FLOAT16);
}

TEST(BN3DTrainingReduceGradGraphInfer, SameDtypeFp32OutputsFp32)
{
    ge::DataType out = ge::DT_UNDEFINED;
    ASSERT_EQ(RunInferDataType(ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, &out), ge::GRAPH_SUCCESS);
    EXPECT_EQ(out, ge::DT_FLOAT);
}

TEST(BN3DTrainingReduceGradGraphInfer, SameDtypeBf16OutputsBf16)
{
    ge::DataType out = ge::DT_UNDEFINED;
    ASSERT_EQ(RunInferDataType(ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT, &out), ge::GRAPH_SUCCESS);
    EXPECT_EQ(out, ge::DT_BF16);
}

TEST(BN3DTrainingReduceGradGraphInfer, GradsDtypeUnsupportedRejected)
{
    EXPECT_EQ(RunInferDataType(ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT, nullptr), ge::GRAPH_FAILED);
}

TEST(BN3DTrainingReduceGradGraphInfer, GradsXDtypeMismatchRejected)
{
    EXPECT_EQ(RunInferDataType(ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, nullptr), ge::GRAPH_FAILED);
}

TEST(BN3DTrainingReduceGradGraphInfer, ParamDtypeNotFloatRejected)
{
    EXPECT_EQ(RunInferDataType(ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, nullptr), ge::GRAPH_FAILED);
}

TEST(BN3DTrainingReduceGradGraphInfer, MissingOutputSlotRejected)
{
    EXPECT_EQ(RunInferDataType(ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, nullptr, false), ge::GRAPH_FAILED);
}
