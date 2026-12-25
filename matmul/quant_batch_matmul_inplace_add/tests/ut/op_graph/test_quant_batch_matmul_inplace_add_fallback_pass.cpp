/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <vector>
#include <gtest/gtest.h>
#include "base/context_builder/op_kernel_run_context_builder.h"
#include "op_fallback.h"

namespace {
using Tensors = std::array<const gert::Tensor*, 5>;
struct InplaceCall {
    Tensors tensors{};
    bool transposeX1 = false;
    bool transposeX2 = false;
    int64_t groupSize = -1;
    int count = 0;
    ge::graphStatus status = ge::GRAPH_SUCCESS;
} call;

ge::graphStatus CaptureCall(const char* api, gert::OpExecuteContext*, const gert::Tensor* x1, const gert::Tensor* x2,
                            const gert::Tensor* x1Scale, const gert::Tensor* x2Scale, const gert::Tensor* yRef,
                            bool transposeX1, bool transposeX2, int64_t groupSize)
{
    EXPECT_STREQ(api, "aclnnQuantBatchMatmulInplaceAdd");
    call.tensors = {x1, x2, x1Scale, x2Scale, yRef};
    call.transposeX1 = transposeX1;
    call.transposeX2 = transposeX2;
    call.groupSize = groupSize;
    ++call.count;
    return call.status;
}

// Keep the production registration intact and capture only the adapter's ACLNN call.
struct FallbackRegistration {
    template <typename Func>
    Func OpExecuteFunc(Func func) const
    {
        return func;
    }
};
} // namespace

#pragma push_macro("CANN_OPS_OPB_SYN_EXEC_ACLNN")
#pragma push_macro("IMPL_OP")
#undef CANN_OPS_OPB_SYN_EXEC_ACLNN
#undef IMPL_OP
#define CANN_OPS_OPB_SYN_EXEC_ACLNN(ctx, api, ...) CaptureCall(#api, ctx, __VA_ARGS__)
#define IMPL_OP(opType) \
    static const auto executeForTest = FallbackRegistration {}
#include "../../../op_graph/quant_batch_matmul_inplace_add_fallback.cpp"
#pragma pop_macro("IMPL_OP")
#pragma pop_macro("CANN_OPS_OPB_SYN_EXEC_ACLNN")

namespace {
class QuantBatchMatmulInplaceAddFallback : public testing::Test {
protected:
    void SetUp() override { call = InplaceCall{}; }

    ge::graphStatus Run(gert::Tensor* optionalScale, bool withAttrs, bool missingAttrs = false)
    {
        gert::OpKernelContextBuilder builder;
        builder.OpType("QuantBatchMatmulInplaceAdd").OpName("inplace_add_fallback");
        builder.IOInstanceNum({1, 1, 1, 1, optionalScale ? 1U : 0U}, {1});
        std::vector<void*> inputs{x1, x2, x2Scale, &yRef};
        if (optionalScale != nullptr) {
            inputs.push_back(optionalScale);
        }
        const auto inputType = optionalScale ? ge::DT_FLOAT8_E4M3FN : ge::DT_HIFLOAT8;
        const auto scaleType = optionalScale ? ge::DT_FLOAT8_E8M0 : ge::DT_FLOAT;
        const std::array<ge::DataType, 5> types{inputType, inputType, scaleType, ge::DT_FLOAT, scaleType};
        for (size_t i = 0; i < inputs.size(); ++i) {
            builder.InputTensorDesc(i, types[i], ge::FORMAT_ND, ge::FORMAT_ND);
        }
        builder.OutputTensorDesc(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
        inputs.push_back(&yRef);
        inputs.resize(inputs.size() + static_cast<size_t>(gert::OpExecuteInputExtendIndex::kNum), nullptr);
        builder.Inputs(inputs).Outputs({nullptr});
        if (withAttrs) {
            builder.AppendAttr(false).AppendAttr(true).AppendAttr(int64_t{32});
        }
        auto holder = builder.Build();
        if (missingAttrs) {
            holder.GetContext()->GetContext()->compute_node_info = nullptr;
        }
        return fallback::executeForTest(reinterpret_cast<gert::OpExecuteContext*>(holder.GetContext()));
    }

    gert::Tensor activation, weight, scale, x1Scale, yRef;
    gert::Tensor* x1 = &activation;
    gert::Tensor* x2 = &weight;
    gert::Tensor* x2Scale = &scale;
};

TEST_F(QuantBatchMatmulInplaceAddFallback, PreservesRefAndReordersScales)
{
    ASSERT_EQ(Run(&x1Scale, true), ge::GRAPH_SUCCESS);
    EXPECT_EQ(call.count, 1);
    EXPECT_EQ(call.tensors, (Tensors{x1, x2, &x1Scale, x2Scale, &yRef}));
    EXPECT_FALSE(call.transposeX1);
    EXPECT_TRUE(call.transposeX2);
    EXPECT_EQ(call.groupSize, 32);
}

TEST_F(QuantBatchMatmulInplaceAddFallback, UsesDefaultsWithoutOptionalScaleOrAttributes)
{
    ASSERT_EQ(Run(nullptr, false), ge::GRAPH_SUCCESS);
    EXPECT_EQ(call.tensors, (Tensors{x1, x2, nullptr, x2Scale, &yRef}));
    EXPECT_FALSE(call.transposeX1);
    EXPECT_FALSE(call.transposeX2);
    EXPECT_EQ(call.groupSize, 0);
}

TEST_F(QuantBatchMatmulInplaceAddFallback, RejectsIncompleteContextBeforeDispatch)
{
    EXPECT_EQ(fallback::executeForTest(nullptr), ge::GRAPH_FAILED);
    for (auto** input : {&x1, &x2, &x2Scale}) {
        auto* saved = *input;
        *input = nullptr;
        EXPECT_EQ(Run(nullptr, true), ge::GRAPH_FAILED);
        *input = saved;
    }
    EXPECT_EQ(Run(nullptr, true, true), ge::GRAPH_FAILED);
    EXPECT_EQ(call.count, 0);
}

TEST_F(QuantBatchMatmulInplaceAddFallback, PropagatesExecutionFailure)
{
    call.status = ge::GRAPH_PARAM_INVALID;
    EXPECT_EQ(Run(&x1Scale, true), ge::GRAPH_FAILED);
    EXPECT_EQ(call.count, 1);
}
} // namespace
