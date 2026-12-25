/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include <gtest/gtest.h>
#include "base/context_builder/op_kernel_run_context_builder.h"
#include "op_fallback.h"
#include "graph/operator_factory.h"
#include "../../../op_graph/trans_quant_param_v2_proto.h"

namespace {
struct TransQuantCall {
    const gert::Tensor* scale = nullptr;
    const gert::Tensor* offset = nullptr;
    const gert::Tensor* output = nullptr;
    int64_t roundMode = -1;
    int count = 0;
    ge::graphStatus status = ge::GRAPH_SUCCESS;
} call;

ge::graphStatus CaptureCall(const char* api, gert::OpExecuteContext*, const gert::Tensor* scale,
                            const gert::Tensor* offset, int64_t roundMode, const gert::Tensor* output)
{
    EXPECT_STREQ(api, "aclnnTransQuantParamV3");
    call.scale = scale;
    call.offset = offset;
    call.output = output;
    call.roundMode = roundMode;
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
#include "../../../op_graph/trans_quant_param_v2_fallback.cpp"
#pragma pop_macro("IMPL_OP")
#pragma pop_macro("CANN_OPS_OPB_SYN_EXEC_ACLNN")

namespace {
class TransQuantParamV2Fallback : public testing::Test {
protected:
    void SetUp() override { call = TransQuantCall{}; }

    ge::graphStatus Run(gert::Tensor* scaleInput, gert::Tensor* offsetInput, gert::Tensor* result,
                        bool missingAttrs = false)
    {
        gert::OpKernelContextBuilder builder;
        builder.OpType("TransQuantParamV2").OpName("trans_quant_param_fallback");
        builder.IOInstanceNum({1, offsetInput ? 1U : 0U}, {1});
        builder.InputTensorDesc(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
        std::vector<void*> inputs{scaleInput};
        if (offsetInput != nullptr) {
            builder.InputTensorDesc(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
            inputs.push_back(offsetInput);
        }
        builder.OutputTensorDesc(0, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND);
        inputs.push_back(result);
        inputs.resize(inputs.size() + static_cast<size_t>(gert::OpExecuteInputExtendIndex::kNum), nullptr);
        builder.Inputs(inputs).Outputs({nullptr});
        if (roundMode >= 0) {
            builder.AppendAttr(roundMode);
        }
        auto holder = builder.Build();
        if (missingAttrs) {
            holder.GetContext()->GetContext()->compute_node_info = nullptr;
        }
        return fallback::executeForTest(reinterpret_cast<gert::OpExecuteContext*>(holder.GetContext()));
    }

    gert::Tensor scale, offset, output;
    int64_t roundMode = -1;
};

TEST_F(TransQuantParamV2Fallback, ForwardsOptionalOffsetAndRoundMode)
{
    ge::op::TransQuantParamV2 op("trans_quant_round");
    op.set_attr_round_mode(1);
    roundMode = op.get_attr_round_mode();
    ASSERT_EQ(Run(&scale, &offset, &output), ge::GRAPH_SUCCESS);
    EXPECT_EQ(call.count, 1);
    EXPECT_EQ(call.scale, &scale);
    EXPECT_EQ(call.offset, &offset);
    EXPECT_EQ(call.output, &output);
    EXPECT_EQ(call.roundMode, 1);
}

TEST_F(TransQuantParamV2Fallback, MissingOffsetAndRoundModeUseDefaults)
{
    auto registered = ge::OperatorFactory::CreateOperator("trans_quant", "TransQuantParamV2");
    ASSERT_EQ(registered.GetOutputsSize(), 1U);
    ge::op::TransQuantParamV2 op("trans_quant_default");
    ASSERT_EQ(Run(&scale, nullptr, &output), ge::GRAPH_SUCCESS);
    EXPECT_EQ(call.offset, nullptr);
    EXPECT_EQ(call.output, &output);
    EXPECT_EQ(call.roundMode, 0);
    EXPECT_EQ(call.roundMode, op.get_attr_round_mode());
}

TEST_F(TransQuantParamV2Fallback, RejectsIncompleteContextBeforeDispatch)
{
    EXPECT_EQ(fallback::executeForTest(nullptr), ge::GRAPH_FAILED);
    EXPECT_EQ(Run(nullptr, &offset, &output), ge::GRAPH_FAILED);
    EXPECT_EQ(Run(&scale, nullptr, nullptr), ge::GRAPH_FAILED);
    EXPECT_EQ(Run(&scale, nullptr, &output, true), ge::GRAPH_FAILED);
    EXPECT_EQ(call.count, 0);
}

TEST_F(TransQuantParamV2Fallback, PropagatesExecutionFailure)
{
    call.status = ge::GRAPH_PARAM_INVALID;
    EXPECT_EQ(Run(&scale, nullptr, &output), ge::GRAPH_FAILED);
    EXPECT_EQ(call.count, 1);
}
} // namespace
