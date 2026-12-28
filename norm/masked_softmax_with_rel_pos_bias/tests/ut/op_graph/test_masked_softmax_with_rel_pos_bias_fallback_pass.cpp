/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "exe_graph/runtime/tensor.h"
#include "exe_graph/runtime/runtime_attrs.h"
#include "exe_graph/runtime/compute_node_info.h"
#include "exe_graph/runtime/op_execute_context.h"
#include "ge/ge_api_types.h"
#include "graph/types.h"

extern "C" {
#include "exe_graph/runtime/kernel_run_context.h"
}

#include "op_fallback.h"

namespace {
struct ExecRecord {
    int32_t callCount = 0;
    std::string apiName;
    const gert::Tensor* x = nullptr;
    const gert::Tensor* attenMask = nullptr;
    const gert::Tensor* relativePosBias = nullptr;
    double scaleValue = 0.0;
    int64_t innerPrecisionMode = -1;
    const gert::Tensor* y = nullptr;
    ge::graphStatus retToReturn = ge::GRAPH_SUCCESS;

    void Reset()
    {
        callCount = 0;
        apiName.clear();
        x = nullptr;
        attenMask = nullptr;
        relativePosBias = nullptr;
        scaleValue = 0.0;
        innerPrecisionMode = -1;
        y = nullptr;
        retToReturn = ge::GRAPH_SUCCESS;
    }
};

ExecRecord g_record;

ge::graphStatus StubExecAclnn(gert::OpExecuteContext* ctx, const char* apiName, const gert::Tensor* x,
                              const gert::Tensor* attenMask, const gert::Tensor* relativePosBias, double scaleValue,
                              int64_t innerPrecisionMode, const gert::Tensor* y)
{
    (void)ctx;
    auto& record = g_record;
    ++record.callCount;
    record.apiName = apiName;
    record.x = x;
    record.attenMask = attenMask;
    record.relativePosBias = relativePosBias;
    record.scaleValue = scaleValue;
    record.innerPrecisionMode = innerPrecisionMode;
    record.y = y;
    return record.retToReturn;
}

struct IgnoreFallbackRegistration {
    template <typename Function>
    bool OpExecuteFunc(Function) const
    {
        return true;
    }
};
} // namespace

#pragma push_macro("CANN_OPS_OPB_SYN_EXEC_ACLNN")
#pragma push_macro("IMPL_OP")
#undef CANN_OPS_OPB_SYN_EXEC_ACLNN
#undef IMPL_OP
#define CANN_OPS_OPB_SYN_EXEC_ACLNN(ctx, aclnnApi, ...) StubExecAclnn((ctx), #aclnnApi, ##__VA_ARGS__)
#define IMPL_OP(opType) \
    static const bool kMaskedSoftmaxFallbackTestRegistration = IgnoreFallbackRegistration {}
#include "../../../op_graph/masked_softmax_with_rel_pos_bias_fallback.cpp"
#pragma pop_macro("IMPL_OP")
#pragma pop_macro("CANN_OPS_OPB_SYN_EXEC_ACLNN")

#include "compute_node_info_faker.h"

using namespace fallback;
using namespace ge;

namespace {
gert::Tensor MakeTensor(std::initializer_list<int64_t> dims, DataType dtype, Format format = FORMAT_ND)
{
    gert::StorageShape storageShape{dims, dims};
    gert::StorageFormat storageFormat;
    storageFormat.SetOriginFormat(format);
    storageFormat.SetStorageFormat(format);
    void* dummyAddr = reinterpret_cast<void*>(0xDEADBEEF);
    return gert::Tensor(storageShape, storageFormat, gert::kOnDeviceHbm, dtype, dummyAddr);
}

struct MockExecContext {
    std::vector<uint8_t> buffer;
    std::vector<gert::Chain*> chains;
    gert::OpExecuteContext* ctx = nullptr;

    MockExecContext(const std::vector<gert::Tensor*>& inputs, const std::vector<gert::Tensor*>& outputs,
                    void* computeNodeInfo)
    {
        const size_t numInputs = inputs.size();
        const size_t numOutputs = outputs.size();
        constexpr size_t kExtendInputs = static_cast<size_t>(gert::OpExecuteInputExtendIndex::kNum);
        constexpr size_t kExtendOutputs = static_cast<size_t>(gert::OpExecuteOutputIndex::kNum);
        const size_t totalValues = numInputs + numOutputs + kExtendInputs + kExtendOutputs;
        const size_t ctxSize = sizeof(KernelRunContext) + (totalValues > 1 ? (totalValues - 1) * sizeof(void*) : 0);
        buffer.resize(ctxSize);
        std::memset(buffer.data(), 0, ctxSize);

        auto krc = reinterpret_cast<KernelRunContext*>(buffer.data());
        krc->input_size = numInputs + numOutputs + kExtendInputs;
        krc->output_size = kExtendOutputs;
        krc->compute_node_info = computeNodeInfo;
        krc->kernel_extend_info = nullptr;
        krc->output_start = nullptr;
        for (size_t i = 0; i < numInputs; ++i) {
            krc->values[i] = MakeChainOrNull(inputs[i]);
        }
        for (size_t i = 0; i < numOutputs; ++i) {
            krc->values[numInputs + i] = MakeChainOrNull(outputs[i]);
        }
        ctx = reinterpret_cast<gert::OpExecuteContext*>(buffer.data());
    }

    ~MockExecContext()
    {
        for (auto* chain : chains) {
            chain->Set(nullptr, nullptr);
            delete chain;
        }
    }

private:
    AsyncAnyValue* MakeChainOrNull(gert::Tensor* tensor)
    {
        if (tensor == nullptr) {
            return nullptr;
        }
        auto* chain = new gert::Chain();
        chains.push_back(chain);
        chain->Set(tensor, nullptr);
        return reinterpret_cast<AsyncAnyValue*>(chain);
    }
};

struct FallbackCaseEnv {
    gert::ComputeNodeInfoFaker faker;
    void* nodeInfo = nullptr;
    gert::Tensor x = MakeTensor({2, 1, 4, 4}, DT_FLOAT16);
    gert::Tensor attenMask = MakeTensor({1, 4, 4}, DT_FLOAT16);
    gert::Tensor relativePosBias = MakeTensor({1, 4, 4}, DT_FLOAT16);
    gert::Tensor y = MakeTensor({2, 1, 4, 4}, DT_FLOAT16);
    std::unique_ptr<MockExecContext> context;

    FallbackCaseEnv(bool hasAttenMask, size_t attrCount, float scaleValue, int64_t innerPrecisionMode)
    {
        std::vector<uint32_t> instanceNums = {1, hasAttenMask ? 1U : 0U, 1U};
        faker.NodeType("MaskedSoftmaxWithRelPosBias").IrInstanceNum(instanceNums, {1});
        faker.InputTd(0, DT_FLOAT16, FORMAT_ND, FORMAT_ND);
        if (hasAttenMask) {
            faker.InputTd(1, DT_FLOAT16, FORMAT_ND, FORMAT_ND);
        }
        faker.InputTd(2, DT_FLOAT16, FORMAT_ND, FORMAT_ND);
        faker.OutputTd(0, DT_FLOAT16, FORMAT_ND, FORMAT_ND);
        if (attrCount >= 1) {
            faker.AppendFloatAttr(scaleValue);
        }
        if (attrCount >= 2) {
            faker.AppendAttr(innerPrecisionMode);
        }
        nodeInfo = const_cast<void*>(faker.Build());
        std::vector<gert::Tensor*> inputs = {&x};
        if (hasAttenMask) {
            inputs.push_back(&attenMask);
        }
        inputs.push_back(&relativePosBias);
        context = std::make_unique<MockExecContext>(inputs, std::vector<gert::Tensor*>{&y}, nodeInfo);
    }
};
} // namespace

class MaskedSoftmaxFallbackTest : public ::testing::Test {
protected:
    void SetUp() override { g_record.Reset(); }
};

TEST_F(MaskedSoftmaxFallbackTest, MissingOptionalAttrsUseOpdefDefaults)
{
    FallbackCaseEnv env(true, 0, 99.0f, 1);
    EXPECT_EQ(MaskedSoftmaxWithRelPosBiasHostExecuteFunc(env.context->ctx), GRAPH_SUCCESS);
    const auto& record = g_record;
    ASSERT_EQ(record.callCount, 1);
    EXPECT_EQ(record.apiName, "aclnnMaskedSoftmaxWithRelPosBias");
    EXPECT_EQ(record.x, &env.x);
    EXPECT_EQ(record.attenMask, &env.attenMask);
    EXPECT_EQ(record.relativePosBias, &env.relativePosBias);
    EXPECT_DOUBLE_EQ(record.scaleValue, 1.0);
    EXPECT_EQ(record.innerPrecisionMode, 0);
    EXPECT_EQ(record.y, &env.y);
}

TEST_F(MaskedSoftmaxFallbackTest, MissingInnerPrecisionModeFallsBackToZero)
{
    FallbackCaseEnv env(false, 1, 0.5f, 1);
    EXPECT_EQ(MaskedSoftmaxWithRelPosBiasHostExecuteFunc(env.context->ctx), GRAPH_SUCCESS);
    const auto& record = g_record;
    ASSERT_EQ(record.callCount, 1);
    EXPECT_EQ(record.attenMask, nullptr);
    EXPECT_DOUBLE_EQ(record.scaleValue, 0.5);
    EXPECT_EQ(record.innerPrecisionMode, 0);
}

TEST_F(MaskedSoftmaxFallbackTest, ExplicitAttrsAreForwarded)
{
    FallbackCaseEnv env(false, 2, 2.5f, 1);
    g_record.retToReturn = GRAPH_FAILED;
    EXPECT_EQ(MaskedSoftmaxWithRelPosBiasHostExecuteFunc(env.context->ctx), GRAPH_FAILED);
    const auto& record = g_record;
    ASSERT_EQ(record.callCount, 1);
    EXPECT_DOUBLE_EQ(record.scaleValue, 2.5);
    EXPECT_EQ(record.innerPrecisionMode, 1);
}
