/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstring>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"
#include "../../../op_host/rms_norm_quant_v2_tiling.h"

namespace {
constexpr int64_t ROWS = 256;
constexpr uint64_t UB_BYTES = 245760;
constexpr int64_t CORE_COUNT = 64;

struct PlatformCase {
    const char* name;
    bool isV3;
    int64_t columns;
    int64_t cores;
    uint64_t ubBytes;
};

struct TilingResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t key = 0;
    uint32_t blocks = 0;
    size_t workspace = 0;
    std::vector<int64_t> fields;
    float epsilon = 0;
    float avgFactor = 0;
};

class PlatformInfoTilingForTest : public optiling::RmsNormQuantV2RegbaseTilingFullLoad {
public:
    explicit PlatformInfoTilingForTest(gert::TilingContext* context)
        : optiling::RmsNormQuantV2RegbaseTilingFullLoad(context)
    {}
    ge::graphStatus ValidatePlatform() { return GetPlatformInfo(); }
};

TilingResult RunPlatformTiling(const PlatformCase& testCase, optiling::RmsNormQuantV2CompileInfo* compileInfo,
                               bool hasPlatform = true, bool validateOnly = false)
{
    fe::PlatFormInfos platform;
    platform.Init();
    std::map<std::string, std::string> socInfo = {{"ai_core_cnt", std::to_string(testCase.cores)},
                                                  {"vector_core_cnt", std::to_string(testCase.cores)},
                                                  {"core_type_list", "AICore"}};
    std::map<std::string, std::string> coreSpec = {{"ub_size", std::to_string(testCase.ubBytes)}};
    std::map<std::string, std::string> version = {{"NpuArch", "3510"}};
    platform.SetPlatformRes("SoCInfo", socInfo);
    platform.SetPlatformRes("AICoreSpec", coreSpec);
    platform.SetPlatformRes("version", version);
    platform.SetCoreNumByCoreType("AICore");
    gert::StorageShape x = {{ROWS, testCase.columns}, {ROWS, testCase.columns}};
    gert::StorageShape gamma = {{testCase.columns}, {testCase.columns}};
    gert::StorageShape scale = {{1}, {1}};
    gert::StorageShape unusedOutput = {{1}, {1}};
    gert::StorageShape rstd = {{ROWS, 1}, {ROWS, 1}};
    std::vector<gert::StorageShape*> outputShapes = {&x, &unusedOutput};
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs = {
        {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)},
        {"div_mode", Ops::NN::AnyValue::CreateFrom<bool>(true)},
        {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(ge::DT_INT8)}};
    if (testCase.isV3) {
        outputShapes.push_back(&rstd);
        attrs.emplace_back("output_rstd", Ops::NN::AnyValue::CreateFrom<bool>(true));
    }
    auto tilingData = gert::TilingData::CreateCap(4096U);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(1U);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    optiling::RmsNormQuantV2CompileInfo placeholderCompileInfo;
    gert::TilingContextFaker faker;
    faker.SetOpType(testCase.isV3 ? "RmsNormQuantV3" : "RmsNormQuantV2")
        .NodeIoNum(7, outputShapes.size())
        .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
        .InputShapes({&x, &gamma, &scale, nullptr, nullptr, nullptr, nullptr})
        .OutputShapes(outputShapes)
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(6, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs(attrs)
        .CompileInfo(compileInfo == nullptr ? &placeholderCompileInfo : compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platform))
        .TilingData(tilingData.get())
        .Workspace(workspace);
    if (testCase.isV3) {
        faker.NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    auto holder = faker.Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    TilingResult result;
    EXPECT_NE(context, nullptr);
    if (context == nullptr) {
        return result;
    }
    // The context builder requires non-null metadata; clear its runtime slots to exercise the missing-info paths.
    auto* kernel = holder.GetContext<gert::KernelContext>();
    const auto* node = context->GetComputeNodeInfo();
    EXPECT_NE(node, nullptr);
    if (node == nullptr) {
        return result;
    }
    const size_t metadataSlot = node->GetInputsNum() + node->GetOutputsNum();
    if (compileInfo == nullptr) {
        auto* compileInput = kernel->MutableInput(metadataSlot);
        EXPECT_NE(compileInput, nullptr);
        if (compileInput == nullptr) {
            return result;
        }
        compileInput->Set(nullptr, nullptr);
        EXPECT_EQ(context->GetCompileInfo(), nullptr);
    }
    if (!hasPlatform) {
        auto* platformInput = kernel->MutableInput(metadataSlot + 1U);
        EXPECT_NE(platformInput, nullptr);
        if (platformInput == nullptr) {
            return result;
        }
        platformInput->Set(nullptr, nullptr);
        EXPECT_EQ(context->GetPlatformInfo(), nullptr);
    }
    if (validateOnly) {
        PlatformInfoTilingForTest tiling(context);
        result.status = tiling.ValidatePlatform();
        return result;
    }
    result.status = Ops::NN::Optiling::TilingRegistry::GetInstance().DoTilingImpl(context);
    if (result.status != ge::GRAPH_SUCCESS) {
        return result;
    }
    result.key = context->GetTilingKey();
    result.blocks = context->GetBlockDim();
    result.workspace = context->GetWorkspaceSizes(1)[0];
    if (result.key == 0) {
        RmsNormQuantV2RegbaseFullLoadTilingData data;
        std::memcpy(&data, context->GetRawTilingData()->GetData(), sizeof(data));
        result.fields = {data.a,         data.r,        data.q,         data.blockFactor,
                         data.blockTail, data.ubFactor, data.binaryAdd, static_cast<int64_t>(data.optionMask),
                         data.divMode,   data.dstDtype, data.rstdFlag};
        result.epsilon = data.epsilon;
        result.avgFactor = data.avgFactor;
        EXPECT_GT(data.ubFactor, 0);
        EXPECT_LE(data.ubFactor, data.blockFactor);
    } else {
        RmsNormQuantV2RegbaseRecomputeTilingData data;
        std::memcpy(&data, context->GetRawTilingData()->GetData(), sizeof(data));
        result.fields = {data.numM,
                         data.numN,
                         data.baseM,
                         data.baseN,
                         data.mPerCore,
                         data.mLastCore,
                         data.nUbLoops,
                         data.binAddQuotient,
                         data.powerSplit,
                         data.mainFoldCount,
                         data.foldTail,
                         static_cast<int64_t>(data.optionMask),
                         static_cast<int64_t>(data.divMode),
                         static_cast<int64_t>(data.dstDtype),
                         data.rstdFlag};
        result.epsilon = data.epsilon;
        result.avgFactor = data.avgFactor;
        // Mandatory double-buffered input/output queues and fp32 scratch alone need 26 bytes per baseN element.
        EXPECT_GT(data.baseN, 0);
        EXPECT_LE(static_cast<uint64_t>(data.baseN) * 26U, testCase.ubBytes);
    }
    return result;
}

class RmsNormQuantV2PlatformFallback : public testing::TestWithParam<PlatformCase> {};

TEST_P(RmsNormQuantV2PlatformFallback, matches_compile_info_before_template_selection)
{
    const auto& testCase = GetParam();
    optiling::RmsNormQuantV2CompileInfo compileInfo;
    compileInfo.totalCoreNum = testCase.cores;
    compileInfo.maxUbSize = testCase.ubBytes;
    const auto expected = RunPlatformTiling(testCase, &compileInfo);
    const auto actual = RunPlatformTiling(testCase, nullptr);
    ASSERT_EQ(expected.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(actual.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(expected.key, testCase.columns > 16384 ? 1U : 0U);
    EXPECT_EQ(actual.key, expected.key);
    EXPECT_EQ(actual.blocks, expected.blocks);
    EXPECT_EQ(actual.workspace, expected.workspace);
    EXPECT_EQ(actual.fields, expected.fields);
    EXPECT_FLOAT_EQ(actual.epsilon, expected.epsilon);
    EXPECT_FLOAT_EQ(actual.avgFactor, expected.avgFactor);
    EXPECT_EQ(actual.blocks, static_cast<uint32_t>(testCase.cores));
}

INSTANTIATE_TEST_SUITE_P(Regbase, RmsNormQuantV2PlatformFallback,
                         testing::Values(PlatformCase{"V2FullLoad", false, 64, CORE_COUNT, UB_BYTES},
                                         PlatformCase{"V2Recompute", false, 32768, CORE_COUNT, UB_BYTES},
                                         PlatformCase{"V3FullLoadRstd", true, 64, CORE_COUNT, UB_BYTES},
                                         PlatformCase{"V3RecomputeRstd", true, 32768, CORE_COUNT, UB_BYTES},
                                         PlatformCase{"V2FullLoadSmallPlatform", false, 16, 8, 131072},
                                         PlatformCase{"V2RecomputeSmallPlatform", false, 32768, 8, 131072}),
                         [](const testing::TestParamInfo<PlatformCase>& info) { return std::string(info.param.name); });

TEST(RmsNormQuantV2PlatformInfo, preserves_compile_info_priority)
{
    optiling::RmsNormQuantV2CompileInfo compileInfo;
    compileInfo.totalCoreNum = 8;
    compileInfo.maxUbSize = 131072;
    const auto result = RunPlatformTiling({"", false, 64, CORE_COUNT, UB_BYTES}, &compileInfo);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.blocks, 8U);
}

TEST(RmsNormQuantV2PlatformInfo, rejects_invalid_resources_before_tiling)
{
    const PlatformCase validPlatform = {"", false, 64, CORE_COUNT, UB_BYTES};
    for (const auto cores : {0L, -1L}) {
        SCOPED_TRACE("compile cores: " + std::to_string(cores));
        optiling::RmsNormQuantV2CompileInfo compileInfo;
        compileInfo.totalCoreNum = cores;
        compileInfo.maxUbSize = UB_BYTES;
        EXPECT_EQ(RunPlatformTiling(validPlatform, &compileInfo, true, true).status, ge::GRAPH_FAILED);
    }
    optiling::RmsNormQuantV2CompileInfo compileInfo;
    compileInfo.totalCoreNum = CORE_COUNT;
    compileInfo.maxUbSize = 0;
    EXPECT_EQ(RunPlatformTiling(validPlatform, &compileInfo, true, true).status, ge::GRAPH_FAILED);
    EXPECT_EQ(RunPlatformTiling({"", false, 64, 0, UB_BYTES}, nullptr, true, true).status, ge::GRAPH_FAILED);
    EXPECT_EQ(RunPlatformTiling({"", false, 64, CORE_COUNT, 0}, nullptr, true, true).status, ge::GRAPH_FAILED);
    EXPECT_EQ(RunPlatformTiling(validPlatform, nullptr, false, true).status, ge::GRAPH_FAILED);
}
} // namespace
