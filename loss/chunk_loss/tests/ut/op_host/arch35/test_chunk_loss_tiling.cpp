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
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "../../../../op_host/chunk_loss_tiling.h"
#include "log/log.h"
#include "ut_op_common.h"
#include "register/op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "ut_op_util.h"

using namespace std;
using namespace ge;
using namespace ut_util;

class ChunkLossTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ChunkLossTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ChunkLossTiling TearDown" << std::endl; }
};

static string TilingData2Str(const gert::TilingData* tilingData)
{
    auto data = tilingData->GetData();
    string result;
    for (size_t i = 0; i < tilingData->GetDataSize(); i += sizeof(int64_t)) {
        result += std::to_string((reinterpret_cast<const int64_t*>(data)[i / sizeof(int64_t)]));
        result += " ";
    }
    return result;
}

static void FillPlatform(fe::PlatFormInfos& platformInfo, map<string, string>& socInfos,
                         map<string, string>& aicoreSpec, map<string, string>& intrinsics,
                         const string& compileInfoString)
{
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);
    platformInfo.Init();
}

TEST_F(ChunkLossTiling, chunk_loss_tiling_fp16_small)
{
    string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false,
                          "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true,
                          "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 262144, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    FillPlatform(platformInfo, socInfos, aicoreSpec, intrinsics, compileInfoString);

    optiling::ChunkLossCompileInfo compileInfo;
    std::string opType("ChunkLoss");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    ASSERT_NE(tilingFunc, nullptr);
    ASSERT_NE(tilingParseFunc, nullptr);
    EXPECT_EQ(tilingFunc(nullptr), ge::GRAPH_FAILED);
    EXPECT_EQ(tilingParseFunc(nullptr), ge::GRAPH_FAILED);

    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs(
                                {const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto* parseContext = kernelHolder.GetContext<gert::KernelContext>();
    ASSERT_NE(parseContext->MutableInput(1), nullptr);
    parseContext->MutableInput(1)->Set(nullptr, nullptr);
    EXPECT_EQ(tilingParseFunc(parseContext), ge::GRAPH_FAILED);

    size_t workspaceBytes = 0;
    const auto checkTiling = [&](int64_t m, int64_t h, int64_t v, ge::graphStatus expected,
                                 uint32_t expectedBlockDim = 0, int missingInput = -1, bool omitDh = false) {
        SCOPED_TRACE(testing::Message() << "M=" << m << ", H=" << h << ", V=" << v);
        auto param = gert::TilingData::CreateCap(4096);
        auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(4096);
        auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get());
        ASSERT_NE(param, nullptr);

        gert::StorageShape hiddenShape = {{m, h}, {m, h}};
        gert::StorageShape weightShape = {{v, h}, {v, h}};
        gert::StorageShape labelsShape = {{m}, {m}};
        gert::StorageShape lossShape = {{}, {}};
        gert::StorageShape maxShape = {{m}, {m}};
        gert::StorageShape sumShape = {{m}, {m}};
        gert::StorageShape dHShape = {{m, h}, {m, h}};

        std::vector<gert::StorageShape*> outputs{&lossShape, &maxShape, &sumShape};
        if (!omitDh) {
            outputs.push_back(&dHShape);
        }
        gert::TilingContextFaker faker;
        faker.NodeIoNum(3, outputs.size())
            .IrInstanceNum({1, 1, 1})
            .InputShapes({&hiddenShape, &weightShape, &labelsShape})
            .OutputShapes(outputs)
            .CompileInfo(&compileInfo)
            .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
            .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
            .NodeAttrs({{"alpha", Ops::NN::AnyValue::CreateFrom<float>(4.0f)},
                        {"ignore_index", Ops::NN::AnyValue::CreateFrom<int64_t>(-100)}})
            .TilingData(param.get())
            .Workspace(wsSize);
        if (!omitDh) {
            faker.NodeOutputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND);
        }
        auto holder = faker.Build();
        gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
        ASSERT_NE(tilingContext, nullptr);
        if (omitDh) {
            ASSERT_NE(tilingContext->GetOutputDesc(2), nullptr);
            ASSERT_EQ(tilingContext->GetOutputDesc(3), nullptr);
        }
        ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                    intrinsics);

        if (missingInput >= 0) {
            auto* slot = holder.GetContext<gert::KernelContext>()->MutableInput(missingInput);
            ASSERT_NE(slot, nullptr);
            slot->Set(nullptr, nullptr);
            ASSERT_EQ(tilingContext->GetInputShape(missingInput), nullptr);
            ASSERT_NE(tilingContext->GetInputDesc(missingInput), nullptr);
        }
        ASSERT_EQ(tilingFunc(tilingContext), expected);
        if (expected == ge::GRAPH_SUCCESS) {
            EXPECT_EQ(tilingContext->GetTilingKey(), 0);
            const auto* workspace = tilingContext->GetWorkspaceSizes(1);
            ASSERT_NE(workspace, nullptr);
            workspaceBytes = workspace[0];
        }
        if (expectedBlockDim != 0) {
            EXPECT_EQ(tilingContext->GetBlockDim(), expectedBlockDim);
        }
    };
    checkTiling(4, 8, 16, ge::GRAPH_FAILED, 0, -1, true);
    for (int input = 0; input < 3; ++input) {
        checkTiling(4, 8, 16, ge::GRAPH_FAILED, 0, input);
    }
    checkTiling(4, 8, 16, ge::GRAPH_SUCCESS, 1);
    for (int64_t h : {65535, 65536, 65537}) {
        checkTiling(2, h, 2, ge::GRAPH_SUCCESS);
    }
    // Only the shape metadata is needed to exercise the tiling field widths.
    constexpr int64_t u32Range = int64_t{1} << 32;
    constexpr int64_t maxM = u32Range - 1;
    constexpr int64_t maxHV = u32Range - 1;
    checkTiling(256, 4096, 8192, ge::GRAPH_SUCCESS);
    checkTiling(32, 128, 4096, ge::GRAPH_SUCCESS, 1);
    // Large M can use all 64 mock cores. Retain the cap for a small vocabulary.
    checkTiling(4096, 2048, 248320, ge::GRAPH_SUCCESS, 64);
    checkTiling(4096, 2048, 1024, ge::GRAPH_SUCCESS, 28);
    checkTiling(maxM, 8, 16, ge::GRAPH_SUCCESS);
    checkTiling(maxM + 1, 8, 16, ge::GRAPH_FAILED);
    // The last 256-column workspace tile is shared by all H in this interval.
    // Check the DMA byte-stride transition as well as the uint32 element boundary.
    for (int64_t end : {u32Range / 4 + 256, u32Range}) {
        checkTiling(4, end - 256, 16, ge::GRAPH_SUCCESS);
        const auto previous = workspaceBytes;
        checkTiling(4, end - 255, 16, ge::GRAPH_SUCCESS);
        const auto padded = workspaceBytes;
        EXPECT_GT(padded, previous);
        for (int64_t h : {end - 16, end - 15, end - 1}) {
            checkTiling(4, h, 16, ge::GRAPH_SUCCESS);
            EXPECT_EQ(workspaceBytes, padded);
        }
    }
    checkTiling(4, maxHV + 1, 16, ge::GRAPH_FAILED);
    checkTiling(4, 8, maxHV, ge::GRAPH_SUCCESS);
    checkTiling(4, 8, maxHV + 1, ge::GRAPH_FAILED);
}

TEST_F(ChunkLossTiling, chunk_loss_tiling_bf16_short_m_v_split)
{
    string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false,
                          "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true,
                          "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 262144, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    FillPlatform(platformInfo, socInfos, aicoreSpec, intrinsics, compileInfoString);

    optiling::ChunkLossCompileInfo compileInfo;
    std::string opType("ChunkLoss");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs(
                                {const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get());
    ASSERT_NE(param, nullptr);

    constexpr std::array<std::array<uint32_t, 7>, 3> cases = {{
        {128, 256, 8192, 1, 1, 0, 128},
        {256, 4096, 8192, 64, 32, 0, 128},
        {128, 256, 32768, 64, 64, 0, 128},
    }};
    for (const auto& expected : cases) {
        const uint32_t m = expected[0], h = expected[1], v = expected[2];
        SCOPED_TRACE(m);
        gert::StorageShape hiddenShape = {{m, h}, {m, h}};
        gert::StorageShape weightShape = {{v, h}, {v, h}};
        gert::StorageShape labelsShape = {{m}, {m}};
        gert::StorageShape lossShape = {{}, {}};
        gert::StorageShape maxShape = {{m}, {m}};
        gert::StorageShape sumShape = {{m}, {m}};
        gert::StorageShape dHShape = {{m, h}, {m, h}};

        auto holder = gert::TilingContextFaker()
                          .NodeIoNum(3, 4)
                          .IrInstanceNum({1, 1, 1})
                          .InputShapes({&hiddenShape, &weightShape, &labelsShape})
                          .OutputShapes({&lossShape, &maxShape, &sumShape, &dHShape})
                          .CompileInfo(&compileInfo)
                          .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                          .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(3, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeAttrs({{"alpha", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                      {"ignore_index", Ops::NN::AnyValue::CreateFrom<int64_t>(-100)}})
                          .TilingData(param.get())
                          .Workspace(wsSize)
                          .Build();

        gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
        ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                    intrinsics);

        ASSERT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
        EXPECT_EQ(tilingContext->GetTilingKey(), 0);
        EXPECT_EQ(tilingContext->GetBlockDim(), expected[3]);
        // Serialized fields through tileM, in ChunkLossTilingData order.
        std::array<uint32_t, 7> actual{};
        const auto* tilingData = tilingContext->GetRawTilingData();
        ASSERT_GE(tilingData->GetDataSize(), sizeof(actual));
        std::memcpy(actual.data(), tilingData->GetData(), sizeof(actual));
        EXPECT_EQ(actual, expected);
    }
}

TEST_F(ChunkLossTiling, chunk_loss_tiling_invalid_alpha)
{
    string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false,
                          "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true,
                          "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 262144, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    FillPlatform(platformInfo, socInfos, aicoreSpec, intrinsics, compileInfoString);

    optiling::ChunkLossCompileInfo compileInfo;
    std::string opType("ChunkLoss");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs(
                                {const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get());
    ASSERT_NE(param, nullptr);

    gert::StorageShape hiddenShape = {{4, 8}, {4, 8}};
    gert::StorageShape weightShape = {{16, 8}, {16, 8}};
    gert::StorageShape labelsShape = {{4}, {4}};
    gert::StorageShape lossShape = {{}, {}};
    gert::StorageShape maxShape = {{4}, {4}};
    gert::StorageShape sumShape = {{4}, {4}};
    gert::StorageShape dHShape = {{4, 8}, {4, 8}};

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&hiddenShape, &weightShape, &labelsShape})
                      .OutputShapes({&lossShape, &maxShape, &sumShape, &dHShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"alpha", Ops::NN::AnyValue::CreateFrom<float>(0.0f)},
                                  {"ignore_index", Ops::NN::AnyValue::CreateFrom<int64_t>(-100)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_FAILED);
}

TEST_F(ChunkLossTiling, chunk_loss_tiling_dtype_mismatch)
{
    string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false,
                          "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true,
                          "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 262144, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    fe::PlatFormInfos platformInfo;
    FillPlatform(platformInfo, socInfos, aicoreSpec, intrinsics, compileInfoString);

    optiling::ChunkLossCompileInfo compileInfo;
    std::string opType("ChunkLoss");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs(
                                {const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get());
    ASSERT_NE(param, nullptr);

    gert::StorageShape hiddenShape = {{4, 8}, {4, 8}};
    gert::StorageShape weightShape = {{16, 8}, {16, 8}};
    gert::StorageShape labelsShape = {{4}, {4}};
    gert::StorageShape lossShape = {{}, {}};
    gert::StorageShape maxShape = {{4}, {4}};
    gert::StorageShape sumShape = {{4}, {4}};
    gert::StorageShape dHShape = {{4, 8}, {4, 8}};

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&hiddenShape, &weightShape, &labelsShape})
                      .OutputShapes({&lossShape, &maxShape, &sumShape, &dHShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"alpha", Ops::NN::AnyValue::CreateFrom<float>(4.0f)},
                                  {"ignore_index", Ops::NN::AnyValue::CreateFrom<int64_t>(-100)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_FAILED);
}
