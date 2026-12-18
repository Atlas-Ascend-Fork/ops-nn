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
 * \file test_scatter_nd_tiling.cpp
 * \brief Negative tiling cases for ScatterNd error-code reporting.
 */

#include <gtest/gtest.h>

#include <climits>
#include <cstdint>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "test_cube_util.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "../../../../op_host/arch35/scatter_nd_tiling_base.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class TestScatterNdTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "TestScatterNdTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "TestScatterNdTiling TearDown" << std::endl; }
};

static void ResetErrorReports() { (void)ErrorManager::GetInstance().GetRawErrorMessages(); }

static void ExpectSingleErrorReport(const string& expectedCode, const std::initializer_list<string>& messageParts,
                                    const std::initializer_list<string>& forbiddenParts = {})
{
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, expectedCode);
    for (const auto& part : messageParts) {
        EXPECT_NE(errors[0].error_message.find(part), string::npos) << errors[0].error_message;
    }
    for (const auto& part : forbiddenParts) {
        EXPECT_EQ(errors[0].error_message.find(part), string::npos) << errors[0].error_message;
    }
}

static ge::graphStatus RunScatterNdTilingWithUbSize(const string& platformInfoString,
                                                    const gert::StorageShape& indicesShape,
                                                    const gert::StorageShape& updatesShape,
                                                    const gert::StorageShape& outputShape)
{
    fe::PlatFormInfos platformInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersion = {{"Short_SoC_version", "ASCEND950"}};
    GetPlatFormInfos(platformInfoString.c_str(), socInfos, aicoreSpec, intrinsics, socVersion);
    platformInfo.Init();

    std::string opType("ScatterNd");
    EXPECT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    if (gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;

    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get());
    EXPECT_NE(param, nullptr);
    if (param == nullptr) {
        return ge::GRAPH_FAILED;
    }

    optiling::ScatterNdCompileInfo compileInfo;

    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({const_cast<gert::StorageShape*>(&indicesShape),
                                    const_cast<gert::StorageShape*>(&updatesShape)})
                      .OutputShapes({const_cast<gert::StorageShape*>(&outputShape)})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    EXPECT_NE(tilingContext->GetPlatformInfo(), nullptr);
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tilingContext->GetPlatformInfo()->SetPlatformRes("version", socVersion);

    return tilingFunc(tilingContext);
}

TEST_F(TestScatterNdTiling, scatter_nd_tiling_invalid_platform_ub_size)
{
    // The reported UB size leaves no space after the DCache reservation.
    string platformInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 32768, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 32, "socVersion": "Ascend950"}})";

    gert::StorageShape indicesShape = {{16, 2}, {16, 2}};
    gert::StorageShape updatesShape = {{16, 4}, {16, 4}};
    gert::StorageShape outputShape = {{4, 4, 4}, {4, 4, 4}};

    ResetErrorReports();
    EXPECT_EQ(RunScatterNdTilingWithUbSize(platformInfoString, indicesShape, updatesShape, outputShape),
              ge::GRAPH_FAILED);
    ExpectSingleErrorReport("EZ9999", {"ScatterNd", "DCache reservation of 32768 bytes", "got 32768 bytes"});
}

// ══ ScatterNd 确定性 tiling 回归（issue #8208）══════════════════════════════
// 背景：确定性非量化分支中 ubSize_ 已按 BUFFER_NUM 折算为单缓冲容量，
// 旧实现计算 indicesUbFactor_ 时扣减项又乘 BUFFER_NUM，uint64 无符号回绕使
// indicesUbFactor_ 异常放大（可达 2.3e18），kernel 侧构成 UB 越界风险。
// 本组用例对修复后的口径做回归：indicesUbFactor_ 必须满足
// indicesUbFactor_ * rankSize * indiceDtypeSize <= ubSize_（单缓冲容量）。
namespace {
// A5(950PR) 平台口径：platform UB 196608、AIV coreNum 40。
// 确定性非量化分支内 ubSize_ 折算为单缓冲容量：(196608 - 32768(DCACHE) - 128) / 2 = 81856。
constexpr uint64_t PLATFORM_UB_SIZE = 196608;
constexpr uint64_t PLATFORM_CORE_NUM = 40;
constexpr uint64_t EXPECT_PER_BUFFER_UB = 81856;

struct ScatterNdDetTilingResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t tilingKey = 0;
    uint32_t blockDim = 0;
    uint64_t indicesUbFactor = 0;
    uint64_t updatesUbFactor = 0;
    uint64_t indicesLoopSize = 0;
    uint64_t indicesTailUbFactor = 0;
    uint32_t ubSize = 0;
    uint32_t ubTilingSize = 0;
    uint64_t isDeterministic = 0;
    uint64_t isDeterminTemplate = 0;
};

void RunScatterNdDetCase(gert::StorageShape& indicesShape, gert::StorageShape& xShape, gert::StorageShape& yShape,
                         ge::DataType indicesDtype, ge::DataType xDtype, int32_t deterministic,
                         ScatterNdDetTilingResult& result)
{
    const std::string opType("ScatterNd");
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    ASSERT_NE(opImpl, nullptr);
    auto tilingFunc = opImpl->tiling;
    auto tilingParseFunc = opImpl->tiling_parse;

    const std::string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 40}
                          })";
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> npuArch = {{"NpuArch", "3510"}};
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::ScatterNdCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>("{}"), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    auto parseContext = kernelHolder.GetContext<gert::TilingParseContext>();
    ASSERT_TRUE(parseContext->GetPlatformInfo()->Init());
    parseContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    parseContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    parseContext->GetPlatformInfo()->SetPlatformRes("version", npuArch);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto rawTilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    gert::StorageShape shapeShape = {{3}, {3}};

    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&indicesShape, &xShape, &shapeShape})
                      .OutputShapes({&yShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, indicesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .DeterministicInfo(deterministic)
                      .TilingData(rawTilingData.get())
                      .Workspace(workspace)
                      .Build();
    auto tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext, nullptr);
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tilingContext->GetPlatformInfo()->SetPlatformRes("version", npuArch);

    result.status = tilingFunc(tilingContext);
    if (result.status != ge::GRAPH_SUCCESS) {
        return;
    }
    result.tilingKey = tilingContext->GetTilingKey();
    result.blockDim = tilingContext->GetBlockDim();

    // Field offsets in the serialized payload, excluding the gert::TilingData header.
    const auto* buf = tilingContext->GetRawTilingData()->GetData();
    const auto* u64Buf = reinterpret_cast<const uint64_t*>(buf);
    result.ubTilingSize = reinterpret_cast<const uint32_t*>(buf)[14];
    result.ubSize = static_cast<uint32_t>(u64Buf[24]);
    result.indicesUbFactor = u64Buf[32];
    result.indicesLoopSize = u64Buf[33];
    result.indicesTailUbFactor = u64Buf[34];
    result.updatesUbFactor = u64Buf[35];
    result.isDeterministic = u64Buf[53];
    result.isDeterminTemplate = u64Buf[54];
}
} // namespace

class ScatterNdDetTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ScatterNdDetTilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ScatterNdDetTilingTest TearDown" << std::endl; }
};

TEST_F(TestScatterNdTiling, SimtFastDivIndexWidth)
{
    struct Case {
        int64_t rows;
        int64_t sliceSize;
        uint64_t expectedKey;
    };
    const Case cases[] = {
        {INT32_MAX, 1, 103},
        {static_cast<int64_t>(INT32_MAX) + 1, 1, 123},
        // Includes globalIdx = 3 * 2^30, where the uint32 fast-div sum wraps.
        {(int64_t{1} << 30) + 1, 3, 123},
    };
    for (const auto& test : cases) {
        SCOPED_TRACE(test.rows * test.sliceSize);
        gert::StorageShape indices = {{test.rows, 1}, {test.rows, 1}};
        gert::StorageShape updates = {{test.rows, test.sliceSize}, {test.rows, test.sliceSize}};
        gert::StorageShape output = {{1, test.sliceSize}, {1, test.sliceSize}};
        ScatterNdDetTilingResult result;
        RunScatterNdDetCase(indices, updates, output, ge::DT_INT32, ge::DT_FLOAT, 0, result);
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        EXPECT_EQ(result.tilingKey, test.expectedKey);
    }
}

TEST_F(TestScatterNdTiling, MismatchedUpdateRowsReturnGraphFailed)
{
    gert::StorageShape indices = {{16, 2}, {16, 2}};
    gert::StorageShape updates = {{15, 4}, {15, 4}};
    gert::StorageShape output = {{4, 4, 4}, {4, 4, 4}};
    ScatterNdDetTilingResult result;
    ResetErrorReports();
    RunScatterNdDetCase(indices, updates, output, ge::DT_INT32, ge::DT_FLOAT, 0, result);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
    ResetErrorReports();
}

TEST_F(ScatterNdDetTilingTest, LargeSliceFitsTwoIndexRows)
{
    constexpr int64_t slice = 40907;
    gert::StorageShape indices = {{100, 1}, {100, 1}};
    gert::StorageShape updates = {{100, slice}, {100, slice}};
    gert::StorageShape output = {{2, slice}, {2, slice}};
    ScatterNdDetTilingResult result;
    RunScatterNdDetCase(indices, updates, output, ge::DT_INT32, ge::DT_FLOAT16, 0, result);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.ubTilingSize, slice);
}

TEST_F(ScatterNdDetTilingTest, DeterministicWidePrefixPreservesQuantBranch)
{
    gert::StorageShape indices = {{100, 2}, {100, 2}};
    gert::StorageShape updates = {{100, 1}, {100, 1}};
    gert::StorageShape output = {{1073741824, 2, 1}, {1073741824, 2, 1}};
    for (auto dtype : {ge::DT_INT32, ge::DT_INT64}) {
        ScatterNdDetTilingResult result;
        RunScatterNdDetCase(indices, updates, output, dtype, ge::DT_FLOAT16, 1, result);
        ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
        EXPECT_EQ(result.isDeterminTemplate, 1UL);
        EXPECT_EQ(result.isDeterministic, 1UL);
    }
}

// issue #8208 复现用例：确定性开关打开、updates 为 fp32、afterAxis=500000。
// 旧口径下 indicesUbFactor 回绕为 2305843009213691680（约 2^61）；
// 修复后应为单缓冲容量约束下的正常分块因子（int32 indices 时为 3980）。
TEST_F(ScatterNdDetTilingTest, ScatterNdDet_tiling_0_underflow_regression)
{
    gert::StorageShape indicesShape = {{8, 2}, {8, 2}};
    gert::StorageShape xShape = {{8, 500000}, {8, 500000}};
    gert::StorageShape yShape = {{2, 3, 500000}, {2, 3, 500000}};

    ScatterNdDetTilingResult result;
    RunScatterNdDetCase(indicesShape, xShape, yShape, ge::DT_INT32, ge::DT_FLOAT, 1, result);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, 103UL);
    EXPECT_EQ(result.blockDim, PLATFORM_CORE_NUM);
    EXPECT_EQ(result.ubSize, EXPECT_PER_BUFFER_UB);
    // 修复后精确值：perCoreHandleCol=12500 -> updatesUbFactor=12504，
    // 剩余单缓冲容量 81856-50016=31840 -> indicesUbFactor=31840/(2*4)=3980
    EXPECT_EQ(result.updatesUbFactor, 12504UL);
    EXPECT_EQ(result.indicesUbFactor, 3980UL);
    EXPECT_EQ(result.indicesLoopSize, 1UL);
    EXPECT_EQ(result.indicesTailUbFactor, 8UL);
    // 核心不变量：indices 单缓冲不得超出折算后的单缓冲容量
    EXPECT_LE(result.indicesUbFactor * 2 * sizeof(uint32_t), result.ubSize);
}

// 对照组：afterAxis=200000 时旧口径本就正常，修复后不应回归。
TEST_F(ScatterNdDetTilingTest, ScatterNdDet_tiling_1_normal_case_no_regression)
{
    gert::StorageShape indicesShape = {{8, 2}, {8, 2}};
    gert::StorageShape xShape = {{8, 200000}, {8, 200000}};
    gert::StorageShape yShape = {{2, 3, 200000}, {2, 3, 200000}};

    ScatterNdDetTilingResult result;
    RunScatterNdDetCase(indicesShape, xShape, yShape, ge::DT_INT64, ge::DT_FLOAT, 1, result);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.ubSize, EXPECT_PER_BUFFER_UB);
    // perCoreHandleCol=5000 -> updatesUbFactor=5000，剩余 81856-20000=61856 -> indicesUbFactor=61856/(2*8)=3866
    EXPECT_EQ(result.updatesUbFactor, 5000UL);
    EXPECT_EQ(result.indicesUbFactor, 3866UL);
    EXPECT_LE(result.indicesUbFactor * 2 * sizeof(uint64_t), result.ubSize);
}

// Case A 分支（updates 单列装不下）回归：indicesUbFactor 固定 MIN_PRE_NUM=256，
// updatesUbFactor 由剩余容量推出，且不得为负/回绕。
TEST_F(ScatterNdDetTilingTest, ScatterNdDet_tiling_2_large_after_axis_case_a)
{
    gert::StorageShape indicesShape = {{100, 2}, {100, 2}};
    gert::StorageShape xShape = {{100, 2000000}, {100, 2000000}};
    gert::StorageShape yShape = {{2, 3, 2000000}, {2, 3, 2000000}};

    ScatterNdDetTilingResult result;
    RunScatterNdDetCase(indicesShape, xShape, yShape, ge::DT_INT32, ge::DT_FLOAT, 1, result);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.ubSize, EXPECT_PER_BUFFER_UB);
    EXPECT_EQ(result.indicesUbFactor, 256UL);
    // (81856 - 256*2*4) / 4 = 19952，FloorAlign(8) 后仍为 19952
    EXPECT_EQ(result.updatesUbFactor, 19952UL);
    EXPECT_GE(result.indicesLoopSize, 1UL);
    EXPECT_LE(result.indicesUbFactor * 2 * sizeof(uint32_t), result.ubSize);
}

// 量化分支回归（DeterministicFlag=false）：updatesUbFactor=afterAxis，indicesUbFactor 为
// 剩余容量推出的正常分块因子（本用例为 3），验证非量化分支的修改未波及量化分支。
TEST_F(ScatterNdDetTilingTest, ScatterNdDet_tiling_3_quant_branch)
{
    gert::StorageShape indicesShape = {{100, 2}, {100, 2}};
    gert::StorageShape xShape = {{100, 500}, {100, 500}};
    gert::StorageShape yShape = {{2, 3, 500}, {2, 3, 500}};

    ScatterNdDetTilingResult result;
    RunScatterNdDetCase(indicesShape, xShape, yShape, ge::DT_INT32, ge::DT_FLOAT, 1, result);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    // 量化分支不折算 BUFFER_NUM，TilingData 中的 ubSize_ 为 DCACHE 扣减后的全量 UB
    EXPECT_EQ(result.ubSize, 163840UL);
    EXPECT_EQ(result.updatesUbFactor, 500UL);
    EXPECT_EQ(result.indicesUbFactor, 3UL);
    EXPECT_LE(result.indicesUbFactor * 2 * sizeof(uint32_t), result.ubSize);
}
