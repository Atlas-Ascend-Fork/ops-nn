/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file test_scatter_nd_add_tiling.cpp
 * \brief the ut of scatter_nd_add_tiling
 */

#include <iostream>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "log/log.h"
#include <gtest/gtest.h>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "register/op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "../../../../op_host/arch35/scatter_tiling_util.h"
#include "../../../../op_host/arch35/scatter_nd_add_tiling_base.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"

using namespace std;
using namespace ge;
using namespace ut_util;

constexpr uint64_t kDefaultUbSize = 253952U;
constexpr int64_t kSortTmpBaseBytes = 256;
constexpr int64_t kSortBytesPerIndex = 8;
constexpr int64_t kSortIndicesPerBlock = 46875;
constexpr int64_t kUbExtraBytes = 10;
constexpr int64_t kUbAlignBytes = 1024;

class ScatterNdAddTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ScatterNdAddTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ScatterNdAddTiling TearDown" << std::endl; }
};

struct ScatterNdAddOpsParamInfos {
    ge::DataType indiceDtype;
    ge::DataType varDtype;
    gert::StorageShape varShape;
    gert::StorageShape indiceShape;
    gert::StorageShape updateShape;
    ge::DataType updateDtype = ge::DT_UNDEFINED;
};

static void ExecuteTestCase(const ScatterNdAddOpsParamInfos& scatterNdAddOpsParamInfos, int32_t deterministic,
                            gert::StorageShape* output = nullptr, const char* errorSubstr = nullptr,
                            const char* socVersion = nullptr, int32_t coreNum = 64, uint64_t ubSize = kDefaultUbSize)
{
    std::string hardwareInfo = R"({"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": )" +
                               std::to_string(ubSize) + R"(, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64)";
    if (socVersion != nullptr) {
        hardwareInfo += std::string(", \"socVersion\": \"") + socVersion + "\"";
    }
    hardwareInfo += "}";
    std::string compileInfoString = "{\"hardware_info\": " + hardwareInfo + "}";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> version;

    if (socVersion != nullptr) {
        GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics, version);
    } else {
        GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);
    }

    // platform info
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    // compile info
    optiling::ScatterCompileInfo compileInfo;
    compileInfo.core_num = coreNum;
    compileInfo.ub_size = ubSize;
    compileInfo.var_size = 8;
    compileInfo.indices_size = 8;
    compileInfo.support_atomic = 0;

    std::string opType("ScatterNdAdd");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get());
    ASSERT_NE(param, nullptr);
    gert::StorageShape varShape = scatterNdAddOpsParamInfos.varShape;
    gert::StorageShape indiceShape = scatterNdAddOpsParamInfos.indiceShape;
    gert::StorageShape updateShape = scatterNdAddOpsParamInfos.updateShape;
    ge::DataType updateDtype = scatterNdAddOpsParamInfos.updateDtype == ge::DT_UNDEFINED ?
                                   scatterNdAddOpsParamInfos.varDtype :
                                   scatterNdAddOpsParamInfos.updateDtype;
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&varShape, &indiceShape, &updateShape})
                      .OutputShapes({output == nullptr ? &varShape : output})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, scatterNdAddOpsParamInfos.varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, scatterNdAddOpsParamInfos.indiceDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, updateDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, scatterNdAddOpsParamInfos.varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .DeterministicInfo(reinterpret_cast<int32_t*>(deterministic))
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();
    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext, nullptr);
    auto infos = tilingContext->GetPlatformInfo();
    ASSERT_NE(infos, nullptr);
    infos->SetPlatformRes("SoCInfo", socInfos);
    infos->SetPlatformRes("AICoreSpec", aicoreSpec);
    infos->SetCoreNumByCoreType("AICore");
    infos->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    if (socVersion != nullptr) {
        infos->SetPlatformRes("version", version);
    }

    if (output == nullptr && errorSubstr == nullptr) {
        EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
        return;
    }
    auto& manager = ErrorManager::GetInstance();
    (void)manager.GetRawErrorMessages();
    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_FAILED);
    const auto reports = manager.GetRawErrorMessages();
    ASSERT_FALSE(reports.empty());
    if (output != nullptr) {
        EXPECT_EQ(reports.front().error_id, "EZ0012");
        EXPECT_NE(reports.front().error_message.find("Output rank must be at least the indices depth 2"),
                  std::string::npos);
        return;
    }
    bool found = false;
    for (const auto& report : reports) {
        if (report.error_message.find(errorSubstr) != std::string::npos) {
            found = true;
            break;
        }
    }
    EXPECT_TRUE(found) << "errorSubstr: " << errorSubstr;
}

struct DirectTilingEnv {
    gert::StorageShape varShape{{8, 64}, {8, 64}};
    gert::StorageShape indiceShape{{2, 1}, {2, 1}};
    gert::StorageShape updateShape{{2, 64}, {2, 64}};
    fe::PlatFormInfos platformInfo;
    optiling::ScatterCompileInfo compileInfo{};
    std::unique_ptr<uint8_t[]> param;
    std::unique_ptr<uint8_t[]> workspace;
    gert::KernelRunContextHolder holder;

    explicit DirectTilingEnv(int32_t deterministic = 0, ge::DataType varDtype = ge::DT_FLOAT,
                             ge::DataType indiceDtype = ge::DT_INT64)
    {
        if (!platformInfo.Init()) {
            return;
        }
        compileInfo.core_num = 64;
        compileInfo.ub_size = kDefaultUbSize;
        compileInfo.var_size = ge::GetSizeByDataType(varDtype);
        compileInfo.indices_size = ge::GetSizeByDataType(indiceDtype);
        compileInfo.support_atomic = 0;
        param = gert::TilingData::CreateCap(4096);
        workspace = gert::ContinuousVector::Create<size_t>(4096);
        if (param == nullptr || workspace == nullptr) {
            return;
        }
        auto* wsSize = static_cast<gert::ContinuousVector*>(static_cast<void*>(workspace.get()));
        if (wsSize == nullptr) {
            return;
        }
        holder = gert::TilingContextFaker()
                     .SetOpType("ScatterNdAdd")
                     .NodeIoNum(3, 1)
                     .IrInstanceNum({1, 1, 1})
                     .InputShapes({&varShape, &indiceShape, &updateShape})
                     .OutputShapes({&varShape})
                     .CompileInfo(&compileInfo)
                     .PlatformInfo(&platformInfo)
                     .NodeInputTd(0, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                     .NodeInputTd(1, indiceDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                     .NodeInputTd(2, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                     .NodeOutputTd(0, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                     .DeterministicInfo(deterministic)
                     .TilingData(param.get())
                     .Workspace(wsSize)
                     .Build();
    }
    gert::TilingContext* Get() { return holder.GetContext<gert::TilingContext>(); }
};

TEST_F(ScatterNdAddTiling, ScatterNdAdd_tiling_simt_int64_basic)
{
    ScatterNdAddOpsParamInfos scatterNdAddOpsParamInfos;
    scatterNdAddOpsParamInfos.indiceDtype = ge::DT_INT64;
    scatterNdAddOpsParamInfos.varDtype = ge::DT_INT64;
    scatterNdAddOpsParamInfos.varShape = {{4, 4}, {4, 4}};
    scatterNdAddOpsParamInfos.indiceShape = {{2, 1}, {2, 1}};
    scatterNdAddOpsParamInfos.updateShape = {{2, 4}, {2, 4}};

    ExecuteTestCase(scatterNdAddOpsParamInfos, 0);
}

TEST_F(ScatterNdAddTiling, ScatterNdAdd_tiling_simt_int64_exceed_ub)
{
    ScatterNdAddOpsParamInfos scatterNdAddOpsParamInfos;
    scatterNdAddOpsParamInfos.indiceDtype = ge::DT_INT64;
    scatterNdAddOpsParamInfos.varDtype = ge::DT_INT64;
    scatterNdAddOpsParamInfos.varShape = {{20000}, {20000}};
    scatterNdAddOpsParamInfos.indiceShape = {{1, 1}, {1, 1}};
    scatterNdAddOpsParamInfos.updateShape = {{1, 20000}, {1, 20000}};

    ExecuteTestCase(scatterNdAddOpsParamInfos, 0);
}

TEST_F(ScatterNdAddTiling, rejects_output_rank_below_indices_depth)
{
    const ScatterNdAddOpsParamInfos params{ge::DT_INT64, ge::DT_INT64, {{4, 4}, {4, 4}}, {{2, 2}, {2, 2}}, {{2}, {2}}};
    gert::StorageShape output{{4}, {4}};
    ExecuteTestCase(params, 0, &output);
}

TEST_F(ScatterNdAddTiling, reports_zero_platform_core_count_during_tiling_prepare)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterNdAdd");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling_parse, nullptr);
    fe::PlatFormInfos platform;
    ASSERT_TRUE(platform.Init());
    std::map<std::string, std::string> soc = {
        {"core_type_list", "AICore"}, {"ai_core_cnt", "0"}, {"vector_core_cnt", "0"}};
    platform.SetPlatformRes("SoCInfo", soc);
    platform.SetCoreNumByCoreType("AICore");
    optiling::ScatterCompileInfo compileInfo{};
    char emptyInput[] = "{}";
    auto holder = gert::TilingParseContextFaker()
                      .SetOpType("ScatterNdAdd")
                      .KernelIONum(2, 1)
                      .Inputs({emptyInput, &platform})
                      .Outputs({&compileInfo})
                      .Build();
    const auto context = holder.GetContext<gert::KernelContext>();
    ASSERT_NE(context, nullptr);

    auto& manager = ErrorManager::GetInstance();
    (void)manager.GetRawErrorMessages();
    (void)impl->tiling_parse(context);
    const auto reports = manager.GetRawErrorMessages();
    ASSERT_FALSE(reports.empty());
    EXPECT_EQ(reports.front().error_id, "EZ9999");
    EXPECT_NE(reports.front().error_message.find("Failed to obtain a positive core count"), std::string::npos);
}

TEST_F(ScatterNdAddTiling, deterministic_split_after_rank2)
{
    const ScatterNdAddOpsParamInfos params{
        ge::DT_INT64, ge::DT_FLOAT, {{8, 64}, {8, 64}}, {{4, 2}, {4, 2}}, {{4, 64}, {4, 64}}};
    ExecuteTestCase(params, 1, nullptr, nullptr, "Ascend950");
}

TEST_F(ScatterNdAddTiling, deterministic_split_after_second_condition)
{
    const ScatterNdAddOpsParamInfos params{
        ge::DT_INT64, ge::DT_FLOAT, {{64}, {64}}, {{32, 1}, {32, 1}}, {{32, 1}, {32, 1}}};
    ExecuteTestCase(params, 1, nullptr, nullptr, "Ascend950");
}

TEST_F(ScatterNdAddTiling, deterministic_split_indices_opti_off)
{
    const ScatterNdAddOpsParamInfos params{
        ge::DT_INT64, ge::DT_FLOAT, {{64, 1}, {64, 1}}, {{32, 1}, {32, 1}}, {{32, 1}, {32, 1}}};
    ExecuteTestCase(params, 1, nullptr, nullptr, "Ascend950");
}

TEST_F(ScatterNdAddTiling, deterministic_split_indices_opti_on)
{
    const ScatterNdAddOpsParamInfos params{
        ge::DT_INT64, ge::DT_FLOAT, {{400, 1}, {400, 1}}, {{32, 1}, {32, 1}}, {{32, 1}, {32, 1}}};
    ExecuteTestCase(params, 1, nullptr, nullptr, "Ascend950");
}

TEST_F(ScatterNdAddTiling, simd_nondeterministic_split_after)
{
    const ScatterNdAddOpsParamInfos params{
        ge::DT_INT64, ge::DT_FLOAT, {{8, 64}, {8, 64}}, {{2, 1}, {2, 1}}, {{2, 64}, {2, 64}}};
    ExecuteTestCase(params, 0, nullptr, nullptr, "Ascend950");
}

TEST_F(ScatterNdAddTiling, simd_nondeterministic_split_indices)
{
    const ScatterNdAddOpsParamInfos params{
        ge::DT_INT64, ge::DT_FLOAT, {{64, 64}, {64, 64}}, {{32, 1}, {32, 1}}, {{32, 64}, {32, 64}}};
    ExecuteTestCase(params, 0, nullptr, nullptr, "Ascend950");
}

TEST_F(ScatterNdAddTiling, simd_nondeterministic_single_col)
{
    const ScatterNdAddOpsParamInfos params{
        ge::DT_INT64, ge::DT_FLOAT, {{2048}, {2048}}, {{5000, 1}, {5000, 1}}, {{5000, 2048}, {5000, 2048}}};
    ExecuteTestCase(params, 0, nullptr, nullptr, "Ascend950");
}

TEST_F(ScatterNdAddTiling, dma_path_ascend960)
{
    const ScatterNdAddOpsParamInfos params{
        ge::DT_INT64, ge::DT_FLOAT, {{64, 64}, {64, 64}}, {{32, 2}, {32, 2}}, {{32, 64}, {32, 64}}};
    ExecuteTestCase(params, 0, nullptr, nullptr, "Ascend960DT");
}

TEST_F(ScatterNdAddTiling, sort_path)
{
    const ScatterNdAddOpsParamInfos params{
        ge::DT_INT64, ge::DT_FLOAT16, {{1}, {1}}, {{5, 1}, {5, 1}}, {{5, 1}, {5, 1}}};
    ExecuteTestCase(params, 0, nullptr, nullptr, "Ascend950");
}

TEST_F(ScatterNdAddTiling, large_shape_int64_key)
{
    const ScatterNdAddOpsParamInfos params{
        ge::DT_INT64, ge::DT_FLOAT, {{65536, 65536}, {65536, 65536}}, {{1, 1}, {1, 1}}, {{1, 1}, {1, 1}}};
    ExecuteTestCase(params, 0, nullptr, nullptr, "Ascend950");
}

TEST_F(ScatterNdAddTiling, empty_tensor_sets_blockdim_one)
{
    const ScatterNdAddOpsParamInfos params{ge::DT_INT64, ge::DT_FLOAT, {{4}, {4}}, {{0, 1}, {0, 1}}, {{0}, {0}}};
    ExecuteTestCase(params, 0, nullptr, nullptr, "Ascend950");
}

TEST_F(ScatterNdAddTiling, rejects_zero_var_size)
{
    const ScatterNdAddOpsParamInfos params{ge::DT_INT64, ge::DT_FLOAT, {{0}, {0}}, {{2, 1}, {2, 1}}, {{2, 1}, {2, 1}}};
    ExecuteTestCase(params, 0, nullptr, "var must contain at least one element", "Ascend950");
}

TEST_F(ScatterNdAddTiling, rejects_rank_size_out_of_range)
{
    const ScatterNdAddOpsParamInfos rankZero{
        ge::DT_INT64, ge::DT_FLOAT, {{4, 4}, {4, 4}}, {{2, 0}, {2, 0}}, {{2, 4}, {2, 4}}};
    ExecuteTestCase(rankZero, 0, nullptr, "rankSize must be in the range [1, 7]", "Ascend950");

    const ScatterNdAddOpsParamInfos rankEight{
        ge::DT_INT64, ge::DT_FLOAT, {{4, 4}, {4, 4}}, {{2, 8}, {2, 8}}, {{2, 4}, {2, 4}}};
    ExecuteTestCase(rankEight, 0, nullptr, "rankSize must be in the range [1, 7]", "Ascend950");
}

TEST_F(ScatterNdAddTiling, cast_type_branches)
{
    DirectTilingEnv env;
    ASSERT_NE(env.Get(), nullptr);
    optiling::ScatterNdAddSimtTiling tiling(env.Get());
    auto check = [&](ge::DataType indiceDtype, int64_t varInAxis, uint64_t expectMode, ge::DataType expectCastDtype) {
        tiling.indiceDtype_ = indiceDtype;
        tiling.varInAxis_ = varInAxis;
        tiling.indiceCastMode_ = 0;
        tiling.indiceCastDtype_ = ge::DT_UNDEFINED;
        tiling.indiceCastDtypeSize_ = 0;
        EXPECT_EQ(tiling.GetCastType(), ge::GRAPH_SUCCESS);
        EXPECT_EQ(tiling.indiceCastMode_, expectMode);
        if (expectMode != 0) {
            EXPECT_EQ(tiling.indiceCastDtype_, expectCastDtype);
            EXPECT_GT(tiling.indiceCastDtypeSize_, 0);
        }
    };
    check(ge::DT_INT32, 100, 4, ge::DT_UINT8);
    check(ge::DT_INT32, 1000, 1, ge::DT_INT16);
    check(ge::DT_INT32, 40000, 0, ge::DT_UNDEFINED);
    check(ge::DT_INT64, 100, 5, ge::DT_UINT8);
    check(ge::DT_INT64, 1000, 3, ge::DT_INT16);
    check(ge::DT_INT64, 40000, 2, ge::DT_INT32);
    check(ge::DT_INT64, 3000000000LL, 0, ge::DT_UNDEFINED);
}

TEST_F(ScatterNdAddTiling, simd_dma_tiling_branches)
{
    DirectTilingEnv env;
    ASSERT_NE(env.Get(), nullptr);
    optiling::ScatterNdAddSimtTiling tiling(env.Get());

    tiling.totalCoreNum_ = 64;
    tiling.indicesAxis_ = 2;
    tiling.afterAxis_ = 4096;
    tiling.varTypeSize_ = 8;
    tiling.indicesTypeSize_ = 8;
    tiling.rankSize_ = 1;
    tiling.outputShapeSize = 16;
    tiling.ubSize_ = kDefaultUbSize;
    tiling.DoOpTilingForSimdDma();
    EXPECT_EQ(tiling.isSplitAfterAxis_, 0);

    tiling.totalCoreNum_ = 64;
    tiling.indicesAxis_ = 64;
    tiling.afterAxis_ = 1;
    tiling.varTypeSize_ = 8;
    tiling.indicesTypeSize_ = 8;
    tiling.rankSize_ = 1;
    tiling.outputShapeSize = 1;
    tiling.ubSize_ = 600;
    tiling.DoOpTilingForSimdDma();
    EXPECT_EQ(tiling.afterAxisFactor_, 4);
}

TEST_F(ScatterNdAddTiling, split_after_tiling_branches)
{
    DirectTilingEnv env;
    ASSERT_NE(env.Get(), nullptr);
    optiling::ScatterNdAddSimtTiling tiling(env.Get());

    tiling.totalCoreNum_ = 64;
    tiling.ubSize_ = kDefaultUbSize;
    tiling.afterAxis_ = 1;
    tiling.indicesAxis_ = 1;
    tiling.varInAxis_ = 16;
    tiling.varTypeSize_ = 4;
    tiling.indicesTypeSize_ = 8;
    tiling.rankSize_ = 1;
    tiling.indiceDtype_ = ge::DT_INT64;
    tiling.indiceCastMode_ = 0;
    tiling.indiceCastDtype_ = ge::DT_INT64;
    tiling.indiceCastDtypeSize_ = 0;
    tiling.DoOpTilingSplitAfter();
    EXPECT_EQ(tiling.indicesFactor_, 1);

    tiling.totalCoreNum_ = 64;
    tiling.ubSize_ = kDefaultUbSize;
    tiling.afterAxis_ = 2;
    tiling.indicesAxis_ = 10;
    tiling.varInAxis_ = 100;
    tiling.varTypeSize_ = 4;
    tiling.indicesTypeSize_ = 8;
    tiling.rankSize_ = 1;
    tiling.indiceDtype_ = ge::DT_INT64;
    tiling.indiceCastMode_ = 5;
    tiling.indiceCastDtype_ = ge::DT_UINT8;
    tiling.indiceCastDtypeSize_ = 1;
    tiling.DoOpTilingSplitAfter();
    EXPECT_GT(tiling.indicesFactor_, 0);

    uint32_t sortTmp = tiling.GetSortTmpSize(ge::DT_INT64, 1, false);
    int64_t indicesSize = kSortTmpBaseBytes + static_cast<int64_t>(sortTmp);
    int64_t oneBlockSize = indicesSize + kSortBytesPerIndex * kSortIndicesPerBlock;
    tiling.totalCoreNum_ = 64;
    tiling.ubSize_ = static_cast<uint64_t>(oneBlockSize + kUbExtraBytes + kUbAlignBytes);
    tiling.afterAxis_ = 3000000;
    tiling.indicesAxis_ = 1000;
    tiling.varInAxis_ = 100;
    tiling.varTypeSize_ = 4;
    tiling.indicesTypeSize_ = 8;
    tiling.rankSize_ = 1;
    tiling.indiceDtype_ = ge::DT_INT64;
    tiling.indiceCastMode_ = 0;
    tiling.indiceCastDtype_ = ge::DT_INT64;
    tiling.indiceCastDtypeSize_ = 0;
    tiling.DoOpTilingSplitAfter();
    EXPECT_GT(tiling.afterAxisFactor_, 0);
}

TEST_F(ScatterNdAddTiling, deterministic_split_indices_tiling_branches)
{
    DirectTilingEnv env;
    ASSERT_NE(env.Get(), nullptr);
    optiling::ScatterNdAddSimtTiling tiling(env.Get());

    tiling.totalCoreNum_ = 64;
    tiling.ubSize_ = kDefaultUbSize;
    tiling.afterAxis_ = 1;
    tiling.varInAxis_ = 1;
    tiling.indicesAxis_ = 64;
    tiling.rankSize_ = 1;
    tiling.varTypeSize_ = 4;
    tiling.indicesTypeSize_ = 8;
    tiling.indiceDtype_ = ge::DT_INT64;
    tiling.indiceCastMode_ = 0;
    tiling.indiceCastDtype_ = ge::DT_INT64;
    tiling.indiceCastDtypeSize_ = 0;
    tiling.DoOpTilingForDeterminsticSplitIndices();
    EXPECT_EQ(tiling.isOpti_, 0);
    EXPECT_EQ(tiling.ubQuantaIndxFactor_, 1);
    EXPECT_EQ(tiling.ubRowFactor_, 1);

    tiling.totalCoreNum_ = 64;
    tiling.ubSize_ = 253886;
    tiling.afterAxis_ = 1;
    tiling.varInAxis_ = 1000;
    tiling.indicesAxis_ = 32;
    tiling.rankSize_ = 1;
    tiling.varTypeSize_ = 4;
    tiling.indicesTypeSize_ = 8;
    tiling.indiceDtype_ = ge::DT_INT64;
    tiling.indiceCastMode_ = 0;
    tiling.indiceCastDtype_ = ge::DT_INT64;
    tiling.indiceCastDtypeSize_ = 0;
    tiling.DoOpTilingForDeterminsticSplitIndices();
    EXPECT_EQ(tiling.isOpti_, 1);
    EXPECT_EQ(tiling.ubRowOptiFactor_, 1);
}

TEST_F(ScatterNdAddTiling, split_indices_single_col_branches)
{
    DirectTilingEnv env;
    ASSERT_NE(env.Get(), nullptr);
    optiling::ScatterNdAddSimtTiling tiling(env.Get());

    tiling.totalCoreNum_ = 64;
    tiling.ubSize_ = kDefaultUbSize;
    tiling.afterAxis_ = 20000;
    tiling.indicesAxis_ = 5000;
    tiling.rankSize_ = 1;
    tiling.varTypeSize_ = 4;
    tiling.indicesTypeSize_ = 8;
    tiling.indiceDtype_ = ge::DT_INT64;
    tiling.indiceCastMode_ = 0;
    tiling.indiceCastDtype_ = ge::DT_INT64;
    tiling.indiceCastDtypeSize_ = 0;
    tiling.DoOpTilingSplitIndicesSingleCol();
    EXPECT_EQ(tiling.singleCol_, 1);
    EXPECT_EQ(tiling.indicesFactor_, 64);

    tiling.totalCoreNum_ = 64;
    tiling.ubSize_ = kDefaultUbSize;
    tiling.afterAxis_ = 1;
    tiling.indicesAxis_ = 10;
    tiling.rankSize_ = 1;
    tiling.varTypeSize_ = 4;
    tiling.indicesTypeSize_ = 8;
    tiling.indiceDtype_ = ge::DT_INT64;
    tiling.indiceCastMode_ = 0;
    tiling.indiceCastDtype_ = ge::DT_INT64;
    tiling.indiceCastDtypeSize_ = 0;
    tiling.DoOpTilingSplitIndicesSingleCol();
    EXPECT_EQ(tiling.indicesFactor_, 10);
    EXPECT_EQ(tiling.singleCol_, 1);
}

TEST_F(ScatterNdAddTiling, simd_nondeterministic_branch_normalized)
{
    DirectTilingEnv env;
    ASSERT_NE(env.Get(), nullptr);
    optiling::ScatterNdAddSimtTiling tiling(env.Get());

    // 宽行+每核行数充足(4768/120=39行/核)走SingleCol: 与64核下同形用例分支一致, 防止分区边界随核数漂移
    tiling.totalCoreNum_ = 120;
    tiling.ubSize_ = kDefaultUbSize;
    tiling.afterAxis_ = 12137;
    tiling.indicesAxis_ = 4768;
    tiling.varInAxis_ = 100;
    tiling.rankSize_ = 1;
    tiling.varTypeSize_ = 4;
    tiling.indicesTypeSize_ = 4;
    tiling.indiceDtype_ = ge::DT_INT32;
    tiling.indiceCastMode_ = 0;
    tiling.indiceCastDtype_ = ge::DT_INT32;
    tiling.indiceCastDtypeSize_ = 0;
    tiling.DoOpTilingForSimdNonDetermin();
    EXPECT_EQ(tiling.singleCol_, 1);
    EXPECT_EQ(tiling.isSplitAfterAxis_, 0);

    // 行稀疏且每核列切片足够宽(80KB/64核=1.2KB)走SplitAfter
    tiling.singleCol_ = 0;
    tiling.isSplitAfterAxis_ = 0;
    tiling.totalCoreNum_ = 64;
    tiling.afterAxis_ = 20000;
    tiling.indicesAxis_ = 2;
    tiling.varInAxis_ = 8;
    tiling.indiceDtype_ = ge::DT_INT32;
    tiling.DoOpTilingForSimdNonDetermin();
    EXPECT_EQ(tiling.isSplitAfterAxis_, 1);
    EXPECT_EQ(tiling.singleCol_, 0);

    // 行稀疏但行过窄(256B/64核=4B切片)时回退SimdSplitIndices兜底, 防止列切片碎片化
    tiling.isSplitAfterAxis_ = 0;
    tiling.totalCoreNum_ = 64;
    tiling.afterAxis_ = 64;
    tiling.indicesAxis_ = 2;
    tiling.varInAxis_ = 8;
    tiling.indiceDtype_ = ge::DT_INT32;
    tiling.DoOpTilingForSimdNonDetermin();
    EXPECT_EQ(tiling.singleCol_, 0);
    EXPECT_EQ(tiling.isSplitAfterAxis_, 0);
    EXPECT_EQ(tiling.usedCoreNumBefore_, 2);

    // 边界锁定: rowsPerCore=7(<8)且colSliceBytes=128(恰达下限)走SplitAfter, 拦截>=误写为>
    tiling.isSplitAfterAxis_ = 0;
    tiling.totalCoreNum_ = 64;
    tiling.afterAxis_ = 2048;
    tiling.indicesAxis_ = 448;
    tiling.varInAxis_ = 8;
    tiling.indiceDtype_ = ge::DT_INT32;
    tiling.DoOpTilingForSimdNonDetermin();
    EXPECT_EQ(tiling.isSplitAfterAxis_, 1);
    EXPECT_EQ(tiling.singleCol_, 0);

    // 边界锁定: rowsPerCore=7且colSliceBytes=127(差1字节未达下限)回退兜底, 拦截字节/元素口径混淆
    tiling.isSplitAfterAxis_ = 0;
    tiling.totalCoreNum_ = 64;
    tiling.afterAxis_ = 2044;
    tiling.indicesAxis_ = 448;
    tiling.varInAxis_ = 8;
    tiling.indiceDtype_ = ge::DT_INT32;
    tiling.DoOpTilingForSimdNonDetermin();
    EXPECT_EQ(tiling.isSplitAfterAxis_, 0);
    EXPECT_EQ(tiling.singleCol_, 0);

    // 边界锁定: rowsPerCore=8(恰达门槛)且W>4KB走SingleCol, 拦截>=误写为>
    tiling.isSplitAfterAxis_ = 0;
    tiling.totalCoreNum_ = 64;
    tiling.afterAxis_ = 2048;
    tiling.indicesAxis_ = 512;
    tiling.varInAxis_ = 8;
    tiling.indiceDtype_ = ge::DT_INT32;
    tiling.DoOpTilingForSimdNonDetermin();
    EXPECT_EQ(tiling.singleCol_, 1);
    EXPECT_EQ(tiling.isSplitAfterAxis_, 0);
}

TEST_F(ScatterNdAddTiling, simd_split_indices_branches)
{
    DirectTilingEnv env;
    ASSERT_NE(env.Get(), nullptr);
    optiling::ScatterNdAddSimtTiling tiling(env.Get());

    tiling.totalCoreNum_ = 64;
    tiling.ubSize_ = kDefaultUbSize;
    tiling.afterAxis_ = 20000;
    tiling.indicesAxis_ = 32;
    tiling.rankSize_ = 1;
    tiling.varTypeSize_ = 4;
    tiling.indicesTypeSize_ = 8;
    tiling.indiceDtype_ = ge::DT_INT64;
    tiling.indiceCastMode_ = 0;
    tiling.indiceCastDtype_ = ge::DT_INT64;
    tiling.indiceCastDtypeSize_ = 0;
    tiling.DoOpTilingSimdSplitIndices();
    EXPECT_EQ(tiling.indicesFactor_, 4);
    EXPECT_LT(tiling.afterAxisFactor_, tiling.afterAxis_);
    EXPECT_GE(tiling.updateLoopSize_, 2);

    tiling.totalCoreNum_ = 64;
    tiling.ubSize_ = kDefaultUbSize;
    tiling.afterAxis_ = 1;
    tiling.indicesAxis_ = 5;
    tiling.rankSize_ = 1;
    tiling.varTypeSize_ = 4;
    tiling.indicesTypeSize_ = 8;
    tiling.indiceDtype_ = ge::DT_INT64;
    tiling.indiceCastMode_ = 0;
    tiling.indiceCastDtype_ = ge::DT_INT64;
    tiling.indiceCastDtypeSize_ = 0;
    tiling.DoOpTilingSimdSplitIndices();
    EXPECT_EQ(tiling.indicesFactor_, 5);
}

TEST_F(ScatterNdAddTiling, tiling_key_branches)
{
    DirectTilingEnv env;
    ASSERT_NE(env.Get(), nullptr);
    optiling::ScatterNdAddSimtTiling tiling(env.Get());

    tiling.isDmaPath_ = true;
    tiling.isCastIndices_ = false;
    tiling.afterAxisFactor_ = 4;
    tiling.eachCoreAfterAxisCount_ = 8;
    EXPECT_EQ(tiling.GetTilingKey(), 1101ULL);

    tiling.isDmaPath_ = true;
    tiling.isCastIndices_ = true;
    tiling.afterAxisFactor_ = 8;
    tiling.eachCoreAfterAxisCount_ = 8;
    EXPECT_EQ(tiling.GetTilingKey(), 1200ULL);

    tiling.isDmaPath_ = false;
    tiling.updateDtype_ = ge::DT_FLOAT;
    tiling.indiceShapeSize = 1;
    tiling.updateShapeSize = 1;
    tiling.outputShapeSize = 1;
    EXPECT_EQ(tiling.GetTilingKey(), static_cast<uint64_t>(ge::DT_FLOAT) + 100ULL);

    tiling.indiceShapeSize = static_cast<uint64_t>(INT32_MAX) + 1ULL;
    EXPECT_EQ(tiling.GetTilingKey(), static_cast<uint64_t>(ge::DT_FLOAT) + 200ULL);
}

TEST_F(ScatterNdAddTiling, ub_tiling_and_do_op_tiling_failure)
{
    DirectTilingEnv env;
    ASSERT_NE(env.Get(), nullptr);
    optiling::ScatterNdAddSimtTiling tiling(env.Get());
    tiling.ubSize_ = kDefaultUbSize;
    tiling.rankSize_ = 1;
    tiling.indiceShapeSize = 10;
    tiling.updateShapeSize = 5;
    tiling.updateDtype_ = ge::DT_FLOAT;
    EXPECT_EQ(tiling.UbTiling(), ge::GRAPH_FAILED);

    tiling.totalCoreNum_ = 64;
    tiling.ubSize_ = kDefaultUbSize;
    tiling.rankSize_ = 1;
    tiling.indiceShapeSize = 10;
    tiling.updateShapeSize = 5;
    tiling.updateDtype_ = ge::DT_FLOAT;
    tiling.indiceDtype_ = ge::DT_INT64;
    tiling.isDeterminstic_ = 0;
    tiling.isSimdNonDeterminstic_ = 0;
    tiling.isSort_ = 0;
    EXPECT_EQ(tiling.DoOpTiling(), ge::GRAPH_FAILED);
}

TEST_F(ScatterNdAddTiling, tiling_data_string)
{
    DirectTilingEnv env;
    ASSERT_NE(env.Get(), nullptr);
    optiling::ScatterNdAddSimtTiling tiling(env.Get());
    std::string info = tiling.TilingDataToString();
    EXPECT_NE(info.find("blockNum:"), std::string::npos);
    EXPECT_NE(info.find("singleCol:"), std::string::npos);
}

TEST_F(ScatterNdAddTiling, tiling_data_fields_roundtrip)
{
    optiling::ScatterNdAddTilingData data;
    data.set_blockNum(11);
    data.set_rankSize(2);
    data.set_blockTilingSize(12);
    data.set_tailBlockTilingSize(13);
    data.set_ubTilingSize(14);
    data.set_sliceSize(15);
    uint64_t outShape[optiling::OPTILING_MAX_SHAPE_RANK] = {1, 2, 3, 4, 5, 6, 7, 8};
    uint64_t strideList[optiling::OPTILING_MAX_RANK_COUNT] = {9, 10, 11, 12, 13, 14, 15};
    data.set_outPutShape(outShape);
    data.set_strideList(strideList);
    data.set_indiceCastMode(16);
    data.set_varInAxis(17);
    data.set_indexRankSize(18);
    data.set_afterAxis(19);
    data.set_updateLoopSize(20);
    data.set_updateTailNum(21);
    data.set_indicesLoopSize(22);
    data.set_indiceTailNum(23);
    data.set_usedCoreNumBefore(24);
    data.set_usedCoreNumAfter(25);
    data.set_indicesFactor(26);
    data.set_afterAxisFactor(27);
    data.set_eachCoreAfterAxisCount(28);
    data.set_tailCoreAfterAxisCount(29);
    data.set_tailUpdateLoopSize(30);
    data.set_tailUpdateAxisNum(31);
    data.set_ubQuantaIndxFactor(32);
    data.set_ubRowFactor(33);
    data.set_ubRowOptiFactor(34);
    data.set_eachCoreIndexCount(35);
    data.set_tailCoreIndexCount(36);
    data.set_eachCoreVarCount(37);
    data.set_tailCoreVarCount(38);
    data.set_isSplitAfterAxis(39);
    data.set_isDeterminstic(40);
    data.set_isSimdNonDeterminstic(41);
    data.set_isSort(42);
    data.set_isOpti(43);
    data.set_singleCol(44);

    EXPECT_EQ(data.get_blockNum(), 11U);
    EXPECT_EQ(data.get_rankSize(), 2U);
    EXPECT_EQ(data.get_blockTilingSize(), 12U);
    EXPECT_EQ(data.get_tailBlockTilingSize(), 13U);
    EXPECT_EQ(data.get_ubTilingSize(), 14U);
    EXPECT_EQ(data.get_sliceSize(), 15U);
    EXPECT_EQ(data.get_outPutShape()[7], 8U);
    EXPECT_EQ(data.get_strideList()[6], 15U);
    EXPECT_EQ(data.get_indiceCastMode(), 16U);
    EXPECT_EQ(data.get_varInAxis(), 17);
    EXPECT_EQ(data.get_indexRankSize(), 18);
    EXPECT_EQ(data.get_afterAxis(), 19);
    EXPECT_EQ(data.get_updateLoopSize(), 20);
    EXPECT_EQ(data.get_updateTailNum(), 21);
    EXPECT_EQ(data.get_indicesLoopSize(), 22);
    EXPECT_EQ(data.get_indiceTailNum(), 23);
    EXPECT_EQ(data.get_usedCoreNumBefore(), 24);
    EXPECT_EQ(data.get_usedCoreNumAfter(), 25);
    EXPECT_EQ(data.get_indicesFactor(), 26);
    EXPECT_EQ(data.get_afterAxisFactor(), 27);
    EXPECT_EQ(data.get_eachCoreAfterAxisCount(), 28);
    EXPECT_EQ(data.get_tailCoreAfterAxisCount(), 29);
    EXPECT_EQ(data.get_tailUpdateLoopSize(), 30);
    EXPECT_EQ(data.get_tailUpdateAxisNum(), 31);
    EXPECT_EQ(data.get_ubQuantaIndxFactor(), 32);
    EXPECT_EQ(data.get_ubRowFactor(), 33);
    EXPECT_EQ(data.get_ubRowOptiFactor(), 34);
    EXPECT_EQ(data.get_eachCoreIndexCount(), 35);
    EXPECT_EQ(data.get_tailCoreIndexCount(), 36);
    EXPECT_EQ(data.get_eachCoreVarCount(), 37);
    EXPECT_EQ(data.get_tailCoreVarCount(), 38);
    EXPECT_EQ(data.get_isSplitAfterAxis(), 39);
    EXPECT_EQ(data.get_isDeterminstic(), 40);
    EXPECT_EQ(data.get_isSimdNonDeterminstic(), 41);
    EXPECT_EQ(data.get_isSort(), 42);
    EXPECT_EQ(data.get_isOpti(), 43);
    EXPECT_EQ(data.get_singleCol(), 44);
}

TEST_F(ScatterNdAddTiling, check_scatter_ops_tensor_shape_branches)
{
    DirectTilingEnv env;
    ASSERT_NE(env.Get(), nullptr);
    optiling::CalcShapeInfo info;
    info.var_shape = gert::Shape({4, 4});
    info.out_shape = gert::Shape({4, 8});
    info.indices_shape = gert::Shape({2, 1});
    info.adds_shape = gert::Shape({2, 4});
    EXPECT_FALSE(optiling::CheckScatterOpsTensorShape(env.Get(), info));

    info.out_shape = gert::Shape({4, 4});
    info.indices_shape = gert::Shape({1});
    info.adds_shape = gert::Shape({2});
    EXPECT_TRUE(optiling::CheckScatterOpsTensorShape(env.Get(), info));
}

TEST_F(ScatterNdAddTiling, parse_reports_zero_ub_size)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterNdAdd");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling_parse, nullptr);
    fe::PlatFormInfos platform;
    ASSERT_TRUE(platform.Init());
    std::map<std::string, std::string> soc = {
        {"core_type_list", "AICore"}, {"ai_core_cnt", "64"}, {"vector_core_cnt", "64"}};
    std::map<std::string, std::string> spec = {{"ub_size", "0"}};
    platform.SetPlatformRes("SoCInfo", soc);
    platform.SetPlatformRes("AICoreSpec", spec);
    platform.SetCoreNumByCoreType("AICore");
    optiling::ScatterCompileInfo compileInfo{};
    char emptyInput[] = "{}";
    auto holder = gert::TilingParseContextFaker()
                      .SetOpType("ScatterNdAdd")
                      .KernelIONum(2, 1)
                      .Inputs({emptyInput, &platform})
                      .Outputs({&compileInfo})
                      .Build();
    const auto context = holder.GetContext<gert::KernelContext>();
    ASSERT_NE(context, nullptr);

    auto& manager = ErrorManager::GetInstance();
    (void)manager.GetRawErrorMessages();
    (void)impl->tiling_parse(context);
    const auto reports = manager.GetRawErrorMessages();
    ASSERT_FALSE(reports.empty());
    bool found = false;
    for (const auto& report : reports) {
        if (report.error_message.find("Failed to get ub size.") != std::string::npos) {
            found = true;
            break;
        }
    }
    EXPECT_TRUE(found);
}

TEST_F(ScatterNdAddTiling, parse_succeeds_with_positive_core_and_ub)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterNdAdd");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling_parse, nullptr);
    fe::PlatFormInfos platform;
    ASSERT_TRUE(platform.Init());
    std::map<std::string, std::string> soc = {
        {"core_type_list", "AICore"}, {"ai_core_cnt", "64"}, {"vector_core_cnt", "64"}};
    std::map<std::string, std::string> spec = {{"ub_size", std::to_string(kDefaultUbSize)}};
    platform.SetPlatformRes("SoCInfo", soc);
    platform.SetPlatformRes("AICoreSpec", spec);
    platform.SetCoreNumByCoreType("AICore");
    optiling::ScatterCompileInfo compileInfo{};
    char emptyInput[] = "{}";
    auto holder = gert::TilingParseContextFaker()
                      .SetOpType("ScatterNdAdd")
                      .KernelIONum(2, 1)
                      .Inputs({emptyInput, &platform})
                      .Outputs({&compileInfo})
                      .Build();
    const auto context = holder.GetContext<gert::KernelContext>();
    ASSERT_NE(context, nullptr);

    EXPECT_EQ(impl->tiling_parse(context), ge::GRAPH_SUCCESS);
    EXPECT_GT(compileInfo.core_num, 0);
    EXPECT_GT(compileInfo.ub_size, 0);
}
