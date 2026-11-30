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

#include <iostream>
#include <map>
#include <vector>

#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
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

TEST_F(TestScatterNdTiling, scatter_nd_tiling_ub_size_not_supported)
{
    // UB_SIZE equals DCACHE_SIZE (32 * 1024) so the platform-capability check fires.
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
    ExpectSingleErrorReport("EZ1009", {"ScatterNd", "not supported by kernel ScatterNd", "DCache size 32768"});
}
