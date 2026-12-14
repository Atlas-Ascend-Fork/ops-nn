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
#include <vector>
#include "log/log.h"
#include <gtest/gtest.h>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "register/op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "../../../../op_host/arch35/scatter_tiling_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"

using namespace std;
using namespace ge;
using namespace ut_util;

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
};

static void ExecuteTestCase(const ScatterNdAddOpsParamInfos& scatterNdAddOpsParamInfos, int32_t deterministic,
                            gert::StorageShape* output = nullptr)
{
    string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;

    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    // platform info
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    // compile info
    optiling::ScatterCompileInfo compileInfo;
    compileInfo.core_num = 64;
    compileInfo.ub_size = 253952;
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
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&varShape, &indiceShape, &updateShape})
                      .OutputShapes({output == nullptr ? &varShape : output})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, scatterNdAddOpsParamInfos.varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, scatterNdAddOpsParamInfos.indiceDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, scatterNdAddOpsParamInfos.varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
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

    if (output == nullptr) {
        EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
        return;
    }
    auto& manager = ErrorManager::GetInstance();
    (void)manager.GetRawErrorMessages();
    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_FAILED);
    const auto reports = manager.GetRawErrorMessages();
    ASSERT_FALSE(reports.empty());
    EXPECT_EQ(reports.front().error_id, "EZ0012");
    EXPECT_NE(reports.front().error_message.find("Output rank must be at least the indices depth 2"),
              std::string::npos);
}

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
    auto holder = gert::TilingParseContextFaker()
                      .SetOpType("ScatterNdAdd")
                      .KernelIONum(2, 1)
                      .Inputs({const_cast<char*>("{}"), &platform})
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
