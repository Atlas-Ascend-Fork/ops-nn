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
#include <iostream>
#include <map>
#include <string>
#include <gtest/gtest.h>
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "kernel_run_context_facker.h"
#include "tiling/tiling_api.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "test_cube_util.h"
#include "index/scatter_nd_common/op_host/arch35/scatter_nd_common_base_tiling.h"

using namespace std;
using namespace ge;

namespace {
struct ScatterNdParams {
    ge::DataType varDtype;
    ge::DataType indexDtype;
    gert::StorageShape varShape;
    gert::StorageShape indexShape;
    gert::StorageShape updatesShape;
};

void RunScatterNdTiling(const ScatterNdParams& params, ge::graphStatus expected, uint32_t expectedBlockDim = 0U,
                        uint64_t expectedTilingKey = 0U)
{
    std::string opType("ScatterNdMin");
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling, nullptr);
    ASSERT_NE(impl->tiling_parse, nullptr);

    string compileInfoString = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
        "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
        "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64}})";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::ScatterNdCommonCompileInfo compileInfo{};
    compileInfo.core_num = 64;
    compileInfo.ub_size = 253952;

    auto parseHolder = gert::KernelRunContextFaker()
                           .KernelIONum(2, 1)
                           .Inputs({compileInfoString.data(), &platformInfo})
                           .Outputs({&compileInfo})
                           .Build();
    auto* parseContext = parseHolder.GetContext<gert::TilingParseContext>();
    ASSERT_NE(parseContext, nullptr);
    auto* parsePlatform = parseContext->GetPlatformInfo();
    ASSERT_NE(parsePlatform, nullptr);
    ASSERT_TRUE(parsePlatform->Init());
    parsePlatform->SetPlatformRes("SoCInfo", socInfos);
    parsePlatform->SetPlatformRes("AICoreSpec", aicoreSpec);
    parsePlatform->SetCoreNumByCoreType("AICore");
    parsePlatform->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    ASSERT_EQ(impl->tiling_parse(parseHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    constexpr size_t tilingDataCap = 4096;
    constexpr size_t workspaceCap = 4096;
    auto param = gert::TilingData::CreateCap(tilingDataCap);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(workspaceCap);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    ASSERT_NE(param, nullptr);
    ASSERT_NE(wsSize, nullptr);

    auto varShape = params.varShape;
    auto indexShape = params.indexShape;
    auto updatesShape = params.updatesShape;
    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType.c_str())
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&varShape, &indexShape, &updatesShape})
                      .OutputShapes({&varShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(&platformInfo)
                      .NodeInputTd(0, params.varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, params.indexDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, params.varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, params.varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    auto* platform = context->GetPlatformInfo();
    ASSERT_NE(platform, nullptr);
    platform->SetPlatformRes("SoCInfo", socInfos);
    platform->SetPlatformRes("AICoreSpec", aicoreSpec);
    platform->SetCoreNumByCoreType("AICore");
    platform->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    EXPECT_EQ(impl->tiling(context), expected);
    if (expected == ge::GRAPH_SUCCESS) {
        EXPECT_EQ(context->GetBlockDim(), expectedBlockDim);
        EXPECT_EQ(context->GetTilingKey(), expectedTilingKey);
        const size_t* workspaceSizes = context->GetWorkspaceSizes(1);
        ASSERT_NE(workspaceSizes, nullptr);
        EXPECT_EQ(workspaceSizes[0], 0U);
    }
}
} // namespace

class ScatterNdMinTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ScatterNdMinTiling SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "ScatterNdMinTiling TearDown" << std::endl; }
};

TEST_F(ScatterNdMinTiling, tiling_simt_basic)
{
    const ScatterNdParams params{ge::DT_INT64, ge::DT_INT64, {{4, 4}, {4, 4}}, {{2, 1}, {2, 1}}, {{2, 4}, {2, 4}}};
    RunScatterNdTiling(params, ge::GRAPH_SUCCESS, 1U, 2U);
}

TEST_F(ScatterNdMinTiling, tiling_float32_basic)
{
    const ScatterNdParams params{ge::DT_FLOAT, ge::DT_INT32, {{8, 16}, {8, 16}}, {{4, 1}, {4, 1}}, {{4, 16}, {4, 16}}};
    RunScatterNdTiling(params, ge::GRAPH_SUCCESS, 1U, 2U);
}

TEST_F(ScatterNdMinTiling, tiling_float16_large)
{
    const ScatterNdParams params{
        ge::DT_FLOAT16, ge::DT_INT64, {{64, 128}, {64, 128}}, {{16, 1}, {16, 1}}, {{16, 128}, {16, 128}}};
    RunScatterNdTiling(params, ge::GRAPH_SUCCESS, 64U, 20U);
}

TEST_F(ScatterNdMinTiling, tiling_prepare_rejects_zero_platform_core_count)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterNdMin");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling_parse, nullptr);
    fe::PlatFormInfos platform;
    ASSERT_TRUE(platform.Init());
    std::map<std::string, std::string> soc = {
        {"core_type_list", "AICore"}, {"ai_core_cnt", "0"}, {"vector_core_cnt", "0"}};
    platform.SetPlatformRes("SoCInfo", soc);
    platform.SetCoreNumByCoreType("AICore");
    optiling::ScatterNdCommonCompileInfo compileInfo{};
    std::string emptyJson = "{}";
    auto holder = gert::TilingParseContextFaker()
                      .SetOpType("ScatterNdMin")
                      .KernelIONum(2, 1)
                      .Inputs({emptyJson.data(), &platform})
                      .Outputs({&compileInfo})
                      .Build();
    auto* context = holder.GetContext<gert::KernelContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(impl->tiling_parse(context), ge::GRAPH_FAILED);
}

TEST_F(ScatterNdMinTiling, tiling_prepare_rejects_zero_platform_ub_size)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterNdMin");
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
    optiling::ScatterNdCommonCompileInfo compileInfo{};
    std::string emptyJson = "{}";
    auto holder = gert::TilingParseContextFaker()
                      .SetOpType("ScatterNdMin")
                      .KernelIONum(2, 1)
                      .Inputs({emptyJson.data(), &platform})
                      .Outputs({&compileInfo})
                      .Build();
    auto* context = holder.GetContext<gert::KernelContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(impl->tiling_parse(context), ge::GRAPH_FAILED);
}
