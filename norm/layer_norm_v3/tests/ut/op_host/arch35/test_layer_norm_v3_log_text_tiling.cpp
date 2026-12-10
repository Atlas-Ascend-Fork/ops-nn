/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <map>
#include <string>
#include <vector>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "log/log.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "tiling_context_faker.h"
#include "ut_op_util.h"
#include "../../../../op_host/arch35/layer_norm_v3_tiling_arch35.h"

using namespace ge;

namespace {
constexpr const char* OP_TYPE = "LayerNormV3";

// Runs `action` and returns the text of every message the operator reported to ErrorManager while it ran.
template <typename Action>
std::string CollectReportedMessages(Action action)
{
    auto& manager = ErrorManager::GetInstance();
    EXPECT_EQ(manager.Init(), 0);
    (void)manager.GetRawErrorMessages();
    action();
    std::string text;
    for (const auto& error : manager.GetRawErrorMessages()) {
        text += error.error_message + "\n";
    }
    (void)manager.GetRawErrorMessages();
    return text;
}

gert::StorageShape MakeShape(std::initializer_list<int64_t> dims)
{
    gert::StorageShape shape;
    for (auto dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

// Hardware description of an Ascend950 target (64 cores) whose UB size is `ubSize` bytes.
std::string MakeCompileInfoString(const char* ubSize)
{
    return std::string(R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1", )"
                       R"("Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, )"
                       R"("Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false, )"
                       R"("UB_SIZE": )") +
           ubSize +
           R"(, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, )"
           R"("CORE_NUM": 64, "socVersion": "Ascend950"}})";
}

// Parsed platform resources of one Ascend950 (regbase) target; `platform` backs the parse and the tiling context.
struct PlatformFixture {
    explicit PlatformFixture(const char* ubSize) : compileInfoString(MakeCompileInfoString(ubSize))
    {
        GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics, socVersion);
        (void)platform.Init();
    }

    // Copies the parsed resources into the `fe::PlatFormInfos` instance referenced by a context.
    void Attach(fe::PlatFormInfos& info)
    {
        info.SetPlatformRes("version", socVersion);
        info.SetPlatformRes("SoCInfo", socInfos);
        info.SetPlatformRes("AICoreSpec", aicoreSpec);
        info.SetCoreNumByCoreType("AICore");
        info.SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    }

    std::string compileInfoString;
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> socVersion;
    fe::PlatFormInfos platform;
};

// Runs the registered tiling_parse of LayerNormV3; `compileInfo` receives the parsed values.
ge::graphStatus RunTilingParse(PlatformFixture& fixture, optiling::LayerNormV3OpInfo& compileInfo)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl(OP_TYPE);
    EXPECT_NE(impl, nullptr);
    if (impl == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto holder = gert::KernelRunContextFaker()
                      .SetOpType(OP_TYPE)
                      .KernelIONum(2, 1)
                      .Inputs({const_cast<char*>(fixture.compileInfoString.c_str()),
                               reinterpret_cast<void*>(&fixture.platform)})
                      .Outputs({static_cast<void*>(&compileInfo)})
                      .Build();
    auto* context = holder.GetContext<gert::TilingParseContext>();
    (void)context->GetPlatformInfo()->Init();
    fixture.Attach(*context->GetPlatformInfo());
    return impl->tiling_parse(holder.GetContext<gert::KernelContext>());
}

// Builds a tiling context of a 3-input/3-output LayerNormV3 node with fp32 tensors and the given axes.
// `tilingData` is the buffer returned by gert::TilingData::CreateCap.
gert::KernelRunContextHolder MakeTilingContext(PlatformFixture& fixture, optiling::LayerNormV3OpInfo* compileInfo,
                                               gert::StorageShape& xShape, gert::StorageShape& gammaShape,
                                               gert::StorageShape& yShape, gert::StorageShape& statsShape,
                                               int64_t beginNormAxis, int64_t beginParamsAxis, void* tilingData)
{
    static auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(OP_TYPE)
                      .NodeIoNum(3, 3)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, &gammaShape, &gammaShape})
                      .OutputShapes({&yShape, &statsShape, &statsShape})
                      .CompileInfo(compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&fixture.platform))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"begin_norm_axis", Ops::NN::AnyValue::CreateFrom<int64_t>(beginNormAxis)},
                                  {"begin_params_axis", Ops::NN::AnyValue::CreateFrom<int64_t>(beginParamsAxis)},
                                  {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-05)}})
                      .TilingData(tilingData)
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get()))
                      .Build();
    fixture.Attach(*holder.GetContext<gert::TilingContext>()->GetPlatformInfo());
    return holder;
}
} // namespace

// covers layer_norm_v3_tiling.cpp:45
// 平台 UB 大小为 0 字节时，注册的 tiling_parse（TilingPrepare4LayerNormV3CompileInfo）返回失败，
// 并上报 "Get ub size failed, ub size: 0 bytes"
TEST(LayerNormV3LogTextTiling, tiling_prepare_rejects_zero_ub_size)
{
    PlatformFixture fixture("0");
    optiling::LayerNormV3OpInfo compileInfo{};
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    const auto messages = CollectReportedMessages([&] { status = RunTilingParse(fixture, compileInfo); });
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    EXPECT_NE(messages.find("Get ub size failed, ub size: 0 bytes"), std::string::npos) << messages;
}

// covers layer_norm_v3_regbase_norm_not_equal_params_tiling.cpp:195
// NormNotEqualParams 模板：begin_norm_axis(2) > begin_params_axis(1)、b=4 无法全载，
// ComputeTiling 返回 false，DoOpTiling 记录“无可用 ubFactor”并返回 GRAPH_PARAM_INVALID
TEST(LayerNormV3LogTextTiling, norm_not_equal_params_is_not_capable_when_b_cannot_be_loaded)
{
    PlatformFixture fixture("245760");
    optiling::LayerNormV3OpInfo compileInfo{};
    ASSERT_EQ(RunTilingParse(fixture, compileInfo), ge::GRAPH_SUCCESS);

    auto xShape = MakeShape({1, 4, 8000});
    auto gammaShape = MakeShape({4, 8000});
    auto yShape = MakeShape({1, 4, 8000});
    auto statsShape = MakeShape({1, 4, 1});
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto holder = MakeTilingContext(fixture, &compileInfo, xShape, gammaShape, yShape, statsShape, 2, 1,
                                    tilingData.get());
    optiling::LayerNormV3RegBaseNormNotEqualParamsTiling tiling(holder.GetContext<gert::TilingContext>());

    EXPECT_EQ(tiling.DoTiling(), ge::GRAPH_PARAM_INVALID);
}
