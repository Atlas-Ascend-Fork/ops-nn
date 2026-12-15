/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <map>
#include <string>
#include <gtest/gtest.h>
#include "log/log.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "test_cube_util.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "../../../../op_host/arch35/sync_batch_norm_gather_stats_tiling_arch35.h"

using namespace ut_util;
using namespace std;
using namespace ge;

namespace {
struct GatherStatsTilingRun {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t tilingKey = 0;
};

// 以 total_sum=[nLength, cLength] 构造 tiling 上下文并执行注册的 tiling 入口
GatherStatsTilingRun RunTiling(int64_t nLength, int64_t cLength, uint32_t ubSize = 245760U)
{
    gert::StorageShape total_sum_shape = {{nLength, cLength}, {nLength, cLength}};
    gert::StorageShape total_square_sum_shape = {{nLength, cLength}, {nLength, cLength}};
    gert::StorageShape sample_count_shape = {{nLength}, {nLength}};
    gert::StorageShape mean_shape = {{cLength}, {cLength}};
    gert::StorageShape var_shape = {{cLength}, {cLength}};
    gert::StorageShape batch_mean_shape = {{cLength}, {cLength}};
    gert::StorageShape batch_invstd_shape = {{cLength}, {cLength}};
    gert::StorageShape running_mean_update = {{cLength}, {cLength}};
    gert::StorageShape running_var_update = {{cLength}, {cLength}};
    ge::DataType data_type = ge::DT_FLOAT;
    ge::DataType count_type = ge::DT_INT32;
    ge::Format data_format = ge::FORMAT_ND;
    string compile_info_string = R"({
          "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                            "Intrinsic_fix_pipe_l0c2out": false,
                            "Intrinsic_data_move_l12ub": true,
                            "Intrinsic_data_move_l0c2ub": true,
                            "Intrinsic_data_move_out2l1_nd2nz": false,
                            "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                            "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                            "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    {
        const std::string kDefaultUb = "245760"; // 仅供越限用例注入更小的 UB
        compile_info_string.replace(compile_info_string.find(kDefaultUb), kDefaultUb.size(), std::to_string(ubSize));
    }
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();

    // compile info
    optiling::SyncBatchNormGatherStatsCompileInfo compile_info;

    string op_type("SyncBatchNormGatherStats");
    GatherStatsTilingRun run;
    auto* op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str());
    // 本用例只在 Ascend 950 目标下编译；算子或其 tiling 入口未注册时直接失败，避免调用空指针
    EXPECT_NE(op_impl, nullptr);
    if (op_impl == nullptr || op_impl->tiling == nullptr || op_impl->tiling_parse == nullptr) {
        ADD_FAILURE() << "tiling or tiling_parse of " << op_type << " is not registered";
        return run;
    }
    auto tiling_func = op_impl->tiling;
    auto tiling_parse_func = op_impl->tiling_parse;

    // tilingParseFunc simulate
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    EXPECT_NE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo(), nullptr);
    if (kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo() == nullptr) {
        return run;
    }
    EXPECT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    EXPECT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    EXPECT_NE(param, nullptr);
    if (param == nullptr) {
        return run;
    }
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(5, 4)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes(
                          {&total_sum_shape, &total_square_sum_shape, &sample_count_shape, &mean_shape, &var_shape})
                      .OutputShapes({&batch_mean_shape, &batch_invstd_shape, &running_mean_update, &running_var_update})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, data_type, data_format, data_format)
                      .NodeInputTd(1, data_type, data_format, data_format)
                      .NodeInputTd(2, count_type, data_format, data_format)
                      .NodeInputTd(3, data_type, data_format, data_format)
                      .NodeInputTd(4, data_type, data_format, data_format)
                      .NodeOutputTd(0, data_type, data_format, data_format)
                      .NodeOutputTd(1, data_type, data_format, data_format)
                      .NodeOutputTd(2, data_type, data_format, data_format)
                      .NodeOutputTd(3, data_type, data_format, data_format)
                      .NodeAttrs({{"momentum", Ops::NN::AnyValue::CreateFrom<float>(1e-01)},
                                  {"eps", Ops::NN::AnyValue::CreateFrom<float>(1e-05)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    EXPECT_NE(tiling_context->GetPlatformInfo(), nullptr);
    if (tiling_context->GetPlatformInfo() == nullptr) {
        return run;
    }
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    run.status = tiling_func(tiling_context);
    if (run.status == ge::GRAPH_SUCCESS) {
        run.tilingKey = tiling_context->GetTilingKey();
    }
    return run;
}
} // namespace

class SyncBatchNormGatherStatsLogTextTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SyncBatchNormGatherStatsLogTextTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SyncBatchNormGatherStatsLogTextTiling TearDown" << std::endl; }
};

// covers sync_batch_norm_gather_stats_tiling_arch35.cpp:782-800
// N 全加载路径（nTileNum_ 为 0，tiling key 10001）tiling 成功，PostTiling 末尾的 PrintTilingData 逐项打印 tiling 数据；
// DEBUG 日志不进 ErrorManager，只断言状态与 tiling key
TEST_F(SyncBatchNormGatherStatsLogTextTiling, n_full_load_tiling_prints_tiling_data)
{
    const auto run = RunTiling(16, 100);
    EXPECT_EQ(run.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(run.tilingKey, 10001U);
}

// covers sync_batch_norm_gather_stats_tiling_arch35.cpp:659-667
// UB 只有 4 KB 时 nNotFullLoad 路径算出的 C 轴切分数为 0，tiling 失败并经 EZ1008 上报带当前值的 reason。
TEST_F(SyncBatchNormGatherStatsLogTextTiling, small_ub_reports_c_tile_num_with_actual_value)
{
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    (void)manager.GetRawErrorMessages();
    const auto run = RunTiling(16, 100, 4096U);
    EXPECT_EQ(run.status, ge::GRAPH_FAILED);
    const auto errors = manager.GetRawErrorMessages();
    std::string text;
    for (const auto& err : errors) {
        std::string line = std::string(err.error_id);
        for (const auto& kv : err.args_map) {
            line += " " + kv.first + "=" + kv.second;
        }
        std::cout << "[reason-text ut] " << line << std::endl;
        text += line + "\n";
    }
    EXPECT_NE(text.find("EZ1008"), std::string::npos) << text;
    EXPECT_NE(text.find("cTileNum must be positive, but got 0"), std::string::npos) << text;
}
