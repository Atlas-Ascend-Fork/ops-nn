/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <gtest/gtest.h>
#include <map>
#include <string>
#include <vector>
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "tiling_context_faker.h"
#include "../../../op_host/add_rms_norm_cast_tiling.h"

namespace {
struct CastTilingResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t tilingKey = 0;
    uint32_t blockDim = 0;
    uint32_t scheduleMode = 0;
};

// Runs the registered tiling entry of AddRmsNormCast over the RegBase (A5) platform with x1 = [rows, 1, columns].
// `withCompileInfo` = false clears the compile-info slot of the tiling context, so the Regbase template sees no
// compile info and has to read the platform resources again.
CastTilingResult RunCastTiling(int64_t rows, int64_t columns, bool withCompileInfo)
{
    gert::StorageShape x = {{rows, 1, columns}, {rows, 1, columns}};
    gert::StorageShape gamma = {{columns}, {columns}};
    gert::StorageShape rstd = {{rows, 1, 1}, {rows, 1, 1}};

    std::map<std::string, std::string> socVersionInfos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    std::map<std::string, std::string> npuArchs = {{"NpuArch", "3510"}};
    std::string compileInfoString = R"({
      "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                        "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                        "CORE_NUM": 64}
                        })";
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::AddRmsNormCastCompileInfo compileInfo;

    const std::string opType("AddRmsNormCast");
    CastTilingResult result;
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    EXPECT_NE(opImpl, nullptr);
    if (opImpl == nullptr || opImpl->tiling == nullptr || opImpl->tiling_parse == nullptr) {
        return result;
    }

    // tilingParseFunc simulate
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs(
                                {const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    auto* parseContext = kernelHolder.GetContext<gert::TilingParseContext>();
    EXPECT_NE(parseContext, nullptr);
    if (parseContext == nullptr || parseContext->GetPlatformInfo() == nullptr) {
        return result;
    }
    EXPECT_TRUE(parseContext->GetPlatformInfo()->Init());
    parseContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    parseContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    parseContext->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
    parseContext->GetPlatformInfo()->SetPlatformRes("version", npuArchs);
    EXPECT_EQ(opImpl->tiling_parse(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&x, &x, &gamma})
                      .OutputShapes({&x, &x, &rstd, &x})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)}})
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    EXPECT_NE(context, nullptr);
    if (context == nullptr || context->GetPlatformInfo() == nullptr) {
        return result;
    }
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    context->GetPlatformInfo()->SetPlatformRes("version", npuArchs);

    if (!withCompileInfo) {
        // The context builder requires non-null compile info; clear its slot so that the tiling sees no compile info.
        const auto* node = context->GetComputeNodeInfo();
        EXPECT_NE(node, nullptr);
        if (node == nullptr) {
            return result;
        }
        const size_t compileInfoSlot = node->GetInputsNum() + node->GetOutputsNum();
        auto* kernel = holder.GetContext<gert::KernelContext>();
        EXPECT_NE(kernel->MutableInput(compileInfoSlot), nullptr);
        kernel->MutableInput(compileInfoSlot)->Set(nullptr, nullptr);
        EXPECT_EQ(context->GetCompileInfo(), nullptr);
    }

    result.status = opImpl->tiling(context);
    result.tilingKey = context->GetTilingKey();
    result.blockDim = context->GetBlockDim();
    result.scheduleMode = context->GetScheduleMode();
    return result;
}
} // namespace

// covers add_rms_norm_cast_tiling_arch35.cpp:307
// tiling 上下文不带 compile info 时，Regbase 模板的 GetPlatformInfo 记录“平台信息需稍后重新获取”的 DEBUG 日志，
// 随后在 DoOpTiling 中从平台信息重新获取核数和 UB 大小，tiling 仍然成功（每核一行，key=102，调度模式 1）。
TEST(AddRmsNormCastLogTextTiling, get_platform_info_without_compile_info_reads_platform_again)
{
    const auto result = RunCastTiling(4, 7168, false);
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, optiling::TILING_OFFSET_REGBASE + optiling::TILING_TYPE_MAGIC_AND_WONDERFUL);
    EXPECT_EQ(result.blockDim, 4U);
    EXPECT_EQ(result.scheduleMode, 1U);
}

// covers add_rms_norm_cast_tiling_arch35.cpp:541
// 行数不超过核数（每核一行）时选择 batch 模式模板（key=102），PostTiling 把调度模式设为 1 并记录 DEBUG 日志；
// 对照：每核多行（key=100）时不进入该分支，调度模式保持 0。
TEST(AddRmsNormCastLogTextTiling, post_tiling_sets_batch_schedule_mode_for_single_row_per_core)
{
    const auto singleRowPerCore = RunCastTiling(4, 7168, true);
    EXPECT_EQ(singleRowPerCore.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(singleRowPerCore.tilingKey, optiling::TILING_OFFSET_REGBASE + optiling::TILING_TYPE_MAGIC_AND_WONDERFUL);
    EXPECT_EQ(singleRowPerCore.blockDim, 4U);
    EXPECT_EQ(singleRowPerCore.scheduleMode, 1U);

    const auto multiRowPerCore = RunCastTiling(256, 10000, true);
    EXPECT_EQ(multiRowPerCore.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(multiRowPerCore.tilingKey, optiling::TILING_OFFSET_REGBASE + optiling::TILING_TYPE_NORMAL);
    EXPECT_EQ(multiRowPerCore.scheduleMode, 0U);
}
