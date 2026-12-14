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
#include <string>
#include <type_traits>
#include <vector>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "tiling_context_faker.h"
#include "../../../op_host/add_rms_norm_tiling.h"

namespace {
using ErrSnapshot = std::decay_t<decltype(ErrorManager::GetInstance().GetRawErrorMessages())>;

// Runs `action` and returns every error the operator reported to ErrorManager while it ran.
template <typename Action>
ErrSnapshot CollectReportedErrors(Action action)
{
    auto& manager = ErrorManager::GetInstance();
    EXPECT_EQ(manager.Init(), 0);
    (void)manager.GetRawErrorMessages();
    action();
    return manager.GetRawErrorMessages();
}

// x1/x2 are [1, 1024] and gamma is [1024]; TilingSplitD only reads the node name before the check under test.
gert::KernelRunContextHolder MakeContext()
{
    static optiling::AddRmsNormCompileInfo compileInfo;
    static auto tilingData = gert::TilingData::CreateCap(4096);
    static auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    static fe::PlatFormInfos platform;
    platform.Init();
    gert::StorageShape x({1, 1024}, {1, 1024});
    gert::StorageShape gamma({1024}, {1024});
    gert::StorageShape rstd({1, 1}, {1, 1});
    return gert::TilingContextFaker()
        .SetOpType("AddRmsNorm")
        .NodeIoNum(3, 3)
        .IrInstanceNum({1, 1, 1})
        .InputShapes({&x, &x, &gamma})
        .OutputShapes({&x, &x, &rstd})
        .CompileInfo(&compileInfo)
        .PlatformInfo(&platform)
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({})
        .TilingData(tilingData.get())
        .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get()))
        .Build();
}
} // namespace

// covers add_rms_norm_tiling_arch35.cpp:358
// 直接调用 add_rms_norm_tiling.h 中声明的 TilingSplitD，并令 vlfp32 超过 uint32 上限（rowFactor = vlfp32，
// 是该判断条件中唯一能越界的项）：SplitD 拒绝，并通过 ErrorReport::TilingFailure 上报 EZ1008 及补充了上限的新说明。
TEST(AddRmsNormLogTextTiling, split_d_rejects_row_factor_beyond_uint32_range)
{
    auto holder = MakeContext();
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    constexpr uint64_t uint32Max = 4294967295ULL;
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    const auto errors = CollectReportedErrors([&] {
        status = optiling::addRmsNormRegbase::TilingSplitD(context, 1U, 1024U, 1U, 245760U, ge::DT_FLOAT16, 2U,
                                                           uint32Max + 1U, 1e-6f, 1.0f / 1024.0f);
    });
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ1008");
    EXPECT_EQ(errors[0].args_map.at("reason"),
              "Derived SplitD parameters do not fit the tiling representation: blockFactor=1, rowFactor=4294967296, "
              "ubFactor=1024, ubLoop=1, columnBufferLength=1024, usedCores=1, platformCores=1; check the selected "
              "SplitD route and platform limits: blockFactor, rowFactor, ubFactor, ubLoop and columnBufferLength must "
              "not exceed 4294967295 (the maximum of uint32), and usedCores must not exceed platformCores");
}

// 对照用例：同一组输入配上平台常见的 vlfp32（Ascend950 上为 64）时各派生参数都不越界，SplitD 正常写出 key=2000 的
// tiling。
TEST(AddRmsNormLogTextTiling, split_d_accepts_row_factor_within_uint32_range)
{
    auto holder = MakeContext();
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ge::graphStatus status = ge::GRAPH_FAILED;
    const auto errors = CollectReportedErrors([&] {
        status = optiling::addRmsNormRegbase::TilingSplitD(context, 1U, 1024U, 1U, 245760U, ge::DT_FLOAT16, 2U, 64U,
                                                           1e-6f, 1.0f / 1024.0f);
    });
    EXPECT_EQ(status, ge::GRAPH_SUCCESS);
    EXPECT_TRUE(errors.empty());
    EXPECT_EQ(context->GetTilingKey(), 2000U);
    EXPECT_EQ(context->GetBlockDim(), 1U);
}
