/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.  See LICENSE in the root of
 * the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <map>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "platform/platform_infos_def.h"
#include "tiling_context_faker.h"
#include "../../../op_host/add_rms_norm_quant_tiling.h"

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

// Exposes the protected GetShapeAttrsInfo, which runs the input checks in their real order.
struct ShapeAttrsInfoProbe : optiling::AddRmsNormQuantRegbaseTiling {
    using AddRmsNormQuantRegbaseTiling::AddRmsNormQuantRegbaseTiling;
    ge::graphStatus RunShapeAttrsInfo() { return GetShapeAttrsInfo(); }
};

// x1/x2/y1/x are [8, 64] and gamma/scales1 are [64]; the optional scales2, zero_points1, zero_points2 and beta
// inputs are absent. `compileInfo`, `platform` and `workspace` must outlive the returned context; `tilingData` is
// the buffer returned by gert::TilingData::CreateCap.
gert::KernelRunContextHolder MakeDtypeContext(ge::DataType xDtype, ge::DataType scales1Dtype,
                                              optiling::AddRmsNormQuantCompileInfo* compileInfo,
                                              fe::PlatFormInfos* platform, const void* tilingData,
                                              const gert::ContinuousVector* workspace)
{
    gert::StorageShape x({8, 64}, {8, 64});
    gert::StorageShape weight({64}, {64});
    return gert::TilingContextFaker()
        .SetOpType("AddRmsNormQuant")
        .NodeIoNum(8, 3)
        .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1})
        .InputShapes({&x, &x, &weight, &weight, nullptr, nullptr, nullptr, nullptr})
        .OutputShapes({&x, &x, &x})
        .NodeInputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, scales1Dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({})
        .CompileInfo(compileInfo)
        .PlatformInfo(platform)
        .TilingData(tilingData)
        .Workspace(workspace)
        .Build();
}
} // namespace

// covers add_rms_norm_quant_tiling_arch35.cpp:417
// scales1 的 dtype 与 x1 不同且不是 fp32 时 tiling 拒绝，并上报 EZ0020：参数名 scales1、scales1 自己的 dtype，
// 以及写明 x1 dtype 的原因说明（x1 为 fp16、scales1 为 bf16，以及反过来两种组合）。
TEST(AddRmsNormQuantLogTextTiling, input_dtype_rejects_scales1_dtype_different_from_x1)
{
    const std::vector<std::pair<ge::DataType, ge::DataType>> dtypePairs = {{ge::DT_FLOAT16, ge::DT_BF16},
                                                                           {ge::DT_BF16, ge::DT_FLOAT16}};
    for (const auto& dtypePair : dtypePairs) {
        SCOPED_TRACE(::testing::Message() << "x1 dtype " << Ops::Base::ToString(dtypePair.first) << ", scales1 dtype "
                                          << Ops::Base::ToString(dtypePair.second));
        optiling::AddRmsNormQuantCompileInfo compileInfo{};
        fe::PlatFormInfos platform;
        ASSERT_TRUE(platform.Init());
        auto tilingData = gert::TilingData::CreateCap(4096);
        auto workspaceHolder = gert::ContinuousVector::Create<size_t>(1);
        ASSERT_NE(tilingData, nullptr);
        ASSERT_NE(workspaceHolder, nullptr);
        auto holder = MakeDtypeContext(dtypePair.first, dtypePair.second, &compileInfo, &platform, tilingData.get(),
                                       reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get()));
        auto* context = holder.GetContext<gert::TilingContext>();
        ASSERT_NE(context, nullptr);
        ShapeAttrsInfoProbe tiling(context);
        ge::graphStatus status = ge::GRAPH_SUCCESS;
        const auto errors = CollectReportedErrors([&] { status = tiling.RunShapeAttrsInfo(); });
        EXPECT_EQ(status, ge::GRAPH_FAILED);
        ASSERT_EQ(errors.size(), 1U);
        EXPECT_EQ(errors[0].error_id, "EZ0020");
        EXPECT_EQ(errors[0].args_map.at("param_name"), "scales1");
        // 改动后上报的是 scales1 自己的 dtype，不再是 x1 的 dtype。
        EXPECT_EQ(errors[0].args_map.at("incorrect_dtype"), Ops::Base::ToString(dtypePair.second));
        EXPECT_NE(errors[0].args_map.at("incorrect_dtype"), Ops::Base::ToString(dtypePair.first));
        EXPECT_EQ(errors[0].args_map.at("reason"),
                  "The dtype of scales1 must be fp32 when it is not the same as the dtype of x1 (" +
                      Ops::Base::ToString(dtypePair.first) + ")");
    }
}

// 对照用例：scales1 与 x1 的 dtype 相同（或 scales1 为 fp32）时同一条校验通过且不上报。
TEST(AddRmsNormQuantLogTextTiling, input_dtype_accepts_scales1_same_as_x1_or_fp32)
{
    const std::vector<std::pair<ge::DataType, ge::DataType>> dtypePairs = {{ge::DT_FLOAT16, ge::DT_FLOAT16},
                                                                           {ge::DT_FLOAT16, ge::DT_FLOAT}};
    for (const auto& dtypePair : dtypePairs) {
        SCOPED_TRACE(::testing::Message() << "x1 dtype " << Ops::Base::ToString(dtypePair.first) << ", scales1 dtype "
                                          << Ops::Base::ToString(dtypePair.second));
        optiling::AddRmsNormQuantCompileInfo compileInfo{};
        fe::PlatFormInfos platform;
        ASSERT_TRUE(platform.Init());
        auto tilingData = gert::TilingData::CreateCap(4096);
        auto workspaceHolder = gert::ContinuousVector::Create<size_t>(1);
        auto holder = MakeDtypeContext(dtypePair.first, dtypePair.second, &compileInfo, &platform, tilingData.get(),
                                       reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get()));
        auto* context = holder.GetContext<gert::TilingContext>();
        ASSERT_NE(context, nullptr);
        optiling::AddRmsNormQuantRegbaseTiling tiling(context);
        bool accepted = false;
        const auto errors = CollectReportedErrors([&] { accepted = tiling.CheckInputDtype(); });
        EXPECT_TRUE(accepted);
        EXPECT_TRUE(errors.empty());
    }
}
