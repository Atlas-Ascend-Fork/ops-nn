/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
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
#include "op_host/op_const_def_nn.h"
#include "platform/platform_infos_def.h"
#include "tiling_context_faker.h"
#include "../../../op_host/op_tiling/add_rms_norm_hi_f4_quant_tiling.h"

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

gert::StorageShape MakeShape(std::initializer_list<int64_t> dims)
{
    gert::StorageShape shape;
    for (auto dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

// Exposes betaFlag_ so a test can prove that the beta branch of CheckInputShapeValue is entered.
struct BetaFlagProbe : optiling::AddRmsNormHiF4QuantRFullLoadTiling {
    using AddRmsNormHiF4QuantRFullLoadTiling::AddRmsNormHiF4QuantRFullLoadTiling;
    uint32_t BetaFlag() const { return betaFlag_; }
};

// x1 is [8, 64] and gamma is [64]; `x2Dims` and `betaDims` select the shapes of x2 and of the optional input beta.
gert::KernelRunContextHolder MakeContext(const optiling::AddRmsNormHiF4QuantCompileInfo* compileInfo,
                                         std::initializer_list<int64_t> x2Dims, std::initializer_list<int64_t> betaDims)
{
    static auto tilingData = gert::TilingData::CreateCap(4096);
    static auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    static fe::PlatFormInfos platform;
    platform.Init();
    auto x1Shape = MakeShape({8, 64});
    auto x2Shape = MakeShape(x2Dims);
    auto gammaShape = MakeShape({64});
    auto betaShape = MakeShape(betaDims);
    auto yShape = MakeShape({8, 64});
    auto xOutShape = MakeShape({8, 64});
    auto scaleShape = MakeShape({8, 1, 1});
    auto rstdShape = MakeShape({8, 1, 1});
    return gert::TilingContextFaker()
        .SetOpType("AddRmsNormHiF4Quant")
        .NodeIoNum(4, 4)
        .IrInstanceNum({1, 1, 1, 1})
        .InputShapes({&x1Shape, &x2Shape, &gammaShape, &betaShape})
        .OutputShapes({&yShape, &xOutShape, &scaleShape, &rstdShape})
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_HIFLOAT4, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, Ops::NN::DT_HIFLOAT4_SCALE, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({})
        .CompileInfo(compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platform))
        .TilingData(tilingData.get())
        .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get()))
        .Build();
}
} // namespace

// covers add_rms_norm_hi_f4_quant_tiling_base.cpp:93
// x2 与 x1 的维度值不一致时输入 shape 校验失败；改动后的日志经 OP_LOGE_WITHOUT_REPORT 只写 plog，
// ErrorManager 中留下的是紧随其前的 NormCheck::CheckShapeSame 上报的 EZ0010（x1、x2 及两个形状）。
TEST(AddRmsNormHiF4QuantLogTextTiling, input_shape_value_rejects_x2_shape_value_mismatch)
{
    optiling::AddRmsNormHiF4QuantCompileInfo compileInfo{2, 262144};
    auto holder = MakeContext(&compileInfo, {8, 65}, {64});
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    optiling::AddRmsNormHiF4QuantRFullLoadTiling tiling(context);
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    const auto errors = CollectReportedErrors([&] { status = tiling.CheckInputShapeValue(); });
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ0010");
    EXPECT_EQ(errors[0].args_map.at("param_names"), "x1, x2");
    EXPECT_EQ(errors[0].args_map.at("incorrect_shapes"), "[8, 64], [8, 65]");
    EXPECT_EQ(errors[0].args_map.at("reason"), "The tensor shapes must be equal");
}

// covers add_rms_norm_hi_f4_quant_tiling_base.cpp:93
// x2 与 x1 的维数不一致时同样走到该语句，ErrorManager 中是 CheckShapeSame 上报的 EZ0013（x1、x2 的维数）。
TEST(AddRmsNormHiF4QuantLogTextTiling, input_shape_value_rejects_x2_rank_mismatch)
{
    optiling::AddRmsNormHiF4QuantCompileInfo compileInfo{2, 262144};
    auto holder = MakeContext(&compileInfo, {8, 1, 64}, {64});
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    optiling::AddRmsNormHiF4QuantRFullLoadTiling tiling(context);
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    const auto errors = CollectReportedErrors([&] { status = tiling.CheckInputShapeValue(); });
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ0013");
    EXPECT_EQ(errors[0].args_map.at("param_names"), "x1, x2");
    EXPECT_EQ(errors[0].args_map.at("incorrect_dims"), "2, 3");
    EXPECT_EQ(errors[0].args_map.at("reason"), "The tensor ranks must be equal");
}

// covers add_rms_norm_hi_f4_quant_tiling_base.cpp:116
// beta 的形状与 gamma 不一致时输入 shape 校验失败；改动后的日志经 OP_LOGE_WITHOUT_REPORT 只写 plog，
// ErrorManager 中留下的是 CheckShapeSame 上报的 EZ0010（gamma、beta 及两个形状）。
TEST(AddRmsNormHiF4QuantLogTextTiling, input_shape_value_rejects_beta_shape_mismatch)
{
    optiling::AddRmsNormHiF4QuantCompileInfo compileInfo{2, 262144};
    auto holder = MakeContext(&compileInfo, {8, 64}, {65});
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    BetaFlagProbe tiling(context);
    ASSERT_EQ(tiling.CheckOptionalInput(), ge::GRAPH_SUCCESS);
    ASSERT_EQ(tiling.BetaFlag(), 1U);
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    const auto errors = CollectReportedErrors([&] { status = tiling.CheckInputShapeValue(); });
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ0010");
    EXPECT_EQ(errors[0].args_map.at("param_names"), "gamma, beta");
    EXPECT_EQ(errors[0].args_map.at("incorrect_shapes"), "[64], [65]");
    EXPECT_EQ(errors[0].args_map.at("reason"), "The tensor shapes must be equal");
}

// 对照用例：beta 与 gamma 形状一致时同一条校验路径通过且不上报，说明上面两个用例的失败确实来自形状不一致。
TEST(AddRmsNormHiF4QuantLogTextTiling, input_shape_value_accepts_matching_shapes)
{
    optiling::AddRmsNormHiF4QuantCompileInfo compileInfo{2, 262144};
    auto holder = MakeContext(&compileInfo, {8, 64}, {64});
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    BetaFlagProbe tiling(context);
    ASSERT_EQ(tiling.CheckOptionalInput(), ge::GRAPH_SUCCESS);
    ASSERT_EQ(tiling.BetaFlag(), 1U);
    ge::graphStatus status = ge::GRAPH_FAILED;
    const auto errors = CollectReportedErrors([&] { status = tiling.CheckInputShapeValue(); });
    EXPECT_EQ(status, ge::GRAPH_SUCCESS);
    EXPECT_TRUE(errors.empty());
}
