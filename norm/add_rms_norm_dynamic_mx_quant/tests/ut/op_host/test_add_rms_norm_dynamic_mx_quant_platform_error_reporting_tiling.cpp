/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <cstdint>
#include <map>
#include <string>
#include <vector>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "platform/platform_infos_def.h"
#include "exe_graph/runtime/compute_node_info.h"
#include "exe_graph/runtime/kernel_context.h"
#include "tiling_context_faker.h"
#include "op_impl_registry.h"
#include "../../../op_host/add_rms_norm_dynamic_mx_quant_tiling.h"
namespace {
gert::KernelRunContextHolder MakeMxContext(optiling::AddRmsNormDynamicMxQuantCompileInfo* compileInfo)
{
    static auto tilingData = gert::TilingData::CreateCap(4096);
    reinterpret_cast<gert::TilingData*>(tilingData.get())->SetDataSize(0);
    static auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    static fe::PlatFormInfos platform;
    platform.Init();
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    static gert::StorageShape x1 = gert::StorageShape{{8, 64}, {8, 64}};
    static gert::StorageShape x2 = gert::StorageShape{{8, 64}, {8, 64}};
    static gert::StorageShape gamma = gert::StorageShape{{64}, {64}};
    static gert::StorageShape beta = gert::StorageShape{{64}, {64}};
    static gert::StorageShape x3 = gert::StorageShape{{8, 64}, {8, 64}};
    static gert::StorageShape y = gert::StorageShape{{8, 64}, {8, 64}};
    static gert::StorageShape xout = gert::StorageShape{{8, 64}, {8, 64}};
    static gert::StorageShape mxscale = gert::StorageShape{{8, 1, 2}, {8, 1, 2}};
    static gert::StorageShape rstd = gert::StorageShape{{8, 1}, {8, 1}};

    return gert::TilingContextFaker()
        .SetOpType("AddRmsNormDynamicMxQuant")
        .NodeIoNum(5, 4)
        .IrInstanceNum({1, 1, 1, 1, 1})
        .InputShapes({&x1, &x2, &gamma, &beta, &x3})
        .OutputShapes({&y, &xout, &mxscale, &rstd})
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({
            {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6f)},
            {"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
            {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>(std::string("rint"))},
            {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(36)},
            {"output_rstd", Ops::NN::AnyValue::CreateFrom<bool>(true)},
        })
        .CompileInfo(compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platform))
        .TilingData(tilingData.get())
        .Workspace(workspace)
        .Build();
}
} // namespace
TEST(AddRmsNormDynamicMxQuantPlatformErrorReporting, MissingPlatformReportsOneFormalError)
{
    optiling::AddRmsNormDynamicMxQuantCompileInfo info{};
    auto holder = MakeMxContext(&info);
    auto* context = holder.GetContext<gert::TilingContext>();
    auto* kernel = holder.GetContext<gert::KernelContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_NE(context->GetComputeNodeInfo(), nullptr);
    const size_t slot = context->GetComputeNodeInfo()->GetInputsNum() + context->GetComputeNodeInfo()->GetOutputsNum() +
                        1U;
    ASSERT_NE(kernel->MutableInput(slot), nullptr);
    kernel->MutableInput(slot)->Set(nullptr, nullptr);
    ASSERT_EQ(context->GetPlatformInfo(), nullptr);
    ASSERT_NE(kernel->MutableInput(slot - 1U), nullptr);
    kernel->MutableInput(slot - 1U)->Set(nullptr, nullptr);
    ASSERT_EQ(context->GetCompileInfo(), nullptr);
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("AddRmsNormDynamicMxQuant");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling, nullptr);
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    manager.GetRawErrorMessages();
    EXPECT_EQ(impl->tiling(context), ge::GRAPH_FAILED);
    const auto errors = manager.GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ9999");
    std::cout << "[inner-error ut] error_id=" << errors[0].error_id << " message=" << errors[0].error_message
              << std::endl;
    EXPECT_NE(errors[0].error_message.find("Missing platform metadata and cached compile information"),
              std::string::npos);
}

class AddRmsNormDynamicMxQuantCachedResourcesTest : public testing::TestWithParam<bool> {};

TEST_P(AddRmsNormDynamicMxQuantCachedResourcesTest, ValidPlatformUsesRuntimeResources)
{
    optiling::AddRmsNormDynamicMxQuantCompileInfo info{};
    info.totalCoreNum = 40;
    info.totalUbSize = 196608;
    info.vRegSize = 256;
    info.ubBlockSize = GetParam() ? 32 : 0;
    info.isRegbase = true;
    auto holder = MakeMxContext(&info);
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_NE(context->GetPlatformInfo(), nullptr);
    std::map<std::string, std::string> versionInfo{{"NpuArch", "3510"}};
    context->GetPlatformInfo()->SetPlatformRes("version", versionInfo);
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("AddRmsNormDynamicMxQuant");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling, nullptr);
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    manager.GetRawErrorMessages();
    EXPECT_EQ(impl->tiling(context), ge::GRAPH_SUCCESS);
    EXPECT_GT(context->GetBlockDim(), 0U);
    EXPECT_GT(context->GetRawTilingData()->GetDataSize(), 0U);
    EXPECT_TRUE(manager.GetRawErrorMessages().empty());
}

INSTANTIATE_TEST_SUITE_P(ExplicitAndDefaultUbBlock, AddRmsNormDynamicMxQuantCachedResourcesTest,
                         testing::Values(true, false));

TEST(AddRmsNormDynamicMxQuantPlatformErrorReporting, MissingCachedVectorUsesPlatformResources)
{
    optiling::AddRmsNormDynamicMxQuantCompileInfo info{};
    info.totalCoreNum = 40;
    info.totalUbSize = 196608;
    info.isRegbase = true;
    auto holder = MakeMxContext(&info);
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_NE(context->GetPlatformInfo(), nullptr);
    std::map<std::string, std::string> versionInfo{{"NpuArch", "3510"}};
    context->GetPlatformInfo()->SetPlatformRes("version", versionInfo);
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("AddRmsNormDynamicMxQuant");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling, nullptr);
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    manager.GetRawErrorMessages();
    EXPECT_EQ(impl->tiling(context), ge::GRAPH_SUCCESS);
    EXPECT_GT(context->GetBlockDim(), 0U);
    EXPECT_GT(context->GetRawTilingData()->GetDataSize(), 0U);
    EXPECT_TRUE(manager.GetRawErrorMessages().empty());
}

namespace {
struct ExposedMxTiling : optiling::AddRmsNormDynamicMxQuantRFullLoadTiling {
    using AddRmsNormDynamicMxQuantRFullLoadTiling::AddRmsNormDynamicMxQuantRFullLoadTiling;
    void SetBetaFlag(uint32_t flag) { betaFlag_ = flag; }
};

gert::KernelRunContextHolder MakePartialMxInputContext(size_t inputIrNum,
                                                       const std::vector<gert::StorageShape*>& inShapes,
                                                       optiling::AddRmsNormDynamicMxQuantCompileInfo* compileInfo)
{
    static gert::StorageShape y{{8, 64}, {8, 64}};
    static gert::StorageShape xout{{8, 64}, {8, 64}};
    static gert::StorageShape mxscale{{8, 1, 2}, {8, 1, 2}};
    static gert::StorageShape rstd{{8, 1}, {8, 1}};
    static auto tilingData = gert::TilingData::CreateCap(4096);
    static auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    static fe::PlatFormInfos platform;
    platform.Init();

    gert::TilingContextFaker faker;
    faker.SetOpType("AddRmsNormDynamicMxQuant")
        .NodeIoNum(inputIrNum, 4)
        .InputShapes(inShapes)
        .OutputShapes({&y, &xout, &mxscale, &rstd})
        .NodeOutputTd(0, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, ge::DT_FLOAT8_E8M0, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .CompileInfo(compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platform))
        .TilingData(tilingData.get())
        .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get()));
    for (size_t idx = 0; idx < inShapes.size(); ++idx) {
        if (inShapes[idx] != nullptr) {
            faker.NodeInputTd(static_cast<int32_t>(idx), ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND);
        }
    }
    return faker.Build();
}
} // namespace

TEST(AddRmsNormDynamicMxQuantPlatformErrorReporting, InputDescNullAndAllInputChainsNull)
{
    static gert::StorageShape x1{{8, 64}, {8, 64}};
    static gert::StorageShape x2{{8, 64}, {8, 64}};
    static gert::StorageShape gamma{{64}, {64}};
    static gert::StorageShape x3{{8, 64}, {8, 64}};
    optiling::AddRmsNormDynamicMxQuantCompileInfo info{};
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);

    // 1. x1Desc 为空（保持非零 IR 输入数，将实例 shape 置空使 GetInputDesc(0) 返回空）
    auto x1NullHolder = MakePartialMxInputContext(1U, {nullptr}, &info);
    auto* x1NullCtx = x1NullHolder.GetContext<gert::TilingContext>();
    ASSERT_NE(x1NullCtx, nullptr);
    ASSERT_EQ(x1NullCtx->GetInputDesc(0), nullptr);
    manager.GetRawErrorMessages();
    ExposedMxTiling x1NullTiling(x1NullCtx);
    EXPECT_EQ(x1NullTiling.CheckInputDtype(), ge::GRAPH_FAILED);
    auto errors = manager.GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ9999");
    std::cout << "[inner-error ut] error_id=" << errors[0].error_id << " message=" << errors[0].error_message
              << std::endl;
    EXPECT_NE(errors[0].error_message.find("Missing tiling context object"), std::string::npos);

    // 2. x2Desc 为空
    auto x2NullHolder = MakePartialMxInputContext(1U, {&x1}, &info);
    auto* x2NullCtx = x2NullHolder.GetContext<gert::TilingContext>();
    ASSERT_NE(x2NullCtx, nullptr);
    ASSERT_NE(x2NullCtx->GetInputDesc(0), nullptr);
    ASSERT_EQ(x2NullCtx->GetInputDesc(1), nullptr);
    manager.GetRawErrorMessages();
    ExposedMxTiling x2NullTiling(x2NullCtx);
    EXPECT_EQ(x2NullTiling.CheckInputDtype(), ge::GRAPH_FAILED);
    errors = manager.GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ9999");
    std::cout << "[inner-error ut] error_id=" << errors[0].error_id << " message=" << errors[0].error_message
              << std::endl;
    EXPECT_NE(errors[0].error_message.find("GetInputDesc(X2_INDEX)"), std::string::npos);

    // 3. gammaDesc 为空
    auto gammaNullHolder = MakePartialMxInputContext(2U, {&x1, &x2}, &info);
    auto* gammaNullCtx = gammaNullHolder.GetContext<gert::TilingContext>();
    ASSERT_NE(gammaNullCtx, nullptr);
    ASSERT_EQ(gammaNullCtx->GetInputDesc(2), nullptr);
    manager.GetRawErrorMessages();
    ExposedMxTiling gammaNullTiling(gammaNullCtx);
    EXPECT_EQ(gammaNullTiling.CheckInputDtype(), ge::GRAPH_FAILED);
    errors = manager.GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ9999");
    std::cout << "[inner-error ut] error_id=" << errors[0].error_id << " message=" << errors[0].error_message
              << std::endl;
    EXPECT_NE(errors[0].error_message.find("GetInputDesc(GAMMA_INDEX)"), std::string::npos);

    // 4. betaFlag_=1 但可选 betaDesc 为空
    auto betaNullHolder = MakePartialMxInputContext(5U, {&x1, &x2, &gamma, nullptr, &x3}, &info);
    auto* betaNullCtx = betaNullHolder.GetContext<gert::TilingContext>();
    ASSERT_NE(betaNullCtx, nullptr);
    ASSERT_EQ(betaNullCtx->GetOptionalInputDesc(3), nullptr);
    manager.GetRawErrorMessages();
    ExposedMxTiling betaNullTiling(betaNullCtx);
    betaNullTiling.SetBetaFlag(1U);
    EXPECT_EQ(betaNullTiling.CheckInputDtype(), ge::GRAPH_FAILED);
    errors = manager.GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ9999");
    std::cout << "[inner-error ut] error_id=" << errors[0].error_id << " message=" << errors[0].error_message
              << std::endl;
    EXPECT_NE(errors[0].error_message.find("GetOptionalInputDesc(BETA_INDEX)"), std::string::npos);

    // 5. x3Shape 非空但可选 x3Desc 为空（将 IR 输入 4 的实例起点拨至输出槽位，使 Shape 有效而 InputTd 越界返回空）
    auto x3NullHolder = MakeMxContext(&info);
    auto* x3NullCtx = x3NullHolder.GetContext<gert::TilingContext>();
    ASSERT_NE(x3NullCtx, nullptr);
    auto* x3NodeInfo = const_cast<gert::ComputeNodeInfo*>(x3NullCtx->GetComputeNodeInfo());
    ASSERT_NE(x3NodeInfo, nullptr);
    ASSERT_NE(x3NodeInfo->MutableInputInstanceInfo(4U), nullptr);
    x3NodeInfo->MutableInputInstanceInfo(4U)->SetInstanceStart(5U);
    ASSERT_NE(x3NullCtx->GetOptionalInputShape(4U), nullptr);
    ASSERT_EQ(x3NullCtx->GetOptionalInputDesc(4U), nullptr);
    manager.GetRawErrorMessages();
    ExposedMxTiling x3NullTiling(x3NullCtx);
    EXPECT_EQ(x3NullTiling.CheckX3Input(), ge::GRAPH_FAILED);
    errors = manager.GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ9999");
    std::cout << "[inner-error ut] error_id=" << errors[0].error_id << " message=" << errors[0].error_message
              << std::endl;
    EXPECT_NE(errors[0].error_message.find("GetOptionalInputDesc(X3_INDEX)"), std::string::npos);

    // 6. 将整条 input chain（shape 线 + tensor 线）置空，比真实图模式仅缺 host Tensor 更严苛，基于 InputDesc 仍应通过
    auto graphHolder = MakeMxContext(&info);
    auto* graphCtx = graphHolder.GetContext<gert::TilingContext>();
    auto* kernelCtx = graphHolder.GetContext<gert::KernelContext>();
    ASSERT_NE(graphCtx, nullptr);
    ASSERT_NE(kernelCtx, nullptr);
    for (size_t i = 0; i < 5U; ++i) {
        kernelCtx->MutableInput(i)->Set(nullptr, nullptr);
        ASSERT_EQ(graphCtx->GetInputTensor(i), nullptr);
    }
    manager.GetRawErrorMessages();
    ExposedMxTiling graphTiling(graphCtx);
    graphTiling.SetBetaFlag(1U);
    EXPECT_EQ(graphTiling.CheckInputDtype(), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(manager.GetRawErrorMessages().empty());
}

// covers add_rms_norm_dynamic_mx_quant_tiling_base_arch35.cpp:510-514（缓存与平台均取不到 vector length）
// 缓存的 vRegSize / ubBlockSize 为 0 且平台信息槽位为空时，GetVRegSize / GetUbBlockSize 取值非正，
// 属平台元数据缺失的框架契约失败，按内部码 EZ9999 上报（ops-nn !19666）。
TEST(AddRmsNormDynamicMxQuantPlatformErrorReporting, MissingPlatformVectorLengthReportsInnerError)
{
    optiling::AddRmsNormDynamicMxQuantCompileInfo info{};
    info.totalCoreNum = 40;
    info.totalUbSize = 196608;
    info.vRegSize = 0;
    info.ubBlockSize = 0;
    info.isRegbase = true;
    auto holder = MakeMxContext(&info);
    auto* context = holder.GetContext<gert::TilingContext>();
    auto* kernel = holder.GetContext<gert::KernelContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_NE(context->GetComputeNodeInfo(), nullptr);
    const size_t slot = context->GetComputeNodeInfo()->GetInputsNum() + context->GetComputeNodeInfo()->GetOutputsNum() +
                        1U;
    ASSERT_NE(kernel->MutableInput(slot), nullptr);
    kernel->MutableInput(slot)->Set(nullptr, nullptr); // 仅置空平台信息，保留 compile info
    ASSERT_EQ(context->GetPlatformInfo(), nullptr);
    ASSERT_NE(context->GetCompileInfo(), nullptr);
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("AddRmsNormDynamicMxQuant");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling, nullptr);
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    manager.GetRawErrorMessages();
    EXPECT_EQ(impl->tiling(context), ge::GRAPH_FAILED);
    const auto errors = manager.GetRawErrorMessages();
    bool found = false;
    for (const auto& err : errors) {
        std::string text = err.error_message; // EZ9999 内部码的文案在 error_message
        for (const auto& kv : err.args_map) {
            text += kv.second;
        }
        std::cout << "[inner-error ut] error_id=" << err.error_id << " message=" << err.error_message << std::endl;
        if (std::string(err.error_id) == "EZ9999" &&
            text.find("Invalid platform vector length=0") != std::string::npos) {
            found = true;
        }
    }
    EXPECT_TRUE(found) << "expected EZ9999 with 'Invalid platform vector length=0'";
}
