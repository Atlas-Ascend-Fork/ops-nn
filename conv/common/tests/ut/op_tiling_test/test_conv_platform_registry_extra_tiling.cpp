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
 * \file test_conv_platform_registry_extra_tiling.cpp
 * \brief Extra UT for conv/common/op_host/op_tiling:
 *        platform info warning when platform lacks fields, and the conv tiling
 *        template registry fallback branches (PARAM_INVALID skip / no template).
 */

// 与生产 TU（ophost_nn_tiling_obj）保持一致：开启 legacy TBE 适配层宏，使 tbe_tiling_api.h 声明
// Ops::NN::GetTbeTiling（ascend950 下 LegacyCommonMgr::IsSupport() 为 false，调用安全早退）。
#define NN_ENABLE_DLOPEN_LEGACY 1

#include "op_common/op_host/util/op_const_def.h"
#include <gtest/gtest.h>
#include <map>
#include <string>
#include <vector>

#include "kernel_run_context_facker.h"
#include "error_util.h"
#include "conv/common/op_host/op_tiling/conv_platform_util.h"
#include "conv/common/op_host/tbe_tiling_api.h"
#include "conv/common/op_host/op_tiling/conv_tiling_templates_registry.h"

using namespace Ops::NN::Conv;
using namespace optiling;
using namespace optiling::conv_ops_tiling;

namespace {

class FakeAlwaysUnsupportedTiling : public Ops::NN::Optiling::TilingBaseClass {
public:
    explicit FakeAlwaysUnsupportedTiling(gert::TilingContext* context) : Ops::NN::Optiling::TilingBaseClass(context) {}
    ~FakeAlwaysUnsupportedTiling() override = default;

protected:
    bool IsCapable() override { return false; }
    ge::graphStatus GetPlatformInfo() override { return ge::GRAPH_SUCCESS; }
    ge::graphStatus GetShapeAttrsInfo() override { return ge::GRAPH_SUCCESS; }
    ge::graphStatus DoOpTiling() override { return ge::GRAPH_SUCCESS; }
    ge::graphStatus DoLibApiTiling() override { return ge::GRAPH_SUCCESS; }
    [[nodiscard]] uint64_t GetTilingKey() const override { return 0; }
    ge::graphStatus GetWorkspaceSize() override { return ge::GRAPH_SUCCESS; }
    ge::graphStatus PostTiling() override { return ge::GRAPH_SUCCESS; }
};

std::vector<std::pair<std::string, Ops::NN::AnyValue>> MakeMinimalConv2dAttrs()
{
    return {{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1})},
            {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0})},
            {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1})},
            {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
            {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")},
            {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
            {"pad_mode", Ops::NN::AnyValue::CreateFrom<std::string>("SPECIFIC")},
            {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)}};
}

} // namespace

class ConvPlatformRegistryExtraTest : public testing::Test {};

TEST_F(ConvPlatformRegistryExtraTest, ParseRuntimePlatformInfoEmptyPlatform)
{
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    Conv3DBackpropV2CompileInfo compileInfo;
    PlatformUtil::ParseRuntimePlatformInfo(compileInfo, "Conv2DV2", platformInfo);
    EXPECT_EQ(compileInfo.ub_size, 0u);
    EXPECT_EQ(compileInfo.core_num, 0u);
    EXPECT_EQ(compileInfo.cube_freq, 0);
    EXPECT_FALSE(compileInfo.intrinsic_data_move_l12ub);
}

TEST_F(ConvPlatformRegistryExtraTest, TilingSkippedWhenTemplateUnsupportedAndNoneFound)
{
    // Register an always-unsupported template for an arch not used by real Conv2DV2:
    // DoTilingImpl must skip it (PARAM_INVALID) then report "no valid template".
    constexpr int32_t utArch = static_cast<int32_t>(NpuArch::DAV_2201);
    // Register the fake template directly in the registry map. Calling the inline RegisterOp()
    // from this -O0 test TU would emit uncalled weak line records for the header (27/41/43/46),
    // diluting the measured header coverage; direct map access keeps the same runtime behavior.
    auto cases = std::make_shared<Ops::NN::Optiling::TilingCases>("Conv2DV2");
    cases->AddTiling<FakeAlwaysUnsupportedTiling>(0);
    ConvTilingRegistry::GetInstance().registry_map_[utArch]["Conv2DV2"] = cases;

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    std::map<std::string, std::string> socVersionInfos = {
        {"NpuArch", "2201"}, {"SoC_version", "Ascend910B"}, {"Short_SoC_version", "Ascend910B"}};
    platformInfo.SetPlatformRes("version", socVersionInfos);
    std::map<std::string, std::string> socInfos = {{"cube_vector_combine", "separate"}};
    platformInfo.SetPlatformRes("SoCInfo", socInfos);

    gert::StorageShape x = {{1, 16, 16, 16}, {1, 16, 16, 16}};
    gert::StorageShape w = {{16, 16, 3, 3}, {16, 16, 3, 3}};
    gert::StorageShape y = {{1, 16, 14, 14}, {1, 16, 14, 14}};
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    ConvTilingParseInfo compileInfo;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv2DV2")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&x, &w})
                      .OutputShapes({&y})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeAttrs(MakeMinimalConv2dAttrs())
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .TilingData(tilingData.get())
                      .Workspace(ws)
                      .Build();
    auto* ctx = holder.GetContext<gert::TilingContext>();
    auto* tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv2DV2")->tiling;
    ASSERT_NE(tilingFunc, nullptr);
    EXPECT_EQ(tilingFunc(ctx), ge::GRAPH_FAILED);
}

TEST_F(ConvPlatformRegistryExtraTest, TilingNoTemplateForArch)
{
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    std::map<std::string, std::string> socVersionInfos = {
        {"NpuArch", "2201"}, {"SoC_version", "Ascend910B"}, {"Short_SoC_version", "Ascend910B"}};
    platformInfo.SetPlatformRes("version", socVersionInfos);
    std::map<std::string, std::string> socInfos = {{"cube_vector_combine", "separate"}};
    platformInfo.SetPlatformRes("SoCInfo", socInfos);

    gert::StorageShape x = {{1, 16, 16, 16}, {1, 16, 16, 16}};
    gert::StorageShape w = {{16, 16, 3, 3}, {16, 16, 3, 3}};
    gert::StorageShape y = {{1, 16, 14, 14}, {1, 16, 14, 14}};
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    ConvTilingParseInfo compileInfo;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&x, &w})
                      .OutputShapes({&y})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeAttrs(MakeMinimalConv2dAttrs())
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .TilingData(tilingData.get())
                      .Workspace(ws)
                      .Build();
    auto* ctx = holder.GetContext<gert::TilingContext>();
    auto* tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv3DV2")->tiling;
    ASSERT_NE(tilingFunc, nullptr);
    EXPECT_EQ(tilingFunc(ctx), ge::GRAPH_FAILED);
}

TEST_F(ConvPlatformRegistryExtraTest, TilingNullPlatformInfoFails)
{
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    gert::StorageShape x = {{1, 16, 16, 16}, {1, 16, 16, 16}};
    gert::StorageShape w = {{16, 16, 3, 3}, {16, 16, 3, 3}};
    gert::StorageShape y = {{1, 16, 14, 14}, {1, 16, 14, 14}};
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    ConvTilingParseInfo compileInfo;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv2DV2")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&x, &w})
                      .OutputShapes({&y})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeAttrs(MakeMinimalConv2dAttrs())
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .TilingData(tilingData.get())
                      .Workspace(ws)
                      .Build();
    auto* ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    // Inject null into the platform-info slot: index = inputs(2) + outputs(1) + 1 = 4.
    auto* kernelContext = holder.GetContext<gert::KernelContext>();
    ASSERT_NE(kernelContext, nullptr);
    auto* platformSlot = kernelContext->MutableInput(4);
    ASSERT_NE(platformSlot, nullptr);
    platformSlot->Set(nullptr, nullptr);
    ASSERT_EQ(ctx->GetPlatformInfo(), nullptr);
    // Route through the registered tiling entry (production copy) so the test TU does not
    // emit extra inline line records for DoTilingImpl.
    auto* tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv2DV2")->tiling;
    ASSERT_NE(tilingFunc, nullptr);
    EXPECT_EQ(tilingFunc(ctx), ge::GRAPH_FAILED);
}

TEST_F(ConvPlatformRegistryExtraTest, TilingUnknownSocVersionFails)
{
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    std::map<std::string, std::string> socVersionInfos = {{"NpuArch", "0000"}};
    platformInfo.SetPlatformRes("version", socVersionInfos);
    gert::StorageShape x = {{1, 16, 16, 16}, {1, 16, 16, 16}};
    gert::StorageShape w = {{16, 16, 3, 3}, {16, 16, 3, 3}};
    gert::StorageShape y = {{1, 16, 14, 14}, {1, 16, 14, 14}};
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    ConvTilingParseInfo compileInfo;
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv2DV2")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&x, &w})
                      .OutputShapes({&y})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeAttrs(MakeMinimalConv2dAttrs())
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .TilingData(tilingData.get())
                      .Workspace(ws)
                      .Build();
    auto* ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    auto* tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv2DV2")->tiling;
    ASSERT_NE(tilingFunc, nullptr);
    EXPECT_EQ(tilingFunc(ctx), ge::GRAPH_FAILED);
}

// conv/common 中反向/转置共用辅助文件的可达入口补测：
// 1) tbe_tiling_api.cpp：Ops::NN::GetTbeTiling 在 ascend950（legacy 不支持）下走早退返回 false 分支；
// 2) conv_platform_util.h：Conv3DBackpropV2CompileInfo 默认构造/析构路径。
TEST(ConvCommonLegacyCover, GetTbeTilingReturnsFalseWhenLegacyUnsupported)
{
    gert::TilingContext context{};
    optiling::Conv3dBackpropV2TBETilingData tbeTiling{};
    EXPECT_FALSE(Ops::NN::GetTbeTiling(&context, tbeTiling, optiling::kConv3DBackpropInputV2));
    EXPECT_FALSE(Ops::NN::GetTbeTiling(&context, tbeTiling, optiling::kConv3DBackpropFilterV2));
}

TEST(ConvCommonLegacyCover, CompileInfoDefaultConstructAndDestroy)
{
    Conv3DBackpropV2CompileInfo stackInfo;
    EXPECT_EQ(stackInfo.core_num, 0u);
    EXPECT_EQ(stackInfo.ub_size, 0u);
    EXPECT_TRUE(stackInfo.soc_version.empty());
    EXPECT_TRUE(stackInfo.intrinsic_data_move_l12ub);
    auto* heapInfo = new Conv3DBackpropV2CompileInfo();
    ASSERT_NE(heapInfo, nullptr);
    EXPECT_EQ(heapInfo->l1_size, 0u);
    delete heapInfo;
}

// OpImplRegistry 中 Conv3DTransposeV2 的 TilingParse<Conv3DBackpropV2CompileInfo> 注册项：
// 触发 creator/deleter（即生产 TU 中 Conv3DBackpropV2CompileInfo 的隐式构造/析构路径）。
TEST(ConvCommonLegacyCover, CompileInfoLifecycleViaOpImplRegistry)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv3DTransposeV2");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->compile_info_creator, nullptr);
    ASSERT_NE(impl->compile_info_deleter, nullptr);
    void* compileInfo = impl->compile_info_creator();
    ASSERT_NE(compileInfo, nullptr);
    impl->compile_info_deleter(compileInfo);
}
