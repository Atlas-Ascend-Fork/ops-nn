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
 * \file test_conv_fusion_utils_cover_pass.cpp
 * \brief Direct coverage for conv/common/op_graph/fusion_pass utility / base-pass branches.
 *
 * Covers inline string/float helpers, platform query failure and fuse-soc fallbacks, transpose validation,
 * attr copy / dump-output mapping, 2D->3D expansion with HWCN/shape-range, backprop utils error paths and
 * default virtual implementations of ConvFusionBasePass / ConvBackpropFusionBasePass.
 */

#include <gtest/gtest.h>

#include <dlfcn.h>

#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "test_conv_fusion_pass_framework.h"
#include "../../../op_graph/fusion_pass/conv_backprop_fusion_base_pass.h"
#include "../../../op_graph/fusion_pass/conv_backprop_fusion_utils_pass.h"
#include "../../../op_graph/fusion_pass/conv_fusion_base_pass.h"
#include "../../../op_graph/fusion_pass/conv_fusion_utils_pass.h"

// ==========================================================================================
// Round-3 test-side interposition for the weak GraphFuseInspectorUtils runtime hooks.
// The pass plugin declares CanFuse/ReportFuse/ReportMatch as weak symbols; the executable
// resolves them from libge_compiler at runtime. Mirror them strongly here and forward to the
// real implementation by default, with per-test overrides for the failure branches.
// ==========================================================================================
namespace ut_graph_r3 {
int g_canFuseMode = -1;     // -1: forward to real, 0: force false, 1: force true
int g_reportFuseMode = -1;  // -1: forward to real, 0: force success, 1: force failure
int g_reportMatchMode = -1; // -1: forward to real, 0: force success, 1: force failure

void ForceCanFuse(int mode) { g_canFuseMode = mode; }
void ForceReportFuse(int mode) { g_reportFuseMode = mode; }
void ForceReportMatch(int mode) { g_reportMatchMode = mode; }
void ResetFuseOverrides()
{
    g_canFuseMode = -1;
    g_reportFuseMode = -1;
    g_reportMatchMode = -1;
}
} // namespace ut_graph_r3

extern "C" bool _ZN2ge6fusion23GraphFuseInspectorUtils7CanFuseERKSt6vectorINS_5GNodeESaIS3_EERNS_12AscendStringE(
    const std::vector<ge::GNode>& nodesBeforeFuse, ge::AscendString& failedReason);
extern "C" ge::Status
_ZN2ge6fusion23GraphFuseInspectorUtils10ReportFuseERKSt6vectorINS_5GNodeESaIS3_EES7_RNS_17CustomPassContextE(
    const std::vector<ge::GNode>& nodesBeforeFuse, const std::vector<ge::GNode>& nodesAfterFuse,
    ge::CustomPassContext& ctx);
extern "C" ge::Status
_ZN2ge6fusion23GraphFuseInspectorUtils11ReportMatchERKSt6vectorINS_5GNodeESaIS3_EERNS_17CustomPassContextE(
    const std::vector<ge::GNode>& matchedNodes, ge::CustomPassContext& ctx);

extern "C" bool _ZN2ge6fusion23GraphFuseInspectorUtils7CanFuseERKSt6vectorINS_5GNodeESaIS3_EERNS_12AscendStringE(
    const std::vector<ge::GNode>& nodesBeforeFuse, ge::AscendString& failedReason)
{
    using RealFn = bool (*)(const std::vector<ge::GNode>&, ge::AscendString&);
    static RealFn realFn = reinterpret_cast<RealFn>(dlsym(
        RTLD_NEXT, "_ZN2ge6fusion23GraphFuseInspectorUtils7CanFuseERKSt6vectorINS_5GNodeESaIS3_EERNS_12AscendStringE"));
    if (ut_graph_r3::g_canFuseMode == 0) {
        failedReason = "ut_forced_can_fuse_false";
        return false;
    }
    if (ut_graph_r3::g_canFuseMode == 1 || realFn == nullptr) {
        return true;
    }
    return realFn(nodesBeforeFuse, failedReason);
}

extern "C" ge::Status
_ZN2ge6fusion23GraphFuseInspectorUtils10ReportFuseERKSt6vectorINS_5GNodeESaIS3_EES7_RNS_17CustomPassContextE(
    const std::vector<ge::GNode>& nodesBeforeFuse, const std::vector<ge::GNode>& nodesAfterFuse,
    ge::CustomPassContext& ctx)
{
    using RealFn = ge::Status (*)(const std::vector<ge::GNode>&, const std::vector<ge::GNode>&, ge::CustomPassContext&);
    static RealFn realFn = reinterpret_cast<RealFn>(
        dlsym(RTLD_NEXT, "_ZN2ge6fusion23GraphFuseInspectorUtils10ReportFuseERKSt6vectorINS_5GNodeESaIS3_EES7_RNS_"
                         "17CustomPassContextE"));
    if (ut_graph_r3::g_reportFuseMode == 1) {
        return ge::FAILED;
    }
    if (ut_graph_r3::g_reportFuseMode == 0 || realFn == nullptr) {
        return ge::SUCCESS;
    }
    return realFn(nodesBeforeFuse, nodesAfterFuse, ctx);
}

extern "C" ge::Status
_ZN2ge6fusion23GraphFuseInspectorUtils11ReportMatchERKSt6vectorINS_5GNodeESaIS3_EERNS_17CustomPassContextE(
    const std::vector<ge::GNode>& matchedNodes, ge::CustomPassContext& ctx)
{
    using RealFn = ge::Status (*)(const std::vector<ge::GNode>&, ge::CustomPassContext&);
    static RealFn realFn = reinterpret_cast<RealFn>(dlsym(
        RTLD_NEXT,
        "_ZN2ge6fusion23GraphFuseInspectorUtils11ReportMatchERKSt6vectorINS_5GNodeESaIS3_EERNS_17CustomPassContextE"));
    if (ut_graph_r3::g_reportMatchMode == 1) {
        return ge::FAILED;
    }
    if (ut_graph_r3::g_reportMatchMode == 0 || realFn == nullptr) {
        return ge::SUCCESS;
    }
    return realFn(matchedNodes, ctx);
}

namespace {
using namespace test_conv_fusion_framework;
using namespace Ops::NN::Conv::ConvFusionUtils;

struct PlatformSnapshot {
    std::map<std::string, fe::PlatformInfo> platformInfoMap;
    std::map<std::string, fe::PlatFormInfos> platformInfosMap;
    fe::OptionalInfo optionalInfo;
    std::string optionalInfosSoc;
    std::map<std::string, std::vector<std::string>> optionalInfosFixPipe;
};

PlatformSnapshot SavePlatform()
{
    PlatformSnapshot snapshot;
    snapshot.platformInfoMap = fe::PlatformInfoManager::Instance().platform_info_map_;
    snapshot.platformInfosMap = fe::PlatformInfoManager::Instance().platform_infos_map_;
    snapshot.optionalInfo = fe::PlatformInfoManager::Instance().opti_compilation_info_;
    snapshot.optionalInfosSoc = fe::PlatformInfoManager::Instance().opti_compilation_infos_.GetSocVersion();
    snapshot.optionalInfosFixPipe = fe::PlatformInfoManager::Instance().opti_compilation_infos_.GetFixPipeDtypeMap();
    return snapshot;
}

void RestorePlatform(const PlatformSnapshot& snapshot)
{
    fe::PlatformInfoManager::Instance().platform_info_map_ = snapshot.platformInfoMap;
    fe::PlatformInfoManager::Instance().platform_infos_map_ = snapshot.platformInfosMap;
    fe::OptionalInfo optionalInfo = snapshot.optionalInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
    fe::PlatformInfoManager::Instance().opti_compilation_infos_.SetSocVersion(snapshot.optionalInfosSoc);
}

void ClearPlatform()
{
    fe::PlatformInfoManager::Instance().platform_info_map_.clear();
    fe::PlatformInfoManager::Instance().platform_infos_map_.clear();
    fe::OptionalInfo emptyOptionalInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(emptyOptionalInfo);
    fe::OptionalInfos emptyOptionalInfos;
    emptyOptionalInfos.Init();
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(emptyOptionalInfos);
}

void SetFusePlatform()
{
    const std::string soc = "fuse_ut";
    fe::PlatformInfo platformInfo;
    platformInfo.str_info.short_soc_version = soc;
    platformInfo.soc_info.arch_type = 3510;
    fe::PlatformInfoManager::Instance().platform_info_map_[soc] = platformInfo;

    fe::OptionalInfo optionalInfo;
    optionalInfo.soc_version = soc;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);

    fe::PlatFormInfos platformInfos;
    ASSERT_TRUE(platformInfos.Init());
    std::map<std::string, std::string> versionRes = {{"NpuArch", "9999"}};
    platformInfos.SetPlatformRes("version", versionRes);
    std::map<std::string, std::string> socInfoRes = {{"cube_vector_combine", "fuse"}};
    platformInfos.SetPlatformRes("SoCInfo", socInfoRes);
    fe::PlatformInfoManager::Instance().platform_infos_map_[soc] = platformInfos;

    fe::OptionalInfos optionalInfos;
    ASSERT_TRUE(optionalInfos.Init());
    optionalInfos.SetSocVersion(soc);
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfos);
}

class CommonFusionUtilsTest : public testing::Test {
protected:
    void SetUp() override { snapshot_ = SavePlatform(); }
    void TearDown() override { RestorePlatform(snapshot_); }

private:
    PlatformSnapshot snapshot_;
};

NodeConfig MakeSimpleNode(const std::string& name, const std::string& opType, const std::vector<int64_t>& shape)
{
    NodeConfig cfg(name);
    cfg.opType = opType;
    cfg.inputDefs = {{"x", ge::es::CompliantNodeBuilder::kEsIrInputRequired, ""}};
    cfg.outputDefs = {{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    cfg.AddInput(ge::DT_FLOAT16, ge::FORMAT_NCHW, shape, name + "_x")
        .AddOutput(ge::DT_FLOAT16, ge::FORMAT_NCHW, shape, name + "_y");
    return cfg;
}

// ==========================================================================================
// Inline helpers in conv_fusion_utils_pass.h
// ==========================================================================================
TEST_F(CommonFusionUtilsTest, HeaderInlineHelpers)
{
    EXPECT_TRUE(FloatEqual(1.0F, 1.0F + 1.0e-8F));
    EXPECT_FALSE(FloatEqual(1.0F, 1.5F));

    const std::map<std::string, NpuArch> socList = {{"b_soc", NpuArch::DAV_3510}, {"a_soc", NpuArch::DAV_2201}};
    EXPECT_EQ(SocListToString(socList), "[a_soc, b_soc]");

    const std::set<std::string> archList = {"3510", "2201"};
    EXPECT_EQ(ArchListToString(archList), "[2201, 3510]");

    const std::string dtypeStr = VectorToString({ge::DT_FLOAT16, ge::DT_FLOAT});
    EXPECT_FALSE(dtypeStr.empty());
    EXPECT_EQ(dtypeStr.front(), '[');
    EXPECT_EQ(dtypeStr.back(), ']');

    // Support list shorter than the current list is skipped (continue branch)
    const std::vector<std::vector<int64_t>> shortSupport = {{1, 2}};
    EXPECT_FALSE(ConvFusionUtilsPass::CheckSupportList(shortSupport, std::vector<int64_t>{1, 2, 3}));
    const std::vector<std::vector<int64_t>> exactSupport = {{1, 2, 3}};
    EXPECT_TRUE(ConvFusionUtilsPass::CheckSupportList(exactSupport, std::vector<int64_t>{1, 2, 3}));
}

// ==========================================================================================
// Platform query failure paths in utils: IsFuseSoc/GetCurNpuArch/GetArchKey/CheckSocList.
// ==========================================================================================
TEST_F(CommonFusionUtilsTest, PlatformQueryFailureFallbacks)
{
    ClearPlatform();

    EXPECT_FALSE(ConvFusionUtilsPass::IsFuseSoc());

    std::string curArch = "unset";
    EXPECT_FALSE(ConvFusionUtilsPass::GetCurNpuArch(curArch));

    EXPECT_EQ(ConvFusionUtilsPass::GetArchKey(), NPU_ARCH_KEY_3510);

    NpuArch npuArch = NpuArch::DAV_RESV;
    EXPECT_FALSE(ConvFusionUtilsPass::CheckSocList({{"Ascend950", NpuArch::DAV_3510}}, npuArch, false));

    EXPECT_FALSE(ConvFusionUtilsPass::CheckArchList({"3510"}, false));

    // Backprop utils platform-dependent helpers under the same failure state
    EXPECT_EQ(ops::ConvBackpropFusionUtilsPass::GetAiCoreCount(), 0);
    NpuArch bpArch = NpuArch::DAV_RESV;
    EXPECT_FALSE(ops::ConvBackpropFusionUtilsPass::CheckSocAndIntrinsic({{"Ascend950", NpuArch::DAV_3510}}, bpArch));
    EXPECT_FALSE(ops::ConvBackpropFusionUtilsPass::IsArchAfter35());
}

// ==========================================================================================
// Fuse-soc fallbacks: soc/arch not in list but cube_vector_combine=fuse.
// ==========================================================================================
TEST_F(CommonFusionUtilsTest, FuseSocFallback)
{
    SetFusePlatform();

    std::string curArch = "unset";
    EXPECT_TRUE(ConvFusionUtilsPass::GetCurNpuArch(curArch));
    EXPECT_EQ(curArch, "9999");

    EXPECT_TRUE(ConvFusionUtilsPass::IsFuseSoc());

    NpuArch npuArch = NpuArch::DAV_RESV;
    EXPECT_TRUE(ConvFusionUtilsPass::CheckSocList({{"Ascend950", NpuArch::DAV_3510}}, npuArch, true));
    EXPECT_TRUE(ConvFusionUtilsPass::CheckArchList({"3510"}, true));
    EXPECT_FALSE(ConvFusionUtilsPass::CheckSocList({{"Ascend950", NpuArch::DAV_3510}}, npuArch, false));
    EXPECT_FALSE(ConvFusionUtilsPass::CheckArchList({"3510"}, false));
}

// ==========================================================================================
// GeFormatToString / GeDtypeToString direct calls.
// ==========================================================================================
TEST_F(CommonFusionUtilsTest, FormatAndDtypeToString)
{
    const std::string nchw = GeFormatToString(ge::FORMAT_NCHW);
    EXPECT_FALSE(nchw.empty());
    const std::string int8Str = GeDtypeToString(ge::DT_INT8);
    EXPECT_FALSE(int8Str.empty());
}

// ==========================================================================================
// CheckTransposeValid: dtype/format mismatch keeps transpose; valid NCHW<->NHWC passes.
// ==========================================================================================
TEST_F(CommonFusionUtilsTest, CheckTransposeValidBranches)
{
    {
        TestGraph builder("tp_invalid_dtype");
        builder.SetSoc(SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510));
        builder.AddTranspose(TransposeNodeConfig::NchwToNhwc("Transpose", ge::DT_INT8, {1, 3, 8, 8}), true);
        auto graph = builder.Build();
        ASSERT_NE(graph, nullptr);
        ge::GNode node = builder.GetNode("Transpose");
        EXPECT_FALSE(ConvFusionUtilsPass::CheckTransposeValid(node));
    }
    {
        TestGraph builder("tp_invalid_format");
        builder.SetSoc(SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510));
        TransposeNodeConfig cfg;
        cfg.SetName("Transpose");
        cfg.AddInput(ge::DT_FLOAT16, ge::FORMAT_NCHW, {1, 3, 8, 8}, "x")
            .AddOutput(ge::DT_FLOAT16, ge::FORMAT_NCHW, {1, 3, 8, 8}, "y");
        builder.AddTranspose(cfg, true);
        auto graph = builder.Build();
        ASSERT_NE(graph, nullptr);
        ge::GNode node = builder.GetNode("Transpose");
        EXPECT_FALSE(ConvFusionUtilsPass::CheckTransposeValid(node));
    }
    {
        TestGraph builder("tp_valid");
        builder.SetSoc(SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510));
        builder.AddTranspose(TransposeNodeConfig::NchwToNhwc("Transpose", ge::DT_FLOAT16, {1, 3, 8, 8}), true);
        auto graph = builder.Build();
        ASSERT_NE(graph, nullptr);
        ge::GNode node = builder.GetNode("Transpose");
        EXPECT_TRUE(ConvFusionUtilsPass::CheckTransposeValid(node));
    }
}

// ==========================================================================================
// CopyConvOtherAttrs: copies user stream / core / uncache attrs when present.
// ==========================================================================================
TEST_F(CommonFusionUtilsTest, CopyConvOtherAttrs)
{
    TestGraph builder("copy_conv_attrs");
    builder.SetSoc(SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510));
    NodeConfig src = MakeSimpleNode("Src", "Conv2D", {1, 3, 8, 8});
    src.SetAttr("_user_stream_label", std::string("stream_label"))
        .SetAttr("_user_stream_priority", std::string("high"))
        .SetAttr("_super_kernel_scope", std::string("scope"))
        .SetAttr("_super_kernel_options", std::string("opts"))
        .SetAttr("_op_aicore_num", std::string("2"))
        .SetAttr("_op_vectorcore_num", std::string("4"))
        .SetAttr("enable_uncache", int64_t(1));
    NodeConfig dst = MakeSimpleNode("Dst", "Conv2D", {1, 3, 8, 8});
    builder.AddNode(src, {});
    builder.AddNode(dst, {});
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);
    ge::GNode srcNode = builder.GetNode("Src");
    ge::GNode dstNode = builder.GetNode("Dst");
    EXPECT_TRUE(ConvFusionUtilsPass::CopyConvOtherAttrs(srcNode, dstNode));

    ge::AscendString label;
    ASSERT_EQ(dstNode.GetAttr(ge::AscendString("_user_stream_label"), label), ge::GRAPH_SUCCESS);
    EXPECT_EQ(std::string(label.GetString()), "stream_label");
    int64_t enableUncache = 0;
    ASSERT_EQ(dstNode.GetAttr(ge::AscendString("enable_uncache"), enableUncache), ge::GRAPH_SUCCESS);
    EXPECT_EQ(enableUncache, 1);
}

// ==========================================================================================
// CopyDumpOutputMapping: source carrying _datadump_origin_output_index exercises output index copy.
// ==========================================================================================
TEST_F(CommonFusionUtilsTest, CopyDumpOutputMappingWithOutputIndex)
{
    TestGraph builder("copy_dump_mapping");
    builder.SetSoc(SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510));
    NodeConfig src = MakeSimpleNode("Src", "Relu", {1, 3, 8, 8});
    NodeConfig dst = MakeSimpleNode("Dst", "ExtendConv2D", {1, 3, 8, 8});
    builder.AddNode(src, {});
    builder.AddNode(dst, {});
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);
    ge::GNode srcNode = builder.GetNode("Src");
    ge::GNode dstNode = builder.GetNode("Dst");
    ASSERT_EQ(
        srcNode.SetOutputAttr(ge::AscendString("_datadump_origin_output_index"), 0, ge::es::CreateFrom(int64_t(7))),
        ge::GRAPH_SUCCESS);
    EXPECT_TRUE(ConvFusionUtilsPass::CopyDumpOutputMapping(srcNode, dstNode));

    ge::AttrValue copied;
    ASSERT_EQ(dstNode.GetOutputAttr(ge::AscendString("_datadump_origin_output_index"), 0, copied), ge::GRAPH_SUCCESS);
    int64_t index = -1;
    EXPECT_EQ(copied.GetAttrValue(index), ge::GRAPH_SUCCESS);
    EXPECT_EQ(index, 7);
}

// ==========================================================================================
// FindNewNodeOfType: existing node name belongs to namesBefore -> returns false.
// ==========================================================================================
TEST_F(CommonFusionUtilsTest, FindNewNodeOfTypeMiss)
{
    TestGraph builder("find_new_node_miss");
    builder.SetSoc(SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510));
    builder.AddConv2D(Conv2DConfig::Basic("Conv2D"));
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);
    ge::GNode found;
    EXPECT_FALSE(ConvFusionUtilsPass::FindNewNodeOfType(graph, ge::AscendString("Conv2D"), {"Conv2D"}, found));
}

// ==========================================================================================
// Backprop utils: GetNodeName failure, 3D data format strings, ExpandAttrs HWCN, ExpandOutputDesc
// HWCN/NCHW shape ranges.
// ==========================================================================================
TEST_F(CommonFusionUtilsTest, BackpropUtilsErrorAndExpansionBranches)
{
    std::string nodeName;
    EXPECT_FALSE(ops::ConvBackpropFusionUtilsPass::GetNodeName(ge::GNode(), nodeName));

    EXPECT_EQ(ops::ConvBackpropFusionUtilsPass::Get3DDataFormatStr("HWCN"), "DHWCN");
    EXPECT_EQ(ops::ConvBackpropFusionUtilsPass::Get3DDataFormatStr("NCDHW"), "NCDHW");

    {
        std::vector<int64_t> strides = {1, 1, 1, 1};
        std::vector<int64_t> pads = {1, 1, 1, 1};
        std::vector<int64_t> dilations = {1, 1, 1, 1};
        std::vector<int64_t> outputPadding = {0, 0};
        std::string dataFormat = "HWCN";
        ops::ConvBackpropFusionUtilsPass::ExpandAttrs(strides, pads, dilations, dataFormat, &outputPadding);
        EXPECT_EQ(dataFormat, "DHWCN");
        EXPECT_EQ(strides.size(), 5U);
        EXPECT_EQ(dilations.size(), 5U);
        EXPECT_EQ(outputPadding.size(), 3U);
        EXPECT_EQ(pads.size(), 6U);
    }
    {
        // Shape range propagation: origin HWCN inserts D-range at begin.
        ge::TensorDesc desc;
        desc.SetFormat(ge::FORMAT_NCHW);
        desc.SetOriginFormat(ge::FORMAT_HWCN);
        desc.SetDataType(ge::DT_FLOAT16);
        desc.SetShape(ge::Shape({1, 4, 8, 8}));
        desc.SetOriginShape(ge::Shape({4, 8, 8, 1}));
        ASSERT_EQ(desc.SetShapeRange({{1, 1}, {4, 4}, {8, 8}, {8, 8}}), ge::GRAPH_SUCCESS);
        ge::TensorDesc expanded;
        ops::ConvBackpropFusionUtilsPass::ExpandOutputDesc(desc, expanded);
        EXPECT_EQ(expanded.GetShape().GetDimNum(), 5U);
        EXPECT_EQ(expanded.GetOriginFormat(), ge::FORMAT_DHWCN);
        std::vector<std::pair<int64_t, int64_t>> range;
        ASSERT_EQ(expanded.GetShapeRange(range), ge::GRAPH_SUCCESS);
        EXPECT_EQ(range.size(), 5U);
        EXPECT_EQ(range.front().first, 1);
        EXPECT_EQ(range.front().second, 1);
    }
    {
        // Shape range propagation: origin NCHW inserts D-range at index 2.
        ge::TensorDesc desc;
        desc.SetFormat(ge::FORMAT_NCHW);
        desc.SetOriginFormat(ge::FORMAT_NCHW);
        desc.SetDataType(ge::DT_FLOAT16);
        desc.SetShape(ge::Shape({1, 4, 8, 8}));
        desc.SetOriginShape(ge::Shape({1, 4, 8, 8}));
        ASSERT_EQ(desc.SetShapeRange({{1, 1}, {4, 4}, {8, 8}, {8, 8}}), ge::GRAPH_SUCCESS);
        ge::TensorDesc expanded;
        ops::ConvBackpropFusionUtilsPass::ExpandOutputDesc(desc, expanded);
        EXPECT_EQ(expanded.GetShape().GetDimNum(), 5U);
        std::vector<std::pair<int64_t, int64_t>> range;
        ASSERT_EQ(expanded.GetShapeRange(range), ge::GRAPH_SUCCESS);
        EXPECT_EQ(range.size(), 5U);
        EXPECT_EQ(range[2].first, 1);
        EXPECT_EQ(range[2].second, 1);
    }
}

// ==========================================================================================
// ConvFusionBasePass default virtual implementations + Run pre-impl failure propagation.
// ==========================================================================================
class ConvFusionDefaultsPass : public Ops::NN::Conv::ConvFusionBasePass {
public:
    void InitMember() override {}
    bool MeetRequirements(const ge::GNode&) override { return true; }
    std::set<ge::AscendString> GetNodeTypes() const override { return {ge::AscendString("Conv2D")}; }
    void PrintGraphStructure() const override {}

    bool CallConvFusionReplaceImpl(ge::GraphPtr& graph, ge::GNode& node, ge::CustomPassContext& context)
    {
        return ConvFusionReplaceImpl(graph, node, context);
    }
    std::unique_ptr<ge::fusion::SubgraphBoundary> CallConstructBoundary(const ge::GNode& node)
    {
        return ConstructBoundary(node);
    }
    ge::fusion::GraphUniqPtr CallReplacement(const ge::GNode& node) { return Replacement(node); }
};

class ConvFusionPreFailPass : public Ops::NN::Conv::ConvFusionBasePass {
public:
    void InitMember() override {}
    bool MeetRequirements(const ge::GNode&) override { return true; }
    std::set<ge::AscendString> GetNodeTypes() const override { return {ge::AscendString("Conv2D")}; }
    void PrintGraphStructure() const override {}

protected:
    ge::Status ConvFusionPreImpl(ge::GraphPtr&, ge::GNode&, ge::CustomPassContext&) override { return ge::FAILED; }
};

TEST_F(CommonFusionUtilsTest, BasePassDefaultImplementations)
{
    ConvFusionDefaultsPass pass;
    ge::GraphPtr graph;
    ge::GNode node;
    ge::CustomPassContext context;
    EXPECT_TRUE(pass.CallConvFusionReplaceImpl(graph, node, context));
    EXPECT_EQ(pass.CallConstructBoundary(node), nullptr);
    EXPECT_EQ(pass.CallReplacement(node), nullptr);
}

TEST_F(CommonFusionUtilsTest, BasePassPreImplFailurePropagates)
{
    TestGraph builder("base_pre_fail");
    builder.SetSoc(SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510));
    builder.AddConv2D(Conv2DConfig::Basic("Conv2D"));
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);
    ConvFusionPreFailPass pass;
    ge::CustomPassContext context;
    context.SetPassName("BasePassPreImplFailurePropagates");
    EXPECT_EQ(pass.Run(graph, context), ge::FAILED);
}

// ==========================================================================================
// ConvBackpropFusionBasePass default CheckTransposeNeeded returns false.
// ==========================================================================================
class BackpropDefaultsPass : public ops::ConvBackpropFusionBasePass {
public:
    BackpropDefaultsPass() : ops::ConvBackpropFusionBasePass({ge::AscendString("TestConvBackpropInput")}) {}

    ge::AscendString GetNodeType() const override { return "ConvBackpropTest"; }
    ge::fusion::GraphUniqPtr Replacement(const ge::GNode&) override { return nullptr; }

    bool CheckTransposeNeededForTest() { return CheckTransposeNeeded(); }
};

TEST_F(CommonFusionUtilsTest, BackpropBasePassCheckTransposeNeededDefault)
{
    BackpropDefaultsPass pass;
    EXPECT_FALSE(pass.CheckTransposeNeededForTest());
}

// ==========================================================================================
// Round-3: weak GraphFuseInspectorUtils failure branches and CheckSupportList mismatch.
// ==========================================================================================
class FuseInspectorBasePass : public Ops::NN::Conv::ConvFusionBasePass {
public:
    FuseInspectorBasePass() = default;

    void InitMember() override {}
    bool MeetRequirements(const ge::GNode&) override { return true; }
    std::set<ge::AscendString> GetNodeTypes() const override { return {}; }
    void PrintGraphStructure() const override {}

    bool ReportFuseForTest(const std::vector<ge::GNode>& before, const std::vector<ge::GNode>& after,
                           ge::CustomPassContext& ctx)
    {
        return ReportFuseNodes(before, after, ctx);
    }
    bool ReportMatchForTest(const std::vector<ge::GNode>& nodes, ge::CustomPassContext& ctx)
    {
        return ReportMatchNodes(nodes, ctx);
    }
};

TEST_F(CommonFusionUtilsTest, FuseInspectorReportFailureBranches)
{
    FuseInspectorBasePass pass;
    ge::CustomPassContext ctx;
    ctx.SetPassName("FuseInspectorReportFailureBranches");
    const std::vector<ge::GNode> empty;

    ut_graph_r3::ForceReportFuse(1);
    EXPECT_FALSE(pass.ReportFuseForTest(empty, empty, ctx));
    ut_graph_r3::ForceReportFuse(0);
    EXPECT_TRUE(pass.ReportFuseForTest(empty, empty, ctx));

    ut_graph_r3::ForceReportMatch(1);
    EXPECT_TRUE(pass.ReportMatchForTest(empty, ctx));
    ut_graph_r3::ForceReportMatch(0);
    EXPECT_TRUE(pass.ReportMatchForTest(empty, ctx));
    ut_graph_r3::ResetFuseOverrides();
}

TEST_F(CommonFusionUtilsTest, CheckSupportListMismatchAndShortListBranches)
{
    // short support list skipped, then same-size list mismatches at index 1 -> isSupported=false.
    const std::vector<std::vector<std::string>> supports = {{"a"}, {"a", "c"}};
    const std::vector<std::string> cur = {"a", "b"};
    EXPECT_FALSE(ConvFusionUtilsPass::CheckSupportList(supports, cur));

    // exact match returns true.
    EXPECT_TRUE(ConvFusionUtilsPass::CheckSupportList(std::vector<std::vector<std::string>>{{"a", "b"}}, cur));

    // empty current list matches the first support list.
    EXPECT_TRUE(ConvFusionUtilsPass::CheckSupportList(std::vector<std::vector<std::string>>{{"a", "b"}}, {}));
}

} // namespace
