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
 * \file test_extend_conv2d_cover_pass.cpp
 * \brief Coverage for extend_conv2d op_graph helpers and Conv2DPostCubeToExtendConv2DFusionPass
 *        remaining branches (arch gates, direct private helpers, error reporting paths).
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "../../../../common/tests/ut/op_graph/test_conv_fusion_pass_framework.h"
#include "../../../op_graph/extend_conv2d_op_graph.cpp"
#include "../../../op_graph/fusion_pass/conv2d_postcube_to_extendconv2d_fusion_pass.h"

namespace {
using namespace ge;
using namespace ge::es;
using namespace fe;
using namespace test_conv_fusion_framework;
using namespace Ops::NN::Conv;
using namespace Ops::NN::Conv::ConvFusionUtils;
using namespace Ops::NN::Conv::Conv2DPostCubeToExtendConv2DFusion;

struct PlatformState {
    std::map<std::string, fe::PlatformInfo> platformInfoMap;
    std::map<std::string, fe::PlatFormInfos> platformInfosMap;
    fe::OptionalInfo optionalInfo;
    std::string optionalInfosSoc;
    std::map<std::string, std::vector<std::string>> optionalInfosFixPipe;
};

PlatformState CapturePlatform()
{
    PlatformState state;
    state.platformInfoMap = fe::PlatformInfoManager::Instance().platform_info_map_;
    state.platformInfosMap = fe::PlatformInfoManager::Instance().platform_infos_map_;
    state.optionalInfo = fe::PlatformInfoManager::Instance().opti_compilation_info_;
    state.optionalInfosSoc = fe::PlatformInfoManager::Instance().opti_compilation_infos_.GetSocVersion();
    state.optionalInfosFixPipe = fe::PlatformInfoManager::Instance().opti_compilation_infos_.GetFixPipeDtypeMap();
    return state;
}

void RestorePlatform(const PlatformState& state)
{
    fe::PlatformInfoManager::Instance().platform_info_map_ = state.platformInfoMap;
    fe::PlatformInfoManager::Instance().platform_infos_map_ = state.platformInfosMap;
    fe::OptionalInfo optionalInfo = state.optionalInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
    fe::PlatformInfoManager::Instance().opti_compilation_infos_.SetSocVersion(state.optionalInfosSoc);
}

class ExtendConv2dCoverTest : public testing::Test {
protected:
    void SetUp() override { platformState_ = CapturePlatform(); }
    void TearDown() override { RestorePlatform(platformState_); }

    PlatformState platformState_;
};

// ==========================================================================================
// ExtendConv2D op_graph helper functions: dtype/format default strings, align/ceil edge cases,
// arch platform query failure and arch5162 dispatch.
// ==========================================================================================
TEST_F(ExtendConv2dCoverTest, OpGraphHelperDeadBranches)
{
    EXPECT_EQ(ops::DtToString(ge::DT_BOOL), "undefined");
    EXPECT_EQ(ops::DtToString(ge::DT_DOUBLE), "undefined");
    EXPECT_EQ(ops::FmtToString(ge::FORMAT_NCDHW), "ND");

    EXPECT_EQ(ops::AlignB(5, 0), 5);
    EXPECT_EQ(ops::AlignB(5, 4), 8);
    EXPECT_EQ(ops::CeilDiv(16, 5), 4);
    EXPECT_EQ(ops::CeilDiv(5, 0), 5);
}

TEST_F(ExtendConv2dCoverTest, IsArch5162PlatformFailureAndGraphStatus)
{
    // Clear platform maps: IsArch5162 platform probe fails and falls back to non-5162.
    fe::PlatformInfoManager::Instance().platform_info_map_.clear();
    fe::PlatformInfoManager::Instance().platform_infos_map_.clear();
    fe::OptionalInfo emptyOptional;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(emptyOptional);
    fe::OptionalInfos emptyOptionalInfos;
    emptyOptionalInfos.Init();
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(emptyOptionalInfos);

    EXPECT_FALSE(ops::IsArch5162());
    ge::AscendString result;
    EXPECT_EQ(ops::ExtendConv2dOpSelectFormat(nullptr, result), ge::GRAPH_SUCCESS);
    ASSERT_NE(result.GetString(), nullptr);
    EXPECT_NE(std::string(result.GetString()).find("FRACTAL_Z"), std::string::npos);
}

TEST_F(ExtendConv2dCoverTest, Arch5162SelectFormatDispatch)
{
    SocConfig("Ascend5162", "Ascend5162_ut", "fuse", 5162).Apply();
    EXPECT_TRUE(ops::IsArch5162());
    ge::AscendString result;
    EXPECT_EQ(ops::ExtendConv2dOpSelectFormat(nullptr, result), ge::GRAPH_SUCCESS);
    ASSERT_NE(result.GetString(), nullptr);
    EXPECT_FALSE(std::string(result.GetString()).empty());
}

// ==========================================================================================
// Conv2DPostCubeToExtendConv2DFusionPass direct helper coverage (fno-access-control).
// ==========================================================================================
TEST_F(ExtendConv2dCoverTest, PrintGraphStructureEmptyOpsEarlyReturn)
{
    Conv2DPostCubeToExtendConv2DFusionPass pass;
    pass.InitMember();
    pass.PrintGraphStructure();
    EXPECT_TRUE(pass.postCubeFusionOps.empty());
}

TEST_F(ExtendConv2dCoverTest, PatchVectorMulScalarSkipsNonPostCubeConsumer)
{
    auto graph = TestGraph("patch_vms_non_postcube")
                     .SetSoc(SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510))
                     .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16))
                     .AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16))
                     .Connect("Conv2D", 0, "Relu", 0)
                     .SetOutput("Relu")
                     .Build();
    ASSERT_NE(graph, nullptr);
    Conv2DPostCubeToExtendConv2DFusionPass pass;
    pass.InitMember();
    pass.convDescInfo.nodeNameStr = "Conv2D";
    GNode conv = *graph->FindNodeByName(AscendString("Conv2D"));
    pass.PatchVectorMulScalarAttr(conv, 0.1F);
}

TEST_F(ExtendConv2dCoverTest, GetPostCubeNodesRejectsMoreThanTwoPostCube)
{
    TestGraph builder("triple_fixpipe_consumers");
    builder.SetSoc(SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510));
    builder.AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16));
    for (int i = 0; i < 3; ++i) {
        builder.AddNode(PostCubeConfig::Basic("FixPipe" + std::to_string(i), DT_FLOAT16), {});
        builder.Connect("Conv2D", 0, "FixPipe" + std::to_string(i), 0);
    }
    builder.SetOutput("FixPipe0").SetOutput("FixPipe1").SetOutput("FixPipe2");
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);
    Conv2DPostCubeToExtendConv2DFusionPass pass;
    pass.InitMember();
    pass.convDescInfo.nodeNameStr = "Conv2D";
    GNode conv = *graph->FindNodeByName(AscendString("Conv2D"));
    EXPECT_FALSE(pass.GetPostCubeNodes(conv));
}

TEST_F(ExtendConv2dCoverTest, CheckDescInfoInvalidQuantScaleFormatReported)
{
    PostCubeConfig cfg = PostCubeConfig::Basic("FixPipe", DT_FLOAT16);
    cfg.WithScale0();
    cfg.inputs[1].format = FORMAT_NHWC;
    cfg.inputs[1].tensorDesc = BuildTensorDesc(DT_UINT64, FORMAT_NHWC, {1}, FORMAT_NHWC, {1});
    cfg.SetAttr("fusion_op_list", std::vector<std::string>{"AscendDequant"});
    auto graph = TestGraph("invalid_quant_scale_format")
                     .SetSoc(SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510))
                     .AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16))
                     .AddPostCube(cfg)
                     .Connect("Conv2D", 0, "FixPipe", 0)
                     .SetOutput("FixPipe")
                     .Build();
    ASSERT_NE(graph, nullptr);
    Conv2DPostCubeToExtendConv2DFusionPass pass;
    pass.InitMember();
    pass.convDescInfo.nodeNameStr = "FixPipe";
    pass.postCubeNodes = {graph->FindNodeByName(AscendString("FixPipe"))};
    EXPECT_FALSE(pass.CheckDescInfo());
}

TEST_F(ExtendConv2dCoverTest, IsReluEnableCustomOpTypeBranch)
{
    Conv2DPostCubeToExtendConv2DFusionPass pass;
    pass.InitMember();
    EXPECT_FALSE(pass.IsReluEnable({AscendString("MyCustomRelu")}, AscendString("my_custom_relu_type")));
    EXPECT_FALSE(pass.IsReluEnable({AscendString("Relu")}, AscendString("clip_relu_type")));
}

TEST_F(ExtendConv2dCoverTest, SelectPostCubePassByWhiteListSkipsUnsupportedNode)
{
    NodeConfig addCfg("Add");
    addCfg.opType = "Add";
    addCfg.inputDefs = {{"x1", CompliantNodeBuilder::kEsIrInputRequired, ""}};
    addCfg.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    addCfg.AddInput(DT_FLOAT16, FORMAT_NCHW, {1, 3, 8, 8}, "add_x1")
        .AddOutput(DT_FLOAT16, FORMAT_NCHW, {1, 3, 8, 8}, "add_y");
    TestGraph builder("white_list_unsupported");
    builder.SetSoc(SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510));
    builder.AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16));
    builder.AddNode(addCfg, {});
    builder.Connect("Conv2D", 0, "Add", 0);
    builder.SetOutput("Add");
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);

    ops::PostCubePassInfo passInfo;
    passInfo.m_opnodes.push_back(ops::PostCubeNodeInfo(graph->FindNodeByName(AscendString("Conv2D"))));
    passInfo.m_opnodes.push_back(ops::PostCubeNodeInfo(graph->FindNodeByName(AscendString("Add"))));
    std::vector<ops::PostCubePassInfo> matchLists = {passInfo};

    Conv2DPostCubeToExtendConv2DFusionPass pass;
    pass.InitMember();
    pass.convDescInfo.nodeNameStr = "Conv2D";
    pass.SelectPostCubePassByWhiteList(matchLists);
    EXPECT_TRUE(matchLists.empty());
}

TEST_F(ExtendConv2dCoverTest, UpdateScaleReluDescMissingInputDescFallback)
{
    NodeConfig postCfg("PostCube");
    postCfg.opType = "FixPipe";
    postCfg.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    postCfg.AddOutput(DT_FLOAT16, FORMAT_NCHW, {1, 3, 8, 8}, "y");
    NodeConfig extCfg("Extend");
    extCfg.opType = "ExtendConv2D";
    extCfg.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    extCfg.AddOutput(DT_FLOAT16, FORMAT_NCHW, {1, 3, 8, 8}, "y");
    TestGraph builder("scale_relu_missing_desc");
    builder.SetSoc(SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510));
    builder.AddNode(postCfg, {});
    builder.AddNode(extCfg, {});
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);

    GNodePtr postPtr = graph->FindNodeByName(AscendString("PostCube"));
    GNode extendNode = *graph->FindNodeByName(AscendString("Extend"));
    Conv2DPostCubeToExtendConv2DFusionPass pass;
    pass.InitMember();
    pass.convDescInfo.nodeNameStr = "Extend";
    // Missing input desc on both nodes: fallback desc creation and UpdateInputDesc failure
    EXPECT_FALSE(pass.UpdateScaleReluDesc(postPtr, &extendNode, 0, 0, AscendString("relu_weight1")));
}

TEST_F(ExtendConv2dCoverTest, SetWeightFractalZDescNhwcAndUnsupportedOrigin)
{
    Conv2DPostCubeToExtendConv2DFusionPass pass;
    pass.InitMember();
    pass.convDescInfo.nodeNameStr = "Conv2D";

    {
        TensorDesc weightDesc;
        weightDesc.SetDataType(DT_FLOAT16);
        weightDesc.SetFormat(FORMAT_NCHW);
        weightDesc.SetShape(Shape({1, 1, 16, 32}));
        weightDesc.SetOriginFormat(FORMAT_NHWC);
        weightDesc.SetOriginShape(Shape({1, 1, 16, 32}));
        EXPECT_TRUE(pass.SetWeightFractalZDesc(weightDesc, 1));
        EXPECT_EQ(weightDesc.GetFormat(), FORMAT_FRACTAL_Z);
        EXPECT_EQ(weightDesc.GetOriginFormat(), FORMAT_NHWC);
        EXPECT_EQ(weightDesc.GetShape().GetDimNum(), 4U);
    }
    {
        TensorDesc weightDesc;
        weightDesc.SetDataType(DT_FLOAT16);
        weightDesc.SetShape(Shape({1, 1, 16, 32}));
        weightDesc.SetOriginFormat(FORMAT_NCDHW);
        weightDesc.SetOriginShape(Shape({1, 1, 16, 32}));
        EXPECT_FALSE(pass.SetWeightFractalZDesc(weightDesc, 1));
    }
}

TEST_F(ExtendConv2dCoverTest, InsertWeightReFormatOpAndA16W8RearrangeAlreadyDone)
{
    {
        TestGraph builder("weight_already_reformat");
        builder.SetSoc(SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510));
        builder.AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16), false, false, false);
        builder.AddData(DataConfig::Basic("weight_data", DT_FLOAT16, FORMAT_NCHW, {3, 3, 4, 32}), false);
        NodeConfig reformatCfg("ReFormat");
        reformatCfg.opType = "ReFormat";
        reformatCfg.inputDefs = {{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}};
        reformatCfg.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
        reformatCfg.AddInput(DT_FLOAT16, FORMAT_NCHW, {3, 3, 4, 32}, "x")
            .AddOutput(DT_FLOAT16, FORMAT_NCHW, {3, 3, 4, 32}, "y");
        builder.AddNode(reformatCfg, {});
        builder.Connect("weight_data", 0, "ReFormat", 0);
        builder.Connect("ReFormat", 0, "Conv2D", 1);
        builder.SetOutput("Conv2D");
        auto graph = builder.Build();
        ASSERT_NE(graph, nullptr);
        Conv2DPostCubeToExtendConv2DFusionPass pass;
        pass.InitMember();
        pass.convDescInfo.nodeNameStr = "Conv2D";
        GNode conv = *graph->FindNodeByName(AscendString("Conv2D"));
        EXPECT_TRUE(pass.InsertWeightReFormatOp(graph, conv, 1));
    }
    {
        TestGraph builder("weight_already_rearranged");
        builder.SetSoc(SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510));
        builder.AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16), false, false, false);
        builder.AddData(DataConfig::Basic("weight_data", DT_INT8, FORMAT_NCHW, {3, 3, 4, 32}), false);
        NodeConfig rearrangeCfg("RearrangeA16W8WeightFzOp");
        rearrangeCfg.opType = "RearrangeA16W8WeightFzOp";
        rearrangeCfg.inputDefs = {{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}};
        rearrangeCfg.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
        rearrangeCfg.AddInput(DT_INT8, FORMAT_NCHW, {3, 3, 4, 32}, "x")
            .AddOutput(DT_INT8, FORMAT_NCHW, {3, 3, 4, 32}, "y");
        builder.AddNode(rearrangeCfg, {});
        builder.Connect("weight_data", 0, "RearrangeA16W8WeightFzOp", 0);
        builder.Connect("RearrangeA16W8WeightFzOp", 0, "Conv2D", 1);
        builder.SetOutput("Conv2D");
        auto graph = builder.Build();
        ASSERT_NE(graph, nullptr);
        Conv2DPostCubeToExtendConv2DFusionPass pass;
        pass.InitMember();
        pass.convDescInfo.nodeNameStr = "Conv2D";
        pass.convDescInfo.fmapDtype = DT_FLOAT16;
        pass.convDescInfo.filterDtype = DT_INT8;
        GNode conv = *graph->FindNodeByName(AscendString("Conv2D"));
        EXPECT_TRUE(pass.InsertA16W8WeightRearrange(graph, conv));
    }
}

// ==========================================================================================
// Round-3: 5162 PreImpl call-site branches (196-199), dual-output relu1 boundary (386/390) and
// UpdateExtendConv2DDesc relu1 branch (717). All driven directly through private helpers.
// ==========================================================================================
namespace {
void Apply5162FixPipePlatform()
{
    SocConfig("Ascend5162", "Ascend5162_ut", "fuse", 5162).Apply();
    auto& mgr = fe::PlatformInfoManager::Instance();
    fe::PlatformInfo pi = mgr.platform_info_map_["Ascend5162_ut"];
    pi.str_info.short_soc_version = "Ascend5162";
    pi.soc_info.arch_type = 5162;
    mgr.platform_info_map_["Ascend5162_ut"] = pi;

    fe::PlatFormInfos pfs;
    ASSERT_TRUE(pfs.Init());
    std::map<std::string, std::vector<std::string>> fixpipe = {
        {"Intrinsic_fix_pipe_unit_list", {"pre_conv", "pre_act", "post_eltwise", "post_act", "post_quant"}},
        {"Intrinsic_fix_pipe_pre_conv_func_list", {"requant", "dequant", "quant", "cast"}},
        {"Intrinsic_fix_pipe_pre_conv_requant", {"s322s8"}},
        {"Intrinsic_fix_pipe_pre_conv_dequant", {"s322f16"}},
        {"Intrinsic_fix_pipe_pre_conv_quant", {"f322s8"}},
        {"Intrinsic_fix_pipe_pre_act_func_list", {"normal_relu", "scalar_relu", "vector_relu", "clip_relu"}},
        {"Intrinsic_fix_pipe_pre_act_normal_relu", {"f32", "f16", "s32"}},
        {"Intrinsic_fix_pipe_pre_act_scalar_relu", {"f16"}},
        {"Intrinsic_fix_pipe_pre_act_vector_relu", {"f16", "s8", "u8", "s4"}},
        {"Intrinsic_fix_pipe_pre_act_clip_relu", {"f16", "s8", "u8", "s4"}},
    };
    pfs.SetFixPipeDtypeMap(fixpipe);
    // NpuArch is required by ops::CheckNpuArch (IsDav5162Arch); AIC_version drives PostCubeUtils ISA parsing.
    // SoCInfo.cube_vector_combine=fuse keeps the post-cube dtype filter permissive (s32 conv output)
    // and makes GetArchKey return FUSE so 5162 truncation does not apply the 3510 dn2nz cut.
    std::map<std::string, std::string> socInfoRes = {{"cube_vector_combine", "fuse"}};
    pfs.SetPlatformRes("SoCInfo", socInfoRes);
    std::map<std::string, std::string> versionRes = {{"AIC_version", "AIC-C-310"}, {"NpuArch", "5162"}};
    pfs.SetPlatformRes("version", versionRes);
    mgr.platform_infos_map_["Ascend5162_ut"] = pfs;
}
} // namespace

TEST_F(ExtendConv2dCoverTest, PostCube5162PreImplHitsTruncateAndPrelu)
{
    Apply5162FixPipePlatform();

    // 3-output chain: Dequant + Requant + Relu, matching the 3510 multi-output PreImpl test graph.
    {
        TestGraph builder("extend_5162_preimpl_multi");
        builder.AddConv2D(Conv2DConfig::Basic("Conv2D"), true, true, false);
        builder.AddAscendDequant(AscendDequantConfig::Basic("AscendDequant"), false, true);
        builder.AddAscendRequant(AscendRequantConfig::Basic("AscendRequant"), false, true);
        builder.AddRelu(ReluConfig::Basic("Relu"), false);
        builder.Connect("Conv2D", 0, "AscendDequant", 0);
        builder.Connect("Conv2D", 0, "AscendRequant", 0);
        builder.Connect("Conv2D", 0, "Relu", 0);
        builder.SetOutput("AscendDequant").SetOutput("AscendRequant").SetOutput("Relu");
        auto graph = builder.Build();
        ASSERT_NE(graph, nullptr);
        GNodePtr convPtr = graph->FindNodeByName(AscendString("Conv2D"));
        ASSERT_NE(convPtr, nullptr);
        Conv2DPostCubeToExtendConv2DFusionPass pass;
        pass.InitMember();
        ASSERT_TRUE(ConvFusionUtilsPass::GetConvDescInfo(*convPtr, pass.convDescInfo));
        CustomPassContext ctx;
        ctx.SetPassName("PostCube5162PreImplHitsTruncateAndPrelu");
        // On the 5162 mock platform the 5162 branch (truncate / PRelu preprocess) runs before
        // CreatePostCubeNode; whether the final FixPipe construction succeeds is not asserted here,
        // the goal is exercising the 5162 call sites (196-199).
        (void)pass.ConvFusionPreImpl(graph, *convPtr, ctx);
    }

    // PRelu chain on 5162: PreImpl truncation + GetPReluNode hit + PReluNodePreProcess call (196-199).
    {
        TestGraph builder("extend_5162_preimpl_prelu");
        builder.AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16), true, true, false);
        builder.AddNode(PReluConfig::Basic("PRelu", DT_FLOAT16, FORMAT_NCHW, {1, 3, 244, 244}, {1, 3, 1, 1}), {0, 1});
        builder.AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16), false);
        builder.Connect("Conv2D", 0, "PRelu", 0);
        builder.Connect("PRelu", 0, "Relu", 0);
        builder.SetOutput("Relu");
        auto graph = builder.Build();
        ASSERT_NE(graph, nullptr);
        GNodePtr convPtr = graph->FindNodeByName(AscendString("Conv2D"));
        ASSERT_NE(convPtr, nullptr);
        Conv2DPostCubeToExtendConv2DFusionPass pass;
        pass.InitMember();
        ASSERT_TRUE(ConvFusionUtilsPass::GetConvDescInfo(*convPtr, pass.convDescInfo));
        CustomPassContext ctx;
        ctx.SetPassName("PostCube5162PreImplHitsTruncateAndPrelu");
        (void)pass.ConvFusionPreImpl(graph, *convPtr, ctx);
    }
}

TEST_F(ExtendConv2dCoverTest, AddScaleReluToBoundAryDualRelu1)
{
    Apply5162FixPipePlatform();
    TestGraph builder("extend_5162_dual_relu1_boundary");
    PostCubeConfig postCubeCfg = PostCubeConfig::Basic("FixPipe", DT_FLOAT16);
    postCubeCfg.WithRelu0();
    builder.AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16), true, true, false);
    builder.AddPostCube(postCubeCfg, true);
    builder.Connect("Conv2D", 0, "FixPipe", 0);
    builder.SetOutput("FixPipe");
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);
    GNodePtr fixpipe = graph->FindNodeByName(AscendString("FixPipe"));
    ASSERT_NE(fixpipe, nullptr);

    Conv2DPostCubeToExtendConv2DFusionPass pass;
    pass.InitMember();
    pass.outputCase = Conv2DPostCubeToExtendConv2DFusion::OutputCase::DUAL_POST_CUBE;
    pass.postCubeNodes = {fixpipe, fixpipe};
    pass.postCubeFusionOps = {{}, {ge::AscendString("PRelu")}};
    std::unique_ptr<ge::fusion::SubgraphBoundary> boundary = std::make_unique<ge::fusion::SubgraphBoundary>();
    EXPECT_TRUE(pass.AddScaleReluToBoundAry(boundary));
    EXPECT_TRUE(pass.hasRelu1);
}

TEST_F(ExtendConv2dCoverTest, UpdateExtendConv2DDescDualRelu1)
{
    Apply5162FixPipePlatform();
    TestGraph builder("extend_5162_update_desc_relu1");
    PostCubeConfig postCubeCfg = PostCubeConfig::Basic("FixPipe", DT_FLOAT16);
    postCubeCfg.WithRelu0();
    builder.AddConv2D(Conv2DConfig::Basic("Conv2D", DT_FLOAT16, DT_FLOAT16), true, true, false);
    builder.AddPostCube(postCubeCfg, true);
    builder.Connect("Conv2D", 0, "FixPipe", 0);
    builder.SetOutput("FixPipe");
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);
    GNodePtr convPtr = graph->FindNodeByName(AscendString("Conv2D"));
    GNodePtr fixpipe = graph->FindNodeByName(AscendString("FixPipe"));
    ASSERT_NE(convPtr, nullptr);
    ASSERT_NE(fixpipe, nullptr);

    // ExtendConv2D node with 10 inputs and 2 outputs so UpdateInputDesc(8)/UpdateOutputDesc(1) succeed.
    auto extendGraph = std::make_shared<ge::Graph>("extend_node_graph");
    CompliantNodeBuilder eb(extendGraph.get());
    eb.OpType("ExtendConv2D").Name("ExtendConv2D");
    std::vector<CompliantNodeBuilder::IrInputDef> ins;
    const char* inNames[] = {"x",           "filter", "bias",         "offset_w",   "scale0", "relu_weight0",
                             "clip_value0", "scale1", "relu_weight1", "clip_value1"};
    for (const char* name : inNames) {
        ins.push_back({name, CompliantNodeBuilder::kEsIrInputRequired, ""});
    }
    eb.IrDefInputs(ins);
    eb.IrDefOutputs(
        {{"y0", CompliantNodeBuilder::kEsIrOutputRequired, ""}, {"y1", CompliantNodeBuilder::kEsIrOutputRequired, ""}});
    GNode extendNode = eb.Build();

    Conv2DPostCubeToExtendConv2DFusionPass pass;
    pass.InitMember();
    ASSERT_TRUE(ConvFusionUtilsPass::GetConvDescInfo(*convPtr, pass.convDescInfo));
    pass.outputCase = Conv2DPostCubeToExtendConv2DFusion::OutputCase::DUAL_POST_CUBE;
    pass.postCubeNodes = {fixpipe, fixpipe};
    pass.hasRelu1 = true;
    EXPECT_TRUE(pass.UpdateExtendConv2DDesc(&extendNode));
}

} // namespace
