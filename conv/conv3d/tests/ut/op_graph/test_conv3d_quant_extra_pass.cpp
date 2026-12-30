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
 * \file test_conv3d_quant_extra_pass.cpp
 * \brief Remaining branch coverage for Conv3DQuantProcessFusionPass:
 *   null/invalid graph, non-fmap consumer port, GetCoValue format/range errors,
 *   SetDataTypeOfNodes failure and direct MeetRequirements/GetNodeTypes hooks.
 */

#include <gtest/gtest.h>

#include <map>
#include <set>
#include <string>
#include <vector>

#include "../../../../common/tests/ut/op_graph/test_conv_fusion_pass_framework.h"
#include "../../../op_graph/fusion_pass/conv3d_quant_process_fusion_pass.h"

namespace ut_graph_r3 {
void ForceCanFuse(int mode);
void ForceReportFuse(int mode);
void ForceReportMatch(int mode);
void ResetFuseOverrides();
} // namespace ut_graph_r3

namespace {
using namespace ge;
using namespace ge::es;
using namespace fe;
using namespace test_conv_fusion_framework;

constexpr const char* kFusionName = "Conv3DQuantProcessFusionPass";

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

class Conv3DQuantAccess : public Ops::NN::Conv::Conv3DQuantProcessFusionPass {
public:
    void InitForTest() { InitMember(); }
    ge::Status GetCoValueForTest(const ge::GNodePtr& cubeNode, int64_t& co) { return GetCoValue(cubeNode, co); }
    ge::Status SetDataTypeOfNodesForTest(const ge::GNodePtr& cubeNode) { return SetDataTypeOfNodes(cubeNode); }
    bool MeetRequirementsForTest(const ge::GNode& node) { return MeetRequirements(node); }
    std::set<ge::AscendString> GetNodeTypesForTest() const { return GetNodeTypes(); }
};

class Conv3DQuantExtraTest : public testing::Test {
protected:
    void SetUp() override { platformState_ = CapturePlatform(); }
    void TearDown() override
    {
        ut_graph_r3::ResetFuseOverrides();
        RestorePlatform(platformState_);
    }

    PlatformState platformState_;
};

TEST_F(Conv3DQuantExtraTest, RunNullAndInvalidGraphReturnsNotChanged)
{
    Ops::NN::Conv::Conv3DQuantProcessFusionPass pass;
    CustomPassContext context;
    GraphPtr nullGraph;
    EXPECT_EQ(pass.Run(nullGraph, context), GRAPH_NOT_CHANGED);
    GraphPtr invalidGraph = std::make_shared<Graph>();
    EXPECT_EQ(pass.Run(invalidGraph, context), GRAPH_NOT_CHANGED);
}

// Conv3D output consumed at a non-fmap input port: CheckQuantChain skips the consumer and no fusion occurs.
TEST_F(Conv3DQuantExtraTest, ConsumerAtNonFmapPortSkipped)
{
    const std::vector<int64_t> fmap = {1, 8, 8, 32, 32};
    const std::vector<int64_t> filter = {3, 8, 3, 3, 3};
    const std::vector<int64_t> out = {1, 3, 8, 32, 32};
    TestGraph builder("conv3d_consumer_non_fmap");
    builder.SetSoc(SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510));
    builder.AddAscendQuant(AscendQuantConfig::Basic("AscendQuant", DT_FLOAT16, FORMAT_NCHW, fmap), true);
    builder.AddConv3D(Conv3DConfig::Basic("Conv3D", DT_INT8, FORMAT_NCHW, fmap, filter, out), false, true, false);
    builder.Connect("AscendQuant", 0, "Conv3D", 0);

    NodeConfig sink("Sink");
    sink.opType = "Sink";
    sink.inputDefs = {{"x1", CompliantNodeBuilder::kEsIrInputRequired, ""},
                      {"x2", CompliantNodeBuilder::kEsIrInputRequired, ""}};
    sink.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    sink.AddInput(DT_FLOAT16, FORMAT_NCHW, fmap, "sink_x1")
        .AddInput(DT_INT8, FORMAT_NCHW, out, "sink_x2")
        .AddOutput(DT_FLOAT16, FORMAT_NCHW, out, "sink_y");
    builder.AddNode(sink, {0});
    builder.Connect("Conv3D", 0, "Sink", 1);
    builder.SetOutput("Sink");
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);

    CustomPassContext context;
    context.SetPassName(AscendString(kFusionName));
    Ops::NN::Conv::Conv3DQuantProcessFusionPass pass;
    EXPECT_EQ(pass.Run(graph, context), GRAPH_NOT_CHANGED);
    EXPECT_NE(graph->FindNodeByName(AscendString("Conv3D")), nullptr);
}

GraphPtr BuildSingleConv3DNodeGraph(const std::string& tag, const std::vector<int64_t>& filterShape,
                                    Format filterFormat, bool addOutputDesc = true, bool addFilterDesc = true)
{
    TestGraph builder(tag);
    builder.SetSoc(SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510));
    NodeConfig cfg("Conv3D");
    cfg.opType = "Conv3D";
    if (addFilterDesc) {
        cfg.inputDefs = {{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                         {"filter", CompliantNodeBuilder::kEsIrInputRequired, ""}};
    } else {
        cfg.inputDefs = {{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}};
    }
    cfg.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    cfg.AddInput(DT_INT8, FORMAT_NCHW, {1, 8, 8, 8, 8}, "x");
    if (addFilterDesc) {
        cfg.AddInput(DT_INT8, filterFormat, filterShape, "filter");
    }
    if (addOutputDesc) {
        cfg.AddOutput(DT_FLOAT16, FORMAT_NCHW, {1, 3, 8, 8, 8}, "y");
    }
    cfg.SetAttr("strides", std::vector<int64_t>{1, 1, 1, 1, 1})
        .SetAttr("pads", std::vector<int64_t>{0, 0, 0, 0, 0, 0})
        .SetAttr("dilations", std::vector<int64_t>{1, 1, 1, 1, 1})
        .SetAttr("groups", int64_t(1))
        .SetAttr("data_format", std::string("NCDHW"))
        .SetAttr("offset_x", int64_t(0));
    builder.AddNode(cfg, {});
    return builder.Build();
}

TEST_F(Conv3DQuantExtraTest, GetCoValueFormatAndRangeBranches)
{
    Conv3DQuantAccess pass;
    pass.InitForTest();
    {
        SCOPED_TRACE("unsupported_filter_format");
        auto graph = BuildSingleConv3DNodeGraph("conv3d_co_unsupported_fmt", {8, 8, 1, 1, 1}, FORMAT_FRACTAL_Z);
        ASSERT_NE(graph, nullptr);
        GNodePtr cube = graph->FindNodeByName(AscendString("Conv3D"));
        ASSERT_NE(cube, nullptr);
        int64_t co = -1;
        EXPECT_EQ(pass.GetCoValueForTest(cube, co), FAILED);
    }
    {
        SCOPED_TRACE("index_co_out_of_range");
        auto graph = BuildSingleConv3DNodeGraph("conv3d_co_out_of_range", {1, 2}, FORMAT_DHWCN);
        ASSERT_NE(graph, nullptr);
        GNodePtr cube = graph->FindNodeByName(AscendString("Conv3D"));
        ASSERT_NE(cube, nullptr);
        int64_t co = -1;
        EXPECT_EQ(pass.GetCoValueForTest(cube, co), FAILED);
    }
    {
        SCOPED_TRACE("missing_filter_desc");
        auto graph = BuildSingleConv3DNodeGraph("conv3d_co_missing_filter", {}, FORMAT_NCDHW, true, false);
        ASSERT_NE(graph, nullptr);
        GNodePtr cube = graph->FindNodeByName(AscendString("Conv3D"));
        ASSERT_NE(cube, nullptr);
        int64_t co = -1;
        EXPECT_EQ(pass.GetCoValueForTest(cube, co), FAILED);
    }
}

TEST_F(Conv3DQuantExtraTest, SetPadDataTypeFailureWhenPadInputDescMissing)
{
    auto graph = BuildSingleConv3DNodeGraph("conv3d_pad_dtype_fail", {8, 8, 3, 3, 3}, FORMAT_NCDHW);
    ASSERT_NE(graph, nullptr);
    GNodePtr cube = graph->FindNodeByName(AscendString("Conv3D"));
    ASSERT_NE(cube, nullptr);

    NodeConfig padCfg("Pad");
    padCfg.opType = "Pad";
    padCfg.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    padCfg.AddOutput(DT_INT8, FORMAT_NCHW, {1, 8, 8, 8, 8}, "y");
    TestGraph padBuilder("conv3d_pad_node");
    padBuilder.SetSoc(SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510));
    padBuilder.AddNode(padCfg, {});
    auto padGraph = padBuilder.Build();
    ASSERT_NE(padGraph, nullptr);
    GNodePtr pad = padGraph->FindNodeByName(AscendString("Pad"));
    ASSERT_NE(pad, nullptr);

    Conv3DQuantAccess pass;
    pass.InitForTest();
    pass.convDescInfo.nodeNameStr = "Conv3D";
    pass.padNode_ = pad;
    EXPECT_EQ(pass.SetDataTypeOfNodesForTest(cube), FAILED);
}

TEST_F(Conv3DQuantExtraTest, MeetRequirementsAndGetNodeTypesDirectHooks)
{
    Conv3DQuantAccess pass;
    pass.InitForTest();
    auto graph = BuildSingleConv3DNodeGraph("conv3d_hooks", {8, 8, 3, 3, 3}, FORMAT_NCDHW);
    ASSERT_NE(graph, nullptr);
    GNodePtr cube = graph->FindNodeByName(AscendString("Conv3D"));
    ASSERT_NE(cube, nullptr);
    EXPECT_TRUE(pass.MeetRequirementsForTest(*cube));
    const auto nodeTypes = pass.GetNodeTypesForTest();
    EXPECT_EQ(nodeTypes.size(), 1U);
    EXPECT_EQ(nodeTypes.count(AscendString("Conv3D")), 1U);
}

// ==========================================================================================
// Round-3: CanFuse rejection in Conv3DQuantProcessFusionPass::Run and cube dtype failure.
// ==========================================================================================
TEST_F(Conv3DQuantExtraTest, CanFuseFalseSkipsConv3DQuantFusion)
{
    const std::vector<int64_t> fmapShape = {1, 32, 8, 32, 32};
    const std::vector<int64_t> filterShape = {32, 8, 3, 3, 3};
    const std::vector<int64_t> outShape = {1, 3, 8, 32, 32};

    NodeConfig constWeight("weight_const");
    constWeight.opType = "Const";
    constWeight.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    constWeight.AddOutput(DT_INT8, FORMAT_NCHW, filterShape, "weight_const_y");

    NodeConfig constOffset("offset_const");
    constOffset.opType = "Const";
    constOffset.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    constOffset.AddOutput(DT_INT8, FORMAT_ND, {1}, "offset_const_y");

    TestGraph builder("conv3d_quant_canfuse_false");
    builder.SetSoc(SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510));
    builder.AddAscendQuant(AscendQuantConfig::Basic("AscendQuant", DT_FLOAT16, FORMAT_NCHW, fmapShape), true);
    Conv3DConfig convCfg;
    convCfg.SetName("Conv3D")
        .AddInput(DT_INT8, FORMAT_NCHW, fmapShape, "Conv3D_x")
        .AddInput(DT_INT8, FORMAT_NCHW, filterShape, "Conv3D_filter")
        .AddOutput(DT_INT32, FORMAT_NCHW, outShape, "y");
    builder.AddConv3D(convCfg, false, false, false);
    builder.AddNode(AscendWeightQuantConfig::Basic("AscendWeightQuant", DT_INT8, FORMAT_NCHW, filterShape), {});
    builder.AddNode(constWeight, {});
    builder.AddNode(constOffset, {});
    builder.AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW, outShape), false,
                             true);
    builder.AddRelu(ReluConfig::Basic("Relu", DT_FLOAT16, FORMAT_NCHW, outShape), false);
    builder.Connect("AscendQuant", 0, "Conv3D", 0);
    builder.Connect("weight_const", 0, "AscendWeightQuant", 0);
    builder.Connect("offset_const", 0, "AscendWeightQuant", 1);
    builder.Connect("AscendWeightQuant", 0, "Conv3D", 1);
    builder.Connect("Conv3D", 0, "AscendDequant", 0);
    builder.Connect("AscendDequant", 0, "Relu", 0);
    builder.SetOutput("Relu");
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);

    ut_graph_r3::ForceCanFuse(0);
    Ops::NN::Conv::Conv3DQuantProcessFusionPass pass;
    CustomPassContext context;
    context.SetPassName("CanFuseFalseSkipsConv3DQuantFusion");
    EXPECT_EQ(pass.Run(graph, context), GRAPH_NOT_CHANGED);
}

TEST_F(Conv3DQuantExtraTest, SetDataTypeOfNodesCubeFailure)
{
    // Cube node without output descs: base SetCubeNodeDataType fails -> Conv3D override error path (327-328).
    NodeConfig cubeCfg("CubeFail");
    cubeCfg.opType = "Conv3D";
    cubeCfg.inputDefs = {};
    cubeCfg.outputDefs = {};
    TestGraph builder("conv3d_cube_dtype_fail");
    builder.SetSoc(SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510));
    builder.AddNode(cubeCfg, {});
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);
    GNodePtr cube = graph->FindNodeByName(AscendString("CubeFail"));
    ASSERT_NE(cube, nullptr);
    Conv3DQuantAccess pass;
    pass.InitForTest();
    pass.convDescInfo.nodeNameStr = "Conv3D";
    EXPECT_EQ(pass.SetDataTypeOfNodesForTest(cube), FAILED);
}

// ==========================================================================================
// Round-3: Conv3DQuantProcessFusionPass::Run RemoveNode failure (166-168).
// Foreign quant/dequant nodes are wired to the target Conv3D via cross-graph edges; the rollback
// hook pushes the foreign dequant node into nodesToRemove, whose removal fails.
// ==========================================================================================
class Conv3DRemoveNodeFailPass : public Ops::NN::Conv::Conv3DQuantProcessFusionPass {
protected:
    ge::Status GetQuantProcessMode(const GNodePtr&, const GNodePtr&, ops::QuantProcessMode& mode) override
    {
        mode = ops::QuantProcessMode::QUANT_ROLLBACK;
        return ge::SUCCESS;
    }

    ge::Status QuantRollback(ge::Graph& graph, const GNodePtr& cubeNode, const GNodePtr& dequantNode,
                             const GNodePtr& quantNode, std::vector<GNodePtr>& fusionNodes) override
    {
        (void)quantNode;
        (void)fusionNodes;
        return ChangeDequantNodeEdge(graph, cubeNode, dequantNode);
    }
};

TEST_F(Conv3DQuantExtraTest, RemoveNodeFailureAfterRollback)
{
    auto graphA = std::make_shared<ge::Graph>("conv3d_remove_target");
    auto graphB = std::make_shared<ge::Graph>("conv3d_remove_foreign");

    GNode cubeA = CompliantNodeBuilder(graphA.get())
                      .OpType("Conv3D")
                      .Name("Conv3D")
                      .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                                    {"filter", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                      .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                      .Build();
    std::vector<int64_t> strides = {1, 1, 1, 1, 1};
    std::vector<int64_t> pads = {0, 0, 0, 0, 0};
    std::vector<int64_t> dilations = {1, 1, 1, 1, 1};
    int64_t groups = 1;
    int64_t offsetX = 0;
    AscendString dataFormat("NCDHW");
    cubeA.SetAttr(AscendString("strides"), strides);
    cubeA.SetAttr(AscendString("pads"), pads);
    cubeA.SetAttr(AscendString("dilations"), dilations);
    cubeA.SetAttr(AscendString("groups"), groups);
    cubeA.SetAttr(AscendString("data_format"), dataFormat);
    cubeA.SetAttr(AscendString("offset_x"), offsetX);
    TensorDesc fmapDesc(Shape({1, 16, 8, 8, 8}), FORMAT_NCDHW, DT_INT8);
    fmapDesc.SetOriginFormat(FORMAT_NCDHW);
    fmapDesc.SetOriginShape(Shape({1, 16, 8, 8, 8}));
    TensorDesc filterDesc(Shape({16, 16, 1, 1, 1}), FORMAT_NCDHW, DT_INT8);
    filterDesc.SetOriginFormat(FORMAT_NCDHW);
    filterDesc.SetOriginShape(Shape({16, 16, 1, 1, 1}));
    TensorDesc outDesc(Shape({1, 16, 8, 8, 8}), FORMAT_NCDHW, DT_INT32);
    outDesc.SetOriginFormat(FORMAT_NCDHW);
    outDesc.SetOriginShape(Shape({1, 16, 8, 8, 8}));
    ASSERT_EQ(cubeA.UpdateInputDesc(0, fmapDesc), ge::GRAPH_SUCCESS);
    ASSERT_EQ(cubeA.UpdateInputDesc(1, filterDesc), ge::GRAPH_SUCCESS);
    ASSERT_EQ(cubeA.UpdateOutputDesc(0, outDesc), ge::GRAPH_SUCCESS);

    GNode weightA = CompliantNodeBuilder(graphA.get())
                        .OpType("Data")
                        .Name("weightA")
                        .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                        .Build();
    weightA.UpdateOutputDesc(0, filterDesc);

    GNode quantB = CompliantNodeBuilder(graphB.get())
                       .OpType("AscendQuant")
                       .Name("quantB")
                       .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                       .Build();
    GNode dequantB = CompliantNodeBuilder(graphB.get())
                         .OpType("AscendDequant")
                         .Name("dequantB")
                         .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                         .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                         .Build();

    ASSERT_EQ(graphA->AddDataEdge(weightA, 0, cubeA, 1), ge::GRAPH_SUCCESS);
    ASSERT_EQ(graphA->AddDataEdge(quantB, 0, cubeA, 0), ge::GRAPH_SUCCESS);
    ASSERT_EQ(graphA->AddDataEdge(cubeA, 0, dequantB, 0), ge::GRAPH_SUCCESS);

    ut_graph_r3::ForceCanFuse(1);
    ut_graph_r3::ForceReportMatch(0);
    ut_graph_r3::ForceReportFuse(0);
    Conv3DRemoveNodeFailPass pass;
    CustomPassContext context;
    context.SetPassName("RemoveNodeFailureAfterRollback");
    EXPECT_EQ(pass.Run(graphA, context), FAILED);
}

} // namespace
