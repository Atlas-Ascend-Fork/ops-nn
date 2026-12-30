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
 * \file test_conv2d_fusion_pass_r3_pass.cpp
 * \brief Round-3 reachable branch coverage for conv2d op_graph fusion passes
 *        (CanFuse rejection, pad dtype failure, AIPP post-proc failure, bias Data<-Const candidate,
 *         platform query failure, broadcast CanFuse, split axis helper / const removal).
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "../../../../common/tests/ut/op_graph/test_conv_fusion_pass_framework.h"
#include "../../../op_graph/fusion_pass/a_conv2d_mul_fusion_pass.h"
#include "../../../op_graph/fusion_pass/biasadd_conv_fusion_pass.h"
#include "../../../op_graph/fusion_pass/conv2d_quant_process_fusion_pass.h"
#include "../../../op_graph/fusion_pass/pad_conv2d_fusion_pass.h"
#include "../../../op_graph/fusion_pass/quant_unsqueeze_conv2d_fusion_pass.h"
#include "../../../op_graph/fusion_pass/split_conv2d_concat_fusion_pass.h"
#include "ge/compliant_node_builder.h"
#include "graph/graph.h"
#include "platform/platform_info.h"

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
using namespace Ops::NN::Conv;

constexpr const char* kMockSoc = "Ascend950PR_ut";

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

class Conv2DFusionR3Test : public testing::Test {
protected:
    void SetUp() override { savedPlatform_ = CapturePlatform(); }
    void TearDown() override
    {
        ut_graph_r3::ResetFuseOverrides();
        RestorePlatform(savedPlatform_);
    }

    static NodeConfig MakeSimpleNode(const std::string& name, const std::string& opType,
                                     const std::vector<std::pair<std::string, std::string>>& inputNames,
                                     const std::vector<std::string>& outputNames)
    {
        NodeConfig cfg(name);
        cfg.opType = opType;
        cfg.inputDefs.clear();
        cfg.outputDefs.clear();
        for (const auto& in : inputNames) {
            cfg.inputDefs.push_back({in.first, CompliantNodeBuilder::kEsIrInputRequired, ""});
            cfg.AddInput(DT_FLOAT, FORMAT_NCHW, {1, 3, 244, 244}, in.second);
        }
        for (const auto& out : outputNames) {
            cfg.outputDefs.push_back({out, CompliantNodeBuilder::kEsIrOutputRequired, ""});
            cfg.AddOutput(DT_FLOAT, FORMAT_NCHW, {1, 3, 244, 244}, out + "_out");
        }
        return cfg;
    }

    static NodeConfig MakeAddNode()
    {
        return MakeSimpleNode("Add", "Add", {{"x1", "add_x1"}, {"x2", "add_x2"}}, {"y"});
    }

    PlatformState savedPlatform_;
};

// CanFuse rejection in AConv2dMulFusion::MeetRequirements (conv output -> Mul).
TEST_F(Conv2DFusionR3Test, AConv2dMulCanFuseFalseSkipsFusion)
{
    TestGraph builder("a_conv2d_mul_canfuse_false");
    builder.SetSoc(SocConfig("Ascend950", kMockSoc, "split", 3510));
    builder.AddConv2D(Conv2DConfig::Basic("Conv2D"), true, true, false);
    builder.AddNode(MakeSimpleNode("Mul", "Mul", {{"x1", "mul_x1"}, {"x2", "mul_x2"}}, {"y"}), {});
    builder.Connect("Conv2D", 0, "Mul", 0);
    builder.AddData(DataConfig::Basic("scale_data", DT_FLOAT, FORMAT_NCHW, {1, 3, 244, 244}), true);
    builder.Connect("scale_data", 0, "Mul", 1);
    builder.SetOutput("Mul");
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);

    ut_graph_r3::ForceCanFuse(0);
    AConv2dMulFusion pass;
    CustomPassContext ctx;
    ctx.SetPassName("AConv2dMulCanFuseFalse");
    EXPECT_EQ(pass.Run(graph, ctx), static_cast<ge::Status>(CONV_NOT_CHANGED));
}

// IsConstCandidate: Add bias comes from a Data node whose producer is a Const (lines 63-65).
TEST_F(Conv2DFusionR3Test, BiasaddDataParentConstCandidate)
{
    TestGraph builder("biasadd_data_parent_const");
    builder.SetSoc(SocConfig("Ascend950", kMockSoc, "split", 3510));
    builder.AddConv2D(Conv2DConfig::Basic("Conv2D"), true, true, false);

    NodeConfig dataCfg("bias_data");
    dataCfg.opType = "Data";
    dataCfg.inputDefs = {{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}};
    dataCfg.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    dataCfg.AddInput(DT_FLOAT, FORMAT_NCHW, {1, 3, 244, 244}, "bias_data_x");
    dataCfg.AddOutput(DT_FLOAT, FORMAT_NCHW, {1, 3, 244, 244}, "bias_data_y");
    builder.AddNode(dataCfg, {});

    NodeConfig constCfg("bias_const");
    constCfg.opType = "Const";
    constCfg.inputDefs.clear();
    constCfg.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    constCfg.AddOutput(DT_FLOAT, FORMAT_NCHW, {1, 3, 244, 244}, "bias_const_y");
    builder.AddNode(constCfg, {});

    builder.AddNode(MakeAddNode(), {});
    builder.Connect("bias_const", 0, "bias_data", 0);
    builder.Connect("Conv2D", 0, "Add", 0);
    builder.Connect("bias_data", 0, "Add", 1);
    builder.SetOutput("Add");
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);

    // Force CanFuse true so the candidate reaches IsConstCandidate; the Data<-Const bias source then
    // fails GetInputConstData later and no fusion happens.
    ut_graph_r3::ForceCanFuse(1);
    AABiasaddConvFusion pass;
    CustomPassContext ctx;
    ctx.SetPassName("BiasaddDataParentConstCandidate");
    auto res = pass.Run(graph, ctx);
    EXPECT_TRUE(res == ge::SUCCESS || res == static_cast<ge::Status>(CONV_NOT_CHANGED));
}

// Conv2DQuantProcessFusionPass::MeetRequirements CanFuse rejection.
TEST_F(Conv2DFusionR3Test, Conv2dQuantCanFuseFalseSkipsFusion)
{
    ut_graph_r3::ForceCanFuse(0);
    Conv2DQuantProcessFusionPass pass;
    GNode convNode;
    EXPECT_FALSE(pass.MeetRequirements(convNode));
}

// Conv2DQuantProcessFusionPass::SetDataTypeOfNodes: base cube dtype update succeeds, Pad desc missing fails.
TEST_F(Conv2DFusionR3Test, Conv2dQuantPadDtypeUpdateFailure)
{
    TestGraph builder("conv2d_quant_pad_dtype_fail");
    builder.SetSoc(SocConfig("Ascend950", kMockSoc, "split", 3510));
    builder.AddConv2D(Conv2DConfig::Basic("Conv2D"), true, true, false);
    builder.SetOutput("Conv2D");
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);
    GNodePtr conv = graph->FindNodeByName("Conv2D");
    ASSERT_NE(conv, nullptr);

    // Pad node without input/output descs -> SetPadNodeDataType fails after base cube update.
    auto padGraph = std::make_shared<ge::Graph>("pad_graph");
    GNode padNode = CompliantNodeBuilder(padGraph.get())
                        .OpType("Pad")
                        .Name("Pad")
                        .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                        .Build();
    Conv2DQuantProcessFusionPass pass;
    pass.padNode = std::make_shared<GNode>(padNode);
    EXPECT_EQ(pass.SetDataTypeOfNodes(conv), ge::FAILED);
}

// PostProcAfterOptimize: invalid AIPP node makes SetAttr fail (lines 562-564).
TEST_F(Conv2DFusionR3Test, Conv2dQuantPostProcAippSetMeanAttrFailure)
{
    Conv2DQuantProcessFusionPass pass;
    pass.aippFirstConvType = Conv2dQuantProcessFusion::AIPPFirstConvType::NEED_ADJUST_TYPE;
    pass.aippNode = std::make_shared<GNode>();
    pass.PostProcAfterOptimize({});
}

// PadConv2dFusionPass::CalcSamePaddingForConv with a 4D non-NCHW/NHWC origin format returns true (line 370).
TEST_F(Conv2DFusionR3Test, PadConv2dCalcSamePaddingHwcnReturnsTrue)
{
    auto graph = std::make_shared<ge::Graph>("pad_same_padding_hwcn");
    GNode convNode = CompliantNodeBuilder(graph.get())
                         .OpType("Conv2D")
                         .Name("Conv2D")
                         .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                                       {"filter", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                         .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                         .Build();
    TensorDesc inDesc(Shape({1, 3, 8, 8}), FORMAT_HWCN, DT_FLOAT);
    inDesc.SetOriginFormat(FORMAT_HWCN);
    inDesc.SetOriginShape(Shape({1, 3, 8, 8}));
    ASSERT_EQ(convNode.UpdateInputDesc(0, inDesc), ge::GRAPH_SUCCESS);

    PadConv2dFusionPass pass;
    std::vector<int64_t> pads;
    EXPECT_TRUE(pass.CalcSamePaddingForConv(convNode, pads, false));
}

// PadConv2dFusionPass::MeetRequirements CanFuse rejection.
TEST_F(Conv2DFusionR3Test, PadConv2dCanFuseFalseSkipsFusion)
{
    ut_graph_r3::ForceCanFuse(0);
    PadConv2dFusionPass pass;
    auto graph = std::make_shared<ge::Graph>("pad_canfuse_false");
    GNode convNode = CompliantNodeBuilder(graph.get())
                         .OpType("Conv2D")
                         .Name("Conv2D")
                         .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                         .Build();
    pass.padNode = std::make_shared<GNode>(convNode);
    EXPECT_FALSE(pass.MeetRequirements(convNode));
}

// QuantUnsqueezeConv2DFusionPass::CheckSocCapability platform query failure (lines 63-66).
TEST_F(Conv2DFusionR3Test, QuantUnsqueezePlatformQueryFailure)
{
    fe::PlatformInfoManager::Instance().platform_info_map_.clear();
    fe::OptionalInfo missingInfo;
    missingInfo.soc_version = "missing_soc";
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(missingInfo);

    QuantUnsqueezeConv2DFusionPass pass;
    EXPECT_FALSE(pass.CheckSocCapability());
}

// QuantUnsqueezeConv2DFusionPass::MeetRequirements: broadcast node appended to nodesBeforeFuse (147) and
// CanFuse rejection (150-151).
TEST_F(Conv2DFusionR3Test, QuantUnsqueezeBroadcastCanFuseBranches)
{
    auto graph = std::make_shared<ge::Graph>("quant_unsqueeze_meet");
    auto addNode = [&graph](const char* type, const char* name) {
        return CompliantNodeBuilder(graph.get())
            .OpType(type)
            .Name(name)
            .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}})
            .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
            .Build();
    };
    GNode quant = addNode("AscendQuant", "AscendQuant");
    GNode unsqueeze = addNode("Unsqueeze", "Unsqueeze");
    GNode conv = addNode("Conv2D", "Conv2D");
    GNode squeeze = addNode("Squeeze", "Squeeze");
    GNode dequant = addNode("AscendDequant", "AscendDequant");
    GNode broadcast = addNode("Relu", "Relu");
    TensorDesc uIn(Shape({1, 2, 48}), FORMAT_NCHW, DT_INT8);
    uIn.SetOriginFormat(FORMAT_NCHW);
    uIn.SetOriginShape(Shape({1, 2, 48}));
    ASSERT_EQ(unsqueeze.UpdateInputDesc(0, uIn), ge::GRAPH_SUCCESS);

    QuantUnsqueezeConv2DFusionPass pass;
    pass.quantNode = std::make_shared<GNode>(quant);
    pass.unsqueezeNode = std::make_shared<GNode>(unsqueeze);
    pass.squeezeNode = std::make_shared<GNode>(squeeze);
    pass.dequantNode = std::make_shared<GNode>(dequant);
    pass.broadcastNode = std::make_shared<GNode>(broadcast);
    pass.broadcastFlag = true;

    // CanFuse false: line 147 (append broadcast) then 150-151 reject.
    ut_graph_r3::ForceCanFuse(0);
    EXPECT_FALSE(pass.MeetRequirements(conv));

    // CanFuse true: line 147 runs, then platform capability gate may reject; must not crash.
    ut_graph_r3::ForceCanFuse(1);
    (void)pass.MeetRequirements(conv);
}

// SplitConv2dConcat: GetAxisValue fallbacks (70-79) and SafeRemoveConstNode multi-consumer skip (369-370).
TEST_F(Conv2DFusionR3Test, SplitAxisValueFallbacksAndConstRemovalSkip)
{
    auto graph = std::make_shared<ge::Graph>("split_axis_value");
    auto makeConstLike = [&graph](const char* name, bool withValueAttr, bool withInput) {
        CompliantNodeBuilder builder(graph.get());
        builder.OpType("Data").Name(name);
        if (withInput) {
            builder.IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}});
        }
        GNode node = builder.IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}}).Build();
        TensorDesc outDesc(Shape({1}), FORMAT_ND, DT_INT32);
        outDesc.SetOriginFormat(FORMAT_ND);
        outDesc.SetOriginShape(Shape({1}));
        node.UpdateOutputDesc(0, outDesc);
        if (withValueAttr) {
            std::vector<uint8_t> bytes(sizeof(int32_t), 0);
            int32_t axis = 3;
            std::memcpy(bytes.data(), &axis, sizeof(axis));
            Tensor axisTensor(TensorDesc(Shape({1}), FORMAT_ND, DT_INT32));
            axisTensor.SetData(bytes);
            node.SetAttr(AscendString("value"), axisTensor);
        }
        return node;
    };
    auto makeSplit = [&graph](const char* name) {
        return CompliantNodeBuilder(graph.get())
            .OpType("Split")
            .Name(name)
            .IrDefInputs({{"split_dim", CompliantNodeBuilder::kEsIrInputRequired, ""},
                          {"x", CompliantNodeBuilder::kEsIrInputRequired, ""}})
            .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputDynamic, ""}})
            .InstanceDynamicOutputNum("y", 2)
            .Build();
    };

    GNode axisProducer = makeConstLike("axis_producer", true, false);
    GNode split = makeSplit("split");
    ASSERT_EQ(graph->AddDataEdge(axisProducer, 0, split, 0), ge::GRAPH_SUCCESS);
    GNode noInputSplit = makeSplit("split_no_input");
    GNode noAttrProducer = makeConstLike("no_attr_producer", false, false);
    GNode splitNoAttr = makeSplit("split_no_attr");
    ASSERT_EQ(graph->AddDataEdge(noAttrProducer, 0, splitNoAttr, 0), ge::GRAPH_SUCCESS);

    ASplitConv2dConcatPass pass;
    int32_t axisVal = -1;
    // GetInputConstData fails on non-Const producer, then GetAttr("value") path succeeds (70-79).
    EXPECT_TRUE(pass.GetAxisValue(split, 0, axisVal));
    EXPECT_EQ(axisVal, 3);
    // No producer at all -> null inPair branch (71).
    EXPECT_FALSE(pass.GetAxisValue(noInputSplit, 0, axisVal));
    // Producer without value attr -> GetAttr failure branch (73-74).
    EXPECT_FALSE(pass.GetAxisValue(splitNoAttr, 0, axisVal));

    // SafeRemoveConstNode: const node with two consumers -> skip removal (369-370).
    auto removeGraph = std::make_shared<ge::Graph>("safe_remove_const");
    GNode constNode = CompliantNodeBuilder(removeGraph.get())
                          .OpType("Const")
                          .Name("const_node")
                          .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                          .Build();
    auto relu = [&removeGraph](const char* name) {
        return CompliantNodeBuilder(removeGraph.get())
            .OpType("Relu")
            .Name(name)
            .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}})
            .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
            .Build();
    };
    GNode relu0 = relu("Relu0");
    GNode relu1 = relu("Relu1");
    ASSERT_EQ(removeGraph->AddDataEdge(constNode, 0, relu0, 0), ge::GRAPH_SUCCESS);
    ASSERT_EQ(removeGraph->AddDataEdge(constNode, 0, relu1, 0), ge::GRAPH_SUCCESS);
    EXPECT_EQ(pass.SafeRemoveConstNode(removeGraph, constNode), ge::SUCCESS);
}

// ==========================================================================================
// Round-3: Conv2DQuantProcessFusionPass::ConvFusionReplaceImpl RemoveNode failure (620-622).
// A foreign dequant node is pushed into nodesToRemove_ by the rollback hook; removing it from the
// target graph fails after ReportFuse, exercising the error reporting path.
// ==========================================================================================
class Conv2dQuantRemoveNodeFailPass : public Conv2DQuantProcessFusionPass {
public:
    void SetNodesForTest(const GNodePtr& quant, const GNodePtr& dequant)
    {
        quantNode = quant;
        dequantNode = dequant;
    }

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

TEST_F(Conv2DFusionR3Test, Conv2dQuantRemoveNodeFailureAfterReport)
{
    auto graphA = std::make_shared<ge::Graph>("conv2d_quant_remove_target");
    GNode convA = CompliantNodeBuilder(graphA.get())
                      .OpType("Conv2D")
                      .Name("Conv2D")
                      .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                      .Build();

    auto graphB = std::make_shared<ge::Graph>("conv2d_quant_remove_foreign");
    GNode cubeB = CompliantNodeBuilder(graphB.get())
                      .OpType("Conv2D")
                      .Name("cubeB")
                      .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                      .Build();
    GNode dequantB = CompliantNodeBuilder(graphB.get())
                         .OpType("AscendDequant")
                         .Name("dequantB")
                         .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                         .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                         .Build();
    GNode quantB = CompliantNodeBuilder(graphB.get())
                       .OpType("AscendQuant")
                       .Name("quantB")
                       .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                       .Build();
    // Only graphA holds the edge: it makes dequantB's input peer cubeB and lets
    // ChangeDequantNodeEdge remove it from graphA while dequantB is not a node of graphA.
    ASSERT_EQ(graphA->AddDataEdge(cubeB, 0, dequantB, 0), ge::GRAPH_SUCCESS);

    Conv2dQuantRemoveNodeFailPass pass;
    pass.SetNodesForTest(std::make_shared<GNode>(quantB), std::make_shared<GNode>(dequantB));
    ut_graph_r3::ForceReportFuse(0);
    CustomPassContext ctx;
    ctx.SetPassName("Conv2dQuantRemoveNodeFailureAfterReport");
    EXPECT_FALSE(pass.ConvFusionReplaceImpl(graphA, convA, ctx));
}

} // namespace
