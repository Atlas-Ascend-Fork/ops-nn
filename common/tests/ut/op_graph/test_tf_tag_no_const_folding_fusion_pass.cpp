/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "fusion_pass/tf_tag_no_const_folding_fusion_pass.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "graph/tensor.h"

using namespace ge;
using namespace ops;

namespace {
inline constexpr int32_t kOutPort = 0;
inline constexpr int32_t kFmapPort = 0;
inline constexpr int32_t kFilterPort = 1;
inline constexpr int32_t kBiasPort = 1;
inline constexpr int32_t kScalePort = 1;
inline constexpr int32_t kAxisPort = 2;
inline constexpr int32_t kOutBackpropPort = 2;
inline constexpr size_t kSplitOutNum = 2U;
constexpr const char* kTagAttr = "no_need_constant_folding";
constexpr const char* kDumpAbleAttr = "_dump_able";

class TfTagTestGraph {
public:
    explicit TfTagTestGraph(const std::string& name) : builder_(name.c_str())
    {
        rawGraph_ = builder_.GetCGraphBuilder()->GetGraph();
    }

    GNode& AddNode(const std::string& nodeName, const std::string& opType,
                   const std::vector<std::pair<std::string, bool>>& inputs, size_t outputNum = 1U)
    {
        std::vector<es::CompliantNodeBuilder::IrInputDef> inputDefs;
        for (const auto& in : inputs) {
            inputDefs.push_back({in.first,
                                 in.second ? es::CompliantNodeBuilder::kEsIrInputRequired :
                                             es::CompliantNodeBuilder::kEsIrInputOptional,
                                 ""});
        }
        std::vector<es::CompliantNodeBuilder::IrOutputDef> outputDefs;
        for (size_t idx = 0U; idx < outputNum; ++idx) {
            outputDefs.push_back({"y_" + std::to_string(idx), es::CompliantNodeBuilder::kEsIrOutputRequired, ""});
        }
        GNode node = es::CompliantNodeBuilder(rawGraph_)
                         .OpType(opType.c_str())
                         .Name(nodeName.c_str())
                         .IrDefInputs(inputDefs)
                         .IrDefOutputs(outputDefs)
                         .Build();
        nodes_[nodeName] = node;
        return nodes_[nodeName];
    }

    void Connect(const std::string& from, int32_t fromPort, const std::string& to, int32_t toPort)
    {
        auto it = nodes_.find(from);
        auto toIt = nodes_.find(to);
        if (it == nodes_.end() || toIt == nodes_.end()) {
            return;
        }
        (void)es::AddEdgeAndUpdatePeerDesc(*rawGraph_, it->second, fromPort, toIt->second, toPort);
    }

    void ConnectInput(const es::EsTensorHolder& input, const std::string& to, int32_t toPort)
    {
        auto it = nodes_.find(to);
        if (it == nodes_.end()) {
            return;
        }
        (void)es::AddEdgeAndUpdatePeerDesc(*rawGraph_, *input.GetProducer(), kOutPort, it->second, toPort);
    }

    std::shared_ptr<Graph> Build(const std::vector<std::string>& outputNodes)
    {
        std::vector<es::EsTensorHolder> holders;
        for (const auto& outputNode : outputNodes) {
            auto it = nodes_.find(outputNode);
            if (it == nodes_.end()) {
                continue;
            }
            holders.push_back(builder_.GetCGraphBuilder()->GetTensorHolderFromNode(it->second, kOutPort));
        }
        geGraph_ = builder_.BuildAndReset(holders);
        if (geGraph_ != nullptr) {
            rawGraph_ = geGraph_.get();
        }
        return geGraph_;
    }

    es::EsTensorHolder CreateInput(const std::string& name, DataType dtype, Format format,
                                   const std::vector<int64_t>& dims)
    {
        return builder_.CreateInput(inputIdx_++, name.c_str(), dtype, format, dims);
    }

private:
    es::EsGraphBuilder builder_;
    Graph* rawGraph_ = nullptr;
    std::map<std::string, GNode> nodes_;
    int64_t inputIdx_ = 0;
    std::shared_ptr<Graph> geGraph_ = nullptr;
};

class TfTagNoConstFoldingPassTest : public testing::Test {
protected:
    static void RunTfTagPass(std::shared_ptr<Graph>& graph, ge::Status& res)
    {
        TfTagNoConstFoldingFusionPass pass;
        CustomPassContext context;
        context.SetPassName(ge::AscendString("TfTagNoConstFoldingFusionPass"));
        res = pass.Run(graph, context);
    }

    static bool IsTagged(const std::shared_ptr<Graph>& graph, const std::string& nodeName)
    {
        for (auto node : graph->GetAllNodes()) {
            ge::AscendString name;
            if (node.GetName(name) != ge::GRAPH_SUCCESS || name.GetString() == nullptr ||
                nodeName != name.GetString()) {
                continue;
            }
            bool value = false;
            return node.GetAttr(ge::AscendString(kTagAttr), value) == ge::GRAPH_SUCCESS && value;
        }
        return false;
    }

    static void SetDumpable(const std::shared_ptr<Graph>& graph, const std::string& nodeName)
    {
        for (auto node : graph->GetAllNodes()) {
            ge::AscendString name;
            if (node.GetName(name) == ge::GRAPH_SUCCESS && name.GetString() != nullptr &&
                nodeName == name.GetString()) {
                bool value = true;
                (void)node.SetAttr(ge::AscendString(kDumpAbleAttr), value);
                return;
            }
        }
    }

    // the quant chain head of the plain cube patterns: x -> quant and w -> weight
    static void BuildQuantChain(TfTagTestGraph& builder, es::EsTensorHolder& xInput, es::EsTensorHolder& wInput,
                                const std::string& weightType)
    {
        xInput = builder.CreateInput("x", DT_FLOAT, FORMAT_NCHW, {1, 4, 8, 8});
        wInput = builder.CreateInput("w", DT_FLOAT, FORMAT_HWCN, {4, 4, 1, 1});
        (void)builder.AddNode("quant", "AscendQuant", {{"x", true}});
        builder.AddNode("weight", weightType, {{"x", true}, {"offset", false}});
        builder.ConnectInput(xInput, "quant", kFmapPort);
        builder.ConnectInput(wInput, "weight", kFmapPort);
    }

    static std::shared_ptr<Graph> BuildCubeDequantChain(TfTagTestGraph& builder, const std::string& cubeType,
                                                        const std::string& weightType, bool withBiasAdd)
    {
        es::EsTensorHolder xInput;
        es::EsTensorHolder wInput;
        BuildQuantChain(builder, xInput, wInput, weightType);
        auto scaleInput = builder.CreateInput("deq_scale", DT_UINT64, FORMAT_ND, {1});
        auto biasInput = builder.CreateInput("bias", DT_FLOAT, FORMAT_ND, {4});
        builder.AddNode("cube", cubeType, {{"x", true}, {"filter", true}, {"bias", false}});
        builder.Connect("quant", kOutPort, "cube", kFmapPort);
        builder.Connect("weight", kOutPort, "cube", kFilterPort);
        builder.AddNode("dequant", "AscendDequant", {{"x", true}, {"deq_scale", true}});
        builder.ConnectInput(scaleInput, "dequant", kScalePort);
        if (withBiasAdd) {
            builder.AddNode("biasadd", "BiasAdd", {{"x", true}, {"bias", true}});
            builder.Connect("cube", kOutPort, "biasadd", kFmapPort);
            builder.ConnectInput(biasInput, "biasadd", kBiasPort);
            builder.Connect("biasadd", kOutPort, "dequant", kFmapPort);
        } else {
            builder.Connect("cube", kOutPort, "dequant", kFmapPort);
        }
        return builder.Build({"dequant"});
    }

    static std::shared_ptr<Graph> BuildPadCubeDequantChain(TfTagTestGraph& builder, const std::string& cubeType,
                                                           const std::string& weightType, bool withBiasAdd)
    {
        es::EsTensorHolder xInput;
        es::EsTensorHolder wInput;
        BuildQuantChain(builder, xInput, wInput, weightType);
        auto scaleInput = builder.CreateInput("deq_scale", DT_UINT64, FORMAT_ND, {1});
        auto biasInput = builder.CreateInput("bias", DT_FLOAT, FORMAT_ND, {4});
        auto paddingsInput = builder.CreateInput("paddings", DT_INT32, FORMAT_ND, {4, 2});
        builder.AddNode("pad", "Pad", {{"x", true}, {"paddings", true}});
        builder.Connect("quant", kOutPort, "pad", kFmapPort);
        builder.ConnectInput(paddingsInput, "pad", kFilterPort);
        builder.AddNode("cube", cubeType, {{"x", true}, {"filter", true}, {"bias", false}});
        builder.Connect("pad", kOutPort, "cube", kFmapPort);
        builder.Connect("weight", kOutPort, "cube", kFilterPort);
        builder.AddNode("dequant", "AscendDequant", {{"x", true}, {"deq_scale", true}});
        builder.ConnectInput(scaleInput, "dequant", kScalePort);
        if (withBiasAdd) {
            builder.AddNode("biasadd", "BiasAdd", {{"x", true}, {"bias", true}});
            builder.Connect("cube", kOutPort, "biasadd", kFmapPort);
            builder.ConnectInput(biasInput, "biasadd", kBiasPort);
            builder.Connect("biasadd", kOutPort, "dequant", kFmapPort);
        } else {
            builder.Connect("cube", kOutPort, "dequant", kFmapPort);
        }
        return builder.Build({"dequant"});
    }

    static std::shared_ptr<Graph> BuildSplitConvConcat(TfTagTestGraph& builder, bool withBiasAdd,
                                                       bool secondBranchWrong = false,
                                                       const std::string& cubeType = "Conv2D",
                                                       const std::string& trapMode = "none")
    {
        auto xInput = builder.CreateInput("x", DT_FLOAT, FORMAT_NCHW, {1, 8, 8, 8});
        auto w1Input = builder.CreateInput("w1", DT_FLOAT, FORMAT_HWCN, {4, 4, 1, 1});
        auto w2Input = builder.CreateInput("w2", DT_FLOAT, FORMAT_HWCN, {4, 4, 1, 1});
        auto scaleInput = builder.CreateInput("deq_scale", DT_UINT64, FORMAT_ND, {1});
        auto bias1Input = builder.CreateInput("bias1", DT_FLOAT, FORMAT_ND, {4});
        auto bias2Input = builder.CreateInput("bias2", DT_FLOAT, FORMAT_ND, {4});
        auto axisInput = builder.CreateInput("axis", DT_INT32, FORMAT_ND, {1});
        auto trapWeight = builder.CreateInput("trap_w", DT_INT8, FORMAT_HWCN, {4, 4, 4, 8});
        (void)builder.AddNode("quant", "AscendQuant", {{"x", true}});
        builder.ConnectInput(xInput, "quant", kFmapPort);
        (void)builder.AddNode("split", "Split", {{"x", true}}, kSplitOutNum);
        builder.Connect("quant", kOutPort, "split", kFmapPort);
        builder.AddNode("weight1", "AscendWeightQuant", {{"x", true}, {"offset", false}});
        builder.AddNode("weight2", "AscendWeightQuant", {{"x", true}, {"offset", false}});
        builder.ConnectInput(w1Input, "weight1", kFmapPort);
        builder.ConnectInput(w2Input, "weight2", kFmapPort);
        builder.AddNode("conv1", cubeType, {{"x", true}, {"filter", true}, {"bias", false}});
        builder.AddNode("conv2", cubeType, {{"x", true}, {"filter", true}, {"bias", false}});
        builder.Connect("split", 0, "conv1", kFmapPort);
        builder.Connect("split", 1, "conv2", kFmapPort);
        builder.Connect("weight1", kOutPort, "conv1", kFilterPort);
        builder.Connect("weight2", kOutPort, "conv2", kFilterPort);
        builder.AddNode("concat", "ConcatV2", {{"x1", true}, {"x2", true}, {"axis", false}});
        builder.ConnectInput(axisInput, "concat", kAxisPort);
        builder.AddNode("dequant", "AscendDequant", {{"x", true}, {"deq_scale", true}});
        builder.ConnectInput(scaleInput, "dequant", kScalePort);
        if (withBiasAdd) {
            builder.AddNode("biasadd1", "BiasAdd", {{"x", true}, {"bias", true}});
            builder.Connect("conv1", kOutPort, "biasadd1", kFmapPort);
            builder.ConnectInput(bias1Input, "biasadd1", kBiasPort);
            builder.Connect("biasadd1", kOutPort, "concat", 0);
        } else {
            builder.Connect("conv1", kOutPort, "concat", 0);
        }
        if (secondBranchWrong) {
            // the first out node of the second branch is not the BiasAdd
            builder.AddNode("relu2", "Relu", {{"x", true}});
            builder.Connect("conv2", kOutPort, "relu2", kFmapPort);
            builder.Connect("relu2", kOutPort, "concat", 1);
        } else if (withBiasAdd) {
            builder.AddNode("biasadd2", "BiasAdd", {{"x", true}, {"bias", true}});
            builder.Connect("conv2", kOutPort, "biasadd2", kFmapPort);
            builder.ConnectInput(bias2Input, "biasadd2", kBiasPort);
            builder.Connect("biasadd2", kOutPort, "concat", 1);
        } else {
            builder.Connect("conv2", kOutPort, "concat", 1);
        }
        if (trapMode == "few_inputs") {
            // an extra successor of the split with only one in node
            (void)builder.AddNode("trap_few_inputs", "AscendQuant", {{"x", true}});
            builder.Connect("split", 0, "trap_few_inputs", kFmapPort);
        } else if (trapMode == "no_outputs") {
            // an extra successor of the split with two in nodes but no out node
            builder.AddNode("trap_no_outputs", "Conv2D", {{"x", true}, {"filter", true}});
            builder.Connect("split", 1, "trap_no_outputs", kFmapPort);
            builder.ConnectInput(trapWeight, "trap_no_outputs", kFilterPort);
        }
        builder.Connect("concat", kOutPort, "dequant", kFmapPort);
        return builder.Build({"dequant"});
    }

    static std::shared_ptr<Graph> BuildConv2DBackpropInputChain(TfTagTestGraph& builder, bool withBiasAdd,
                                                                bool threeInputs = true,
                                                                const std::string& weightType = "AscendWeightQuant")
    {
        auto wInput = builder.CreateInput("w", DT_FLOAT, FORMAT_HWCN, {4, 4, 1, 1});
        auto sizeInput = builder.CreateInput("input_size", DT_INT32, FORMAT_ND, {4});
        auto scaleInput = builder.CreateInput("deq_scale", DT_UINT64, FORMAT_ND, {1});
        auto biasInput = builder.CreateInput("bias", DT_FLOAT, FORMAT_ND, {4});
        auto xInput = builder.CreateInput("x", DT_FLOAT, FORMAT_NCHW, {1, 4, 8, 8});
        (void)builder.AddNode("quant", "AscendQuant", {{"x", true}});
        builder.ConnectInput(xInput, "quant", kFmapPort);
        builder.AddNode("weight", weightType, {{"x", true}, {"offset", false}});
        builder.ConnectInput(wInput, "weight", kFmapPort);
        if (threeInputs) {
            // input_size@0, filter@1, out_backprop@2, equals the input layout read by the special case
            builder.AddNode("backprop", "Conv2DBackpropInput",
                            {{"input_size", true}, {"filter", true}, {"out_backprop", true}});
            builder.ConnectInput(sizeInput, "backprop", 0);
            builder.Connect("weight", kOutPort, "backprop", 1);
            builder.Connect("quant", kOutPort, "backprop", kOutBackpropPort);
        } else {
            builder.AddNode("backprop", "Conv2DBackpropInput", {{"filter", true}, {"out_backprop", true}});
            builder.Connect("weight", kOutPort, "backprop", 0);
            builder.Connect("quant", kOutPort, "backprop", 1);
        }
        builder.AddNode("dequant", "AscendDequant", {{"x", true}, {"deq_scale", true}});
        builder.ConnectInput(scaleInput, "dequant", kScalePort);
        if (withBiasAdd) {
            builder.AddNode("biasadd", "BiasAdd", {{"x", true}, {"bias", true}});
            builder.Connect("backprop", kOutPort, "biasadd", kFmapPort);
            builder.ConnectInput(biasInput, "biasadd", kBiasPort);
            builder.Connect("biasadd", kOutPort, "dequant", kFmapPort);
        } else {
            builder.Connect("backprop", kOutPort, "dequant", kFmapPort);
        }
        return builder.Build({"dequant"});
    }
};

// null graph returns FAILED
TEST_F(TfTagNoConstFoldingPassTest, NullGraphFailed)
{
    std::shared_ptr<Graph> graph = nullptr;
    ge::Status res = ge::GRAPH_SUCCESS;
    RunTfTagPass(graph, res);
    EXPECT_EQ(res, ge::GRAPH_FAILED);
}

// pattern0: quant + weightquant -> Conv2D -> BiasAdd -> dequant, the whole chain is tagged
TEST_F(TfTagNoConstFoldingPassTest, Pattern0ConvBiasAllTagged)
{
    TfTagTestGraph builder("p0_conv_bias");
    std::shared_ptr<Graph> graph = BuildCubeDequantChain(builder, "Conv2D", "AscendWeightQuant", true);
    ge::Status res = ge::GRAPH_FAILED;
    RunTfTagPass(graph, res);
    EXPECT_EQ(res, ge::GRAPH_SUCCESS);
    EXPECT_TRUE(IsTagged(graph, "quant"));
    EXPECT_TRUE(IsTagged(graph, "weight"));
    EXPECT_TRUE(IsTagged(graph, "cube"));
    EXPECT_TRUE(IsTagged(graph, "biasadd"));
    EXPECT_TRUE(IsTagged(graph, "dequant"));
}

// pattern1: without BiasAdd the cube output feeds the dequant directly
TEST_F(TfTagNoConstFoldingPassTest, Pattern1ConvNoBiasAllTagged)
{
    TfTagTestGraph builder("p1_conv_nobias");
    std::shared_ptr<Graph> graph = BuildCubeDequantChain(builder, "Conv2D", "AscendWeightQuant", false);
    ge::Status res = ge::GRAPH_FAILED;
    RunTfTagPass(graph, res);
    EXPECT_EQ(res, ge::GRAPH_SUCCESS);
    EXPECT_TRUE(IsTagged(graph, "quant"));
    EXPECT_TRUE(IsTagged(graph, "weight"));
    EXPECT_TRUE(IsTagged(graph, "cube"));
    EXPECT_TRUE(IsTagged(graph, "dequant"));
    EXPECT_FALSE(IsTagged(graph, "x"));
}

// the weight side also accepts the Sub type
TEST_F(TfTagNoConstFoldingPassTest, Pattern0SubWeightSideTagged)
{
    TfTagTestGraph builder("p0_sub_weight");
    std::shared_ptr<Graph> graph = BuildCubeDequantChain(builder, "Conv2D", "Sub", true);
    ge::Status res = ge::GRAPH_FAILED;
    RunTfTagPass(graph, res);
    EXPECT_EQ(res, ge::GRAPH_SUCCESS);
    EXPECT_TRUE(IsTagged(graph, "weight"));
    EXPECT_TRUE(IsTagged(graph, "quant"));
}

// pattern2: quant -> Pad -> cube -> BiasAdd -> dequant
TEST_F(TfTagNoConstFoldingPassTest, Pattern2PadBiasAllTagged)
{
    TfTagTestGraph builder("p2_pad_bias");
    std::shared_ptr<Graph> graph = BuildPadCubeDequantChain(builder, "Conv2D", "AscendWeightQuant", true);
    ge::Status res = ge::GRAPH_FAILED;
    RunTfTagPass(graph, res);
    EXPECT_EQ(res, ge::GRAPH_SUCCESS);
    EXPECT_TRUE(IsTagged(graph, "quant"));
    EXPECT_TRUE(IsTagged(graph, "pad"));
    EXPECT_TRUE(IsTagged(graph, "weight"));
    EXPECT_TRUE(IsTagged(graph, "cube"));
    EXPECT_TRUE(IsTagged(graph, "biasadd"));
    EXPECT_TRUE(IsTagged(graph, "dequant"));
}

// pattern3: quant -> Pad -> cube -> dequant
TEST_F(TfTagNoConstFoldingPassTest, Pattern3PadNoBiasAllTagged)
{
    TfTagTestGraph builder("p3_pad_nobias");
    std::shared_ptr<Graph> graph = BuildPadCubeDequantChain(builder, "Conv2D", "AscendWeightQuant", false);
    ge::Status res = ge::GRAPH_FAILED;
    RunTfTagPass(graph, res);
    EXPECT_EQ(res, ge::GRAPH_SUCCESS);
    EXPECT_TRUE(IsTagged(graph, "pad"));
    EXPECT_TRUE(IsTagged(graph, "cube"));
    EXPECT_TRUE(IsTagged(graph, "dequant"));
}

// pattern4: the split special case tags every conv branch of the split
TEST_F(TfTagNoConstFoldingPassTest, Pattern4SplitConvConcatBiasAllBranchTagged)
{
    TfTagTestGraph builder("p4_split_conv_concat");
    std::shared_ptr<Graph> graph = BuildSplitConvConcat(builder, true);
    ge::Status res = ge::GRAPH_FAILED;
    RunTfTagPass(graph, res);
    EXPECT_EQ(res, ge::GRAPH_SUCCESS);
    EXPECT_TRUE(IsTagged(graph, "quant"));
    EXPECT_TRUE(IsTagged(graph, "split"));
    EXPECT_TRUE(IsTagged(graph, "weight1"));
    EXPECT_TRUE(IsTagged(graph, "weight2"));
    EXPECT_TRUE(IsTagged(graph, "conv1"));
    EXPECT_TRUE(IsTagged(graph, "conv2"));
    EXPECT_TRUE(IsTagged(graph, "biasadd1"));
    EXPECT_TRUE(IsTagged(graph, "biasadd2"));
    EXPECT_TRUE(IsTagged(graph, "concat"));
    EXPECT_TRUE(IsTagged(graph, "dequant"));
}

// pattern5: without BiasAdd the conv output feeds the concat directly
TEST_F(TfTagNoConstFoldingPassTest, Pattern5SplitConvConcatNoBiasAllBranchTagged)
{
    TfTagTestGraph builder("p5_split_conv_concat_nobias");
    std::shared_ptr<Graph> graph = BuildSplitConvConcat(builder, false);
    ge::Status res = ge::GRAPH_FAILED;
    RunTfTagPass(graph, res);
    EXPECT_EQ(res, ge::GRAPH_SUCCESS);
    EXPECT_TRUE(IsTagged(graph, "conv1"));
    EXPECT_TRUE(IsTagged(graph, "conv2"));
    EXPECT_TRUE(IsTagged(graph, "weight1"));
    EXPECT_TRUE(IsTagged(graph, "weight2"));
    EXPECT_TRUE(IsTagged(graph, "concat"));
    EXPECT_TRUE(IsTagged(graph, "dequant"));
}

// pattern6: the Conv2DBackpropInput special case tags its weight and quant inputs
TEST_F(TfTagNoConstFoldingPassTest, Pattern6BackpropInputBiasTagged)
{
    TfTagTestGraph builder("p6_backprop_bias");
    std::shared_ptr<Graph> graph = BuildConv2DBackpropInputChain(builder, true);
    ge::Status res = ge::GRAPH_FAILED;
    RunTfTagPass(graph, res);
    EXPECT_EQ(res, ge::GRAPH_SUCCESS);
    EXPECT_TRUE(IsTagged(graph, "backprop"));
    EXPECT_TRUE(IsTagged(graph, "biasadd"));
    EXPECT_TRUE(IsTagged(graph, "dequant"));
    EXPECT_TRUE(IsTagged(graph, "weight"));
    EXPECT_TRUE(IsTagged(graph, "quant"));
}

// pattern7: Conv2DBackpropInput -> dequant
TEST_F(TfTagNoConstFoldingPassTest, Pattern7BackpropInputNoBiasTagged)
{
    TfTagTestGraph builder("p7_backprop_nobias");
    std::shared_ptr<Graph> graph = BuildConv2DBackpropInputChain(builder, false);
    ge::Status res = ge::GRAPH_FAILED;
    RunTfTagPass(graph, res);
    EXPECT_EQ(res, ge::GRAPH_SUCCESS);
    EXPECT_TRUE(IsTagged(graph, "backprop"));
    EXPECT_TRUE(IsTagged(graph, "dequant"));
    EXPECT_TRUE(IsTagged(graph, "weight"));
    EXPECT_TRUE(IsTagged(graph, "quant"));
}

// the Conv2DBackpropInput without three inputs only warns, its weight and quant are not tagged
TEST_F(TfTagNoConstFoldingPassTest, BackpropInputNotThreeInputsOnlyWarn)
{
    TfTagTestGraph builder("p6_backprop_two_inputs");
    std::shared_ptr<Graph> graph = BuildConv2DBackpropInputChain(builder, true, false);
    ge::Status res = ge::GRAPH_FAILED;
    RunTfTagPass(graph, res);
    EXPECT_EQ(res, ge::GRAPH_SUCCESS);
    EXPECT_TRUE(IsTagged(graph, "backprop"));
    EXPECT_TRUE(IsTagged(graph, "biasadd"));
    EXPECT_TRUE(IsTagged(graph, "dequant"));
    EXPECT_FALSE(IsTagged(graph, "weight"));
    EXPECT_FALSE(IsTagged(graph, "quant"));
}

// the Conv2DBackpropInput with the unmatched weight input type does not tag the inputs
TEST_F(TfTagNoConstFoldingPassTest, BackpropInputWrongWeightTypeNoInputTag)
{
    TfTagTestGraph builder("p6_backprop_wrong_weight");
    std::shared_ptr<Graph> graph = BuildConv2DBackpropInputChain(builder, true, true, "Conv2D");
    ge::Status res = ge::GRAPH_FAILED;
    RunTfTagPass(graph, res);
    EXPECT_EQ(res, ge::GRAPH_SUCCESS);
    EXPECT_TRUE(IsTagged(graph, "backprop"));
    EXPECT_TRUE(IsTagged(graph, "dequant"));
    EXPECT_FALSE(IsTagged(graph, "weight"));
    EXPECT_FALSE(IsTagged(graph, "quant"));
}

// the dumpable dequant never matches (the output role has no allow_dumpable)
TEST_F(TfTagNoConstFoldingPassTest, DumpableDequantNotMatched)
{
    TfTagTestGraph builder("p0_dumpable_dequant");
    std::shared_ptr<Graph> graph = BuildCubeDequantChain(builder, "Conv2D", "AscendWeightQuant", true);
    SetDumpable(graph, "dequant");
    ge::Status res = ge::GRAPH_SUCCESS;
    RunTfTagPass(graph, res);
    EXPECT_EQ(res, ge::GRAPH_NOT_CHANGED);
    EXPECT_FALSE(IsTagged(graph, "quant"));
    EXPECT_FALSE(IsTagged(graph, "cube"));
}

// the dumpable quant still matches, only the quant role tolerates the dumpable node
TEST_F(TfTagNoConstFoldingPassTest, DumpableQuantStillMatched)
{
    TfTagTestGraph builder("p0_dumpable_quant");
    std::shared_ptr<Graph> graph = BuildCubeDequantChain(builder, "Conv2D", "AscendWeightQuant", true);
    SetDumpable(graph, "quant");
    ge::Status res = ge::GRAPH_FAILED;
    RunTfTagPass(graph, res);
    EXPECT_EQ(res, ge::GRAPH_SUCCESS);
    EXPECT_TRUE(IsTagged(graph, "quant"));
    EXPECT_TRUE(IsTagged(graph, "cube"));
    EXPECT_TRUE(IsTagged(graph, "dequant"));
}

// the dumpable weight quant node is rejected by the weight_quant role
TEST_F(TfTagNoConstFoldingPassTest, DumpableWeightQuantRejected)
{
    TfTagTestGraph builder("p0_dumpable_weight");
    std::shared_ptr<Graph> graph = BuildCubeDequantChain(builder, "Conv2D", "AscendWeightQuant", true);
    SetDumpable(graph, "weight");
    ge::Status res = ge::GRAPH_SUCCESS;
    RunTfTagPass(graph, res);
    EXPECT_EQ(res, ge::GRAPH_NOT_CHANGED);
    EXPECT_FALSE(IsTagged(graph, "quant"));
    EXPECT_FALSE(IsTagged(graph, "cube"));
}

// the cube input without the AscendQuant producer does not match the plain cube patterns
TEST_F(TfTagNoConstFoldingPassTest, CubeWithoutQuantInputNotMatched)
{
    TfTagTestGraph builder("p1_no_quant_input");
    auto xInput = builder.CreateInput("x", DT_FLOAT, FORMAT_NCHW, {1, 4, 8, 8});
    auto wInput = builder.CreateInput("w", DT_FLOAT, FORMAT_HWCN, {4, 4, 1, 1});
    auto scaleInput = builder.CreateInput("deq_scale", DT_UINT64, FORMAT_ND, {1});
    (void)builder.AddNode("weight", "AscendWeightQuant", {{"x", true}, {"offset", false}});
    builder.ConnectInput(wInput, "weight", kFmapPort);
    builder.AddNode("cube", "Conv2D", {{"x", true}, {"filter", true}, {"bias", false}});
    builder.ConnectInput(xInput, "cube", kFmapPort);
    builder.Connect("weight", kOutPort, "cube", kFilterPort);
    builder.AddNode("dequant", "AscendDequant", {{"x", true}, {"deq_scale", true}});
    builder.Connect("cube", kOutPort, "dequant", kFmapPort);
    builder.ConnectInput(scaleInput, "dequant", kScalePort);
    std::shared_ptr<Graph> graph = builder.Build({"dequant"});
    ge::Status res = ge::GRAPH_SUCCESS;
    RunTfTagPass(graph, res);
    EXPECT_EQ(res, ge::GRAPH_NOT_CHANGED);
    EXPECT_FALSE(IsTagged(graph, "cube"));
}

// the dequant whose input is out of every pattern is not matched
TEST_F(TfTagNoConstFoldingPassTest, DequantBehindReluNotMatched)
{
    TfTagTestGraph builder("p0_relu_middle");
    auto xInput = builder.CreateInput("x", DT_FLOAT, FORMAT_NCHW, {1, 4, 8, 8});
    auto scaleInput = builder.CreateInput("deq_scale", DT_UINT64, FORMAT_ND, {1});
    (void)builder.AddNode("relu", "Relu", {{"x", true}});
    builder.ConnectInput(xInput, "relu", kFmapPort);
    builder.AddNode("dequant", "AscendDequant", {{"x", true}, {"deq_scale", true}});
    builder.Connect("relu", kOutPort, "dequant", kFmapPort);
    builder.ConnectInput(scaleInput, "dequant", kScalePort);
    std::shared_ptr<Graph> graph = builder.Build({"dequant"});
    ge::Status res = ge::GRAPH_SUCCESS;
    RunTfTagPass(graph, res);
    EXPECT_EQ(res, ge::GRAPH_NOT_CHANGED);
    EXPECT_FALSE(IsTagged(graph, "relu"));
    EXPECT_FALSE(IsTagged(graph, "dequant"));
}

// the cube types outside the split pattern list do not match the pattern4/5
TEST_F(TfTagNoConstFoldingPassTest, SplitWithDepthwiseCubeNotMatched)
{
    TfTagTestGraph builder("p4_depthwise_cube");
    std::shared_ptr<Graph> graph = BuildSplitConvConcat(builder, true, false, "DepthwiseConv2D");
    ge::Status res = ge::GRAPH_SUCCESS;
    RunTfTagPass(graph, res);
    EXPECT_EQ(res, ge::GRAPH_NOT_CHANGED);
    EXPECT_FALSE(IsTagged(graph, "split"));
    EXPECT_FALSE(IsTagged(graph, "conv1"));
}

// the MatMulV2 / Conv3D / DepthwiseConv2D / Deconvolution cubes of the pattern0/1
TEST_F(TfTagNoConstFoldingPassTest, MatMulV2CubeTagged)
{
    TfTagTestGraph builder("p1_matmul");
    std::shared_ptr<Graph> graph = BuildCubeDequantChain(builder, "MatMulV2", "AscendWeightQuant", false);
    ge::Status res = ge::GRAPH_FAILED;
    RunTfTagPass(graph, res);
    EXPECT_EQ(res, ge::GRAPH_SUCCESS);
    EXPECT_TRUE(IsTagged(graph, "cube"));
    EXPECT_TRUE(IsTagged(graph, "quant"));
}

TEST_F(TfTagNoConstFoldingPassTest, Conv3DCubeTagged)
{
    TfTagTestGraph builder("p1_conv3d");
    std::shared_ptr<Graph> graph = BuildCubeDequantChain(builder, "Conv3D", "AscendWeightQuant", false);
    ge::Status res = ge::GRAPH_FAILED;
    RunTfTagPass(graph, res);
    EXPECT_EQ(res, ge::GRAPH_SUCCESS);
    EXPECT_TRUE(IsTagged(graph, "cube"));
}

TEST_F(TfTagNoConstFoldingPassTest, DepthwiseConv2DCubeTagged)
{
    TfTagTestGraph builder("p1_depthwise");
    std::shared_ptr<Graph> graph = BuildCubeDequantChain(builder, "DepthwiseConv2D", "AscendWeightQuant", false);
    ge::Status res = ge::GRAPH_FAILED;
    RunTfTagPass(graph, res);
    EXPECT_EQ(res, ge::GRAPH_SUCCESS);
    EXPECT_TRUE(IsTagged(graph, "cube"));
}

TEST_F(TfTagNoConstFoldingPassTest, DeconvolutionCubeTagged)
{
    TfTagTestGraph builder("p1_deconv");
    std::shared_ptr<Graph> graph = BuildCubeDequantChain(builder, "Deconvolution", "AscendWeightQuant", false);
    ge::Status res = ge::GRAPH_FAILED;
    RunTfTagPass(graph, res);
    EXPECT_EQ(res, ge::GRAPH_SUCCESS);
    EXPECT_TRUE(IsTagged(graph, "cube"));
}

// the first out node of the split branch is not the BiasAdd
TEST_F(TfTagNoConstFoldingPassTest, SplitBranchNotBiasAddFailed)
{
    TfTagTestGraph builder("p4_wrong_branch");
    std::shared_ptr<Graph> graph = BuildSplitConvConcat(builder, true, true);
    ge::Status res = ge::GRAPH_SUCCESS;
    RunTfTagPass(graph, res);
    EXPECT_EQ(res, ge::GRAPH_FAILED);
    // the first branch is tagged before the second branch fails
    EXPECT_TRUE(IsTagged(graph, "conv1"));
    EXPECT_TRUE(IsTagged(graph, "weight1"));
    EXPECT_TRUE(IsTagged(graph, "biasadd1"));
}

// the split successor without enough in nodes returns FAILED
TEST_F(TfTagNoConstFoldingPassTest, SplitBranchNotEnoughInNodesFailed)
{
    TfTagTestGraph builder("p3_few_in_nodes");
    std::shared_ptr<Graph> graph = BuildSplitConvConcat(builder, true, false, "Conv2D", "few_inputs");
    ge::Status res = ge::GRAPH_SUCCESS;
    RunTfTagPass(graph, res);
    EXPECT_EQ(res, ge::GRAPH_FAILED);
}

// the split successor without any out node returns FAILED
TEST_F(TfTagNoConstFoldingPassTest, SplitBranchNoOutNodesFailed)
{
    TfTagTestGraph builder("p3_no_out_nodes");
    std::shared_ptr<Graph> graph = BuildSplitConvConcat(builder, true, false, "Conv2D", "no_outputs");
    ge::Status res = ge::GRAPH_SUCCESS;
    RunTfTagPass(graph, res);
    EXPECT_EQ(res, ge::GRAPH_FAILED);
}

// the pass is reentrant: running twice keeps every tag idempotent
TEST_F(TfTagNoConstFoldingPassTest, ReentrantRunIdempotent)
{
    TfTagTestGraph builder("p0_reentrant");
    std::shared_ptr<Graph> graph = BuildCubeDequantChain(builder, "Conv2D", "AscendWeightQuant", true);
    ge::Status res = ge::GRAPH_FAILED;
    RunTfTagPass(graph, res);
    EXPECT_EQ(res, ge::GRAPH_SUCCESS);
    ge::Status resSecond = ge::GRAPH_FAILED;
    RunTfTagPass(graph, resSecond);
    EXPECT_EQ(resSecond, ge::GRAPH_SUCCESS);
    EXPECT_TRUE(IsTagged(graph, "quant"));
    EXPECT_TRUE(IsTagged(graph, "cube"));
    EXPECT_TRUE(IsTagged(graph, "dequant"));
}
} // namespace
