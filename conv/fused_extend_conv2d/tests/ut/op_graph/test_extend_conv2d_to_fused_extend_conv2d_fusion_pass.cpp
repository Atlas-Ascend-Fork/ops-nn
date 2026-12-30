/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstring>
#include <nlohmann/json.hpp>
#include <sstream>
#include <string>
#include <vector>

#include "../../../../common/tests/ut/op_graph/test_conv_fusion_pass_framework.h"
#include "../../../op_graph/fusion_pass/extend_conv2d_to_fused_extend_conv2d_fusion_pass.h"
// OpSelectFormat entry and helpers have internal linkage; include the source to drive the real JSON generation.
#include "../../../op_graph/fused_extend_conv2d_op_graph.cpp"

#include "version/ge-compiler_version.h"
#if GE_COMPILER_VERSION_NUM >= 90100000U

using namespace ge;
using namespace es;
using namespace fe;
using namespace Ops;
using namespace Ops::NN;
using namespace Ops::NN::Conv;
using namespace Ops::NN::Conv::ExtendConv2DToFusedExtendConv2D_Fusion;
using namespace test_conv_fusion_framework;

namespace {
// Test data uses literal tensor shapes, ports and attributes throughout.
// NOLINTBEGIN(readability-magic-numbers)
const std::vector<int64_t> kFeatureShape = {1, 16, 16, 16};
const std::vector<int64_t> kFilterShape = {16, 16, 3, 3};
const std::vector<int64_t> kStrides = {1, 1, 1, 1};
const std::vector<int64_t> kPads = {0, 0, 0, 0};
const std::vector<int64_t> kDilations = {1, 1, 1, 1};
constexpr float kTailScale = 0.25f;
constexpr float kTailOffset = -1.5f;

class TestableFusedExtendConv2DPass : public ExtendConv2DToFusedExtendConv2DFusionPass {
protected:
    // The graph UT builds the replacement node explicitly; production keeps the OperatorFactory availability guard.
    bool IsFusedOpAvailable() const override { return true; }
};

NodeConfig MakeUnaryConfig(const std::string& name, const std::string& opType)
{
    NodeConfig cfg;
    cfg.name = name;
    cfg.opType = opType;
    cfg.inputDefs = {{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}};
    cfg.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    cfg.AddInput(DT_FLOAT16, FORMAT_NCHW, kFeatureShape, name + "_x");
    cfg.AddOutput(DT_FLOAT16, FORMAT_NCHW, kFeatureShape, name + "_y");
    return cfg;
}

NodeConfig MakeBinaryConfig(const std::string& name, const std::string& opType)
{
    NodeConfig cfg;
    cfg.name = name;
    cfg.opType = opType;
    cfg.inputDefs = {{"x1", CompliantNodeBuilder::kEsIrInputRequired, ""},
                     {"x2", CompliantNodeBuilder::kEsIrInputRequired, ""}};
    cfg.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    cfg.AddInput(DT_FLOAT16, FORMAT_NCHW, kFeatureShape, name + "_x1");
    cfg.AddInput(DT_FLOAT16, FORMAT_NCHW, kFeatureShape, name + "_x2");
    cfg.AddOutput(DT_FLOAT16, FORMAT_NCHW, kFeatureShape, name + "_y");
    return cfg;
}

Conv2DV2Config MakeConv2DV2Config(const std::string& name, int64_t groups = 1,
                                  const std::vector<int64_t>& featureShape = kFeatureShape)
{
    Conv2DV2Config cfg = Conv2DV2Config::Basic(name, DT_FLOAT16, DT_FLOAT16, FORMAT_NCHW, featureShape, kFilterShape,
                                               featureShape);
    cfg.SetAttr("strides", kStrides).SetAttr("pads", kPads).SetAttr("dilations", kDilations);
    cfg.SetAttr("groups", groups).SetAttr("data_format", std::string("NCHW"));
    cfg.SetAttr("pad_mode", std::string("SPECIFIC")).SetAttr("offset_x", int64_t{0});
    cfg.SetAttr("enable_hf32", false);
    return cfg;
}

ExtendConv2DConfig MakeExtendConv2DConfig(const std::string& name)
{
    ExtendConv2DConfig cfg = ExtendConv2DConfig::Basic(name, DT_FLOAT16, DT_FLOAT16, FORMAT_NCHW, kFeatureShape,
                                                       kFilterShape, kFeatureShape);
    cfg.SetAttr("strides", kStrides).SetAttr("pads", kPads).SetAttr("dilations", kDilations);
    cfg.SetAttr("groups", int64_t{1}).SetAttr("data_format", std::string("NCHW"));
    cfg.SetAttr("pad_mode", std::string("SPECIFIC")).SetAttr("offset_x", int64_t{0});
    cfg.SetAttr("enable_hf32", false).SetAttr("round_mode", std::string("rint"));
    return cfg;
}

// Add an optional head input descriptor at its legacy slot; the actual edge is connected from a Data node.
void AddLegacyHeadInput(ExtendConv2DConfig& cfg, int32_t slot, DataType dtype, const std::vector<int64_t>& shape,
                        const std::string& name)
{
    TensorInfo info(dtype, FORMAT_ND, shape, name);
    info.SetSlot(slot);
    cfg.AddInput(info);
}

AscendQuantConfig MakeQuantConfig(float scale, float offset)
{
    AscendQuantConfig cfg = AscendQuantConfig::Basic("quant", DT_FLOAT16, FORMAT_NCHW, kFeatureShape);
    cfg.SetAttr("scale", scale).SetAttr("offset", offset);
    return cfg;
}

// The logical filter is still NCHW; only its storage format is FRACTAL_Z, as on a real conv head.
void SetFractalZFilter(TestGraph& builder, const std::string& convName,
                       const std::vector<int64_t>& filterShape = kFilterShape, const Format originFormat = FORMAT_NCHW)
{
    GNode conv = builder.GetNode(convName);
    TensorDesc filterDesc;
    ASSERT_EQ(conv.GetInputDesc(CONV_INPUT_FILTER, filterDesc), GRAPH_SUCCESS);
    filterDesc.SetFormat(FORMAT_FRACTAL_Z);
    filterDesc.SetOriginFormat(originFormat);
    filterDesc.SetOriginShape(Shape(filterShape));
    filterDesc.SetShape(Shape(filterShape));
    ASSERT_EQ(conv.UpdateInputDesc(CONV_INPUT_FILTER, filterDesc), GRAPH_SUCCESS);
}

Status RunFusedPass(GraphPtr& graph)
{
    CustomPassContext passContext;
    passContext.SetPassName(FUSION_NAME.c_str());
    TestableFusedExtendConv2DPass pass;
    return pass.Run(graph, passContext);
}

std::string GetStringAttr(GNode& node, const char* key)
{
    AscendString value;
    if (node.GetAttr(AscendString(key), value) != GRAPH_SUCCESS) {
        ADD_FAILURE() << "missing attr " << key;
        return {};
    }
    const char* text = value.GetString();
    if (text == nullptr) {
        ADD_FAILURE() << "null attr value " << key;
        return {};
    }
    return text;
}

int64_t GetIntAttr(GNode& node, const char* key)
{
    int64_t value = -999;
    if (node.GetAttr(AscendString(key), value) != GRAPH_SUCCESS) {
        ADD_FAILURE() << "missing int attr " << key;
    }
    return value;
}

bool GetBoolAttr(GNode& node, const char* key)
{
    bool value = false;
    if (node.GetAttr(AscendString(key), value) != GRAPH_SUCCESS) {
        ADD_FAILURE() << "missing bool attr " << key;
    }
    return value;
}

std::string GetNodeType(const GNode& node)
{
    AscendString type;
    if (node.GetType(type) != GRAPH_SUCCESS || type.GetString() == nullptr) {
        return {};
    }
    return type.GetString();
}

std::string GetNodeName(const GNode& node)
{
    AscendString name;
    if (node.GetName(name) != GRAPH_SUCCESS || name.GetString() == nullptr) {
        return {};
    }
    return name.GetString();
}

void ExpectNoInput(GNode& node, int32_t port)
{
    EXPECT_EQ(node.GetInDataNodesAndPortIndexs(port).first, nullptr) << "port " << port;
}

void ExpectProducingData(GNode& fused, int32_t port, const std::string& producerName, const DataType dtype,
                         const Format format)
{
    auto peer = fused.GetInDataNodesAndPortIndexs(port);
    ASSERT_NE(peer.first, nullptr) << "port " << port;
    EXPECT_EQ(GetNodeType(*peer.first), "Data");
    EXPECT_EQ(GetNodeName(*peer.first), producerName);
    EXPECT_EQ(peer.second, 0);
    TensorDesc desc;
    ASSERT_EQ(fused.GetInputDesc(static_cast<uint32_t>(port), desc), GRAPH_SUCCESS);
    EXPECT_EQ(desc.GetDataType(), dtype);
    EXPECT_EQ(desc.GetFormat(), format);
}

void ExpectScalarConstInput(GNode& fused, int32_t port, float expectedValue)
{
    auto peer = fused.GetInDataNodesAndPortIndexs(port);
    ASSERT_NE(peer.first, nullptr) << "port " << port;
    EXPECT_EQ(GetNodeType(*peer.first), "Const");
    EXPECT_EQ(peer.second, 0);
    TensorDesc desc;
    ASSERT_EQ(fused.GetInputDesc(static_cast<uint32_t>(port), desc), GRAPH_SUCCESS);
    EXPECT_EQ(desc.GetDataType(), DT_FLOAT);
    EXPECT_EQ(desc.GetFormat(), FORMAT_ND);
    EXPECT_EQ(desc.GetOriginFormat(), FORMAT_ND);
    EXPECT_EQ(desc.GetShape().GetDims(), std::vector<int64_t>({1}));
    ge::Tensor tensor;
    ASSERT_EQ(fused.GetInputConstData(port, tensor), GRAPH_SUCCESS);
    ASSERT_NE(tensor.GetData(), nullptr);
    ASSERT_GE(tensor.GetSize(), sizeof(float));
    float actual = 0.0f;
    (void)std::memcpy(&actual, tensor.GetData(), sizeof(float));
    EXPECT_FLOAT_EQ(actual, expectedValue);
}

struct TailOptions {
    // Silu is folded into the ExtendConv2D head act_type by the preceding post pass; this pass inherits it.
    bool withSilu = false;
    bool withAdd = true;
    bool withRelu = false;
    bool withQuant = false;
    bool dualByAbsConsumer = false;
    bool dualByDirectOutput = false;
};

GraphPtr BuildConvTailGraph(const std::string& name, const TailOptions& options, bool ascend5162 = true,
                            int64_t groups = 1, const std::vector<int64_t>& featureShape = kFeatureShape)
{
    TestGraph builder(name);
    if (ascend5162) {
        builder.SetSocDav5162();
    } else {
        builder.SetSocDav3510();
    }
    if (options.withSilu) {
        ExtendConv2DConfig convCfg = MakeExtendConv2DConfig("conv");
        convCfg.SetAttr("act_type", std::string("silu"));
        builder.AddNode(convCfg, {0, 1});
    } else {
        builder.AddNode(MakeConv2DV2Config("conv", groups, featureShape), {0, 1});
    }
    std::string tail = "conv";
    if (options.withAdd) {
        builder.AddAdd(AddConfig::Basic("add", DT_FLOAT16, FORMAT_NCHW, featureShape), false);
        builder.AddData(DataConfig::Basic("operand", DT_FLOAT16, FORMAT_NCHW, featureShape), true);
        builder.Connect("conv", 0, "add", 0);
        builder.Connect("operand", 0, "add", 1);
        tail = "add";
    }
    if (options.withAdd && options.withRelu) {
        builder.AddRelu(ReluConfig::Basic("relu", DT_FLOAT16, FORMAT_NCHW, featureShape), false);
        builder.Connect("add", 0, "relu", 0);
        tail = "relu";
    }
    if (options.withQuant) {
        builder.AddAscendQuant(MakeQuantConfig(kTailScale, kTailOffset), false);
        builder.Connect(tail, 0, "quant", 0);
    }
    if (options.dualByAbsConsumer) {
        builder.AddNode(MakeUnaryConfig("abs", "Abs"));
        builder.Connect(tail, 0, "abs", 0);
        builder.SetOutput("abs");
    } else if (options.dualByDirectOutput || !options.withQuant) {
        // Without quant the fp16 tail is the only output. dualByDirectOutput exposes both the fp16 tail and quant.
        builder.SetOutput(tail);
    }
    if (options.withQuant) {
        builder.SetOutput("quant");
    }
    GraphPtr graph = builder.Build();
    SetFractalZFilter(builder, "conv");
    return graph;
}

GNode FindFusedNode(GraphPtr& graph)
{
    GNode fused;
    EXPECT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "FusedExtendConv2D", fused));
    return fused;
}

void ExpectHeadXFilter(GNode& fused)
{
    auto xPeer = fused.GetInDataNodesAndPortIndexs(FUSED_INPUT_X);
    auto filterPeer = fused.GetInDataNodesAndPortIndexs(FUSED_INPUT_FILTER);
    ASSERT_NE(xPeer.first, nullptr);
    ASSERT_NE(filterPeer.first, nullptr);
    EXPECT_EQ(GetNodeType(*xPeer.first), "Data");
    EXPECT_EQ(GetNodeType(*filterPeer.first), "Data");
    EXPECT_EQ(xPeer.second, 0);
    EXPECT_EQ(filterPeer.second, 0);
}
} // namespace

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, reject_fp16_unquantized_add_only)
{
    TailOptions options;
    GraphPtr graph = BuildConvTailGraph("v2_add_only", options);
    // FP16 non-quantized Conv + Add has neither scale_deq nor tail AscendQuant requantization. It is not supported
    // yet and must stay unfused.
    EXPECT_EQ(RunFusedPass(graph), GRAPH_NOT_CHANGED);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "FusedExtendConv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2DV2"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Add"));
    // The unrelated addend and its data input stay in the graph.
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Data"));
}

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, non_quant_conv_without_input4_or_input5_anchor_is_rejected_safely)
{
    // Conv2DV2 only declares x / filter / bias / offset_w. A non-quant head therefore has fewer than five inputs
    // and no anchor at input 4 (its legacy scale0 slot). The pass must not query that missing original anchor or
    // treat the absent relu_weight / relu_value tensors as fused inputs. It then rejects the unsupported
    // non-quantized scene without throwing.
    TestGraph builder("v2_non_quant_conv_without_input4_anchor");
    builder.SetSocDav5162();
    builder.AddNode(MakeConv2DV2Config("conv"), {0, 1});
    builder.AddAdd(AddConfig::Basic("add", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), false);
    builder.AddData(DataConfig::Basic("operand", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), true);
    builder.Connect("conv", 0, "add", 0);
    builder.Connect("operand", 0, "add", 1);
    builder.AddRelu(ReluConfig::Basic("relu", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), false);
    builder.Connect("add", 0, "relu", 0);
    builder.SetOutput("relu");
    GraphPtr graph = builder.Build();
    SetFractalZFilter(builder, "conv");

    GNode originalConv = builder.GetNode("conv");
    ASSERT_LE(originalConv.GetInputsSize(), 4U);
    EXPECT_EQ(originalConv.GetInDataNodesAndPortIndexs(CONV_INPUT_SCALE0).first, nullptr);
    EXPECT_EQ(originalConv.GetInDataNodesAndPortIndexs(CONV_INPUT_RELU_WEIGHT0).first, nullptr);
    EXPECT_NO_THROW({ EXPECT_EQ(RunFusedPass(graph), GRAPH_NOT_CHANGED); });
    EXPECT_FALSE(GraphChecker::HasNode(graph, "FusedExtendConv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2DV2"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Add"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Relu"));
}

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, silu_add_relu_quant_dual_output_with_const_scale_offset)
{
    TailOptions options;
    options.withSilu = true;
    options.withRelu = true;
    options.withQuant = true;
    options.dualByAbsConsumer = true;
    GraphPtr graph = BuildConvTailGraph("v2_silu_add_relu_quant_dual", options);
    ASSERT_EQ(RunFusedPass(graph), SUCCESS);

    EXPECT_EQ(GraphChecker::CountNodes(graph, "FusedExtendConv2D"), 1);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "Conv2DV2"));
    EXPECT_FALSE(GraphChecker::HasNode(graph, "Sigmoid"));
    EXPECT_FALSE(GraphChecker::HasNode(graph, "Mul"));
    EXPECT_FALSE(GraphChecker::HasNode(graph, "Add"));
    EXPECT_FALSE(GraphChecker::HasNode(graph, "Relu"));
    EXPECT_FALSE(GraphChecker::HasNode(graph, "AscendQuant"));
    // The unrelated fp16 consumer and the external addend stay in the graph.
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Abs"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Data"));

    GNode fused = FindFusedNode(graph);
    EXPECT_EQ(GetStringAttr(fused, "fuse_type"), "add_relu");
    EXPECT_EQ(GetStringAttr(fused, "act_type"), "silu");
    EXPECT_TRUE(GetBoolAttr(fused, "dual_output"));
    EXPECT_EQ(GetIntAttr(fused, "y_dtype"), static_cast<int64_t>(DT_FLOAT16));
    EXPECT_EQ(GetIntAttr(fused, "y_req_dtype"), static_cast<int64_t>(DT_INT8));

    ExpectHeadXFilter(fused);
    ExpectProducingData(fused, FUSED_INPUT_X2, "operand", DT_FLOAT16, FORMAT_ND);
    // Plain Relu carries no weight parameters: the new weight / value inputs stay empty.
    ExpectNoInput(fused, FUSED_INPUT_RELU_WEIGHT);
    ExpectNoInput(fused, FUSED_INPUT_RELU_VALUE);
    ExpectNoInput(fused, FUSED_INPUT_DEQ_SCALE);
    // Tail AscendQuant float attrs are materialized as DT_FLOAT [1] ND const tensor inputs.
    ExpectScalarConstInput(fused, FUSED_INPUT_REQ_SCALE, kTailScale);
    ExpectScalarConstInput(fused, FUSED_INPUT_REQ_OFFSET, kTailOffset);

    TensorDesc yDesc;
    TensorDesc reqYDesc;
    ASSERT_EQ(fused.GetOutputDesc(FUSED_OUTPUT_Y, yDesc), GRAPH_SUCCESS);
    ASSERT_EQ(fused.GetOutputDesc(FUSED_OUTPUT_REQ_Y, reqYDesc), GRAPH_SUCCESS);
    EXPECT_EQ(yDesc.GetDataType(), DT_FLOAT16);
    EXPECT_EQ(reqYDesc.GetDataType(), DT_INT8);

    GNode absNode;
    ASSERT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "Abs", absNode));
    auto absInput = absNode.GetInDataNodesAndPortIndexs(0);
    ASSERT_NE(absInput.first, nullptr);
    EXPECT_EQ(GetNodeType(*absInput.first), "FusedExtendConv2D");
    EXPECT_EQ(absInput.second, FUSED_OUTPUT_Y);
}

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, add_relu_quant_dual_output_with_direct_graph_outputs)
{
    TailOptions options;
    options.withRelu = true;
    options.withQuant = true;
    options.dualByDirectOutput = true;
    GraphPtr graph = BuildConvTailGraph("v2_add_relu_quant_direct_outputs", options);
    ASSERT_EQ(RunFusedPass(graph), SUCCESS);

    EXPECT_EQ(GraphChecker::CountNodes(graph, "FusedExtendConv2D"), 1);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "Relu"));
    EXPECT_FALSE(GraphChecker::HasNode(graph, "AscendQuant"));
    GNode fused = FindFusedNode(graph);
    EXPECT_EQ(GetStringAttr(fused, "fuse_type"), "add_relu");
    EXPECT_EQ(GetStringAttr(fused, "act_type"), "none");
    EXPECT_TRUE(GetBoolAttr(fused, "dual_output"));
    EXPECT_EQ(GetIntAttr(fused, "y_dtype"), static_cast<int64_t>(DT_FLOAT16));
    EXPECT_EQ(GetIntAttr(fused, "y_req_dtype"), static_cast<int64_t>(DT_INT8));
    ExpectScalarConstInput(fused, FUSED_INPUT_REQ_SCALE, kTailScale);
    ExpectScalarConstInput(fused, FUSED_INPUT_REQ_OFFSET, kTailOffset);
    TensorDesc yDesc;
    TensorDesc reqYDesc;
    ASSERT_EQ(fused.GetOutputDesc(FUSED_OUTPUT_Y, yDesc), GRAPH_SUCCESS);
    ASSERT_EQ(fused.GetOutputDesc(FUSED_OUTPUT_REQ_Y, reqYDesc), GRAPH_SUCCESS);
    EXPECT_EQ(yDesc.GetDataType(), DT_FLOAT16);
    EXPECT_EQ(reqYDesc.GetDataType(), DT_INT8);
}

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, reject_fp16_unquantized_add_relu)
{
    TailOptions options;
    options.withRelu = true;
    GraphPtr graph = BuildConvTailGraph("v2_add_relu", options);
    EXPECT_EQ(RunFusedPass(graph), GRAPH_NOT_CHANGED);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "FusedExtendConv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2DV2"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Add"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Relu"));
}

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, add_quant_single_int8_output)
{
    TailOptions options;
    options.withQuant = true;
    GraphPtr graph = BuildConvTailGraph("v2_add_quant_single", options);
    ASSERT_EQ(RunFusedPass(graph), SUCCESS);

    EXPECT_EQ(GraphChecker::CountNodes(graph, "FusedExtendConv2D"), 1);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "Add"));
    EXPECT_FALSE(GraphChecker::HasNode(graph, "AscendQuant"));
    GNode fused = FindFusedNode(graph);
    EXPECT_EQ(GetStringAttr(fused, "fuse_type"), "add");
    EXPECT_EQ(GetStringAttr(fused, "act_type"), "none");
    EXPECT_FALSE(GetBoolAttr(fused, "dual_output"));
    EXPECT_EQ(GetIntAttr(fused, "y_dtype"), static_cast<int64_t>(DT_INT8));
    EXPECT_EQ(GetIntAttr(fused, "y_req_dtype"), static_cast<int64_t>(DT_INT8));
    ExpectNoInput(fused, FUSED_INPUT_RELU_WEIGHT);
    ExpectNoInput(fused, FUSED_INPUT_RELU_VALUE);
    ExpectScalarConstInput(fused, FUSED_INPUT_REQ_SCALE, kTailScale);
    ExpectScalarConstInput(fused, FUSED_INPUT_REQ_OFFSET, kTailOffset);
    TensorDesc yDesc;
    TensorDesc reqYDesc;
    ASSERT_EQ(fused.GetOutputDesc(FUSED_OUTPUT_Y, yDesc), GRAPH_SUCCESS);
    ASSERT_EQ(fused.GetOutputDesc(FUSED_OUTPUT_REQ_Y, reqYDesc), GRAPH_SUCCESS);
    EXPECT_EQ(yDesc.GetDataType(), DT_INT8);
    EXPECT_EQ(reqYDesc.GetDataType(), DT_INT8);
}

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, silu_add_quant_single_int8_output)
{
    TailOptions options;
    options.withSilu = true;
    options.withQuant = true;
    GraphPtr graph = BuildConvTailGraph("v2_silu_add_quant_single", options);
    ASSERT_EQ(RunFusedPass(graph), SUCCESS);

    GNode fused = FindFusedNode(graph);
    EXPECT_EQ(GetStringAttr(fused, "fuse_type"), "add");
    EXPECT_EQ(GetStringAttr(fused, "act_type"), "silu");
    EXPECT_FALSE(GetBoolAttr(fused, "dual_output"));
    EXPECT_EQ(GetIntAttr(fused, "y_dtype"), static_cast<int64_t>(DT_INT8));
    EXPECT_EQ(GetIntAttr(fused, "y_req_dtype"), static_cast<int64_t>(DT_INT8));
    ExpectScalarConstInput(fused, FUSED_INPUT_REQ_SCALE, kTailScale);
    ExpectScalarConstInput(fused, FUSED_INPUT_REQ_OFFSET, kTailOffset);
}

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, extend_head_silu_add_quant_inherits_as_silu)
{
    TestGraph builder("v2_extend_head_swish_add");
    builder.SetSocDav5162();
    ExtendConv2DConfig convCfg = MakeExtendConv2DConfig("conv");
    convCfg.SetAttr("act_type", std::string("silu"));
    builder.AddNode(convCfg, {0, 1});
    builder.AddAdd(AddConfig::Basic("add", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), false);
    builder.AddData(DataConfig::Basic("operand", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), true);
    builder.AddAscendQuant(MakeQuantConfig(kTailScale, kTailOffset), false);
    builder.Connect("conv", 0, "add", 0);
    builder.Connect("operand", 0, "add", 1);
    builder.Connect("add", 0, "quant", 0);
    builder.SetOutput("quant");
    GraphPtr graph = builder.Build();
    SetFractalZFilter(builder, "conv");
    ASSERT_EQ(RunFusedPass(graph), SUCCESS);

    EXPECT_EQ(GraphChecker::CountNodes(graph, "FusedExtendConv2D"), 1);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "ExtendConv2D"));
    EXPECT_FALSE(GraphChecker::HasNode(graph, "Add"));
    GNode fused = FindFusedNode(graph);
    EXPECT_EQ(GetStringAttr(fused, "fuse_type"), "add");
    EXPECT_EQ(GetStringAttr(fused, "act_type"), "silu");
    EXPECT_FALSE(GetBoolAttr(fused, "dual_output"));
    EXPECT_EQ(GetIntAttr(fused, "y_dtype"), static_cast<int64_t>(DT_INT8));
    EXPECT_EQ(GetIntAttr(fused, "y_req_dtype"), static_cast<int64_t>(DT_INT8));
    ExpectHeadXFilter(fused);
    ExpectProducingData(fused, FUSED_INPUT_X2, "operand", DT_FLOAT16, FORMAT_ND);
    ExpectNoInput(fused, FUSED_INPUT_RELU_WEIGHT);
    ExpectNoInput(fused, FUSED_INPUT_RELU_VALUE);
    ExpectNoInput(fused, FUSED_INPUT_DEQ_SCALE);
    ExpectScalarConstInput(fused, FUSED_INPUT_REQ_SCALE, kTailScale);
    ExpectScalarConstInput(fused, FUSED_INPUT_REQ_OFFSET, kTailOffset);
}

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, reject_extend_head_legacy_clip_value0_with_relu_tail)
{
    TestGraph builder("v2_no_fusion_head_clip_value_with_relu_tail");
    builder.SetSocDav5162();
    ExtendConv2DConfig convCfg = MakeExtendConv2DConfig("conv");
    AddLegacyHeadInput(convCfg, CONV_INPUT_CLIP_VALUE0, DT_FLOAT, {16}, "clip_value0");
    builder.AddNode(convCfg, {0, 1});
    builder.AddData(DataConfig::Basic("relu_v_src", DT_FLOAT, FORMAT_ND, {16}), true);
    builder.Connect("relu_v_src", 0, "conv", CONV_INPUT_CLIP_VALUE0);
    builder.AddAdd(AddConfig::Basic("add", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), false);
    builder.AddRelu(ReluConfig::Basic("relu", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), false);
    builder.AddData(DataConfig::Basic("operand", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), true);
    builder.Connect("conv", 0, "add", 0);
    builder.Connect("operand", 0, "add", 1);
    builder.Connect("add", 0, "relu", 0);
    builder.SetOutput("relu");
    GraphPtr graph = builder.Build();
    SetFractalZFilter(builder, "conv");
    // Legacy head clip_value0 is no longer mapped to FusedExtendConv2D input 5, even with an ordinary Relu tail.
    EXPECT_EQ(RunFusedPass(graph), GRAPH_NOT_CHANGED);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "FusedExtendConv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "ExtendConv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Add"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Relu"));
}

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, extend_head_int64_scale_deq_maps_to_input_6)
{
    TestGraph builder("v2_extend_head_scale_deq");
    builder.SetSocDav5162();
    ExtendConv2DConfig convCfg = MakeExtendConv2DConfig("conv");
    AddLegacyHeadInput(convCfg, CONV_INPUT_SCALE0, DT_INT64, {16}, "conv_scale_deq");
    builder.AddNode(convCfg, {0, 1});
    builder.AddData(DataConfig::Basic("scale_deq_src", DT_INT64, FORMAT_ND, {16}), true);
    builder.Connect("scale_deq_src", 0, "conv", CONV_INPUT_SCALE0);
    builder.AddAdd(AddConfig::Basic("add", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), false);
    builder.AddRelu(ReluConfig::Basic("relu", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), false);
    builder.AddAscendQuant(MakeQuantConfig(kTailScale, kTailOffset), false);
    builder.AddData(DataConfig::Basic("operand", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), true);
    builder.Connect("conv", 0, "add", 0);
    builder.Connect("operand", 0, "add", 1);
    builder.Connect("add", 0, "relu", 0);
    builder.Connect("relu", 0, "quant", 0);
    builder.SetOutput("quant");
    GraphPtr graph = builder.Build();
    SetFractalZFilter(builder, "conv");
    ASSERT_EQ(RunFusedPass(graph), SUCCESS);

    GNode fused = FindFusedNode(graph);
    EXPECT_EQ(GetStringAttr(fused, "fuse_type"), "add_relu");
    EXPECT_EQ(GetStringAttr(fused, "act_type"), "none");
    EXPECT_FALSE(GetBoolAttr(fused, "dual_output"));
    EXPECT_EQ(GetIntAttr(fused, "y_dtype"), static_cast<int64_t>(DT_INT8));
    EXPECT_EQ(GetIntAttr(fused, "y_req_dtype"), static_cast<int64_t>(DT_INT8));
    // Conv INT64 packed deq scale is fixed to input 6, normalized to ND.
    ExpectProducingData(fused, FUSED_INPUT_DEQ_SCALE, "scale_deq_src", DT_INT64, FORMAT_ND);
    ExpectProducingData(fused, FUSED_INPUT_X2, "operand", DT_FLOAT16, FORMAT_ND);
    ExpectNoInput(fused, FUSED_INPUT_RELU_WEIGHT);
    ExpectNoInput(fused, FUSED_INPUT_RELU_VALUE);
    // Tail requant stays on inputs 7 / 8 as generated float[1] const tensors.
    ExpectScalarConstInput(fused, FUSED_INPUT_REQ_SCALE, kTailScale);
    ExpectScalarConstInput(fused, FUSED_INPUT_REQ_OFFSET, kTailOffset);
}

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, extend_head_scale_deq_without_tail_quant_still_fuses)
{
    // A head carrying scale_deq is quantized even when no tail AscendQuant/requant is present. The new FP16
    // non-quantized rejection must therefore only reject heads without scale_deq and without tail quantization.
    TestGraph builder("v2_extend_head_scale_deq_no_tail_quant");
    builder.SetSocDav5162();
    ExtendConv2DConfig convCfg = MakeExtendConv2DConfig("conv");
    AddLegacyHeadInput(convCfg, CONV_INPUT_SCALE0, DT_INT64, {16}, "conv_scale_deq");
    builder.AddNode(convCfg, {0, 1});
    builder.AddData(DataConfig::Basic("scale_deq_src", DT_INT64, FORMAT_ND, {16}), true);
    builder.Connect("scale_deq_src", 0, "conv", CONV_INPUT_SCALE0);
    builder.AddAdd(AddConfig::Basic("add", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), false);
    builder.AddData(DataConfig::Basic("operand", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), true);
    builder.Connect("conv", 0, "add", 0);
    builder.Connect("operand", 0, "add", 1);
    builder.SetOutput("add");
    GraphPtr graph = builder.Build();
    SetFractalZFilter(builder, "conv");
    ASSERT_EQ(RunFusedPass(graph), SUCCESS);

    GNode fused = FindFusedNode(graph);
    EXPECT_EQ(GetStringAttr(fused, "fuse_type"), "add");
    EXPECT_EQ(GetStringAttr(fused, "act_type"), "none");
    EXPECT_FALSE(GetBoolAttr(fused, "dual_output"));
    EXPECT_EQ(GetIntAttr(fused, "y_dtype"), static_cast<int64_t>(DT_FLOAT16));
    EXPECT_EQ(GetIntAttr(fused, "y_req_dtype"), static_cast<int64_t>(DT_FLOAT16));
    ExpectProducingData(fused, FUSED_INPUT_DEQ_SCALE, "scale_deq_src", DT_INT64, FORMAT_ND);
    ExpectProducingData(fused, FUSED_INPUT_X2, "operand", DT_FLOAT16, FORMAT_ND);
    ExpectNoInput(fused, FUSED_INPUT_REQ_SCALE);
    ExpectNoInput(fused, FUSED_INPUT_REQ_OFFSET);
}

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, reject_non_5162_soc)
{
    TailOptions options;
    GraphPtr graph = BuildConvTailGraph("v2_no_fusion_non_5162", options, false);
    EXPECT_EQ(RunFusedPass(graph), GRAPH_NOT_CHANGED);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "FusedExtendConv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2DV2"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Add"));
}

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, reject_plain_sigmoid_without_silu_mul_pair_or_add)
{
    TestGraph builder("v2_no_fusion_plain_sigmoid");
    builder.SetSocDav5162();
    builder.AddNode(MakeConv2DV2Config("conv"), {0, 1});
    builder.AddNode(MakeUnaryConfig("sigmoid", "Sigmoid"));
    builder.Connect("conv", 0, "sigmoid", 0);
    builder.SetOutput("sigmoid");
    GraphPtr graph = builder.Build();
    SetFractalZFilter(builder, "conv");
    EXPECT_EQ(RunFusedPass(graph), GRAPH_NOT_CHANGED);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "FusedExtendConv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2DV2"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Sigmoid"));
}

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, reject_silu_only_chain_without_add)
{
    // Raw Sigmoid + Mul is owned by the ExtendConv2D post pass; this pass never re-detects Silu by itself.
    TestGraph builder("v2_no_fusion_silu_only");
    builder.SetSocDav5162();
    builder.AddNode(MakeConv2DV2Config("conv"), {0, 1});
    builder.AddNode(MakeUnaryConfig("sigmoid", "Sigmoid"));
    builder.AddNode(MakeBinaryConfig("mul", "Mul"));
    builder.AddNode(MakeUnaryConfig("abs", "Abs"));
    builder.Connect("conv", 0, "sigmoid", 0);
    builder.Connect("conv", 0, "mul", 1);
    builder.Connect("sigmoid", 0, "mul", 0);
    builder.Connect("mul", 0, "abs", 0);
    builder.SetOutput("abs");
    GraphPtr graph = builder.Build();
    SetFractalZFilter(builder, "conv");
    EXPECT_EQ(RunFusedPass(graph), GRAPH_NOT_CHANGED);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "FusedExtendConv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2DV2"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Sigmoid"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Mul"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Abs"));
}

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, reject_raw_silu_add_chain_left_to_extend_post_pass)
{
    TestGraph builder("v2_no_fusion_raw_silu_add");
    builder.SetSocDav5162();
    builder.AddNode(MakeConv2DV2Config("conv"), {0, 1});
    builder.AddNode(MakeUnaryConfig("sigmoid", "Sigmoid"));
    builder.AddNode(MakeBinaryConfig("mul", "Mul"));
    builder.AddAdd(AddConfig::Basic("add", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), false);
    builder.AddData(DataConfig::Basic("operand", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), true);
    builder.Connect("conv", 0, "sigmoid", 0);
    builder.Connect("conv", 0, "mul", 1);
    builder.Connect("sigmoid", 0, "mul", 0);
    builder.Connect("mul", 0, "add", 0);
    builder.Connect("operand", 0, "add", 1);
    builder.SetOutput("add");
    GraphPtr graph = builder.Build();
    SetFractalZFilter(builder, "conv");
    // FusedExtendConv2D must not steal the Silu + Add residual from the ExtendConv2D post pass.
    EXPECT_EQ(RunFusedPass(graph), GRAPH_NOT_CHANGED);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "FusedExtendConv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2DV2"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Sigmoid"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Mul"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Add"));
}

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, extend_quant_only_single_int8_output)
{
    TailOptions options;
    options.withAdd = false;
    options.withQuant = true;
    GraphPtr graph = BuildConvTailGraph("v2_extend_quant_only_single", options);
    ASSERT_EQ(RunFusedPass(graph), SUCCESS);

    EXPECT_EQ(GraphChecker::CountNodes(graph, "FusedExtendConv2D"), 1);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "ExtendConv2D"));
    EXPECT_FALSE(GraphChecker::HasNode(graph, "AscendQuant"));
    GNode fused = FindFusedNode(graph);
    EXPECT_EQ(GetStringAttr(fused, "fuse_type"), "none");
    EXPECT_EQ(GetStringAttr(fused, "act_type"), "none");
    EXPECT_FALSE(GetBoolAttr(fused, "dual_output"));
    EXPECT_EQ(GetIntAttr(fused, "y_dtype"), static_cast<int64_t>(DT_INT8));
    EXPECT_EQ(GetIntAttr(fused, "y_req_dtype"), static_cast<int64_t>(DT_INT8));
    ExpectNoInput(fused, FUSED_INPUT_X2);
    ExpectNoInput(fused, FUSED_INPUT_RELU_WEIGHT);
    ExpectNoInput(fused, FUSED_INPUT_RELU_VALUE);
    ExpectScalarConstInput(fused, FUSED_INPUT_REQ_SCALE, kTailScale);
    ExpectScalarConstInput(fused, FUSED_INPUT_REQ_OFFSET, kTailOffset);
    TensorDesc yDesc;
    ASSERT_EQ(fused.GetOutputDesc(FUSED_OUTPUT_Y, yDesc), GRAPH_SUCCESS);
    EXPECT_EQ(yDesc.GetDataType(), DT_INT8);
}

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, extend_silu_quant_only_single_int8_output)
{
    TailOptions options;
    options.withSilu = true;
    options.withAdd = false;
    options.withQuant = true;
    GraphPtr graph = BuildConvTailGraph("v2_extend_silu_quant_only_single", options);
    ASSERT_EQ(RunFusedPass(graph), SUCCESS);

    GNode fused = FindFusedNode(graph);
    EXPECT_EQ(GetStringAttr(fused, "fuse_type"), "none");
    EXPECT_EQ(GetStringAttr(fused, "act_type"), "silu");
    EXPECT_FALSE(GetBoolAttr(fused, "dual_output"));
    EXPECT_EQ(GetIntAttr(fused, "y_dtype"), static_cast<int64_t>(DT_INT8));
    EXPECT_EQ(GetIntAttr(fused, "y_req_dtype"), static_cast<int64_t>(DT_INT8));
    ExpectNoInput(fused, FUSED_INPUT_X2);
    ExpectScalarConstInput(fused, FUSED_INPUT_REQ_SCALE, kTailScale);
    ExpectScalarConstInput(fused, FUSED_INPUT_REQ_OFFSET, kTailOffset);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "Sigmoid"));
    EXPECT_FALSE(GraphChecker::HasNode(graph, "Mul"));
    EXPECT_FALSE(GraphChecker::HasNode(graph, "AscendQuant"));
}

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, extend_silu_quant_only_dual_fp16_int8_output)
{
    TailOptions options;
    options.withSilu = true;
    options.withAdd = false;
    options.withQuant = true;
    options.dualByDirectOutput = true;
    GraphPtr graph = BuildConvTailGraph("v2_extend_silu_quant_only_dual", options);
    ASSERT_EQ(RunFusedPass(graph), SUCCESS);

    GNode fused = FindFusedNode(graph);
    EXPECT_EQ(GetStringAttr(fused, "fuse_type"), "none");
    EXPECT_EQ(GetStringAttr(fused, "act_type"), "silu");
    EXPECT_TRUE(GetBoolAttr(fused, "dual_output"));
    EXPECT_EQ(GetIntAttr(fused, "y_dtype"), static_cast<int64_t>(DT_FLOAT16));
    EXPECT_EQ(GetIntAttr(fused, "y_req_dtype"), static_cast<int64_t>(DT_INT8));
    ExpectNoInput(fused, FUSED_INPUT_X2);
    ExpectScalarConstInput(fused, FUSED_INPUT_REQ_SCALE, kTailScale);
    ExpectScalarConstInput(fused, FUSED_INPUT_REQ_OFFSET, kTailOffset);
    TensorDesc yDesc;
    TensorDesc reqYDesc;
    ASSERT_EQ(fused.GetOutputDesc(FUSED_OUTPUT_Y, yDesc), GRAPH_SUCCESS);
    ASSERT_EQ(fused.GetOutputDesc(FUSED_OUTPUT_REQ_Y, reqYDesc), GRAPH_SUCCESS);
    EXPECT_EQ(yDesc.GetDataType(), DT_FLOAT16);
    EXPECT_EQ(reqYDesc.GetDataType(), DT_INT8);
}

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, conv2dv2_fp16_and_quant_int8_dual_output)
{
    TestGraph builder("v2_conv2dv2_quant_only_dual");
    builder.SetSocDav5162();
    builder.AddNode(MakeConv2DV2Config("conv"), {0, 1});
    builder.AddAscendQuant(MakeQuantConfig(0.5f, 2.0f), false);
    builder.Connect("conv", 0, "quant", 0);
    builder.SetOutput("conv");
    builder.SetOutput("quant");
    GraphPtr graph = builder.Build();
    SetFractalZFilter(builder, "conv");
    ASSERT_EQ(RunFusedPass(graph), SUCCESS);

    EXPECT_EQ(GraphChecker::CountNodes(graph, "FusedExtendConv2D"), 1);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "Conv2DV2"));
    EXPECT_FALSE(GraphChecker::HasNode(graph, "AscendQuant"));
    GNode fused = FindFusedNode(graph);
    EXPECT_EQ(GetStringAttr(fused, "fuse_type"), "none");
    EXPECT_EQ(GetStringAttr(fused, "act_type"), "none");
    EXPECT_TRUE(GetBoolAttr(fused, "dual_output"));
    EXPECT_EQ(GetIntAttr(fused, "y_dtype"), static_cast<int64_t>(DT_FLOAT16));
    EXPECT_EQ(GetIntAttr(fused, "y_req_dtype"), static_cast<int64_t>(DT_INT8));
    ExpectNoInput(fused, FUSED_INPUT_X2);
    ExpectScalarConstInput(fused, FUSED_INPUT_REQ_SCALE, 0.5f);
    ExpectScalarConstInput(fused, FUSED_INPUT_REQ_OFFSET, 2.0f);
    TensorDesc yDesc;
    TensorDesc reqYDesc;
    ASSERT_EQ(fused.GetOutputDesc(FUSED_OUTPUT_Y, yDesc), GRAPH_SUCCESS);
    ASSERT_EQ(fused.GetOutputDesc(FUSED_OUTPUT_REQ_Y, reqYDesc), GRAPH_SUCCESS);
    EXPECT_EQ(yDesc.GetDataType(), DT_FLOAT16);
    EXPECT_EQ(reqYDesc.GetDataType(), DT_INT8);
}

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, reject_extend_head_act_type_sigmoid_or_swish)
{
    TestGraph builder("v2_no_fusion_sigmoid_head");
    builder.SetSocDav5162();
    ExtendConv2DConfig convCfg = MakeExtendConv2DConfig("conv");
    convCfg.SetAttr("act_type", std::string("sigmoid"));
    builder.AddNode(convCfg, {0, 1});
    builder.AddAdd(AddConfig::Basic("add", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), false);
    builder.AddData(DataConfig::Basic("operand", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), true);
    builder.Connect("conv", 0, "add", 0);
    builder.Connect("operand", 0, "add", 1);
    builder.SetOutput("add");
    GraphPtr graph = builder.Build();
    SetFractalZFilter(builder, "conv");
    EXPECT_EQ(RunFusedPass(graph), GRAPH_NOT_CHANGED);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "FusedExtendConv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "ExtendConv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Add"));

    // Legacy "swish" is no longer emitted by the ExtendConv2D pass; only "none" and "silu" are accepted.
    TestGraph legacyBuilder("v2_no_fusion_swish_head");
    legacyBuilder.SetSocDav5162();
    ExtendConv2DConfig legacyCfg = MakeExtendConv2DConfig("conv");
    legacyCfg.SetAttr("act_type", std::string("swish"));
    legacyBuilder.AddNode(legacyCfg, {0, 1});
    legacyBuilder.AddAdd(AddConfig::Basic("add", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), false);
    legacyBuilder.AddData(DataConfig::Basic("operand", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), true);
    legacyBuilder.Connect("conv", 0, "add", 0);
    legacyBuilder.Connect("operand", 0, "add", 1);
    legacyBuilder.SetOutput("add");
    GraphPtr legacyGraph = legacyBuilder.Build();
    SetFractalZFilter(legacyBuilder, "conv");
    EXPECT_EQ(RunFusedPass(legacyGraph), GRAPH_NOT_CHANGED);
    EXPECT_FALSE(GraphChecker::HasNode(legacyGraph, "FusedExtendConv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(legacyGraph, "ExtendConv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(legacyGraph, "Add"));
}

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, reject_extend_head_already_dual_output)
{
    TestGraph builder("v2_no_fusion_head_dual_output");
    builder.SetSocDav5162();
    ExtendConv2DConfig convCfg = MakeExtendConv2DConfig("conv");
    convCfg.SetAttr("dual_output", true);
    builder.AddNode(convCfg, {0, 1});
    builder.AddAdd(AddConfig::Basic("add", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), false);
    builder.AddNode(MakeUnaryConfig("abs", "Abs"));
    builder.AddData(DataConfig::Basic("operand", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), true);
    builder.Connect("conv", 0, "add", 0);
    builder.Connect("operand", 0, "add", 1);
    builder.Connect("add", 0, "abs", 0);
    builder.SetOutput("abs");
    GraphPtr graph = builder.Build();
    SetFractalZFilter(builder, "conv");
    EXPECT_EQ(RunFusedPass(graph), GRAPH_NOT_CHANGED);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "FusedExtendConv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "ExtendConv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Add"));
}

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, extend_silu_quant_only_dual_with_abs_fp16_consumer)
{
    TailOptions options;
    options.withSilu = true;
    options.withAdd = false;
    options.withQuant = true;
    options.dualByAbsConsumer = true;
    GraphPtr graph = BuildConvTailGraph("v2_extend_silu_quant_only_abs", options);
    ASSERT_EQ(RunFusedPass(graph), SUCCESS);

    EXPECT_EQ(GraphChecker::CountNodes(graph, "FusedExtendConv2D"), 1);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "ExtendConv2D"));
    EXPECT_FALSE(GraphChecker::HasNode(graph, "AscendQuant"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Abs"));
    GNode fused = FindFusedNode(graph);
    EXPECT_EQ(GetStringAttr(fused, "fuse_type"), "none");
    EXPECT_EQ(GetStringAttr(fused, "act_type"), "silu");
    EXPECT_TRUE(GetBoolAttr(fused, "dual_output"));
    EXPECT_EQ(GetIntAttr(fused, "y_dtype"), static_cast<int64_t>(DT_FLOAT16));
    EXPECT_EQ(GetIntAttr(fused, "y_req_dtype"), static_cast<int64_t>(DT_INT8));
    ExpectNoInput(fused, FUSED_INPUT_X2);
    ExpectScalarConstInput(fused, FUSED_INPUT_REQ_SCALE, kTailScale);
    ExpectScalarConstInput(fused, FUSED_INPUT_REQ_OFFSET, kTailOffset);
    GNode absNode;
    ASSERT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "Abs", absNode));
    auto absInput = absNode.GetInDataNodesAndPortIndexs(0);
    ASSERT_NE(absInput.first, nullptr);
    EXPECT_EQ(GetNodeType(*absInput.first), "FusedExtendConv2D");
    EXPECT_EQ(absInput.second, FUSED_OUTPUT_Y);
}

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, quant_only_allows_next_layer_add_as_fp16_consumer)
{
    TestGraph builder("v2_quant_only_next_layer_add");
    builder.SetSocDav5162();
    ExtendConv2DConfig convCfg = MakeExtendConv2DConfig("conv");
    convCfg.SetAttr("act_type", std::string("silu"));
    builder.AddNode(convCfg, {0, 1});
    builder.AddAdd(AddConfig::Basic("add", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), false);
    builder.AddData(DataConfig::Basic("operand", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), true);
    builder.AddAscendQuant(MakeQuantConfig(kTailScale, kTailOffset), false);
    builder.Connect("conv", 0, "add", 0);
    builder.Connect("operand", 0, "add", 1);
    builder.Connect("conv", 0, "quant", 0);
    builder.SetOutput("add");
    builder.SetOutput("quant");
    GraphPtr graph = builder.Build();
    SetFractalZFilter(builder, "conv");
    ASSERT_EQ(RunFusedPass(graph), SUCCESS);
    EXPECT_EQ(GraphChecker::CountNodes(graph, "FusedExtendConv2D"), 1);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "ExtendConv2D"));
    EXPECT_FALSE(GraphChecker::HasNode(graph, "AscendQuant"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Add"));
    GNode fused = FindFusedNode(graph);
    EXPECT_EQ(GetStringAttr(fused, "fuse_type"), "none");
    EXPECT_EQ(GetStringAttr(fused, "act_type"), "silu");
    EXPECT_TRUE(GetBoolAttr(fused, "dual_output"));
    EXPECT_EQ(GetIntAttr(fused, "y_dtype"), static_cast<int64_t>(DT_FLOAT16));
    EXPECT_EQ(GetIntAttr(fused, "y_req_dtype"), static_cast<int64_t>(DT_INT8));
    ExpectNoInput(fused, FUSED_INPUT_X2);
    ExpectScalarConstInput(fused, FUSED_INPUT_REQ_SCALE, kTailScale);
    ExpectScalarConstInput(fused, FUSED_INPUT_REQ_OFFSET, kTailOffset);
    GNode addNode;
    ASSERT_TRUE(GraphChecker::FindFirstNodeByOpType(graph, "Add", addNode));
    auto addInput = addNode.GetInDataNodesAndPortIndexs(0);
    ASSERT_NE(addInput.first, nullptr);
    EXPECT_EQ(GetNodeType(*addInput.first), "FusedExtendConv2D");
    EXPECT_EQ(addInput.second, FUSED_OUTPUT_Y);
}

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, reject_extend_head_relu_weights_without_relu_tail)
{
    TestGraph builder("v2_no_fusion_relu_weights_without_relu");
    builder.SetSocDav5162();
    ExtendConv2DConfig convCfg = MakeExtendConv2DConfig("conv");
    AddLegacyHeadInput(convCfg, CONV_INPUT_RELU_WEIGHT0, DT_FLOAT, {16}, "relu_weight0");
    builder.AddNode(convCfg, {0, 1});
    builder.AddData(DataConfig::Basic("relu_w_src", DT_FLOAT, FORMAT_ND, {16}), true);
    builder.Connect("relu_w_src", 0, "conv", CONV_INPUT_RELU_WEIGHT0);
    builder.AddAdd(AddConfig::Basic("add", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), false);
    builder.AddAscendQuant(MakeQuantConfig(kTailScale, kTailOffset), false);
    builder.AddData(DataConfig::Basic("operand", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), true);
    builder.Connect("conv", 0, "add", 0);
    builder.Connect("operand", 0, "add", 1);
    builder.Connect("add", 0, "quant", 0);
    builder.SetOutput("quant");
    GraphPtr graph = builder.Build();
    SetFractalZFilter(builder, "conv");
    EXPECT_EQ(RunFusedPass(graph), GRAPH_NOT_CHANGED);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "FusedExtendConv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "ExtendConv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Add"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "AscendQuant"));
}

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, reject_extend_head_second_output_fixpipe_parameter)
{
    TestGraph builder("v2_no_fusion_head_scale1");
    builder.SetSocDav5162();
    ExtendConv2DConfig convCfg = MakeExtendConv2DConfig("conv");
    AddLegacyHeadInput(convCfg, CONV_INPUT_SCALE1, DT_UINT64, {16}, "scale1");
    builder.AddNode(convCfg, {0, 1});
    builder.AddData(DataConfig::Basic("scale1_src", DT_UINT64, FORMAT_ND, {16}), true);
    builder.Connect("scale1_src", 0, "conv", CONV_INPUT_SCALE1);
    builder.AddAdd(AddConfig::Basic("add", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), false);
    builder.AddRelu(ReluConfig::Basic("relu", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), false);
    builder.AddData(DataConfig::Basic("operand", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), true);
    builder.Connect("conv", 0, "add", 0);
    builder.Connect("operand", 0, "add", 1);
    builder.Connect("add", 0, "relu", 0);
    builder.SetOutput("relu");
    GraphPtr graph = builder.Build();
    SetFractalZFilter(builder, "conv");
    EXPECT_EQ(RunFusedPass(graph), GRAPH_NOT_CHANGED);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "FusedExtendConv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "ExtendConv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Add"));
}

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, reject_prelu_tail_with_weight)
{
    TestGraph builder("v2_no_fusion_prelu_tail");
    builder.SetSocDav5162();
    builder.AddNode(MakeConv2DV2Config("conv"), {0, 1});
    builder.AddAdd(AddConfig::Basic("add", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), false);
    builder.AddNode(PReluConfig::Basic("prelu", DT_FLOAT16, FORMAT_NCHW, kFeatureShape, {16}));
    builder.AddData(DataConfig::Basic("prelu_weight", DT_FLOAT, FORMAT_ND, {16}), true);
    builder.AddData(DataConfig::Basic("operand", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), true);
    builder.Connect("conv", 0, "add", 0);
    builder.Connect("operand", 0, "add", 1);
    builder.Connect("add", 0, "prelu", 0);
    builder.Connect("prelu_weight", 0, "prelu", 1);
    builder.SetOutput("prelu");
    GraphPtr graph = builder.Build();
    SetFractalZFilter(builder, "conv");
    // PRelu is a weighted Relu variant: only ordinary Relu is supported, so the whole tail is left unchanged.
    EXPECT_EQ(RunFusedPass(graph), GRAPH_NOT_CHANGED);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "FusedExtendConv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2DV2"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Add"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "PRelu"));
}

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, reject_leaky_relu_tail_with_slope)
{
    TestGraph builder("v2_no_fusion_leaky_relu_tail");
    builder.SetSocDav5162();
    builder.AddNode(MakeConv2DV2Config("conv"), {0, 1});
    builder.AddAdd(AddConfig::Basic("add", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), false);
    LeakyReluConfig leakyCfg = LeakyReluConfig::Basic("leaky", DT_FLOAT16, FORMAT_NCHW, kFeatureShape);
    leakyCfg.SetAttr("negative_slope", 0.1f);
    builder.AddLeakyRelu(leakyCfg, false);
    builder.AddData(DataConfig::Basic("operand", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), true);
    builder.Connect("conv", 0, "add", 0);
    builder.Connect("operand", 0, "add", 1);
    builder.Connect("add", 0, "leaky", 0);
    builder.SetOutput("leaky");
    GraphPtr graph = builder.Build();
    SetFractalZFilter(builder, "conv");
    EXPECT_EQ(RunFusedPass(graph), GRAPH_NOT_CHANGED);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "FusedExtendConv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2DV2"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Add"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "LeakyRelu"));
}

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, reject_relu_with_extra_weight_or_value_inputs)
{
    TestGraph builder("v2_no_fusion_weighted_relu_inputs");
    builder.SetSocDav5162();
    builder.AddNode(MakeConv2DV2Config("conv"), {0, 1});
    builder.AddAdd(AddConfig::Basic("add", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), false);
    NodeConfig reluCfg;
    reluCfg.name = "relu";
    reluCfg.opType = "Relu";
    reluCfg.inputDefs = {{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                         {"weight", CompliantNodeBuilder::kEsIrInputOptional, ""},
                         {"value", CompliantNodeBuilder::kEsIrInputOptional, ""}};
    reluCfg.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    reluCfg.AddInput(DT_FLOAT16, FORMAT_ND, kFeatureShape, "relu_x");
    TensorInfo weightInfo(DT_FLOAT, FORMAT_ND, {16}, "relu_weight_in");
    weightInfo.SetSlot(1);
    reluCfg.AddInput(weightInfo);
    TensorInfo valueInfo(DT_FLOAT, FORMAT_ND, {16}, "relu_value_in");
    valueInfo.SetSlot(2);
    reluCfg.AddInput(valueInfo);
    reluCfg.AddOutput(DT_FLOAT16, FORMAT_ND, kFeatureShape, "relu_y");
    builder.AddNode(reluCfg);
    builder.AddData(DataConfig::Basic("relu_weight_src", DT_FLOAT, FORMAT_ND, {16}), true);
    builder.AddData(DataConfig::Basic("relu_value_src", DT_FLOAT, FORMAT_ND, {16}), true);
    builder.AddData(DataConfig::Basic("operand", DT_FLOAT16, FORMAT_NCHW, kFeatureShape), true);
    builder.Connect("conv", 0, "add", 0);
    builder.Connect("operand", 0, "add", 1);
    builder.Connect("add", 0, "relu", 0);
    builder.Connect("relu_weight_src", 0, "relu", 1);
    builder.Connect("relu_value_src", 0, "relu", 2);
    builder.SetOutput("relu");
    GraphPtr graph = builder.Build();
    SetFractalZFilter(builder, "conv");
    // A Relu node carrying weight / value inputs is weighted: it is not the ordinary single-input Relu.
    EXPECT_EQ(RunFusedPass(graph), GRAPH_NOT_CHANGED);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "FusedExtendConv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2DV2"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Add"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Relu"));
}

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, reject_group_conv_and_defer_capacity_checks_to_tiling)
{
    TailOptions options;
    // Quantized tail keeps these scenes eligible for fusion; capacity / dynamic dimensions are still checked by
    // host tiling rather than estimated in the graph pass.
    options.withQuant = true;
    GraphPtr grouped = BuildConvTailGraph("v2_no_fusion_grouped", options, true, 2);
    EXPECT_EQ(RunFusedPass(grouped), GRAPH_NOT_CHANGED);
    EXPECT_FALSE(GraphChecker::HasNode(grouped, "FusedExtendConv2D"));

    // Capacity and dimension estimates are no longer gates in the graph pass: these scenes fuse here and the
    // host tiling rejects unsupported resources deterministically.
    GraphPtr oversized = BuildConvTailGraph("v2_deferred_pool_capacity", options, true, 1, {1, 16, 256, 256});
    EXPECT_EQ(RunFusedPass(oversized), SUCCESS);
    EXPECT_TRUE(GraphChecker::HasNode(oversized, "FusedExtendConv2D"));

    GraphPtr dynamic = BuildConvTailGraph("v2_deferred_dynamic_dim", options, true, 1, {-1, 16, 16, 16});
    EXPECT_EQ(RunFusedPass(dynamic), SUCCESS);
    EXPECT_TRUE(GraphChecker::HasNode(dynamic, "FusedExtendConv2D"));

    GraphPtr overflow = BuildConvTailGraph("v2_deferred_pool_overflow", options, true, 1,
                                           {1, 16, 1LL << 40, 1LL << 40});
    EXPECT_EQ(RunFusedPass(overflow), SUCCESS);
    EXPECT_TRUE(GraphChecker::HasNode(overflow, "FusedExtendConv2D"));
}

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, reject_nchw_same_pad_uses_origin_format_axes)
{
    // NCHW strides/dilations follow the fmap origin format: H/W are at indices 2/3. With dilations[2]=3 the Host
    // computes padBottom=2 >= kh=2 and rejects the small kernel, so the graph pass must reject the fusion as well.
    // Reading dilations[1]/dilations[2] (NHWC layout) would wrongly compute padBottom=1 and fuse an unsupported
    // scene that later fails in FusedExtendConv2D tiling.
    TestGraph builder("v2_reject_nchw_same_asymmetric_axis");
    builder.SetSocDav5162();
    const std::vector<int64_t> featureShape = {1, 16, 4, 4};
    const std::vector<int64_t> filterShape = {16, 16, 2, 1};
    Conv2DV2Config convCfg = Conv2DV2Config::Basic("conv", DT_FLOAT16, DT_FLOAT16, FORMAT_NCHW, featureShape,
                                                   filterShape, featureShape);
    convCfg.SetAttr("strides", std::vector<int64_t>{1, 1, 1, 1})
        .SetAttr("pads", kPads)
        .SetAttr("dilations", std::vector<int64_t>{1, 1, 3, 1});
    convCfg.SetAttr("groups", int64_t{1})
        .SetAttr("data_format", std::string("NCHW"))
        .SetAttr("pad_mode", std::string("SAME"))
        .SetAttr("offset_x", int64_t{0})
        .SetAttr("enable_hf32", false);
    builder.AddNode(convCfg, {0, 1});
    builder.AddAdd(AddConfig::Basic("add", DT_FLOAT16, FORMAT_NCHW, featureShape), false);
    builder.AddData(DataConfig::Basic("operand", DT_FLOAT16, FORMAT_NCHW, featureShape), true);
    builder.Connect("conv", 0, "add", 0);
    builder.Connect("operand", 0, "add", 1);
    builder.SetOutput("add");
    GraphPtr graph = builder.Build();
    SetFractalZFilter(builder, "conv", filterShape);

    EXPECT_EQ(RunFusedPass(graph), GRAPH_NOT_CHANGED);
    EXPECT_FALSE(GraphChecker::HasNode(graph, "FusedExtendConv2D"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Conv2DV2"));
    EXPECT_TRUE(GraphChecker::HasNode(graph, "Add"));
}

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, nchw_same_pad_within_kernel_still_fuses)
{
    // Asymmetric dilations that stay below the kernel size remain eligible: NCHW H uses dilations[2]=2, W uses
    // dilations[3]=1. This guards against rejecting SAME scenes merely because the attribute is non-uniform.
    TestGraph builder("v2_accept_nchw_same_asymmetric_axis");
    builder.SetSocDav5162();
    const std::vector<int64_t> featureShape = {1, 16, 4, 4};
    const std::vector<int64_t> filterShape = {16, 16, 2, 2};
    Conv2DV2Config convCfg = Conv2DV2Config::Basic("conv", DT_FLOAT16, DT_FLOAT16, FORMAT_NCHW, featureShape,
                                                   filterShape, featureShape);
    convCfg.SetAttr("strides", std::vector<int64_t>{1, 1, 1, 1})
        .SetAttr("pads", kPads)
        .SetAttr("dilations", std::vector<int64_t>{1, 1, 2, 1});
    convCfg.SetAttr("groups", int64_t{1})
        .SetAttr("data_format", std::string("NCHW"))
        .SetAttr("pad_mode", std::string("SAME"))
        .SetAttr("offset_x", int64_t{0})
        .SetAttr("enable_hf32", false);
    builder.AddNode(convCfg, {0, 1});
    builder.AddAdd(AddConfig::Basic("add", DT_FLOAT16, FORMAT_NCHW, featureShape), false);
    builder.AddData(DataConfig::Basic("operand", DT_FLOAT16, FORMAT_NCHW, featureShape), true);
    builder.AddAscendQuant(MakeQuantConfig(kTailScale, kTailOffset), false);
    builder.Connect("conv", 0, "add", 0);
    builder.Connect("operand", 0, "add", 1);
    builder.Connect("add", 0, "quant", 0);
    builder.SetOutput("quant");
    GraphPtr graph = builder.Build();
    SetFractalZFilter(builder, "conv", filterShape);

    EXPECT_EQ(RunFusedPass(graph), SUCCESS);
    EXPECT_TRUE(GraphChecker::HasNode(graph, "FusedExtendConv2D"));
}

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, nhwc_same_pad_and_hwcn_filter_fuse)
{
    // Exercise NHWC fmap and HWCN filter origin axes. The fmap origin shape is deliberately absent so the pass
    // falls back to the storage shape / format; the filter keeps its 4-D HWCN origin shape.
    TestGraph builder("v2_accept_nhwc_same_asymmetric_axis");
    builder.SetSocDav5162();
    const std::vector<int64_t> featureShape = {1, 4, 4, 16};
    const std::vector<int64_t> filterShape = {2, 2, 16, 16};
    Conv2DV2Config convCfg = Conv2DV2Config::Basic("conv", DT_FLOAT16, DT_FLOAT16, FORMAT_NHWC, featureShape,
                                                   filterShape, featureShape);
    convCfg.SetAttr("strides", std::vector<int64_t>{1, 1, 1, 1})
        .SetAttr("pads", kPads)
        .SetAttr("dilations", std::vector<int64_t>{1, 1, 1, 1});
    convCfg.SetAttr("groups", int64_t{1})
        .SetAttr("data_format", std::string("NHWC"))
        .SetAttr("pad_mode", std::string("SAME"))
        .SetAttr("offset_x", int64_t{0})
        .SetAttr("enable_hf32", false);
    builder.AddNode(convCfg, {0, 1});
    builder.AddAdd(AddConfig::Basic("add", DT_FLOAT16, FORMAT_NHWC, featureShape), false);
    builder.AddData(DataConfig::Basic("operand", DT_FLOAT16, FORMAT_NHWC, featureShape), true);
    builder.AddAscendQuant(MakeQuantConfig(kTailScale, kTailOffset), false);
    builder.Connect("conv", 0, "add", 0);
    builder.Connect("operand", 0, "add", 1);
    builder.Connect("add", 0, "quant", 0);
    builder.SetOutput("quant");
    GraphPtr graph = builder.Build();
    GNode conv = builder.GetNode("conv");
    TensorDesc xDesc;
    ASSERT_EQ(conv.GetInputDesc(0, xDesc), GRAPH_SUCCESS);
    xDesc.SetOriginShape(Shape(std::vector<int64_t>{1, 16, 4}));
    ASSERT_EQ(conv.UpdateInputDesc(0, xDesc), GRAPH_SUCCESS);
    SetFractalZFilter(builder, "conv", filterShape, FORMAT_HWCN);

    EXPECT_EQ(RunFusedPass(graph), SUCCESS);
    EXPECT_TRUE(GraphChecker::HasNode(graph, "FusedExtendConv2D"));
}

TEST(ExtendConv2DToFusedExtendConv2DFusionPassTest, op_select_format_relu_value_candidates_match_prototype)
{
    ge::AscendString result;
    ASSERT_EQ(ops::FusedExtendConv2dOpSelectFormatImpl(result), ge::GRAPH_SUCCESS);
    ASSERT_NE(result.GetString(), nullptr);
    const nlohmann::json jsonResult = nlohmann::json::parse(result.GetString());
    auto splitCsv = [](const std::string& text) {
        std::vector<std::string> values;
        std::stringstream stream(text);
        std::string value;
        while (std::getline(stream, value, ',')) {
            values.push_back(value);
        }
        return values;
    };
    const auto xDtypes = splitCsv(jsonResult.at("input0").at("dtype").get<std::string>());
    const auto filterDtypes = splitCsv(jsonResult.at("input1").at("dtype").get<std::string>());
    const auto biasDtypes = splitCsv(jsonResult.at("input2").at("dtype").get<std::string>());
    const auto reluValueDtypes = splitCsv(jsonResult.at("input5").at("dtype").get<std::string>());
    const auto scaleDeqDtypes = splitCsv(jsonResult.at("input6").at("dtype").get<std::string>());
    const auto scaleReqDtypes = splitCsv(jsonResult.at("input7").at("dtype").get<std::string>());
    const auto output0Dtypes = splitCsv(jsonResult.at("output0").at("dtype").get<std::string>());
    const auto output1Dtypes = splitCsv(jsonResult.at("output1").at("dtype").get<std::string>());
    constexpr size_t rows = 240;
    for (const auto* dtypes : {&xDtypes, &filterDtypes, &biasDtypes, &reluValueDtypes, &scaleDeqDtypes, &scaleReqDtypes,
                               &output0Dtypes, &output1Dtypes}) {
        ASSERT_EQ(dtypes->size(), rows);
    }
    EXPECT_EQ(splitCsv(jsonResult.at("input3").at("dtype").get<std::string>()),
              std::vector<std::string>(rows, "float16"));
    EXPECT_EQ(splitCsv(jsonResult.at("input4").at("dtype").get<std::string>()),
              std::vector<std::string>(rows, "float32"));
    EXPECT_EQ(splitCsv(jsonResult.at("input8").at("dtype").get<std::string>()),
              std::vector<std::string>(rows, "float32"));

    const std::vector<std::string> baseX = {"float16", "float16", "float16", "float16", "int8", "int8", "int8", "int8"};
    const std::vector<std::string> baseBias = {"float16", "float16", "float16", "float16",
                                               "int32",   "int32",   "int32",   "int32"};
    const std::vector<std::string> baseY = {"float16", "float16", "int8", "int8", "float16", "float16", "int8", "int8"};
    const std::vector<std::string> baseYReq = {"float16", "int8", "float16", "int8",
                                               "float16", "int8", "float16", "int8"};
    const std::vector<std::string> legalReluValue = {"float16", "int8", "bfloat16", "float8_e4m3fn", "hifloat8"};
    const std::vector<std::string> legalScaleDeq = {"int64", "uint64"};
    const std::vector<std::string> legalScaleReq = {"float32", "int64", "uint64"};
    // Every candidate row is one aligned (base dtype group, relu_value dtype, scale_deq, scale_req) combination.
    // Check per-index tuples rather than only the deduplicated dtype sets: an fp16 head must admit every legal
    // relu_value dtype (including hifloat8), and an int8 head must admit int8 relu_value as well.
    for (size_t idx = 0; idx < rows; ++idx) {
        const size_t baseIdx = idx / 30;
        const size_t reluIdx = (idx % 30) / 6;
        const size_t scaleIdx = idx % 6;
        EXPECT_EQ(xDtypes[idx], baseX[baseIdx]) << "row " << idx;
        EXPECT_EQ(filterDtypes[idx], baseX[baseIdx]) << "row " << idx;
        EXPECT_EQ(biasDtypes[idx], baseBias[baseIdx]) << "row " << idx;
        EXPECT_EQ(output0Dtypes[idx], baseY[baseIdx]) << "row " << idx;
        EXPECT_EQ(output1Dtypes[idx], baseYReq[baseIdx]) << "row " << idx;
        EXPECT_EQ(reluValueDtypes[idx], legalReluValue[reluIdx]) << "row " << idx;
        EXPECT_EQ(scaleDeqDtypes[idx], legalScaleDeq[scaleIdx / 3]) << "row " << idx;
        EXPECT_EQ(scaleReqDtypes[idx], legalScaleReq[scaleIdx % 3]) << "row " << idx;
    }
}

// NOLINTEND(readability-magic-numbers)
#endif // GE_COMPILER_VERSION_NUM >= 90100000U
