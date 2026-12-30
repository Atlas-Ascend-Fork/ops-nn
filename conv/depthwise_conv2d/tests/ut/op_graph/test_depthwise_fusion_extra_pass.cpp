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
 * \file test_depthwise_fusion_extra_pass.cpp
 * \brief Coverage for depthwise_conv2d op_graph fusion passes:
 *   DWConv2DQuantProcessFusionPass, PadDepthwiseConv2dFusionPass, ADepthwiseFusionPass,
 *   DepthwiseToConv2dFusionPass remaining branches.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "../../../../common/tests/ut/op_graph/test_conv_fusion_pass_framework.h"
#include "../../../op_graph/fusion_pass/a_depthwise_fusion_pass.h"
#include "../../../op_graph/fusion_pass/depthwise_to_conv2d_fusion_pass.h"
#include "../../../op_graph/fusion_pass/dwconv2d_quant_process_fusion_pass.h"
#include "../../../op_graph/fusion_pass/pad_depthwise_conv2d_fusion_pass.h"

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
using namespace Ops::NN::Conv::ConvFusionUtils;

constexpr int64_t kCo = 16;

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

void EraseDn2NzIntrinsic()
{
    for (auto& entry : fe::PlatformInfoManager::Instance().platform_info_map_) {
        entry.second.ai_core_intrinsic_dtype_map.erase("Intrinsic_data_move_out2l1_dn2nz");
    }
}

ge::GNodePtr FindNodeByType(const GraphPtr& graph, const std::string& type)
{
    for (auto& node : graph->GetAllNodes()) {
        ge::AscendString nodeType;
        if (node.GetType(nodeType) == ge::GRAPH_SUCCESS && nodeType.GetString() != nullptr &&
            type == nodeType.GetString()) {
            return std::make_shared<ge::GNode>(node);
        }
    }
    return nullptr;
}

NodeConfig MakeWeightQuantNode(const std::string& name, const std::vector<int64_t>& filterShape)
{
    NodeConfig cfg(name);
    cfg.opType = "AscendWeightQuant";
    cfg.inputDefs = {{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                     {"offset", CompliantNodeBuilder::kEsIrInputRequired, ""}};
    cfg.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    cfg.AddInput(DT_FLOAT, FORMAT_HWCN, filterShape, name + "_w")
        .AddInput(DT_FLOAT, FORMAT_ND, {1}, name + "_offset")
        .AddOutput(DT_INT8, FORMAT_HWCN, filterShape, "y")
        .SetAttr("dst_type", int64_t(DT_INT8));
    return cfg;
}

GraphPtr AttachDeqScaleConst(GraphPtr graph, const std::vector<int64_t>& dims)
{
    const size_t elemNum = static_cast<size_t>(std::abs(dims[0]));
    std::vector<float> scaleData(elemNum, 1.0F);
    TensorDesc desc(Shape(dims), FORMAT_ND, DT_FLOAT);
    Tensor tensor(desc);
    tensor.SetData(reinterpret_cast<const uint8_t*>(scaleData.data()), scaleData.size() * sizeof(float));
    AttrValue attrValue;
    (void)attrValue.SetAttrValue(tensor);
    auto constNode = CompliantNodeBuilder(graph.get())
                         .OpType("Const")
                         .Name("deq_scale_const")
                         .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                         .IrDefAttrs({{"value", CompliantNodeBuilder::kEsAttrOptional, "VT_TENSOR", attrValue}})
                         .InstanceOutputShape("y", dims)
                         .InstanceOutputDataType("y", DT_FLOAT)
                         .InstanceOutputFormat("y", FORMAT_ND)
                         .Build();
    auto dequantNode = graph->FindNodeByName(AscendString("AscendDequant"));
    if (dequantNode != nullptr) {
        graph->AddDataEdge(constNode, 0, *dequantNode, 1);
    }
    return graph;
}

DepthwiseConv2DConfig MakeDwConfig(const std::string& name, int64_t cDim, Format fmapFormat = FORMAT_NCHW)
{
    const std::vector<int64_t> fmap = {1, cDim, 8, 8};
    const std::vector<int64_t> filter = {1, 1, 8, cDim};
    const std::vector<int64_t> out = {1, cDim, 8, 8};
    return DepthwiseConv2DConfig::Basic(name, DT_INT8, fmapFormat, fmap, filter, out);
}

// Build quant -> DepthwiseConv2D -> dequant chain used by DWConv2DQuantProcessFusionPass tests.
GraphPtr BuildDwQuantChain(const std::string& tag, int64_t cDim, const SocConfig& soc, bool withQuantInput = true,
                           bool withDequant = true, const std::vector<int64_t>& fmapShapeOverride = {},
                           Format quantFormat = FORMAT_NCHW)
{
    TestGraph builder(tag);
    builder.SetSoc(soc);
    const std::vector<int64_t> fmap = fmapShapeOverride.empty() ? std::vector<int64_t>{1, cDim, 8, 8} :
                                                                  fmapShapeOverride;
    const std::vector<int64_t> filter = {1, 1, 8, cDim};
    const std::vector<int64_t> out = {1, cDim, 8, 8};

    if (withQuantInput) {
        NodeConfig qcfg("AscendQuant");
        qcfg.opType = "AscendQuant";
        qcfg.inputDefs = {{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}};
        qcfg.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
        qcfg.AddInput(DT_FLOAT16, quantFormat, fmap, "q_x")
            .AddOutput(DT_INT8, quantFormat, fmap, "AscendQuant_y")
            .SetAttr("scale", 1.0F)
            .SetAttr("offset", 0.0F);
        builder.AddNode(qcfg, {});
        builder.AddData(DataConfig::Basic("fmap_data", DT_FLOAT16, quantFormat, fmap), false);
        builder.Connect("fmap_data", 0, "AscendQuant", 0);

        DepthwiseConv2DConfig dwCfg;
        if (quantFormat == FORMAT_ND) {
            dwCfg.SetName("DepthwiseConv2D")
                .AddInput(DT_INT8, FORMAT_ND, fmap, "x")
                .AddInput(DT_INT8, FORMAT_HWCN, filter, "filter")
                .AddOutput(DT_INT8, FORMAT_ND, out, "y");
        } else {
            dwCfg = MakeDwConfig("DepthwiseConv2D", cDim);
        }
        builder.AddDepthwiseConv2D(dwCfg, false, true, false);
        builder.Connect("AscendQuant", 0, "DepthwiseConv2D", 0);
        if (withDequant) {
            auto dequantCfg = AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, quantFormat, out, {kCo});
            builder.AddAscendDequant(dequantCfg, false, false);
            builder.Connect("DepthwiseConv2D", 0, "AscendDequant", 0);
            builder.SetOutput("AscendDequant");
        } else {
            builder.SetOutput("DepthwiseConv2D");
        }
    } else {
        DepthwiseConv2DConfig dwCfg = MakeDwConfig("DepthwiseConv2D", cDim);
        builder.AddDepthwiseConv2D(dwCfg, true, true, false);
        if (withDequant) {
            auto dequantCfg = AscendDequantConfig::Basic("AscendDequant", DT_FLOAT16, FORMAT_NCHW, out, {kCo});
            builder.AddAscendDequant(dequantCfg, false, false);
            builder.Connect("DepthwiseConv2D", 0, "AscendDequant", 0);
            builder.SetOutput("AscendDequant");
        } else {
            builder.SetOutput("DepthwiseConv2D");
        }
    }
    auto graph = builder.Build();
    if (withQuantInput && withDequant) {
        graph = AttachDeqScaleConst(graph, {kCo});
    }
    return graph;
}

class DWQuantAccess : public Ops::NN::Conv::DWConv2DQuantProcessFusionPass {
public:
    void InitForTest() { InitMember(); }
    ge::Status GetCoValueForTest(const ge::GNodePtr& cubeNode, int64_t& co) { return GetCoValue(cubeNode, co); }
    ge::Status SetDataTypeOfNodesForTest(const ge::GNodePtr& cubeNode) { return SetDataTypeOfNodes(cubeNode); }
    bool MeetRequirementsForTest(const ge::GNode& node) { return MeetRequirements(node); }
    std::set<ge::AscendString> GetNodeTypesForTest() const { return GetNodeTypes(); }
    bool CheckOpSupportedForTest(const ge::GNode& node) const { return CheckOpSupported(node); }
};

GraphPtr BuildSingleDwNodeGraph(const std::string& tag, const std::vector<int64_t>& filterShape, Format filterFormat,
                                int64_t groups, bool addOutputDesc = true)
{
    TestGraph builder(tag);
    builder.SetSoc(SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510));
    NodeConfig cfg("DepthwiseConv2D");
    cfg.opType = "DepthwiseConv2D";
    cfg.inputDefs = {{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                     {"filter", CompliantNodeBuilder::kEsIrInputRequired, ""}};
    cfg.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    cfg.AddInput(DT_INT8, FORMAT_NCHW, {1, 16, 8, 8}, "x");
    cfg.AddInput(DT_INT8, filterFormat, filterShape, "filter");
    if (addOutputDesc) {
        cfg.AddOutput(DT_FLOAT16, FORMAT_NCHW, {1, 16, 8, 8}, "y");
    }
    cfg.SetAttr("groups", groups)
        .SetAttr("strides", std::vector<int64_t>{1, 1, 1, 1})
        .SetAttr("pads", std::vector<int64_t>{0, 0, 0, 0})
        .SetAttr("dilations", std::vector<int64_t>{1, 1, 1, 1})
        .SetAttr("data_format", std::string("NCHW"))
        .SetAttr("offset_x", int64_t(0));
    builder.AddNode(cfg, {});
    return builder.Build();
}

class DepthwiseFusionExtraTest : public testing::Test {
protected:
    void SetUp() override { platformState_ = CapturePlatform(); }
    void TearDown() override
    {
        ut_graph_r3::ResetFuseOverrides();
        RestorePlatform(platformState_);
    }

    PlatformState platformState_;
};

// ==========================================================================================
// DWConv2DQuantProcessFusionPass: Run on null/invalid graph returns GRAPH_NOT_CHANGED.
// ==========================================================================================
TEST_F(DepthwiseFusionExtraTest, DwQuantRunNullAndInvalidGraph)
{
    Ops::NN::Conv::DWConv2DQuantProcessFusionPass pass;
    CustomPassContext context;
    GraphPtr nullGraph;
    EXPECT_EQ(pass.Run(nullGraph, context), GRAPH_NOT_CHANGED);
    GraphPtr invalidGraph = std::make_shared<Graph>();
    EXPECT_EQ(pass.Run(invalidGraph, context), GRAPH_NOT_CHANGED);
}

// ==========================================================================================
// DWConv2DQuantProcessFusionPass: origin ND with arch whitelist whose fmap formats are
// non-ND-transferable (DAV_2201: {NC1HWC0}) -> CheckOpSupported false -> quant rollback.
// ==========================================================================================
TEST_F(DepthwiseFusionExtraTest, DwQuantOriginNdUnsupportedFormatRollback)
{
    EraseDn2NzIntrinsic();
    const SocConfig soc("Ascend910B", "Ascend910B4", "split", 2201);
    auto graph = BuildDwQuantChain("dw_quant_origin_nd", 20, soc, true, true, {1, 20, 8, 8}, FORMAT_ND);
    ASSERT_NE(graph, nullptr);
    CustomPassContext context;
    context.SetPassName(AscendString("DWConv2DQuantProcessFusionPass"));
    Ops::NN::Conv::DWConv2DQuantProcessFusionPass pass;
    EXPECT_EQ(pass.Run(graph, context), SUCCESS);
    EXPECT_EQ(FindNodeByType(graph, "AscendQuant"), nullptr);
    EXPECT_NE(FindNodeByType(graph, "QuantWeightRollBack"), nullptr);
}

// ==========================================================================================
// DW GetCoValue: empty filter dims, padded 2D shapes for NCHW/HWCN/NHWC, invalid format,
// and overflow-expression branches (left > 0 / left < 0, right > 0 / right < 0).
// ==========================================================================================
TEST_F(DepthwiseFusionExtraTest, DwQuantGetCoValueBranches)
{
    DWQuantAccess pass;
    pass.InitForTest();
    struct Case {
        const char* tag;
        std::vector<int64_t> filterShape;
        Format filterFormat;
        int64_t groups;
        Status expect;
        int64_t expectCo;
    };
    const int64_t maxVal = std::numeric_limits<int64_t>::max();
    const std::vector<Case> cases = {
        {"empty_dims", {}, FORMAT_NCHW, 1, FAILED, 0},
        {"nchw_2d", {1, 16}, FORMAT_NCHW, 1, SUCCESS, 1},
        {"hwcn_2d", {8, 16}, FORMAT_HWCN, 1, SUCCESS, 16},
        {"nhwc_2d", {1, 16}, FORMAT_NHWC, 1, SUCCESS, 1},
        {"invalid_format", {1, 16}, FORMAT_FRACTAL_Z, 1, FAILED, 0},
        {"dhwcn_4d", {1, 1, 1, 1}, FORMAT_DHWCN, 1, FAILED, 0},
        {"overflow_pos_pos", {maxVal, 8, 1, 1}, FORMAT_NCHW, 2, FAILED, 0},
        {"overflow_pos_neg", {4, 8, 1, 1}, FORMAT_NCHW, -1, SUCCESS, -4},
        {"overflow_neg_pos", {-4, 8, 1, 1}, FORMAT_NCHW, 2, SUCCESS, -8},
        {"overflow_neg_neg", {-4, 8, 1, 1}, FORMAT_NCHW, -2, SUCCESS, 8},
    };
    for (const auto& c : cases) {
        SCOPED_TRACE(c.tag);
        auto graph = BuildSingleDwNodeGraph(std::string("dw_co_") + c.tag, c.filterShape, c.filterFormat, c.groups);
        ASSERT_NE(graph, nullptr);
        GNodePtr cube = graph->FindNodeByName(AscendString("DepthwiseConv2D"));
        ASSERT_NE(cube, nullptr);
        int64_t co = -1;
        EXPECT_EQ(pass.GetCoValueForTest(cube, co), c.expect);
        if (c.expect == SUCCESS) {
            EXPECT_EQ(co, c.expectCo);
        }
    }
}

// ==========================================================================================
// ==========================================================================================
// DW MeetRequirements / GetNodeTypes direct hooks (unused by overridden Run).
// ==========================================================================================
// DW SetDataTypeOfNodes pad failure: cube descs are valid but padNode_ has no input desc.
TEST_F(DepthwiseFusionExtraTest, DwQuantSetPadDataTypeFailure)
{
    auto graph = BuildSingleDwNodeGraph("dw_pad_dtype_fail", {1, 1, 8, 16}, FORMAT_HWCN, 1);
    ASSERT_NE(graph, nullptr);
    GNodePtr cube = graph->FindNodeByName(AscendString("DepthwiseConv2D"));
    ASSERT_NE(cube, nullptr);

    NodeConfig padCfg("Pad");
    padCfg.opType = "Pad";
    padCfg.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    padCfg.AddOutput(DT_INT8, FORMAT_NCHW, {1, 16, 8, 8}, "y");
    TestGraph padBuilder("dw_pad_node");
    padBuilder.SetSoc(SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510));
    padBuilder.AddNode(padCfg, {});
    auto padGraph = padBuilder.Build();
    ASSERT_NE(padGraph, nullptr);
    GNodePtr pad = padGraph->FindNodeByName(AscendString("Pad"));
    ASSERT_NE(pad, nullptr);

    DWQuantAccess pass;
    pass.InitForTest();
    pass.convDescInfo.nodeNameStr = "DepthwiseConv2D";
    pass.padNode_ = pad;
    EXPECT_EQ(pass.SetDataTypeOfNodesForTest(cube), FAILED);
}

TEST_F(DepthwiseFusionExtraTest, DwQuantMeetRequirementsAndNodeTypes)
{
    DWQuantAccess pass;
    pass.InitForTest();
    auto graph = BuildSingleDwNodeGraph("dw_meet_req", {1, 1, 8, 16}, FORMAT_HWCN, 1);
    ASSERT_NE(graph, nullptr);
    GNodePtr cube = graph->FindNodeByName(AscendString("DepthwiseConv2D"));
    ASSERT_NE(cube, nullptr);
    EXPECT_TRUE(pass.MeetRequirementsForTest(*cube));
    const auto nodeTypes = pass.GetNodeTypesForTest();
    EXPECT_EQ(nodeTypes.size(), 1U);
    EXPECT_EQ(nodeTypes.count(AscendString("DepthwiseConv2D")), 1U);
}

// ==========================================================================================
// DW CheckOpSupported with platform query failure: whitelist null, then platform probe fails ->
// keep cube node supported (true).
// ==========================================================================================
TEST_F(DepthwiseFusionExtraTest, DwQuantCheckOpSupportedPlatformFailure)
{
    auto graph = BuildSingleDwNodeGraph("dw_check_platform_fail", {1, 1, 8, 16}, FORMAT_HWCN, 1);
    ASSERT_NE(graph, nullptr);
    GNodePtr cube = graph->FindNodeByName(AscendString("DepthwiseConv2D"));
    ASSERT_NE(cube, nullptr);

    fe::PlatformInfoManager::Instance().platform_info_map_.clear();
    fe::PlatformInfoManager::Instance().platform_infos_map_.clear();
    fe::OptionalInfo emptyOptional;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(emptyOptional);
    fe::OptionalInfos emptyOptionalInfos;
    emptyOptionalInfos.Init();
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(emptyOptionalInfos);

    DWQuantAccess pass;
    pass.InitForTest();
    EXPECT_TRUE(pass.CheckOpSupportedForTest(*cube));
}

// ==========================================================================================
// DW CheckQuantChain: conv output consumer at non-fmap port skipped -> no fusion.
// ==========================================================================================
TEST_F(DepthwiseFusionExtraTest, DwQuantConsumerAtNonFmapPortSkipped)
{
    EraseDn2NzIntrinsic();
    TestGraph builder("dw_consumer_non_fmap");
    builder.SetSoc(SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510));
    builder.AddAscendQuant(AscendQuantConfig::Basic("AscendQuant", DT_FLOAT16, FORMAT_NCHW, {1, 16, 8, 8}), true);
    builder.AddDepthwiseConv2D(MakeDwConfig("DepthwiseConv2D", 16), false, true, false);
    builder.Connect("AscendQuant", 0, "DepthwiseConv2D", 0);

    NodeConfig sink("Sink");
    sink.opType = "Sink";
    sink.inputDefs = {{"x1", CompliantNodeBuilder::kEsIrInputRequired, ""},
                      {"x2", CompliantNodeBuilder::kEsIrInputRequired, ""}};
    sink.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    sink.AddInput(DT_FLOAT16, FORMAT_NCHW, {1, 16, 8, 8}, "sink_x1")
        .AddInput(DT_INT8, FORMAT_NCHW, {1, 16, 8, 8}, "sink_x2")
        .AddOutput(DT_FLOAT16, FORMAT_NCHW, {1, 16, 8, 8}, "sink_y");
    builder.AddNode(sink, {0});
    builder.Connect("DepthwiseConv2D", 0, "Sink", 1);
    builder.SetOutput("Sink");
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);

    CustomPassContext context;
    context.SetPassName(AscendString("DWConv2DQuantProcessFusionPass"));
    Ops::NN::Conv::DWConv2DQuantProcessFusionPass pass;
    EXPECT_EQ(pass.Run(graph, context), GRAPH_NOT_CHANGED);
    EXPECT_NE(FindNodeByType(graph, "DepthwiseConv2D"), nullptr);
}

// ==========================================================================================
// DW unknown C shape: GetQuantProcessMode returns QUANT_UNDEFINED, OptimizeMainProc yields empty
// fusionNodes and Run skips (continue) -> graph unchanged.
// ==========================================================================================
TEST_F(DepthwiseFusionExtraTest, DwQuantUnknownShapeSkipsFusion)
{
    EraseDn2NzIntrinsic();
    const SocConfig soc("Ascend950", "Ascend950PR", "split", 3510);
    auto graph = BuildDwQuantChain("dw_unknown_shape", 16, soc, true, true, {1, -1, 8, 8});
    ASSERT_NE(graph, nullptr);
    CustomPassContext context;
    context.SetPassName(AscendString("DWConv2DQuantProcessFusionPass"));
    Ops::NN::Conv::DWConv2DQuantProcessFusionPass pass;
    EXPECT_EQ(pass.Run(graph, context), GRAPH_NOT_CHANGED);
    EXPECT_NE(FindNodeByType(graph, "AscendQuant"), nullptr);
    EXPECT_NE(FindNodeByType(graph, "DepthwiseConv2D"), nullptr);
}

// ==========================================================================================
// PadDepthwiseConv2dFusionPass helpers
// ==========================================================================================
struct PadDwExtraOptions {
    Format format = FORMAT_NCHW;
    Format filterFormat = FORMAT_NCHW;
    DataType padConstDtype = DT_INT32;
    DataType padDescDtype = DT_INT32;
    std::vector<int64_t> inputShape = {1, 8, 32, 32};
    std::vector<int64_t> filterShape = {3, 3, 8, 8};
    std::vector<int64_t> padValues = {0, 0, 0, 0, 1, 1, 1, 1};
    std::string paddingMode = "VALID";
};

void SetTensorBytes(Tensor& tensor, DataType dtype, const std::vector<int64_t>& values, size_t elemCount)
{
    std::vector<uint8_t> bytes;
    if (dtype == DT_INT32) {
        bytes.resize(elemCount * sizeof(int32_t), 0);
        for (size_t i = 0; i < elemCount; ++i) {
            const int32_t v = static_cast<int32_t>(values[i % values.size()]);
            std::memcpy(bytes.data() + i * sizeof(int32_t), &v, sizeof(int32_t));
        }
    } else if (dtype == DT_INT64) {
        bytes.resize(elemCount * sizeof(int64_t), 0);
        for (size_t i = 0; i < elemCount; ++i) {
            const int64_t v = values[i % values.size()];
            std::memcpy(bytes.data() + i * sizeof(int64_t), &v, sizeof(int64_t));
        }
    } else {
        bytes.resize(elemCount * sizeof(float), 0);
        for (size_t i = 0; i < elemCount; ++i) {
            const float v = static_cast<float>(values[i % values.size()]);
            std::memcpy(bytes.data() + i * sizeof(float), &v, sizeof(float));
        }
    }
    tensor.SetData(bytes.data(), bytes.size());
}

GNode MakePadConstNode(Graph* graph, const std::string& name, DataType dtype, const std::vector<int64_t>& values)
{
    auto node = CompliantNodeBuilder(graph)
                    .OpType("Const")
                    .Name(name.c_str())
                    .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                    .Build();
    Tensor tensor(TensorDesc(Shape({4, 2}), FORMAT_ND, dtype));
    SetTensorBytes(tensor, dtype, values, 8);
    node.SetAttr(AscendString("value"), tensor);
    TensorDesc outDesc(Shape({4, 2}), FORMAT_ND, dtype);
    outDesc.SetOriginFormat(FORMAT_ND);
    outDesc.SetOriginShape(Shape({4, 2}));
    node.UpdateOutputDesc(0, outDesc);
    return node;
}

GraphPtr BuildPadDwExtraGraph(const std::string& tag, const PadDwExtraOptions& opt)
{
    EsGraphBuilder graphBuilder(tag.c_str());
    auto x = graphBuilder.CreateInput(0, "x", DT_FLOAT, opt.format, opt.inputShape);
    Graph* graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    std::vector<int64_t> outShape = opt.inputShape;
    if (opt.format == FORMAT_NCHW) {
        outShape[2] += opt.padValues[4] + opt.padValues[5];
        outShape[3] += opt.padValues[6] + opt.padValues[7];
    } else {
        outShape[1] += opt.padValues[2] + opt.padValues[3];
        outShape[2] += opt.padValues[4] + opt.padValues[5];
    }

    auto paddingsConst = MakePadConstNode(graph, "paddings_const", opt.padConstDtype, opt.padValues);
    auto pad = CompliantNodeBuilder(graph)
                   .OpType("Pad")
                   .Name("Pad")
                   .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                                 {"paddings", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                   .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                   .Build();
    TensorDesc padXDesc(Shape(opt.inputShape), opt.format, DT_FLOAT);
    padXDesc.SetOriginFormat(opt.format);
    padXDesc.SetOriginShape(Shape(opt.inputShape));
    pad.UpdateInputDesc(0, padXDesc);
    TensorDesc pDesc(Shape({4, 2}), FORMAT_ND, opt.padDescDtype);
    pDesc.SetOriginFormat(FORMAT_ND);
    pDesc.SetOriginShape(Shape({4, 2}));
    pad.UpdateInputDesc(1, pDesc);
    TensorDesc padYDesc(Shape(outShape), opt.format, DT_FLOAT);
    padYDesc.SetOriginFormat(opt.format);
    padYDesc.SetOriginShape(Shape(outShape));
    pad.UpdateOutputDesc(0, padYDesc);

    auto dw = CompliantNodeBuilder(graph)
                  .OpType("DepthwiseConv2D")
                  .Name("dwc")
                  .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                                {"filter", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                  .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                  .Build();
    std::vector<int64_t> padsList = {0, 0, 0, 0};
    std::vector<int64_t> stridesList = {1, 1, 1, 1};
    std::vector<int64_t> dilationsList = {1, 1, 1, 1};
    dw.SetAttr(STRIDES, stridesList);
    dw.SetAttr(PADS, padsList);
    dw.SetAttr(DILATIONS, dilationsList);
    int64_t groupsVal = 1;
    int64_t offsetXVal = 0;
    AscendString dataFormat((opt.format == FORMAT_NHWC) ? "NHWC" : "NCHW");
    AscendString padding(opt.paddingMode.c_str());
    dw.SetAttr(GROUPS, groupsVal);
    dw.SetAttr(OFFSET_X, offsetXVal);
    dw.SetAttr(DATA_FORMAT, dataFormat);
    dw.SetAttr(PADDING, padding);
    TensorDesc dwInDesc(Shape(outShape), opt.format, DT_FLOAT);
    dwInDesc.SetOriginFormat(opt.format);
    dwInDesc.SetOriginShape(Shape(outShape));
    dw.UpdateInputDesc(0, dwInDesc);
    TensorDesc dwFilterDesc(Shape(opt.filterShape), opt.filterFormat, DT_FLOAT);
    dwFilterDesc.SetOriginFormat(opt.filterFormat);
    dwFilterDesc.SetOriginShape(Shape(opt.filterShape));
    dw.UpdateInputDesc(1, dwFilterDesc);
    TensorDesc dwOutDesc(Shape(outShape), opt.format, DT_FLOAT);
    dwOutDesc.SetOriginFormat(opt.format);
    dwOutDesc.SetOriginShape(Shape(outShape));
    dw.UpdateOutputDesc(0, dwOutDesc);

    auto filter = CompliantNodeBuilder(graph)
                      .OpType("Const")
                      .Name("filter_const")
                      .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                      .Build();
    TensorDesc filterDesc(Shape(opt.filterShape), opt.filterFormat, DT_FLOAT);
    filterDesc.SetOriginFormat(opt.filterFormat);
    filterDesc.SetOriginShape(Shape(opt.filterShape));
    filter.UpdateOutputDesc(0, filterDesc);
    Tensor filterTensor(filterDesc);
    size_t filterElems = 1;
    for (const int64_t dim : opt.filterShape) {
        if (dim > 0) {
            filterElems *= static_cast<size_t>(dim);
        }
    }
    std::vector<uint8_t> filterBytes(filterElems * sizeof(float), 0);
    filterTensor.SetData(filterBytes.data(), filterBytes.size());
    filter.SetAttr(AscendString("value"), filterTensor);

    graph->AddDataEdge(*x.GetProducer(), x.GetProducerOutIndex(), pad, 0);
    graph->AddDataEdge(paddingsConst, 0, pad, 1);
    graph->AddDataEdge(pad, 0, dw, 0);
    graph->AddDataEdge(filter, 0, dw, 1);

    auto dwHolder = EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(dw, 0));
    return graphBuilder.BuildAndReset({dwHolder});
}

Status RunPadDwPass(GraphPtr& graph)
{
    CustomPassContext context;
    context.SetPassName(Ops::NN::Conv::PadDepthwiseConv2dFusion::FUSION_NAME.c_str());
    Ops::NN::Conv::PadDepthwiseConv2dFusionPass pass;
    return pass.Run(graph, context);
}

TEST_F(DepthwiseFusionExtraTest, PadDwInt64PaddingsFusion)
{
    SocConfig("MC62", "MC62_ut", "split", 3510).Apply();
    PadDwExtraOptions opt;
    opt.format = FORMAT_NCHW;
    opt.filterFormat = FORMAT_NCHW;
    opt.padConstDtype = DT_INT64;
    opt.padDescDtype = DT_INT64;
    auto graph = BuildPadDwExtraGraph("pad_dw_int64", opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunPadDwPass(graph), SUCCESS);
    EXPECT_EQ(FindNodeByType(graph, "Pad"), nullptr);
    EXPECT_NE(FindNodeByType(graph, "DepthwiseConv2D"), nullptr);
}

TEST_F(DepthwiseFusionExtraTest, PadDwInvalidPaddingsDtypeRejected)
{
    SocConfig("MC62", "MC62_ut", "split", 3510).Apply();
    PadDwExtraOptions opt;
    opt.format = FORMAT_NCHW;
    opt.filterFormat = FORMAT_NCHW;
    opt.padConstDtype = DT_FLOAT;
    opt.padDescDtype = DT_FLOAT;
    auto graph = BuildPadDwExtraGraph("pad_dw_invalid_dtype", opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunPadDwPass(graph), static_cast<Status>(Ops::NN::Conv::CONV_NOT_CHANGED));
    EXPECT_NE(FindNodeByType(graph, "Pad"), nullptr);
}

TEST_F(DepthwiseFusionExtraTest, PadDwHwcnFilterFusion)
{
    SocConfig("Ascend910B", "Ascend910B1_ut", "split", 2201).Apply();
    PadDwExtraOptions opt;
    opt.format = FORMAT_NCHW;
    opt.filterFormat = FORMAT_HWCN;
    opt.filterShape = {3, 3, 8, 8};
    auto graph = BuildPadDwExtraGraph("pad_dw_hwcn_filter", opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunPadDwPass(graph), SUCCESS);
    EXPECT_EQ(FindNodeByType(graph, "Pad"), nullptr);
    auto dw = FindNodeByType(graph, "DepthwiseConv2D");
    ASSERT_NE(dw, nullptr);
    std::vector<int64_t> pads;
    ASSERT_EQ(dw->GetAttr(AscendString("pads"), pads), GRAPH_SUCCESS);
    EXPECT_EQ(pads, (std::vector<int64_t>{1, 1, 1, 1}));
}

TEST_F(DepthwiseFusionExtraTest, PadDwUnsupportedFilterFormatRejected)
{
    SocConfig("Ascend910B", "Ascend910B1_ut", "split", 2201).Apply();
    PadDwExtraOptions opt;
    opt.format = FORMAT_NCHW;
    opt.filterFormat = FORMAT_NHWC;
    opt.filterShape = {1, 1, 8, 8};
    auto graph = BuildPadDwExtraGraph("pad_dw_unsupported_filter", opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunPadDwPass(graph), static_cast<Status>(Ops::NN::Conv::CONV_NOT_CHANGED));
    EXPECT_NE(FindNodeByType(graph, "Pad"), nullptr);
}

// ==========================================================================================
// ADepthwiseFusionPass: AscendWeightQuant with a declared but unconnected second input
// -> DealQuantNodeCase skips null upstream and still fuses the chain.
// ==========================================================================================
TEST_F(DepthwiseFusionExtraTest, ADepthwiseQuantNullUpstreamSkipped)
{
    TestGraph builder("a_depthwise_quant_null_upstream");
    builder.SetSoc(SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510));
    NodeConfig wq("ascend_weight_quant");
    wq.opType = "AscendWeightQuant";
    wq.inputDefs = {{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                    {"offset", CompliantNodeBuilder::kEsIrInputOptional, ""}};
    wq.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    wq.AddInput(DT_FLOAT, FORMAT_HWCN, {1, 1, 16, 4}, "wq_x")
        .AddInput(DT_FLOAT, FORMAT_ND, {1}, "wq_offset")
        .AddOutput(DT_FLOAT, FORMAT_HWCN, {1, 1, 16, 4}, "y");
    builder.AddNode(wq, {0});
    auto dwCfg = DepthwiseConv2DConfig::Basic("depthwise_conv2d", DT_FLOAT, FORMAT_NCHW, {1, 16, 256, 256},
                                              {1, 1, 16, 4}, {1, 4, 256, 256});
    builder.AddDepthwiseConv2D(dwCfg, true, false);
    builder.Connect("ascend_weight_quant", 0, "depthwise_conv2d", 1);
    builder.SetOutput("depthwise_conv2d");
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);

    CustomPassContext context;
    context.SetPassName("ADepthwiseFusionPass");
    Ops::NN::Conv::ADepthwiseFusionPass pass;
    EXPECT_EQ(pass.Run(graph, context), SUCCESS);
    EXPECT_NE(FindNodeByType(graph, "DepthwiseConv2D"), nullptr);
}

// ==========================================================================================
// DepthwiseToConv2dFusionPass: dynamic C completed from NCHW/NHWC filter channels on ND arch,
// and SAME padding with non-zero pads + NHWC filter.
// ==========================================================================================
Status RunD2CPass(GraphPtr& graph)
{
    CustomPassContext context;
    context.SetPassName(Ops::NN::Conv::DepthwiseToConv2dFusion::FUSION_NAME.c_str());
    Ops::NN::Conv::DepthwiseToConv2dFusionPass pass({AscendString("DepthwiseConv2D")});
    return pass.Run(graph, context);
}

TEST_F(DepthwiseFusionExtraTest, DepthwiseToConv2dDynamicChannelFromNchwFilter)
{
    const std::vector<int64_t> filterShape = {4, 16, 1, 1};
    auto cfg = DepthwiseConv2DConfig::Basic("depthwise_conv2d", DT_FLOAT, FORMAT_NCHW, {-1, -1, 256, 256}, filterShape,
                                            {-1, -1, 256, 256});
    cfg.inputs[1].format = FORMAT_NCHW;
    cfg.inputs[1].shape = filterShape;
    cfg.inputs[1].tensorDesc = BuildTensorDesc(DT_FLOAT, FORMAT_NCHW, filterShape, FORMAT_NCHW, filterShape);
    TestGraph builder("d2c_nchw_filter");
    builder.SetSoc(SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510));
    builder.AddDepthwiseConv2D(cfg).SetOutput("depthwise_conv2d");
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunD2CPass(graph), SUCCESS);
    EXPECT_NE(FindNodeByType(graph, "Conv2D"), nullptr);
}

TEST_F(DepthwiseFusionExtraTest, DepthwiseToConv2dDynamicChannelFromNhwcFilter)
{
    const std::vector<int64_t> filterShape = {1, 1, 16, 4};
    auto cfg = DepthwiseConv2DConfig::Basic("depthwise_conv2d", DT_FLOAT, FORMAT_NHWC, {-1, 256, 256, -1}, filterShape,
                                            {-1, 256, 256, -1});
    cfg.inputs[1].format = FORMAT_NHWC;
    cfg.inputs[1].shape = filterShape;
    cfg.inputs[1].tensorDesc = BuildTensorDesc(DT_FLOAT, FORMAT_NHWC, filterShape, FORMAT_NHWC, filterShape);
    TestGraph builder("d2c_nhwc_filter");
    builder.SetSoc(SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510));
    builder.AddDepthwiseConv2D(cfg).SetOutput("depthwise_conv2d");
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunD2CPass(graph), SUCCESS);
    EXPECT_NE(FindNodeByType(graph, "Conv2D"), nullptr);
}

TEST_F(DepthwiseFusionExtraTest, DepthwiseToConv2dSamePaddingWithNhwcFilterAndNonZeroPads)
{
    const std::vector<int64_t> filterShape = {1, 1, 16, 4};
    auto cfg = DepthwiseConv2DConfig::Basic("depthwise_conv2d", DT_FLOAT, FORMAT_NHWC, {1, 256, 256, 16}, filterShape,
                                            {1, 256, 256, 16});
    cfg.inputs[1].format = FORMAT_NHWC;
    cfg.inputs[1].shape = filterShape;
    cfg.inputs[1].tensorDesc = BuildTensorDesc(DT_FLOAT, FORMAT_NHWC, filterShape, FORMAT_NHWC, filterShape);
    cfg.SetAttr("padding", std::string("SAME"));
    cfg.SetAttr("pads", std::vector<int64_t>{1, 1, 1, 1});
    TestGraph builder("d2c_same_nhwc_filter");
    builder.SetSoc(SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510));
    builder.AddDepthwiseConv2D(cfg).SetOutput("depthwise_conv2d");
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunD2CPass(graph), SUCCESS);
    auto fused = FindNodeByType(graph, "Conv2D");
    ASSERT_NE(fused, nullptr);
    std::vector<int64_t> pads;
    ASSERT_EQ(fused->GetAttr(AscendString("pads"), pads), GRAPH_SUCCESS);
    EXPECT_EQ(pads.size(), 4U);
}

// ==========================================================================================
// Round-3: CanFuse rejection branches (a_depthwise / dwconv / pad_depthwise) and DW cube dtype failure.
// ==========================================================================================
TEST_F(DepthwiseFusionExtraTest, CanFuseFalseRejectsDepthwisePasses)
{
    ut_graph_r3::ForceCanFuse(0);

    // ADepthwiseFusionPass::MeetRequirements rejects before touching convDescInfo.
    {
        Ops::NN::Conv::ADepthwiseFusionPass pass;
        GNode depthwiseNode;
        EXPECT_FALSE(pass.MeetRequirements(depthwiseNode));
    }

    // PadDepthwiseConv2dFusionPass::MeetRequirements builds {convNode, *padNode} then rejects.
    {
        auto graph = std::make_shared<ge::Graph>("pad_dw_canfuse_false");
        GNode padNode = CompliantNodeBuilder(graph.get())
                            .OpType("Pad")
                            .Name("Pad")
                            .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                            .Build();
        Ops::NN::Conv::PadDepthwiseConv2dFusionPass pass;
        pass.padNode = std::make_shared<GNode>(padNode);
        GNode convNode;
        EXPECT_FALSE(pass.MeetRequirements(convNode));
    }
}

TEST_F(DepthwiseFusionExtraTest, DwQuantCanFuseFalseSkipsFusion)
{
    const SocConfig soc("Ascend950", "Ascend950PR_ut", "split", 3510);
    auto graph = BuildDwQuantChain("dw_canfuse_false", 20, soc);
    ASSERT_NE(graph, nullptr);
    ut_graph_r3::ForceCanFuse(0);
    Ops::NN::Conv::DWConv2DQuantProcessFusionPass pass;
    CustomPassContext context;
    context.SetPassName("DwQuantCanFuseFalseSkipsFusion");
    EXPECT_EQ(pass.Run(graph, context), GRAPH_NOT_CHANGED);
}

TEST_F(DepthwiseFusionExtraTest, DwQuantCubeSetDataTypeFailure)
{
    // Cube node without output descs: base SetCubeNodeDataType fails -> DW override error path (354-355).
    NodeConfig cubeCfg("CubeFail");
    cubeCfg.opType = "DepthwiseConv2D";
    cubeCfg.inputDefs = {};
    cubeCfg.outputDefs = {};
    TestGraph builder("dw_cube_dtype_fail");
    builder.SetSoc(SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510));
    builder.AddNode(cubeCfg, {});
    auto graph = builder.Build();
    ASSERT_NE(graph, nullptr);
    GNodePtr cube = graph->FindNodeByName(AscendString("CubeFail"));
    ASSERT_NE(cube, nullptr);
    DWQuantAccess pass;
    pass.InitForTest();
    pass.convDescInfo.nodeNameStr = "DepthwiseConv2D";
    EXPECT_EQ(pass.SetDataTypeOfNodesForTest(cube), FAILED);
}

} // namespace
