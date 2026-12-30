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
 * \file test_conv2d_quant_aipp_pass.cpp
 * \brief Conv2DQuantProcessFusionPass AIPP first-layer quantization branches and helper edge cases.
 *
 * Covers the AIPP adjustment chain (GetAippCfgInfo / CheckAippVarChn / QuantParamRevise /
 * PostProcAfterOptimize), arch gates, pass-option gating and GetCoValue/SetDataTypeOfNodes error paths.
 */

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <dlfcn.h>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

#include "../../../op_graph/fusion_pass/conv2d_quant_process_fusion_pass.h"
#include "../../../../common/tests/ut/op_graph/test_conv_fusion_pass_framework.h"
#include "ge/compliant_node_builder.h"
#include "platform/platform_info.h"
#include "platform/platform_infos_def.h"

namespace ge {
namespace ut_detail {
// The op_graph UT binary interposes CustomPassContext::GetOptionValue (see
// matmul/fused_mat_mul/tests/ut/op_graph/test_fused_mat_mul_fusion_pass.cpp) and reads pass options
// from this process-wide map instead of the real GE thread-local context.
std::map<std::string, std::string>& GetOptionsMap();
} // namespace ut_detail
} // namespace ge

// The pass declares AttrValue::GetNamedAttrValue as a weak symbol to tolerate older runtime GE builds.
// Undefined weak symbols in the executable are bound to null instead of resolving against DT_NEEDED
// libgraph.so, so mirror the symbol strongly here and forward to the real runtime implementation.
extern "C" ge::graphStatus _ZNK2ge9AttrValue17GetNamedAttrValueERKNS_12AscendStringERS0_(
    const ge::AttrValue& aippValue, const ge::AscendString& attrName, ge::AttrValue& attrValue);
extern "C" ge::graphStatus _ZNK2ge9AttrValue17GetNamedAttrValueERKNS_12AscendStringERS0_(
    const ge::AttrValue& aippValue, const ge::AscendString& attrName, ge::AttrValue& attrValue)
{
    using RealFn = ge::graphStatus (*)(const ge::AttrValue*, const ge::AscendString&, ge::AttrValue&);
    static RealFn realFn = reinterpret_cast<RealFn>(
        dlsym(RTLD_NEXT, "_ZNK2ge9AttrValue17GetNamedAttrValueERKNS_12AscendStringERS0_"));
    if (realFn == nullptr) {
        return ge::GRAPH_FAILED;
    }
    return realFn(&aippValue, attrName, attrValue);
}

namespace Ops {
using namespace NN;
using namespace Conv;
using namespace Conv2dQuantProcessFusion;

namespace {
using namespace test_conv_fusion_framework;

const std::string kAippConfOption = "ge.compressionOptimizeConf";
const std::string kFirstLayerQuantKey = "enable_first_layer_quantization";

constexpr int64_t CO_OUT = 16;
constexpr int64_t C_SMALL = 8;  // <= 16 -> quant rollback unless AIPP/tiny upgrade applies
constexpr int64_t C_LARGE = 32; // > 16 -> bias optimize

// ---------------------------------------------------------------------------------------------
// Serialized ModelDef helpers: build an AIPP node carrying AttrValue named attributes.
// ---------------------------------------------------------------------------------------------
struct AippAttrSpec {
    enum class Kind { INT, FLOAT, FLOAT_LIST };
    Kind kind = Kind::INT;
    int64_t intValue = 0;
    float floatValue = 0.0f;
    std::vector<float> floatList;
};

using AippAttrMap = std::map<std::string, AippAttrSpec>;

void PutVarint(std::string& out, uint64_t value)
{
    while (value >= 0x80U) {
        out.push_back(static_cast<char>((value & 0x7FU) | 0x80U));
        value >>= 7U;
    }
    out.push_back(static_cast<char>(value));
}

void PutTag(std::string& out, int field, int wireType)
{
    PutVarint(out, (static_cast<uint64_t>(field) << 3U) | static_cast<uint64_t>(wireType));
}

void PutString(std::string& out, int field, const std::string& value)
{
    PutTag(out, field, 2);
    PutVarint(out, value.size());
    out += value;
}

void PutMessage(std::string& out, int field, const std::string& message)
{
    PutTag(out, field, 2);
    PutVarint(out, message.size());
    out += message;
}

std::string EncodeAippAttrDef(const AippAttrSpec& spec)
{
    std::string attrDef;
    switch (spec.kind) {
        case AippAttrSpec::Kind::INT:
            PutTag(attrDef, 3, 0);
            PutVarint(attrDef, static_cast<uint64_t>(spec.intValue));
            break;
        case AippAttrSpec::Kind::FLOAT: {
            PutTag(attrDef, 4, 5);
            char bytes[4] = {0};
            const float value = spec.floatValue;
            std::memcpy(bytes, &value, sizeof(bytes));
            attrDef.append(bytes, sizeof(bytes));
            break;
        }
        case AippAttrSpec::Kind::FLOAT_LIST: {
            std::string listValue;
            for (const float value : spec.floatList) {
                PutTag(listValue, 4, 5);
                char bytes[4] = {0};
                std::memcpy(bytes, &value, sizeof(bytes));
                listValue.append(bytes, sizeof(bytes));
            }
            PutTag(listValue, 20, 0);
            PutVarint(listValue, 3U); // VT_LIST_FLOAT
            PutMessage(attrDef, 1, listValue);
            break;
        }
    }
    return attrDef;
}

void PutNamedAttr(std::string& namedAttrs, const std::string& key, const std::string& attrDef)
{
    std::string entry;
    PutString(entry, 1, key);
    PutMessage(entry, 2, attrDef);
    PutMessage(namedAttrs, 2, entry);
}

// Encode a ModelDef with one Aipp node whose "aipp" attr holds the supplied named attributes and load it
// through GE to obtain a valid AT_NAMED_ATTRS AttrValue (public API has no setter for named attrs).
ge::AttrValue BuildAippAttrValue(const AippAttrMap& attrs)
{
    std::string namedAttrs;
    PutString(namedAttrs, 1, "aipp");
    for (const auto& [key, spec] : attrs) {
        PutNamedAttr(namedAttrs, key, EncodeAippAttrDef(spec));
    }
    std::string attrDef;
    PutMessage(attrDef, 10, namedAttrs); // NamedAttrs
    std::string mapEntry;
    PutString(mapEntry, 1, "aipp");
    PutMessage(mapEntry, 2, attrDef);
    std::string opDef;
    PutString(opDef, 1, "aipp_node");
    PutString(opDef, 2, "Aipp");
    PutMessage(opDef, 10, mapEntry);
    std::string graphDef;
    PutString(graphDef, 1, "aipp_attr_graph");
    PutMessage(graphDef, 6, opDef);
    std::string modelDef;
    PutString(modelDef, 1, "aipp_attr_model");
    PutMessage(modelDef, 7, graphDef);

    ge::Graph holder("aipp_attr_holder");
    const auto status = holder.LoadFromMem(reinterpret_cast<const uint8_t*>(modelDef.data()), modelDef.size());
    EXPECT_EQ(status, ge::GRAPH_SUCCESS);
    for (auto& node : holder.GetAllNodes()) {
        ge::AscendString nodeType;
        if (node.GetType(nodeType) == ge::GRAPH_SUCCESS && nodeType == ge::AscendString("Aipp")) {
            ge::AttrValue aippValue;
            EXPECT_EQ(node.GetAttr(ge::AscendString("aipp"), aippValue), ge::GRAPH_SUCCESS);
            return aippValue;
        }
    }
    return ge::AttrValue();
}

AippAttrMap MakeDefaultAippAttrs(int64_t channels = 4, bool scalarFloat = true)
{
    AippAttrMap attrs;
    for (int64_t c = 0; c < channels; ++c) {
        attrs["mean_chn_" + std::to_string(c)] = {AippAttrSpec::Kind::INT, 10 + c, 0.0f, {}};
        if (scalarFloat) {
            attrs["min_chn_" + std::to_string(c)] = {AippAttrSpec::Kind::FLOAT, 0, 1.0f + static_cast<float>(c), {}};
            attrs["var_reci_chn_" + std::to_string(c)] = {AippAttrSpec::Kind::FLOAT, 0, 2.0f, {}};
        } else {
            attrs["min_chn_" + std::to_string(c)] = {
                AippAttrSpec::Kind::FLOAT_LIST, 0, 0.0f, {1.0f + static_cast<float>(c)}};
            attrs["var_reci_chn_" + std::to_string(c)] = {AippAttrSpec::Kind::FLOAT_LIST, 0, 0.0f, {2.0f}};
        }
    }
    return attrs;
}

std::string WriteTempConfFile(const std::string& content)
{
    char pathTmpl[] = "/tmp/conv2d_quant_aipp_ut_XXXXXX";
    const int fd = mkstemp(pathTmpl);
    if (fd < 0) {
        return std::string();
    }
    std::string path(pathTmpl);
    if (write(fd, content.c_str(), content.size()) != static_cast<ssize_t>(content.size())) {
        (void)close(fd);
        (void)unlink(path.c_str());
        return std::string();
    }
    (void)close(fd);
    return path;
}

// RAII guards for global platform / GE option state so the shared UT binary stays clean.
struct PlatformState {
    std::map<std::string, fe::PlatformInfo> platformInfoMap;
    std::map<std::string, fe::PlatFormInfos> platformInfosMap;
    fe::OptionalInfo optionalInfo;
    std::string optionalInfosSoc;
    std::map<std::string, std::vector<std::string>> optionalInfosFixPipe;
};

PlatformState CapturePlatformState()
{
    PlatformState state;
    state.platformInfoMap = fe::PlatformInfoManager::Instance().platform_info_map_;
    state.platformInfosMap = fe::PlatformInfoManager::Instance().platform_infos_map_;
    state.optionalInfo = fe::PlatformInfoManager::Instance().opti_compilation_info_;
    state.optionalInfosSoc = fe::PlatformInfoManager::Instance().opti_compilation_infos_.GetSocVersion();
    state.optionalInfosFixPipe = fe::PlatformInfoManager::Instance().opti_compilation_infos_.GetFixPipeDtypeMap();
    return state;
}

void RestorePlatformState(const PlatformState& state)
{
    fe::PlatformInfoManager::Instance().platform_info_map_ = state.platformInfoMap;
    fe::PlatformInfoManager::Instance().platform_infos_map_ = state.platformInfosMap;
    fe::OptionalInfo optionalInfo = state.optionalInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
    fe::PlatformInfoManager::Instance().opti_compilation_infos_.SetSocVersion(state.optionalInfosSoc);
}

NodeConfig MakeWeightQuantNode(const std::string& name, const std::vector<int64_t>& filterShape,
                               DataType quantDtype = DT_INT8)
{
    NodeConfig cfg(name);
    cfg.opType = "AscendWeightQuant";
    cfg.inputDefs = {{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                     {"offset", CompliantNodeBuilder::kEsIrInputRequired, ""}};
    cfg.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    cfg.AddInput(DT_FLOAT, FORMAT_NCHW, filterShape, name + "_w")
        .AddInput(DT_FLOAT, FORMAT_ND, {1}, name + "_offset")
        .AddOutput(quantDtype, FORMAT_NCHW, filterShape, "y")
        .SetAttr("dst_type", int64_t(quantDtype));
    return cfg;
}

NodeConfig MakeAippNodeConfig(const std::vector<int64_t>& outShape)
{
    NodeConfig cfg("Aipp");
    cfg.opType = "Aipp";
    cfg.inputDefs = {};
    cfg.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    cfg.AddOutput(DT_FLOAT, FORMAT_NCHW, outShape, "y");
    return cfg;
}

NodeConfig MakePadNode(const std::vector<int64_t>& inShape, const std::vector<int64_t>& outShape)
{
    NodeConfig cfg("Pad");
    cfg.opType = "Pad";
    cfg.inputDefs = {{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}};
    cfg.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    cfg.AddInput(DT_INT8, FORMAT_NCHW, inShape, "pad_x").AddOutput(DT_INT8, FORMAT_NCHW, outShape, "y");
    return cfg;
}

GraphPtr AttachDeqScaleConst(const GraphPtr& graph, const std::vector<int64_t>& dims)
{
    const size_t elemNum = static_cast<size_t>(std::abs(dims[0]));
    std::vector<ge::float32_t> scaleData(elemNum, 1.0F);
    ge::TensorDesc desc(ge::Shape(dims), ge::FORMAT_ND, ge::DT_FLOAT);
    ge::Tensor tensor(desc);
    tensor.SetData(reinterpret_cast<const uint8_t*>(scaleData.data()), scaleData.size() * sizeof(ge::float32_t));
    ge::AttrValue attrValue;
    (void)attrValue.SetAttrValue(tensor);
    auto constNode = ge::es::CompliantNodeBuilder(graph.get())
                         .OpType("Const")
                         .Name("deq_scale_const")
                         .IrDefOutputs({{"y", ge::es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                         .IrDefAttrs({{"value", ge::es::CompliantNodeBuilder::kEsAttrOptional, "VT_TENSOR", attrValue}})
                         .InstanceOutputShape("y", dims)
                         .InstanceOutputDataType("y", ge::DT_FLOAT)
                         .InstanceOutputFormat("y", ge::FORMAT_ND)
                         .Build();
    auto dequantNode = graph->FindNodeByName(ge::AscendString("AscendDequant"));
    graph->AddDataEdge(constNode, 0, *dequantNode, 1);
    return graph;
}

struct AippChainCfg {
    std::string tag = "aipp_chain";
    int64_t cDim = C_SMALL;
    bool withPad = false;
    bool withBias = false;
    bool withAippNode = true;
    bool attachAippAttr = true;
    AippAttrMap attrs = MakeDefaultAippAttrs();
    SocConfig soc = SocConfig("Ascend910B", "Ascend910B4_ut", "split", 2201);
    bool setQuantScale = true;
    float quantScale = 1.0f;
    float quantOffset = 2.0f;
    bool quantTwoInputs = false;
    bool dropNpuArchRes = false;
};

GraphPtr BuildAippQuantChain(const AippChainCfg& cfg)
{
    TestGraph builder(cfg.tag);
    builder.SetSoc(cfg.soc);
    if (cfg.dropNpuArchRes) {
        fe::PlatFormInfos barePlatformInfos;
        if (!barePlatformInfos.Init()) {
            return nullptr;
        }
        fe::PlatformInfoManager::Instance().platform_infos_map_[cfg.soc.socVersion] = barePlatformInfos;
    }

    const std::vector<int64_t> fmapShape = {1, cfg.cDim, 8, 8};
    const std::vector<int64_t> padOutShape = {1, cfg.cDim, 10, 10};
    const std::vector<int64_t> convInShape = cfg.withPad ? padOutShape : fmapShape;
    const std::vector<int64_t> filterShape = {CO_OUT, cfg.cDim, 1, 1};
    const std::vector<int64_t> outShape = {1, CO_OUT, 8, 8};

    std::string fmapProducer;
    if (cfg.withAippNode) {
        builder.AddNode(MakeAippNodeConfig(fmapShape), {});
        fmapProducer = "Aipp";
    } else {
        builder.AddData(DataConfig::Basic("fmap_data", DT_FLOAT, FORMAT_NCHW, fmapShape), false);
        fmapProducer = "fmap_data";
    }

    NodeConfig quantCfg("AscendQuant");
    quantCfg.opType = "AscendQuant";
    if (cfg.quantTwoInputs) {
        quantCfg.inputDefs = {{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                              {"y", CompliantNodeBuilder::kEsIrInputRequired, ""}};
        quantCfg.AddInput(DT_FLOAT, FORMAT_NCHW, fmapShape, "quant_x")
            .AddInput(DT_FLOAT, FORMAT_NCHW, fmapShape, "quant_y");
    } else {
        quantCfg.inputDefs = {{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}};
        quantCfg.AddInput(DT_FLOAT, FORMAT_NCHW, fmapShape, "quant_x");
    }
    quantCfg.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    quantCfg.AddOutput(DT_INT8, FORMAT_NCHW, fmapShape, "AscendQuant_y");
    if (cfg.setQuantScale) {
        quantCfg.SetAttr("scale", cfg.quantScale);
        quantCfg.SetAttr("offset", cfg.quantOffset);
    }
    builder.AddNode(quantCfg, {});
    builder.Connect(fmapProducer, 0, "AscendQuant", 0);
    if (cfg.quantTwoInputs) {
        builder.AddData(DataConfig::Basic("extra_data", DT_FLOAT, FORMAT_NCHW, fmapShape), false);
        builder.Connect("extra_data", 0, "AscendQuant", 1);
    }

    std::string quantOut = "AscendQuant";
    if (cfg.withPad) {
        builder.AddNode(MakePadNode(fmapShape, padOutShape), {});
        builder.Connect("AscendQuant", 0, "Pad", 0);
        quantOut = "Pad";
    }

    auto convCfg = Conv2DConfig::Basic("Conv2D", DT_INT8, DT_FLOAT, FORMAT_NCHW, convInShape, filterShape, outShape);
    if (cfg.withBias) {
        convCfg.WithBias(DT_INT32, {CO_OUT});
    }
    builder.AddConv2D(convCfg, false, false, cfg.withBias);
    builder.Connect(quantOut, 0, "Conv2D", 0);

    builder.AddData(DataConfig::Basic("weight_data", DT_FLOAT, FORMAT_NCHW, filterShape), false);
    builder.AddData(DataConfig::Basic("offset_data", DT_FLOAT, FORMAT_ND, {1}), false);
    builder.AddNode(MakeWeightQuantNode("AscendWeightQuant", filterShape), {});
    builder.Connect("weight_data", 0, "AscendWeightQuant", 0);
    builder.Connect("offset_data", 0, "AscendWeightQuant", 1);
    builder.Connect("AscendWeightQuant", 0, "Conv2D", 1);

    builder.AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT, FORMAT_NCHW, outShape, {CO_OUT}),
                             false, false);
    builder.Connect("Conv2D", 0, "AscendDequant", 0);
    builder.SetOutput("AscendDequant");
    auto graph = AttachDeqScaleConst(builder.Build(), {CO_OUT});

    if (cfg.withAippNode && cfg.attachAippAttr) {
        ge::AttrValue aippValue = BuildAippAttrValue(cfg.attrs);
        ge::GNode aippNode = builder.GetNode("Aipp");
        EXPECT_EQ(aippNode.SetAttr(ge::AscendString("aipp"), aippValue), ge::GRAPH_SUCCESS);
    }
    return graph;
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

// Test-visible subclass exposing protected hooks for direct error-path invocation.
class Conv2DQuantPassAccess : public Conv2DQuantProcessFusionPass {
public:
    void InitForTest() { InitMember(); }

    ge::Status ConvFusionPreImplForTest(ge::GraphPtr& graph, ge::GNode& convNode, ge::CustomPassContext& passContext)
    {
        return ConvFusionPreImpl(graph, convNode, passContext);
    }

    ge::Status GetCoValueForTest(const ge::GNodePtr& cubeNode, int64_t& co) { return GetCoValue(cubeNode, co); }

    ge::Status SetDataTypeOfNodesForTest(const ge::GNodePtr& cubeNode) { return SetDataTypeOfNodes(cubeNode); }
};

// Graph with a single Conv2D node built from a raw config (used by GetCoValue / SetDataTypeOfNodes error tests).
GraphPtr BuildSingleConvNodeGraph(const std::string& tag, const NodeConfig& convCfg, bool autoInputs,
                                  const std::vector<int>& autoInputPositions = {0, 1})
{
    TestGraph builder(tag);
    builder.SetSoc(SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510));
    builder.AddNode(convCfg, autoInputs ? autoInputPositions : std::vector<int>{});
    return builder.Build();
}

ge::Status RunPass(GraphPtr& graph, CustomPassContext& passContext)
{
    Conv2DQuantProcessFusionPass pass;
    passContext.SetPassName(FUSION_NAME.c_str());
    return pass.Run(graph, passContext);
}

class Conv2DQuantAippTest : public testing::Test {
protected:
    void SetUp() override
    {
        savedPlatform_ = CapturePlatformState();
        savedOptions_ = ge::ut_detail::GetOptionsMap();
    }

    void TearDown() override
    {
        ge::ut_detail::GetOptionsMap() = savedOptions_;
        RestorePlatformState(savedPlatform_);
    }

    void SetAippConfOption(const std::string& content)
    {
        const std::string path = WriteTempConfFile(content);
        ASSERT_FALSE(path.empty());
        confPaths_.push_back(path);
        ge::ut_detail::GetOptionsMap()[kAippConfOption] = path;
    }

    void SetAippConfOptionTo(const std::string& path) { ge::ut_detail::GetOptionsMap()[kAippConfOption] = path; }

    static std::string EnableContent() { return kFirstLayerQuantKey + ": true\n"; }

    PlatformState savedPlatform_;
    std::map<std::string, std::string> savedOptions_;
    std::vector<std::string> confPaths_;

    void TearDownPaths()
    {
        for (const auto& path : confPaths_) {
            (void)unlink(path.c_str());
        }
        confPaths_.clear();
    }

public:
    ~Conv2DQuantAippTest() override { TearDownPaths(); }
};
} // namespace

// ==========================================================================================
// AIPP adjust success path on DAV_2201: C<=16 initially rollback, AIPP first-conv upgrades to bias
// optimize; quant scale/offset rewritten, AIPP mean vec and _quant_scale_rate written back.
// ==========================================================================================
TEST_F(Conv2DQuantAippTest, AippAdjustBiasOptimizeMainPath)
{
    SetAippConfOption(EnableContent());
    AippChainCfg cfg;
    cfg.tag = "aipp_adjust_main";
    cfg.cDim = C_SMALL;
    cfg.withBias = false;
    cfg.soc = SocConfig("Ascend910B", "Ascend910B4_ut", "split", 2201);
    auto graph = BuildAippQuantChain(cfg);
    ASSERT_NE(graph, nullptr);

    CustomPassContext passContext;
    passContext.SetPassName(FUSION_NAME.c_str());
    EXPECT_EQ(RunPass(graph, passContext), ge::SUCCESS);

    // AIPP upgrade forces bias optimize even though C<=16
    auto hostOp = FindNodeByType(graph, "QuantBiasOptimization");
    ASSERT_NE(hostOp, nullptr);
    EXPECT_NE(FindNodeByType(graph, "AscendQuant"), nullptr);
    EXPECT_NE(FindNodeByType(graph, "AscendDequant"), nullptr);

    // quant rewritten by QuantParamRevise: newScale = 1/var_reci(2.0) = 0.5,
    // newOffset = mean(mean_chn + min_chn) - 128 = 14.0 - 128 = -114.0
    auto quant = FindNodeByType(graph, "AscendQuant");
    ASSERT_NE(quant, nullptr);
    ge::float32_t scale = -1.0F;
    ge::float32_t offset = 0.0F;
    bool needAdjust = false;
    ASSERT_EQ(quant->GetAttr(ge::AscendString("scale"), scale), ge::GRAPH_SUCCESS);
    ASSERT_EQ(quant->GetAttr(ge::AscendString("offset"), offset), ge::GRAPH_SUCCESS);
    ASSERT_EQ(quant->GetAttr(ge::AscendString("_aipp_quant_need_adjust"), needAdjust), ge::GRAPH_SUCCESS);
    EXPECT_NEAR(scale, 0.5F, 1e-6F);
    EXPECT_NEAR(offset, -114.0F, 1e-6F);
    EXPECT_TRUE(needAdjust);

    // dequant and host op receive _quant_scale_rate = newScale / oldScale = 0.5
    auto dequant = FindNodeByType(graph, "AscendDequant");
    ASSERT_NE(dequant, nullptr);
    ge::float32_t dequantRate = -1.0F;
    ASSERT_EQ(dequant->GetAttr(ge::AscendString("_quant_scale_rate"), dequantRate), ge::GRAPH_SUCCESS);
    EXPECT_NEAR(dequantRate, 0.5F, 1e-6F);
    ge::float32_t hostRate = -1.0F;
    ASSERT_EQ(hostOp->GetAttr(ge::AscendString("_quant_scale_rate"), hostRate), ge::GRAPH_SUCCESS);
    EXPECT_NEAR(hostRate, 0.5F, 1e-6F);

    // AIPP mean vec: round(mean+min-meanAipp)+128 = (125, 127, 129, 131)
    auto aipp = FindNodeByType(graph, "Aipp");
    ASSERT_NE(aipp, nullptr);
    std::vector<int64_t> meanVec;
    ASSERT_EQ(aipp->GetAttr(ge::AscendString("_aipp_quant_mean_vec"), meanVec), ge::GRAPH_SUCCESS);
    EXPECT_EQ(meanVec, (std::vector<int64_t>{125, 127, 129, 131}));

    // bias created from filter Co axis (16)
    auto conv = FindNodeByType(graph, "Conv2D");
    ASSERT_NE(conv, nullptr);
    ge::TensorDesc biasDesc;
    ASSERT_EQ(conv->GetInputDesc(2, biasDesc), ge::GRAPH_SUCCESS);
    EXPECT_EQ(biasDesc.GetDataType(), ge::DT_INT32);
    EXPECT_EQ(biasDesc.GetShape().GetDim(0), CO_OUT);
}

// ==========================================================================================
// AIPP adjust with min_chn/var_reci_chn stored as vector<float> (GetAippFloatValue vector branch),
// on DAV_1001 (also in AIPP_ADJUST_NEEDED_ARCHS) and with Pad between quant and conv.
// ==========================================================================================
TEST_F(Conv2DQuantAippTest, AippAdjustVectorFloatValuesWithPad)
{
    SetAippConfOption(EnableContent());
    AippChainCfg cfg;
    cfg.tag = "aipp_adjust_vector_pad";
    cfg.cDim = C_SMALL;
    cfg.withPad = true;
    cfg.withBias = true;
    cfg.soc = SocConfig("Ascend910A", "Ascend910A_ut", "split", 1001);
    cfg.attrs = MakeDefaultAippAttrs(4, false);
    auto graph = BuildAippQuantChain(cfg);
    ASSERT_NE(graph, nullptr);

    CustomPassContext passContext;
    passContext.SetPassName(FUSION_NAME.c_str());
    EXPECT_EQ(RunPass(graph, passContext), ge::SUCCESS);

    auto quant = FindNodeByType(graph, "AscendQuant");
    ASSERT_NE(quant, nullptr);
    ge::float32_t scale = -1.0F;
    ASSERT_EQ(quant->GetAttr(ge::AscendString("scale"), scale), ge::GRAPH_SUCCESS);
    EXPECT_NEAR(scale, 0.5F, 1e-6F);
    auto aipp = FindNodeByType(graph, "Aipp");
    ASSERT_NE(aipp, nullptr);
    std::vector<int64_t> meanVec;
    ASSERT_EQ(aipp->GetAttr(ge::AscendString("_aipp_quant_mean_vec"), meanVec), ge::GRAPH_SUCCESS);
    EXPECT_EQ(meanVec, (std::vector<int64_t>{125, 127, 129, 131}));
    // AIPP upgrade selects bias optimize: quant chain (and Pad) stay quantized
    auto pad = FindNodeByType(graph, "Pad");
    ASSERT_NE(pad, nullptr);
    ge::TensorDesc padInDesc;
    ASSERT_EQ(pad->GetInputDesc(0, padInDesc), ge::GRAPH_SUCCESS);
    EXPECT_EQ(padInDesc.GetDataType(), ge::DT_INT8);
}

// ==========================================================================================
// DAV_2002 explicitly does not support AIPP adjust: pre-impl returns early, C<=16 rollback stays.
// ==========================================================================================
TEST_F(Conv2DQuantAippTest, AippUnsupportedArch2002SkipsAdjust)
{
    SetAippConfOption(EnableContent());
    AippChainCfg cfg;
    cfg.tag = "aipp_arch_2002";
    cfg.cDim = C_SMALL;
    cfg.soc = SocConfig("Ascend310P3", "Ascend310P3_ut", "split", 2002);
    auto graph = BuildAippQuantChain(cfg);
    ASSERT_NE(graph, nullptr);

    CustomPassContext passContext;
    passContext.SetPassName(FUSION_NAME.c_str());
    EXPECT_EQ(RunPass(graph, passContext), ge::SUCCESS);
    EXPECT_EQ(FindNodeByType(graph, "AscendQuant"), nullptr);
    EXPECT_EQ(FindNodeByType(graph, "QuantBiasOptimization"), nullptr);
    EXPECT_NE(FindNodeByType(graph, "QuantWeightRollBack"), nullptr);
    auto aipp = FindNodeByType(graph, "Aipp");
    ASSERT_NE(aipp, nullptr);
    std::vector<int64_t> meanVec;
    EXPECT_NE(aipp->GetAttr(ge::AscendString("_aipp_quant_mean_vec"), meanVec), ge::GRAPH_SUCCESS);
    // quant attrs untouched
    auto quant = FindNodeByType(graph, "AscendQuant");
    EXPECT_EQ(quant, nullptr);
}

// ==========================================================================================
// Arch outside AIPP_ADJUST_NEEDED_ARCHS (3510): marked NO_NEED_ADJUST_TYPE; because mode check only
// tests != NONE_TYPE, rollback is still upgraded to bias optimize, but PostProc must not rewrite AIPP.
// ==========================================================================================
TEST_F(Conv2DQuantAippTest, AippNotNeededArch3510MarksNoAdjust)
{
    SetAippConfOption(EnableContent());
    AippChainCfg cfg;
    cfg.tag = "aipp_arch_3510";
    cfg.cDim = C_SMALL;
    cfg.soc = SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510);
    auto graph = BuildAippQuantChain(cfg);
    ASSERT_NE(graph, nullptr);

    CustomPassContext passContext;
    passContext.SetPassName(FUSION_NAME.c_str());
    EXPECT_EQ(RunPass(graph, passContext), ge::SUCCESS);
    EXPECT_NE(FindNodeByType(graph, "QuantBiasOptimization"), nullptr);
    auto aipp = FindNodeByType(graph, "Aipp");
    ASSERT_NE(aipp, nullptr);
    std::vector<int64_t> meanVec;
    EXPECT_NE(aipp->GetAttr(ge::AscendString("_aipp_quant_mean_vec"), meanVec), ge::GRAPH_SUCCESS);
}

// ==========================================================================================
// Arch query fails (no version/NpuArch resource): pre-impl leaves NONE_TYPE and C<=16 rollback stays.
// ==========================================================================================
TEST_F(Conv2DQuantAippTest, AippArchQueryFailureSkipsAdjust)
{
    SetAippConfOption(EnableContent());
    AippChainCfg cfg;
    cfg.tag = "aipp_arch_query_fail";
    cfg.cDim = C_SMALL;
    cfg.soc = SocConfig("Ascend9999", "Ascend9999", "split", 9999);
    cfg.dropNpuArchRes = true;
    auto graph = BuildAippQuantChain(cfg);
    ASSERT_NE(graph, nullptr);

    CustomPassContext passContext;
    passContext.SetPassName(FUSION_NAME.c_str());
    EXPECT_EQ(RunPass(graph, passContext), ge::SUCCESS);
    EXPECT_EQ(FindNodeByType(graph, "QuantBiasOptimization"), nullptr);
    EXPECT_NE(FindNodeByType(graph, "QuantWeightRollBack"), nullptr);
}

// ==========================================================================================
// AIPP config lookup failures: missing aipp attr, missing mean/min/var keys, and non-float values.
// ==========================================================================================
TEST_F(Conv2DQuantAippTest, AippCfgLookupFailureVariants)
{
    SetAippConfOption(EnableContent());
    enum class Variant { NO_AIPP_ATTR, MISSING_MEAN, MISSING_MIN, MISSING_VAR, MIN_WRONG_TYPE };
    const Variant variants[] = {Variant::NO_AIPP_ATTR, Variant::MISSING_MEAN, Variant::MISSING_MIN,
                                Variant::MISSING_VAR, Variant::MIN_WRONG_TYPE};
    for (const Variant variant : variants) {
        SCOPED_TRACE(static_cast<int>(variant));
        AippChainCfg cfg;
        cfg.tag = "aipp_cfg_fail_" + std::to_string(static_cast<int>(variant));
        cfg.cDim = C_SMALL;
        cfg.soc = SocConfig("Ascend910B", "Ascend910B4_ut", "split", 2201);
        cfg.attrs = MakeDefaultAippAttrs();
        switch (variant) {
            case Variant::NO_AIPP_ATTR:
                cfg.attachAippAttr = false;
                break;
            case Variant::MISSING_MEAN:
                cfg.attrs.erase("mean_chn_0");
                break;
            case Variant::MISSING_MIN:
                cfg.attrs.erase("min_chn_0");
                break;
            case Variant::MISSING_VAR:
                cfg.attrs.erase("var_reci_chn_0");
                break;
            case Variant::MIN_WRONG_TYPE:
                cfg.attrs["min_chn_0"] = {AippAttrSpec::Kind::INT, 7, 0.0f, {}};
                break;
        }
        auto graph = BuildAippQuantChain(cfg);
        ASSERT_NE(graph, nullptr);
        CustomPassContext passContext;
        passContext.SetPassName(FUSION_NAME.c_str());
        EXPECT_EQ(RunPass(graph, passContext), ge::SUCCESS);
        // No AIPP rewrite happened -> plain rollback for C<=16
        auto quant = FindNodeByType(graph, "AscendQuant");
        EXPECT_EQ(quant, nullptr);
        EXPECT_NE(FindNodeByType(graph, "QuantWeightRollBack"), nullptr);
        EXPECT_EQ(FindNodeByType(graph, "QuantBiasOptimization"), nullptr);
    }
}

// ==========================================================================================
// CheckAippVarChn false: var_reci values differ between channels -> skip adjust and rollback.
// ==========================================================================================
TEST_F(Conv2DQuantAippTest, AippVarChnMismatchSkipsAdjust)
{
    SetAippConfOption(EnableContent());
    AippChainCfg cfg;
    cfg.tag = "aipp_var_mismatch";
    cfg.cDim = C_SMALL;
    cfg.soc = SocConfig("Ascend910B", "Ascend910B4_ut", "split", 2201);
    cfg.attrs = MakeDefaultAippAttrs();
    cfg.attrs["var_reci_chn_1"] = {AippAttrSpec::Kind::FLOAT, 0, 3.0f, {}};
    auto graph = BuildAippQuantChain(cfg);
    ASSERT_NE(graph, nullptr);

    CustomPassContext passContext;
    passContext.SetPassName(FUSION_NAME.c_str());
    EXPECT_EQ(RunPass(graph, passContext), ge::SUCCESS);
    EXPECT_EQ(FindNodeByType(graph, "AscendQuant"), nullptr);
    EXPECT_EQ(FindNodeByType(graph, "QuantBiasOptimization"), nullptr);
    EXPECT_NE(FindNodeByType(graph, "QuantWeightRollBack"), nullptr);
}

// ==========================================================================================
// QuantParamRevise failure paths: qScale zero / non-finite / missing attribute -> pre-impl FAILED.
// ==========================================================================================
TEST_F(Conv2DQuantAippTest, AippQuantScaleInvalidFails)
{
    SetAippConfOption(EnableContent());
    struct ScaleCase {
        bool hasScale;
        float scale;
    };
    const ScaleCase cases[] = {
        {true, 0.0f},
        {true, std::numeric_limits<float>::quiet_NaN()},
        {false, 0.0f},
    };
    int index = 0;
    for (const auto& scaleCase : cases) {
        SCOPED_TRACE(index++);
        AippChainCfg cfg;
        cfg.tag = "aipp_scale_invalid_" + std::to_string(index);
        cfg.cDim = C_SMALL;
        cfg.soc = SocConfig("Ascend910B", "Ascend910B4_ut", "split", 2201);
        cfg.setQuantScale = scaleCase.hasScale;
        cfg.quantScale = scaleCase.scale;
        auto graph = BuildAippQuantChain(cfg);
        ASSERT_NE(graph, nullptr);
        CustomPassContext passContext;
        passContext.SetPassName(FUSION_NAME.c_str());
        EXPECT_EQ(RunPass(graph, passContext), ge::FAILED);
    }
}

// ==========================================================================================
// First-layer quantization disabled via config file: pre-impl returns SUCCESS without AIPP adjust.
// ==========================================================================================
TEST_F(Conv2DQuantAippTest, AippConfDisabledSkipsAdjust)
{
    SetAippConfOption(kFirstLayerQuantKey + ": false\n");
    AippChainCfg cfg;
    cfg.tag = "aipp_conf_disabled";
    cfg.cDim = C_SMALL;
    cfg.soc = SocConfig("Ascend910B", "Ascend910B4_ut", "split", 2201);
    auto graph = BuildAippQuantChain(cfg);
    ASSERT_NE(graph, nullptr);
    CustomPassContext passContext;
    passContext.SetPassName(FUSION_NAME.c_str());
    EXPECT_EQ(RunPass(graph, passContext), ge::SUCCESS);
    EXPECT_EQ(FindNodeByType(graph, "QuantBiasOptimization"), nullptr);
    EXPECT_NE(FindNodeByType(graph, "QuantWeightRollBack"), nullptr);
}

// ==========================================================================================
// Options enabled but structure not AIPP-adjustable: producer is not Aipp / quant has 2 inputs.
// ==========================================================================================
TEST_F(Conv2DQuantAippTest, AippPreImplSkipsNonAippOrMultiInputQuant)
{
    SetAippConfOption(EnableContent());
    {
        SCOPED_TRACE("non_aipp_producer");
        AippChainCfg cfg;
        cfg.tag = "preimpl_non_aipp";
        cfg.cDim = C_SMALL;
        cfg.withAippNode = false;
        cfg.soc = SocConfig("Ascend910B", "Ascend910B4_ut", "split", 2201);
        auto graph = BuildAippQuantChain(cfg);
        ASSERT_NE(graph, nullptr);
        CustomPassContext passContext;
        passContext.SetPassName(FUSION_NAME.c_str());
        EXPECT_EQ(RunPass(graph, passContext), ge::SUCCESS);
        // plain rollback, no AIPP upgrade
        EXPECT_EQ(FindNodeByType(graph, "QuantBiasOptimization"), nullptr);
        EXPECT_NE(FindNodeByType(graph, "QuantWeightRollBack"), nullptr);
    }
    {
        SCOPED_TRACE("quant_two_inputs");
        AippChainCfg cfg;
        cfg.tag = "preimpl_two_input_quant";
        cfg.cDim = C_SMALL;
        cfg.quantTwoInputs = true;
        cfg.soc = SocConfig("Ascend910B", "Ascend910B4_ut", "split", 2201);
        auto graph = BuildAippQuantChain(cfg);
        ASSERT_NE(graph, nullptr);
        CustomPassContext passContext;
        passContext.SetPassName(FUSION_NAME.c_str());
        EXPECT_EQ(RunPass(graph, passContext), ge::SUCCESS);
        EXPECT_EQ(FindNodeByType(graph, "QuantBiasOptimization"), nullptr);
        EXPECT_NE(FindNodeByType(graph, "QuantWeightRollBack"), nullptr);
    }
}

// ==========================================================================================
// ConvFusionPreImpl direct call with quantNode null: option enabled, no quant -> no adjust.
// ==========================================================================================
TEST_F(Conv2DQuantAippTest, PreImplQuantNodeNullNoAdjust)
{
    SetAippConfOption(EnableContent());
    Conv2DQuantPassAccess pass;
    pass.InitForTest();
    AippChainCfg cfg;
    cfg.tag = "preimpl_quant_null";
    cfg.cDim = C_SMALL;
    auto graph = BuildAippQuantChain(cfg);
    ASSERT_NE(graph, nullptr);
    auto conv = FindNodeByType(graph, "Conv2D");
    ASSERT_NE(conv, nullptr);
    CustomPassContext passContext;
    passContext.SetPassName(FUSION_NAME.c_str());
    EXPECT_EQ(pass.ConvFusionPreImplForTest(graph, *conv, passContext), ge::SUCCESS);
}

// ==========================================================================================
// GetCoValue direct error paths: missing filter desc, unsupported filter format (co=1),
// filter dims shorter than Co axis.
// ==========================================================================================
TEST_F(Conv2DQuantAippTest, GetCoValueErrorBranches)
{
    Conv2DQuantPassAccess pass;
    pass.InitForTest();
    const std::vector<int64_t> fmapShape = {1, C_LARGE, 8, 8};
    const std::vector<int64_t> filterShape = {CO_OUT, C_LARGE, 1, 1};
    const std::vector<int64_t> outShape = {1, CO_OUT, 8, 8};

    {
        SCOPED_TRACE("missing_filter_input_desc");
        NodeConfig cfg("Conv2D");
        cfg.opType = "Conv2D";
        cfg.inputDefs = {{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}};
        cfg.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
        cfg.AddInput(DT_INT8, FORMAT_NCHW, fmapShape, "x").AddOutput(DT_FLOAT, FORMAT_NCHW, outShape, "y");
        auto graph = BuildSingleConvNodeGraph("co_missing_filter", cfg, true, {0});
        ASSERT_NE(graph, nullptr);
        GNodePtr conv = graph->FindNodeByName(ge::AscendString("Conv2D"));
        ASSERT_NE(conv, nullptr);
        int64_t co = -1;
        EXPECT_EQ(pass.GetCoValueForTest(conv, co), ge::FAILED);
    }
    {
        SCOPED_TRACE("unsupported_filter_format");
        NodeConfig cfg("Conv2D");
        cfg.opType = "Conv2D";
        cfg.inputDefs = {{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                         {"filter", CompliantNodeBuilder::kEsIrInputRequired, ""}};
        cfg.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
        cfg.AddInput(DT_INT8, FORMAT_NCHW, fmapShape, "x")
            .AddInput(DT_INT8, FORMAT_ND, filterShape, "filter")
            .AddOutput(DT_FLOAT, FORMAT_NCHW, outShape, "y");
        auto graph = BuildSingleConvNodeGraph("co_unsupported_fmt", cfg, true, {0, 1});
        ASSERT_NE(graph, nullptr);
        GNodePtr conv = graph->FindNodeByName(ge::AscendString("Conv2D"));
        ASSERT_NE(conv, nullptr);
        int64_t co = -1;
        EXPECT_EQ(pass.GetCoValueForTest(conv, co), ge::SUCCESS);
        EXPECT_EQ(co, 1);
    }
    {
        SCOPED_TRACE("filter_dims_too_short");
        NodeConfig cfg("Conv2D");
        cfg.opType = "Conv2D";
        cfg.inputDefs = {{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                         {"filter", CompliantNodeBuilder::kEsIrInputRequired, ""}};
        cfg.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
        cfg.AddInput(DT_INT8, FORMAT_NCHW, fmapShape, "x")
            .AddInput(DT_INT8, FORMAT_NHWC, {CO_OUT, C_LARGE}, "filter")
            .AddOutput(DT_FLOAT, FORMAT_NCHW, outShape, "y");
        auto graph = BuildSingleConvNodeGraph("co_short_filter", cfg, true, {0, 1});
        ASSERT_NE(graph, nullptr);
        GNodePtr conv = graph->FindNodeByName(ge::AscendString("Conv2D"));
        ASSERT_NE(conv, nullptr);
        int64_t co = -1;
        EXPECT_EQ(pass.GetCoValueForTest(conv, co), ge::FAILED);
    }
}

// ==========================================================================================
// SetDataTypeOfNodes failure when the cube node has no output desc -> wrapped failure path.
// ==========================================================================================
TEST_F(Conv2DQuantAippTest, SetDataTypeOfNodesFailureBranch)
{
    Conv2DQuantPassAccess pass;
    pass.InitForTest();
    NodeConfig cfg("Conv2D");
    cfg.opType = "Conv2D";
    cfg.inputDefs = {};
    cfg.outputDefs = {};
    auto graph = BuildSingleConvNodeGraph("set_dtype_fail", cfg, false);
    ASSERT_NE(graph, nullptr);
    GNodePtr conv = graph->FindNodeByName(ge::AscendString("Conv2D"));
    ASSERT_NE(conv, nullptr);
    EXPECT_EQ(pass.SetDataTypeOfNodesForTest(conv), ge::FAILED);
}

// ==========================================================================================
// Base GetQuantProcessMode failure propagates through conv2d override: quant node missing input desc
// (or invalid format) -> MeetRequirements false -> graph unchanged.
// ==========================================================================================
TEST_F(Conv2DQuantAippTest, QuantProcessModeBaseFailureSkipsFusion)
{
    // quant input format has no C axis (ND): base GetQuantProcessMode returns FAILED.
    NodeConfig quantCfg("NoDescQuant");
    quantCfg.opType = "AscendQuant";
    quantCfg.inputDefs = {{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}};
    quantCfg.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    quantCfg.AddInput(DT_FLOAT16, FORMAT_ND, {1, C_LARGE, 8, 8}, "q_x")
        .AddOutput(DT_INT8, FORMAT_NCHW, {1, C_LARGE, 8, 8}, "y");
    TestGraph builder("mode_base_fail_graph");
    builder.SetSoc(SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510));
    builder.AddNode(quantCfg, {});
    auto convCfg = Conv2DConfig::Basic("Conv2D", DT_INT8, DT_FLOAT, FORMAT_NCHW, {1, C_LARGE, 8, 8},
                                       {CO_OUT, C_LARGE, 1, 1}, {1, CO_OUT, 8, 8});
    builder.AddConv2D(convCfg, false, true, false);
    builder.Connect("NoDescQuant", 0, "Conv2D", 0);
    builder.AddNode(MakeWeightQuantNode("AscendWeightQuant", {CO_OUT, C_LARGE, 1, 1}), {});
    builder.Connect("AscendWeightQuant", 0, "Conv2D", 1);
    builder.AddAscendDequant(
        AscendDequantConfig::Basic("AscendDequant", DT_FLOAT, FORMAT_NCHW, {1, CO_OUT, 8, 8}, {CO_OUT}), false, false);
    builder.Connect("Conv2D", 0, "AscendDequant", 0);
    builder.SetOutput("AscendDequant");
    auto noDescGraph = AttachDeqScaleConst(builder.Build(), {CO_OUT});
    ASSERT_NE(noDescGraph, nullptr);
    CustomPassContext ctx2;
    ctx2.SetPassName(FUSION_NAME.c_str());
    EXPECT_EQ(RunPass(noDescGraph, ctx2), static_cast<ge::Status>(CONV_NOT_CHANGED));
    EXPECT_NE(noDescGraph->FindNodeByName(ge::AscendString("NoDescQuant")), nullptr);
}

// ==========================================================================================
// Rollback with C>16 bias optimize where GetCoValue fails (filter dims shorter than Co axis):
// OptimizeMainProc fails -> ConvFusionReplaceImpl returns false -> Run returns FAILED.
// ==========================================================================================
TEST_F(Conv2DQuantAippTest, BiasOptimizeGetCoValueFailureReturnsFailed)
{
    TestGraph builder("co_fail_bias_opt");
    builder.SetSoc(SocConfig("Ascend950", "Ascend950PR_ut", "split", 3510));
    const std::vector<int64_t> fmapShape = {1, C_LARGE, 8, 8};
    const std::vector<int64_t> outShape = {1, CO_OUT, 8, 8};
    builder.AddAscendQuant(AscendQuantConfig::Basic("AscendQuant", DT_FLOAT, FORMAT_NCHW, fmapShape), true);
    NodeConfig convCfg("Conv2D");
    convCfg.opType = "Conv2D";
    convCfg.inputDefs = {{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                         {"filter", CompliantNodeBuilder::kEsIrInputRequired, ""},
                         {"bias", CompliantNodeBuilder::kEsIrInputOptional, ""},
                         {"offset_w", CompliantNodeBuilder::kEsIrInputOptional, ""}};
    convCfg.outputDefs = {{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}};
    convCfg.AddInput(DT_INT8, FORMAT_NCHW, fmapShape, "x")
        .AddInput(DT_INT8, FORMAT_NHWC, {CO_OUT, C_LARGE}, "filter")
        .AddOutput(DT_FLOAT, FORMAT_NCHW, outShape, "y")
        .SetAttr("strides", std::vector<int64_t>{1, 1, 1, 1})
        .SetAttr("pads", std::vector<int64_t>{0, 0, 0, 0})
        .SetAttr("dilations", std::vector<int64_t>{1, 1, 1, 1})
        .SetAttr("groups", int64_t(1))
        .SetAttr("data_format", std::string("NCHW"))
        .SetAttr("offset_x", int64_t(0));
    builder.AddNode(convCfg, {});
    builder.Connect("AscendQuant", 0, "Conv2D", 0);
    builder.AddNode(MakeWeightQuantNode("AscendWeightQuant", {CO_OUT, C_LARGE}), {});
    builder.Connect("AscendWeightQuant", 0, "Conv2D", 1);
    builder.AddAscendDequant(AscendDequantConfig::Basic("AscendDequant", DT_FLOAT, FORMAT_NCHW, outShape, {CO_OUT}),
                             false, false);
    builder.Connect("Conv2D", 0, "AscendDequant", 0);
    builder.SetOutput("AscendDequant");
    auto graph = AttachDeqScaleConst(builder.Build(), {CO_OUT});
    ASSERT_NE(graph, nullptr);
    CustomPassContext passContext;
    passContext.SetPassName(FUSION_NAME.c_str());
    EXPECT_EQ(RunPass(graph, passContext), ge::FAILED);
}

} // namespace Ops
