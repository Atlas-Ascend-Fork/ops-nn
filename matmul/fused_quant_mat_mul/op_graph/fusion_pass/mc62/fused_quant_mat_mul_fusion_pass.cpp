/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "fused_quant_mat_mul_fusion_pass.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "acl/acl_rt.h"
#include "common/inc/error_util.h"
#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "platform/platform_info.h"

#include "version/ge-compiler_version.h"

namespace ops {
namespace {
using namespace ge;
using Builder = ge::es::CompliantNodeBuilder;
constexpr char PASS_NAME[] = "FusedQuantMatMulFusionPass";
constexpr int32_t TARGET_VERSION = 90200000;

// QBMMV3 input ports (proto): x1, x2, scale, offset, bias, pertoken_scale.
constexpr int64_t V3_X1 = 0;
constexpr int64_t V3_X2 = 1;
constexpr int64_t V3_SCALE = 2;
constexpr int64_t V3_BIAS = 4;
// QBMMV4 input ports: x1, x2, bias, x1_scale, x2_scale, y_scale, ... .
constexpr int64_t V4_X1 = 0;
constexpr int64_t V4_X2 = 1;
constexpr int64_t V4_BIAS = 2;
constexpr int64_t V4_X2_SCALE = 4;
constexpr int64_t V4_Y_SCALE = 5;
// FusedQuantMatMul input ports: x1, x2, bias, x1_scale, x2_scale, y_scale, ... .
constexpr int64_t FQMM_X1 = 0;
constexpr int64_t FQMM_X2 = 1;
constexpr int64_t FQMM_BIAS = 2;
constexpr int64_t FQMM_X2_SCALE = 4;
constexpr int64_t FQMM_Y_SCALE = 5;
// FixPipe scale-word encoding, aligned with MatmulQuantToFixpipeFusionPass.
constexpr uint32_t SCALE_MASK = 0xffffe000U;
constexpr uint64_t OFFSET_MASK = 0x00001fe000000000ULL;
constexpr uint64_t OFFSET_SIGN = 0x0000200000000000ULL;
constexpr uint64_t SIGN_FLAG = 0x0000400000000000ULL;
constexpr uint32_t OFFSET_SHIFT = 37;

bool IsNodeType(const GNode& node, const char* type)
{
    AscendString actual;
    return node.GetType(actual) == GRAPH_SUCCESS && actual == type;
}

std::string GetNodeName(const GNode& node)
{
    AscendString name;
    (void)node.GetName(name);
    return name.GetString() == nullptr ? "" : name.GetString();
}

std::pair<GNodePtr, int32_t> GetInputSource(const GNode& node, int64_t port)
{
    if (port < 0) {
        return {nullptr, 0};
    }
    const auto input = node.GetInDataNodesAndPortIndexs(port);
    return {input.first, static_cast<int32_t>(input.second)};
}

bool IsTargetVersion()
{
    int32_t version = 0;
    char component[] = "ge-compiler";
    return aclsysGetVersionNum(component, &version) == 0 && version >= TARGET_VERSION;
}

// Same soc gate as the canndev pass: DAV_RESV (Intrinsic_mmad contains s8s4).
bool PlatformSupportsFusion()
{
    fe::PlatformInfo platform;
    fe::OptionalInfo optional;
    (void)fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform, optional);
    const auto it = platform.ai_core_intrinsic_dtype_map.find("Intrinsic_mmad");
    return it != platform.ai_core_intrinsic_dtype_map.end() &&
           std::find(it->second.begin(), it->second.end(), "s8s4") != it->second.end();
}

// Prepared per candidate; shared by MeetRequirements and Replacement.
struct FusionMatch {
    GNode qbmm;
    GNode relu;
    GNode quant;
    bool isThreeNodePattern = false;
    bool isV4 = false;
    bool isPergroup = false;
    bool transposeA = false;
    bool transposeB = false;
    TensorDesc x1Desc;
    TensorDesc x2Desc;
    TensorDesc scaleDesc;
    TensorDesc biasDesc;
    TensorDesc outputDesc;
    std::vector<uint64_t> encodedScale;
};

int64_t ScalePort(const FusionMatch& match) { return match.isV4 ? V4_X2_SCALE : V3_SCALE; }

int64_t BiasPort(const FusionMatch& match) { return match.isV4 ? V4_BIAS : V3_BIAS; }

// Read the qbmm scale constant weights (perchannel re-encode path only; the pergroup
// branch passes the tensor through and never reads it here).
bool ReadScaleWeights(const GNode& qbmm, int64_t port, Tensor& weights)
{
    const auto source = GetInputSource(qbmm, port).first;
    if (!source) {
        return false;
    }
    if (IsNodeType(*source, "Const") || IsNodeType(*source, "Constant")) {
        return source->GetAttr("value", weights) == GRAPH_SUCCESS && weights.GetData() != nullptr;
    }
    return false;
}

// canndev ProcessScaleElement equivalent: FixPipe scale word x quant scale re-encode.
bool EncodeScaleElement(uint64_t qbmmScale, float quantScale, float quantOffset, uint64_t& out)
{
    uint32_t dequantScale = static_cast<uint32_t>(qbmmScale) & SCALE_MASK;
    float deqScale = 0;
    std::memcpy(&deqScale, &dequantScale, sizeof(deqScale));
    const float product = deqScale * quantScale;
    uint32_t bits = 0;
    std::memcpy(&bits, &product, sizeof(bits));
    uint64_t word = static_cast<uint64_t>(bits & SCALE_MASK);
    const int64_t offset = static_cast<int64_t>(std::round(quantOffset));
    word |= (static_cast<uint64_t>(offset) << OFFSET_SHIFT) & OFFSET_MASK;
    if (quantOffset < 0) {
        word |= OFFSET_SIGN;
    }
    out = word | SIGN_FLAG;
    return true;
}

bool PrepareFusionMatch(FusionMatch& match)
{
    if (match.qbmm.GetInputDesc(0, match.x1Desc) != GRAPH_SUCCESS ||
        match.qbmm.GetInputDesc(1, match.x2Desc) != GRAPH_SUCCESS ||
        match.qbmm.GetInputDesc(ScalePort(match), match.scaleDesc) != GRAPH_SUCCESS ||
        match.qbmm.GetOutputDesc(0, match.outputDesc) != GRAPH_SUCCESS) {
        OPS_LOG_I(PASS_NAME, "[FQM_REJECT] node[%s] desc read failed.", GetNodeName(match.qbmm).c_str());
        return false;
    }
    const auto biasSource = GetInputSource(match.qbmm, BiasPort(match));
    if (biasSource.first && match.qbmm.GetInputDesc(BiasPort(match), match.biasDesc) != GRAPH_SUCCESS) {
        OPS_LOG_I(PASS_NAME, "[FQM_REJECT] node[%s] bias desc read failed.", GetNodeName(match.qbmm).c_str());
        return false;
    }
    // A qbmmv4 with y_scale already carries the requant before relu; fusing a further
    // Relu would reorder requant/relu - reject defensively.
    if (match.isV4 && GetInputSource(match.qbmm, V4_Y_SCALE).first) {
        OPS_LOG_I(PASS_NAME,
                  "[FQM_REJECT] node[%s] is a v4 with y_scale: relu-after-requant is a semantic "
                  "reorder; the amct graph never produces this shape.",
                  GetNodeName(match.qbmm).c_str());
        return false;
    }
    // Dtype contract: A8W8 and A8W4 with FP16/INT8 output; the fqmm checker and the info
    // library stay the combination authority downstream.
    const auto x2Type = match.x2Desc.GetDataType();
    if (match.x1Desc.GetDataType() != DT_INT8 || (x2Type != DT_INT8 && x2Type != DT_INT4)) {
        OPS_LOG_I(PASS_NAME,
                  "[FQM_REJECT] node[%s] dtype contract: x1 dtype=%d (need INT8), x2 dtype=%d (need INT8/INT4).",
                  GetNodeName(match.qbmm).c_str(), static_cast<int32_t>(match.x1Desc.GetDataType()),
                  static_cast<int32_t>(x2Type));
        return false;
    }
    const DataType outType = match.outputDesc.GetDataType();
    if (outType != DT_FLOAT16 && outType != DT_INT8) {
        OPS_LOG_I(PASS_NAME, "[FQM_REJECT] node[%s] output dtype=%d (need FP16/INT8).", GetNodeName(match.qbmm).c_str(),
                  static_cast<int32_t>(outType));
        return false;
    }
    if (match.qbmm.GetAttr("transpose_x1", match.transposeA) != GRAPH_SUCCESS ||
        match.qbmm.GetAttr("transpose_x2", match.transposeB) != GRAPH_SUCCESS) {
        OPS_LOG_I(PASS_NAME, "[FQM_REJECT] node[%s] transpose attr read failed.", GetNodeName(match.qbmm).c_str());
        return false;
    }
    // Pergroup recognition: the multi-dim FP32 deq_scale produced by pass1 (amct A8W8/A8W4
    // per-group quantization emits FP32; a UINT64 multi-dim qbmmv3 scale - the retained
    // single-operator capability - does not match and is never fused here).
    match.isPergroup = match.scaleDesc.GetDataType() == DT_FLOAT && match.scaleDesc.GetShape().GetDims().size() >= 2;
    if (match.isPergroup) {
        int64_t groupSize = 0;
        if (match.qbmm.GetAttr("group_size", groupSize) != GRAPH_SUCCESS || groupSize <= 0) {
            OPS_LOG_I(PASS_NAME,
                      "[FQM_REJECT] node[%s] pergroup qbmm lacks a positive group_size attr (pass1 must relay it).",
                      GetNodeName(match.qbmm).c_str());
            return false;
        }
        // Pergroup bias is FP16/FP32 [N] (AIV epilogue domain; FP32 loads straight into the
        // FP32 UB buffer without a cast), carried through unchanged.
        if (biasSource.first && match.biasDesc.GetDataType() != DT_FLOAT16 &&
            match.biasDesc.GetDataType() != DT_FLOAT) {
            OPS_LOG_I(PASS_NAME, "[FQM_REJECT] node[%s] pergroup bias dtype=%d (need FP16/FP32).",
                      GetNodeName(match.qbmm).c_str(), static_cast<int32_t>(match.biasDesc.GetDataType()));
            return false;
        }
        // Pergroup requant rides on the FP32[1] y_scale = 1 / AscendQuant.scale: a
        // non-finite or zero scale has no valid multiplier, and a non-zero offset has
        // no carrier (y_scale is a pure multiplier). A negative scale stays admissible;
        // the sign semantics are owned by the upstream graph. The two-node relu-only
        // form still fuses when this rejects.
        if (match.isThreeNodePattern) {
            float quantScale = 0;
            float quantOffset = 0;
            if (match.quant.GetAttr("scale", quantScale) != GRAPH_SUCCESS ||
                match.quant.GetAttr("offset", quantOffset) != GRAPH_SUCCESS || !std::isfinite(quantScale) ||
                quantScale == 0.0f || quantOffset != 0.0f) {
                OPS_LOG_I(PASS_NAME,
                          "[FQM_REJECT] node[%s] pergroup requant attr invalid: quant scale=%f (need finite non-zero), "
                          "offset=%f (need 0 - y_scale has no offset carrier).",
                          GetNodeName(match.qbmm).c_str(), quantScale, quantOffset);
                return false;
            }
        }
        OPS_LOG_I(
            PASS_NAME, "[FQM_MATCH] node[%s] pergroup relu fusion accepted: x2 dtype=%d, groupSize=%ld, y dtype=%d.",
            GetNodeName(match.qbmm).c_str(), static_cast<int32_t>(x2Type), groupSize, static_cast<int32_t>(outType));
        return true;
    }
    // Perchannel (canndev parity): 1D scale, INT32 bias (FixPipe domain).
    if (match.scaleDesc.GetShape().GetDims().size() != 1) {
        OPS_LOG_I(PASS_NAME, "[FQM_REJECT] node[%s] non-pergroup scale rank=%zu (perchannel needs 1-D).",
                  GetNodeName(match.qbmm).c_str(), match.scaleDesc.GetShape().GetDims().size());
        return false;
    }
    if (biasSource.first && match.biasDesc.GetDataType() != DT_INT32) {
        OPS_LOG_I(PASS_NAME, "[FQM_REJECT] node[%s] perchannel bias dtype=%d (need INT32).",
                  GetNodeName(match.qbmm).c_str(), static_cast<int32_t>(match.biasDesc.GetDataType()));
        return false;
    }
    if (match.isThreeNodePattern) {
        Tensor weights;
        float quantScale = 0;
        float quantOffset = 0;
        if (!ReadScaleWeights(match.qbmm, ScalePort(match), weights) ||
            match.quant.GetAttr("scale", quantScale) != GRAPH_SUCCESS ||
            match.quant.GetAttr("offset", quantOffset) != GRAPH_SUCCESS || !std::isfinite(quantScale) ||
            quantScale <= 0.0f) {
            OPS_LOG_I(PASS_NAME,
                      "[FQM_REJECT] node[%s] perchannel requant scale encode failed (quant scale=%f, offset=%f).",
                      GetNodeName(match.qbmm).c_str(), quantScale, quantOffset);
            return false;
        }
        const size_t count = weights.GetSize() / sizeof(uint64_t);
        match.encodedScale.resize(count);
        for (size_t i = 0; i < count; ++i) {
            uint64_t element = 0;
            std::memcpy(&element, weights.GetData() + i * sizeof(uint64_t), sizeof(element));
            if (!EncodeScaleElement(element, quantScale, quantOffset, match.encodedScale[i])) {
                return false;
            }
        }
    }
    return true;
}

Status ConnectInput(const GraphPtr& graph, GNode& source, int64_t sourcePort, GNode& target, int64_t targetPort,
                    const TensorDesc& desc)
{
    if (target.UpdateInputDesc(targetPort, desc) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    return graph->AddDataEdge(source, sourcePort, target, targetPort);
}

GNode CreateFusedQuantMatMul(const GraphPtr& graph, const FusionMatch& match, DataType outputType)
{
    TensorDesc outputDesc(match.outputDesc.GetShape(), FORMAT_ND, outputType);
    outputDesc.SetOriginShape(outputDesc.GetShape());
    outputDesc.SetOriginFormat(FORMAT_ND);
    return Builder(graph.get())
        .OpType("FusedQuantMatMul")
        .Name((GetNodeName(match.qbmm) + "_to_FusedQuantMatMul").c_str())
        .IrDefInputs({{"x1", Builder::kEsIrInputRequired, ""},
                      {"x2", Builder::kEsIrInputRequired, ""},
                      {"bias", Builder::kEsIrInputOptional, ""},
                      {"x1_scale", Builder::kEsIrInputOptional, ""},
                      {"x2_scale", Builder::kEsIrInputOptional, ""},
                      {"y_scale", Builder::kEsIrInputOptional, ""},
                      {"x1_offset", Builder::kEsIrInputOptional, ""},
                      {"x2_offset", Builder::kEsIrInputOptional, ""},
                      {"y_offset", Builder::kEsIrInputOptional, ""},
                      {"x2_table", Builder::kEsIrInputOptional, ""},
                      {"x3", Builder::kEsIrInputOptional, ""}})
        .IrDefOutputs({{"y", Builder::kEsIrOutputRequired, ""}})
        .InstanceOutputDataType("y", outputType)
        .InstanceOutputShape("y", outputDesc.GetShape().GetDims())
        .InstanceOutputFormat("y", FORMAT_ND)
        .Build();
}

Status SetFusedAttrs(const FusionMatch& match, GNode& target, DataType outputType)
{
    int64_t groupSize = 0;
    if (match.isPergroup && match.qbmm.GetAttr("group_size", groupSize) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    // GNode::SetAttr takes mutable references in older public SDK headers.
    bool transposeA = match.transposeA;
    bool transposeB = match.transposeB;
    int64_t outputDtype = static_cast<int64_t>(outputType);
    AscendString fusedOpType("relu");
    if (target.UpdateOutputDesc(0, TensorDesc(match.outputDesc.GetShape(), FORMAT_ND, outputType)) != GRAPH_SUCCESS ||
        target.SetAttr("transpose_x1", transposeA) != GRAPH_SUCCESS ||
        target.SetAttr("transpose_x2", transposeB) != GRAPH_SUCCESS ||
        target.SetAttr("dtype", outputDtype) != GRAPH_SUCCESS ||
        target.SetAttr("group_size", groupSize) != GRAPH_SUCCESS ||
        target.SetAttr("fused_op_type", fusedOpType) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}

// Pergroup requant: FP32[1] per-tensor multiplier = AscendQuant.scale. E2E verification
// settled the F2 question: amct's scale attribute IS the multiplier (the fqmm epilogue
// applies it as x * y_scale), so it passes through verbatim - no reciprocal. Aligned with
// MatmulQuantToFixpipeFusionPass::CreateRequantScaleConst.
Status CreateRequantScaleConst(const GraphPtr& graph, const FusionMatch& match, GNode& constant)
{
    TensorDesc desc(Shape({1}), FORMAT_ND, DT_FLOAT);
    desc.SetOriginShape(desc.GetShape());
    desc.SetOriginFormat(FORMAT_ND);
    float quantScale = 0;
    if (match.quant.GetAttr("scale", quantScale) != GRAPH_SUCCESS || !std::isfinite(quantScale) || quantScale == 0.0f) {
        return GRAPH_FAILED;
    }
    const float multiplier = quantScale;
    constant = Builder(graph.get())
                   .OpType("Const")
                   .Name((GetNodeName(match.qbmm) + "_fqmm_y_scale").c_str())
                   .IrDefOutputs({{"y", Builder::kEsIrOutputRequired, ""}})
                   .InstanceOutputDataType("y", DT_FLOAT)
                   .InstanceOutputShape("y", {1})
                   .InstanceOutputFormat("y", FORMAT_ND)
                   .Build();
    uint8_t multiplierBytes[sizeof(multiplier)] = {};
    std::memcpy(multiplierBytes, &multiplier, sizeof(multiplier));
    Tensor value(desc, multiplierBytes, sizeof(multiplier));
    if (constant.SetAttr("value", value) != GRAPH_SUCCESS || constant.UpdateOutputDesc(0, desc) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}

// Perchannel requant: re-encoded FixPipe scale word (canndev UpdateQuantParamsWithPostQuant).
Status CreateEncodedScale(const GraphPtr& graph, const FusionMatch& match, GNode& constant)
{
    TensorDesc desc(Shape({static_cast<int64_t>(match.encodedScale.size())}), FORMAT_ND, DT_UINT64);
    desc.SetOriginShape(desc.GetShape());
    desc.SetOriginFormat(FORMAT_ND);
    constant = Builder(graph.get())
                   .OpType("Const")
                   .Name((GetNodeName(match.qbmm) + "_fqmm_new_scale").c_str())
                   .IrDefOutputs({{"y", Builder::kEsIrOutputRequired, ""}})
                   .InstanceOutputDataType("y", DT_UINT64)
                   .InstanceOutputShape("y", desc.GetShape().GetDims())
                   .InstanceOutputFormat("y", FORMAT_ND)
                   .Build();
    std::vector<uint8_t> scaleBytes(match.encodedScale.size() * sizeof(uint64_t));
    std::memcpy(scaleBytes.data(), match.encodedScale.data(), scaleBytes.size());
    Tensor value(desc, scaleBytes.data(), scaleBytes.size());
    if (constant.SetAttr("value", value) != GRAPH_SUCCESS || constant.UpdateOutputDesc(0, desc) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}
} // namespace

// Only unused-Const cleanup needs graph-run state.
struct FusedQuantMatMulFusionPass::RunState {
    GraphPtr graph;
    std::vector<std::pair<std::string, std::string>> constInputs;

    explicit RunState(const GraphPtr& source) : graph(source) {}

    void TrackConstInputs(const FusionMatch& match)
    {
        const auto owner = GetNodeName(match.qbmm);
        const auto scaleSource = GetInputSource(match.qbmm, ScalePort(match)).first;
        if (scaleSource && (IsNodeType(*scaleSource, "Const") || IsNodeType(*scaleSource, "Constant"))) {
            constInputs.emplace_back(owner, GetNodeName(*scaleSource));
        }
    }

    Status RemoveUnusedConstInputs()
    {
        for (const auto& input : constInputs) {
            if (graph->FindNodeByName(input.first.c_str())) {
                continue;
            }
            auto node = graph->FindNodeByName(input.second.c_str());
            if (!node) {
                continue;
            }
            bool used = !node->GetOutControlNodes().empty();
            for (size_t output = 0; output < node->GetOutputsSize(); ++output) {
                used = used || !node->GetOutDataNodesAndPortIndexs(output).empty();
            }
            if (!used && graph->RemoveNode(*node) != GRAPH_SUCCESS) {
                return GRAPH_FAILED;
            }
        }
        return GRAPH_SUCCESS;
    }
};

std::vector<ge::fusion::PatternUniqPtr> FusedQuantMatMulFusionPass::Patterns()
{
    std::vector<ge::fusion::PatternUniqPtr> patterns;
    for (bool three : {true, false}) {
        for (const auto* qbmmType : {"QuantBatchMatmulV3", "QuantBatchMatmulV4"}) {
            // The optional bias needs both variants: a pattern with the bias input always
            // connected cannot match a bias-less qbmm node.
            for (bool bias : {false, true}) {
                ge::es::EsGraphBuilder builder(three ? "qbmm_relu_quant" : "qbmm_relu");
                auto* graph = builder.GetCGraphBuilder()->GetGraph();
                auto x1 = builder.CreateInput(0);
                auto x2 = builder.CreateInput(1);
                auto scale = builder.CreateInput(2);
                auto optionalBias = bias ? builder.CreateInput(3) : ge::es::EsTensorHolder(nullptr);
                const bool isV4 = std::strcmp(qbmmType, "QuantBatchMatmulV4") == 0;
                Builder qbmmBuilder(graph);
                qbmmBuilder.Name("qbmm").OpType(qbmmType);
                if (isV4) {
                    qbmmBuilder.IrDefInputs({{"x1", Builder::kEsIrInputRequired, ""},
                                             {"x2", Builder::kEsIrInputRequired, ""},
                                             {"bias", Builder::kEsIrInputOptional, ""},
                                             {"x1_scale", Builder::kEsIrInputOptional, ""},
                                             {"x2_scale", Builder::kEsIrInputOptional, ""},
                                             {"y_scale", Builder::kEsIrInputOptional, ""},
                                             {"x1_offset", Builder::kEsIrInputOptional, ""},
                                             {"x2_offset", Builder::kEsIrInputOptional, ""},
                                             {"y_offset", Builder::kEsIrInputOptional, ""},
                                             {"x2_table", Builder::kEsIrInputOptional, ""}});
                } else {
                    qbmmBuilder.IrDefInputs({{"x1", Builder::kEsIrInputRequired, ""},
                                             {"x2", Builder::kEsIrInputRequired, ""},
                                             {"scale", Builder::kEsIrInputRequired, ""},
                                             {"offset", Builder::kEsIrInputOptional, ""},
                                             {"bias", Builder::kEsIrInputOptional, ""},
                                             {"pertoken_scale", Builder::kEsIrInputOptional, ""}});
                }
                auto qbmm = qbmmBuilder.IrDefOutputs({{"y", Builder::kEsIrOutputRequired, ""}}).Build();
                graph->AddDataEdge(*x1.GetProducer(), 0, qbmm, 0);
                graph->AddDataEdge(*x2.GetProducer(), 0, qbmm, 1);
                if (isV4) {
                    if (bias) {
                        graph->AddDataEdge(*optionalBias.GetProducer(), 0, qbmm, V4_BIAS);
                    }
                    graph->AddDataEdge(*scale.GetProducer(), 0, qbmm, V4_X2_SCALE);
                } else {
                    graph->AddDataEdge(*scale.GetProducer(), 0, qbmm, V3_SCALE);
                    if (bias) {
                        graph->AddDataEdge(*optionalBias.GetProducer(), 0, qbmm, V3_BIAS);
                    }
                }
                auto relu = Builder(graph)
                                .Name("relu")
                                .OpType("Relu")
                                .IrDefInputs({{"x", Builder::kEsIrInputRequired, ""}})
                                .IrDefOutputs({{"y", Builder::kEsIrOutputRequired, ""}})
                                .Build();
                graph->AddDataEdge(qbmm, 0, relu, 0);
                auto tail = relu;
                if (three) {
                    tail = Builder(graph)
                               .Name("quant")
                               .OpType("AscendQuant")
                               .IrDefInputs({{"x", Builder::kEsIrInputRequired, ""}})
                               .IrDefOutputs({{"y", Builder::kEsIrOutputRequired, ""}})
                               .Build();
                    graph->AddDataEdge(relu, 0, tail, 0);
                }
                auto output = ge::es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(tail, 0));
                auto patternGraph = builder.BuildAndReset({output});
                auto pattern = std::make_unique<ge::fusion::Pattern>(std::move(*patternGraph));
                pattern->CaptureTensor({qbmm, 0}).CaptureTensor({relu, 0});
                if (three) {
                    pattern->CaptureTensor({tail, 0});
                }
                patterns.push_back(std::move(pattern));
            }
        }
    }
    return patterns;
}

namespace {
std::unique_ptr<FusionMatch> ReadPatternMatch(const std::unique_ptr<ge::fusion::MatchResult>& result)
{
    ge::fusion::NodeIo qbmm, relu, quant;
    if (!result || result->GetCapturedTensor(0, qbmm) != GRAPH_SUCCESS ||
        result->GetCapturedTensor(1, relu) != GRAPH_SUCCESS) {
        return nullptr;
    }
    AscendString name;
    result->GetPatternGraph().GetName(name);
    const std::string patternName = name.GetString() == nullptr ? "" : name.GetString();
    const bool three = patternName == "qbmm_relu_quant";
    quant = relu;
    if (three && result->GetCapturedTensor(2, quant) != GRAPH_SUCCESS) {
        return nullptr;
    }
    auto match = std::make_unique<FusionMatch>();
    match->qbmm = qbmm.node;
    match->relu = relu.node;
    match->quant = quant.node;
    match->isThreeNodePattern = three;
    AscendString type;
    match->isV4 = match->qbmm.GetType(type) == GRAPH_SUCCESS && type == "QuantBatchMatmulV4";
    return match;
}
} // namespace

bool FusedQuantMatMulFusionPass::MeetRequirements(const std::unique_ptr<ge::fusion::MatchResult>& result)
{
    auto match = ReadPatternMatch(result);
    if (!match || !state_ || !state_->graph) {
        return false;
    }
    if (!PlatformSupportsFusion()) {
        return false;
    }
    // The qbmm output feeds the Relu alone; a Relu with extra consumers cannot host the
    // AscendQuant fusion (canndev CheckMultiOutputNode semantics) - the two-node variant
    // with the Relu output as the boundary still fuses in that case.
    if (match->qbmm.GetOutDataNodesAndPortIndexs(0).size() != 1) {
        return false;
    }
    if (match->isThreeNodePattern && match->relu.GetOutDataNodesAndPortIndexs(0).size() != 1) {
        return false;
    }
    return PrepareFusionMatch(*match);
}

ge::fusion::GraphUniqPtr FusedQuantMatMulFusionPass::Replacement(const std::unique_ptr<ge::fusion::MatchResult>& result)
{
    auto match = ReadPatternMatch(result);
    if (!match || !state_ || !PrepareFusionMatch(*match)) {
        return nullptr;
    }
    auto boundary = result->ToSubgraphBoundary();
    std::vector<ge::fusion::SubgraphInput> inputs;
    if (!boundary || boundary->GetAllInputs(inputs) != GRAPH_SUCCESS) {
        return nullptr;
    }
    // Boundary order follows Patterns: x1, x2, scale, optional bias.
    if (inputs.size() != 3U && inputs.size() != 4U) {
        return nullptr;
    }
    // Three-node fusion forces the INT8 output (canndev parity); the two-node form keeps
    // the qbmm output dtype (FP16 for the pergroup baseline).
    DataType outputType = match->isThreeNodePattern ? DT_INT8 : match->outputDesc.GetDataType();
    ge::es::EsGraphBuilder builder("fqmm_replacement");
    auto graph = std::shared_ptr<Graph>(builder.GetCGraphBuilder()->GetGraph(), [](Graph*) {});
    auto target = CreateFusedQuantMatMul(graph, *match, outputType);
    if (SetFusedAttrs(*match, target, outputType) != GRAPH_SUCCESS) {
        return nullptr;
    }
    if (ConnectInput(graph, *builder.CreateInput(0).GetProducer(), 0, target, FQMM_X1, match->x1Desc) !=
            GRAPH_SUCCESS ||
        ConnectInput(graph, *builder.CreateInput(1).GetProducer(), 0, target, FQMM_X2, match->x2Desc) !=
            GRAPH_SUCCESS) {
        return nullptr;
    }
    const bool hasBias = GetInputSource(match->qbmm, BiasPort(*match)).first != nullptr;
    if (hasBias && inputs.size() != 4U) {
        return nullptr;
    }
    if (hasBias && ConnectInput(graph, *builder.CreateInput(3).GetProducer(), 0, target, FQMM_BIAS, match->biasDesc) !=
                       GRAPH_SUCCESS) {
        return nullptr;
    }
    if (match->isPergroup) {
        // Multi-dim deq_scale passes through at x2_scale untouched; requant, when present,
        // rides on the FP32[1] y_scale (AIV domain) instead of a re-encoded scale word.
        if (ConnectInput(graph, *builder.CreateInput(2).GetProducer(), 0, target, FQMM_X2_SCALE, match->scaleDesc) !=
            GRAPH_SUCCESS) {
            return nullptr;
        }
        if (match->isThreeNodePattern) {
            GNode yScale;
            TensorDesc yScaleDesc;
            if (CreateRequantScaleConst(graph, *match, yScale) != GRAPH_SUCCESS ||
                yScale.GetOutputDesc(0, yScaleDesc) != GRAPH_SUCCESS ||
                ConnectInput(graph, yScale, 0, target, FQMM_Y_SCALE, yScaleDesc) != GRAPH_SUCCESS) {
                return nullptr;
            }
            bool multi = true;
            target.SetAttr("_datadump_is_multiop", multi);
            yScale.SetAttr("_datadump_is_multiop", multi);
        }
    } else if (match->isThreeNodePattern) {
        // Perchannel requant: deq_scale x quant_scale re-encoded into a new UINT64 const.
        // The scale boundary slot (input 2) is created but left unwired: the boundary maps
        // positionally and the ES builder rejects non-continuous input indexes, so dropping
        // the slot while the bias keeps index 3 breaks the requant+bias form.
        (void)builder.CreateInput(2);
        GNode scale;
        TensorDesc scaleDesc;
        if (CreateEncodedScale(graph, *match, scale) != GRAPH_SUCCESS ||
            scale.GetOutputDesc(0, scaleDesc) != GRAPH_SUCCESS ||
            ConnectInput(graph, scale, 0, target, FQMM_X2_SCALE, scaleDesc) != GRAPH_SUCCESS) {
            return nullptr;
        }
        bool multi = true;
        target.SetAttr("_datadump_is_multiop", multi);
        scale.SetAttr("_datadump_is_multiop", multi);
    } else {
        if (ConnectInput(graph, *builder.CreateInput(2).GetProducer(), 0, target, FQMM_X2_SCALE, match->scaleDesc) !=
            GRAPH_SUCCESS) {
            return nullptr;
        }
    }
    auto output = ge::es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(target, 0));
    auto replacement = builder.BuildAndReset({output});
    if (replacement) {
        state_->TrackConstInputs(*match);
    }
    return replacement;
}

ge::Status FusedQuantMatMulFusionPass::Run(ge::GraphPtr& graph, ge::CustomPassContext& context)
{
    if (!IsTargetVersion()) {
        return ge::GRAPH_NOT_CHANGED;
    }
    return Fuse(graph, context);
}

ge::Status FusedQuantMatMulFusionPass::Fuse(ge::GraphPtr& graph, ge::CustomPassContext& context)
{
    if (!graph || !graph->IsValid()) {
        return ge::GRAPH_NOT_CHANGED;
    }
    state_ = std::make_shared<RunState>(graph);
    context.SetPassName(PASS_NAME);
    const auto status = ge::fusion::PatternFusionPass::Run(graph, context);
    const auto cleanup = state_->RemoveUnusedConstInputs();
    state_.reset();
    return cleanup == GRAPH_SUCCESS ? status : cleanup;
}

// Same compile-time gate as the migrated MatmulQuantToFixpipeFusionPass (PR 12771).
#if defined(GE_COMPILER_VERSION_NUM) && GE_COMPILER_VERSION_NUM >= 90200000
// kAfterBuiltinFusionPass (the second-round equivalent): this pass must see the
// qbmmv3/v4 nodes MatmulQuantToFixpipeFusionPass produced in the first round; the same
// CustomPassStage registration carries no ordering guarantee.
REG_FUSION_PASS(FusedQuantMatMulFusionPass).Stage(ge::CustomPassStage::kAfterBuiltinFusionPass);
#endif
} // namespace ops
