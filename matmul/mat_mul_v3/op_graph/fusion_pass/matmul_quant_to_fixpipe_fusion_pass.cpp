/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "matmul_quant_to_fixpipe_fusion_pass.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <set>
#include <type_traits>
#include <utility>
#include "securec.h"
#include "acl/acl_rt.h"
#include "common/inc/error_util.h"
#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "graph/utils/type_utils.h"
#include "platform/platform_info.h"

#include "version/ge-compiler_version.h"

// Weakly import the public TensorDesc methods so pre-API runtimes can load this plugin.
// CANN package and GE component versions are independent: the verified CANN
// 9.3.0 weekly.20261014.01 package reports GE 9.2.0 and provides these methods,
// while the tested older CANN 9.2.0 package also reports GE 9.2.0 but lacks them.
// The GE version alone therefore cannot establish public API availability.
namespace ops {
namespace fixpipe_public_api {
extern void GetOriginDataType() __asm__("_ZNK2ge10TensorDesc17GetOriginDataTypeEv") __attribute__((weak));
extern void SetOriginDataType() __asm__("_ZN2ge10TensorDesc17SetOriginDataTypeENS_8DataTypeE") __attribute__((weak));
} // namespace fixpipe_public_api
} // namespace ops

namespace ops {
namespace {
using namespace ge;
using Builder = ge::es::CompliantNodeBuilder;
constexpr char PASS_NAME[] = "MatmulQuantToFixpipeFusionPass";
// Minimum GE component version for "ge-compiler", not the CANN package version.
// The verified CANN 9.3 weekly package still reports GE 9.2; also check the APIs.
constexpr int32_t TARGET_VERSION = 90200000;
constexpr int64_t BIAS_INPUT = 2;
constexpr int64_t SCALE_INPUT = 1;
constexpr int64_t FUSED_SCALE_PORT = 2;
constexpr size_t MATMUL_MAX_INPUTS = 3;
constexpr size_t CAPTURE_TAIL_INDEX = 2;
constexpr uint32_t SCALE_MASK = 0xffffe000U;
constexpr uint64_t OFFSET_MASK = 0x00001fe000000000ULL;
constexpr uint64_t OFFSET_SIGN = 0x0000200000000000ULL;
constexpr uint64_t SIGN_FLAG = 0x0000400000000000ULL;
constexpr uint32_t OFFSET_SHIFT = 37;

// Matched nodes and prepared descriptors belong to one candidate. Failed matches and subsequent graphs cannot reuse it.
struct FusionMatch {
    FusionMatch(const GNode& source, const GNode& quant, const GNode& last, bool three)
        : matmul(source), dequantOrRequant(quant), outputNode(last), isThreeNodePattern(three)
    {}
    // Two-node: outputNode == dequantOrRequant; three-node: outputNode is AscendQuant.
    GNode matmul;
    GNode dequantOrRequant;
    GNode outputNode;
    // Optional Add(bias) between AscendDequant and the tail: amct pergroup quantization
    // cannot absorb the bias into the multi-dim deq_scale, so the graph keeps an Add node
    // that this pass absorbs into the fused operator's bias input.
    GNode addNode;
    bool isThreeNodePattern = false;
    bool hasAdd = false;
    bool isWeightOnly = false;
    bool transposeA = false;
    bool transposeB = false;
    // DAV_RESV X2 per-group: multi-dim FP32 deq_scale (AIV-side per-group dequant + FP32
    // accumulation). Requant must then run in the AIV domain via qbmmv4 y_scale instead of
    // being re-encoded into the FixPipe scale word.
    bool isPergroup = false;
    int64_t pergroupSize = 0;
    // Descriptors are normalized by PrepareFusionMatch before any graph mutation.
    TensorDesc x1Desc;
    TensorDesc x2Desc;
    TensorDesc scaleDesc;
    TensorDesc biasDesc;
    TensorDesc outputDesc;
    std::vector<uint64_t> encodedScale;
    // Add(bias) re-materialized payload in the Add's own bias dtype (FP16 or FP32, not
    // forced to FP16); the source bits pass through verbatim.
    DataType addBiasDtype = DT_UNDEFINED;
    std::vector<uint8_t> addBiasBits;
};

template <typename T, typename = void>
struct HasOriginDataType : std::false_type {};

template <typename T>
struct HasOriginDataType<T, std::void_t<decltype(std::declval<const T&>().GetOriginDataType()),
                                        decltype(std::declval<T&>().SetOriginDataType(DT_UNDEFINED))>>
    : std::true_type {};

bool PublicOriginApiAvailable()
{
    // Probe public declarations and runtime exports, not the CANN package version.
    return HasOriginDataType<TensorDesc>::value && fixpipe_public_api::GetOriginDataType != nullptr &&
           fixpipe_public_api::SetOriginDataType != nullptr;
}

template <typename T>
bool SetOriginDataType(T& desc, DataType type)
{
    if constexpr (HasOriginDataType<T>::value) {
        desc.SetOriginDataType(type);
        return true;
    }
    return false;
}

template <typename T>
DataType GetOriginDataType(const T& desc)
{
    if constexpr (HasOriginDataType<T>::value) {
        return desc.GetOriginDataType();
    }
    return DT_UNDEFINED;
}

bool IsTargetVersion()
{
    int32_t version = 0;
    char component[] = "ge-compiler";
    // Query the GE component; a CANN 9.3 package need not report GE 9.3 here.
    return aclsysGetVersionNum(component, &version) == 0 && version >= TARGET_VERSION && PublicOriginApiAvailable();
}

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

// A short type-string helper for rejection logs.
std::string NodeTypeOf(const GNode& node)
{
    AscendString type;
    return node.GetType(type) == GRAPH_SUCCESS && type.GetString() != nullptr ? type.GetString() : "";
}

std::pair<GNodePtr, int32_t> GetInputSource(const GNode& node, int64_t port)
{
    if (port < 0) {
        return {nullptr, 0};
    }
    const auto input = node.GetInDataNodesAndPortIndexs(port);
    return {input.first, static_cast<int32_t>(input.second)};
}

bool PlatformSupportsFusion(bool requiresExtendedSupport)
{
    fe::PlatformInfo platform;
    fe::OptionalInfo optional;
    // Evaluate the returned capability entries even if the platform query reports failure.
    (void)fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platform, optional);
    const auto& caps = platform.ai_core_intrinsic_dtype_map;
    const auto supportsDtype = [&caps](const char* key, const char* dtype) {
        const auto it = caps.find(key);
        return it != caps.end() && std::find(it->second.begin(), it->second.end(), dtype) != it->second.end();
    };
    return caps.count("Intrinsic_fix_pipe_l0c2out") != 0 && caps.count("Intrinsic_data_move_l0c2ub") == 0 &&
           (caps.count("Intrinsic_fix_pipe_l0c2ub") == 0 || supportsDtype("Intrinsic_data_move_l12bt", "bf16")) &&
           (!requiresExtendedSupport || supportsDtype("Intrinsic_mmad", "s8s4"));
}

bool IsSupportedDataFormat(Format format)
{
    const std::set<Format> formats = {FORMAT_ND,    FORMAT_NCHW,  FORMAT_NHWC,  FORMAT_HWCN, FORMAT_CHWN,
                                      FORMAT_NDHWC, FORMAT_NCDHW, FORMAT_DHWCN, FORMAT_DHWNC};
    return formats.count(format) != 0;
}

// Scale lookup and descriptor preparation.
std::set<int32_t> GetConnectedInputPorts(const GraphPtr& graph, const GNode& node)
{
    std::set<int32_t> ports;
    const auto inputCount = node.GetInputsSize();
    for (size_t port = 0; port < inputCount; ++port) {
        if (!GetInputSource(node, port).first) {
            break;
        }
        ports.insert(static_cast<int32_t>(port));
    }
    if (inputCount != 0 && ports.size() == inputCount) {
        return ports;
    }
    // GetInputsSize counts valid descriptors, not input slots. Recover sparse
    // ports from actual edges without probing absent slots or using private APIs.
    ports.clear();
    const auto nodeName = GetNodeName(node);
    for (const auto& producer : graph->GetDirectNode()) {
        for (size_t output = 0; output < producer.GetOutputsSize(); ++output) {
            for (const auto& consumer : producer.GetOutDataNodesAndPortIndexs(output)) {
                if (consumer.first && GetNodeName(*consumer.first) == nodeName) {
                    ports.insert(consumer.second);
                }
            }
        }
    }
    return ports;
}

// Read direct constant values or constants on the scale producer's input ports.
// Do not recursively evaluate an Identity chain.
bool ReadScaleWeights(const GraphPtr& graph, const GNode& dequantOrRequant, Tensor& weights)
{
    const auto source = GetInputSource(dequantOrRequant, SCALE_INPUT).first;
    if (!source) {
        return false;
    }
    if (IsNodeType(*source, "Const") || IsNodeType(*source, "Constant") || IsNodeType(*source, "PlaceHolder")) {
        return source->GetAttr("value", weights) == GRAPH_SUCCESS && weights.GetData() != nullptr;
    }
    const auto parent = graph->GetParentNode();
    const bool whileBody = parent && (IsNodeType(*parent, "While") || IsNodeType(*parent, "StatelessWhile") ||
                                      IsNodeType(*parent, "_While"));
    if (IsNodeType(*source, "Data")) {
        return !whileBody && dequantOrRequant.GetInputConstData(SCALE_INPUT, weights) == GRAPH_SUCCESS &&
               weights.GetData() != nullptr;
    }
    // Validate every direct Const input; retain the first resolved constant in input-port order.
    bool found = false;
    for (const auto port : GetConnectedInputPorts(graph, *source)) {
        const auto input = GetInputSource(*source, port).first;
        if (!input) {
            continue;
        }
        Tensor current;
        if (IsNodeType(*input, "Const")) {
            if (input->GetAttr("value", current) != GRAPH_SUCCESS || current.GetData() == nullptr) {
                return false;
            }
        } else if (!IsNodeType(*input, "Data") || source->GetInputConstData(port, current) != GRAPH_SUCCESS) {
            continue;
        }
        if (!found) {
            weights = current;
            found = true;
        }
    }
    return found && weights.GetData() != nullptr;
}

bool EncodeScale(const GraphPtr& graph, FusionMatch& match)
{
    Tensor weights;
    float factor = 0;
    float offset = 0;
    if (!ReadScaleWeights(graph, match.dequantOrRequant, weights) || weights.GetData() == nullptr ||
        match.outputNode.GetAttr("scale", factor) != GRAPH_SUCCESS ||
        match.outputNode.GetAttr("offset", offset) != GRAPH_SUCCESS) {
        return false;
    }
    // Reject offsets that cannot be rounded and converted to int64_t safely.
    const double rounded = std::round(static_cast<double>(offset));
    if (!std::isfinite(rounded) || rounded < -0x1p63 || rounded >= 0x1p63) {
        return false;
    }
    const auto integerOffset = static_cast<int64_t>(rounded);
    // Shift an unsigned offset to preserve the packed bits without signed-shift undefined behavior.
    const auto offsetBits = (static_cast<uint64_t>(integerOffset) << OFFSET_SHIFT) & OFFSET_MASK;
    const size_t count = weights.GetSize() / sizeof(uint64_t);
    match.encodedScale.resize(count);
    for (size_t i = 0; i < count; ++i) {
        uint64_t original = 0;
        if (memcpy_s(&original, sizeof(original), weights.GetData() + i * sizeof(uint64_t), sizeof(original)) != EOK) {
            return false;
        }
        uint32_t bits = static_cast<uint32_t>(original) & SCALE_MASK;
        float decoded = 0;
        if (memcpy_s(&decoded, sizeof(decoded), &bits, sizeof(bits)) != EOK) {
            return false;
        }
        const float product = decoded * factor;
        if (memcpy_s(&bits, sizeof(bits), &product, sizeof(product)) != EOK) {
            return false;
        }
        match.encodedScale[i] = static_cast<uint64_t>(bits & SCALE_MASK) | offsetBits | (offset < 0 ? OFFSET_SIGN : 0) |
                                SIGN_FLAG;
    }
    match.scaleDesc = TensorDesc(Shape({static_cast<int64_t>(count)}), FORMAT_ND, DT_UINT64);
    match.scaleDesc.SetOriginShape(match.scaleDesc.GetShape());
    match.scaleDesc.SetOriginFormat(FORMAT_ND);
    return SetOriginDataType(match.scaleDesc, DT_UINT64);
}

bool ReadMatmulDescriptors(FusionMatch& match)
{
    if (match.matmul.GetInputsSize() > MATMUL_MAX_INPUTS ||
        match.matmul.GetInputDesc(0, match.x1Desc) != GRAPH_SUCCESS ||
        match.matmul.GetInputDesc(1, match.x2Desc) != GRAPH_SUCCESS ||
        match.matmul.GetOutputDesc(0, match.outputDesc) != GRAPH_SUCCESS) {
        OPS_LOG_I(PASS_NAME, "[MTQ_REJECT] node[%s] desc read failed: inputsSize=%zu (max 3).",
                  GetNodeName(match.matmul).c_str(), match.matmul.GetInputsSize());
        return false;
    }
    const auto x1Type = match.x1Desc.GetDataType();
    const auto x2Type = match.x2Desc.GetDataType();
    // A8W8 and A8W4 both fuse: the X2 per-group kernels take INT8/INT4 weights
    // (X2PerGroupWeightTraits), and the perchannel route runs single-op a8w4 graphs as
    // well - the operator-side checker and the info library stay the dtype authority.
    if ((x1Type != DT_INT8 && x1Type != DT_FLOAT16 && x1Type != DT_FLOAT) || (x2Type != DT_INT8 && x2Type != DT_INT4)) {
        OPS_LOG_I(PASS_NAME,
                  "[MTQ_REJECT] node[%s] dtype mismatch: x1 dtype=%d (need INT8/FP16/FP32), x2 dtype=%d (need "
                  "INT8/INT4).",
                  GetNodeName(match.matmul).c_str(), static_cast<int32_t>(x1Type), static_cast<int32_t>(x2Type));
        return false;
    }
    match.isWeightOnly = x1Type != DT_INT8;
    if (match.isWeightOnly) {
        if (!IsSupportedDataFormat(match.x1Desc.GetFormat()) || !IsSupportedDataFormat(match.x2Desc.GetFormat())) {
            OPS_LOG_I(PASS_NAME, "[MTQ_REJECT] node[%s] weight-only format unsupported: x1 fmt=%d, x2 fmt=%d.",
                      GetNodeName(match.matmul).c_str(), static_cast<int32_t>(match.x1Desc.GetFormat()),
                      static_cast<int32_t>(match.x2Desc.GetFormat()));
            return false;
        }
        return true;
    }
    if (!IsSupportedDataFormat(match.x1Desc.GetFormat()) ||
        (!IsSupportedDataFormat(match.x2Desc.GetFormat()) && match.x2Desc.GetFormat() != FORMAT_FRACTAL_NZ)) {
        OPS_LOG_I(PASS_NAME, "[MTQ_REJECT] node[%s] format unsupported: x1 fmt=%d, x2 fmt=%d.",
                  GetNodeName(match.matmul).c_str(), static_cast<int32_t>(match.x1Desc.GetFormat()),
                  static_cast<int32_t>(match.x2Desc.GetFormat()));
        return false;
    }
    return true;
}

// True when the AscendDequant's deq_scale carries a multi-dim FP32 shape (the per-group
// signal) that the pergroup recognition failed to resolve. Used by PrepareFusionMatch to
// keep the original graph instead of fusing an un-runnable two-node form (review C7).
bool IsUnresolvedPergroupDeqScale(const FusionMatch& match)
{
    if (!IsNodeType(match.dequantOrRequant, "AscendDequant")) {
        return false;
    }
    TensorDesc scaleDesc;
    if (match.dequantOrRequant.GetInputDesc(SCALE_INPUT, scaleDesc) != GRAPH_SUCCESS) {
        return false; // a desc read failure is rejected on its own path
    }
    return scaleDesc.GetDataType() == DT_FLOAT && scaleDesc.GetShape().GetDims().size() >= 2;
}

bool ReadOutputDataType(const FusionMatch& match, DataType& outputType)
{
    TensorDesc outputDesc;
    if (match.outputNode.GetOutputDesc(0, outputDesc) != GRAPH_SUCCESS) {
        OPS_LOG_I(PASS_NAME, "[MTQ_REJECT] node[%s] output desc read failed.", GetNodeName(match.matmul).c_str());
        return false;
    }
    outputType = outputDesc.GetDataType();
    if (match.isThreeNodePattern) {
        if (outputType != DT_INT8) {
            OPS_LOG_I(PASS_NAME,
                      "[MTQ_REJECT] node[%s] three-node pattern requires INT8 output, got dtype=%d (tail node[%s]).",
                      GetNodeName(match.matmul).c_str(), static_cast<int32_t>(outputType),
                      GetNodeName(match.outputNode).c_str());
            return false;
        }
        return true;
    }
    if (outputType != DT_INT8 && outputType != DT_FLOAT16 && outputType != DT_FLOAT) {
        OPS_LOG_I(PASS_NAME, "[MTQ_REJECT] node[%s] two-node pattern output dtype=%d (need INT8/FP16/FP32).",
                  GetNodeName(match.matmul).c_str(), static_cast<int32_t>(outputType));
        return false;
    }
    return true;
}

bool ReadTransposeAttributes(FusionMatch& match)
{
    const bool isBatchMatmul = IsNodeType(match.matmul, "BatchMatMul") || IsNodeType(match.matmul, "BatchMatMulV2");
    const bool ok = match.matmul.GetAttr(isBatchMatmul ? "adj_x1" : "transpose_x1", match.transposeA) ==
                        GRAPH_SUCCESS &&
                    match.matmul.GetAttr(isBatchMatmul ? "adj_x2" : "transpose_x2", match.transposeB) == GRAPH_SUCCESS;
    if (!ok) {
        OPS_LOG_I(PASS_NAME, "[MTQ_REJECT] node[%s] transpose attr read failed (type=%s, isBatch=%d).",
                  GetNodeName(match.matmul).c_str(), NodeTypeOf(match.matmul).c_str(),
                  static_cast<int32_t>(isBatchMatmul));
        return false;
    }
    return true;
}

// ===================== DAV_RESV X2 per-group recognition (shared with pass2) =====================

// Pergroup deq_scale: FP32 tensor of rank >= 2 whose trailing dims are [ceilDiv(K, G), N];
// the operator checker validates the full contract. amct emits FP32 deq_scale for
// A8W8/A8W4 per-group quantization; a multi-dim UINT64 scale is not fused here (that
// stays the qbmmv3 single-operator route).
// Group size resolution prefers the amct-annotated group_size attr (relayed by the onnx
// plugins, encoded groupSizeK | groupSizeN<<16 | groupSizeM<<32) - it is the only way to
// recover a partial tail group. Without the attr, the shape derivation below requires
// K % groupCnt == 0 and yields G = K / groupCnt.
bool ReadPergroupScale(const FusionMatch& match, TensorDesc& scaleDesc, int64_t& groupSize)
{
    if (match.dequantOrRequant.GetInputDesc(SCALE_INPUT, scaleDesc) != GRAPH_SUCCESS) {
        OPS_LOG_I(PASS_NAME, "[MTQ_PERGROUP] node[%s] deq_scale desc read failed (dequant node[%s]).",
                  GetNodeName(match.matmul).c_str(), GetNodeName(match.dequantOrRequant).c_str());
        return false;
    }
    if (scaleDesc.GetDataType() != DT_FLOAT) {
        OPS_LOG_I(PASS_NAME,
                  "[MTQ_PERGROUP] node[%s] deq_scale dtype=%d (need DT_FLOAT=3); multi-dim UINT64 is not fused.",
                  GetNodeName(match.matmul).c_str(), static_cast<int32_t>(scaleDesc.GetDataType()));
        return false;
    }
    const auto& shape = scaleDesc.GetShape().GetDims();
    if (shape.size() < 2) {
        OPS_LOG_I(PASS_NAME, "[MTQ_PERGROUP] node[%s] deq_scale rank=%zu < 2 (not pergroup).",
                  GetNodeName(match.matmul).c_str(), shape.size());
        return false;
    }
    // K comes from x1's inner axis (MxK when not transposed).
    const auto& x1Dims = match.x1Desc.GetShape().GetDims();
    if (x1Dims.size() < 2) {
        OPS_LOG_I(PASS_NAME, "[MTQ_PERGROUP] node[%s] x1 rank=%zu < 2.", GetNodeName(match.matmul).c_str(),
                  x1Dims.size());
        return false;
    }
    const int64_t k = match.transposeA ? x1Dims[x1Dims.size() - 2] : x1Dims.back();
    const int64_t groupCnt = shape[shape.size() - 2];
    if (k <= 0 || groupCnt <= 0) {
        OPS_LOG_I(PASS_NAME, "[MTQ_PERGROUP] node[%s] K=%ld or groupCnt=%ld non-positive.",
                  GetNodeName(match.matmul).c_str(), k, groupCnt);
        return false;
    }
    // amct annotation first: the encoded attr's K segment is the authoritative group size.
    int64_t attrRaw = 0;
    if (match.matmul.GetAttr("group_size", attrRaw) == GRAPH_SUCCESS && attrRaw > 0) {
        const int64_t attrG = attrRaw & 0xFFFF; // same 16-bit K segment the operator decodes
        const int64_t attrGroupCnt = attrG > 0 ? (k + attrG - 1) / attrG : 0;
        if (attrG > 0 && attrGroupCnt == groupCnt) {
            groupSize = attrG;
            OPS_LOG_I(PASS_NAME,
                      "[MTQ_PERGROUP] node[%s] pergroup recognized via group_size attr: G=%ld, groupCnt=%ld, "
                      "K=%ld (tail group %s, ceilDiv consistency).",
                      GetNodeName(match.matmul).c_str(), attrG, groupCnt, k, k % attrG != 0 ? "present" : "absent");
            return true;
        }
        OPS_LOG_I(PASS_NAME,
                  "[MTQ_PERGROUP] node[%s] group_size attr (raw=%ld, K-segment=%ld) inconsistent with deq_scale "
                  "shape: ceilDiv(K=%ld, G)=%ld != scale groupCnt=%ld.",
                  GetNodeName(match.matmul).c_str(), attrRaw, attrG, k, attrGroupCnt, groupCnt);
        return false;
    }
    // No annotation: the shape alone cannot uniquely determine G - even a divisible K
    // admits a tail-group interpretation (K=384 with 2 scale rows is G=192 full or
    // G=256 + a 128 tail; both pass an integer-divisibility check). A wrong G silently
    // corrupts the dequant split, so the fallback derivation is removed (review C8);
    // the amct group_size annotation (onnx plugin relay) is the only authority. The
    // caller keeps the original graph for this unresolvable case (review C7).
    OPS_LOG_I(PASS_NAME,
              "[MTQ_PERGROUP] node[%s] no group_size attr on the matmul: the shape cannot uniquely "
              "determine G (full-group vs tail-group ambiguity) - the original graph is kept.",
              GetNodeName(match.matmul).c_str());
    return false;
}

// ===================== Add(bias) admission (pergroup amct graphs) =====================

// Read the Add node's constant bias input (the other input must come from the Dequant).
// The bias side accepts a direct Const/Constant (or a const Data input), or a Const
// wrapped in a single Cast (the GE conversion for a dtype mismatch). The Cast is read
// through and not reproduced: the re-materialized bias keeps the source Const's dtype.
bool ReadAddBiasConst(const GraphPtr& graph, const GNode& addNode, const GNode& dequantNode, Tensor& weights,
                      int64_t& biasPort, bool& castWrapped)
{
    AscendString dequantName;
    (void)dequantNode.GetName(dequantName);
    for (int64_t port = 0; port < 2; ++port) {
        const auto source = GetInputSource(addNode, port);
        if (!source.first) {
            continue;
        }
        if (GetNodeName(*source.first) == dequantName.GetString()) {
            continue;
        }
        castWrapped = false;
        GNodePtr producer = source.first;
        if (IsNodeType(*producer, "Cast")) {
            const auto castSource = GetInputSource(*producer, 0);
            if (!castSource.first || GetInputSource(*producer, 1).first) {
                return false;
            }
            castWrapped = true;
            producer = castSource.first;
        }
        // The bias side must be a readable constant (Const/Constant or a const Data input).
        Tensor current;
        if (IsNodeType(*producer, "Const") || IsNodeType(*producer, "Constant")) {
            if (producer->GetAttr("value", current) != GRAPH_SUCCESS || current.GetData() == nullptr) {
                return false;
            }
        } else if (!castWrapped && IsNodeType(*producer, "Data")) {
            const auto parent = graph->GetParentNode();
            const bool whileBody = parent && (IsNodeType(*parent, "While") || IsNodeType(*parent, "StatelessWhile") ||
                                              IsNodeType(*parent, "_While"));
            if (whileBody || addNode.GetInputConstData(port, current) != GRAPH_SUCCESS ||
                current.GetData() == nullptr) {
                return false;
            }
        } else {
            return false;
        }
        weights = current;
        biasPort = port;
        return true;
    }
    return false;
}

// Admission for the Add(bias) node: dim == 1, shape[0] == N, dtype in {FP16, FP32},
// values finite. The Add output dtype may be FP16 or FP32; the fused node's output
// dtype is decided by the pattern (PrepareFusionDescriptors normalizes the two-node
// Dequant form to FP16), not by the Add.
bool IsValidBiasAdd(const GraphPtr& graph, FusionMatch& match)
{
    if (!IsNodeType(match.addNode, "Add")) {
        OPS_LOG_I(PASS_NAME, "[MTQ_REJECT] node[%s] bias-add node[%s] is not an Add.",
                  GetNodeName(match.matmul).c_str(), GetNodeName(match.addNode).c_str());
        return false;
    }
    TensorDesc addOutDesc;
    if (match.addNode.GetOutputDesc(0, addOutDesc) != GRAPH_SUCCESS ||
        (addOutDesc.GetDataType() != DT_FLOAT && addOutDesc.GetDataType() != DT_FLOAT16)) {
        OPS_LOG_I(PASS_NAME, "[MTQ_REJECT] node[%s] bias-add output dtype=%d (need FP32/FP16).",
                  GetNodeName(match.matmul).c_str(),
                  addOutDesc.GetDataType() == DT_UNDEFINED ? -1 : static_cast<int32_t>(addOutDesc.GetDataType()));
        return false;
    }
    Tensor weights;
    int64_t biasPort = -1;
    bool castWrapped = false;
    if (!ReadAddBiasConst(graph, match.addNode, match.dequantOrRequant, weights, biasPort, castWrapped)) {
        OPS_LOG_I(PASS_NAME,
                  "[MTQ_REJECT] node[%s] bias-add const read failed (bias must be a Const - optionally through one "
                  "Cast - feeding the Add, one input from Dequant).",
                  GetNodeName(match.matmul).c_str());
        return false;
    }
    const int64_t n = match.x2Desc.GetShape().GetDims().empty() ?
                          -1 :
                          (match.transposeB ?
                               match.x2Desc.GetShape().GetDims()[match.x2Desc.GetShape().GetDims().size() - 2] :
                               match.x2Desc.GetShape().GetDims().back());
    const auto& weightShape = weights.GetTensorDesc().GetShape().GetDims();
    if (weightShape.size() != 1 || weightShape[0] != n) {
        OPS_LOG_I(PASS_NAME, "[MTQ_REJECT] node[%s] bias shape mismatch: bias rank=%zu dim0=%ld, need 1-D [n=%ld].",
                  GetNodeName(match.matmul).c_str(), weightShape.size(), weightShape.empty() ? -1 : weightShape[0], n);
        return false;
    }
    const DataType srcDtype = weights.GetTensorDesc().GetDataType();
    if (srcDtype != DT_FLOAT16 && srcDtype != DT_FLOAT) {
        OPS_LOG_I(PASS_NAME, "[MTQ_REJECT] node[%s] bias const dtype=%d (need FP32/FP16).",
                  GetNodeName(match.matmul).c_str(), static_cast<int32_t>(srcDtype));
        return false;
    }
    // The re-materialized bias keeps the source Const's dtype (a wrapping Cast is read
    // through, not reproduced): an FP32 initializer cast down for an FP16 Add stays full
    // precision, an FP16 initializer upcast for an FP32 Add stays FP16.
    match.addBiasDtype = srcDtype;
    const size_t elemSize = srcDtype == DT_FLOAT16 ? sizeof(uint16_t) : sizeof(float);
    const size_t count = weights.GetSize() / elemSize;
    if (count != static_cast<size_t>(n)) {
        OPS_LOG_I(PASS_NAME, "[MTQ_REJECT] node[%s] bias element count=%zu (byte size %zu, dtype %d) != n=%ld.",
                  GetNodeName(match.matmul).c_str(), count, weights.GetSize(), static_cast<int32_t>(srcDtype), n);
        return false;
    }
    // Finite-value gate on the raw bit patterns: a non-finite bias element (Inf/NaN)
    // would propagate through the fused epilogue's acc + bias to the whole output.
    // The exponent field alone decides it (IEEE 754): all-ones exponent == Inf/NaN -
    // FP16 bits 10-14 (0x1F), FP32 bits 23-30 (0xFF). No value conversion is needed:
    // an FP16 value with a non-all-ones exponent is finite and stays finite after the
    // lossless FP16->FP32 widening.
    if (srcDtype == DT_FLOAT16) {
        const auto* byteData = static_cast<const uint8_t*>(weights.GetData());
        for (size_t i = 0; i < count; ++i) {
            uint16_t bits = 0;
            std::memcpy(&bits, byteData + i * sizeof(bits), sizeof(bits));
            if (((bits >> 10U) & 0x1FU) == 0x1FU) {
                OPS_LOG_I(PASS_NAME, "[MTQ_REJECT] node[%s] bias element %zu is non-finite (FP16).",
                          GetNodeName(match.matmul).c_str(), i);
                return false;
            }
        }
    } else {
        const auto* byteData = static_cast<const uint8_t*>(weights.GetData());
        for (size_t i = 0; i < count; ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, byteData + i * sizeof(bits), sizeof(bits));
            if ((bits & 0x7F800000U) == 0x7F800000U) {
                OPS_LOG_I(PASS_NAME, "[MTQ_REJECT] node[%s] bias element %zu is non-finite (FP32).",
                          GetNodeName(match.matmul).c_str(), i);
                return false;
            }
        }
    }
    // Build the re-materialized payload: the source bits pass through verbatim - the
    // dtype never changes (a wrapping Cast is read through, not reproduced).
    match.addBiasBits.resize(weights.GetSize());
    std::memcpy(match.addBiasBits.data(), weights.GetData(), weights.GetSize());
    OPS_LOG_I(PASS_NAME,
              "[MTQ_ADD_BIAS] node[%s] Add bias re-materialized as dtype=%d (%s source, castWrapped=%d, count=%zu).",
              GetNodeName(match.matmul).c_str(), static_cast<int32_t>(match.addBiasDtype),
              srcDtype == DT_FLOAT ? "FP32" : "FP16", static_cast<int32_t>(castWrapped), count);
    return true;
}

bool PrepareFusionDescriptors(FusionMatch& match, DataType outputType)
{
    if (!match.isThreeNodePattern && IsNodeType(match.dequantOrRequant, "AscendDequant")) {
        // The fused operator uses FP16 output for the two-node AscendDequant pattern.
        outputType = DT_FLOAT16;
    }
    if (match.isPergroup && match.isThreeNodePattern) {
        // DAV_RESV pergroup + requant lands on qbmmv4: the INT8 output is produced by the AIV
        // epilogue (y_scale), not by a FixPipe re-encoded scale word.
        outputType = DT_INT8;
    }
    // Take the output shape from MatMul and the dtype from the selected quantization pattern.
    match.outputDesc = TensorDesc(match.outputDesc.GetShape(), FORMAT_ND, outputType);
    match.outputDesc.SetOriginShape(match.outputDesc.GetShape());
    match.outputDesc.SetOriginFormat(FORMAT_ND);
    if (!SetOriginDataType(match.outputDesc, outputType)) {
        return false;
    }
    match.x1Desc.SetFormat(FORMAT_ND);
    match.x1Desc.SetOriginFormat(FORMAT_ND);
    if (match.x2Desc.GetFormat() != FORMAT_FRACTAL_NZ) {
        match.x2Desc.SetFormat(FORMAT_ND);
        match.x2Desc.SetOriginFormat(FORMAT_ND);
    }
    return !GetInputSource(match.matmul, BIAS_INPUT).first ||
           match.matmul.GetInputDesc(BIAS_INPUT, match.biasDesc) == GRAPH_SUCCESS;
}

bool PrepareFusionMatch(const GraphPtr& graph, FusionMatch& match)
{
    if (!ReadMatmulDescriptors(match)) {
        return false; // reason logged in ReadMatmulDescriptors
    }
    if (!PlatformSupportsFusion(match.isWeightOnly || match.isThreeNodePattern)) {
        OPS_LOG_I(PASS_NAME,
                  "[MTQ_REJECT] node[%s] platform lacks fusion intrinsics (weightOnly=%d threeNode=%d; "
                  "three-node/pergroup needs Intrinsic_mmad s8s4).",
                  GetNodeName(match.matmul).c_str(), static_cast<int32_t>(match.isWeightOnly),
                  static_cast<int32_t>(match.isThreeNodePattern));
        return false;
    }
    DataType outputType = DT_UNDEFINED;
    if (!ReadOutputDataType(match, outputType) || !ReadTransposeAttributes(match)) {
        return false; // reason logged inside
    }
    // Pergroup recognition precedes everything else: it changes both the scale handling
    // (direct pass-through, no UINT64 re-encoding) and the three-node target operator.
    if (IsNodeType(match.dequantOrRequant, "AscendDequant")) {
        match.isPergroup = ReadPergroupScale(match, match.scaleDesc, match.pergroupSize);
    }
    // Review C7: a multi-dim FP32 deq_scale that ReadPergroupScale could not resolve
    // (missing or inconsistent group_size) must not fall back to the two-node fusion -
    // the fused V3 would carry a 2-D FP32 scale with group_size=0, a node no tiling
    // strategy accepts (compile failure instead of a graceful skip). Keep the original
    // graph for this case. A 1-D scale keeps the ordinary per-channel route.
    if (!match.isPergroup && IsUnresolvedPergroupDeqScale(match)) {
        OPS_LOG_I(PASS_NAME,
                  "[MTQ_REJECT] node[%s] multi-dim FP32 deq_scale cannot be resolved as per-group "
                  "(no group_size attr or attr/scale mismatch) - the whole fusion is skipped and the "
                  "original graph is kept.",
                  GetNodeName(match.matmul).c_str());
        return false;
    }
    if (match.hasAdd && !match.isPergroup) {
        // Add absorption is scoped to the pergroup route (amct keeps the bias there; the
        // perchannel FixPipe contract has no FP16 bias carrier). Rejecting the _add match
        // lets the no-Add two-node variant fuse MatMul+Dequant with the Add kept outside.
        OPS_LOG_I(PASS_NAME,
                  "[MTQ_REJECT] node[%s] has Add but is not pergroup (deq_scale 1-D) - Add absorption is "
                  "pergroup-only; the no-Add two-node variant takes over.",
                  GetNodeName(match.matmul).c_str());
        return false;
    }
    if (match.hasAdd && !IsValidBiasAdd(graph, match)) {
        // The Add does not qualify as a bias (non-const / wrong shape / wrong dtype):
        // reject this match for the same reason - the matched subgraph contains the Add,
        // so fusing without it would silently drop the bias.
        return false; // reason logged in IsValidBiasAdd
    }
    if (match.isThreeNodePattern) {
        if (match.isPergroup) {
            // Requant rides on the FP32[1] y_scale = 1 / AscendQuant.scale: a non-finite
            // or zero scale has no valid multiplier, and a non-zero offset has no carrier
            // (y_scale is a pure multiplier). A negative scale stays admissible; the sign
            // semantics are owned by the upstream graph - same rule as the fqmm pass.
            float quantScale = 0;
            float quantOffset = 0;
            if (match.outputNode.GetAttr("scale", quantScale) != GRAPH_SUCCESS ||
                match.outputNode.GetAttr("offset", quantOffset) != GRAPH_SUCCESS || !std::isfinite(quantScale) ||
                quantScale == 0.0f || quantOffset != 0.0f) {
                OPS_LOG_I(PASS_NAME,
                          "[MTQ_REJECT] node[%s] pergroup requant attr invalid: quant scale=%f (need finite non-zero), "
                          "offset=%f (need 0).",
                          GetNodeName(match.matmul).c_str(), quantScale, quantOffset);
                return false;
            }
        } else if (!EncodeScale(graph, match)) {
            OPS_LOG_I(PASS_NAME, "[MTQ_REJECT] node[%s] non-pergroup EncodeScale failed.",
                      GetNodeName(match.matmul).c_str());
            return false;
        }
    } else if (match.dequantOrRequant.GetInputDesc(SCALE_INPUT, match.scaleDesc) != GRAPH_SUCCESS) {
        OPS_LOG_I(PASS_NAME, "[MTQ_REJECT] node[%s] two-node scale desc read failed.",
                  GetNodeName(match.matmul).c_str());
        return false;
    }
    if (match.isPergroup) {
        // Review C1: the per-group route needs Intrinsic_mmad s8s4 (DAV_RESV). A platform
        // with the base FixPipe but without s8s4 (e.g. Ascend910B) must not produce a
        // group_size-annotated V3 no tiling strategy accepts. Plain two-node per-channel
        // keeps the original PlatformSupportsFusion(false) call above.
        if (!PlatformSupportsFusion(true)) {
            OPS_LOG_I(PASS_NAME, "[MTQ_REJECT] node[%s] pergroup requires Intrinsic_mmad s8s4; the platform lacks it.",
                      GetNodeName(match.matmul).c_str());
            return false;
        }
        // Weight-only x pergroup has no carrier (WQBMMV2 lacks the pergroup route).
        if (match.isWeightOnly) {
            OPS_LOG_I(PASS_NAME, "[MTQ_REJECT] node[%s] pergroup x weight-only has no carrier (WQBMMV2).",
                      GetNodeName(match.matmul).c_str());
            return false;
        }
        // The pergroup operator contract: non-transposed activations. The x2 format gate is
        // deliberately open: amct per-group graphs may still carry an ND weight here and the
        // downstream info-library (OpSelectFormat const ND->NZ folding) converts it before
        // tiling; rejecting ND at this point would block fusion for graphs that later pass.
        if (match.transposeA) {
            OPS_LOG_I(PASS_NAME,
                      "[MTQ_REJECT] node[%s] pergroup contract: transposeA=%d (need 0); x2 fmt=%d is left "
                      "to the info-library NZ conversion.",
                      GetNodeName(match.matmul).c_str(), static_cast<int32_t>(match.transposeA),
                      static_cast<int32_t>(match.x2Desc.GetFormat()));
            return false;
        }
        OPS_LOG_I(PASS_NAME,
                  "[MTQ_PERGROUP] node[%s] pergroup accepts x2 fmt=%d (ND allowed; info-library folds "
                  "const ND->NZ before tiling).",
                  GetNodeName(match.matmul).c_str(), static_cast<int32_t>(match.x2Desc.GetFormat()));
    }
    if (!PrepareFusionDescriptors(match, outputType)) {
        OPS_LOG_I(PASS_NAME, "[MTQ_REJECT] node[%s] fusion descriptor preparation failed.",
                  GetNodeName(match.matmul).c_str());
        return false;
    }
    OPS_LOG_I(PASS_NAME,
              "[MTQ_MATCH] node[%s] fusion accepted: pergroup=%d threeNode=%d hasAdd=%d weightOnly=%d "
              "groupSize=%ld.",
              GetNodeName(match.matmul).c_str(), static_cast<int32_t>(match.isPergroup),
              static_cast<int32_t>(match.isThreeNodePattern), static_cast<int32_t>(match.hasAdd),
              static_cast<int32_t>(match.isWeightOnly), match.pergroupSize);
    return true;
}

// Execution and compilation attributes are inherited by the public rewriter.
// Only the output-level dump mapping is handled here.
Status CopyDumpOutputMapping(const GNode& source, GNode& target)
{
    const auto readText = [&source](const char* key, AscendString& text) {
        AttrValue value;
        return source.GetOutputAttr(key, 0, value) == GRAPH_SUCCESS && value.GetAttrValue(text) == GRAPH_SUCCESS &&
               text.GetString() != nullptr;
    };
    const auto writeText = [&target](const char* key, const AscendString& text) {
        return target.SetOutputAttr(key, 0, ge::es::CreateFrom(text));
    };
    AscendString name;
    if (!readText("_datadump_origin_name", name) || name.GetString()[0] == '\0') {
        std::vector<AscendString> names;
        if (source.GetAttr("_datadump_original_op_names", names) == GRAPH_SUCCESS && !names.empty()) {
            name = names.front();
        } else if (source.GetName(name) != GRAPH_SUCCESS) {
            return GRAPH_FAILED;
        }
    }
    AttrValue value;
    int64_t index = 0;
    if (source.GetOutputAttr("_datadump_origin_output_index", 0, value) == GRAPH_SUCCESS) {
        (void)value.GetAttrValue(index);
    }
    TensorDesc desc;
    if (source.GetOutputDesc(0, desc) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    AscendString format;
    if (!readText("_datadump_origin_format", format) ||
        TypeUtils::SerialStringToFormat(format.GetString()) == FORMAT_RESERVED) {
        format = AscendString(TypeUtils::FormatToSerialString(desc.GetOriginFormat()).c_str());
    }
    AscendString dtype;
    if (!readText("_datadump_origin_data_type", dtype) ||
        TypeUtils::SerialStringToDataType(dtype.GetString()) == DT_UNDEFINED) {
        const auto originType = GetOriginDataType(desc);
        dtype = AscendString(originType == DT_UNDEFINED ? "RESERVED" :
                                                          TypeUtils::DataTypeToSerialString(originType).c_str());
    }
    if (writeText("_datadump_origin_name", name) != GRAPH_SUCCESS ||
        target.SetOutputAttr("_datadump_origin_output_index", 0, ge::es::CreateFrom(index)) != GRAPH_SUCCESS ||
        writeText("_datadump_origin_data_type", dtype) != GRAPH_SUCCESS ||
        writeText("_datadump_origin_format", format) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}

// Graph mutation: build replacements, connect edges, report, then remove originals.
Status ConnectInput(const GraphPtr& graph, GNode& source, int64_t sourcePort, GNode& target, int64_t targetPort,
                    const TensorDesc& desc)
{
    if (target.UpdateInputDesc(targetPort, desc) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    return graph->AddDataEdge(source, sourcePort, target, targetPort);
}

struct FusionInputs {
    std::pair<GNodePtr, int32_t> x1;
    std::pair<GNodePtr, int32_t> x2;
    std::pair<GNodePtr, int32_t> scale;
    std::pair<GNodePtr, int32_t> bias;
};

bool ReadFusionInputs(FusionMatch& match, FusionInputs& inputs)
{
    inputs.x1 = GetInputSource(match.matmul, 0);
    inputs.x2 = GetInputSource(match.matmul, 1);
    inputs.bias = GetInputSource(match.matmul, BIAS_INPUT);
    inputs.scale = GetInputSource(match.dequantOrRequant, SCALE_INPUT);
    // Accept an unconnected optional bias only when the named bias IR slot exists at port 2.
    int32_t biasIndex = -1;
    const bool hasBiasSlot = match.matmul.GetInputIndexByName("bias", biasIndex) == GRAPH_SUCCESS &&
                             biasIndex == BIAS_INPUT;
    if (!inputs.x1.first || !inputs.x2.first || !inputs.scale.first || (!hasBiasSlot && !inputs.bias.first)) {
        OPS_LOG_I(PASS_NAME,
                  "[MTQ_REJECT] node[%s] boundary inputs incomplete: x1=%d x2=%d scale=%d bias=%d biasSlot=%d.",
                  GetNodeName(match.matmul).c_str(), inputs.x1.first != nullptr, inputs.x2.first != nullptr,
                  inputs.scale.first != nullptr, inputs.bias.first != nullptr, static_cast<int32_t>(hasBiasSlot));
        return false;
    }
    return true;
}

GNode CreateFusedMatmul(const GraphPtr& graph, const FusionMatch& match)
{
    Builder builder(graph.get());
    // DAV_RESV pergroup + requant lands on QuantBatchMatmulV4: v3 has no y_scale input to
    // carry the AIV per-tensor requant coefficient.
    const bool useV4 = match.isPergroup && match.isThreeNodePattern;
    builder
        .OpType(match.isWeightOnly ? "WeightQuantBatchMatmulV2" : (useV4 ? "QuantBatchMatmulV4" : "QuantBatchMatmulV3"))
        .Name(
            (GetNodeName(match.matmul) + (match.isWeightOnly ? "weightQuantBatchmatmulv2_" :
                                                               (useV4 ? "quantBatchmatmulv4_" : "quantBatchmatmulv3_")))
                .c_str());
    // Declare the target IR exactly; the rewriter validates it against the runtime registry.
    if (match.isWeightOnly) {
        builder.IrDefInputs({{"x", Builder::kEsIrInputRequired, ""},
                             {"weight", Builder::kEsIrInputRequired, ""},
                             {"antiquant_scale", Builder::kEsIrInputRequired, ""},
                             {"antiquant_offset", Builder::kEsIrInputOptional, ""},
                             {"quant_scale", Builder::kEsIrInputOptional, ""},
                             {"quant_offset", Builder::kEsIrInputOptional, ""},
                             {"bias", Builder::kEsIrInputOptional, ""}});
    } else if (useV4) {
        builder.IrDefInputs({{"x1", Builder::kEsIrInputRequired, ""},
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
        builder.IrDefInputs({{"x1", Builder::kEsIrInputRequired, ""},
                             {"x2", Builder::kEsIrInputRequired, ""},
                             {"scale", Builder::kEsIrInputRequired, ""},
                             {"offset", Builder::kEsIrInputOptional, ""},
                             {"bias", Builder::kEsIrInputOptional, ""},
                             {"pertoken_scale", Builder::kEsIrInputOptional, ""}});
    }
    return builder.IrDefOutputs({{"y", Builder::kEsIrOutputRequired, ""}})
        .InstanceOutputDataType("y", match.outputDesc.GetDataType())
        .InstanceOutputShape("y", match.outputDesc.GetShape().GetDims())
        .InstanceOutputFormat("y", FORMAT_ND)
        .Build();
}

Status SetFusedMatmulAttributes(const FusionMatch& match, GNode& target)
{
    int64_t outputType = static_cast<int64_t>(match.outputDesc.GetDataType());
    // Pergroup group_size relay: the amct-annotated attr (encoded
    // groupSizeK | groupSizeN<<16 | groupSizeM<<32) passes through when present.
    // Non-pergroup keeps group_size 0: a stray attr on a per-channel fusion would push
    // the operator's X2 gate onto an incompatible scale.
    int64_t groupSize = match.isPergroup ? match.pergroupSize : 0;
    if (match.isPergroup) {
        int64_t groupSizeFromAttr = 0;
        if (match.matmul.GetAttr("group_size", groupSizeFromAttr) == GRAPH_SUCCESS && groupSizeFromAttr > 0) {
            if ((groupSizeFromAttr & 0xFFFF) != match.pergroupSize) {
                OPS_LOG_W(PASS_NAME,
                          "[MTQ_PERGROUP] node[%s] group_size attr K-segment %ld differs from the recognized "
                          "group size %ld; the attr wins.",
                          GetNodeName(match.matmul).c_str(), groupSizeFromAttr & 0xFFFF, match.pergroupSize);
            }
            groupSize = groupSizeFromAttr;
        }
    }
    // GNode::SetAttr takes mutable references in older public SDK headers.
    bool transposeA = match.transposeA;
    bool transposeB = match.transposeB;
    if (target.UpdateOutputDesc(0, match.outputDesc) != GRAPH_SUCCESS ||
        target.SetAttr(match.isWeightOnly ? "transpose_x" : "transpose_x1", transposeA) != GRAPH_SUCCESS ||
        target.SetAttr(match.isWeightOnly ? "transpose_weight" : "transpose_x2", transposeB) != GRAPH_SUCCESS ||
        target.SetAttr("dtype", outputType) != GRAPH_SUCCESS ||
        target.SetAttr("group_size", groupSize) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    int64_t enableUncache = 0;
    if (match.matmul.GetAttr("enable_uncache", enableUncache) == GRAPH_SUCCESS &&
        target.SetAttr("enable_uncache", enableUncache) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}

Status CreateEncodedScale(const GraphPtr& graph, const FusionMatch& match, GNode& constant)
{
    constant = Builder(graph.get())
                   .OpType("Const")
                   .Name((GetNodeName(match.matmul) + "_qbmm_scale").c_str())
                   .IrDefOutputs({{"y", Builder::kEsIrOutputRequired, ""}})
                   .InstanceOutputDataType("y", DT_UINT64)
                   .InstanceOutputShape("y", match.scaleDesc.GetShape().GetDims())
                   .InstanceOutputFormat("y", FORMAT_ND)
                   .Build();
    std::vector<uint8_t> scaleBytes(match.encodedScale.size() * sizeof(uint64_t));
    std::memcpy(scaleBytes.data(), match.encodedScale.data(), scaleBytes.size());
    Tensor value(match.scaleDesc, scaleBytes.data(), scaleBytes.size());
    if (constant.SetAttr("value", value) != GRAPH_SUCCESS ||
        constant.UpdateOutputDesc(0, match.scaleDesc) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}

// qbmmv4 y_scale: FP32[1] per-tensor requant multiplier = AscendQuant.scale. E2E
// verification settled the F2 question: amct's scale attribute IS the multiplier
// (the kernel epilogue applies it as x * y_scale), so it passes through verbatim -
// no reciprocal. Only non-finite/zero scales are rejected; the sign is unrestricted
// (the epilogue runs Muls, and a negative y_scale is a legal single-op input).
Status CreateRequantScaleConst(const GraphPtr& graph, const FusionMatch& match, GNode& constant)
{
    TensorDesc desc(Shape({1}), FORMAT_ND, DT_FLOAT);
    desc.SetOriginShape(desc.GetShape());
    desc.SetOriginFormat(FORMAT_ND);
    if (!SetOriginDataType(desc, DT_FLOAT)) {
        return GRAPH_FAILED;
    }
    float quantScale = 0;
    if (match.outputNode.GetAttr("scale", quantScale) != GRAPH_SUCCESS || !std::isfinite(quantScale) ||
        quantScale == 0.0f) {
        return GRAPH_FAILED;
    }
    const float multiplier = quantScale;
    constant = Builder(graph.get())
                   .OpType("Const")
                   .Name((GetNodeName(match.matmul) + "_qbmm_y_scale").c_str())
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

// Add(bias) Const re-materialization: the payload keeps the Add's bias dtype (FP16 or
// FP32 [N], both consumed by the pergroup kernel). Bits come from IsValidBiasAdd.
Status CreateBiasConst(const GraphPtr& graph, const FusionMatch& match, GNode& constant)
{
    const auto& x2Dims = match.x2Desc.GetShape().GetDims();
    const int64_t n = x2Dims.empty() ? 0 : (match.transposeB ? x2Dims[x2Dims.size() - 2] : x2Dims.back());
    TensorDesc desc(Shape({n}), FORMAT_ND, match.addBiasDtype);
    desc.SetOriginShape(desc.GetShape());
    desc.SetOriginFormat(FORMAT_ND);
    if (!SetOriginDataType(desc, match.addBiasDtype)) {
        return GRAPH_FAILED;
    }
    constant = Builder(graph.get())
                   .OpType("Const")
                   .Name((GetNodeName(match.matmul) + "_qbmm_bias").c_str())
                   .IrDefOutputs({{"y", Builder::kEsIrOutputRequired, ""}})
                   .InstanceOutputDataType("y", match.addBiasDtype)
                   .InstanceOutputShape("y", {n})
                   .InstanceOutputFormat("y", FORMAT_ND)
                   .Build();
    if (match.addBiasBits.size() != static_cast<size_t>(n) * (match.addBiasDtype == DT_FLOAT16 ? 2U : 4U)) {
        return GRAPH_FAILED;
    }
    Tensor value(desc, match.addBiasBits.data(), match.addBiasBits.size());
    if (constant.SetAttr("value", value) != GRAPH_SUCCESS || constant.UpdateOutputDesc(0, desc) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}

// Structural diagnostic for the _add family: a _add pattern that never matched
// structurally is silent (the engine never calls MeetRequirements for it), so the
// visible symptom - Add left outside - is indistinguishable from a rejection. When a
// no-Add two-node Dequant match runs while an Add follows the Dequant, print the
// observable causes: the Add input port (the pattern requires port 0), the bias-side
// producer type, and the Dequant consumer count.
void LogAddFollowsDequantHint(const FusionMatch& match)
{
    if (match.isThreeNodePattern || match.hasAdd || !IsNodeType(match.dequantOrRequant, "AscendDequant")) {
        return;
    }
    const auto users = match.dequantOrRequant.GetOutDataNodesAndPortIndexs(0);
    for (const auto& user : users) {
        if (!user.first || !IsNodeType(*user.first, "Add")) {
            continue;
        }
        const GNode& add = *user.first;
        const int64_t addPort = user.second;
        const int64_t biasPort = addPort == 0 ? 1 : 0;
        std::string biasProducer = "<unconnected>";
        const auto biasSource = GetInputSource(add, biasPort);
        if (biasSource.first) {
            AscendString producerName;
            biasProducer = NodeTypeOf(*biasSource.first);
            if (biasSource.first->GetName(producerName) == GRAPH_SUCCESS && producerName.GetString() != nullptr) {
                biasProducer += "(";
                biasProducer += producerName.GetString();
                biasProducer += ")";
            }
        }
        OPS_LOG_I(PASS_NAME,
                  "[MTQ_ADD_MISS] node[%s] the no-Add variant is taking over although Add node[%s] follows the "
                  "Dequant: the _add pattern did not produce a match (no [MTQ_REJECT] above means it never matched "
                  "structurally). Facts: dequant feeds Add input port=%ld (pattern requires 0; 1 = swapped Add "
                  "inputs), bias-side port=%ld producer=%s (Const/Constant or const Data required, one Cast "
                  "allowed), dequant consumer count=%zu (a shared Dequant blocks the _add match).",
                  GetNodeName(match.matmul).c_str(), GetNodeName(add).c_str(), addPort, biasPort, biasProducer.c_str(),
                  users.size());
    }
}

} // namespace

// Only direct Const cleanup needs graph-run state; matching and all edge
// rewiring are owned by PatternFusionPass and SubgraphRewriter.
struct MatmulQuantToFixpipeFusionPass::RunState {
    GraphPtr graph;
    std::vector<std::pair<std::string, std::string>> constInputs;

    explicit RunState(const GraphPtr& source) : graph(source) {}

    void TrackConstInputs(const FusionMatch& match)
    {
        const auto owner = GetNodeName(match.matmul);
        std::vector<GNode> nodes = {match.matmul, match.dequantOrRequant};
        if (match.isThreeNodePattern) {
            nodes.push_back(match.outputNode);
        }
        if (match.hasAdd) {
            nodes.push_back(match.addNode);
        }
        for (const auto& node : nodes) {
            for (const auto port : GetConnectedInputPorts(graph, node)) {
                const auto source = GetInputSource(node, port).first;
                if (source && (IsNodeType(*source, "Const") || IsNodeType(*source, "Constant"))) {
                    constInputs.emplace_back(owner, GetNodeName(*source));
                }
            }
        }
    }

    Status RemoveUnusedConstInputs()
    {
        for (const auto& input : constInputs) {
            // A failed replacement leaves its MatMul in the graph.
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

bool MatmulQuantToFixpipeFusionPass::HasRequiredPublicApis() { return PublicOriginApiAvailable(); }

ge::Status MatmulQuantToFixpipeFusionPass::Run(ge::GraphPtr& graph, ge::CustomPassContext& context)
{
    if (!IsTargetVersion()) {
        OPS_LOG_I(PASS_NAME,
                  "[MTQ_REJECT] pass not invoked: GE runtime version < 9.2.0 or origin-dtype API unavailable.");
        return ge::GRAPH_NOT_CHANGED;
    }
    return Fuse(graph, context);
}

std::vector<ge::fusion::PatternUniqPtr> MatmulQuantToFixpipeFusionPass::Patterns()
{
    std::vector<ge::fusion::PatternUniqPtr> patterns;
    // The three-node family must run before the two-node fallback family. Each family has
    // an optional Add(bias) variant: amct pergroup graphs keep `Dequant -> Add -> tail`
    // because the multi-dim deq_scale cannot absorb the bias (design 03-5.2).
    for (bool three : {true, false}) {
        for (const auto* type : {"MatMul", "BatchMatMul", "BatchMatMulV2", "MatMulV2"}) {
            for (const auto* quantType : {"AscendDequant", "AscendRequant"}) {
                if (three && std::strcmp(quantType, "AscendRequant") == 0) {
                    continue;
                }
                // The Add variants must register BEFORE their Add-less counterparts: the
                // engine applies the first accepted match, and the two-node Add-less
                // pattern (output = the Dequant tensor, external consumers allowed) also
                // matches MatMul+Dequant+Add graphs - if it ran first, the fusion would
                // absorb only the MatMul+Dequant pair and permanently strand the Add.
                // Registering _add first lets a rejected Add admission (ReadAddBiasConst
                // failure etc.) fall back to the Add-less variant (645-653 semantics).
                for (bool add : {true, false}) {
                    // AscendRequant two-node consumers consume the requant output directly;
                    // an Add between them is not an amct pergroup shape.
                    if (add && std::strcmp(quantType, "AscendRequant") == 0) {
                        continue;
                    }
                    for (bool bias : {false, true}) {
                        std::string name = three ? "matmul_dequant_quant" : "matmul_dequant_requant";
                        if (add) {
                            name += "_add";
                        }
                        ge::es::EsGraphBuilder builder(name.c_str());
                        auto* graph = builder.GetCGraphBuilder()->GetGraph();
                        auto a = builder.CreateInput(0);
                        auto b = builder.CreateInput(1);
                        auto optionalBias = bias ? builder.CreateInput(2) : ge::es::EsTensorHolder(nullptr);
                        auto scale = builder.CreateInput(bias ? 3 : 2);
                        auto matmul = Builder(graph)
                                          .Name("matmul")
                                          .OpType(type)
                                          .IrDefInputs({{"x1", Builder::kEsIrInputRequired, ""},
                                                        {"x2", Builder::kEsIrInputRequired, ""},
                                                        {"bias", Builder::kEsIrInputOptional, ""}})
                                          .IrDefOutputs({{"y", Builder::kEsIrOutputRequired, ""}})
                                          .Build();
                        graph->AddDataEdge(*a.GetProducer(), 0, matmul, 0);
                        graph->AddDataEdge(*b.GetProducer(), 0, matmul, 1);
                        if (bias) {
                            graph->AddDataEdge(*optionalBias.GetProducer(), 0, matmul, BIAS_INPUT);
                        }
                        auto dequant = Builder(graph)
                                           .Name("dequant")
                                           .OpType(quantType)
                                           .IrDefInputs({{"x", Builder::kEsIrInputRequired, ""},
                                                         {"scale", Builder::kEsIrInputRequired, ""}})
                                           .IrDefOutputs({{"y", Builder::kEsIrOutputRequired, ""}})
                                           .Build();
                        graph->AddDataEdge(matmul, 0, dequant, 0);
                        graph->AddDataEdge(*scale.GetProducer(), 0, dequant, 1);
                        auto tail = dequant;
                        GNode addNode;
                        if (add) {
                            auto addBias = builder.CreateInput(bias ? 4 : 3);
                            addNode = Builder(graph)
                                          .Name("biasAdd")
                                          .OpType("Add")
                                          .IrDefInputs({{"x1", Builder::kEsIrInputRequired, ""},
                                                        {"x2", Builder::kEsIrInputRequired, ""}})
                                          .IrDefOutputs({{"y", Builder::kEsIrOutputRequired, ""}})
                                          .Build();
                            graph->AddDataEdge(dequant, 0, addNode, 0);
                            graph->AddDataEdge(*addBias.GetProducer(), 0, addNode, 1);
                            tail = addNode;
                        }
                        if (three) {
                            auto quant = Builder(graph)
                                             .Name("quant")
                                             .OpType("AscendQuant")
                                             .IrDefInputs({{"x", Builder::kEsIrInputRequired, ""}})
                                             .IrDefOutputs({{"y", Builder::kEsIrOutputRequired, ""}})
                                             .Build();
                            graph->AddDataEdge(tail, 0, quant, 0);
                            tail = quant;
                        }
                        auto output = ge::es::EsTensorHolder(
                            builder.GetCGraphBuilder()->GetTensorHolderFromNode(tail, 0));
                        // Only the final tensor is a pattern output. A shared Dequant
                        // cannot be consumed by this three-node pattern and falls back to two nodes.
                        auto patternGraph = builder.BuildAndReset({output});
                        auto pattern = std::make_unique<ge::fusion::Pattern>(std::move(*patternGraph));
                        pattern->CaptureTensor({matmul, 0}).CaptureTensor({dequant, 0});
                        if (three) {
                            pattern->CaptureTensor({tail, 0});
                        }
                        if (add) {
                            // Captured after the optional quant so its index depends on three-ness.
                            pattern->CaptureTensor({addNode, 0});
                        }
                        patterns.push_back(std::move(pattern));
                    }
                }
            }
        }
    }
    return patterns;
}

namespace {
std::unique_ptr<FusionMatch> ReadPatternMatch(const std::unique_ptr<ge::fusion::MatchResult>& result)
{
    ge::fusion::NodeIo matmul, dequant, tail;
    if (!result || result->GetCapturedTensor(0, matmul) != GRAPH_SUCCESS ||
        result->GetCapturedTensor(1, dequant) != GRAPH_SUCCESS) {
        return nullptr;
    }
    AscendString name;
    result->GetPatternGraph().GetName(name);
    const std::string patternName = name.GetString() == nullptr ? "" : name.GetString();
    const bool three = patternName.rfind("matmul_dequant_quant", 0) == 0;
    const bool hasAdd = patternName.length() > 4 && patternName.compare(patternName.length() - 4, 4, "_add") == 0;
    tail = dequant;
    if (three && result->GetCapturedTensor(CAPTURE_TAIL_INDEX, tail) != GRAPH_SUCCESS) {
        return nullptr;
    }
    auto match = std::make_unique<FusionMatch>(matmul.node, dequant.node, tail.node, three);
    match->hasAdd = hasAdd;
    if (hasAdd) {
        // Captured order: matmul(0), dequant(1), [quant(2)], add(2 or 3).
        ge::fusion::NodeIo add;
        const size_t addIndex = three ? 3 : 2;
        if (result->GetCapturedTensor(addIndex, add) != GRAPH_SUCCESS) {
            return nullptr;
        }
        match->addNode = add.node;
        if (!three) {
            // Two-node + Add: the pattern output tensor is the Add's output, not the
            // Dequant's - outputNode drives the output dtype whitelist, the dump-output
            // mapping source, and the shape read. Taking the Dequant here checked the
            // wrong node's descriptors.
            match->outputNode = add.node;
        }
    }
    return match;
}
} // namespace

bool MatmulQuantToFixpipeFusionPass::MeetRequirements(const std::unique_ptr<ge::fusion::MatchResult>& result)
{
    auto match = ReadPatternMatch(result);
    if (!match || !state_ || !state_->graph) {
        OPS_LOG_I(PASS_NAME, "[MTQ_REJECT] pattern match decode failed (missing captured tensors or pass state).");
        return false;
    }
    if (match->hasAdd) {
        // Engine-level proof: the _add pattern produced a match and MeetRequirements is
        // running for it. If this line never appears while an Add follows a Dequant,
        // the engine itself found no _add match (see LogAddFollowsDequantHint).
        OPS_LOG_I(PASS_NAME,
                  "[MTQ_ADD_CANDIDATE] node[%s] _add pattern produced a match (three=%d); evaluating admission.",
                  GetNodeName(match->matmul).c_str(), static_cast<int32_t>(match->isThreeNodePattern));
    }
    // Runs for every no-Add two-node Dequant match: if an Add actually follows the
    // Dequant, the _add family missed it (structurally, or it was rejected earlier - the
    // preceding [MTQ_REJECT] lines say which). See LogAddFollowsDequantHint.
    LogAddFollowsDequantHint(*match);
    const auto users = match->matmul.GetOutDataNodesAndPortIndexs(0);
    if (users.size() != 1) {
        OPS_LOG_I(PASS_NAME, "[MTQ_REJECT] node[%s] matmul output has %zu consumers (need single consumer).",
                  GetNodeName(match->matmul).c_str(), users.size());
        return false;
    }
    FusionInputs inputs;
    if (!ReadFusionInputs(*match, inputs) || !PrepareFusionMatch(state_->graph, *match)) {
        return false; // reason logged inside
    }
    return true;
}

ge::fusion::GraphUniqPtr MatmulQuantToFixpipeFusionPass::Replacement(
    const std::unique_ptr<ge::fusion::MatchResult>& result)
{
    auto match = ReadPatternMatch(result);
    if (!match || !state_ || !PrepareFusionMatch(state_->graph, *match)) {
        if (match) {
            OPS_LOG_I(PASS_NAME,
                      "[MTQ_REPLACE_FAIL] node[%s] match decode/pass-state/preparation failed in Replacement.",
                      GetNodeName(match->matmul).c_str());
        }
        return nullptr;
    }
    auto boundary = result->ToSubgraphBoundary();
    std::vector<ge::fusion::SubgraphInput> inputs;
    if (!boundary || boundary->GetAllInputs(inputs) != GRAPH_SUCCESS) {
        OPS_LOG_I(PASS_NAME, "[MTQ_REPLACE_FAIL] node[%s] subgraph boundary unavailable (boundary=%d).",
                  GetNodeName(match->matmul).c_str(), boundary != nullptr);
        return nullptr;
    }
    ge::es::EsGraphBuilder builder("fixpipe_replacement");
    // The ES builder owns this graph until BuildAndReset. Helpers borrow it.
    auto graph = std::shared_ptr<Graph>(builder.GetCGraphBuilder()->GetGraph(), [](Graph*) {});
    auto target = CreateFusedMatmul(graph, *match);
    if (SetFusedMatmulAttributes(*match, target) != GRAPH_SUCCESS) {
        OPS_LOG_I(PASS_NAME, "[MTQ_REPLACE_FAIL] node[%s] SetFusedMatmulAttributes failed.",
                  GetNodeName(match->matmul).c_str());
        return nullptr;
    }
    FusionInputs sourceInputs;
    if (!ReadFusionInputs(*match, sourceInputs)) {
        OPS_LOG_I(PASS_NAME, "[MTQ_REPLACE_FAIL] node[%s] ReadFusionInputs failed inside Replacement.",
                  GetNodeName(match->matmul).c_str());
        return nullptr;
    }
    // Boundary order follows Patterns: A, B, optional MatMul bias, scale, optional Add bias.
    const bool matmulBias = sourceInputs.bias.first != nullptr;
    const size_t expected = 3U + (matmulBias ? 1U : 0U) + (match->hasAdd ? 1U : 0U);
    if (inputs.size() != expected) {
        OPS_LOG_I(PASS_NAME,
                  "[MTQ_REPLACE_FAIL] node[%s] boundary input count=%zu != expected=%zu (matmulBias=%d hasAdd=%d); "
                  "the engine's boundary diverges from the declared pattern inputs.",
                  GetNodeName(match->matmul).c_str(), inputs.size(), expected, static_cast<int32_t>(matmulBias),
                  static_cast<int32_t>(match->hasAdd));
        return nullptr;
    }
    // The Add bias and the MatMul's own bias port are mutually exclusive carriers.
    if (match->hasAdd && matmulBias) {
        OPS_LOG_I(PASS_NAME,
                  "[MTQ_REPLACE_FAIL] node[%s] Add bias and the MatMul's own bias port are mutually exclusive.",
                  GetNodeName(match->matmul).c_str());
        return nullptr;
    }
    const bool useV4 = match->isPergroup && match->isThreeNodePattern;
    int32_t biasPort = -1;
    if ((matmulBias || match->hasAdd) && target.GetInputIndexByName("bias", biasPort) != GRAPH_SUCCESS) {
        OPS_LOG_I(PASS_NAME, "[MTQ_REPLACE_FAIL] node[%s] target has no registered bias IR input.",
                  GetNodeName(match->matmul).c_str());
        return nullptr;
    }
    const size_t scaleIndex = 2U + (matmulBias ? 1U : 0U);
    for (size_t index = 0; index < inputs.size(); ++index) {
        auto input = builder.CreateInput(index);
        if (match->hasAdd && index == inputs.size() - 1) {
            // The Add bias is re-materialized below as a Const in the Add's own bias dtype
            // (FP16/FP32), not wired through.
            continue;
        }
        if (index == scaleIndex) {
            if (useV4) {
                // Pergroup deq_scale passes through untouched at x2_scale (port 4): the
                // FixPipe consumes it per group; requant is NOT re-encoded into it.
                if (ConnectInput(graph, *input.GetProducer(), 0, target, 4, match->scaleDesc) != GRAPH_SUCCESS) {
                    OPS_LOG_I(PASS_NAME,
                              "[MTQ_REPLACE_FAIL] node[%s] pergroup scale connect to x2_scale (port 4) failed.",
                              GetNodeName(match->matmul).c_str());
                    return nullptr;
                }
                continue;
            }
            if (match->isThreeNodePattern) {
                // Non-pergroup three-node: the encoded scale Const is created below.
                continue;
            }
            if (ConnectInput(graph, *input.GetProducer(), 0, target, FUSED_SCALE_PORT, match->scaleDesc) !=
                GRAPH_SUCCESS) {
                OPS_LOG_I(PASS_NAME, "[MTQ_REPLACE_FAIL] node[%s] two-node scale connect (port %ld) failed.",
                          GetNodeName(match->matmul).c_str(), static_cast<int64_t>(FUSED_SCALE_PORT));
                return nullptr;
            }
            continue;
        }
        // A / B / MatMul bias keep their boundary role; the bias lands on its named port.
        const int64_t targetPort = (matmulBias && index == static_cast<size_t>(BIAS_INPUT)) ?
                                       biasPort :
                                       static_cast<int64_t>(index);
        const TensorDesc& desc = index == 0 ? match->x1Desc : index == 1 ? match->x2Desc : match->biasDesc;
        if (ConnectInput(graph, *input.GetProducer(), 0, target, targetPort, desc) != GRAPH_SUCCESS) {
            OPS_LOG_I(PASS_NAME, "[MTQ_REPLACE_FAIL] node[%s] boundary input[%zu] connect to target port %ld failed.",
                      GetNodeName(match->matmul).c_str(), index, targetPort);
            return nullptr;
        }
    }
    std::vector<GNode> constNodes;
    if (match->hasAdd) {
        GNode bias;
        TensorDesc biasDesc;
        if (CreateBiasConst(graph, *match, bias) != GRAPH_SUCCESS || bias.GetOutputDesc(0, biasDesc) != GRAPH_SUCCESS ||
            ConnectInput(graph, bias, 0, target, biasPort, biasDesc) != GRAPH_SUCCESS) {
            OPS_LOG_I(PASS_NAME,
                      "[MTQ_REPLACE_FAIL] node[%s] Add-bias Const re-materialization (dtype=%d, elements=%zu) or "
                      "connect to bias port %d failed.",
                      GetNodeName(match->matmul).c_str(), static_cast<int32_t>(match->addBiasDtype),
                      match->addBiasBits.size() / (match->addBiasDtype == DT_FLOAT16 ? 2U : 4U), biasPort);
            return nullptr;
        }
        constNodes.push_back(bias);
    }
    if (match->isThreeNodePattern && !match->isPergroup) {
        GNode scale;
        if (CreateEncodedScale(graph, *match, scale) != GRAPH_SUCCESS ||
            ConnectInput(graph, scale, 0, target, FUSED_SCALE_PORT, match->scaleDesc) != GRAPH_SUCCESS) {
            OPS_LOG_I(PASS_NAME, "[MTQ_REPLACE_FAIL] node[%s] encoded scale Const creation or connect failed.",
                      GetNodeName(match->matmul).c_str());
            return nullptr;
        }
        constNodes.push_back(scale);
    }
    if (useV4) {
        GNode yScale;
        if (CreateRequantScaleConst(graph, *match, yScale) != GRAPH_SUCCESS) {
            OPS_LOG_I(PASS_NAME, "[MTQ_REPLACE_FAIL] node[%s] y_scale Const creation failed.",
                      GetNodeName(match->matmul).c_str());
            return nullptr;
        }
        TensorDesc yScaleDesc;
        if (yScale.GetOutputDesc(0, yScaleDesc) != GRAPH_SUCCESS ||
            ConnectInput(graph, yScale, 0, target, 5, yScaleDesc) != GRAPH_SUCCESS) {
            OPS_LOG_I(PASS_NAME, "[MTQ_REPLACE_FAIL] node[%s] y_scale connect (port 5) failed.",
                      GetNodeName(match->matmul).c_str());
            return nullptr;
        }
        constNodes.push_back(yScale);
    }
    if (!constNodes.empty()) {
        bool multi = true;
        for (auto node : constNodes) {
            node.SetAttr("_datadump_is_multiop", multi);
        }
        target.SetAttr("_datadump_is_multiop", multi);
    }
    if (!match->outputNode.GetOutDataNodesAndPortIndexs(0).empty() &&
        CopyDumpOutputMapping(match->outputNode, target) != GRAPH_SUCCESS) {
        OPS_LOG_I(PASS_NAME, "[MTQ_REPLACE_FAIL] node[%s] dump output mapping copy failed.",
                  GetNodeName(match->matmul).c_str());
        return nullptr;
    }
    auto output = ge::es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(target, 0));
    auto replacement = builder.BuildAndReset({output});
    if (!replacement) {
        OPS_LOG_I(PASS_NAME, "[MTQ_REPLACE_FAIL] node[%s] replacement graph build returned null.",
                  GetNodeName(match->matmul).c_str());
        return nullptr;
    }
    state_->TrackConstInputs(*match);
    return replacement;
}

ge::Status MatmulQuantToFixpipeFusionPass::Fuse(ge::GraphPtr& graph, ge::CustomPassContext& context)
{
    if (!graph || !graph->IsValid() || !PublicOriginApiAvailable()) {
        return ge::GRAPH_NOT_CHANGED;
    }
    state_ = std::make_shared<RunState>(graph);
    context.SetPassName(PASS_NAME);
    const auto status = ge::fusion::PatternFusionPass::Run(graph, context);
    const auto cleanup = state_->RemoveUnusedConstInputs();
    state_.reset();
    return cleanup == GRAPH_SUCCESS ? status : cleanup;
}

// This header macro is the GE component version, not the CANN package version.
// IsTargetVersion separately checks the runtime GE version and public APIs.
#if defined(GE_COMPILER_VERSION_NUM) && GE_COMPILER_VERSION_NUM >= 90200000
REG_FUSION_PASS(MatmulQuantToFixpipeFusionPass)
    .Stage(IsTargetVersion() ? ge::CustomPassStage::kCompatibleInherited : ge::CustomPassStage::kAfterInferShape);
#endif
} // namespace ops
