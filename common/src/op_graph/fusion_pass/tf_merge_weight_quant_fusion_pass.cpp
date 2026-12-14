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
 * \file tf_merge_weight_quant_fusion_pass.cpp
 * \brief TfMergeWeightQuant Fusion Pass
 *
 * Merge the weight const / bias const of the quant chain into the cube node
 * (equals the legacy TfMergeWeightQuantFusionPass of canndev):
 *
 *   [case1] cube has no third input, graph is cube + biasadd, usually in tf case
 *
 *                          \     /
 *                        WeightQuant        bias
 *                             |              /
 *                             V             /
 *   --> AscendQuant --> CUBE_NODE --> bias_add --> AscendDequant -->
 *
 *   [case2] cube has third input as its bias, usually in onnx case
 *
 *                          \     /
 *                        WeightQuant
 *                             |
 *                             V
 *   --> AscendQuant --> CUBE_NODE --> AscendDequant -->
 *                             ^
 *                             |
 *                            bias
 *
 * The pass walks the graph by itself (the legacy DefinePatterns semantic is
 * rebuilt by the structure detection of Run), and does the graph surgery:
 * - MergeWeight: fold the WeightQuant(AscendWeightQuant/Sub) input of the cube
 *   back to the weight const, set FORMAT_HWCN for MatMulV2, remove the Sub
 *   wrapper and relink (the legacy [to be delete] Sub branch is kept for
 *   behavior parity)
 * - MergeBias: attach the bias const to the cube bias input, remove the Cast
 *   wrapper, cast the fp32 const data to int32 in place, remove the BiasAdd
 *   node and relink the cube output to the BiasAdd consumers
 */

#include "fusion_pass/fixpipe_fusion_report_utils.h"
#include "fusion_pass/tf_merge_weight_quant_fusion_pass.h"
#include "fusion_pass/tf_merge_weight_quant_weak_import.h"

#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "error_util.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "graph/graph.h"
#include "graph/gnode.h"
#include "graph/tensor.h"
#include "version/ge-compiler_version.h"

namespace ops {
namespace {

constexpr char kPassName[] = "TfMergeWeightQuantFusionPass";

constexpr char kOpTypeConv2D[] = "Conv2D";
constexpr char kOpTypeMatMulV2[] = "MatMulV2";
constexpr char kOpTypeDeconvolution[] = "Deconvolution";
constexpr char kOpTypeDepthwiseConv2D[] = "DepthwiseConv2D";
constexpr char kOpTypeConv2DTransposeD[] = "Conv2DTransposeD";
constexpr char kOpTypeBatchMatMulV2[] = "BatchMatMulV2";
constexpr char kOpTypeConv3D[] = "Conv3D";
constexpr char kOpTypeCast[] = "Cast";
constexpr char kOpTypePad[] = "Pad";
constexpr char kOpTypeBiasAdd[] = "BiasAdd";
constexpr char kOpTypeAdd[] = "Add";
constexpr char kOpTypeAscendQuant[] = "AscendQuant";
constexpr char kOpTypeSub[] = "Sub";
constexpr char kOpTypeAscendWeightQuant[] = "AscendWeightQuant";
constexpr char kOpTypeAscendDequant[] = "AscendDequant";
constexpr char kOpTypeSplit[] = "Split";
constexpr char kOpTypeConcatV2[] = "ConcatV2";
constexpr char kOpTypeConcat[] = "Concat";
constexpr char kOpTypeConst[] = "Const";
constexpr char kOpTypeConstant[] = "Constant";
constexpr char kOpTypeIdentity[] = "Identity";
constexpr char kConstValueAttr[] = "value";

constexpr int32_t kCubeQuantInputIdx = 0;
constexpr int32_t kCubeWeightInputIdx = 1;
constexpr int32_t kCubeBiasLinkIdx = 2;
constexpr int32_t kBiasAddBiasInputIdx = 1;
constexpr size_t kCubeMinInputWithWeight = 2;
constexpr size_t kWeightQuantMinInputSize = 2;
constexpr int32_t kWeightQuantConstInputCnt = 2; // the AscendWeightQuant takes the weight const and the offset const
constexpr size_t kCubeInputSizeWithBias = 3;

// equals the legacy pattern0/1 cube types: AscendQuant -> CUBE_NODE (direct) with WeightQuant on input 1
//
//   [pattern0]
//                          \     /
//                        WeightQuant
//                             |
//                             V
//   --> AscendQuant --> CUBE_NODE --> AscendDequant -->
//
//   [pattern1] the BiasAdd form between the cube and the AscendDequant
//
//                          \     /
//                        WeightQuant        Const(bias)
//                             |              /
//                             V             /
//   --> AscendQuant --> CUBE_NODE --> BiasAdd --> AscendDequant -->
const std::set<std::string> kDirectQuantCubeTypes = {kOpTypeConv2D,           kOpTypeMatMulV2,
                                                     kOpTypeDeconvolution,    kOpTypeDepthwiseConv2D,
                                                     kOpTypeConv2DTransposeD, kOpTypeConv3D};
// equals the legacy pattern2/3 cube types: AscendQuant -> Pad -> CUBE_NODE
//
//   [pattern2]
//                            \     /
//                          WeightQuant
//                               |
//                               V
//   --> AscendQuant --> Pad -> CUBE_NODE --> AscendDequant -->
//
//   [pattern3] the BiasAdd form between the cube and the AscendDequant
//
//                            \     /
//                          WeightQuant        Const(bias)
//                               |              /
//                               V             /
//   --> AscendQuant --> Pad -> CUBE_NODE --> BiasAdd --> AscendDequant -->
const std::set<std::string> kPadQuantCubeTypes = {kOpTypeConv2D, kOpTypeDepthwiseConv2D, kOpTypeConv3D};
// equals the legacy pattern4/5 cube types: AscendQuant -> Split -> CUBE_NODE
//
//   [pattern4]
//                            \     /
//                          WeightQuant       Const(bias)
//                               |            /
//                               V           /
//   AscendQuant --> Split -> CUBE_NODE --> BiasAdd --> ConcatV2 --> AscendDequant -->
//
//   [pattern5] the direct Concat form, the cube type is Conv2D only
//
//                            \     /
//                          WeightQuant
//                               |
//                               V
//   AscendQuant --> Split -> CUBE_NODE --> ConcatV2 --> AscendDequant -->
const std::set<std::string> kSplitQuantCubeTypes = {kOpTypeConv2D, kOpTypeConv3D};
// equals the legacy pattern6 cube types: AscendQuant -> CUBE_NODE without WeightQuant
//
//   [pattern6] the MatMul family cube without WeightQuant, the bias add slot is Add or BiasAdd
//
//                          Const(weight)   Const(bias)
//                            |              /
//                            V             /
//   --> AscendQuant --> CUBE_NODE --> Add/BiasAdd --> AscendDequant -->
const std::set<std::string> kPattern6CubeTypes = {kOpTypeMatMulV2, kOpTypeBatchMatMulV2};

void SetTensorOriginDtype(ge::TensorDesc& tensorDesc, const ge::DataType& dstDtype)
{
#if GE_COMPILER_VERSION_NUM >= 90300000U
    if (tf_merge_weight_quant_public_api::GetOriginDataType == nullptr ||
        tf_merge_weight_quant_public_api::SetOriginDataType == nullptr) {
        return;
    }
    if (tensorDesc.GetOriginDataType() != dstDtype) {
        tensorDesc.SetOriginDataType(dstDtype);
    }
#endif
}

std::string NodeType(const ge::GNode& node)
{
    ge::AscendString type;
    if (node.GetType(type) != ge::GRAPH_SUCCESS) {
        return "";
    }
    return (type.GetString() == nullptr) ? "" : type.GetString();
}

std::string NodeName(const ge::GNode& node)
{
    ge::AscendString name;
    if (node.GetName(name) != ge::GRAPH_SUCCESS) {
        return "";
    }
    return (name.GetString() == nullptr) ? "" : name.GetString();
}

bool IsTypeOf(const ge::GNodePtr& node, const char* opType)
{
    if (node == nullptr) {
        return false;
    }
    return NodeType(*node) == opType;
}

// the candidate universe of the legacy PATN_CUBENODE: the union of the chain type sets (the pad
// and the split sets are subsets of the direct set, the pattern6 set adds the MatMul family)
bool IsCubeType(const std::string& opType)
{
    return kDirectQuantCubeTypes.count(opType) > 0U || kPattern6CubeTypes.count(opType) > 0U;
}

bool IsWeightQuantType(const std::string& opType) { return opType == kOpTypeAscendWeightQuant || opType == kOpTypeSub; }

bool IsConstNodeType(const std::string& opType) { return opType == kOpTypeConst || opType == kOpTypeConstant; }

ge::GNodePtr GetInputNode(const ge::GNode& node, int32_t port) { return node.GetInDataNodesAndPortIndexs(port).first; }

// dereference the non-null node pointers into GNode copies for the fusion report: the copies
// stay readable after the graph surgery removes the absorbed nodes from the graph
std::vector<ge::GNode> CollectNodes(const std::vector<ge::GNodePtr>& nodePtrs)
{
    std::vector<ge::GNode> nodes;
    for (const auto& nodePtr : nodePtrs) {
        if (nodePtr != nullptr) {
            nodes.emplace_back(*nodePtr);
        }
    }
    return nodes;
}

// equals the legacy GetConstNode: return the node itself when it is a const, otherwise trace the
// input nodes for a const (one Identity level is pierced)
ge::GNodePtr TraceConstNode(const ge::GNodePtr& node)
{
    if (node == nullptr) {
        return nullptr;
    }
    if (IsConstNodeType(NodeType(*node))) {
        return node;
    }
    for (uint32_t i = 0; i < node->GetInputsSize(); ++i) {
        auto nodeUp = node->GetInDataNodesAndPortIndexs(static_cast<int32_t>(i)).first;
        if (nodeUp == nullptr) {
            continue;
        }
        if (NodeType(*nodeUp) == kOpTypeIdentity) {
            for (uint32_t j = 0; j < nodeUp->GetInputsSize(); ++j) {
                auto nodeUpUp = nodeUp->GetInDataNodesAndPortIndexs(static_cast<int32_t>(j)).first;
                if (nodeUpUp != nullptr && IsConstNodeType(NodeType(*nodeUpUp))) {
                    return nodeUpUp;
                }
            }
        } else if (IsConstNodeType(NodeType(*nodeUp))) {
            return nodeUp;
        }
    }
    return nullptr;
}

// equals the legacy RemoveNodeIncConstNode: unlink the const inputs of the node (an Identity input
// is removed with its const edge unlinked), then remove the node itself
ge::Status RemoveNodeIncConstNode(ge::Graph& graph, const ge::GNodePtr& node)
{
    for (uint32_t i = 0; i < node->GetInputsSize(); ++i) {
        auto inPair = node->GetInDataNodesAndPortIndexs(static_cast<int32_t>(i));
        const ge::GNodePtr nodeUp = inPair.first;
        if (nodeUp == nullptr) {
            continue;
        }
        if (NodeType(*nodeUp) == kOpTypeIdentity) {
            for (uint32_t j = 0; j < nodeUp->GetInputsSize(); ++j) {
                auto upPair = nodeUp->GetInDataNodesAndPortIndexs(static_cast<int32_t>(j));
                if (upPair.first == nullptr || !IsConstNodeType(NodeType(*upPair.first))) {
                    continue;
                }
                if (graph.RemoveEdge(*upPair.first, upPair.second, *nodeUp, static_cast<int32_t>(j)) !=
                    ge::GRAPH_SUCCESS) {
                    OPS_LOG_E(kPassName, "Fail to remove edge from node[%s] to node[%s].",
                              NodeName(*upPair.first).c_str(), NodeName(*nodeUp).c_str());
                    return ge::GRAPH_FAILED;
                }
            }
            if (graph.RemoveNode(*nodeUp) != ge::GRAPH_SUCCESS) {
                OPS_LOG_E(kPassName, "Remove node %s failed", NodeName(*nodeUp).c_str());
                return ge::GRAPH_FAILED;
            }
        } else if (IsConstNodeType(NodeType(*nodeUp))) {
            // equals the legacy Unlink whose result is ignored; the removal failure is dropped
            // silently here (the node removal below still guards the consistency)
            (void)graph.RemoveEdge(*nodeUp, inPair.second, *node, static_cast<int32_t>(i));
        }
    }

    if (graph.RemoveNode(*node) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Remove node %s failed", NodeName(*node).c_str());
        return ge::GRAPH_FAILED;
    }
    return ge::SUCCESS;
}

bool HasAnyOutputConsumer(const ge::GNodePtr& node)
{
    for (uint32_t port = 0; port < node->GetOutputsSize(); ++port) {
        if (!node->GetOutDataNodesAndPortIndexs(static_cast<int32_t>(port)).empty()) {
            return true;
        }
    }
    return false;
}

// equals the legacy remove_nodes_from_map: only the nodes without any output consumer are removed
ge::Status RemoveIsolatedNodes(ge::Graph& graph, const std::vector<ge::GNodePtr>& delNodes)
{
    for (const auto& node : delNodes) {
        if (node == nullptr) {
            return ge::GRAPH_FAILED;
        }
        if (HasAnyOutputConsumer(node)) {
            continue;
        }
        if (RemoveNodeIncConstNode(graph, node) != ge::SUCCESS) {
            OPS_LOG_E(kPassName, "Remove node[%s] failed", NodeName(*node).c_str());
            return ge::GRAPH_FAILED;
        }
    }
    return ge::SUCCESS;
}

// report one structure match, the report failure is only warned (the statistic is non fatal)
void ReportMatchResult(const std::vector<ge::GNode>& matchedNodes, ge::CustomPassContext& passContext)
{
    if (ops::fusion::ReportMatchNodes(matchedNodes, passContext) != ge::SUCCESS) {
        OPS_LOG_W(kPassName, "ReportMatch failed, match_times statistic may be incomplete.");
    }
}

// the deferred removal entry of the absorbed nodes collected by the graph surgery (an empty
// input is a no-op)
ge::Status RemoveAbsorbedNodes(ge::Graph& graph, const std::vector<ge::GNodePtr>& absorbedNodes)
{
    if (absorbedNodes.empty()) {
        return ge::SUCCESS;
    }
    if (RemoveIsolatedNodes(graph, absorbedNodes) != ge::SUCCESS) {
        OPS_LOG_E(kPassName, "RemoveNodesFromMap failed.");
        return ge::GRAPH_FAILED;
    }
    return ge::SUCCESS;
}

// report the fusion effect while the absorbed nodes are still referenced by the graph, then run
// the deferred removal (the report contract, see fixpipe_fusion_report_utils.h)
ge::Status ReportFuseAndRemoveAbsorbed(ge::Graph& graph, const std::vector<ge::GNode>& matchedNodes,
                                       const std::vector<ge::GNodePtr>& absorbedNodes,
                                       ge::CustomPassContext& passContext)
{
    if (ops::fusion::ReportFuseNodes(matchedNodes, {}, passContext) != ge::SUCCESS) {
        OPS_LOG_W(kPassName, "ReportFuse failed, effect_times statistic may be incomplete.");
    }
    return RemoveAbsorbedNodes(graph, absorbedNodes);
}

// pattern6: the cube has no WeightQuant, set the weight input desc and the weight node output
// desc HWCN directly (equals the legacy null branch)
ge::Status MergeWeightWithoutQuant(const ge::GNodePtr& cubeNode)
{
    OPS_LOG_D(kPassName, "Start to merge weight (no weight quant, set HWCN directly).");
    if (cubeNode->GetInputsSize() < kCubeMinInputWithWeight) {
        OPS_LOG_E(kPassName, "Cube node[%s] pattern is not support, check model.", NodeName(*cubeNode).c_str());
        return ge::GRAPH_FAILED;
    }
    auto weightNode = GetInputNode(*cubeNode, kCubeWeightInputIdx);
    if (weightNode == nullptr) {
        OPS_LOG_E(kPassName, "Cube node[%s] has no weight input.", NodeName(*cubeNode).c_str());
        return ge::GRAPH_FAILED;
    }
    ge::TensorDesc weightDesc;
    if (cubeNode->GetInputDesc(kCubeWeightInputIdx, weightDesc) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Get weight input desc of op [name: %s] failed.", NodeName(*cubeNode).c_str());
        return ge::GRAPH_FAILED;
    }
    weightDesc.SetFormat(ge::FORMAT_HWCN);
    weightDesc.SetOriginFormat(ge::FORMAT_HWCN);
    if (cubeNode->UpdateInputDesc(kCubeWeightInputIdx, weightDesc) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Update second input of op [name: %s] failed.", NodeName(*cubeNode).c_str());
        return ge::GRAPH_FAILED;
    }
    ge::TensorDesc constDesc;
    if (weightNode->GetOutputDesc(0, constDesc) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Get output desc of op [name: %s] failed.", NodeName(*weightNode).c_str());
        return ge::GRAPH_FAILED;
    }
    constDesc.SetFormat(ge::FORMAT_HWCN);
    constDesc.SetOriginFormat(ge::FORMAT_HWCN);
    if (weightNode->UpdateOutputDesc(0, constDesc) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Update first output of op [name: %s] failed.", NodeName(*weightNode).c_str());
        return ge::GRAPH_FAILED;
    }
    return ge::SUCCESS;
}

// the legacy [to be delete] Sub branch, kept for behavior parity: link the const input of the
// Sub wrapper to the cube weight input and remove the Sub node (the removal is deferred to the
// caller, collected here after the edge surgery, removed after the fusion report)
ge::Status MergeWeightFromSub(ge::Graph& graph, const ge::GNodePtr& cubeNode, const ge::GNodePtr& subNode,
                              std::vector<ge::GNodePtr>& absorbedNodes)
{
    OPS_LOG_D(kPassName, "Start to merge weight (Sub wrapper branch).");
    auto subInNode = GetInputNode(*subNode, kCubeQuantInputIdx);
    if (subInNode == nullptr) {
        OPS_LOG_E(kPassName, "Get sub node's first const node failed.");
        return ge::GRAPH_FAILED;
    }
    auto weightConstNode = TraceConstNode(subInNode);
    if (weightConstNode == nullptr) {
        OPS_LOG_E(kPassName, "Get sub node's first const node failed.");
        return ge::GRAPH_FAILED;
    }
    // update the weight op desc
    ge::TensorDesc tensorDesc;
    if (weightConstNode->GetOutputDesc(0, tensorDesc) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Get first output of op [name: %s] failed.", NodeName(*weightConstNode).c_str());
        return ge::GRAPH_FAILED;
    }
    if (NodeType(*cubeNode) == kOpTypeMatMulV2) {
        tensorDesc.SetFormat(ge::FORMAT_HWCN);
        tensorDesc.SetOriginFormat(ge::FORMAT_HWCN);
    }
    if (weightConstNode->UpdateOutputDesc(0, tensorDesc) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Update first output of op [name: %s, type: %s] failed.",
                  NodeName(*weightConstNode).c_str(), NodeType(*weightConstNode).c_str());
        return ge::GRAPH_FAILED;
    }
    if (cubeNode->UpdateInputDesc(kCubeWeightInputIdx, tensorDesc) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Update second input of op [name: %s, type: %s] failed.", NodeName(*cubeNode).c_str(),
                  NodeType(*cubeNode).c_str());
        return ge::GRAPH_FAILED;
    }
    // remove the link between the cube and the sub, relink the const node
    if (graph.RemoveEdge(*subNode, 0, *cubeNode, kCubeWeightInputIdx) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Node[%s] remove outputdata edge error.", NodeName(*subNode).c_str());
        return ge::GRAPH_FAILED;
    }
    if (graph.AddDataEdge(*weightConstNode, 0, *cubeNode, kCubeWeightInputIdx) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Add edge from src node[%s] to dst node[%s] failed.", NodeName(*weightConstNode).c_str(),
                  NodeName(*cubeNode).c_str());
        return ge::GRAPH_FAILED;
    }
    absorbedNodes.push_back(subNode);
    OPS_LOG_D(kPassName, "Merge weight end.");
    return ge::SUCCESS;
}

// the MatMulV2 form of the AscendWeightQuant branch: set the weight/offset const descs, the
// weight quant input/output descs all to HWCN (equals the legacy behavior). The weightOutDesc
// and the offsetOutDesc are updated in place, the caller keeps using the mutated values
void UpdateAwqHwcnDescs(const ge::GNodePtr& weightConstNode, const ge::GNodePtr& offsetConstNode,
                        const ge::GNodePtr& weightQuantNode, ge::TensorDesc& weightOutDesc,
                        ge::TensorDesc& offsetOutDesc)
{
    weightOutDesc.SetFormat(ge::FORMAT_HWCN);
    weightOutDesc.SetOriginFormat(ge::FORMAT_HWCN);
    offsetOutDesc.SetFormat(ge::FORMAT_HWCN);
    offsetOutDesc.SetOriginFormat(ge::FORMAT_HWCN);
    (void)weightConstNode->UpdateOutputDesc(0, weightOutDesc);
    (void)offsetConstNode->UpdateOutputDesc(0, offsetOutDesc);
    for (int32_t idx = 0; idx < kWeightQuantConstInputCnt; ++idx) {
        ge::TensorDesc wqInDesc;
        if (weightQuantNode->GetInputDesc(idx, wqInDesc) != ge::GRAPH_SUCCESS) {
            continue;
        }
        wqInDesc.SetFormat(ge::FORMAT_HWCN);
        wqInDesc.SetOriginFormat(ge::FORMAT_HWCN);
        (void)weightQuantNode->UpdateInputDesc(idx, wqInDesc);
    }
    ge::TensorDesc wqOutDesc;
    if (weightQuantNode->GetOutputDesc(0, wqOutDesc) == ge::GRAPH_SUCCESS) {
        wqOutDesc.SetFormat(ge::FORMAT_HWCN);
        wqOutDesc.SetOriginFormat(ge::FORMAT_HWCN);
        (void)weightQuantNode->UpdateOutputDesc(0, wqOutDesc);
    }
}

// AscendWeightQuant branch: update the format of the weight/offset const, the weight quant and
// the cube filter desc, no edge change (equals the legacy behavior)
ge::Status MergeWeightFromAwq(const ge::GNodePtr& cubeNode, const ge::GNodePtr& weightQuantNode)
{
    OPS_LOG_D(kPassName, "Start to merge weight (AscendWeightQuant branch).");
    if (weightQuantNode->GetInputsSize() < kWeightQuantMinInputSize) {
        OPS_LOG_E(kPassName, "The number of input nodes for weight quant [%s] should be greater than 2.",
                  NodeName(*weightQuantNode).c_str());
        return ge::GRAPH_FAILED;
    }
    auto weightConstNode = TraceConstNode(GetInputNode(*weightQuantNode, 0));
    if (weightConstNode == nullptr) {
        OPS_LOG_E(kPassName, "Get sub node's first const node failed.");
        return ge::GRAPH_FAILED;
    }
    auto offsetConstNode = TraceConstNode(GetInputNode(*weightQuantNode, 1));
    if (offsetConstNode == nullptr) {
        OPS_LOG_E(kPassName, "Get sub node's second const node failed.");
        return ge::GRAPH_FAILED;
    }
    ge::TensorDesc weightOutDesc;
    if (weightConstNode->GetOutputDesc(0, weightOutDesc) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Get first output of op [name: %s] failed.", NodeName(*weightConstNode).c_str());
        return ge::GRAPH_FAILED;
    }
    ge::TensorDesc offsetOutDesc;
    if (offsetConstNode->GetOutputDesc(0, offsetOutDesc) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Get first output of op [name: %s] failed.", NodeName(*offsetConstNode).c_str());
        return ge::GRAPH_FAILED;
    }
    if (NodeType(*cubeNode) == kOpTypeMatMulV2) {
        UpdateAwqHwcnDescs(weightConstNode, offsetConstNode, weightQuantNode, weightOutDesc, offsetOutDesc);
    }
    // update the cube filter input desc to follow the weight const format
    ge::TensorDesc cubeFilterDesc;
    if (cubeNode->GetInputDesc(kCubeWeightInputIdx, cubeFilterDesc) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Get second input of op [name: %s] failed.", NodeName(*cubeNode).c_str());
        return ge::GRAPH_FAILED;
    }
    cubeFilterDesc.SetFormat(weightOutDesc.GetFormat());
    cubeFilterDesc.SetOriginFormat(weightOutDesc.GetOriginFormat());
    if (cubeNode->UpdateInputDesc(kCubeWeightInputIdx, cubeFilterDesc) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Update second input of op [name: %s] failed.", NodeName(*cubeNode).c_str());
        return ge::GRAPH_FAILED;
    }
    OPS_LOG_D(kPassName, "Merge weight end.");
    return ge::SUCCESS;
}

// equals the legacy MergeWeight: fold the WeightQuant input of the cube back to the weight const.
// The removal of the absorbed nodes is deferred to the caller: the fusion report must observe
// them while they are still referenced by the graph (see fixpipe_fusion_report_utils.h)
ge::Status MergeWeight(ge::Graph& graph, const ge::GNodePtr& cubeNode, const ge::GNodePtr& weightQuantNode,
                       std::vector<ge::GNodePtr>& absorbedNodes)
{
    // pattern6: the cube (MatMulV2/BatchMatMulV2) has no WeightQuant, set the weight input HWCN directly
    if (weightQuantNode == nullptr) {
        return MergeWeightWithoutQuant(cubeNode);
    }
    // the legacy [to be delete] Sub branch, kept for behavior parity
    if (NodeType(*weightQuantNode) == kOpTypeSub) {
        return MergeWeightFromSub(graph, cubeNode, weightQuantNode, absorbedNodes);
    }
    // defense in depth: the callers validate the weight quant typing, an unexpected node type
    // here would be treated as an AscendWeightQuant and corrupt the traced const formats
    if (NodeType(*weightQuantNode) != kOpTypeAscendWeightQuant) {
        OPS_LOG_E(kPassName, "Weight quant node[%s, %s] is neither an AscendWeightQuant nor a Sub.",
                  NodeName(*weightQuantNode).c_str(), NodeType(*weightQuantNode).c_str());
        return ge::GRAPH_FAILED;
    }
    return MergeWeightFromAwq(cubeNode, weightQuantNode);
}

// equals the legacy MergeBiasWithCast: the bias is wrapped by a Cast node, attach the traced const
// to the cube bias input directly
// case2 (isBiasAndCubeDirectLink): the cast itself occupies the cube bias input, unlink it first,
// otherwise the const edge lands on an occupied port (a duplicate edge at best or a hard failure)
// and the cast keeps the cube as a consumer so the deferred removal never applies
ge::Status MergeBiasWithCast(ge::Graph& graph, const ge::GNodePtr& cubeNode, const ge::GNodePtr& castNode,
                             bool isBiasAndCubeDirectLink)
{
    OPS_LOG_D(kPassName, "Merge bias with the Cast wrapper, attach the traced const to the cube bias input.");
    auto castInNode = GetInputNode(*castNode, 0);
    if (castInNode == nullptr) {
        OPS_LOG_E(kPassName, "Cast node[%s] don't have input!", NodeName(*castNode).c_str());
        return ge::GRAPH_FAILED;
    }
    auto biasNode = TraceConstNode(castInNode);
    if (biasNode == nullptr) {
        OPS_LOG_E(kPassName, "Get bias node failed.");
        return ge::GRAPH_FAILED;
    }

    // equals the legacy UpdateInputDesc("bias", desc): update by the bias input index
    ge::TensorDesc biasOutDesc;
    if (biasNode->GetOutputDesc(0, biasOutDesc) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Get first output of op [name: %s] failed.", NodeName(*biasNode).c_str());
        return ge::GRAPH_FAILED;
    }
    (void)cubeNode->UpdateInputDesc(kCubeBiasLinkIdx, biasOutDesc);
    if (isBiasAndCubeDirectLink) {
        // the remove-then-add sequence equals the MergeWeight Sub branch and the bias add relink:
        // the transient free port window carries no new failure class
        if (graph.RemoveEdge(*castNode, 0, *cubeNode, kCubeBiasLinkIdx) != ge::GRAPH_SUCCESS) {
            OPS_LOG_E(kPassName, "Remove edge from node[%s] to node[%s] failed.", NodeName(*castNode).c_str(),
                      NodeName(*cubeNode).c_str());
            return ge::GRAPH_FAILED;
        }
    }
    if (graph.AddDataEdge(*biasNode, 0, *cubeNode, kCubeBiasLinkIdx) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Add edge from src node[%s] to dst node[%s] failed.", NodeName(*biasNode).c_str(),
                  NodeName(*cubeNode).c_str());
        return ge::GRAPH_FAILED;
    }
    return ge::SUCCESS;
}

// cast the fp32 data of the bias const to int32 in place: read the value attr tensor, convert
// element-wise, write the tensor and the output desc back (the origin dtype follows the weak
// import). No action when the data type is not fp32
ge::Status ConvertBiasConstToInt32(const ge::GNodePtr& biasConst, ge::TensorDesc& biasOutDesc)
{
    if (biasOutDesc.GetDataType() != ge::DT_FLOAT) {
        return ge::SUCCESS;
    }
    OPS_LOG_D(kPassName, "Cast node[%s] dtype from fp32 to int32.", NodeName(*biasConst).c_str());
    ge::Tensor constTensor;
    if (biasConst->GetAttr(ge::AscendString(kConstValueAttr), constTensor) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Get data pointer of node[%s] failed.", NodeName(*biasConst).c_str());
        return ge::GRAPH_FAILED;
    }
    const float* floatData = reinterpret_cast<const float*>(constTensor.GetData());
    if (floatData == nullptr) {
        OPS_LOG_E(kPassName, "Get data pointer of node[%s] failed.", NodeName(*biasConst).c_str());
        return ge::GRAPH_FAILED;
    }
    const size_t dataSize = constTensor.GetSize() / sizeof(float);
    std::vector<int32_t> intData(dataSize, 0);
    for (size_t i = 0; i < dataSize; ++i) {
        intData[i] = static_cast<int32_t>(floatData[i]);
    }
    if (constTensor.SetData(reinterpret_cast<const uint8_t*>(intData.data()), dataSize * sizeof(int32_t)) !=
        ge::GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Set data to const node[%s] failed.", NodeName(*biasConst).c_str());
        return ge::GRAPH_FAILED;
    }
    // keep the tensor inner desc consistent with the converted data
    ge::TensorDesc tensorInnerDesc = constTensor.GetTensorDesc();
    tensorInnerDesc.SetDataType(ge::DT_INT32);
    (void)constTensor.SetTensorDesc(tensorInnerDesc);
    if (biasConst->SetAttr(ge::AscendString(kConstValueAttr), constTensor) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Set data to const node[%s] failed.", NodeName(*biasConst).c_str());
        return ge::GRAPH_FAILED;
    }
    // update the const node output desc
    biasOutDesc.SetDataType(ge::DT_INT32);
    SetTensorOriginDtype(biasOutDesc, ge::DT_INT32);
    if (biasConst->UpdateOutputDesc(0, biasOutDesc) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Update first output of op [name: %s] failed.", NodeName(*biasConst).c_str());
        return ge::GRAPH_FAILED;
    }
    return ge::SUCCESS;
}

// equals the legacy MergeBiasNoCast: the bias is a direct const, cast the fp32 data to int32 in
// place and attach the const to the cube bias input
ge::Status MergeBiasNoCast(ge::Graph& graph, const ge::GNodePtr& cubeNode, const ge::GNodePtr& biasConst,
                           bool isBiasAndCubeDirectLink)
{
    ge::TensorDesc biasOutDesc;
    if (biasConst->GetOutputDesc(0, biasOutDesc) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Get first output of op [name: %s] failed.", NodeName(*biasConst).c_str());
        return ge::GRAPH_FAILED;
    }
    if (ConvertBiasConstToInt32(biasConst, biasOutDesc) != ge::SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // update the bias input desc and link the const node
    ge::TensorDesc updatedDesc;
    if (biasConst->GetOutputDesc(0, updatedDesc) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(kPassName, "Get first output of op [name: %s] failed.", NodeName(*biasConst).c_str());
        return ge::GRAPH_FAILED;
    }
    (void)cubeNode->UpdateInputDesc(kCubeBiasLinkIdx, updatedDesc);
    if (!isBiasAndCubeDirectLink) {
        if (graph.AddDataEdge(*biasConst, 0, *cubeNode, kCubeBiasLinkIdx) != ge::GRAPH_SUCCESS) {
            OPS_LOG_E(kPassName, "Add edge from src node[%s] to dst node[%s] failed.", NodeName(*biasConst).c_str(),
                      NodeName(*cubeNode).c_str());
            return ge::GRAPH_FAILED;
        }
    }
    return ge::SUCCESS;
}

// remove the BiasAdd and relink the cube output to the BiasAdd consumers: the BiasAdd inputs are
// unlinked, every consumer of its output anchor 0 is re-fed from the cube output (equals the
// legacy UnlinkAll plus the AddEdge sequence)
ge::Status RelinkBiasAddConsumers(ge::Graph& graph, const ge::GNodePtr& cubeNode, const ge::GNodePtr& biasAdd)
{
    // snapshot the consumers of the bias add output before unlinking
    auto consumers = biasAdd->GetOutDataNodesAndPortIndexs(0);
    // equals the legacy UnlinkAll of all the bias add inputs (the failure is dropped silently)
    for (uint32_t i = 0; i < biasAdd->GetInputsSize(); ++i) {
        auto inPair = biasAdd->GetInDataNodesAndPortIndexs(static_cast<int32_t>(i));
        if (inPair.first != nullptr) {
            (void)graph.RemoveEdge(*inPair.first, inPair.second, *biasAdd, static_cast<int32_t>(i));
        }
    }
    // equals the legacy UnlinkAll of the bias add outputs plus the AddEdge of the cube output
    for (const auto& consumerPair : consumers) {
        if (consumerPair.first == nullptr) {
            continue;
        }
        if (graph.RemoveEdge(*biasAdd, 0, *consumerPair.first, consumerPair.second) != ge::GRAPH_SUCCESS) {
            OPS_LOG_E(kPassName, "Remove edge between node[%s] and node[%s] failed.", NodeName(*biasAdd).c_str(),
                      NodeName(*consumerPair.first).c_str());
            return ge::GRAPH_FAILED;
        }
        if (graph.AddDataEdge(*cubeNode, 0, *consumerPair.first, consumerPair.second) != ge::GRAPH_SUCCESS) {
            OPS_LOG_E(kPassName, "Add edge between node[%s] and node[%s] error.", NodeName(*cubeNode).c_str(),
                      NodeName(*biasAdd).c_str());
            return ge::GRAPH_FAILED;
        }
    }
    return ge::SUCCESS;
}

// equals the legacy MergeBias: dispatch by the Cast wrapper, remove the BiasAdd node and relink the
// cube output to the BiasAdd consumers
// the removal of the absorbed nodes is deferred to the caller: the fusion report must observe
// them while they are still referenced by the graph (see fixpipe_fusion_report_utils.h)
ge::Status MergeBias(ge::Graph& graph, const ge::GNodePtr& cubeNode, const ge::GNodePtr& biasAdd,
                     const ge::GNodePtr& bias, bool isBiasAndCubeDirectLink, std::vector<ge::GNodePtr>& absorbedNodes)
{
    OPS_LOG_D(kPassName, "Start to merge bias for cube %s.", NodeName(*cubeNode).c_str());
    if (NodeType(*bias) == kOpTypeCast) {
        absorbedNodes.push_back(bias);
        if (MergeBiasWithCast(graph, cubeNode, bias, isBiasAndCubeDirectLink) != ge::SUCCESS) {
            OPS_LOG_E(kPassName, "Merge bias node with cast node failed.");
            return ge::GRAPH_FAILED;
        }
    } else {
        if (MergeBiasNoCast(graph, cubeNode, bias, isBiasAndCubeDirectLink) != ge::SUCCESS) {
            OPS_LOG_E(kPassName, "Merge bias node without cast node failed.");
            return ge::GRAPH_FAILED;
        }
    }

    if (biasAdd != nullptr) {
        absorbedNodes.push_back(biasAdd);
        if (RelinkBiasAddConsumers(graph, cubeNode, biasAdd) != ge::SUCCESS) {
            OPS_LOG_E(kPassName, "Relink the bias add consumers failed.");
            return ge::GRAPH_FAILED;
        }
    }

    // the absorbed nodes lost their consumers with the relink above, their removal is deferred
    // to the caller (removed after the fusion report)
    OPS_LOG_D(kPassName, "Merge bias end.");
    return ge::SUCCESS;
}

// equals the legacy HandleCase1: the tf case, the bias is the second input of the bias add
ge::Status HandleCase1(ge::Graph& graph, const ge::GNodePtr& biasAdd, const ge::GNodePtr& cubeNode,
                       std::vector<ge::GNodePtr>& absorbedNodes)
{
    auto bias = GetInputNode(*biasAdd, kBiasAddBiasInputIdx);
    if (bias == nullptr) {
        OPS_LOG_D(kPassName, "Bias add %s do not two or more inputs.", NodeName(*biasAdd).c_str());
        return ge::GRAPH_NOT_CHANGED;
    }
    if (NodeName(*bias) == NodeName(*cubeNode)) {
        bias = GetInputNode(*biasAdd, 0);
        OPS_LOG_D(kPassName, "Bias is the first input of bias add %s", NodeName(*biasAdd).c_str());
    }
    if (bias == nullptr) {
        return ge::GRAPH_NOT_CHANGED;
    }
    if (MergeBias(graph, cubeNode, biasAdd, bias, false, absorbedNodes) != ge::SUCCESS) {
        OPS_LOG_E(kPassName, "MergeBias failed");
        return ge::GRAPH_FAILED;
    }
    return ge::SUCCESS;
}

// equals the legacy HandleCase2: the onnx case, the cube third input is the bias directly.
// the legacy code checks the connected data input count equals 3 (not the IR input slot count)
ge::Status HandleCase2(ge::Graph& graph, const ge::GNodePtr& cubeNode, std::vector<ge::GNodePtr>& absorbedNodes)
{
    size_t connectedInputCnt = 0;
    for (uint32_t i = 0; i < cubeNode->GetInputsSize(); ++i) {
        if (GetInputNode(*cubeNode, static_cast<int32_t>(i)) != nullptr) {
            ++connectedInputCnt;
        }
    }
    if (connectedInputCnt == kCubeInputSizeWithBias) {
        auto bias = GetInputNode(*cubeNode, kCubeBiasLinkIdx);
        if (bias != nullptr) {
            if (MergeBias(graph, cubeNode, nullptr, bias, true, absorbedNodes) != ge::SUCCESS) {
                OPS_LOG_E(kPassName, "Merge bias for [%s] failed.", NodeName(*cubeNode).c_str());
                return ge::GRAPH_FAILED;
            }
        }
    }
    return ge::SUCCESS;
}

// whether the node has a direct AscendDequant data consumer on any output port
bool HasDirectDequantConsumer(const ge::GNodePtr& node)
{
    for (uint32_t port = 0; port < node->GetOutputsSize(); ++port) {
        for (const auto& consumerPair : node->GetOutDataNodesAndPortIndexs(static_cast<int32_t>(port))) {
            if (IsTypeOf(consumerPair.first, kOpTypeAscendDequant)) {
                return true;
            }
        }
    }
    return false;
}

// whether the node reaches AscendDequant via a ConcatV2/Concat consumer (pattern4/5 output form)
bool HasDequantViaConcat(const ge::GNodePtr& node)
{
    for (uint32_t port = 0; port < node->GetOutputsSize(); ++port) {
        for (const auto& consumerPair : node->GetOutDataNodesAndPortIndexs(static_cast<int32_t>(port))) {
            const ge::GNodePtr consumer = consumerPair.first;
            if (consumer == nullptr) {
                continue;
            }
            const std::string type = NodeType(*consumer);
            if ((type == kOpTypeConcatV2 || type == kOpTypeConcat) && HasDirectDequantConsumer(consumer)) {
                return true;
            }
        }
    }
    return false;
}

// equals the output anchor of the legacy pattern0/1/2/3/6. Two independent acceptances are
// derived from the weight quant presence. With the weight quant the cube output may reach the
// AscendDequant directly, the legacy pattern0/2 form; the no-WQ MatMul family direct form matched
// no legacy pattern (the legacy pattern6 requires the Add/BiasAdd intermediary between the cube
// and the AscendDequant), so it is not accepted. Without the weight quant only the legacy
// pattern6 accepts the Add as the bias add slot. The BiasAdd -> Concat -> AscendDequant form and
// the direct Concat form are not accepted here, they belong to the split chain only (see
// MatchSplitChainOutput). biasAddOut returns the traced BiasAdd/Add node (equals the legacy
// PATN_BIASADD mapping entry).
bool MatchQuantChainOutput(const ge::GNodePtr& cubeNode, bool hasWeightQuant, ge::GNodePtr& biasAddOut)
{
    const bool allowDirectDequant = hasWeightQuant;
    const bool acceptAddAsBiasAdd = !hasWeightQuant;
    biasAddOut = nullptr;
    for (const auto& consumerPair : cubeNode->GetOutDataNodesAndPortIndexs(0)) {
        const ge::GNodePtr consumer = consumerPair.first;
        if (consumer == nullptr) {
            continue;
        }
        const std::string type = NodeType(*consumer);
        if (type == kOpTypeAscendDequant) {
            if (allowDirectDequant) {
                return true;
            }
            // the no-WQ MatMul family direct form is rejected, keep scanning the other
            // consumers (an Add -> AscendDequant branch may still match the pattern6 form)
            continue;
        }
        if (type == kOpTypeBiasAdd || (acceptAddAsBiasAdd && type == kOpTypeAdd)) {
            // pattern1/3/6: the BiasAdd output must reach the AscendDequant directly
            if (HasDirectDequantConsumer(consumer)) {
                biasAddOut = consumer;
                return true;
            }
        }
    }
    return false;
}

// equals the legacy pattern engine SetInputs(SPLIT/PAD, {QUANT}) semantics: the declared input
// edge matched at ANY input position of the real node. the real Split IR carries split_dim on
// slot 0 (a const scalar) and the data on slot 1, and a Pad wired the other way around is the
// same lenient form, so the AscendQuant producer is searched over all the input slots instead
// of a fixed index.
bool HasQuantInputProducer(const ge::GNodePtr& node)
{
    for (uint32_t i = 0; i < node->GetInputsSize(); ++i) {
        if (IsTypeOf(GetInputNode(*node, static_cast<int32_t>(i)), kOpTypeAscendQuant)) {
            return true;
        }
    }
    return false;
}

// equals the output anchor of the legacy pattern4/5: the cube output reaches AscendDequant via a
// BiasAdd and then a ConcatV2/Concat (pattern4, cube in {Conv2D, Conv3D}), or directly via a
// ConcatV2/Concat (pattern5, only allowed when the cube is a Conv2D: the legacy pattern5 cube
// type set is {Conv2D} only, a Conv3D feeding a Concat directly matched no legacy pattern).
// viaBiasAdd returns the matched form for the per form dedup: true = the pattern4 BiasAdd ->
// Concat form, false = the pattern5 direct Concat form
bool MatchSplitChainOutput(const ge::GNodePtr& cubeNode, bool& viaBiasAdd)
{
    viaBiasAdd = false;
    const bool allowDirectConcat = (NodeType(*cubeNode) == kOpTypeConv2D);
    for (const auto& consumerPair : cubeNode->GetOutDataNodesAndPortIndexs(0)) {
        const ge::GNodePtr consumer = consumerPair.first;
        if (consumer == nullptr) {
            continue;
        }
        const std::string type = NodeType(*consumer);
        if (type == kOpTypeBiasAdd && HasDequantViaConcat(consumer)) {
            viaBiasAdd = true;
            return true;
        }
        if (allowDirectConcat && (type == kOpTypeConcatV2 || type == kOpTypeConcat) &&
            HasDirectDequantConsumer(consumer)) {
            return true;
        }
    }
    return false;
}

// equals the legacy Fusion() non split branch: merge weight first, then handle case1/case2
// the absorbed nodes are collected into absorbedNodes, the caller removes them after the fusion
// report (see fixpipe_fusion_report_utils.h)
ge::Status ProcessCubeNode(ge::Graph& graph, const ge::GNodePtr& cubeNode, const ge::GNodePtr& weightQuantNode,
                           const ge::GNodePtr& biasAdd, std::vector<ge::GNodePtr>& absorbedNodes)
{
    OPS_LOG_D(kPassName, "Start to do TfMergeWeightQuantFusionPass, cube node:[%s].", NodeName(*cubeNode).c_str());
    if (weightQuantNode == nullptr) {
        OPS_LOG_D(kPassName, "Cube node[%s] weight node is not ascend_weight.", NodeName(*cubeNode).c_str());
    }
    if (MergeWeight(graph, cubeNode, weightQuantNode, absorbedNodes) != ge::SUCCESS) {
        OPS_LOG_E(kPassName, "MergeWeight failed");
        return ge::GRAPH_FAILED;
    }
    if (biasAdd != nullptr) {
        // [case1]
        return HandleCase1(graph, biasAdd, cubeNode, absorbedNodes);
    }
    // [case2]
    return HandleCase2(graph, cubeNode, absorbedNodes);
}

// one branch of the split chain: the conv cube with its weight quant and the traced BiasAdd
struct SplitBranchInfo {
    ge::GNodePtr convNode;
    ge::GNodePtr weightQuantNode;
    ge::GNodePtr biasAddNode; // the first output consumer of the conv when it is a BiasAdd
};

// snapshot the output nodes of the split before any graph surgery and derive the per branch
// information in one traversal: the match region of the report (equals the legacy mapping: the
// split with all its cube branches, plus the weight quant and the BiasAdd of each branch) and
// the processing entries share the same derivation
void CollectSplitBranchInfo(const ge::GNodePtr& splitNode, std::vector<SplitBranchInfo>& branches,
                            std::vector<ge::GNodePtr>& matchRegion)
{
    std::vector<ge::GNodePtr> outNodes;
    for (uint32_t port = 0; port < splitNode->GetOutputsSize(); ++port) {
        for (const auto& consumerPair : splitNode->GetOutDataNodesAndPortIndexs(static_cast<int32_t>(port))) {
            if (consumerPair.first != nullptr) {
                outNodes.push_back(consumerPair.first);
            }
        }
    }
    matchRegion = {splitNode};
    for (const auto& convNode : outNodes) {
        if (convNode == nullptr) {
            continue;
        }
        auto weightQuantNode = GetInputNode(*convNode, kCubeWeightInputIdx);
        auto outConsumers = convNode->GetOutDataNodesAndPortIndexs(0);
        ge::GNodePtr biasAddNode;
        if (!outConsumers.empty() && outConsumers.front().first != nullptr &&
            NodeType(*outConsumers.front().first) == kOpTypeBiasAdd) {
            biasAddNode = outConsumers.front().first;
        }
        matchRegion.push_back(convNode);
        matchRegion.push_back(weightQuantNode);
        if (biasAddNode != nullptr) {
            matchRegion.push_back(biasAddNode);
        }
        branches.push_back({convNode, weightQuantNode, biasAddNode});
    }
}

// merge the weight and the bias of every branch. The triggering cube is weight-quant validated
// by the Run detection, the sibling branches are not: skip the branch whose weight input is
// missing or not an AscendWeightQuant/Sub instead of failing the whole pass (the legacy at(1)
// hard fail killed the fusion of the valid siblings too, a sanctioned deviation)
ge::Status ProcessSplitBranches(ge::Graph& graph, const std::vector<SplitBranchInfo>& branches,
                                std::vector<ge::GNodePtr>& absorbedNodes)
{
    for (const auto& branch : branches) {
        if (branch.weightQuantNode == nullptr || !IsWeightQuantType(NodeType(*branch.weightQuantNode))) {
            OPS_LOG_D(kPassName,
                      "Weight input of branch conv[%s] is missing or not an AscendWeightQuant or Sub, skip the branch.",
                      NodeName(*branch.convNode).c_str());
            continue;
        }
        if (MergeWeight(graph, branch.convNode, branch.weightQuantNode, absorbedNodes) != ge::SUCCESS) {
            OPS_LOG_E(kPassName, "MergeWeight failed, conv %s, weight quant node %s",
                      NodeName(*branch.convNode).c_str(), NodeName(*branch.weightQuantNode).c_str());
            return ge::GRAPH_FAILED;
        }
        // equals the legacy code: the first output of the conv is the BiasAdd to merge
        if (branch.biasAddNode == nullptr) {
            continue;
        }
        // equals the legacy at(1) access: a missing bias input is an abnormal graph, fail
        // the branch instead of falling back to the first input (which is the cube itself
        // and would create a self loop on the cube bias input)
        auto biasInput = GetInputNode(*branch.biasAddNode, kBiasAddBiasInputIdx);
        if (biasInput == nullptr) {
            OPS_LOG_E(kPassName, "Get bias input of bias add %s failed.", NodeName(*branch.biasAddNode).c_str());
            return ge::GRAPH_FAILED;
        }
        if (MergeBias(graph, branch.convNode, branch.biasAddNode, biasInput, false, absorbedNodes) != ge::SUCCESS) {
            OPS_LOG_E(kPassName, "MergeBias failed, conv %s, bias node %s", NodeName(*branch.convNode).c_str(),
                      NodeName(*branch.biasAddNode).c_str());
            return ge::GRAPH_FAILED;
        }
    }
    return ge::SUCCESS;
}

// equals the legacy Fusion() split branch: walk all the output nodes of the split and merge the
// weight/bias for each cube node. The absorbed nodes are collected by the surgery and removed
// after the fusion report (see fixpipe_fusion_report_utils.h)
ge::Status ProcessSplitBranch(ge::Graph& graph, const ge::GNodePtr& splitNode, ge::CustomPassContext& passContext)
{
    std::vector<SplitBranchInfo> branches;
    std::vector<ge::GNodePtr> matchRegion;
    CollectSplitBranchInfo(splitNode, branches, matchRegion);
    const std::vector<ge::GNode> matchedNodes = CollectNodes(matchRegion);
    ReportMatchResult(matchedNodes, passContext);
    std::vector<ge::GNodePtr> absorbedNodes;
    if (ProcessSplitBranches(graph, branches, absorbedNodes) != ge::SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    // the pass only removes the absorbed nodes and creates none, so the after list is empty and
    // the report only counts the effect. The report happens after the relinking surgery while
    // the absorbed nodes are still referenced by the graph, the removal runs below
    return ReportFuseAndRemoveAbsorbed(graph, matchedNodes, absorbedNodes, passContext);
}

} // namespace

// collect the cube node candidates of the legacy PATN_CUBENODE
void CollectCubeNodeCandidates(ge::GraphPtr& graph, std::vector<ge::GNodePtr>& cubeNodes)
{
    for (const auto& node : graph->GetDirectNode()) {
        if (!IsCubeType(NodeType(node))) {
            continue;
        }
        ge::AscendString nodeName;
        if (node.GetName(nodeName) != ge::GRAPH_SUCCESS || nodeName.GetString() == nullptr) {
            OPS_LOG_W(kPassName, "Get name of a cube node candidate failed, skip the node.");
            continue;
        }
        auto nodePtr = graph->FindNodeByName(nodeName);
        if (nodePtr != nullptr) {
            cubeNodes.push_back(nodePtr);
        }
    }
}

// the shared tail of the pad/direct chains once the output anchor matched: report the match, run
// the surgery, count the effect, report the fusion and run the deferred removal. The not changed
// path still finishes the deferred removal (legacy parity: the weight merge of the not changed
// path already unlinked the absorbed nodes, e.g. the Sub wrapper)
ge::Status FuseQuantChainCube(ge::Graph& graph, const ge::GNodePtr& cubeNode, const ge::GNodePtr& weightQuantNode,
                              const ge::GNodePtr& biasAddOut, const std::vector<ge::GNode>& matchedNodes,
                              ge::CustomPassContext& passContext, int32_t& effectTimes)
{
    // the absorbed nodes are collected by the surgery, removed after the fusion report
    std::vector<ge::GNodePtr> absorbedNodes;
    auto status = ProcessCubeNode(graph, cubeNode, weightQuantNode, biasAddOut, absorbedNodes);
    if (status == ge::SUCCESS) {
        ++effectTimes;
        if (ReportFuseAndRemoveAbsorbed(graph, matchedNodes, absorbedNodes, passContext) != ge::SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    } else if (status == ge::GRAPH_NOT_CHANGED) {
        if (RemoveAbsorbedNodes(graph, absorbedNodes) != ge::SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    } else {
        return status;
    }
    return ge::SUCCESS;
}

// try the legacy pattern4/5 split chain on the cube. Returns GRAPH_NOT_CHANGED when the cube does
// not match the chain (the caller tries the next chain), SUCCESS when the cube was handled by it
// regardless of the fusion effect, FAILED to abort the pass
ge::Status TryProcessSplitChain(ge::Graph& graph, const ge::GNodePtr& cubeNode, const ge::GNodePtr& in0,
                                const std::string& cubeType, ge::CustomPassContext& passContext,
                                std::set<std::string>& processedSplits, int32_t& effectTimes)
{
    if (kSplitQuantCubeTypes.count(cubeType) == 0U) {
        OPS_LOG_D(kPassName, "Cube node[%s, %s] is not in the split chain cube type set, skip.",
                  NodeName(*cubeNode).c_str(), cubeType.c_str());
        return ge::GRAPH_NOT_CHANGED;
    }
    if (!HasQuantInputProducer(in0)) {
        OPS_LOG_D(kPassName, "Split node[%s] has no AscendQuant input producer, skip cube node[%s, %s].",
                  NodeName(*in0).c_str(), NodeName(*cubeNode).c_str(), cubeType.c_str());
        return ge::GRAPH_NOT_CHANGED;
    }
    // equals the legacy pattern engine guarantee: the PATN_WEIGHTQUANT role (typed
    // AscendWeightQuant/Sub) matched on the triggering cube, so its weight input is validated
    // here like the direct/pad branches do
    auto weightQuantNode = GetInputNode(*cubeNode, kCubeWeightInputIdx);
    if (weightQuantNode == nullptr || !IsWeightQuantType(NodeType(*weightQuantNode))) {
        OPS_LOG_D(kPassName, "Weight input of cube node[%s, %s] is not an AscendWeightQuant or Sub, skip.",
                  NodeName(*cubeNode).c_str(), cubeType.c_str());
        return ge::GRAPH_NOT_CHANGED;
    }
    bool viaBiasAdd = false;
    if (!MatchSplitChainOutput(cubeNode, viaBiasAdd)) {
        OPS_LOG_D(kPassName, "Cube node[%s, %s] output anchor does not match pattern4/5, skip.",
                  NodeName(*cubeNode).c_str(), cubeType.c_str());
        return ge::GRAPH_NOT_CHANGED;
    }
    // the legacy engine matched the split region once per pattern form: the pattern4 walk fuses
    // all the branches in one Fusion call, the BiasAdd removal turns the cube -> Concat direct
    // form into a valid pattern5 match and its walk re-runs the idempotent region processing
    // once more. Allow one trigger per (split, form) so the match/effect counting stays aligned
    // with the legacy anchor walks, any further same-form trigger is deduplicated
    const std::string dedupKey = NodeName(*in0) + (viaBiasAdd ? "#biasAddChain" : "#concatDirect");
    if (processedSplits.count(dedupKey) > 0U) {
        OPS_LOG_D(kPassName, "Split node[%s] form[%s] is already processed, skip.", NodeName(*in0).c_str(),
                  viaBiasAdd ? "pattern4" : "pattern5");
        return ge::SUCCESS;
    }
    processedSplits.insert(dedupKey);
    OPS_LOG_D(kPassName, "Cube node[%s, %s] matches the split chain (pattern4/5), start to process the split node[%s].",
              NodeName(*cubeNode).c_str(), cubeType.c_str(), NodeName(*in0).c_str());
    auto status = ProcessSplitBranch(graph, in0, passContext);
    if (status == ge::SUCCESS) {
        ++effectTimes;
    } else if (status != ge::GRAPH_NOT_CHANGED) {
        return status;
    }
    return ge::SUCCESS;
}

// try the legacy pattern2/3 pad chain on the cube (same return semantics as the split chain)
ge::Status TryProcessPadChain(ge::Graph& graph, const ge::GNodePtr& cubeNode, const ge::GNodePtr& in0,
                              const std::string& cubeType, ge::CustomPassContext& passContext, int32_t& effectTimes)
{
    if (kPadQuantCubeTypes.count(cubeType) == 0U) {
        OPS_LOG_D(kPassName, "Cube node[%s, %s] is not in the pad chain cube type set, skip.",
                  NodeName(*cubeNode).c_str(), cubeType.c_str());
        return ge::GRAPH_NOT_CHANGED;
    }
    if (!HasQuantInputProducer(in0)) {
        OPS_LOG_D(kPassName, "Pad node[%s] has no AscendQuant input producer, skip cube node[%s, %s].",
                  NodeName(*in0).c_str(), NodeName(*cubeNode).c_str(), cubeType.c_str());
        return ge::GRAPH_NOT_CHANGED;
    }
    auto weightQuantNode = GetInputNode(*cubeNode, kCubeWeightInputIdx);
    if (weightQuantNode == nullptr || !IsWeightQuantType(NodeType(*weightQuantNode))) {
        OPS_LOG_D(kPassName, "Weight input of cube node[%s, %s] is not an AscendWeightQuant or Sub, skip.",
                  NodeName(*cubeNode).c_str(), cubeType.c_str());
        return ge::GRAPH_NOT_CHANGED;
    }
    ge::GNodePtr biasAddOut;
    if (!MatchQuantChainOutput(cubeNode, true, biasAddOut)) {
        OPS_LOG_D(kPassName, "Cube node[%s, %s] output anchor does not match pattern2/3, skip.",
                  NodeName(*cubeNode).c_str(), cubeType.c_str());
        return ge::GRAPH_NOT_CHANGED;
    }
    OPS_LOG_D(kPassName, "Cube node[%s, %s] matches the pad chain (pattern2/3).", NodeName(*cubeNode).c_str(),
              cubeType.c_str());
    const std::vector<ge::GNode> matchedNodes = CollectNodes({cubeNode, in0, weightQuantNode, biasAddOut});
    ReportMatchResult(matchedNodes, passContext);
    return FuseQuantChainCube(graph, cubeNode, weightQuantNode, biasAddOut, matchedNodes, passContext, effectTimes);
}

// try the legacy pattern0/1 direct quant chain (with the weight quant) and the pattern6 MatMul
// family chain (without it) on the cube (same return semantics as the split chain)
ge::Status TryProcessDirectChain(ge::Graph& graph, const ge::GNodePtr& cubeNode, const ge::GNodePtr& in0,
                                 const std::string& cubeType, ge::CustomPassContext& passContext, int32_t& effectTimes)
{
    auto weightQuantNode = GetInputNode(*cubeNode, kCubeWeightInputIdx);
    const bool hasWeightQuant = (weightQuantNode != nullptr) && IsWeightQuantType(NodeType(*weightQuantNode));
    if (hasWeightQuant) {
        if (kDirectQuantCubeTypes.count(cubeType) == 0U) {
            OPS_LOG_D(kPassName, "Cube node[%s, %s] with weight quant is not in the direct chain cube type set, skip.",
                      NodeName(*cubeNode).c_str(), cubeType.c_str());
            return ge::GRAPH_NOT_CHANGED;
        }
    } else {
        if (kPattern6CubeTypes.count(cubeType) == 0U) {
            OPS_LOG_D(kPassName,
                      "Cube node[%s, %s] without weight quant is not in the pattern6 MatMul family set, skip.",
                      NodeName(*cubeNode).c_str(), cubeType.c_str());
            return ge::GRAPH_NOT_CHANGED;
        }
        weightQuantNode = nullptr;
    }
    ge::GNodePtr biasAddOut;
    if (!MatchQuantChainOutput(cubeNode, hasWeightQuant, biasAddOut)) {
        OPS_LOG_D(kPassName, "Cube node[%s, %s] output anchor does not match pattern0/1/6, skip.",
                  NodeName(*cubeNode).c_str(), cubeType.c_str());
        return ge::GRAPH_NOT_CHANGED;
    }
    OPS_LOG_D(kPassName, "Cube node[%s, %s] matches the %s.", NodeName(*cubeNode).c_str(), cubeType.c_str(),
              hasWeightQuant ? "direct quant chain (pattern0/1)" : "pattern6 MatMul family chain");
    const std::vector<ge::GNode> matchedNodes = CollectNodes({cubeNode, in0, weightQuantNode, biasAddOut});
    ReportMatchResult(matchedNodes, passContext);
    return FuseQuantChainCube(graph, cubeNode, weightQuantNode, biasAddOut, matchedNodes, passContext, effectTimes);
}

ge::Status TfMergeWeightQuantFusionPass::Run(ge::GraphPtr& graph, ge::CustomPassContext& passContext)
{
    OPS_LOG_D(kPassName, "Enter TfMergeWeightQuantFusionPass.");
    if (graph == nullptr || !graph->IsValid()) {
        OPS_LOG_W(kPassName, "Graph is null or invalid, skip fusion pass.");
        return ge::GRAPH_NOT_CHANGED;
    }
    passContext.SetPassName(ge::AscendString(kPassName));

    std::vector<ge::GNodePtr> cubeNodes;
    CollectCubeNodeCandidates(graph, cubeNodes);
    if (cubeNodes.empty()) {
        OPS_LOG_D(kPassName, "No cube node candidate in the graph, skip the pass.");
        return ge::GRAPH_NOT_CHANGED;
    }

    int32_t effectTimes = 0;
    std::set<std::string> processedSplits;
    for (const auto& cubeNode : cubeNodes) {
        if (cubeNode == nullptr) {
            continue;
        }
        auto in0 = GetInputNode(*cubeNode, kCubeQuantInputIdx);
        if (in0 == nullptr) {
            OPS_LOG_D(kPassName, "Cube node[%s, %s] has no input 0, skip.", NodeName(*cubeNode).c_str(),
                      NodeType(*cubeNode).c_str());
            continue;
        }
        const std::string cubeType = NodeType(*cubeNode);
        const std::string in0Type = NodeType(*in0);

        // legacy pattern4/5: AscendQuant -> Split -> CUBE_NODE
        ge::Status status = ge::GRAPH_NOT_CHANGED;
        if (in0Type == kOpTypeSplit) {
            status = TryProcessSplitChain(*graph, cubeNode, in0, cubeType, passContext, processedSplits, effectTimes);
        } else if (in0Type == kOpTypePad) {
            // legacy pattern2/3: AscendQuant -> Pad -> CUBE_NODE
            status = TryProcessPadChain(*graph, cubeNode, in0, cubeType, passContext, effectTimes);
        } else if (in0Type == kOpTypeAscendQuant) {
            // legacy pattern0/1 with WeightQuant, pattern6 without
            status = TryProcessDirectChain(*graph, cubeNode, in0, cubeType, passContext, effectTimes);
        }
        if (status == ge::GRAPH_FAILED) {
            return ge::GRAPH_FAILED;
        }
    }

    OPS_LOG_D(kPassName, "%s completed, effect times = %d.", kPassName, effectTimes);
    return (effectTimes != 0) ? ge::SUCCESS : ge::GRAPH_NOT_CHANGED;
}

#if GE_COMPILER_VERSION_NUM >= 90300000U
REG_FUSION_PASS(TfMergeWeightQuantFusionPass).Stage(ge::CustomPassStage::kCompatibleInherited);
#endif

} // namespace ops
