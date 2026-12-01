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
 * \file tf_tag_no_const_folding_fusion_pass.cpp
 * \brief tag the matched quant subgraph with no_need_constant_folding before the constant folding stage
 */

#include "fusion_pass/tf_tag_no_const_folding_fusion_pass.h"

#include <algorithm>
#include <cstddef>
#include <deque>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "error_util.h"
#include "fusion_pass/fixpipe_fusion_report_utils.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "graph/gnode.h"

namespace ops {
namespace {
constexpr const char* const kLogTag = "TfTagNoConstFold";
constexpr const char* const kPassName = "TfTagNoConstFoldingFusionPass";
constexpr const char* const kAttrNoNeedConstantFolding = "no_need_constant_folding";
constexpr const char* const kAttrDumpAble = "_dump_able";

constexpr const char* const kOpConv2D = "Conv2D";
constexpr const char* const kOpConv3D = "Conv3D";
constexpr const char* const kOpMatMulV2 = "MatMulV2";
constexpr const char* const kOpDeconvolution = "Deconvolution";
constexpr const char* const kOpDepthwiseConv2D = "DepthwiseConv2D";
constexpr const char* const kOpConv2DBackpropInput = "Conv2DBackpropInput";
constexpr const char* const kOpBiasAdd = "BiasAdd";
constexpr const char* const kOpPad = "Pad";
constexpr const char* const kOpQuant = "AscendQuant";
constexpr const char* const kOpSub = "Sub";
constexpr const char* const kOpWeightQuant = "AscendWeightQuant";
constexpr const char* const kOpDequant = "AscendDequant";
constexpr const char* const kOpSplit = "Split";
constexpr const char* const kOpConcatV2 = "ConcatV2";
constexpr const char* const kOpConcat = "Concat";

constexpr const char* const kRoleQuant = "quant";
constexpr const char* const kRoleWeightQuant = "weight_quant";
constexpr const char* const kRoleDequant = "dequant";
constexpr const char* const kRoleCubeNode = "cube_node";
constexpr const char* const kRoleConv2DBackpropInput = "conv2d_backpropinput";
constexpr const char* const kRoleBiasAdd = "biasadd";
constexpr const char* const kRolePad = "pad";
constexpr const char* const kRoleSplit = "split";
constexpr const char* const kRoleConcatV2 = "concatv2";

constexpr size_t kConv2DBackpropInputNum = 3U;
constexpr size_t kWeightInputIndex = 1U;
constexpr size_t kFeatureMapIndex = 2U;

struct TfTagPatternRole {
    std::string id;
    std::vector<std::string> types; // the empty type list matches any type
    bool allowDumpable;             // the role tolerates the _dump_able node
};

struct TfTagPattern {
    std::string name;
    std::vector<TfTagPatternRole> roles;
    std::map<std::string, std::vector<std::string>> inputs;
};

const TfTagPatternRole kRoleDefQuant = {kRoleQuant, {kOpQuant}, true};
const TfTagPatternRole kRoleDefWeightQuant = {kRoleWeightQuant, {kOpWeightQuant, kOpSub}, false};

// p0: AscendQuant + weight_quant -> Cube -> BiasAdd -> dequant
const TfTagPattern kPattern0 = {
    "tfTagNoConstFoldingFusion0",
    {kRoleDefQuant,
     kRoleDefWeightQuant,
     {kRoleCubeNode, {kOpConv2D, kOpMatMulV2, kOpDeconvolution, kOpDepthwiseConv2D, kOpConv3D}, false},
     {kRoleBiasAdd, {kOpBiasAdd}, false},
     {kRoleDequant, {kOpDequant}, false}},
    {{kRoleCubeNode, {kRoleQuant, kRoleWeightQuant}}, {kRoleBiasAdd, {kRoleCubeNode}}, {kRoleDequant, {kRoleBiasAdd}}}};

// p1: AscendQuant + weight_quant -> Cube -> dequant
const TfTagPattern kPattern1 = {
    "tfTagNoConstFoldingFusion1",
    {kRoleDefQuant,
     kRoleDefWeightQuant,
     {kRoleCubeNode, {kOpConv2D, kOpMatMulV2, kOpDeconvolution, kOpDepthwiseConv2D, kOpConv3D}, false},
     {kRoleDequant, {kOpDequant}, false}},
    {{kRoleCubeNode, {kRoleQuant, kRoleWeightQuant}}, {kRoleDequant, {kRoleCubeNode}}}};

// p2: AscendQuant -> Pad + weight_quant -> Cube -> BiasAdd -> dequant
const TfTagPattern kPattern2 = {"tfTagNoConstFoldingFusion2",
                                {kRoleDefQuant,
                                 kRoleDefWeightQuant,
                                 {kRolePad, {kOpPad}, false},
                                 {kRoleCubeNode, {kOpConv2D, kOpDepthwiseConv2D, kOpConv3D}, false},
                                 {kRoleBiasAdd, {kOpBiasAdd}, false},
                                 {kRoleDequant, {kOpDequant}, false}},
                                {{kRolePad, {kRoleQuant}},
                                 {kRoleCubeNode, {kRolePad, kRoleWeightQuant}},
                                 {kRoleBiasAdd, {kRoleCubeNode}},
                                 {kRoleDequant, {kRoleBiasAdd}}}};

// p3: AscendQuant -> Pad + weight_quant -> Cube -> dequant
const TfTagPattern kPattern3 = {
    "tfTagNoConstFoldingFusion3",
    {kRoleDefQuant,
     kRoleDefWeightQuant,
     {kRolePad, {kOpPad}, false},
     {kRoleCubeNode, {kOpConv2D, kOpDepthwiseConv2D, kOpConv3D}, false},
     {kRoleDequant, {kOpDequant}, false}},
    {{kRolePad, {kRoleQuant}}, {kRoleCubeNode, {kRolePad, kRoleWeightQuant}}, {kRoleDequant, {kRoleCubeNode}}}};

// p4: AscendQuant -> Split -> Cube + weight_quant -> BiasAdd -> ConcatV2 -> dequant
const TfTagPattern kPattern4 = {"tfTagNoConstFoldingFusion4",
                                {kRoleDefQuant,
                                 {kRoleSplit, {kOpSplit}, false},
                                 kRoleDefWeightQuant,
                                 {kRoleCubeNode, {kOpConv2D, kOpConv3D}, false},
                                 {kRoleBiasAdd, {kOpBiasAdd}, false},
                                 {kRoleConcatV2, {kOpConcatV2, kOpConcat}, false},
                                 {kRoleDequant, {kOpDequant}, false}},
                                {{kRoleSplit, {kRoleQuant}},
                                 {kRoleCubeNode, {kRoleSplit, kRoleWeightQuant}},
                                 {kRoleBiasAdd, {kRoleCubeNode}},
                                 {kRoleConcatV2, {kRoleBiasAdd}},
                                 {kRoleDequant, {kRoleConcatV2}}}};

// p5: AscendQuant -> Split -> Cube + weight_quant -> ConcatV2 -> dequant
const TfTagPattern kPattern5 = {"tfTagNoConstFoldingFusion5",
                                {kRoleDefQuant,
                                 {kRoleSplit, {kOpSplit}, false},
                                 kRoleDefWeightQuant,
                                 {kRoleCubeNode, {kOpConv2D, kOpConv3D}, false},
                                 {kRoleConcatV2, {kOpConcatV2, kOpConcat}, false},
                                 {kRoleDequant, {kOpDequant}, false}},
                                {{kRoleSplit, {kRoleQuant}},
                                 {kRoleCubeNode, {kRoleSplit, kRoleWeightQuant}},
                                 {kRoleConcatV2, {kRoleCubeNode}},
                                 {kRoleDequant, {kRoleConcatV2}}}};

// p6: Conv2DBackpropInput -> BiasAdd -> dequant
const TfTagPattern kPattern6 = {"tfTagNoConstFoldingFusion6",
                                {{kRoleConv2DBackpropInput, {kOpConv2DBackpropInput}, false},
                                 {kRoleBiasAdd, {kOpBiasAdd}, false},
                                 {kRoleDequant, {kOpDequant}, false}},
                                {{kRoleBiasAdd, {kRoleConv2DBackpropInput}}, {kRoleDequant, {kRoleBiasAdd}}}};

// p7: Conv2DBackpropInput -> dequant
const TfTagPattern kPattern7 = {
    "tfTagNoConstFoldingFusion7",
    {{kRoleConv2DBackpropInput, {kOpConv2DBackpropInput}, false}, {kRoleDequant, {kOpDequant}, false}},
    {{kRoleDequant, {kRoleConv2DBackpropInput}}}};

const std::vector<TfTagPattern> kTagPatterns = {kPattern0, kPattern1, kPattern2, kPattern3,
                                                kPattern4, kPattern5, kPattern6, kPattern7};

const TfTagPatternRole* FindRole(const TfTagPattern& pattern, const std::string& roleId)
{
    for (const auto& role : pattern.roles) {
        if (role.id == roleId) {
            return &role;
        }
    }
    return nullptr;
}

std::string NodeName(const ge::GNode& node)
{
    ge::AscendString name;
    if (node.GetName(name) != ge::GRAPH_SUCCESS) {
        return "";
    }
    return (name.GetString() == nullptr) ? "" : name.GetString();
}

std::string NodeType(const ge::GNode& node)
{
    ge::AscendString type;
    if (node.GetType(type) != ge::GRAPH_SUCCESS) {
        return "";
    }
    return (type.GetString() == nullptr) ? "" : type.GetString();
}

bool IsTypeMatched(const std::string& type, const std::vector<std::string>& types)
{
    return types.empty() || std::find(types.begin(), types.end(), type) != types.end();
}

// only the allow_dumpable role tolerates the dumpable node
bool IsOpFusible(const ge::GNodePtr& node, const TfTagPatternRole& role)
{
    if (node == nullptr) {
        return false;
    }
    if (role.allowDumpable) {
        return true;
    }
    bool isDumpAble = false;
    (void)node->GetAttr(ge::AscendString(kAttrDumpAble), isDumpAble);
    return !isDumpAble;
}

std::vector<ge::GNodePtr> GetInDataNodes(const ge::GNodePtr& node)
{
    std::vector<ge::GNodePtr> inNodes;
    if (node == nullptr) {
        return inNodes;
    }
    for (size_t idx = 0U; idx < node->GetInputsSize(); ++idx) {
        const auto peer = node->GetInDataNodesAndPortIndexs(static_cast<int32_t>(idx));
        if (peer.first != nullptr) {
            inNodes.push_back(peer.first);
        }
    }
    return inNodes;
}

std::vector<ge::GNodePtr> GetOutAllNodes(const ge::GNodePtr& node)
{
    std::vector<ge::GNodePtr> outNodes;
    if (node == nullptr) {
        return outNodes;
    }
    for (size_t idx = 0U; idx < node->GetOutputsSize(); ++idx) {
        const auto outDataNodes = node->GetOutDataNodesAndPortIndexs(static_cast<int32_t>(idx));
        for (const auto& outNode : outDataNodes) {
            if (outNode.first != nullptr) {
                outNodes.push_back(outNode.first);
            }
        }
    }
    for (const auto& outNode : node->GetOutControlNodes()) {
        if (outNode != nullptr) {
            outNodes.push_back(outNode);
        }
    }
    return outNodes;
}

std::vector<ge::GNodePtr> GetInAllNodes(const ge::GNodePtr& node)
{
    std::vector<ge::GNodePtr> inNodes = GetInDataNodes(node);
    if (node == nullptr) {
        return inNodes;
    }
    for (const auto& inNode : node->GetInControlNodes()) {
        if (inNode != nullptr) {
            inNodes.push_back(inNode);
        }
    }
    return inNodes;
}

bool IsIsolatedNode(const ge::GNodePtr& node) { return GetInDataNodes(node).empty() && GetOutAllNodes(node).empty(); }

bool IsNodeInMapping(const std::map<std::string, std::vector<ge::GNodePtr>>& mapping, const std::string& roleId,
                     const ge::GNodePtr& node)
{
    const auto iter = mapping.find(roleId);
    if (iter == mapping.end()) {
        return false;
    }
    const std::string nodeName = NodeName(*node);
    for (const auto& matchedNode : iter->second) {
        if (matchedNode != nullptr && NodeName(*matchedNode) == nodeName) {
            return true;
        }
    }
    return false;
}

/*!
 * add one (role, node) candidate into the queue and the mapping,
 * the repeated pair is dropped
 */
void AddCandidateQueue(const TfTagPatternRole& role, const ge::GNodePtr& node,
                       std::deque<std::pair<const TfTagPatternRole*, ge::GNodePtr>>& candidates,
                       std::map<std::string, std::vector<ge::GNodePtr>>& mapping)
{
    if (IsNodeInMapping(mapping, role.id, node)) {
        return;
    }
    mapping[role.id].push_back(node);
    candidates.emplace_back(&role, node);
}

bool MatchOneRole(const TfTagPattern& pattern, const TfTagPatternRole& role, const ge::GNodePtr& node,
                  std::deque<std::pair<const TfTagPatternRole*, ge::GNodePtr>>& candidates,
                  std::map<std::string, std::vector<ge::GNodePtr>>& mapping)
{
    const auto inputsIter = pattern.inputs.find(role.id);
    if (inputsIter == pattern.inputs.end()) {
        // the role has no input relation, the backward walk stops here
        return true;
    }
    const std::vector<std::string>& inputRoleIds = inputsIter->second;
    const std::vector<ge::GNodePtr> inPeers = GetInDataNodes(node);
    if (inPeers.empty()) {
        return false;
    }
    std::vector<bool> usageFlags(inputRoleIds.size(), false);
    for (const auto& peer : inPeers) {
        const std::string peerType = NodeType(*peer);
        for (size_t j = 0U; j < inputRoleIds.size(); ++j) {
            const TfTagPatternRole* inputRole = FindRole(pattern, inputRoleIds[j]);
            if (inputRole == nullptr || usageFlags[j] || !IsTypeMatched(peerType, inputRole->types) ||
                !IsOpFusible(peer, *inputRole)) {
                continue;
            }
            AddCandidateQueue(*inputRole, peer, candidates, mapping);
            usageFlags[j] = true;
            break;
        }
    }

    return std::all_of(usageFlags.begin(), usageFlags.end(), [](bool used) { return used; });
}

/*!
 * the backward matching from one AscendDequant node: the
 * connected in data anchors are consumed in the anchor index order, every input role must be hit
 * by a distinct anchor and the redundant unmatched anchors are allowed
 */
bool MatchFromOutput(const TfTagPattern& pattern, const ge::GNodePtr& outputNode,
                     std::map<std::string, std::vector<ge::GNodePtr>>& mapping)
{
    const TfTagPatternRole* outputRole = FindRole(pattern, kRoleDequant);
    if (outputRole == nullptr) {
        return false;
    }
    std::deque<std::pair<const TfTagPatternRole*, ge::GNodePtr>> candidates;
    mapping.emplace(outputRole->id, std::vector<ge::GNodePtr>{outputNode});
    candidates.emplace_back(outputRole, outputNode);
    while (!candidates.empty()) {
        const auto candidate = candidates.front();
        candidates.pop_front();
        if (!MatchOneRole(pattern, *candidate.first, candidate.second, candidates, mapping)) {
            return false;
        }
    }
    return true;
}

ge::GNodePtr GetMappingNode(const std::map<std::string, std::vector<ge::GNodePtr>>& mapping, const std::string& roleId)
{
    const auto iter = mapping.find(roleId);
    if (iter == mapping.end() || iter->second.empty()) {
        return nullptr;
    }
    return iter->second.front();
}

std::vector<ge::GNode> GetMappingNodes(const std::map<std::string, std::vector<ge::GNodePtr>>& mapping)
{
    std::vector<ge::GNode> nodes;
    for (const auto& item : mapping) {
        for (const auto& node : item.second) {
            if (node != nullptr) {
                nodes.emplace_back(*node);
            }
        }
    }
    return nodes;
}

bool SetNoFoldingAttr(const ge::GNodePtr& node)
{
    bool value = true;
    return node->SetAttr(ge::AscendString(kAttrNoNeedConstantFolding), value) == ge::GRAPH_SUCCESS;
}

/*!
 * tag the input[1] and the input[2] of the matched Conv2DBackpropInput,
 * only the data inputs are read and the node without three inputs only warns
 */
ge::Status TagConv2DBackpropInputInputs(const std::map<std::string, std::vector<ge::GNodePtr>>& mapping)
{
    const ge::GNodePtr backpropInputNode = GetMappingNode(mapping, kRoleConv2DBackpropInput);
    if (backpropInputNode == nullptr) {
        return ge::SUCCESS;
    }
    const std::vector<ge::GNodePtr> inputNodes = GetInDataNodes(backpropInputNode);
    if (inputNodes.size() != kConv2DBackpropInputNum) {
        OPS_LOG_W(kLogTag, "Node[%s] should have three input nodes.", NodeName(*backpropInputNode).c_str());
        return ge::SUCCESS;
    }
    const ge::GNodePtr weightNode = inputNodes[kWeightInputIndex];
    const ge::GNodePtr quantNode = inputNodes[kFeatureMapIndex];
    if (weightNode == nullptr || quantNode == nullptr) {
        OPS_LOG_E(kLogTag, "Node[%s] input node is null.", NodeName(*backpropInputNode).c_str());
        return ge::FAILED;
    }
    const bool checkWeightType = (NodeType(*weightNode) == kOpWeightQuant) || (NodeType(*weightNode) == kOpSub);
    if (checkWeightType && NodeType(*quantNode) == kOpQuant) {
        if (!SetNoFoldingAttr(weightNode) || !SetNoFoldingAttr(quantNode)) {
            OPS_LOG_E(kLogTag, "Set attr no folding of node[%s] input node failed.",
                      NodeName(*backpropInputNode).c_str());
            return ge::FAILED;
        }
    }
    return ge::SUCCESS;
}

/*!
 * tag every conv branch of the split. When the pattern has
 * the biasadd role, the first out node of every branch must be the BiasAdd,
 * otherwise the pass fails
 */
ge::Status TagSplitBranches(const std::map<std::string, std::vector<ge::GNodePtr>>& mapping)
{
    const ge::GNodePtr splitNode = GetMappingNode(mapping, kRoleSplit);
    if (splitNode == nullptr) {
        return ge::SUCCESS;
    }
    const ge::GNodePtr biasNode = GetMappingNode(mapping, kRoleBiasAdd);
    for (const auto& convNode : GetOutAllNodes(splitNode)) {
        std::vector<ge::GNodePtr> alternativeNodes;
        alternativeNodes.push_back(convNode);
        const std::vector<ge::GNodePtr> inAllNodes = GetInAllNodes(convNode);
        if (inAllNodes.size() <= kWeightInputIndex) {
            OPS_LOG_E(kLogTag, "Node[%s] has only %zu input nodes, insufficient for the weight input.",
                      NodeName(*convNode).c_str(), inAllNodes.size());
            return ge::FAILED;
        }
        const ge::GNodePtr weightNode = inAllNodes.at(kWeightInputIndex);
        if (weightNode != nullptr) {
            alternativeNodes.push_back(weightNode);
        }
        if (biasNode != nullptr) {
            const std::vector<ge::GNodePtr> outAllNodes = GetOutAllNodes(convNode);
            if (outAllNodes.empty()) {
                OPS_LOG_E(kLogTag, "Node[%s] has no out node for the bias branch.", NodeName(*convNode).c_str());
                return ge::FAILED;
            }
            const ge::GNodePtr nextNode = outAllNodes.at(0U);
            if (NodeType(*nextNode) != kOpBiasAdd) {
                OPS_LOG_E(kLogTag, "Pattern is wrong, not fusion, conv node:[%s].", NodeName(*convNode).c_str());
                return ge::FAILED;
            }
            alternativeNodes.push_back(nextNode);
        }
        for (const auto& node : alternativeNodes) {
            if (!SetNoFoldingAttr(node)) {
                OPS_LOG_E(kLogTag, "Set attr no folding of node[%s] failed.", NodeName(*node).c_str());
                return ge::FAILED;
            }
        }
    }
    return ge::SUCCESS;
}

/*!
 * tag the first node of every matched role, then run the
 * Conv2DBackpropInput and the split special cases
 */
ge::Status ApplyTags(const std::map<std::string, std::vector<ge::GNodePtr>>& mapping)
{
    for (const auto& item : mapping) {
        if (item.second.empty() || item.second.front() == nullptr) {
            continue;
        }
        if (!SetNoFoldingAttr(item.second.front())) {
            OPS_LOG_E(kLogTag, "Set attr no folding failed, node[%s].", NodeName(*item.second.front()).c_str());
            return ge::FAILED;
        }
    }
    if (TagConv2DBackpropInputInputs(mapping) != ge::SUCCESS) {
        return ge::FAILED;
    }
    return TagSplitBranches(mapping);
}
} // namespace

ge::Status TfTagNoConstFoldingFusionPass::Run(ge::GraphPtr& graph, ge::CustomPassContext& passContext)
{
    OPS_LOG_D(kLogTag, "Begin to run %s.", kPassName);
    if (graph == nullptr) {
        OPS_LOG_E(kLogTag, "Input graph is nullptr.");
        return ge::FAILED;
    }
    passContext.SetPassName(ge::AscendString(kPassName));
    int32_t effectTimes = 0;
    for (const auto& pattern : kTagPatterns) {
        const TfTagPatternRole* outputRole = FindRole(pattern, kRoleDequant);
        if (outputRole == nullptr) {
            continue;
        }
        for (const auto& node : graph->GetDirectNode()) {
            if (!IsTypeMatched(NodeType(node), outputRole->types)) {
                continue;
            }
            const ge::GNodePtr nodePtr = graph->FindNodeByName(ge::AscendString(NodeName(node).c_str()));
            if (nodePtr == nullptr || IsIsolatedNode(nodePtr) || !IsOpFusible(nodePtr, *outputRole)) {
                continue;
            }
            std::map<std::string, std::vector<ge::GNodePtr>> mapping;
            if (!MatchFromOutput(pattern, nodePtr, mapping)) {
                continue;
            }
            const std::vector<ge::GNode> matchedNodes = GetMappingNodes(mapping);
            if (ops::fusion::ReportMatchNodes(matchedNodes, passContext) != ge::SUCCESS) {
                OPS_LOG_W(kLogTag, "ReportMatch failed, match_times statistic may be incomplete.");
            }
            if (ApplyTags(mapping) != ge::SUCCESS) {
                return ge::FAILED;
            }
            // the tag only writes the attr, no node is created or removed, so the after list is
            // empty and the report only counts the effect
            if (ops::fusion::ReportFuseNodes(matchedNodes, {}, passContext) != ge::SUCCESS) {
                OPS_LOG_W(kLogTag, "ReportFuse failed, effect_times statistic may be incomplete.");
            }
            effectTimes++;
        }
    }
    OPS_LOG_D(kLogTag, "%s completed, effect times = %d.", kPassName, effectTimes);
    return (effectTimes != 0) ? ge::SUCCESS : ge::GRAPH_NOT_CHANGED;
}
#if GE_COMPILER_VERSION_NUM >= 90000000U
REG_FUSION_PASS(TfTagNoConstFoldingFusionPass).Stage(ge::CustomPassStage::kCompatibleInherited);
#endif
} // namespace ops
