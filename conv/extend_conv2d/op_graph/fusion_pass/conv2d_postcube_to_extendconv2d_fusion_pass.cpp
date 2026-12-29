/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "op_common/op_host/util/op_const_def.h"
#include "conv2d_postcube_to_extendconv2d_fusion_pass.h"

#include <algorithm>
#include <numeric>
#include <set>
#include <sstream>

#include "arch_utils.h"
#include "conv/common/op_graph/fusion_pass/conv_fusion_utils_pass.h"
#include "es_nn_ops.h"
#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "version/ge-compiler_version.h"

namespace Ops {
using namespace NN;
using namespace Conv;
using namespace ConvFusionUtils;
using namespace Conv2DPostCubeToExtendConv2DFusion;
using namespace ge;
using namespace fusion;

namespace {
constexpr uint32_t CONV_2D_DIM = 4;
constexpr uint32_t FILTER_DIM_NUM = 4;
constexpr uint32_t NCHW_N_IDX = 0;
constexpr uint32_t NCHW_C_IDX = 1;
constexpr uint32_t NCHW_H_IDX = 2;
constexpr uint32_t NCHW_W_IDX = 3;
constexpr uint32_t NHWC_N_IDX = 0;
constexpr uint32_t NHWC_H_IDX = 1;
constexpr uint32_t NHWC_W_IDX = 2;
constexpr uint32_t NHWC_C_IDX = 3;
constexpr uint32_t HWCN_C_IDX = 2;
constexpr int64_t FRACTAL_Z_C0_INT8 = 32;
constexpr int64_t FRACTAL_Z_C0_FP16 = 16;
constexpr int64_t FRACTAL_Z_N0 = 16;
const ge::AscendString VECTOR_MUL_SCALAR_OP = "VectorMulScalar";
bool GetTensorHwIndices(const TensorDesc& desc, Format storageFormat, bool isFilter, uint32_t& hIdx, uint32_t& wIdx)
{
    Format format = desc.GetOriginFormat();
    if (desc.GetOriginShape().GetDims().size() != static_cast<size_t>(FILTER_DIM_NUM)) {
        format = storageFormat;
    }
    if (format == FORMAT_NCHW) {
        hIdx = NCHW_H_IDX;
        wIdx = NCHW_W_IDX;
    } else if (format == FORMAT_NHWC) {
        hIdx = NHWC_H_IDX;
        wIdx = NHWC_W_IDX;
    } else if (isFilter && format == FORMAT_HWCN) {
        hIdx = 0;
        wIdx = 1;
    } else {
        return false;
    }
    return true;
}

bool GetTensorHw(const TensorDesc& desc, const std::vector<int64_t>& storageShape, Format storageFormat, bool isFilter,
                 int64_t& h, int64_t& w)
{
    std::vector<int64_t> dims = desc.GetOriginShape().GetDims();
    if (dims.size() != static_cast<size_t>(FILTER_DIM_NUM)) {
        dims = storageShape;
    }
    if (dims.size() != static_cast<size_t>(FILTER_DIM_NUM)) {
        return false;
    }
    uint32_t hIdx = 0;
    uint32_t wIdx = 0;
    if (!GetTensorHwIndices(desc, storageFormat, isFilter, hIdx, wIdx)) {
        return false;
    }
    h = dims[hIdx];
    w = dims[wIdx];
    return true;
}

bool IsPadNotSmallerThanKernelLocal(const ConvDescInfo& convDescInfo, const std::vector<int64_t>& pads,
                                    const AscendString& padModeStr, const std::vector<int64_t>& strides,
                                    const std::vector<int64_t>& dilations, int64_t kh, int64_t kw)
{
    const std::string padMode(padModeStr.GetString());
    if (padMode == "VALID") {
        return false;
    }
    int64_t padTop = 0;
    int64_t padBottom = 0;
    int64_t padLeft = 0;
    int64_t padRight = 0;
    if (padMode != "SAME" && padMode != "SAME_UPPER" && padMode != "SAME_LOWER") {
        if (pads.size() < 4) {
            return true;
        }
        padTop = pads[0];
        padBottom = pads[1];
        padLeft = pads[2];
        padRight = pads[3];
    } else {
        int64_t hin = 0;
        int64_t win = 0;
        uint32_t hIdx = 0;
        uint32_t wIdx = 0;
        if (!GetTensorHw(convDescInfo.fmapDesc, convDescInfo.fmapShape, convDescInfo.fmapFormat, false, hin, win) ||
            !GetTensorHwIndices(convDescInfo.fmapDesc, convDescInfo.fmapFormat, false, hIdx, wIdx) ||
            strides.size() <= wIdx || dilations.size() <= wIdx) {
            return true;
        }
        const int64_t strideH = strides[hIdx];
        const int64_t strideW = strides[wIdx];
        const int64_t dilationH = dilations[hIdx];
        const int64_t dilationW = dilations[wIdx];
        if (strideH <= 0 || strideW <= 0 || dilationH <= 0 || dilationW <= 0) {
            return true;
        }
        int64_t padH = (hin + strideH - 1) / strideH * strideH - strideH + dilationH * (kh - 1) - hin + 1;
        int64_t padW = (win + strideW - 1) / strideW * strideW - strideW + dilationW * (kw - 1) - win + 1;
        if (padMode == "SAME") {
            padH = std::max(padH, static_cast<int64_t>(0));
            padW = std::max(padW, static_cast<int64_t>(0));
        }
        if (padMode == "SAME_LOWER") {
            padTop = (padH + 1) / 2;
            padBottom = padH - padTop;
            padLeft = (padW + 1) / 2;
            padRight = padW - padLeft;
        } else {
            padBottom = (padH + 1) / 2;
            padTop = padH - padBottom;
            padRight = (padW + 1) / 2;
            padLeft = padW - padRight;
        }
    }
    return padTop >= kh || padBottom >= kh || padLeft >= kw || padRight >= kw;
}
} // namespace

void Conv2DPostCubeToExtendConv2DFusionPass::InitMember()
{
    convDescInfo = ConvDescInfo();
    postCubeFusionOps.clear();
    postCubeNodes.clear();
    otherNodes.clear();
    outputCase = OutputCase::SINGLE;
    hasScale0 = false;
    hasScale1 = false;
    hasRelu0 = false;
    hasRelu1 = false;
    hasClipRelu0 = false;
    graphIndex = REQUIRED_INPUT_NUMS;
    hasSwishTail = false;
    swishHeadNode = nullptr;
    swishSigmoidNode = nullptr;
    swishMulNode = nullptr;
    swishDualOutput = false;
    swishY1Node = nullptr;
    swishY1IsRaw = false;
}

bool Conv2DPostCubeToExtendConv2DFusionPass::IsSameGNode(const GNodePtr& lhs, const GNodePtr& rhs) const
{
    if (lhs == nullptr || rhs == nullptr) {
        return lhs == rhs;
    }
    // neighbor traversal builds GNode wrappers on demand, the same node yields different pointers: identity is by name
    AscendString lhsName;
    AscendString rhsName;
    if (lhs->GetName(lhsName) != GRAPH_SUCCESS || rhs->GetName(rhsName) != GRAPH_SUCCESS) {
        return lhs == rhs;
    }
    return lhsName == rhsName;
}

// swish (x * sigmoid(x)) tail under headNode: the head output feeds one Sigmoid and one Mul, the Sigmoid output is
// consumed only by that Mul and the other Mul input is the head output itself. maxConsumers: a PostCube head has
// exactly 2 consumers, a conv head may have a 3rd one, the y1 branch of the dual-output form (not part of the tail).
bool Conv2DPostCubeToExtendConv2DFusionPass::DetectSwishTail(const GNodePtr& headNode, GNodePtr& sigmoidNode,
                                                             GNodePtr& mulNode, size_t maxConsumers) const
{
    FUSION_PASS_CHECK_NOLOG(headNode == nullptr, return false);

    auto headConsumers = headNode->GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);
    FUSION_PASS_CHECK(headConsumers.size() < SWISH_HEAD_CONSUMER_NUM || headConsumers.size() > maxConsumers,
                      OP_LOGD(convDescInfo.nodeNameStr, "Swish head consumer num %zu is invalid, no swish fusion.",
                              headConsumers.size()),
                      return false);

    size_t sigmoidIdx = headConsumers.size();
    size_t mulIdx = headConsumers.size();
    for (size_t index = 0; index < headConsumers.size(); ++index) {
        AscendString consumerType;
        FUSION_PASS_CHECK_NOLOG(
            headConsumers[index].first == nullptr || headConsumers[index].first->GetType(consumerType) != GRAPH_SUCCESS,
            return false);
        if (consumerType == Conv2DPostCubeToExtendConv2DFusion::SIGMOID) {
            sigmoidIdx = index;
        } else if (consumerType == Conv2DPostCubeToExtendConv2DFusion::MUL) {
            mulIdx = index;
        }
    }
    FUSION_PASS_CHECK(
        sigmoidIdx == headConsumers.size() || mulIdx == headConsumers.size() || sigmoidIdx == mulIdx,
        OP_LOGD(convDescInfo.nodeNameStr, "Swish head outputs are not one Sigmoid and one Mul, no swish fusion."),
        return false);

    sigmoidNode = headConsumers[sigmoidIdx].first;
    mulNode = headConsumers[mulIdx].first;
    int32_t sigmoidInPort = headConsumers[sigmoidIdx].second;
    int32_t mulHeadInPort = headConsumers[mulIdx].second;

    FUSION_PASS_CHECK(
        sigmoidInPort != Conv2DPostCubeToExtendConv2DFusion::SIGMOID_INPUT_X_INDEX,
        OP_LOGD(convDescInfo.nodeNameStr, "Sigmoid input port %d is not x, no swish fusion.", sigmoidInPort),
        return false);

    auto sigmoidConsumers = sigmoidNode->GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);
    FUSION_PASS_CHECK(
        sigmoidConsumers.size() != 1U || !IsSameGNode(sigmoidConsumers.front().first, mulNode),
        OP_LOGD(convDescInfo.nodeNameStr, "Sigmoid output consumers are not the single Mul, no swish fusion."),
        return false);
    int32_t mulSigmoidInPort = sigmoidConsumers.front().second;
    FUSION_PASS_CHECK(mulSigmoidInPort == mulHeadInPort,
                      OP_LOGD(convDescInfo.nodeNameStr, "Mul input ports conflict, no swish fusion."), return false);

    FUSION_PASS_CHECK(
        !IsSameGNode(mulNode->GetInDataNodesAndPortIndexs(mulSigmoidInPort).first, sigmoidNode) ||
            !IsSameGNode(mulNode->GetInDataNodesAndPortIndexs(mulHeadInPort).first, headNode),
        OP_LOGD(convDescInfo.nodeNameStr, "Mul inputs are not from swish head and Sigmoid, no swish fusion."),
        return false);

    return true;
}

// Locates the swish tail of conv (5162 only). Its head is the PostCube of the folded quant chain, or the conv
// itself without a quant chain. Dual-output form: besides the tail, the conv output has exactly one more consumer,
// the y1 branch, which is a PostCube (y1 is its quant chain output) or a raw-output consumer (y1 is the conv output).
bool Conv2DPostCubeToExtendConv2DFusionPass::LocateSwishTail(const GNode& convNode)
{
    hasSwishTail = false;
    swishHeadNode = nullptr;
    swishSigmoidNode = nullptr;
    swishMulNode = nullptr;
    swishDualOutput = false;
    swishY1Node = nullptr;
    swishY1IsRaw = false;
    if (!IsDav5162Arch()) {
        return false;
    }
    FUSION_PASS_CHECK(IsSmallKernelUnsupportedScene(convNode),
                      OP_LOGD(convDescInfo.nodeNameStr, "Scene is not supported by small kernel, no swish fusion."),
                      return false);

    auto convConsumers = convNode.GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);
    GNodePtr headNode = nullptr;
    GNodePtr y1BranchNode = nullptr; // y1 branch: the consumer outside the swish tail (dual-output form)
    bool y1IsPostCube = false;
    FUSION_PASS_CHECK_NOLOG(!GetSwishHead(convConsumers, convNode, headNode, y1BranchNode, y1IsPostCube), return false);

    GNodePtr sigmoidNode = nullptr;
    GNodePtr mulNode = nullptr;
    FUSION_PASS_CHECK_NOLOG(!DetectSwishTailAndY1Branch(convConsumers, convNode, headNode, y1BranchNode, y1IsPostCube,
                                                        sigmoidNode, mulNode),
                            return false);

    FUSION_PASS_CHECK_NOLOG(!CheckSwishDtype(mulNode), return false);
    FUSION_PASS_CHECK_NOLOG(!CheckSwishHeadChain(headNode), return false);
    FUSION_PASS_CHECK_NOLOG(!CheckSwishY1Branch(convNode, y1BranchNode, y1IsPostCube), return false);

    hasSwishTail = true;
    swishHeadNode = headNode;
    swishSigmoidNode = sigmoidNode;
    swishMulNode = mulNode;
    swishDualOutput = (y1BranchNode != nullptr);
    swishY1Node = (y1BranchNode != nullptr && y1IsPostCube) ? y1BranchNode : nullptr;
    swishY1IsRaw = (y1BranchNode != nullptr) && !y1IsPostCube;
    OP_LOGI(convDescInfo.nodeNameStr, "Conv2D swish tail (Sigmoid + Mul) matched, fuse into ExtendConv2D%s.",
            swishDualOutput ? " (dual output)" : "");
    return true;
}

// Picks the swish head among the conv consumers: with a quant chain it is the PostCube consumer carrying a
// Sigmoid + Mul tail (the other consumer is then the y1 branch), without a quant chain it is the conv itself.
bool Conv2DPostCubeToExtendConv2DFusionPass::GetSwishHead(
    const std::vector<std::pair<GNodePtr, int32_t>>& convConsumers, const GNode& convNode, GNodePtr& headNode,
    GNodePtr& y1BranchNode, bool& y1IsPostCube) const
{
    if (convConsumers.size() == 1U) {
        AscendString consumerType;
        FUSION_PASS_CHECK_NOLOG(convConsumers.front().first == nullptr ||
                                    convConsumers.front().first->GetType(consumerType) != GRAPH_SUCCESS,
                                return false);
        if (consumerType == POST_CUBE_OP) {
            headNode = convConsumers.front().first;
        }
    } else if (convConsumers.size() == SWISH_HEAD_CONSUMER_NUM) {
        for (const auto& consumer : convConsumers) {
            AscendString consumerType;
            FUSION_PASS_CHECK_NOLOG(consumer.first == nullptr || consumer.first->GetType(consumerType) != GRAPH_SUCCESS,
                                    continue);
            if (consumerType != POST_CUBE_OP) {
                continue;
            }
            GNodePtr sigmoidCandidate = nullptr;
            GNodePtr mulCandidate = nullptr;
            if (DetectSwishTail(consumer.first, sigmoidCandidate, mulCandidate)) {
                headNode = consumer.first;
                break;
            }
        }
        if (headNode != nullptr) {
            for (const auto& consumer : convConsumers) {
                if (!IsSameGNode(consumer.first, headNode)) {
                    y1BranchNode = consumer.first;
                    break;
                }
            }
            FUSION_PASS_CHECK_NOLOG(y1BranchNode == nullptr, return false);
            AscendString branchType;
            FUSION_PASS_CHECK_NOLOG(y1BranchNode->GetType(branchType) != GRAPH_SUCCESS, return false);
            y1IsPostCube = (branchType == POST_CUBE_OP);
        } else {
            headNode = ConvFusionUtilsPass::GetNodePtr(convNode, convDescInfo);
        }
    } else if (convConsumers.size() == SWISH_HEAD_CONSUMER_NUM + 1U) {
        // direct tail plus the y1 branch: Sigmoid + Mul + one more consumer
        headNode = ConvFusionUtilsPass::GetNodePtr(convNode, convDescInfo);
    }
    return headNode != nullptr;
}

// Detects the Sigmoid + Mul tail under headNode. A conv head may have a 3rd consumer: the one that is neither the
// Sigmoid nor the Mul is the y1 branch.
bool Conv2DPostCubeToExtendConv2DFusionPass::DetectSwishTailAndY1Branch(
    const std::vector<std::pair<GNodePtr, int32_t>>& convConsumers, const GNode& convNode, const GNodePtr& headNode,
    GNodePtr& y1BranchNode, bool& y1IsPostCube, GNodePtr& sigmoidNode, GNodePtr& mulNode) const
{
    GNodePtr convNodePtr = ConvFusionUtilsPass::GetNodePtr(convNode, convDescInfo);
    bool headIsConv = IsSameGNode(headNode, convNodePtr);
    size_t headMaxConsumers = SWISH_HEAD_CONSUMER_NUM;
    if (headIsConv && y1BranchNode == nullptr && convConsumers.size() == SWISH_HEAD_CONSUMER_NUM + 1U) {
        headMaxConsumers = SWISH_HEAD_CONSUMER_NUM + 1U;
    }
    FUSION_PASS_CHECK_NOLOG(!DetectSwishTail(headNode, sigmoidNode, mulNode, headMaxConsumers), return false);
    if (headIsConv && convConsumers.size() == SWISH_HEAD_CONSUMER_NUM + 1U) {
        for (const auto& consumer : convConsumers) {
            if (!IsSameGNode(consumer.first, sigmoidNode) && !IsSameGNode(consumer.first, mulNode)) {
                FUSION_PASS_CHECK_NOLOG(y1BranchNode != nullptr, return false);
                y1BranchNode = consumer.first;
            }
        }
        FUSION_PASS_CHECK_NOLOG(y1BranchNode == nullptr, return false);
        AscendString branchType;
        FUSION_PASS_CHECK_NOLOG(y1BranchNode->GetType(branchType) != GRAPH_SUCCESS, return false);
        y1IsPostCube = (branchType == POST_CUBE_OP);
    }
    return true;
}

// x may be fp16, int8 or fp32: the LUT Act (Silu) sits after the DEQF16 of the tail block, so it does not depend on
// the dtype being accumulated (the PostCube folded from an int8 a8w8 chain restores fp16 before the LUT), and the
// graph may still carry fp32 here because the SoC dtype inference runs after fusion.
bool Conv2DPostCubeToExtendConv2DFusionPass::CheckSwishDtype(const GNodePtr& mulNode) const
{
    FUSION_PASS_CHECK(
        convDescInfo.fmapDtype != DT_FLOAT16 && convDescInfo.fmapDtype != DT_INT8 && convDescInfo.fmapDtype != DT_FLOAT,
        OP_LOGD(convDescInfo.nodeNameStr, "Swish input x dtype is not fp16/int8/fp32, no swish fusion."), return false);

    // the swish result (LUT Act) is fp16 on the kernel side; ATC dtype inference may run after fusion, in which case
    // the Mul output is still fp32 here, so fp32 is accepted as well
    TensorDesc swishOutDesc;
    FUSION_PASS_CHECK_NOLOG(mulNode->GetOutputDesc(OUTPUT_INDEX, swishOutDesc) != GRAPH_SUCCESS, return false);
    FUSION_PASS_CHECK(swishOutDesc.GetDataType() != DT_FLOAT16 && swishOutDesc.GetDataType() != DT_FLOAT,
                      OP_LOGD(convDescInfo.nodeNameStr, "Swish output dtype is not fp16/fp32, no swish fusion."),
                      return false);
    return true;
}

// A relu-family op in the head chain sets enable_relu0 or feeds relu_weight0 / clip_value0, which cannot be combined
// with act_type0 = swish.
bool Conv2DPostCubeToExtendConv2DFusionPass::CheckSwishHeadChain(const GNodePtr& headNode) const
{
    AscendString headType;
    FUSION_PASS_CHECK_NOLOG(headNode->GetType(headType) != GRAPH_SUCCESS, return false);
    if (headType == POST_CUBE_OP) {
        std::vector<AscendString> fusionOpList;
        FUSION_PASS_CHECK_NOLOG(headNode->GetAttr(FUSION_OP_LIST, fusionOpList) != GRAPH_SUCCESS, return false);
        for (const auto& fusedOp : fusionOpList) {
            FUSION_PASS_CHECK(fusedOp == Conv2DPostCubeToExtendConv2DFusion::RELU ||
                                  fusedOp == Conv2DPostCubeToExtendConv2DFusion::LEAKY_RELU ||
                                  fusedOp == Conv2DPostCubeToExtendConv2DFusion::PRELU ||
                                  fusedOp == Conv2DPostCubeToExtendConv2DFusion::RELU6,
                              OP_LOGD(convDescInfo.nodeNameStr,
                                      "Swish quant chain contains relu op %s, no swish fusion.", fusedOp.GetString()),
                              return false);
        }
    }
    return true;
}

// y1 must be fp16: an int8 y1 (requant chain) conflicts with the swish activation and is rejected by the host act_type
// check the same way; the chain of a y1 PostCube must not carry a relu family either (same as the head).
bool Conv2DPostCubeToExtendConv2DFusionPass::CheckSwishY1Branch(const GNode& convNode, const GNodePtr& y1BranchNode,
                                                                bool y1IsPostCube) const
{
    if (y1BranchNode != nullptr) {
        if (y1IsPostCube) {
            TensorDesc y1Desc;
            FUSION_PASS_CHECK_NOLOG(swishY1OutputDesc(y1BranchNode, y1Desc) != GRAPH_SUCCESS, return false);
            FUSION_PASS_CHECK(
                y1Desc.GetDataType() != DT_FLOAT16,
                OP_LOGD(convDescInfo.nodeNameStr, "Swish dual output y1 dtype is not fp16, no swish fusion."),
                return false);
            std::vector<AscendString> y1FusionOpList;
            FUSION_PASS_CHECK_NOLOG(y1BranchNode->GetAttr(FUSION_OP_LIST, y1FusionOpList) != GRAPH_SUCCESS,
                                    return false);
            for (const auto& fusedOp : y1FusionOpList) {
                FUSION_PASS_CHECK(
                    fusedOp == Conv2DPostCubeToExtendConv2DFusion::RELU ||
                        fusedOp == Conv2DPostCubeToExtendConv2DFusion::LEAKY_RELU ||
                        fusedOp == Conv2DPostCubeToExtendConv2DFusion::PRELU ||
                        fusedOp == Conv2DPostCubeToExtendConv2DFusion::RELU6,
                    OP_LOGD(convDescInfo.nodeNameStr, "Swish dual y1 chain contains relu op %s, no swish fusion.",
                            fusedOp.GetString()),
                    return false);
            }
        } else {
            TensorDesc convOutDesc;
            FUSION_PASS_CHECK_NOLOG(convNode.GetOutputDesc(OUTPUT_INDEX, convOutDesc) != GRAPH_SUCCESS, return false);
            FUSION_PASS_CHECK(
                convOutDesc.GetDataType() != DT_FLOAT16,
                OP_LOGD(convDescInfo.nodeNameStr, "Swish dual raw output y1 dtype is not fp16, no swish fusion."),
                return false);
        }
    }
    return true;
}

// The quant / add after the activation has to be done by the vector unit in UB, beyond the fixpipe of ExtendConv2D:
// the swish tail is left on the graph for the FusedExtendConv2D fusion pass. With a conv-level y1 branch that pass
// has no free output for the quant result, the quant node stays outside and swish is fused as usual. AscendQuantV2
// (per-channel, scale as a tensor input) is out of its scope and does not matter here.
ge::graphStatus Conv2DPostCubeToExtendConv2DFusionPass::swishY1OutputDesc(const GNodePtr& y1Node,
                                                                          TensorDesc& y1Desc) const
{
    return y1Node->GetOutputDesc(OUTPUT_INDEX, y1Desc);
}

bool Conv2DPostCubeToExtendConv2DFusionPass::MeetRequirements(const GNode& convNode)
{
    FUSION_PASS_CHECK(!ConvFusionUtilsPass::CheckArchList(SUPPORT_ARCH_LIST, true),
                      OP_LOGD(convDescInfo.nodeNameStr, "Current soc not supported, no fusion."), return false);

    OP_LOGD(convDescInfo.nodeNameStr, "Begin to do Conv2DPostCubeToExtendConv2DFusionPass.");

    FUSION_PASS_CHECK(convNode.GetOutDataNodesAndPortIndexs(OUTPUT_INDEX).empty(),
                      OP_LOGD(convDescInfo.nodeNameStr, "Conv2D out nodes are empty, no fusion needed."), return false);

    return true;
}

bool Conv2DPostCubeToExtendConv2DFusionPass::IsDav5162Arch() const
{
    return ops::CheckNpuArch(FUSION_NAME, DAV_5162_ARCHS);
}

bool Conv2DPostCubeToExtendConv2DFusionPass::IsSmallKernelUnsupportedScene(const ge::GNode& convNode) const
{
    ConvBaseAttrs baseAttrs;
    if (!ConvFusionUtilsPass::GetConvBaseAttr(convNode, baseAttrs, convDescInfo)) {
        return true;
    }
    if (baseAttrs.groups > 1) {
        return true;
    }
    int64_t kh = 0;
    int64_t kw = 0;
    if (!GetFilterHw(kh, kw)) {
        return true;
    }
    if (kh > 0 && kw > 0 && kh * kw > 32 && convDescInfo.fmapDtype != convDescInfo.filterDtype) {
        return true;
    }
    return IsPadNotSmallerThanKernelLocal(convDescInfo, baseAttrs.pads, baseAttrs.padMode, baseAttrs.strides,
                                          baseAttrs.dilations, kh, kw);
}

bool Conv2DPostCubeToExtendConv2DFusionPass::GetFilterHw(int64_t& kh, int64_t& kw) const
{
    return GetTensorHw(convDescInfo.filterDesc, convDescInfo.filterShape, convDescInfo.filterFormat, true, kh, kw);
}

bool Conv2DPostCubeToExtendConv2DFusionPass::IsPadNotSmallerThanKernel(const std::vector<int64_t>& pads,
                                                                       const ge::AscendString& padMode,
                                                                       const std::vector<int64_t>& strides,
                                                                       const std::vector<int64_t>& dilations,
                                                                       int64_t kh, int64_t kw) const
{
    return IsPadNotSmallerThanKernelLocal(convDescInfo, pads, padMode, strides, dilations, kh, kw);
}

std::set<AscendString> Conv2DPostCubeToExtendConv2DFusionPass::GetNodeTypes() const { return {CONV2D}; }

void Conv2DPostCubeToExtendConv2DFusionPass::ScanLeakyReluSlope(const std::vector<ops::PostCubePassInfo>& matchLists,
                                                                float& slope, bool& hasLeakyRelu) const
{
    for (const auto& matchPass : matchLists) {
        for (const auto& nodeInfo : matchPass.m_opnodes) {
            FUSION_PASS_CHECK_NOLOG(nodeInfo.GetNode() == nullptr, continue);
            AscendString nodeType;
            FUSION_PASS_CHECK_NOLOG(nodeInfo.GetNode()->GetType(nodeType) != GRAPH_SUCCESS, continue);
            if (nodeType == Conv2DPostCubeToExtendConv2DFusion::LEAKY_RELU) {
                (void)ops::GNodeGetAttr(nodeInfo.GetNode(), ops::ATTR_NEGATIVE_SLOPE, slope);
                hasLeakyRelu = true;
            }
        }
    }
}

void Conv2DPostCubeToExtendConv2DFusionPass::PatchVectorMulScalarAttr(const GNode& convNode, float slope) const
{
    auto convOutputNodes = convNode.GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);
    for (auto& outputNode : convOutputNodes) {
        FUSION_PASS_CHECK_NOLOG(outputNode.first == nullptr, continue);
        AscendString outputType;
        FUSION_PASS_CHECK_NOLOG(outputNode.first->GetType(outputType) != GRAPH_SUCCESS, continue);
        if (outputType != POST_CUBE_OP) {
            continue;
        }
        GNode postCubeNode = *outputNode.first;
        auto producer = postCubeNode.GetInDataNodesAndPortIndexs(POST_CUBE_INPUT_RELU_WEIGHT_0_INDEX).first;
        FUSION_PASS_CHECK_NOLOG(producer == nullptr, continue);
        AscendString producerType;
        FUSION_PASS_CHECK_NOLOG(producer->GetType(producerType) != GRAPH_SUCCESS, continue);
        if (producerType != VECTOR_MUL_SCALAR_OP) {
            continue;
        }
        GNode vectorMulScalarNode = *producer;
        FUSION_PASS_CHECK(
            vectorMulScalarNode.SetAttr(ge::AscendString(ops::kAttrScale.c_str()), slope) != GRAPH_SUCCESS,
            OP_LOGE(convDescInfo.nodeNameStr, "Set scalar attr for VectorMulScalar failed."), return);
        TensorDesc outputDesc;
        if (vectorMulScalarNode.GetOutputDesc(OUTPUT_INDEX, outputDesc) == GRAPH_SUCCESS) {
            (void)postCubeNode.UpdateInputDesc(POST_CUBE_INPUT_RELU_WEIGHT_0_INDEX, outputDesc);
        }
        OP_LOGD(convDescInfo.nodeNameStr, "Fix VectorMulScalar scalar attr with leakyrelu slope [%f].", slope);
    }
}

void Conv2DPostCubeToExtendConv2DFusionPass::PrintGraphStructure() const
{
    if (hasSwishTail) {
        std::string fusionList0 = postCubeFusionOps.empty() ?
                                      "" :
                                      std::string(ConvFusionUtilsPass::ListToAscendString(postCubeFusionOps.front())
                                                      .GetString());
        std::string fusionList1 = (postCubeFusionOps.size() > 1U) ?
                                      std::string(ConvFusionUtilsPass::ListToAscendString(postCubeFusionOps.back())
                                                      .GetString()) :
                                      "";
        std::stringstream logStr;
        logStr << "graph structure: cube node name: [ " << convDescInfo.nodeNameStr << " ], "
               << "y0"
               << " output: [" << convDescInfo.nodeNameStr << ", " << fusionList0 << ", Sigmoid, Mul] (swish)";
        if (swishDualOutput) {
            logStr << ", "
                   << "y1"
                   << " output: [" << convDescInfo.nodeNameStr << ", " << (swishY1IsRaw ? "" : fusionList1) << "]"
                   << (swishY1IsRaw ? " (raw conv output)" : "");
        } else {
            logStr << ".";
        }
        OP_LOGI(convDescInfo.nodeNameStr, "%s", logStr.str().c_str());
        return;
    }

    if (postCubeFusionOps.empty()) {
        return;
    }

    auto fusionList0 = ConvFusionUtilsPass::ListToAscendString(postCubeFusionOps.front());
    auto fusionList1 = ConvFusionUtilsPass::ListToAscendString(postCubeFusionOps.back());

    std::stringstream logStr;
    logStr << "graph structure: cube node name: [ " << convDescInfo.nodeNameStr << " ], ";
    if (outputCase == OutputCase::SINGLE) {
        logStr << "y0"
               << " output: [" << convDescInfo.nodeNameStr << ", " << fusionList0.GetString() << "].";
    } else if (outputCase == OutputCase::DUAL_POST_CUBE) {
        logStr << "y0"
               << " output: [" << convDescInfo.nodeNameStr << ", " << fusionList0.GetString() << "], ";
        logStr << "y1"
               << " output: [" << convDescInfo.nodeNameStr << ", " << fusionList1.GetString() << "].";
    } else if (outputCase == OutputCase::POST_CUBE_OTHER) {
        logStr << "y0"
               << " output: [" << convDescInfo.nodeNameStr << "], ";
        logStr << "y1"
               << " output: [" << convDescInfo.nodeNameStr << ", " << fusionList1.GetString() << "].";
    } else if (outputCase == OutputCase::OTHER_POST_CUBE) {
        logStr << "y0"
               << " output: [" << convDescInfo.nodeNameStr << ", " << fusionList0.GetString() << "], ";
        logStr << "y1"
               << " output: [" << convDescInfo.nodeNameStr << "].";
    }

    OP_LOGI(convDescInfo.nodeNameStr, "%s", logStr.str().c_str());
}

Status Conv2DPostCubeToExtendConv2DFusionPass::ConvFusionPreImpl(GraphPtr& graph, GNode& convNode,
                                                                 CustomPassContext& passContext)
{
    GNodePtr nodePtr = ConvFusionUtilsPass::GetNodePtr(convNode, convDescInfo);
    FUSION_PASS_CHECK(nodePtr == nullptr, OP_LOGD(convDescInfo.nodeNameStr, "GetNodePtr failed, no fusion."),
                      return CONV_NOT_CHANGED);

    // every soc of SUPPORT_SOC_LIST exports Intrinsic_fix_pipe_support_multiple_output|true, the
    // real pipeline marks the bit on the conv node through the fixpipe ability process stage
    // before this pass. A bare invocation (the ut and the single pass debug entry) has no
    // ability stage: without the bit PostCubeUtils silently prunes the multi consumer branches
    // at the dfs stage, the dual/other output cases fall to a no fusion result and the layout
    // adjust cases lose their postcube branches (equals the conv2dtranspose precedent)
    ops::PostCubeComm::SetPostCubeAbilityAttr(nodePtr, ops::PostCubeAbilityType::SupportMultipleOutput);

    ops::PostCubeUtils postCubeUtils;
    FUSION_PASS_CHECK(postCubeUtils.GetPostCubeNodeList(nodePtr, passContext) != GRAPH_SUCCESS,
                      OP_LOGD(convDescInfo.nodeNameStr, "GetPostCubeNodeList failed, no fusion."),
                      return CONV_NOT_CHANGED);

    if (!IsDav5162Arch()) {
        SelectPostCubePassByWhiteList(postCubeUtils.m_matchpasses_);
    }

    FUSION_PASS_CHECK(postCubeUtils.SelectPostCubeNodeList(true) != GRAPH_SUCCESS,
                      OP_LOGD(convDescInfo.nodeNameStr, "SelectPostCubeNodeList failed, no fusion."),
                      return CONV_NOT_CHANGED);

    if (IsDav5162Arch()) {
        TruncatePostCubePass(convNode, postCubeUtils.m_matchpasses_);
        GNodePtr preluNode = GetPReluNode(postCubeUtils.m_matchpasses_);
        if (preluNode != nullptr) {
            PReluNodePreProcess(preluNode);
        }
    }

    float leakySlope = 0.0f;
    bool hasLeakyRelu = false;
    ScanLeakyReluSlope(postCubeUtils.m_matchpasses_, leakySlope, hasLeakyRelu);

    std::vector<GNodePtr> newNodes;
    bool postCubeCreated = postCubeUtils.CreatePostCubeNode(convDescInfo.nodeNameStr, *graph, newNodes) ==
                           GRAPH_SUCCESS;
    if (!postCubeCreated) {
        // an empty m_matchpasses_ does not mean nothing to fuse: for the m1 form (fp16 Conv2D -> Sigmoid -> Mul,
        // no quant / activation chain) the match list is empty and CreatePostCubeNode fails, yet that graph is the
        // swish target: probe the tail before quitting, ReplaceImpl then takes the no-quant-chain path
        OP_LOGD(convDescInfo.nodeNameStr, "CreatePostCubeNode failed, probe swish tail before quit.");
        FUSION_PASS_CHECK(!LocateSwishTail(convNode), OP_LOGD(convDescInfo.nodeNameStr, "No swish tail, no fusion."),
                          return CONV_NOT_CHANGED);
    } else {
        if (hasLeakyRelu) {
            PatchVectorMulScalarAttr(convNode, leakySlope);
        }

        // locate the tail once the quant chain is folded; Sigmoid / Mul stay on the graph for ReplaceImpl
        (void)LocateSwishTail(convNode);
    }

    return SUCCESS;
}

bool Conv2DPostCubeToExtendConv2DFusionPass::ConvFusionReplaceImpl(GraphPtr& graph, GNode& convNode,
                                                                   CustomPassContext& passContext)
{
    FUSION_PASS_CHECK(graph == nullptr, OP_LOGE(convDescInfo.nodeNameStr, "Graph is nullptr."), return false);

    auto boundary = ConstructBoundary(convNode);
    FUSION_PASS_CHECK(boundary == nullptr, OP_LOGE(convDescInfo.nodeNameStr, "Construct boundary failed."),
                      return false);

    auto replacement = Replacement(convNode);
    FUSION_PASS_CHECK(replacement == nullptr, OP_LOGE(convDescInfo.nodeNameStr, "Construct replacement failed."),
                      return false);

    auto extendConv2DNamesBefore = ConvFusionUtilsPass::CollectNodeTypeNames(graph, EXTENDCONV2D);

    FUSION_PASS_CHECK(!ReplaceSubgraphWithFallback(boundary, replacement, passContext),
                      OP_LOGE(convDescInfo.nodeNameStr, "SubgraphRewriter::Replace failed."), return false);

    GNode extendConv2DNode;
    FUSION_PASS_CHECK(
        !ConvFusionUtilsPass::FindNewNodeOfType(graph, EXTENDCONV2D, extendConv2DNamesBefore, extendConv2DNode),
        OP_LOGE(convDescInfo.nodeNameStr, "Find new ExtendConv2D node after replace failed."), return false);

    FUSION_PASS_CHECK_NOLOG(!AdjustLayout(graph, extendConv2DNode), return false);
    FUSION_PASS_CHECK_NOLOG(!InsertA16W8WeightRearrange(graph, extendConv2DNode), return false);

    OP_LOGD(convDescInfo.nodeNameStr, "Conv2DPostCubeToExtendConv2DFusionPass replace success.");
    return true;
}

std::unique_ptr<SubgraphBoundary> Conv2DPostCubeToExtendConv2DFusionPass::ConstructBoundary(const GNode& convNode)
{
    FUSION_PASS_CHECK_NOLOG(!GetSwishPostCubeNodes(convNode), return nullptr);
    FUSION_PASS_CHECK_NOLOG(!CheckDescInfo(), return nullptr);

    std::unique_ptr<SubgraphBoundary> boundary = std::make_unique<SubgraphBoundary>();
    for (size_t index = 0; index < convNode.GetInputsSize(); ++index) {
        FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::AddSubgraphInput(boundary, convNode, static_cast<int64_t>(index),
                                                                       static_cast<int64_t>(index)),
                                return nullptr);
    }

    FUSION_PASS_CHECK_NOLOG(!AddScaleReluToBoundAry(boundary), return nullptr);

    if (hasSwishTail) {
        // the swish chain is removed with the subgraph, y0 is the tail Mul output
        FUSION_PASS_CHECK(swishMulNode == nullptr, OP_LOGE(convDescInfo.nodeNameStr, "Swish Mul node is nullptr."),
                          return nullptr);
        FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::AddSubgraphOutput(boundary, *swishMulNode, OUTPUT_INDEX,
                                                                        static_cast<int64_t>(OUTPUT_INDEX)),
                                return nullptr);
        if (swishDualOutput) {
            if (swishY1IsRaw) {
                FUSION_PASS_CHECK_NOLOG(
                    !ConvFusionUtilsPass::AddSubgraphOutput(boundary, convNode, static_cast<int64_t>(OUTPUT_INDEX),
                                                            static_cast<int64_t>(OUTPUT_1_INDEX)),
                    return nullptr);
            } else {
                FUSION_PASS_CHECK(swishY1Node == nullptr,
                                  OP_LOGE(convDescInfo.nodeNameStr, "Swish y1 PostCube node is nullptr."),
                                  return nullptr);
                FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::AddSubgraphOutput(boundary, *swishY1Node, OUTPUT_INDEX,
                                                                                static_cast<int64_t>(OUTPUT_1_INDEX)),
                                        return nullptr);
            }
        }
        return boundary;
    }

    if (outputCase == OutputCase::DUAL_POST_CUBE || outputCase == OutputCase::SINGLE) {
        for (size_t index = 0; index < postCubeNodes.size(); index++) {
            GNodePtr postCubeNode = postCubeNodes[index];
            FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::AddSubgraphOutput(boundary, *postCubeNode, OUTPUT_INDEX,
                                                                            static_cast<int64_t>(index)),
                                    return nullptr);
        }
    } else if (outputCase == OutputCase::OTHER_POST_CUBE || outputCase == OutputCase::POST_CUBE_OTHER) {
        // Add PostCube node to boundary
        int64_t postCubeIndex = outputCase != OutputCase::OTHER_POST_CUBE ? OUTPUT_INDEX : OUTPUT_1_INDEX;
        int64_t otherIndex = outputCase != OutputCase::OTHER_POST_CUBE ? OUTPUT_1_INDEX : OUTPUT_INDEX;

        GNodePtr postCubeNode = postCubeNodes[0];
        FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::AddSubgraphOutput(
                                    boundary, *postCubeNode, static_cast<int64_t>(OUTPUT_INDEX), postCubeIndex),
                                return nullptr);
        FUSION_PASS_CHECK_NOLOG(
            !ConvFusionUtilsPass::AddSubgraphOutput(boundary, convNode, static_cast<int64_t>(OUTPUT_INDEX), otherIndex),
            return nullptr);
    }

    return boundary;
}

GraphUniqPtr Conv2DPostCubeToExtendConv2DFusionPass::Replacement(const GNode& convNode)
{
    auto graphBuilder = es::EsGraphBuilder("replacement");

    ConvBaseAttrs baseAttrs;
    FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::GetConvBaseAttr(convNode, baseAttrs, convDescInfo), return nullptr);
    baseAttrs.groups = DeriveGroups(baseAttrs.groups);
    int64_t opImplModeEnum = 0;
    (void)convNode.GetAttr(OP_IMPL_MODE_ENUM, opImplModeEnum);
    baseAttrs.enableHf32 = std::any_of(
        HF32_PRECISION_MODES_INT.begin(), HF32_PRECISION_MODES_INT.end(),
        [&opImplModeEnum](const int64_t& targetPrecisionModeInt) { return opImplModeEnum == targetPrecisionModeInt; });

    auto [fmap, filter] = graphBuilder.CreateInputs<REQUIRED_INPUT_NUMS>();
    auto bias = convDescInfo.hasBias ? graphBuilder.CreateInput(graphIndex++) : nullptr;
    auto scale0 = hasScale0 ? graphBuilder.CreateInput(graphIndex++) : nullptr;
    auto relu0 = hasRelu0 ? graphBuilder.CreateInput(graphIndex++) : nullptr;
    auto clip0 = hasClipRelu0 ? graphBuilder.CreateInput(graphIndex++) : nullptr;
    auto scale1 = hasScale1 ? graphBuilder.CreateInput(graphIndex++) : nullptr;
    auto relu1 = hasRelu1 ? graphBuilder.CreateInput(graphIndex++) : nullptr;

    bool enableRelu0 = outputCase != OutputCase::OTHER_POST_CUBE && !postCubeFusionOps.empty() &&
                       IsReluEnable(postCubeFusionOps.front());
    bool enableRelu1 = (outputCase == OutputCase::DUAL_POST_CUBE || outputCase == OutputCase::OTHER_POST_CUBE) &&
                       !postCubeFusionOps.empty() && IsReluEnable(postCubeFusionOps.back());
    bool dualOutput = outputCase != OutputCase::SINGLE;

    // fmap, filter, bias, offset_w, scale0, relu_weight0, clip_value0, scale1, relu_weight1, clip_value1
    auto extendConv2D = es::ExtendConv2D(
        fmap, filter, bias, nullptr, scale0, relu0, clip0, scale1, relu1, nullptr, baseAttrs.strides, baseAttrs.pads,
        baseAttrs.dilations, baseAttrs.groups, baseAttrs.dataFormat.GetString(), baseAttrs.offsetX, RINT.GetString(),
        baseAttrs.padMode.GetString(), baseAttrs.enableHf32, enableRelu0, enableRelu1, dualOutput,
        /*dtype0=*/-1, /*dtype1=*/-1);

    // Multi TensorHolder get from es::Op, it's GetProducer() point to one node.
    auto output0 = extendConv2D.y0.GetProducer();
    FUSION_PASS_CHECK_NOLOG(!UpdateExtendConv2DDesc(output0), return nullptr);

    int64_t fixedShiftValue = 0;
    (void)convNode.GetAttr(FIXED_SHIFT_VALUE.GetString(), fixedShiftValue);
    if (fixedShiftValue == 0 && convDescInfo.fmapDtype != DT_INT8) {
        fixedShiftValue = (convDescInfo.filterDtype == DT_INT8) ? FIXED_SHIFT_VALUE_DEFAULT_A16W8 :
                                                                  FIXED_SHIFT_VALUE_DEFAULT_A16W16;
    }
    FUSION_PASS_CHECK(output0->SetAttr(FIXED_SHIFT_VALUE.GetString(), fixedShiftValue) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Set fixed_shift_value for ExtendConv2D failed."),
                      return nullptr);
    // act_type0 is an IR attr of ExtendConv2D (prototype default "none"): "silu" only when the 5162-only swish
    // tail was located, "none" otherwise. The explicit arch check at the write site guarantees non-5162 graphs never
    // receive a silu activation even if a future matcher sets the flag. es::ExtendConv2D takes its arguments by
    // position, so the attr is written through SetAttr (which needs a non-const lvalue reference).
    const bool fuseSilu = hasSwishTail && IsDav5162Arch();
    AscendString actType0 = fuseSilu ? Conv2DPostCubeToExtendConv2DFusion::ACT_TYPE_SILU.GetString() :
                                       ACT_TYPE_NONE.GetString();
    FUSION_PASS_CHECK(
        output0->SetAttr(Conv2DPostCubeToExtendConv2DFusion::ACT_TYPE.GetString(), actType0) != GRAPH_SUCCESS,
        OP_LOGE(convDescInfo.nodeNameStr, "Set act_type0 for ExtendConv2D failed."), return nullptr);

    (void)ConvFusionUtilsPass::CopyConvOtherAttrs(convNode, *output0);

    std::vector<es::EsTensorHolder> replaceOutput = {extendConv2D.y0};
    if (dualOutput) {
        replaceOutput.emplace_back(extendConv2D.y1);
    }
    return graphBuilder.BuildAndReset(replaceOutput);
}

bool Conv2DPostCubeToExtendConv2DFusionPass::AddScaleReluToBoundAry(std::unique_ptr<SubgraphBoundary>& boundary)
{
    // without a quant chain (fp16 direct output) there is no PostCube, hence no scale / relu boundary input
    FUSION_PASS_CHECK_NOLOG(postCubeFusionOps.empty(), return true);

    // Add quant_scale_0 and relu_weight_0 to boundary
    if (outputCase != OutputCase::OTHER_POST_CUBE) {
        if (IsScaleEnable(postCubeFusionOps.front())) {
            GNodePtr postCubeNode = postCubeNodes.front();
            FUSION_PASS_CHECK_NOLOG(
                !ConvFusionUtilsPass::AddSubgraphInput(boundary, *postCubeNode, POST_CUBE_INPUT_QUANT_SCALE_0_INDEX,
                                                       EXTENDCONV2D_QUANT_SCALE_0_INDEX),
                return false);
            hasScale0 = true;
        }
        if (IsReluEnable(postCubeFusionOps.front(), Conv2DPostCubeToExtendConv2DFusion::RELU_WEIGHT_TYPE)) {
            GNodePtr postCubeNode = postCubeNodes.front();
            FUSION_PASS_CHECK_NOLOG(
                !ConvFusionUtilsPass::AddSubgraphInput(boundary, *postCubeNode, POST_CUBE_INPUT_RELU_WEIGHT_0_INDEX,
                                                       EXTENDCONV2D_RELU_WEIGHT_0_INDEX),
                return false);
            hasRelu0 = true;
        }
        if (IsDav5162Arch() &&
            IsReluEnable(postCubeFusionOps.front(), Conv2DPostCubeToExtendConv2DFusion::CLIP_RELU_TYPE)) {
            GNodePtr postCubeNode = postCubeNodes.front();
            FUSION_PASS_CHECK_NOLOG(
                !ConvFusionUtilsPass::AddSubgraphInput(boundary, *postCubeNode, POST_CUBE_INPUT_CLIP_RELU_0_INDEX,
                                                       EXTENDCONV2D_CLIP_RELU_0_INDEX),
                return false);
            hasClipRelu0 = true;
        }
    }

    // Add quant_scale_1 and relu_weight_1 to boundary
    if (outputCase == OutputCase::OTHER_POST_CUBE || outputCase == OutputCase::DUAL_POST_CUBE) {
        if (IsScaleEnable(postCubeFusionOps.back())) {
            GNodePtr postCubeNode = postCubeNodes.back();
            FUSION_PASS_CHECK_NOLOG(
                !ConvFusionUtilsPass::AddSubgraphInput(boundary, *postCubeNode, POST_CUBE_INPUT_QUANT_SCALE_0_INDEX,
                                                       EXTENDCONV2D_QUANT_SCALE_1_INDEX),
                return false);
            hasScale1 = true;
        }
        if (IsReluEnable(postCubeFusionOps.back(), Conv2DPostCubeToExtendConv2DFusion::RELU_WEIGHT_TYPE)) {
            GNodePtr postCubeNode = postCubeNodes.back();
            FUSION_PASS_CHECK_NOLOG(
                !ConvFusionUtilsPass::AddSubgraphInput(boundary, *postCubeNode, POST_CUBE_INPUT_RELU_WEIGHT_0_INDEX,
                                                       EXTENDCONV2D_RELU_WEIGHT_1_INDEX),
                return false);
            hasRelu1 = true;
        }
    }

    return true;
}

bool Conv2DPostCubeToExtendConv2DFusionPass::CheckDescInfo()
{
    for (auto postCubeNode : postCubeNodes) {
        // Check PostCube not supported case.
        FUSION_PASS_CHECK_NOLOG(!CheckSupportPostCubeCase(postCubeNode), return false);
    }

    return true;
}

bool Conv2DPostCubeToExtendConv2DFusionPass::CheckSupportPostCubeCase(const GNodePtr postCubeNode)
{
    std::vector<AscendString> postCubeFusionOp;
    FUSION_PASS_CHECK(postCubeNode->GetAttr(FUSION_OP_LIST, postCubeFusionOp) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Get fusion op list from PostCube unsuccessfully."),
                      return false);

    postCubeFusionOps.emplace_back(postCubeFusionOp);

    AscendString supportedListStr = ConvFusionUtilsPass::ListToAscendString(SUPPORTED_NODE_TYPES);
    for (auto& node : postCubeFusionOp) {
        if (std::find(SUPPORTED_NODE_TYPES.begin(), SUPPORTED_NODE_TYPES.end(), node) == SUPPORTED_NODE_TYPES.end()) {
            bool isExtraType = std::find(SUPPORTED_EXTRA_NODE_TYPES.begin(), SUPPORTED_EXTRA_NODE_TYPES.end(), node) !=
                               SUPPORTED_EXTRA_NODE_TYPES.end();
            if (IsDav5162Arch() && isExtraType) {
                continue;
            }
            std::stringstream reason;
            reason << "In the fusion pass Conv2DPostCubeToExtendConv2DFusionPass, "
                   << "the output node connected to this node can only be of the following types: "
                   << std::string(supportedListStr.GetString());
            OP_LOGE_FOR_INVALID_GRAPH_NODE(convDescInfo.nodeNameStr.c_str(), reason.str());
            return false;
        }
    }

    if (std::find(postCubeFusionOp.begin(), postCubeFusionOp.end(), ConvFusionUtils::ASCEND_DEQUANT) !=
            postCubeFusionOp.end() ||
        std::find(postCubeFusionOp.begin(), postCubeFusionOp.end(),
                  Conv2DPostCubeToExtendConv2DFusion::ASCEND_REQUANT) != postCubeFusionOp.end()) {
        TensorDesc quantScale0Desc;
        FUSION_PASS_CHECK(
            postCubeNode->GetInputDesc(POST_CUBE_INPUT_QUANT_SCALE_0_INDEX, quantScale0Desc) != GRAPH_SUCCESS,
            OP_LOGE(convDescInfo.nodeNameStr, "Get PostCube quant_scale_0 tensor desc failed."), return false);

        // check PostCube unit input format: quant_scale_0
        Format quantScale0Format = quantScale0Desc.GetFormat();
        if (quantScale0Format != FORMAT_ND && quantScale0Format != FORMAT_NCHW) {
            std::string correctFormat = GeFormatToString(FORMAT_ND) + ", " + GeFormatToString(FORMAT_NCHW);
            OP_LOGE_FOR_INVALID_FORMAT(convDescInfo.nodeNameStr.c_str(), "scale0",
                                       GeFormatToString(quantScale0Format).c_str(), correctFormat.c_str());
            return false;
        }

        // check PostCube unit input dtype: quant_scale_0
        DataType quantScale0dtype = quantScale0Desc.GetDataType();
        if (quantScale0dtype != ge::DT_UINT64 && quantScale0dtype != ge::DT_INT64) {
            OP_LOGD(convDescInfo.nodeNameStr,
                    "PostCube node quant scale 0 dtype %s not supported, should be in [uint64, int64].",
                    GeDtypeToString(quantScale0dtype).c_str());
        }
    }

    return true;
}

bool Conv2DPostCubeToExtendConv2DFusionPass::GetPostCubeNodes(const GNode& convNode)
{
    auto convOutputNodes = convNode.GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);
    FUSION_PASS_CHECK(convOutputNodes.empty(),
                      OP_LOGE(convDescInfo.nodeNameStr, "Conv2D out nodes are empty after PostCube fusion."),
                      return false);

    for (auto& outputNode : convOutputNodes) {
        GNodePtr nodePtr = outputNode.first;
        FUSION_PASS_CHECK(nodePtr == nullptr,
                          OP_LOGE(convDescInfo.nodeNameStr, "After PostCube creation, Conv2D out node is nullptr."),
                          return false);

        AscendString curNodeType;
        FUSION_PASS_CHECK(nodePtr->GetType(curNodeType) != GRAPH_SUCCESS,
                          OP_LOGE(convDescInfo.nodeNameStr, "Get node type of Conv2D out node in loop failed."),
                          return false);
        if (curNodeType == POST_CUBE_OP) {
            postCubeNodes.emplace_back(nodePtr);
        } else {
            otherNodes.emplace_back(outputNode);
        }
    }

    FUSION_PASS_CHECK(postCubeNodes.empty(), OP_LOGE(convDescInfo.nodeNameStr, "Get PostCube nodes failed."),
                      return false);

    AscendString firstNodeType;
    FUSION_PASS_CHECK(convOutputNodes[0].first->GetType(firstNodeType) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Get node type of first Conv2D out node failed."),
                      return false);
    bool isPostCubeFirst = firstNodeType == POST_CUBE_OP;

    if ((postCubeNodes.size() > DUAL_OUTPUTNUM) || (!otherNodes.empty() && postCubeNodes.size() == DUAL_OUTPUTNUM)) {
        AscendString tmpPostCube = ConvFusionUtilsPass::ListToAscendString(POST_CUBE_NODE_TYPES);
        std::string supportedPostCubeString(tmpPostCube.GetString());
        std::stringstream reason;
        reason << "In the fusion pass Conv2DPostCubeToExtendConv2DFusionPass, "
               << "the output node combination connected to this node can only be: "
               << "1. One postCube node and N non-postCube nodes; "
               << "2. Two postCube nodes. "
               << "The postCube node types include: " << supportedPostCubeString;
        OP_LOGE_FOR_INVALID_GRAPH_NODE(convDescInfo.nodeNameStr.c_str(), reason.str());
        return false;
    }

    if (postCubeNodes.size() == DUAL_OUTPUTNUM) {
        outputCase = OutputCase::DUAL_POST_CUBE;
    } else if (isPostCubeFirst && !otherNodes.empty()) {
        outputCase = OutputCase::POST_CUBE_OTHER;
    } else if (!isPostCubeFirst && !otherNodes.empty()) {
        outputCase = OutputCase::OTHER_POST_CUBE;
    } else {
        outputCase = OutputCase::SINGLE;
    }

    return true;
}

// PostCube collection of the swish case: the conv output goes either to a single PostCube (the folded quant chain,
// i.e. the swish head) or straight into Sigmoid / Mul (no quant chain). Other combinations fall back to the
// native GetPostCubeNodes.
bool Conv2DPostCubeToExtendConv2DFusionPass::GetSwishPostCubeNodes(const GNode& convNode)
{
    if (!hasSwishTail) {
        return GetPostCubeNodes(convNode);
    }

    auto convOutputNodes = convNode.GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);
    FUSION_PASS_CHECK(convOutputNodes.empty(),
                      OP_LOGE(convDescInfo.nodeNameStr, "Conv2D out nodes are empty after swish fusion."),
                      return false);

    for (auto& outputNode : convOutputNodes) {
        GNodePtr nodePtr = outputNode.first;
        FUSION_PASS_CHECK(nodePtr == nullptr, OP_LOGE(convDescInfo.nodeNameStr, "Conv2D out node is nullptr."),
                          return false);
        AscendString curNodeType;
        FUSION_PASS_CHECK(nodePtr->GetType(curNodeType) != GRAPH_SUCCESS,
                          OP_LOGE(convDescInfo.nodeNameStr, "Get node type failed."), return false);
        if (curNodeType == POST_CUBE_OP) {
            postCubeNodes.emplace_back(nodePtr);
        } else {
            otherNodes.emplace_back(outputNode);
        }
    }

    // The swish forms are mapped onto the native outputCase so that the dual-output logic is reused (dualOutput,
    // scale1 / relu1 from back()). PostCube head: y0 = the head PostCube, a y1 branch is DUAL_POST_CUBE (another
    // PostCube) or POST_CUBE_OTHER (raw conv output). Conv head: Sigmoid / Mul are tail nodes, not counted as
    // postCube / other nodes; a y1 branch is OTHER_POST_CUBE (PostCube quant chain, swish being the "other"
    // output) or POST_CUBE_OTHER (raw conv output, postCubeNodes empty).
    GNodePtr convNodePtr = ConvFusionUtilsPass::GetNodePtr(convNode, convDescInfo);
    bool headIsConv = IsSameGNode(swishHeadNode, convNodePtr);
    if (headIsConv) {
        if (!swishDualOutput) {
            bool hasSigmoid = false;
            bool hasMul = false;
            for (auto& outputNode : convOutputNodes) {
                hasSigmoid = hasSigmoid || IsSameGNode(outputNode.first, swishSigmoidNode);
                hasMul = hasMul || IsSameGNode(outputNode.first, swishMulNode);
            }
            FUSION_PASS_CHECK(!hasSigmoid || !hasMul || convOutputNodes.size() != SWISH_HEAD_CONSUMER_NUM,
                              OP_LOGE(convDescInfo.nodeNameStr, "Conv2D swish branch consumers are invalid."),
                              return false);
            outputCase = OutputCase::SINGLE;
            return true;
        }
        if (swishY1Node != nullptr) {
            FUSION_PASS_CHECK(!IsSameGNode(postCubeNodes.front(), swishY1Node),
                              OP_LOGE(convDescInfo.nodeNameStr, "Swish y1 PostCube node mismatch."), return false);
            FUSION_PASS_CHECK(postCubeNodes.size() != 1U,
                              OP_LOGE(convDescInfo.nodeNameStr, "Conv2D swish dual branch is invalid."), return false);
            outputCase = OutputCase::OTHER_POST_CUBE;
            return true;
        }

        FUSION_PASS_CHECK(!postCubeNodes.empty(),
                          OP_LOGE(convDescInfo.nodeNameStr, "Conv2D swish dual branch is invalid."), return false);
        outputCase = OutputCase::POST_CUBE_OTHER;
        return true;
    }

    FUSION_PASS_CHECK(postCubeNodes.empty() || !IsSameGNode(postCubeNodes.front(), swishHeadNode),
                      OP_LOGE(convDescInfo.nodeNameStr, "Swish head PostCube node mismatch."), return false);
    if (!swishDualOutput) {
        FUSION_PASS_CHECK(!otherNodes.empty() || postCubeNodes.size() != 1U,
                          OP_LOGE(convDescInfo.nodeNameStr, "Conv2D output has extra consumers in swish case."),
                          return false);
        outputCase = OutputCase::SINGLE;
        return true;
    }
    if (swishY1Node != nullptr) {
        FUSION_PASS_CHECK(postCubeNodes.size() != DUAL_OUTPUTNUM || !IsSameGNode(postCubeNodes.back(), swishY1Node),
                          OP_LOGE(convDescInfo.nodeNameStr, "Conv2D swish dual PostCube nodes are invalid."),
                          return false);
        outputCase = OutputCase::DUAL_POST_CUBE;
        return true;
    }
    FUSION_PASS_CHECK(postCubeNodes.size() != 1U || otherNodes.size() != 1U,
                      OP_LOGE(convDescInfo.nodeNameStr, "Conv2D swish dual branch is invalid."), return false);
    outputCase = OutputCase::POST_CUBE_OTHER;
    return true;
}

bool Conv2DPostCubeToExtendConv2DFusionPass::IsReluEnable(const std::vector<AscendString>& postCubeFusionOp,
                                                          const AscendString& opType) const
{
    if (postCubeFusionOp.empty()) {
        return false;
    }

    std::vector<AscendString> baseTypes;
    if (opType == "default") {
        baseTypes = {RELU, LEAKY_RELU};
        if (IsDav5162Arch()) {
            baseTypes.insert(baseTypes.end(), {PRELU, RELU6});
        }
    } else if (opType == RELU_WEIGHT_TYPE) {
        baseTypes = {LEAKY_RELU};
        if (IsDav5162Arch()) {
            baseTypes.emplace_back(PRELU);
        }
    } else if (opType == CLIP_RELU_TYPE && IsDav5162Arch()) {
        baseTypes.emplace_back(RELU6);
    } else {
        baseTypes = {opType};
    }
    return ContainsAnyReluType(postCubeFusionOp, baseTypes);
}

bool Conv2DPostCubeToExtendConv2DFusionPass::ContainsAnyReluType(
    const std::vector<ge::AscendString>& postCubeFusionOp, const std::vector<ge::AscendString>& allowedTypes) const
{
    for (const auto& type : allowedTypes) {
        if (std::find(postCubeFusionOp.begin(), postCubeFusionOp.end(), type) != postCubeFusionOp.end()) {
            return true;
        }
    }
    return false;
}

bool Conv2DPostCubeToExtendConv2DFusionPass::IsScaleEnable(const std::vector<AscendString>& postCubeFusionOp) const
{
    if (postCubeFusionOp.empty()) {
        return false;
    }

    return std::find(postCubeFusionOp.begin(), postCubeFusionOp.end(), ConvFusionUtils::ASCEND_QUANT) !=
               postCubeFusionOp.end() ||
           std::find(postCubeFusionOp.begin(), postCubeFusionOp.end(), ConvFusionUtils::ASCEND_DEQUANT) !=
               postCubeFusionOp.end() ||
           std::find(postCubeFusionOp.begin(), postCubeFusionOp.end(), ASCEND_REQUANT) != postCubeFusionOp.end();
}

void Conv2DPostCubeToExtendConv2DFusionPass::TruncatePostCubePass(const ge::GNode& convNode,
                                                                  std::vector<ops::PostCubePassInfo>& matchLists) const
{
    // Rules per soc (the cut itself is in CutPostCubePass):
    // - 5162: cut only before an unsupported op, the small kernel supports dual output (the swish dual-output form
    //   has two branches). Scenes the small kernel does not support fall back to the legacy template on host and keep
    //   the former single-output cut.
    // - other socs: no dual output support, the former rule is kept.
    if (!IsDav5162Arch()) {
        CutPostCubePass(matchLists, CutRule::BEFORE_UNSUPPORTED_OP_OR_MULTI_OUTPUT);
        return;
    }
    CutPostCubePass(matchLists, CutRule::BEFORE_UNSUPPORTED_OP);
    if (IsSmallKernelUnsupportedScene(convNode)) {
        OP_LOGD(convDescInfo.nodeNameStr,
                "Dual output is not supported by small kernel (scene not supported), cut chains at multi-output node.");
        CutPostCubePass(matchLists, CutRule::BEFORE_UNSUPPORTED_OP_OR_MULTI_OUTPUT);
    }
}

// Cuts each matched chain at the first node to cut and keeps the part before it (conv included). A remainder
// without any post-processing op drops the chain, identical remainders are kept once; the cut part is not fused
// and stays as standalone ops.
void Conv2DPostCubeToExtendConv2DFusionPass::CutPostCubePass(std::vector<ops::PostCubePassInfo>& matchLists,
                                                             const CutRule rule) const
{
    std::vector<ops::PostCubePassInfo> trimmedLists;
    std::set<std::vector<ge::GNodePtr>> keptPrefixes;
    for (auto& postCubePass : matchLists) {
        const uint32_t nodeNum = static_cast<uint32_t>(postCubePass.m_opnodes.size());
        uint32_t cutIndex = nodeNum;
        for (uint32_t index = 0; index < nodeNum; ++index) {
            auto curNode = postCubePass.m_opnodes[index].GetNode();
            if (curNode == nullptr) {
                cutIndex = 0;
                break;
            }
            AscendString nodeType;
            if (curNode->GetType(nodeType) != GRAPH_SUCCESS) {
                cutIndex = 0;
                break;
            }

            bool needCut = (std::find(SUPPORTED_NODE_TYPES.begin(), SUPPORTED_NODE_TYPES.end(), nodeType) ==
                            SUPPORTED_NODE_TYPES.end()) &&
                           (std::find(SUPPORTED_EXTRA_NODE_TYPES.begin(), SUPPORTED_EXTRA_NODE_TYPES.end(), nodeType) ==
                            SUPPORTED_EXTRA_NODE_TYPES.end());
            if (rule == CutRule::BEFORE_UNSUPPORTED_OP_OR_MULTI_OUTPUT) {
                // socs without dual output (and small-kernel unsupported scenes): cut at a mid-chain node with
                // several successors
                needCut = needCut ||
                          ((index + 1 < nodeNum) && curNode->GetOutDataNodesAndPortIndexs(OUTPUT_INDEX).size() > 1);
            }
            if (needCut) {
                cutIndex = index;
                break;
            }
        }

        if (cutIndex <= 1) {
            // only the conv node left (or no post-processing op on the chain): the chain is not fused
            OP_LOGD(convDescInfo.nodeNameStr, "Drop post cube pass: no post-processing op left after cut (rule %u).",
                    static_cast<uint32_t>(rule));
            continue;
        }
        std::vector<ge::GNodePtr> keptPrefix;
        keptPrefix.reserve(cutIndex);
        for (uint32_t index = 0; index < cutIndex; ++index) {
            keptPrefix.push_back(postCubePass.m_opnodes[index].GetNode());
        }
        if (!keptPrefixes.insert(keptPrefix).second) {
            OP_LOGD(convDescInfo.nodeNameStr, "Duplicate trimmed post cube pass, skip it.");
            continue;
        }
        ops::PostCubePassInfo trimmedPass = postCubePass;
        trimmedPass.m_opnodes.resize(cutIndex);
        trimmedLists.push_back(trimmedPass);
        if (cutIndex < nodeNum) {
            OP_LOGD(convDescInfo.nodeNameStr, "Cut post cube pass to %u nodes (rule %u).", cutIndex,
                    static_cast<uint32_t>(rule));
        }
    }
    matchLists = std::move(trimmedLists);
}

void Conv2DPostCubeToExtendConv2DFusionPass::SelectPostCubePassByWhiteList(
    std::vector<ops::PostCubePassInfo>& matchLists) const
{
    const bool isDn2NzSoc = ConvFusionUtilsPass::GetArchKey() == ConvFusionUtils::NPU_ARCH_KEY_3510;
    std::vector<ops::PostCubePassInfo> tmpLists(matchLists);
    matchLists.clear();
    for (auto& postCubePass : tmpLists) {
        std::vector<AscendString> nodeTypeList;
        for (uint32_t index = 0; index < postCubePass.m_opnodes.size(); ++index) {
            auto curNode = postCubePass.m_opnodes[index].GetNode();
            FUSION_PASS_CHECK(curNode == nullptr, OP_LOGD(convDescInfo.nodeNameStr, "Node is nullptr in postCubePass."),
                              return);
            AscendString nodeType;
            curNode->GetType(nodeType);
            nodeTypeList.push_back(nodeType);
            if (std::find(SUPPORTED_NODE_TYPES.begin(), SUPPORTED_NODE_TYPES.end(), nodeType) ==
                SUPPORTED_NODE_TYPES.end()) {
                OP_LOGD(convDescInfo.nodeNameStr, "Node[%s] is not supported, removing cur list.",
                        nodeType.GetString());
                break;
            }

            if (isDn2NzSoc && nodeType == Conv2DPostCubeToExtendConv2DFusion::RELU &&
                index == Conv2DPostCubeToExtendConv2DFusion::RELU_NODE_INDEX_IN_PASS &&
                postCubePass.m_opnodes.size() == Conv2DPostCubeToExtendConv2DFusion::DN2NZ_UNSUPPORT_PASS_NODE_NUM) {
                OP_LOGD(convDescInfo.nodeNameStr,
                        "Conv2D + node[%s] fusion path is not supported on dn2nz soc, removing cur list.",
                        nodeType.GetString());
                break;
            }

            if (index == postCubePass.m_opnodes.size() - 1) {
                matchLists.push_back(postCubePass);
                AscendString nodeTypeListStr = ConvFusionUtilsPass::ListToAscendString(nodeTypeList);
                OP_LOGD(convDescInfo.nodeNameStr, "PostCubePass selected by valid list is %s",
                        nodeTypeListStr.GetString());
            }
        }
    }
}

bool Conv2DPostCubeToExtendConv2DFusionPass::UpdateExtendConv2DDesc(GNode* extendConv2D) const
{
    FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::UpdateInputDesc(extendConv2D, convDescInfo), return false);

    if (hasSwishTail) {
        // scale / relu descs still come from the PostCube inputs when the swish head is a quant chain
        FUSION_PASS_CHECK_NOLOG(!UpdateSwishOutputDesc(extendConv2D), return false);
        if (!postCubeNodes.empty()) {
            FUSION_PASS_CHECK_NOLOG(!UpdateScaleRelu0Desc(extendConv2D), return false);
            if (swishDualOutput && swishY1Node != nullptr) {
                // hasRelu1 is always false here: the swish y1 chain has been checked to be free of the relu family
                FUSION_PASS_CHECK_NOLOG(!UpdateScaleRelu1Desc(extendConv2D), return false);
            }
        }
        return true;
    }

    if (outputCase != OutputCase::OTHER_POST_CUBE) {
        TensorDesc output0Desc;
        FUSION_PASS_CHECK(postCubeNodes.front()->GetOutputDesc(OUTPUT_INDEX, output0Desc) != GRAPH_SUCCESS,
                          OP_LOGE(convDescInfo.nodeNameStr, "Get PostCube0 output tensor desc failed."), return false);
        FUSION_PASS_CHECK(extendConv2D->UpdateOutputDesc(OUTPUT_INDEX, output0Desc) != GRAPH_SUCCESS,
                          OP_LOGE(convDescInfo.nodeNameStr, "Update ExtendConv2D output0 tensor desc failed."),
                          return false);

        FUSION_PASS_CHECK_NOLOG(!UpdateScaleRelu0Desc(extendConv2D), return false);

        if (outputCase == OutputCase::SINGLE) {
            FUSION_PASS_CHECK(extendConv2D->UpdateOutputDesc(OUTPUT_1_INDEX, output0Desc) != GRAPH_SUCCESS,
                              OP_LOGE(convDescInfo.nodeNameStr, "Update ExtendConv2D output1 tensor desc failed."),
                              return false);
        }
    }

    if (outputCase == OutputCase::DUAL_POST_CUBE || outputCase == OutputCase::OTHER_POST_CUBE) {
        TensorDesc output1Desc;
        FUSION_PASS_CHECK(postCubeNodes.back()->GetOutputDesc(OUTPUT_INDEX, output1Desc) != GRAPH_SUCCESS,
                          OP_LOGE(convDescInfo.nodeNameStr, "Get PostCube1 output tensor desc failed."), return false);
        FUSION_PASS_CHECK(extendConv2D->UpdateOutputDesc(OUTPUT_1_INDEX, output1Desc) != GRAPH_SUCCESS,
                          OP_LOGE(convDescInfo.nodeNameStr, "Update ExtendConv2D output1 tensor desc failed."),
                          return false);

        FUSION_PASS_CHECK_NOLOG(!UpdateScaleRelu1Desc(extendConv2D), return false);
    }

    if (outputCase == OutputCase::POST_CUBE_OTHER || outputCase == OutputCase::OTHER_POST_CUBE) {
        int32_t index = outputCase == OutputCase::OTHER_POST_CUBE ? OUTPUT_INDEX : OUTPUT_1_INDEX;
        FUSION_PASS_CHECK(extendConv2D->UpdateOutputDesc(index, convDescInfo.outputDesc) != GRAPH_SUCCESS,
                          OP_LOGE(convDescInfo.nodeNameStr, "Update ExtendConv2D output%d tensor desc failed.", index),
                          return false);
    }

    return true;
}

// y0 is the swish result (the tail Mul output); y1 mirrors it, or is the y1 branch output in the dual-output form
bool Conv2DPostCubeToExtendConv2DFusionPass::UpdateSwishOutputDesc(GNode* extendConv2D) const
{
    TensorDesc output0Desc;
    FUSION_PASS_CHECK(
        swishMulNode == nullptr || swishMulNode->GetOutputDesc(OUTPUT_INDEX, output0Desc) != GRAPH_SUCCESS,
        OP_LOGE(convDescInfo.nodeNameStr, "Get swish Mul output tensor desc failed."), return false);
    FUSION_PASS_CHECK(extendConv2D->UpdateOutputDesc(OUTPUT_INDEX, output0Desc) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Update ExtendConv2D swish output desc failed."), return false);

    TensorDesc output1Desc = output0Desc;
    if (swishDualOutput) {
        if (swishY1IsRaw) {
            output1Desc = convDescInfo.outputDesc;
        } else {
            FUSION_PASS_CHECK_NOLOG(swishY1OutputDesc(swishY1Node, output1Desc) != GRAPH_SUCCESS, return false);
        }
    }
    FUSION_PASS_CHECK(extendConv2D->UpdateOutputDesc(OUTPUT_1_INDEX, output1Desc) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Update ExtendConv2D output1 tensor desc failed."),
                      return false);
    return true;
}

bool Conv2DPostCubeToExtendConv2DFusionPass::UpdateScaleRelu0Desc(GNode* extendConv2D) const
{
    if (hasScale0) {
        FUSION_PASS_CHECK_NOLOG(
            !UpdateScaleReluDesc(postCubeNodes.front(), extendConv2D, POST_CUBE_INPUT_QUANT_SCALE_0_INDEX,
                                 EXTENDCONV2D_QUANT_SCALE_0_INDEX, SCALE_0),
            return false);
    }
    if (hasRelu0) {
        FUSION_PASS_CHECK_NOLOG(
            !UpdateScaleReluDesc(postCubeNodes.front(), extendConv2D, POST_CUBE_INPUT_RELU_WEIGHT_0_INDEX,
                                 EXTENDCONV2D_RELU_WEIGHT_0_INDEX, RELU_WEIGHT_0),
            return false);
    }
    if (hasClipRelu0) {
        FUSION_PASS_CHECK_NOLOG(
            !UpdateScaleReluDesc(postCubeNodes.front(), extendConv2D, POST_CUBE_INPUT_CLIP_RELU_0_INDEX,
                                 EXTENDCONV2D_CLIP_RELU_0_INDEX, CLIP_RELU_0),
            return false);
    }
    return true;
}

bool Conv2DPostCubeToExtendConv2DFusionPass::UpdateScaleRelu1Desc(GNode* extendConv2D) const
{
    if (hasScale1) {
        FUSION_PASS_CHECK_NOLOG(
            !UpdateScaleReluDesc(postCubeNodes.back(), extendConv2D, POST_CUBE_INPUT_QUANT_SCALE_0_INDEX,
                                 EXTENDCONV2D_QUANT_SCALE_1_INDEX, SCALE_1),
            return false);
    }
    if (hasRelu1) {
        FUSION_PASS_CHECK_NOLOG(
            !UpdateScaleReluDesc(postCubeNodes.back(), extendConv2D, POST_CUBE_INPUT_RELU_WEIGHT_0_INDEX,
                                 EXTENDCONV2D_RELU_WEIGHT_1_INDEX, RELU_WEIGHT_1),
            return false);
    }
    return true;
}

bool Conv2DPostCubeToExtendConv2DFusionPass::UpdateScaleReluDesc(GNodePtr postCube, GNode* extendConv2D,
                                                                 const int32_t getIndex, const int32_t updateIndex,
                                                                 const AscendString& name) const
{
    TensorDesc tensorDesc;
    if (postCube->GetInputDesc(getIndex, tensorDesc) != GRAPH_SUCCESS) {
        Shape shape;
        tensorDesc.Update(shape, FORMAT_ND, DT_FLOAT);
    }
    tensorDesc.SetFormat(ge::FORMAT_ND);
    tensorDesc.SetOriginFormat(ge::FORMAT_ND);
    FUSION_PASS_CHECK(extendConv2D->UpdateInputDesc(updateIndex, tensorDesc) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Update %s tensor desc failed.", name.GetString()),
                      return false);

    return true;
}

GNodePtr Conv2DPostCubeToExtendConv2DFusionPass::GetPReluNode(
    const std::vector<ops::PostCubePassInfo>& matchLists) const
{
    for (const auto& matchPass : matchLists) {
        for (const auto& nodeInfo : matchPass.m_opnodes) {
            FUSION_PASS_CHECK_NOLOG(nodeInfo.GetNode() == nullptr, continue);
            AscendString nodeType;
            FUSION_PASS_CHECK_NOLOG(nodeInfo.GetNode()->GetType(nodeType) != GRAPH_SUCCESS, continue);
            if (nodeType == Conv2DPostCubeToExtendConv2DFusion::PRELU) {
                return nodeInfo.GetNode();
            }
        }
    }
    return nullptr;
}

void Conv2DPostCubeToExtendConv2DFusionPass::PReluNodePreProcess(const ge::GNodePtr& preluNode) const
{
    constexpr int32_t PRELU_SLOPE_INDEX = 1;
    FUSION_PASS_CHECK_NOLOG(preluNode == nullptr, return);
    TensorDesc slopeDesc;
    FUSION_PASS_CHECK_NOLOG(preluNode->GetInputDesc(PRELU_SLOPE_INDEX, slopeDesc) != GRAPH_SUCCESS, return);

    auto pReluDims = slopeDesc.GetShape().GetDims();
    FUSION_PASS_CHECK_NOLOG(pReluDims.empty(), return);
    const bool hasNonPositiveDim = std::any_of(pReluDims.begin(), pReluDims.end(),
                                               [](const int64_t dim) { return dim <= 0; });
    FUSION_PASS_CHECK_NOLOG(hasNonPositiveDim, return);

    const int64_t shapeSize = slopeDesc.GetShape().GetShapeSize();
    const int64_t maxValue = *std::max_element(pReluDims.begin(), pReluDims.end());
    FUSION_PASS_CHECK_NOLOG(shapeSize != maxValue || pReluDims.size() <= 1, return);

    Shape newPReluShape({maxValue});
    slopeDesc.SetShape(newPReluShape);
    slopeDesc.SetOriginShape(newPReluShape);
    FUSION_PASS_CHECK_NOLOG(preluNode->UpdateInputDesc(PRELU_SLOPE_INDEX, slopeDesc) != GRAPH_SUCCESS, return);
    OP_LOGD(convDescInfo.nodeNameStr, "Preprocess PRelu node slope shape successfully.");
}

int64_t Conv2DPostCubeToExtendConv2DFusionPass::DeriveGroups(const int64_t defaultGroups) const
{
    if (defaultGroups != 1) {
        return defaultGroups;
    }

    const auto& fmapShape = convDescInfo.fmapShape;
    const auto& filterShape = convDescInfo.filterShape;
    if (fmapShape.size() != CONV_2D_DIM || filterShape.size() != CONV_2D_DIM) {
        return defaultGroups;
    }

    Format fmapFormat = static_cast<Format>(ge::GetPrimaryFormat(static_cast<int32_t>(convDescInfo.fmapFormat)));
    Format filterFormat = static_cast<Format>(ge::GetPrimaryFormat(static_cast<int32_t>(convDescInfo.filterFormat)));

    int64_t fmapC = -1;
    if (fmapFormat == FORMAT_NCHW) {
        fmapC = fmapShape[NCHW_C_IDX];
    } else if (fmapFormat == FORMAT_NHWC) {
        fmapC = fmapShape[NHWC_C_IDX];
    }

    int64_t filterCin = -1;
    if (filterFormat == FORMAT_NCHW) {
        filterCin = filterShape[NCHW_C_IDX];
    } else if (filterFormat == FORMAT_HWCN) {
        filterCin = filterShape[HWCN_C_IDX];
    } else if (filterFormat == FORMAT_NHWC) {
        filterCin = filterShape[NHWC_C_IDX];
    }

    // fmapC <= filterCin isolates the cases where derivedGroups would be 1 (= no change) or 0 (= invalid),
    // so the quotient below is always a legal groups greater than 1.
    if (fmapC <= 0 || filterCin <= 0 || fmapC <= filterCin || fmapC % filterCin != 0) {
        return defaultGroups;
    }

    int64_t derivedGroups = fmapC / filterCin;

    OP_LOGD(convDescInfo.nodeNameStr, "Derive groups from fmap C[%ld] and filter Cin[%ld] as %ld.", fmapC, filterCin,
            derivedGroups);
    return derivedGroups;
}

bool Conv2DPostCubeToExtendConv2DFusionPass::AdjustLayout(const GraphPtr& graph, GNode& fusedNode)
{
    if (!ConvFusionUtilsPass::IsFuseSoc() || IsDav5162Arch()) {
        OP_LOGD(convDescInfo.nodeNameStr, "Current soc not support adjust layout, skip.");
        return true;
    }
    FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::AdjustConvInputLayout(graph, fusedNode), return false);

    FUSION_PASS_CHECK(outputCase != OutputCase::SINGLE,
                      OP_LOGD(convDescInfo.nodeNameStr, "Multi output, skip post transpose."), return true);

    auto outNodes = fusedNode.GetOutDataNodesAndPortIndexs(OUTPUT_INDEX);
    FUSION_PASS_CHECK(
        outNodes.size() != 1,
        OP_LOGD(convDescInfo.nodeNameStr, "Output consumers count %zu != 1, skip transpose.", outNodes.size()),
        return true);
    auto postNode = outNodes[0].first;
    FUSION_PASS_CHECK(postNode == nullptr, OP_LOGD(convDescInfo.nodeNameStr, "Output node is nullptr, skip transpose."),
                      return true);
    FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::CheckTransposeValid(*postNode), return true);

    GNode transposeNode = *postNode;
    TensorDesc transOutDesc;
    FUSION_PASS_CHECK(transposeNode.GetOutputDesc(OUTPUT_INDEX, transOutDesc) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Get Transpose output desc failed."), return false);
    FUSION_PASS_CHECK_NOLOG(!ConvFusionUtilsPass::RemoveTransposeNode(graph, transposeNode), return false);
    FUSION_PASS_CHECK(fusedNode.UpdateOutputDesc(OUTPUT_INDEX, transOutDesc) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Update ExtendConv2D output0 desc failed."), return false);
    if (fusedNode.GetOutputsSize() > 1) {
        FUSION_PASS_CHECK(fusedNode.UpdateOutputDesc(OUTPUT_1_INDEX, transOutDesc) != GRAPH_SUCCESS,
                          OP_LOGE(convDescInfo.nodeNameStr, "Update ExtendConv2D output1 desc failed."), return false);
    }
    OP_LOGD(convDescInfo.nodeNameStr, "AdjustLayout post transpose success.");
    return true;
}

bool Conv2DPostCubeToExtendConv2DFusionPass::SetWeightFractalZDesc(TensorDesc& weightDesc, int64_t groups) const
{
    auto oriDims = weightDesc.GetOriginShape().GetDims();
    FUSION_PASS_CHECK(
        oriDims.size() != FILTER_DIM_NUM,
        OP_LOGE(convDescInfo.nodeNameStr, "Filter origin shape size %zu is not %u.", oriDims.size(), FILTER_DIM_NUM),
        return false);

    Format oriFormat = weightDesc.GetOriginFormat();
    uint32_t nIdx = 0;
    uint32_t cIdx = 0;
    uint32_t hIdx = 0;
    uint32_t wIdx = 0;
    if (oriFormat == FORMAT_NCHW) {
        nIdx = NCHW_N_IDX;
        cIdx = NCHW_C_IDX;
        hIdx = NCHW_H_IDX;
        wIdx = NCHW_W_IDX;
        weightDesc.SetOriginFormat(FORMAT_NCHW);
    } else if (oriFormat == FORMAT_NHWC) {
        nIdx = NHWC_N_IDX;
        cIdx = NHWC_C_IDX;
        hIdx = NHWC_H_IDX;
        wIdx = NHWC_W_IDX;
        weightDesc.SetOriginFormat(FORMAT_NHWC);
    } else {
        OP_LOGE(convDescInfo.nodeNameStr, "Filter origin format is not supported, only support NCHW/NHWC.");
        return false;
    }

    weightDesc.SetFormat(FORMAT_FRACTAL_Z);
    int64_t c0 = (weightDesc.GetDataType() == DT_INT8 || weightDesc.GetDataType() == DT_UINT8) ? FRACTAL_Z_C0_INT8 :
                                                                                                 FRACTAL_Z_C0_FP16;
    // GroupOpt weight layout (aligned with runtime nchw_to_fz groupOpt logic): enlarge E =
    // min(lcm(lcm(cin,c0)/cin, lcm(cout,n0)/cout), groups), cinOpt/coutOpt are padded up to c0/n0
    // multiples, and storage is groupOpt consecutive FZ blocks folded into dim0.
    int64_t groupsSafe = groups > 0 ? groups : 1;
    int64_t coutPerGroup = (oriDims[nIdx] + groupsSafe - 1) / groupsSafe;
    int64_t cinPerGroup = oriDims[cIdx];
    int64_t enlargeCin = std::lcm(cinPerGroup, c0) / cinPerGroup;
    int64_t enlargeCout = std::lcm(coutPerGroup, FRACTAL_Z_N0) / coutPerGroup;
    int64_t enlarge = std::max<int64_t>(1, std::min(std::lcm(enlargeCin, enlargeCout), groupsSafe));
    int64_t groupOpt = (groupsSafe + enlarge - 1) / enlarge;
    int64_t cinOpt = (cinPerGroup * enlarge + c0 - 1) / c0 * c0;
    int64_t coutOpt = (coutPerGroup * enlarge + FRACTAL_Z_N0 - 1) / FRACTAL_Z_N0 * FRACTAL_Z_N0;
    std::vector<int64_t> fzShape(FILTER_DIM_NUM);
    fzShape[0] = oriDims[hIdx] * oriDims[wIdx] * (cinOpt / c0) * groupOpt;
    fzShape[1] = coutOpt / FRACTAL_Z_N0;
    fzShape[2] = FRACTAL_Z_N0;
    fzShape[3] = c0;
    weightDesc.SetShape(Shape(fzShape));

    return true;
}

bool Conv2DPostCubeToExtendConv2DFusionPass::InsertWeightReFormatOp(const GraphPtr& graph, GNode& extendConv2DNode,
                                                                    int64_t groups)
{
    auto weightPair = extendConv2DNode.GetInDataNodesAndPortIndexs(INPUT_FILTER_INDEX);
    FUSION_PASS_CHECK(weightPair.first == nullptr, OP_LOGE(convDescInfo.nodeNameStr, "Get weight producer failed."),
                      return false);
    GNode weightNode = *weightPair.first;
    int32_t weightPort = weightPair.second;

    AscendString weightType;
    FUSION_PASS_CHECK(weightNode.GetType(weightType) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Get weight node type failed."), return false);
    if (weightType == REFORMAT_OP) {
        OP_LOGD(convDescInfo.nodeNameStr, "Weight has already been reformatted, no need to insert again.");
        return true;
    }

    TensorDesc reformatInDesc;
    FUSION_PASS_CHECK(weightNode.GetOutputDesc(weightPort, reformatInDesc) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Get weight output desc failed."), return false);
    TensorDesc reformatOutDesc = reformatInDesc;
    FUSION_PASS_CHECK_NOLOG(!SetWeightFractalZDesc(reformatInDesc, groups), return false);
    reformatInDesc.SetFormat(static_cast<Format>(
        ge::GetFormatFromSub(static_cast<int32_t>(FORMAT_FRACTAL_Z), static_cast<int32_t>(groups))));
    FUSION_PASS_CHECK_NOLOG(!SetWeightFractalZDesc(reformatOutDesc, groups), return false);

    std::string reformatName = convDescInfo.nodeNameStr + "_const_fold_reformat";
    GNode reformatNode = es::CompliantNodeBuilder(graph.get())
                             .OpType(REFORMAT_OP.GetString())
                             .Name(reformatName.c_str())
                             .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                             .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                             .Build();

    FUSION_PASS_CHECK(reformatNode.UpdateInputDesc(INPUT_INDEX_0, reformatInDesc) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Update reformat input desc failed."), return false);
    FUSION_PASS_CHECK(reformatNode.UpdateOutputDesc(OUTPUT_INDEX, reformatOutDesc) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Update reformat output desc failed."), return false);
    FUSION_PASS_CHECK(reformatNode.SetAttr(GROUPS, groups) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Set groups for reformat node failed."), return false);

    FUSION_PASS_CHECK(graph->RemoveEdge(weightNode, weightPort, extendConv2DNode, INPUT_FILTER_INDEX) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Remove edge between weight node and extendconv2d failed."),
                      return false);
    FUSION_PASS_CHECK(graph->AddDataEdge(weightNode, weightPort, reformatNode, INPUT_INDEX_0) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Add edge between weight node and reformat node failed."),
                      return false);
    FUSION_PASS_CHECK(
        graph->AddDataEdge(reformatNode, OUTPUT_INDEX, extendConv2DNode, INPUT_FILTER_INDEX) != GRAPH_SUCCESS,
        OP_LOGE(convDescInfo.nodeNameStr, "Add edge between reformat node and extendconv2d failed."), return false);
    FUSION_PASS_CHECK(extendConv2DNode.UpdateInputDesc(INPUT_FILTER_INDEX, reformatOutDesc) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Update extendconv2d weight input desc failed."), return false);

    OP_LOGI(convDescInfo.nodeNameStr,
            "Insert ReFormat node between weight node and ExtendConv2D, physical NCHW/NHWC to FRACTAL_Z "
            "conversion is delegated to ReFormat.");

    return true;
}

bool Conv2DPostCubeToExtendConv2DFusionPass::InsertA16W8WeightRearrange(const GraphPtr& graph, GNode& extendConv2DNode)
{
    if (convDescInfo.fmapDtype == DT_INT8 || convDescInfo.filterDtype != DT_INT8) {
        OP_LOGD(convDescInfo.nodeNameStr, "No need to insert a16w8 weight rearrange op.");
        return true;
    }

    auto weightPreNode = extendConv2DNode.GetInDataNodesAndPortIndexs(INPUT_FILTER_INDEX).first;
    FUSION_PASS_CHECK(weightPreNode == nullptr,
                      OP_LOGE(convDescInfo.nodeNameStr, "Get weight producer failed before a16w8 rearrange insert."),
                      return false);
    AscendString weightPreType;
    FUSION_PASS_CHECK(weightPreNode->GetType(weightPreType) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Get weight producer type failed."), return false);
    if (weightPreType == REARRANGE_A16W8_WEIGHT_FZ_OP) {
        OP_LOGD(convDescInfo.nodeNameStr, "Weight has already been rearranged, no need to insert again.");
        return true;
    }

    int64_t groups = 1;
    (void)extendConv2DNode.GetAttr(GROUPS, groups);

    if (ConvFusionUtilsPass::IsFuseSoc()) {
        FUSION_PASS_CHECK_NOLOG(!InsertWeightReFormatOp(graph, extendConv2DNode, groups), return false);
    }

    TensorDesc weightDesc;
    FUSION_PASS_CHECK(extendConv2DNode.GetInputDesc(INPUT_FILTER_INDEX, weightDesc) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Get weight desc failed."), return false);

    std::string rearrangeName = convDescInfo.nodeNameStr + "_rearrange_a16w8_weight";
    GNode rearrangeNode = es::CompliantNodeBuilder(graph.get())
                              .OpType(REARRANGE_A16W8_WEIGHT_FZ_OP.GetString())
                              .Name(rearrangeName.c_str())
                              .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                              .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                              .Build();

    TensorDesc rearrangeInDesc = weightDesc;
    FUSION_PASS_CHECK(rearrangeNode.UpdateInputDesc(INPUT_INDEX_0, rearrangeInDesc) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Update rearrange input desc failed."), return false);

    TensorDesc rearrangeOutDesc = weightDesc;
    rearrangeOutDesc.SetDataType(DT_INT8);
    FUSION_PASS_CHECK(rearrangeNode.UpdateOutputDesc(OUTPUT_INDEX, rearrangeOutDesc) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Update rearrange output desc failed."), return false);

    FUSION_PASS_CHECK(rearrangeNode.SetAttr(GROUPS, groups) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Set groups for rearrange node failed."), return false);

    auto weightPair = extendConv2DNode.GetInDataNodesAndPortIndexs(INPUT_FILTER_INDEX);
    FUSION_PASS_CHECK(weightPair.first == nullptr,
                      OP_LOGE(convDescInfo.nodeNameStr, "Get weight producer failed before rewiring weight edge."),
                      return false);
    auto weightProducer = weightPair.first;
    int32_t weightPort = weightPair.second;

    FUSION_PASS_CHECK(
        graph->RemoveEdge(*weightProducer, weightPort, extendConv2DNode, INPUT_FILTER_INDEX) != GRAPH_SUCCESS,
        OP_LOGE(convDescInfo.nodeNameStr, "Remove old weight edge failed."), return false);
    FUSION_PASS_CHECK(graph->AddDataEdge(*weightProducer, weightPort, rearrangeNode, INPUT_INDEX_0) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Add weight->rearrange edge failed."), return false);
    FUSION_PASS_CHECK(
        graph->AddDataEdge(rearrangeNode, OUTPUT_INDEX, extendConv2DNode, INPUT_FILTER_INDEX) != GRAPH_SUCCESS,
        OP_LOGE(convDescInfo.nodeNameStr, "Add rearrange->extendconv2d edge failed."), return false);

    FUSION_PASS_CHECK(extendConv2DNode.UpdateInputDesc(INPUT_FILTER_INDEX, rearrangeOutDesc) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Update weight input desc failed."), return false);

    OP_LOGD(convDescInfo.nodeNameStr, "Insert a16w8 weight rearrange node success.");
    return true;
}

using Conv2DFixPipeToExtendConv2DFusionPass = Conv2DPostCubeToExtendConv2DFusionPass;
#if GE_COMPILER_VERSION_NUM >= 90100000U
REG_FUSION_PASS(Conv2DFixPipeToExtendConv2DFusionPass).Stage(CustomPassStage::kCompatibleInherited);
#endif
} // namespace Ops
