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
 * \file extend_conv2d_to_fused_extend_conv2d_fusion_pass.cpp
 * \brief conv2dv2 / extendconv2d + [sigmoid + mul] + add(addend) + [relu] + [ascendquant] --> FusedExtendConv2D v2.
 *
 * The match logic and the 5162 small-kernel eligibility guards are adapted from the research branch port of the
 * legacy canndev pass. The rewrite targets the v2 FusedExtendConv2D prototype: fixed scale_deq / scale_req /
 * offset_req roles, a single act_type (none / silu) and Add-family fuse_type values. Only an ordinary single-input
 * Relu is supported; weighted Relu variants and legacy head relu weights are not fused, so relu_weight / relu_value
 * (inputs 4 / 5) stay empty. Tail AscendQuant keeps float scalar attrs; the pass materializes them as DT_FLOAT [1]
 * const tensor inputs scale_req / offset_req. The pass is registered through REG_FUSION_PASS at the compatible
 * inherited stage.
 */
#include "extend_conv2d_to_fused_extend_conv2d_fusion_pass.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "arch_utils.h"
#include "conv/common/op_graph/fusion_pass/conv_fusion_utils_pass.h"
#include "es_nn_ops.h"
#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "graph/operator_factory.h"
#include "version/ge-compiler_version.h"

namespace Ops {
using namespace NN;
using namespace Conv;
using namespace ConvFusionUtils;
using namespace ExtendConv2DToFusedExtendConv2D_Fusion;
using namespace ge;
using namespace fusion;

namespace {
constexpr size_t PAD_TOP_IDX = 0;
constexpr size_t PAD_BOTTOM_IDX = 1;
constexpr size_t PAD_LEFT_IDX = 2;
constexpr size_t PAD_RIGHT_IDX = 3;
constexpr size_t NHWC_H_IDX = 1;
constexpr size_t NHWC_W_IDX = 2;
constexpr size_t NCHW_H_IDX = 2;
constexpr size_t NCHW_W_IDX = 3;
constexpr size_t HWCN_H_IDX = 0;
constexpr size_t HWCN_W_IDX = 1;
constexpr int64_t PAD_MODE_DIV_FACTOR = 2;
// The cut-k template only covers the scene where fmap and weight share the same k0 in the first stage, a large
// kernel with mixed fmap / weight dtype still goes the legacy way and is not fused on the graph side.
constexpr int64_t LARGE_KERNEL_KHKW_LIMIT = 32;
constexpr int64_t TAIL_PARAM_CONST_DIM = 1;

bool IsSmallKernelDtypePairSupported(const ge::DataType xDtype, const ge::DataType weightDtype)
{
    const bool fp16Input = xDtype == ge::DT_FLOAT16 && (weightDtype == ge::DT_FLOAT16 || weightDtype == ge::DT_INT8);
    const bool int8Input = xDtype == ge::DT_INT8 && weightDtype == ge::DT_INT8;
    return fp16Input || int8Input;
}

bool IsFloatDtype(const ge::DataType dtype) { return dtype == ge::DT_FLOAT16 || dtype == ge::DT_FLOAT; }

bool NodeIsType(const ge::GNodePtr& node, const ge::AscendString& type)
{
    if (node == nullptr) {
        return false;
    }
    ge::AscendString nodeType;
    return node->GetType(nodeType) == ge::GRAPH_SUCCESS && nodeType == type;
}

// GE neighbor traversal may return a fresh GNodePtr wrapper for the same logical node on every call. Never compare
// wrapper addresses to identify a node; the node name is unique within one graph and remains stable across wrappers.
bool SameGNode(const ge::GNodePtr& lhs, const ge::GNodePtr& rhs)
{
    if (lhs == nullptr || rhs == nullptr) {
        return lhs == rhs;
    }
    if (lhs.get() == rhs.get()) {
        return true;
    }
    ge::AscendString lhsName;
    ge::AscendString rhsName;
    if (lhs->GetName(lhsName) != ge::GRAPH_SUCCESS || rhs->GetName(rhsName) != ge::GRAPH_SUCCESS) {
        return false;
    }
    return lhsName == rhsName;
}

// A plain Relu carrying additional connected inputs is a weighted Relu and is not supported by this pass.
bool HasConnectedInputBeyondX(const ge::GNodePtr& node)
{
    if (node == nullptr) {
        return false;
    }
    for (size_t idx = 1; idx < node->GetInputsSize(); ++idx) {
        if (node->GetInDataNodesAndPortIndexs(static_cast<int32_t>(idx)).first != nullptr) {
            return true;
        }
    }
    return false;
}

// Only the ordinary "Relu" op is supported. Weighted / parameterized Relu variants (PRelu with a weight input,
// LeakyRelu with a slope, Relu6 / ReluV2, or a Relu node carrying extra weight / value inputs) are rejected.
bool IsUnsupportedReluVariant(const ge::GNodePtr& node)
{
    if (node == nullptr) {
        return false;
    }
    ge::AscendString nodeType;
    if (node->GetType(nodeType) != ge::GRAPH_SUCCESS || nodeType.GetString() == nullptr) {
        return false;
    }
    const std::string typeText = nodeType.GetString();
    if (typeText == OP_TYPE_RELU.GetString()) {
        return HasConnectedInputBeyondX(node);
    }
    return typeText.find("Relu") != std::string::npos || typeText.find("ReLU") != std::string::npos;
}

bool ReadStringAttr(const ge::GNode& node, const ge::AscendString& key, std::string& value)
{
    ge::AscendString attrValue;
    if (node.GetAttr(key, attrValue) != ge::GRAPH_SUCCESS) {
        return false;
    }
    const char* text = attrValue.GetString();
    if (text == nullptr) {
        return false;
    }
    value = text;
    return true;
}

// Read the original metadata of the edge feeding node[inputIdx]. Prefer the producer output descriptor so metadata
// carried by the original input (for example the packed deq_scale const / data tensor) is not replaced by a possibly
// normalized or incomplete consumer-side descriptor. Fall back to the consumer input descriptor when the peer or its
// output descriptor is unavailable.
bool GetOriginalInputDesc(const ge::GNode& node, const int32_t inputIdx, ge::TensorDesc& desc,
                          const bool allowSparseExtendSlot = false)
{
    // Only an ExtendConv2D head can carry a connected legacy input at a sparse slot beyond GetInputsSize() (for
    // example scale0 at 4 or relu_weight0 at 5). Conv2DV2 must never probe those descriptors: a non-quant head
    // has at most four inputs and the runtime rejects GetInputDesc(4/5) on it.
    if (inputIdx < 0) {
        return false;
    }
    if (static_cast<size_t>(inputIdx) >= node.GetInputsSize()) {
        if (!allowSparseExtendSlot) {
            return false;
        }
        ge::TensorDesc registeredDesc;
        if (node.GetInputDesc(inputIdx, registeredDesc) != ge::GRAPH_SUCCESS) {
            return false;
        }
    }
    const auto producer = node.GetInDataNodesAndPortIndexs(inputIdx);
    if (producer.first != nullptr) {
        ge::TensorDesc producerDesc;
        if (producer.first->GetOutputDesc(static_cast<uint32_t>(producer.second), producerDesc) == ge::GRAPH_SUCCESS) {
            desc = producerDesc;
            return true;
        }
    }
    return node.GetInputDesc(static_cast<uint32_t>(inputIdx), desc) == ge::GRAPH_SUCCESS;
}

ge::TensorDesc MakeTailParamConstDesc()
{
    ge::TensorDesc desc;
    const std::vector<int64_t> scalarDims = {TAIL_PARAM_CONST_DIM};
    const ge::Shape scalarShape(scalarDims);
    desc.SetDataType(ge::DT_FLOAT);
    desc.SetFormat(ge::FORMAT_ND);
    desc.SetShape(scalarShape);
    desc.SetOriginFormat(ge::FORMAT_ND);
    desc.SetOriginShape(scalarShape);
    return desc;
}

bool CheckAddOperand(const ge::GNodePtr& tailNode, const ge::GNodePtr& operandNode, const int32_t operandPort,
                     const std::string& nodeName)
{
    // The operand only has to be float: on an ONNX graph both sides are usually still fp32 when the fusion pass
    // runs, the SoC dtype inference turns them into fp16 after fusion. Non-float (int32 e.g.) is not supported.
    ge::TensorDesc srcDesc;
    ge::TensorDesc operandDesc;
    FUSION_PASS_CHECK(
        tailNode == nullptr ||
            tailNode->GetOutputDesc(static_cast<uint32_t>(CONV_OUTPUT_Y0), srcDesc) != ge::GRAPH_SUCCESS ||
            operandNode == nullptr ||
            operandNode->GetOutputDesc(static_cast<uint32_t>(operandPort), operandDesc) != ge::GRAPH_SUCCESS,
        OP_LOGD(nodeName, "Get Add source/operand output desc failed, no fusion."), return false);
    FUSION_PASS_CHECK(!IsFloatDtype(srcDesc.GetDataType()),
                      OP_LOGD(nodeName, "Add source output dtype is not fp16/fp32, no fusion."), return false);
    FUSION_PASS_CHECK(!IsFloatDtype(operandDesc.GetDataType()),
                      OP_LOGD(nodeName, "Add operand dtype is not fp16/fp32, no fusion."), return false);
    FUSION_PASS_CHECK(operandDesc.GetShape().GetDims() != srcDesc.GetShape().GetDims(),
                      OP_LOGD(nodeName, "Add operand shape differs from conv output, no fusion."), return false);
    return true;
}

bool HasPeerOut(const ge::GNodePtr& node, const int32_t idx)
{
    if (node == nullptr || idx < 0 || static_cast<size_t>(idx) >= node->GetInputsSize()) {
        return false;
    }
    return node->GetInDataNodesAndPortIndexs(idx).first != nullptr;
}

// H/W axis indices of a 4D tensor. The origin desc describes the logical layout (NCHW / NHWC even under a fractal
// storage format); storage shape / format is used when the origin desc is not set.
bool GetTensorHwIndices(const ge::TensorDesc& desc, const bool isFilter, size_t& hIdx, size_t& wIdx)
{
    ge::Format format = desc.GetOriginFormat();
    if (desc.GetOriginShape().GetDims().size() != TENSOR_DIM_NUM_4D) {
        if (desc.GetShape().GetDims().size() != TENSOR_DIM_NUM_4D) {
            return false;
        }
        format = desc.GetFormat();
    }
    if (format == ge::FORMAT_NCHW) {
        hIdx = NCHW_H_IDX;
        wIdx = NCHW_W_IDX;
    } else if (format == ge::FORMAT_NHWC) {
        hIdx = NHWC_H_IDX;
        wIdx = NHWC_W_IDX;
    } else if (isFilter && format == ge::FORMAT_HWCN) {
        hIdx = HWCN_H_IDX;
        wIdx = HWCN_W_IDX;
    } else {
        return false;
    }
    return true;
}

// H / W of a 4D tensor: taken from the origin desc (the logical shape is still NCHW / NHWC under a fractal storage
// format), the storage shape / format is used when the origin desc is not set. False when it can not be decided.
bool GetTensorHw(const ge::TensorDesc& desc, const bool isFilter, int64_t& h, int64_t& w)
{
    std::vector<int64_t> dims = desc.GetOriginShape().GetDims();
    if (dims.size() != TENSOR_DIM_NUM_4D) {
        dims = desc.GetShape().GetDims();
    }
    if (dims.size() != TENSOR_DIM_NUM_4D) {
        return false;
    }
    size_t hIdx = 0;
    size_t wIdx = 0;
    if (!GetTensorHwIndices(desc, isFilter, hIdx, wIdx)) {
        return false;
    }
    h = dims[hIdx];
    w = dims[wIdx];
    return true;
}

bool GetSamePad(const ge::GNodePtr& convNode, const ge::TensorDesc& xDesc, const std::string& nodeName,
                const std::string& padMode, const int64_t kh, const int64_t kw, int64_t& padTop, int64_t& padBottom,
                int64_t& padLeft, int64_t& padRight)
{
    std::vector<int64_t> strides;
    std::vector<int64_t> dilations;
    int64_t hin = 0;
    int64_t win = 0;
    size_t hIdx = 0;
    size_t wIdx = 0;
    FUSION_PASS_CHECK(convNode == nullptr || !GetTensorHwIndices(xDesc, false, hIdx, wIdx) ||
                          convNode->GetAttr(ATTR_STRIDES, strides) != ge::GRAPH_SUCCESS || strides.size() <= wIdx ||
                          convNode->GetAttr(ATTR_DILATIONS, dilations) != ge::GRAPH_SUCCESS ||
                          dilations.size() <= wIdx || !GetTensorHw(xDesc, false, hin, win),
                      OP_LOGD(nodeName, "Fmap H/W or strides/dilations is unknown, treat as pad not smaller."),
                      return false);
    const int64_t strideH = strides[hIdx];
    const int64_t strideW = strides[wIdx];
    const int64_t dilationH = dilations[hIdx];
    const int64_t dilationW = dilations[wIdx];
    FUSION_PASS_CHECK(strideH <= 0 || strideW <= 0 || dilationH <= 0 || dilationW <= 0,
                      OP_LOGD(nodeName, "Strides or dilations is invalid, treat as pad not smaller."), return false);
    int64_t padH = (hin + strideH - 1) / strideH * strideH - strideH + dilationH * (kh - 1) - hin + 1;
    int64_t padW = (win + strideW - 1) / strideW * strideW - strideW + dilationW * (kw - 1) - win + 1;
    if (padMode == PAD_MODE_SAME) {
        padH = std::max(padH, static_cast<int64_t>(0));
        padW = std::max(padW, static_cast<int64_t>(0));
    }
    if (padMode != PAD_MODE_SAME && padMode != PAD_MODE_SAME_UPPER) {
        return false;
    }
    // SAME / SAME_UPPER: split the padding with the extra row/column placed at the bottom/right.
    padBottom = (padH + PAD_MODE_DIV_FACTOR - 1) / PAD_MODE_DIV_FACTOR;
    padTop = padH - padBottom;
    padRight = (padW + PAD_MODE_DIV_FACTOR - 1) / PAD_MODE_DIV_FACTOR;
    padLeft = padW - padRight;
    return true;
}
} // namespace

void ExtendConv2DToFusedExtendConv2DFusionPass::InitMember()
{
    convNode_ = nullptr;
    headIsExtendConv2D_ = false;
    headHasSilu_ = false;
    xDesc_ = ge::TensorDesc();
    filterDesc_ = ge::TensorDesc();
    addNode_ = nullptr;
    reluNode_ = nullptr;
    addOperandNode_ = nullptr;
    addOperandPort_ = -1;
    addOperandAddPort_ = -1;
    fp16TailNode_ = nullptr;
    hasQuant_ = false;
    quantNode_ = nullptr;
    tailQuantScale_ = 1.0f;
    tailQuantOffset_ = 0.0f;
    dualOutput_ = false;
    fuseType_ = FUSED_TYPE_NONE;
}

bool ExtendConv2DToFusedExtendConv2DFusionPass::MeetRequirements(const ge::GNode& convNode)
{
    convNode_ = std::make_shared<ge::GNode>(convNode);
    FUSION_PASS_CHECK(!ops::CheckNpuArch(FUSION_NAME, DAV_5162_ARCHS),
                      OP_LOGD(convDescInfo.nodeNameStr, "Current soc is not Ascend 5162, no fusion."), return false);
    OP_LOGD(convDescInfo.nodeNameStr, "Begin to do ExtendConv2DToFusedExtendConv2DFusionPass.");
    return true;
}

std::set<AscendString> ExtendConv2DToFusedExtendConv2DFusionPass::GetNodeTypes() const
{
    return {OP_TYPE_CONV2DV2, OP_TYPE_EXTENDCONV2D};
}

bool ExtendConv2DToFusedExtendConv2DFusionPass::HasNodeInput(const ge::GNodePtr& node, const int32_t idx) const
{
    return HasPeerOut(node, idx);
}

bool ExtendConv2DToFusedExtendConv2DFusionPass::HasConvInput(const int32_t idx) const
{
    if (convNode_ == nullptr || idx < 0) {
        return false;
    }
    if (static_cast<size_t>(idx) >= convNode_->GetInputsSize()) {
        // A non-quant Conv2DV2 only has its dense inputs (GetInputsSize() <= 4); input 4/5 do not exist and must
        // not be probed through GetInputDesc. Only ExtendConv2D keeps legacy optional inputs in sparse slots.
        if (!headIsExtendConv2D_) {
            return false;
        }
        ge::TensorDesc legacyDesc;
        if (convNode_->GetInputDesc(idx, legacyDesc) != ge::GRAPH_SUCCESS) {
            return false;
        }
    }
    return convNode_->GetInDataNodesAndPortIndexs(idx).first != nullptr;
}

bool ExtendConv2DToFusedExtendConv2DFusionPass::IsFusedOpAvailable() const
{
    ge::Operator fusedOp = ge::OperatorFactory::CreateOperator(
        (convDescInfo.nodeNameStr + "_FusedExtendConv2D").c_str(), OP_TYPE_FUSED_EXTEND_CONV2D.GetString());
    return !fusedOp.IsEmpty();
}

Status ExtendConv2DToFusedExtendConv2DFusionPass::ConvFusionPreImpl(GraphPtr& graph, GNode& convNode,
                                                                    CustomPassContext& passContext)
{
    (void)graph;
    (void)passContext;
    FUSION_PASS_CHECK(convNode_ == nullptr, OP_LOGD(convDescInfo.nodeNameStr, "Conv node is nullptr, no fusion."),
                      return CONV_NOT_CHANGED);
    (void)convNode;
    FUSION_PASS_CHECK_NOLOG(!CheckHeadNode(), return CONV_NOT_CHANGED);
    FUSION_PASS_CHECK_NOLOG(!IsSmallKernelSceneSupported(), return CONV_NOT_CHANGED);
    FUSION_PASS_CHECK_NOLOG(!LocateUbTail(), return CONV_NOT_CHANGED);
    // The FP16 non-quantized form (no Conv dequant scale_deq and no tail AscendQuant requantization) is not
    // supported by FusedExtendConv2D yet. Keep the original Conv/Add/Relu graph instead of fusing a scene that
    // cannot be tiled or executed. Quantized FP16 tails and INT8 heads carrying scale_deq remain eligible.
    FUSION_PASS_CHECK(
        !hasQuant_ && !HasConvInput(CONV_INPUT_SCALE0),
        OP_LOGD(convDescInfo.nodeNameStr,
                "Neither head scale_deq nor tail AscendQuant is present; non-quantized scene is not fused."),
        return CONV_NOT_CHANGED);
    FUSION_PASS_CHECK(!IsFusedOpAvailable(),
                      OP_LOGW(convDescInfo.nodeNameStr, "reject: FusedExtendConv2D is not registered in the op store "
                                                        "(operator package not installed?), skip fusion."),
                      return CONV_NOT_CHANGED);
    return SUCCESS;
}

Status ExtendConv2DToFusedExtendConv2DFusionPass::Run(GraphPtr& graph, CustomPassContext& passContext)
{
    const Status status = ConvFusionBasePass::Run(graph, passContext);
    // ConvFusionBasePass::Run uses CONV_NOT_CHANGED internally while iterating candidates. The framework stage only
    // treats GRAPH_NOT_CHANGED as a successful no-op; leaking the internal sentinel is reported as a pass failure.
    return status == CONV_NOT_CHANGED ? GRAPH_NOT_CHANGED : status;
}

bool ExtendConv2DToFusedExtendConv2DFusionPass::ConvFusionReplaceImpl(GraphPtr& graph, GNode& convNode,
                                                                      CustomPassContext& passContext)
{
    (void)graph;
    return DefaultConvFusionReplaceImpl(convNode, passContext);
}

// Read the io desc of the legacy head and reject layouts that the v2 FusedExtendConv2D can not take over.
// ExtendConv2D keeps its old input layout (scale0 at 4, relu_weight0 at 5, clip_value0 at 6, scale1 at 7,
// relu_weight1 at 8, clip_value1 at 9). Only the Conv deq scale (INT64 packed) is carried over to the new fixed
// input slot 6. Legacy relu_weight0 / clip_value0 are not mapped (this version only supports ordinary Relu), and
// all other legacy fixpipe parameters have no v2 slot: a head carrying any of them is ineligible.
bool ExtendConv2DToFusedExtendConv2DFusionPass::CheckHeadNode()
{
    FUSION_PASS_CHECK(convNode_ == nullptr || convNode_->GetInputsSize() <= static_cast<size_t>(CONV_INPUT_FILTER) ||
                          convNode_->GetOutputsSize() == 0,
                      OP_LOGD(convDescInfo.nodeNameStr, "Conv io size is invalid, no fusion."), return false);
    FUSION_PASS_CHECK(
        convNode_->GetInputDesc(static_cast<uint32_t>(CONV_INPUT_X), xDesc_) != ge::GRAPH_SUCCESS ||
            convNode_->GetInputDesc(static_cast<uint32_t>(CONV_INPUT_FILTER), filterDesc_) != ge::GRAPH_SUCCESS,
        OP_LOGD(convDescInfo.nodeNameStr, "Get conv x/filter desc failed, no fusion."), return false);

    headIsExtendConv2D_ = NodeIsType(convNode_, OP_TYPE_EXTENDCONV2D);
    // offset_w of either head has no slot on the v2 prototype.
    FUSION_PASS_CHECK(HasConvInput(CONV_INPUT_OFFSET_W),
                      OP_LOGD(convDescInfo.nodeNameStr, "Head carries offset_w, no fusion."), return false);

    if (!headIsExtendConv2D_) {
        return true;
    }

    bool isDual = false;
    (void)convNode_->GetAttr(ATTR_DUAL_OUTPUT, isDual);
    // ExtendConv2D on 5162 is single-output only. FusedExtendConv2D dual output is derived from two consumers of
    // the single head output (fp16 branch + AscendQuant branch), never from ExtendConv2D dual_output.
    FUSION_PASS_CHECK(isDual, OP_LOGD(convDescInfo.nodeNameStr, "ExtendConv2D is already dual output, skip."),
                      return false);
    FUSION_PASS_CHECK(convNode_->GetOutputsSize() > static_cast<size_t>(CONV_OUTPUT_Y1) &&
                          !convNode_->GetOutDataNodesAndPortIndexs(CONV_OUTPUT_Y1).empty(),
                      OP_LOGD(convDescInfo.nodeNameStr, "ExtendConv2D y1 has consumer, skip."), return false);
    // scale1 / relu_weight1 / clip_value1 (the second fixpipe output parameters) have no v2 slot.
    for (const int32_t idx : {CONV_INPUT_SCALE1, CONV_INPUT_RELU_WEIGHT1, CONV_INPUT_CLIP_VALUE1}) {
        FUSION_PASS_CHECK(HasConvInput(idx),
                          OP_LOGD(convDescInfo.nodeNameStr,
                                  "ExtendConv2D carries second-output fixpipe parameter at input %d, skip.", idx),
                          return false);
    }
    // The pass currently only supports ordinary Relu. Legacy relu_weight0 (5) / clip_value0 (6) are not mapped to
    // the v2 relu_weight (4) / relu_value (5) inputs, so a head carrying them is not fused.
    for (const int32_t idx : {CONV_INPUT_RELU_WEIGHT0, CONV_INPUT_CLIP_VALUE0}) {
        FUSION_PASS_CHECK(HasConvInput(idx),
                          OP_LOGD(convDescInfo.nodeNameStr,
                                  "ExtendConv2D carries legacy relu weight / clip parameter at input %d, skip.", idx),
                          return false);
    }

    // scale_deq is fixed to the Conv packed vector-quant parameter (INT64 / UINT64, see the Extend / Fused protos).
    if (HasConvInput(CONV_INPUT_SCALE0)) {
        ge::TensorDesc scaleDesc;
        FUSION_PASS_CHECK(
            !GetOriginalInputDesc(*convNode_, CONV_INPUT_SCALE0, scaleDesc, headIsExtendConv2D_) ||
                (scaleDesc.GetDataType() != ge::DT_INT64 && scaleDesc.GetDataType() != ge::DT_UINT64),
            OP_LOGD(convDescInfo.nodeNameStr, "ExtendConv2D scale0 is not INT64/UINT64 packed scale_deq, skip."),
            return false);
    }

    // Legacy ExtendConv2D calls x * sigmoid(x) "swish"; the new prototype names the shared activation "silu".
    std::string actType0 = ACT_TYPE_NONE;
    (void)ReadStringAttr(*convNode_, ATTR_ACT_TYPE, actType0);
    FUSION_PASS_CHECK(
        actType0 != ACT_TYPE_NONE && actType0 != HEAD_ACT_TYPE_SILU,
        OP_LOGD(convDescInfo.nodeNameStr, "ExtendConv2D act_type %s is not supported, skip.", actType0.c_str()),
        return false);
    headHasSilu_ = (actType0 == HEAD_ACT_TYPE_SILU);
    for (const ge::AscendString& reluAttr : {ATTR_ENABLE_RELU0, ATTR_ENABLE_RELU1}) {
        bool enableRelu = false;
        (void)convNode_->GetAttr(reluAttr, enableRelu);
        FUSION_PASS_CHECK(enableRelu,
                          OP_LOGD(convDescInfo.nodeNameStr, "ExtendConv2D enables %s, skip.", reluAttr.GetString()),
                          return false);
    }
    return true;
}

// Scenes not covered by the 5162 small template (the host falls back to the legacy template): group conv, large
// kernel with mixed fmap / weight dtype, pad not smaller than kernel, or a kernel size that can not be decided.
bool ExtendConv2DToFusedExtendConv2DFusionPass::IsSmallKernelSceneSupported() const
{
    int64_t groups = 1;
    FUSION_PASS_CHECK(convNode_ == nullptr || convNode_->GetAttr(ATTR_GROUPS, groups) != ge::GRAPH_SUCCESS,
                      OP_LOGD(convDescInfo.nodeNameStr, "Get groups failed, treat as unsupported scene."),
                      return false);
    FUSION_PASS_CHECK(groups > 1,
                      OP_LOGD(convDescInfo.nodeNameStr, "Groups %ld is not supported by small kernel.", groups),
                      return false);

    FUSION_PASS_CHECK(!IsSmallKernelDtypePairSupported(xDesc_.GetDataType(), filterDesc_.GetDataType()),
                      OP_LOGD(convDescInfo.nodeNameStr, "Fmap/weight dtype pair is not supported by small kernel."),
                      return false);
    const ge::Format weightFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(filterDesc_.GetFormat()));
    FUSION_PASS_CHECK(
        weightFormat != ge::FORMAT_FRACTAL_Z,
        OP_LOGD(convDescInfo.nodeNameStr, "Weight format is not FRACTAL_Z, not supported by small kernel."),
        return false);

    int64_t kh = 0;
    int64_t kw = 0;
    FUSION_PASS_CHECK(!GetTensorHw(filterDesc_, true, kh, kw),
                      OP_LOGD(convDescInfo.nodeNameStr, "Filter H/W is unknown, treat as unsupported scene."),
                      return false);
    const int64_t khkw = kh * kw;
    FUSION_PASS_CHECK(khkw > LARGE_KERNEL_KHKW_LIMIT && xDesc_.GetDataType() != filterDesc_.GetDataType(),
                      OP_LOGD(convDescInfo.nodeNameStr, "Large kernel with mixed fmap/weight dtype is not supported."),
                      return false);

    // A kernel that needs the cut-k template is not fused: the UB fusion of the cut-k template is not verified, and
    // the host does not route the full-fmap / part-weight scene of it to the cut-k template.
    const int64_t khkwLimit = (filterDesc_.GetDataType() == ge::DT_INT8) ? KERNEL_SPLIT_KHKW_LIMIT_INT8 :
                                                                           KERNEL_SPLIT_KHKW_LIMIT_FP16;
    FUSION_PASS_CHECK(
        khkw > khkwLimit,
        OP_LOGD(convDescInfo.nodeNameStr, "Kernel [%ld, %ld] needs the cut-k template, no fusion.", kh, kw),
        return false);

    FUSION_PASS_CHECK(
        IsPadNotSmallerThanKernel(kh, kw),
        OP_LOGD(convDescInfo.nodeNameStr, "Pad is not smaller than kernel [%ld, %ld], not supported.", kh, kw),
        return false);
    return true;
}

// SPECIFIC takes the pads attr; SAME / SAME_UPPER convert by the same formula as the host GetOriPadFromPadMode;
// VALID uses zero padding. SAME_LOWER and unknown modes are not supported by FusedExtendConv2D fusion and are
// rejected as "pad not smaller" so the graph keeps the original ops.
bool ExtendConv2DToFusedExtendConv2DFusionPass::IsPadNotSmallerThanKernel(const int64_t kh, const int64_t kw) const
{
    std::string padMode = PAD_MODE_SPECIFIC;
    (void)ReadStringAttr(*convNode_, ATTR_PAD_MODE, padMode);
    if (padMode == PAD_MODE_VALID) {
        return false;
    }

    int64_t padTop = 0;
    int64_t padBottom = 0;
    int64_t padLeft = 0;
    int64_t padRight = 0;
    if (padMode == PAD_MODE_SPECIFIC) {
        std::vector<int64_t> pads;
        FUSION_PASS_CHECK(convNode_->GetAttr(ATTR_PADS, pads) != ge::GRAPH_SUCCESS || pads.size() < PAD_LIST_SIZE,
                          OP_LOGD(convDescInfo.nodeNameStr, "Pads is unknown, treat as pad not smaller."), return true);
        padTop = pads[PAD_TOP_IDX];
        padBottom = pads[PAD_BOTTOM_IDX];
        padLeft = pads[PAD_LEFT_IDX];
        padRight = pads[PAD_RIGHT_IDX];
    } else if (padMode == PAD_MODE_SAME || padMode == PAD_MODE_SAME_UPPER) {
        if (!GetSamePad(convNode_, xDesc_, convDescInfo.nodeNameStr, padMode, kh, kw, padTop, padBottom, padLeft,
                        padRight)) {
            return true;
        }
    } else {
        OP_LOGD(convDescInfo.nodeNameStr,
                "pad_mode %s is not supported for FusedExtendConv2D fusion, treat as pad not smaller.",
                padMode.c_str());
        return true;
    }
    return padTop >= kh || padBottom >= kh || padLeft >= kw || padRight >= kw;
}

// Optional Add (the source goes to Add alone, the other input is the operand) followed by an optional Relu (y is
// then the add (+relu) result, so Add must have Relu as its only consumer). An Add that is not the sole consumer is
// ambiguous and rejected rather than treated as a quant-only tail.
bool ExtendConv2DToFusedExtendConv2DFusionPass::LocateAddAndRelu(const ge::GNodePtr& tailNode)
{
    const auto tailConsumers = tailNode->GetOutDataNodesAndPortIndexs(CONV_OUTPUT_Y0);
    if (tailConsumers.size() != 1 || tailConsumers.at(0).first == nullptr ||
        !NodeIsType(tailConsumers.at(0).first, OP_TYPE_ADD)) {
        for (const auto& tailConsumer : tailConsumers) {
            FUSION_PASS_CHECK(
                tailConsumer.first != nullptr && NodeIsType(tailConsumer.first, OP_TYPE_ADD),
                OP_LOGD(convDescInfo.nodeNameStr, "Head feeds an Add together with other consumers, skip."),
                return false);
        }
        return true;
    }
    addNode_ = tailConsumers.at(0).first;
    const int32_t tailPort = tailConsumers.at(0).second;
    int32_t operandCount = 0;
    for (int32_t port = 0; port < ADD_INPUT_NUM; ++port) {
        const auto peerOut = addNode_->GetInDataNodesAndPortIndexs(port);
        FUSION_PASS_CHECK(peerOut.first == nullptr,
                          OP_LOGD(convDescInfo.nodeNameStr, "Add input %d has no producer, skip.", port), return false);
        if (SameGNode(peerOut.first, tailNode) && port == tailPort) {
            continue;
        }
        // The operand can not come from the conv itself
        FUSION_PASS_CHECK(SameGNode(peerOut.first, convNode_),
                          OP_LOGD(convDescInfo.nodeNameStr, "Add operand comes from the conv itself, skip."),
                          return false);
        addOperandNode_ = peerOut.first;
        addOperandPort_ = peerOut.second;
        addOperandAddPort_ = port;
        ++operandCount;
    }
    FUSION_PASS_CHECK(operandCount != 1,
                      OP_LOGD(convDescInfo.nodeNameStr, "Add operand num %d is invalid, skip.", operandCount),
                      return false);

    FUSION_PASS_CHECK_NOLOG(!CheckAddOperand(tailNode, addOperandNode_, addOperandPort_, convDescInfo.nodeNameStr),
                            return false);

    const auto addConsumers = addNode_->GetOutDataNodesAndPortIndexs(CONV_OUTPUT_Y0);
    for (const auto& addConsumer : addConsumers) {
        if (addConsumer.first == nullptr) {
            continue;
        }
        FUSION_PASS_CHECK(
            IsUnsupportedReluVariant(addConsumer.first),
            OP_LOGD(convDescInfo.nodeNameStr, "Add feeds a weighted / non-ordinary Relu variant, no fusion."),
            return false);
        if (!NodeIsType(addConsumer.first, OP_TYPE_RELU)) {
            continue;
        }
        FUSION_PASS_CHECK(reluNode_ != nullptr,
                          OP_LOGD(convDescInfo.nodeNameStr, "Add has more than one Relu consumer, skip."),
                          return false);
        reluNode_ = addConsumer.first;
    }
    if (reluNode_ != nullptr) {
        FUSION_PASS_CHECK(addConsumers.size() != 1,
                          OP_LOGD(convDescInfo.nodeNameStr, "Add has a Relu consumer but also other consumers, skip."),
                          return false);
    }
    return true;
}

void ExtendConv2DToFusedExtendConv2DFusionPass::LocateTailQuant(const ge::GNodePtr& tailNode)
{
    // Optional AscendQuant: at most one quant consumer of the tail is folded, the int8 result is then derived in UB
    quantNode_ = nullptr;
    for (const auto& tailConsumer : tailNode->GetOutDataNodesAndPortIndexs(CONV_OUTPUT_Y0)) {
        if (tailConsumer.first == nullptr || !NodeIsType(tailConsumer.first, OP_TYPE_ASCEND_QUANT)) {
            continue;
        }
        if (quantNode_ != nullptr) {
            // More than one quant consumer: none of them is folded
            OP_LOGD(convDescInfo.nodeNameStr, "Tail has more than one AscendQuant consumer, keep them all.");
            quantNode_ = nullptr;
            break;
        }
        quantNode_ = tailConsumer.first;
    }
    hasQuant_ = quantNode_ != nullptr && ReadTailQuantParams(quantNode_);
    quantNode_ = hasQuant_ ? quantNode_ : nullptr;
}

std::string ExtendConv2DToFusedExtendConv2DFusionPass::ResolveFusedType() const
{
    // fuse_type describes only the Vector Add(+Relu) tail; requantization is carried by scale_req / offset_req.
    if (addNode_ == nullptr) {
        return FUSED_TYPE_NONE;
    }
    return reluNode_ == nullptr ? FUSED_TYPE_ADD : FUSED_TYPE_ADD_RELU;
}

// The tail AscendQuant must match the vector requant path: int8 output, round_mode Round / rint, sqrt_mode off,
// scalar scale (not negative) / offset attrs. The float attrs are materialized as scale_req / offset_req const
// tensors (DT_FLOAT, shape [1], ND) in the replacement graph.
bool ExtendConv2DToFusedExtendConv2DFusionPass::ReadTailQuantParams(const ge::GNodePtr& quantNode)
{
    FUSION_PASS_CHECK(quantNode == nullptr || quantNode->GetOutputsSize() == 0,
                      OP_LOGD(convDescInfo.nodeNameStr, "Quant desc is invalid, keep quant node."), return false);
    ge::TensorDesc quantOutDesc;
    FUSION_PASS_CHECK(
        quantNode->GetOutputDesc(static_cast<uint32_t>(CONV_OUTPUT_Y0), quantOutDesc) != ge::GRAPH_SUCCESS ||
            quantOutDesc.GetDataType() != ge::DT_INT8,
        OP_LOGD(convDescInfo.nodeNameStr, "Quant output dtype is not int8, keep quant node."), return false);
    std::string roundMode;
    FUSION_PASS_CHECK_NOLOG(!ReadStringAttr(*quantNode, ATTR_ROUND_MODE, roundMode), return false);
    FUSION_PASS_CHECK(
        roundMode != ROUND_MODE_ROUND && roundMode != ROUND_MODE_RINT,
        OP_LOGD(convDescInfo.nodeNameStr, "Quant round_mode %s is not Round/rint, keep quant node.", roundMode.c_str()),
        return false);
    bool sqrtMode = false;
    FUSION_PASS_CHECK(quantNode->GetAttr(ATTR_SQRT_MODE, sqrtMode) != ge::GRAPH_SUCCESS || sqrtMode,
                      OP_LOGD(convDescInfo.nodeNameStr, "Quant sqrt_mode is on, keep quant node."), return false);
    float scale = 1.0f;
    float offset = 0.0f;
    // scale / offset are scalar attrs of the per-tensor quant, an absent one keeps the quant node outside
    FUSION_PASS_CHECK(quantNode->GetAttr(ATTR_SCALE, scale) != ge::GRAPH_SUCCESS ||
                          quantNode->GetAttr(ATTR_OFFSET, offset) != ge::GRAPH_SUCCESS,
                      OP_LOGD(convDescInfo.nodeNameStr, "Quant scale / offset attrs are absent, keep quant node."),
                      return false);
    FUSION_PASS_CHECK(scale < 0.0f, OP_LOGD(convDescInfo.nodeNameStr, "Quant scale %f is negative.", scale),
                      return false);
    tailQuantScale_ = scale;
    tailQuantOffset_ = offset;
    return true;
}

// Locate the optional Vector tail on output 0 of the head. Silu is already folded into the ExtendConv2D head's
// act_type by the preceding post pass and is inherited here, never re-detected as a Sigmoid + Mul tail:
//   head -> Add -> [Relu] -> [AscendQuant]
//   head -> [AscendQuant]                         (quant-only, single int8 or fp16 + int8 dual output)
bool ExtendConv2DToFusedExtendConv2DFusionPass::LocateUbTail()
{
    ge::GNodePtr tailNode = convNode_;

    // Quant-only path: the single head output may feed exactly one AscendQuant and any number of fp16 consumers.
    // The fp16 consumers make this the dual-output form (y=fp16, y_req=int8) without requiring Add. A next-layer
    // Add/Relu consumer is only an fp16 consumer of this conv and stays outside this quant-only tail; quant after
    // an Add whose input is the head is handled by the Add path below.
    const auto headConsumers = convNode_->GetOutDataNodesAndPortIndexs(CONV_OUTPUT_Y0);
    size_t headQuantConsumers = 0;
    size_t headFp16Consumers = 0;
    for (const auto& headConsumer : headConsumers) {
        if (headConsumer.first == nullptr) {
            continue;
        }
        if (NodeIsType(headConsumer.first, OP_TYPE_ASCEND_QUANT)) {
            ++headQuantConsumers;
            continue;
        }
        ++headFp16Consumers;
    }
    if (headQuantConsumers > 0) {
        FUSION_PASS_CHECK(
            headQuantConsumers != 1,
            OP_LOGD(convDescInfo.nodeNameStr, "Quant-only path requires exactly one AscendQuant consumer."),
            return false);
        ge::TensorDesc headDesc;
        FUSION_PASS_CHECK(
            convNode_->GetOutputDesc(static_cast<uint32_t>(CONV_OUTPUT_Y0), headDesc) != ge::GRAPH_SUCCESS ||
                !IsFloatDtype(headDesc.GetDataType()),
            OP_LOGD(convDescInfo.nodeNameStr, "Quant-only head output dtype is not fp16/fp32, no fusion."),
            return false);
        LocateTailQuant(convNode_);
        FUSION_PASS_CHECK_NOLOG(!hasQuant_, return false);
        fuseType_ = FUSED_TYPE_NONE;
        fp16TailNode_ = convNode_;
        dualOutput_ = (headFp16Consumers > 0);
        OP_LOGI(convDescInfo.nodeNameStr,
                "Conv quant-only tail matched (%sAscendQuant, fp16 consumers=%zu), fuse into FusedExtendConv2D "
                "none%s.",
                headHasSilu_ ? "Silu + " : "", headFp16Consumers, dualOutput_ ? " (dual output)" : "");
        return true;
    }

    FUSION_PASS_CHECK(!LocateAddAndRelu(tailNode), OP_LOGD(convDescInfo.nodeNameStr, "Add tail is not matched, skip."),
                      return false);
    if (reluNode_ != nullptr) {
        tailNode = reluNode_;
    } else if (addNode_ != nullptr) {
        tailNode = addNode_;
    }
    ge::TensorDesc tailDesc;
    FUSION_PASS_CHECK(tailNode == nullptr ||
                          tailNode->GetOutputDesc(static_cast<uint32_t>(CONV_OUTPUT_Y0), tailDesc) != ge::GRAPH_SUCCESS,
                      OP_LOGD(convDescInfo.nodeNameStr, "Get tail output desc failed, no fusion."), return false);
    FUSION_PASS_CHECK(!IsFloatDtype(tailDesc.GetDataType()),
                      OP_LOGD(convDescInfo.nodeNameStr, "Tail output dtype is not fp16/fp32, no fusion."),
                      return false);

    LocateTailQuant(tailNode);
    fuseType_ = ResolveFusedType();
    // There must be a Vector tail to fuse: an Add (fp16 or requantized) or a folded AscendQuant (quant-only).
    FUSION_PASS_CHECK(addNode_ == nullptr && !hasQuant_,
                      OP_LOGD(convDescInfo.nodeNameStr, "Neither Add nor AscendQuant tail is matched, skip."),
                      return false);

    // Only an ordinary Relu (single x input, no weight / value inputs) reaches here; FusedExtendConv2D inputs
    // 4 relu_weight / 5 relu_value stay empty in this version.

    // Dual output: the fp16 tail has consumers other than the folded quant. A graph output is represented by a
    // NetOutput data consumer and is returned here as well, so an exported fp16 tail keeps the second output alive.
    size_t fp16Consumers = 0;
    for (const auto& tailConsumer : tailNode->GetOutDataNodesAndPortIndexs(CONV_OUTPUT_Y0)) {
        if (!hasQuant_ || !SameGNode(tailConsumer.first, quantNode_)) {
            ++fp16Consumers;
        }
    }
    // Without the quant the fp16 result (add / add_relu) must be exposed, otherwise there is nothing to fuse.
    FUSION_PASS_CHECK(!hasQuant_ && fp16Consumers == 0,
                      OP_LOGD(convDescInfo.nodeNameStr, "Fp16 tail has no consumer, skip."), return false);
    dualOutput_ = hasQuant_ && (fp16Consumers > 0);

    fp16TailNode_ = tailNode;
    OP_LOGI(convDescInfo.nodeNameStr, "Conv tail matched (%s%s%s%s), fuse into FusedExtendConv2D %s%s.",
            headHasSilu_ ? "Silu + " : "", addNode_ != nullptr ? "Add" : "", reluNode_ != nullptr ? " + Relu" : "",
            hasQuant_ ? " + AscendQuant" : "", fuseType_.c_str(), dualOutput_ ? " (dual output)" : "");
    return true;
}

bool ExtendConv2DToFusedExtendConv2DFusionPass::BuildFusedAttrs(FusedAttrs& attrs) const
{
    FUSION_PASS_CHECK(convNode_ == nullptr || convNode_->GetAttr(ATTR_STRIDES, attrs.strides) != ge::GRAPH_SUCCESS ||
                          convNode_->GetAttr(ATTR_PADS, attrs.pads) != ge::GRAPH_SUCCESS ||
                          convNode_->GetAttr(ATTR_DILATIONS, attrs.dilations) != ge::GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Get strides / pads / dilations of conv failed."),
                      return false);
    (void)convNode_->GetAttr(ATTR_GROUPS, attrs.groups);
    (void)convNode_->GetAttr(ATTR_OFFSET_X, attrs.offsetX);
    (void)ReadStringAttr(*convNode_, ATTR_DATA_FORMAT, attrs.dataFormat);
    (void)ReadStringAttr(*convNode_, ATTR_PAD_MODE, attrs.padMode);
    // The fixpipe attrs of the ExtendConv2D head are kept as they are, a Conv2DV2 head takes the IR defaults.
    attrs.roundMode = ROUND_MODE_RINT;
    if (headIsExtendConv2D_) {
        (void)ReadStringAttr(*convNode_, ATTR_ROUND_MODE, attrs.roundMode);
    }
    // y_dtype / y_req_dtype follow the actual outputs: y is int8 only for the single-output UB quant, otherwise
    // fp16; y_req is the UB quant int8 in dual output, and mirrors y in single output (placeholder only).
    const bool singleQuant = hasQuant_ && !dualOutput_;
    attrs.deqDtype = singleQuant ? static_cast<int64_t>(ge::DT_INT8) : static_cast<int64_t>(ge::DT_FLOAT16);
    attrs.reqDtype = dualOutput_ ? static_cast<int64_t>(ge::DT_INT8) : attrs.deqDtype;
    attrs.opImplMode = 0; // reserved in this version
    // FusedExtendConv2D inherits the shared activation from an ExtendConv2D head; Conv2DV2 heads have no act_type.
    // Conv+Silu on-the-fly fusion is 5162-only. MeetRequirements already rejects other architectures; keep the
    // emission site explicitly guarded so non-5162 graphs can never receive act_type="silu".
    const bool is5162Arch = ops::CheckNpuArch(FUSION_NAME, DAV_5162_ARCHS);
    attrs.actType = (headHasSilu_ && is5162Arch) ? ACT_TYPE_SILU : ACT_TYPE_NONE;
    attrs.fuseType = fuseType_;
    attrs.dualOutput = dualOutput_;
    return true;
}

bool ExtendConv2DToFusedExtendConv2DFusionPass::HasBoundaryInput(const int32_t fusedPort) const
{
    switch (fusedPort) {
        case FUSED_INPUT_X:
        case FUSED_INPUT_FILTER:
            return true;
        case FUSED_INPUT_BIAS:
            return HasConvInput(CONV_INPUT_BIAS);
        case FUSED_INPUT_X2:
            return addNode_ != nullptr;
        case FUSED_INPUT_RELU_WEIGHT:
        case FUSED_INPUT_RELU_VALUE:
            // Only ordinary Relu is supported: relu_weight / relu_value are not hooked in this version.
            return false;
        case FUSED_INPUT_DEQ_SCALE:
            // scale_deq is fixed to the Conv dequant path of the head (legacy scale0, DT_INT64 packed).
            return HasConvInput(CONV_INPUT_SCALE0);
        case FUSED_INPUT_REQ_SCALE:
        case FUSED_INPUT_REQ_OFFSET:
            // Generated from the folded tail AscendQuant attrs, not boundary inputs.
            return false;
        default:
            return false;
    }
}

bool ExtendConv2DToFusedExtendConv2DFusionPass::GetBoundaryInputEndpoint(const int32_t fusedPort,
                                                                         const ge::GNode*& consumerNode,
                                                                         int32_t& consumerPort) const
{
    consumerNode = nullptr;
    consumerPort = -1;
    if (!HasBoundaryInput(fusedPort) || convNode_ == nullptr) {
        return false;
    }
    switch (fusedPort) {
        case FUSED_INPUT_X:
            consumerNode = convNode_.get();
            consumerPort = CONV_INPUT_X;
            return true;
        case FUSED_INPUT_FILTER:
            consumerNode = convNode_.get();
            consumerPort = CONV_INPUT_FILTER;
            return true;
        case FUSED_INPUT_BIAS:
            consumerNode = convNode_.get();
            consumerPort = CONV_INPUT_BIAS;
            return true;
        case FUSED_INPUT_X2:
            // x2 crosses the subgraph boundary at the internal Add consumer, not at the external operand producer.
            consumerNode = addNode_.get();
            consumerPort = addOperandAddPort_;
            return true;
        case FUSED_INPUT_DEQ_SCALE:
            consumerNode = convNode_.get();
            consumerPort = CONV_INPUT_SCALE0;
            return true;
        default:
            return false;
    }
}

std::unique_ptr<SubgraphBoundary> ExtendConv2DToFusedExtendConv2DFusionPass::ConstructBoundary(const GNode& convNode)
{
    std::unique_ptr<SubgraphBoundary> boundary = std::make_unique<SubgraphBoundary>();
    int64_t boundaryInputIndex = 0;
    for (int32_t fusedPort = 0; fusedPort < FUSED_INPUT_NUM; ++fusedPort) {
        if (!HasBoundaryInput(fusedPort)) {
            continue;
        }
        const GNode* consumerNode = nullptr;
        int32_t consumerPort = -1;
        if (!GetBoundaryInputEndpoint(fusedPort, consumerNode, consumerPort) || consumerNode == nullptr) {
            return nullptr;
        }
        // SubgraphInput::AddInput expects {consumer node, consumer input port} for the subgraph boundary.
        if (!ConvFusionUtilsPass::AddSubgraphInput(boundary, *consumerNode, consumerPort, boundaryInputIndex++)) {
            return nullptr;
        }
    }
    (void)convNode;

    const bool singleQuant = hasQuant_ && !dualOutput_;
    const GNodePtr ySource = singleQuant ? quantNode_ : fp16TailNode_;
    if (ySource == nullptr ||
        !ConvFusionUtilsPass::AddSubgraphOutput(boundary, *ySource, CONV_OUTPUT_Y0, FUSED_OUTPUT_Y)) {
        return nullptr;
    }
    if (dualOutput_) {
        if (quantNode_ == nullptr ||
            !ConvFusionUtilsPass::AddSubgraphOutput(boundary, *quantNode_, CONV_OUTPUT_Y0, FUSED_OUTPUT_REQ_Y)) {
            return nullptr;
        }
    }
    return boundary;
}

GraphUniqPtr ExtendConv2DToFusedExtendConv2DFusionPass::Replacement(const GNode& convNode)
{
    (void)convNode;
    FusedAttrs attrs;
    FUSION_PASS_CHECK_NOLOG(!BuildFusedAttrs(attrs), return nullptr);

    auto graphBuilder = es::EsGraphBuilder("replacement");
    std::vector<es::EsTensorHolder> fusedInputs(static_cast<size_t>(FUSED_INPUT_NUM));
    std::vector<bool> inputPresent(static_cast<size_t>(FUSED_INPUT_NUM), false);
    std::vector<TensorDesc> inputDescs(static_cast<size_t>(FUSED_INPUT_NUM));
    int64_t boundaryInputIndex = 0;
    const TensorDesc tailParamDesc = MakeTailParamConstDesc();

    for (int32_t fusedPort = 0; fusedPort < FUSED_INPUT_NUM; ++fusedPort) {
        if (fusedPort == FUSED_INPUT_REQ_SCALE || fusedPort == FUSED_INPUT_REQ_OFFSET) {
            if (!hasQuant_) {
                continue;
            }
            // AscendQuant keeps per-tensor scale / offset as float attrs. Materialize them as DT_FLOAT [1] ND
            // const tensors so the v2 kernel reads them from GM runtime inputs.
            const float value = (fusedPort == FUSED_INPUT_REQ_SCALE) ? tailQuantScale_ : tailQuantOffset_;
            fusedInputs[static_cast<size_t>(fusedPort)] = graphBuilder.CreateConst(
                std::vector<float>{value}, std::vector<int64_t>{TAIL_PARAM_CONST_DIM});
            inputDescs[static_cast<size_t>(fusedPort)] = tailParamDesc;
            inputPresent[static_cast<size_t>(fusedPort)] = true;
            continue;
        }
        if (!HasBoundaryInput(fusedPort)) {
            continue;
        }
        const GNode* consumerNode = nullptr;
        int32_t consumerPort = -1;
        FUSION_PASS_CHECK_NOLOG(
            !GetBoundaryInputEndpoint(fusedPort, consumerNode, consumerPort) || consumerNode == nullptr,
            return nullptr);
        fusedInputs[static_cast<size_t>(fusedPort)] = graphBuilder.CreateInput(boundaryInputIndex++);
        bool gotInputDesc = false;
        if (fusedPort == FUSED_INPUT_DEQ_SCALE) {
            // scale0 carries the original packed deq_scale metadata: take it from the producer output descriptor
            // first, then fall back to the consumer-side input descriptor.
            gotInputDesc = GetOriginalInputDesc(*consumerNode, consumerPort, inputDescs[static_cast<size_t>(fusedPort)],
                                                headIsExtendConv2D_);
        } else {
            gotInputDesc = consumerNode->GetInputDesc(static_cast<uint32_t>(consumerPort),
                                                      inputDescs[static_cast<size_t>(fusedPort)]) == GRAPH_SUCCESS;
        }
        FUSION_PASS_CHECK(!gotInputDesc,
                          OP_LOGE(convDescInfo.nodeNameStr, "Get input %d source desc failed.", fusedPort),
                          return nullptr);
        inputPresent[static_cast<size_t>(fusedPort)] = true;
        if (fusedPort == FUSED_INPUT_DEQ_SCALE) {
            OP_LOGD(convDescInfo.nodeNameStr,
                    "Map head scale0 (input %d) to FusedExtendConv2D scale_deq (input %d), dtype=%d, format=%d.",
                    CONV_INPUT_SCALE0, FUSED_INPUT_DEQ_SCALE,
                    static_cast<int32_t>(inputDescs[static_cast<size_t>(fusedPort)].GetDataType()),
                    static_cast<int32_t>(inputDescs[static_cast<size_t>(fusedPort)].GetFormat()));
        }
    }

    auto* rawGraph = graphBuilder.GetCGraphBuilder()->GetGraph();
    const std::string fusedName = convDescInfo.nodeNameStr + "_FusedExtendConv2D";
    GNode fusedNode = es::CompliantNodeBuilder(rawGraph)
                          .OpType(OP_TYPE_FUSED_EXTEND_CONV2D.GetString())
                          .Name(fusedName.c_str())
                          .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                        {"filter", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                                        {"bias", es::CompliantNodeBuilder::kEsIrInputOptional, ""},
                                        {"x2", es::CompliantNodeBuilder::kEsIrInputOptional, ""},
                                        {"relu_weight", es::CompliantNodeBuilder::kEsIrInputOptional, ""},
                                        {"relu_value", es::CompliantNodeBuilder::kEsIrInputOptional, ""},
                                        {"scale_deq", es::CompliantNodeBuilder::kEsIrInputOptional, ""},
                                        {"scale_req", es::CompliantNodeBuilder::kEsIrInputOptional, ""},
                                        {"offset_req", es::CompliantNodeBuilder::kEsIrInputOptional, ""}})
                          .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""},
                                         {"y_req", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                          .IrDefAttrs({{"strides", es::CompliantNodeBuilder::kEsAttrRequired, "ListInt",
                                        es::CreateFrom(attrs.strides)},
                                       {"pads", es::CompliantNodeBuilder::kEsAttrOptional, "ListInt",
                                        es::CreateFrom(attrs.pads)},
                                       {"dilations", es::CompliantNodeBuilder::kEsAttrOptional, "ListInt",
                                        es::CreateFrom(attrs.dilations)},
                                       {"groups", es::CompliantNodeBuilder::kEsAttrOptional, "Int",
                                        es::CreateFrom(attrs.groups)},
                                       {"data_format", es::CompliantNodeBuilder::kEsAttrOptional, "String",
                                        es::CreateFrom(ge::AscendString(attrs.dataFormat.c_str()))},
                                       {"offset_x", es::CompliantNodeBuilder::kEsAttrOptional, "Int",
                                        es::CreateFrom(attrs.offsetX)},
                                       {"round_mode", es::CompliantNodeBuilder::kEsAttrOptional, "String",
                                        es::CreateFrom(ge::AscendString(attrs.roundMode.c_str()))},
                                       {"pad_mode", es::CompliantNodeBuilder::kEsAttrOptional, "String",
                                        es::CreateFrom(ge::AscendString(attrs.padMode.c_str()))},
                                       {"op_impl_mode", es::CompliantNodeBuilder::kEsAttrOptional, "Int",
                                        es::CreateFrom(attrs.opImplMode)},
                                       {"dual_output", es::CompliantNodeBuilder::kEsAttrOptional, "Bool",
                                        es::CreateFrom(attrs.dualOutput)},
                                       {"y_dtype", es::CompliantNodeBuilder::kEsAttrOptional, "Int",
                                        es::CreateFrom(attrs.deqDtype)},
                                       {"y_req_dtype", es::CompliantNodeBuilder::kEsAttrOptional, "Int",
                                        es::CreateFrom(attrs.reqDtype)},
                                       {"act_type", es::CompliantNodeBuilder::kEsAttrOptional, "String",
                                        es::CreateFrom(ge::AscendString(attrs.actType.c_str()))},
                                       {"fuse_type", es::CompliantNodeBuilder::kEsAttrOptional, "String",
                                        es::CreateFrom(ge::AscendString(attrs.fuseType.c_str()))}})
                          .Build();

    for (int32_t fusedPort = 0; fusedPort < FUSED_INPUT_NUM; ++fusedPort) {
        if (!inputPresent[static_cast<size_t>(fusedPort)]) {
            continue;
        }
        es::EsTensorHolder& holder = fusedInputs[static_cast<size_t>(fusedPort)];
        FUSION_PASS_CHECK(holder.GetProducer() == nullptr,
                          OP_LOGE(convDescInfo.nodeNameStr, "Input %d producer is nullptr.", fusedPort),
                          return nullptr);
        es::AddEdgeAndUpdatePeerDesc(*rawGraph, *holder.GetProducer(), holder.GetProducerOutIndex(), fusedNode,
                                     fusedPort);
        TensorDesc inputDesc = inputDescs[static_cast<size_t>(fusedPort)];
        // bias and the Conv deq scale parameter are ND on FusedExtendConv2D. The source const / data desc may still
        // be reported as NCHW, which the host parameter checks reject. relu_weight / relu_value are not hooked.
        if (fusedPort == FUSED_INPUT_BIAS || fusedPort == FUSED_INPUT_X2 || fusedPort == FUSED_INPUT_DEQ_SCALE) {
            inputDesc.SetFormat(FORMAT_ND);
            inputDesc.SetOriginFormat(FORMAT_ND);
        }
        FUSION_PASS_CHECK(fusedNode.UpdateInputDesc(static_cast<uint32_t>(fusedPort), inputDesc) != GRAPH_SUCCESS,
                          OP_LOGE(convDescInfo.nodeNameStr, "Update fused input %d desc failed.", fusedPort),
                          return nullptr);
    }

    // y: int8 desc of the quant node for the single-output UB quant, otherwise the desc of the fp16 tail.
    // y_req mirrors y in single output (placeholder) and carries the int8 quant desc in dual output.
    // As with ExtendConv2D, the fp32 Mul / Add / Relu desc of an ONNX graph is kept here: the SoC dtype inference
    // running after graph fusion derives the final fp16 / int8 output descs from y_dtype / y_req_dtype. Rewriting
    // only the desc here would not convert any data.
    const GNodePtr ySource = (hasQuant_ && !dualOutput_) ? quantNode_ : fp16TailNode_;
    TensorDesc yDesc;
    FUSION_PASS_CHECK(ySource == nullptr || ySource->GetOutputDesc(CONV_OUTPUT_Y0, yDesc) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Get y desc failed."), return nullptr);
    TensorDesc reqYDesc = yDesc;
    if (dualOutput_) {
        FUSION_PASS_CHECK(quantNode_ == nullptr || quantNode_->GetOutputDesc(CONV_OUTPUT_Y0, reqYDesc) != GRAPH_SUCCESS,
                          OP_LOGE(convDescInfo.nodeNameStr, "Get y_req desc failed."), return nullptr);
    }
    FUSION_PASS_CHECK(fusedNode.UpdateOutputDesc(FUSED_OUTPUT_Y, yDesc) != GRAPH_SUCCESS ||
                          fusedNode.UpdateOutputDesc(FUSED_OUTPUT_REQ_Y, reqYDesc) != GRAPH_SUCCESS,
                      OP_LOGE(convDescInfo.nodeNameStr, "Update output y / y_req desc failed."), return nullptr);

    std::vector<es::EsTensorHolder> outputs;
    outputs.emplace_back(
        es::EsTensorHolder(graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(fusedNode, FUSED_OUTPUT_Y)));
    if (dualOutput_) {
        outputs.emplace_back(es::EsTensorHolder(
            graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(fusedNode, FUSED_OUTPUT_REQ_Y)));
    }
    return graphBuilder.BuildAndReset(outputs);
}

void ExtendConv2DToFusedExtendConv2DFusionPass::PrintGraphStructure() const
{
    // The original conv node may already be detached from the graph when the framework prints the structure after
    // replacement. Use the name cached during candidate matching instead of dereferencing the stale convNode_.
    const char* const nodeName = convDescInfo.nodeNameStr.c_str();
    OP_LOGI(nodeName,
            "graph structure: cube node name: [ %s ], activation: [%s], vector tail: [%s%s%s], y: [%s], y_req: [%s].",
            nodeName, headHasSilu_ ? "silu" : "none", addNode_ != nullptr ? "Add" : "",
            reluNode_ != nullptr ? ", Relu" : "", hasQuant_ ? ", AscendQuant" : "",
            (hasQuant_ && !dualOutput_) ? "int8" : "fp16", dualOutput_ ? "int8 (ub quant)" : "-");
}

#if GE_COMPILER_VERSION_NUM >= 90100000U
REG_FUSION_PASS(ExtendConv2DToFusedExtendConv2DFusionPass).Stage(CustomPassStage::kAfterOriginGraphOptimize);
#endif
} // namespace Ops
