/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef EXTEND_CONV2D_TO_FUSED_EXTEND_CONV2D_FUSION_PASS_H
#define EXTEND_CONV2D_TO_FUSED_EXTEND_CONV2D_FUSION_PASS_H

#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "../../conv/common/op_graph/fusion_pass/conv_fusion_base_pass.h"
#include "ge/fusion/subgraph_boundary.h"
#include "platform/soc_spec.h"

namespace Ops {
namespace NN {
namespace Conv {
namespace ExtendConv2DToFusedExtendConv2D_Fusion {

// Legacy layout of the conv head (Conv2DV2 / ExtendConv2D).
constexpr int32_t CONV_INPUT_X = 0;
constexpr int32_t CONV_INPUT_FILTER = 1;
constexpr int32_t CONV_INPUT_BIAS = 2;
constexpr int32_t CONV_INPUT_OFFSET_W = 3;
constexpr int32_t CONV_INPUT_SCALE0 = 4;
constexpr int32_t CONV_INPUT_RELU_WEIGHT0 = 5;
constexpr int32_t CONV_INPUT_CLIP_VALUE0 = 6;
constexpr int32_t CONV_INPUT_SCALE1 = 7;
constexpr int32_t CONV_INPUT_RELU_WEIGHT1 = 8;
constexpr int32_t CONV_INPUT_CLIP_VALUE1 = 9;
constexpr int32_t CONV_OUTPUT_Y0 = 0;
constexpr int32_t CONV_OUTPUT_Y1 = 1;

// FusedExtendConv2D v2 layout:
//   inputs : x, filter, bias, x2, relu_weight, relu_value, scale_deq, scale_req, offset_req
//   outputs: y, y_req
constexpr int32_t FUSED_INPUT_X = 0;
constexpr int32_t FUSED_INPUT_FILTER = 1;
constexpr int32_t FUSED_INPUT_BIAS = 2;
constexpr int32_t FUSED_INPUT_X2 = 3;
constexpr int32_t FUSED_INPUT_RELU_WEIGHT = 4;
constexpr int32_t FUSED_INPUT_RELU_VALUE = 5;
constexpr int32_t FUSED_INPUT_DEQ_SCALE = 6;
constexpr int32_t FUSED_INPUT_REQ_SCALE = 7;
constexpr int32_t FUSED_INPUT_REQ_OFFSET = 8;
constexpr int32_t FUSED_INPUT_NUM = 9;
constexpr int32_t FUSED_OUTPUT_Y = 0;
constexpr int32_t FUSED_OUTPUT_REQ_Y = 1;

constexpr int32_t ADD_INPUT_NUM = 2;
constexpr size_t TENSOR_DIM_NUM_4D = 4;
constexpr size_t PAD_LIST_SIZE = 4;

// Upper bound of the kernel area (kh * kw) covered by the single-kernel template, the same rule as the host
// isL0TilingKh: L0B 16KB and n0 = 16 give k0 * kh * kw <= 512, i.e. kh * kw <= 32 for fp16 weights and 64 for
// int8 weights. A larger kernel needs the cut-k template, whose UB fusion is not enabled on the graph side.
constexpr int64_t KERNEL_SPLIT_KHKW_LIMIT_FP16 = 32;
constexpr int64_t KERNEL_SPLIT_KHKW_LIMIT_INT8 = 64;

const std::set<std::string> DAV_5162_ARCHS = {"5162"};
const std::string FUSION_NAME = "ExtendConv2DToFusedExtendConv2DFusionPass";

const ge::AscendString OP_TYPE_CONV2DV2 = "Conv2DV2";
const ge::AscendString OP_TYPE_EXTENDCONV2D = "ExtendConv2D";
const ge::AscendString OP_TYPE_FUSED_EXTEND_CONV2D = "FusedExtendConv2D";
const ge::AscendString OP_TYPE_ADD = "Add";
const ge::AscendString OP_TYPE_RELU = "Relu";
const ge::AscendString OP_TYPE_ASCEND_QUANT = "AscendQuant";

// attrs shared by the conv head and FusedExtendConv2D
const ge::AscendString ATTR_STRIDES = "strides";
const ge::AscendString ATTR_PADS = "pads";
const ge::AscendString ATTR_DILATIONS = "dilations";
const ge::AscendString ATTR_GROUPS = "groups";
const ge::AscendString ATTR_OFFSET_X = "offset_x";
const ge::AscendString ATTR_DATA_FORMAT = "data_format";
const ge::AscendString ATTR_PAD_MODE = "pad_mode";
const ge::AscendString ATTR_ROUND_MODE = "round_mode";
// attrs of FusedExtendConv2D v2
const ge::AscendString ATTR_OP_IMPL_MODE = "op_impl_mode";
const ge::AscendString ATTR_DUAL_OUTPUT = "dual_output";
const ge::AscendString ATTR_DEQ_DTYPE = "y_dtype";
const ge::AscendString ATTR_REQ_DTYPE = "y_req_dtype";
const ge::AscendString ATTR_ACT_TYPE = "act_type";
const ge::AscendString ATTR_FUSED_TYPE = "fuse_type";
// legacy attrs of the ExtendConv2D head / AscendQuant tail
const ge::AscendString ATTR_ENABLE_RELU0 = "enable_relu0";
const ge::AscendString ATTR_ENABLE_RELU1 = "enable_relu1";
const ge::AscendString ATTR_SQRT_MODE = "sqrt_mode";
const ge::AscendString ATTR_SCALE = "scale";
const ge::AscendString ATTR_OFFSET = "offset";

const std::string ACT_TYPE_NONE = "none";
const std::string ACT_TYPE_SILU = "silu";
// ExtendConv2D refers to the same x * sigmoid(x) activation as swish in the existing IR.
const std::string HEAD_ACT_TYPE_SILU = "silu";
const std::string FUSED_TYPE_NONE = "none";
const std::string FUSED_TYPE_ADD = "add";
const std::string FUSED_TYPE_ADD_RELU = "add_relu";

const std::string PAD_MODE_VALID = "VALID";
const std::string PAD_MODE_SAME = "SAME";
const std::string PAD_MODE_SAME_UPPER = "SAME_UPPER";
const std::string PAD_MODE_SPECIFIC = "SPECIFIC";
const std::string ROUND_MODE_ROUND = "Round";
const std::string ROUND_MODE_RINT = "rint";

} // namespace ExtendConv2DToFusedExtendConv2D_Fusion

// Conv2DV2 / ExtendConv2D head, output 0 of the head:
//   head -> Add (optional, operand goes to x2) -> Relu (optional, ordinary Relu only) -> AscendQuant (optional)
//   or head -> AscendQuant (quant-only, with or without an exposed fp16 output).
// Silu is fused into ExtendConv2D act_type by the ExtendConv2D post pass before this pass runs; this pass inherits
// the head act_type and only derives the v2 fields x2 / scale_req / offset_req / dual_output / y_dtype / y_req_dtype /
// fuse_type. The fused node is the v2 prototype:
//   FusedExtendConv2D(x, filter, bias, x2, relu_weight, relu_value, scale_deq, scale_req, offset_req)
// fuse_type is none for quant-only, add for Add without Relu and add_relu for Add + Relu. Only the ordinary Relu op
// is supported: legacy head relu weights / clip values and weighted Relu variants are not fused, so inputs 4 / 5 stay
// empty.
class __attribute__((visibility("default"))) ExtendConv2DToFusedExtendConv2DFusionPass : public ConvFusionBasePass {
public:
    ge::Status Run(ge::GraphPtr& graph, ge::CustomPassContext& passContext) override;

protected:
    void InitMember() override;
    bool MeetRequirements(const ge::GNode& convNode) override;
    std::set<ge::AscendString> GetNodeTypes() const override;
    void PrintGraphStructure() const override;
    ge::Status ConvFusionPreImpl(ge::GraphPtr& graph, ge::GNode& convNode, ge::CustomPassContext& passContext) override;
    bool ConvFusionReplaceImpl(ge::GraphPtr& graph, ge::GNode& convNode, ge::CustomPassContext& passContext) override;
    std::unique_ptr<ge::fusion::SubgraphBoundary> ConstructBoundary(const ge::GNode& convNode) override;
    ge::fusion::GraphUniqPtr Replacement(const ge::GNode& convNode) override;

    // Kept virtual so the graph UT can exercise the replacement without installing the FusedExtendConv2D operator.
    // Production keeps the guard: skip the fusion when the operator package is not registered.
    virtual bool IsFusedOpAvailable() const;

private:
    struct FusedAttrs {
        std::vector<int64_t> strides;
        std::vector<int64_t> pads;
        std::vector<int64_t> dilations;
        int64_t groups = 1;
        int64_t offsetX = 0;
        int64_t opImplMode = 0;
        int64_t deqDtype = -1;
        int64_t reqDtype = -1;
        bool dualOutput = false;
        std::string dataFormat = "NCHW";
        std::string padMode = "SPECIFIC";
        std::string roundMode = "rint";
        std::string actType = "none";
        std::string fuseType = "none";
    };

    bool CheckHeadNode();
    bool IsSmallKernelSceneSupported() const;
    bool IsPadNotSmallerThanKernel(int64_t kh, int64_t kw) const;
    bool LocateUbTail();
    bool LocateAddAndRelu(const ge::GNodePtr& tailNode);
    void LocateTailQuant(const ge::GNodePtr& tailNode);
    std::string ResolveFusedType() const;
    bool ReadTailQuantParams(const ge::GNodePtr& quantNode);
    bool HasConvInput(int32_t idx) const;
    bool HasNodeInput(const ge::GNodePtr& node, int32_t idx) const;
    bool BuildFusedAttrs(FusedAttrs& attrs) const;

    // Mapping queries shared by ConstructBoundary / Replacement.
    bool HasBoundaryInput(int32_t fusedPort) const;
    // Returns the consumer endpoint on the subgraph boundary: the internal consumer node and its input port.
    bool GetBoundaryInputEndpoint(int32_t fusedPort, const ge::GNode*& consumerNode, int32_t& consumerPort) const;

    ge::GNodePtr convNode_ = nullptr;
    bool headIsExtendConv2D_ = false;
    // The head is an ExtendConv2D that already carries the shared act_type = silu.
    bool headHasSilu_ = false;
    ge::TensorDesc xDesc_;
    ge::TensorDesc filterDesc_;

    ge::GNodePtr addNode_ = nullptr;
    ge::GNodePtr reluNode_ = nullptr;
    // The other input of Add, it feeds x2 of FusedExtendConv2D.
    ge::GNodePtr addOperandNode_ = nullptr;
    int32_t addOperandPort_ = -1;
    int32_t addOperandAddPort_ = -1;
    // Tail of the fp16 result: Add / Relu, or the head itself for quant-only fusion.
    ge::GNodePtr fp16TailNode_ = nullptr;

    // AscendQuant folded into FusedExtendConv2D (int8 quantized in UB); it stays outside when unmatched.
    bool hasQuant_ = false;
    ge::GNodePtr quantNode_ = nullptr;
    // AscendQuant keeps scale / offset as float attributes. FusedExtendConv2D v2 takes them as DT_FLOAT [1]
    // const tensor inputs scale_req (7) / offset_req (8), materialized by Replacement.
    float tailQuantScale_ = 1.0f;
    float tailQuantOffset_ = 0.0f;
    // Dual output: the quant node is folded and the fp16 tail has other consumers (y = fp16, y_req = int8).
    // Otherwise single output (y = int8 with quant, y = fp16 without quant) and y_req is a placeholder.
    bool dualOutput_ = false;
    std::string fuseType_ = ExtendConv2DToFusedExtendConv2D_Fusion::FUSED_TYPE_NONE;
};

} // namespace Conv
} // namespace NN
} // namespace Ops

#endif // EXTEND_CONV2D_TO_FUSED_EXTEND_CONV2D_FUSION_PASS_H
