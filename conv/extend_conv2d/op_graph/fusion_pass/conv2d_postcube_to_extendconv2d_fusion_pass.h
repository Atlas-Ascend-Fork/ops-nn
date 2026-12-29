/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV2D_POSTCUBE_TO_EXTENDCONV2D_FUSION_PASS_H
#define CONV2D_POSTCUBE_TO_EXTENDCONV2D_FUSION_PASS_H

#include <map>
#include <memory>
#include <vector>

#include "cube_utils/cube_utils.h"
#include "../../conv/common/op_graph/fusion_pass/conv_fusion_base_pass.h"
#include "ge/fusion/subgraph_boundary.h"
#include "op_common/op_host/util/op_const_def.h"
#include "platform/soc_spec.h"

namespace Ops {
namespace NN {
namespace Conv {
namespace Conv2DPostCubeToExtendConv2DFusion {

const ge::AscendString ASCEND_REQUANT = "AscendRequant";
const ge::AscendString DUAL_OUTPUT = "dual_output";
const ge::AscendString ENABLE_RELU_0 = "enable_relu0";
const ge::AscendString ENABLE_RELU_1 = "enable_relu1";
const ge::AscendString FUSION_OP_LIST = "fusion_op_list";
const ge::AscendString LEAKY_RELU = "LeakyRelu";
const ge::AscendString RELU = "Relu";
const ge::AscendString RINT = "rint";
const ge::AscendString SCALE_0 = "scale0";
const ge::AscendString SCALE_1 = "scale1";
const ge::AscendString RELU_WEIGHT_0 = "relu_weight0";
const ge::AscendString RELU_WEIGHT_1 = "relu_weight1";
const ge::AscendString RELU_WEIGHT_TYPE = "relu_weight_type";
const ge::AscendString CLIP_RELU_TYPE = "clip_relu_type";
const ge::AscendString CLIP_RELU_0 = "clip_value0";
const ge::AscendString PRELU = "PRelu";
const ge::AscendString RELU6 = "Relu6";
const ge::AscendString SIGMOID = "Sigmoid";
const ge::AscendString MUL = "Mul";
const ge::AscendString ACT_TYPE = "act_type";
const ge::AscendString ACT_TYPE_SILU = "silu";
const ge::AscendString ACT_TYPE_NONE = "none";
const ge::AscendString ASCEND_QUANT = "AscendQuant";
const ge::AscendString ASCEND_QUANT_V2 = "AscendQuantV2";
const ge::AscendString ADD_OP = "Add";
constexpr size_t SWISH_HEAD_CONSUMER_NUM = 2;
constexpr int32_t SIGMOID_INPUT_X_INDEX = 0;

const std::string FUSION_NAME = "Conv2DPostCubeToExtendConv2DFusionPass";
const std::set<std::string> SUPPORT_ARCH_LIST = {"3510", "9201", "9202", "5162"};
const std::set<std::string> DAV_5162_ARCHS = {"5162"};

const ge::AscendString REARRANGE_A16W8_WEIGHT_FZ_OP = "RearrangeA16W8WeightFzOp";
const ge::AscendString REFORMAT_OP = "ReFormat";
const ge::AscendString SET_M1_DEQUANT_OP = "SetM1Dequant";
const ge::AscendString CONST_OP = "Const";

constexpr int32_t EXTENDCONV2D_QUANT_SCALE_0_INDEX = 4;
constexpr int32_t EXTENDCONV2D_QUANT_SCALE_1_INDEX = 7;
constexpr int32_t EXTENDCONV2D_RELU_WEIGHT_0_INDEX = 5;
constexpr int32_t EXTENDCONV2D_RELU_WEIGHT_1_INDEX = 8;
constexpr int32_t EXTENDCONV2D_CLIP_RELU_0_INDEX = 6;
constexpr int32_t POST_CUBE_INPUT_QUANT_SCALE_0_INDEX = 2;
constexpr int32_t POST_CUBE_INPUT_RELU_WEIGHT_0_INDEX = 3;
constexpr int32_t POST_CUBE_INPUT_CLIP_RELU_0_INDEX = 4;
constexpr int32_t OUTPUT_1_INDEX = 1;
constexpr size_t DUAL_OUTPUTNUM = 2;
constexpr size_t DN2NZ_UNSUPPORT_PASS_NODE_NUM = 2;
constexpr size_t RELU_NODE_INDEX_IN_PASS = 1;

const std::vector<ge::AscendString> SUPPORTED_NODE_TYPES = {"Conv2D",      "AscendDequant", "AscendRequant",
                                                            "AscendQuant", "Relu",          "LeakyRelu"};
const std::vector<ge::AscendString> SUPPORTED_EXTRA_NODE_TYPES = {"PRelu", "Relu6"};

const std::vector<ge::AscendString> POST_CUBE_NODE_TYPES = {"AscendDequant", "AscendRequant", "AscendQuant", "Relu",
                                                            "LeakyRelu"};
enum class OutputCase : std::uint8_t { SINGLE, DUAL_POST_CUBE, POST_CUBE_OTHER, OTHER_POST_CUBE };
} // namespace Conv2DPostCubeToExtendConv2DFusion

class __attribute__((visibility("default"))) Conv2DPostCubeToExtendConv2DFusionPass : public ConvFusionBasePass {
protected:
    void InitMember() override;
    bool MeetRequirements(const ge::GNode& convNode) override;
    std::set<ge::AscendString> GetNodeTypes() const override;
    void PrintGraphStructure() const override;
    ge::Status ConvFusionPreImpl(ge::GraphPtr& graph, ge::GNode& convNode, ge::CustomPassContext& passContext) override;
    bool ConvFusionReplaceImpl(ge::GraphPtr& graph, ge::GNode& convNode, ge::CustomPassContext& passContext) override;
    std::unique_ptr<ge::fusion::SubgraphBoundary> ConstructBoundary(const ge::GNode& convNode) override;
    ge::fusion::GraphUniqPtr Replacement(const ge::GNode& convNode) override;

private:
    bool AddScaleReluToBoundAry(std::unique_ptr<ge::fusion::SubgraphBoundary>& boundary);
    bool CheckDescInfo();
    bool CheckSupportPostCubeCase(const ge::GNodePtr postCubeNode);
    bool GetPostCubeNodes(const ge::GNode& convNode);
    bool IsSameGNode(const ge::GNodePtr& lhs, const ge::GNodePtr& rhs) const;
    bool LocateSwishTail(const ge::GNode& convNode);
    bool GetSwishHead(const std::vector<std::pair<ge::GNodePtr, int32_t>>& convConsumers, const ge::GNode& convNode,
                      ge::GNodePtr& headNode, ge::GNodePtr& y1BranchNode, bool& y1IsPostCube) const;
    bool DetectSwishTailAndY1Branch(const std::vector<std::pair<ge::GNodePtr, int32_t>>& convConsumers,
                                    const ge::GNode& convNode, const ge::GNodePtr& headNode, ge::GNodePtr& y1BranchNode,
                                    bool& y1IsPostCube, ge::GNodePtr& sigmoidNode, ge::GNodePtr& mulNode) const;
    bool CheckSwishDtype(const ge::GNodePtr& mulNode) const;
    bool CheckSwishHeadChain(const ge::GNodePtr& headNode) const;
    bool CheckSwishY1Branch(const ge::GNode& convNode, const ge::GNodePtr& y1BranchNode, bool y1IsPostCube) const;
    bool DetectSwishTail(const ge::GNodePtr& headNode, ge::GNodePtr& sigmoidNode, ge::GNodePtr& mulNode,
                         size_t maxConsumers = Conv2DPostCubeToExtendConv2DFusion::SWISH_HEAD_CONSUMER_NUM) const;
    ge::graphStatus swishY1OutputDesc(const ge::GNodePtr& y1Node, ge::TensorDesc& y1Desc) const;
    bool GetSwishPostCubeNodes(const ge::GNode& convNode);
    bool IsReluEnable(const std::vector<ge::AscendString>& postCubeFusionOp,
                      const ge::AscendString& opType = "default") const;
    bool IsScaleEnable(const std::vector<ge::AscendString>& postCubeFusionOp) const;
    // per-tensor quant with another consumer of its input is left to FusedExtendConv2D UB fusion.
    enum class CutRule : std::uint8_t {
        BEFORE_UNSUPPORTED_OP,
        BEFORE_UNSUPPORTED_OP_OR_MULTI_OUTPUT,
        BEFORE_UB_QUANT_IF_DUAL
    };
    void CutPostCubePass(std::vector<ops::PostCubePassInfo>& matchLists, const CutRule rule) const;
    void TruncatePostCubePass(const ge::GNode& convNode, std::vector<ops::PostCubePassInfo>& matchLists) const;
    void SelectPostCubePassByWhiteList(std::vector<ops::PostCubePassInfo>& matchLists) const;
    bool UpdateExtendConv2DDesc(ge::GNode* extendConv2D) const;
    bool UpdateSwishOutputDesc(ge::GNode* extendConv2D) const;
    bool UpdateScaleRelu0Desc(ge::GNode* extendConv2D) const;
    bool UpdateScaleRelu1Desc(ge::GNode* extendConv2D) const;
    bool UpdateScaleReluDesc(ge::GNodePtr postCube, ge::GNode* extendConv2D, const int32_t getIndex,
                             const int32_t updateIndex, const ge::AscendString& name) const;
    bool ContainsAnyReluType(const std::vector<ge::AscendString>& postCubeFusionOp,
                             const std::vector<ge::AscendString>& allowedTypes) const;
    ge::GNodePtr GetPReluNode(const std::vector<ops::PostCubePassInfo>& matchLists) const;
    void PReluNodePreProcess(const ge::GNodePtr& preluNode) const;

    int64_t DeriveGroups(const int64_t defaultGroups) const;
    bool AdjustLayout(const ge::GraphPtr& graph, ge::GNode& fusedNode);
    bool InsertA16W8WeightRearrange(const ge::GraphPtr& graph, ge::GNode& extendConv2DNode);
    bool InsertWeightReFormatOp(const ge::GraphPtr& graph, ge::GNode& extendConv2DNode, int64_t groups);
    bool SetWeightFractalZDesc(ge::TensorDesc& weightDesc, int64_t groups) const;
    void ScanLeakyReluSlope(const std::vector<ops::PostCubePassInfo>& matchLists, float& slope,
                            bool& hasLeakyRelu) const;
    void PatchVectorMulScalarAttr(const ge::GNode& convNode, float slope) const;

    std::vector<std::vector<ge::AscendString>> postCubeFusionOps = {};
    std::vector<ge::GNodePtr> postCubeNodes = {};
    std::vector<std::pair<ge::GNodePtr, int32_t>> otherNodes = {};

    Conv2DPostCubeToExtendConv2DFusion::OutputCase outputCase = Conv2DPostCubeToExtendConv2DFusion::OutputCase::SINGLE;

    bool hasScale0 = false;
    bool hasScale1 = false;
    bool hasRelu0 = false;
    bool hasRelu1 = false;
    bool hasClipRelu0 = false;
    int64_t graphIndex = ConvFusionUtils::REQUIRED_INPUT_NUMS;

    bool IsDav5162Arch() const;
    bool IsSmallKernelUnsupportedScene(const ge::GNode& convNode) const;
    bool GetFilterHw(int64_t& kh, int64_t& kw) const;
    bool IsPadNotSmallerThanKernel(const std::vector<int64_t>& pads, const ge::AscendString& padMode,
                                   const std::vector<int64_t>& strides, const std::vector<int64_t>& dilations,
                                   int64_t kh, int64_t kw) const;

    bool hasSwishTail = false;
    ge::GNodePtr swishHeadNode = nullptr;
    ge::GNodePtr swishSigmoidNode = nullptr;
    ge::GNodePtr swishMulNode = nullptr;
    bool swishDualOutput = false;
    ge::GNodePtr swishY1Node = nullptr;
    bool swishY1IsRaw = false;
};

} // namespace Conv
} // namespace NN
} // namespace Ops
#endif // CONV2D_POSTCUBE_TO_EXTENDCONV2D_FUSION_PASS_H
