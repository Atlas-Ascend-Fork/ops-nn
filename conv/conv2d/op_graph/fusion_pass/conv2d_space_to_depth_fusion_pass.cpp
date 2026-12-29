/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv2d_space_to_depth_fusion_pass.cpp
 * \brief Rewrite a Conv2D that has few input channels and a stride of 2, 3 or 4 into a stride-1 convolution on
 *        the space-to-depth rearranged input.
 */
#include "conv2d_space_to_depth_fusion_pass.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <set>
#include <string>
#include <vector>

#include "conv/common/op_graph/fusion_pass/conv_fusion_utils_pass.h"
#include "ge/compliant_node_builder.h"
#include "graph/graph.h"
#include "graph/types.h"
#include "log/log.h"
#include "op_graph/arch_utils.h"
#include "register/register_custom_pass.h"
#include "version/ge-compiler_version.h"

namespace ops {
using namespace ge;
using namespace ge::es;

namespace {
constexpr char PASS_NAME[] = "Conv2dSpaceToDepthFusionPass";
constexpr char CONV_TYPE[] = "Conv2D";
constexpr char SPACE_TO_DEPTH[] = "SpaceToDepth";
constexpr char CONST_OP[] = "Const";
// The framework names a node that it folded from a computed value a Constant.
constexpr char CONSTANT_OP[] = "Constant";
constexpr char UNKNOWN_NAME[] = "unknown";
constexpr char DATA_FORMAT_NCHW[] = "NCHW";
constexpr char IR_INPUT_X[] = "x";
constexpr char INPUT_NAME_OFFSET_W[] = "offset_w";
constexpr char ASCEND_QUANT[] = "AscendQuant";
constexpr char IR_OUTPUT_Y[] = "y";
// The attributes of Conv2D that ask for the SAME or the VALID padding instead of "pads".
constexpr char PADDING_ATTR[] = "padding";
constexpr char AUTO_PAD_ATTR[] = "auto_pad";
constexpr char PADDING_SAME[] = "SAME";
constexpr char AUTO_PAD_SAME_UPPER[] = "SAME_UPPER";
constexpr char AUTO_PAD_SAME_LOWER[] = "SAME_LOWER";
constexpr char PADDING_VALID[] = "VALID";
constexpr char PADDING_EXPLICIT[] = "EXPLICIT";
constexpr char AUTO_PAD_NOT_SET[] = "NOTSET";
constexpr int32_t INPUT_INDEX_X = 0;
constexpr int32_t INPUT_INDEX_FILTER = 1;
constexpr int32_t INPUT_INDEX_OFFSET_W = 3;
constexpr int32_t PORT_INDEX = 0;
constexpr size_t PAD_VALUES = 4;
// A padding has a beginning and an end.
constexpr int64_t PAD_SIDES = 2;
// The stride is also the block size of the rearrangement. The operator needs a block size of at least 2.
constexpr int64_t MIN_STRIDE = 2;
constexpr int64_t MAX_STRIDE = 4;
// The rewrite is only meant for convolutions with few input channels. A channel block of int8 holds twice as
// many channels as one of fp16. The other data types are computed as fp16, so they use the limit of fp16.
constexpr int64_t MAX_INPUT_CHANNELS_FP16 = 8;
constexpr int64_t MAX_INPUT_CHANNELS_INT8 = 16;
// The stride and the dilation of the rewritten convolution.
constexpr int64_t STRIDE_ONE = 1;
constexpr int64_t NO_DILATION = 1;
// A convolution without groups.
constexpr int64_t NO_GROUPS = 1;
// The dimension that is not known, and the numbers of values in the lists of the attributes.
constexpr int64_t DIM_UNKNOWN = -1;
constexpr size_t NCHW_DIMS = 4;
constexpr size_t HW_STRIDES = 2;
constexpr size_t NCHW_STRIDES = 4;
constexpr size_t FZ_DIMS = 4;
// The positions in the lists of the NCHW layout and of the paddings.
constexpr size_t DIM_N = 0;
constexpr size_t DIM_C = 1;
constexpr size_t DIM_H = 2;
constexpr size_t DIM_W = 3;
// The positions in a list of the strides of the height and the width only.
constexpr size_t HW_DIM_H = 0;
constexpr size_t HW_DIM_W = 1;
constexpr size_t PAD_TOP = 0;
constexpr size_t PAD_BOTTOM = 1;
constexpr size_t PAD_LEFT = 2;
constexpr size_t PAD_RIGHT = 3;
// The positions in the four dimensions of the FZ layout [k1, n1, n0, c0].
constexpr size_t FZ_DIM_K1 = 0;
constexpr size_t FZ_DIM_N1 = 1;
constexpr size_t FZ_DIM_N0 = 2;
constexpr size_t FZ_DIM_C0 = 3;
// The size of one element in bytes.
constexpr int64_t INT8_BYTES = 1;
constexpr int64_t FP16_BYTES = 2;
constexpr int64_t FP32_BYTES = 4;
// The cube loads the channels in blocks of this many bytes.
constexpr int64_t CUBE_C0_BYTES = 32;
// n0 of the FZ layout of the weight.
constexpr int64_t WEIGHT_FZ_N0 = 16;
const std::set<std::string> SUPPORTED_ARCHS = {"5162"};

int64_t CeilDiv(int64_t value, int64_t divisor) { return (value + divisor - 1) / divisor; }

// The size of one element of a data type in bytes. It is 0 for a data type that is not handled.
int64_t ElementSize(DataType dtype)
{
    switch (dtype) {
        case DT_INT8:
        case DT_UINT8:
            return INT8_BYTES;
        case DT_FLOAT16:
        case DT_BF16:
            return FP16_BYTES;
        case DT_FLOAT:
            return FP32_BYTES;
        default:
            return 0;
    }
}

// Division of a possibly negative value that rounds towards negative infinity.
int64_t FloorDiv(int64_t value, int64_t divisor)
{
    const int64_t quotient = value / divisor;
    return (value % divisor != 0 && value < 0) ? (quotient - 1) : quotient;
}

// One spatial axis of the convolution.
struct AxisPlan {
    int64_t srcPadBegin = 0; // Padding at the beginning of the axis before the rewrite
    int64_t lowIndex = 0;    // Window position of the tap with the smallest index
    int64_t kernel = 0;      // Taps of the kernel after the rewrite
    int64_t size = 0;        // Extent of the rearranged input on this axis
    int64_t padBegin = 0;    // Padding at the beginning of the axis after the rewrite
    int64_t padEnd = 0;      // Padding at the end of the axis after the rewrite
    int64_t outSize = 0;     // Output positions on the axis
};

// The parameters of the convolution after the rewrite.
struct RewritePlan {
    int64_t batch = 0;
    int64_t xChannels = 0; // All input channels
    int64_t cin = 0;       // Input channels
    int64_t cout = 0;
    int64_t kernelH = 0;
    int64_t kernelW = 0;
    int64_t elementSize = 0;
    // The element size that the cube works with. The framework converts the data types after the rewrite, and
    // every data type other than int8 is computed as fp16.
    int64_t cubeElementSize = 0;
    int64_t stride = MIN_STRIDE;                 // Also the block size of the rearrangement
    int64_t blockArea = MIN_STRIDE * MIN_STRIDE; // The channels that replace one input channel
    // The weight is in NCHW or in the FZ layout [k1, n1, n0, c0].
    bool filterIsFz = false;
    int64_t fzN1 = 0; // n1 of the source weight
    int64_t fzC0 = 0; // c0 of the source weight
    std::vector<int64_t> newWeightShape;
    AxisPlan height;
    AxisPlan width;
    std::vector<int64_t> strides;
    // The descriptions of the input and of the weight before the rewrite.
    TensorDesc xDesc;
    TensorDesc weightDesc;
};

// The tap i of the output position r reads the input position s * r + i - pad. With i - pad = s * a + b, that is
// the position r + a of the block b, so the tap becomes the tap a of the channel b of the rearranged input.
bool PlanAxis(int64_t size, int64_t padBegin, int64_t padEnd, int64_t kernel, int64_t stride, AxisPlan& plan)
{
    if (size <= 0 || kernel <= 0 || padBegin < 0 || padEnd < 0 || size % stride != 0) {
        return false;
    }
    const int64_t outSize = FloorDiv(size + padBegin + padEnd - kernel, stride) + 1;
    if (outSize <= 0) {
        return false;
    }
    plan.srcPadBegin = padBegin;
    plan.outSize = outSize;
    plan.lowIndex = FloorDiv(-padBegin, stride);
    plan.kernel = FloorDiv(kernel - 1 - padBegin, stride) - plan.lowIndex + 1;
    plan.size = size / stride;
    plan.padBegin = -plan.lowIndex;
    // The new convolution has stride 1. Its paddings are chosen so that the output keeps its size.
    plan.padEnd = outSize - plan.size - plan.padBegin + plan.kernel - 1;
    return plan.padEnd >= 0;
}

// The rewrite pays off when the cube multiplies fewer padded channel blocks and fewer taps. The channels of
// the cube are counted with the element size of the data type that the convolution is computed with.
bool HasFewerMultiplications(const RewritePlan& plan)
{
    const int64_t srcBlocks = CeilDiv(plan.cin * plan.cubeElementSize, CUBE_C0_BYTES);
    const int64_t dstBlocks = CeilDiv(plan.cin * plan.blockArea * plan.cubeElementSize, CUBE_C0_BYTES);
    return dstBlocks * plan.height.kernel * plan.width.kernel < srcBlocks * plan.kernelH * plan.kernelW;
}

// The stride of the height and the width when they are the same and within the limits, or 0.
int64_t GetHwStride(int64_t strideH, int64_t strideW)
{
    return (strideH >= MIN_STRIDE && strideH <= MAX_STRIDE && strideW == strideH) ? strideH : 0;
}

// Returns the stride of the height and the width, or 0 when they differ, are out of the limits, or the stride of
// the batch or of the channels is not 1.
int64_t GetStride(const std::vector<int64_t>& strides)
{
    if (strides.size() == HW_STRIDES) {
        return GetHwStride(strides[HW_DIM_H], strides[HW_DIM_W]);
    }
    // A list of four strides also holds the batch and the channel stride.
    if (strides.size() == NCHW_STRIDES && strides[DIM_N] == STRIDE_ONE && strides[DIM_C] == STRIDE_ONE) {
        return GetHwStride(strides[DIM_H], strides[DIM_W]);
    }
    return 0;
}

bool AreAllOnes(const std::vector<int64_t>& values)
{
    return !values.empty() &&
           std::all_of(values.begin(), values.end(), [](int64_t value) { return value == NO_DILATION; });
}

bool HasPositiveDims(const std::vector<int64_t>& dims, size_t dimCount)
{
    return dims.size() == dimCount && std::all_of(dims.begin(), dims.end(), [](int64_t dim) { return dim > 0; });
}

// The channels and the spatial sizes have to be known, the batch size may be dynamic.
bool HasKnownInputDims(const std::vector<int64_t>& dims)
{
    return dims.size() == NCHW_DIMS && (dims[DIM_N] > 0 || dims[DIM_N] == DIM_UNKNOWN) && dims[DIM_C] > 0 &&
           dims[DIM_H] > 0 && dims[DIM_W] > 0;
}

// The base format of a tensor. The format of a tensor carries additional information in its high bits.
Format TensorFormat(const TensorDesc& desc)
{
    return static_cast<Format>(ge::GetPrimaryFormat(static_cast<int32_t>(desc.GetFormat())));
}

// The format of a tensor may be ND, which does not name a layout. A tensor that the rewrite creates is stored
// in the NCHW layout, so its format is set to NCHW. The format of a tensor with a named layout is kept.
void UseNchwLayout(TensorDesc& desc)
{
    if (TensorFormat(desc) == FORMAT_ND) {
        desc.SetFormat(FORMAT_NCHW);
        desc.SetOriginFormat(FORMAT_NCHW);
    }
}

// Formats a list of numbers for a log line.
std::string JoinNumbers(const std::vector<int64_t>& values)
{
    std::string text = "[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            text += ",";
        }
        text += std::to_string(values[i]);
    }
    return text + "]";
}

// Reads the chip version that the platform information carries.
std::string GetNpuArch()
{
    fe::PlatFormInfos platformInfo;
    fe::OptionalInfos optionalInfo;
    std::string arch = "unknown";
    if (fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) == SUCCESS) {
        (void)platformInfo.GetPlatformRes("version", "NpuArch", arch);
    }
    return arch;
}

// The padding of one axis for the SAME modes, derived the way the shape inference of the convolution does it.
void SamePads(int64_t inSize, int64_t kernel, int64_t stride, bool extraAtBegin, int64_t& padBegin, int64_t& padEnd)
{
    const int64_t tails = inSize % stride;
    int64_t pad = tails > 0 ? kernel - tails : kernel - stride;
    pad = std::max(pad, static_cast<int64_t>(0));
    const int64_t half = pad / PAD_SIDES;
    const int64_t extra = pad % PAD_SIDES;
    padBegin = extraAtBegin ? half + extra : half;
    padEnd = extraAtBegin ? half : half + extra;
}

// The padding of Conv2D comes from "pads", unless "padding" or "auto_pad" asks for the SAME or the VALID
// padding. The shape inference ignores "pads" then, so the pads in effect are derived the same way here. The
// attribute "padding" is applied first and "auto_pad" last, as in the shape inference.
bool GetEffectivePads(const GNode& conv, int64_t stride, int64_t inHeight, int64_t inWidth, int64_t kernelH,
                      int64_t kernelW, std::vector<int64_t>& pads)
{
    const auto applyMode = [&pads, stride, inHeight, inWidth, kernelH, kernelW](const char* mode) -> bool {
        if (mode == nullptr) {
            return false;
        }
        const bool extraAtBegin = strcmp(mode, AUTO_PAD_SAME_LOWER) == 0;
        if (strcmp(mode, PADDING_SAME) == 0 || strcmp(mode, AUTO_PAD_SAME_UPPER) == 0 || extraAtBegin) {
            SamePads(inHeight, kernelH, stride, extraAtBegin, pads[PAD_TOP], pads[PAD_BOTTOM]);
            SamePads(inWidth, kernelW, stride, extraAtBegin, pads[PAD_LEFT], pads[PAD_RIGHT]);
        } else if (strcmp(mode, PADDING_VALID) == 0) {
            pads.assign(PAD_VALUES, 0);
        } else if (strlen(mode) > 0 && strcmp(mode, PADDING_EXPLICIT) != 0 && strcmp(mode, AUTO_PAD_NOT_SET) != 0) {
            return false;
        }
        return true;
    };
    AscendString padding;
    AscendString autoPad;
    // The value of an attribute is only read when the convolution has the attribute.
    bool applied = true;
    if (conv.GetAttr(PADDING_ATTR, padding) == GRAPH_SUCCESS) {
        // The attribute "padding" only has the modes EXPLICIT, SAME and VALID.
        const char* mode = padding.GetString();
        const bool known = mode != nullptr && (strlen(mode) == 0 || strcmp(mode, PADDING_SAME) == 0 ||
                                               strcmp(mode, PADDING_VALID) == 0 || strcmp(mode, PADDING_EXPLICIT) == 0);
        applied = known && applyMode(mode);
    }
    if (applied && conv.GetAttr(AUTO_PAD_ATTR, autoPad) == GRAPH_SUCCESS) {
        applied = applyMode(autoPad.GetString());
    }
    return applied;
}

// The name of a node for the logs. It is a placeholder when the name cannot be read.
const char* NodeName(const GNode& node, AscendString& name)
{
    return (node.GetName(name) == GRAPH_SUCCESS && name.GetString() != nullptr) ? name.GetString() : UNKNOWN_NAME;
}

// Whether the node is an AscendQuant node.
bool IsQuantNode(const GNodePtr& node)
{
    AscendString type;
    return node != nullptr && node->GetType(type) == GRAPH_SUCCESS && type == ASCEND_QUANT;
}

// Checks whether the convolution is rewritten and derives the parameters of the rewritten one. The reason is
// logged when a convolution is left unchanged. The weight is the value of the constant that the convolution
// reads.
bool MakePlan(GNode& conv, const Tensor& weight, RewritePlan& plan)
{
    AscendString convName;
    const char* name = NodeName(conv, convName);

    FUSION_PASS_CHECK(conv.GetAttr("strides", plan.strides) != GRAPH_SUCCESS,
                      OP_LOGD(name, "Get strides attr failed, no rewrite."), return false);
    plan.stride = GetStride(plan.strides);
    if (plan.stride == 0) {
        OP_LOGD(name,
                "Strides [%s] must be [%ld] to [%ld] in height and width and [1] in batch and channels, no "
                "rewrite.",
                JoinNumbers(plan.strides).c_str(), MIN_STRIDE, MAX_STRIDE);
        return false;
    }
    plan.blockArea = plan.stride * plan.stride;
    std::vector<int64_t> pads;
    std::vector<int64_t> dilations;
    int64_t groups = NO_GROUPS;
    AscendString dataFormat(DATA_FORMAT_NCHW);
    FUSION_PASS_CHECK(conv.GetAttr("pads", pads) != GRAPH_SUCCESS, OP_LOGD(name, "Get pads attr failed, no rewrite."),
                      return false);
    if (pads.size() != PAD_VALUES) {
        OP_LOGD(name, "Pads size [%zu] is not [%zu], no rewrite.", pads.size(), PAD_VALUES);
        return false;
    }
    FUSION_PASS_CHECK(conv.GetAttr("dilations", dilations) != GRAPH_SUCCESS,
                      OP_LOGD(name, "Get dilations attr failed, no rewrite."), return false);
    if (!AreAllOnes(dilations)) {
        OP_LOGD(name, "Dilations [%s] are not all 1, no rewrite.", JoinNumbers(dilations).c_str());
        return false;
    }
    (void)conv.GetAttr("groups", groups);
    if (groups < NO_GROUPS) {
        OP_LOGD(name, "Groups [%ld] are invalid, no rewrite.", groups);
        return false;
    }
    if (groups != NO_GROUPS) {
        // The weight of a grouped convolution lies on the diagonal of its merged groups, so the rewrite does
        // not reduce the multiplications.
        OP_LOGD(name, "A grouped convolution with groups [%ld] does not gain from the rewrite, no rewrite.", groups);
        return false;
    }
    FUSION_PASS_CHECK(conv.GetAttr("data_format", dataFormat) != GRAPH_SUCCESS,
                      OP_LOGD(name, "Get data_format attr failed, no rewrite."), return false);
    if (!(dataFormat == DATA_FORMAT_NCHW)) {
        const char* formatText = dataFormat.GetString();
        OP_LOGD(name, "Data format [%s] is not NCHW, no rewrite.", formatText != nullptr ? formatText : "");
        return false;
    }
    // A weight offset would turn the zero taps of the rewritten weight into weights that are not zero, so a
    // convolution whose optional input offset_w is connected is not rewritten. The input is found by its name.
    int32_t offsetWIndex = -1;
    (void)conv.GetInputIndexByName(INPUT_NAME_OFFSET_W, offsetWIndex);
    if (offsetWIndex < 0 && conv.GetInputsSize() > static_cast<size_t>(INPUT_INDEX_OFFSET_W)) {
        offsetWIndex = INPUT_INDEX_OFFSET_W;
    }
    if (offsetWIndex >= 0 && conv.GetInDataNodesAndPortIndexs(offsetWIndex).first != nullptr) {
        OP_LOGD(name, "The optional input offset_w is connected, no rewrite.");
        return false;
    }
    // The AscendQuant node in front of the convolution is rewritten in place, so its output may only feed the
    // convolution.
    const auto xProducer = conv.GetInDataNodesAndPortIndexs(INPUT_INDEX_X);
    if (IsQuantNode(xProducer.first)) {
        const auto consumers = xProducer.first->GetOutDataNodesAndPortIndexs(PORT_INDEX);
        AscendString consumerName;
        const bool feedsOnlyThisConv = consumers.size() == 1 && consumers[0].second == INPUT_INDEX_X &&
                                       consumers[0].first->GetName(consumerName) == GRAPH_SUCCESS &&
                                       consumerName == name;
        if (!feedsOnlyThisConv) {
            OP_LOGD(name, "The AscendQuant node has [%zu] consumers, no rewrite.", consumers.size());
            return false;
        }
    }
    FUSION_PASS_CHECK(conv.GetInputDesc(INPUT_INDEX_X, plan.xDesc) != GRAPH_SUCCESS,
                      OP_LOGE(name, "Get input desc failed, input index [%d].", INPUT_INDEX_X), return false);
    FUSION_PASS_CHECK(conv.GetInputDesc(INPUT_INDEX_FILTER, plan.weightDesc) != GRAPH_SUCCESS,
                      OP_LOGE(name, "Get input desc failed, input index [%d].", INPUT_INDEX_FILTER), return false);
    const DataType xType = plan.xDesc.GetDataType();
    const Format xFormat = TensorFormat(plan.xDesc);
    const Format filterFormat = TensorFormat(plan.weightDesc);
    if (plan.weightDesc.GetDataType() != xType) {
        OP_LOGD(name, "Filter dtype [%d] is not the x dtype [%d], no rewrite.",
                static_cast<int>(plan.weightDesc.GetDataType()), static_cast<int>(xType));
        return false;
    }
    // The layout of the tensors is NCHW, which the attribute "data_format" says. The format of the description
    // may also be ND, which does not name a layout.
    if (xFormat != FORMAT_NCHW && xFormat != FORMAT_ND) {
        OP_LOGD(name, "X format [%d] is not NCHW, no rewrite.", static_cast<int>(xFormat));
        return false;
    }
    // The weight is rewritten in the NCHW layout, or in the FZ layout [k1, n1, n0, c0] that the cube reads.
    const bool filterFz = filterFormat == FORMAT_FRACTAL_Z;
    if (!(filterFz || filterFormat == FORMAT_NCHW || filterFormat == FORMAT_ND)) {
        OP_LOGD(name, "Filter format [%d] is not NCHW or FZ, no rewrite.", static_cast<int>(filterFormat));
        return false;
    }
    // Only static shapes are rewritten, the batch may be dynamic.
    // The FZ layout of the weight does not show the kernel size. It comes from the origin shape.
    const std::vector<int64_t> xDims = plan.xDesc.GetShape().GetDims();
    const std::vector<int64_t> filterDims = filterFz ? plan.weightDesc.GetOriginShape().GetDims() :
                                                       plan.weightDesc.GetShape().GetDims();
    const std::vector<int64_t> fzDims = filterFz ? plan.weightDesc.GetShape().GetDims() : std::vector<int64_t>{};
    if (!HasKnownInputDims(xDims)) {
        OP_LOGD(name, "X shape [%s] must have a known batch, channels, height and width, no rewrite.",
                JoinNumbers(xDims).c_str());
        return false;
    }
    // The rearrangement moves blocks of the size of the stride into the channels.
    if (xDims[DIM_H] % plan.stride != 0 || xDims[DIM_W] % plan.stride != 0) {
        OP_LOGD(name, "X shape [%s]: the height and the width must be divisible by the stride [%ld], no rewrite.",
                JoinNumbers(xDims).c_str(), plan.stride);
        return false;
    }
    if (!HasPositiveDims(filterDims, NCHW_DIMS)) {
        OP_LOGD(name, "Filter shape [%s] is not an NCHW shape of positive sizes, no rewrite.",
                JoinNumbers(filterDims).c_str());
        return false;
    }
    plan.batch = xDims[DIM_N];
    plan.xChannels = xDims[DIM_C];
    plan.cout = filterDims[DIM_N];
    // The filter holds all input channels, because the convolution has no groups.
    plan.cin = filterDims[DIM_C];
    plan.kernelH = filterDims[DIM_H];
    plan.kernelW = filterDims[DIM_W];
    if (plan.cin != plan.xChannels) {
        OP_LOGD(name, "Filter channels [%ld] are not the x channels [%ld], no rewrite.", plan.cin, plan.xChannels);
        return false;
    }
    // Convolutions with more channels do not gain enough to pay for the rearrangement.
    const int64_t maxChannels = (xType == DT_INT8 || xType == DT_UINT8) ? MAX_INPUT_CHANNELS_INT8 :
                                                                          MAX_INPUT_CHANNELS_FP16;
    if (plan.cin > maxChannels) {
        OP_LOGD(name, "Input channels [%ld] are more than the [%ld] supported for the dtype [%d], no rewrite.",
                plan.cin, maxChannels, static_cast<int>(xType));
        return false;
    }
    // The size of the data has to match the layout of the weight, because the rewrite reads the weight in
    // that layout.
    const int64_t elementSize = ElementSize(plan.weightDesc.GetDataType());
    if (elementSize == 0) {
        OP_LOGD(name, "The weight data of [%zu] bytes has an unsupported data type, no rewrite.", weight.GetSize());
        return false;
    }
    int64_t elements = plan.cout * plan.cin * plan.kernelH * plan.kernelW;
    if (filterFz) {
        // The weight is stored in the FZ layout [k1, n1, n0, c0].
        plan.fzC0 = CUBE_C0_BYTES / elementSize;
        const int64_t k1 = CeilDiv(plan.cin, plan.fzC0) * plan.kernelH * plan.kernelW;
        plan.fzN1 = CeilDiv(plan.cout, WEIGHT_FZ_N0);
        elements = k1 * plan.fzN1 * WEIGHT_FZ_N0 * plan.fzC0;
        plan.filterIsFz = fzDims.size() == FZ_DIMS && fzDims[FZ_DIM_K1] == k1 && fzDims[FZ_DIM_N1] == plan.fzN1 &&
                          fzDims[FZ_DIM_N0] == WEIGHT_FZ_N0 && fzDims[FZ_DIM_C0] == plan.fzC0;
    }
    if (weight.GetSize() != static_cast<size_t>(elements * elementSize) || (filterFz && !plan.filterIsFz)) {
        OP_LOGD(name,
                "The weight data of [%zu] bytes does not match the weight of the shape %s in the format [%d], no "
                "rewrite.",
                weight.GetSize(), JoinNumbers(filterDims).c_str(), static_cast<int>(filterFormat));
        return false;
    }
    // Every data type is computed as fp16 on the cube, except int8.
    plan.elementSize = elementSize;
    plan.cubeElementSize = (elementSize == INT8_BYTES) ? INT8_BYTES : FP16_BYTES;
    if (!GetEffectivePads(conv, plan.stride, xDims[DIM_H], xDims[DIM_W], plan.kernelH, plan.kernelW, pads)) {
        OP_LOGD(name, "The padding mode is not supported, no rewrite.");
        return false;
    }
    if (!PlanAxis(xDims[DIM_H], pads[PAD_TOP], pads[PAD_BOTTOM], plan.kernelH, plan.stride, plan.height)) {
        OP_LOGD(name, "The padding [%ld,%ld] on the height does not fit the kernel [%ld], no rewrite.", pads[PAD_TOP],
                pads[PAD_BOTTOM], plan.kernelH);
        return false;
    }
    if (!PlanAxis(xDims[DIM_W], pads[PAD_LEFT], pads[PAD_RIGHT], plan.kernelW, plan.stride, plan.width)) {
        OP_LOGD(name, "The padding [%ld,%ld] on the width does not fit the kernel [%ld], no rewrite.", pads[PAD_LEFT],
                pads[PAD_RIGHT], plan.kernelW);
        return false;
    }
    // The padding in effect has to produce the output shape of the convolution. A mismatch means that the
    // padding mode in effect is not known here.
    TensorDesc yDesc;
    FUSION_PASS_CHECK(conv.GetOutputDesc(PORT_INDEX, yDesc) != GRAPH_SUCCESS,
                      OP_LOGE(name, "Get output desc failed, output index [%d].", PORT_INDEX), return false);
    const std::vector<int64_t> yDims = yDesc.GetShape().GetDims();
    const bool sizeKnown = yDims.size() == NCHW_DIMS && yDims[DIM_H] > 0 && yDims[DIM_W] > 0;
    if (sizeKnown && (yDims[DIM_H] != plan.height.outSize || yDims[DIM_W] != plan.width.outSize)) {
        OP_LOGD(name,
                "The output shape [%s] does not match the padding in effect, which gives the height and width "
                "[%ld,%ld], no rewrite.",
                JoinNumbers(yDims).c_str(), plan.height.outSize, plan.width.outSize);
        return false;
    }
    if (!HasFewerMultiplications(plan)) {
        OP_LOGD(name,
                "Kernel [%ldx%ld] -> [%ldx%ld] with [%ld] -> [%ld] channels does not reduce the multiplications, no "
                "rewrite.",
                plan.kernelH, plan.kernelW, plan.height.kernel, plan.width.kernel, plan.cin, plan.cin * plan.blockArea);
        return false;
    }
    const int64_t newCin = plan.cin * plan.blockArea;
    plan.newWeightShape = plan.filterIsFz ?
                              std::vector<int64_t>{CeilDiv(newCin, plan.fzC0) * plan.height.kernel * plan.width.kernel,
                                                   plan.fzN1, WEIGHT_FZ_N0, plan.fzC0} :
                              std::vector<int64_t>{plan.cout, newCin, plan.height.kernel, plan.width.kernel};
    return true;
}

// Reads the value of the weight of a convolution. The weight has to come from a node of the type Const or
// Constant, so that a weight that another node still computes is not mistaken for the original weight behind it.
bool GetConstWeight(const GNode& conv, Tensor& value)
{
    const auto producer = conv.GetInDataNodesAndPortIndexs(INPUT_INDEX_FILTER);
    if (producer.first == nullptr) {
        return false;
    }
    AscendString type;
    if (producer.first->GetType(type) != GRAPH_SUCCESS || !(type == CONST_OP || type == CONSTANT_OP)) {
        return false;
    }
    if (producer.first->GetAttr("value", value) == GRAPH_SUCCESS && value.GetData() != nullptr) {
        return true;
    }
    return conv.GetInputConstData(INPUT_INDEX_FILTER, value) == GRAPH_SUCCESS && value.GetData() != nullptr;
}

// Copies one element from one buffer to another. The size of an element is given in bytes.
void CopyElement(const uint8_t* src, size_t srcIndex, uint8_t* dst, size_t dstIndex, int64_t elementSize)
{
    const size_t bytes = static_cast<size_t>(elementSize);
    for (size_t byte = 0; byte < bytes; ++byte) {
        dst[dstIndex * bytes + byte] = src[srcIndex * bytes + byte];
    }
}

// Offset of an element in the FZ layout [k1, n1, n0, c0], counted in elements.
size_t FzOffset(int64_t k1, int64_t n1, int64_t co, int64_t channel, int64_t c0)
{
    return static_cast<size_t>(((k1 * n1 + co / WEIGHT_FZ_N0) * WEIGHT_FZ_N0 + co % WEIGHT_FZ_N0) * c0 + channel % c0);
}

// Size of a weight in the FZ layout, counted in elements.
int64_t FzWeightSize(int64_t cout, int64_t cin, int64_t kh, int64_t kw, int64_t c0)
{
    return CeilDiv(cin, c0) * kh * kw * CeilDiv(cout, WEIGHT_FZ_N0) * WEIGHT_FZ_N0 * c0;
}

// Moves a weight between NCHW [co, c, h, w] and FZ [k1, n1, n0, c0]. The channels padded to full blocks stay
// zero in the FZ layout.
void ConvertWeightLayout(const uint8_t* src, uint8_t* dst, int64_t cout, int64_t cin, int64_t kh, int64_t kw,
                         int64_t c0, bool toFz, int64_t elementSize)
{
    const int64_t n1 = CeilDiv(cout, WEIGHT_FZ_N0);
    for (int64_t co = 0; co < cout; ++co) {
        for (int64_t c = 0; c < cin; ++c) {
            for (int64_t i = 0; i < kh; ++i) {
                for (int64_t j = 0; j < kw; ++j) {
                    const size_t nchw = static_cast<size_t>(((co * cin + c) * kh + i) * kw + j);
                    const size_t fz = FzOffset((c / c0) * kh * kw + i * kw + j, n1, co, c, c0);
                    const size_t from = toFz ? nchw : fz;
                    const size_t to = toFz ? fz : nchw;
                    CopyElement(src, from, dst, to, elementSize);
                }
            }
        }
    }
}

// Builds the weight of the rewritten convolution: with i - pad = s * a + b and j - pad = s * a' + b', the tap
// (i, j) of the channel c moves to the tap (a - lowIndex, a' - lowIndex) of the channel c * s * s + b * s + b'.
// The positions without a source tap stay zero. A weight in FZ is converted to NCHW first and back afterwards.
std::vector<uint8_t> PermuteWeight(const uint8_t* weight, const RewritePlan& plan)
{
    const int64_t elementSize = plan.elementSize;
    const int64_t stride = plan.stride;
    const int64_t blockArea = plan.blockArea;
    const int64_t newCin = plan.cin * blockArea;
    const int64_t newKernelH = plan.height.kernel;
    const int64_t newKernelW = plan.width.kernel;
    const bool isFz = plan.filterIsFz;
    const int64_t c0 = plan.fzC0;

    std::vector<uint8_t> nchw;
    if (isFz) {
        nchw.resize(static_cast<size_t>(plan.cout * plan.cin * plan.kernelH * plan.kernelW * elementSize));
        ConvertWeightLayout(weight, nchw.data(), plan.cout, plan.cin, plan.kernelH, plan.kernelW, c0, false,
                            elementSize);
        weight = nchw.data();
    }
    std::vector<uint8_t> permuted(static_cast<size_t>(plan.cout * newCin * newKernelH * newKernelW * elementSize), 0);
    for (int64_t co = 0; co < plan.cout; ++co) {
        for (int64_t c = 0; c < plan.cin; ++c) {
            for (int64_t i = 0; i < plan.kernelH; ++i) {
                const int64_t row = i - plan.height.srcPadBegin;
                const int64_t rowBlock = FloorDiv(row, stride);
                const int64_t rowTap = rowBlock - plan.height.lowIndex;
                const int64_t rowRemainder = row - stride * rowBlock;
                for (int64_t j = 0; j < plan.kernelW; ++j) {
                    const int64_t col = j - plan.width.srcPadBegin;
                    const int64_t colBlock = FloorDiv(col, stride);
                    const int64_t colTap = colBlock - plan.width.lowIndex;
                    const int64_t colRemainder = col - stride * colBlock;
                    const size_t src = static_cast<size_t>(((co * plan.cin + c) * plan.kernelH + i) * plan.kernelW + j);
                    const size_t dst = static_cast<size_t>(
                        ((co * newCin + c * blockArea + rowRemainder * stride + colRemainder) * newKernelH + rowTap) *
                            newKernelW +
                        colTap);
                    CopyElement(weight, src, permuted.data(), dst, elementSize);
                }
            }
        }
    }
    if (!isFz) {
        return permuted;
    }
    std::vector<uint8_t> result(
        static_cast<size_t>(FzWeightSize(plan.cout, newCin, newKernelH, newKernelW, c0) * elementSize), 0);
    ConvertWeightLayout(permuted.data(), result.data(), plan.cout, newCin, newKernelH, newKernelW, c0, true,
                        elementSize);
    return result;
}

// Removes a constant weight that no node reads anymore. A failure only leaves the node in the graph.
void RemoveUnusedWeight(Graph& graph, GNode& weight, const char* convName)
{
    AscendString type;
    if (weight.GetType(type) != GRAPH_SUCCESS || !(type == CONST_OP || type == CONSTANT_OP) ||
        !weight.GetOutDataNodesAndPortIndexs(PORT_INDEX).empty()) {
        return;
    }
    AscendString weightName;
    const char* name = NodeName(weight, weightName);
    if (graph.RemoveNode(weight) != GRAPH_SUCCESS) {
        OP_LOGW(convName, "Remove the replaced weight node [%s] failed, the node stays in the graph.", name);
        return;
    }
    OP_LOGD(convName, "The replaced weight node [%s] is removed.", name);
}

// Inserts the rearrangement and the permuted weight in front of the convolution and updates its attributes. In
// front of an AscendQuant node it is inserted before that node, so that the quantization fusion still finds it.
bool RewriteConv(const char* name, Graph& graph, GNode& conv, const RewritePlan& plan,
                 const std::vector<uint8_t>& permutedWeight)
{
    const TensorDesc& xDesc = plan.xDesc;
    const TensorDesc& filterDesc = plan.weightDesc;
    const auto xProducer = conv.GetInDataNodesAndPortIndexs(INPUT_INDEX_X);
    const auto filterProducer = conv.GetInDataNodesAndPortIndexs(INPUT_INDEX_FILTER);
    FUSION_PASS_CHECK(xProducer.first == nullptr || filterProducer.first == nullptr,
                      OP_LOGE(name, "Get the producers of the inputs failed."), return false);
    // The node in front of which the rearrangement is inserted.
    const bool fromQuant = IsQuantNode(xProducer.first);
    GNode& consumer = fromQuant ? *xProducer.first : conv;
    const auto consumerSource = consumer.GetInDataNodesAndPortIndexs(PORT_INDEX);
    FUSION_PASS_CHECK(consumerSource.first == nullptr, OP_LOGE(name, "Get the producer of the input failed."),
                      return false);
    TensorDesc consumerInputDesc;
    FUSION_PASS_CHECK(consumer.GetInputDesc(PORT_INDEX, consumerInputDesc) != GRAPH_SUCCESS,
                      OP_LOGE(name, "Get input desc failed, input index [%d].", PORT_INDEX), return false);
    const std::string prefix = std::string(name) + "_space_to_depth";
    const std::string weightName = prefix + "_weight";
    // Every input channel becomes the channels of one block of the rearranged input.
    const int64_t rearrangedChannels = plan.xChannels * plan.blockArea;
    const Shape rearrangedShape(Shape({plan.batch, rearrangedChannels, plan.height.size, plan.width.size}));

    // The quantization node changes the data type, so its input and output need separate descriptions.
    TensorDesc rearrangedDesc = consumerInputDesc;
    rearrangedDesc.SetShape(rearrangedShape);
    rearrangedDesc.SetOriginShape(rearrangedShape);
    UseNchwLayout(rearrangedDesc);
    TensorDesc convXDesc = xDesc;
    convXDesc.SetShape(rearrangedShape);
    convXDesc.SetOriginShape(rearrangedShape);
    UseNchwLayout(convXDesc);
    GNode rearranged = CompliantNodeBuilder(&graph)
                           .OpType(SPACE_TO_DEPTH)
                           .Name(prefix.c_str())
                           .IrDefInputs({{IR_INPUT_X, CompliantNodeBuilder::kEsIrInputRequired, ""}})
                           .IrDefOutputs({{IR_OUTPUT_Y, CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                           .Build();
    int64_t blockSize = plan.stride;
    AscendString dataFormat(DATA_FORMAT_NCHW);
    FUSION_PASS_CHECK(rearranged.UpdateInputDesc(PORT_INDEX, consumerInputDesc) != GRAPH_SUCCESS ||
                          rearranged.UpdateOutputDesc(PORT_INDEX, rearrangedDesc) != GRAPH_SUCCESS ||
                          rearranged.SetAttr("block_size", blockSize) != GRAPH_SUCCESS ||
                          rearranged.SetAttr("data_format", dataFormat) != GRAPH_SUCCESS,
                      OP_LOGE(name, "Set up the SpaceToDepth node [%s] failed.", prefix.c_str()), return false);

    // The weight keeps its layout, NCHW or FZ. The origin shape describes it as NCHW.
    TensorDesc weightDesc = filterDesc;
    weightDesc.SetShape(Shape(plan.newWeightShape));
    weightDesc.SetOriginShape(Shape({plan.cout, plan.cin * plan.blockArea, plan.height.kernel, plan.width.kernel}));
    UseNchwLayout(weightDesc);
    GNode newWeight = CompliantNodeBuilder(&graph)
                          .OpType(CONST_OP)
                          .Name(weightName.c_str())
                          .IrDefOutputs({{IR_OUTPUT_Y, CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                          .Build();
    Tensor weightTensor(weightDesc, permutedWeight);
    FUSION_PASS_CHECK(newWeight.UpdateOutputDesc(PORT_INDEX, weightDesc) != GRAPH_SUCCESS ||
                          newWeight.SetAttr("value", weightTensor) != GRAPH_SUCCESS,
                      OP_LOGE(name, "Set up the weight node [%s] failed.", weightName.c_str()), return false);

    std::vector<int64_t> newStrides(plan.strides.size(), STRIDE_ONE);
    std::vector<int64_t> newPads = {plan.height.padBegin, plan.height.padEnd, plan.width.padBegin, plan.width.padEnd};
    // The shape inference would derive the padding from these attributes again, so they are reset when the
    // convolution has them.
    AscendString padding;
    AscendString autoPad;
    const bool hasPadding = conv.GetAttr(PADDING_ATTR, padding) == GRAPH_SUCCESS;
    const bool hasAutoPad = conv.GetAttr(AUTO_PAD_ATTR, autoPad) == GRAPH_SUCCESS;
    AscendString explicitPadding(PADDING_EXPLICIT);
    AscendString notSet(AUTO_PAD_NOT_SET);
    FUSION_PASS_CHECK(conv.SetAttr("strides", newStrides) != GRAPH_SUCCESS ||
                          conv.SetAttr("pads", newPads) != GRAPH_SUCCESS ||
                          (hasPadding && conv.SetAttr(PADDING_ATTR, explicitPadding) != GRAPH_SUCCESS) ||
                          (hasAutoPad && conv.SetAttr(AUTO_PAD_ATTR, notSet) != GRAPH_SUCCESS),
                      OP_LOGE(name, "Update the attributes of the convolution failed."), return false);

    const bool sourceRemoved = graph.RemoveEdge(*consumerSource.first, consumerSource.second, consumer, PORT_INDEX) ==
                               GRAPH_SUCCESS;
    const bool filterRemoved = graph.RemoveEdge(*filterProducer.first, filterProducer.second, conv,
                                                INPUT_INDEX_FILTER) == GRAPH_SUCCESS;
    const bool edgesSwapped = sourceRemoved && filterRemoved &&
                              graph.AddDataEdge(*consumerSource.first, consumerSource.second, rearranged, PORT_INDEX) ==
                                  GRAPH_SUCCESS &&
                              graph.AddDataEdge(rearranged, PORT_INDEX, consumer, PORT_INDEX) == GRAPH_SUCCESS &&
                              graph.AddDataEdge(newWeight, PORT_INDEX, conv, INPUT_INDEX_FILTER) == GRAPH_SUCCESS;
    const bool descsUpdated = edgesSwapped && consumer.UpdateInputDesc(PORT_INDEX, rearrangedDesc) == GRAPH_SUCCESS &&
                              conv.UpdateInputDesc(INPUT_INDEX_X, convXDesc) == GRAPH_SUCCESS &&
                              (!fromQuant || consumer.UpdateOutputDesc(PORT_INDEX, convXDesc) == GRAPH_SUCCESS) &&
                              conv.UpdateInputDesc(INPUT_INDEX_FILTER, weightDesc) == GRAPH_SUCCESS;
    if (descsUpdated) {
        RemoveUnusedWeight(graph, *filterProducer.first, name);
        return true;
    }
    // The old edges are put back, and an edge of the new nodes that was added is removed again. The attributes
    // are not put back, because the caller stops the compilation.
    OP_LOGE(name, "Swap the input edges and update the input descriptions failed, the old edges are put back.");
    (void)graph.RemoveEdge(*consumerSource.first, consumerSource.second, rearranged, PORT_INDEX);
    (void)graph.RemoveEdge(rearranged, PORT_INDEX, consumer, PORT_INDEX);
    (void)graph.RemoveEdge(newWeight, PORT_INDEX, conv, INPUT_INDEX_FILTER);
    if (sourceRemoved) {
        (void)graph.AddDataEdge(*consumerSource.first, consumerSource.second, consumer, PORT_INDEX);
    }
    if (filterRemoved) {
        (void)graph.AddDataEdge(*filterProducer.first, filterProducer.second, conv, INPUT_INDEX_FILTER);
    }
    return false;
}
} // namespace

Status Conv2dSpaceToDepthFusionPass::Run(GraphPtr& graph, CustomPassContext& passContext)
{
    (void)passContext;
    if (graph == nullptr || !graph->IsValid()) {
        OP_LOGW(PASS_NAME, "Graph is not valid, no rewrite.");
        return GRAPH_NOT_CHANGED;
    }
    // The cube of the chip pads the few input channels to a full block, which wastes most of its multiplications.
    if (!CheckNpuArch(PASS_NAME, SUPPORTED_ARCHS)) {
        OP_LOGD(PASS_NAME, "Chip [%s] is not supported, no rewrite.", GetNpuArch().c_str());
        return GRAPH_NOT_CHANGED;
    }
    // The convolutions are collected first, because nodes are added while they are processed.
    std::vector<GNode> convNodes;
    for (auto& node : graph->GetDirectNode()) {
        AscendString type;
        if (node.GetType(type) != GRAPH_SUCCESS) {
            OP_LOGW(PASS_NAME, "Get the type of a node failed, the node is skipped.");
            continue;
        }
        if (type == CONV_TYPE) {
            convNodes.push_back(node);
        }
    }
    int32_t changed = 0;
    for (auto conv : convNodes) {
        AscendString convName;
        const char* name = NodeName(conv, convName);
        Tensor weight;
        if (!GetConstWeight(conv, weight)) {
            OP_LOGD(name, "The weight does not come from a constant node that holds data, no rewrite.");
            continue;
        }
        RewritePlan plan;
        if (!MakePlan(conv, weight, plan)) {
            continue;
        }
        if (!RewriteConv(name, *graph, conv, plan, PermuteWeight(weight.GetData(), plan))) {
            return FAILED;
        }
        ++changed;
        OP_LOGI(name,
                "Conv2dSpaceToDepth rewrite done: input channels [%ld] -> [%ld], kernel [%ldx%ld] -> [%ldx%ld], "
                "pads [%ld,%ld,%ld,%ld], strides [%ld] -> [1].",
                plan.xChannels, plan.xChannels * plan.blockArea, plan.kernelH, plan.kernelW, plan.height.kernel,
                plan.width.kernel, plan.height.padBegin, plan.height.padEnd, plan.width.padBegin, plan.width.padEnd,
                plan.stride);
    }
    return changed == 0 ? GRAPH_NOT_CHANGED : SUCCESS;
}

// The rule runs after the shape inference, so that the shapes of the tensors are known.
#if GE_COMPILER_VERSION_NUM >= 90100000
REG_FUSION_PASS(Conv2dSpaceToDepthFusionPass).Stage(CustomPassStage::kAfterInferShape);
#endif

} // namespace ops
