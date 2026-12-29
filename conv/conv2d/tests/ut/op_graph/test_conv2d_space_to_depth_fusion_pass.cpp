/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "platform/platform_info.h"
#include "register/register_custom_pass.h"
#include "../../../../common/tests/ut/op_graph/test_conv_fusion_pass_framework.h"
#include "../../../op_graph/fusion_pass/conv2d_space_to_depth_fusion_pass.h"

namespace {
using namespace ge;
using namespace ge::es;
using test_conv_fusion_framework::SocConfig;

constexpr char CONV_TYPE[] = "Conv2D";
constexpr char SPACE_TO_DEPTH[] = "SpaceToDepth";
constexpr char CONST_OP[] = "Const";
constexpr char ASCEND_QUANT[] = "AscendQuant";
// A node of another type that still computes the weight, so that the weight does not come from a constant.
constexpr char WEIGHT_HOST_TYPE[] = "Mul";
constexpr int32_t INPUT_INDEX_X = 0;
constexpr int32_t INPUT_INDEX_FILTER = 1;
constexpr int32_t INPUT_INDEX_WEIGHT = 1; // The graph input of a weight that is not a constant
constexpr int32_t INPUT_INDEX_OFFSET_W = 3;
constexpr int32_t PORT_INDEX = 0;
// The cube loads the channels in blocks of this many bytes. n0 of the FZ layout of a weight.
constexpr int64_t CUBE_C0_BYTES = 32;
constexpr int64_t WEIGHT_FZ_N0 = 16;
// The weight of TapIndexWeight has this kernel. The default case has the stride REARRANGE_BLOCK_SIZE, which is also the
// block size of the rearrangement, and the rewrite gives the kernel REWRITTEN_KERNEL_SIZE.
constexpr int64_t SOURCE_KERNEL_SIZE = 3;
constexpr int64_t REARRANGE_BLOCK_SIZE = 2;
constexpr int64_t REARRANGE_BLOCK_AREA = REARRANGE_BLOCK_SIZE * REARRANGE_BLOCK_SIZE;
constexpr int64_t REWRITTEN_KERNEL_SIZE = 2;
constexpr int64_t SOURCE_TAP_COUNT = SOURCE_KERNEL_SIZE * SOURCE_KERNEL_SIZE;
// The strides of the height and the width at the end of the strides list.
constexpr size_t HW_STRIDE_COUNT = 2;
// The positions in the lists of the NCHW layout and of the paddings.
constexpr size_t DIM_N = 0;
constexpr size_t DIM_C = 1;
constexpr size_t DIM_H = 2;
constexpr size_t DIM_W = 3;
constexpr size_t PAD_TOP = 0;
constexpr size_t PAD_BOTTOM = 1;
constexpr size_t PAD_LEFT = 2;
constexpr size_t PAD_RIGHT = 3;

// One convolution together with the attributes that decide whether it is rewritten.
struct ConvCase {
    DataType xType = DT_FLOAT16;
    DataType weightType = DT_FLOAT16;
    std::vector<int64_t> xShape = {1, 3, 16, 16};
    std::vector<int64_t> weightShape = {2, 3, 3, 3};
    std::vector<int64_t> strides = {1, 1, 2, 2};
    std::vector<int64_t> pads = {1, 1, 1, 1};
    std::vector<int64_t> dilations = {1, 1, 1, 1};
    int64_t groups = 1;
    std::string dataFormat = "NCHW";
    // The padding modes. They stay empty when the convolution does not have the attribute.
    std::string padding;
    std::string autoPad;
    // The output shape of the convolution. It is derived from the pads when it is empty.
    std::vector<int64_t> yShape;
    // True when the weight is a graph input instead of a constant.
    bool constWeight = true;
    // True when the optional input offset_w of the convolution is connected.
    bool withOffsetW = false;
    // True when the constant weight is stored in the FZ layout [k1, n1, n0, c0].
    bool weightFz = false;
    // True when a node of another type sits between the weight constant and the convolution.
    bool weightFromHost = false;
    // True when an AscendQuant node sits between the graph input x and the convolution.
    bool fromQuant = false;
};

// The rule reads the chip version from the global platform information. The state from before the tests is
// restored after every test, so that the tests do not depend on their order. The types come from the manager,
// because its members of similar names have different types.
struct PlatformState {
    decltype(fe::PlatformInfoManager::Instance().platform_infos_map_) platformInfos;
    decltype(fe::PlatformInfoManager::Instance().platform_info_map_) platformInfo;
    decltype(fe::PlatformInfoManager::Instance().opti_compilation_info_) optionalInfo;
};

PlatformState& GetPlatformStateBeforeTests()
{
    static PlatformState saved = [] {
        PlatformState state;
        state.platformInfos = fe::PlatformInfoManager::Instance().platform_infos_map_;
        state.platformInfo = fe::PlatformInfoManager::Instance().platform_info_map_;
        state.optionalInfo = fe::PlatformInfoManager::Instance().opti_compilation_info_;
        return state;
    }();
    return saved;
}

void RestorePlatformState()
{
    const PlatformState& saved = GetPlatformStateBeforeTests();
    fe::PlatformInfoManager::Instance().platform_infos_map_ = saved.platformInfos;
    fe::PlatformInfoManager::Instance().platform_info_map_ = saved.platformInfo;
    // The setter takes a reference that is not const.
    auto optionalInfo = saved.optionalInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
}

// Sets the platform information of a chip. The chip check of the rules has to find the chip afterwards, so the
// chip version is read the same way the check reads it.
void SetChip(const SocConfig& soc, const char* npuArch)
{
    soc.Apply();
    fe::PlatFormInfos platformInfo;
    fe::OptionalInfos optionalInfo;
    ASSERT_EQ(fe::PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo),
              GRAPH_SUCCESS);
    std::string arch;
    ASSERT_TRUE(platformInfo.GetPlatformRes("version", "NpuArch", arch));
    EXPECT_EQ(arch, npuArch);
}

TensorDesc MakeDesc(DataType dtype, const std::vector<int64_t>& dims)
{
    TensorDesc desc;
    desc.SetDataType(dtype);
    desc.SetShape(Shape(dims));
    desc.SetOriginShape(Shape(dims));
    desc.SetFormat(FORMAT_NCHW);
    desc.SetOriginFormat(FORMAT_NCHW);
    return desc;
}

std::vector<int64_t> GetDims(const TensorDesc& desc) { return desc.GetShape().GetDims(); }

int64_t ElementSize(DataType dtype)
{
    if (dtype == DT_INT8) {
        return 1;
    }
    return dtype == DT_FLOAT ? 4 : 2;
}

int64_t CeilDiv(int64_t value, int64_t divisor) { return (value + divisor - 1) / divisor; }

// The position of an element of a weight in the FZ layout [k1, n1, n0, c0], counted in elements. n1 is derived
// from the number of the output channels.
int64_t FzIndex(int64_t cout, int64_t c, int64_t i, int64_t j, int64_t kh, int64_t kw, int64_t co, int64_t n0,
                int64_t c0)
{
    const int64_t k = (c / c0) * kh * kw + i * kw + j;
    const int64_t n1 = CeilDiv(cout, n0);
    return ((k * n1 + co / n0) * n0 + co % n0) * c0 + c % c0;
}

// Moves a weight between its NCHW layout [co, c, h, w] and the FZ layout [k1, n1, n0, c0]. The channels that the
// FZ layout pads to full blocks stay zero.
std::vector<uint8_t> ConvertWeightLayout(const std::vector<uint8_t>& src, int64_t cout, int64_t cin, int64_t kh,
                                         int64_t kw, int64_t n0, int64_t c0, bool toFz, int64_t elementSize)
{
    const int64_t nchwSize = cout * cin * kh * kw;
    const int64_t fzSize = CeilDiv(cin, c0) * kh * kw * CeilDiv(cout, n0) * n0 * c0;
    std::vector<uint8_t> dst(static_cast<size_t>((toFz ? fzSize : nchwSize) * elementSize), 0);
    for (int64_t co = 0; co < cout; ++co) {
        for (int64_t c = 0; c < cin; ++c) {
            for (int64_t i = 0; i < kh; ++i) {
                for (int64_t j = 0; j < kw; ++j) {
                    const int64_t nchw = ((co * cin + c) * kh + i) * kw + j;
                    const int64_t fz = FzIndex(cout, c, i, j, kh, kw, co, n0, c0);
                    const int64_t from = toFz ? nchw : fz;
                    const int64_t to = toFz ? fz : nchw;
                    for (int64_t byte = 0; byte < elementSize; ++byte) {
                        dst[static_cast<size_t>(to * elementSize + byte)] = src[static_cast<size_t>(from * elementSize +
                                                                                                    byte)];
                    }
                }
            }
        }
    }
    return dst;
}

// The low byte of every element, which is where TapIndexWeight stores its value.
std::vector<int8_t> LowBytes(const std::vector<uint8_t>& data, int64_t elementSize)
{
    std::vector<int8_t> values;
    for (size_t offset = 0; offset < data.size(); offset += static_cast<size_t>(elementSize)) {
        values.push_back(static_cast<int8_t>(data[offset]));
    }
    return values;
}

// The output size of the convolution of the case on one axis.
int64_t StridedOutSize(int64_t in, int64_t padBegin, int64_t padEnd, int64_t kernel, int64_t stride)
{
    return in < 0 ? -1 : (in + padBegin + padEnd - kernel) / stride + 1;
}

// The weight of a graph input x (index 0) -> conv <- weight, with the attributes of the case.
GraphPtr MakeGraph(const ConvCase& convCase, const std::vector<uint8_t>& weightData)
{
    EsGraphBuilder builder("conv2d_space_to_depth_test");
    // The strides of the height and the width are the last two values of the strides list.
    const int64_t strideH = convCase.strides[convCase.strides.size() - HW_STRIDE_COUNT];
    const int64_t strideW = convCase.strides.back();
    std::vector<int64_t> yShape = {convCase.xShape[DIM_N], convCase.weightShape[DIM_N],
                                   StridedOutSize(convCase.xShape[DIM_H], convCase.pads[PAD_TOP],
                                                  convCase.pads[PAD_BOTTOM], convCase.weightShape[DIM_H], strideH),
                                   StridedOutSize(convCase.xShape[DIM_W], convCase.pads[PAD_LEFT],
                                                  convCase.pads[PAD_RIGHT], convCase.weightShape[DIM_W], strideW)};
    if (!convCase.yShape.empty()) {
        yShape = convCase.yShape;
    }
    auto x = builder.CreateInput(0, "x", convCase.fromQuant ? DT_FLOAT : convCase.xType, FORMAT_NCHW, convCase.xShape);
    auto* graph = builder.GetCGraphBuilder()->GetGraph();
    GNode conv = CompliantNodeBuilder(graph)
                     .OpType(CONV_TYPE)
                     .Name("conv")
                     .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""},
                                   {"filter", CompliantNodeBuilder::kEsIrInputRequired, ""},
                                   {"bias", CompliantNodeBuilder::kEsIrInputOptional, ""},
                                   {"offset_w", CompliantNodeBuilder::kEsIrInputOptional, ""}})
                     .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                     .Build();
    EXPECT_EQ(conv.UpdateOutputDesc(PORT_INDEX, MakeDesc(convCase.xType, yShape)), GRAPH_SUCCESS);
    GNode xSource = *x.GetProducer();
    int32_t xSourcePort = x.GetProducerOutIndex();
    if (convCase.fromQuant) {
        GNode quant = CompliantNodeBuilder(graph)
                          .OpType(ASCEND_QUANT)
                          .Name("quant")
                          .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                          .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                          .Build();
        // The quantization node reads a float input and writes the data type of the input of the convolution.
        EXPECT_EQ(quant.UpdateInputDesc(PORT_INDEX, MakeDesc(DT_FLOAT, convCase.xShape)), GRAPH_SUCCESS);
        EXPECT_EQ(quant.UpdateOutputDesc(PORT_INDEX, MakeDesc(convCase.xType, convCase.xShape)), GRAPH_SUCCESS);
        EXPECT_EQ(AddEdgeAndUpdatePeerDesc(*graph, *x.GetProducer(), x.GetProducerOutIndex(), quant, PORT_INDEX),
                  GRAPH_SUCCESS);
        xSource = quant;
        xSourcePort = PORT_INDEX;
    }
    EXPECT_EQ(AddEdgeAndUpdatePeerDesc(*graph, xSource, xSourcePort, conv, INPUT_INDEX_X), GRAPH_SUCCESS);
    // The rule runs after the shape inference, so the inputs of the convolution have their descriptions.
    EXPECT_EQ(conv.UpdateInputDesc(INPUT_INDEX_X, MakeDesc(convCase.xType, convCase.xShape)), GRAPH_SUCCESS);
    std::vector<EsTensorHolder> outputs;
    if (convCase.withOffsetW) {
        // offset_w is the graph input after the weight when the weight is a graph input as well.
        const int32_t offsetWIndex = convCase.constWeight ? INPUT_INDEX_WEIGHT : INPUT_INDEX_WEIGHT + 1;
        auto offsetW = builder.CreateInput(offsetWIndex, "offset_w", DT_INT32, FORMAT_NCHW,
                                           {convCase.weightShape[DIM_N]});
        EXPECT_EQ(AddEdgeAndUpdatePeerDesc(*graph, *offsetW.GetProducer(), offsetW.GetProducerOutIndex(), conv,
                                           INPUT_INDEX_OFFSET_W),
                  GRAPH_SUCCESS);
    }
    if (convCase.constWeight) {
        TensorDesc weightDesc = MakeDesc(convCase.weightType, convCase.weightShape);
        if (convCase.weightFz) {
            // The storage shape is the FZ layout [k1, n1, n0, c0]. The origin shape stays NCHW.
            const int64_t c0 = CUBE_C0_BYTES / ElementSize(convCase.weightType);
            const int64_t k1 = CeilDiv(convCase.weightShape[DIM_C], c0) * convCase.weightShape[DIM_H] *
                               convCase.weightShape[DIM_W];
            const int64_t n1 = CeilDiv(convCase.weightShape[DIM_N], WEIGHT_FZ_N0);
            weightDesc.SetShape(Shape({k1, n1, WEIGHT_FZ_N0, c0}));
            weightDesc.SetFormat(FORMAT_FRACTAL_Z);
            weightDesc.SetOriginFormat(FORMAT_NCHW);
        }
        GNode weight = CompliantNodeBuilder(graph)
                           .OpType(CONST_OP)
                           .Name("weight")
                           .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                           .Build();
        Tensor weightTensor(weightDesc, weightData);
        EXPECT_EQ(weight.UpdateOutputDesc(PORT_INDEX, weightDesc), GRAPH_SUCCESS);
        EXPECT_EQ(weight.SetAttr("value", weightTensor), GRAPH_SUCCESS);
        GNode weightSource = weight;
        if (convCase.weightFromHost) {
            // The weight reaches the convolution through a node of another type.
            GNode host = CompliantNodeBuilder(graph)
                             .OpType(WEIGHT_HOST_TYPE)
                             .Name("weight_host")
                             .IrDefInputs({{"x", CompliantNodeBuilder::kEsIrInputRequired, ""}})
                             .IrDefOutputs({{"y", CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                             .Build();
            EXPECT_EQ(host.UpdateInputDesc(PORT_INDEX, weightDesc), GRAPH_SUCCESS);
            EXPECT_EQ(host.UpdateOutputDesc(PORT_INDEX, weightDesc), GRAPH_SUCCESS);
            EXPECT_EQ(AddEdgeAndUpdatePeerDesc(*graph, weight, PORT_INDEX, host, PORT_INDEX), GRAPH_SUCCESS);
            weightSource = host;
        }
        EXPECT_EQ(AddEdgeAndUpdatePeerDesc(*graph, weightSource, PORT_INDEX, conv, INPUT_INDEX_FILTER), GRAPH_SUCCESS);
        EXPECT_EQ(conv.UpdateInputDesc(INPUT_INDEX_FILTER, weightDesc), GRAPH_SUCCESS);
    } else {
        auto weight = builder.CreateInput(INPUT_INDEX_WEIGHT, "weight", convCase.weightType, FORMAT_NCHW,
                                          convCase.weightShape);
        EXPECT_EQ(AddEdgeAndUpdatePeerDesc(*graph, *weight.GetProducer(), weight.GetProducerOutIndex(), conv,
                                           INPUT_INDEX_FILTER),
                  GRAPH_SUCCESS);
        EXPECT_EQ(conv.UpdateInputDesc(INPUT_INDEX_FILTER, MakeDesc(convCase.weightType, convCase.weightShape)),
                  GRAPH_SUCCESS);
    }
    std::vector<int64_t> strides = convCase.strides;
    std::vector<int64_t> pads = convCase.pads;
    std::vector<int64_t> dilations = convCase.dilations;
    int64_t groups = convCase.groups;
    AscendString dataFormat(convCase.dataFormat.c_str());
    EXPECT_EQ(conv.SetAttr("strides", strides), GRAPH_SUCCESS);
    EXPECT_EQ(conv.SetAttr("pads", pads), GRAPH_SUCCESS);
    EXPECT_EQ(conv.SetAttr("dilations", dilations), GRAPH_SUCCESS);
    EXPECT_EQ(conv.SetAttr("groups", groups), GRAPH_SUCCESS);
    EXPECT_EQ(conv.SetAttr("data_format", dataFormat), GRAPH_SUCCESS);
    if (!convCase.padding.empty()) {
        AscendString padding(convCase.padding.c_str());
        EXPECT_EQ(conv.SetAttr("padding", padding), GRAPH_SUCCESS);
    }
    if (!convCase.autoPad.empty()) {
        AscendString autoPad(convCase.autoPad.c_str());
        EXPECT_EQ(conv.SetAttr("auto_pad", autoPad), GRAPH_SUCCESS);
    }
    outputs.push_back(EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(conv, PORT_INDEX)));
    return builder.BuildAndReset(outputs);
}

GNodePtr FindNode(const GraphPtr& graph, const char* type)
{
    // The rule looks at the direct nodes of the graph, so the lookup does the same.
    for (auto& node : graph->GetDirectNode()) {
        AscendString nodeType;
        if (node.GetType(nodeType) == GRAPH_SUCCESS && nodeType == type) {
            return std::make_shared<GNode>(node);
        }
    }
    return nullptr;
}

// Weight in which every output channel holds the index of each tap of its input channels plus one, so that
// the permutation can be checked. The kernel is small enough for the values to fit into int8.
std::vector<uint8_t> TapIndexWeight(const ConvCase& convCase)
{
    const int64_t cout = convCase.weightShape[DIM_N];
    const int64_t cin = convCase.weightShape[DIM_C];
    const int64_t kernelH = convCase.weightShape[DIM_H];
    const int64_t kernelW = convCase.weightShape[DIM_W];
    const int64_t elementSize = ElementSize(convCase.weightType);
    const int64_t size = cout * cin * kernelH * kernelW;
    std::vector<uint8_t> weight(static_cast<size_t>(size * elementSize), 0);
    const int64_t taps = kernelH * kernelW;
    for (int64_t channel = 0; channel < cin; ++channel) {
        for (int64_t i = 0; i < kernelH; ++i) {
            for (int64_t j = 0; j < kernelW; ++j) {
                const uint8_t value = static_cast<uint8_t>(channel * taps + i * kernelW + j + 1);
                for (int64_t co = 0; co < cout; ++co) {
                    const int64_t index = ((co * cin + channel) * kernelH + i) * kernelW + j;
                    weight[static_cast<size_t>(index * elementSize)] = value;
                }
            }
        }
    }
    return weight;
}

std::vector<int64_t> GetListAttr(const GNodePtr& node, const char* name)
{
    std::vector<int64_t> values;
    EXPECT_EQ(node->GetAttr(name, values), GRAPH_SUCCESS);
    return values;
}

// Checks the permuted weight built from TapIndexWeight for a 3x3 kernel, stride 2 and padding 1: the taps 0, 1
// and 2 of an axis land on the taps 0, 1 and 1 of the 2x2 kernel after the rewrite, and on the remainders 1, 0
// and 1. cin is the number of input channels.
void ExpectPermutedTaps(const int8_t* values, int64_t cout, int64_t cin)
{
    const int64_t tapOf[SOURCE_KERNEL_SIZE] = {0, 1, 1};
    const int64_t remainderOf[SOURCE_KERNEL_SIZE] = {1, 0, 1};
    const int64_t newCin = cin * REARRANGE_BLOCK_AREA;
    int64_t zeros = 0;
    for (int64_t co = 0; co < cout; ++co) {
        for (int64_t cn = 0; cn < newCin; ++cn) {
            for (int64_t u = 0; u < REWRITTEN_KERNEL_SIZE; ++u) {
                for (int64_t v = 0; v < REWRITTEN_KERNEL_SIZE; ++v) {
                    const int8_t value = values[static_cast<size_t>(
                        ((co * newCin + cn) * REWRITTEN_KERNEL_SIZE + u) * REWRITTEN_KERNEL_SIZE + v)];
                    int64_t expected = 0;
                    for (int64_t i = 0; i < SOURCE_KERNEL_SIZE; ++i) {
                        for (int64_t j = 0; j < SOURCE_KERNEL_SIZE; ++j) {
                            const bool rowMatches = tapOf[i] == u && remainderOf[i] == (cn / REARRANGE_BLOCK_SIZE) %
                                                                                           REARRANGE_BLOCK_SIZE;
                            const bool colMatches = tapOf[j] == v && remainderOf[j] == cn % REARRANGE_BLOCK_SIZE;
                            if (rowMatches && colMatches) {
                                expected = (cn / REARRANGE_BLOCK_AREA) * SOURCE_TAP_COUNT + i * SOURCE_KERNEL_SIZE + j +
                                           1;
                            }
                        }
                    }
                    EXPECT_EQ(static_cast<int32_t>(value), expected)
                        << "co " << co << ", channel " << cn << ", tap " << u << "x" << v;
                    zeros += (value == 0) ? 1 : 0;
                }
            }
        }
    }
    // The taps of each input channel fill SOURCE_TAP_COUNT of its REARRANGE_BLOCK_AREA * REWRITTEN_KERNEL_SIZE *
    // REWRITTEN_KERNEL_SIZE positions.
    EXPECT_EQ(zeros,
              cout * cin * (REARRANGE_BLOCK_AREA * REWRITTEN_KERNEL_SIZE * REWRITTEN_KERNEL_SIZE - SOURCE_TAP_COUNT));
}
} // namespace

// Every test sets the platform information of the chip. The state from before the tests is restored afterwards.
class Conv2dSpaceToDepthFusionPassTest : public testing::Test {
protected:
    void SetUp() override { (void)GetPlatformStateBeforeTests(); }

    void TearDown() override { RestorePlatformState(); }
};

// With padding 1 the taps 0, 1 and 2 of an axis land on the taps 0, 1 and 1 of the new kernel and on the
// parities 1, 0 and 1.
TEST_F(Conv2dSpaceToDepthFusionPassTest, RewritesInt8ConvAndPermutesTheWeight)
{
    SetChip(SocConfig::Dav5162(), "5162");
    ConvCase convCase;
    convCase.xType = DT_INT8;
    convCase.weightType = DT_INT8;
    auto graph = MakeGraph(convCase, TapIndexWeight(convCase));
    ops::Conv2dSpaceToDepthFusionPass pass;
    CustomPassContext context;
    EXPECT_EQ(pass.Run(graph, context), SUCCESS);

    auto conv = FindNode(graph, CONV_TYPE);
    ASSERT_NE(conv, nullptr);
    const auto rearranged = conv->GetInDataNodesAndPortIndexs(INPUT_INDEX_X).first;
    ASSERT_NE(rearranged, nullptr);
    AscendString rearrangedType;
    EXPECT_EQ(rearranged->GetType(rearrangedType), GRAPH_SUCCESS);
    EXPECT_TRUE(rearrangedType == SPACE_TO_DEPTH);
    int64_t blockSize = 0;
    AscendString dataFormat;
    EXPECT_EQ(rearranged->GetAttr("block_size", blockSize), GRAPH_SUCCESS);
    EXPECT_EQ(rearranged->GetAttr("data_format", dataFormat), GRAPH_SUCCESS);
    EXPECT_EQ(blockSize, 2);
    EXPECT_TRUE(dataFormat == "NCHW");
    TensorDesc rearrangedDesc;
    EXPECT_EQ(rearranged->GetOutputDesc(PORT_INDEX, rearrangedDesc), GRAPH_SUCCESS);
    EXPECT_EQ(GetDims(rearrangedDesc), (std::vector<int64_t>{1, 12, 8, 8}));
    // The rearrangement reads the input of the convolution.
    const auto x = rearranged->GetInDataNodesAndPortIndexs(INPUT_INDEX_X).first;
    ASSERT_NE(x, nullptr);
    TensorDesc xDesc;
    EXPECT_EQ(x->GetOutputDesc(PORT_INDEX, xDesc), GRAPH_SUCCESS);
    EXPECT_EQ(GetDims(xDesc), convCase.xShape);

    TensorDesc convXDesc;
    EXPECT_EQ(conv->GetInputDesc(INPUT_INDEX_X, convXDesc), GRAPH_SUCCESS);
    EXPECT_EQ(GetDims(convXDesc), (std::vector<int64_t>{1, 12, 8, 8}));
    EXPECT_EQ(GetListAttr(conv, "strides"), (std::vector<int64_t>{1, 1, 1, 1}));
    // The new convolution has stride 1 and keeps the output size 8x8.
    EXPECT_EQ(GetListAttr(conv, "pads"), (std::vector<int64_t>{1, 0, 1, 0}));

    const auto weight = conv->GetInDataNodesAndPortIndexs(INPUT_INDEX_FILTER).first;
    ASSERT_NE(weight, nullptr);
    AscendString weightType;
    EXPECT_EQ(weight->GetType(weightType), GRAPH_SUCCESS);
    EXPECT_TRUE(weightType == CONST_OP);
    TensorDesc weightDesc;
    EXPECT_EQ(weight->GetOutputDesc(PORT_INDEX, weightDesc), GRAPH_SUCCESS);
    EXPECT_EQ(GetDims(weightDesc), (std::vector<int64_t>{2, 12, 2, 2}));
    Tensor weightTensor;
    EXPECT_EQ(weight->GetAttr("value", weightTensor), GRAPH_SUCCESS);
    ASSERT_NE(weightTensor.GetData(), nullptr);
    ASSERT_EQ(weightTensor.GetSize(), 2U * 12U * 2U * 2U);
    const int8_t* values = reinterpret_cast<const int8_t*>(weightTensor.GetData());
    ExpectPermutedTaps(values, 2, 3);

    // The rewritten convolution has stride 1 and is left alone afterwards.
    EXPECT_EQ(pass.Run(graph, context), GRAPH_NOT_CHANGED);
}

TEST_F(Conv2dSpaceToDepthFusionPassTest, RewritesFp16ConvOfTheResnet50Stem)
{
    SetChip(SocConfig::Dav5162(), "5162");
    ConvCase convCase;
    convCase.xShape = {1, 3, 224, 224};
    convCase.weightShape = {64, 3, 7, 7};
    convCase.pads = {3, 3, 3, 3};
    const std::vector<uint8_t> weight(64U * 3U * 7U * 7U * 2U, 0);
    auto graph = MakeGraph(convCase, weight);
    ops::Conv2dSpaceToDepthFusionPass pass;
    CustomPassContext context;
    EXPECT_EQ(pass.Run(graph, context), SUCCESS);

    auto conv = FindNode(graph, CONV_TYPE);
    ASSERT_NE(conv, nullptr);
    const auto rearranged = conv->GetInDataNodesAndPortIndexs(INPUT_INDEX_X).first;
    ASSERT_NE(rearranged, nullptr);
    TensorDesc rearrangedDesc;
    EXPECT_EQ(rearranged->GetOutputDesc(PORT_INDEX, rearrangedDesc), GRAPH_SUCCESS);
    EXPECT_EQ(GetDims(rearrangedDesc), (std::vector<int64_t>{1, 12, 112, 112}));
    const auto weightNode = conv->GetInDataNodesAndPortIndexs(INPUT_INDEX_FILTER).first;
    ASSERT_NE(weightNode, nullptr);
    TensorDesc weightDesc;
    EXPECT_EQ(weightNode->GetOutputDesc(PORT_INDEX, weightDesc), GRAPH_SUCCESS);
    EXPECT_EQ(GetDims(weightDesc), (std::vector<int64_t>{64, 12, 4, 4}));
    EXPECT_EQ(GetListAttr(conv, "strides"), (std::vector<int64_t>{1, 1, 1, 1}));
    // Padding 3 with stride 2 becomes padding 2 at the beginning and 1 at the end with stride 1.
    EXPECT_EQ(GetListAttr(conv, "pads"), (std::vector<int64_t>{2, 1, 2, 1}));
}

TEST_F(Conv2dSpaceToDepthFusionPassTest, RewritesConvWithDynamicBatch)
{
    SetChip(SocConfig::Dav5162(), "5162");
    ConvCase convCase;
    convCase.xShape = {-1, 3, 16, 16};
    auto graph = MakeGraph(convCase, TapIndexWeight(convCase));
    ops::Conv2dSpaceToDepthFusionPass pass;
    CustomPassContext context;
    EXPECT_EQ(pass.Run(graph, context), SUCCESS);
    const auto rearranged = FindNode(graph, SPACE_TO_DEPTH);
    ASSERT_NE(rearranged, nullptr);
    TensorDesc rearrangedDesc;
    EXPECT_EQ(rearranged->GetOutputDesc(PORT_INDEX, rearrangedDesc), GRAPH_SUCCESS);
    EXPECT_EQ(GetDims(rearrangedDesc), (std::vector<int64_t>{-1, 12, 8, 8}));
}

TEST_F(Conv2dSpaceToDepthFusionPassTest, LeavesUnsupportedConvsUnchanged)
{
    SetChip(SocConfig::Dav5162(), "5162");
    struct Variant {
        const char* name;
        ConvCase conv;
    };
    ConvCase strideOne;
    strideOne.strides = {1, 1, 1, 1};
    ConvCase dilated;
    dilated.dilations = {1, 1, 2, 2};
    ConvCase oddHeight;
    oddHeight.xShape = {1, 3, 31, 16};
    ConvCase dynamicHeight;
    dynamicHeight.xShape = {1, 3, -1, 16};
    ConvCase weightInput;
    weightInput.constWeight = false;
    ConvCase noGain;
    noGain.weightShape = {2, 3, 1, 1};
    noGain.pads = {0, 0, 0, 0};
    ConvCase mixedTypes;
    mixedTypes.weightType = DT_INT8;
    ConvCase wrongGroups;
    wrongGroups.xShape = {1, 4, 16, 16};
    wrongGroups.weightShape = {2, 3, 3, 3};
    wrongGroups.groups = 2;
    // A grouped convolution does not gain from the rewrite, whatever the layout of its weight is.
    ConvCase grouped;
    grouped.xType = DT_INT8;
    grouped.weightType = DT_INT8;
    grouped.xShape = {1, 4, 16, 16};
    grouped.weightShape = {2, 2, 3, 3};
    grouped.groups = 2;
    // The stride is at most 4, is the same in both directions, and divides the height and the width.
    ConvCase strideFive;
    strideFive.xShape = {1, 3, 20, 20};
    strideFive.strides = {1, 1, 5, 5};
    ConvCase differentStrides;
    differentStrides.strides = {1, 1, 2, 4};
    // The strides may also be listed for the height and the width only.
    ConvCase differentHwStrides;
    differentHwStrides.strides = {2, 4};
    ConvCase notDivisible;
    notDivisible.strides = {1, 1, 3, 3};
    // The input channels are limited to 8 for fp16 and to 16 for int8.
    ConvCase manyChannels;
    manyChannels.xShape = {1, 36, 16, 16};
    manyChannels.weightShape = {2, 36, 7, 7};
    manyChannels.pads = {3, 3, 3, 3};
    ConvCase manyChannelsInt8;
    manyChannelsInt8.xType = DT_INT8;
    manyChannelsInt8.weightType = DT_INT8;
    manyChannelsInt8.xShape = {1, 17, 16, 16};
    manyChannelsInt8.weightShape = {2, 17, 3, 3};
    // A weight offset turns the zero taps of the rewritten weight into weights that are not zero.
    ConvCase offsetW;
    offsetW.xType = DT_INT8;
    offsetW.weightType = DT_INT8;
    offsetW.withOffsetW = true;
    // The weight comes from a node of another type, not from a constant.
    ConvCase weightFromHost;
    weightFromHost.weightFromHost = true;
    ConvCase nhwc;
    nhwc.dataFormat = "NHWC";
    ConvCase longPads;
    longPads.pads = {1, 1, 1, 1, -1, -1, -1, -1};
    ConvCase channelStride;
    channelStride.strides = {1, 2, 2, 2};
    ConvCase batchStride;
    batchStride.strides = {2, 1, 2, 2};
    ConvCase unknownPaddingMode;
    unknownPaddingMode.autoPad = "SAME_ODD";
    const std::vector<Variant> variants{{"stride one", strideOne},
                                        {"dilated", dilated},
                                        {"odd height", oddHeight},
                                        {"dynamic height", dynamicHeight},
                                        {"weight is not a constant", weightInput},
                                        {"no gain", noGain},
                                        {"mixed dtypes", mixedTypes},
                                        {"filter does not match the groups", wrongGroups},
                                        {"grouped convolution", grouped},
                                        {"stride 5", strideFive},
                                        {"different strides in height and width", differentStrides},
                                        {"two different strides", differentHwStrides},
                                        {"size not divisible by the stride", notDivisible},
                                        {"more than 8 input channels in fp16", manyChannels},
                                        {"more than 16 input channels in int8", manyChannelsInt8},
                                        {"connected offset_w", offsetW},
                                        {"weight from a host node", weightFromHost},
                                        {"NHWC", nhwc},
                                        {"eight paddings", longPads},
                                        {"channel stride", channelStride},
                                        {"batch stride", batchStride},
                                        {"unknown padding mode", unknownPaddingMode}};
    for (const auto& variant : variants) {
        auto graph = MakeGraph(variant.conv, TapIndexWeight(variant.conv));
        ops::Conv2dSpaceToDepthFusionPass pass;
        CustomPassContext context;
        EXPECT_EQ(pass.Run(graph, context), GRAPH_NOT_CHANGED) << variant.name;
        EXPECT_EQ(FindNode(graph, SPACE_TO_DEPTH), nullptr) << variant.name;
    }
}

TEST_F(Conv2dSpaceToDepthFusionPassTest, LeavesOtherChipsUnchanged)
{
    SetChip(SocConfig::Dav3510(), "3510");
    ConvCase convCase;
    auto graph = MakeGraph(convCase, TapIndexWeight(convCase));
    ops::Conv2dSpaceToDepthFusionPass pass;
    CustomPassContext context;
    EXPECT_EQ(pass.Run(graph, context), GRAPH_NOT_CHANGED);
    EXPECT_EQ(FindNode(graph, SPACE_TO_DEPTH), nullptr);
}

// The padding modes. Conv2D carries the mode in the attributes "padding" and "auto_pad".
// The padding is derived the way the shape inference of the convolution does it: a 3x3 kernel on an input of 16
// with stride 2 gets the padding 0 at the beginning and 1 at the end, or the other way round. The padding
// attributes are reset afterwards, so that the shape inference uses the new "pads".
TEST_F(Conv2dSpaceToDepthFusionPassTest, RewritesConvWithPaddingModes)
{
    SetChip(SocConfig::Dav5162(), "5162");
    struct Variant {
        const char* name;
        ConvCase conv;
        std::vector<int64_t> pads;
    };
    // The SAME modes produce an output of 8x8 here, and the VALID padding one of 7x7.
    const std::vector<int64_t> sameOutput = {1, 2, 8, 8};
    const std::vector<int64_t> validOutput = {1, 2, 7, 7};
    ConvCase sameUpper;
    sameUpper.autoPad = "SAME_UPPER";
    sameUpper.pads = {0, 0, 0, 0};
    sameUpper.yShape = sameOutput;
    ConvCase sameLower;
    sameLower.autoPad = "SAME_LOWER";
    sameLower.pads = {0, 0, 0, 0};
    sameLower.yShape = sameOutput;
    ConvCase same;
    same.padding = "SAME";
    same.yShape = sameOutput;
    ConvCase valid;
    valid.autoPad = "VALID";
    valid.yShape = validOutput;
    // The attribute "auto_pad" is applied last, so NOTSET leaves the VALID padding of "padding" in effect.
    ConvCase validPadding;
    validPadding.padding = "VALID";
    validPadding.autoPad = "NOTSET";
    validPadding.yShape = validOutput;
    // A convolution with 5 input channels, as it was tested on the board.
    ConvCase fiveChannels;
    fiveChannels.autoPad = "SAME_UPPER";
    fiveChannels.xShape = {1, 5, 16, 16};
    fiveChannels.weightShape = {8, 5, 3, 3};
    fiveChannels.pads = {0, 0, 0, 0};
    fiveChannels.yShape = {1, 8, 8, 8};
    const std::vector<Variant> variants{{"SAME_UPPER", sameUpper, {0, 1, 0, 1}},
                                        {"SAME_LOWER", sameLower, {1, 0, 1, 0}},
                                        {"padding SAME", same, {0, 1, 0, 1}},
                                        {"VALID", valid, {0, 0, 0, 0}},
                                        {"padding VALID with auto_pad NOTSET", validPadding, {0, 0, 0, 0}},
                                        {"SAME_UPPER with 5 channels", fiveChannels, {0, 1, 0, 1}}};
    for (const auto& variant : variants) {
        auto graph = MakeGraph(variant.conv, TapIndexWeight(variant.conv));
        ops::Conv2dSpaceToDepthFusionPass pass;
        CustomPassContext context;
        EXPECT_EQ(pass.Run(graph, context), SUCCESS) << variant.name;
        auto conv = FindNode(graph, CONV_TYPE);
        ASSERT_NE(conv, nullptr) << variant.name;
        EXPECT_EQ(GetListAttr(conv, "pads"), variant.pads) << variant.name;
        EXPECT_EQ(GetListAttr(conv, "strides"), (std::vector<int64_t>{1, 1, 1, 1})) << variant.name;
        AscendString autoPad;
        if (!variant.conv.autoPad.empty()) {
            EXPECT_EQ(conv->GetAttr("auto_pad", autoPad), GRAPH_SUCCESS) << variant.name;
            EXPECT_TRUE(autoPad == "NOTSET") << variant.name;
        }
        AscendString padding;
        if (!variant.conv.padding.empty()) {
            EXPECT_EQ(conv->GetAttr("padding", padding), GRAPH_SUCCESS) << variant.name;
            EXPECT_TRUE(padding == "EXPLICIT") << variant.name;
        }
    }
}

// The padding in effect has to produce the output shape of the convolution. A convolution whose output does not
// match its padding is left unchanged, because the padding in effect is not known.
TEST_F(Conv2dSpaceToDepthFusionPassTest, LeavesConvUnchangedWhenOutputDoesNotMatchPadding)
{
    SetChip(SocConfig::Dav5162(), "5162");
    ConvCase convCase;
    convCase.pads = {0, 0, 0, 0};   // gives an output of 7x7
    convCase.yShape = {1, 2, 8, 8}; // is the output of the SAME padding
    auto graph = MakeGraph(convCase, TapIndexWeight(convCase));
    ops::Conv2dSpaceToDepthFusionPass pass;
    CustomPassContext context;
    EXPECT_EQ(pass.Run(graph, context), GRAPH_NOT_CHANGED);
    EXPECT_EQ(FindNode(graph, SPACE_TO_DEPTH), nullptr);
}

// The stride is also the block size of the rearrangement. A stride of 3 turns one input channel into 3 * 3
// channels, and a stride of 4 turns it into 4 * 4 channels. A 3x3 kernel with padding 1 and a 7x7 kernel with
// padding 3 both become a 2x2 kernel with the padding 1 at the beginning and 0 at the end.
TEST_F(Conv2dSpaceToDepthFusionPassTest, RewritesConvWithStrideThreeAndFour)
{
    SetChip(SocConfig::Dav5162(), "5162");
    struct Variant {
        const char* name;
        ConvCase conv;
        int64_t blockArea; // The channels that replace one input channel
    };
    ConvCase strideThree;
    strideThree.xShape = {1, 3, 24, 24};
    strideThree.strides = {1, 1, 3, 3};
    ConvCase strideFour;
    strideFour.xShape = {1, 3, 32, 32};
    strideFour.weightShape = {2, 3, 7, 7};
    strideFour.pads = {3, 3, 3, 3};
    strideFour.strides = {1, 1, 4, 4};
    // The strides may also be listed for the height and the width only.
    ConvCase strideFourShort;
    strideFourShort.xShape = {1, 3, 32, 32};
    strideFourShort.weightShape = {2, 3, 7, 7};
    strideFourShort.pads = {3, 3, 3, 3};
    strideFourShort.strides = {4, 4};
    const std::vector<Variant> variants{{"stride 3", strideThree, 3 * 3},
                                        {"stride 4", strideFour, 4 * 4},
                                        {"stride 4 with two strides", strideFourShort, 4 * 4}};
    for (const auto& variant : variants) {
        auto graph = MakeGraph(variant.conv, TapIndexWeight(variant.conv));
        ops::Conv2dSpaceToDepthFusionPass pass;
        CustomPassContext context;
        EXPECT_EQ(pass.Run(graph, context), SUCCESS) << variant.name;

        auto conv = FindNode(graph, CONV_TYPE);
        ASSERT_NE(conv, nullptr) << variant.name;
        EXPECT_EQ(GetListAttr(conv, "strides"), std::vector<int64_t>(variant.conv.strides.size(), 1)) << variant.name;
        EXPECT_EQ(GetListAttr(conv, "pads"), (std::vector<int64_t>{1, 0, 1, 0})) << variant.name;
        const auto rearranged = conv->GetInDataNodesAndPortIndexs(INPUT_INDEX_X).first;
        ASSERT_NE(rearranged, nullptr) << variant.name;
        int64_t blockSize = 0;
        EXPECT_EQ(rearranged->GetAttr("block_size", blockSize), GRAPH_SUCCESS) << variant.name;
        EXPECT_EQ(blockSize, variant.conv.strides.back()) << variant.name;
        TensorDesc rearrangedDesc;
        EXPECT_EQ(rearranged->GetOutputDesc(PORT_INDEX, rearrangedDesc), GRAPH_SUCCESS) << variant.name;
        const int64_t size = variant.conv.xShape[DIM_H] / blockSize;
        EXPECT_EQ(GetDims(rearrangedDesc), (std::vector<int64_t>{1, 3 * variant.blockArea, size, size}))
            << variant.name;
        const auto weight = conv->GetInDataNodesAndPortIndexs(INPUT_INDEX_FILTER).first;
        ASSERT_NE(weight, nullptr) << variant.name;
        TensorDesc weightDesc;
        EXPECT_EQ(weight->GetOutputDesc(PORT_INDEX, weightDesc), GRAPH_SUCCESS) << variant.name;
        EXPECT_EQ(GetDims(weightDesc), (std::vector<int64_t>{2, 3 * variant.blockArea, 2, 2})) << variant.name;
    }
}

// A weight may already be stored in the FZ layout [k1, n1, n0, c0] when the rule runs. The rule converts it to
// NCHW, permutes it and converts it back. A block holds 16 channels of fp16 and 32 channels of int8.
TEST_F(Conv2dSpaceToDepthFusionPassTest, RewritesConvWithWeightInFzLayout)
{
    SetChip(SocConfig::Dav5162(), "5162");
    struct Variant {
        const char* name;
        DataType dtype;
    };
    const std::vector<Variant> variants{{"fp16", DT_FLOAT16}, {"int8", DT_INT8}};
    for (const auto& variant : variants) {
        ConvCase convCase;
        convCase.xType = variant.dtype;
        convCase.weightType = variant.dtype;
        convCase.weightFz = true;
        const int64_t elementSize = ElementSize(variant.dtype);
        const int64_t c0 = CUBE_C0_BYTES / elementSize;
        const int64_t cout = convCase.weightShape[DIM_N];
        const int64_t cin = convCase.weightShape[DIM_C];
        const int64_t kh = convCase.weightShape[DIM_H];
        const int64_t kw = convCase.weightShape[DIM_W];
        const std::vector<uint8_t> fzWeight = ConvertWeightLayout(TapIndexWeight(convCase), cout, cin, kh, kw,
                                                                  WEIGHT_FZ_N0, c0, true, elementSize);
        auto graph = MakeGraph(convCase, fzWeight);
        ops::Conv2dSpaceToDepthFusionPass pass;
        CustomPassContext context;
        EXPECT_EQ(pass.Run(graph, context), SUCCESS) << variant.name;

        auto conv = FindNode(graph, CONV_TYPE);
        ASSERT_NE(conv, nullptr) << variant.name;
        const auto weight = conv->GetInDataNodesAndPortIndexs(INPUT_INDEX_FILTER).first;
        ASSERT_NE(weight, nullptr) << variant.name;
        TensorDesc weightDesc;
        EXPECT_EQ(weight->GetOutputDesc(PORT_INDEX, weightDesc), GRAPH_SUCCESS) << variant.name;
        // The new weight is stored in the FZ layout as well, with the new kernel and the new channels.
        const int64_t newCin = cin * REARRANGE_BLOCK_AREA;
        EXPECT_EQ(weightDesc.GetFormat(), FORMAT_FRACTAL_Z) << variant.name;
        EXPECT_EQ(GetDims(weightDesc),
                  (std::vector<int64_t>{CeilDiv(newCin, c0) * REWRITTEN_KERNEL_SIZE * REWRITTEN_KERNEL_SIZE,
                                        CeilDiv(cout, WEIGHT_FZ_N0), WEIGHT_FZ_N0, c0}))
            << variant.name;
        Tensor weightTensor;
        EXPECT_EQ(weight->GetAttr("value", weightTensor), GRAPH_SUCCESS) << variant.name;
        const uint8_t* data = weightTensor.GetData();
        ASSERT_NE(data, nullptr) << variant.name;
        const std::vector<uint8_t> newFz(data, data + weightTensor.GetSize());
        const std::vector<uint8_t> newNchw = ConvertWeightLayout(
            newFz, cout, newCin, REWRITTEN_KERNEL_SIZE, REWRITTEN_KERNEL_SIZE, WEIGHT_FZ_N0, c0, false, elementSize);
        const std::vector<int8_t> newValues = LowBytes(newNchw, elementSize);
        ExpectPermutedTaps(newValues.data(), cout, cin);
    }
}

// In the quantized case the rearrangement is inserted in front of the AscendQuant node.
TEST_F(Conv2dSpaceToDepthFusionPassTest, RewritesConvBehindQuantNode)
{
    SetChip(SocConfig::Dav5162(), "5162");
    ConvCase convCase;
    convCase.xType = DT_INT8;
    convCase.weightType = DT_INT8;
    convCase.fromQuant = true;
    auto graph = MakeGraph(convCase, TapIndexWeight(convCase));
    ops::Conv2dSpaceToDepthFusionPass pass;
    CustomPassContext context;
    EXPECT_EQ(pass.Run(graph, context), SUCCESS);

    auto rearranged = FindNode(graph, SPACE_TO_DEPTH);
    ASSERT_NE(rearranged, nullptr);
    const auto consumers = rearranged->GetOutDataNodesAndPortIndexs(PORT_INDEX);
    ASSERT_EQ(consumers.size(), 1U);
    AscendString type;
    EXPECT_EQ(consumers[0].first->GetType(type), GRAPH_SUCCESS);
    EXPECT_TRUE(type == ASCEND_QUANT);
    const GNodePtr quant = consumers[0].first;
    auto conv = FindNode(graph, CONV_TYPE);
    ASSERT_NE(conv, nullptr);
    const auto convX = conv->GetInDataNodesAndPortIndexs(INPUT_INDEX_X).first;
    ASSERT_NE(convX, nullptr);
    EXPECT_EQ(convX->GetType(type), GRAPH_SUCCESS);
    EXPECT_TRUE(type == ASCEND_QUANT);

    // The quantization node has the rearranged shape on both sides, and so has the input of the convolution.
    const std::vector<int64_t> rearrangedShape = {1, 12, 8, 8};
    TensorDesc desc;
    EXPECT_EQ(rearranged->GetOutputDesc(PORT_INDEX, desc), GRAPH_SUCCESS);
    EXPECT_EQ(GetDims(desc), rearrangedShape);
    EXPECT_EQ(quant->GetInputDesc(PORT_INDEX, desc), GRAPH_SUCCESS);
    EXPECT_EQ(GetDims(desc), rearrangedShape);
    EXPECT_EQ(quant->GetOutputDesc(PORT_INDEX, desc), GRAPH_SUCCESS);
    EXPECT_EQ(GetDims(desc), rearrangedShape);
    EXPECT_EQ(conv->GetInputDesc(INPUT_INDEX_X, desc), GRAPH_SUCCESS);
    EXPECT_EQ(GetDims(desc), rearrangedShape);
    EXPECT_EQ(GetListAttr(conv, "pads"), (std::vector<int64_t>{1, 0, 1, 0}));
}
