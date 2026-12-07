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

#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "fusion_pass/tf_merge_weight_quant_fusion_pass.h"
#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "graph/attr_value.h"
#include "graph/tensor.h"
#include "op_common/op_host/util/op_const_def.h"
#include "platform/platform_info.h"
#include "platform/platform_infos_def.h"
#include "register/register_custom_pass.h"

using namespace ge;
using namespace ge::es;
using namespace ops;

namespace {

constexpr int32_t kQuantInputPort = 0;
constexpr int32_t kCubeFmapPort = 0;
constexpr int32_t kCubeFilterPort = 1;
constexpr int32_t kCubeBiasPort = 2;
constexpr int32_t kBiasAddXPort = 0;
constexpr int32_t kBiasAddBiasPort = 1;
constexpr int32_t kOutPort = 0;

constexpr int32_t kSplitOutPort0 = 0;
constexpr int32_t kSplitOutPort1 = 1;
constexpr int32_t kSplitDimInputPort = 0;
constexpr int32_t kSplitDataInputPort = 1;
constexpr int32_t kConcatInPort0 = 0;
constexpr int32_t kConcatInPort1 = 1;

// the fp32 bias data of the ut, the int32 conversion result is checked by MergeBiasNoCast
const std::vector<float> kBiasFp32Data = {1.5F, 2.5F, 3.5F, 4.5F};
// the expected int32 conversion result of kBiasFp32Data
const std::vector<int32_t> kBiasInt32Data = {1, 2, 3, 4};

std::vector<uint8_t> FloatDataToBytes(const std::vector<float>& data)
{
    std::vector<uint8_t> bytes(data.size() * sizeof(float));
    if (!bytes.empty()) {
        std::memcpy(bytes.data(), data.data(), bytes.size());
    }
    return bytes;
}

std::vector<uint8_t> Int32DataToBytes(const std::vector<int32_t>& data)
{
    std::vector<uint8_t> bytes(data.size() * sizeof(int32_t));
    if (!bytes.empty()) {
        std::memcpy(bytes.data(), data.data(), bytes.size());
    }
    return bytes;
}

std::string NodeTypeOf(const GNode& node)
{
    AscendString type;
    if (node.GetType(type) != GRAPH_SUCCESS || type.GetString() == nullptr) {
        return "";
    }
    return type.GetString();
}

std::string NodeNameOf(const GNode& node)
{
    AscendString name;
    if (node.GetName(name) != GRAPH_SUCCESS || name.GetString() == nullptr) {
        return "";
    }
    return name.GetString();
}

GNodePtr FindByName(const std::shared_ptr<Graph>& graph, const std::string& nodeName)
{
    for (auto node : graph->GetAllNodes()) {
        if (NodeNameOf(node) == nodeName) {
            return std::make_shared<GNode>(node);
        }
    }
    return nullptr;
}

int64_t CountByType(const std::shared_ptr<Graph>& graph, const std::string& opType)
{
    int64_t count = 0;
    for (auto node : graph->GetAllNodes()) {
        if (NodeTypeOf(node) == opType) {
            ++count;
        }
    }
    return count;
}

int64_t CountByName(const std::shared_ptr<Graph>& graph, const std::string& nodeName)
{
    int64_t count = 0;
    for (auto node : graph->GetAllNodes()) {
        if (NodeNameOf(node) == nodeName) {
            ++count;
        }
    }
    return count;
}

std::string PeerInType(const std::shared_ptr<Graph>& graph, const std::string& nodeName, int32_t port)
{
    const GNodePtr node = FindByName(graph, nodeName);
    if (node == nullptr) {
        return "";
    }
    auto producer = node->GetInDataNodesAndPortIndexs(port);
    if (producer.first == nullptr) {
        return "";
    }
    return NodeTypeOf(*producer.first);
}

std::string PeerInName(const std::shared_ptr<Graph>& graph, const std::string& nodeName, int32_t port)
{
    const GNodePtr node = FindByName(graph, nodeName);
    if (node == nullptr) {
        return "";
    }
    auto producer = node->GetInDataNodesAndPortIndexs(port);
    if (producer.first == nullptr) {
        return "";
    }
    return NodeNameOf(*producer.first);
}

ge::Format GetInputFormat(const std::shared_ptr<Graph>& graph, const std::string& nodeName, int32_t port)
{
    const GNodePtr node = FindByName(graph, nodeName);
    if (node == nullptr) {
        return ge::FORMAT_RESERVED;
    }
    TensorDesc desc;
    if (node->GetInputDesc(port, desc) != GRAPH_SUCCESS) {
        return ge::FORMAT_RESERVED;
    }
    return desc.GetFormat();
}

ge::Format GetOutputFormat(const std::shared_ptr<Graph>& graph, const std::string& nodeName, int32_t port)
{
    const GNodePtr node = FindByName(graph, nodeName);
    if (node == nullptr) {
        return ge::FORMAT_RESERVED;
    }
    TensorDesc desc;
    if (node->GetOutputDesc(port, desc) != GRAPH_SUCCESS) {
        return ge::FORMAT_RESERVED;
    }
    return desc.GetFormat();
}

ge::DataType GetOutputDtype(const std::shared_ptr<Graph>& graph, const std::string& nodeName, int32_t port)
{
    const GNodePtr node = FindByName(graph, nodeName);
    if (node == nullptr) {
        return ge::DT_UNDEFINED;
    }
    TensorDesc desc;
    if (node->GetOutputDesc(port, desc) != GRAPH_SUCCESS) {
        return ge::DT_UNDEFINED;
    }
    return desc.GetDataType();
}

// read the value attr data of the const node as int32 values
std::vector<int32_t> GetConstInt32Data(const std::shared_ptr<Graph>& graph, const std::string& nodeName)
{
    const GNodePtr node = FindByName(graph, nodeName);
    if (node == nullptr) {
        return {};
    }
    Tensor tensor;
    if (node->GetAttr(AscendString("value"), tensor) != GRAPH_SUCCESS) {
        return {};
    }
    const int32_t* data = reinterpret_cast<const int32_t*>(tensor.GetData());
    if (data == nullptr) {
        return {};
    }
    const size_t elemNum = tensor.GetSize() / sizeof(int32_t);
    return std::vector<int32_t>(data, data + elemNum);
}

/*!
 * \brief the test graph builder of the TfMergeWeightQuant ut, same usage as the bias optimize ut
 */
class TfMergeQuantTestGraph {
public:
    explicit TfMergeQuantTestGraph(const std::string& name) : builder_(name.c_str())
    {
        rawGraph_ = builder_.GetCGraphBuilder()->GetGraph();
    }

    GNode& AddNode(const std::string& nodeName, const std::string& opType,
                   const std::vector<std::pair<std::string, bool>>& inputs)
    {
        std::vector<es::CompliantNodeBuilder::IrInputDef> inputDefs;
        for (const auto& in : inputs) {
            inputDefs.push_back({in.first,
                                 in.second ? es::CompliantNodeBuilder::kEsIrInputRequired :
                                             es::CompliantNodeBuilder::kEsIrInputOptional,
                                 ""});
        }
        GNode node = es::CompliantNodeBuilder(rawGraph_)
                         .OpType(opType.c_str())
                         .Name(nodeName.c_str())
                         .IrDefInputs(inputDefs)
                         .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                         .Build();
        nodes_[nodeName] = node;
        return nodes_[nodeName];
    }

    GNode& AddNode(const std::string& nodeName, const std::string& opType,
                   const std::vector<std::pair<std::string, bool>>& inputs,
                   const std::vector<std::pair<std::string, bool>>& outputs)
    {
        std::vector<es::CompliantNodeBuilder::IrInputDef> inputDefs;
        for (const auto& in : inputs) {
            inputDefs.push_back({in.first,
                                 in.second ? es::CompliantNodeBuilder::kEsIrInputRequired :
                                             es::CompliantNodeBuilder::kEsIrInputOptional,
                                 ""});
        }
        std::vector<es::CompliantNodeBuilder::IrOutputDef> outputDefs;
        for (const auto& out : outputs) {
            outputDefs.push_back({out.first, es::CompliantNodeBuilder::kEsIrOutputRequired, ""});
        }
        GNode node = es::CompliantNodeBuilder(rawGraph_)
                         .OpType(opType.c_str())
                         .Name(nodeName.c_str())
                         .IrDefInputs(inputDefs)
                         .IrDefOutputs(outputDefs)
                         .Build();
        nodes_[nodeName] = node;
        return nodes_[nodeName];
    }

    GNode& CreateConst(const std::string& nodeName, const std::vector<int64_t>& dims, DataType dtype,
                       const std::vector<uint8_t>& data)
    {
        TensorDesc desc(Shape(dims), FORMAT_ND, dtype);
        Tensor tensor(desc, data);
        AttrValue attrValue;
        (void)attrValue.SetAttrValue(tensor);
        GNode node = es::CompliantNodeBuilder(rawGraph_)
                         .OpType("Const")
                         .Name(nodeName.c_str())
                         .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                         .IrDefAttrs({{"value", es::CompliantNodeBuilder::kEsAttrOptional, "VT_TENSOR", attrValue}})
                         .InstanceOutputShape("y", dims)
                         .InstanceOutputDataType("y", dtype)
                         .InstanceOutputFormat("y", FORMAT_ND)
                         .Build();
        nodes_[nodeName] = node;
        return nodes_[nodeName];
    }

    void Connect(const std::string& from, int32_t fromPort, const std::string& to, int32_t toPort)
    {
        auto it = nodes_.find(from);
        auto toIt = nodes_.find(to);
        if (it == nodes_.end() || toIt == nodes_.end()) {
            return;
        }
        (void)es::AddEdgeAndUpdatePeerDesc(*rawGraph_, it->second, fromPort, toIt->second, toPort);
    }

    void ConnectInput(const es::EsTensorHolder& input, const std::string& to, int32_t toPort)
    {
        auto it = nodes_.find(to);
        if (it == nodes_.end()) {
            return;
        }
        (void)es::AddEdgeAndUpdatePeerDesc(*rawGraph_, *input.GetProducer(), kOutPort, it->second, toPort);
    }

    void SetInDesc(const std::string& nodeName, int32_t idx, DataType dtype, Format format,
                   const std::vector<int64_t>& dims)
    {
        TensorDesc desc;
        (void)nodes_[nodeName].GetInputDesc(idx, desc);
        desc.SetDataType(dtype);
        desc.SetFormat(format);
        desc.SetShape(Shape(dims));
        desc.SetOriginFormat(format);
        desc.SetOriginShape(Shape(dims));
        (void)nodes_[nodeName].UpdateInputDesc(idx, desc);
    }

    void SetOutDesc(const std::string& nodeName, int32_t idx, DataType dtype, Format format,
                    const std::vector<int64_t>& dims)
    {
        TensorDesc desc;
        (void)nodes_[nodeName].GetOutputDesc(idx, desc);
        desc.SetDataType(dtype);
        desc.SetFormat(format);
        desc.SetShape(Shape(dims));
        desc.SetOriginFormat(format);
        desc.SetOriginShape(Shape(dims));
        (void)nodes_[nodeName].UpdateOutputDesc(idx, desc);
    }

    std::shared_ptr<Graph> Build(const std::string& outputNode)
    {
        auto holder = builder_.GetCGraphBuilder()->GetTensorHolderFromNode(nodes_[outputNode], kOutPort);
        geGraph_ = builder_.BuildAndReset({holder});
        if (geGraph_ != nullptr) {
            rawGraph_ = geGraph_.get();
        }
        return geGraph_;
    }

    es::EsTensorHolder CreateInput(const std::string& name, DataType dtype, Format format,
                                   const std::vector<int64_t>& dims)
    {
        return builder_.CreateInput(inputIdx_++, name.c_str(), dtype, format, dims);
    }

private:
    es::EsGraphBuilder builder_;
    Graph* rawGraph_ = nullptr;
    std::map<std::string, GNode> nodes_;
    int64_t inputIdx_ = 0;
    std::shared_ptr<Graph> geGraph_ = nullptr;
};

// the chain options of the ut graph, the flags map the variants of the legacy pattern0-6
struct QuantChainOptions {
    std::string cubeType = "Conv2D";
    bool withWeightQuant = true;                  // the cube input1 is an AscendWeightQuant
    bool weightQuantIsSub = false;                // the cube input1 is a Sub wrapper
    bool withPad = false;                         // AscendQuant -> Pad -> cube (pattern2/3)
    bool withSplit = false;                       // AscendQuant -> Split -> 2 cubes (pattern4/5)
    bool withBiasAdd = false;                     // the cube output goes to a BiasAdd (pattern1/3/6)
    bool biasAddIsAdd = false;                    // the bias add node is an Add (pattern6)
    bool withConcat = false;                      // the split branch outputs go to a ConcatV2
    bool withCastBias = false;                    // the bias is wrapped by a Cast
    bool withDirectBias = false;                  // the cube third input is the bias directly (case2)
    bool withDequant = true;                      // the chain tail has an AscendDequant
    bool quantIsData = false;                     // the cube input0 is a plain Data (no AscendQuant)
    bool weightQuantInputIsData = false;          // the AscendWeightQuant inputs are Data nodes
    bool withCubeWeightInput = true;              // the cube input1 is connected
    bool biasAddOnlyCubeInput = false;            // the BiasAdd has only the cube input
    bool biasOnFirstInput = false;                // the cube is the second input of the BiasAdd
    bool quantOnSplitDimSlot = false;             // the AscendQuant feeds the split_dim slot (slot 0) of
                                                  // the Split: the legacy lenient input matching form
    bool splitWeightNotQuant = false;             // all the split branch weights are plain consts (no
                                                  // AscendWeightQuant/Sub on any branch): the L1 gate
                                                  // must reject the whole chain
    bool splitSecondBranchWeightNotQuant = false; // only cube2's weight is a plain const: the
                                                  // L2 per branch skip fuses cube1 and keeps cube2
    bool padQuantOnSecondSlot = false;            // the Pad wiring is swapped: the paddings const on
                                                  // slot 0 and the quant data on slot 1, the form the
                                                  // legacy lenient input matching accepted
    bool directBiasViaCast = false;               // case2 with the bias const wrapped by a Cast
                                                  // feeding the cube bias input directly: the
                                                  // case2+Cast occupied port fix
    bool biasAddViaConcat = false;                // the single-cube BiasAdd feeds a Concat then the Dequant
                                                  // (a form NO legacy pattern accepted, the tightened anchor must skip)
    bool singleCubeConcat = false;                // the single cube output feeds a Concat then the Dequant
                                                  // (not a legacy pattern6 form either)
    bool biasDtypeIsInt32 = false;                // the bias const is int32 already: no fp32->int32 conversion
    bool weightConstViaIdentity = false;          // the weight const feeds the WeightQuant through an Identity
};

std::shared_ptr<Graph> BuildQuantChain(TfMergeQuantTestGraph& tg, const QuantChainOptions& opt)
{
    const std::vector<int64_t> fmapDims = {1, 16, 8, 8};
    const std::vector<int64_t> filterDims = {2, 16, 1, 1};
    const std::vector<int64_t> biasDims = {2};

    auto xInput = tg.CreateInput("x", DT_FLOAT, FORMAT_NCHW, fmapDims);

    // the AscendQuant head (skipped when the negative case wants a plain Data input)
    GNode* quantPtr = nullptr;
    es::EsTensorHolder quantOut;
    if (!opt.quantIsData) {
        GNode& quant = tg.AddNode("quant", "AscendQuant", {{"x", true}});
        float scaleAttr = 1.0F;
        float offsetAttr = 0.5F;
        (void)quant.SetAttr(AscendString("scale"), scaleAttr);
        (void)quant.SetAttr(AscendString("offset"), offsetAttr);
        tg.SetInDesc("quant", kQuantInputPort, DT_FLOAT, FORMAT_NCHW, fmapDims);
        tg.SetOutDesc("quant", kOutPort, DT_INT8, FORMAT_NCHW, fmapDims);
        quantPtr = &quant;
    }

    // the Pad of pattern2/3. the padQuantOnSecondSlot variant swaps the wiring: the paddings
    // const on slot 0 and the quant data on slot 1, the form the legacy lenient input matching
    // accepted as well
    if (opt.withPad) {
        GNode& pad = tg.AddNode("pad", "Pad", {{"x", true}, {"paddings", false}});
        (void)pad;
        const int32_t padQuantPort = opt.padQuantOnSecondSlot ? 1 : kQuantInputPort;
        if (opt.padQuantOnSecondSlot) {
            std::vector<uint8_t> paddingsData(8, 0U);
            tg.CreateConst("paddings", {2, 2}, DT_INT32, paddingsData);
            tg.Connect("paddings", kOutPort, "pad", 0);
        }
        if (quantPtr != nullptr) {
            tg.Connect("quant", kOutPort, "pad", padQuantPort);
        } else {
            tg.ConnectInput(xInput, "pad", padQuantPort);
        }
        tg.SetInDesc("pad", padQuantPort, DT_INT8, FORMAT_NCHW, fmapDims);
        tg.SetOutDesc("pad", kOutPort, DT_INT8, FORMAT_NCHW, fmapDims);
    }

    // the Split of pattern4/5 (two cube branches and one optional Concat tail). the real Split IR
    // carries split_dim on slot 0 (a const scalar) and the data on slot 1; the quantOnSplitDimSlot
    // variant leaves slot 1 empty and feeds the quant into slot 0, the form the legacy lenient
    // input matching accepted as well
    if (opt.withSplit) {
        GNode& split = tg.AddNode("split", "Split", {{"split_dim", true}, {"x", true}}, {{"y1", true}, {"y2", true}});
        (void)split;
        if (opt.quantOnSplitDimSlot) {
            if (quantPtr != nullptr) {
                tg.Connect("quant", kOutPort, "split", kSplitDimInputPort);
            } else {
                tg.ConnectInput(xInput, "split", kSplitDimInputPort);
            }
            tg.SetInDesc("split", kSplitDimInputPort, DT_INT8, FORMAT_NCHW, fmapDims);
        } else {
            std::vector<uint8_t> splitDimData(4, 0U);
            tg.CreateConst("split_dim", {1}, DT_INT32, splitDimData);
            tg.Connect("split_dim", kOutPort, "split", kSplitDimInputPort);
            tg.SetInDesc("split", kSplitDimInputPort, DT_INT32, FORMAT_ND, {1});
            if (quantPtr != nullptr) {
                tg.Connect("quant", kOutPort, "split", kSplitDataInputPort);
            } else {
                tg.ConnectInput(xInput, "split", kSplitDataInputPort);
            }
            tg.SetInDesc("split", kSplitDataInputPort, DT_INT8, FORMAT_NCHW, fmapDims);
        }
        tg.SetOutDesc("split", kSplitOutPort0, DT_INT8, FORMAT_NCHW, fmapDims);
        tg.SetOutDesc("split", kSplitOutPort1, DT_INT8, FORMAT_NCHW, fmapDims);
    }

    // the cube node(s)
    const std::vector<std::pair<std::string, bool>> cubeInputs = {
        {"x", true}, {"filter", true}, {"bias", false}, {"offset_w", false}};

    auto buildCubeWeightQuant = [&](const std::string& cubeName) {
        if (opt.weightQuantIsSub) {
            std::vector<uint8_t> weightData = FloatDataToBytes({1.0F, 2.0F, 3.0F, 4.0F});
            tg.CreateConst("weight_const_" + cubeName, filterDims, DT_FLOAT, weightData);
            GNode& sub = tg.AddNode("sub_" + cubeName, "Sub", {{"x1", true}, {"x2", false}});
            tg.Connect(("weight_const_" + cubeName).c_str(), kOutPort, ("sub_" + cubeName).c_str(), 0);
            tg.SetInDesc("sub_" + cubeName, 0, DT_FLOAT, FORMAT_NCHW, filterDims);
            tg.SetOutDesc("sub_" + cubeName, kOutPort, DT_INT8, FORMAT_NCHW, filterDims);
            tg.Connect(("sub_" + cubeName).c_str(), kOutPort, cubeName.c_str(), kCubeFilterPort);
        } else {
            std::vector<uint8_t> weightData(2 * 16 * 4, 1U);
            std::vector<uint8_t> offsetData(4, 0U);
            tg.CreateConst("weight_const_" + cubeName, filterDims, DT_FLOAT, weightData);
            tg.CreateConst("offset_const_" + cubeName, {1}, DT_FLOAT, offsetData);
            GNode& awq = tg.AddNode("awq_" + cubeName, "AscendWeightQuant", {{"x", true}, {"offset", false}});
            if (opt.weightQuantInputIsData) {
                auto weightInput = tg.CreateInput("weight_data_" + cubeName, DT_FLOAT, FORMAT_NCHW, filterDims);
                auto offsetInput = tg.CreateInput("offset_data_" + cubeName, DT_FLOAT, FORMAT_ND, {1});
                tg.ConnectInput(weightInput, "awq_" + cubeName, 0);
                tg.ConnectInput(offsetInput, "awq_" + cubeName, 1);
            } else {
                // the weight const may feed the WeightQuant through an Identity (the TraceConstNode
                // pierces one Identity level)
                if (opt.weightConstViaIdentity) {
                    GNode& identity = tg.AddNode("identity_" + cubeName, "Identity", {{"x", true}});
                    (void)identity;
                    tg.Connect(("weight_const_" + cubeName).c_str(), kOutPort, ("identity_" + cubeName).c_str(), 0);
                    tg.SetInDesc("identity_" + cubeName, 0, DT_FLOAT, FORMAT_NCHW, filterDims);
                    tg.SetOutDesc("identity_" + cubeName, kOutPort, DT_FLOAT, FORMAT_NCHW, filterDims);
                    tg.Connect(("identity_" + cubeName).c_str(), kOutPort, ("awq_" + cubeName).c_str(), 0);
                } else {
                    tg.Connect(("weight_const_" + cubeName).c_str(), kOutPort, ("awq_" + cubeName).c_str(), 0);
                }
                tg.Connect(("offset_const_" + cubeName).c_str(), kOutPort, ("awq_" + cubeName).c_str(), 1);
            }
            tg.SetInDesc("awq_" + cubeName, 0, DT_FLOAT, FORMAT_NCHW, filterDims);
            tg.SetInDesc("awq_" + cubeName, 1, DT_FLOAT, FORMAT_ND, {1});
            tg.SetOutDesc("awq_" + cubeName, kOutPort, DT_INT8, FORMAT_NCHW, filterDims);
            tg.Connect(("awq_" + cubeName).c_str(), kOutPort, cubeName.c_str(), kCubeFilterPort);
        }
    };

    auto buildCubeBiasAdd = [&](const std::string& cubeName, const std::string& biasAddName,
                                const std::string& tailNode) {
        const std::string biasAddType = opt.biasAddIsAdd ? "Add" : "BiasAdd";
        GNode& biasAdd = tg.AddNode(biasAddName, biasAddType, {{"x", true}, {"bias", false}});
        (void)biasAdd;
        // the bias port of the bias add: the bias is on the first input port when the cube is on
        // the second one (the HandleCase1 fallback), otherwise the bias is on the second port
        const int32_t biasPort = opt.biasOnFirstInput ? kBiasAddXPort : kBiasAddBiasPort;
        if (opt.withCastBias) {
            std::vector<uint8_t> biasData = FloatDataToBytes(kBiasFp32Data);
            tg.CreateConst("bias_const_" + biasAddName, biasDims, DT_FLOAT, biasData);
            GNode& cast = tg.AddNode("cast_" + biasAddName, "Cast", {{"x", true}});
            int64_t dstType = static_cast<int64_t>(DT_FLOAT);
            (void)cast.SetAttr(AscendString("dst_type"), dstType);
            tg.Connect(("bias_const_" + biasAddName).c_str(), kOutPort, ("cast_" + biasAddName).c_str(), 0);
            tg.SetInDesc("cast_" + biasAddName, 0, DT_FLOAT, FORMAT_ND, biasDims);
            tg.SetOutDesc("cast_" + biasAddName, kOutPort, DT_FLOAT, FORMAT_ND, biasDims);
            tg.Connect(("cast_" + biasAddName).c_str(), kOutPort, biasAddName.c_str(), biasPort);
        } else if (!opt.biasAddOnlyCubeInput) {
            // the negative case (biasAddOnlyCubeInput) leaves the bias input unconnected;
            // the bias const may already be int32: no fp32->int32 conversion is expected
            const DataType biasDtype = opt.biasDtypeIsInt32 ? DT_INT32 : DT_FLOAT;
            std::vector<uint8_t> biasData = opt.biasDtypeIsInt32 ? Int32DataToBytes(kBiasInt32Data) :
                                                                   FloatDataToBytes(kBiasFp32Data);
            tg.CreateConst("bias_const_" + biasAddName, biasDims, biasDtype, biasData);
            tg.Connect(("bias_const_" + biasAddName).c_str(), kOutPort, biasAddName.c_str(), biasPort);
        }
        // the cube is on the other input port of the bias add
        const int32_t cubePort = opt.biasOnFirstInput ? kBiasAddBiasPort : kBiasAddXPort;
        tg.Connect(cubeName.c_str(), kOutPort, biasAddName.c_str(), cubePort);
        tg.SetInDesc(biasAddName, kBiasAddXPort, DT_FLOAT, FORMAT_NCHW, {1, 2, 8, 8});
        if (!opt.biasAddOnlyCubeInput) {
            const DataType biasDtype = opt.biasDtypeIsInt32 ? DT_INT32 : DT_FLOAT;
            tg.SetInDesc(biasAddName, kBiasAddBiasPort, biasDtype, FORMAT_ND, biasDims);
        }
        tg.SetOutDesc(biasAddName, kOutPort, DT_FLOAT, FORMAT_NCHW, {1, 2, 8, 8});
        (void)tailNode;
    };

    // single cube chain (pattern0/1/2/3/6)
    if (!opt.withSplit) {
        GNode& cube = tg.AddNode("cube", opt.cubeType, cubeInputs);
        (void)cube;
        if (opt.withPad) {
            tg.Connect("pad", kOutPort, "cube", kCubeFmapPort);
        } else if (quantPtr != nullptr) {
            tg.Connect("quant", kOutPort, "cube", kCubeFmapPort);
        } else {
            tg.ConnectInput(xInput, "cube", kCubeFmapPort);
        }
        tg.SetInDesc("cube", kCubeFmapPort, DT_INT8, FORMAT_NCHW, fmapDims);

        if (opt.withCubeWeightInput) {
            if (opt.withWeightQuant) {
                buildCubeWeightQuant("cube");
            } else {
                auto weightInput = tg.CreateInput("weight_data", DT_FLOAT, FORMAT_NCHW, filterDims);
                tg.ConnectInput(weightInput, "cube", kCubeFilterPort);
            }
            tg.SetInDesc("cube", kCubeFilterPort, DT_FLOAT, FORMAT_NCHW, filterDims);
        }
        tg.SetOutDesc("cube", kOutPort, DT_INT32, FORMAT_NCHW, {1, 2, 8, 8});

        if (opt.withDirectBias) {
            // case2: the cube third input is the bias const directly
            std::vector<uint8_t> biasData = FloatDataToBytes(kBiasFp32Data);
            tg.CreateConst("bias_const", biasDims, DT_FLOAT, biasData);
            if (opt.directBiasViaCast) {
                // the case2+Cast form: a Cast wrapping the bias const feeds the cube bias input,
                // the occupied port the unlink-then-attach fix handles
                GNode& cast = tg.AddNode("cast_bias", "Cast", {{"x", true}});
                (void)cast;
                int64_t dstType = static_cast<int64_t>(DT_FLOAT);
                (void)cast.SetAttr(AscendString("dst_type"), dstType);
                tg.Connect("bias_const", kOutPort, "cast_bias", 0);
                tg.SetInDesc("cast_bias", 0, DT_FLOAT, FORMAT_ND, biasDims);
                tg.SetOutDesc("cast_bias", kOutPort, DT_FLOAT, FORMAT_ND, biasDims);
                tg.Connect("cast_bias", kOutPort, "cube", kCubeBiasPort);
            } else {
                tg.Connect("bias_const", kOutPort, "cube", kCubeBiasPort);
            }
            tg.SetInDesc("cube", kCubeBiasPort, DT_FLOAT, FORMAT_ND, biasDims);
        }

        if (opt.withBiasAdd) {
            buildCubeBiasAdd("cube", "biasadd", "");
            if (opt.withDequant) {
                GNode& dequant = tg.AddNode("dequant", "AscendDequant", {{"x", true}, {"deq_scale", false}});
                (void)dequant;
                std::vector<uint8_t> scaleData(8, 0U);
                tg.CreateConst("deq_scale", {1}, DT_UINT64, scaleData);
                if (opt.biasAddViaConcat) {
                    // the BiasAdd feeds a Concat then the Dequant: no legacy pattern accepted
                    // this form on a direct/pad chain, the tightened anchor must skip it
                    GNode& concat = tg.AddNode("concat", "ConcatV2", {{"x", true}, {"x2", true}});
                    (void)concat;
                    tg.Connect("biasadd", kOutPort, "concat", kConcatInPort0);
                    tg.Connect("deq_scale", kOutPort, "dequant", 1);
                    tg.Connect("concat", kOutPort, "dequant", kQuantInputPort);
                    tg.SetOutDesc("concat", kOutPort, DT_FLOAT, FORMAT_NCHW, {1, 2, 8, 8});
                    tg.SetInDesc("dequant", kQuantInputPort, DT_FLOAT, FORMAT_NCHW, {1, 2, 8, 8});
                } else {
                    tg.Connect("biasadd", kOutPort, "dequant", kQuantInputPort);
                    tg.Connect("deq_scale", kOutPort, "dequant", 1);
                    tg.SetInDesc("dequant", kQuantInputPort, DT_FLOAT, FORMAT_NCHW, {1, 2, 8, 8});
                }
                tg.SetOutDesc("dequant", kOutPort, DT_FLOAT, FORMAT_NCHW, {1, 2, 8, 8});
                return tg.Build("dequant");
            }
            return tg.Build("biasadd");
        }

        if (opt.withDequant) {
            GNode& dequant = tg.AddNode("dequant", "AscendDequant", {{"x", true}, {"deq_scale", false}});
            (void)dequant;
            std::vector<uint8_t> scaleData(8, 0U);
            tg.CreateConst("deq_scale", {1}, DT_UINT64, scaleData);
            if (opt.singleCubeConcat) {
                // the cube output feeds a Concat then the Dequant directly: not a legacy
                // pattern6 form either, the tightened anchor must skip it
                GNode& concat = tg.AddNode("concat", "ConcatV2", {{"x", true}, {"x2", true}});
                (void)concat;
                tg.Connect("cube", kOutPort, "concat", kConcatInPort0);
                tg.Connect("deq_scale", kOutPort, "dequant", 1);
                tg.Connect("concat", kOutPort, "dequant", kQuantInputPort);
                tg.SetOutDesc("concat", kOutPort, DT_INT32, FORMAT_NCHW, {1, 2, 8, 8});
                tg.SetInDesc("dequant", kQuantInputPort, DT_INT32, FORMAT_NCHW, {1, 2, 8, 8});
            } else {
                tg.Connect("cube", kOutPort, "dequant", kQuantInputPort);
                tg.Connect("deq_scale", kOutPort, "dequant", 1);
                tg.SetInDesc("dequant", kQuantInputPort, DT_INT32, FORMAT_NCHW, {1, 2, 8, 8});
            }
            tg.SetOutDesc("dequant", kOutPort, DT_FLOAT, FORMAT_NCHW, {1, 2, 8, 8});
        }
        return opt.withDequant ? tg.Build("dequant") : tg.Build("cube");
    }

    // split chain (pattern4/5): two cubes, optional bias add per cube and one concat tail
    GNode& cube1 = tg.AddNode("cube1", opt.cubeType, cubeInputs);
    GNode& cube2 = tg.AddNode("cube2", opt.cubeType, cubeInputs);
    (void)cube1;
    (void)cube2;
    tg.Connect("split", kSplitOutPort0, "cube1", kCubeFmapPort);
    tg.Connect("split", kSplitOutPort1, "cube2", kCubeFmapPort);
    tg.SetInDesc("cube1", kCubeFmapPort, DT_INT8, FORMAT_NCHW, fmapDims);
    tg.SetInDesc("cube2", kCubeFmapPort, DT_INT8, FORMAT_NCHW, fmapDims);
    // the branch weight builder: the plainWeight variants feed a plain const to the cube filter
    // slot directly (no AscendWeightQuant/Sub wrapper) for the weight validation cases
    auto buildSplitBranchWeight = [&](const std::string& cubeName, bool plainWeight) {
        if (plainWeight) {
            std::vector<uint8_t> plainData(2 * 16 * 4, 1U);
            tg.CreateConst("weight_plain_" + cubeName, filterDims, DT_FLOAT, plainData);
            tg.Connect(("weight_plain_" + cubeName).c_str(), kOutPort, cubeName.c_str(), kCubeFilterPort);
            return;
        }
        buildCubeWeightQuant(cubeName);
    };
    buildSplitBranchWeight("cube1", opt.splitWeightNotQuant);
    buildSplitBranchWeight("cube2", opt.splitWeightNotQuant || opt.splitSecondBranchWeightNotQuant);
    tg.SetInDesc("cube1", kCubeFilterPort, DT_FLOAT, FORMAT_NCHW, filterDims);
    tg.SetInDesc("cube2", kCubeFilterPort, DT_FLOAT, FORMAT_NCHW, filterDims);
    tg.SetOutDesc("cube1", kOutPort, DT_INT32, FORMAT_NCHW, {1, 2, 8, 8});
    tg.SetOutDesc("cube2", kOutPort, DT_INT32, FORMAT_NCHW, {1, 2, 8, 8});

    if (opt.withBiasAdd) {
        buildCubeBiasAdd("cube1", "biasadd1", "");
        buildCubeBiasAdd("cube2", "biasadd2", "");
    }

    GNode& dequant = tg.AddNode("dequant", "AscendDequant", {{"x", true}, {"deq_scale", false}});
    (void)dequant;
    std::vector<uint8_t> scaleData(8, 0U);
    tg.CreateConst("deq_scale", {1}, DT_UINT64, scaleData);
    tg.Connect("deq_scale", kOutPort, "dequant", 1);
    tg.SetOutDesc("dequant", kOutPort, DT_FLOAT, FORMAT_NCHW, {1, 2, 8, 8});

    if (opt.withConcat) {
        GNode& concat = tg.AddNode("concat", "ConcatV2", {{"x", true}, {"x2", true}});
        (void)concat;
        if (opt.withBiasAdd) {
            tg.Connect("biasadd1", kOutPort, "concat", kConcatInPort0);
            tg.Connect("biasadd2", kOutPort, "concat", kConcatInPort1);
        } else {
            tg.Connect("cube1", kOutPort, "concat", kConcatInPort0);
            tg.Connect("cube2", kOutPort, "concat", kConcatInPort1);
        }
        tg.SetOutDesc("concat", kOutPort, DT_INT32, FORMAT_NCHW, {1, 2, 8, 8});
        tg.Connect("concat", kOutPort, "dequant", kQuantInputPort);
        tg.SetInDesc("dequant", kQuantInputPort, DT_INT32, FORMAT_NCHW, {1, 2, 8, 8});
    } else {
        // both cubes feed the dequant directly
        tg.Connect("cube1", kOutPort, "dequant", kQuantInputPort);
        tg.SetInDesc("dequant", kQuantInputPort, DT_INT32, FORMAT_NCHW, {1, 2, 8, 8});
    }
    return tg.Build("dequant");
}

ge::Status RunTfMergeWeightQuantPass(std::shared_ptr<Graph>& graph)
{
    ops::TfMergeWeightQuantFusionPass pass;
    ge::CustomPassContext passContext;
    return pass.Run(graph, passContext);
}

} // namespace

class TfMergeWeightQuantFusionPassTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        fe::PlatformInfo platformInfo;
        fe::OptionalInfo optionalInfo;
        platformInfo.soc_info.arch_type = static_cast<int32_t>(Ops::Base::DAV_3510);
        optionalInfo.soc_version = "dav3510";
        fe::PlatformInfoManager::Instance().platform_info_map_["dav3510"] = platformInfo;
        fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
    }
};

// ============================== L0: the threshold cases ==============================

// pattern0: AscendQuant -> Conv2D(WeightQuant) -> AscendDequant, only the weight merge happens
TEST_F(TfMergeWeightQuantFusionPassTest, Pattern0BasicQuantChainSuccess)
{
    TfMergeQuantTestGraph tg("p0_basic");
    QuantChainOptions opt;
    auto graph = BuildQuantChain(tg, opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), SUCCESS);
    // the AscendWeightQuant branch only updates the descs, no node is removed
    EXPECT_EQ(CountByType(graph, "AscendWeightQuant"), 1);
    EXPECT_EQ(CountByName(graph, "awq_cube"), 1);
    EXPECT_EQ(CountByName(graph, "weight_const_cube"), 1);
    // the cube filter input still comes from the AscendWeightQuant
    EXPECT_EQ(PeerInType(graph, "cube", kCubeFilterPort), "AscendWeightQuant");
    // no bias add and no cube third input, the HandleCase2 does nothing
    EXPECT_EQ(PeerInName(graph, "cube", kCubeBiasPort), "");
}

// pattern1 + case1: the BiasAdd output is relinked to the cube, the bias const is attached to the
// cube bias input and the fp32 data is cast to int32
TEST_F(TfMergeWeightQuantFusionPassTest, Case1BiasAddFusionSuccess)
{
    TfMergeQuantTestGraph tg("case1_bias");
    QuantChainOptions opt;
    opt.withBiasAdd = true;
    auto graph = BuildQuantChain(tg, opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), SUCCESS);
    // the BiasAdd is removed
    EXPECT_EQ(CountByType(graph, "BiasAdd"), 0);
    // the bias const is attached to the cube bias input
    EXPECT_EQ(PeerInType(graph, "cube", kCubeBiasPort), "Const");
    EXPECT_EQ(PeerInName(graph, "cube", kCubeBiasPort), "bias_const_biasadd");
    // the dequant input comes from the cube directly (the BiasAdd is bypassed)
    EXPECT_EQ(PeerInType(graph, "dequant", kQuantInputPort), "Conv2D");
    // the fp32 bias data is cast to int32
    EXPECT_EQ(GetOutputDtype(graph, "bias_const_biasadd", kOutPort), DT_INT32);
    EXPECT_EQ(GetConstInt32Data(graph, "bias_const_biasadd"), kBiasInt32Data);
}

// case2: the cube third input is the bias const directly (the onnx style)
TEST_F(TfMergeWeightQuantFusionPassTest, Case2DirectBiasFusionSuccess)
{
    TfMergeQuantTestGraph tg("case2_direct");
    QuantChainOptions opt;
    opt.withDirectBias = true;
    auto graph = BuildQuantChain(tg, opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), SUCCESS);
    // the bias stays connected on the cube third input, the fp32 data is cast to int32
    EXPECT_EQ(PeerInType(graph, "cube", kCubeBiasPort), "Const");
    EXPECT_EQ(PeerInName(graph, "cube", kCubeBiasPort), "bias_const");
    EXPECT_EQ(GetOutputDtype(graph, "bias_const", kOutPort), DT_INT32);
    EXPECT_EQ(GetConstInt32Data(graph, "bias_const"), kBiasInt32Data);
    // no BiasAdd exists, the quant chain keeps the weight quant merge
    EXPECT_EQ(CountByType(graph, "AscendWeightQuant"), 1);
}

// pattern0 with MatMulV2: the weight/offset const, the weight quant and the cube filter descs
// are all set to HWCN
TEST_F(TfMergeWeightQuantFusionPassTest, MatMulV2WeightQuantHwcnFormatSuccess)
{
    TfMergeQuantTestGraph tg("matmul_hwcn");
    QuantChainOptions opt;
    opt.cubeType = "MatMulV2";
    auto graph = BuildQuantChain(tg, opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), SUCCESS);
    EXPECT_EQ(GetOutputFormat(graph, "weight_const_cube", kOutPort), FORMAT_HWCN);
    EXPECT_EQ(GetOutputFormat(graph, "offset_const_cube", kOutPort), FORMAT_HWCN);
    EXPECT_EQ(GetInputFormat(graph, "awq_cube", 0), FORMAT_HWCN);
    EXPECT_EQ(GetInputFormat(graph, "awq_cube", 1), FORMAT_HWCN);
    EXPECT_EQ(GetOutputFormat(graph, "awq_cube", kOutPort), FORMAT_HWCN);
    EXPECT_EQ(GetInputFormat(graph, "cube", kCubeFilterPort), FORMAT_HWCN);
}

// ============================== L1: the combination cases ==============================

// the legacy Sub branch: the Sub wrapper is removed and the weight const is relinked to the cube
TEST_F(TfMergeWeightQuantFusionPassTest, SubWeightQuantFusionSuccess)
{
    TfMergeQuantTestGraph tg("sub_wq");
    QuantChainOptions opt;
    opt.weightQuantIsSub = true;
    auto graph = BuildQuantChain(tg, opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), SUCCESS);
    EXPECT_EQ(CountByType(graph, "Sub"), 0);
    EXPECT_EQ(PeerInType(graph, "cube", kCubeFilterPort), "Const");
    EXPECT_EQ(PeerInName(graph, "cube", kCubeFilterPort), "weight_const_cube");
}

// the bias wrapped by a Cast: the Cast node is removed and the traced const is attached
TEST_F(TfMergeWeightQuantFusionPassTest, Case1CastBiasFusionSuccess)
{
    TfMergeQuantTestGraph tg("cast_bias");
    QuantChainOptions opt;
    opt.withBiasAdd = true;
    opt.withCastBias = true;
    auto graph = BuildQuantChain(tg, opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), SUCCESS);
    EXPECT_EQ(CountByType(graph, "Cast"), 0);
    EXPECT_EQ(CountByType(graph, "BiasAdd"), 0);
    EXPECT_EQ(PeerInType(graph, "cube", kCubeBiasPort), "Const");
    EXPECT_EQ(PeerInName(graph, "cube", kCubeBiasPort), "bias_const_biasadd");
    EXPECT_EQ(PeerInType(graph, "dequant", kQuantInputPort), "Conv2D");
}

// pattern2: AscendQuant -> Pad -> Conv2D(WeightQuant) -> AscendDequant
TEST_F(TfMergeWeightQuantFusionPassTest, PadChainFusionSuccess)
{
    TfMergeQuantTestGraph tg("pad_chain");
    QuantChainOptions opt;
    opt.withPad = true;
    opt.withBiasAdd = true;
    auto graph = BuildQuantChain(tg, opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), SUCCESS);
    EXPECT_EQ(CountByType(graph, "Pad"), 1);
    EXPECT_EQ(CountByType(graph, "BiasAdd"), 0);
    EXPECT_EQ(PeerInType(graph, "cube", kCubeFmapPort), "Pad");
    EXPECT_EQ(PeerInType(graph, "cube", kCubeBiasPort), "Const");
    EXPECT_EQ(PeerInType(graph, "dequant", kQuantInputPort), "Conv2D");
}

// pattern5: AscendQuant -> Split -> 2x Conv2D(WeightQuant) -> ConcatV2 -> AscendDequant
TEST_F(TfMergeWeightQuantFusionPassTest, SplitChainFusionSuccess)
{
    TfMergeQuantTestGraph tg("split_chain");
    QuantChainOptions opt;
    opt.withSplit = true;
    opt.withConcat = true;
    auto graph = BuildQuantChain(tg, opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), SUCCESS);
    // both cubes are processed, no cube is removed
    EXPECT_EQ(CountByType(graph, "Conv2D"), 2);
    EXPECT_EQ(CountByType(graph, "AscendWeightQuant"), 2);
    EXPECT_EQ(PeerInType(graph, "cube1", kCubeFmapPort), "Split");
    EXPECT_EQ(PeerInType(graph, "cube2", kCubeFmapPort), "Split");
    EXPECT_EQ(PeerInType(graph, "concat", kConcatInPort0), "Conv2D");
    EXPECT_EQ(PeerInType(graph, "concat", kConcatInPort1), "Conv2D");
}

// pattern4: AscendQuant -> Split -> 2x (Conv2D(WeightQuant) -> BiasAdd) -> ConcatV2 -> AscendDequant
TEST_F(TfMergeWeightQuantFusionPassTest, SplitWithBiasAddFusionSuccess)
{
    TfMergeQuantTestGraph tg("split_bias");
    QuantChainOptions opt;
    opt.withSplit = true;
    opt.withBiasAdd = true;
    opt.withConcat = true;
    auto graph = BuildQuantChain(tg, opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), SUCCESS);
    // both BiasAdd nodes of the split branches are removed and the biases are merged
    EXPECT_EQ(CountByType(graph, "BiasAdd"), 0);
    EXPECT_EQ(PeerInType(graph, "cube1", kCubeBiasPort), "Const");
    EXPECT_EQ(PeerInType(graph, "cube2", kCubeBiasPort), "Const");
    // the concat inputs come from the cubes directly
    EXPECT_EQ(PeerInType(graph, "concat", kConcatInPort0), "Conv2D");
    EXPECT_EQ(PeerInType(graph, "concat", kConcatInPort1), "Conv2D");
}

// pattern6: MatMulV2 without WeightQuant, the Add is the bias add, the weight input is set HWCN
TEST_F(TfMergeWeightQuantFusionPassTest, Pattern6MatMulV2AddNoWeightQuantSuccess)
{
    TfMergeQuantTestGraph tg("p6_matmul");
    QuantChainOptions opt;
    opt.cubeType = "MatMulV2";
    opt.withWeightQuant = false;
    opt.withBiasAdd = true;
    opt.biasAddIsAdd = true;
    auto graph = BuildQuantChain(tg, opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), SUCCESS);
    EXPECT_EQ(CountByType(graph, "Add"), 0);
    // the weight input desc of the cube is set to HWCN (the null weight quant branch)
    EXPECT_EQ(GetInputFormat(graph, "cube", kCubeFilterPort), FORMAT_HWCN);
    EXPECT_EQ(GetOutputFormat(graph, "weight_data", kOutPort), FORMAT_HWCN);
    EXPECT_EQ(PeerInType(graph, "cube", kCubeBiasPort), "Const");
    EXPECT_EQ(PeerInType(graph, "dequant", kQuantInputPort), "MatMulV2");
}

// pattern6 with BatchMatMulV2
TEST_F(TfMergeWeightQuantFusionPassTest, Pattern6BatchMatMulV2Success)
{
    TfMergeQuantTestGraph tg("p6_bmm");
    QuantChainOptions opt;
    opt.cubeType = "BatchMatMulV2";
    opt.withWeightQuant = false;
    opt.withBiasAdd = true;
    opt.biasAddIsAdd = true;
    auto graph = BuildQuantChain(tg, opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), SUCCESS);
    EXPECT_EQ(CountByType(graph, "Add"), 0);
    EXPECT_EQ(GetInputFormat(graph, "cube", kCubeFilterPort), FORMAT_HWCN);
}

// HandleCase1 fallback: the cube is the second input of the BiasAdd, the bias is the first input
TEST_F(TfMergeWeightQuantFusionPassTest, BiasAddCubeOnSecondInputSuccess)
{
    TfMergeQuantTestGraph tg("bias_first");
    QuantChainOptions opt;
    opt.withBiasAdd = true;
    opt.biasOnFirstInput = true;
    auto graph = BuildQuantChain(tg, opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), SUCCESS);
    EXPECT_EQ(CountByType(graph, "BiasAdd"), 0);
    EXPECT_EQ(PeerInType(graph, "cube", kCubeBiasPort), "Const");
}

// ============================== L2: the negative cases ==============================

TEST_F(TfMergeWeightQuantFusionPassTest, NullGraphNotChanged)
{
    std::shared_ptr<Graph> graph = nullptr;
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), GRAPH_NOT_CHANGED);
}

// the cube input0 is a plain Data node without the AscendQuant anchor
TEST_F(TfMergeWeightQuantFusionPassTest, NoQuantInputNotChanged)
{
    TfMergeQuantTestGraph tg("no_quant");
    QuantChainOptions opt;
    opt.quantIsData = true;
    auto graph = BuildQuantChain(tg, opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountByType(graph, "AscendWeightQuant"), 1);
}

// the chain tail has no AscendDequant
TEST_F(TfMergeWeightQuantFusionPassTest, NoDequantOutputNotChanged)
{
    TfMergeQuantTestGraph tg("no_dequant");
    QuantChainOptions opt;
    opt.withDequant = false;
    auto graph = BuildQuantChain(tg, opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountByType(graph, "AscendWeightQuant"), 1);
}

// the Pad upstream is not an AscendQuant
TEST_F(TfMergeWeightQuantFusionPassTest, PadWithoutQuantNotChanged)
{
    TfMergeQuantTestGraph tg("pad_noq");
    QuantChainOptions opt;
    opt.withPad = true;
    opt.quantIsData = true;
    auto graph = BuildQuantChain(tg, opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), GRAPH_NOT_CHANGED);
}

// the Split chain cube type is not in the pattern4/5 set (MatMulV2)
TEST_F(TfMergeWeightQuantFusionPassTest, SplitWithMatMulNotChanged)
{
    TfMergeQuantTestGraph tg("split_mm");
    QuantChainOptions opt;
    opt.cubeType = "MatMulV2";
    opt.withSplit = true;
    opt.withConcat = true;
    auto graph = BuildQuantChain(tg, opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), GRAPH_NOT_CHANGED);
}

// a non MatMul family cube whose input1 is not a WeightQuant
TEST_F(TfMergeWeightQuantFusionPassTest, ConvWithoutWeightQuantNotChanged)
{
    TfMergeQuantTestGraph tg("conv_nowq");
    QuantChainOptions opt;
    opt.withWeightQuant = false;
    auto graph = BuildQuantChain(tg, opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), GRAPH_NOT_CHANGED);
}

// the AscendWeightQuant inputs are Data nodes (no const can be traced)
TEST_F(TfMergeWeightQuantFusionPassTest, WeightQuantInputNotConstFailed)
{
    TfMergeQuantTestGraph tg("awq_noconst");
    QuantChainOptions opt;
    opt.weightQuantInputIsData = true;
    auto graph = BuildQuantChain(tg, opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), GRAPH_FAILED);
}

// pattern6 MatMulV2 whose weight input is not connected. The cube output goes through the
// BiasAdd intermediary (the p6 direct-Dequant form matched no legacy pattern and is anchor
// rejected), the residual graph passes the anchor and fails inside the MergeWeight null branch
TEST_F(TfMergeWeightQuantFusionPassTest, MatMulV2WithoutWeightInputFailed)
{
    TfMergeQuantTestGraph tg("mm_noweight");
    QuantChainOptions opt;
    opt.cubeType = "MatMulV2";
    opt.withWeightQuant = false;
    opt.withCubeWeightInput = false;
    opt.withBiasAdd = true;
    auto graph = BuildQuantChain(tg, opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), GRAPH_FAILED);
}

// the BiasAdd has only the cube input, the HandleCase1 returns not changed (the weight merge is done)
TEST_F(TfMergeWeightQuantFusionPassTest, BiasAddSingleInputNotChanged)
{
    TfMergeQuantTestGraph tg("bias_single");
    QuantChainOptions opt;
    opt.withBiasAdd = true;
    opt.biasAddOnlyCubeInput = true;
    auto graph = BuildQuantChain(tg, opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), GRAPH_NOT_CHANGED);
    // the BiasAdd is kept
    EXPECT_EQ(CountByType(graph, "BiasAdd"), 1);
}

// ================== the tightened output anchor cases (review feedback M1/M2) ==================

// M1 case1: a direct chain BiasAdd feeding a Concat then the Dequant is NOT a legacy pattern
// form (pattern1 requires BiasAdd -> AscendDequant directly), the tightened anchor must skip it
TEST_F(TfMergeWeightQuantFusionPassTest, DirectBiasAddViaConcatNotChanged)
{
    TfMergeQuantTestGraph tg("bias_via_concat");
    QuantChainOptions opt;
    opt.withBiasAdd = true;
    opt.biasAddViaConcat = true;
    auto graph = BuildQuantChain(tg, opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), GRAPH_NOT_CHANGED);
    // nothing is fused: the BiasAdd is kept and no bias is attached to the cube
    EXPECT_EQ(CountByType(graph, "BiasAdd"), 1);
    EXPECT_EQ(CountByType(graph, "ConcatV2"), 1);
    EXPECT_EQ(PeerInName(graph, "cube", kCubeBiasPort), "");
}

// M1 case2: a pattern6 MatMulV2 feeding a Concat then the Dequant directly matched no legacy
// pattern (pattern6 requires Add/BiasAdd in between), the tightened anchor must skip it
TEST_F(TfMergeWeightQuantFusionPassTest, Pattern6ConcatDirectNotChanged)
{
    TfMergeQuantTestGraph tg("p6_concat");
    QuantChainOptions opt;
    opt.cubeType = "MatMulV2";
    opt.withWeightQuant = false;
    opt.singleCubeConcat = true;
    auto graph = BuildQuantChain(tg, opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountByType(graph, "ConcatV2"), 1);
    // the pattern6 HWCN weight update did not happen either
    EXPECT_NE(GetInputFormat(graph, "cube", kCubeFilterPort), FORMAT_HWCN);
}

// M1 case2b: a pattern6 MatMulV2 whose output reaches the AscendDequant directly (no Add/BiasAdd
// in between) matched no legacy pattern either (the legacy pattern6 requires the intermediary),
// the tightened anchor must skip it and no format mutation may happen
TEST_F(TfMergeWeightQuantFusionPassTest, Pattern6DirectDequantNotChanged)
{
    TfMergeQuantTestGraph tg("p6_direct_dequant");
    QuantChainOptions opt;
    opt.cubeType = "MatMulV2";
    opt.withWeightQuant = false;
    auto graph = BuildQuantChain(tg, opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), GRAPH_NOT_CHANGED);
    // the pattern6 HWCN weight update did not happen either
    EXPECT_NE(GetInputFormat(graph, "cube", kCubeFilterPort), FORMAT_HWCN);
    // the dequant still consumes the cube output directly
    EXPECT_EQ(PeerInType(graph, "dequant", kQuantInputPort), "MatMulV2");
}

// M1 case3: a Conv3D on the split chain feeding a Concat directly matched no legacy pattern
// (pattern5 cube set is {Conv2D} only and pattern4 requires the BiasAdd in between)
TEST_F(TfMergeWeightQuantFusionPassTest, SplitConv3DDirectConcatNotChanged)
{
    TfMergeQuantTestGraph tg("split_c3d_concat");
    QuantChainOptions opt;
    opt.cubeType = "Conv3D";
    opt.withSplit = true;
    opt.withConcat = true;
    auto graph = BuildQuantChain(tg, opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountByType(graph, "Conv3D"), 2);
    EXPECT_EQ(CountByType(graph, "ConcatV2"), 1);
}

// M2: a split branch BiasAdd whose bias input is missing fails the pass instead of falling back
// to the first input (which is the cube itself and would create a self loop)
TEST_F(TfMergeWeightQuantFusionPassTest, SplitBiasAddMissingBiasInputFailed)
{
    TfMergeQuantTestGraph tg("split_no_bias");
    QuantChainOptions opt;
    opt.withSplit = true;
    opt.withBiasAdd = true;
    opt.withConcat = true;
    opt.biasAddOnlyCubeInput = true;
    auto graph = BuildQuantChain(tg, opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), GRAPH_FAILED);
    // no self loop is created on the cube bias input
    EXPECT_EQ(PeerInName(graph, "cube1", kCubeBiasPort), "");
    EXPECT_EQ(PeerInName(graph, "cube2", kCubeBiasPort), "");
}

// the split data slot check follows the legacy lenient input matching: the AscendQuant feeding
// the split_dim slot (slot 0, with the data slot left empty) is still accepted as the producer
TEST_F(TfMergeWeightQuantFusionPassTest, SplitQuantOnDimSlotFusedSuccess)
{
    TfMergeQuantTestGraph tg("split_quant_dim_slot");
    QuantChainOptions opt;
    opt.withSplit = true;
    opt.withConcat = true;
    opt.quantOnSplitDimSlot = true;
    auto graph = BuildQuantChain(tg, opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), SUCCESS);
    // both cubes are fused through the split chain
    EXPECT_EQ(CountByType(graph, "Conv2D"), 2);
    EXPECT_EQ(PeerInType(graph, "cube1", kCubeFmapPort), "Split");
    EXPECT_EQ(PeerInType(graph, "cube2", kCubeFmapPort), "Split");
    EXPECT_EQ(PeerInType(graph, "concat", kConcatInPort0), "Conv2D");
    EXPECT_EQ(PeerInType(graph, "concat", kConcatInPort1), "Conv2D");
}

// L1: the split chain whose cube weight inputs are all plain consts (no AscendWeightQuant/Sub on
// any branch) never matched the legacy pattern (the PATN_WEIGHTQUANT role is typed), the Run
// weight gate must reject it and no format mutation may happen
TEST_F(TfMergeWeightQuantFusionPassTest, SplitWeightNotQuantNotChanged)
{
    TfMergeQuantTestGraph tg("split_plain_weight");
    QuantChainOptions opt;
    opt.withSplit = true;
    opt.withConcat = true;
    opt.splitWeightNotQuant = true;
    auto graph = BuildQuantChain(tg, opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), GRAPH_NOT_CHANGED);
    // no format mutation on any branch weight input
    EXPECT_NE(GetInputFormat(graph, "cube1", kCubeFilterPort), FORMAT_HWCN);
    EXPECT_NE(GetInputFormat(graph, "cube2", kCubeFilterPort), FORMAT_HWCN);
}

// L2: the split chain where only the sibling cube2 carries a plain const weight: the triggering
// cube1 is fused, the mistyped sibling branch is skipped instead of failing the whole pass (the
// legacy at(1) hard fail killed the fusion of the valid siblings too)
TEST_F(TfMergeWeightQuantFusionPassTest, SplitSiblingWeightNotQuantSuccess)
{
    TfMergeQuantTestGraph tg("split_sibling_plain");
    QuantChainOptions opt;
    opt.withSplit = true;
    opt.withConcat = true;
    opt.splitSecondBranchWeightNotQuant = true;
    auto graph = BuildQuantChain(tg, opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), SUCCESS);
    // the valid branch keeps its AscendWeightQuant (the AWQ branch only updates the descs)
    EXPECT_EQ(CountByType(graph, "AscendWeightQuant"), 1);
    EXPECT_EQ(PeerInType(graph, "cube1", kCubeFilterPort), "AscendWeightQuant");
    EXPECT_EQ(PeerInName(graph, "cube1", kCubeFilterPort), "awq_cube1");
    // the mistyped sibling branch is untouched: the plain const keeps feeding cube2
    EXPECT_EQ(PeerInType(graph, "cube2", kCubeFilterPort), "Const");
    EXPECT_EQ(PeerInName(graph, "cube2", kCubeFilterPort), "weight_plain_cube2");
}

// the Pad wiring with the paddings const on slot 0 and the quant data on slot 1 matched the
// legacy engine too (the lenient input matching of SetInputs(PAD, {QUANT})), the pad chain must
// still fuse through the all-slot scan
TEST_F(TfMergeWeightQuantFusionPassTest, PadQuantOnSecondSlotSuccess)
{
    TfMergeQuantTestGraph tg("pad_quant_slot1");
    QuantChainOptions opt;
    opt.withPad = true;
    opt.withBiasAdd = true;
    opt.padQuantOnSecondSlot = true;
    auto graph = BuildQuantChain(tg, opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), SUCCESS);
    // the pad chain fusion happened: the bias add is merged into the cube
    EXPECT_EQ(CountByType(graph, "BiasAdd"), 0);
    EXPECT_EQ(PeerInType(graph, "cube", kCubeBiasPort), "Const");
    EXPECT_EQ(PeerInType(graph, "cube", kCubeFmapPort), "Pad");
}

// case2 with the bias const wrapped by a Cast feeding the cube bias input directly: the cast
// occupies the bias slot, the unlink-then-attach fix frees the port before the const edge lands
// and the cast is absorbed by the deferred removal (the pre-fix code added the const edge onto
// the occupied port: a duplicate edge at best or a hard failure, and the cast was never removed)
TEST_F(TfMergeWeightQuantFusionPassTest, Case2DirectBiasViaCastSuccess)
{
    TfMergeQuantTestGraph tg("case2_cast");
    QuantChainOptions opt;
    opt.withDirectBias = true;
    opt.directBiasViaCast = true;
    auto graph = BuildQuantChain(tg, opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), SUCCESS);
    // the cast is unlinked, absorbed and removed; the traced const feeds the cube bias input
    EXPECT_EQ(CountByType(graph, "Cast"), 0);
    EXPECT_EQ(PeerInType(graph, "cube", kCubeBiasPort), "Const");
    EXPECT_EQ(PeerInName(graph, "cube", kCubeBiasPort), "bias_const");
}

// ========================== the coverage gap supplement cases ==========================

// an int32 bias const is merged without any fp32->int32 conversion branch
TEST_F(TfMergeWeightQuantFusionPassTest, Int32BiasNoConversionSuccess)
{
    TfMergeQuantTestGraph tg("int32_bias");
    QuantChainOptions opt;
    opt.withBiasAdd = true;
    opt.biasDtypeIsInt32 = true;
    auto graph = BuildQuantChain(tg, opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), SUCCESS);
    EXPECT_EQ(CountByType(graph, "BiasAdd"), 0);
    EXPECT_EQ(PeerInName(graph, "cube", kCubeBiasPort), "bias_const_biasadd");
    // the dtype keeps int32 and the data is untouched
    EXPECT_EQ(GetOutputDtype(graph, "bias_const_biasadd", kOutPort), DT_INT32);
    EXPECT_EQ(GetConstInt32Data(graph, "bias_const_biasadd"), kBiasInt32Data);
}

// the weight const traced through an Identity wrapper is still found by the weight merge
TEST_F(TfMergeWeightQuantFusionPassTest, IdentityWeightConstTraceSuccess)
{
    TfMergeQuantTestGraph tg("identity_wq");
    QuantChainOptions opt;
    opt.cubeType = "MatMulV2";
    opt.weightConstViaIdentity = true;
    auto graph = BuildQuantChain(tg, opt);
    ASSERT_NE(graph, nullptr);
    EXPECT_EQ(RunTfMergeWeightQuantPass(graph), SUCCESS);
    // the weight const behind the Identity gets the HWCN format: the trace pierced the Identity
    EXPECT_EQ(GetOutputFormat(graph, "weight_const_cube", kOutPort), FORMAT_HWCN);
    EXPECT_EQ(GetOutputFormat(graph, "offset_const_cube", kOutPort), FORMAT_HWCN);
    EXPECT_EQ(GetInputFormat(graph, "cube", kCubeFilterPort), FORMAT_HWCN);
}
