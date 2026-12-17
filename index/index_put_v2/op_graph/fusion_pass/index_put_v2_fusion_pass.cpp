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
 * \file index_put_v2_fusion_pass.cpp
 * \brief IndexPutV2 fusion pass: IndexPutV2 -> LinearIndexV2 + Sort + IndexPutWithSortV2
 */

#include <limits>
#include <vector>
#include <utility>
#include <string>
#include <memory>
#include <algorithm>
#include "common/inc/error_util.h"
#include "index_put_v2_fusion_pass.h"
#include "es_nn_ops.h"
#include "es_math_ops.h"
#include "platform/platform_info.h"
#include "ge/ge_utils.h"
#include "ge/fusion/graph_rewriter.h"
#include "log/log.h"
#include "register/register_custom_pass.h"
#include "index_put_v2_utils.h"

namespace ge::fusion {

using namespace ge;
using namespace fe;

namespace {
const std::string kPassName = "IndexPutV2FusionPass";

constexpr size_t kIdxX = 0;
constexpr size_t kIdxValue = 1;
constexpr size_t kIdxIndexedSizes = 2;
constexpr size_t kIdxIndexedStrides = 3;
constexpr size_t kFixedInputNum = 4;
constexpr int32_t kPortSelfRef = 0;
constexpr int32_t kPortValues = 1;
constexpr int32_t kPortMasks = 2;
constexpr int32_t kPortIndicesBase = 3;
constexpr int32_t kSortPortSelf = 0;
constexpr int32_t kSortPortSortIdx = 1;
constexpr int32_t kSortPortPosIdx = 2;
constexpr int32_t kSortPortValue = 3;

bool CheckDtype(DataType dtype, const std::vector<DataType>& validTypes)
{
    return std::find(validTypes.begin(), validTypes.end(), dtype) != validTypes.end();
}

struct StaticIndexLayout {
    std::vector<int64_t> mask;
    std::vector<int64_t> strides;
    std::vector<int64_t> sizes;
    DataType metadataType = DT_INT32;
    DataType indexType = DT_INT32;
    int64_t indexCount = 1;
};

bool GetStaticIndexLayout(const GNode& node, const IndexPutV2InputInfo& info, StaticIndexLayout& layout)
{
    if (std::any_of(info.valueDims.begin(), info.valueDims.end(), [](int64_t dim) { return dim < 0; })) {
        return false;
    }
    Tensor tensor;
    if (node.GetInputConstData(kIdxIndexedSizes, tensor) != GRAPH_SUCCESS || tensor.GetDataType() != DT_INT64 ||
        tensor.GetData() == nullptr || info.indexedSizeDims.size() != 1 || info.indexedSizeDims[0] <= 0 ||
        static_cast<size_t>(info.indexedSizeDims[0]) > info.xDims.size() ||
        tensor.GetSize() != static_cast<size_t>(info.indexedSizeDims[0]) * sizeof(int64_t)) {
        return false;
    }
    const auto* flags = reinterpret_cast<const int64_t*>(tensor.GetData());
    layout.mask.assign(flags, flags + info.indexedSizeDims[0]);
    layout.mask.resize(info.xDims.size(), 0);
    int64_t stride = 1;
    for (size_t axis = info.xDims.size(); axis-- > 0;) {
        const int64_t size = info.xDims[axis];
        if (size <= 0 || stride > std::numeric_limits<int64_t>::max() / size) {
            return false;
        }
        if (layout.mask[axis] == 1) {
            layout.strides.push_back(stride);
            layout.sizes.push_back(size);
        } else if (layout.mask[axis] != 0) {
            return false;
        }
        stride *= size;
    }
    if (layout.sizes.empty() || layout.sizes.size() != info.indicesDims.size()) {
        return false;
    }
    // The dynamic input list contains only active axes, in increasing axis order.
    std::reverse(layout.strides.begin(), layout.strides.end());
    std::reverse(layout.sizes.begin(), layout.sizes.end());
    for (const auto& shape : info.indicesDims) {
        if (shape != info.indicesDims.front()) {
            return false;
        }
    }
    // Sort's permutation (and the writeback position input) is int32.
    for (const int64_t dim : info.indicesDims.front()) {
        if (dim <= 0 || layout.indexCount > std::numeric_limits<int32_t>::max() / dim) {
            return false;
        }
        layout.indexCount *= dim;
    }
    if (stride > std::numeric_limits<int32_t>::max()) {
        layout.metadataType = DT_INT64;
    }
    if (layout.metadataType == DT_INT64 ||
        std::find(info.indicesDtypes.begin(), info.indicesDtypes.end(), DT_INT64) != info.indicesDtypes.end()) {
        layout.indexType = DT_INT64;
    }
    return true;
}

es::EsTensorHolder CreateIndexMetadata(es::EsGraphBuilder& builder, const std::vector<int64_t>& values, DataType type)
{
    const std::vector<int64_t> shape{static_cast<int64_t>(values.size())};
    if (type == DT_INT64) {
        return builder.CreateConst(values, shape, DT_INT64, FORMAT_ND);
    }
    return builder.CreateConst(std::vector<int32_t>(values.begin(), values.end()), shape, DT_INT32, FORMAT_ND);
}

void UpdateTensorDescsSortV2(const IndexPutV2InputInfo& info, const StaticIndexLayout& layout,
                             const es::EsTensorHolder& linearIndex, const es::EsTensorHolder& sortIndex,
                             const es::EsTensorHolder& posIdx, const es::EsTensorHolder& posIdxCast,
                             const es::EsTensorHolder& indexPutWithSort)
{
    const TensorDesc metadataDesc(Shape({info.indicesNum}), FORMAT_ND, layout.metadataType);
    const std::vector<int64_t> linearIndexDims{layout.indexCount};
    const DataType linearIndexDtype = layout.indexType;
    TensorDesc linearIndexOutputDesc(Shape(linearIndexDims), FORMAT_ND, linearIndexDtype);
    linearIndex.GetProducer()->UpdateOutputDesc(0, linearIndexOutputDesc);
    for (int64_t i = 0; i < info.indicesNum; ++i) {
        TensorDesc indicesDesc(Shape(info.indicesDims[i]), info.indicesFmt, layout.indexType);
        linearIndex.GetProducer()->UpdateInputDesc(static_cast<uint32_t>(i), indicesDesc);
    }
    linearIndex.GetProducer()->UpdateInputDesc(static_cast<uint32_t>(info.indicesNum), metadataDesc);
    linearIndex.GetProducer()->UpdateInputDesc(static_cast<uint32_t>(info.indicesNum + 1), metadataDesc);

    // Update the Sort input and output descriptors.
    TensorDesc sortInputDesc(Shape(linearIndexDims), FORMAT_ND, linearIndexDtype);
    sortIndex.GetProducer()->UpdateInputDesc(0, sortInputDesc);
    TensorDesc sortOutputDesc(Shape(linearIndexDims), FORMAT_ND, linearIndexDtype);
    sortIndex.GetProducer()->UpdateOutputDesc(0, sortOutputDesc);
    TensorDesc posIdxOutputDesc(Shape(linearIndexDims), FORMAT_ND, DT_INT32);
    posIdx.GetProducer()->UpdateOutputDesc(1, posIdxOutputDesc);

    // Update the Cast input and output descriptors.
    TensorDesc castInputDesc(Shape(linearIndexDims), FORMAT_ND, DT_INT32);
    posIdxCast.GetProducer()->UpdateInputDesc(0, castInputDesc);
    TensorDesc castOutputDesc(Shape(linearIndexDims), FORMAT_ND, DT_INT32);
    posIdxCast.GetProducer()->UpdateOutputDesc(0, castOutputDesc);

    // Update the IndexPutWithSortV2 input and output descriptors.
    TensorDesc indexPutInputXDesc(Shape(info.xDims), info.xFmt, info.xDtype);
    indexPutWithSort.GetProducer()->UpdateInputDesc(kSortPortSelf, indexPutInputXDesc);
    TensorDesc indexPutInputSortIdxDesc(Shape(linearIndexDims), FORMAT_ND, linearIndexDtype);
    indexPutWithSort.GetProducer()->UpdateInputDesc(kSortPortSortIdx, indexPutInputSortIdxDesc);
    TensorDesc indexPutInputPosDesc(Shape(linearIndexDims), FORMAT_ND, DT_INT32);
    indexPutWithSort.GetProducer()->UpdateInputDesc(kSortPortPosIdx, indexPutInputPosDesc);
    TensorDesc indexPutInputValueDesc(Shape(info.valueDims), info.valueFmt, info.valueDtype);
    indexPutWithSort.GetProducer()->UpdateInputDesc(kSortPortValue, indexPutInputValueDesc);
    TensorDesc indexPutOutputDesc(Shape(info.xDims), info.xFmt, info.xDtype);
    indexPutWithSort.GetProducer()->UpdateOutputDesc(0, indexPutOutputDesc);
}
} // namespace

bool IndexPutV2FusionPass::CheckPlatform() const
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    if (PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS) {
        OP_LOGI(kPassName.c_str(), "Get platform_info failed.");
        return false;
    }
    const std::string soc = platformInfo.str_info.short_soc_version;
    if (soc != "Ascend950" && soc != "MC62" && soc != "Ascend960DT" && soc != "Ascend960PR") {
        OP_LOGI(kPassName.c_str(), "Platform %s is not supported, only Ascend950, MC62, Ascend960DT and Ascend960PR",
                soc.c_str());
        return false;
    }
    return true;
}

bool IndexPutV2FusionPass::CheckDeterministic(ge::CustomPassContext& passContext) const
{
    ge::AscendString optionValue;
    ge::AscendString optionKey = ge::configure_option::DETERMINISTIC;

    ge::graphStatus status = passContext.GetOptionValue(optionKey, optionValue);
    if (status == ge::GRAPH_SUCCESS) {
        std::string value(optionValue.GetString());
        OP_LOGD(kPassName.c_str(), "Deterministic option found, value: %s", value.c_str());
        bool isEnabled = (value == "1");
        OP_LOGD(kPassName.c_str(), "Deterministic mode: %s", isEnabled ? "ENABLED" : "DISABLED");
        return isEnabled;
    }
    OP_LOGW(kPassName.c_str(), "Failed to get deterministic option (status=%d), skip fusion", static_cast<int>(status));

    return false;
}

bool IndexPutV2FusionPass::CheckDtypes(const GNode& node, int64_t indicesNum) const
{
    std::vector<DataType> dtypes = {DT_BOOL, DT_INT8, DT_UINT8, DT_FLOAT16, DT_BF16, DT_INT32, DT_FLOAT, DT_INT64};
    std::vector<DataType> deterministicDtypes = {DT_FLOAT16, DT_BF16, DT_FLOAT};
    TensorDesc xDesc;
    if (node.GetInputDesc(kIdxX, xDesc) != SUCCESS) {
        OP_LOGI(kPassName.c_str(), "GetInputDesc for x failed");
        return false;
    }
    DataType xDtype = xDesc.GetDataType();
    if (!CheckDtype(xDtype, dtypes)) {
        OP_LOGI(kPassName.c_str(), "x dtype does not support, actual: %d", static_cast<int>(xDtype));
        return false;
    }

    TensorDesc valueDesc;
    if (node.GetInputDesc(kIdxValue, valueDesc) != SUCCESS) {
        OP_LOGI(kPassName.c_str(), "GetInputDesc for value failed");
        return false;
    }
    DataType valueDtype = valueDesc.GetDataType();
    if (!CheckDtype(valueDtype, dtypes)) {
        OP_LOGI(kPassName.c_str(), "value dtype does not support, actual: %d", static_cast<int>(valueDtype));
        return false;
    }

    if (xDtype != valueDtype) {
        OP_LOGI(kPassName.c_str(), "x dtype should be the same as value dtype, x: %d, value: %d",
                static_cast<int>(xDtype), static_cast<int>(valueDtype));
        return false;
    }

    TensorDesc yDesc;
    if (node.GetOutputDesc(0, yDesc) != SUCCESS) {
        OP_LOGI(kPassName.c_str(), "GetOutputDesc for y failed");
        return false;
    }
    DataType yDtype = yDesc.GetDataType();
    if (!CheckDtype(yDtype, dtypes)) {
        OP_LOGI(kPassName.c_str(), "y dtype does not support, actual: %d", static_cast<int>(yDtype));
        return false;
    }

    if (xDtype != yDtype) {
        OP_LOGI(kPassName.c_str(), "x dtype should be the same as y dtype, x: %d, y: %d", static_cast<int>(xDtype),
                static_cast<int>(yDtype));
        return false;
    }

    for (int64_t i = 0; i < indicesNum; ++i) {
        TensorDesc indicesDesc;
        if (node.GetInputDesc(kFixedInputNum + i, indicesDesc) != SUCCESS) {
            OP_LOGI(kPassName.c_str(), "GetInputDesc for indices[%ld] failed", i);
            return false;
        }
        DataType indicesDtype = indicesDesc.GetDataType();
        if (!CheckDtype(indicesDtype, {DT_INT32, DT_INT64})) {
            OP_LOGI(kPassName.c_str(), "indices[%ld] dtype only supports int32/int64, actual: %d", i,
                    static_cast<int>(indicesDtype));
            return false;
        }
    }

    bool accumulate = false;
    node.GetAttr("accumulate", accumulate);
    if (accumulate && !CheckDtype(xDtype, deterministicDtypes)) {
        OP_LOGI(kPassName.c_str(), "accumulate is true, x dtype does not support Deterministic, actual: %d",
                static_cast<int>(xDtype));
        return false;
    }

    return true;
}

bool IndexPutV2FusionPass::CheckNode(const GNode& node)
{
    AscendString nodeType;
    if (node.GetType(nodeType) != SUCCESS) {
        return false;
    }
    if (std::string(nodeType.GetString()) != "IndexPutV2") {
        return false;
    }

    size_t inputSize = node.GetInputsSize();
    int64_t indicesNum = static_cast<int64_t>(inputSize) - kFixedInputNum;

    if (!CheckDtypes(node, indicesNum)) {
        return false;
    }

    return true;
}

IndexPutV2InputInfo IndexPutV2FusionPass::GetInputInfo(const GNode& node) const
{
    IndexPutV2InputInfo info;

    TensorDesc xDesc;
    node.GetInputDesc(kIdxX, xDesc);
    info.xDims = xDesc.GetShape().GetDims();
    info.xDtype = xDesc.GetDataType();
    info.xFmt = xDesc.GetFormat();

    TensorDesc valueDesc;
    node.GetInputDesc(kIdxValue, valueDesc);
    info.valueDims = valueDesc.GetShape().GetDims();
    info.valueDtype = valueDesc.GetDataType();
    info.valueFmt = valueDesc.GetFormat();

    TensorDesc indexedSizeDesc;
    node.GetInputDesc(kIdxIndexedSizes, indexedSizeDesc);
    info.indexedSizeDims = indexedSizeDesc.GetShape().GetDims();
    info.indexedSizeDtype = indexedSizeDesc.GetDataType();
    info.indexedSizeFmt = indexedSizeDesc.GetFormat();

    TensorDesc indexedStridesDesc;
    node.GetInputDesc(kIdxIndexedStrides, indexedStridesDesc);
    info.indexedStridesDims = indexedStridesDesc.GetShape().GetDims();
    info.indexedStridesDtype = indexedStridesDesc.GetDataType();
    info.indexedStridesFmt = indexedStridesDesc.GetFormat();

    info.indicesNum = static_cast<int64_t>(node.GetInputsSize()) - kFixedInputNum;
    for (int64_t i = 0; i < info.indicesNum; ++i) {
        TensorDesc indicesDesc;
        node.GetInputDesc(kFixedInputNum + i, indicesDesc);
        info.indicesDims.push_back(indicesDesc.GetShape().GetDims());
        info.indicesDtypes.push_back(indicesDesc.GetDataType());
        info.indicesFmt = indicesDesc.GetFormat();
    }

    info.attrAccumulate = false;
    node.GetAttr("accumulate", info.attrAccumulate);

    return info;
}

void UpdateTensorDescsIndexPutV3(const IndexPutV2InputInfo& info, const es::EsTensorHolder& indexPut)
{
    TensorDesc indexPutInputXDesc(Shape(info.xDims), info.xFmt, info.xDtype);
    indexPut.GetProducer()->UpdateInputDesc(kPortSelfRef, indexPutInputXDesc);
    TensorDesc indexPutInputValueDesc(Shape(info.valueDims), info.valueFmt, info.valueDtype);
    indexPut.GetProducer()->UpdateInputDesc(kPortValues, indexPutInputValueDesc);
    TensorDesc indexPutInputMasksDesc(Shape(info.indexedSizeDims), info.indexedSizeFmt, info.indexedSizeDtype);
    indexPut.GetProducer()->UpdateInputDesc(kPortMasks, indexPutInputMasksDesc);
    for (int64_t i = 0; i < info.indicesNum; ++i) {
        TensorDesc indicesDesc(Shape(info.indicesDims[i]), info.indicesFmt, info.indicesDtypes[i]);
        indexPut.GetProducer()->UpdateInputDesc(static_cast<uint32_t>(kPortIndicesBase + i), indicesDesc);
    }
    TensorDesc indexPutOutputDesc(Shape(info.xDims), info.xFmt, info.xDtype);
    indexPut.GetProducer()->UpdateOutputDesc(0, indexPutOutputDesc);
}

namespace {
std::vector<es::EsTensorHolder> CreateIndexPutInputs(es::EsGraphBuilder& builder, const IndexPutV2InputInfo& info)
{
    std::vector<es::EsTensorHolder> inputs{
        builder.CreateInput(kIdxX, "x", info.xDtype, info.xFmt, info.xDims),
        builder.CreateInput(kIdxValue, "value", info.valueDtype, info.valueFmt, info.valueDims),
        builder.CreateInput(kIdxIndexedSizes, "indexed_sizes", info.indexedSizeDtype, info.indexedSizeFmt,
                            info.indexedSizeDims),
        builder.CreateInput(kIdxIndexedStrides, "indexed_strides", info.indexedStridesDtype, info.indexedStridesFmt,
                            info.indexedStridesDims)};
    for (size_t i = 0; i < info.indicesDims.size(); ++i) {
        const std::string name = "indices" + std::to_string(i);
        inputs.push_back(builder.CreateInput(kFixedInputNum + i, name.c_str(), info.indicesDtypes[i], info.indicesFmt,
                                             info.indicesDims[i]));
    }
    return inputs;
}

} // namespace

GraphUniqPtr IndexPutV2FusionPass::CreateReplacement(const GNode& node)
{
    const auto info = GetInputInfo(node);
    es::EsGraphBuilder builder("replacement");
    const auto inputs = CreateIndexPutInputs(builder, info);
    const auto& rX = inputs[kIdxX];
    const auto& rValue = inputs[kIdxValue];
    std::vector<es::EsTensorHolder> rIndices(inputs.begin() + kFixedInputNum, inputs.end());
    std::vector<es::EsTensorHolder> outputs;
    StaticIndexLayout layout;
    if (GetStaticIndexLayout(node, info, layout)) {
        auto xStride = CreateIndexMetadata(builder, layout.strides, layout.metadataType);
        auto xShapeSize = CreateIndexMetadata(builder, layout.sizes, layout.metadataType);
        for (size_t i = 0; i < rIndices.size(); ++i) {
            if (info.indicesDtypes[i] != layout.indexType) {
                rIndices[i] = es::Cast(rIndices[i], layout.indexType);
                // ES leaves the Cast descriptors unspecified. Keep coordinates integral during GE type inference.
                TensorDesc indexDesc;
                node.GetInputDesc(kFixedInputNum + i, indexDesc);
                auto castNode = rIndices[i].GetProducer();
                castNode->UpdateInputDesc(0, indexDesc);
                TensorDesc castOutputDesc(indexDesc.GetShape(), indexDesc.GetFormat(), layout.indexType);
                castOutputDesc.SetOriginShape(indexDesc.GetOriginShape());
                castOutputDesc.SetOriginFormat(indexDesc.GetOriginFormat());
                castNode->UpdateOutputDesc(0, castOutputDesc);
            }
        }
        auto linearIndex = es::LinearIndexV2(rIndices, xStride, xShapeSize);
        auto [sortIndex, posIdx] = es::Sort(linearIndex, -1, false, true, DT_INT32);
        auto posIdxCast = es::Cast(posIdx, DT_INT32);
        auto indexPutWithSort = es::IndexPutWithSortV2(rX, sortIndex, posIdxCast, rValue, layout.mask,
                                                       info.attrAccumulate);

        UpdateTensorDescsSortV2(info, layout, linearIndex, sortIndex, posIdx, posIdxCast, indexPutWithSort);
        outputs.emplace_back(indexPutWithSort);
    } else {
        auto indexPut = es::IndexPutV3(rX, rValue, inputs[kIdxIndexedSizes], rIndices, info.attrAccumulate, true);
        UpdateTensorDescsIndexPutV3(info, indexPut);
        outputs.emplace_back(indexPut);
    }

    return builder.BuildAndReset(outputs);
}

std::unique_ptr<SubgraphBoundary> IndexPutV2FusionPass::ConstructBoundary(const GNode& node) const
{
    auto boundary = std::make_unique<SubgraphBoundary>();

    for (size_t i = 0; i < node.GetInputsSize(); i++) {
        SubgraphInput subgraphInput;
        subgraphInput.AddInput({node, static_cast<int64_t>(i)});
        if (boundary->AddInput(i, std::move(subgraphInput)) != SUCCESS) {
            OP_LOGI(kPassName.c_str(), "AddInput failed for idx %zu", i);
            return nullptr;
        }
    }

    SubgraphOutput output({node, 0});
    if (boundary->AddOutput(0, std::move(output)) != SUCCESS) {
        OP_LOGI(kPassName.c_str(), "AddOutput failed");
        return nullptr;
    }

    return boundary;
}

Status IndexPutV2FusionPass::Run(GraphPtr& graph, CustomPassContext& passContext)
{
    OP_LOGI(kPassName.c_str(), "Enter IndexPutV2FusionPass");

    if (!CheckPlatform()) {
        return GRAPH_NOT_CHANGED;
    }

    if (!CheckDeterministic(passContext)) {
        return GRAPH_NOT_CHANGED;
    }

    std::vector<GNode> indexPutNodes;
    for (auto& node : graph->GetDirectNode()) {
        if (CheckNode(node)) {
            indexPutNodes.emplace_back(node);
        }
    }

    if (indexPutNodes.empty()) {
        OP_LOGI(kPassName.c_str(), "No IndexPutV2 nodes to fuse");
        return GRAPH_NOT_CHANGED;
    }

    Graph originGraph = *graph;

    for (auto& node : indexPutNodes) {
        auto replacement = CreateReplacement(node);
        if (!replacement) {
            AscendString nodeName;
            node.GetName(nodeName);
            OP_LOGI(kPassName.c_str(), "CreateReplacement failed for %s", nodeName.GetString());
            *graph = originGraph;
            return GRAPH_NOT_CHANGED;
        }

        auto boundary = ConstructBoundary(node);
        if (!boundary) {
            AscendString nodeName;
            node.GetName(nodeName);
            OP_LOGI(kPassName.c_str(), "ConstructBoundary failed for %s", nodeName.GetString());
            *graph = originGraph;
            return GRAPH_NOT_CHANGED;
        }

        Status replaceStatus = SubgraphRewriter::Replace(*boundary, *replacement);
        if (replaceStatus != SUCCESS) {
            AscendString nodeName;
            node.GetName(nodeName);
            OP_LOGI(kPassName.c_str(), "Replace failed for %s, status=%d", nodeName.GetString(),
                    static_cast<int>(replaceStatus));
            *graph = originGraph;
            return GRAPH_NOT_CHANGED;
        }
    }

    OP_LOGI(kPassName.c_str(), "Fusion completed, %zu nodes fused", indexPutNodes.size());
    return SUCCESS;
}

REG_FUSION_PASS(IndexPutV2FusionPass).Stage(CustomPassStage::kAfterInferShape);

} // namespace ge::fusion
