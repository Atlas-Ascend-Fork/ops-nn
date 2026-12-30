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
 * \file scatter_elements_v2_base_tiling.cpp
 * \brief Arch35 tiling entry, prepare function, and shared input validation base class.
 */
#include "scatter_elements_v2_base_tiling.h"
#include "scatter_elements_v2_asc_tiling.h"
#include "scatter_elements_v2_bucket_tiling.h"
#include "../../common/scatter_elements_v2_fast.h"

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include "error_util.h"
#include "log/log.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/op_const_def.h"
#include "op_host/tiling_templates_registry.h"
#include "op_host/util/math_util.h"
#include "platform/platform_info.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
const std::set<ge::DataType> SCAT_ELE_NONE_DTYPE = {ge::DT_FLOAT,  ge::DT_FLOAT16, ge::DT_BF16, ge::DT_INT64,
                                                    ge::DT_INT32,  ge::DT_INT16,   ge::DT_INT8, ge::DT_UINT8,
                                                    ge::DT_DOUBLE, ge::DT_BOOL};
const std::set<ge::DataType> SCAT_ELE_ADD_DTYPE = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16,
                                                   ge::DT_INT64, ge::DT_INT32,   ge::DT_INT16,
                                                   ge::DT_INT8,  ge::DT_UINT8,   ge::DT_BOOL};
const std::set<ge::DataType> SCAT_ELE_MUL_DTYPE = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_INT64,
                                                   ge::DT_INT32, ge::DT_INT16,   ge::DT_INT8, ge::DT_UINT8};
const std::map<std::string, uint64_t> SCAT_ELE_REDUCTION = {
    {"none", REDUCTION_NONE}, {"add", REDUCTION_ADD}, {"mul", REDUCTION_MUL}};
} // namespace

ge::graphStatus ScatterElementsV2Arch35BaseTiling::GetPlatformInfo()
{
    auto compileInfo = reinterpret_cast<const ScatterElementsV2CompileInfoArch35*>(context_->GetCompileInfo());
    OP_CHECK_IF(compileInfo == nullptr, OP_LOGE(context_, "Missing compile information"), return ge::GRAPH_FAILED);
    totalCoreNum_ = compileInfo->totalCoreNum;
    platformUbSize_ = static_cast<int64_t>(compileInfo->ubSizePlatForm);
    if (platformUbSize_ <= DETERM_DCACHE_SIZE) {
        OP_LOGE(context_, "Platform UB size %ld must exceed deterministic DCache size %ld", platformUbSize_,
                static_cast<int64_t>(DETERM_DCACHE_SIZE));
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ScatterElementsV2Arch35BaseTiling::GetShapeAttrsInfo()
{
    auto const attrs = context_->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OP_LOGE(context_, "Missing runtime attributes"), return ge::GRAPH_FAILED);
    auto axis = attrs->GetAttrPointer<int64_t>(ATTR_AXIS_IDX);
    OP_CHECK_IF(axis == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "axis"), return ge::GRAPH_FAILED);
    int64_t dim = static_cast<int64_t>(*axis);

    auto dataShapePtr = context_->GetInputShape(DATA_IDX);
    OP_CHECK_IF(dataShapePtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "data"),
                return ge::GRAPH_FAILED);
    auto dataShape = dataShapePtr->GetStorageShape();
    rank_ = static_cast<int16_t>(dataShape.GetDimNum());
    origRank_ = rank_;
    OP_CHECK_IF(
        rank_ > TILING_ARRAY_LEN + 1,
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(context_->GetNodeName(), "data", std::to_string(rank_).c_str(),
                                                  "ScatterElementsV2 supports rank at most 8"),
        return ge::GRAPH_FAILED);

    int16_t dimMax = std::max(static_cast<int16_t>(-1 * rank_), static_cast<int16_t>(rank_ - 1));
    int16_t dimMin = std::min(static_cast<int16_t>(-1 * rank_), static_cast<int16_t>(rank_ - 1));
    if (dim > dimMax || dim < dimMin) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "axis", std::to_string(dim).c_str(),
                                              "axis must be in range[-rank, rank-1]");
        return ge::GRAPH_FAILED;
    }

    dim_ = dim < 0 ? static_cast<int16_t>(dim) + rank_ : static_cast<int16_t>(dim);

    const char* reduction = attrs->GetAttrPointer<char>(ATTR_REDUCTION_IDX);
    OP_CHECK_IF(reduction == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "reduction"),
                return ge::GRAPH_FAILED);
    std::string reductionStr = reduction;
    auto it = SCAT_ELE_REDUCTION.find(reductionStr);
    if (it == SCAT_ELE_REDUCTION.end()) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "reduction", reductionStr.c_str(),
                                              "reduction must be in [none, add, mul]");
        return ge::GRAPH_FAILED;
    }
    reduction_ = it->second;
    if (attrs->GetAttrNum() > ATTR_SCALAR_BITS_IDX) {
        const auto* bits = attrs->GetAttrPointer<int64_t>(ATTR_SCALAR_BITS_IDX);
        if (bits != nullptr) {
            scalarBits_ = *bits;
        }
    }

    if (CheckInputDtype() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (CheckInputShape() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    isDeterministicRequested_ = context_->GetDeterministic() != 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ScatterElementsV2Arch35BaseTiling::CheckXDtype(const ge::DataType dtype)
{
    if (reduction_ == REDUCTION_NONE) {
        if (SCAT_ELE_NONE_DTYPE.find(dtype) == SCAT_ELE_NONE_DTYPE.end()) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                context_->GetNodeName(), "data", std::to_string(static_cast<int32_t>(dtype)).c_str(),
                "When reduction=none, dtype must be in [DT_FLOAT, DT_FLOAT16, DT_BF16, DT_INT64, DT_INT32, DT_INT16, "
                "DT_INT8, DT_UINT8, DT_DOUBLE, DT_BOOL]");
            return ge::GRAPH_FAILED;
        }
    } else if (reduction_ == REDUCTION_ADD) {
        if (SCAT_ELE_ADD_DTYPE.find(dtype) == SCAT_ELE_ADD_DTYPE.end()) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "data",
                                                  std::to_string(static_cast<int32_t>(dtype)).c_str(),
                                                  "When reduction=add, dtype must be in [DT_FLOAT, DT_FLOAT16, "
                                                  "DT_BF16, DT_INT64, DT_INT32, DT_INT16, DT_INT8, DT_UINT8, DT_BOOL]");
            return ge::GRAPH_FAILED;
        }
    } else if (reduction_ == REDUCTION_MUL) {
        if (SCAT_ELE_MUL_DTYPE.find(dtype) == SCAT_ELE_MUL_DTYPE.end()) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "data",
                                                  std::to_string(static_cast<int32_t>(dtype)).c_str(),
                                                  "When reduction=mul, dtype must be in [DT_FLOAT, DT_FLOAT16, "
                                                  "DT_BF16, DT_INT64, DT_INT32, DT_INT16, DT_INT8, DT_UINT8]");
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ScatterElementsV2Arch35BaseTiling::CheckInputDtype()
{
    auto dataPtr = context_->GetInputDesc(DATA_IDX);
    OP_CHECK_IF(dataPtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "data"),
                return ge::GRAPH_FAILED);
    dtype_ = dataPtr->GetDataType();
    ge::graphStatus ret = CheckXDtype(dtype_);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    typeSize_ = ge::GetSizeByDataType(dtype_);
    if (typeSize_ <= 0) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "data",
                                              std::to_string(static_cast<int32_t>(dtype_)).c_str(),
                                              "dtype size is invalid");
        return ge::GRAPH_FAILED;
    }

    auto indicesPtr = context_->GetInputDesc(INDICES_IDX);
    OP_CHECK_IF(indicesPtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "indices"),
                return ge::GRAPH_FAILED);
    indicesDtype_ = indicesPtr->GetDataType();
    if (indicesDtype_ != ge::DT_INT32 && indicesDtype_ != ge::DT_INT64) {
        OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "indices",
                                  std::to_string(static_cast<int32_t>(indicesDtype_)).c_str(),
                                  "indices dType must be in [DT_INT32, DT_INT64]");
        return ge::GRAPH_FAILED;
    }

    auto updatesPtr = context_->GetInputDesc(UPDATES_IDX);
    OP_CHECK_IF(updatesPtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "updates"),
                return ge::GRAPH_FAILED);
    auto updatesDtype = updatesPtr->GetDataType();
    if (updatesDtype != dtype_) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            context_->GetNodeName(), "data, updates",
            (std::to_string(static_cast<int32_t>(dtype_)) + ", " + std::to_string(static_cast<int32_t>(updatesDtype)))
                .c_str(),
            "data and updates must have the same dtype");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

bool ScatterElementsV2Arch35BaseTiling::CompareShape(const gert::Shape& shape1, const gert::Shape& shape2, int16_t dim)
{
    int16_t inputShapeSize = static_cast<int16_t>(shape1.GetDimNum());
    for (int16_t i = 0; i < inputShapeSize; ++i) {
        if (i != dim && shape1.GetDim(i) > shape2.GetDim(i)) {
            return false;
        }
    }
    return true;
}

void ScatterElementsV2Arch35BaseTiling::ComputeShape(const gert::Shape& dataShape, const gert::Shape& indicesShape,
                                                     const gert::Shape& updatesShape)
{
    int16_t inputShapeSize = static_cast<int16_t>(dataShape.GetDimNum());
    int16_t j = inputShapeSize - 1;
    for (; j >= 0; j--) {
        if (dataShape.GetDim(j) != indicesShape.GetDim(j) || dataShape.GetDim(j) != updatesShape.GetDim(j)) {
            break;
        }
    }

    int16_t axisSame = j + 1;
    int16_t combAxis = std::max(axisSame, static_cast<int16_t>(dim_ + 1));
    for (int16_t i = 0; i < combAxis; ++i) {
        dataCurSize_.push_back(static_cast<uint64_t>(dataShape.GetDim(i)));
        indicesCurSize_.push_back(static_cast<uint64_t>(indicesShape.GetDim(i)));
        updatesCurSize_.push_back(static_cast<uint64_t>(updatesShape.GetDim(i)));
    }

    if (combAxis <= rank_ - 1) {
        uint64_t lastAxis = 1;
        for (int16_t i = combAxis; i < rank_; ++i) {
            lastAxis *= static_cast<uint64_t>(dataShape.GetDim(i));
        }

        dataCurSize_.push_back(lastAxis);
        indicesCurSize_.push_back(lastAxis);
        updatesCurSize_.push_back(lastAxis);
        rank_ = combAxis + 1;
    }
}

uint64_t ScatterElementsV2Arch35BaseTiling::GetStride(const std::vector<uint64_t>& shapeList, int16_t start)
{
    if (start < 0 || start >= rank_) {
        return 0;
    }
    uint64_t stride = 1;
    for (int16_t i = start; i < rank_; ++i) {
        stride *= shapeList[i];
    }
    return stride;
}

void ScatterElementsV2Arch35BaseTiling::ComputeStride()
{
    for (int16_t i = 0; i < rank_ - 1; ++i) {
        dataStride_[i] = GetStride(dataCurSize_, i + 1);
        indicesStride_[i] = GetStride(indicesCurSize_, i + 1);
        updatesStride_[i] = GetStride(updatesCurSize_, i + 1);
    }
}

ge::graphStatus ScatterElementsV2Arch35BaseTiling::CheckInputShape()
{
    const char* opName = context_->GetNodeName();
    auto dataShapePtr = context_->GetInputShape(DATA_IDX);
    OP_CHECK_IF(dataShapePtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "data"),
                return ge::GRAPH_FAILED);
    auto dataShape = dataShapePtr->GetStorageShape();
    dataAxis_ = dataShape.GetShapeSize();

    auto indicesShapePtr = context_->GetInputShape(INDICES_IDX);
    OP_CHECK_IF(indicesShapePtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "indices"),
                return ge::GRAPH_FAILED);
    auto indicesShape = indicesShapePtr->GetStorageShape();
    int16_t indicesDimNum = static_cast<int16_t>(indicesShape.GetDimNum());
    allAxis_ = indicesShape.GetShapeSize();

    auto updatesShapePtr = context_->GetInputShape(UPDATES_IDX);
    OP_CHECK_IF(updatesShapePtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "updates"),
                return ge::GRAPH_FAILED);
    auto updatesShape = updatesShapePtr->GetStorageShape();
    int16_t updatesDimNum = static_cast<int16_t>(updatesShape.GetDimNum());
    updatesAxis_ = updatesShape.GetShapeSize();
    isScalarUpdates_ = updatesAxis_ == 1;

    if (indicesDimNum != rank_) {
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            opName, "indices, data", (std::to_string(indicesDimNum) + ", " + std::to_string(rank_)).c_str(),
            "indices and data must have the same rank");
        return ge::GRAPH_FAILED;
    }

    if (scalarBits_ != ScatterElementsV2AttrDefaults::SCALAR_BITS) {
        auto* platform = context_->GetPlatformInfo();
        if (scalarBits_ < 0 || scalarBits_ > (dtype_ == ge::DT_BF16 ? UINT16_MAX : UINT32_MAX) ||
            reduction_ != REDUCTION_NONE || (dtype_ != ge::DT_FLOAT && dtype_ != ge::DT_BF16) ||
            indicesDtype_ != ge::DT_INT64 || platform == nullptr ||
            platform_ascendc::PlatformAscendC(platform).GetCurNpuArch() != NpuArch::DAV_3510 ||
            !ScatterElementsFast::CanFlatten(dataShape, indicesShape, dim_)) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                opName, "scalar_bits", std::to_string(scalarBits_).c_str(),
                "Expected FP32 or BF16 bits for Ascend 950 assignment with int64 indices and matching non-axis sizes");
            return ge::GRAPH_FAILED;
        }
        // The updates input aliases var. Exclude tensor-update templates, including bucket scatter.
        isScalarUpdates_ = true;
        return ge::GRAPH_SUCCESS;
    }

    if (!isScalarUpdates_ && indicesDimNum != updatesDimNum) {
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            opName, "indices, updates", (std::to_string(indicesDimNum) + ", " + std::to_string(updatesDimNum)).c_str(),
            "indices and updates must have the same rank");
        return ge::GRAPH_FAILED;
    }

    if (!isScalarUpdates_ && !CompareShape(indicesShape, updatesShape)) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            opName, "indices, updates",
            (Ops::Base::ToString(indicesShape) + ", " + Ops::Base::ToString(updatesShape)).c_str(),
            "Each dimension of indices must be less than or equal to the corresponding dimension of updates");
        return ge::GRAPH_FAILED;
    }

    if (!CompareShape(indicesShape, dataShape, dim_)) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            opName, "indices, data",
            (Ops::Base::ToString(indicesShape) + ", " + Ops::Base::ToString(dataShape)).c_str(),
            ("Each dimension of indices must be less than or equal to the corresponding dimension of data except "
             "axis " +
             std::to_string(dim_))
                .c_str());
        return ge::GRAPH_FAILED;
    }

    // Compare the original shapes before ComputeShape folds trailing axes.
    indicesUpdatesSameShape_ = !isScalarUpdates_;
    for (int16_t i = 0; indicesUpdatesSameShape_ && i < indicesDimNum; ++i) {
        if (indicesShape.GetDim(i) != updatesShape.GetDim(i)) {
            indicesUpdatesSameShape_ = false;
            break;
        }
    }

    // Coalescing uses the logical broadcast shape. The physical updates count
    // remains one and never contributes an updates workspace in scalar mode.
    ComputeShape(dataShape, indicesShape, isScalarUpdates_ ? indicesShape : updatesShape);
    ComputeStride();

    // shapeMode：逐维比较原始 storage shape，任一维 data != indices → SUBSET(1)
    shapeMode_ = 0;
    for (int16_t i = 0; i < rank_; ++i) {
        if (dataShape.GetDim(i) != indicesShape.GetDim(i)) {
            shapeMode_ = 1;
            break;
        }
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ScatterElementsV2TilingForArch35(gert::TilingContext* context)
{
    return Ops::NN::Optiling::TilingRegistry::GetInstance().DoTilingImpl(context);
}

ge::graphStatus TilingArch35PrepareForScatterElementsV2(gert::TilingParseContext* context)
{
    auto compileInfo = context->GetCompiledInfo<ScatterElementsV2CompileInfoArch35>();
    OP_CHECK_IF(compileInfo == nullptr, OP_LOGE(context, "Missing compile information"), return ge::GRAPH_FAILED);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_IF(platformInfo == nullptr, OP_LOGE(context, "Missing platform information"), return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSizePlatForm = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    compileInfo->ubSizePlatForm = static_cast<uint64_t>(ubSizePlatForm);
    if (compileInfo->totalCoreNum == 0 || compileInfo->ubSizePlatForm == 0) {
        OP_LOGE(context, "Invalid platform: cores=%lu, ubBytes=%lu", static_cast<uint64_t>(compileInfo->totalCoreNum),
                compileInfo->ubSizePlatForm);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ScatterElementsV2)
    .Tiling(ScatterElementsV2TilingForArch35)
    .TilingParse<ScatterElementsV2CompileInfoArch35>(TilingArch35PrepareForScatterElementsV2);
} // namespace optiling
