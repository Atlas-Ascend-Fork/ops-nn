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
 * \file index_tiling.cpp
 * \brief Index operator tiling entry and registration
 */

#include <algorithm>
#include "op_host/tiling_templates_registry.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "../index_validation.h"
#include "index_tiling.h"
#include "index_tiling_arch35.h"

using namespace ge;
using Ops::NN::Optiling::TilingRegistry;

namespace optiling {

uint64_t IndexTilingCommon::ParamsDtypeImprove(uint64_t lastDimSize, uint64_t dataTypeBytes)
{
    if (dataTypeBytes == 0) {
        return 0;
    }
    uint64_t inputOffset = 0;
    if (context_->InputIsView(0)) {
        const int64_t signedOffset = context_->GetInputOffset(0);
        if (signedOffset < 0) {
            return 0;
        }
        inputOffset = static_cast<uint64_t>(signedOffset);
    }

    // Compare offsets in element units to avoid overflow from offset or last-dim byte multiplication.
    for (const uint64_t width : {DTYPE_SIZE_B128, DTYPE_SIZE_B64, DTYPE_SIZE_B32, DTYPE_SIZE_B16}) {
        if (dataTypeBytes >= width) {
            continue;
        }
        const uint64_t factor = width / dataTypeBytes;
        if (factor != 0 && lastDimSize % factor == 0 && inputOffset % factor == 0) {
            OP_LOGD(context_->GetNodeName(), "ParamsDtypeImprove lastDimSize %lu, improve to %lu", lastDimSize, width);
            return factor;
        }
    }
    return 0;
}

uint64_t IndexTilingCommon::ImproveLastAxisDtype(uint64_t* inputShapes, uint32_t inputDimNum, uint64_t& inputLength,
                                                 uint64_t& outputLength)
{
    uint64_t dataTypeBytes = GenXDtype();
    if (dataTypeBytes == 0UL) {
        auto firstInput = context_->GetInputDesc(0);
        if (firstInput != nullptr) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                context_->GetNodeName(), "x", Ops::Base::ToString(firstInput->GetDataType()).c_str(),
                "x dtype not supported, must be in [DT_INT64, DT_INT32, DT_FLOAT, DT_FLOAT16, DT_BF16, DT_INT8, "
                "DT_UINT8, DT_BOOL, DT_COMPLEX64]");
        }
        return 0;
    }
    uint64_t factor = ParamsDtypeImprove(inputShapes[inputDimNum - 1], dataTypeBytes);
    if (factor) {
        inputLength /= factor;
        outputLength /= factor;
        inputShapes[inputDimNum - 1] /= factor;
    }
    return factor ? factor : 1;
}

static ge::graphStatus ValidateIndexInputs(gert::TilingContext* context, const gert::StorageShape& output)
{
    constexpr size_t maskIdx = 1;
    constexpr size_t indicesIdx = 3;
    constexpr size_t maxViewRank = 4;
    const auto* x = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, x);
    const size_t rank = GetIndexShape(x, context->InputIsView(0)).GetDimNum();
    OP_CHECK_IF(rank == 0 || rank > IndexValidation::MAX_RANK ||
                    output.GetStorageShape().GetDimNum() > IndexValidation::MAX_RANK,
                OP_LOGE(context->GetNodeName(), "Unsupported Index input or output rank."), return ge::GRAPH_FAILED);

    const auto* instances = context->GetIrInputInstanceInfo(indicesIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, instances);
    const size_t indices = instances->GetInstanceNum();
    const auto* sizes = context->GetInputTensor(maskIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, sizes);
    OP_CHECK_IF(
        sizes->GetDataType() != ge::DT_INT64 || sizes->GetStorageShape().GetDimNum() != 1 ||
            !IndexValidation::IsValidMask(sizes->GetData<int64_t>(), sizes->GetShapeSize(), rank, indices, false),
        OP_LOGE(context->GetNodeName(), "Expected a binary mask selecting %zu axes of x.", indices),
        return ge::GRAPH_FAILED);

    size_t maxRank = 0;
    for (size_t i = 0; i < indices; ++i) {
        const auto* index = context->GetDynamicInputShape(indicesIdx, i);
        OP_CHECK_NULL_WITH_CONTEXT(context, index);
        const auto* stride = context->GetDynamicInputStride(indicesIdx, i);
        const auto& shape = GetIndexShape(index, stride != nullptr);
        OP_CHECK_IF(stride != nullptr && stride->GetDimNum() != 0 && stride->GetDimNum() != shape.GetDimNum(),
                    OP_LOGE(context->GetNodeName(), "Index tensor %zu shape and stride ranks differ.", i),
                    return ge::GRAPH_FAILED);
        maxRank = std::max(maxRank, shape.GetDimNum());
    }
    OP_CHECK_IF(maxRank > IndexValidation::MAX_RANK || rank - indices + maxRank > IndexValidation::MAX_RANK,
                OP_LOGE(context->GetNodeName(), "Unsupported Index tensor or broadcast output rank."),
                return ge::GRAPH_FAILED);
    // Direct graph callers cannot fall back to materialization here.
    OP_CHECK_IF(
        (rank > maxViewRank || maxRank == 0 || maxRank > maxViewRank) && !AreIndexInputsContinuous(context, indices),
        OP_LOGE(context->GetNodeName(), "Index requires contiguous tensors for these ranks."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Tiling4Index(gert::TilingContext* context)
{
    OP_LOGD("Index", "Tiling4Index rt2.0 is running.");
    auto compile_info = static_cast<const IndexCompileInfo*>(context->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context, compile_info);
    OP_LOGD(context->GetNodeName(), "Tiling4Index dsl compile_info is Null, running Simt tiling.");
    auto outputShape = context->GetOutputShape(0);
    OP_CHECK_IF(outputShape == nullptr,
                OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "outputShape", "nullptr", "not nullptr"),
                return ge::GRAPH_FAILED);
    if (ValidateIndexInputs(context, *outputShape) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (outputShape->GetStorageShape().GetShapeSize() == 0) {
        // 零输出统一走通用SIMT no-op，避免专用模板生成block_dim=0或在初始化阶段零除。
        IndexSimtTiling emptyTiling(context);
        return emptyTiling.DoTiling();
    }
    return TilingRegistry::GetInstance().DoTilingImpl(context);
}

ge::graphStatus TilingPrepareIndexForAscendC(gert::TilingParseContext* context)
{
    OP_LOGD(context->GetNodeName(), "Start init IndexSimtTiling.");
    auto ci = context->GetCompiledInfo<IndexCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, ci);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    ci->core_num = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(
        (ci->core_num <= 0),
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "core_num", std::to_string(ci->core_num).c_str(), "> 0"),
        return ge::GRAPH_FAILED);
    uint64_t indexUbSize;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, indexUbSize);
    ci->ubSize = static_cast<int64_t>(indexUbSize);
    OP_CHECK_IF((ci->ubSize <= 0),
                OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "ubSize", std::to_string(ci->ubSize).c_str(), "> 0"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4Index(gert::TilingParseContext* context)
{
    auto compile_info = context->GetCompiledInfo<IndexCompileInfo>();
    OP_CHECK_IF(compile_info == nullptr,
                OP_LOGE_FOR_INVALID_CONFIG_WITH_REASON(context->GetNodeName(), "tiling", "compile_info", "null",
                                                       "compile info cannot be null"),
                return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "AscendC TilingPrepare4Index Simt Mode success!");
    auto ret = TilingPrepareIndexForAscendC(context);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Index)
    .Tiling(Tiling4Index)
    .TilingInputsDataDependency({1})
    .TilingParse<IndexCompileInfo>(TilingPrepare4Index);
} // namespace optiling
