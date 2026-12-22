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
 * \file npu_scatter_add_tiling.cpp
 * \brief NpuScatterAdd tiling 实现：按核切分行任务，tilingKey 编码 dtype/缩放/精度模式
 */
#include <limits>
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "npu_scatter_add_tiling.h"

namespace optiling {
constexpr const char* OP_NAME = "NpuScatterAdd";

constexpr uint64_t TILING_KEY_BF16 = 0;
constexpr uint64_t TILING_KEY_FP16 = 1;
constexpr uint64_t TILING_KEY_BF16_NO_SCALE = 2;
constexpr uint64_t TILING_KEY_FP16_NO_SCALE = 3;
constexpr uint64_t TILING_KEY_HIGH_PRECISION_OFFSET = 4;

constexpr size_t X_INDEX = 0;
constexpr size_t Y_INDEX = 1;
constexpr size_t OPTIONAL_S_INDEX = 2;
constexpr size_t IDX_INDEX = 3;
constexpr size_t SORT_IDX_INDEX = 4;
constexpr size_t OPTIONAL_VALID_TOKEN_NUM_INDEX = 5;
constexpr size_t USE_HIGH_PRECISION_INDEX = 0;

constexpr uint64_t MAX_UB_SIZE = 180ULL * 1024ULL;
constexpr uint64_t SYS_WORKSPACE_SIZE = 16ULL * 1024ULL * 1024ULL;
constexpr uint64_t BYTES_ALIGN = 32ULL;
constexpr uint64_t BYTES_PER_ELEMENT = 2ULL;

struct ScatterAddMeta {
    uint32_t totalRows = 0U;
    uint32_t yRows = 0U;
    uint32_t hiddenState = 0U;
    uint64_t tilingKey = TILING_KEY_BF16;
    bool useScale = false;
    bool hasValidNum = false;
};

static bool IsValidPositiveU32(int64_t dim)
{
    return dim > 0 && static_cast<uint64_t>(dim) <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
}

static ge::graphStatus ValidateShapes(gert::TilingContext* context, ScatterAddMeta& meta)
{
    const auto* xShapePtr = context->GetInputShape(X_INDEX);
    const auto* yShapePtr = context->GetInputShape(Y_INDEX);
    const auto* idxShapePtr = context->GetInputShape(IDX_INDEX);
    const auto* sortIdxShapePtr = context->GetInputShape(SORT_IDX_INDEX);
    const auto* outShapePtr = context->GetOutputShape(0);
    if (xShapePtr == nullptr || yShapePtr == nullptr || idxShapePtr == nullptr || sortIdxShapePtr == nullptr ||
        outShapePtr == nullptr) {
        OP_LOGE(context, "Input or output shape pointer is nullptr.");
        return ge::GRAPH_FAILED;
    }
    const gert::Shape& xShape = xShapePtr->GetStorageShape();
    const gert::Shape& yShape = yShapePtr->GetStorageShape();
    const gert::Shape& idxShape = idxShapePtr->GetStorageShape();
    const gert::Shape& sortIdxShape = sortIdxShapePtr->GetStorageShape();
    const gert::Shape& outShape = outShapePtr->GetStorageShape();

    if (xShape.GetDimNum() != 2 || yShape.GetDimNum() != 2 || idxShape.GetDimNum() != 1 ||
        sortIdxShape.GetDimNum() != 1 || outShape.GetDimNum() != 2) {
        OP_LOGE(context, "Expected dim of [x, y, idx, sort_idx, out] to be [2,2,1,1,2].");
        return ge::GRAPH_FAILED;
    }
    if (!IsValidPositiveU32(xShape.GetDim(0)) || !IsValidPositiveU32(xShape.GetDim(1)) ||
        !IsValidPositiveU32(yShape.GetDim(0))) {
        OP_LOGE(context, "Tensor dimensions must be in [1, UINT32_MAX].");
        return ge::GRAPH_FAILED;
    }
    if (xShape.GetDim(1) != yShape.GetDim(1) || yShape.GetDim(1) != outShape.GetDim(1) ||
        yShape.GetDim(0) != outShape.GetDim(0) || xShape.GetDim(0) != idxShape.GetDim(0) ||
        xShape.GetDim(0) != sortIdxShape.GetDim(0)) {
        OP_LOGE(context, "Input and output dimensions mismatch.");
        return ge::GRAPH_FAILED;
    }
    meta.totalRows = static_cast<uint32_t>(xShape.GetDim(0));
    meta.yRows = static_cast<uint32_t>(yShape.GetDim(0));
    meta.hiddenState = static_cast<uint32_t>(xShape.GetDim(1));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ValidateDtypesAndAttrs(gert::TilingContext* context, ScatterAddMeta& meta)
{
    const auto* xDesc = context->GetInputDesc(X_INDEX);
    const auto* yDesc = context->GetInputDesc(Y_INDEX);
    const auto* idxDesc = context->GetInputDesc(IDX_INDEX);
    const auto* sortIdxDesc = context->GetInputDesc(SORT_IDX_INDEX);
    const auto* outDesc = context->GetOutputDesc(0);
    if (xDesc == nullptr || yDesc == nullptr || idxDesc == nullptr || sortIdxDesc == nullptr || outDesc == nullptr) {
        OP_LOGE(context, "Input or output descriptor pointer is nullptr.");
        return ge::GRAPH_FAILED;
    }
    const auto xDtype = xDesc->GetDataType();
    if (xDtype != yDesc->GetDataType() || xDtype != outDesc->GetDataType() ||
        (xDtype != ge::DT_BF16 && xDtype != ge::DT_FLOAT16)) {
        OP_LOGE(context, "x, y, out must share dtype fp16 or bf16.");
        return ge::GRAPH_FAILED;
    }
    if (idxDesc->GetDataType() != ge::DT_INT32 || sortIdxDesc->GetDataType() != ge::DT_INT32) {
        OP_LOGE(context, "indices and sort_idx dtype should be int32.");
        return ge::GRAPH_FAILED;
    }
    const auto* optionalScale = context->GetOptionalInputDesc(OPTIONAL_S_INDEX);
    if (optionalScale != nullptr) {
        const auto* scaleShapePtr = context->GetOptionalInputShape(OPTIONAL_S_INDEX);
        if (scaleShapePtr == nullptr || scaleShapePtr->GetStorageShape().GetDimNum() != 1 ||
            scaleShapePtr->GetStorageShape().GetDim(0) != static_cast<int64_t>(meta.totalRows) ||
            optionalScale->GetDataType() != xDtype) {
            OP_LOGE(context, "Invalid optional scale tensor.");
            return ge::GRAPH_FAILED;
        }
        meta.useScale = true;
    }
    const auto* optionalValid = context->GetOptionalInputDesc(OPTIONAL_VALID_TOKEN_NUM_INDEX);
    if (optionalValid != nullptr) {
        if (optionalValid->GetDataType() != ge::DT_INT32) {
            OP_LOGE(context, "valid_token_num dtype should be int32.");
            return ge::GRAPH_FAILED;
        }
        meta.hasValidNum = true;
    }
    const auto* attrs = context->GetAttrs();
    const bool* highPrecPtr = (attrs != nullptr) ? attrs->GetAttrPointer<bool>(USE_HIGH_PRECISION_INDEX) : nullptr;
    const bool useHighPrecision = (highPrecPtr != nullptr) ? *highPrecPtr : false;
    uint64_t key = meta.useScale ? ((xDtype == ge::DT_BF16) ? TILING_KEY_BF16 : TILING_KEY_FP16) :
                                   ((xDtype == ge::DT_BF16) ? TILING_KEY_BF16_NO_SCALE : TILING_KEY_FP16_NO_SCALE);
    meta.tilingKey = useHighPrecision ? (key + TILING_KEY_HIGH_PRECISION_OFFSET) : key;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus FillAndWriteTiling(gert::TilingContext* context, const ScatterAddMeta& meta, uint32_t coreNum)
{
    const uint64_t hiddenBytes = static_cast<uint64_t>(meta.hiddenState) * BYTES_PER_ELEMENT;
    const uint64_t alignHiddenState64 = ((hiddenBytes + BYTES_ALIGN - 1ULL) / BYTES_ALIGN) * BYTES_ALIGN /
                                        BYTES_PER_ELEMENT;
    const uint64_t ubNeeded = alignHiddenState64 * (BYTES_PER_ELEMENT * 3ULL + sizeof(float) * 3ULL) + BYTES_ALIGN;
    if (alignHiddenState64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) || ubNeeded > MAX_UB_SIZE) {
        OP_LOGE(context, "x's dim[1] is too large. Currently not supported.");
        return ge::GRAPH_FAILED;
    }

    auto* rawTiling = context->GetRawTilingData();
    size_t* workspaces = context->GetWorkspaceSizes(1);
    if (rawTiling == nullptr || rawTiling->GetData() == nullptr || workspaces == nullptr) {
        OP_LOGE(context, "RawTilingData or workspace buffer is nullptr.");
        return ge::GRAPH_FAILED;
    }

    NpuScatterAddTilingData tiling;
    tiling.set_totalRows(meta.totalRows);
    tiling.set_usedCoreNum(coreNum);
    tiling.set_yRows(meta.yRows);
    tiling.set_hiddenState(meta.hiddenState);
    tiling.set_alignHiddenState(static_cast<uint32_t>(alignHiddenState64));
    tiling.set_withValid(meta.hasValidNum ? 1 : 0);
    if (rawTiling->GetCapacity() < tiling.GetDataSize()) {
        OP_LOGE(context, "RawTilingData capacity is insufficient.");
        return ge::GRAPH_FAILED;
    }
    if (context->SetBlockDim(coreNum) != ge::GRAPH_SUCCESS ||
        context->SetTilingKey(meta.tilingKey) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetBlockDim or SetTilingKey failed.");
        return ge::GRAPH_FAILED;
    }

    tiling.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
    rawTiling->SetDataSize(tiling.GetDataSize());
    const uint64_t reduceBytes = static_cast<uint64_t>(coreNum) * alignHiddenState64 * BYTES_PER_ELEMENT;
    const uint64_t idxBytes = static_cast<uint64_t>(coreNum) * sizeof(int32_t);
    workspaces[0] = static_cast<size_t>(SYS_WORKSPACE_SIZE + reduceBytes + idxBytes);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Tiling4NpuScatterAdd(gert::TilingContext* context)
{
    if (context == nullptr) {
        OP_LOGE(OP_NAME, "TilingContext is nullptr.");
        return ge::GRAPH_FAILED;
    }
    ScatterAddMeta meta{};
    if (ValidateShapes(context, meta) != ge::GRAPH_SUCCESS ||
        ValidateDtypesAndAttrs(context, meta) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    auto* platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        OP_LOGE(context, "PlatformInfo is nullptr.");
        return ge::GRAPH_FAILED;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    const uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0U) {
        OP_LOGE(context, "coreNum is 0.");
        return ge::GRAPH_FAILED;
    }
    return FillAndWriteTiling(context, meta, coreNum);
}

static ge::graphStatus TilingParse4NpuScatterAdd(gert::TilingParseContext* context)
{
    if (context == nullptr || context->GetCompiledInfo<NpuScatterAddCompileInfo>() == nullptr) {
        OP_LOGE(OP_NAME, "TilingParseContext or compileInfo is nullptr.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(NpuScatterAdd)
    .Tiling(Tiling4NpuScatterAdd)
    .TilingParse<NpuScatterAddCompileInfo>(TilingParse4NpuScatterAdd);
} // namespace optiling
