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
 * \file npu_scatter_add_bwd_tiling.cpp
 * \brief NpuScatterAddBwd tiling 实现：按核切分行任务，tilingKey 编码 dtype
 */
#include <limits>
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "npu_scatter_add_bwd_tiling.h"

namespace optiling {
constexpr const char* OP_NAME = "NpuScatterAddBwd";

constexpr uint64_t TILING_KEY_BF16 = 0;
constexpr uint64_t TILING_KEY_FP16 = 1;

constexpr size_t Y_GRAD_INDEX = 0;
constexpr size_t X_INDEX = 1;
constexpr size_t S_INDEX = 2;
constexpr size_t INDICES_INDEX = 3;

constexpr size_t X_GRAD_INDEX = 0;
constexpr size_t S_GRAD_INDEX = 1;

constexpr uint64_t MAX_UB_SIZE = 180ULL * 1024ULL;
constexpr uint32_t SYS_WORKSPACE_SIZE = 16U * 1024U * 1024U;
constexpr uint64_t BYTES_ALIGN = 32ULL;
constexpr uint64_t BYTES_PER_ELEMENT = 2ULL;
constexpr uint64_t REDUCE_REPEAT_FLOATS = 64ULL;

struct ScatterAddBwdMeta {
    uint32_t totalRows = 0U;
    uint32_t hiddenState = 0U;
    uint64_t tilingKey = TILING_KEY_BF16;
};

static bool IsValidPositiveU32(int64_t dim)
{
    return dim > 0 && static_cast<uint64_t>(dim) <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
}

static ge::graphStatus ValidateShapes(gert::TilingContext* context, ScatterAddBwdMeta& meta)
{
    const auto* yGradShapePtr = context->GetInputShape(Y_GRAD_INDEX);
    const auto* xShapePtr = context->GetInputShape(X_INDEX);
    const auto* sShapePtr = context->GetInputShape(S_INDEX);
    const auto* indicesShapePtr = context->GetInputShape(INDICES_INDEX);
    const auto* xGradShapePtr = context->GetOutputShape(X_GRAD_INDEX);
    const auto* sGradShapePtr = context->GetOutputShape(S_GRAD_INDEX);
    if (yGradShapePtr == nullptr || xShapePtr == nullptr || sShapePtr == nullptr || indicesShapePtr == nullptr ||
        xGradShapePtr == nullptr || sGradShapePtr == nullptr) {
        OP_LOGE(context, "Input or output shape pointer is nullptr.");
        return ge::GRAPH_FAILED;
    }

    const gert::Shape& yGradShape = yGradShapePtr->GetStorageShape();
    const gert::Shape& xShape = xShapePtr->GetStorageShape();
    const gert::Shape& sShape = sShapePtr->GetStorageShape();
    const gert::Shape& indicesShape = indicesShapePtr->GetStorageShape();
    const gert::Shape& xGradShape = xGradShapePtr->GetStorageShape();
    const gert::Shape& sGradShape = sGradShapePtr->GetStorageShape();

    if (yGradShape.GetDimNum() != 2 || xShape.GetDimNum() != 2 || sShape.GetDimNum() != 1 ||
        indicesShape.GetDimNum() != 1 || xGradShape.GetDimNum() != 2 || sGradShape.GetDimNum() != 1) {
        OP_LOGE(context, "Expected dim of [y_grad,x,s,indices,x_grad,s_grad] to be [2,2,1,1,2,1].");
        return ge::GRAPH_FAILED;
    }
    if (!IsValidPositiveU32(yGradShape.GetDim(0)) || !IsValidPositiveU32(xShape.GetDim(0)) ||
        !IsValidPositiveU32(xShape.GetDim(1))) {
        OP_LOGE(context, "Tensor dimensions must be in [1, UINT32_MAX].");
        return ge::GRAPH_FAILED;
    }
    if (yGradShape.GetDim(1) != xShape.GetDim(1) || yGradShape.GetDim(1) != xGradShape.GetDim(1)) {
        OP_LOGE(context, "Expect y_grad,x,x_grad's dim[1] to be same.");
        return ge::GRAPH_FAILED;
    }
    if (xShape.GetDim(0) != sShape.GetDim(0) || xShape.GetDim(0) != indicesShape.GetDim(0) ||
        xShape.GetDim(0) != xGradShape.GetDim(0) || xShape.GetDim(0) != sGradShape.GetDim(0)) {
        OP_LOGE(context, "Expect x,s,indices,x_grad,s_grad's dim[0] to be same.");
        return ge::GRAPH_FAILED;
    }

    meta.totalRows = static_cast<uint32_t>(xShape.GetDim(0));
    meta.hiddenState = static_cast<uint32_t>(xShape.GetDim(1));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ValidateDtypes(gert::TilingContext* context, ScatterAddBwdMeta& meta)
{
    const auto* yGradDesc = context->GetInputDesc(Y_GRAD_INDEX);
    const auto* xDesc = context->GetInputDesc(X_INDEX);
    const auto* sDesc = context->GetInputDesc(S_INDEX);
    const auto* indicesDesc = context->GetInputDesc(INDICES_INDEX);
    const auto* xGradDesc = context->GetOutputDesc(X_GRAD_INDEX);
    const auto* sGradDesc = context->GetOutputDesc(S_GRAD_INDEX);
    if (yGradDesc == nullptr || xDesc == nullptr || sDesc == nullptr || indicesDesc == nullptr ||
        xGradDesc == nullptr || sGradDesc == nullptr) {
        OP_LOGE(context, "Input or output descriptor pointer is nullptr.");
        return ge::GRAPH_FAILED;
    }

    const auto yGradDtype = yGradDesc->GetDataType();
    const auto xDtype = xDesc->GetDataType();
    if (yGradDtype != xDtype || yGradDtype != sDesc->GetDataType() || yGradDtype != xGradDesc->GetDataType() ||
        yGradDtype != sGradDesc->GetDataType()) {
        OP_LOGE(context, "Expect y_grad,x,s,x_grad,s_grad's dtype to be same.");
        return ge::GRAPH_FAILED;
    }
    if (indicesDesc->GetDataType() != ge::DT_INT32) {
        OP_LOGE(context, "indices's dtype should be int32.");
        return ge::GRAPH_FAILED;
    }
    if (xDtype == ge::DT_BF16) {
        meta.tilingKey = TILING_KEY_BF16;
    } else if (xDtype == ge::DT_FLOAT16) {
        meta.tilingKey = TILING_KEY_FP16;
    } else {
        OP_LOGE(context, "Dtype of input is not in fp16 / bf16.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus FillAndWriteTiling(gert::TilingContext* context, const ScatterAddBwdMeta& meta, uint32_t coreNum)
{
    const uint64_t hiddenBytes = static_cast<uint64_t>(meta.hiddenState) * BYTES_PER_ELEMENT;
    const uint64_t alignHiddenState64 = ((hiddenBytes + BYTES_ALIGN - 1ULL) / BYTES_ALIGN) * BYTES_ALIGN /
                                        BYTES_PER_ELEMENT;
    const uint64_t reduceRepeats = (alignHiddenState64 + REDUCE_REPEAT_FLOATS - 1ULL) / REDUCE_REPEAT_FLOATS;
    const uint64_t workBufBytes = ((reduceRepeats * sizeof(float) + BYTES_ALIGN - 1ULL) / BYTES_ALIGN) * BYTES_ALIGN;
    const uint64_t ubNeeded = alignHiddenState64 * (BYTES_PER_ELEMENT * 4ULL + sizeof(float) * 4ULL) + workBufBytes;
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

    const uint64_t rowsPerCore64 = (static_cast<uint64_t>(meta.totalRows) + coreNum - 1ULL) / coreNum;
    NpuScatterAddBwdTilingData tiling;
    tiling.set_rowsPerCore(static_cast<uint32_t>(rowsPerCore64));
    tiling.set_totalRows(meta.totalRows);
    tiling.set_usedCoreNum(coreNum);
    tiling.set_hiddenState(meta.hiddenState);
    tiling.set_alignHiddenState(static_cast<uint32_t>(alignHiddenState64));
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
    workspaces[0] = SYS_WORKSPACE_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Tiling4NpuScatterAddBwd(gert::TilingContext* context)
{
    if (context == nullptr) {
        OP_LOGE(OP_NAME, "TilingContext is nullptr.");
        return ge::GRAPH_FAILED;
    }

    ScatterAddBwdMeta meta{};
    if (ValidateShapes(context, meta) != ge::GRAPH_SUCCESS || ValidateDtypes(context, meta) != ge::GRAPH_SUCCESS) {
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

static ge::graphStatus TilingParse4NpuScatterAddBwd(gert::TilingParseContext* context)
{
    if (context == nullptr || context->GetCompiledInfo<NpuScatterAddBwdCompileInfo>() == nullptr) {
        OP_LOGE(OP_NAME, "TilingParseContext or compileInfo is nullptr.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(NpuScatterAddBwd)
    .Tiling(Tiling4NpuScatterAddBwd)
    .TilingParse<NpuScatterAddBwdCompileInfo>(TilingParse4NpuScatterAddBwd);
} // namespace optiling
