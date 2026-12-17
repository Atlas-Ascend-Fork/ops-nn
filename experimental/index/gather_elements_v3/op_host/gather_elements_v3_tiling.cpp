/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 * Authors (accounts):
 * - Cao Xiaojuan
 * - Su Tonghua <@sutonghua>
 */
/*!
 * \file gather_elements_v3_tiling.cpp
 * \brief
 */

#include <limits>
#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../op_kernel/gather_elements_v3_tiling_data.h"
#include "../op_kernel/gather_elements_v3_tiling_key.h"

namespace optiling {
constexpr uint32_t WS_SYS_SIZE = 0;
struct GatherElementsV3CompileInfo {};

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    size_t usrSize = 0;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = usrSize + sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus GatherElementsV3TilingFunc(gert::TilingContext* context)
{
    GatherElementsV3TilingData* tiling = context->GetTilingData<GatherElementsV3TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(GatherElementsV3TilingData), 0, sizeof(GatherElementsV3TilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    // ---------- 1. 平台信息 ----------
    uint64_t ubSize;
    uint32_t coreNum;
    auto plat = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    plat.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    coreNum = plat.GetCoreNum();

    // ---------- 2. 输入 shape ----------
    auto xShapePtr = context->GetInputShape(0);
    auto idxShapePtr = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, idxShapePtr);
    auto xShape = xShapePtr->GetStorageShape();
    auto idxShape = idxShapePtr->GetStorageShape();
    OP_CHECK_IF(xShape.GetDimNum() != idxShape.GetDimNum(), OP_LOGE(context, "x and index rank mismatch"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(xShape.GetDimNum() < 1 || xShape.GetDimNum() > GATHER_ELEMENTS_V3_MAX_DIM,
                OP_LOGE(context, "input rank out of range"), return ge::GRAPH_FAILED);

    // ---------- 3. 获取 dim ----------
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* dimAttr = attrs->GetInt(0);
    const int64_t dimValue = (dimAttr == nullptr) ? 0 : *dimAttr;
    OP_CHECK_IF(dimValue < 0 || dimValue >= static_cast<int64_t>(xShape.GetDimNum()),
                OP_LOGE(context, "dim out of range"), return ge::GRAPH_FAILED);
    const uint32_t dim = static_cast<uint32_t>(dimValue);
    const uint32_t rank = static_cast<uint32_t>(xShape.GetDimNum());
    for (uint32_t axis = 0; axis < rank; ++axis) {
        if (axis == dim) {
            continue;
        }
        OP_CHECK_IF(idxShape.GetDim(axis) > xShape.GetDim(axis),
                    OP_LOGE(context, "index shape exceeds input shape on non-gather dimension"),
                    return ge::GRAPH_FAILED);
    }

    // ---------- 4. 获取 dtype 长度并计算对齐 ----------
    uint32_t typeLength = 0;
    auto dt = context->GetInputDesc(0)->GetDataType();
    ge::TypeUtils::GetDataTypeLength(dt, typeLength);

    uint32_t alignX = 32 / typeLength;
    constexpr uint32_t alignIdx = 8;
    uint32_t alignNum = (alignX > alignIdx) ? alignX : alignIdx;
    if (alignNum == 0)
        alignNum = 1;

    // ---------- 5. 维度 flatten ----------
    const uint64_t maxGmOffset = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    auto checkedMul = [&](uint64_t lhs, int64_t rhs, uint64_t& out) -> bool {
        if (rhs < 0) {
            return false;
        }
        if (rhs == 0) {
            out = 0;
            return true;
        }
        if (lhs > maxGmOffset / static_cast<uint64_t>(rhs)) {
            return false;
        }
        out = lhs * static_cast<uint64_t>(rhs);
        return true;
    };
    uint64_t xPre = 1, xPost = 1, idxPre64 = 1, idxPost64 = 1, idxGather64 = 0;
    uint32_t xGather = 0;
    OP_CHECK_IF(!checkedMul(1, xShape.GetDim(dim), xPre) || xPre > UINT32_MAX,
                OP_LOGE(context, "input dim size out of range"), return ge::GRAPH_FAILED);
    xGather = static_cast<uint32_t>(xPre);
    xPre = 1;
    OP_CHECK_IF(!checkedMul(1, idxShape.GetDim(dim), idxGather64) || idxGather64 > UINT32_MAX,
                OP_LOGE(context, "index dim size out of range"), return ge::GRAPH_FAILED);

    for (uint32_t i = 0; i < dim; ++i) {
        OP_CHECK_IF(!checkedMul(xPre, xShape.GetDim(i), xPre), OP_LOGE(context, "input shape product overflow"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(!checkedMul(idxPre64, idxShape.GetDim(i), idxPre64) || idxPre64 > UINT32_MAX,
                    OP_LOGE(context, "index shape product overflow or exceeds uint32"), return ge::GRAPH_FAILED);
    }
    for (uint32_t i = dim + 1; i < rank; ++i) {
        OP_CHECK_IF(!checkedMul(xPost, xShape.GetDim(i), xPost), OP_LOGE(context, "input shape product overflow"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(!checkedMul(idxPost64, idxShape.GetDim(i), idxPost64) || idxPost64 > UINT32_MAX,
                    OP_LOGE(context, "index shape product overflow or exceeds uint32"), return ge::GRAPH_FAILED);
    }
    const uint32_t idxPre = static_cast<uint32_t>(idxPre64);
    const uint32_t idxPost = static_cast<uint32_t>(idxPost64);
    const uint32_t idxGather = static_cast<uint32_t>(idxGather64);

    // The kernel indexes rows and output offsets with uint32_t. Guard the full
    // index element count and the byte span against 32-bit overflow here so
    // oversized shapes are rejected instead of wrapping in the kernel.
    uint64_t totalIdxElements = 0;
    OP_CHECK_IF(!checkedMul(idxPre64, static_cast<int64_t>(idxGather64), totalIdxElements) ||
                    !checkedMul(totalIdxElements, static_cast<int64_t>(idxPost64), totalIdxElements) ||
                    totalIdxElements > static_cast<uint64_t>(UINT32_MAX),
                OP_LOGE(context, "index element count overflow or exceeds uint32"), return ge::GRAPH_FAILED);
    const uint64_t maxElementBytes = static_cast<uint64_t>(typeLength) > sizeof(int32_t) ?
                                         static_cast<uint64_t>(typeLength) :
                                         sizeof(int32_t);
    OP_CHECK_IF(totalIdxElements > static_cast<uint64_t>(UINT32_MAX) / maxElementBytes,
                OP_LOGE(context, "index byte offset exceeds uint32"), return ge::GRAPH_FAILED);

    const uint32_t preDimNum = dim;
    const uint32_t postDimNum = rank - dim - 1;
    uint64_t stride = 1;
    OP_CHECK_IF(!checkedMul(xPost, static_cast<int64_t>(xGather), stride),
                OP_LOGE(context, "input shape product overflow"), return ge::GRAPH_FAILED);
    for (int32_t axis = static_cast<int32_t>(preDimNum) - 1; axis >= 0; --axis) {
        tiling->idxPreDims[axis] = static_cast<uint32_t>(idxShape.GetDim(axis));
        tiling->xPreStrides[axis] = stride;
        OP_CHECK_IF(!checkedMul(stride, xShape.GetDim(axis), stride), OP_LOGE(context, "input stride overflow"),
                    return ge::GRAPH_FAILED);
    }
    stride = 1;
    for (int32_t axis = static_cast<int32_t>(postDimNum) - 1; axis >= 0; --axis) {
        const uint32_t shapeAxis = dim + 1 + static_cast<uint32_t>(axis);
        tiling->idxPostDims[axis] = static_cast<uint32_t>(idxShape.GetDim(shapeAxis));
        tiling->xPostStrides[axis] = stride;
        OP_CHECK_IF(!checkedMul(stride, xShape.GetDim(shapeAxis), stride), OP_LOGE(context, "input stride overflow"),
                    return ge::GRAPH_FAILED);
    }

    // ---------- 6. usedCores ----------
    uint64_t totalRows = (uint64_t)idxPre * (uint64_t)idxGather;
    uint32_t usedCore = (uint32_t)coreNum;
    if (totalRows < (uint64_t)coreNum && totalRows > 0) {
        usedCore = (uint32_t)totalRows;
    }
    if (usedCore == 0) {
        OP_LOGE(context, "coreNum is 0");
        return ge::GRAPH_FAILED;
    }

    // ---------- 7. tileSize ----------
    constexpr uint64_t RESERVED_UB = 1024;
    uint64_t availUbPerBuffer = (ubSize > RESERVED_UB ? ubSize - RESERVED_UB : ubSize / 2) / 2;

    uint32_t bytesPerElement = sizeof(int32_t) + typeLength;
    uint64_t maxTileElements = (bytesPerElement == 0) ? 0 : (availUbPerBuffer / bytesPerElement);

    if (alignNum > 1) {
        maxTileElements &= ~(uint64_t)(alignNum - 1);
    }
    if (maxTileElements == 0)
        maxTileElements = alignNum;

    uint32_t tileSize = (uint32_t)maxTileElements;
    if (tileSize > idxPost)
        tileSize = idxPost;

    // ---------- 8. 写入 tiling ----------
    tiling->xPreDim = xPre;
    tiling->xGatherDim = xGather;
    tiling->xPostDim = xPost;
    tiling->idxPreDim = idxPre;
    tiling->idxGatherDim = idxGather;
    tiling->idxPostDim = idxPost;
    tiling->tileSize = tileSize;
    tiling->usedCores = usedCore;
    tiling->preDimNum = preDimNum;
    tiling->postDimNum = postDimNum;

    // ---------- 9. workspace / blockDim ----------
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
                return ge::GRAPH_FAILED);
    context->SetBlockDim(tiling->usedCores);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForGatherElementsV3([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(GatherElementsV3)
    .Tiling(GatherElementsV3TilingFunc)
    .TilingParse<GatherElementsV3CompileInfo>(TilingParseForGatherElementsV3);
} // namespace optiling
