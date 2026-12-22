/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <limits>
#include "register/op_def_registry.h"
#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "group_norm/op_kernel/group_norm_tiling_data.h"
#include "group_norm/op_kernel/group_norm_tiling_key.h"

namespace optiling {
namespace {
constexpr uint32_t X_INDEX = 0;
constexpr uint32_t GAMMA_INDEX = 1;
constexpr uint32_t BETA_INDEX = 2;
constexpr uint32_t ATTR_NUM_GROUPS = 0;
constexpr uint32_t ATTR_EPS = 1;
constexpr uint32_t BLOCK_SIZE = 32;
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t MIN_TILE_BYTES = 8 * 1024;
constexpr uint64_t FIXED_UB_RESERVE_BYTES = 1024ULL + 2ULL * BLOCK_SIZE;
constexpr uint64_t MAX_UB_BYTES_PER_ELEM = (2ULL * BUFFER_NUM + 2ULL) * sizeof(float);
constexpr uint64_t MAX_U32_VAL = std::numeric_limits<uint32_t>::max();

struct GroupNormCompileInfo {};

static uint32_t AlignUp(uint32_t value, uint32_t align)
{
    if (align == 0) {
        return value;
    }
    return (value + align - 1) / align * align;
}

static bool SafeMulU32(uint64_t a, uint64_t b, uint32_t& out)
{
    if (b != 0ULL && a > MAX_U32_VAL / b) {
        return false;
    }
    const uint64_t prod = a * b;
    if (prod > MAX_U32_VAL) {
        return false;
    }
    out = static_cast<uint32_t>(prod);
    return true;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    coreNum = platform.GetCoreNum();
    OP_CHECK_IF(ubSize == 0 || coreNum <= 0, OP_LOGE(context, "invalid platform info"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ParsePositiveDimU32(gert::TilingContext* context, int64_t dim, uint32_t& out)
{
    OP_CHECK_IF(dim <= 0 || static_cast<uint64_t>(dim) > MAX_U32_VAL,
                OP_LOGE(context, "GroupNorm dim %ld out of valid uint32 range", static_cast<long>(dim)),
                return ge::GRAPH_FAILED);
    out = static_cast<uint32_t>(dim);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ParseSpatialSize(gert::TilingContext* context, const gert::Shape& storageShape, uint32_t& hxw)
{
    hxw = 1U;
    for (size_t i = 2; i < storageShape.GetDimNum(); ++i) {
        uint32_t dimU32 = 0U;
        if (ParsePositiveDimU32(context, storageShape.GetDim(i), dimU32) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        OP_CHECK_IF(!SafeMulU32(hxw, dimU32, hxw), OP_LOGE(context, "GroupNorm spatial product hxw overflows uint32"),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ReadShapeAndAttrs(gert::TilingContext* context, GroupNormTilingData& tiling)
{
    auto xShape = context->GetInputShape(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    auto storageShape = xShape->GetStorageShape();
    OP_CHECK_IF(storageShape.GetDimNum() < 2, OP_LOGE(context, "GroupNorm input rank must be >= 2"),
                return ge::GRAPH_FAILED);

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* numGroupsAttr = attrs->GetInt(ATTR_NUM_GROUPS);
    OP_CHECK_NULL_WITH_CONTEXT(context, numGroupsAttr);
    uint32_t numGroups = 0U;
    uint32_t n = 0U;
    uint32_t c = 0U;
    uint32_t hxw = 1U;
    if (ParsePositiveDimU32(context, *numGroupsAttr, numGroups) != ge::GRAPH_SUCCESS ||
        ParsePositiveDimU32(context, storageShape.GetDim(0), n) != ge::GRAPH_SUCCESS ||
        ParsePositiveDimU32(context, storageShape.GetDim(1), c) != ge::GRAPH_SUCCESS ||
        ParseSpatialSize(context, storageShape, hxw) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    OP_CHECK_IF(c % numGroups != 0U, OP_LOGE(context, "C should be divisible by num_groups"), return ge::GRAPH_FAILED);
    const uint32_t channelsPerGroup = c / numGroups;
    uint32_t elementsPerGroup = 0U;
    uint32_t groupNum = 0U;
    OP_CHECK_IF(!SafeMulU32(channelsPerGroup, hxw, elementsPerGroup) || elementsPerGroup == 0U,
                OP_LOGE(context, "GroupNorm elementsPerGroup overflows uint32"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(!SafeMulU32(n, numGroups, groupNum) || groupNum == 0U,
                OP_LOGE(context, "GroupNorm groupNum overflows uint32"), return ge::GRAPH_FAILED);

    const float* epsAttr = attrs->GetFloat(ATTR_EPS);
    const float eps = epsAttr == nullptr ? 0.00001f : *epsAttr;
    OP_CHECK_IF(std::isnan(eps) || eps < 0.0f, OP_LOGE(context, "GroupNorm eps must be non-negative and not NaN"),
                return ge::GRAPH_FAILED);

    tiling.n = n;
    tiling.c = c;
    tiling.hxw = hxw;
    tiling.numGroups = numGroups;
    tiling.channelsPerGroup = channelsPerGroup;
    tiling.elementsPerGroup = elementsPerGroup;
    tiling.invElementsPerGroup = 1.0f / static_cast<float>(elementsPerGroup);
    tiling.groupNum = groupNum;
    tiling.hasGamma = context->GetOptionalInputTensor(GAMMA_INDEX) == nullptr ? 0U : 1U;
    tiling.hasBeta = context->GetOptionalInputTensor(BETA_INDEX) == nullptr ? 0U : 1U;
    tiling.eps = eps;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus FillSchedule(gert::TilingContext* context, uint64_t ubSize, int64_t coreNum,
                                    GroupNormTilingData& tiling)
{
    const uint32_t maxCore = static_cast<uint32_t>(coreNum);
    const uint32_t blockNum = tiling.groupNum < maxCore ? tiling.groupNum : maxCore;
    OP_CHECK_IF(blockNum == 0, OP_LOGE(context, "blockNum is 0"), return ge::GRAPH_FAILED);

    tiling.groupPerCore = tiling.groupNum / blockNum;
    tiling.groupTailCore = tiling.groupNum % blockNum;

    OP_CHECK_IF(ubSize <= FIXED_UB_RESERVE_BYTES, OP_LOGE(context, "UB size %lu too small", ubSize),
                return ge::GRAPH_FAILED);
    const uint64_t maxFitTile64 = ((ubSize - FIXED_UB_RESERVE_BYTES) / MAX_UB_BYTES_PER_ELEM) & ~7ULL;
    OP_CHECK_IF(maxFitTile64 == 0ULL, OP_LOGE(context, "UB size %lu cannot hold even one aligned tile", ubSize),
                return ge::GRAPH_FAILED);
    const uint32_t maxFitTile = static_cast<uint32_t>(maxFitTile64 > MAX_U32_VAL ? MAX_U32_VAL : maxFitTile64);

    uint64_t tileLength64 = (ubSize / BUFFER_NUM) / sizeof(float) / 8ULL;
    const uint64_t minTileElems = MIN_TILE_BYTES / sizeof(float);
    tileLength64 = tileLength64 < minTileElems ? minTileElems : tileLength64;
    uint32_t tileLength = AlignUp(static_cast<uint32_t>(tileLength64 > maxFitTile ? maxFitTile : tileLength64),
                                  BLOCK_SIZE / sizeof(float));
    if (tileLength > maxFitTile) {
        tileLength = maxFitTile;
    }
    tiling.tileLength = tiling.elementsPerGroup == 1 ?
                            tileLength :
                            (tileLength > tiling.elementsPerGroup ? tiling.elementsPerGroup : tileLength);

    const uint32_t tilingKey = tiling.elementsPerGroup <= tiling.tileLength ? GROUP_NORM_SCH_SMALL_GROUP :
                                                                              GROUP_NORM_SCH_GENERAL;
    OP_CHECK_IF(
        context->SetTilingKey(tilingKey) != ge::GRAPH_SUCCESS || context->SetBlockDim(blockNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "SetTilingKey or SetBlockDim failed"), return ge::GRAPH_FAILED);

    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    size_t* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = platform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}
} // namespace

static ge::graphStatus GroupNormTilingFunc(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    GroupNormTilingData* tiling = context->GetTilingData<GroupNormTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(GroupNormTilingData), 0, sizeof(GroupNormTilingData)) != EOK,
                OP_LOGE(context, "set tiling data failed"), return ge::GRAPH_FAILED);

    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    if (GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "GetPlatformInfo failed");
        return ge::GRAPH_FAILED;
    }
    if (ReadShapeAndAttrs(context, *tiling) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "ReadShapeAndAttrs failed");
        return ge::GRAPH_FAILED;
    }
    if (FillSchedule(context, ubSize, coreNum, *tiling) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "FillSchedule failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForGroupNorm([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(GroupNorm).Tiling(GroupNormTilingFunc).TilingParse<GroupNormCompileInfo>(TilingParseForGroupNorm);
} // namespace optiling
