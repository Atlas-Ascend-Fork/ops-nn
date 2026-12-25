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
 * \file foreach_cos_tiling.cpp
 * \brief tiling implementation for foreach_cos
 */

#include <limits>
#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/foreach_cos_tiling_data.h"
#include "../../op_kernel/arch35/foreach_cos_tiling_key.h"
#include "../../../foreach_utils/op_host/foreach_flat_regbase_validator.h"
#include "../../../foreach_utils/op_host/foreach_flat_regbase_tiling.h"

namespace optiling {

using namespace Ops::NN::OpTiling;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int32_t INPUT_IDX_0 = 0;
constexpr uint32_t DCACHE_SIZE = 128 * 1024;
constexpr int64_t MIN_PER_CORE = 1024;
constexpr int32_t MAX_TENSOR_NUM = 256;

struct ForeachCosCompileInfo {};

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static bool IsForeachCosDtype(ge::DataType dtype)
{
    return dtype == ge::DT_FLOAT || dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16;
}

/*
 * Ascend950 transport: RegBase flat tiling.  The shared Build<1> fills a ForeachFlatTilingData
 * (the caller already ran the same ValidateHomogeneous<1>), sets the block dim / UB and requests a
 * 32B workspace.  This operator does not use workspace, so the public dtype tiling key is
 * re-derived, the workspace is overwritten to 0, and tileElems is clamped so the double-buffered
 * in+out tile plus the tiling copy fits the UB.  Build's core split depends only on
 * MIN_CORE_WORK_BYTES, not on tileElems.
 */
static ge::graphStatus ForeachCosRegbaseTiling(gert::TilingContext* context)
{
    auto rawTiling = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTiling);
    OP_CHECK_IF(rawTiling->GetCapacity() < sizeof(ForeachFlatTilingData),
                OP_LOGE(context, "tiling capacity[%zu] is smaller than ForeachFlatTilingData[%zu]",
                        rawTiling->GetCapacity(), sizeof(ForeachFlatTilingData)),
                return ge::GRAPH_FAILED);

    if (ForeachFlatRegbaseTiling::Build<1>(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    auto xDesc = context->GetDynamicInputDesc(0, 0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    ge::DataType xDtype = xDesc->GetDataType();

    uint64_t tilingKey = 0;
    if (xDtype == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(FOREACH_COS_TPL_SCH_MODE_FLOAT);
    } else if (xDtype == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(FOREACH_COS_TPL_SCH_MODE_FLOAT16);
    } else if (xDtype == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(FOREACH_COS_TPL_SCH_MODE_BF16);
    } else {
        OP_LOGE(context, "Unsupported x dtype");
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(tilingKey);

    size_t* wsSizes = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, wsSizes);
    wsSizes[0] = 0;

    ForeachFlatTilingData* tiling = context->GetTilingData<ForeachFlatTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    uint64_t ubSize = 0;
    int64_t maxCoreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, maxCoreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo failed"), return ge::GRAPH_FAILED);
    constexpr uint64_t TILING_RESERVE_BYTES = 16384U;
    constexpr uint64_t TILE_VL_ELEMS = 64U;
    constexpr uint64_t BUFFER_COPIES = 4U; // BUFFER_DEPTH(2) * (one input flow + one output)
    uint64_t budget = ubSize > TILING_RESERVE_BYTES ? ubSize - TILING_RESERVE_BYTES : 0U;
    uint64_t storageBytes = (xDtype == ge::DT_FLOAT16 || xDtype == ge::DT_BF16) ? 2U : 4U;
    uint64_t maxTileElems = budget / (BUFFER_COPIES * storageBytes);
    maxTileElems = maxTileElems / TILE_VL_ELEMS * TILE_VL_ELEMS;
    OP_CHECK_IF(maxTileElems == 0U,
                OP_LOGE(context, "UB[%lu] is too small for one vector tile, maxTileElems is 0, expected greater than 0",
                        ubSize),
                return ge::GRAPH_FAILED);
    if (static_cast<uint64_t>(tiling->tileElems) > maxTileElems) {
        tiling->tileElems = static_cast<uint32_t>(maxTileElems);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ForeachCosTilingFunc(gert::TilingContext* context)
{
    // 0. Validate tensor-list size, dtype homogeneity, rank and output capacity
    if (ForeachFlatRegbaseValidation::ValidateHomogeneous<1>(context, IsForeachCosDtype) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // RegBase (DAV_3510/DAV_9201/DAV_9202) routes to the RegBase flat transport
    // (arch35/foreach_cos_arch35.cpp). Every other SoC keeps the baseline SIMT tiling body
    // below, verbatim.
    auto socPlatformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, socPlatformInfo);
    auto socPlatform = platform_ascendc::PlatformAscendC(socPlatformInfo);
    auto npuArch = socPlatform.GetCurNpuArch();
    if (npuArch == Ops::Base::DAV_3510 || npuArch == Ops::Base::DAV_9201 || npuArch == Ops::Base::DAV_9202) {
        return ForeachCosRegbaseTiling(context);
    }

    // 1. Get platform info
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    // 2. Get tensor list info
    auto computeNodeInfoPtr = context->GetComputeNodeInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, computeNodeInfoPtr);
    auto idxInstanceInfoPtr = computeNodeInfoPtr->GetInputInstanceInfo(INPUT_IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, idxInstanceInfoPtr);
    uint64_t tensorNum = idxInstanceInfoPtr->GetInstanceNum();

    // 3. Get dtype for tiling key
    auto inputDesc = context->GetDynamicInputDesc(INPUT_IDX_0, 0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dataType = inputDesc->GetDataType();

    // 4. Fill tiling data
    ForeachCosTilingData* tiling = context->GetTilingData<ForeachCosTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(ForeachCosTilingData), 0, sizeof(ForeachCosTilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(tensorNum > MAX_TENSOR_NUM,
                OP_LOGE(context, "tensorNum[%lu] should be less than or equal to %u", tensorNum, MAX_TENSOR_NUM),
                return ge::GRAPH_FAILED);
    tiling->tensorCount = static_cast<int32_t>(tensorNum);
    int64_t totalElements = 0;

    for (uint64_t i = 0; i < tensorNum; i++) {
        auto shapePtr = context->GetDynamicInputShape(INPUT_IDX_0, i);
        OP_CHECK_NULL_WITH_CONTEXT(context, shapePtr);
        auto storageShape = shapePtr->GetStorageShape();
        int64_t numel = storageShape.GetShapeSize();
        tiling->tensorElements[i] = numel;
        totalElements += numel;
    }
    tiling->totalElements = totalElements;

    // 5. Calculate core split
    if (totalElements == 0) {
        tiling->needCoreNum = 1;
        context->SetBlockDim(1);
    } else {
        int64_t needCoreNum = std::min(coreNum, Ops::Base::CeilDiv(totalElements, MIN_PER_CORE));
        tiling->needCoreNum = static_cast<int32_t>(needCoreNum);
        context->SetBlockDim(static_cast<uint32_t>(needCoreNum));
    }

    // 6. Set workspace
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;

    // 7. Set local memory size
    OP_CHECK_IF(ubSize <= DCACHE_SIZE,
                OP_LOGE(context, "ubSize[%lu] must be greater than DCACHE_SIZE[%u]", ubSize, DCACHE_SIZE),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(ubSize - DCACHE_SIZE > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()),
                OP_LOGE(context, "ubSize[%lu] - DCACHE_SIZE[%u] exceeds uint32 range", ubSize, DCACHE_SIZE),
                return ge::GRAPH_FAILED);
    auto localMemStatus = context->SetLocalMemorySize(static_cast<uint32_t>(ubSize - DCACHE_SIZE));
    OP_CHECK_IF(localMemStatus != ge::GRAPH_SUCCESS, OP_LOGE(context, "SetLocalMemorySize failed, ubSize=%lu", ubSize),
                return ge::GRAPH_FAILED);

    // 8. Set tiling key by dtype (only float types supported for cos)
    uint64_t tilingKey = 0;
    if (dataType == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(FOREACH_COS_TPL_SCH_MODE_FLOAT);
    } else if (dataType == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(FOREACH_COS_TPL_SCH_MODE_FLOAT16);
    } else if (dataType == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(FOREACH_COS_TPL_SCH_MODE_BF16);
    } else {
        OP_LOGE(context, "unsupported dtype for foreach_cos: %d", dataType);
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForForeachCos([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ForeachCos).Tiling(ForeachCosTilingFunc).TilingParse<ForeachCosCompileInfo>(TilingParseForForeachCos);

} // namespace optiling
