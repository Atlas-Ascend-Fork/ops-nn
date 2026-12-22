/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file selu_grad_tiling.cpp
 * \brief SeluGrad 算子 Tiling 实现
 */

#include "register/op_impl_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/selu_grad_tiling_data.h"
#include "../op_kernel/selu_grad_tiling_key.h"

#include <algorithm>
#include <cstdint>
#include <limits>

namespace optiling {

using Ops::Base::CeilAlign;
using Ops::Base::CeilDiv;
using Ops::Base::FloorAlign;

constexpr const char* OP_NAME = "SeluGrad";
constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr uint64_t RESERVED_UB_BYTES = 8U * 1024U;
constexpr uint64_t SMALL_BYTES_PER_CORE = 8U * 1024U;
constexpr uint64_t LARGE_BYTES_PER_CORE = 32U * 1024U;
constexpr int64_t SMALL_CORE_LIMIT = 8;
constexpr int64_t GM_ALIGN_BYTES = 512;

struct SeluGradCompileInfo {};

struct SeluGradMeta {
    int64_t rawTypeSize = 0;
    int64_t ubBytesPerElement = 0;
    uint32_t scheduleMode = UINT32_MAX;
    uint64_t totalNum = 0ULL;
};

static ge::graphStatus TilingParseForSeluGrad(gert::TilingParseContext* context)
{
    if (context == nullptr) {
        OP_LOGE(OP_NAME, "TilingParseContext is nullptr");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static int64_t GetRawTypeSize(ge::DataType dataType)
{
    switch (dataType) {
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
            return 2;
        case ge::DT_FLOAT:
        case ge::DT_INT32:
            return 4;
        case ge::DT_INT8:
        case ge::DT_UINT8:
            return 1;
        default:
            return 0;
    }
}

static int64_t GetComputeTypeSize(ge::DataType dataType)
{
    switch (dataType) {
        case ge::DT_FLOAT16:
        case ge::DT_INT8:
        case ge::DT_UINT8:
            return 2;
        case ge::DT_FLOAT:
        case ge::DT_BF16:
        case ge::DT_INT32:
            return 4;
        default:
            return 0;
    }
}

static int64_t GetUbBytesPerElement(ge::DataType dataType)
{
    const int64_t rawSize = GetRawTypeSize(dataType);
    const int64_t computeSize = GetComputeTypeSize(dataType);
    if (rawSize == 0 || computeSize == 0) {
        return 0;
    }
    const bool directCompute = (dataType == ge::DT_FLOAT16 || dataType == ge::DT_FLOAT);
    const int64_t computeBufferNum = directCompute ? 1 : 4;
    return 6 * rawSize + computeBufferNum * computeSize + 1;
}

static uint32_t GetScheduleMode(ge::DataType dataType)
{
    switch (dataType) {
        case ge::DT_FLOAT16:
            return SELUGRAD_TPL_SCH_MODE_FP16;
        case ge::DT_FLOAT:
            return SELUGRAD_TPL_SCH_MODE_FP32;
        case ge::DT_BF16:
            return SELUGRAD_TPL_SCH_MODE_BF16;
        case ge::DT_INT32:
            return SELUGRAD_TPL_SCH_MODE_INT32;
        case ge::DT_INT8:
            return SELUGRAD_TPL_SCH_MODE_INT8;
        case ge::DT_UINT8:
            return SELUGRAD_TPL_SCH_MODE_UINT8;
        default:
            return UINT32_MAX;
    }
}

static bool ComputeCheckedTotalNum(const gert::Shape& shape, uint64_t& totalNum)
{
    uint64_t count = 1ULL;
    const uint64_t maxI64 = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    for (size_t i = 0U; i < shape.GetDimNum(); ++i) {
        const int64_t dim = shape.GetDim(i);
        if (dim < 0) {
            return false;
        }
        if (dim == 0) {
            count = 0ULL;
            continue;
        }
        const uint64_t uDim = static_cast<uint64_t>(dim);
        if (count > maxI64 / uDim) {
            return false;
        }
        count *= uDim;
    }
    totalNum = count;
    return true;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is invalid"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0ULL, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ValidateInputs(gert::TilingContext* context, SeluGradMeta& meta)
{
    if (context->GetInputShape(0) == nullptr || context->GetInputShape(1) == nullptr ||
        context->GetInputDesc(0) == nullptr || context->GetInputDesc(1) == nullptr) {
        OP_LOGE(context, "Input shape or descriptor is nullptr");
        return ge::GRAPH_FAILED;
    }
    const ge::DataType dataType = context->GetInputDesc(0)->GetDataType();
    if (dataType != context->GetInputDesc(1)->GetDataType()) {
        OP_LOGE(context, "Input dtypes do not match");
        return ge::GRAPH_FAILED;
    }
    if (context->GetOutputDesc(0) != nullptr && context->GetOutputDesc(0)->GetDataType() != dataType) {
        OP_LOGE(context, "Output dtype does not match input dtype");
        return ge::GRAPH_FAILED;
    }
    meta.rawTypeSize = GetRawTypeSize(dataType);
    meta.ubBytesPerElement = GetUbBytesPerElement(dataType);
    meta.scheduleMode = GetScheduleMode(dataType);
    if (meta.rawTypeSize == 0 || meta.ubBytesPerElement == 0 || meta.scheduleMode == UINT32_MAX) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape& gradShape = context->GetInputShape(0)->GetStorageShape();
    const gert::Shape& outShape = context->GetInputShape(1)->GetStorageShape();
    if (gradShape.GetDimNum() != outShape.GetDimNum()) {
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0U; i < gradShape.GetDimNum(); ++i) {
        if (gradShape.GetDim(i) != outShape.GetDim(i)) {
            return ge::GRAPH_FAILED;
        }
    }
    if (!ComputeCheckedTotalNum(gradShape, meta.totalNum)) {
        OP_LOGE(context, "Invalid negative or overflowing dimensions");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ComputeAndWritePlan(gert::TilingContext* context, const SeluGradMeta& meta, uint64_t ubSize,
                                           int64_t coreNum, SeluGradTilingData* tiling)
{
    const int64_t alignNum = std::max<int64_t>(1, GM_ALIGN_BYTES / meta.rawTypeSize);
    const uint64_t rawSizeU64 = static_cast<uint64_t>(meta.rawTypeSize);
    const uint64_t maxU64 = std::numeric_limits<uint64_t>::max();
    const uint64_t totalBytes = (meta.totalNum > maxU64 / rawSizeU64) ? maxU64 : (meta.totalNum * rawSizeU64);
    int64_t usedCoreNum = std::max<int64_t>(1, CeilDiv(totalBytes, SMALL_BYTES_PER_CORE));
    if (usedCoreNum > SMALL_CORE_LIMIT) {
        usedCoreNum = std::max<int64_t>(1, CeilDiv(totalBytes, LARGE_BYTES_PER_CORE));
    }
    usedCoreNum = std::min<int64_t>(usedCoreNum, coreNum);

    const int64_t totalNumI64 = static_cast<int64_t>(meta.totalNum);
    const int64_t blockFactor = CeilAlign(CeilDiv(totalNumI64, usedCoreNum), alignNum);
    usedCoreNum = std::max<int64_t>(1, CeilDiv(totalNumI64, blockFactor));

    if (ubSize <= RESERVED_UB_BYTES) {
        OP_LOGE(context, "UB size is insufficient");
        return ge::GRAPH_FAILED;
    }
    const uint64_t availableUb = ubSize - RESERVED_UB_BYTES;
    const int64_t maxUbFactor = FloorAlign(
        static_cast<int64_t>(availableUb / static_cast<uint64_t>(meta.ubBytesPerElement)), alignNum);
    if (maxUbFactor < alignNum) {
        OP_LOGE(context, "UB size cannot fit one aligned tile");
        return ge::GRAPH_FAILED;
    }
    const int64_t ubFactor = std::min<int64_t>(blockFactor, maxUbFactor);
    if (blockFactor > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) ||
        ubFactor > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
        return ge::GRAPH_FAILED;
    }

    tiling->totalNum = meta.totalNum;
    tiling->blockFactor = static_cast<uint32_t>(blockFactor);
    tiling->ubFactor = static_cast<uint32_t>(ubFactor);
    if (context->SetBlockDim(static_cast<uint32_t>(usedCoreNum)) != ge::GRAPH_SUCCESS ||
        context->SetTilingKey(GET_TPL_TILING_KEY(meta.scheduleMode)) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetBlockDim or SetTilingKey failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SeluGradTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        OP_LOGE(OP_NAME, "TilingContext is nullptr");
        return ge::GRAPH_FAILED;
    }
    uint64_t ubSize = 0ULL;
    int64_t coreNum = 0;
    SeluGradMeta meta{};
    if (GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS ||
        ValidateInputs(context, meta) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;

    SeluGradTilingData* tiling = context->GetTilingData<SeluGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    if (meta.totalNum == 0ULL) {
        tiling->totalNum = 0ULL;
        tiling->blockFactor = 0U;
        tiling->ubFactor = 0U;
        if (context->SetBlockDim(1U) != ge::GRAPH_SUCCESS ||
            context->SetTilingKey(GET_TPL_TILING_KEY(meta.scheduleMode)) != ge::GRAPH_SUCCESS) {
            OP_LOGE(context, "SetBlockDim or SetTilingKey failed for empty tensor");
            return ge::GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }
    return ComputeAndWritePlan(context, meta, ubSize, coreNum, tiling);
}

IMPL_OP_OPTILING(SeluGrad).Tiling(SeluGradTilingFunc).TilingParse<SeluGradCompileInfo>(TilingParseForSeluGrad);

} // namespace optiling
