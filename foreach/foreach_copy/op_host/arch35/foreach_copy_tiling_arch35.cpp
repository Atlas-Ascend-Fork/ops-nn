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
 * \file foreach_copy_tiling_arch35.cpp
 * \brief Ascend 950/arch35 tiling for ForeachCopy using the 80-core flat schema.
 */

#include <algorithm>
#include <limits>
#include <string>
#include "register/op_def_registry.h"
#include "platform/platform_info.h"
#include "tiling/platform/platform_ascendc.h"
#include "log/log.h"
#include "log/error_code.h"
#include "base/err_msg.h"
#include "graph/utils/type_utils.h"
#include "../../../foreach_utils/op_host/common_dtype.h"
#include "../../../foreach_utils/op_host/foreach_tiling_common.h"
#include "../../../foreach_utils/op_kernel/arch35/foreach_flat_tiling_data.h"

namespace optiling {
namespace {
constexpr uint64_t COPY_WORK_SPACE_SIZE = 32;
constexpr uint32_t COPY_BYTE_BLOCK = 32;
constexpr int32_t COPY_MAX_SUPPORT_DIMS_NUMS = 8;
constexpr uint32_t COPY_BUFFER_ATTENUATION = 2;

inline int64_t CopyCeilA2B(int64_t a, int64_t b)
{
    if (b != 0) {
        return (a + b - 1) / b;
    }
    return a;
}

inline bool IsValidCopyDtypeMapping(ge::DataType srcDtype, ge::DataType dstDtype)
{
    if (srcDtype == dstDtype) {
        return true;
    }
    if (srcDtype == ge::DT_FLOAT && (dstDtype == ge::DT_FLOAT16 || dstDtype == ge::DT_BF16)) {
        return true;
    }
    if (srcDtype == ge::DT_FLOAT16 && dstDtype == ge::DT_FLOAT) {
        return true;
    }
    if (srcDtype == ge::DT_BF16 && dstDtype == ge::DT_FLOAT) {
        return true;
    }
    return false;
}

inline uint32_t GetCopyDataTypeSize(ge::DataType dataType)
{
    uint32_t size = static_cast<uint32_t>(GetDataTypeSize(dataType));
    return size == 0U ? BYTE_LEN_4 : size;
}

bool GetCopyPlatformInfo(gert::TilingContext* context, uint64_t& coreNum, uint64_t& ubSize)
{
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return false;
    }
    platform_ascendc::PlatformAscendC ascendcPlatform(platformInfo);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    return coreNum > 0U && ubSize > 0U;
}

void AssignCopyDataToEachCore(ForeachFlatTilingData* tilingData, int64_t totalDataCount, uint16_t totalTensorCount,
                              uint8_t elementsPerBlock, int64_t needCoreNum)
{
    int64_t blockCount = CopyCeilA2B(totalDataCount, elementsPerBlock);
    if (needCoreNum == 0) {
        needCoreNum = 1;
    }
    int64_t tempPerCoreCount = blockCount / needCoreNum * static_cast<int64_t>(elementsPerBlock);
    int64_t remainderCount = blockCount % needCoreNum;
    uint16_t coreIndex = 0;
    int64_t dataCount = 0;
    int64_t curCmpCount = 0;
    int64_t cursorPosition = 0;
    tilingData->tensorStartList[coreIndex] = 0;
    tilingData->tensorStartOffsetList[coreIndex] = 0;
    for (uint16_t i = 0; i < totalTensorCount; i++) {
        if (remainderCount && static_cast<int64_t>(coreIndex) < remainderCount) {
            curCmpCount = tempPerCoreCount + static_cast<int64_t>(elementsPerBlock);
        } else {
            curCmpCount = tempPerCoreCount;
        }
        int64_t tempCount = tilingData->tensorDataCountList[i] - cursorPosition;
        if (dataCount + tempCount < curCmpCount) {
            dataCount += tempCount;
            cursorPosition = 0;
            continue;
        }
        if (coreIndex >= FOREACH_FLAT_MAX_CORE_COUNT) {
            break;
        }
        tilingData->tensorEndList[coreIndex] = i;
        cursorPosition = cursorPosition + curCmpCount - dataCount;
        tilingData->tensorEndOffsetList[coreIndex] = cursorPosition - 1;
        dataCount = 0;
        coreIndex++;
        if (cursorPosition < tilingData->tensorDataCountList[i]) {
            if (coreIndex < FOREACH_FLAT_MAX_CORE_COUNT) {
                tilingData->tensorStartList[coreIndex] = i;
                tilingData->tensorStartOffsetList[coreIndex] = cursorPosition;
            }
            --i;
        } else if (static_cast<int64_t>(coreIndex) != needCoreNum) {
            if (coreIndex < FOREACH_FLAT_MAX_CORE_COUNT) {
                tilingData->tensorStartList[coreIndex] = static_cast<uint16_t>(i + 1);
                tilingData->tensorStartOffsetList[coreIndex] = 0;
            }
            cursorPosition = 0;
        }
    }
    if (dataCount && coreIndex < FOREACH_FLAT_MAX_CORE_COUNT) {
        tilingData->tensorEndList[coreIndex] = static_cast<uint16_t>(totalTensorCount - 1);
        tilingData->tensorEndOffsetList[coreIndex] = tilingData->tensorDataCountList[totalTensorCount - 1] - 1;
    }
}
} // namespace

static ge::graphStatus Tiling4ForeachCopyTilingArch35(gert::TilingContext* context)
{
    auto computeNodeInfo = context->GetComputeNodeInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, computeNodeInfo);
    auto inputInstanceInfo = computeNodeInfo->GetInputInstanceInfo(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputInstanceInfo);
    uint64_t tensorNum = inputInstanceInfo->GetInstanceNum();
    OP_CHECK_IF(tensorNum > static_cast<uint64_t>(FOREACH_FLAT_MAX_TENSOR_COUNT),
                OP_LOGE_FOR_INVALID_TENSORNUM(
                    context->GetNodeName(), "x", static_cast<int64_t>(tensorNum),
                    ("within the range [0, " + std::to_string(FOREACH_FLAT_MAX_TENSOR_COUNT) + "]").c_str()),
                return ge::GRAPH_FAILED);
    uint64_t outputNum = context->GetComputeNodeOutputNum();
    OP_CHECK_IF(outputNum != tensorNum,
                OP_LOGE_FOR_INVALID_TENSORNUMS_WITH_REASON(
                    context->GetNodeName(), "x and y",
                    (std::to_string(tensorNum) + " and " + std::to_string(outputNum)).c_str(),
                    "The tensor nums in {x, y} must be the same"),
                return ge::GRAPH_FAILED);

    uint64_t coreNumPlatform = 0;
    uint64_t ubSize = 0;
    OP_CHECK_IF(!GetCopyPlatformInfo(context, coreNumPlatform, ubSize),
                OP_LOGE(context, "Expected positive AIV core count and UB capacity, got %lu cores and %lu bytes.",
                        coreNumPlatform, ubSize),
                return ge::GRAPH_FAILED);

    ForeachFlatTilingData* tilingData = context->GetTilingData<ForeachFlatTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tilingData);
    *tilingData = ForeachFlatTilingData{};

    ge::DataType dataType = ge::DT_UNDEFINED;
    ge::DataType dstDataType = ge::DT_UNDEFINED;
    int64_t totalDataCount = 0;
    uint16_t totalTensorCount = 0;
    for (uint64_t i = 0; i < tensorNum; ++i) {
        auto inputDesc = context->GetDynamicInputDesc(0, i);
        auto inputShape = context->GetDynamicInputShape(0, i);
        auto outputDesc = context->GetOutputDesc(i);
        auto outputShape = context->GetOutputShape(i);
        OP_CHECK_IF(inputDesc == nullptr || inputShape == nullptr,
                    OP_LOGE(context, "Missing input descriptor or shape for x[%lu].", i), return ge::GRAPH_FAILED);
        OP_CHECK_IF(outputDesc == nullptr || outputShape == nullptr,
                    OP_LOGE(context, "Missing output descriptor or shape for y[%lu].", i), return ge::GRAPH_FAILED);
        auto inputDtype = inputDesc->GetDataType();
        auto outputDtype = outputDesc->GetDataType();
        if (i == 0) {
            dataType = inputDtype;
            dstDataType = outputDtype;
        } else {
            OP_CHECK_IF(
                inputDtype != dataType || outputDtype != dstDataType,
                OP_LOGE(context, "All tensors in x and y must keep a consistent dtype pair, got x[%lu]=%d, y[%lu]=%d.",
                        i, static_cast<int>(inputDtype), i, static_cast<int>(outputDtype)),
                return ge::GRAPH_FAILED);
        }
        const auto& inputStorageShape = inputShape->GetStorageShape();
        const auto& outputStorageShape = outputShape->GetStorageShape();
        OP_CHECK_IF(inputStorageShape.GetDimNum() > COPY_MAX_SUPPORT_DIMS_NUMS ||
                        outputStorageShape.GetDimNum() > COPY_MAX_SUPPORT_DIMS_NUMS,
                    OP_LOGE(context, "The dim of x[%lu] or y[%lu] exceeds %d.", i, i, COPY_MAX_SUPPORT_DIMS_NUMS),
                    return ge::GRAPH_FAILED);
        int64_t inputSize = inputStorageShape.GetShapeSize();
        int64_t outputSize = outputStorageShape.GetShapeSize();
        OP_CHECK_IF(inputSize < 0 || totalDataCount > std::numeric_limits<int64_t>::max() - inputSize,
                    OP_LOGE(context, "The shape size of x[%lu] is invalid or total element count overflows.", i),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(inputSize > outputSize,
                    OP_LOGE(context, "The shape size of y[%lu] must be greater than or equal to that of x[%lu].", i, i),
                    return ge::GRAPH_FAILED);
        tilingData->tensorDataCountList[i] = inputSize;
        totalDataCount += inputSize;
        totalTensorCount++;
    }

    if (tensorNum > 0U) {
        OP_CHECK_IF(!IsValidCopyDtypeMapping(dataType, dstDataType),
                    OP_LOGE(context, "dtype mapping from x(%s) to y(%s) is not supported.",
                            ge::TypeUtils::DataTypeToSerialString(dataType).c_str(),
                            ge::TypeUtils::DataTypeToSerialString(dstDataType).c_str()),
                    return ge::GRAPH_FAILED);
    }
    uint64_t tilingKey = GetTilingKeyForForeachCopy(dataType, dstDataType);
    OP_CHECK_IF(tensorNum > 0U && tilingKey == 0U, OP_LOGE(context, "No tiling key for ForeachCopy dtype pair."),
                return ge::GRAPH_FAILED);

    uint32_t dataTypeSize = GetCopyDataTypeSize(dataType);
    uint32_t dstDataTypeSize = GetCopyDataTypeSize(dstDataType);
    uint32_t minElemBytes = std::min(dataTypeSize, dstDataTypeSize);
    uint32_t maxElemBytes = std::max(dataTypeSize, dstDataTypeSize);
    uint8_t elementsPerBlock = static_cast<uint8_t>(COPY_BYTE_BLOCK / minElemBytes);
    if (elementsPerBlock == 0U) {
        elementsPerBlock = 1U;
    }
    uint64_t totalSize = ubSize > sizeof(ForeachFlatTilingData) ? ubSize - sizeof(ForeachFlatTilingData) : 0U;
    uint32_t bufferBytes = static_cast<uint32_t>(totalSize / COPY_BYTE_BLOCK * COPY_BYTE_BLOCK);
    if (dataType != dstDataType) {
        bufferBytes /= COPY_BUFFER_ATTENUATION;
    }
    uint32_t alignElems = minElemBytes == 0U ? 1U : (COPY_BYTE_BLOCK / minElemBytes);
    uint32_t tileElems = maxElemBytes == 0U ? 0U : (bufferBytes / maxElemBytes) / alignElems * alignElems;
    OP_CHECK_IF(tileElems == 0U, OP_LOGE(context, "The UB capacity %lu is insufficient for ForeachCopy.", ubSize),
                return ge::GRAPH_FAILED);
    tilingData->tileElems = tileElems;

    uint32_t needCoreNum = 1U;
    if (totalDataCount > 0) {
        needCoreNum = static_cast<uint32_t>(CopyCeilA2B(totalDataCount, elementsPerBlock));
        if (needCoreNum == 0U) {
            needCoreNum = 1U;
        }
        needCoreNum = std::min<uint32_t>(needCoreNum, static_cast<uint32_t>(coreNumPlatform));
        needCoreNum = std::min<uint32_t>(needCoreNum, FOREACH_FLAT_MAX_CORE_COUNT);
    }
    if (totalDataCount == 0) {
        tilingData->tensorStartList[0] = 1U;
        tilingData->tensorEndList[0] = 0U;
        tilingData->tensorStartOffsetList[0] = 0;
        tilingData->tensorEndOffsetList[0] = -1;
    } else {
        AssignCopyDataToEachCore(tilingData, totalDataCount, totalTensorCount, elementsPerBlock,
                                 static_cast<int64_t>(needCoreNum));
    }

    context->SetBlockDim(needCoreNum);
    context->SetTilingKey(tilingKey);
    auto memoryStatus = context->SetLocalMemorySize(static_cast<uint32_t>(ubSize));
    OP_CHECK_IF(memoryStatus != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "ForeachCopy failed to set local memory size to %lu bytes.", ubSize),
                return ge::GRAPH_FAILED);
    size_t* workspaceSizes = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaceSizes);
    workspaceSizes[0] = COPY_WORK_SPACE_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4ForeachCopyArch35([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ForeachCopy)
    .Tiling(Tiling4ForeachCopyTilingArch35)
    .TilingParse<ForeachCompileInfo>(TilingPrepare4ForeachCopyArch35);

} // namespace optiling
