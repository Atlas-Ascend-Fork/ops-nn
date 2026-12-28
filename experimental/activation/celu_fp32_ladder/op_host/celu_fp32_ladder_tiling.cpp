/**
 * Copyright (c) 2026 sohnkee and dhltat.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file celu_fp32_ladder_tiling.cpp
 * \brief CeluFp32Ladder tiling implementation.
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "error_util.h"
#include "../op_kernel/celu_fp32_ladder_tiling_data.h"
#include "../op_kernel/celu_fp32_ladder_tiling_key.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace optiling {
namespace {
constexpr size_t MAX_INPUT_RANK = 8;
constexpr int64_t ELEMENT_BYTES = sizeof(float);
constexpr int64_t DMA_BLOCK_BYTES = 32;
constexpr int64_t BLOCK_ELEMENTS = DMA_BLOCK_BYTES / ELEMENT_BYTES;
// The ratio buffer is shared across iterations and is not ping-ponged.
constexpr int64_t UB_RESERVED_BYTES = 16 * 1024;
constexpr int64_t QUEUE_TENSOR_COUNT = 2;
constexpr int64_t SINGLE_TILE_BUFFERS = QUEUE_TENSOR_COUNT + 1;
constexpr int64_t DOUBLE_TILE_BUFFERS = 2 * QUEUE_TENSOR_COUNT + 1;
// Fill, compute and drain must cover at least three tiles to justify ping-pong.
constexpr int64_t PIPELINE_MIN_TILES = 3;

enum class ShapeStatus { OK, INVALID_RANK, NEGATIVE_DIMENSION, ELEMENT_OVERFLOW, BYTE_OVERFLOW };

static ShapeStatus CheckedElementCount(const gert::Shape& shape, int64_t& count)
{
    if (shape.GetDimNum() > MAX_INPUT_RANK) {
        return ShapeStatus::INVALID_RANK;
    }
    bool empty = false;
    for (size_t axis = 0; axis < shape.GetDimNum(); ++axis) {
        if (shape.GetDim(axis) < 0) {
            return ShapeStatus::NEGATIVE_DIMENSION;
        }
        empty = empty || shape.GetDim(axis) == 0;
    }
    count = empty ? 0 : 1;
    if (empty) {
        return ShapeStatus::OK;
    }
    for (size_t axis = 0; axis < shape.GetDimNum(); ++axis) {
        const int64_t dimension = shape.GetDim(axis);
        if (dimension > std::numeric_limits<int64_t>::max() / count) {
            return ShapeStatus::ELEMENT_OVERFLOW;
        }
        count *= dimension;
    }
    return count > std::numeric_limits<int64_t>::max() / ELEMENT_BYTES ? ShapeStatus::BYTE_OVERFLOW : ShapeStatus::OK;
}

static int64_t CeilQuotient(int64_t value, int64_t divisor) { return value / divisor + (value % divisor != 0); }

static int64_t AlignDownElements(int64_t elements) { return elements / BLOCK_ELEMENTS * BLOCK_ELEMENTS; }

static bool MakeResourcePlan(int64_t count, uint64_t ubBytes, uint32_t availableCores, CeluFp32LadderTilingData& data,
                             bool& doubleBuffer)
{
    if (count < 0 || count > std::numeric_limits<int64_t>::max() / ELEMENT_BYTES || availableCores == 0 ||
        ubBytes > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
        ubBytes < static_cast<uint64_t>(UB_RESERVED_BYTES + SINGLE_TILE_BUFFERS * DMA_BLOCK_BYTES)) {
        return false;
    }
    const int64_t availableBytes = static_cast<int64_t>(ubBytes) - UB_RESERVED_BYTES;
    // Each DMA byte count and vector element count fits its uint32 API field.
    const int64_t apiTileLimit = AlignDownElements(std::numeric_limits<uint32_t>::max() / ELEMENT_BYTES);
    const int64_t singleTile = std::min(AlignDownElements(availableBytes / (SINGLE_TILE_BUFFERS * ELEMENT_BYTES)),
                                        apiTileLimit);
    const int64_t doubleTile = std::min(AlignDownElements(availableBytes / (DOUBLE_TILE_BUFFERS * ELEMENT_BYTES)),
                                        apiTileLimit);
    if (singleTile < BLOCK_ELEMENTS) {
        return false;
    }
    data = {};
    data.totalNum = count;
    const int64_t desiredCores = count == 0 ? 1 : CeilQuotient(count, singleTile);
    const int64_t coreLimit = std::min<int64_t>(availableCores, std::max<int64_t>(desiredCores, 1));
    data.blockFactor = count == 0 ? 0 : CeilQuotient(CeilQuotient(count, coreLimit), BLOCK_ELEMENTS) * BLOCK_ELEMENTS;
    // Recompute the launch count after alignment so no empty worker is launched.
    data.blockDim = count == 0 ? 1 : CeilQuotient(count, data.blockFactor);
    doubleBuffer = doubleTile > 0 && data.blockFactor / doubleTile >= PIPELINE_MIN_TILES;
    const int64_t tileCapacity = doubleBuffer ? doubleTile : singleTile;
    data.ubFactor = count == 0 ? BLOCK_ELEMENTS : std::min(tileCapacity, data.blockFactor);
    data.reserved = doubleBuffer ? CELUFP32LADDER_RESERVED_PIPELINE_FLAG : 0;
    // The generic contiguous ownership path does not use balanced-tile fields.
    data.baseTileNum = 0;
    data.extraTileNum = 0;
    return true;
}

static std::string DescribeShape(const gert::Shape& shape)
{
    std::string result = "[";
    for (size_t axis = 0; axis < shape.GetDimNum(); ++axis) {
        result += (axis == 0 ? "" : ",") + std::to_string(shape.GetDim(axis));
    }
    return result + "]";
}

static ge::graphStatus ExecutionFailure(gert::TilingContext* context, const char* reason)
{
    OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "%s", reason);
    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                              (std::vector<const char*>{context->GetNodeName(), reason}));
    return ge::GRAPH_FAILED;
}
} // namespace

static ge::graphStatus CeluFp32LadderTilingFunc(gert::TilingContext* context)
{
    const auto* storage = context->GetInputShape(0);
    OP_CHECK_NULL_EXEC_FAILURE(context, storage, "x shape is null");
    const auto* descriptor = context->GetInputDesc(0);
    OP_CHECK_NULL_EXEC_FAILURE(context, descriptor, "x descriptor is null");
    OP_CHECK_IF(descriptor->GetDataType() != ge::DT_FLOAT,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "x.dtype",
                                                      std::to_string(static_cast<int>(descriptor->GetDataType())),
                                                      "must be float32, matching registration"),
                return ge::GRAPH_FAILED);
    const auto& shape = storage->GetStorageShape();
    int64_t count = 0;
    const ShapeStatus shapeStatus = CheckedElementCount(shape, count);
    OP_CHECK_IF(shapeStatus == ShapeStatus::INVALID_RANK,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x", std::to_string(shape.GetDimNum()),
                                                         "rank must be in [0, 8]"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(shapeStatus != ShapeStatus::OK,
                OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                    context->GetNodeName(), "x", DescribeShape(shape),
                    "dimensions must be nonnegative; element product and float32 byte count must fit int64"),
                return ge::GRAPH_FAILED);
    float alpha = 1.0f;
    if (const auto* attrs = context->GetAttrs()) {
        if (const auto* value = attrs->GetFloat(0)) {
            alpha = *value;
        }
    }
    OP_CHECK_IF(!std::isfinite(alpha) || alpha <= 0.0f,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "alpha", std::to_string(alpha),
                                                      "must be finite and greater than zero"),
                return ge::GRAPH_FAILED);

    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_EXEC_FAILURE(context, platformInfo, "platform information is null");
    platform_ascendc::PlatformAscendC platform(platformInfo);
    uint32_t coreCount = platform.GetCoreNumAiv();
    if (coreCount == 0) {
        coreCount = platform.GetCoreNumAic();
    }
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    auto* data = context->GetTilingData<CeluFp32LadderTilingData>();
    OP_CHECK_NULL_EXEC_FAILURE(context, data, "tiling data is null");
    bool doubleBuffer = false;
    if (!MakeResourcePlan(count, ubBytes, coreCount, *data, doubleBuffer)) {
        return ExecutionFailure(context,
                                "invalid core/UB metadata or insufficient space for aligned input/output queues");
    }
    data->alpha = alpha;
    auto* raw = context->GetRawTilingData();
    OP_CHECK_NULL_EXEC_FAILURE(context, raw, "raw tiling data is null");
    raw->SetDataSize(sizeof(CeluFp32LadderTilingData));
    auto* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_EXEC_FAILURE(context, workspace, "workspace size storage is null");
    workspace[0] = 0;
    context->SetBlockDim(static_cast<uint32_t>(data->blockDim));
    context->SetTilingKey(doubleBuffer ? GET_TPL_TILING_KEY(CELUFP32LADDER_TPL_DOUBLE_BUFFER) :
                                         GET_TPL_TILING_KEY(CELUFP32LADDER_TPL_SINGLE_BUFFER));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForCeluFp32Ladder([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}
struct CeluFp32LadderCompileInfo {};
IMPL_OP_OPTILING(CeluFp32Ladder)
    .Tiling(CeluFp32LadderTilingFunc)
    .TilingParse<CeluFp32LadderCompileInfo>(TilingParseForCeluFp32Ladder);
} // namespace optiling
