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
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 * Authors (accounts):
 * - Shi Xiangyang <@shi-xiangyang225>
 * - Su Tonghua <@sutonghua>
 */

/*!
 * \file relu_grad_v3_tiling.cpp
 * \brief Tiling strategy implementation for ReluGradV3 supporting multi-core splitting and multiple data types
 */

#include "log/log.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../op_kernel/relu_grad_v3_tiling_data.h"
#include "../op_kernel/relu_grad_v3_tiling_key.h"
#include <algorithm>
#include <array>
#include <limits>
#include <set>
#include <string>

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t BLOCK_SIZE = 256; // Required by vector API alignment
constexpr uint32_t CORE_ALIGN_BYTES = BLOCK_SIZE;
// Select mode requires reserving 8 KiB of temporary UB space
constexpr uint32_t SELECT_RESERVED_UB = 8 * 1024;
constexpr size_t MAX_BROADCAST_DIMS = 8U;

static const gert::Shape g_vec_1_shape = {1};

struct ReluGradV3CompileInfo {};

static const char* GetOpName(const gert::TilingContext* context)
{
    return (context != nullptr && context->GetNodeName() != nullptr) ? context->GetNodeName() : "ReluGradV3";
}

inline const gert::Shape& EnsureNotScalar(const gert::Shape& in_shape)
{
    if (in_shape.IsScalar()) {
        return g_vec_1_shape;
    }
    return in_shape;
}

static bool SafeMulU64(uint64_t a, uint64_t b, uint64_t& out)
{
    if (a != 0U && b > (std::numeric_limits<uint64_t>::max() / a)) {
        return false;
    }
    out = a * b;
    return true;
}

static int64_t SafeCeilDivI64(int64_t a, int64_t b) { return ((a - 1) / b) + 1; }

static int64_t GetTypeSize(ge::DataType dtype)
{
    if (dtype == ge::DT_INT8 || dtype == ge::DT_UINT8) {
        return 1;
    }
    if (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) {
        return 2;
    }
    return 4;
}

static bool UsesSelectReserve(ge::DataType dataType, bool broadcastMode)
{
    if (dataType == ge::DT_FLOAT || dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16) {
        return true;
    }
    return broadcastMode && (dataType == ge::DT_INT8 || dataType == ge::DT_UINT8);
}

static int64_t GetBytesPerElement(ge::DataType dataType, int64_t typeSize, bool broadcastMode)
{
    // TQue storage is double buffered; selectors and cast temporaries are not.
    if (broadcastMode) {
        // ReluGradV3Broadcast allocates up to 3 double-buffered TQue (x, y, z)
        // plus per-dtype single-buffered VECCALC temporaries.
        int64_t bytesPerElement = BUFFER_NUM * 3 * typeSize;
        if (dataType == ge::DT_FLOAT || dataType == ge::DT_FLOAT16) {
            bytesPerElement += static_cast<int64_t>(sizeof(uint8_t));
        } else if (dataType == ge::DT_BF16) {
            bytesPerElement += static_cast<int64_t>(sizeof(uint8_t) + sizeof(float));
        } else if (dataType == ge::DT_INT8 || dataType == ge::DT_UINT8) {
            bytesPerElement += static_cast<int64_t>(sizeof(uint8_t) + sizeof(uint16_t));
        }
        return bytesPerElement;
    }

    int64_t bytesPerElement = BUFFER_NUM * 2 * typeSize;
    if (dataType == ge::DT_INT32) {
        bytesPerElement = BUFFER_NUM * 3 * typeSize;
    } else if (dataType == ge::DT_FLOAT) {
        bytesPerElement += static_cast<int64_t>(sizeof(uint8_t));
    } else if (dataType == ge::DT_FLOAT16) {
        bytesPerElement = BUFFER_NUM * 3 * typeSize + static_cast<int64_t>(sizeof(uint8_t));
    } else if (dataType == ge::DT_BF16) {
        bytesPerElement += static_cast<int64_t>(sizeof(uint8_t) + 3 * sizeof(float));
    } else if (dataType == ge::DT_INT8 || dataType == ge::DT_UINT8) {
        bytesPerElement += static_cast<int64_t>(2 * sizeof(uint16_t));
    }
    return bytesPerElement;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);

    coreNum = ascendcPlatform.GetCoreNum();
    OP_CHECK_IF(
        coreNum <= 0 || coreNum > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
        OP_LOGE(context, "coreNum=%lld is invalid, expected in (0, UINT32_MAX]", static_cast<long long>(coreNum)),
        return ge::GRAPH_FAILED);

    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(
        ubSize == 0,
        OP_LOGE(context, "ubSize=%llu is invalid, must be greater than 0", static_cast<unsigned long long>(ubSize)),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static bool GetShapeSizeChecked(const std::array<uint64_t, 8>& shape, size_t dimNum, uint64_t& sizeOut)
{
    uint64_t size = 1U;
    for (size_t i = 0U; i < dimNum; ++i) {
        if (!SafeMulU64(size, shape[i], size)) {
            return false;
        }
    }
    sizeOut = size;
    return true;
}

static ge::graphStatus BuildBroadcastInfo(gert::TilingContext* context, const gert::Shape& xShape,
                                          const gert::Shape& yShape, std::array<uint64_t, 8>& outShape,
                                          std::array<uint64_t, 8>& xStrides, std::array<uint64_t, 8>& yStrides,
                                          uint64_t& dimNum, uint64_t& xElementNum, uint64_t& yElementNum,
                                          uint64_t& outElementNum, bool& broadcastMode)
{
    const char* opName = GetOpName(context);
    const size_t xDimNum = xShape.IsScalar() ? 1U : xShape.GetDimNum();
    const size_t yDimNum = yShape.IsScalar() ? 1U : yShape.GetDimNum();
    OP_CHECK_IF(xDimNum == 0U || xDimNum > MAX_BROADCAST_DIMS,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(opName, "x", std::to_string(xDimNum).c_str(),
                                                         "the rank of x must be in [1, 8]"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(yDimNum == 0U || yDimNum > MAX_BROADCAST_DIMS,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(opName, "y", std::to_string(yDimNum).c_str(),
                                                         "the rank of y must be in [1, 8]"),
                return ge::GRAPH_FAILED);
    const size_t outDimNum = std::max(xDimNum, yDimNum);

    std::array<uint64_t, 8> xAlignedShape = {1, 1, 1, 1, 1, 1, 1, 1};
    std::array<uint64_t, 8> yAlignedShape = {1, 1, 1, 1, 1, 1, 1, 1};
    outShape = {1, 1, 1, 1, 1, 1, 1, 1};
    xStrides = {0, 0, 0, 0, 0, 0, 0, 0};
    yStrides = {0, 0, 0, 0, 0, 0, 0, 0};

    for (size_t i = 0U; i < outDimNum; ++i) {
        int64_t rawXDim = 1;
        int64_t rawYDim = 1;
        if (i >= outDimNum - xDimNum) {
            rawXDim = xShape.IsScalar() ? 1 : xShape.GetDim(i - (outDimNum - xDimNum));
        }
        if (i >= outDimNum - yDimNum) {
            rawYDim = yShape.IsScalar() ? 1 : yShape.GetDim(i - (outDimNum - yDimNum));
        }
        OP_CHECK_IF(
            rawXDim <= 0,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                opName, "x", Ops::Base::ToString(xShape).c_str(),
                ("dimension " + std::to_string(i) + " of x must be positive, got " + std::to_string(rawXDim)).c_str()),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            rawYDim <= 0,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                opName, "y", Ops::Base::ToString(yShape).c_str(),
                ("dimension " + std::to_string(i) + " of y must be positive, got " + std::to_string(rawYDim)).c_str()),
            return ge::GRAPH_FAILED);
        const uint64_t xDim = static_cast<uint64_t>(rawXDim);
        const uint64_t yDim = static_cast<uint64_t>(rawYDim);
        OP_CHECK_IF(xDim != yDim && xDim != 1U && yDim != 1U,
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        opName, "x, y", (Ops::Base::ToString(xShape) + ", " + Ops::Base::ToString(yShape)).c_str(),
                        ("shapes of x and y are not broadcastable at dim " + std::to_string(i) +
                         ": xDim=" + std::to_string(xDim) + ", yDim=" + std::to_string(yDim))
                            .c_str()),
                    return ge::GRAPH_FAILED);
        xAlignedShape[i] = xDim;
        yAlignedShape[i] = yDim;
        outShape[i] = std::max(xDim, yDim);
    }

    uint64_t xStride = 1U;
    uint64_t yStride = 1U;
    for (int64_t i = static_cast<int64_t>(outDimNum) - 1; i >= 0; --i) {
        xStrides[i] = (xAlignedShape[i] == 1U && outShape[i] != 1U) ? 0U : xStride;
        yStrides[i] = (yAlignedShape[i] == 1U && outShape[i] != 1U) ? 0U : yStride;
        OP_CHECK_IF(!SafeMulU64(xStride, xAlignedShape[i], xStride),
                    OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(opName, "x", Ops::Base::ToString(xShape).c_str(),
                                                              "stride multiplication of x overflows uint64"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(!SafeMulU64(yStride, yAlignedShape[i], yStride),
                    OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(opName, "y", Ops::Base::ToString(yShape).c_str(),
                                                              "stride multiplication of y overflows uint64"),
                    return ge::GRAPH_FAILED);
    }

    OP_CHECK_IF(!GetShapeSizeChecked(xAlignedShape, outDimNum, xElementNum),
                OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(opName, "x", Ops::Base::ToString(xShape).c_str(),
                                                          "element count of x overflows uint64"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!GetShapeSizeChecked(yAlignedShape, outDimNum, yElementNum),
                OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(opName, "y", Ops::Base::ToString(yShape).c_str(),
                                                          "element count of y overflows uint64"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!GetShapeSizeChecked(outShape, outDimNum, outElementNum),
                OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON(
                    opName, "x, y", (Ops::Base::ToString(xShape) + ", " + Ops::Base::ToString(yShape)).c_str(),
                    "broadcast output element count overflows uint64"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(outElementNum == 0U || outElementNum > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(opName, "z", std::to_string(outElementNum).c_str(),
                                                          "broadcast output element count must be in [1, INT64_MAX]"),
                return ge::GRAPH_FAILED);

    dimNum = static_cast<uint64_t>(outDimNum);
    broadcastMode = (xElementNum != outElementNum) || (yElementNum != outElementNum);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ValidateOutputShape(gert::TilingContext* context, const gert::Shape& outShapeZ,
                                           const std::array<uint64_t, 8>& expectedOutShape, uint64_t dimNum)
{
    const char* opName = GetOpName(context);
    const size_t zDimNum = outShapeZ.IsScalar() ? 1U : outShapeZ.GetDimNum();
    OP_CHECK_IF(zDimNum != static_cast<size_t>(dimNum),
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    opName, "z", std::to_string(zDimNum).c_str(),
                    ("output rank must match broadcast rank " + std::to_string(dimNum)).c_str()),
                return ge::GRAPH_FAILED);
    for (size_t i = 0U; i < zDimNum; ++i) {
        const int64_t rawZDim = outShapeZ.IsScalar() ? 1 : outShapeZ.GetDim(i);
        OP_CHECK_IF(rawZDim <= 0 || static_cast<uint64_t>(rawZDim) != expectedOutShape[i],
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        opName, "z", Ops::Base::ToString(outShapeZ).c_str(),
                        ("dimension " + std::to_string(i) + " of z is " + std::to_string(rawZDim) + ", expected " +
                         std::to_string(expectedOutShape[i]))
                            .c_str()),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t& totalIdx, ge::DataType& dataType,
                                  std::array<uint64_t, 8>& outShape, std::array<uint64_t, 8>& xStrides,
                                  std::array<uint64_t, 8>& yStrides, uint64_t& dimNum, uint64_t& xElementNum,
                                  uint64_t& yElementNum, bool& broadcastMode)
{
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    auto inputShapeX = EnsureNotScalar(inputX->GetStorageShape());

    auto inputY = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputY);
    auto inputShapeY = EnsureNotScalar(inputY->GetStorageShape());

    auto outZ = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outZ);
    auto outputShapeZ = EnsureNotScalar(outZ->GetStorageShape());

    uint64_t outElementNum = 0U;
    OP_CHECK_IF(
        BuildBroadcastInfo(context, inputShapeX, inputShapeY, outShape, xStrides, yStrides, dimNum, xElementNum,
                           yElementNum, outElementNum, broadcastMode) != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(context, "BuildBroadcastInfo failed for xShape=%s, yShape=%s",
                               Ops::Base::ToString(inputShapeX).c_str(), Ops::Base::ToString(inputShapeY).c_str()),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        ValidateOutputShape(context, outputShapeZ, outShape, dimNum) != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(context, "ValidateOutputShape failed for zShape=%s, expectedDimNum=%llu",
                               Ops::Base::ToString(outputShapeZ).c_str(), static_cast<unsigned long long>(dimNum)),
        return ge::GRAPH_FAILED);
    totalIdx = static_cast<int64_t>(outElementNum);

    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16,
                                                   ge::DT_INT32, ge::DT_UINT8,   ge::DT_INT8};
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    auto inputYDesc = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputYDesc);
    auto outputDesc = context->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputDesc);
    dataType = inputDesc->GetDataType();

    const char* opName = GetOpName(context);
    if (supportedDtype.count(dataType) == 0) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            opName, "x", Ops::Base::ToString(dataType).c_str(),
            "supported dtypes are DT_FLOAT, DT_FLOAT16, DT_BF16, DT_INT32, DT_UINT8 and DT_INT8");
        return ge::GRAPH_FAILED;
    }
    if (inputYDesc->GetDataType() != dataType || outputDesc->GetDataType() != dataType) {
        const std::string actualDtypes = Ops::Base::ToString(dataType) + ", " +
                                         Ops::Base::ToString(inputYDesc->GetDataType()) + ", " +
                                         Ops::Base::ToString(outputDesc->GetDataType());
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(opName, "x, y, z", actualDtypes.c_str(),
                                               "dtypes of x, y and z must be the same");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ReluGradV3TilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        OP_LOGE("ReluGradV3", "TilingContext is nullptr");
        return ge::GRAPH_FAILED;
    }

    uint64_t ubSize = 0U;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context, "GetPlatformInfo failed, ubSize=%llu, coreNum=%lld",
                                       static_cast<unsigned long long>(ubSize), static_cast<long long>(coreNum)),
                return ge::GRAPH_FAILED);

    int64_t totalIdx = 0;
    ge::DataType dataType = ge::DT_UNDEFINED;
    std::array<uint64_t, 8> outShape = {0};
    std::array<uint64_t, 8> xStrides = {0};
    std::array<uint64_t, 8> yStrides = {0};
    uint64_t dimNum = 0;
    uint64_t xElementNum = 0;
    uint64_t yElementNum = 0;
    bool broadcastMode = false;

    OP_CHECK_IF(GetShapeAttrsInfo(context, totalIdx, dataType, outShape, xStrides, yStrides, dimNum, xElementNum,
                                  yElementNum, broadcastMode) != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context, "GetShapeAttrsInfo failed, dimNum=%llu, broadcastMode=%d",
                                       static_cast<unsigned long long>(dimNum), static_cast<int>(broadcastMode)),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context, "GetWorkspaceSize failed, wsSysSize=%u", WS_SYS_SIZE),
                return ge::GRAPH_FAILED);

    ReluGradV3TilingData* tiling = context->GetTilingData<ReluGradV3TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    OP_CHECK_IF(memset_s(tiling, sizeof(ReluGradV3TilingData), 0, sizeof(ReluGradV3TilingData)) != EOK,
                OP_LOGE(context, "memset_s tiling data failed, size=%zu", sizeof(ReluGradV3TilingData)),
                return ge::GRAPH_FAILED);

    // Total element count
    int64_t totalLength = totalIdx;
    tiling->totalLength = static_cast<uint64_t>(totalLength);

    // Get element byte size by data type
    int64_t typeSize = GetTypeSize(dataType);
    OP_CHECK_IF(typeSize <= 0,
                OP_LOGE(context, "Unsupported dtype=%s, typeSize=%lld", Ops::Base::ToString(dataType).c_str(),
                        static_cast<long long>(typeSize)),
                return ge::GRAPH_FAILED);

    const bool needSelectReserve = UsesSelectReserve(dataType, broadcastMode);
    if (needSelectReserve) {
        OP_CHECK_IF(ubSize <= SELECT_RESERVED_UB,
                    OP_LOGE(context, "UB is too small for Select reserve, ubSize=%llu, reserved=%u",
                            static_cast<unsigned long long>(ubSize), SELECT_RESERVED_UB),
                    return ge::GRAPH_FAILED);
    }
    // Keep 8 KiB headroom on normal UB sizes while ensuring non-Select integer paths
    // remain monotonically non-decreasing across the (8 KiB, 16 KiB] boundary.
    const uint64_t availableUbU64 = needSelectReserve ?
                                        (ubSize - SELECT_RESERVED_UB) :
                                        ((ubSize > SELECT_RESERVED_UB) ?
                                             std::max<uint64_t>(SELECT_RESERVED_UB, ubSize - SELECT_RESERVED_UB) :
                                             ubSize);
    OP_CHECK_IF(availableUbU64 > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                OP_LOGE(context, "UB size out of int64 range, ubSize=%llu, availableUb=%llu",
                        static_cast<unsigned long long>(ubSize), static_cast<unsigned long long>(availableUbU64)),
                return ge::GRAPH_FAILED);
    int64_t availableUbSize = static_cast<int64_t>(availableUbU64);
    int64_t bytesPerElement = GetBytesPerElement(dataType, typeSize, broadcastMode);
    int64_t tileAlignElements = BLOCK_SIZE / typeSize;
    int64_t ubPartDataNum = (availableUbSize / bytesPerElement / tileAlignElements) * tileAlignElements;
    OP_CHECK_IF(ubPartDataNum <= 0,
                OP_LOGE(context,
                        "UB is too small, availableUbSize=%lld, bytesPerElement=%lld, tileAlignElements=%lld, "
                        "ubPartDataNum=%lld",
                        static_cast<long long>(availableUbSize), static_cast<long long>(bytesPerElement),
                        static_cast<long long>(tileAlignElements), static_cast<long long>(ubPartDataNum)),
                return ge::GRAPH_FAILED);
    tiling->ubPartDataNum = static_cast<uint64_t>(ubPartDataNum);

    // Keep every inter-core GM boundary aligned to the vector block size. The
    // final core owns the only unaligned tail, so rounded DataCopy blocks from
    // one core cannot overwrite data produced by the next core.
    int64_t maxUsefulCores = SafeCeilDivI64(totalLength, ubPartDataNum);
    int64_t usedCoreNum = std::min(coreNum, maxUsefulCores);
    int64_t coreAlignElements = CORE_ALIGN_BYTES / typeSize;
    int64_t averageCoreDataNum = SafeCeilDivI64(totalLength, usedCoreNum);
    int64_t alignedCoreBlocks = SafeCeilDivI64(averageCoreDataNum, coreAlignElements);
    OP_CHECK_IF(alignedCoreBlocks > (std::numeric_limits<int64_t>::max() / coreAlignElements),
                OP_LOGE(context, "aligned core data count overflow, alignedCoreBlocks=%lld, coreAlignElements=%lld",
                        static_cast<long long>(alignedCoreBlocks), static_cast<long long>(coreAlignElements)),
                return ge::GRAPH_FAILED);
    int64_t alignedCoreDataNum = alignedCoreBlocks * coreAlignElements;
    usedCoreNum = SafeCeilDivI64(totalLength, alignedCoreDataNum);
    int64_t bigCoreDataNum = alignedCoreDataNum;
    int64_t smallCoreDataNum = totalLength - (usedCoreNum - 1) * alignedCoreDataNum;
    int64_t tailBlockNum = usedCoreNum - 1;
    if (smallCoreDataNum == bigCoreDataNum) {
        tailBlockNum = 0;
    }
    if (usedCoreNum == 1) {
        bigCoreDataNum = 0;
        tailBlockNum = 0;
    }

    tiling->bigCoreDataNum = static_cast<uint64_t>(bigCoreDataNum);
    tiling->smallCoreDataNum = static_cast<uint64_t>(smallCoreDataNum);
    tiling->tailBlockNum = static_cast<uint64_t>(tailBlockNum);
    tiling->broadcastMode = broadcastMode ? 1U : 0U;
    tiling->dimNum = dimNum;
    tiling->xElementNum = xElementNum;
    tiling->yElementNum = yElementNum;
    for (size_t i = 0; i < 8; ++i) {
        tiling->outShape[i] = outShape[i];
        tiling->xStrides[i] = xStrides[i];
        tiling->yStrides[i] = yStrides[i];
    }

    // Compute loop counts and tail element counts
    tiling->bigCoreLoopNum = (bigCoreDataNum > 0) ?
                                 static_cast<uint64_t>(SafeCeilDivI64(bigCoreDataNum, ubPartDataNum)) :
                                 0U;
    tiling->bigCoreTailDataNum = (bigCoreDataNum > 0) ?
                                     static_cast<uint64_t>(bigCoreDataNum -
                                                           (static_cast<int64_t>(tiling->bigCoreLoopNum) - 1) *
                                                               ubPartDataNum) :
                                     0U;
    tiling->smallCoreLoopNum = static_cast<uint64_t>(SafeCeilDivI64(smallCoreDataNum, ubPartDataNum));
    tiling->smallCoreTailDataNum = static_cast<uint64_t>(
        smallCoreDataNum - (static_cast<int64_t>(tiling->smallCoreLoopNum) - 1) * ubPartDataNum);

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
    uint64_t tilingKeyMode = static_cast<uint64_t>(broadcastMode ? RELU_GRAD_V3_TPL_SCH_MODE_BROADCAST :
                                                                   RELU_GRAD_V3_TPL_SCH_MODE_NORMAL);
    context->SetTilingKey(GET_TPL_TILING_KEY(tilingKeyMode));

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForReluGradV3([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ReluGradV3).Tiling(ReluGradV3TilingFunc).TilingParse<ReluGradV3CompileInfo>(TilingParseForReluGradV3);
} // namespace optiling
