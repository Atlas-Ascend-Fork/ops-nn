/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cstdint>
#include <string>

#include "error_util.h"
#include "graph/utils/type_utils.h"
#include "matmul/gemm_symm/op_kernel/arch35/gemm_symm_tiling_data.h"
#include "matmul/gemm_symm/op_kernel/arch35/gemm_symm_tiling_key.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr uint32_t kIndexA = 0;
constexpr uint32_t kIndexB = 1;
constexpr uint32_t kIndexC = 2;
constexpr uint32_t kAttrAlpha = 0;
constexpr uint32_t kAttrBeta = 1;
constexpr uint32_t kAttrTransA = 2;
constexpr uint32_t kAttrTransB = 3;
constexpr uint32_t kAttrSymmType = 4;
constexpr uint32_t kAttrImplMode = 5;
constexpr uint32_t kTileStep = 64;
constexpr uint32_t kRowAlignment = 16;
constexpr uint32_t kShortKTileStep = 2 * kRowAlignment;
constexpr uint32_t kNarrowTile = 3 * kRowAlignment;
constexpr uint32_t kMinReductionForNarrowTile = 1024;
constexpr uint32_t kInputCopyWeight = 32;
constexpr uint32_t kOutputWeight = 128;
constexpr uint32_t kTaskOverhead = 500000;
constexpr int64_t kCubeMathFp32Add = 4;
constexpr size_t kRank2 = 2;
constexpr size_t kRank3 = 3;
const char* kSymmTypeFull = "full";

int64_t DimM(const gert::Shape& shape, bool transposed)
{
    const size_t rank = shape.GetDimNum();
    return transposed ? shape.GetDim(rank - 1) : shape.GetDim(rank - 2);
}

int64_t DimK(const gert::Shape& shape, bool transposed)
{
    const size_t rank = shape.GetDimNum();
    return transposed ? shape.GetDim(rank - 2) : shape.GetDim(rank - 1);
}

uint64_t CeilDiv(uint64_t value, uint32_t divisor) { return (value + divisor - 1) / divisor; }

uint64_t TriangleTasks(uint64_t tiles) { return tiles * (tiles + 1) / 2; }

double EstimateTaskCost(uint32_t rows, uint32_t cols, uint32_t k)
{
    // Approximate the Cube work, GM-to-L1 copies, epilogue, and per-task synchronization.
    return static_cast<double>(rows) * cols * (static_cast<double>(k) + kOutputWeight) +
           static_cast<double>(rows + cols) * k * kInputCopyWeight + kTaskOverhead;
}

double EstimateTileCost(uint32_t m, uint32_t k, uint32_t batch, uint32_t tile, uint32_t coreNum, bool refineTiles)
{
    const uint64_t tiles = CeilDiv(m, tile);
    const uint64_t tasks = TriangleTasks(tiles) * batch;
    const uint64_t waves = tasks / coreNum;
    const uint32_t tailTasks = tasks % coreNum;
    const uint64_t alignedM = CeilDiv(m, kRowAlignment) * kRowAlignment;
    const uint32_t width = std::min<uint64_t>(tile, alignedM);
    double cost = waves * EstimateTaskCost(width, width, k);
    if (tailTasks > 0) {
        uint32_t parts = 1;
        if (batch == 1 && waves > 0) {
            // The scheduler splits only the last wave of a single batch. The bottom-right tile bounds the split.
            const uint32_t edgeRows = m - (tiles - 1) * tile;
            parts = std::min(coreNum / tailTasks, std::max(1U, edgeRows / kRowAlignment));
        }
        const uint32_t tailRows = CeilDiv(width / kRowAlignment, parts) * kRowAlignment;
        cost += EstimateTaskCost(tailRows, width, k);
    }
    if (refineTiles) {
        // Across the triangle, each row group is read tiles + 1 times in total
        // across A and B. Account for aggregate copy pressure in addition to the longest core path.
        const double inputRows = static_cast<double>(tiles + 1) * alignedM * batch;
        cost += inputRows * k * kInputCopyWeight / coreNum;
    }
    return cost;
}

uint32_t SelectTile(uint32_t m, uint32_t k, uint32_t batch, uint32_t maxTile, uint32_t coreNum, bool refineTiles)
{
    // Small K leaves less work to amortize per-task overhead, particularly for
    // a single batch with split tail tiles. Refine the grid when there are multiple
    // batches to schedule or the reduction spans four 256-wide L1 windows.
    const bool longReduction = k >= kMinReductionForNarrowTile;
    uint32_t step = kTileStep;
    if (refineTiles && (longReduction || batch > 1)) {
        step = longReduction ? kRowAlignment : kShortKTileStep;
    }
    uint32_t tile = refineTiles && longReduction ? kNarrowTile : kTileStep;
    double bestCost = EstimateTileCost(m, k, batch, tile, coreNum, refineTiles);
    for (uint32_t candidate = tile + step; candidate <= maxTile && candidate - step < m; candidate += step) {
        const double cost = EstimateTileCost(m, k, batch, candidate, coreNum, refineTiles);
        if (cost < bestCost) {
            tile = candidate;
            bestCost = cost;
        }
    }
    return tile;
}
} // namespace

namespace optiling {
namespace gemm_symm {

static ge::graphStatus GemmSymmDoTiling(gert::TilingContext* context)
{
    if (context == nullptr || context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    if (platform.GetSocVersion() != platform_ascendc::SocVersion::ASCEND950) {
        OP_LOGE(context->GetNodeName(), "GemmSymm only supports Ascend950");
        return ge::GRAPH_FAILED;
    }
    const auto* aShape = context->GetInputShape(kIndexA);
    const auto* bShape = context->GetInputShape(kIndexB);
    const auto* cShape = context->GetInputShape(kIndexC);
    const auto* aDesc = context->GetInputDesc(kIndexA);
    const auto* bDesc = context->GetInputDesc(kIndexB);
    const auto* yDesc = context->GetOutputDesc(0);
    const auto* attrs = context->GetAttrs();
    if (aShape == nullptr || bShape == nullptr || aDesc == nullptr || bDesc == nullptr || attrs == nullptr) {
        OP_LOGE(context->GetNodeName(), "a, b or attrs is null");
        return ge::GRAPH_FAILED;
    }
    const ge::DataType dtype = aDesc->GetDataType();
    if ((dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16) || bDesc->GetDataType() != dtype ||
        (yDesc != nullptr && yDesc->GetDataType() != dtype)) {
        OP_LOGE(context->GetNodeName(),
                "GemmSymm supports float16 and bfloat16, and a, b, y must match, got a %s, b %s, y %s",
                ge::TypeUtils::DataTypeToSerialString(dtype).c_str(),
                ge::TypeUtils::DataTypeToSerialString(bDesc->GetDataType()).c_str(),
                yDesc != nullptr ? ge::TypeUtils::DataTypeToSerialString(yDesc->GetDataType()).c_str() : "null");
        return ge::GRAPH_FAILED;
    }
    const auto* transAAttr = attrs->GetAttrPointer<bool>(kAttrTransA);
    const auto* transBAttr = attrs->GetAttrPointer<bool>(kAttrTransB);
    const auto* alphaAttr = attrs->GetAttrPointer<float>(kAttrAlpha);
    const auto* betaAttr = attrs->GetAttrPointer<float>(kAttrBeta);
    const auto* symmType = attrs->GetAttrPointer<char>(kAttrSymmType);
    const bool transA = transAAttr != nullptr && *transAAttr;
    const bool transB = transBAttr != nullptr && *transBAttr;
    const float alpha = alphaAttr != nullptr ? *alphaAttr : 1.0F;
    const float beta = betaAttr != nullptr ? *betaAttr : 1.0F;
    if (symmType != nullptr && std::string(symmType) != kSymmTypeFull) {
        OP_LOGE(context->GetNodeName(), "symm_type only supports full");
        return ge::GRAPH_FAILED;
    }
    const gert::Shape& a = aShape->GetStorageShape();
    const gert::Shape& b = bShape->GetStorageShape();
    if ((a.GetDimNum() != kRank2 && a.GetDimNum() != kRank3) || b.GetDimNum() != a.GetDimNum()) {
        OP_LOGE(context->GetNodeName(), "a and b must be rank 2 or 3, but got a rank %zu, b rank %zu", a.GetDimNum(),
                b.GetDimNum());
        return ge::GRAPH_FAILED;
    }
    const int64_t m = DimM(a, transA);
    const int64_t k = DimK(a, transA);
    const int64_t batch = a.GetDimNum() == kRank3 ? a.GetDim(0) : 1;
    if (m <= 0 || m > INT32_MAX || k < 0 || k > INT32_MAX || batch < 0 || batch > INT32_MAX) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context->GetNodeName(), "m, k, batch",
            "m=" + std::to_string(m) + ", k=" + std::to_string(k) + ", batch=" + std::to_string(batch),
            "m must be in [1, INT32_MAX], and k and batch must be in [0, INT32_MAX]");
        return ge::GRAPH_FAILED;
    }
    const int64_t bK = DimK(b, !transB);
    const int64_t bM = DimM(b, !transB);
    if (bK != k || bM != m || (a.GetDimNum() == kRank3 && b.GetDim(0) != batch)) {
        OP_LOGE(context->GetNodeName(), "b shape %s does not match a shape %s", Shape2String(b).c_str(),
                Shape2String(a).c_str());
        return ge::GRAPH_FAILED;
    }
    const bool hasC = cShape != nullptr;
    const auto* cDesc = context->GetInputDesc(kIndexC);
    if (hasC && (cDesc == nullptr || cDesc->GetDataType() != dtype)) {
        OP_LOGE(context->GetNodeName(), "c must use the same dtype as a, got a %s, c %s",
                ge::TypeUtils::DataTypeToSerialString(dtype).c_str(),
                cDesc != nullptr ? ge::TypeUtils::DataTypeToSerialString(cDesc->GetDataType()).c_str() : "null");
        return ge::GRAPH_FAILED;
    }
    if (beta != 0.0F && !hasC) {
        OP_LOGE(context->GetNodeName(), "c is required when beta is not 0");
        return ge::GRAPH_FAILED;
    }
    if (k == 0 && beta != 0.0F && !hasC) {
        OP_LOGE(context->GetNodeName(), "c is required when k is 0 and beta is not 0");
        return ge::GRAPH_FAILED;
    }
    const auto* yShape = context->GetOutputShape(0);
    if (yShape == nullptr) {
        OP_LOGE(context->GetNodeName(), "y is null");
        return ge::GRAPH_FAILED;
    }
    const gert::Shape& y = yShape->GetStorageShape();
    if (y.GetDimNum() != a.GetDimNum() || DimM(y, false) != m || DimK(y, false) != m ||
        (a.GetDimNum() == kRank3 && y.GetDim(0) != batch)) {
        OP_LOGE(context->GetNodeName(),
                "y must be [..., m, m] and match the batch of a, got y shape %s, m %ld, batch %ld",
                Shape2String(y).c_str(), m, batch);
        return ge::GRAPH_FAILED;
    }
    if (hasC) {
        const gert::Shape& c = cShape->GetStorageShape();
        if (c.GetDimNum() != a.GetDimNum() || DimM(c, false) != m || DimK(c, false) != m) {
            OP_LOGE(context->GetNodeName(), "c must be [..., m, m], but got c shape %s, m %ld", Shape2String(c).c_str(),
                    m);
            return ge::GRAPH_FAILED;
        }
        if (a.GetDimNum() == kRank3 && c.GetDim(0) != batch) {
            OP_LOGE(context->GetNodeName(), "c batch must match a, got a batch %ld, c batch %ld", batch, c.GetDim(0));
            return ge::GRAPH_FAILED;
        }
    }

    const auto* implMode = attrs->GetAttrPointer<int64_t>(kAttrImplMode);
    // High precision is only needed when beta * C is applied.
    const bool highPrec = implMode != nullptr && *implMode == kCubeMathFp32Add && hasC && beta != 0.0F;
    const uint32_t maxTile = highPrec ? GemmSymmConfig::kMaxTileHigh : GemmSymmConfig::kMaxTileLow;
    const uint32_t aicNum = std::max(1U, static_cast<uint32_t>(platform.GetCoreNumAic()));
    const bool refineTiles = dtype == ge::DT_BF16 && !highPrec && alpha == 1.0F && beta == 1.0F && k > 0;
    const uint32_t tile = SelectTile(static_cast<uint32_t>(m), alpha == 0.0F ? 0U : static_cast<uint32_t>(k), batch,
                                     maxTile, aicNum, refineTiles);
    const uint64_t tasks = TriangleTasks(CeilDiv(static_cast<uint32_t>(m), tile)) * batch;
    const uint32_t usedCoreNum = std::max<uint64_t>(1, std::min<uint64_t>(aicNum, tasks));
    OP_LOGI(context->GetNodeName(), "GemmSymm M=%ld K=%ld batch=%ld tile=%u usedCoreNum=%u", m, k, batch, tile,
            usedCoreNum);

    GemmSymmTilingData tiling{};
    tiling.m = static_cast<uint32_t>(m);
    tiling.k = static_cast<uint32_t>(k);
    tiling.batch = static_cast<uint32_t>(batch);
    tiling.usedCoreNum = usedCoreNum;
    tiling.tileSize = tile;
    tiling.transA = transA ? 1 : 0;
    tiling.transB = transB ? 1 : 0;
    tiling.hasC = hasC ? 1 : 0;
    tiling.alpha = alpha;
    tiling.beta = hasC ? beta : 0.0F;

    const size_t sizeTilingData = sizeof(GemmSymmTilingData);
    if (context->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->GetRawTilingData()->SetDataSize(sizeTilingData);
    auto* tilingPtr = static_cast<GemmSymmTilingData*>(context->GetRawTilingData()->GetData());
    *tilingPtr = tiling;
    context->SetBlockDim(usedCoreNum);
    context->SetTilingKey(GET_TPL_TILING_KEY(transA ? GEMM_SYMM_TRANS_TRUE : GEMM_SYMM_TRANS_FALSE,
                                             transB ? GEMM_SYMM_TRANS_TRUE : GEMM_SYMM_TRANS_FALSE,
                                             highPrec ? GEMM_SYMM_HIGH_PREC_TRUE : GEMM_SYMM_HIGH_PREC_FALSE));
    size_t* workspaces = context->GetWorkspaceSizes(1);
    if (workspaces == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = 0;
    return ge::GRAPH_SUCCESS;
}

} // namespace gemm_symm
} // namespace optiling

namespace optiling {
struct GemmSymmCompileInfo {};

static ge::graphStatus GemmSymmTilingFunc(gert::TilingContext* context) { return gemm_symm::GemmSymmDoTiling(context); }

static ge::graphStatus TilingParseForGemmSymm(gert::TilingParseContext* context)
{
    if (context == nullptr || context->GetCompiledInfo<GemmSymmCompileInfo>() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(GemmSymm).Tiling(GemmSymmTilingFunc).TilingParse<GemmSymmCompileInfo>(TilingParseForGemmSymm);
} // namespace optiling
