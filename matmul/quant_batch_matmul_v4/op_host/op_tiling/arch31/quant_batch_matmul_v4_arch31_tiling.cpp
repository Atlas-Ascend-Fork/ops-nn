/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_batch_matmul_v4_arch31_tiling.cpp
 * \brief KirinX90/Kirin9030 arch31 S8S4 tiling
 */

#include "quant_batch_matmul_v4_arch31_tiling.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>

#include "error_util.h"
#include "platform/platform_infos_def.h"
#include "tiling/platform/platform_ascendc.h"
#include "util/math_util.h"
#include "util/shape_util.h"

#include "../../../op_kernel/arch31/quant_batch_matmul_v4_tiling_data.h"
#include "../../../op_kernel/arch31/quant_batch_matmul_v4_arch31_constants.h"

namespace optiling {

namespace {
using namespace qbmm_arch31;

constexpr size_t IDX_X1 = 0;
constexpr size_t IDX_X2 = 1;
constexpr size_t IDX_BIAS = 2;
constexpr size_t IDX_X1_SCALE = 3;
constexpr size_t IDX_X2_SCALE = 4;
constexpr int32_t ATTR_IDX_TRANSPOSE_X1 = 2;
constexpr int32_t ATTR_IDX_GROUP_SIZE = 4;
constexpr int64_t GROUP_SIZE_MIN = 128;
constexpr int64_t GROUP_SIZE_MAX = 256;
constexpr int64_t K_FRACTAL_ALIGN = 64;
constexpr int64_t N_FRACTAL_ALIGN = 16;
constexpr int64_t TILE_M_PREFER = 64;
constexpr int64_t TILE_N_PREFER = 128;
constexpr int64_t TILE_M_MAX = 64;
constexpr int64_t TILE_N_MAX = 128;
constexpr int64_t BLOCK_DIM = 1;
constexpr uint32_t TILING_KEY_M1 = 1U;
constexpr uint32_t TILING_KEY_M64 = 2U;
constexpr uint32_t TILING_KEY_GENERAL = 0U;

struct PlatformCaps {
    int64_t ub;
    int64_t l1;
    int64_t l0a;
    int64_t l0b;
    int64_t l0c;
};

struct TileShape {
    int64_t tileM;
    int64_t tileN;
};

template <typename T>
bool IsNd(const T* desc)
{
    if (desc == nullptr) {
        return false;
    }
    const auto fmt = static_cast<ge::Format>(ge::GetPrimaryFormat(desc->GetStorageFormat()));
    return fmt == ge::FORMAT_ND || fmt == ge::FORMAT_NCHW;
}

template <typename T>
bool IsFractalZ(const T* desc)
{
    if (desc == nullptr) {
        return false;
    }
    const auto fmt = static_cast<ge::Format>(ge::GetPrimaryFormat(desc->GetStorageFormat()));
    return fmt == ge::FORMAT_FRACTAL_Z;
}

int64_t GeneralUbBytes(int64_t tileM, int64_t tileN)
{
    return tileM * tileN * UB_BYTES_PER_ELEM + tileM * static_cast<int64_t>(sizeof(float)) + UB_FIXED_EXTRA_BYTES;
}

int64_t GeneralL1Bytes(int64_t tileM, int64_t tileN, int64_t groupSize, int64_t kChunk)
{
    const int64_t aBytes = 2 * tileM * groupSize;
    const int64_t bBytes = 2 * Ops::Base::CeilDiv(groupSize, static_cast<int64_t>(B_FRAC_K)) *
                           Ops::Base::CeilDiv(tileN, static_cast<int64_t>(B_FRAC_N)) * B_FRAC_BYTES;
    const int64_t scaleRows = (kChunk > 0) ? Ops::Base::CeilDiv(kChunk, groupSize) : 1;
    const int64_t sBytes = 2 * scaleRows * tileN * static_cast<int64_t>(sizeof(uint64_t));
    const int64_t oBytes = 2 * tileM * tileN * static_cast<int64_t>(sizeof(uint16_t));
    return aBytes + bBytes + sBytes + oBytes;
}

int64_t GeneralL0aBytes(int64_t tileM, int64_t groupSize) { return tileM * groupSize; }

int64_t GeneralL0bBytes(int64_t tileN, int64_t groupSize)
{
    return Ops::Base::CeilDiv(groupSize, static_cast<int64_t>(B_FRAC_K)) *
           Ops::Base::CeilDiv(tileN, static_cast<int64_t>(B_FRAC_N)) * B_FRAC_BYTES;
}

int64_t GeneralL0cBytes(int64_t tileM, int64_t tileN) { return tileM * tileN * static_cast<int64_t>(sizeof(int32_t)); }

int64_t M1UbBytes(int64_t tileN)
{
    return A_FRAC_M * tileN * 12 + A_FRAC_M * static_cast<int64_t>(sizeof(float)) + 2 * UB_FIXED_EXTRA_BYTES;
}

int64_t M1L1Bytes(int64_t k, int64_t groupNum, int64_t tileN)
{
    return k * A_FRAC_M + 2 * groupNum * tileN * static_cast<int64_t>(sizeof(uint64_t)) +
           2 * A_FRAC_M * tileN * static_cast<int64_t>(sizeof(uint16_t));
}

PlatformCaps QueryCaps(gert::TilingContext* context)
{
    PlatformCaps caps{0, 0, 0, 0, 0};
    auto* platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return caps;
    }
    platform_ascendc::PlatformAscendC ascendcPlatform(platformInfo);
    uint64_t size = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, size);
    caps.ub = static_cast<int64_t>(size);
    size = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, size);
    caps.l1 = static_cast<int64_t>(size);
    size = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, size);
    caps.l0a = static_cast<int64_t>(size);
    size = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, size);
    caps.l0b = static_cast<int64_t>(size);
    size = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, size);
    caps.l0c = static_cast<int64_t>(size);
    return caps;
}

bool GeneralTileFits(const PlatformCaps& caps, int64_t tileM, int64_t tileN, int64_t groupSize, int64_t kChunk)
{
    if (tileM <= 0 || tileN <= 0 || (tileM % A_FRAC_M) != 0 || (tileN % B_FRAC_N) != 0) {
        return false;
    }
    return GeneralUbBytes(tileM, tileN) <= caps.ub && GeneralL1Bytes(tileM, tileN, groupSize, kChunk) <= caps.l1 &&
           GeneralL0aBytes(tileM, groupSize) <= caps.l0a && GeneralL0bBytes(tileN, groupSize) <= caps.l0b &&
           GeneralL0cBytes(tileM, tileN) <= caps.l0c;
}

TileShape SelectGeneralTile(const PlatformCaps& caps, int64_t m, int64_t n, int64_t groupSize, int64_t forcedM)
{
    TileShape best{0, 0};
    int64_t bestScore = -1;
    int64_t bestCost = 0;
    const int64_t mAlign = Ops::Base::CeilAlign(m, static_cast<int64_t>(A_FRAC_M));
    const int64_t nAlign = Ops::Base::CeilAlign(n, static_cast<int64_t>(B_FRAC_N));
    const int64_t maxM = std::min((forcedM > 0) ? forcedM : TILE_M_MAX, mAlign);
    const int64_t maxN = std::min(TILE_N_MAX, nAlign);
    for (int64_t tileM = A_FRAC_M; tileM <= maxM; tileM += A_FRAC_M) {
        if (forcedM > 0 && tileM != forcedM) {
            continue;
        }
        for (int64_t tileN = B_FRAC_N; tileN <= maxN; tileN += B_FRAC_N) {
            if (!GeneralTileFits(caps, tileM, tileN, groupSize, 0)) {
                continue;
            }
            const int64_t score = tileM * tileN;
            const int64_t cost = std::abs(tileM - TILE_M_PREFER) + std::abs(tileN - TILE_N_PREFER);
            if ((score > bestScore) || (score == bestScore && cost < bestCost)) {
                bestScore = score;
                bestCost = cost;
                best.tileM = tileM;
                best.tileN = tileN;
            }
        }
    }
    return best;
}

int64_t SelectKChunk(const PlatformCaps& caps, int64_t k, int64_t groupSize)
{
    const int64_t tileN = static_cast<int64_t>(M1_TILE_N);
    const int64_t maxChunk = caps.l0b / tileN;
    constexpr int64_t candidates[3] = {512, 256, 128};
    for (int64_t chunk : candidates) {
        if (chunk <= maxChunk && chunk >= groupSize && (k % chunk) == 0) {
            return chunk;
        }
    }
    return 0;
}

int64_t SelectM1Chunk(const PlatformCaps& caps, int64_t k, int64_t groupSize, int64_t groupNum)
{
    if (groupSize <= 0 || k % groupSize != 0) {
        return 0;
    }
    const int64_t tileN = static_cast<int64_t>(M1_TILE_N);
    const int64_t chunk = SelectKChunk(caps, k, groupSize);
    if (chunk <= 0) {
        return 0;
    }
    if (M1UbBytes(tileN) > caps.ub || M1L1Bytes(k, groupNum, tileN) > caps.l1) {
        return 0;
    }
    return chunk;
}
} // namespace

ge::graphStatus QuantBatchMatmulV4Arch31Tiling(gert::TilingContext* context)
{
    OP_TILING_CHECK(context == nullptr, VECTOR_INNER_ERR_REPORT_TILIING("QuantBatchMatmulV4", "tilingContext is null"),
                    return ge::GRAPH_FAILED);
    const char* opName = context->GetNodeName();
    const auto* x1Shape = context->GetInputShape(IDX_X1);
    const auto* x2Shape = context->GetInputShape(IDX_X2);
    const auto* x1ScaleShape = context->GetOptionalInputShape(IDX_X1_SCALE);
    const auto* x2ScaleShape = context->GetOptionalInputShape(IDX_X2_SCALE);
    const auto* yShape = context->GetOutputShape(0);
    const auto* x1Desc = context->GetInputDesc(IDX_X1);
    const auto* x2Desc = context->GetInputDesc(IDX_X2);
    const auto* x1ScaleDesc = context->GetOptionalInputDesc(IDX_X1_SCALE);
    const auto* x2ScaleDesc = context->GetOptionalInputDesc(IDX_X2_SCALE);
    const auto* yDesc = context->GetOutputDesc(0);
    const auto* biasShape = context->GetOptionalInputShape(IDX_BIAS);
    const auto* biasDesc = context->GetOptionalInputDesc(IDX_BIAS);
    const auto* attrs = context->GetAttrs();
    OP_TILING_CHECK(x1Shape == nullptr, VECTOR_INNER_ERR_REPORT_TILIING(opName, "arch31 s8s4 x1 shape is null"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(x2Shape == nullptr, VECTOR_INNER_ERR_REPORT_TILIING(opName, "arch31 s8s4 x2 shape is null"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        x1ScaleShape == nullptr,
        VECTOR_INNER_ERR_REPORT_TILIING(opName, "arch31 s8s4 x1_scale shape is null (idx %zu)", IDX_X1_SCALE),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        x2ScaleShape == nullptr,
        VECTOR_INNER_ERR_REPORT_TILIING(opName, "arch31 s8s4 x2_scale shape is null (idx %zu)", IDX_X2_SCALE),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(yShape == nullptr, VECTOR_INNER_ERR_REPORT_TILIING(opName, "arch31 s8s4 y shape is null"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(x1Desc == nullptr || x2Desc == nullptr || x1ScaleDesc == nullptr || x2ScaleDesc == nullptr ||
                        yDesc == nullptr || attrs == nullptr,
                    VECTOR_INNER_ERR_REPORT_TILIING(opName, "input/output desc or attrs is null"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(x1Desc->GetDataType() != ge::DT_INT8 || !IsNd(x1Desc),
                    VECTOR_INNER_ERR_REPORT_TILIING(opName, "arch31 s8s4 requires x1 to be int8 ND, got dtype %d",
                                                    static_cast<int32_t>(x1Desc->GetDataType())),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(x2Desc->GetDataType() != ge::DT_INT4 || !IsFractalZ(x2Desc),
                    VECTOR_INNER_ERR_REPORT_TILIING(
                        opName, "arch31 s8s4 requires x2 to be int4 FRACTAL_Z, got dtype %d, storage format %d",
                        static_cast<int32_t>(x2Desc->GetDataType()), static_cast<int32_t>(x2Desc->GetStorageFormat())),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        x1ScaleDesc->GetDataType() != ge::DT_FLOAT || !IsNd(x1ScaleDesc),
        VECTOR_INNER_ERR_REPORT_TILIING(
            opName, "arch31 s8s4 requires x1_scale to be float32 ND, got dtype %d, storage format %d",
            static_cast<int32_t>(x1ScaleDesc->GetDataType()), static_cast<int32_t>(x1ScaleDesc->GetStorageFormat())),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        x2ScaleDesc->GetDataType() != ge::DT_UINT64 || !IsNd(x2ScaleDesc),
        VECTOR_INNER_ERR_REPORT_TILIING(
            opName, "arch31 s8s4 requires x2_scale to be uint64 ND, got dtype %d, storage format %d",
            static_cast<int32_t>(x2ScaleDesc->GetDataType()), static_cast<int32_t>(x2ScaleDesc->GetStorageFormat())),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(yDesc->GetDataType() != ge::DT_FLOAT16 || !IsNd(yDesc),
                    VECTOR_INNER_ERR_REPORT_TILIING(
                        opName, "arch31 s8s4 requires y to be float16 ND, got dtype %d, storage format %d",
                        static_cast<int32_t>(yDesc->GetDataType()), static_cast<int32_t>(yDesc->GetStorageFormat())),
                    return ge::GRAPH_FAILED);
    const bool hasBias = (biasShape != nullptr) && (biasDesc != nullptr);
    OP_TILING_CHECK(
        hasBias && (biasDesc->GetDataType() != ge::DT_FLOAT16 || !IsNd(biasDesc)),
        VECTOR_INNER_ERR_REPORT_TILIING(
            opName, "arch31 s8s4 requires bias to be float16 ND, got dtype %d, storage format %d",
            static_cast<int32_t>(biasDesc->GetDataType()), static_cast<int32_t>(biasDesc->GetStorageFormat())),
        return ge::GRAPH_FAILED);
    const bool* transposeX1Ptr = attrs->GetAttrPointer<bool>(ATTR_IDX_TRANSPOSE_X1);
    const int64_t* groupSizePtr = attrs->GetAttrPointer<int64_t>(ATTR_IDX_GROUP_SIZE);
    const bool transposeX1 = (transposeX1Ptr != nullptr) && (*transposeX1Ptr);
    const int64_t groupSize = (groupSizePtr != nullptr) ? (*groupSizePtr) : (-1);
    OP_TILING_CHECK(transposeX1, VECTOR_INNER_ERR_REPORT_TILIING(opName, "arch31 s8s4 requires transpose_x1=false"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        groupSize != GROUP_SIZE_MIN && groupSize != GROUP_SIZE_MAX,
        VECTOR_INNER_ERR_REPORT_TILIING(opName, "arch31 s8s4 requires group_size in {128, 256}, got %ld", groupSize),
        return ge::GRAPH_FAILED);

    const auto& x1Dims = x1Shape->GetStorageShape();
    const auto& x2Dims = x2Shape->GetStorageShape();
    int64_t m = 0;
    int64_t kFromX1 = 0;
    if (x1Dims.GetDimNum() == 3U && x1Dims.GetDim(0) == 1) {
        m = x1Dims.GetDim(1);
        kFromX1 = x1Dims.GetDim(2);
    } else if (x1Dims.GetDimNum() == 2U) {
        m = x1Dims.GetDim(0);
        kFromX1 = x1Dims.GetDim(1);
    } else {
        VECTOR_INNER_ERR_REPORT_TILIING(opName, "arch31 s8s4 requires x1 shape (1,M,K) or (M,K), got dim num %zu",
                                        x1Dims.GetDimNum());
        return ge::GRAPH_FAILED;
    }
    OP_TILING_CHECK(x2Dims.GetDimNum() != 4U,
                    VECTOR_INNER_ERR_REPORT_TILIING(
                        opName, "arch31 s8s4 requires x2 FRACTAL_Z shape [K/64, N/16, 16, 64], got dim num %zu",
                        x2Dims.GetDimNum()),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(x2Dims.GetDim(2) != B_FRAC_N || x2Dims.GetDim(3) != B_FRAC_K,
                    VECTOR_INNER_ERR_REPORT_TILIING(opName,
                                                    "arch31 s8s4 requires x2 FRACTAL_Z shape [K/64, N/16, 16, 64], "
                                                    "got dim2=%ld dim3=%ld",
                                                    x2Dims.GetDim(2), x2Dims.GetDim(3)),
                    return ge::GRAPH_FAILED);
    int64_t n = 0;
    int64_t kFromX2 = 0;
    kFromX2 = x2Dims.GetDim(0) * B_FRAC_K;
    n = x2Dims.GetDim(1) * B_FRAC_N;

    OP_TILING_CHECK(
        m <= 0 || n <= 0 || kFromX1 <= 0,
        VECTOR_INNER_ERR_REPORT_TILIING(opName, "arch31 s8s4 requires M/N/K > 0, got M=%ld N=%ld K=%ld", m, n, kFromX1),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        kFromX1 != kFromX2,
        VECTOR_INNER_ERR_REPORT_TILIING(opName, "arch31 s8s4 K mismatch: x1 K=%ld, x2 K=%ld (dim0 = %ld * 64)", kFromX1,
                                        kFromX2, x2Dims.GetDim(0)),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(kFromX1 % K_FRACTAL_ALIGN != 0,
                    VECTOR_INNER_ERR_REPORT_TILIING(opName, "arch31 s8s4 requires K %% 64 == 0, got K=%ld", kFromX1),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(n % N_FRACTAL_ALIGN != 0,
                    VECTOR_INNER_ERR_REPORT_TILIING(opName, "arch31 s8s4 requires N %% 16 == 0, got N=%ld", n),
                    return ge::GRAPH_FAILED);

    const auto& x1ScaleDims = x1ScaleShape->GetStorageShape();
    int64_t x1ScaleNums = 1;
    for (size_t i = 0; i < x1ScaleDims.GetDimNum(); i++) {
        x1ScaleNums *= x1ScaleDims.GetDim(i);
    }
    OP_TILING_CHECK(
        x1ScaleNums != m,
        VECTOR_INNER_ERR_REPORT_TILIING(opName, "arch31 s8s4 requires x1_scale numel %ld == M %ld", x1ScaleNums, m),
        return ge::GRAPH_FAILED);

    const int64_t groupNum = Ops::Base::CeilDiv(kFromX1, groupSize);
    const auto& x2ScaleDims = x2ScaleShape->GetStorageShape();
    OP_TILING_CHECK(
        x2ScaleDims.GetDimNum() != 2U || x2ScaleDims.GetDim(0) != groupNum || x2ScaleDims.GetDim(1) != n,
        VECTOR_INNER_ERR_REPORT_TILIING(opName,
                                        "arch31 s8s4 requires x2_scale shape (ceil(K/gs), N) = (%ld, %ld), "
                                        "got rank %zu, shape %s",
                                        groupNum, n, x2ScaleDims.GetDimNum(), Ops::Base::ToString(x2ScaleDims).c_str()),
        return ge::GRAPH_FAILED);

    if (hasBias) {
        OP_TILING_CHECK(
            n < 16,
            VECTOR_INNER_ERR_REPORT_TILIING(opName, "arch31 s8s4 requires N >= 16 when bias present, got N=%ld", n),
            return ge::GRAPH_FAILED);
        const auto& biasDims = biasShape->GetStorageShape();
        int64_t biasNums = 1;
        for (size_t i = 0; i < biasDims.GetDimNum(); i++) {
            biasNums *= biasDims.GetDim(i);
        }
        OP_TILING_CHECK(
            biasNums != n,
            VECTOR_INNER_ERR_REPORT_TILIING(opName, "arch31 s8s4 requires bias numel %ld == N %ld", biasNums, n),
            return ge::GRAPH_FAILED);
    }

    const auto& yDims = yShape->GetStorageShape();
    int64_t yM = 0;
    int64_t yN = 0;
    if (yDims.GetDimNum() == 3U && yDims.GetDim(0) == 1) {
        yM = yDims.GetDim(1);
        yN = yDims.GetDim(2);
    } else if (yDims.GetDimNum() == 2U) {
        yM = yDims.GetDim(0);
        yN = yDims.GetDim(1);
    }
    OP_TILING_CHECK(yM != m || yN != n,
                    VECTOR_INNER_ERR_REPORT_TILIING(
                        opName, "arch31 s8s4 requires y shape (M,N)=(%ld,%ld), got yM=%ld, yN=%ld, rank %zu, shape %s",
                        m, n, yM, yN, yDims.GetDimNum(), Ops::Base::ToString(yDims).c_str()),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        m > std::numeric_limits<int32_t>::max() || n > std::numeric_limits<int32_t>::max() ||
            kFromX1 > std::numeric_limits<int32_t>::max(),
        VECTOR_INNER_ERR_REPORT_TILIING(opName, "arch31 s8s4 M/N/K must not exceed %d, got M=%ld, N=%ld, K=%ld",
                                        std::numeric_limits<int32_t>::max(), m, n, kFromX1),
        return ge::GRAPH_FAILED);

    const PlatformCaps caps = QueryCaps(context);
    OP_TILING_CHECK(caps.ub <= 0 || caps.l1 <= 0 || caps.l0a <= 0 || caps.l0b <= 0 || caps.l0c <= 0,
                    VECTOR_INNER_ERR_REPORT_TILIING(opName, "arch31 s8s4 failed to query platform buffer sizes"),
                    return ge::GRAPH_FAILED);
    TileShape shape{0, 0};
    uint32_t tilingKey = TILING_KEY_GENERAL;
    int64_t kChunk = 0;
    if (m == 1) {
        kChunk = SelectM1Chunk(caps, kFromX1, groupSize, groupNum);
        if (kChunk > 0) {
            shape.tileM = 1;
            shape.tileN = static_cast<int64_t>(M1_TILE_N);
            tilingKey = TILING_KEY_M1;
        }
    }
    if (m == 64) {
        const int64_t nAlign = Ops::Base::CeilAlign(n, static_cast<int64_t>(B_FRAC_N));
        const int64_t tileN = std::min(static_cast<int64_t>(M1_TILE_N), nAlign);
        const int64_t m64Chunk = SelectKChunk(caps, kFromX1, groupSize);
        if (m64Chunk > 0 && GeneralTileFits(caps, 64, tileN, groupSize, m64Chunk)) {
            shape.tileM = 64;
            shape.tileN = tileN;
            tilingKey = TILING_KEY_M64;
            kChunk = m64Chunk;
        } else {
            shape = SelectGeneralTile(caps, m, n, groupSize, 0);
            tilingKey = TILING_KEY_GENERAL;
            kChunk = 0;
        }
    } else if (shape.tileN <= 0) {
        shape = SelectGeneralTile(caps, m, n, groupSize, 0);
        tilingKey = TILING_KEY_GENERAL;
    }
    OP_TILING_CHECK(shape.tileM <= 0 || shape.tileN <= 0,
                    VECTOR_INNER_ERR_REPORT_TILIING(
                        opName, "arch31 s8s4 no feasible tile shape: M=%ld N=%ld K=%ld gs=%ld ub=%ld l1=%ld", m, n,
                        kFromX1, groupSize, caps.ub, caps.l1),
                    return ge::GRAPH_FAILED);

    QuantBatchMatmulV4Arch31TilingData tilingData{};
    tilingData.m = static_cast<int32_t>(m);
    tilingData.n = static_cast<int32_t>(n);
    tilingData.k = static_cast<int32_t>(kFromX1);
    tilingData.groupSize = static_cast<int32_t>(groupSize);
    tilingData.tilingM = static_cast<int32_t>(shape.tileM);
    tilingData.tilingN = static_cast<int32_t>(shape.tileN);
    tilingData.blockDim = static_cast<int32_t>(BLOCK_DIM);
    tilingData.hasBias = hasBias ? 1 : 0;
    tilingData.l1Size = static_cast<int32_t>(caps.l1);
    tilingData.kChunk = static_cast<int32_t>(kChunk);

    auto* raw = context->GetRawTilingData();
    OP_TILING_CHECK(raw == nullptr || raw->GetData() == nullptr || raw->GetCapacity() < sizeof(tilingData),
                    VECTOR_INNER_ERR_REPORT_TILIING(opName, "arch31 s8s4 raw tiling data unavailable"),
                    return ge::GRAPH_FAILED);
    errno_t ret = memcpy_s(raw->GetData(), raw->GetCapacity(), &tilingData, sizeof(tilingData));
    OP_TILING_CHECK(ret != EOK,
                    VECTOR_INNER_ERR_REPORT_TILIING(opName, "arch31 s8s4 memcpy tiling data failed, ret=%d",
                                                    static_cast<int32_t>(ret)),
                    return ge::GRAPH_FAILED);
    raw->SetDataSize(sizeof(tilingData));

    size_t* workspaces = context->GetWorkspaceSizes(1);
    OP_TILING_CHECK(workspaces == nullptr, VECTOR_INNER_ERR_REPORT_TILIING(opName, "arch31 s8s4 workspace is null"),
                    return ge::GRAPH_FAILED);
    workspaces[0] = 0;

    context->SetBlockDim(static_cast<uint32_t>(BLOCK_DIM));
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling
