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
 * \file mat_mul_acc_fp32_tiling.cpp
 * \brief Tiling for MatMulAccFp32 (fp16 in, fp32 accumulator out).
 *
 * N is deliberately never split when it is small (the common epilogue case is a
 * narrow N such as 128 or 256): the default MultiCoreMatmulTiling splits a small
 * N across cores, which collapses baseN/baseK and drops throughput by close to an
 * order of magnitude. Instead all cores are placed on the M axis, each owning at
 * least kBaseM rows.
 */

#include <algorithm>
#include <cstdint>
#include <cstring>
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include "tiling/matmul/matmul_tiling.h"
#include "../../op_kernel/mat_mul_acc_fp32_tiling_data.h"
#include "log/log.h"

// CompileInfo placeholder: MatMulAccFp32 tiling queries every runtime value from the platform, so
// there is nothing to carry over from compile time. It must still be declared (and registered in
// IMPL_OP_OPTILING below) because a bare .Tiling(fn) registration makes the runtime fall back to
// ParseAutoTilingRun, which requires an auto-tiling `_pattern` field and fails with 561103 for a
// hand-written tiling function.
struct MatMulAccFp32CompileInfo {};

namespace {

using namespace gert;

// Rows per core baseline. 256 = 2 * baseM(128), so each core gets at least two
// full L0C tiles and the cube pipeline stays fed.
constexpr int32_t kBaseM = 256;
// Below this N the whole N is kept on one core (small-N GEMM must not split N).
constexpr int32_t kNStayWhole = 1024;

static ge::graphStatus TilingParseForMatMulAccFp32([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingFuncMatMulAccFp32(gert::TilingContext* context)
{
    auto* aShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, aShape);
    auto* bShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, bShape);
    if (aShape->GetStorageShape().GetDimNum() != 2 || bShape->GetStorageShape().GetDimNum() != 2) {
        OP_LOGE(context->GetNodeName(), "a/b must be 2-D");
        return ge::GRAPH_FAILED;
    }
    const int64_t M = aShape->GetStorageShape().GetDim(0);
    const int64_t K = aShape->GetStorageShape().GetDim(1);
    const int64_t Kb = bShape->GetStorageShape().GetDim(0);
    const int64_t N = bShape->GetStorageShape().GetDim(1);
    if (M <= 0 || K <= 0 || N <= 0) {
        OP_LOGE(context->GetNodeName(), "M/K/N must be positive, got %ld/%ld/%ld", M, K, N);
        return ge::GRAPH_FAILED;
    }
    if (K != Kb) {
        OP_LOGE(context->GetNodeName(), "a cols (%ld) must equal b rows (%ld)", K, Kb);
        return ge::GRAPH_FAILED;
    }
    if (M > INT32_MAX || K > INT32_MAX || N > INT32_MAX) {
        OP_LOGE(context->GetNodeName(), "shape exceeds INT32_MAX");
        return ge::GRAPH_FAILED;
    }

    // Null-check the platform info before constructing PlatformAscendC: a null pointer would
    // otherwise crash inside the library with no readable context (repo-wide convention, same as
    // snake_beta_tiling.cpp).
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    const uint32_t aicNum = ascendcPlatform.GetCoreNumAic();
    if (aicNum == 0) {
        return ge::GRAPH_FAILED;
    }

    matmul_tiling::MultiCoreMatmulTiling mmTiling(ascendcPlatform);
    mmTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT16,
                      /*isTrans=*/false);
    mmTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT16,
                      /*isTrans=*/false);
    mmTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
    mmTiling.SetBias(false);
    mmTiling.SetOrgShape(static_cast<int32_t>(M), static_cast<int32_t>(N), static_cast<int32_t>(K));
    mmTiling.SetShape(static_cast<int32_t>(M), static_cast<int32_t>(N), static_cast<int32_t>(K));
    mmTiling.SetBufferSpace(-1, -1, -1);
    mmTiling.SetMadType(matmul_tiling::MatrixMadType::NORMAL);

    if (N <= kNStayWhole) {
        // Small / medium N: keep N whole, split only M.
        int32_t mCores = static_cast<int32_t>((M + kBaseM - 1) / kBaseM);
        mCores = std::min<int32_t>(mCores, static_cast<int32_t>(aicNum));
        mCores = std::max<int32_t>(mCores, 1);
        int32_t coreM = static_cast<int32_t>((M + mCores - 1) / mCores);
        coreM = ((coreM + kBaseM - 1) / kBaseM) * kBaseM; // align up to kBaseM
        mmTiling.SetDim(mCores);
        mmTiling.SetSingleShape(coreM, static_cast<int32_t>(N), -1);
    } else {
        // Large N: hand the whole shape to the library's multi-core splitter.
        mmTiling.SetDim(static_cast<int32_t>(aicNum));
    }

    AscendC::tiling::TCubeTiling cubeTiling{};
    if (mmTiling.GetTiling(cubeTiling) == -1) {
        return ge::GRAPH_FAILED;
    }
    const int32_t singleCoreM = cubeTiling.singleCoreM;
    const int32_t singleCoreN = cubeTiling.singleCoreN;
    const int32_t usedCoreNum = cubeTiling.usedCoreNum;
    if (singleCoreM <= 0 || singleCoreN <= 0 || usedCoreNum <= 0) {
        return ge::GRAPH_FAILED;
    }

    const int32_t mTotalCnt = static_cast<int32_t>((M + singleCoreM - 1) / singleCoreM);
    const int32_t nTotalCnt = static_cast<int32_t>((N + singleCoreN - 1) / singleCoreN);
    const int32_t mBaseTail = static_cast<int32_t>(M - (mTotalCnt - 1) * singleCoreM);
    const int32_t nBaseTail = static_cast<int32_t>(N - (nTotalCnt - 1) * singleCoreN);

    auto* rawTd = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTd);
    OP_CHECK_IF(rawTd->GetCapacity() < sizeof(MatMulAccFp32TilingData),
                OP_LOGE(context->GetNodeName(), "tiling data capacity too small"), return ge::GRAPH_FAILED);
    MatMulAccFp32TilingData td{};
    td.cubeTiling = cubeTiling;
    td.m = static_cast<int32_t>(M);
    td.k = static_cast<int32_t>(K);
    td.n = static_cast<int32_t>(N);
    td.blockDim = static_cast<int32_t>(usedCoreNum);
    td.mTotalCnt = mTotalCnt;
    td.nTotalCnt = nTotalCnt;
    td.mBaseTail = mBaseTail;
    td.nBaseTail = nBaseTail;
    std::memcpy(rawTd->GetData(), &td, sizeof(MatMulAccFp32TilingData));
    rawTd->SetDataSize(sizeof(MatMulAccFp32TilingData));

    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
    size_t* ws = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, ws);
    ws[0] = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    return ge::GRAPH_SUCCESS;
}

} // anonymous namespace

IMPL_OP_OPTILING(MatMulAccFp32)
    .Tiling(TilingFuncMatMulAccFp32)
    .TilingParse<MatMulAccFp32CompileInfo>(TilingParseForMatMulAccFp32);
