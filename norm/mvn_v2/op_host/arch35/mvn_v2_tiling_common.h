/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_NORM_MVN_V2_TILING_COMMON_H_
#define OPS_NORM_MVN_V2_TILING_COMMON_H_

#include <algorithm>
#include <cstdint>
#include <limits>
#include "graph/types.h"
#include "mvn_v2_tiling_arch35.h"

namespace optiling {
namespace mvn_v2_host {

inline int64_t Mvnv2AlignUp(int64_t x, int64_t a) { return (x + a - 1) / a * a; }

inline int64_t Mvnv2CeilDiv(int64_t x, int64_t y) { return (x + y - 1) / y; }

// saturating multiply for the unit/pitch products that can exceed int64 on hostile shapes
inline int64_t Mvnv2SatMul(int64_t a, int64_t b)
{
    if (a > std::numeric_limits<int64_t>::max() / b) {
        return std::numeric_limits<int64_t>::max();
    }
    return a * b;
}

// Every plan budgets one input buffer plus two tmp buffers and the cache against the UB size.
inline bool Mvnv2UbFits(int64_t preBytes, int64_t tmpBytes, int64_t cacheBytes, int64_t ubSize)
{
    return preBytes + 2 * tmpBytes + cacheBytes <= ubSize;
}

// Fused pattern of the plan: the used axes come from the pattern, the unused ones stay 1.
inline void Mvnv2FillPlanShape(MVNV2TilingData& plan, const FuseResult& pat, int32_t axisNum)
{
    plan.axisNum = axisNum;
    for (int32_t i = 0; i < MAX_PATTERN_RANK; ++i) {
        plan.axisShape[i] = i < axisNum ? pat.axisShape[i] : 1;
    }
}

// Row-major strides of the (already filled) plan shape.
inline void Mvnv2FillPlanStrides(MVNV2TilingData& plan)
{
    plan.axisStride[plan.axisNum - 1] = 1;
    for (int32_t i = plan.axisNum - 2; i >= 0; --i) {
        plan.axisStride[i] = plan.axisStride[i + 1] * plan.axisShape[i + 1];
    }
}

// Fields every mvn_v2 plan fills the same way; the caller adds the route-specific fields
// (innerAProd/innerRProd, rLoopCntTotal, reservedCoreLoop1, ...).
inline void Mvnv2FillPlanBudget(MVNV2TilingData& plan, int64_t mChunks, int64_t cChunks, int64_t units, int64_t coreNum,
                                int64_t m, int64_t pitch, int64_t rows, int64_t preBytes, int64_t tmpBytes,
                                int64_t cacheBytes, int64_t groups, float invRTotal, float eps, int32_t kernelMode)
{
    plan.aLoopCntTotal = mChunks;
    plan.aSplitChunkCnt = cChunks;
    plan.reservedCoreLoop0 = units;
    plan.usedCoreNum = static_cast<int32_t>(std::min(units, coreNum));
    plan.aUbFactor = m;
    plan.aUbFactorAlign = pitch;
    plan.rUbFactor = rows;
    plan.preReduceUbSize = preBytes;
    plan.tmpBufUbSize = tmpBytes;
    plan.cacheBufUbSize = cacheBytes;
    plan.rGroupCnt = groups;
    plan.invRTotal = invRTotal;
    plan.eps = eps;
    plan.kernelMode = kernelMode;
}

} // namespace mvn_v2_host
} // namespace optiling

#endif // OPS_NORM_MVN_V2_TILING_COMMON_H_
