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
 * \file foreach_asin_simt.h
 * \brief SIMT kernel implementation for foreach_asin
 */

#ifndef FOREACH_ASIN_SIMT_H
#define FOREACH_ASIN_SIMT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "foreach_asin_tiling_data.h"
#include "foreach_asin_tiling_key.h"
#include "simt_api/math_functions.h"
#include "simt_api/asc_fp16.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_functions.h"
#include "simt_api/asc_bf16.h"

namespace NsForeachAsin {
using namespace AscendC;

constexpr int TENSOR_PTR_SHIFT = 3;

constexpr uint32_t THREAD_NUM = 512;
constexpr int64_t UNROLL_COUNT = 4;

constexpr int64_t FLAT_SEG_MAX_ELEMENTS = 8;
// Packed position layout: high PACKED_OFFSET_SHIFT bits hold the local element offset within a
// tensor, low bits hold the tensor id. Both fields must stay within 32 bits.
constexpr int64_t PACKED_OFFSET_SHIFT = 32;
constexpr uint64_t PACKED_TENSOR_ID_MASK = (static_cast<uint64_t>(1) << PACKED_OFFSET_SHIFT) - 1ULL;
constexpr int64_t MAX_PACKED_OFFSET = static_cast<int64_t>(PACKED_TENSOR_ID_MASK);

// Fixed-size packet of packed positions passed to the flat VF by value.
struct AsinPackedPositions {
    uint64_t value[FLAT_SEG_MAX_ELEMENTS];
};

/**
 * \brief 获取 TensorList 中第 idx 个 tensor 的 GM 地址
 */
template <typename T>
__simt_callee__ inline __gm__ T* SimtGetTensorAddr(GM_ADDR tensorListPtr, int64_t idx)
{
    __gm__ uint64_t* dataAddr = reinterpret_cast<__gm__ uint64_t*>(tensorListPtr);
    uint64_t tensorPtrOffset = *dataAddr;
    __gm__ uint64_t* tensorPtr = dataAddr + (tensorPtrOffset >> TENSOR_PTR_SHIFT);
    return reinterpret_cast<__gm__ T*>(*(tensorPtr + idx));
}

/**
 * @brief 对单个元素计算 asin，支持类型提升
 * @tparam T 数据类型（float/half/bfloat16_t）
 */
template <typename T>
__simt_callee__ inline T ComputeAsin(T val)
{
    if constexpr (std::is_same<T, float>::value) {
        return asinf(val);
    } else if constexpr (std::is_same<T, half>::value) {
        float fVal = __half2float(val);
        float result = asinf(fVal);
        return __float2half(result);
    } else {
        // bfloat16_t
        float fVal = __bfloat162float(val);
        float result = asinf(fVal);
        return __float2bfloat16(result);
    }
}

/**
 * @brief 单个 tensor 的一段连续元素：每线程先发 UNROLL_COUNT 个独立 load，再统一计算/写回
 */
template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void ForeachAsinTensorSegSimt(int32_t tensorId,
                                                                                     int64_t localStart, int64_t count,
                                                                                     GM_ADDR xList, GM_ADDR yList)
{
    __gm__ T* xData = SimtGetTensorAddr<T>(xList, tensorId);
    __gm__ T* yData = SimtGetTensorAddr<T>(yList, tensorId);

    const int64_t stride = static_cast<int64_t>(THREAD_NUM);
    const int64_t end = localStart + count;
    const int64_t unrollEnd = end - static_cast<int64_t>(UNROLL_COUNT - 1) * stride;
    int64_t idx = localStart + static_cast<int64_t>(threadIdx.x);
    for (; idx < unrollEnd; idx += UNROLL_COUNT * stride) {
        T val[UNROLL_COUNT];
#pragma unroll
        for (int64_t k = 0; k < UNROLL_COUNT; k++) {
            val[k] = xData[idx + k * stride];
        }
#pragma unroll
        for (int64_t k = 0; k < UNROLL_COUNT; k++) {
            yData[idx + k * stride] = ComputeAsin<T>(val[k]);
        }
    }
    for (; idx < end; idx += stride) {
        yData[idx] = ComputeAsin<T>(xData[idx]);
    }
}

/**
 * @brief Process a small core slice with tensor IDs and offsets passed by value.
 * The scalar side resolves the local tiling table before launching this VF. This
 * also works when const compilation leaves the raw tiling GM pointer unbound.
 */
template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void ForeachAsinFlatSegSimt(int32_t count, GM_ADDR xList,
                                                                                   GM_ADDR yList,
                                                                                   AsinPackedPositions positions)
{
    const int32_t lane = static_cast<int32_t>(threadIdx.x);
    if (lane >= count) {
        return;
    }

    const uint64_t position = positions.value[lane];
    const int32_t tensorId = static_cast<int32_t>(position & PACKED_TENSOR_ID_MASK);
    const int64_t localIdx = static_cast<int64_t>(position >> PACKED_OFFSET_SHIFT);
    __gm__ T* xData = SimtGetTensorAddr<T>(xList, tensorId);
    __gm__ T* yData = SimtGetTensorAddr<T>(yList, tensorId);
    yData[localIdx] = ComputeAsin<T>(xData[localIdx]);
}

/**
 * @brief Process 函数：按 totalElements 统一分核，小段一次 flat VF，大段逐 tensor 发 U 展开 VF
 */
template <typename T>
__aicore__ inline void Process(GM_ADDR x, GM_ADDR y, const ForeachAsinTilingData* tilingData)
{
    const int64_t totalElements = tilingData->totalElements;
    if (totalElements <= 0) {
        return;
    }

    const int32_t blockIdx = static_cast<int32_t>(GetBlockIdx());
    if (blockIdx >= tilingData->needCoreNum) {
        return;
    }
    const int64_t coreStart = static_cast<int64_t>(blockIdx) * tilingData->perCoreElements;
    if (coreStart >= totalElements) {
        return;
    }
    int64_t coreEnd;
    if (blockIdx == tilingData->needCoreNum - 1) {
        coreEnd = coreStart + tilingData->lastCoreElements;
    } else {
        coreEnd = coreStart + tilingData->perCoreElements;
    }
    if (coreEnd > totalElements) {
        coreEnd = totalElements;
    }
    if (coreStart >= coreEnd) {
        return;
    }

    // Each packed argument contains a 32-bit tensor ID and a 32-bit local
    // element offset. A large tensor can have a tiny final core slice, so use
    // the existing int64 path when the input is too large for this encoding.
    if (coreEnd - coreStart <= FLAT_SEG_MAX_ELEMENTS && totalElements <= MAX_PACKED_OFFSET) {
        const int32_t count = static_cast<int32_t>(coreEnd - coreStart);
        AsinPackedPositions positions{};
        for (int32_t i = 0; i < count; ++i) {
            const int64_t flat = coreStart + i;
            int32_t lo = 0;
            int32_t hi = tilingData->tensorNum - 1;
            while (lo < hi) {
                const int32_t mid = (lo + hi + 1) >> 1;
                if (tilingData->tensorCumulativeOffset[mid] <= flat) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            const uint64_t localIdx = static_cast<uint64_t>(flat - tilingData->tensorCumulativeOffset[lo]);
            positions.value[i] = (localIdx << PACKED_OFFSET_SHIFT) |
                                 (static_cast<uint64_t>(lo) & PACKED_TENSOR_ID_MASK);
        }
        asc_vf_call<ForeachAsinFlatSegSimt<T>>(dim3{THREAD_NUM, 1, 1}, count, x, y, positions);
        return;
    }

    int32_t lo = 0;
    int32_t hi = tilingData->tensorNum - 1;
    while (lo < hi) {
        const int32_t mid = (lo + hi + 1) >> 1;
        if (tilingData->tensorCumulativeOffset[mid] <= coreStart) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    for (int32_t t = lo; t < tilingData->tensorNum; t++) {
        const int64_t tensorStart = tilingData->tensorCumulativeOffset[t];
        if (tensorStart >= coreEnd) {
            break;
        }
        const int64_t tensorEnd = tilingData->tensorCumulativeOffset[t + 1];
        const int64_t segStart = (coreStart > tensorStart) ? coreStart : tensorStart;
        const int64_t segEnd = (coreEnd < tensorEnd) ? coreEnd : tensorEnd;
        if (segStart < segEnd) {
            asc_vf_call<ForeachAsinTensorSegSimt<T>>(dim3{THREAD_NUM, 1, 1}, t, segStart - tensorStart,
                                                     segEnd - segStart, x, y);
        }
    }
}

} // namespace NsForeachAsin

#endif // FOREACH_ASIN_SIMT_H
