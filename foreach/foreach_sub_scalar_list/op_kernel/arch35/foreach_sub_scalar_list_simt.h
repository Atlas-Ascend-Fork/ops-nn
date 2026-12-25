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
 * \file foreach_sub_scalar_list_simt.h
 * \brief SIMT kernel implementation for foreach_sub_scalar_list
 */

#ifndef FOREACH_SUB_SCALAR_LIST_SIMT_H
#define FOREACH_SUB_SCALAR_LIST_SIMT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "simt_api/asc_simt.h"
#include "foreach_sub_scalar_list_tiling_data.h"
#include "foreach_sub_scalar_list_tiling_key.h"

namespace NsForeachSubScalarList {

using namespace AscendC;

constexpr uint32_t THREAD_NUM = 1024;

template <typename T>
__simt_callee__ inline __gm__ T* SimtGetTensorAddr(GM_ADDR tensorListPtr, int64_t idx)
{
    __gm__ uint64_t* dataAddr = reinterpret_cast<__gm__ uint64_t*>(tensorListPtr);
    uint64_t tensorPtrOffset = *dataAddr;
    __gm__ uint64_t* tensorPtr = dataAddr + (tensorPtrOffset >> 3);
    return reinterpret_cast<__gm__ T*>(*(tensorPtr + idx));
}

template <typename T>
struct ComputeType {
    using type = T;
};
template <>
struct ComputeType<half> {
    using type = float;
};
template <>
struct ComputeType<bfloat16_t> {
    using type = float;
};
template <>
struct ComputeType<int32_t> {
    using type = int64_t;
};

template <typename T, typename S>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void OpForeachSubScalarListSimt(int32_t tensorId, int64_t count,
                                                                                       GM_ADDR xList, GM_ADDR scalars,
                                                                                       GM_ADDR yList)
{
    using C = typename ComputeType<T>::type;
    __gm__ T* xData = SimtGetTensorAddr<T>(xList, tensorId);
    __gm__ T* yData = SimtGetTensorAddr<T>(yList, tensorId);
    __gm__ S* scalarsGm = reinterpret_cast<__gm__ S*>(scalars);
    S scalarVal = scalarsGm[tensorId];
    uint64_t tid = static_cast<uint64_t>(blockIdx.x * blockDim.x + threadIdx.x);
    uint64_t stride = static_cast<uint64_t>(blockDim.x * gridDim.x);
    for (uint64_t idx = tid; idx < static_cast<uint64_t>(count); idx += stride) {
        C xVal = static_cast<C>(xData[idx]);
        C sVal = static_cast<C>(scalarVal);
        C result = xVal - sVal;
        yData[idx] = static_cast<T>(result);
    }
}

// Flat-path prefix table relayed to the VF through user workspace: tensorCumOffset[0..tensorCount]
// (the last entry is the totalElements sentinel), built on the scalar side from tensorElements.
// Placed in workspace instead of tiling because under dynamic compile (folded_with_desc) the raw
// tiling kernel parameter is folded and unbound.
__aicore__ inline void PopulateFlatPrefix(GM_ADDR userWS, const ForeachSubScalarListTilingData* tiling)
{
    __gm__ int64_t* ws = reinterpret_cast<__gm__ int64_t*>(userWS);
    const int32_t tensorCount = tiling->tensorCount;
    int64_t cum = 0;
    for (int32_t t = 0; t < tensorCount; ++t) {
        ws[t] = cum;
        cum += tiling->tensorElements[t];
    }
    ws[tensorCount] = cum;
    AscendC::GlobalTensor<int64_t> wsGm;
    wsGm.SetGlobalBuffer(ws, tensorCount + 1);
    // Scalar stores are cached; push them to GM so the SIMT threads observe the table.
    AscendC::DataCacheCleanAndInvalid<int64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE, AscendC::DcciDst::CACHELINE_OUT>(
        wsGm);
}

template <typename T, typename S>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void OpForeachSubScalarListFlat(int64_t totalElements,
                                                                                       int32_t tensorCount,
                                                                                       GM_ADDR xList, GM_ADDR scalars,
                                                                                       GM_ADDR yList,
                                                                                       __gm__ const int64_t* cumOffset)
{
    using C = typename ComputeType<T>::type;
    __gm__ S* scalarsGm = reinterpret_cast<__gm__ S*>(scalars);
    uint64_t tid = static_cast<uint64_t>(blockIdx.x * blockDim.x + threadIdx.x);
    uint64_t stride = static_cast<uint64_t>(blockDim.x * gridDim.x);
    for (uint64_t idx = tid; idx < static_cast<uint64_t>(totalElements); idx += stride) {
        int32_t lo = 0;
        int32_t hi = tensorCount;
        while (lo < hi) {
            int32_t mid = (lo + hi) >> 1;
            if (cumOffset[mid] <= static_cast<int64_t>(idx)) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (lo <= 0) { // 防御：tensorCumOffset[0]==0 且 idx>=0，正常 lo>=1；越界保护
            continue;
        }
        int32_t tensorId = lo - 1;
        int64_t offset = static_cast<int64_t>(idx) - cumOffset[tensorId];
        __gm__ T* xData = SimtGetTensorAddr<T>(xList, tensorId);
        __gm__ T* yData = SimtGetTensorAddr<T>(yList, tensorId);
        C xVal = static_cast<C>(xData[offset]);
        C sVal = static_cast<C>(scalarsGm[tensorId]);
        yData[offset] = static_cast<T>(xVal - sVal);
    }
}

/**
 * \brief 小张量/0维(平均每张量元素少)走 flat 单次VF；大张量走原每张量VF(避免每元素查表开销)
 */
template <typename T, typename S>
__aicore__ inline void Process(GM_ADDR x, GM_ADDR scalars, GM_ADDR y, GM_ADDR userWS,
                               const ForeachSubScalarListTilingData* tilingGm)
{
    if (tilingGm->totalElements <= 0) {
        return;
    }
    int32_t tc = tilingGm->tensorCount;
    int64_t avg = (tc > 0) ? (tilingGm->totalElements / tc) : tilingGm->totalElements;
    constexpr int64_t FLAT_AVG_THRESHOLD = 16;
    if (avg <= FLAT_AVG_THRESHOLD) {
        // Always relay the prefix table through user workspace: under GEIR/const folded compile the
        // raw tiling kernel parameter is not guaranteed to be null when unbound, so it must not be
        // dereferenced by the VF.
        PopulateFlatPrefix(userWS, tilingGm);
        __gm__ const int64_t* cumOffset = reinterpret_cast<__gm__ const int64_t*>(userWS);
        asc_vf_call<OpForeachSubScalarListFlat<T, S>>(dim3(THREAD_NUM), tilingGm->totalElements, tc, x, scalars, y,
                                                      cumOffset);
    } else {
        for (int32_t tensorId = 0; tensorId < tc; tensorId++) {
            int64_t count = tilingGm->tensorElements[tensorId];
            if (count <= 0) {
                continue;
            }
            asc_vf_call<OpForeachSubScalarListSimt<T, S>>(dim3(THREAD_NUM), tensorId, count, x, scalars, y);
        }
    }
}

} // namespace NsForeachSubScalarList

#endif // FOREACH_SUB_SCALAR_LIST_SIMT_H
