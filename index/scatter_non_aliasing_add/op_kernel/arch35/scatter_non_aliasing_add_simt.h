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
 * \file scatter_non_aliasing_add_simt.h
 * \brief SIMT kernel for scatter_non_aliasing_add
 */

#ifndef SCATTER_NON_ALIASING_ADD_SIMT_H
#define SCATTER_NON_ALIASING_ADD_SIMT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "simt_api/common_functions.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/asc_fp16.h"
#include "scatter_non_aliasing_add_tiling_data.h"
#include "scatter_non_aliasing_add_tiling_key.h"

namespace NsScatterNonAliasingAdd {

using namespace AscendC;

template <typename IDX_T>
static constexpr uint32_t THREADS = (sizeof(IDX_T) == 4) ? 1024 : 512;

template <typename T, typename IndexT, typename IDX_T>
__simt_callee__ inline IDX_T ComputeScatterOffset(int32_t K, IDX_T i, __gm__ IndexT* indices,
                                                  __ubuf__ int64_t* stridesUb)
{
    IDX_T offset = 0;
    for (int32_t k = 0; k < K; k++) {
        IDX_T indexVal = static_cast<IDX_T>(indices[i * static_cast<IDX_T>(K) + k]);
        offset += indexVal * static_cast<IDX_T>(stridesUb[k]);
    }
    return offset;
}

template <typename T, typename IndexT, typename IDX_T>
__simt_callee__ inline void ScatterAddSlice(IDX_T offset, IDX_T i, IDX_T updateDataNum, __gm__ T* updates, __gm__ T* y)
{
    for (IDX_T j = static_cast<IDX_T>(threadIdx.x); j < updateDataNum; j += static_cast<IDX_T>(blockDim.x)) {
        T yVal = y[offset + j];
        T updateVal = updates[i * updateDataNum + j];
        y[offset + j] = yVal + updateVal;
        if (updateDataNum - j <= static_cast<IDX_T>(blockDim.x)) {
            break;
        }
    }
}

template <typename T, typename IDX_T>
__simt_vf__ __aicore__ __launch_bounds__(THREADS<IDX_T>) inline void OpScatterCopySimtKernel(int64_t totalElements,
                                                                                             int64_t perCoreElements,
                                                                                             __gm__ T* x, __gm__ T* y)
{
    int64_t coreStart64 = static_cast<int64_t>(blockIdx.x) * perCoreElements;
    int64_t coreEnd64 = coreStart64 + perCoreElements;
    if (coreEnd64 > totalElements) {
        coreEnd64 = totalElements;
    }
    IDX_T coreStart = static_cast<IDX_T>(coreStart64);
    IDX_T coreEnd = static_cast<IDX_T>(coreEnd64);
    for (IDX_T idx = coreStart + static_cast<IDX_T>(threadIdx.x); idx < coreEnd;
         idx += static_cast<IDX_T>(blockDim.x)) {
        y[idx] = x[idx];
        if (coreEnd - idx <= static_cast<IDX_T>(blockDim.x)) {
            break;
        }
    }
}

template <typename T, typename IndexT, typename IDX_T>
__simt_vf__ __aicore__ __launch_bounds__(THREADS<IDX_T>) inline void OpScatterAddSimtKernel(
    int32_t K, int64_t totalElements, int64_t totalScatters, int64_t updateDataNum, int64_t perCoreElements,
    __ubuf__ int64_t* stridesUb, __gm__ IndexT* indices, __gm__ T* updates, __gm__ T* y)
{
    IDX_T totalScat = static_cast<IDX_T>(totalScatters);
    IDX_T updateNum = static_cast<IDX_T>(updateDataNum);

    int64_t coreStart64 = static_cast<int64_t>(blockIdx.x) * perCoreElements;
    int64_t coreEnd64 = coreStart64 + perCoreElements;
    if (coreEnd64 > totalElements) {
        coreEnd64 = totalElements;
    }
    IDX_T coreStart = static_cast<IDX_T>(coreStart64);
    IDX_T coreEnd = static_cast<IDX_T>(coreEnd64);

    for (IDX_T i = 0; i < totalScat; i++) {
        IDX_T offset = ComputeScatterOffset<T, IndexT, IDX_T>(K, i, indices, stridesUb);
        if (offset >= coreStart && offset < coreEnd) {
            ScatterAddSlice<T, IndexT, IDX_T>(offset, i, updateNum, updates, y);
        }
    }
}

constexpr uint32_t ATOMIC_THREADS = 512;
constexpr uint32_t ATOMIC_CACHE_SIZE = SCATTER_ATOMIC_CACHE_SIZE;
constexpr uint32_t ATOMIC_CACHE_MASK = ATOMIC_CACHE_SIZE - 1;

__simt_callee__ inline uint32_t AtomicCacheHash(uint32_t key)
{
    uint32_t hash = key;
    hash ^= hash >> 16;
    hash *= 0x7feb352dU;
    hash ^= hash >> 15;
    hash *= 0x846ca68bU;
    hash ^= hash >> 16;
    return hash;
}

template <typename T, typename IndexT>
__simt_vf__ __aicore__ __launch_bounds__(ATOMIC_THREADS) inline void OpScatterAtomicSimtKernel(
    int32_t K, int64_t totalSlots, int64_t updateDataNum, int64_t totalScatters, int64_t perCoreRows, uint32_t useCache,
    __ubuf__ int64_t* stridesUb, __ubuf__ int32_t* cacheKeys, __ubuf__ uint32_t* cacheVals, __gm__ IndexT* indices,
    __gm__ T* updates, __gm__ T* y)
{
    int64_t start = static_cast<int64_t>(blockIdx.x) * perCoreRows;
    if (start >= totalScatters) {
        return;
    }
    int64_t end = start + perCoreRows;
    if (end > totalScatters) {
        end = totalScatters;
    }
    if (useCache != 0) {
        for (uint32_t p = static_cast<uint32_t>(threadIdx.x); p < ATOMIC_CACHE_SIZE;
             p += static_cast<uint32_t>(blockDim.x)) {
            cacheKeys[p] = -1;
            cacheVals[p] = 0U;
        }
        asc_syncthreads();
    }
    for (int64_t r = start + static_cast<int64_t>(threadIdx.x); r < end; r += static_cast<int64_t>(blockDim.x)) {
        int64_t slot = 0;
        const int64_t base = r * static_cast<int64_t>(K);
        for (int32_t k = 0; k < K; ++k) {
            slot += static_cast<int64_t>(indices[base + k]) * stridesUb[k];
        }
        if (slot >= 0 && slot < totalSlots) {
            const int64_t dstBase = slot * updateDataNum;
            const int64_t srcBase = r * updateDataNum;
            for (int64_t d = 0; d < updateDataNum; ++d) {
                const int64_t key = dstBase + d;
                const T updateVal = updates[srcBase + d];
                bool cached = false;
                if (useCache != 0) {
                    const int32_t key32 = static_cast<int32_t>(key);
                    uint32_t idx = AtomicCacheHash(static_cast<uint32_t>(key32)) & ATOMIC_CACHE_MASK;
                    for (uint32_t probe = 0; probe < 8U; ++probe) {
                        const int32_t old = asc_atomic_cas(cacheKeys + idx, -1, key32);
                        if (old == -1 || old == key32) {
                            if constexpr (IsSameType<T, int32_t>::value) {
                                asc_atomic_add(reinterpret_cast<__ubuf__ int32_t*>(cacheVals) + idx, updateVal);
                            } else {
                                asc_atomic_add(reinterpret_cast<__ubuf__ float*>(cacheVals) + idx,
                                               static_cast<float>(updateVal));
                            }
                            cached = true;
                            break;
                        }
                        idx = (idx + 1U) & ATOMIC_CACHE_MASK;
                    }
                }
                if (!cached) {
                    asc_atomic_add(y + key, updateVal);
                }
            }
        }
    }
    if (useCache != 0) {
        asc_syncthreads();
        for (uint32_t p = static_cast<uint32_t>(threadIdx.x); p < ATOMIC_CACHE_SIZE;
             p += static_cast<uint32_t>(blockDim.x)) {
            const int32_t key = cacheKeys[p];
            if (key < 0) {
                continue;
            }
            if constexpr (IsSameType<T, int32_t>::value) {
                const int32_t val = reinterpret_cast<__ubuf__ int32_t*>(cacheVals)[p];
                if (val != 0) {
                    asc_atomic_add(reinterpret_cast<__gm__ int32_t*>(y) + key, val);
                }
            } else if constexpr (IsSameType<T, half>::value) {
                const float val = reinterpret_cast<__ubuf__ float*>(cacheVals)[p];
                if (val != 0.0F) {
                    asc_atomic_add(reinterpret_cast<__gm__ half*>(y) + key, static_cast<half>(val));
                }
            } else {
                const float val = reinterpret_cast<__ubuf__ float*>(cacheVals)[p];
                if (val != 0.0F) {
                    asc_atomic_add(y + key, val);
                }
            }
        }
    }
}

template <typename T, typename IndexT>
__simt_vf__ __aicore__ __launch_bounds__(ATOMIC_THREADS) inline void OpScatterAtomicFp32WsSimtKernel(
    int32_t K, int64_t totalSlots, int64_t updateDataNum, int64_t totalScatters, int64_t perCoreRows, uint32_t useCache,
    __ubuf__ int64_t* stridesUb, __ubuf__ int32_t* cacheKeys, __ubuf__ uint32_t* cacheVals, __gm__ IndexT* indices,
    __gm__ T* updates, __gm__ float* ws)
{
    int64_t start = static_cast<int64_t>(blockIdx.x) * perCoreRows;
    if (start >= totalScatters) {
        return;
    }
    int64_t end = start + perCoreRows;
    if (end > totalScatters) {
        end = totalScatters;
    }
    if (useCache != 0) {
        for (uint32_t p = static_cast<uint32_t>(threadIdx.x); p < ATOMIC_CACHE_SIZE;
             p += static_cast<uint32_t>(blockDim.x)) {
            cacheKeys[p] = -1;
            cacheVals[p] = 0U;
        }
        asc_syncthreads();
    }
    for (int64_t r = start + static_cast<int64_t>(threadIdx.x); r < end; r += static_cast<int64_t>(blockDim.x)) {
        int64_t slot = 0;
        const int64_t base = r * static_cast<int64_t>(K);
        for (int32_t k = 0; k < K; ++k) {
            slot += static_cast<int64_t>(indices[base + k]) * stridesUb[k];
        }
        if (slot >= 0 && slot < totalSlots) {
            const int64_t dstBase = slot * updateDataNum;
            const int64_t srcBase = r * updateDataNum;
            for (int64_t d = 0; d < updateDataNum; ++d) {
                const int64_t key = dstBase + d;
                const float updateVal = static_cast<float>(updates[srcBase + d]);
                bool cached = false;
                if (useCache != 0) {
                    const int32_t key32 = static_cast<int32_t>(key);
                    uint32_t idx = AtomicCacheHash(static_cast<uint32_t>(key32)) & ATOMIC_CACHE_MASK;
                    for (uint32_t probe = 0; probe < 8U; ++probe) {
                        const int32_t old = asc_atomic_cas(cacheKeys + idx, -1, key32);
                        if (old == -1 || old == key32) {
                            asc_atomic_add(reinterpret_cast<__ubuf__ float*>(cacheVals) + idx, updateVal);
                            cached = true;
                            break;
                        }
                        idx = (idx + 1U) & ATOMIC_CACHE_MASK;
                    }
                }
                if (!cached) {
                    asc_atomic_add(ws + key, updateVal);
                }
            }
        }
    }
    if (useCache != 0) {
        asc_syncthreads();
        for (uint32_t p = static_cast<uint32_t>(threadIdx.x); p < ATOMIC_CACHE_SIZE;
             p += static_cast<uint32_t>(blockDim.x)) {
            const int32_t key = cacheKeys[p];
            if (key < 0) {
                continue;
            }
            const float val = reinterpret_cast<__ubuf__ float*>(cacheVals)[p];
            if (val != 0.0F) {
                asc_atomic_add(ws + key, val);
            }
        }
    }
}

__aicore__ static inline bool UseInt32Index(const ScatterNonAliasingAddTilingData& tilingData)
{
    if (tilingData.totalElements > static_cast<int64_t>(INT32_MAX) ||
        tilingData.perCoreElements > static_cast<int64_t>(INT32_MAX) ||
        tilingData.totalScatters > static_cast<int64_t>(INT32_MAX) ||
        tilingData.updateDataNum > static_cast<int64_t>(INT32_MAX)) {
        return false;
    }
    if (tilingData.totalScatters > 0) {
        if (tilingData.K > 0 &&
            tilingData.totalScatters > static_cast<int64_t>(INT32_MAX) / static_cast<int64_t>(tilingData.K)) {
            return false;
        }
        if (tilingData.updateDataNum > 0 &&
            tilingData.totalScatters > static_cast<int64_t>(INT32_MAX) / tilingData.updateDataNum) {
            return false;
        }
    }
    return true;
}

template <typename T, typename IndexT>
__aicore__ inline void ScatterDispatch(const ScatterNonAliasingAddTilingData& tilingData, __ubuf__ int64_t* stridesUb,
                                       __gm__ T* xGm, __gm__ IndexT* indicesGm, __gm__ T* updatesGm, __gm__ T* yGm)
{
    if (UseInt32Index(tilingData)) {
        asc_vf_call<OpScatterCopySimtKernel<T, int32_t>>(dim3(THREADS<int32_t>), tilingData.totalElements,
                                                         tilingData.perCoreElements, xGm, yGm);
        GlobalTensor<T> yFlushGm;
        yFlushGm.SetGlobalBuffer(yGm);
        DataCacheCleanAndInvalid<T, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(yFlushGm);
        asc_vf_call<OpScatterAddSimtKernel<T, IndexT, int32_t>>(
            dim3(THREADS<int32_t>), tilingData.K, tilingData.totalElements, tilingData.totalScatters,
            tilingData.updateDataNum, tilingData.perCoreElements, stridesUb, indicesGm, updatesGm, yGm);
    } else {
        asc_vf_call<OpScatterCopySimtKernel<T, int64_t>>(dim3(THREADS<int64_t>), tilingData.totalElements,
                                                         tilingData.perCoreElements, xGm, yGm);
        GlobalTensor<T> yFlushGm;
        yFlushGm.SetGlobalBuffer(yGm);
        DataCacheCleanAndInvalid<T, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(yFlushGm);
        asc_vf_call<OpScatterAddSimtKernel<T, IndexT, int64_t>>(
            dim3(THREADS<int64_t>), tilingData.K, tilingData.totalElements, tilingData.totalScatters,
            tilingData.updateDataNum, tilingData.perCoreElements, stridesUb, indicesGm, updatesGm, yGm);
    }
}

template <typename T, typename IndexT>
__aicore__ inline void ProcessAtomic(GM_ADDR x, GM_ADDR indices, GM_ADDR updates, GM_ADDR y,
                                     const ScatterNonAliasingAddTilingData& tilingData)
{
    LocalMemAllocator<AscendC::Hardware::UB> ubAlloc;
    constexpr uint32_t STRIDES_UB_WORDS = MAX_STRIDES * sizeof(int64_t) / sizeof(uint32_t);
    constexpr uint32_t CACHE_WORDS = 2U * ATOMIC_CACHE_SIZE;
    auto stridesRaw = ubAlloc.Alloc<uint32_t>(STRIDES_UB_WORDS);
    auto cacheRaw = ubAlloc.Alloc<uint32_t>(CACHE_WORDS);
    __ubuf__ int64_t* stridesUb = (__ubuf__ int64_t*)stridesRaw.GetPhyAddr();
    __ubuf__ int32_t* cacheKeys = (__ubuf__ int32_t*)cacheRaw.GetPhyAddr();
    __ubuf__ uint32_t* cacheVals = (__ubuf__ uint32_t*)cacheRaw[ATOMIC_CACHE_SIZE].GetPhyAddr();
    const int64_t updateDataNum = tilingData.updateDataNum;
    for (int32_t k = 0; k < MAX_STRIDES; k++) {
        stridesUb[k] = tilingData.strides[k] / updateDataNum;
    }
    DataSyncBarrier<MemDsbT::UB>();
    __gm__ T* xGm = (__gm__ T*)x;
    __gm__ IndexT* indicesGm = (__gm__ IndexT*)indices;
    __gm__ T* updatesGm = (__gm__ T*)updates;
    __gm__ T* yGm = (__gm__ T*)y;
    if (UseInt32Index(tilingData)) {
        asc_vf_call<OpScatterCopySimtKernel<T, int32_t>>(dim3(THREADS<int32_t>), tilingData.totalElements,
                                                         tilingData.perCoreElements, xGm, yGm);
    } else {
        asc_vf_call<OpScatterCopySimtKernel<T, int64_t>>(dim3(THREADS<int64_t>), tilingData.totalElements,
                                                         tilingData.perCoreElements, xGm, yGm);
    }
    GlobalTensor<T> yFlushGm;
    yFlushGm.SetGlobalBuffer(yGm);
    DataCacheCleanAndInvalid<T, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(yFlushGm);
    AscendC::SyncAll();
    const int64_t blockNum = static_cast<int64_t>(GetBlockNum());
    const int64_t perCoreRows = (tilingData.totalScatters + blockNum - 1) / blockNum;
    const int64_t totalSlots = tilingData.totalElements / updateDataNum;
    const uint32_t useCache = tilingData.totalElements <= static_cast<int64_t>(INT32_MAX) ? 1U : 0U;
    asc_vf_call<OpScatterAtomicSimtKernel<T, IndexT>>(dim3(ATOMIC_THREADS), tilingData.K, totalSlots, updateDataNum,
                                                      tilingData.totalScatters, perCoreRows, useCache, stridesUb,
                                                      cacheKeys, cacheVals, indicesGm, updatesGm, yGm);
}

template <typename T, typename IndexT>
__aicore__ inline void ProcessAtomicFp32(GM_ADDR x, GM_ADDR indices, GM_ADDR updates, GM_ADDR y, GM_ADDR workspace,
                                         const ScatterNonAliasingAddTilingData& tilingData, TPipe& pipe)
{
    if constexpr (!IsSameType<T, half>::value) {
        ProcessAtomic<T, IndexT>(x, indices, updates, y, tilingData);
        return;
    }
    const uint32_t tileElems = static_cast<uint32_t>(tilingData.atomicTileElems);
    if (tileElems == 0) {
        ProcessAtomic<T, IndexT>(x, indices, updates, y, tilingData);
        return;
    }
    TBuf<TPosition::VECCALC> stridesTbuf;
    TBuf<TPosition::VECCALC> cacheTbuf;
    TBuf<TPosition::VECCALC> halfTbuf;
    TBuf<TPosition::VECCALC> floatTbuf;
    pipe.InitBuffer(stridesTbuf, MAX_STRIDES * sizeof(int64_t));
    pipe.InitBuffer(cacheTbuf, 2U * ATOMIC_CACHE_SIZE * sizeof(uint32_t));
    pipe.InitBuffer(halfTbuf, tileElems * sizeof(T));
    pipe.InitBuffer(floatTbuf, tileElems * sizeof(float));
    LocalTensor<int64_t> stridesLocal = stridesTbuf.Get<int64_t>();
    LocalTensor<uint32_t> cacheLocal = cacheTbuf.Get<uint32_t>();
    LocalTensor<T> halfLocal = halfTbuf.Get<T>();
    LocalTensor<float> floatLocal = floatTbuf.Get<float>();
    __ubuf__ int64_t* stridesUb = (__ubuf__ int64_t*)stridesLocal.GetPhyAddr();
    __ubuf__ int32_t* cacheKeys = (__ubuf__ int32_t*)cacheLocal.GetPhyAddr();
    __ubuf__ uint32_t* cacheVals = (__ubuf__ uint32_t*)cacheLocal[ATOMIC_CACHE_SIZE].GetPhyAddr();
    const int64_t updateDataNum = tilingData.updateDataNum;
    for (int32_t k = 0; k < MAX_STRIDES; k++) {
        stridesUb[k] = tilingData.strides[k] / updateDataNum;
    }
    DataSyncBarrier<MemDsbT::UB>();

    const int64_t totalElements = tilingData.totalElements;
    const int64_t coreStart = static_cast<int64_t>(GetBlockIdx()) * tilingData.perCoreElements;
    int64_t coreEnd = coreStart + tilingData.perCoreElements;
    if (coreEnd > totalElements) {
        coreEnd = totalElements;
    }
    GlobalTensor<T> xGlobal;
    GlobalTensor<float> wsGlobal;
    GlobalTensor<T> yGlobal;
    xGlobal.SetGlobalBuffer((__gm__ T*)x);
    wsGlobal.SetGlobalBuffer((__gm__ float*)workspace);
    yGlobal.SetGlobalBuffer((__gm__ T*)y);
    DataCopyPadExtParams<T> halfPadParams{false, 0, 0, 0};
    DataCopyPadExtParams<float> floatPadParams{false, 0, 0, 0};
    event_t evMte2ToV = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
    event_t evVToMte2 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE2));
    event_t evVToMte3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3));
    event_t evMte3ToV = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_V));

    for (int64_t offset = coreStart; offset < coreEnd; offset += static_cast<int64_t>(tileElems)) {
        const int64_t remain = coreEnd - offset;
        const uint32_t len = static_cast<uint32_t>(
            remain < static_cast<int64_t>(tileElems) ? remain : static_cast<int64_t>(tileElems));
        DataCopyExtParams inHalfParams{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
        DataCopyPad(halfLocal, xGlobal[offset], inHalfParams, halfPadParams);
        SetFlag<HardEvent::MTE2_V>(evMte2ToV);
        WaitFlag<HardEvent::MTE2_V>(evMte2ToV);
        Cast(floatLocal, halfLocal, RoundMode::CAST_NONE, len);
        SetFlag<HardEvent::V_MTE2>(evVToMte2);
        WaitFlag<HardEvent::V_MTE2>(evVToMte2);
        SetFlag<HardEvent::V_MTE3>(evVToMte3);
        WaitFlag<HardEvent::V_MTE3>(evVToMte3);
        DataCopyExtParams outFloatParams{1, static_cast<uint32_t>(len * sizeof(float)), 0, 0, 0};
        DataCopyPad(wsGlobal[offset], floatLocal, outFloatParams);
        SetFlag<HardEvent::MTE3_V>(evMte3ToV);
        WaitFlag<HardEvent::MTE3_V>(evMte3ToV);
    }
    AscendC::SyncAll();

    __gm__ IndexT* indicesGm = (__gm__ IndexT*)indices;
    __gm__ T* updatesGm = (__gm__ T*)updates;
    __gm__ float* wsGm = (__gm__ float*)workspace;
    const int64_t blockNum = static_cast<int64_t>(GetBlockNum());
    const int64_t perCoreRows = (tilingData.totalScatters + blockNum - 1) / blockNum;
    const int64_t totalSlots = totalElements / updateDataNum;
    const uint32_t useCache = totalElements <= static_cast<int64_t>(INT32_MAX) ? 1U : 0U;
    asc_vf_call<OpScatterAtomicFp32WsSimtKernel<T, IndexT>>(
        dim3(ATOMIC_THREADS), tilingData.K, totalSlots, updateDataNum, tilingData.totalScatters, perCoreRows, useCache,
        stridesUb, cacheKeys, cacheVals, indicesGm, updatesGm, wsGm);
    PipeBarrier<PIPE_ALL>();
    AscendC::SyncAll();

    for (int64_t offset = coreStart; offset < coreEnd; offset += static_cast<int64_t>(tileElems)) {
        const int64_t remain = coreEnd - offset;
        const uint32_t len = static_cast<uint32_t>(
            remain < static_cast<int64_t>(tileElems) ? remain : static_cast<int64_t>(tileElems));
        DataCopyExtParams inFloatParams{1, static_cast<uint32_t>(len * sizeof(float)), 0, 0, 0};
        DataCopyPad(floatLocal, wsGlobal[offset], inFloatParams, floatPadParams);
        SetFlag<HardEvent::MTE2_V>(evMte2ToV);
        WaitFlag<HardEvent::MTE2_V>(evMte2ToV);
        Cast(halfLocal, floatLocal, RoundMode::CAST_NONE, len);
        SetFlag<HardEvent::V_MTE2>(evVToMte2);
        WaitFlag<HardEvent::V_MTE2>(evVToMte2);
        SetFlag<HardEvent::V_MTE3>(evVToMte3);
        WaitFlag<HardEvent::V_MTE3>(evVToMte3);
        DataCopyExtParams outHalfParams{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
        DataCopyPad(yGlobal[offset], halfLocal, outHalfParams);
        SetFlag<HardEvent::MTE3_V>(evMte3ToV);
        WaitFlag<HardEvent::MTE3_V>(evMte3ToV);
    }
}

template <typename T, typename IndexT>
__aicore__ inline void Process(GM_ADDR x, GM_ADDR indices, GM_ADDR updates, GM_ADDR y, GM_ADDR workspace,
                               const ScatterNonAliasingAddTilingData& tilingData)
{
    LocalMemAllocator<AscendC::Hardware::UB> ubAlloc;
    constexpr uint32_t STRIDES_UB_WORDS = MAX_STRIDES * sizeof(int64_t) / sizeof(uint32_t);
    auto stridesRaw = ubAlloc.Alloc<uint32_t>(STRIDES_UB_WORDS);
    __ubuf__ int64_t* stridesUb = (__ubuf__ int64_t*)stridesRaw.GetPhyAddr();
    for (int32_t k = 0; k < MAX_STRIDES; k++) {
        stridesUb[k] = tilingData.strides[k];
    }
    DataSyncBarrier<MemDsbT::UB>();
    __gm__ T* xGm = (__gm__ T*)x;
    __gm__ IndexT* indicesGm = (__gm__ IndexT*)indices;
    __gm__ T* updatesGm = (__gm__ T*)updates;
    __gm__ T* yGm = (__gm__ T*)y;
    ScatterDispatch<T, IndexT>(tilingData, stridesUb, xGm, indicesGm, updatesGm, yGm);
}

} // namespace NsScatterNonAliasingAdd

#endif
