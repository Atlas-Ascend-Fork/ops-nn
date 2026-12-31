/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SCATTER_NAA_SMALL_SLICE_H
#define SCATTER_NAA_SMALL_SLICE_H
#include "kernel_operator.h"
#include "scatter_non_aliasing_add_struct.h"
#include "simt_api/device_atomic_functions.h"

namespace ScatterNonAliasingAdd {
using namespace AscendC;

// Each thread owns complete rows: no element-to-row division and no staged updates.
// All index components are checked in their original signed width before flattening.
template <typename T, typename I, typename A, bool LOCAL>
__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void SmallSliceScatter(
    __gm__ I* indices, __gm__ T* updates, __gm__ A* output, __ubuf__ A* histogram, __ubuf__ uint32_t* shape,
    uint32_t rank, uint32_t slice, uint32_t begin, uint32_t end, uint32_t total, uint32_t padded, uint32_t replicas)
{
    if constexpr (LOCAL) {
        for (uint32_t p = threadIdx.x; p < padded * replicas; p += blockDim.x) {
            histogram[p] = static_cast<A>(0);
        }
        asc_syncthreads();
    }
    for (uint64_t row = static_cast<uint64_t>(begin) + threadIdx.x; row < end; row += blockDim.x) {
        uint32_t flat = 0;
        bool valid = true;
        for (uint32_t d = 0; d < rank; ++d) {
            I index = indices[row * rank + d];
            if (index < 0 || static_cast<uint64_t>(index) >= shape[d]) {
                valid = false;
                break;
            }
            flat = flat * shape[d] + static_cast<uint32_t>(index);
        }
        if (valid) {
            uint32_t dst = flat * slice;
            uint64_t src = row * slice;
            for (uint32_t s = 0; s < slice; ++s) {
                A value = static_cast<A>(updates[src + s]);
                if constexpr (LOCAL) {
                    uint32_t replica = threadIdx.x & (replicas - 1);
                    asc_atomic_add(histogram + replica * padded + dst + s, value);
                } else {
                    asc_atomic_add(output + dst + s, value);
                }
            }
        }
    }
    if constexpr (LOCAL) {
        asc_syncthreads();
        for (uint32_t p = threadIdx.x; p < total; p += blockDim.x) {
            A sum = static_cast<A>(0);
            for (uint32_t r = 0; r < replicas; ++r) {
                sum += histogram[r * padded + p];
            }
            if (sum != static_cast<A>(0)) {
                asc_atomic_add(output + p, sum);
            }
        }
    }
}

// Bounded, per-core admission and replicated sparse accumulation. Preview reads
// indices only; a full cache always falls back to the original typed GM atomic.
template <typename T, typename I, typename A>
__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void SmallSliceSparseCache(__gm__ I* indices, __gm__ T* updates,
                                                                           __gm__ A* output, __ubuf__ uint32_t* scratch,
                                                                           __ubuf__ uint32_t* shape, uint32_t rank,
                                                                           uint32_t slice, uint32_t begin, uint32_t end)
{
    constexpr uint32_t empty = UINT32_MAX;
    __ubuf__ uint32_t* preview = scratch;
    __ubuf__ uint32_t* counters = scratch + 256;
    __ubuf__ uint32_t* keys = scratch + 264;
    __ubuf__ A* values = (__ubuf__ A*)(scratch + 4360);
    preview[threadIdx.x] = empty;
    if (threadIdx.x < 8) {
        counters[threadIdx.x] = 0;
    }
    asc_syncthreads();
    uint64_t previewRow = static_cast<uint64_t>(begin) + threadIdx.x;
    if (previewRow < end) {
        uint32_t flat = 0;
        bool valid = true;
        for (uint32_t d = 0; d < rank; ++d) {
            I index = indices[previewRow * rank + d];
            if (index < 0 || static_cast<uint64_t>(index) >= shape[d]) {
                valid = false;
                break;
            }
            flat = flat * shape[d] + static_cast<uint32_t>(index);
        }
        if (valid) {
            asc_atomic_add(counters, uint32_t(1));
            uint32_t hash = flat;
            hash ^= hash >> 16;
            hash *= 0x7feb352dU;
            hash ^= hash >> 15;
            hash *= 0x846ca68bU;
            hash ^= hash >> 16;
            bool found = false;
            for (uint32_t q = 0; q < 8; ++q) {
                uint32_t old = asc_atomic_cas(preview + ((hash + q) & 255), empty, flat);
                if (old == empty || old == flat) {
                    if (old == empty) {
                        asc_atomic_add(counters + 1, uint32_t(1));
                    }
                    found = true;
                    break;
                }
            }
            if (!found) {
                asc_atomic_add(counters + 2, uint32_t(1));
            }
        }
    }
    asc_syncthreads();
    // All threads see the same counters after the barrier, so both cache
    // barriers below are uniform even for inactive and partial-warp threads.
    bool useCache = counters[0] >= 32 && counters[1] <= 64 && counters[2] == 0;
    // Replay only when eight occurrences in one successful preview slot are possible.
    if (!useCache && counters[0] >= 32 && counters[0] - counters[1] - counters[2] >= 7) {
        keys[threadIdx.x] = 0;
        asc_syncthreads();
        uint64_t row = static_cast<uint64_t>(begin) + threadIdx.x;
        if (row < end) {
            uint32_t flat = 0;
            bool valid = true;
            for (uint32_t d = 0; d < rank; ++d) {
                I index = indices[row * rank + d];
                if (index < 0 || static_cast<uint64_t>(index) >= shape[d]) {
                    valid = false;
                    break;
                }
                flat = flat * shape[d] + static_cast<uint32_t>(index);
            }
            if (valid) {
                uint32_t hash = flat;
                hash ^= hash >> 16;
                hash *= 0x7feb352dU;
                hash ^= hash >> 15;
                hash *= 0x846ca68bU;
                hash ^= hash >> 16;
                for (uint32_t q = 0; q < 8; ++q) {
                    uint32_t slot = (hash + q) & 255;
                    if (preview[slot] == flat) {
                        uint32_t previous = asc_atomic_add(keys + slot, uint32_t(1));
                        if (previous == 7) {
                            asc_atomic_add(counters + 3, uint32_t(1));
                        }
                        break;
                    }
                }
            }
        }
        asc_syncthreads();
        useCache = counters[3] != 0;
    }
    if (useCache) {
        for (uint32_t p = threadIdx.x; p < 4096; p += blockDim.x) {
            keys[p] = empty;
            values[p] = static_cast<A>(0);
        }
        // Values are initialized before any key can be published by CAS.
        asc_syncthreads();
    }
    for (uint64_t row = static_cast<uint64_t>(begin) + threadIdx.x; row < end; row += blockDim.x) {
        uint32_t flat = 0;
        bool valid = true;
        for (uint32_t d = 0; d < rank; ++d) {
            I index = indices[row * rank + d];
            if (index < 0 || static_cast<uint64_t>(index) >= shape[d]) {
                valid = false;
                break;
            }
            flat = flat * shape[d] + static_cast<uint32_t>(index);
        }
        if (valid) {
            uint32_t dst = flat * slice;
            uint64_t src = row * slice;
            for (uint32_t s = 0; s < slice; ++s) {
                A value = static_cast<A>(updates[src + s]);
                bool accepted = false;
                if (useCache) {
                    uint32_t key = dst + s;
                    uint32_t hash = key;
                    hash ^= hash >> 16;
                    hash *= 0x7feb352dU;
                    hash ^= hash >> 15;
                    hash *= 0x846ca68bU;
                    hash ^= hash >> 16;
                    uint32_t base = (threadIdx.x & 7) * 512;
                    for (uint32_t q = 0; q < 8; ++q) {
                        uint32_t slot = base + ((hash + q) & 511);
                        uint32_t old = asc_atomic_cas(keys + slot, empty, key);
                        if (old == empty || old == key) {
                            asc_atomic_add(values + slot, value);
                            accepted = true;
                            break;
                        }
                    }
                }
                if (!accepted) {
                    asc_atomic_add(output + dst + s, value);
                }
            }
        }
    }
    if (useCache) {
        asc_syncthreads();
        for (uint32_t p = threadIdx.x; p < 4096; p += blockDim.x) {
            uint32_t key = keys[p];
            if (key != empty && values[p] != static_cast<A>(0)) {
                asc_atomic_add(output + key, values[p]);
            }
        }
    }
}

template <HardEvent E>
__aicore__ inline void SmallSliceFence()
{
    event_t e = static_cast<event_t>(GetTPipePtr()->FetchEventID(E));
    SetFlag<E>(e);
    WaitFlag<E>(e);
}

// Aligned, disjoint output owners. Tail padding remains in UB and is never written to GM.
// half initializes the actual FP32 accumulator from x, and is converted back only once.
template <typename T, bool FINALIZE>
__aicore__ inline void SmallSliceCopy(GM_ADDR x, GM_ADDR y, GM_ADDR acc, uint64_t total, TPipe& pipe)
{
    constexpr uint32_t cap = 8192;
    constexpr uint64_t align = 32 / sizeof(T);
    uint64_t chunk = (total + GetBlockNum() - 1) / GetBlockNum();
    chunk = (chunk + align - 1) / align * align;
    uint64_t begin = static_cast<uint64_t>(GetBlockIdx()) * chunk;
    uint64_t end = begin + chunk < total ? begin + chunk : total;
    TBuf<TPosition::VECCALC> dataBuf;
    pipe.InitBuffer(dataBuf, cap * sizeof(T));
    LocalTensor<T> data = dataBuf.Get<T>();
    GlobalTensor<T> xGm, yGm;
    xGm.SetGlobalBuffer((__gm__ T*)x, total);
    yGm.SetGlobalBuffer((__gm__ T*)y, total);
    if constexpr (IsSameType<T, half>::value) {
        TBuf<TPosition::VECCALC> floatBuf;
        pipe.InitBuffer(floatBuf, cap * sizeof(float));
        auto floats = floatBuf.Get<float>();
        GlobalTensor<float> accGm;
        accGm.SetGlobalBuffer((__gm__ float*)acc, total);
        for (uint64_t off = begin; off < end; off += cap) {
            uint32_t len = static_cast<uint32_t>(end - off < cap ? end - off : cap);
            DataCopyExtParams nativeParams{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
            DataCopyExtParams floatParams{1, static_cast<uint32_t>(len * sizeof(float)), 0, 0, 0};
            if constexpr (FINALIZE) {
                DataCopyPad(floats, accGm[off], floatParams, DataCopyPadExtParams<float>{false, 0, 0, 0});
                SmallSliceFence<HardEvent::MTE2_V>();
                Cast<T, float>(data, floats, RoundMode::CAST_RINT, len);
                SmallSliceFence<HardEvent::V_MTE3>();
                DataCopyPad(yGm[off], data, nativeParams);
            } else {
                DataCopyPad(data, xGm[off], nativeParams, DataCopyPadExtParams<T>{false, 0, 0, 0});
                SmallSliceFence<HardEvent::MTE2_V>();
                Cast<float, T>(floats, data, RoundMode::CAST_NONE, len);
                SmallSliceFence<HardEvent::V_MTE3>();
                DataCopyPad(accGm[off], floats, floatParams);
            }
            SmallSliceFence<HardEvent::MTE3_MTE2>();
        }
    } else {
        for (uint64_t off = begin; off < end; off += cap) {
            uint32_t len = static_cast<uint32_t>(end - off < cap ? end - off : cap);
            DataCopyExtParams params{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
            DataCopyPad(data, xGm[off], params, DataCopyPadExtParams<T>{false, 0, 0, 0});
            SmallSliceFence<HardEvent::MTE2_MTE3>();
            DataCopyPad(yGm[off], data, params);
            SmallSliceFence<HardEvent::MTE3_MTE2>();
        }
    }
}

template <typename T, typename I, typename A>
__aicore__ inline void SmallSliceAccumulate(GM_ADDR indices, GM_ADDR updates, GM_ADDR accumulator,
                                            const ScatterNonAliasingAddRegBaseTilingData& t, TPipe& pipe)
{
    TBuf<TPosition::VECCALC> shapesBuf, histogramBuf;
    pipe.InitBuffer(shapesBuf, 32);
    auto shapes = shapesBuf.Get<uint32_t>();
    for (uint32_t d = 0; d < t.rankSize; ++d) {
        shapes.SetValue(d, static_cast<uint32_t>(t.outPutShape[d]));
    }
    DataSyncBarrier<MemDsbT::UB>();
    uint64_t start = static_cast<uint64_t>(GetBlockIdx()) * t.blockTilingSize;
    uint64_t finish = start + t.blockTilingSize;
    uint32_t end = static_cast<uint32_t>(finish < t.indicesLoopSize ? finish : t.indicesLoopSize);
    uint32_t begin = static_cast<uint32_t>(start < t.indicesLoopSize ? start : t.indicesLoopSize);
    if (t.indicesFactor > 0) {
        pipe.InitBuffer(histogramBuf, t.ubTilingSize);
        auto histogram = histogramBuf.Get<A>();
        asc_vf_call<SmallSliceScatter<T, I, A, true>>(
            dim3(256), (__gm__ I*)indices, (__gm__ T*)updates, (__gm__ A*)accumulator,
            (__ubuf__ A*)histogram.GetPhyAddr(), (__ubuf__ uint32_t*)shapes.GetPhyAddr(), t.rankSize,
            static_cast<uint32_t>(t.sliceSize), begin, end, static_cast<uint32_t>(t.totalVarElements),
            static_cast<uint32_t>(t.afterAxisFactor), static_cast<uint32_t>(t.indicesFactor));
    } else {
        if (end - begin < 64) {
            asc_vf_call<SmallSliceScatter<T, I, A, false>>(
                dim3(256), (__gm__ I*)indices, (__gm__ T*)updates, (__gm__ A*)accumulator, (__ubuf__ A*)nullptr,
                (__ubuf__ uint32_t*)shapes.GetPhyAddr(), t.rankSize, static_cast<uint32_t>(t.sliceSize), begin, end,
                static_cast<uint32_t>(t.totalVarElements), 0, 0);
        } else {
            TBuf<TPosition::VECCALC> scratchBuf;
            pipe.InitBuffer(scratchBuf, 33824);
            auto scratch = scratchBuf.Get<uint32_t>();
            asc_vf_call<SmallSliceSparseCache<T, I, A>>(
                dim3(256), (__gm__ I*)indices, (__gm__ T*)updates, (__gm__ A*)accumulator,
                (__ubuf__ uint32_t*)scratch.GetPhyAddr(), (__ubuf__ uint32_t*)shapes.GetPhyAddr(), t.rankSize,
                static_cast<uint32_t>(t.sliceSize), begin, end);
        }
    }
}

template <typename T, typename I>
__aicore__ inline void RunScatterNonAliasingAddSmallSlice(GM_ADDR x, GM_ADDR indices, GM_ADDR updates, GM_ADDR y,
                                                          GM_ADDR userWorkspace,
                                                          const ScatterNonAliasingAddRegBaseTilingData& t, TPipe& pipe)
{
    SmallSliceCopy<T, false>(x, y, userWorkspace, t.totalVarElements, pipe);
    AscendC::SyncAll();
    pipe.Reset();
    if constexpr (IsSameType<T, int32_t>::value) {
        // Unsigned arithmetic preserves the native modulo-2^32 integer bit pattern.
        SmallSliceAccumulate<uint32_t, I, uint32_t>(indices, updates, y, t, pipe);
    } else {
        GM_ADDR accumulator = IsSameType<T, half>::value ? userWorkspace : y;
        SmallSliceAccumulate<T, I, float>(indices, updates, accumulator, t, pipe);
    }
    AscendC::SyncAll();
    pipe.Reset();
    if constexpr (IsSameType<T, half>::value) {
        SmallSliceCopy<T, true>(x, y, userWorkspace, t.totalVarElements, pipe);
    }
}
} // namespace ScatterNonAliasingAdd
#endif
