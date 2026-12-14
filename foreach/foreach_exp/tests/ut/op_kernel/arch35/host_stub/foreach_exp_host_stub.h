/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Host-only API stubs. They do not model Ascend code generation or hardware synchronization.
#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#define __gm__ __attribute__((address_space(1)))
#define __ubuf__ __attribute__((address_space(3)))
#define __global__
#define __aicore__
#define __simt_callee__
#define __simt_vf__
#define LAUNCH_BOUND(...)
#define REGISTER_TILING_DEFAULT(...)
#define ASCENDC_TPL_ARGS_DECL(...)
#define ASCENDC_TPL_SEL(...)

using GM_ADDR = __gm__ uint8_t*;
using half = _Float16;
using bfloat16_t = __bf16;
struct dim3 {
    uint32_t x, y, z;
};
inline dim3 threadIdx{}, blockIdx{}, gridDim{};
struct Stats {
    int pointers = 0, objects = 0, barriers = 0, launches = 0;
    size_t bytes = 0;
};
inline Stats stats;
inline std::vector<int> writes;
inline bool ub_writes_pending = false;
alignas(32) inline int64_t ub[257];
inline const void* constant_tiling;
inline int core_count = 1, core_index = 0;

namespace AscendC {
enum class TPosition { VECCALC };
enum class MemDsbT { UB };
inline int GetBlockNum() { return core_count; }
inline int GetBlockIdx() { return core_index; }
template <class T>
struct LocalTensor {
    LocalTensor(TPosition, size_t offset, size_t count) { assert(offset == 0 && count == 257); }
    void SetValue(int i, T value)
    {
        assert(i >= 0 && i < 257);
        ub[i] = value;
        writes.push_back(i);
        ub_writes_pending = true;
    }
    uintptr_t GetPhyAddr() const { return reinterpret_cast<uintptr_t>(ub); }
};
template <MemDsbT>
inline void DataSyncBarrier()
{
    ++stats.barriers;
    ub_writes_pending = false;
}
} // namespace AscendC

template <auto Function, class... Args>
inline void asc_vf_call(dim3 dim, Args... args)
{
    assert(!ub_writes_pending && "UB writes must be synchronized before the VF call");
    ++stats.launches;
    blockIdx = {static_cast<uint32_t>(core_index), 0, 0};
    gridDim = {static_cast<uint32_t>(core_count), 1, 1};
    for (threadIdx.y = 0; threadIdx.y < dim.y; ++threadIdx.y) {
        for (threadIdx.x = 0; threadIdx.x < dim.x; ++threadIdx.x) {
            Function(args...);
        }
    }
}

// Keep GM/UB address spaces distinct, and make stack mode's raw GM argument unusable.
// Counters describe source-level macro objects, not actual device stack usage or copy costs.
#ifdef STACK_TILING
#define GET_TILING_DATA_PTR_WITH_STRUCT(Type, name, raw)        \
    Type object_##name;                                         \
    std::memcpy(&object_##name, constant_tiling, sizeof(Type)); \
    const Type* name = &object_##name;                          \
    ++stats.pointers;                                           \
    ++stats.objects;                                            \
    stats.bytes += sizeof(Type)
#define GET_TILING_DATA_WITH_STRUCT(Type, name, raw)   \
    Type name;                                         \
    std::memcpy(&name, constant_tiling, sizeof(Type)); \
    ++stats.objects;                                   \
    stats.bytes += sizeof(Type)
#else
#define GET_TILING_DATA_PTR_WITH_STRUCT(Type, name, raw) \
    __gm__ const Type* name = (__gm__ const Type*)(raw); \
    ++stats.pointers
#define GET_TILING_DATA_WITH_STRUCT(Type, name, raw)      \
    Type name;                                            \
    std::memcpy(&name, (const void*)(raw), sizeof(Type)); \
    ++stats.objects;                                      \
    stats.bytes += sizeof(Type)
#endif
