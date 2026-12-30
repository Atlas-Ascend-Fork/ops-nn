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
 * \file scatter_elements_v2_common.h
 * \brief scatter_elements
 */
#ifndef ASCENDC_SCATTER_ELEMENTS_V2_COMMON_H_
#define ASCENDC_SCATTER_ELEMENTS_V2_COMMON_H_

#include "kernel_operator.h"

#include "../../inc/platform.h"
#include "../../inc/kernel_utils.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/asc_fp16.h"
#include "simt_api/asc_bf16.h"

namespace ScatterElements {
using namespace AscendC;

constexpr int16_t DIM_1 = 1;
constexpr int16_t DIM_2 = 2;
constexpr int16_t DIM_3 = 3;
constexpr int16_t DIM_4 = 4;
constexpr int16_t DIM_5 = 5;
constexpr int16_t DIM_6 = 6;
constexpr int16_t DIM_7 = 7;
constexpr int16_t DIM_8 = 8;
constexpr uint32_t REDU_NONE = 0;
constexpr uint32_t REDU_ADD = 1;
constexpr uint32_t REDU_MUL = 2;
constexpr uint32_t USED_THREAD = 512;
constexpr uint32_t USED_THREAD1024 = 1024;
constexpr uint32_t VECTOR_LENGTH = platform::GetVRegSize();
constexpr uint32_t VL_B32 = VECTOR_LENGTH / sizeof(uint32_t);
constexpr uint32_t VL_B16 = VECTOR_LENGTH / sizeof(half);
constexpr uint32_t PARAM_DIM5_NUM = 8;
constexpr uint32_t PARAM_DIM6_NUM = 10;
constexpr uint32_t PARAM_DIM7_NUM = 12;
constexpr uint32_t PARAM_DIM8_NUM = 14;
constexpr uint32_t PARAM_UB_NUM = 16;
constexpr uint32_t TILING_DATA_UINT64_NUM = 21;
constexpr uint32_t TILING_DATA_UB_NUM = 24;
constexpr int64_t DB_BUFFER = 1;
constexpr int64_t GM_ALIGN = 512;
constexpr int16_t TILING_ARRAY_LEN = 7;
constexpr int16_t TWO_TILING_ARRAY_LEN = 14;
constexpr int16_t THREE_TILING_ARRAY_LEN = 21;
constexpr int64_t THREAD_SUM = 32768;

static constexpr Reg::CastTrait castTraitB8B162B32 = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                      Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

template <typename COMP_T>
struct ScatterElementsQuickDivParamDim8 {
    COMP_T m0{1};
    COMP_T m1{1};
    COMP_T m2{1};
    COMP_T m3{1};
    COMP_T m4{1};
    COMP_T m5{1};
    COMP_T m6{1};
    COMP_T shift0{1};
    COMP_T shift1{1};
    COMP_T shift2{1};
    COMP_T shift3{1};
    COMP_T shift4{1};
    COMP_T shift5{1};
    COMP_T shift6{1};
};

template <typename COMP_T>
struct ScatterElementsQuickDivParamDim7 {
    COMP_T m0{1};
    COMP_T m1{1};
    COMP_T m2{1};
    COMP_T m3{1};
    COMP_T m4{1};
    COMP_T m5{1};
    COMP_T shift0{1};
    COMP_T shift1{1};
    COMP_T shift2{1};
    COMP_T shift3{1};
    COMP_T shift4{1};
    COMP_T shift5{1};
};

template <typename COMP_T>
struct ScatterElementsQuickDivParamDim6 {
    COMP_T m0{1};
    COMP_T m1{1};
    COMP_T m2{1};
    COMP_T m3{1};
    COMP_T m4{1};
    COMP_T shift0{1};
    COMP_T shift1{1};
    COMP_T shift2{1};
    COMP_T shift3{1};
    COMP_T shift4{1};
};

template <typename COMP_T>
struct ScatterElementsQuickDivParamDim5 {
    COMP_T m0{1};
    COMP_T m1{1};
    COMP_T m2{1};
    COMP_T m3{1};
    COMP_T shift0{1};
    COMP_T shift1{1};
    COMP_T shift2{1};
    COMP_T shift3{1};
};

template <typename DATA_T, typename CAST_T>
__simd_vf__ inline void CastToInt32Vf(__ubuf__ DATA_T* srcAddr, __ubuf__ CAST_T* dstAddr, uint32_t dataLen,
                                      uint16_t loopTimes)
{
    Reg::RegTensor<DATA_T> srcValue;
    Reg::RegTensor<CAST_T> dstValue;
    Reg::MaskReg preg;
    uint32_t sregMask = dataLen;
    for (uint16_t j = 0; j < loopTimes; j++) {
        preg = Reg::UpdateMask<uint32_t>(sregMask);
        if constexpr (IsSameType<DATA_T, int16_t>::value) {
            Reg::LoadAlign<DATA_T, Reg::LoadDist::DIST_UNPACK_B16>(srcValue, srcAddr + VL_B32 * j);
        } else {
            Reg::LoadAlign<DATA_T, Reg::LoadDist::DIST_UNPACK4_B8>(srcValue, srcAddr + VL_B32 * j);
        }
        Reg::Cast<CAST_T, DATA_T, castTraitB8B162B32>(dstValue, srcValue, preg);
        Reg::StoreAlign<CAST_T, Reg::StoreDist::DIST_NORM>(dstAddr + VL_B32 * j, dstValue, preg);
    }
}

template <typename DATA_T, typename CAST_T>
__simd_vf__ inline void CastToOriginVf(__ubuf__ CAST_T* srcAddr, __ubuf__ DATA_T* dstAddr, uint32_t dataLen,
                                       uint16_t loopTimes)
{
    Reg::RegTensor<CAST_T> srcValue;
    Reg::MaskReg preg;
    uint32_t sregMask = dataLen;
    for (uint16_t j = 0; j < loopTimes; j++) {
        preg = Reg::UpdateMask<uint32_t>(sregMask);
        Reg::LoadAlign<CAST_T, Reg::LoadDist::DIST_NORM>(srcValue, srcAddr + VL_B32 * j);
        if constexpr (IsSameType<DATA_T, int16_t>::value) {
            Reg::StoreAlign<DATA_T, Reg::StoreDist::DIST_PACK_B32>(dstAddr + VL_B32 * j,
                                                                   (Reg::RegTensor<DATA_T>&)srcValue, preg);
        } else {
            Reg::StoreAlign<DATA_T, Reg::StoreDist::DIST_PACK4_B32>(dstAddr + VL_B32 * j,
                                                                    (Reg::RegTensor<DATA_T>&)srcValue, preg);
        }
    }
}

template <typename DATA_T, typename CAST_T>
__simd_vf__ inline void CastBoolToOriginVf(__ubuf__ CAST_T* srcAddr, __ubuf__ DATA_T* dstAddr, uint32_t dataLen,
                                           uint16_t loopTimes)
{
    Reg::RegTensor<CAST_T> srcValue;
    Reg::RegTensor<CAST_T> zeroHalf;
    Reg::RegTensor<uint16_t> zeroValue;
    Reg::RegTensor<uint16_t> oneValue;
    Reg::RegTensor<uint16_t> dstValue;
    Reg::MaskReg preg;
    Reg::MaskReg cmpMask;
    Reg::Duplicate(zeroHalf, static_cast<CAST_T>(0));
    Reg::Duplicate(zeroValue, static_cast<uint16_t>(0));
    Reg::Duplicate(oneValue, static_cast<uint16_t>(1));
    uint32_t sregMask = dataLen;
    for (uint16_t j = 0; j < loopTimes; j++) {
        preg = Reg::UpdateMask<CAST_T>(sregMask);
        Reg::LoadAlign<CAST_T, Reg::LoadDist::DIST_NORM>(srcValue, srcAddr + VL_B16 * j);
        Reg::Compare<CAST_T, CMPMODE::NE>(cmpMask, srcValue, zeroHalf, preg);
        Reg::Select<uint16_t>(dstValue, oneValue, zeroValue, cmpMask);
        Reg::StoreAlign<DATA_T, Reg::StoreDist::DIST_PACK_B16>(dstAddr + VL_B16 * j, (Reg::RegTensor<DATA_T>&)dstValue,
                                                               preg);
    }
}

template <typename DATA_T, uint32_t REDU>
constexpr bool SCATTER_USE_WORKSPACE = REDU == REDU_ADD &&
                                       (IsSameType<DATA_T, int8_t>::value || IsSameType<DATA_T, uint8_t>::value ||
                                        IsSameType<DATA_T, int16_t>::value);

template <typename COMP_T, uint16_t RANK, bool NEED_UPDATES>
struct ScatterOffsetParams {
    COMP_T axisSize{0};
    COMP_T dataStride[RANK];
    COMP_T indicesStride[RANK];
    COMP_T updatesStride[NEED_UPDATES ? RANK : 1];
    COMP_T magic[RANK];
    COMP_T shift[RANK];
};

template <typename COMP_T, uint16_t RANK, bool NEED_UPDATES>
__simt_callee__ __aicore__ inline void LoadScatterStrides(ScatterOffsetParams<COMP_T, RANK, NEED_UPDATES>& params,
                                                          __ubuf__ uint64_t* strides)
{
#pragma unroll
    for (uint16_t d = 0; d < RANK - 1; ++d) {
        params.dataStride[d] = static_cast<COMP_T>(strides[d]);
        params.indicesStride[d] = static_cast<COMP_T>(strides[TILING_ARRAY_LEN + d]);
        if constexpr (NEED_UPDATES) {
            params.updatesStride[d] = static_cast<COMP_T>(strides[TWO_TILING_ARRAY_LEN + d]);
        }
    }
    params.dataStride[RANK - 1] = 1;
    if constexpr (NEED_UPDATES) {
        params.updatesStride[RANK - 1] = 1;
    }
}

template <typename COMP_T>
struct ScatterOffsets {
    COMP_T output;
    COMP_T updates;
};

// Decompose the original indices coordinate once. Only the output coordinate
// substitutes indexValue on DIM; tensor updates retain the original coordinate.
template <uint16_t RANK, uint16_t DIM, bool NEED_UPDATES, typename COMP_T>
__simt_callee__ __aicore__ inline ScatterOffsets<COMP_T> CalcScatterOffsets(
    COMP_T linearIndex, COMP_T indexValue, const ScatterOffsetParams<COMP_T, RANK, NEED_UPDATES>& params)
{
    // indexValue is normalized by the caller. Keeping this helper free of
    // signed-to-unsigned conversions prevents negative indices from wrapping.
    ScatterOffsets<COMP_T> offsets{indexValue * params.dataStride[DIM], 0};
    COMP_T remaining = linearIndex;
#pragma unroll
    for (uint16_t d = 0; d < RANK - 1; ++d) {
        COMP_T coordinate = Simt::UintDiv(remaining, params.magic[d], params.shift[d]);
        remaining -= coordinate * params.indicesStride[d];
        if (d != DIM) {
            offsets.output += coordinate * params.dataStride[d];
        }
        if constexpr (NEED_UPDATES) {
            offsets.updates += coordinate * params.updatesStride[d];
        }
    }
    if constexpr (DIM != RANK - 1) {
        offsets.output += remaining;
    }
    if constexpr (NEED_UPDATES) {
        offsets.updates += remaining;
    }
    return offsets;
}

template <typename IDX_T, typename COMP_T>
__simt_callee__ __aicore__ inline bool NormalizeScatterIndex(IDX_T raw, COMP_T axisSize, COMP_T& normalized)
{
    const int64_t signedIndex = static_cast<int64_t>(raw);
    const int64_t signedAxis = static_cast<int64_t>(axisSize);
    if (signedAxis <= 0 || signedIndex < -signedAxis || signedIndex >= signedAxis) {
        return false;
    }
    normalized = static_cast<COMP_T>(signedIndex < 0 ? signedIndex + signedAxis : signedIndex);
    return true;
}

template <typename VALUE_T>
__simt_callee__ __aicore__ inline VALUE_T MultiplyScatterValue(VALUE_T lhs, VALUE_T rhs)
{
    if constexpr (IsSameType<VALUE_T, int32_t>::value) {
        return static_cast<VALUE_T>(static_cast<uint32_t>(lhs) * static_cast<uint32_t>(rhs));
    } else if constexpr (IsSameType<VALUE_T, int64_t>::value) {
        return static_cast<VALUE_T>(static_cast<uint64_t>(lhs) * static_cast<uint64_t>(rhs));
    } else {
        return static_cast<VALUE_T>(lhs * rhs);
    }
}

template <typename VALUE_T>
__simt_callee__ __aicore__ inline void AtomicMultiplyScatterValue(__gm__ VALUE_T* baseOutput, VALUE_T value,
                                                                  uint64_t elementOffset)
{
    if constexpr (sizeof(VALUE_T) == sizeof(uint64_t)) {
        auto* address = reinterpret_cast<__gm__ uint64_t*>(baseOutput) + elementOffset;
        uint64_t oldBits = *address;
        while (true) {
            union Bits {
                VALUE_T value;
                uint64_t bits;
            } current{}, next{};
            current.bits = oldBits;
            next.value = MultiplyScatterValue(current.value, value);
            const uint64_t observed = asc_atomic_cas(address, oldBits, next.bits);
            if (observed == oldBits) {
                return;
            }
            oldBits = observed;
        }
    } else if constexpr (sizeof(VALUE_T) == sizeof(uint32_t)) {
        auto* address = reinterpret_cast<__gm__ uint32_t*>(baseOutput) + elementOffset;
        uint32_t oldBits = *address;
        while (true) {
            union Bits {
                VALUE_T value;
                uint32_t bits;
            } current{}, next{};
            current.bits = oldBits;
            next.value = MultiplyScatterValue(current.value, value);
            const uint32_t observed = asc_atomic_cas(address, oldBits, next.bits);
            if (observed == oldBits) {
                return;
            }
            oldBits = observed;
        }
    } else {
        constexpr uint32_t bits = sizeof(VALUE_T) * 8U;
        // GM allocations are 32-byte aligned. Verify that contract before
        // forming the packed word address, then derive the word and lane from
        // the byte address exactly once.
        const uint64_t byteOffset = elementOffset * sizeof(VALUE_T);
        const uint64_t baseAddress = reinterpret_cast<uint64_t>(baseOutput);
        if ((baseAddress & (sizeof(uint32_t) - 1U)) != 0U) {
            return;
        }
        const uint64_t byteAddress = baseAddress + byteOffset;
        const uint32_t byteLane = static_cast<uint32_t>(byteAddress % sizeof(uint32_t));
        if ((byteLane % sizeof(VALUE_T)) != 0U) {
            return;
        }
        const uint32_t lane = byteLane / sizeof(VALUE_T);
        const uint32_t shift = lane * bits;
        const uint32_t mask = (1U << bits) - 1U;
        auto* address = reinterpret_cast<__gm__ uint32_t*>(byteAddress - byteLane);
        uint32_t oldWord = *address;
        while (true) {
            const uint32_t oldBits = (oldWord >> shift) & mask;
            union Bits {
                VALUE_T value;
                uint32_t bits;
            } current{}, next{};
            current.bits = oldBits;
            next.value = MultiplyScatterValue(current.value, value);
            const uint32_t nextWord = (oldWord & ~(mask << shift)) | ((next.bits & mask) << shift);
            const uint32_t observed = asc_atomic_cas(address, oldWord, nextWord);
            if (observed == oldWord) {
                return;
            }
            oldWord = observed;
        }
    }
}

template <uint32_t REDU, typename VALUE_T>
__simt_callee__ __aicore__ inline void UpdateScatterValue(__gm__ VALUE_T* baseOutput, VALUE_T value,
                                                          uint64_t elementOffset = 0)
{
    __gm__ VALUE_T* output = baseOutput + elementOffset;
    if constexpr (REDU == REDU_ADD) {
        asc_atomic_add(output, value);
    } else if constexpr (REDU == REDU_MUL) {
        // CAS the destination value itself. No separate lock or divergent critical section
        // is needed, so same-warp collisions make progress on Ascend SIMT scheduling.
        AtomicMultiplyScatterValue(baseOutput, value, elementOffset);
    } else {
        *output = value;
    }
}

} // namespace ScatterElements
#endif // ASCENDC_SCATTER_ELEMENTS_V2_COMMON_H_
