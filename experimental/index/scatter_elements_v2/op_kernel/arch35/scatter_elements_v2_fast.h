/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SCATTER_ELEMENTS_V2_FAST_ARCH35_H
#define SCATTER_ELEMENTS_V2_FAST_ARCH35_H

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

namespace ScatterElements {
using namespace AscendC;
constexpr uint32_t FAST_THREADS = 128;
constexpr uint32_t FILL_TILE = 8192;

template <typename T>
__aicore__ inline void StoreFast(GM_ADDR output, T value)
{
    GlobalTensor<T> dst;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output));
    LocalTensor<T> tile(TPosition::VECCALC, 0, 32 / sizeof(T));
    tile.SetValue(0, value);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    DataCopyPad(dst, tile, DataCopyExtParams{1, sizeof(T), 0, 0, 0});
}

template <typename T>
__aicore__ inline void FillFast(GM_ADDR output, T bits, uint32_t count)
{
    GlobalTensor<T> dst;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output));
    LocalTensor<T> tile(TPosition::VECCALC, 0, FILL_TILE);
    DataCopyExtParams copy{1, sizeof(T), 0, 0, 0};
    const uint32_t start = GetBlockIdx() * FILL_TILE;
    const uint32_t length = min(count - start, FILL_TILE);
    constexpr uint32_t lanes = 256 / sizeof(T);
    __ubuf__ T* buffer = reinterpret_cast<__ubuf__ T*>(tile.GetPhyAddr());
    __VEC_SCOPE__
    {
        Reg::RegTensor<T> value;
        Reg::MaskReg mask = Reg::CreateMask<T, Reg::MaskPattern::ALL>();
        Reg::Duplicate(value, bits);
        uint16_t repeats = (length + lanes - 1) / lanes;
        for (uint16_t i = 0; i < repeats; ++i) {
            Reg::StoreAlign(buffer + i * lanes, value, mask);
        }
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    for (uint32_t offset = start; offset < count; offset += GetBlockNum() * FILL_TILE) {
        copy.blockLen = min(count - offset, FILL_TILE) * sizeof(T);
        DataCopyPad(dst[offset], tile, copy);
    }
}

// Each block owns complete rows, or a disjoint set of columns on axis zero.
template <typename T, bool FIRST>
__aicore__ inline void ScatterTileFast(GM_ADDR indices, GM_ADDR output, const __gm__ ScatterElementsV2FastTilingData* t)
{
    constexpr uint32_t lanes = 64;
    const uint32_t span = t->tileSpan;
    const uint32_t first = GetBlockIdx() * span;
    const uint32_t width = t->width;
    uint32_t active = FIRST ? span * t->k : min(t->count - first * t->k, span * t->k);
    const uint32_t elements = FIRST ? span * width : min(t->elements - first * width, span * width);
    const uint32_t reciprocal = t->reciprocal;
    const T bits = static_cast<T>(t->value);
    GlobalTensor<T> data;
    GlobalTensor<uint32_t> idx;
    data.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output) + (FIRST ? first : first * width));
    idx.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(indices) + 2 * (FIRST ? first : first * t->k));
    // Match tiling limits in scatter_elements_v2_asc_tiling.cpp:
    // row tiles bound k * rows <= 512, while first-axis column stripes bound k * cols <= 2048.
    constexpr uint32_t maxRowIndices = 512;
    constexpr uint32_t maxColumnIndices = 2048;
    constexpr uint32_t maxIndices = FIRST ? maxColumnIndices : maxRowIndices;
    LocalTensor<uint32_t> pairs(TPosition::VECCALC, 0, maxIndices * 2);
    LocalTensor<T> tile(TPosition::VECCALC, maxIndices * sizeof(int64_t), elements);
    const uint32_t gap = FIRST ? t->inner - span : 0;
    DataCopyExtParams copy{static_cast<uint16_t>(FIRST ? width : 1),
                           static_cast<uint32_t>((FIRST ? span : elements) * sizeof(T)),
                           static_cast<uint32_t>(gap * sizeof(T)), 0, 0};
    DataCopyExtParams indexCopy{static_cast<uint16_t>(FIRST ? t->k : 1), (FIRST ? span : active) * 8, gap * 8, 0, 0};
    DataCopyPad(pairs, idx, indexCopy, DataCopyPadExtParams<uint32_t>{false, 0, 0, 0});
    DataCopyPad(tile, data, copy, DataCopyPadExtParams<T>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    auto* src = reinterpret_cast<__ubuf__ uint32_t*>(pairs.GetPhyAddr());
    auto* dst = reinterpret_cast<__ubuf__ T*>(tile.GetPhyAddr());
    const uint16_t loops = (active + lanes - 1) / lanes;
    __VEC_SCOPE__
    {
        Reg::RegTensor<uint32_t> low, high, row, offsets, colMask, highClass, one, zero, two, normalizedLow,
            negativeLow, widthValue;
        Reg::RegTensor<T> values;
        Reg::MaskReg nonnegative, negative, validHigh;
        Reg::MaskReg inRange;
        Reg::Duplicate(values, bits);
        Reg::Duplicate(one, 1U);
        Reg::Duplicate(zero, 0U);
        Reg::Duplicate(two, 2U);
        Reg::Duplicate(widthValue, width);
        if constexpr (FIRST) {
            Reg::Duplicate(colMask, span - 1);
        }
        for (uint16_t i = 0; i < loops; ++i) {
            Reg::MaskReg mask = Reg::UpdateMask<uint32_t>(active);
            Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_DINTLV_B32>(low, high, src + i * (2 * lanes));
            Reg::Compares<uint32_t, CMPMODE::EQ>(nonnegative, high, 0U, mask);
            Reg::Compares<uint32_t, CMPMODE::EQ>(negative, high, UINT32_MAX, mask);
            Reg::Duplicate(highClass, 2U);
            Reg::Select(highClass, one, highClass, negative);
            Reg::Select(highClass, zero, highClass, nonnegative);
            Reg::Add(negativeLow, low, widthValue, mask);
            Reg::Select(normalizedLow, negativeLow, low, negative);
            Reg::Compares<uint32_t, CMPMODE::LT>(validHigh, highClass, 2U, mask);
            Reg::Compares<uint32_t, CMPMODE::LT>(inRange, normalizedLow, width, validHigh);
            Reg::Arange((Reg::RegTensor<int32_t>&)row, static_cast<int32_t>(i * lanes));
            if constexpr (FIRST) {
                Reg::And(row, row, colMask, mask);
                // The destination tile is laid out as [width, span].  Scale the
                // normalized axis index, including negative-index corrections,
                // by the stripe width before adding the in-stripe column.
                Reg::Muls(normalizedLow, normalizedLow, span, mask);
            } else {
                // For i < 512 and k <= 64, floor(i * ceil(65536/k) / 65536) is exactly i/k.
                Reg::Muls(row, row, reciprocal, mask);
                Reg::ShiftRights(row, row, static_cast<int16_t>(16), mask);
                Reg::Muls(row, row, width, mask);
            }
            Reg::Add(offsets, row, normalizedLow, mask);
            if constexpr (sizeof(T) == 2) {
                Reg::RegTensor<uint16_t> packed;
                Reg::MaskReg packedMask;
                Reg::Pack(packed, offsets);
                Reg::Pack(packedMask, inRange);
                Reg::Scatter(dst, values, packed, packedMask);
            } else {
                Reg::Scatter(dst, values, offsets, inRange);
            }
        }
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    copy.dstStride = copy.srcStride;
    copy.srcStride = 0;
    DataCopyPad(data, tile, copy);
}

template <typename T, bool LAST>
__simt_vf__ __aicore__ LAUNCH_BOUND(FAST_THREADS) inline void ScatterValueFast(
    __gm__ T* output, __gm__ int64_t* indices, T value, uint32_t count, uint32_t width, uint32_t inner, uint32_t magic,
    uint32_t shift, uint32_t innerMagic, uint32_t innerShift)
{
    // One thread per index lets each block cover several rows even for k <= 16.
    // Integer loads and stores preserve the converted FP32 or BF16 bit pattern.
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        const int64_t rawIndex = indices[i];
        if (rawIndex >= -static_cast<int64_t>(width) && rawIndex < static_cast<int64_t>(width)) {
            const uint32_t index = static_cast<uint32_t>(rawIndex < 0 ? rawIndex + width : rawIndex);
            const uint32_t outer = AscendC::Simt::UintDiv(i, magic, shift);
            const uint32_t row = outer * width + static_cast<uint32_t>(index);
            if constexpr (LAST) {
                output[row] = value;
            } else {
                const uint32_t column = i - AscendC::Simt::UintDiv(i, innerMagic, innerShift) * inner;
                output[row * inner + column] = value;
            }
        }
    }
}

template <typename T>
__aicore__ inline void LaunchScatterValueFast(GM_ADDR indices, GM_ADDR output,
                                              const __gm__ ScatterElementsV2FastTilingData* t)
{
    auto dst = reinterpret_cast<__gm__ T*>(output);
    auto idx = reinterpret_cast<__gm__ int64_t*>(indices);
    const T value = static_cast<T>(t->value);
    const uint32_t count = t->count;
    const uint32_t width = t->width;
    const uint32_t inner = t->inner;
    uint32_t magic = 1;
    uint32_t shift = 1;
    AscendC::GetUintDivMagicAndShift(magic, shift, t->k * inner);
    if (inner == 1) {
        asc_vf_call<ScatterValueFast<T, true>>(dim3(FAST_THREADS), dst, idx, value, count, width, inner, magic, shift,
                                               0U, 0U);
    } else {
        uint32_t innerMagic = 1;
        uint32_t innerShift = 1;
        AscendC::GetUintDivMagicAndShift(innerMagic, innerShift, inner);
        asc_vf_call<ScatterValueFast<T, false>>(dim3(FAST_THREADS), dst, idx, value, count, width, inner, magic, shift,
                                                innerMagic, innerShift);
    }
}
} // namespace ScatterElements
#endif
#endif
