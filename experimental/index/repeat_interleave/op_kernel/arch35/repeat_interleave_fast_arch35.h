/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef REPEAT_INTERLEAVE_FAST_ARCH35_H
#define REPEAT_INTERLEAVE_FAST_ARCH35_H

#include "kernel_operator.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
namespace RepeatInterleaveFastArch35 {
using namespace AscendC;
using Params = RepeatInterleaveFastData;
constexpr uint32_t TILE_BYTES = 65536;

__aicore__ inline void Load(LocalTensor<uint8_t> tile, GlobalTensor<uint8_t> input, uint32_t length)
{
    DataCopyExtParams params{1, length, 0, 0, 0};
    DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
    DataCopyPad(tile, input, params, pad);
}

// MTE2 pads each UB row to a block. MTE3 drops that padding on output.
__aicore__ inline void LoadRows(LocalTensor<uint8_t> tile, GlobalTensor<uint8_t> input, uint32_t count, uint32_t length)
{
    if ((length & 31) == 0 || count == 1) {
        Load(tile, input, count * length);
    } else {
        DataCopyExtParams params{static_cast<uint16_t>(count), length, 0, 0, 0};
        DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
        DataCopyPad(tile, input, params, pad);
    }
}

// DAV_3510 takes absolute pitches in bytes. With a zero UB pitch every
// burst reads the same tile. The GM pitch advances by one full output row.
__aicore__ inline void StoreRepeated(GM_ADDR y, LocalTensor<uint8_t> tile, uint32_t count, uint32_t len, uint32_t pitch)
{
    copy_ubuf_to_gm_align_v2(y, (__ubuf__ void*)tile.GetPhyAddr(), 0, count, len, 0, pitch, 0);
}

// Pitches are absolute byte offsets between iterations of the outer DMA loop.
// For repeated stores a zero source pitch keeps the input tile resident.
__aicore__ inline void BeginRows(uint32_t count, uint32_t srcPitch, uint32_t dstPitch)
{
    LoopModeParams loop{};
    loop.loop1Size = count;
    loop.loop1SrcStride = srcPitch;
    loop.loop1DstStride = dstPitch;
    loop.loop2Size = 1;
    SetLoopModePara(loop, DataCopyMVType::UB_TO_OUT);
}

// One complete group per core. The grid covers all rows without a tail.
template <uint32_t Copies, bool Broadcast = false, uint32_t width = 256>
__aicore__ inline void CopyPage(GM_ADDR x, GM_ADDR y)
{
    constexpr uint32_t groupBytes = 4096;
    // Pairs and triples have exactly one page. Four-copy rows can span many pages.
    const int64_t pos = (Broadcast || Copies < 4) ? 0 : static_cast<int64_t>(GetBlockIdx()) * groupBytes;
    GlobalTensor<uint8_t> input;
    input.SetGlobalBuffer(x + pos);
    LocalTensor<uint8_t> tile(TPosition::VECCALC, 0, groupBytes);
    Load(tile, input, groupBytes);
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    if constexpr (Broadcast) {
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        StoreRepeated(y, tile, Copies, groupBytes, groupBytes);
    } else if constexpr (Copies < 4) {
        GlobalTensor<uint8_t> output;
        output.SetGlobalBuffer(y);
        DataCopyExtParams store{groupBytes / width, width, 0, (Copies - 1) * width, 0};
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
#pragma unroll
        for (uint32_t r = 0; r < Copies; ++r) {
            DataCopyPad(output[r * width], tile, store);
        }
    } else {
        BeginRows(groupBytes / width, width, Copies * width);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        StoreRepeated(y + pos * Copies, tile, Copies, width, width);
        ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    }
}

__aicore__ inline void CopyPairs(GM_ADDR x, GM_ADDR y, const __gm__ Params* p)
{
    const uint32_t bytes = p->tileBytes;
    const uint32_t pos = GetBlockIdx() * bytes;
    GlobalTensor<uint8_t> input;
    input.SetGlobalBuffer(x + pos);
    LocalTensor<uint8_t> tile(TPosition::VECCALC, 0, TILE_BYTES);
    Load(tile, input, bytes);
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    const uint32_t width = p->width;
    BeginRows(p->group, width, 2 * width);
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    StoreRepeated(y + 2 * pos, tile, 2, width, width);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
}

template <uint32_t Copies = 0>
__aicore__ inline void CopyBroadcast(GM_ADDR x, GM_ADDR y, const __gm__ Params* p)
{
    const uint32_t width = p->width;
    GlobalTensor<uint8_t> input;
    input.SetGlobalBuffer(x);
    LocalTensor<uint8_t> tile(TPosition::VECCALC, 0, TILE_BYTES);
    Load(tile, input, width);
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    StoreRepeated(y, tile, Copies ? Copies : p->copies, width, width);
}

// Two equal strips per row, each covering 4096 input elements.
template <uint32_t Bytes>
__aicore__ inline void CopyFourStrips(GM_ADDR x, GM_ADDR y)
{
    constexpr uint32_t length = 4096 * Bytes;
    const uint32_t block = GetBlockIdx();
    GlobalTensor<uint8_t> input;
    input.SetGlobalBuffer(x + block * length);
    LocalTensor<uint8_t> tile(TPosition::VECCALC, 0, length);
    Load(tile, input, length);
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    const uint32_t pos = ((block / 2) * 8 + (block & 1)) * length;
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    StoreRepeated(y + pos, tile, 4, length, 2 * length);
}

// A small first transfer starts MTE3 early. Four copies keep it busy
// while MTE2 loads larger pieces into disjoint regions of the same tile.
template <bool ThreeStages>
__aicore__ inline void CopyPipeline(GM_ADDR x, GM_ADDR y, const __gm__ Params* p)
{
    const uint32_t block = GetBlockIdx();
    const uint32_t width = p->width;
    const uint32_t strips = p->strips;
    const uint32_t row = block / strips;
    const uint32_t offset = (block - row * strips) * p->tileBytes;
    const uint32_t len = width - offset < p->tileBytes ? width - offset : p->tileBytes;
    // Strip boundaries are 256-byte aligned. The final strip may be shorter.
    const uint32_t first = ThreeStages ? ((len / 8) & ~127U) : ((len / 4 + 127) & ~127U);
    const uint32_t next = ThreeStages ? first * 4 : len;
    GlobalTensor<uint8_t> input;
    input.SetGlobalBuffer(x + row * width + offset);
    GM_ADDR dst = y + row * width * 4 + offset;
    LocalTensor<uint8_t> tile(TPosition::VECCALC, 0, TILE_BYTES);
    Load(tile, input, first);
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    Load(tile[first], input[first], next - first);
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
    if constexpr (ThreeStages) {
        Load(tile[next], input[next], len - next);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID2);
    }
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    StoreRepeated(dst, tile, 4, first, width);
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
    StoreRepeated(dst + first, tile[first], 4, next - first, width);
    if constexpr (ThreeStages) {
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID2);
        StoreRepeated(dst + next, tile[next], 4, len - next, width);
    }
}

// Scalar reads of the compact tiling record avoid an extra UB load and pipe barrier.
template <bool SplitRow>
__aicore__ inline void CopySmall(GM_ADDR x, GM_ADDR y, const __gm__ Params* p)
{
    const uint32_t width = p->width;
    const uint32_t reps = p->copies;
    const uint32_t block = GetBlockIdx();
    uint32_t count;
    uint32_t length;
    uint32_t row;
    uint32_t offset;
    if constexpr (SplitRow) {
        const uint32_t strips = p->strips;
        row = block / strips;
        offset = (block - row * strips) * p->tileBytes;
        length = width - offset < p->tileBytes ? width - offset : p->tileBytes;
        count = 1;
    } else {
        row = block * p->group;
        offset = 0;
        length = width;
        count = p->rows - row < p->group ? p->rows - row : p->group;
    }
    GlobalTensor<uint8_t> input;
    GlobalTensor<uint8_t> output;
    input.SetGlobalBuffer(x + row * width + offset);
    output.SetGlobalBuffer(y + static_cast<int64_t>(row) * width * reps + offset);
    LocalTensor<uint8_t> tile(TPosition::VECCALC, 0, TILE_BYTES);
    LoadRows(tile, input, count, length);
    DataCopyExtParams store{static_cast<uint16_t>(count), length, 0, SplitRow ? 0U : (reps - 1) * width, 0};
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    if (!SplitRow && reps <= 3) {
        DataCopyPad(output, tile, store);
        DataCopyPad(output[width], tile, store);
        if (reps == 3) {
            DataCopyPad(output[2 * width], tile, store);
        }
        return;
    }
    BeginRows(reps, 0, width);
    DataCopyPad(output, tile, store);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
}

__aicore__ inline void CopyTiles(GM_ADDR x, GM_ADDR y, const Params& p)
{
    const int64_t rows = p.rows;
    const int64_t width = p.width;
    const int64_t reps = p.copies;
    const int64_t group = p.group;
    const int64_t tasks = group ? (rows + group - 1) / group : rows * p.strips;
    const int64_t step = GetBlockNum();
    GlobalTensor<uint8_t> input;
    GlobalTensor<uint8_t> output;
    input.SetGlobalBuffer(x);
    output.SetGlobalBuffer(y);
    uint32_t slot = 0;
    for (int64_t task = GetBlockIdx(); task < tasks; task += step) {
        const int64_t row = group ? task * group : task / p.strips;
        const int64_t offset = group ? 0 : (task - row * p.strips) * p.tileBytes;
        const uint32_t count = group ? (rows - row < group ? rows - row : group) : 1;
        const uint32_t length = group || width - offset < p.tileBytes ? width - offset : p.tileBytes;
        LocalTensor<uint8_t> tile(TPosition::VECCALC, slot * TILE_BYTES, TILE_BYTES);
        // Wait only on reuse of the same half of the ping-pong buffer.
        if (task >= 2 * step) {
            WaitFlag<HardEvent::MTE3_MTE2>(slot);
        }
        LoadRows(tile, input[row * width + offset], count, length);
        SetFlag<HardEvent::MTE2_MTE3>(slot);
        WaitFlag<HardEvent::MTE2_MTE3>(slot);
        DataCopyExtParams store{static_cast<uint16_t>(count), length, 0,
                                group ? static_cast<uint32_t>((reps - 1) * width) : 0U, 0};
        const int64_t base = row * reps * width + offset;
        for (int64_t r = 0; r < reps; ++r) {
            DataCopyPad(output[base + r * width], tile, store);
        }
        if (tasks - task > 2 * step) {
            SetFlag<HardEvent::MTE3_MTE2>(slot);
        }
        slot ^= 1;
    }
}

__simd_vf__ inline void PackVectorRows(__ubuf__ uint32_t* src, __ubuf__ uint32_t* dst, uint16_t rows)
{
    Reg::MaskReg all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint32_t> v;
    for (uint16_t i = 0; i < rows; ++i) {
        Reg::LoadAlign(v, src + i * 64);
        Reg::StoreAlign(dst + i * 192, v, all);
        Reg::StoreAlign(dst + i * 192 + 64, v, all);
        Reg::StoreAlign(dst + i * 192 + 128, v, all);
    }
}

__simd_vf__ inline void DoubleRows(__ubuf__ uint32_t* src, __ubuf__ uint32_t* dst, uint16_t vectors, uint32_t rowWords)
{
    // Remove the copy bit from each lane index, preserving the offset within the row.
    Reg::MaskReg all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<int32_t> lanes;
    Reg::RegTensor<uint32_t> mask;
    Reg::RegTensor<uint32_t> lower;
    Reg::RegTensor<uint32_t> upper;
    Reg::RegTensor<uint32_t> idx0;
    Reg::RegTensor<uint32_t> idx1;
    Reg::RegTensor<uint32_t> v;
    Reg::RegTensor<uint32_t> a;
    Reg::RegTensor<uint32_t> b;
    Reg::Arange(lanes, 0);
    Reg::Duplicate(mask, rowWords - 1, all);
    Reg::And(lower, (Reg::RegTensor<uint32_t>&)lanes, mask, all);
    Reg::Duplicate(mask, ~(rowWords - 1), all);
    Reg::ShiftRights(upper, (Reg::RegTensor<uint32_t>&)lanes, static_cast<int16_t>(1), all);
    Reg::And(upper, upper, mask, all);
    Reg::Add(idx0, lower, upper, all);
    Reg::Adds(idx1, idx0, 32U, all);
    for (uint16_t i = 0; i < vectors; ++i) {
        Reg::LoadAlign(v, src + i * 64);
        Reg::Gather(a, v, idx0);
        Reg::Gather(b, v, idx1);
        Reg::StoreAlign(dst + i * 128, a, all);
        Reg::StoreAlign(dst + i * 128 + 64, b, all);
    }
}

template <typename T, uint32_t Copies>
__simd_vf__ inline void ExpandLast(__ubuf__ T* src, __ubuf__ T* dst, uint16_t vectors)
{
    constexpr uint32_t lanes = 256 / sizeof(T);
    Reg::MaskReg all = Reg::CreateMask<T, Reg::MaskPattern::ALL>();
    Reg::RegTensor<T> v;
    Reg::RegTensor<T> a;
    Reg::RegTensor<T> b;
    Reg::RegTensor<T> c;
    Reg::RegTensor<T> d;
    if constexpr (Copies == 3) {
        // Three output vectors cover exactly one input vector.
        using Signed = typename std::conditional<sizeof(T) == 2, int16_t, int32_t>::type;
        Reg::RegTensor<Signed> index;
        Reg::RegTensor<T> idx0;
        Reg::RegTensor<T> idx1;
        Reg::RegTensor<T> idx2;
        // For 0 <= n < 384, floor(n / 3) == (171 * n) >> 9, without uint16 overflow.
        Reg::Arange(index, static_cast<Signed>(0));
        Reg::Muls(idx0, (Reg::RegTensor<T>&)index, static_cast<T>(171), all);
        Reg::ShiftRights(idx0, idx0, static_cast<int16_t>(9), all);
        Reg::Adds(index, index, static_cast<Signed>(lanes), all);
        Reg::Muls(idx1, (Reg::RegTensor<T>&)index, static_cast<T>(171), all);
        Reg::ShiftRights(idx1, idx1, static_cast<int16_t>(9), all);
        Reg::Adds(index, index, static_cast<Signed>(lanes), all);
        Reg::Muls(idx2, (Reg::RegTensor<T>&)index, static_cast<T>(171), all);
        Reg::ShiftRights(idx2, idx2, static_cast<int16_t>(9), all);
        for (uint16_t i = 0; i < vectors; ++i) {
            Reg::LoadAlign(c, src + i * lanes);
            Reg::Gather(v, c, idx0);
            Reg::Gather(a, c, idx1);
            Reg::Gather(b, c, idx2);
            Reg::StoreAlign(dst + (3 * i) * lanes, v, all);
            Reg::StoreAlign(dst + (3 * i + 1) * lanes, a, all);
            Reg::StoreAlign(dst + (3 * i + 2) * lanes, b, all);
        }
    } else {
        for (uint16_t i = 0; i < vectors; ++i) {
            Reg::LoadAlign(v, src + i * lanes);
            Reg::Interleave(a, b, v, v);
            if constexpr (Copies == 4) {
                Reg::Interleave(c, d, a, a);
                Reg::StoreAlign(dst + (4 * i) * lanes, c, all);
                Reg::StoreAlign(dst + (4 * i + 1) * lanes, d, all);
                Reg::Interleave(c, d, b, b);
                Reg::StoreAlign(dst + (4 * i + 2) * lanes, c, all);
                Reg::StoreAlign(dst + (4 * i + 3) * lanes, d, all);
            } else {
                Reg::StoreAlign(dst + (2 * i) * lanes, a, all);
                Reg::StoreAlign(dst + (2 * i + 1) * lanes, b, all);
            }
        }
    }
}

// Full last-axis tiles need neither a tail mask nor a second UB slot.
template <typename T, uint32_t bytes, bool Narrow = false>
__aicore__ inline void CopyVectorPage(GM_ADDR x, GM_ADDR y, uint32_t width = 0)
{
    constexpr uint32_t copies = Narrow ? 2 : 4;
    const uint32_t offset = GetBlockIdx() * bytes;
    GlobalTensor<uint8_t> input;
    GlobalTensor<uint8_t> output;
    input.SetGlobalBuffer(x + offset);
    output.SetGlobalBuffer(y + copies * offset);
    LocalTensor<uint8_t> src(TPosition::VECCALC, 0, bytes);
    LocalTensor<uint8_t> dst(TPosition::VECCALC, bytes, copies * bytes);
    Load(src, input, bytes);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    auto inPtr = (__ubuf__ T*)src.GetPhyAddr();
    auto outPtr = (__ubuf__ T*)dst.GetPhyAddr();
    constexpr uint16_t vectors = bytes / 256;
    if constexpr (Narrow) {
        asc_vf_call<DoubleRows>(inPtr, outPtr, vectors, static_cast<uint32_t>(width / sizeof(uint32_t)));
    } else {
        asc_vf_call<ExpandLast<T, copies>>(inPtr, outPtr, vectors);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyExtParams store{1, copies * bytes, 0, 0, 0};
    DataCopyPad(output, dst, store);
}

// One partial or full last-axis tile per core, with no slot reuse.
template <typename T>
__aicore__ inline void CopyThree(GM_ADDR x, GM_ADDR y, const __gm__ Params* p)
{
    const uint32_t offset = GetBlockIdx() * p->tileBytes;
    const uint32_t remaining = p->rows * sizeof(T) - offset;
    const uint32_t len = remaining < p->tileBytes ? remaining : p->tileBytes;
    GlobalTensor<uint8_t> input;
    GlobalTensor<uint8_t> output;
    input.SetGlobalBuffer(x + offset);
    output.SetGlobalBuffer(y + 3 * offset);
    LocalTensor<uint8_t> src(TPosition::VECCALC, 0, p->tileBytes);
    LocalTensor<uint8_t> dst(TPosition::VECCALC, p->tileBytes, 3 * p->tileBytes);
    Load(src, input, len);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    const uint16_t vectors = static_cast<uint16_t>((len + 255) / 256);
    asc_vf_call<ExpandLast<T, 3>>((__ubuf__ T*)src.GetPhyAddr(), (__ubuf__ T*)dst.GetPhyAddr(), vectors);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyExtParams store{1, len * 3, 0, 0, 0};
    DataCopyPad(output, dst, store);
}

enum class VectorMode { LAST, ROWS, NARROW };

// Vector operations may cover a partial final vector in UB. DMA accesses only valid GM bytes.
template <typename T, VectorMode Mode, uint32_t Copies>
__aicore__ inline void CopyVectors(GM_ADDR x, GM_ADDR y, const __gm__ Params* p)
{
    const int64_t width = p->width;
    const int64_t bytes = p->rows * width;
    const int64_t step = GetBlockNum() * p->tileBytes;
    const uint32_t capacity = p->tileBytes;
    GlobalTensor<uint8_t> input;
    GlobalTensor<uint8_t> output;
    input.SetGlobalBuffer(x);
    output.SetGlobalBuffer(y);
    uint32_t slot = 0;
    for (int64_t pos = GetBlockIdx() * capacity; pos < bytes; pos += step) {
        const uint32_t len = bytes - pos < capacity ? bytes - pos : capacity;
        const uint32_t base = slot * (Copies + 1) * capacity;
        LocalTensor<uint8_t> src(TPosition::VECCALC, base, capacity);
        LocalTensor<uint8_t> dst(TPosition::VECCALC, base + capacity, Copies * capacity);
        if (pos >= 2 * step) {
            WaitFlag<HardEvent::MTE3_MTE2>(slot);
        }
        Load(src, input[pos], len);
        SetFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE2_V>(slot);
        auto inPtr = (__ubuf__ T*)src.GetPhyAddr();
        auto outPtr = (__ubuf__ T*)dst.GetPhyAddr();
        const uint16_t vectors = static_cast<uint16_t>((len + 255) / 256);
        if constexpr (Mode == VectorMode::NARROW) {
            asc_vf_call<DoubleRows>(inPtr, outPtr, vectors, static_cast<uint32_t>(width / sizeof(uint32_t)));
        } else if constexpr (Mode == VectorMode::ROWS) {
            asc_vf_call<PackVectorRows>(inPtr, outPtr, static_cast<uint16_t>(len / 256));
        } else {
            asc_vf_call<ExpandLast<T, Copies>>(inPtr, outPtr, vectors);
        }
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        DataCopyExtParams store{1, len * Copies, 0, 0, 0};
        DataCopyPad(output[pos * Copies], dst, store);
        if (bytes - pos > 2 * step) {
            SetFlag<HardEvent::MTE3_MTE2>(slot);
        }
        slot ^= 1;
    }
}

// Gather adjacent time steps as one word, then separate the two BF16 lanes.
// A partial final pair is safe because the input pitch and tile capacity are
// even. MTE3 writes only the valid time steps.
__simd_vf__ inline void TransposeRows(__ubuf__ uint32_t* src, __ubuf__ uint16_t* dst, uint16_t pairs, int32_t pitch)
{
    Reg::MaskReg all = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg words = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<int32_t> offsets;
    Reg::RegTensor<uint32_t> lo;
    Reg::RegTensor<uint32_t> hi;
    Reg::RegTensor<uint16_t> a;
    Reg::RegTensor<uint16_t> b;
    Reg::Arange(offsets, 0);
    Reg::Muls(offsets, offsets, pitch, words);
    for (uint16_t i = 0; i < pairs; ++i) {
        Reg::Gather(lo, src + i, (Reg::RegTensor<uint32_t>&)offsets, words);
        Reg::Gather(hi, src + i + 64 * pitch, (Reg::RegTensor<uint32_t>&)offsets, words);
        Reg::DeInterleave(a, b, (Reg::RegTensor<uint16_t>&)lo, (Reg::RegTensor<uint16_t>&)hi);
        Reg::StoreAlign(dst + i * 768, a, all);
        Reg::StoreAlign(dst + i * 768 + 128, a, all);
        Reg::StoreAlign(dst + i * 768 + 256, a, all);
        Reg::StoreAlign(dst + i * 768 + 384, b, all);
        Reg::StoreAlign(dst + i * 768 + 512, b, all);
        Reg::StoreAlign(dst + i * 768 + 640, b, all);
    }
}

__aicore__ inline void CopyTransposed(GM_ADDR x, GM_ADDR y, const __gm__ Params* p)
{
    constexpr uint32_t channels = 128;
    constexpr uint32_t outBytes = channels * 2 * 3;
    const uint32_t heads = p->strips;
    const uint32_t time = p->rows / heads;
    const uint32_t tile = p->tileBytes;
    const uint32_t capacity = tile / (channels * 2);
    const int64_t tasks = static_cast<int64_t>((time + capacity - 1) / capacity) * heads;
    const uint32_t step = GetBlockNum();
    GlobalTensor<uint8_t> input;
    GlobalTensor<uint8_t> output;
    input.SetGlobalBuffer(x);
    output.SetGlobalBuffer(y);
    uint32_t slot = 0;
    for (int64_t task = GetBlockIdx(); task < tasks; task += step) {
        const uint32_t start = task / heads * capacity;
        const uint32_t head = task % heads;
        const uint32_t count = time - start < capacity ? time - start : capacity;
        const uint32_t pitch = (count + 15) / 16 * 16;
        const uint32_t base = slot * tile * 4;
        LocalTensor<uint8_t> src(TPosition::VECCALC, base, tile);
        LocalTensor<uint8_t> dst(TPosition::VECCALC, base + tile, 3 * tile);
        if (task >= 2 * step) {
            WaitFlag<HardEvent::MTE3_MTE2>(slot);
        }
        DataCopyExtParams load{channels, count * 2, (time - count) * 2, 0, 0};
        DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
        DataCopyPad(src, input[(static_cast<int64_t>(head) * channels * time + start) * 2], load, pad);
        SetFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE2_V>(slot);
        const uint16_t pairs = static_cast<uint16_t>((count + 1) / 2);
        asc_vf_call<TransposeRows>((__ubuf__ uint32_t*)src.GetPhyAddr(), (__ubuf__ uint16_t*)dst.GetPhyAddr(), pairs,
                                   static_cast<int32_t>(pitch / 2));
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        DataCopyExtParams store{static_cast<uint16_t>(count), outBytes, 0, (heads - 1) * outBytes, 0};
        DataCopyPad(output[(static_cast<int64_t>(start) * heads + head) * outBytes], dst, store);
        if (tasks - task > 2 * step) {
            SetFlag<HardEvent::MTE3_MTE2>(slot);
        }
        slot ^= 1;
    }
}
} // namespace RepeatInterleaveFastArch35
#endif
#endif
