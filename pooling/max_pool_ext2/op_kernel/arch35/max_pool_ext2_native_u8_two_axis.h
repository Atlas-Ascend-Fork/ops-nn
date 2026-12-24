/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MAX_POOL_EXT2_NATIVE_U8_TWO_AXIS_H_
#define MAX_POOL_EXT2_NATIVE_U8_TWO_AXIS_H_
#include "kernel_tpipe.h"
#include "reg_compute/kernel_reg_compute_intf.h"
#include "max_pool_ext2_tiling_data.h"
namespace NsMaxPoolExt2NativeU8 {
using namespace AscendC;

__simd_callee__ inline void ZeroSpan(__ubuf__ uint8_t* dst, uint32_t bytes, Reg::RegTensor<uint8_t>& zero)
{
    const uint16_t vectors = static_cast<uint16_t>((bytes + 255) / 256);
    for (uint16_t v = 0; v < vectors; ++v) {
        const uint32_t off = static_cast<uint32_t>(v) * 256;
        uint32_t count = bytes - off < 256 ? bytes - off : 256;
        Reg::MaskReg mask = Reg::UpdateMask<uint8_t>(count);
        Reg::StoreAlign(dst + off, zero, mask);
    }
}
__simd_vf__ inline void InitializeRaw(__ubuf__ uint8_t* raw0, __ubuf__ uint8_t* raw1, uint32_t bytes)
{
    Reg::RegTensor<uint8_t> zero;
    Reg::Duplicate(zero, static_cast<uint8_t>(0));
    ZeroSpan(raw0, bytes, zero);
    ZeroSpan(raw1, bytes, zero);
}
__simd_vf__ inline void Height(__ubuf__ uint8_t* raw, __ubuf__ uint8_t* mid, uint32_t height, uint32_t items,
                               uint32_t rawRows, uint32_t topMissing, uint32_t kernelH, uint32_t rawPitch,
                               uint32_t prefix, uint32_t midPitch)
{
    Reg::RegTensor<uint8_t> zero;
    Reg::Duplicate(zero, static_cast<uint8_t>(0));
    const uint32_t rounded = (items + 31) / 32 * 32;
    const uint16_t rows = static_cast<uint16_t>(height), vectors = static_cast<uint16_t>((items + 255) / 256);
    for (uint16_t h = 0; h < rows; ++h) {
        const uint32_t row = static_cast<uint32_t>(h) * midPitch;
        ZeroSpan(mid + row, prefix, zero);
        const int32_t begin = static_cast<int32_t>(h) - static_cast<int32_t>(topMissing);
        const int32_t end = begin + static_cast<int32_t>(kernelH);
        const uint16_t first = static_cast<uint16_t>(begin > 0 ? begin : 0);
        const uint16_t stop = static_cast<uint16_t>(
            end < static_cast<int32_t>(rawRows) ? end : static_cast<int32_t>(rawRows));
        for (uint16_t v = 0; v < vectors; ++v) {
            const uint32_t off = static_cast<uint32_t>(v) * 256;
            uint32_t count = items - off < 256 ? items - off : 256;
            Reg::MaskReg valid = Reg::UpdateMask<uint8_t>(count);
            Reg::RegTensor<uint8_t> acc, value, next;
            acc = zero;
            for (uint16_t tap = first; tap < stop; ++tap) {
                Reg::LoadAlign(value, raw + static_cast<uint32_t>(tap) * rawPitch + off);
                Reg::Max(next, acc, value, valid);
                acc = next;
            }
            Reg::Select(acc, acc, zero, valid);
            uint32_t storeCount = rounded - off < 256 ? rounded - off : 256;
            Reg::MaskReg store = Reg::UpdateMask<uint8_t>(storeCount);
            Reg::StoreAlign(mid + row + prefix + off, acc, store);
        }
        ZeroSpan(mid + row + prefix + rounded, midPitch - prefix - rounded, zero);
    }
    // A short H task gets its guard immediately after its actual initialized rows.
    ZeroSpan(mid + height * midPitch, 256, zero);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}
__simd_vf__ inline void Width(__ubuf__ uint8_t* mid, __ubuf__ uint8_t* out, uint32_t height, uint32_t items,
                              uint32_t channels, uint32_t kernelW, uint32_t origin, uint32_t midPitch,
                              uint32_t outPitch)
{
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    Reg::RegTensor<uint8_t> zero;
    Reg::Duplicate(zero, static_cast<uint8_t>(0));
    const uint16_t rows = static_cast<uint16_t>(height), vectors = static_cast<uint16_t>((items + 255) / 256);
    const uint16_t taps = static_cast<uint16_t>(kernelW);
    const uint32_t rounded = (items + 31) / 32 * 32;
    for (uint16_t h = 0; h < rows; ++h) {
        const uint32_t srcRow = static_cast<uint32_t>(h) * midPitch + origin;
        const uint32_t dstRow = static_cast<uint32_t>(h) * outPitch;
        for (uint16_t v = 0; v < vectors; ++v) {
            const uint32_t off = static_cast<uint32_t>(v) * 256;
            uint32_t count = items - off < 256 ? items - off : 256;
            Reg::MaskReg valid = Reg::UpdateMask<uint8_t>(count);
            Reg::RegTensor<uint8_t> acc, value, next;
            acc = zero;
            for (uint16_t tap = 0; tap < taps; ++tap) {
                // Each independent stream resets LoadUnAlignPre inside Reg::Load.
                Reg::Load(value, mid + srcRow + off + static_cast<uint32_t>(tap) * channels);
                Reg::Max(next, acc, value, valid);
                acc = next;
            }
            Reg::Select(acc, acc, zero, valid);
            uint32_t storeCount = rounded - off < 256 ? rounded - off : 256;
            Reg::MaskReg store = Reg::UpdateMask<uint8_t>(storeCount);
            Reg::StoreAlign(out + dstRow + off, acc, store);
        }
    }
}
struct Tile {
    int64_t n, y, x, ht, wt, h0, w0, rows, iw, left, top;
};
__aicore__ inline Tile Describe(int64_t id, const MaxPoolExt2TilingData* t)
{
    Tile q;
    const int64_t spatial = t->u8HTiles * t->u8WTiles;
    q.n = id / spatial;
    const int64_t tile = id % spatial;
    q.y = (tile / t->u8WTiles) * t->u8Ht;
    q.x = (tile % t->u8WTiles) * t->u8Wt;
    q.ht = t->hOutDim - q.y < t->u8Ht ? t->hOutDim - q.y : t->u8Ht;
    q.wt = t->wOutDim - q.x < t->u8Wt ? t->wOutDim - q.x : t->u8Wt;
    q.h0 = q.y > t->tPad ? q.y - t->tPad : 0;
    q.w0 = q.x > t->lPad ? q.x - t->lPad : 0;
    const int64_t he = q.y + q.ht - t->tPad + t->kH - 1, we = q.x + q.wt - t->lPad + t->kW - 1;
    q.rows = (he < t->hInDim ? he : t->hInDim) - q.h0;
    q.iw = (we < t->wInDim ? we : t->wInDim) - q.w0;
    q.left = q.x < t->lPad ? t->lPad - q.x : 0;
    q.top = q.y < t->tPad ? t->tPad - q.y : 0;
    return q;
}
__aicore__ inline void CopyRaw(LocalTensor<uint8_t> dst, GlobalTensor<uint8_t> src, const Tile& q,
                               const MaxPoolExt2TilingData* t)
{
    const int64_t bytes = q.iw * t->cDim, rounded = (bytes + 31) / 32 * 32;
    DataCopyExtParams cp(static_cast<uint16_t>(q.rows), static_cast<uint32_t>(bytes), (t->wInDim - q.iw) * t->cDim,
                         (t->u8RawPitch - rounded) / 32, 0);
    DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
    DataCopyPad<uint8_t, PaddingMode::Normal>(dst, src[((q.n * t->hInDim + q.h0) * t->wInDim + q.w0) * t->cDim], cp,
                                              pad);
}
__aicore__ inline void Process(GM_ADDR x, GM_ADDR y, const MaxPoolExt2TilingData* t, TPipe* pipe)
{
    // Physical owners: raw[0], raw[1], mid[2], out[3].
    TBuf<TPosition::VECIN> raw0, raw1;
    TBuf<TPosition::VECCALC> midBuffer;
    TBuf<TPosition::VECOUT> outBuffer;
    pipe->InitBuffer(raw0, static_cast<uint32_t>(t->u8RawBytes));
    pipe->InitBuffer(raw1, static_cast<uint32_t>(t->u8RawBytes));
    pipe->InitBuffer(midBuffer, static_cast<uint32_t>(t->u8MidBytes));
    pipe->InitBuffer(outBuffer, static_cast<uint32_t>(t->u8OutBytes));
    LocalTensor<uint8_t> raw[2] = {raw0.Get<uint8_t>(), raw1.Get<uint8_t>()};
    auto mid = midBuffer.Get<uint8_t>(), out = outBuffer.Get<uint8_t>();
    auto* r0 = reinterpret_cast<__ubuf__ uint8_t*>(raw[0].GetPhyAddr());
    auto* r1 = reinterpret_cast<__ubuf__ uint8_t*>(raw[1].GetPhyAddr());
    auto* mp = reinterpret_cast<__ubuf__ uint8_t*>(mid.GetPhyAddr());
    auto* op = reinterpret_cast<__ubuf__ uint8_t*>(out.GetPhyAddr());
    const event_t ready[2] = {static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE2_V>()),
                              static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE2_V>())};
    const event_t consumed[2] = {static_cast<event_t>(pipe->AllocEventID<HardEvent::V_MTE2>()),
                                 static_cast<event_t>(pipe->AllocEventID<HardEvent::V_MTE2>())};
    const auto phase = static_cast<event_t>(pipe->AllocEventID<HardEvent::V_S>());
    const auto outReady = static_cast<event_t>(pipe->AllocEventID<HardEvent::V_MTE3>());
    const auto outConsumed = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE3_V>());
    asc_vf_call<InitializeRaw>(r0, r1, static_cast<uint32_t>(t->u8RawBytes));
    SetFlag<HardEvent::V_S>(phase);
    WaitFlag<HardEvent::V_S>(phase);
    SetFlag<HardEvent::V_MTE2>(consumed[0]);
    SetFlag<HardEvent::V_MTE2>(consumed[1]);
    bool outputPending = false;
    GlobalTensor<uint8_t> input, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(x));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y));
    const int64_t core = GetBlockIdx(), first = core * t->u8TaskFactor + (core < t->u8TaskTail ? core : t->u8TaskTail);
    const int64_t tasks = t->u8TaskFactor + (core < t->u8TaskTail ? 1 : 0);
    if (tasks > 0) {
        WaitFlag<HardEvent::V_MTE2>(consumed[0]);
        CopyRaw(raw[0], input, Describe(first, t), t);
        SetFlag<HardEvent::MTE2_V>(ready[0]);
    }
    for (int64_t task = 0; task < tasks; ++task) {
        const uint32_t slot = static_cast<uint32_t>(task % 2), next = 1 - slot;
        const Tile q = Describe(first + task, t);
        WaitFlag<HardEvent::MTE2_V>(ready[slot]);
        if (task + 1 < tasks) {
            WaitFlag<HardEvent::V_MTE2>(consumed[next]);
            CopyRaw(raw[next], input, Describe(first + task + 1, t), t);
            SetFlag<HardEvent::MTE2_V>(ready[next]);
        }
        asc_vf_call<Height>(slot == 0 ? r0 : r1, mp, static_cast<uint32_t>(q.ht), static_cast<uint32_t>(q.iw * t->cDim),
                            static_cast<uint32_t>(q.rows), static_cast<uint32_t>(q.top), static_cast<uint32_t>(t->kH),
                            static_cast<uint32_t>(t->u8RawPitch), static_cast<uint32_t>(t->u8MidPrefix),
                            static_cast<uint32_t>(t->u8MidPitch));
        SetFlag<HardEvent::V_S>(phase);
        WaitFlag<HardEvent::V_S>(phase);
        SetFlag<HardEvent::V_MTE2>(consumed[slot]);
        if (outputPending) {
            WaitFlag<HardEvent::MTE3_V>(outConsumed);
            outputPending = false;
        }
        asc_vf_call<Width>(mp, op, static_cast<uint32_t>(q.ht), static_cast<uint32_t>(q.wt * t->cDim),
                           static_cast<uint32_t>(t->cDim), static_cast<uint32_t>(t->kW),
                           static_cast<uint32_t>(t->u8MidPrefix - q.left * t->cDim),
                           static_cast<uint32_t>(t->u8MidPitch), static_cast<uint32_t>(t->u8OutPitch));
        SetFlag<HardEvent::V_MTE3>(outReady);
        WaitFlag<HardEvent::V_MTE3>(outReady);
        const int64_t bytes = q.wt * t->cDim, rounded = (bytes + 31) / 32 * 32;
        DataCopyExtParams cp(static_cast<uint16_t>(q.ht), static_cast<uint32_t>(bytes), (t->u8OutPitch - rounded) / 32,
                             (t->wOutDim - q.wt) * t->cDim, 0);
        DataCopyPad<uint8_t, PaddingMode::Normal>(output[((q.n * t->hOutDim + q.y) * t->wOutDim + q.x) * t->cDim], out,
                                                  cp);
        SetFlag<HardEvent::MTE3_V>(outConsumed);
        outputPending = true;
    }
    WaitFlag<HardEvent::V_MTE2>(consumed[0]);
    WaitFlag<HardEvent::V_MTE2>(consumed[1]);
    if (outputPending) {
        WaitFlag<HardEvent::MTE3_V>(outConsumed);
    }
    pipe->ReleaseEventID<HardEvent::MTE2_V>(ready[0]);
    pipe->ReleaseEventID<HardEvent::MTE2_V>(ready[1]);
    pipe->ReleaseEventID<HardEvent::V_MTE2>(consumed[0]);
    pipe->ReleaseEventID<HardEvent::V_MTE2>(consumed[1]);
    pipe->ReleaseEventID<HardEvent::V_S>(phase);
    pipe->ReleaseEventID<HardEvent::V_MTE3>(outReady);
    pipe->ReleaseEventID<HardEvent::MTE3_V>(outConsumed);
}
} // namespace NsMaxPoolExt2NativeU8
#endif
