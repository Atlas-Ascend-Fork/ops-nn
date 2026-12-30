/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_NN_DEPTHWISE_CONV1D_ARCH35_H
#define OPS_NN_DEPTHWISE_CONV1D_ARCH35_H

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"

namespace DepthwiseConv1dArch35 {

#ifdef __CCE_AICORE__
using namespace AscendC;

__aicore__ inline uint32_t Smaller(uint32_t a, uint32_t b) { return a < b ? a : b; }

// Match the cube HF32 operand conversion (round to nearest, ties to even).
// Bias and accumulation retain full FP32 precision.
template <class T>
__simt_callee__ __aicore__ inline float Operand(T value, uint32_t hf32)
{
    if constexpr (sizeof(T) == 4) {
        union {
            float f;
            uint32_t bits;
        } v;
        v.f = value;
        if (hf32 && (v.bits & 0x7f800000U) != 0x7f800000U) {
            v.bits = (v.bits + 4095U + ((v.bits >> 13) & 1U)) & 0xffffe000U;
        }
        return v.f;
    }
    return static_cast<float>(value);
}

template <class T>
__simt_vf__ LAUNCH_BOUND(128) __aicore__
    inline void PairRows(__gm__ T* input, __gm__ T* weight, __gm__ T* bias, __gm__ T* output, uint32_t rows,
                         uint32_t channels, uint32_t length, uint32_t biased, uint32_t hf32, uint32_t block,
                         uint32_t blocks)
{
    for (uint32_t row = block * 128 + threadIdx.x; row < rows; row += blocks * 128) {
        const uint32_t c = row < channels ? row : row % channels;
        const uint32_t x = row * length;
        const float a = Operand(input[x], hf32);
        const float b = Operand(input[x + 1], hf32);
        const float d = Operand(input[x + 2], hf32);
        const float e = Operand(input[x + 3], hf32);
        const float w0 = Operand(weight[c * 4], hf32);
        const float w1 = Operand(weight[c * 4 + 1], hf32);
        const float w2 = Operand(weight[c * 4 + 2], hf32);
        const float w3 = Operand(weight[c * 4 + 3], hf32);
        const float shift = biased ? static_cast<float>(bias[c]) : 0.0f;
        const uint32_t y = row * (length - 3);
        output[y] = static_cast<T>(a * w0 + b * w1 + d * w2 + e * w3 + shift);
        if (length == 5) {
            const float last = Operand(input[x + 4], hf32);
            output[y + 1] = static_cast<T>(b * w0 + d * w1 + e * w2 + last * w3 + shift);
        }
    }
}

using Reg::RegTensor;
constexpr Reg::CastTrait widen = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                  RoundMode::UNKNOWN};
constexpr Reg::CastTrait narrow = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                   RoundMode::CAST_RINT};

template <class T>
__simd_callee__ inline void Broadcast(RegTensor<float>& dst, __ubuf__ T* ptr, Reg::MaskReg& mask)
{
    if constexpr (sizeof(T) == 4) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(dst, ptr);
    } else {
        RegTensor<bfloat16_t> value;
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_BRC_B16>(value, ptr);
        Reg::Cast<float, bfloat16_t, widen>(dst, value, mask);
    }
}

// Round once per tile before a sample participates in several windows.
__simd_vf__ inline void RoundInputs(__ubuf__ uint32_t* ptr, uint16_t vectors)
{
    RegTensor<uint32_t> raw;
    RegTensor<uint32_t> rounded;
    RegTensor<uint32_t> low;
    RegTensor<uint32_t> keep;
    RegTensor<uint32_t> one;
    RegTensor<uint32_t> exp;
    RegTensor<uint32_t> exponent;
    auto mask = Reg::CreateMask<uint32_t>();
    Reg::Duplicate(keep, 0xffffe000U, mask);
    Reg::Duplicate(one, 1U, mask);
    Reg::Duplicate(exp, 0x7f800000U, mask);
    for (uint16_t i = 0; i < vectors; ++i) {
        Reg::LoadAlign(raw, ptr + i * 64);
        Reg::ShiftRights(low, raw, static_cast<int16_t>(13), mask);
        Reg::And(low, low, one, mask);
        Reg::Adds(rounded, raw, 4095U, mask);
        Reg::Add(rounded, rounded, low, mask);
        Reg::And(rounded, rounded, keep, mask);
        Reg::And(exponent, raw, exp, mask);
        Reg::MaskReg finite;
        Reg::Compare<uint32_t, CMPMODE::NE>(finite, exponent, exp, mask);
        Reg::StoreAlign(ptr + i * 64, rounded, finite);
    }
}

template <class T>
__simd_callee__ inline void Sample(RegTensor<float>& sample, __ubuf__ T* ptr, Reg::MaskReg& mask)
{
    Reg::UnalignRegForLoad unaligned;
    Reg::LoadUnAlignPre(unaligned, ptr);
    if constexpr (sizeof(T) == 4) {
        Reg::LoadUnAlign(sample, unaligned, ptr);
    } else {
        RegTensor<bfloat16_t> raw;
        RegTensor<bfloat16_t> unpacked;
        Reg::LoadUnAlign(raw, unaligned, ptr);
        Reg::UnPack((RegTensor<uint32_t>&)unpacked, (RegTensor<uint16_t>&)raw);
        Reg::Cast<float, bfloat16_t, widen>(sample, unpacked, mask);
    }
}

template <class T, int K, bool HasBias>
__simd_vf__ inline void FilterRows(__ubuf__ T* x, __ubuf__ T* w, __ubuf__ T* b, __ubuf__ T* y, uint16_t rows,
                                   uint16_t vectors, uint32_t pitch, uint16_t taps, uint32_t dilation)
{
    RegTensor<float> sum;
    RegTensor<float> sample;
    RegTensor<float> factor;
    RegTensor<float> offset;
    RegTensor<float> w0;
    RegTensor<float> w1;
    RegTensor<float> w2;
    RegTensor<float> w3;
    Reg::MaskReg mask = Reg::CreateMask<float>();
    for (uint16_t r = 0; r < rows; ++r) {
        if constexpr (HasBias) {
            Broadcast(offset, b + r, mask);
        }
        if constexpr (K == 4 || K == 3) {
            Broadcast(w0, w + r * K, mask);
            Broadcast(w1, w + r * K + 1, mask);
            Broadcast(w2, w + r * K + 2, mask);
            if constexpr (K == 4) {
                Broadcast(w3, w + r * K + 3, mask);
            }
        }
        for (uint16_t i = 0; i < vectors; ++i) {
            auto ptr = x + r * pitch + i * 64;
            if constexpr (K == 4 || K == 3) {
                RegTensor<float> x0;
                RegTensor<float> x1;
                RegTensor<float> x2;
                RegTensor<float> x3;
                Sample(x0, ptr, mask);
                Sample(x1, ptr + dilation, mask);
                Sample(x2, ptr + 2 * dilation, mask);
                Reg::Mul(sum, x0, w0, mask);
                Reg::MulAddDst(sum, x1, w1, mask);
                Reg::MulAddDst(sum, x2, w2, mask);
                if constexpr (K == 4) {
                    Sample(x3, ptr + 3 * dilation, mask);
                    Reg::MulAddDst(sum, x3, w3, mask);
                }
            } else {
                Reg::Duplicate(sum, 0.0f, mask);
                for (uint16_t k = 0; k < taps; ++k) {
                    Sample(sample, ptr + k * dilation, mask);
                    Broadcast(factor, w + r * taps + k, mask);
                    Reg::MulAddDst(sum, sample, factor, mask);
                }
            }
            if constexpr (HasBias) {
                Reg::Add(sum, sum, offset, mask);
            }
            auto dst = y + (r * vectors + i) * 64;
            if constexpr (sizeof(T) == 4) {
                Reg::StoreAlign(dst, sum, mask);
            } else {
                RegTensor<bfloat16_t> result;
                Reg::Cast<bfloat16_t, float, narrow>(result, sum, mask);
                Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(dst, result, mask);
            }
        }
    }
}

template <int K, class T>
__aicore__ inline void DispatchRows(__ubuf__ T* x, __ubuf__ T* w, __ubuf__ T* b, __ubuf__ T* y, uint16_t rows,
                                    uint16_t vectors, uint32_t pitch, uint16_t taps, uint32_t dilation, bool hasBias)
{
    if (hasBias) {
        asc_vf_call<FilterRows<T, K, true>>(x, w, b, y, rows, vectors, pitch, taps, dilation);
    } else {
        asc_vf_call<FilterRows<T, K, false>>(x, w, b, y, rows, vectors, pitch, taps, dilation);
    }
}

template <class T>
class Rows {
    static constexpr uint32_t bytes = sizeof(T);
    static constexpr uint32_t align = 32 / bytes;
    TQue<QuePosition::VECIN, 2> in;
    TQue<QuePosition::VECOUT, 2> out;
    GlobalTensor<T> x;
    GlobalTensor<T> w;
    GlobalTensor<T> b;
    GlobalTensor<T> y;

public:
    template <class Shape>
    __aicore__ inline void Run(TPipe& pipe, GM_ADDR input, GM_ADDR weight, GM_ADDR bias, GM_ADDR output, const Shape& t)
    {
        x.SetGlobalBuffer((__gm__ T*)input);
        w.SetGlobalBuffer((__gm__ T*)weight);
        b.SetGlobalBuffer((__gm__ T*)bias);
        y.SetGlobalBuffer((__gm__ T*)output);
        const uint32_t depth = t.tiles <= GetBlockNum() ? 1 : 2;
        const uint32_t capacity = 24576 / depth;
        // Reserve a guard vector for the unaligned load at the end of the last row.
        const uint32_t weightOffset = capacity + 128;
        const uint32_t biasOffset = weightOffset + 128 * 16;
        pipe.InitBuffer(in, depth, (biasOffset + 128) * bytes);
        pipe.InitBuffer(out, depth, capacity * bytes);
        const uint32_t channels = t.channels;
        const uint32_t length = t.length;
        const uint32_t width = t.outLength;
        const uint32_t tileWidth = t.tileWidth;
        const uint32_t tileRows = t.tileRows;
        const uint32_t pad = t.pad;
        const uint32_t taps = t.taps;
        const uint32_t timeTiles = (width + 4095) / 4096;
        const uint32_t extra = width - timeTiles * tileWidth;
        const uint32_t channelTiles = (channels + tileRows - 1) / tileRows;
        for (uint32_t tile = GetBlockIdx(); tile < t.tiles; tile += GetBlockNum()) {
            const uint32_t slice = tile % timeTiles;
            const uint32_t start = slice * tileWidth + Smaller(slice, extra);
            const uint32_t group = tile / timeTiles;
            const uint32_t channel = group % channelTiles * tileRows;
            const uint32_t row = group / channelTiles * channels + channel;
            const uint16_t rows = static_cast<uint16_t>(Smaller(tileRows, channels - channel));
            const uint32_t count = tileWidth + (slice < extra);
            const uint32_t span = count + (taps - 1) * t.dilation;
            const uint32_t left = start == 0 ? pad : 0;
            const uint32_t right = start + count == width ? pad : 0;
            const uint32_t valid = span - left - right;
            const uint32_t pitch = (span + align - 1) / align * align;
            const uint16_t vectors = (count + 63) / 64;

            auto local = in.AllocTensor<T>();
            DataCopyExtParams read{rows, valid * bytes, (length - valid) * bytes, 0, 0};
            DataCopyPadExtParams<T> padding{true, static_cast<uint8_t>(left), static_cast<uint8_t>(right), 0};
            DataCopyPad(local, x[row * length + start + left - pad], read, padding);
            DataCopyPad(local[weightOffset], w[channel * taps], DataCopyExtParams{1, rows * taps * bytes, 0, 0, 0},
                        DataCopyPadExtParams<T>{});
            if (t.hasBias) {
                DataCopyPad(local[biasOffset], b[channel], DataCopyExtParams{1, rows * bytes, 0, 0, 0},
                            DataCopyPadExtParams<T>{});
            }
            in.EnQue(local);
            auto src = in.DeQue<T>();
            auto dst = out.AllocTensor<T>();
            auto ptr = (__ubuf__ T*)src.GetPhyAddr();
            if constexpr (sizeof(T) == 4) {
                if (t.hf32) {
                    asc_vf_call<RoundInputs>((__ubuf__ uint32_t*)ptr, static_cast<uint16_t>((rows * pitch + 63) / 64));
                    asc_vf_call<RoundInputs>((__ubuf__ uint32_t*)(ptr + weightOffset),
                                             static_cast<uint16_t>((rows * taps + 63) / 64));
                    PipeBarrier<PIPE_V>();
                }
            }
            auto target = (__ubuf__ T*)dst.GetPhyAddr();
            const uint32_t dilation = t.dilation;
            auto filter = ptr + weightOffset;
            auto biasPtr = ptr + biasOffset;
            if (taps == 4) {
                DispatchRows<4>(ptr, filter, biasPtr, target, rows, vectors, pitch, 4, dilation, t.hasBias);
            } else if (taps == 3) {
                DispatchRows<3>(ptr, filter, biasPtr, target, rows, vectors, pitch, 3, dilation, t.hasBias);
            } else {
                DispatchRows<0>(ptr, filter, biasPtr, target, rows, vectors, pitch, static_cast<uint16_t>(taps),
                                dilation, t.hasBias);
            }
            in.FreeTensor(src);
            out.EnQue(dst);
            auto ready = out.DeQue<T>();
            const uint32_t gap = vectors * 64 / align - (count + align - 1) / align;
            DataCopyPad(y[row * width + start], ready,
                        DataCopyExtParams{rows, count * bytes, gap, (width - count) * bytes, 0});
            out.FreeTensor(ready);
        }
    }
};

// Compute adjacent samples together. Scatter a packed pair per channel directly
// into the output queue, so the final DMA writes contiguous NCL rows.
__simd_callee__ inline void LoadChannels(RegTensor<float>& dst, __ubuf__ bfloat16_t* src, Reg::MaskReg& mask)
{
    RegTensor<bfloat16_t> raw;
    Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(raw, src);
    Reg::Cast<float, bfloat16_t, widen>(dst, raw, mask);
}

__simd_callee__ inline void LoadTap(RegTensor<float>& dst, __ubuf__ bfloat16_t* src, RegTensor<uint16_t>& index,
                                    Reg::MaskReg& lanes, Reg::MaskReg& mask)
{
    RegTensor<bfloat16_t> raw;
    RegTensor<bfloat16_t> unpacked;
    Reg::Gather(raw, src, index, lanes);
    Reg::UnPack((RegTensor<uint32_t>&)unpacked, (RegTensor<uint16_t>&)raw);
    Reg::Cast<float, bfloat16_t, widen>(dst, unpacked, mask);
}

// One contiguous DMA per operand for a full tile of four-tap filters.
// Each lane computes both outputs from five samples, reusing all four weights.
template <bool HasBias>
__simd_vf__ inline void ShortPairs(__ubuf__ bfloat16_t* x, __ubuf__ bfloat16_t* w, __ubuf__ bfloat16_t* b,
                                   __ubuf__ bfloat16_t* y)
{
    Reg::MaskReg mask = Reg::CreateMask<float>();
    Reg::MaskReg all = Reg::CreateMask<uint16_t>();
    uint32_t count = 64;
    Reg::MaskReg lanes = Reg::UpdateMask<uint16_t>(count);
    RegTensor<int16_t> lane;
    RegTensor<int16_t> dataIdx;
    RegTensor<int16_t> tapIdx;
    Reg::Arange(lane, 0);
    Reg::Muls(dataIdx, lane, static_cast<int16_t>(5), lanes);
    Reg::Muls(tapIdx, lane, static_cast<int16_t>(4), lanes);
    for (uint16_t i = 0; i < 4; ++i) {
        auto data = x + i * 320;
        auto filter = w + i * 256;
        RegTensor<float> x0;
        RegTensor<float> x1;
        RegTensor<float> x2;
        RegTensor<float> x3;
        RegTensor<float> x4;
        RegTensor<float> w0;
        RegTensor<float> w1;
        RegTensor<float> w2;
        RegTensor<float> w3;
        LoadTap(x0, data, (RegTensor<uint16_t>&)dataIdx, lanes, mask);
        LoadTap(x1, data + 1, (RegTensor<uint16_t>&)dataIdx, lanes, mask);
        LoadTap(x2, data + 2, (RegTensor<uint16_t>&)dataIdx, lanes, mask);
        LoadTap(x3, data + 3, (RegTensor<uint16_t>&)dataIdx, lanes, mask);
        LoadTap(x4, data + 4, (RegTensor<uint16_t>&)dataIdx, lanes, mask);
        LoadTap(w0, filter, (RegTensor<uint16_t>&)tapIdx, lanes, mask);
        LoadTap(w1, filter + 1, (RegTensor<uint16_t>&)tapIdx, lanes, mask);
        LoadTap(w2, filter + 2, (RegTensor<uint16_t>&)tapIdx, lanes, mask);
        LoadTap(w3, filter + 3, (RegTensor<uint16_t>&)tapIdx, lanes, mask);
        RegTensor<float> even;
        RegTensor<float> odd;
        Reg::Mul(even, x0, w0, mask);
        Reg::Mul(odd, x1, w0, mask);
        Reg::MulAddDst(even, x1, w1, mask);
        Reg::MulAddDst(odd, x2, w1, mask);
        Reg::MulAddDst(even, x2, w2, mask);
        Reg::MulAddDst(odd, x3, w2, mask);
        Reg::MulAddDst(even, x3, w3, mask);
        Reg::MulAddDst(odd, x4, w3, mask);
        if constexpr (HasBias) {
            RegTensor<float> offset;
            LoadChannels(offset, b + i * 64, mask);
            Reg::Add(even, even, offset, mask);
            Reg::Add(odd, odd, offset, mask);
        }
        RegTensor<bfloat16_t> e;
        RegTensor<bfloat16_t> o;
        RegTensor<uint16_t> a;
        RegTensor<uint16_t> d;
        RegTensor<uint16_t> packed;
        RegTensor<uint16_t> unused;
        Reg::Cast<bfloat16_t, float, narrow>(e, even, mask);
        Reg::Cast<bfloat16_t, float, narrow>(o, odd, mask);
        Reg::Pack(a, (RegTensor<uint32_t>&)e);
        Reg::Pack(d, (RegTensor<uint32_t>&)o);
        Reg::Interleave(packed, unused, a, d);
        Reg::StoreAlign((__ubuf__ uint16_t*)y + i * 128, packed, all);
    }
}

__aicore__ inline void RunShort(GM_ADDR input, GM_ADDR weight, GM_ADDR bias, GM_ADDR output, uint32_t biased)
{
    using T = bfloat16_t;
    const uint32_t c = GetBlockIdx() * 256;
    GlobalTensor<T> x;
    GlobalTensor<T> w;
    GlobalTensor<T> b;
    GlobalTensor<T> y;
    x.SetGlobalBuffer((__gm__ T*)input + c * 5);
    w.SetGlobalBuffer((__gm__ T*)weight + c * 4);
    b.SetGlobalBuffer((__gm__ T*)bias + c);
    y.SetGlobalBuffer((__gm__ T*)output + c * 2);
    LocalTensor<T> local(TPosition::VECIN, 0, 2560);
    LocalTensor<T> result(TPosition::VECOUT, 2560 * sizeof(T), 512);
    DataCopy(local, x, 1280);
    DataCopy(local[1280], w, 1024);
    if (biased) {
        DataCopy(local[2304], b, 256);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    auto ptr = (__ubuf__ T*)local.GetPhyAddr();
    auto target = (__ubuf__ T*)result.GetPhyAddr();
    if (biased) {
        asc_vf_call<ShortPairs<true>>(ptr, ptr + 1280, ptr + 2304, target);
    } else {
        asc_vf_call<ShortPairs<false>>(ptr, ptr + 1280, ptr + 2304, target);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(y, result, 512);
}

constexpr uint32_t streamChannels = 128;
constexpr uint32_t streamWidth = 128;
constexpr uint32_t streamPitch = streamWidth + 16;

template <bool HasBias>
__simd_vf__ inline void FilterChannels(__ubuf__ bfloat16_t* x, __ubuf__ bfloat16_t* w, __ubuf__ bfloat16_t* b,
                                       __ubuf__ uint32_t* y, uint16_t pairs)
{
    Reg::MaskReg mask = Reg::CreateMask<float>();
    uint32_t count = 64;
    Reg::MaskReg lanes = Reg::UpdateMask<uint16_t>(count);
    RegTensor<int32_t> lane;
    RegTensor<int32_t> dstIndex;
    RegTensor<int16_t> lane16;
    RegTensor<int16_t> tapIndex;
    Reg::Arange(lane, 0);
    Reg::Muls(dstIndex, lane, static_cast<int32_t>(streamPitch / 2), mask);
    Reg::Arange(lane16, 0);
    Reg::Muls(tapIndex, lane16, static_cast<int16_t>(4), lanes);
    for (uint16_t group = 0; group < streamChannels / 64; ++group) {
        RegTensor<float> w0;
        RegTensor<float> w1;
        RegTensor<float> w2;
        RegTensor<float> w3;
        RegTensor<float> offset;
        auto weight = w + group * 256;
        LoadTap(w0, weight, (RegTensor<uint16_t>&)tapIndex, lanes, mask);
        LoadTap(w1, weight + 1, (RegTensor<uint16_t>&)tapIndex, lanes, mask);
        LoadTap(w2, weight + 2, (RegTensor<uint16_t>&)tapIndex, lanes, mask);
        LoadTap(w3, weight + 3, (RegTensor<uint16_t>&)tapIndex, lanes, mask);
        if constexpr (HasBias) {
            LoadChannels(offset, b + group * 64, mask);
        }
        for (uint16_t i = 0; i < pairs; ++i) {
            auto ptr = x + i * 2 * streamChannels + group * 64;
            RegTensor<float> x0;
            RegTensor<float> x1;
            RegTensor<float> x2;
            RegTensor<float> x3;
            RegTensor<float> x4;
            RegTensor<float> even;
            RegTensor<float> odd;
            LoadChannels(x0, ptr, mask);
            LoadChannels(x1, ptr + streamChannels, mask);
            LoadChannels(x2, ptr + 2 * streamChannels, mask);
            LoadChannels(x3, ptr + 3 * streamChannels, mask);
            LoadChannels(x4, ptr + 4 * streamChannels, mask);
            Reg::Mul(even, x0, w0, mask);
            Reg::Mul(odd, x1, w0, mask);
            Reg::MulAddDst(even, x1, w1, mask);
            Reg::MulAddDst(odd, x2, w1, mask);
            Reg::MulAddDst(even, x2, w2, mask);
            Reg::MulAddDst(odd, x3, w2, mask);
            Reg::MulAddDst(even, x3, w3, mask);
            Reg::MulAddDst(odd, x4, w3, mask);
            if constexpr (HasBias) {
                Reg::Add(even, even, offset, mask);
                Reg::Add(odd, odd, offset, mask);
            }
            RegTensor<bfloat16_t> e;
            RegTensor<bfloat16_t> o;
            RegTensor<uint16_t> a;
            RegTensor<uint16_t> d;
            RegTensor<uint16_t> packed;
            RegTensor<uint16_t> unused;
            Reg::Cast<bfloat16_t, float, narrow>(e, even, mask);
            Reg::Cast<bfloat16_t, float, narrow>(o, odd, mask);
            Reg::Pack(a, (RegTensor<uint32_t>&)e);
            Reg::Pack(d, (RegTensor<uint32_t>&)o);
            Reg::Interleave(packed, unused, a, d);
            Reg::Scatter(y + group * 64 * (streamPitch / 2) + i, (RegTensor<uint32_t>&)packed,
                         (RegTensor<uint32_t>&)dstIndex, mask);
        }
    }
}

class ChannelStream {
    using T = bfloat16_t;
    TQue<QuePosition::VECIN, 2> in;
    TQue<QuePosition::VECOUT, 2> out;
    GlobalTensor<T> x;
    GlobalTensor<T> w;
    GlobalTensor<T> b;
    GlobalTensor<T> y;
    static constexpr uint32_t weightOffset = (streamWidth + 3) * streamChannels;
    static constexpr uint32_t biasOffset = weightOffset + 4 * streamChannels;

public:
    template <class Shape>
    __aicore__ inline void Run(TPipe& pipe, GM_ADDR input, GM_ADDR weight, GM_ADDR bias, GM_ADDR output, const Shape& t)
    {
        x.SetGlobalBuffer((__gm__ T*)input);
        w.SetGlobalBuffer((__gm__ T*)weight);
        b.SetGlobalBuffer((__gm__ T*)bias);
        y.SetGlobalBuffer((__gm__ T*)output);
        pipe.InitBuffer(in, 2, (biasOffset + streamChannels) * sizeof(T));
        pipe.InitBuffer(out, 2, streamChannels * streamPitch * sizeof(T));
        const uint32_t channels = t.channels;
        const uint32_t length = t.length;
        const uint32_t width = t.outLength;
        const uint32_t pad = t.pad;
        const uint32_t groups = channels / streamChannels;
        const uint32_t slices = (width + streamWidth - 1) / streamWidth;
        for (uint32_t tile = GetBlockIdx(); tile < t.tiles; tile += GetBlockNum()) {
            const uint32_t channel = (tile % groups) * streamChannels;
            const uint32_t start = (tile / groups % slices) * streamWidth;
            const uint32_t batch = tile / groups / slices;
            const uint32_t count = Smaller(streamWidth, width - start);
            const uint32_t left = start == 0 ? pad : 0;
            const uint32_t first = start + left - pad;
            const uint32_t valid = Smaller(count + 3 - left, length - first);
            const uint32_t right = count + 3 - left - valid;
            auto local = in.AllocTensor<T>();
            DataCopyPad(local[left * streamChannels], x[(batch * length + first) * channels + channel],
                        DataCopyExtParams{static_cast<uint16_t>(valid), streamChannels * 2,
                                          (channels - streamChannels) * 2, 0, 0},
                        DataCopyPadExtParams<T>{});
            DataCopy(local[weightOffset], w[channel * 4], streamChannels * 4);
            if (t.hasBias) {
                DataCopy(local[biasOffset], b[channel], streamChannels);
            }
            in.EnQue(local);
            auto src = in.DeQue<T>();
            if (left || right) {
                auto raw = src.ReinterpretCast<uint16_t>();
                if (left) {
                    Duplicate(raw, static_cast<uint16_t>(0), left * streamChannels);
                }
                if (right) {
                    Duplicate(raw[(left + valid) * streamChannels], static_cast<uint16_t>(0), right * streamChannels);
                }
                PipeBarrier<PIPE_V>();
            }
            auto dst = out.AllocTensor<T>();
            auto ptr = (__ubuf__ T*)src.GetPhyAddr();
            auto target = (__ubuf__ uint32_t*)dst.GetPhyAddr();
            const uint16_t pairs = static_cast<uint16_t>((count + 1) / 2);
            if (t.hasBias) {
                asc_vf_call<FilterChannels<true>>(ptr, ptr + weightOffset, ptr + biasOffset, target, pairs);
            } else {
                asc_vf_call<FilterChannels<false>>(ptr, ptr + weightOffset, ptr + biasOffset, target, pairs);
            }
            in.FreeTensor(src);
            out.EnQue(dst);
            auto ready = out.DeQue<T>();
            DataCopyPad(y[(batch * channels + channel) * width + start], ready,
                        DataCopyExtParams{streamChannels, count * 2, streamPitch / 16 - (count + 15) / 16,
                                          (width - count) * 2, 0});
            out.FreeTensor(ready);
        }
    }
};

#endif // __CCE_AICORE__
} // namespace DepthwiseConv1dArch35

#endif // OPS_NN_DEPTHWISE_CONV1D_ARCH35_H
