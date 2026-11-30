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
 * \file in_training_update_grad_gamma_beta.cpp
 * \brief Ascend 950 kernel entry.
 */

#include "arch35/in_training_update_grad_gamma_beta_base.h"
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ == 3510
#include "simt_api/common_functions.h"
#include "simt_api/device_functions.h"

namespace NsINTrainingUpdateGradGammaBeta {
constexpr uint32_t FLOAT_INF_BITS = 0x7f800000U;
constexpr uint32_t SUM_WORDS = 12;
struct WideSum {
    uint32_t words[SUM_WORDS]{};
    bool positiveInf{false};
    bool negativeInf{false};
    bool nan{false};

    __simt_callee__ inline void AddWord(uint32_t index, uint32_t value, bool negative)
    {
        for (; index < SUM_WORDS && value != 0; ++index) {
            const uint32_t previous = words[index];
            words[index] = negative ? previous - value : previous + value;
            value = negative ? static_cast<uint32_t>(previous < value) : static_cast<uint32_t>(words[index] < previous);
        }
    }

    __simt_callee__ inline void AddBits(uint32_t bits)
    {
        const uint32_t exponent = (bits >> 23U) & 255U;
        const uint32_t fraction = bits & 0x7fffffU;
        const bool negative = (bits >> 31U) != 0;
        if (exponent == 255U) {
            nan |= fraction != 0;
            positiveInf |= fraction == 0 && !negative;
            negativeInf |= fraction == 0 && negative;
            return;
        }
        const uint32_t mantissa = fraction | (exponent == 0 ? 0U : 0x800000U);
        const uint32_t shift = exponent == 0 ? 0U : exponent - 1U;
        const uint32_t index = shift / 32U;
        const uint64_t shifted = static_cast<uint64_t>(mantissa) << (shift % 32U);
        AddWord(index, static_cast<uint32_t>(shifted), negative);
        AddWord(index + 1U, static_cast<uint32_t>(shifted >> 32U), negative);
    }

    __simt_callee__ inline uint32_t Bit(uint32_t position) const
    {
        return (words[position / 32U] >> (position % 32U)) & 1U;
    }

    __simt_callee__ inline uint32_t RoundBits()
    {
        if (nan || (positiveInf && negativeInf)) {
            return 0x7fc00000U;
        }
        if (positiveInf || negativeInf) {
            return FLOAT_INF_BITS | (negativeInf ? 0x80000000U : 0U);
        }
        const uint32_t sign = words[SUM_WORDS - 1U] & 0x80000000U;
        if (sign != 0) {
            uint64_t carry = 1;
            for (uint32_t i = 0; i < SUM_WORDS; ++i) {
                const uint64_t value = static_cast<uint64_t>(~words[i]) + carry;
                words[i] = static_cast<uint32_t>(value);
                carry = value >> 32U;
            }
        }
        int32_t top = static_cast<int32_t>(SUM_WORDS * 32U) - 1;
        while (top >= 0 && Bit(static_cast<uint32_t>(top)) == 0) {
            --top;
        }
        if (top < 0) {
            return 0;
        }
        if (top < 23) {
            return sign | words[0]; // Exact subnormal, including its sign.
        }
        if (top > 276) {
            return sign | FLOAT_INF_BITS;
        }
        uint32_t shift = static_cast<uint32_t>(top) - 23U;
        const uint32_t word = shift / 32U;
        const uint64_t pair = static_cast<uint64_t>(words[word]) | (static_cast<uint64_t>(words[word + 1U]) << 32U);
        uint32_t mantissa = static_cast<uint32_t>(pair >> (shift % 32U));
        if (shift != 0 && Bit(shift - 1U) != 0) {
            bool sticky = false;
            for (uint32_t bit = 0; bit + 1U < shift; ++bit) {
                sticky |= Bit(bit) != 0;
            }
            mantissa += static_cast<uint32_t>(sticky || (mantissa & 1U) != 0);
        }
        if (mantissa == 0x1000000U) {
            mantissa >>= 1U;
            ++shift;
        }
        const uint32_t exponent = shift + 1U;
        return sign | (exponent >= 255U ? FLOAT_INF_BITS : ((exponent << 23U) | (mantissa & 0x7fffffU)));
    }
};

struct ExactPair {
    float high;
    float low;
    float bound;

    __simt_callee__ inline void Add(float value)
    {
        const float total = high + value;
        const float delta = total - high;
        const float residual = (high - (total - delta)) + (value - delta);
        const float updated = low + residual;
        const float shift = updated - low;
        const float lost = (low - (updated - shift)) + (residual - shift);
        bound += __uint_as_float(__float_as_uint(lost) & 0x7fffffffU);
        low = updated;
        high = total;
    }
};

struct PairedGrad {
    ExactPair gamma;
    ExactPair beta;
};

constexpr uint32_t SPLIT_THREADS = 256;
constexpr uint32_t SPLIT_GROUP = InGradSplit::MERGE_FAN_IN;

static_assert(sizeof(PairedGrad) == InGradSplit::PARTIAL_FLOATS * sizeof(float));

__simd_vf__ inline void TileSum(__ubuf__ float* input, __ubuf__ float* output, uint32_t pitch, uint16_t rows)
{
    for (uint16_t vec = 0; vec < (pitch + VL_FP32 - 1) / VL_FP32; ++vec) {
        uint32_t remaining = pitch - vec * VL_FP32;
        MaskReg mask = UpdateMask<float>(remaining);
        RegTensor<float> high, low, error, value, sum, delta, left, right, mag;
        Duplicate(high, 0.0F, mask);
        Duplicate(low, 0.0F, mask);
        Duplicate(error, 0.0F, mask);
        for (uint16_t row = 0; row < rows; ++row) {
            LoadAlign(value, input + row * pitch + vec * VL_FP32);
            Add(sum, high, value, mask);
            Sub(delta, sum, high, mask);
            Sub(right, value, delta, mask);
            Sub(left, sum, delta, mask);
            Sub(left, high, left, mask);
            Add(delta, left, right, mask);
            RegTensor<float> updated, displacement;
            Add(updated, low, delta, mask);
            Sub(displacement, updated, low, mask);
            Sub(right, delta, displacement, mask);
            Sub(left, updated, displacement, mask);
            Sub(left, low, left, mask);
            Add(mag, left, right, mask);
            Abs(mag, mag, mask);
            Add(error, error, mag, mask);
            low = updated;
            high = sum;
        }
        StoreAlign(output + vec * VL_FP32, high, mask);
        StoreAlign(output + pitch + vec * VL_FP32, low, mask);
        StoreAlign(output + 2 * pitch + vec * VL_FP32, error, mask);
    }
}

__aicore__ inline void ProduceTiles(GM_ADDR gamma, GM_ADDR beta, GM_ADDR workspace, uint32_t rows, uint32_t cols,
                                    uint32_t lanes, uint32_t pitch, uint32_t height, uint32_t tiles)
{
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> input;
    TQue<QuePosition::VECOUT, 1> output;
    pipe.InitBuffer(input, 1, (InGradSplit::TILE_FLOATS + VL_FP32) * sizeof(float));
    pipe.InitBuffer(output, 1, (3 * pitch + VL_FP32) * sizeof(float));
    GlobalTensor<float> gm, ws;
    ws.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
    const uint32_t width = lanes * cols;
    for (uint32_t task = GetBlockIdx(); task < tiles * 2; task += GetBlockNum()) {
        const uint32_t tile = task / 2;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(task % 2 ? beta : gamma));
        const uint32_t first = tile * height * lanes;
        const uint32_t live = rows - first < height * lanes ? rows - first : height * lanes;
        const uint16_t full = live / lanes;
        const uint32_t tail = live % lanes;
        auto local = input.AllocTensor<float>();
        DataCopyPadExtParams<float> pad{true, 0, static_cast<uint8_t>(pitch - width), 0};
        if (full) {
            DataCopyPad(local, gm[first * cols], DataCopyExtParams{full, width * 4, 0, 0, 0}, pad);
        }
        if (tail) {
            auto last = local[full * pitch];
            Duplicate(last, 0.0F, pitch);
            auto event = pipe.FetchEventID(HardEvent::V_MTE2);
            SetFlag<HardEvent::V_MTE2>(event);
            WaitFlag<HardEvent::V_MTE2>(event);
            constexpr uint32_t blockFloats = 32U / sizeof(float);
            pad.rightPadding = static_cast<uint8_t>((blockFloats - tail * cols % blockFloats) % blockFloats);
            DataCopyPad(last, gm[(first + full * lanes) * cols], DataCopyExtParams{1, tail * cols * 4, 0, 0, 0}, pad);
        }
        input.EnQue(local);
        local = input.DeQue<float>();
        auto partial = output.AllocTensor<float>();
        asc_vf_call<&TileSum>((__ubuf__ float*)local.GetPhyAddr(), (__ubuf__ float*)partial.GetPhyAddr(), pitch,
                              static_cast<uint16_t>(full + (tail != 0)));
        input.FreeTensor(local);
        output.EnQue(partial);
        partial = output.DeQue<float>();
        DataCopy(ws[task * 3 * pitch], partial, 3 * pitch);
        output.FreeTensor(partial);
    }
}

__simt_callee__ inline float Finish(ExactPair value, __gm__ float* input, uint32_t rows, uint32_t cols, uint32_t col)
{
    const float sum = value.high + value.low;
    if ((__float_as_uint(sum) & FLOAT_INF_BITS) != FLOAT_INF_BITS &&
        value.bound * 2.0F <= __uint_as_float(__float_as_uint(sum) & 0x7fffffffU) * 1.e-8F) {
        return sum;
    }
    WideSum wide{};
    for (uint32_t row = 0; row < rows; ++row) {
        wide.AddBits(reinterpret_cast<__gm__ uint32_t*>(input)[row * cols + col]);
    }
    return __uint_as_float(wide.RoundBits());
}

template <bool FINAL>
__simt_vf__ __aicore__ LAUNCH_BOUND(SPLIT_THREADS) inline void MergeSections(
    __gm__ PairedGrad* parts, __gm__ PairedGrad* next, __gm__ float* gamma, __gm__ float* beta, __gm__ float* outGamma,
    __gm__ float* outBeta, uint32_t rows, uint32_t cols, uint32_t count, uint32_t grid, __gm__ float* packed,
    uint32_t lanes, uint32_t pitch)
{
    const uint32_t groups = FINAL ? 1U : (count + SPLIT_GROUP - 1) / SPLIT_GROUP;
    for (uint32_t index = AscendC::Simt::GetBlockIdx() * SPLIT_THREADS + AscendC::Simt::GetThreadIdx();
         index < groups * cols; index += grid * SPLIT_THREADS) {
        const uint32_t col = index % cols;
        const uint32_t first = index / cols * SPLIT_GROUP;
        const uint32_t end = !FINAL && first + SPLIT_GROUP < count ? first + SPLIT_GROUP : count;
        PairedGrad value{};
        for (uint32_t part = first; part < end; ++part) {
            if (packed != nullptr) {
                uint32_t tile = part / lanes;
                uint32_t offset = part % lanes * cols + col;
                auto base = packed + tile * 6 * pitch + offset;
                value.gamma.Add(base[0]);
                value.gamma.Add(base[pitch]);
                value.gamma.bound += base[2 * pitch];
                value.beta.Add(base[3 * pitch]);
                value.beta.Add(base[4 * pitch]);
                value.beta.bound += base[5 * pitch];
            } else {
                const auto& item = parts[part * cols + col];
                value.gamma.Add(item.gamma.high);
                value.gamma.Add(item.gamma.low);
                value.beta.Add(item.beta.high);
                value.beta.Add(item.beta.low);
                value.gamma.bound += item.gamma.bound;
                value.beta.bound += item.beta.bound;
            }
        }
        if constexpr (FINAL) {
            outGamma[col] = Finish(value.gamma, gamma, rows, cols, col);
            outBeta[col] = Finish(value.beta, beta, rows, cols, col);
        } else {
            next[index].gamma.high = value.gamma.high;
            next[index].gamma.low = value.gamma.low;
            next[index].gamma.bound = value.gamma.bound;
            next[index].beta.high = value.beta.high;
            next[index].beta.low = value.beta.low;
            next[index].beta.bound = value.beta.bound;
        }
    }
}

__aicore__ inline void SplitRows(GM_ADDR gamma, GM_ADDR beta, GM_ADDR outGamma, GM_ADDR outBeta, GM_ADDR workspace,
                                 const INTrainingUpdateGradGammaBetaTilingData& tiling)
{
    const uint32_t rows = tiling.reduceCount;
    const uint32_t cols = tiling.outputElements;
    const uint32_t lanes = tiling.splitLanes;
    const uint32_t pitch = tiling.splitPitch;
    const uint32_t height = tiling.splitHeight;
    const uint32_t tiles = (rows + height * lanes - 1) / (height * lanes);
    uint32_t count = tiles * lanes;
    const uint32_t grid = AscendC::GetBlockNum();
    auto parts = reinterpret_cast<__gm__ PairedGrad*>(workspace);
    auto packed = reinterpret_cast<__gm__ float*>(workspace);
    auto next = reinterpret_cast<__gm__ PairedGrad*>(packed + tiles * 6 * pitch);
    auto gammaPtr = reinterpret_cast<__gm__ float*>(gamma);
    auto betaPtr = reinterpret_cast<__gm__ float*>(beta);
    auto outG = reinterpret_cast<__gm__ float*>(outGamma);
    auto outB = reinterpret_cast<__gm__ float*>(outBeta);
    AscendC::Simt::Dim3 threads(SPLIT_THREADS);
    ProduceTiles(gamma, beta, workspace, rows, cols, lanes, pitch, height, tiles);
    AscendC::SyncAll<true>();
    while (count > SPLIT_GROUP) {
        AscendC::Simt::VF_CALL<MergeSections<false>>(threads, parts, next, gammaPtr, betaPtr, outG, outB, rows, cols,
                                                     count, grid, packed, lanes, pitch);
        packed = nullptr;
        AscendC::SyncAll<true>();
        auto previous = parts;
        parts = next;
        next = previous;
        count = (count + SPLIT_GROUP - 1) / SPLIT_GROUP;
    }
    AscendC::Simt::VF_CALL<MergeSections<true>>(threads, parts, next, gammaPtr, betaPtr, outG, outB, rows, cols, count,
                                                grid, packed, lanes, pitch);
}
} // namespace NsINTrainingUpdateGradGammaBeta
#endif
#include "arch35/in_training_update_grad_gamma_beta_tiling_key.h"

template <int DTYPE_MODE>
__global__ __aicore__ void in_training_update_grad_gamma_beta(GM_ADDR resGamma, GM_ADDR resBeta, GM_ADDR pdGamma,
                                                              GM_ADDR pdBeta, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(INTrainingUpdateGradGammaBetaTilingData);
    GET_TILING_DATA_WITH_STRUCT(INTrainingUpdateGradGammaBetaTilingData, tilingData, tiling);
#if !defined(__NPU_ARCH__) || __NPU_ARCH__ == 3510
    if constexpr (DTYPE_MODE == 1) {
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
        NsINTrainingUpdateGradGammaBeta::SplitRows(resGamma, resBeta, pdGamma, pdBeta,
                                                   AscendC::GetUserWorkspace(workspace), tilingData);
    } else
#endif
    {
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
        AscendC::TPipe pipe;
        NsINTrainingUpdateGradGammaBeta::INTrainingUpdateGradGammaBetaKernel op;
        op.Init(resGamma, resBeta, pdGamma, pdBeta, &tilingData, &pipe);
        op.Process();
    }
}
