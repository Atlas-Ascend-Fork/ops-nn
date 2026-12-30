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
 * \file softmax_v2_fast_arch35.h
 * \brief Ascend 950 row and column softmax kernels.
 */

#ifndef SOFTMAX_V2_FAST_ARCH35_H
#define SOFTMAX_V2_FAST_ARCH35_H

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include <type_traits>
#include "softmax_v2_base.h"

namespace SoftmaxV2FastArch35 {
using namespace AscendC;
constexpr uint32_t kTileElements = 16384;
constexpr uint32_t kWidth = SoftmaxV2Ops::VL_FP32;
constexpr uint32_t kBlockBytes = Ops::Base::GetUbBlockSize();
using Vector = Reg::RegTensor<float>;

template <typename T>
__simd_callee__ inline void Load(__ubuf__ T* ptr, Vector& value, Reg::MaskReg& mask)
{
    if constexpr (std::is_same_v<T, float>) {
        Reg::LoadAlign(value, ptr);
    } else {
        Reg::RegTensor<T> raw;
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(raw, ptr);
        Reg::Cast<float, T, SoftmaxV2Ops::castTraitFp16ToFp32>(value, raw, mask);
    }
}

template <typename T>
__simd_callee__ inline void Store(__ubuf__ T* ptr, Vector& value, Reg::MaskReg& mask)
{
    if constexpr (std::is_same_v<T, float>) {
        Reg::StoreAlign(ptr, value, mask);
    } else {
        Reg::RegTensor<T> raw;
        Reg::Cast<T, float, SoftmaxV2Ops::castTraitFp32ToFp16>(raw, value, mask);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(ptr, raw, mask);
    }
}

// Interleave independent row reductions so later rows can issue while
// earlier ones wait for their horizontal sums. Keep the tile in registers.
template <typename T, uint16_t Parts, bool Aligned = false, uint16_t Batch = 1, bool OneBatch = false,
          uint16_t TailParts = 1>
__simd_vf__ inline void ShortRows(__ubuf__ T* input, __ubuf__ T* output, uint16_t batches, uint32_t width)
{
    static_assert(Parts * Batch <= 24 && (Parts < 4 || Parts % 2 == 0));
    // Load even and odd FP32 lanes together and interleave on writeback.
    constexpr bool dual = Aligned && std::is_same_v<T, float> && Parts % 2 == 0 &&
                          ((OneBatch && Batch == 1) || Parts == 8);
    // Direct division avoids a broadcast reciprocal and four dependent
    // multiplies on dense FP32 rows. Longer rows amortize the reciprocal.
    constexpr bool direct = (OneBatch && Batch == 1 && Parts <= 8) || (Parts == 4 && std::is_same_v<T, float>);
    constexpr bool scaleByInverse = Parts >= 4 && !direct;
    Reg::MaskReg full = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    static_assert(TailParts <= Parts);
    constexpr uint16_t prefix = Parts - TailParts;
    Reg::MaskReg valid[TailParts];
    if constexpr (!Aligned) {
        uint32_t tail = width - prefix * kWidth;
#pragma unroll
        for (uint16_t i = 0; i < TailParts; ++i) {
            valid[i] = Reg::UpdateMask<float>(tail);
        }
    }
    Vector values[Batch][Parts], reduced[Batch], left, right, negInf, one;
    Reg::Duplicate(negInf, -__builtin_inff());
    Reg::Duplicate(one, 1.0f);
    for (uint16_t group = 0; group < (OneBatch ? 1 : batches); ++group) {
#pragma unroll
        for (uint16_t b = 0; b < Batch; ++b) {
            if constexpr (dual) {
#pragma unroll
                for (uint16_t i = 0; i < Parts; i += 2) {
                    if constexpr (OneBatch) {
                        Reg::LoadAlign<float, Reg::LoadDist::DIST_DINTLV_B32>(values[b][i], values[b][i + 1],
                                                                              input + (b * Parts + i) * kWidth);
                    } else {
                        Reg::LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B32>(
                            values[b][i], values[b][i + 1], input, 2 * kWidth);
                    }
                }
            } else {
#pragma unroll
                for (uint16_t i = 0; i < Parts; ++i) {
                    if constexpr (std::is_same_v<T, float>) {
                        Reg::LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(values[b][i], input, kWidth);
                    } else {
                        Reg::RegTensor<T> raw;
                        Reg::LoadAlign<T, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_UNPACK_B16>(
                            raw, input, kWidth);
                        Reg::Cast<float, T, SoftmaxV2Ops::castTraitFp16ToFp32>(values[b][i], raw, full);
                    }
                }
            }
            if constexpr (!Aligned) {
#pragma unroll
                for (uint16_t i = 0; i < TailParts; ++i) {
                    Reg::Select(values[b][prefix + i], values[b][prefix + i], negInf, valid[i]);
                }
            }
            if constexpr (Parts >= 4) {
                Reg::Max(left, values[b][0], values[b][1], full);
                Reg::Max(right, values[b][2], values[b][3], full);
#pragma unroll
                for (uint16_t i = 4; i < Parts; i += 2) {
                    Reg::Max(left, left, values[b][i], full);
                    Reg::Max(right, right, values[b][i + 1], full);
                }
                Reg::Max(left, left, right, full);
                Reg::ReduceMax(reduced[b], left, full);
            } else if constexpr (Parts == 1) {
                Reg::ReduceMax(reduced[b], values[b][0], full);
            } else {
                Reg::Max(left, values[b][0], values[b][1], full);
                if constexpr (Parts == 3) {
                    Reg::Max(left, left, values[b][2], full);
                }
                Reg::ReduceMax(reduced[b], left, full);
            }
        }
#pragma unroll
        for (uint16_t b = 0; b < Batch; ++b) {
            Reg::Duplicate(left, reduced[b], full);
#pragma unroll
            for (uint16_t i = 0; i < Parts; ++i) {
                Reg::ExpSub(values[b][i], values[b][i], left, full);
            }
            if constexpr (Parts >= 4) {
                if constexpr (dual && OneBatch && Parts == 4) {
                    // Begin summing the first load while the second pair exponentiates.
                    Reg::Add(left, values[b][0], values[b][1], full);
                    Reg::Add(right, values[b][2], values[b][3], full);
                } else {
                    Reg::Add(left, values[b][0], values[b][2], full);
                    Reg::Add(right, values[b][1], values[b][3], full);
                }
#pragma unroll
                for (uint16_t i = 4; i < Parts; i += 2) {
                    Reg::Add(left, left, values[b][i], full);
                    Reg::Add(right, right, values[b][i + 1], full);
                }
                if constexpr (Parts == 4 && OneBatch && Batch == 1 && !dual) {
                    // Keep two independent partial sums for a single four-vector row.
                    Reg::ReduceSum(left, left, full);
                    Reg::ReduceSum(right, right, full);
                    Reg::Add(reduced[b], left, right, full);
                } else {
                    Reg::Add(left, left, right, full);
                    Reg::ReduceSum(reduced[b], left, full);
                }
            } else if constexpr (Parts == 1) {
                Reg::ReduceSum(reduced[b], values[b][0], full);
            } else {
                Reg::Add(left, values[b][0], values[b][1], full);
                if constexpr (Parts == 3) {
                    Reg::Add(left, left, values[b][2], full);
                }
                Reg::ReduceSum(reduced[b], left, full);
            }
        }
#pragma unroll
        for (uint16_t b = 0; b < Batch; ++b) {
            Reg::Duplicate(left, reduced[b], full);
            if constexpr (scaleByInverse) {
                Reg::Div(left, one, left, full);
            }
            if constexpr (dual) {
#pragma unroll
                for (uint16_t i = 0; i < Parts; i += 2) {
                    if constexpr (scaleByInverse) {
                        Reg::Mul(values[b][i], values[b][i], left, full);
                        Reg::Mul(values[b][i + 1], values[b][i + 1], left, full);
                    } else {
                        Reg::Div(values[b][i], values[b][i], left, full);
                        Reg::Div(values[b][i + 1], values[b][i + 1], left, full);
                    }
                    Reg::StoreAlign<float, Reg::StoreDist::DIST_INTLV_B32>(
                        output + ((group * Batch + b) * Parts + i) * kWidth, values[b][i], values[b][i + 1], full);
                }
            } else {
#pragma unroll
                for (uint16_t i = 0; i < Parts; ++i) {
                    if constexpr (scaleByInverse) {
                        Reg::Mul(values[b][i], values[b][i], left, full);
                    } else {
                        Reg::Div(values[b][i], values[b][i], left, full);
                    }
                    if constexpr (std::is_same_v<T, float>) {
                        Reg::StoreAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(output, values[b][i], kWidth, full);
                    } else {
                        Reg::RegTensor<T> raw;
                        Reg::Cast<T, float, SoftmaxV2Ops::castTraitFp32ToFp16>(raw, values[b][i], full);
                        Reg::StoreAlign<T, Reg::PostLiteral::POST_MODE_UPDATE, Reg::StoreDist::DIST_PACK_B32>(
                            output, raw, kWidth, full);
                    }
                }
            }
        }
    }
}

// Two 32-element rows share a vector. A masked reduction in each half
// keeps their normalizers independent without expanding the DMA stride.
template <typename T, uint16_t Pairs, bool Padded = false>
__simd_vf__ inline void PairedRows(__ubuf__ T* input, __ubuf__ T* output, uint32_t width = kWidth / 2)
{
    auto full = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    uint32_t halfWidth = kWidth / 2;
    auto low = Reg::UpdateMask<float>(halfWidth);
    Reg::MaskReg high;
    Reg::Not(high, low, full);
    if constexpr (Padded) {
        uint32_t end = kWidth / 2 + width;
        auto prefix = Reg::UpdateMask<float>(end);
        Reg::And(high, high, prefix, full);
        low = Reg::UpdateMask<float>(width);
    }
    Vector values[Pairs], scales[Pairs], a, b;
#pragma unroll
    for (uint16_t i = 0; i < Pairs; ++i) {
        Load(input + i * kWidth, values[i], full);
        Reg::ReduceMax(a, values[i], low);
        Reg::ReduceMax(b, values[i], high);
        Reg::Duplicate(a, a, full);
        Reg::Duplicate(b, b, full);
        Reg::Select(scales[i], a, b, low);
    }
#pragma unroll
    for (uint16_t i = 0; i < Pairs; ++i) {
        Reg::ExpSub(values[i], values[i], scales[i], full);
        Reg::ReduceSum(a, values[i], low);
        Reg::ReduceSum(b, values[i], high);
        Reg::Duplicate(a, a, full);
        Reg::Duplicate(b, b, full);
        Reg::Select(scales[i], a, b, low);
    }
#pragma unroll
    for (uint16_t i = 0; i < Pairs; ++i) {
        Reg::Div(values[i], values[i], scales[i], full);
        Store(output + i * kWidth, values[i], full);
    }
}

// Merge even and odd rows of a packed 32-column matrix. Interleave
// duplicates each lane, then deinterleave broadcasts the combined half.
template <bool IsMax>
__simd_callee__ inline void FoldHalves(Vector& value, Reg::MaskReg& full)
{
    Vector lo, hi, combined, unused;
    Reg::Interleave(lo, hi, value, value);
    if constexpr (IsMax) {
        Reg::Max(combined, lo, hi, full);
    } else {
        Reg::Add(combined, lo, hi, full);
    }
    Reg::DeInterleave(value, unused, combined, combined);
}

// A full row contains a whole number of 512-element groups. Keep the
// maximum in the input format until the last vector. This halves the
// number of BF16 loads and needs just one cast for the entire maximum.
template <typename T>
__simd_callee__ inline void FullMaximum(__ubuf__ T* input, Vector& maximum, uint16_t groups, Reg::MaskReg& full)
{
    constexpr uint16_t lanes = 8 * sizeof(T) / sizeof(float);
    constexpr uint16_t length = kWidth * sizeof(float) / sizeof(T);
    auto mask = Reg::CreateMask<T, Reg::MaskPattern::ALL>();
    Reg::RegTensor<T> maxima[lanes], next;
#pragma unroll
    for (uint16_t j = 0; j < lanes; ++j) {
        Reg::LoadAlign(maxima[j], input + j * length);
    }
    for (uint16_t i = 1; i < groups; ++i) {
#pragma unroll
        for (uint16_t j = 0; j < lanes; ++j) {
            Reg::LoadAlign(next, input + (i * lanes + j) * length);
            Reg::Max(maxima[j], maxima[j], next, mask);
        }
    }
    if constexpr (lanes == 8) {
#pragma unroll
        for (uint16_t j = 0; j < 4; ++j) {
            Reg::Max(maxima[j], maxima[j], maxima[j + 4], mask);
        }
    }
    Reg::Max(maxima[0], maxima[0], maxima[2], mask);
    Reg::Max(maxima[1], maxima[1], maxima[3], mask);
    Reg::Max(maxima[0], maxima[0], maxima[1], mask);
    if constexpr (std::is_same_v<T, float>) {
        Reg::Move(maximum, maxima[0], full);
    } else {
        // Duplicate each BF16 lane into both positions of a 32-bit pair
        // so the layout-zero cast sees every maximum, including odd lanes.
        Reg::RegTensor<T> lo, hi;
        Reg::Interleave(lo, hi, maxima[0], maxima[0]);
        Reg::Max(lo, lo, hi, mask);
        Reg::Cast<float, T, SoftmaxV2Ops::castTraitFp16ToFp32>(maximum, lo, full);
    }
}

// For a wide row finish each reduction across lanes. For a middle axis
// the lanes represent independent columns and need no horizontal reduction.
template <typename T, bool Horizontal, bool HasTail = false, bool Paired = false>
__simd_callee__ inline void ReduceGroups(__ubuf__ T* input, __ubuf__ T* output, __ubuf__ float* scratch,
                                         uint16_t groups, uint16_t parts, uint32_t width)
{
    Reg::MaskReg full = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    // Keep eight independent chains on full wide rows.
    constexpr uint16_t lanes = Horizontal && !HasTail ? 8 : 4;
    Vector sums[lanes], value, maximum, sum;
#pragma unroll
    for (uint16_t j = 0; j < lanes; ++j) {
        Reg::Duplicate(sums[j], 0.0f);
    }
    if constexpr (Horizontal && !HasTail) {
        FullMaximum(input, maximum, groups / 2, full);
    } else {
        Vector maxValues[4];
#pragma unroll
        for (uint16_t j = 0; j < 4; ++j) {
            Reg::Duplicate(maxValues[j], -__builtin_inff());
        }
#pragma unroll 2
        for (uint16_t i = 0; i < groups; ++i) {
#pragma unroll
            for (uint16_t j = 0; j < 4; ++j) {
                Load(input + (4 * i + j) * kWidth, value, full);
                Reg::Max(maxValues[j], maxValues[j], value, full);
            }
        }
        if constexpr (HasTail) {
            // Fewer than four full vectors remain, plus any partial vector.
            uint32_t remaining = width - groups * 4 * kWidth;
            Vector negInf;
            Reg::Duplicate(negInf, -__builtin_inff());
            for (uint16_t i = groups * 4; i < parts; ++i) {
                Reg::MaskReg valid = Reg::UpdateMask<float>(remaining);
                Load(input + i * kWidth, value, full);
                Reg::Select(value, value, negInf, valid);
                Reg::Max(maxValues[0], maxValues[0], value, full);
            }
        }
        Reg::Max(maxValues[0], maxValues[0], maxValues[2], full);
        Reg::Max(maxValues[1], maxValues[1], maxValues[3], full);
        Reg::Max(maximum, maxValues[0], maxValues[1], full);
    }
    Vector reduced;
    if constexpr (Horizontal) {
        Reg::ReduceMax(reduced, maximum, full);
        Reg::Duplicate(maximum, reduced, full);
    } else if constexpr (Paired) {
        FoldHalves<true>(maximum, full);
    }
#pragma unroll 2
    for (uint16_t i = 0; i < groups; i += lanes / 4) {
#pragma unroll
        for (uint16_t j = 0; j < lanes; ++j) {
            uint32_t offset = (4 * i + j) * kWidth;
            Load(input + offset, value, full);
            Reg::ExpSub(value, value, maximum, full);
            Reg::Add(sums[j], sums[j], value, full);
            Reg::StoreAlign(scratch + offset, value, full);
        }
    }
    if constexpr (HasTail) {
        uint32_t remaining = width - groups * 4 * kWidth;
        for (uint16_t i = groups * 4; i < parts; ++i) {
            Reg::MaskReg valid = Reg::UpdateMask<float>(remaining);
            Load(input + i * kWidth, value, full);
            Reg::ExpSub(value, value, maximum, valid);
            Reg::Add(sums[0], sums[0], value, full);
            Reg::StoreAlign(scratch + i * kWidth, value, full);
        }
    }
    if constexpr (lanes == 8) {
#pragma unroll
        for (uint16_t j = 0; j < 4; ++j) {
            Reg::Add(sums[j], sums[j], sums[j + 4], full);
        }
    }
    Reg::Add(sums[0], sums[0], sums[2], full);
    Reg::Add(sums[1], sums[1], sums[3], full);
    Reg::Add(sum, sums[0], sums[1], full);
    if constexpr (Horizontal) {
        Reg::ReduceSum(reduced, sum, full);
        Reg::Duplicate(sum, reduced, full);
    } else if constexpr (Paired) {
        FoldHalves<false>(sum, full);
    }
    Vector one;
    Reg::Duplicate(one, 1.0f);
    Reg::Div(sum, one, sum, full);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
#pragma unroll 8
    for (uint16_t i = 0; i < parts; ++i) {
        Reg::LoadAlign(value, scratch + i * kWidth);
        Reg::Mul(value, value, sum, full);
        Store(output + i * kWidth, value, full);
    }
}

template <typename T, bool Horizontal, bool Paired = false, uint16_t FixedGroups = 0>
__simd_vf__ inline void Groups(__ubuf__ T* input, __ubuf__ T* output, __ubuf__ float* scratch, uint16_t groups)
{
    groups = FixedGroups == 0 ? groups : FixedGroups;
    ReduceGroups<T, Horizontal, false, Paired>(input, output, scratch, groups, groups * 4, groups * 4 * kWidth);
}

template <typename T, bool Horizontal = true>
__simd_vf__ inline void LongRows(__ubuf__ T* input, __ubuf__ T* output, __ubuf__ float* scratch, uint16_t rows,
                                 uint32_t width, uint16_t parts)
{
    for (uint16_t row = 0; row < rows; ++row) {
        uint32_t offset = row * parts * kWidth;
        ReduceGroups<T, Horizontal, true>(input + offset, output + offset, scratch + offset, width / (4 * kWidth),
                                          parts, width);
    }
}

enum class UniformMode { FullRows, SingleRow, PartialRows, Columns };

// Uniform batches use contiguous transfers and compile-time vector counts.
template <typename T, uint32_t Width, uint16_t Rows, UniformMode Mode = UniformMode::FullRows>
__aicore__ inline void Uniform(GM_ADDR source, GM_ADDR destination,
                               const __gm__ SoftmaxV2FixedTilingData* tile = nullptr)
{
    if constexpr (Width * Rows >= 1024) {
        ICachePreLoad(1);
    }
    constexpr bool single = Mode == UniformMode::SingleRow;
    constexpr bool partial = Mode == UniformMode::PartialRows;
    constexpr uint32_t size = Width * Rows;
    static_assert(size <= kTileElements && size % kWidth == 0);
    const uint32_t offset = single ? 0 : GetBlockIdx() * size;
    uint16_t count = Rows;
    if constexpr (partial) {
        static_assert(Width % kWidth == 0 && Width <= 1024);
        if (GetBlockIdx() + 1 == GetBlockNum()) {
            count = tile->a - GetBlockIdx() * Rows;
        }
    }
    GlobalTensor<T> input, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(source) + offset);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(destination) + offset);
    input.SetL2CacheHint(CacheMode::CACHE_MODE_NORMAL);
    output.SetL2CacheHint(CacheMode::CACHE_MODE_NORMAL);
    LocalTensor<T> localInput(TPosition::VECIN, 0, size);
    // A single row is entirely register resident before the first store.
    LocalTensor<T> localOutput(TPosition::VECOUT, single ? 0 : size * sizeof(T), size);
    DataCopy(localInput, input, count * Width);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    auto src = reinterpret_cast<__ubuf__ T*>(localInput.GetPhyAddr());
    auto dst = reinterpret_cast<__ubuf__ T*>(localOutput.GetPhyAddr());
    if constexpr (Mode == UniformMode::Columns) {
        // Each vector contains two rows of independent columns.
        static_assert(Width == 32 && Rows % 8 == 0);
        LocalTensor<float> scratch(TPosition::VECCALC, 2 * size * sizeof(T), size);
        asc_vf_call<Groups<T, false, true, Rows / 8>>(src, dst, reinterpret_cast<__ubuf__ float*>(scratch.GetPhyAddr()),
                                                      static_cast<uint16_t>(0));
    } else if constexpr (Width == 32) {
        asc_vf_call<PairedRows<T, Rows / 2>>(src, dst, Width);
    } else if constexpr (Width > 1024) {
        static_assert(Rows == 1 && Width % (8 * kWidth) == 0);
        LocalTensor<float> scratch(TPosition::VECCALC, 2 * size * sizeof(T), size);
        asc_vf_call<Groups<T, true, false, Width / (4 * kWidth)>>(
            src, dst, reinterpret_cast<__ubuf__ float*>(scratch.GetPhyAddr()), static_cast<uint16_t>(0));
    } else {
        // Ten rows leave too few registers for BF16 unpacking.
        constexpr bool tenRows = partial && Width == 128 && std::is_same_v<T, float>;
        constexpr uint16_t batch = Rows >= 8 && Width <= 128 ? (tenRows ? 10 : 8) :
                                   Rows >= 4 && Width <= 256 ? 4 :
                                                               (Rows >= 2 && Width <= 512 ? 2 : 1);
        static_assert(Rows % batch == 0);
        asc_vf_call<ShortRows<T, Width / kWidth, true, batch, Rows == batch>>(src, dst, (count + batch - 1) / batch,
                                                                              Width);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(output, localOutput, count * Width);
}

template <typename T, uint16_t Parts, uint16_t Rows>
__aicore__ inline void Tail(GM_ADDR source, GM_ADDR destination, uint32_t width, uint16_t count = Rows)
{
    constexpr bool paired = Rows == 16;
    constexpr uint32_t stride = paired ? kWidth / 2 : Parts * kWidth;
    constexpr uint32_t size = Rows * stride;
    // Narrow layouts use fixed rows per block. For three-vector rows
    // round the register batch up within UB and transfer only count rows.
    static_assert(Rows == 1 || (Rows == 8 && (Parts == 1 || Parts == 3)) || (paired && Parts == 1));
    const uint32_t offset = Parts == 1 && Rows > 1 ? GetBlockIdx() * Rows * width : 0;
    const uint32_t gap = Rows == 1 ? 0 : (stride - width) * sizeof(T) / kBlockBytes;
    GlobalTensor<T> input, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(source) + offset);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(destination) + offset);
    // Small tiles fit in L2. Resolve the DMA cache policy at compile time.
    input.SetL2CacheHint(CacheMode::CACHE_MODE_NORMAL);
    output.SetL2CacheHint(CacheMode::CACHE_MODE_NORMAL);
    LocalTensor<T> localInput(TPosition::VECIN, 0, size);
    LocalTensor<T> localOutput(TPosition::VECOUT, Rows == 1 ? 0 : size * sizeof(T), size);
    DataCopyExtParams copy{count, static_cast<uint32_t>(width * sizeof(T)), 0, gap, 0};
    DataCopyPad(localInput, input, copy, DataCopyPadExtParams<T>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    auto src = reinterpret_cast<__ubuf__ T*>(localInput.GetPhyAddr());
    auto dst = reinterpret_cast<__ubuf__ T*>(localOutput.GetPhyAddr());
    if constexpr (paired) {
        asc_vf_call<PairedRows<T, Rows / 2, true>>(src, dst, width);
    } else if constexpr (Parts == 3 && Rows == 8 && !std::is_same_v<T, float>) {
        // Leave room for BF16 unpack and cast temporaries.
        asc_vf_call<ShortRows<T, Parts, false, 4>>(src, dst, (count + 3) / 4, width);
    } else {
        constexpr uint16_t tailParts = Parts > 4 ? 4 : 1;
        asc_vf_call<ShortRows<T, Parts, false, Rows, true, tailParts>>(src, dst, 1, width);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    copy.srcStride = gap;
    copy.dstStride = 0;
    DataCopyPad(output, localOutput, copy);
}

template <typename T, bool Padded>
__aicore__ inline void CopyRowsIn(LocalTensor<T> dst, GlobalTensor<T> src, uint16_t rows, uint32_t width, uint32_t gap)
{
    if constexpr (Padded) {
        DataCopyPad(dst, src, DataCopyExtParams{rows, static_cast<uint32_t>(width * sizeof(T)), 0, gap, 0},
                    DataCopyPadExtParams<T>{false, 0, 0, 0});
    } else {
        DataCopy(dst, src, rows * width);
    }
}

// When the whole partition fits, issue all reads first. Each tile consumes
// its input in register batches before writing back to the same UB range.
template <typename T, uint16_t Width, uint16_t Batch, uint16_t TileRows>
__aicore__ inline void Resident(GlobalTensor<T> input, GlobalTensor<T> output, uint16_t count)
{
    // Each tile uses a distinct event. No slot is recycled here.
    constexpr uint32_t elements = TileRows * Width;
    static_assert(TileRows % Batch == 0 && Width % kWidth == 0);
    static_assert(8 * elements * sizeof(T) <= 192 * 1024);
    for (uint16_t row = 0, i = 0; row < count; row += TileRows, ++i) {
        const uint16_t rows = count - row < TileRows ? count - row : TileRows;
        LocalTensor<T> in(TPosition::VECIN, i * elements * sizeof(T), elements);
        DataCopy(in, input[row * Width], rows * Width);
        SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(i));
    }
    for (uint16_t row = 0, i = 0; row < count; row += TileRows, ++i) {
        const uint16_t rows = count - row < TileRows ? count - row : TileRows;
        LocalTensor<T> out(TPosition::VECOUT, i * elements * sizeof(T), elements);
        auto data = reinterpret_cast<__ubuf__ T*>(out.GetPhyAddr());
        WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(i));
        asc_vf_call<ShortRows<T, Width / kWidth, true, Batch>>(data, data, (rows + Batch - 1) / Batch, Width);
        SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(i));
        WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(i));
        DataCopy(output[row * Width], out, rows * Width);
    }
}

// Only a partial final partition needs a scalar read from the tiling record.
template <typename T, uint16_t Width, uint16_t Rows, uint16_t Batch, uint16_t Slots = 2>
__aicore__ inline void PackedRows(GM_ADDR source, GM_ADDR destination,
                                  const __gm__ SoftmaxV2FixedTilingData* tile = nullptr)
{
    static_assert(Slots > 0 && Slots <= 8 && Rows % Slots == 0);
    ICachePreLoad(1);
    const uint32_t offset = GetBlockIdx() * Rows * Width;
    GlobalTensor<T> input, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(source) + offset);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(destination) + offset);
    input.SetL2CacheHint(CacheMode::CACHE_MODE_NORMAL);
    output.SetL2CacheHint(CacheMode::CACHE_MODE_NORMAL);
    uint16_t count = Rows;
    if constexpr (Width == 256) {
        if (GetBlockIdx() + 1 == GetBlockNum()) {
            count = tile->a - GetBlockIdx() * Rows;
        }
    }
    Resident<T, Width, Batch, Rows / Slots>(input, output, count);
}

template <typename T, uint32_t Width, bool Padded = false>
__aicore__ inline void Stream(GM_ADDR source, GM_ADDR destination, const __gm__ SoftmaxV2ARTilingData* tile)
{
    // A zero template width selects runtime-strided wide rows. Four
    // 8192-element DMA buffers plus one FP32 scratch tile fit in 160 KiB.
    constexpr bool wide = Width == 0;
    static_assert(!wide || Padded);
    constexpr bool denseFour = Width == 256 && !Padded;
    if constexpr (denseFour) {
        ICachePreLoad(2);
    }
    constexpr uint16_t denseBatch = std::is_same_v<T, float> ? 6 : 5;
    constexpr uint16_t batch = wide ? 1 : Width <= 128 ? 8 : Width <= 256 ? (denseFour ? denseBatch : 4) : 1024 / Width;
    constexpr uint32_t elements = denseFour ? denseBatch * 1024 : wide ? 8192 : 4096;
    const uint32_t stride = wide ? tile->rAligned : Width;
    const uint32_t tileRows = elements / (stride * batch) * batch;
    const uint32_t width = Padded ? tile->r : Width;
    const uint32_t gap = (stride - width) * sizeof(T) / kBlockBytes;
    const int64_t block = GetBlockIdx();
    // Split at register-batch boundaries so only the last core handles a partial batch.
    const int64_t base = tile->aBlockFactor;
    const int64_t extra = tile->ubFactor;
    const int64_t start = block * base + (block < extra ? block : extra) * batch;
    const int64_t count = block + 1 == GetBlockNum() ? tile->a - start : base + (block < extra ? batch : 0);
    GlobalTensor<T> input, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(source) + start * width);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(destination) + start * width);
    input.SetL2CacheHint(CacheMode::CACHE_MODE_NORMAL);
    output.SetL2CacheHint(CacheMode::CACHE_MODE_NORMAL);
    // A dense register batch consumes its full input before writing the same
    // UB range. Allow more writes to drain before a slot is recycled.
    constexpr uint32_t slots = denseFour ? 8 : 2;
    constexpr uint32_t outputBase = denseFour ? 0 : slots;
    constexpr uint32_t bytes = (slots + outputBase) * elements * sizeof(T);
    static_assert(bytes + (wide ? elements * sizeof(float) : 0) <= 192 * 1024);
    // Three reads ahead leave four slots for writes to drain while the
    // current dense tile runs. MTE3 signals MTE2 before each slot is reused.
    constexpr uint32_t ahead = denseFour ? 3 : 1;
    static_assert(ahead < slots && (slots & (slots - 1)) == 0);
    uint32_t index = 0;
    for (int64_t row = -static_cast<int64_t>(ahead * tileRows); row < count;
         row += tileRows, index = (index + 1) & (slots - 1)) {
        const int64_t prefetch = row + ahead * tileRows;
        if (prefetch < count) {
            event_t next = static_cast<event_t>(index);
            LocalTensor<T> nextIn(TPosition::VECIN, index * elements * sizeof(T), elements);
            if (prefetch >= slots * tileRows) {
                if constexpr (denseFour) {
                    WaitFlag<HardEvent::MTE3_MTE2>(next);
                } else {
                    WaitFlag<HardEvent::V_MTE2>(next);
                }
            }
            const int64_t remaining = count - prefetch;
            CopyRowsIn<T, Padded>(nextIn, input[prefetch * width], remaining < tileRows ? remaining : tileRows, width,
                                  gap);
            SetFlag<HardEvent::MTE2_V>(next);
        }
        if (row < 0) {
            continue;
        }
        const uint32_t slot = (index + slots - ahead) & (slots - 1);
        event_t event = static_cast<event_t>(slot);
        LocalTensor<T> in(TPosition::VECIN, slot * elements * sizeof(T), elements);
        LocalTensor<T> out(TPosition::VECOUT, (slot + outputBase) * elements * sizeof(T), elements);
        const uint16_t rows = count - row < tileRows ? count - row : tileRows;
        WaitFlag<HardEvent::MTE2_V>(event);
        if (!denseFour && row >= slots * tileRows) {
            WaitFlag<HardEvent::MTE3_V>(event);
        }
        auto src = reinterpret_cast<__ubuf__ T*>(in.GetPhyAddr());
        auto dst = reinterpret_cast<__ubuf__ T*>(out.GetPhyAddr());
        if constexpr (wide) {
            LocalTensor<float> scratch(TPosition::VECCALC, 4 * elements * sizeof(T), elements);
            asc_vf_call<LongRows<T>>(src, dst, reinterpret_cast<__ubuf__ float*>(scratch.GetPhyAddr()), rows, width,
                                     stride / kWidth);
        } else {
            // A partial register batch stays within the slot. Copy only the valid prefix to GM.
            constexpr uint16_t tailParts = Padded && Width >= 512 ? 4 : 1;
            asc_vf_call<ShortRows<T, Width / kWidth, !Padded, batch, false, tailParts>>(
                src, dst, (rows + batch - 1) / batch, width);
        }
        if (!denseFour && row + slots * tileRows < count) {
            SetFlag<HardEvent::V_MTE2>(event);
        }
        SetFlag<HardEvent::V_MTE3>(event);
        WaitFlag<HardEvent::V_MTE3>(event);
        if constexpr (Padded) {
            DataCopyPad(output[row * width], out,
                        DataCopyExtParams{rows, static_cast<uint32_t>(width * sizeof(T)), gap, 0, 0});
        } else {
            DataCopy(output[row * Width], out, rows * Width);
        }
        if (row + slots * tileRows < count) {
            if constexpr (denseFour) {
                SetFlag<HardEvent::MTE3_MTE2>(event);
            } else {
                SetFlag<HardEvent::MTE3_V>(event);
            }
        }
    }
}

template <typename T>
__aicore__ inline void Run(GM_ADDR source, GM_ADDR destination, const __gm__ SoftmaxV2ARTilingData* tile)
{
    GlobalTensor<T> input, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(source));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(destination));
    LocalTensor<T> localInput(TPosition::VECIN, 0, kTileElements);
    LocalTensor<T> localOutput(TPosition::VECOUT, kTileElements * sizeof(T), kTileElements);
    LocalTensor<float> scratch(TPosition::VECCALC, 2 * kTileElements * sizeof(T), kTileElements);
    auto src = reinterpret_cast<__ubuf__ T*>(localInput.GetPhyAddr());
    auto dst = reinterpret_cast<__ubuf__ T*>(localOutput.GetPhyAddr());
    const uint32_t width = tile->r;
    const uint16_t parts = tile->rLoopCount;
    const int64_t block = GetBlockIdx();
    const int64_t extra = tile->a - GetBlockNum() * tile->aBlockFactor;
    const int64_t start = block * tile->aBlockFactor + (block < extra ? block : extra);
    const uint16_t count = tile->aBlockFactor + (block < extra);
    // DataCopyPad rounds each row up to a block. Skip the remaining whole blocks.
    const uint32_t gap = (tile->rAligned - width) * sizeof(T) / kBlockBytes;
    DataCopyExtParams copy{count, static_cast<uint32_t>(width * sizeof(T)), 0, gap, 0};
    const bool contiguous = width == tile->rAligned;
    if (contiguous) {
        DataCopy(localInput, input[start * width], count * width);
    } else {
        DataCopyPad(localInput, input[start * width], copy, DataCopyPadExtParams<T>{false, 0, 0, 0});
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    // Small, irregular tiles fit entirely in UB. As in Stream, only
    // valid rows are written back, even when the register batch is partial.
    const uint16_t batches = (count + 3) / 4;
    if (parts == 4) {
        asc_vf_call<ShortRows<T, 4, false, 4>>(src, dst, batches, width);
    } else if (parts == 2) {
        asc_vf_call<ShortRows<T, 2, false, 4>>(src, dst, batches, width);
    } else if (parts == 1) {
        asc_vf_call<ShortRows<T, 1, false, 4>>(src, dst, batches, width);
    } else if (parts == 3) {
        asc_vf_call<ShortRows<T, 3, false, 4>>(src, dst, batches, width);
    } else if (parts == 8) {
        asc_vf_call<ShortRows<T, 8, false, 2>>(src, dst, (count + 1) / 2, width);
    } else if (parts == 12) {
        asc_vf_call<ShortRows<T, 12>>(src, dst, count, width);
    } else if (parts == 16) {
        asc_vf_call<ShortRows<T, 16>>(src, dst, count, width);
    } else if (count == 1 && width % (8 * kWidth) == 0) {
        asc_vf_call<Groups<T, true>>(src, dst, reinterpret_cast<__ubuf__ float*>(scratch.GetPhyAddr()), parts / 4);
    } else {
        asc_vf_call<LongRows<T>>(src, dst, reinterpret_cast<__ubuf__ float*>(scratch.GetPhyAddr()), count, width,
                                 parts);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    copy.srcStride = gap;
    copy.dstStride = 0;
    if (contiguous) {
        DataCopy(output[start * width], localOutput, count * width);
    } else {
        DataCopyPad(output[start * width], localOutput, copy);
    }
}

template <typename T>
__aicore__ inline void RunColumns(GM_ADDR source, GM_ADDR destination, uint16_t rows, uint32_t columns)
{
    constexpr uint32_t matrixElements = 128 * kWidth;
    GlobalTensor<T> input, output;
    // One core per 64-column stripe. The final stripe can be partial.
    const uint32_t stripes = (columns + kWidth - 1) / kWidth;
    const uint32_t matrix = GetBlockIdx() / stripes;
    const uint32_t first = (GetBlockIdx() % stripes) * kWidth;
    const uint32_t base = matrix * rows * columns + first;
    const uint32_t width = columns - first < kWidth ? columns - first : kWidth;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(source) + base);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(destination) + base);
    LocalTensor<T> localInput(TPosition::VECIN, 0, matrixElements);
    LocalTensor<T> localOutput(TPosition::VECOUT, matrixElements * sizeof(T), matrixElements);
    LocalTensor<float> scratch(TPosition::VECCALC, 2 * matrixElements * sizeof(T), matrixElements);
    const bool paired = columns == kWidth / 2 && rows % 8 == 0;
    const uint32_t gap = (kWidth - width) * sizeof(T) / kBlockBytes;
    const uint32_t skip = (columns - width) * sizeof(T);
    DataCopyExtParams copy{rows, static_cast<uint32_t>(width * sizeof(T)), skip, gap, 0};
    if (paired) {
        DataCopy(localInput, input, rows * columns);
    } else {
        DataCopyPad(localInput, input, copy, DataCopyPadExtParams<T>{false, 0, 0, 0});
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    auto src = reinterpret_cast<__ubuf__ T*>(localInput.GetPhyAddr());
    auto dst = reinterpret_cast<__ubuf__ T*>(localOutput.GetPhyAddr());
    auto tmp = reinterpret_cast<__ubuf__ float*>(scratch.GetPhyAddr());
    if (paired) {
        asc_vf_call<Groups<T, false, true>>(src, dst, tmp, rows / 8);
    } else if (rows % 4 == 0) {
        asc_vf_call<Groups<T, false>>(src, dst, tmp, rows / 4);
    } else {
        asc_vf_call<LongRows<T, false>>(src, dst, tmp, 1, rows * kWidth, rows);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if (paired) {
        DataCopy(output, localOutput, rows * columns);
    } else {
        copy.srcStride = gap;
        copy.dstStride = skip;
        DataCopyPad(output, localOutput, copy);
    }
}
} // namespace SoftmaxV2FastArch35
#endif
#endif // SOFTMAX_V2_FAST_ARCH35_H
