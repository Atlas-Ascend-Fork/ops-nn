/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "kernel_operator.h"
#include <type_traits>

// Compensated arithmetic and vector traversal for the classic and flat SLAB plans.

namespace mvn_v2_stat {
inline constexpr uint32_t VL = AscendC::GetVecLen() / sizeof(float);
inline constexpr int64_t SL_BLOCK = 255;
inline constexpr int64_t RED_ROWS = 248; // WholeReduce* repeat chunk, a multiple of 8

enum class StrideOp { Add, Sub, Copy };

template <StrideOp OP>
__aicore__ inline void StrideRepeat(const AscendC::LocalTensor<float>& dst, int64_t dp,
                                    const AscendC::LocalTensor<float>& s0, int64_t p0,
                                    const AscendC::LocalTensor<float>& s1, int64_t p1, int64_t lanes, int64_t rows)
{
    for (int64_t off = 0; off < lanes; off += static_cast<int64_t>(VL)) {
        const uint64_t mask = lanes - off < static_cast<int64_t>(VL) ? lanes - off : static_cast<int64_t>(VL);
        for (int64_t r0 = 0; r0 < rows; r0 += SL_BLOCK) {
            const int64_t n = rows - r0 < SL_BLOCK ? rows - r0 : SL_BLOCK;
            const uint8_t rd = n > 1 ? static_cast<uint8_t>(dp / 8) : 0;
            const uint8_t r0s = n > 1 ? static_cast<uint8_t>(p0 / 8) : 0;
            const uint8_t r1s = n > 1 ? static_cast<uint8_t>(p1 / 8) : 0;
            if constexpr (OP == StrideOp::Add) {
                AscendC::Add(dst[r0 * dp + off], s0[r0 * p0 + off], s1[r0 * p1 + off], mask, static_cast<uint8_t>(n),
                             AscendC::BinaryRepeatParams{1, 1, 1, rd, r0s, r1s});
            } else if constexpr (OP == StrideOp::Sub) {
                AscendC::Sub(dst[r0 * dp + off], s0[r0 * p0 + off], s1[r0 * p1 + off], mask, static_cast<uint8_t>(n),
                             AscendC::BinaryRepeatParams{1, 1, 1, rd, r0s, r1s});
            } else {
                AscendC::Copy<float>(dst[r0 * dp + off], s0[r0 * p0 + off], mask, static_cast<uint8_t>(n),
                                     AscendC::CopyRepeatParams{1, 1, rd, r0s});
            }
        }
    }
}

__aicore__ inline void StrideCopy(const AscendC::LocalTensor<float>& dst, int64_t dp,
                                  const AscendC::LocalTensor<float>& s, int64_t p, int64_t lanes, int64_t rows)
{
    StrideRepeat<StrideOp::Copy>(dst, dp, s, p, s, p, lanes, rows);
}

enum class RowOp { Sum, Max, Accumulate };

// Max uses 8 * rows scratch lanes for value/index results, then rows lanes for the extracted values.
// Sum writes the first lane window to dst. Accumulate adds every window to its existing dst.
template <RowOp OP>
__aicore__ inline void RowReduce(const AscendC::LocalTensor<float>& src, int64_t off, int64_t cnt, int64_t rows,
                                 const AscendC::LocalTensor<float>& dst, int64_t pitch,
                                 const AscendC::LocalTensor<float>& scratch)
{
    const int64_t chunk = OP == RowOp::Max && rows < RED_ROWS ? rows : RED_ROWS;
    for (int64_t o = off; o < off + cnt; o += static_cast<int64_t>(VL)) {
        const int32_t w = static_cast<int32_t>(off + cnt - o < static_cast<int64_t>(VL) ? off + cnt - o : VL);
        const AscendC::LocalTensor<float> out = OP == RowOp::Sum && o == off ? dst : scratch;
        for (int64_t r0 = 0; r0 < rows; r0 += chunk) {
            const int32_t n = static_cast<int32_t>(rows - r0 < chunk ? rows - r0 : chunk);
            const int32_t stride = n > 1 ? static_cast<int32_t>(pitch / 8) : 0;
            if constexpr (OP == RowOp::Max) {
                AscendC::WholeReduceMax(scratch[8 * r0], src[r0 * pitch + o], w, n, 4, 1, stride);
                AscendC::WholeReduceSum(scratch[8 * rows + r0], scratch[8 * r0], 1, n, 1, 1, 1);
            } else {
                AscendC::WholeReduceSum(out[r0], src[r0 * pitch + o], w, n, 1, 1, stride);
            }
        }
        if constexpr (OP == RowOp::Max) {
            if (o == off) {
                AscendC::Copy(dst, scratch[8 * rows], static_cast<uint32_t>(rows));
            } else {
                AscendC::Max(dst, dst, scratch[8 * rows], static_cast<int32_t>(rows));
            }
        } else if (OP == RowOp::Accumulate || o != off) {
            AscendC::Add(dst, dst, scratch, static_cast<int32_t>(rows));
        }
    }
}

__aicore__ inline void RowSum(const AscendC::LocalTensor<float>& src, int64_t off, int64_t cnt, int64_t rows,
                              const AscendC::LocalTensor<float>& dst, int64_t pitch,
                              const AscendC::LocalTensor<float>& q3)
{
    RowReduce<RowOp::Sum>(src, off, cnt, rows, dst, pitch, q3);
}

__aicore__ inline void RowMax(const AscendC::LocalTensor<float>& src, int64_t L, int64_t rows,
                              const AscendC::LocalTensor<float>& dst, const AscendC::LocalTensor<float>& red8,
                              int64_t pitch)
{
    RowReduce<RowOp::Max>(src, 0, L, rows, dst, pitch, red8);
}

// a += b with the TwoSum rounding error left in b (n contiguous lanes); z, t are n-lane temporaries.
__aicore__ inline void TwoSumVec(const AscendC::LocalTensor<float>& a, const AscendC::LocalTensor<float>& b,
                                 const AscendC::LocalTensor<float>& z, const AscendC::LocalTensor<float>& t, int64_t n)
{
    const int32_t c = static_cast<int32_t>(n);
    AscendC::Add(z, a, b, c);
    AscendC::Sub(t, z, b, c);
    AscendC::Sub(a, a, t, c);
    AscendC::Sub(t, z, t, c);
    AscendC::Sub(b, b, t, c);
    AscendC::Add(b, b, a, c);
    AscendC::Copy(a, z, static_cast<uint32_t>(n));
}

// Folds b into a with TwoSum; b keeps the error and u1/u2 keep their original scratch placement.
__aicore__ inline void StrideTwoSum(const AscendC::LocalTensor<float>& a, const AscendC::LocalTensor<float>& b,
                                    const AscendC::LocalTensor<float>& u1, const AscendC::LocalTensor<float>& u2,
                                    int64_t pitch, int64_t lanes, int64_t rows)
{
    StrideRepeat<StrideOp::Add>(u1, pitch, a, pitch, b, pitch, lanes, rows);
    StrideRepeat<StrideOp::Sub>(u2, pitch, u1, pitch, b, pitch, lanes, rows);
    StrideRepeat<StrideOp::Sub>(a, pitch, a, pitch, u2, pitch, lanes, rows);
    StrideRepeat<StrideOp::Sub>(u2, pitch, u1, pitch, u2, pitch, lanes, rows);
    StrideRepeat<StrideOp::Sub>(b, pitch, b, pitch, u2, pitch, lanes, rows);
    StrideRepeat<StrideOp::Add>(b, pitch, b, pitch, a, pitch, lanes, rows);
    StrideCopy(a, pitch, u1, pitch, lanes, rows);
}

// Folds lanes [boff, boff + 8) of every row into lanes [0, 8) with TwoSum; the error stays in b's lanes.
// All operand addresses are 32-byte multiples (boff is a multiple of 8). The temporaries live in t1 lanes
// [toff, toff + 16), i.e. behind the error accumulator [0, hAcc) once a halving level has run.
__aicore__ inline void Step8(const AscendC::LocalTensor<float>& src, int64_t boff, int64_t rows,
                             const AscendC::LocalTensor<float>& t1, int64_t toff, int64_t pitch)
{
    for (int64_t r0 = 0; r0 < rows; r0 += SL_BLOCK) {
        const int64_t n = rows - r0 < SL_BLOCK ? rows - r0 : SL_BLOCK;
        const AscendC::LocalTensor<float> a = src[r0 * pitch];
        const AscendC::LocalTensor<float> b = src[r0 * pitch + boff];
        const AscendC::LocalTensor<float> u1 = t1[r0 * pitch + toff];
        const AscendC::LocalTensor<float> u2 = t1[r0 * pitch + toff + 8];
        StrideTwoSum(a, b, u1, u2, pitch, 8, n);
    }
}

// Exact (TwoSum) per-row sum of a [rows][L] plane `src` in place, pitch `pitch`. Only 32-byte aligned operand
// addresses are used: halving levels run while lanes is a multiple of 16 and >= 32; otherwise the top
// 8-lane block is folded into lanes [0, 8) (Step8). Every step keeps its TwoSum errors in the lanes it
// just freed (b lanes), so the dead lanes [8, L) of src hold disjoint error sets that are summed once.
// Errors of the first halving level stay in src; errors of the later levels accumulate in t1 lanes
// [0, hAcc) (level 0 parks its sums there, so the first error level overwrites them).
// The final 8 partial sums per row are extracted with single-lane WholeReduceSum into t2 as [8][M8]
// contiguous vectors and combined by three TwoSum levels. outHi = rounded sum, outErr = errors.
// t1, t2 are full planes (rows * pitch floats); q3 is used as a window scratch.
__aicore__ inline void FoldTwoSum(const AscendC::LocalTensor<float>& src, int64_t L, int64_t rows,
                                  const AscendC::LocalTensor<float>& t1, const AscendC::LocalTensor<float>& t2,
                                  const AscendC::LocalTensor<float>& outHi, const AscendC::LocalTensor<float>& outErr,
                                  int64_t pitch, int64_t m8, const AscendC::LocalTensor<float>& q3)
{
    int64_t lanes = L;
    int64_t level = 0;
    int64_t hAcc = 0;
    while (lanes > 16) {
        if (lanes < 32 || (lanes & 15) != 0) {
            Step8(src, lanes - 8, rows, t1, hAcc, pitch);
            lanes -= 8;
            continue;
        }
        const int64_t half = lanes / 2;
        if (level == 1) {
            hAcc = half;
        }
        const int64_t ub = level == 0 ? 0 : hAcc;
        for (int64_t off = 0; off < half; off += static_cast<int64_t>(VL)) {
            const int64_t cnt = half - off < static_cast<int64_t>(VL) ? half - off : static_cast<int64_t>(VL);
            for (int64_t r0 = 0; r0 < rows; r0 += SL_BLOCK) {
                const int64_t n = rows - r0 < SL_BLOCK ? rows - r0 : SL_BLOCK;
                const AscendC::LocalTensor<float> a = src[r0 * pitch + off];
                const AscendC::LocalTensor<float> b = src[r0 * pitch + off + half];
                const AscendC::LocalTensor<float> u1 = t1[r0 * pitch + ub + off];
                const AscendC::LocalTensor<float> u2 = t1[r0 * pitch + ub + half + off];
                StrideTwoSum(a, b, u1, u2, pitch, cnt, n);
                if (level == 1) {
                    StrideCopy(t1[r0 * pitch + off], pitch, b, pitch, cnt, n);
                } else if (level > 1) {
                    StrideRepeat<StrideOp::Add>(t1[r0 * pitch + off], pitch, t1[r0 * pitch + off], pitch, b, pitch, cnt,
                                                n);
                }
            }
        }
        level += 1;
        lanes = half;
    }
    if (lanes > 8) {
        Step8(src, 8, rows, t1, hAcc, pitch);
    }
    const int32_t nr = static_cast<int32_t>(rows);
    for (int64_t k = 0; k < 8; ++k) {
        for (int64_t r0 = 0; r0 < rows; r0 += RED_ROWS) {
            const int64_t n = rows - r0 < RED_ROWS ? rows - r0 : RED_ROWS;
            const uint64_t laneMask[2] = {1ULL << k, 0ULL}; // bit mode: lane k only
            AscendC::WholeReduceSum(t2[k * m8 + r0], src[r0 * pitch], laneMask, static_cast<int32_t>(n), 1, 1,
                                    n > 1 ? static_cast<int32_t>(pitch / 8) : 0);
        }
    }
    for (int64_t k = 0; k < 4; ++k) {
        TwoSumVec(t2[k * m8], t2[(k + 4) * m8], outHi, outErr, rows);
    }
    for (int64_t k = 0; k < 2; ++k) {
        TwoSumVec(t2[k * m8], t2[(k + 2) * m8], outHi, outErr, rows);
    }
    TwoSumVec(t2[0], t2[m8], outHi, outErr, rows);
    AscendC::Copy(outErr, t2[m8], static_cast<uint32_t>(rows));
    for (int64_t k = 2; k < 8; ++k) {
        AscendC::Add(outErr, outErr, t2[k * m8], nr);
    }
    RowReduce<RowOp::Accumulate>(src, 8, L - 8, rows, outErr, pitch, q3);
    RowReduce<RowOp::Accumulate>(t1, 0, hAcc, rows, outErr, pitch, q3);
    AscendC::Copy(outHi, t2[0], static_cast<uint32_t>(rows));
}

__aicore__ inline void AccTwoSum(const AscendC::LocalTensor<float>& acc, const AscendC::LocalTensor<float>& low,
                                 const AscendC::LocalTensor<float>& x, int64_t count,
                                 const AscendC::LocalTensor<float>& q, const AscendC::LocalTensor<float>& q2,
                                 const AscendC::LocalTensor<float>& q3)
{
    const int32_t n = static_cast<int32_t>(count);
    AscendC::Add(q, acc, x, n);
    AscendC::Sub(q2, q, acc, n);
    AscendC::Sub(q3, q, q2, n);
    AscendC::Sub(q2, x, q2, n);
    AscendC::Sub(q3, acc, q3, n);
    AscendC::Add(q3, q3, q2, n);
    AscendC::Add(low, low, q3, n);
    AscendC::Copy(acc, q, static_cast<uint32_t>(count));
}

// Count-mode compensated accumulation. Unlike AccTwoSum, this consumes x as scratch.
__aicore__ inline void LaneTwoSum(const AscendC::LocalTensor<float>& acc, const AscendC::LocalTensor<float>& comp,
                                  const AscendC::LocalTensor<float>& x, const AscendC::LocalTensor<float>& q,
                                  const AscendC::LocalTensor<float>& z, int64_t count)
{
    const int32_t n = static_cast<int32_t>(count);
    AscendC::Add(q, acc, x, n);
    AscendC::Sub(z, q, acc, n);
    AscendC::Sub(x, x, z, n);
    AscendC::Sub(z, q, z, n);
    AscendC::Sub(acc, acc, z, n);
    AscendC::Add(acc, acc, x, n);
    AscendC::Add(comp, comp, acc, n);
    AscendC::Copy(acc, q, static_cast<uint32_t>(count));
}

// Every lane of row r of the plane holds v[r]: one Duplicate per row over the whole pitch. The
// previous form (one Brcb plus one 8-lane strided copy per pitch/8 window) pays one strided repeat per
// row for every window, i.e. pitch/8 times the work of a dense whole-plane broadcast.
__aicore__ inline void ExpandRow(const AscendC::LocalTensor<float>& v, const AscendC::LocalTensor<float>& plane,
                                 int64_t rows, int64_t pitch)
{
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    for (int64_t r = 0; r < rows; ++r) {
        AscendC::Duplicate(plane[r * pitch], v.GetValue(r), static_cast<int32_t>(pitch));
    }
}

// Elementwise helpers keep every basic-API call within one 64-lane vector register: a count-mode call
// that spans several registers is not guaranteed to advance its operands on this core.
inline constexpr int64_t VCHUNK = 64;

template <typename Apply>
__aicore__ inline void ForVectorChunks(int64_t n, const Apply& apply)
{
    for (int64_t off = 0; off < n; off += VCHUNK) {
        const int64_t left = n - off;
        apply(off, static_cast<int32_t>(left < VCHUNK ? left : VCHUNK));
    }
}

__aicore__ inline void ChunkAdd(const AscendC::LocalTensor<float>& dst, int64_t doff,
                                const AscendC::LocalTensor<float>& a, int64_t aoff,
                                const AscendC::LocalTensor<float>& b, int64_t boff, int64_t n)
{
    ForVectorChunks(
        n, [&](int64_t off, int32_t c) __aicore__ { AscendC::Add(dst[doff + off], a[aoff + off], b[boff + off], c); });
}

__aicore__ inline void ChunkSub(const AscendC::LocalTensor<float>& dst, int64_t doff,
                                const AscendC::LocalTensor<float>& a, int64_t aoff,
                                const AscendC::LocalTensor<float>& b, int64_t boff, int64_t n)
{
    ForVectorChunks(
        n, [&](int64_t off, int32_t c) __aicore__ { AscendC::Sub(dst[doff + off], a[aoff + off], b[boff + off], c); });
}

__aicore__ inline void ChunkMul(const AscendC::LocalTensor<float>& dst, int64_t doff,
                                const AscendC::LocalTensor<float>& a, int64_t aoff,
                                const AscendC::LocalTensor<float>& b, int64_t boff, int64_t n)
{
    ForVectorChunks(
        n, [&](int64_t off, int32_t c) __aicore__ { AscendC::Mul(dst[doff + off], a[aoff + off], b[boff + off], c); });
}

__aicore__ inline void ChunkDiv(const AscendC::LocalTensor<float>& dst, int64_t doff,
                                const AscendC::LocalTensor<float>& a, int64_t aoff,
                                const AscendC::LocalTensor<float>& b, int64_t boff, int64_t n)
{
    ForVectorChunks(
        n, [&](int64_t off, int32_t c) __aicore__ { AscendC::Div(dst[doff + off], a[aoff + off], b[boff + off], c); });
}

__aicore__ inline void ChunkMax(const AscendC::LocalTensor<float>& dst, int64_t doff,
                                const AscendC::LocalTensor<float>& a, int64_t aoff,
                                const AscendC::LocalTensor<float>& b, int64_t boff, int64_t n)
{
    ForVectorChunks(
        n, [&](int64_t off, int32_t c) __aicore__ { AscendC::Max(dst[doff + off], a[aoff + off], b[boff + off], c); });
}

__aicore__ inline void ChunkMuls(const AscendC::LocalTensor<float>& dst, int64_t doff,
                                 const AscendC::LocalTensor<float>& a, int64_t aoff, float s, int64_t n)
{
    ForVectorChunks(n, [&](int64_t off, int32_t c) __aicore__ { AscendC::Muls(dst[doff + off], a[aoff + off], s, c); });
}

__aicore__ inline void ChunkAbs(const AscendC::LocalTensor<float>& dst, int64_t doff,
                                const AscendC::LocalTensor<float>& a, int64_t aoff, int64_t n)
{
    ForVectorChunks(n, [&](int64_t off, int32_t c) __aicore__ { AscendC::Abs(dst[doff + off], a[aoff + off], c); });
}

__aicore__ inline void ChunkCopy(const AscendC::LocalTensor<float>& dst, int64_t doff,
                                 const AscendC::LocalTensor<float>& a, int64_t aoff, int64_t n)
{
    ForVectorChunks(n, [&](int64_t off, int32_t c)
                           __aicore__ { AscendC::Copy(dst[doff + off], a[aoff + off], static_cast<uint32_t>(c)); });
}

template <typename D_T>
__aicore__ inline void ChunkCastIn(const AscendC::LocalTensor<float>& dst, int64_t doff,
                                   const AscendC::LocalTensor<D_T>& src, int64_t soff, int64_t n)
{
    ForVectorChunks(n, [&](int64_t off, int32_t c) __aicore__ {
        AscendC::Cast(dst[doff + off], src[soff + off], AscendC::RoundMode::CAST_NONE, static_cast<uint32_t>(c));
    });
}

template <typename D_T>
__aicore__ inline void ChunkCastOut(const AscendC::LocalTensor<D_T>& dst, int64_t doff,
                                    const AscendC::LocalTensor<float>& src, int64_t soff, int64_t n)
{
    ForVectorChunks(n, [&](int64_t off, int32_t c) __aicore__ {
        AscendC::Cast(dst[doff + off], src[soff + off], AscendC::RoundMode::CAST_RINT, static_cast<uint32_t>(c));
    });
}

__aicore__ inline void ChunkMaxs(const AscendC::LocalTensor<float>& dst, int64_t doff,
                                 const AscendC::LocalTensor<float>& a, int64_t aoff, float s, int64_t n)
{
    ForVectorChunks(n, [&](int64_t off, int32_t c) __aicore__ { AscendC::Maxs(dst[doff + off], a[aoff + off], s, c); });
}

__aicore__ inline void ChunkAdds(const AscendC::LocalTensor<float>& dst, int64_t doff,
                                 const AscendC::LocalTensor<float>& a, int64_t aoff, float s, int64_t n)
{
    ForVectorChunks(n, [&](int64_t off, int32_t c) __aicore__ { AscendC::Adds(dst[doff + off], a[aoff + off], s, c); });
}

__aicore__ inline void ChunkSqrt(const AscendC::LocalTensor<float>& dst, int64_t doff,
                                 const AscendC::LocalTensor<float>& a, int64_t aoff, int64_t n)
{
    ForVectorChunks(n, [&](int64_t off, int32_t c) __aicore__ { AscendC::Sqrt(dst[doff + off], a[aoff + off], c); });
}

__aicore__ inline void ChunkDuplicate(const AscendC::LocalTensor<float>& dst, int64_t doff, float v, int64_t n)
{
    ForVectorChunks(n, [&](int64_t off, int32_t c) __aicore__ { AscendC::Duplicate(dst[doff + off], v, c); });
}

template <typename D_T>
__aicore__ inline void AccChunk(const AscendC::LocalTensor<float>& accHi, int64_t dstOff,
                                const AscendC::LocalTensor<float>& accLo, const AscendC::LocalTensor<float>& x,
                                int64_t srcOff, int64_t count, const AscendC::LocalTensor<float>& q,
                                const AscendC::LocalTensor<float>& z)
{
    ForVectorChunks(count, [&](int64_t off, int32_t c) __aicore__ {
        if constexpr (std::is_same_v<D_T, float>) {
            LaneTwoSum(accHi[dstOff + off], accLo[dstOff + off], x[srcOff + off], q, z, c);
        } else {
            AscendC::Add(accHi[dstOff + off], accHi[dstOff + off], x[srcOff + off], c);
        }
    });
}

__aicore__ inline int32_t HalveToBinade(float& a)
{
    int32_t e = 0;
    while (a >= 2.0f) {
        a *= 0.5f;
        ++e;
    }
    return e;
}

// Apply 2^-e with the same repeated binary multiplication as the statistic passes.
__aicore__ inline float Pow2Multiplier(int32_t e)
{
    const float factor = e < 0 ? 2.0f : 0.5f;
    const int32_t steps = e < 0 ? -e : e;
    float s = 1.0f;
    for (int32_t i = 0; i < steps; ++i) {
        s *= factor;
    }
    return s;
}

// Classic SLAB rounds its per-m scale down to 2^-ceil(log2(amax)), and never scales up.
__aicore__ inline float Pow2Inv(float amax)
{
    if (!(amax > 1.0f)) {
        return 1.0f;
    }
    const int32_t e = HalveToBinade(amax);
    return Pow2Multiplier(e + (amax != 1.0f));
}

// Flat SLAB also scales up: the normalized magnitude is in [0.5, 2) for eligible FP32 maxima.
template <typename D_T>
__aicore__ inline float ScaleFromAmax(float amax)
{
    if constexpr (!std::is_same_v<D_T, float>) {
        return 1.0f;
    }
    if (!(amax > 0.0f) || !(amax < 3.0e38f)) {
        return 1.0f;
    }
    int32_t e = HalveToBinade(amax);
    while (amax < 0.5f) {
        amax *= 2.0f;
        --e;
    }
    return Pow2Multiplier(e);
}

// mu = (S_hi + S_lo) / R as two floats. The division is carried out in scalar with a Dekker product so the
// low word keeps the exact remainder; an fp32 reciprocal would round the mean by one ulp of mu, which is
// visible as an absolute offset on outputs near zero. Shared by the classic and the flat slab plans.
__aicore__ inline void ExactMean(const AscendC::LocalTensor<float>& shi, const AscendC::LocalTensor<float>& slo,
                                 const AscendC::LocalTensor<float>& outHi, const AscendC::LocalTensor<float>& outLo,
                                 int64_t count, float rf)
{
    const float c4097 = 4097.0f;
    for (int64_t m = 0; m < count; ++m) {
        const float sh = shi.GetValue(m);
        const float sl = slo.GetValue(m);
        const float q = sh / rf;
        const float qq = q * c4097;
        const float qh = qq - (qq - q);
        const float ql = q - qh;
        const float rr = rf * c4097;
        const float rh = rr - (rr - rf);
        const float rl = rf - rh;
        const float p = q * rf;
        const float err = ((qh * rh - p) + qh * rl + ql * rh) + ql * rl;
        float rem = (sh - p) - err;
        rem += sl;
        const float lo = rem / rf;
        const float hi = q + lo;
        outHi.SetValue(m, hi);
        outLo.SetValue(m, lo - (hi - q));
    }
}
} // namespace mvn_v2_stat
