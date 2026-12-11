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
 * \file foreach_sinh_regbase.h
 * \brief Register-resident vector compute for foreach_sinh on Ascend950.
 *
 * Aligned with the ops-math single-tensor `sinh` operator (math/sinh/op_kernel/arch35/sinh_kernel.h):
 * tiny/special-value raw-bit restore, small-value polynomial, Cody-Waite reduction and the
 * asinh(FLT_MAX) overflow guard (~1 ULP).  The vector body is split into __simd_callee__ helpers
 * (SinhF32Group / SinhNarrowPair / SinhNarrowTail); SinhVF only dispatches by dtype and strides.
 * Transport (GM<->UB double buffering) is owned by ForeachFlatRegbase::TypedFlowMover.
 */

#ifndef FOREACH_SINH_REGBASE_H
#define FOREACH_SINH_REGBASE_H

#include "../../foreach_utils/arch35/foreach_flat_flow_regbase.h"
#include "kernel_operator.h"
#include <type_traits>

namespace NsForeachSinhVf {
namespace R = AscendC::Reg;

inline constexpr R::CastTrait kWiden = {R::RegLayout::ZERO, R::SatMode::UNKNOWN, R::MaskMergeMode::ZEROING,
                                        AscendC::RoundMode::UNKNOWN};
inline constexpr R::CastTrait kNarrow = {R::RegLayout::ZERO, R::SatMode::NO_SAT, R::MaskMergeMode::ZEROING,
                                         AscendC::RoundMode::CAST_RINT};
inline constexpr R::CastTrait kF2I = {R::RegLayout::UNKNOWN, R::SatMode::NO_SAT, R::MaskMergeMode::ZEROING,
                                      AscendC::RoundMode::CAST_RINT};
inline constexpr R::CastTrait kI2F = {R::RegLayout::UNKNOWN, R::SatMode::UNKNOWN, R::MaskMergeMode::ZEROING,
                                      AscendC::RoundMode::CAST_RINT};
inline constexpr R::DivSpecificMode kDivMode = {R::MaskMergeMode::ZEROING, false,
                                                AscendC::DivAlgo::PRECISION_1ULP_FTZ_TRUE};

// Bit patterns.  kF32Guard / kF16Guard / kBf16Guard = asinh(FLT_MAX)/asinh(65504) style overflow edges.
inline constexpr uint32_t kF32AbsMask = 0x7fffffffu;
inline constexpr uint32_t kF32SignMask = 0x80000000u;
inline constexpr uint32_t kF32Tiny = 0x39800000u; // 2^-12
inline constexpr uint32_t kF32One = 0x3f800000u;  // 1.0f
inline constexpr uint32_t kF32Guard = 0x42b30000u;
inline constexpr uint32_t kInfBits = 0x7f800000u; // fp32 +inf
inline constexpr uint32_t kNarrowAbsMask = 0x7fffu;
inline constexpr uint32_t kNarrowSignMask = 0x8000u;
inline constexpr uint32_t kF16Tiny = 0x0c00u;
inline constexpr uint32_t kBf16Tiny = 0x3980u;
inline constexpr uint32_t kF16Guard = 0x5598u;
inline constexpr uint32_t kBf16Guard = 0x42b3u;
inline constexpr uint32_t kF16Inf = 0x7c00u;
inline constexpr uint32_t kBf16Inf = 0x7f80u;

// Reduction / reproducibility constants.
inline constexpr float kLog2e = 0x1.715476p+0f;     // log2(e)
inline constexpr float kLn2HiNeg = -0x1.62e430p-1f; // -ln2 high part
inline constexpr float kLn2Lo = 0x1.05c610p-29f;    // ln2 low part
inline constexpr int32_t kExpBias = 125;            // exponent bias used when re-scaling by 2^j
inline constexpr int16_t kMantissaShift = 23;       // int32 -> float bit position
inline constexpr int16_t kSignBitShift = 16;        // fp16/bf16 sign bit -> uint32 top bit

// Arithmetic scalars.
inline constexpr float kZero = 0.0f;
inline constexpr float kOne = 1.0f;
inline constexpr float kTwo = 2.0f;
inline constexpr float kNegOne = -1.0f;
inline constexpr float kHalf = 0.5f;
inline constexpr float kEighth = 0.125f;
inline constexpr float kOneSixth = 0x1.555556p-3f; // 1/6
inline constexpr float kOne24th = 0x1.555556p-5f;  // 1/24
inline constexpr float kOne120th = 0x1.111111p-7f; // 1/120

// fp32 small-value polynomial |x|<1: sinh(x) = x*(1 + x^2*(c0 + x^2*(c1 + x^2*c2))).
inline constexpr float kSmallC0 = 0x1.7a15b4p-19f;
inline constexpr float kSmallC1 = 0x1.9ffe92p-13f;
inline constexpr float kSmallC2 = 0x1.111134p-7f;

// fp32 large-value exp Taylor tail (degree-eight), used before reconstruction.
inline constexpr float kExpT0 = 0x1.a01a02p-16f;
inline constexpr float kExpT1 = 0x1.a01a02p-13f;
inline constexpr float kExpT2 = 0x1.6c16c2p-10f;
inline constexpr float kExpT3 = 0x1.111112p-7f;

// --------------------------------------------------------------------------
// fp32: one 64-lane group.
// --------------------------------------------------------------------------
template <typename T>
__simd_callee__ inline void SinhF32Group(__ubuf__ T* dst, __ubuf__ T* src, uint32_t base, R::MaskReg active)
{
    R::RegTensor<uint32_t> raw, absBits, signBits, constantBits, safeBits, resultBits;
    R::RegTensor<int32_t> j;
    R::RegTensor<float> a, smallA, largeA, zero, one, q, p, c, small, large, jf, r, e, u, w;
    R::MaskReg tiny, aboveTiny, belowGuard, mathMask, smallMask, largeMask, highMask, specialMask;

    R::LoadAlign<uint32_t, R::LoadDist::DIST_NORM>(raw, reinterpret_cast<__ubuf__ uint32_t*>(src + base));
    R::Duplicate(constantBits, kF32AbsMask, active);
    R::And(absBits, raw, constantBits, active);
    R::Duplicate(constantBits, kF32SignMask, active);
    R::And(signBits, raw, constantBits, active);
    R::Compares<uint32_t, AscendC::CMPMODE::LE>(tiny, absBits, kF32Tiny, active);
    R::Compares<uint32_t, AscendC::CMPMODE::GT>(aboveTiny, absBits, kF32Tiny, active);
    R::Compares<uint32_t, AscendC::CMPMODE::LT>(belowGuard, absBits, kF32Guard, active);
    R::And(mathMask, aboveTiny, belowGuard, active);
    R::Compares<uint32_t, AscendC::CMPMODE::LT>(smallMask, absBits, kF32One, mathMask);
    R::Compares<uint32_t, AscendC::CMPMODE::GE>(largeMask, absBits, kF32One, mathMask);
    R::Compares<uint32_t, AscendC::CMPMODE::GE>(highMask, absBits, kF32Guard, active);
    R::Compares<uint32_t, AscendC::CMPMODE::GE>(specialMask, absBits, kInfBits, active);
    R::Duplicate(constantBits, kF32One, active);
    R::Select(safeBits, absBits, constantBits, mathMask);
    a = reinterpret_cast<R::RegTensor<float>&>(safeBits);

    R::Duplicate(zero, kZero, active);
    R::Duplicate(one, kOne, active);
    // Both arithmetic chains execute, so inactive inputs must remain finite and safe.
    R::Select(smallA, a, zero, smallMask);
    R::Select(largeA, a, one, largeMask);

    // Small |x| (< 1): sinh(x) = x * (1 + x^2*(c0 + x^2*(c1 + x^2*c2))).
    R::Mul(q, smallA, smallA, active);
    R::Duplicate(p, kSmallC0, active);
    R::Duplicate(c, kSmallC1, active);
    R::MulAddDst(c, p, q, active);
    R::Duplicate(p, kSmallC2, active);
    R::MulAddDst(p, c, q, active);
    R::Duplicate(c, kOneSixth, active);
    R::MulAddDst(c, p, q, active);
    R::Mul(p, c, q, active);
    small = smallA;
    R::MulAddDst(small, p, smallA, active);

    // Large |x| (>= 1): Cody-Waite reduction keeps the exponential remainder within ln(2)/2.
    R::Muls(q, largeA, kLog2e, active);
    R::Cast<int32_t, float, kF2I>(j, q, active);
    R::Cast<float, int32_t, kI2F>(jf, j, active);
    r = largeA;
    R::Duplicate(c, kLn2HiNeg, active);
    R::MulAddDst(r, jf, c, active);
    p = r;
    R::Duplicate(c, kLn2Lo, active);
    R::MulAddDst(r, jf, c, active);
    R::Adds(j, j, kExpBias, active);
    R::ShiftLefts(j, j, kMantissaShift, active);
    // Recover the remainder rounding error before evaluating exp(r + e).
    R::Sub(e, p, r, active);
    R::MulAddDst(e, jf, c, active);
    // The square residual and two sum residuals preserve the exponential low part.
    R::Mul(q, r, r, active);
    R::Muls(w, q, kNegOne, active);
    R::MulAddDst(w, r, r, active);
    // Degree-eight Taylor tail: r^3 * (1/6 + r/24 + ... + r^5/40320).
    R::Duplicate(p, kExpT0, active);
    R::Duplicate(c, kExpT1, active);
    R::MulAddDst(c, p, r, active);
    p = c;
    R::Duplicate(c, kExpT2, active);
    R::MulAddDst(c, p, r, active);
    p = c;
    R::Duplicate(c, kExpT3, active);
    R::MulAddDst(c, p, r, active);
    p = c;
    R::Duplicate(c, kOne24th, active);
    R::MulAddDst(c, p, r, active);
    p = c;
    R::Duplicate(c, kOneSixth, active);
    R::MulAddDst(c, p, r, active);
    p = c;
    R::Add(u, one, r, active);
    R::Sub(c, u, one, active);
    R::Sub(c, r, c, active);
    R::Mul(p, p, r, active);
    R::MulAddDst(c, p, q, active);
    R::Muls(q, q, kHalf, active);
    R::Add(p, q, c, active);
    R::Sub(q, q, p, active);
    R::Add(c, q, c, active);
    R::Add(q, u, p, active);
    R::Sub(u, u, q, active);
    R::Add(u, u, p, active);
    R::Duplicate(p, kHalf, active);
    R::MulAddDst(c, p, w, active);
    R::MulAddDst(c, q, e, active);
    R::Add(c, u, c, active);
    // Keep exp(a)/4 split until the final FMA; neither part forms exp(a).
    R::Mul(u, q, reinterpret_cast<R::RegTensor<float>&>(j), active);
    R::Mul(p, c, reinterpret_cast<R::RegTensor<float>&>(j), active);
    R::Add(q, u, p, active);
    R::Duplicate(c, kEighth, active);
    R::Div<float, &kDivMode>(w, c, q, active);
    R::Muls(large, w, kNegOne, active);
    R::Duplicate(c, kTwo, active);
    R::MulAddDst(large, c, p, active);
    R::MulAddDst(large, c, u, active);

    R::Select(p, small, large, smallMask);

    resultBits = reinterpret_cast<R::RegTensor<uint32_t>&>(p);
    R::Duplicate(constantBits, kInfBits, active);
    R::Select(resultBits, constantBits, resultBits, highMask);
    R::Or(resultBits, resultBits, signBits, active);
    // Restore raw tiny/special bits after output rounding, including signed zero.
    R::Select(resultBits, raw, resultBits, tiny);
    R::Select(resultBits, raw, resultBits, specialMask);
    R::StoreAlign<uint32_t, R::StoreDist::DIST_NORM_B32>(reinterpret_cast<__ubuf__ uint32_t*>(dst + base), resultBits,
                                                         active);
}

// --------------------------------------------------------------------------
// fp16/bf16: one pair of 64-lane groups, stage-spliced to hide pipeline latency.
//   j = round(|x|*log2e), r = |x| - j*ln2_hi, q = r*r,
//   E ~ cosh(r) = 1 + q*(1/2 + q/24), O ~ sinh(r) = r*(1 + q*(1/6 + q/120)),
//   sinh(|x|) = 2*(2^(j-2)*(E+O) - 2^(-j-2)*(E-O)).
// --------------------------------------------------------------------------
template <typename T>
__simd_callee__ inline void SinhNarrowPair(__ubuf__ T* dst, __ubuf__ T* src, uint32_t baseA, uint32_t baseB,
                                           R::MaskReg activeA, R::MaskReg activeB)
{
    constexpr bool kF16 = std::is_same_v<T, half>;
    constexpr uint32_t kTiny = kF16 ? kF16Tiny : kBf16Tiny;
    constexpr uint32_t kGuard = kF16 ? kF16Guard : kBf16Guard;
    constexpr uint32_t kInf = kF16 ? kF16Inf : kBf16Inf;

    R::RegTensor<uint32_t> rawA, rawB, absA, absB, signA, signB, resA, resB;
    R::RegTensor<uint16_t> raw16A, raw16B;
    R::RegTensor<T> narrowA, narrowB;
    R::RegTensor<int32_t> jA, jB, loExpA, loExpB, loBaseBias, zeroI;
    R::RegTensor<float> aA, aB, qA, qB, jfA, jfB, rA, rB, eA, eB, uA, uB, pA, pB, cA, cB, ln2HiNeg, c24, c120;
    R::RegTensor<uint32_t> absMask, signMask, infBits;
    R::MaskReg tinyA, tinyB, highA, highB, specA, specB;

    R::Duplicate(absMask, kNarrowAbsMask);
    R::Duplicate(signMask, kNarrowSignMask);
    R::Duplicate(infBits, kInfBits);
    R::Duplicate(ln2HiNeg, kLn2HiNeg);
    R::Duplicate(c24, kOne24th);
    R::Duplicate(c120, kOne120th);
    R::Duplicate(loBaseBias, kExpBias);
    R::Duplicate(zeroI, int32_t{0});

    R::LoadAlign<uint16_t, R::LoadDist::DIST_UNPACK_B16>(raw16A, reinterpret_cast<__ubuf__ uint16_t*>(src + baseA));
    R::LoadAlign<uint16_t, R::LoadDist::DIST_UNPACK_B16>(raw16B, reinterpret_cast<__ubuf__ uint16_t*>(src + baseB));
    R::Cast<uint32_t, uint16_t, kWiden>(rawA, raw16A, activeA);
    R::Cast<uint32_t, uint16_t, kWiden>(rawB, raw16B, activeB);
    R::And(absA, rawA, absMask, activeA);
    R::And(absB, rawB, absMask, activeB);
    R::And(signA, rawA, signMask, activeA);
    R::And(signB, rawB, signMask, activeB);
    R::ShiftLefts(signA, signA, kSignBitShift, activeA);
    R::ShiftLefts(signB, signB, kSignBitShift, activeB);
    R::Compares<uint32_t, AscendC::CMPMODE::LE>(tinyA, absA, kTiny, activeA);
    R::Compares<uint32_t, AscendC::CMPMODE::LE>(tinyB, absB, kTiny, activeB);
    R::Compares<uint32_t, AscendC::CMPMODE::GE>(highA, absA, kGuard, activeA);
    R::Compares<uint32_t, AscendC::CMPMODE::GE>(highB, absB, kGuard, activeB);
    R::Compares<uint32_t, AscendC::CMPMODE::GE>(specA, absA, kInf, activeA);
    R::Compares<uint32_t, AscendC::CMPMODE::GE>(specB, absB, kInf, activeB);
    // Non-math lanes feed the poly garbage that the tail selects overwrite.
    R::Cast<float, T, kWiden>(aA, reinterpret_cast<R::RegTensor<T>&>(absA), activeA);
    R::Cast<float, T, kWiden>(aB, reinterpret_cast<R::RegTensor<T>&>(absB), activeB);
    R::Muls(qA, aA, kLog2e, activeA);
    R::Muls(qB, aB, kLog2e, activeB);
    R::Cast<int32_t, float, kF2I>(jA, qA, activeA);
    R::Cast<int32_t, float, kF2I>(jB, qB, activeB);
    R::Cast<float, int32_t, kI2F>(jfA, jA, activeA);
    R::Cast<float, int32_t, kI2F>(jfB, jB, activeB);
    rA = aA;
    rB = aB;
    R::MulAddDst(rA, jfA, ln2HiNeg, activeA);
    R::MulAddDst(rB, jfB, ln2HiNeg, activeB);
    R::Mul(qA, rA, rA, activeA);
    R::Mul(qB, rB, rB, activeB);
    R::Duplicate(cA, kHalf, activeA);
    R::Duplicate(cB, kHalf, activeB);
    R::MulAddDst(cA, c24, qA, activeA);
    R::MulAddDst(cB, c24, qB, activeB);
    R::Duplicate(eA, kOne, activeA);
    R::Duplicate(eB, kOne, activeB);
    R::MulAddDst(eA, qA, cA, activeA);
    R::MulAddDst(eB, qB, cB, activeB);
    R::Duplicate(cA, kOneSixth, activeA);
    R::Duplicate(cB, kOneSixth, activeB);
    R::MulAddDst(cA, c120, qA, activeA);
    R::MulAddDst(cB, c120, qB, activeB);
    R::Duplicate(uA, kOne, activeA);
    R::Duplicate(uB, kOne, activeB);
    R::MulAddDst(uA, cA, qA, activeA);
    R::MulAddDst(uB, cB, qB, activeB);
    R::Mul(uA, uA, rA, activeA);
    R::Mul(uB, uB, rB, activeB);
    // The lo scale exponent (bias - j) is clamped at zero so j > bias cannot shift into negative-inf bit patterns.
    R::Sub(loExpA, loBaseBias, jA, activeA);
    R::Sub(loExpB, loBaseBias, jB, activeB);
    R::Max(loExpA, loExpA, zeroI, activeA);
    R::Max(loExpB, loExpB, zeroI, activeB);
    R::ShiftLefts(loExpA, loExpA, kMantissaShift, activeA);
    R::ShiftLefts(loExpB, loExpB, kMantissaShift, activeB);
    R::Adds(jA, jA, kExpBias, activeA);
    R::Adds(jB, jB, kExpBias, activeB);
    R::ShiftLefts(jA, jA, kMantissaShift, activeA);
    R::ShiftLefts(jB, jB, kMantissaShift, activeB);
    R::Add(pA, eA, uA, activeA);
    R::Add(pB, eB, uB, activeB);
    R::Sub(cA, eA, uA, activeA);
    R::Sub(cB, eB, uB, activeB);
    R::Mul(pA, pA, reinterpret_cast<R::RegTensor<float>&>(jA), activeA);
    R::Mul(pB, pB, reinterpret_cast<R::RegTensor<float>&>(jB), activeB);
    R::Mul(cA, cA, reinterpret_cast<R::RegTensor<float>&>(loExpA), activeA);
    R::Mul(cB, cB, reinterpret_cast<R::RegTensor<float>&>(loExpB), activeB);
    R::Sub(pA, pA, cA, activeA);
    R::Sub(pB, pB, cB, activeB);
    R::Muls(pA, pA, kTwo, activeA);
    R::Muls(pB, pB, kTwo, activeB);
    resA = reinterpret_cast<R::RegTensor<uint32_t>&>(pA);
    resB = reinterpret_cast<R::RegTensor<uint32_t>&>(pB);
    R::Select(resA, infBits, resA, highA);
    R::Select(resB, infBits, resB, highB);
    R::Or(resA, resA, signA, activeA);
    R::Or(resB, resB, signB, activeB);
    R::Cast<T, float, kNarrow>(narrowA, reinterpret_cast<R::RegTensor<float>&>(resA), activeA);
    R::Cast<T, float, kNarrow>(narrowB, reinterpret_cast<R::RegTensor<float>&>(resB), activeB);
    resA = reinterpret_cast<R::RegTensor<uint32_t>&>(narrowA);
    resB = reinterpret_cast<R::RegTensor<uint32_t>&>(narrowB);
    // Restore raw tiny/special bits after output rounding, including signed zero.
    R::Select(resA, rawA, resA, tinyA);
    R::Select(resB, rawB, resB, tinyB);
    R::Select(resA, rawA, resA, specA);
    R::Select(resB, rawB, resB, specB);
    R::StoreAlign<uint16_t, R::StoreDist::DIST_PACK_B32>(reinterpret_cast<__ubuf__ uint16_t*>(dst + baseA),
                                                         reinterpret_cast<R::RegTensor<uint16_t>&>(resA), activeA);
    R::StoreAlign<uint16_t, R::StoreDist::DIST_PACK_B32>(reinterpret_cast<__ubuf__ uint16_t*>(dst + baseB),
                                                         reinterpret_cast<R::RegTensor<uint16_t>&>(resB), activeB);
}

// --------------------------------------------------------------------------
// fp16/bf16: single trailing 64-lane group (odd vfLoops).
// --------------------------------------------------------------------------
template <typename T>
__simd_callee__ inline void SinhNarrowTail(__ubuf__ T* dst, __ubuf__ T* src, uint32_t base, R::MaskReg active)
{
    constexpr bool kF16 = std::is_same_v<T, half>;
    constexpr uint32_t kTiny = kF16 ? kF16Tiny : kBf16Tiny;
    constexpr uint32_t kGuard = kF16 ? kF16Guard : kBf16Guard;
    constexpr uint32_t kInf = kF16 ? kF16Inf : kBf16Inf;

    R::RegTensor<uint32_t> rawA, absA, signA, resA;
    R::RegTensor<uint16_t> raw16A;
    R::RegTensor<T> narrowA;
    R::RegTensor<int32_t> jA, loExpA, loBaseBias, zeroI;
    R::RegTensor<float> aA, qA, jfA, rA, eA, uA, pA, cA, ln2HiNeg, c24, c120;
    R::RegTensor<uint32_t> absMask, signMask, infBits;
    R::MaskReg tinyA, highA, specA;

    R::Duplicate(absMask, kNarrowAbsMask);
    R::Duplicate(signMask, kNarrowSignMask);
    R::Duplicate(infBits, kInfBits);
    R::Duplicate(ln2HiNeg, kLn2HiNeg);
    R::Duplicate(c24, kOne24th);
    R::Duplicate(c120, kOne120th);
    R::Duplicate(loBaseBias, kExpBias);
    R::Duplicate(zeroI, int32_t{0});

    R::LoadAlign<uint16_t, R::LoadDist::DIST_UNPACK_B16>(raw16A, reinterpret_cast<__ubuf__ uint16_t*>(src + base));
    R::Cast<uint32_t, uint16_t, kWiden>(rawA, raw16A, active);
    R::And(absA, rawA, absMask, active);
    R::And(signA, rawA, signMask, active);
    R::ShiftLefts(signA, signA, kSignBitShift, active);
    R::Compares<uint32_t, AscendC::CMPMODE::LE>(tinyA, absA, kTiny, active);
    R::Compares<uint32_t, AscendC::CMPMODE::GE>(highA, absA, kGuard, active);
    R::Compares<uint32_t, AscendC::CMPMODE::GE>(specA, absA, kInf, active);
    R::Cast<float, T, kWiden>(aA, reinterpret_cast<R::RegTensor<T>&>(absA), active);
    R::Muls(qA, aA, kLog2e, active);
    R::Cast<int32_t, float, kF2I>(jA, qA, active);
    R::Cast<float, int32_t, kI2F>(jfA, jA, active);
    rA = aA;
    R::MulAddDst(rA, jfA, ln2HiNeg, active);
    R::Mul(qA, rA, rA, active);
    R::Duplicate(cA, kHalf, active);
    R::MulAddDst(cA, c24, qA, active);
    R::Duplicate(eA, kOne, active);
    R::MulAddDst(eA, qA, cA, active);
    R::Duplicate(cA, kOneSixth, active);
    R::MulAddDst(cA, c120, qA, active);
    R::Duplicate(uA, kOne, active);
    R::MulAddDst(uA, cA, qA, active);
    R::Mul(uA, uA, rA, active);
    R::Sub(loExpA, loBaseBias, jA, active);
    R::Max(loExpA, loExpA, zeroI, active);
    R::ShiftLefts(loExpA, loExpA, kMantissaShift, active);
    R::Adds(jA, jA, kExpBias, active);
    R::ShiftLefts(jA, jA, kMantissaShift, active);
    R::Add(pA, eA, uA, active);
    R::Sub(cA, eA, uA, active);
    R::Mul(pA, pA, reinterpret_cast<R::RegTensor<float>&>(jA), active);
    R::Mul(cA, cA, reinterpret_cast<R::RegTensor<float>&>(loExpA), active);
    R::Sub(pA, pA, cA, active);
    R::Muls(pA, pA, kTwo, active);
    resA = reinterpret_cast<R::RegTensor<uint32_t>&>(pA);
    R::Select(resA, infBits, resA, highA);
    R::Or(resA, resA, signA, active);
    R::Cast<T, float, kNarrow>(narrowA, reinterpret_cast<R::RegTensor<float>&>(resA), active);
    resA = reinterpret_cast<R::RegTensor<uint32_t>&>(narrowA);
    R::Select(resA, rawA, resA, tinyA);
    R::Select(resA, rawA, resA, specA);
    R::StoreAlign<uint16_t, R::StoreDist::DIST_PACK_B32>(reinterpret_cast<__ubuf__ uint16_t*>(dst + base),
                                                         reinterpret_cast<R::RegTensor<uint16_t>&>(resA), active);
}

// --------------------------------------------------------------------------
// Dispatch + stride over the tile.
// --------------------------------------------------------------------------
template <typename T, bool kHasTail>
__simd_vf__ inline void SinhVF(__ubuf__ T* dst, __ubuf__ T* src, uint32_t count, uint16_t vfLoops)
{
    constexpr bool kF32 = std::is_same_v<T, float>;
    constexpr uint32_t kVL = AscendC::VECTOR_REG_WIDTH / sizeof(float);

    if constexpr (kF32) {
        uint32_t remaining = count;
        for (uint16_t loop = 0; loop < vfLoops; ++loop) {
            const uint32_t base = static_cast<uint32_t>(loop) * kVL;
            R::MaskReg active = R::UpdateMask<float>(remaining);
            SinhF32Group<T>(dst, src, base, active);
        }
    } else {
        // One mask per 64-lane group: a trailing group may be partial, so each group needs its
        // own valid-lane mask (do not reuse a single full mask across groups).
        uint32_t remaining = count;
        const uint16_t pairLoops = static_cast<uint16_t>(vfLoops >> 1);
        for (uint16_t pr = 0; pr < pairLoops; ++pr) {
            const uint32_t baseA = static_cast<uint32_t>(pr) * (2u * kVL);
            R::MaskReg activeA = R::UpdateMask<float>(remaining);
            R::MaskReg activeB = R::UpdateMask<float>(remaining);
            SinhNarrowPair<T>(dst, src, baseA, baseA + kVL, activeA, activeB);
        }
        if constexpr (kHasTail) {
            R::MaskReg activeTail = R::UpdateMask<float>(remaining);
            SinhNarrowTail<T>(dst, src, static_cast<uint32_t>(vfLoops - 1u) * kVL, activeTail);
        }
    }
}

template <typename T>
__aicore__ inline void Compute(AscendC::LocalTensor<T>& output, AscendC::LocalTensor<T>& input, uint32_t count)
{
    constexpr uint32_t kVL = AscendC::VECTOR_REG_WIDTH / sizeof(float);
    auto* src = reinterpret_cast<__ubuf__ T*>(input.GetPhyAddr());
    auto* dst = reinterpret_cast<__ubuf__ T*>(output.GetPhyAddr());
    const uint16_t vfLoops = static_cast<uint16_t>(count / kVL + (count % kVL != 0));
    // Odd number of 64-lane groups -> one trailing single group.  Decide it here (outside the VF)
    // so the tail branch inside SinhVF is a compile-time `if constexpr`.
    if ((vfLoops & 1u) != 0u) {
        SinhVF<T, true>(dst, src, count, vfLoops);
    } else {
        SinhVF<T, false>(dst, src, count, vfLoops);
    }
}

} // namespace NsForeachSinhVf

namespace NsForeachSinhRegbase {
using namespace AscendC;

template <typename T>
struct SinhPolicy {
    static constexpr bool kUsesExtraUb = false;
    static constexpr bool kScalarBatchEnabled = true;

    __aicore__ static inline void Run(LocalTensor<T>* inputs, LocalTensor<T> output, float scalar, uint32_t dataCount)
    {
        (void)scalar;
        if (dataCount == 0U) {
            return;
        }
        NsForeachSinhVf::Compute<T>(output, inputs[0], dataCount);
    }
};

} // namespace NsForeachSinhRegbase

#endif // FOREACH_SINH_REGBASE_H
