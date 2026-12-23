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
 * \file foreach_pow_scalar_and_tensor_regbase.h
 * \brief RegBase compute policy for y = scalar ^ x (foreach_pow_scalar_and_tensor).
 *
 * Floating paths follow the reference powf implementation: split log2 base (hi/lo),
 * residual-preserving y * log2(|base|), and split exp2 reconstruction with a minimax
 * polynomial.  Because the base is a scalar, log2(|base|) is computed once per tile
 * and reused for every exponent lane.  IEEE special-value handling mirrors the
 * reference powf (y == 0 or base == 1 -> 1, NaN propagation, zero/inf sign and odd
 * integer rules, infinite exponents, and negative bases requiring integer exponents).
 * float16/bfloat16 exponents are promoted to float32, evaluated with the same kernel,
 * and rounded back once.
 */

#ifndef FOREACH_POW_SCALAR_AND_TENSOR_REGBASE_H
#define FOREACH_POW_SCALAR_AND_TENSOR_REGBASE_H

#include "../../foreach_utils/arch35/foreach_flat_flow_regbase.h"
#include "kernel_operator.h"

namespace NsForeachPowScalarAndTensorRegbase {
using namespace AscendC;

constexpr uint32_t PSAT_VL = VECTOR_REG_WIDTH / sizeof(float);

// fp16/bf16 exponent conversion chunks: two float conversion buffers within the
// 16KB tiling reserve.
constexpr uint32_t PSAT_FLOAT_CHUNK = 1024U;
constexpr uint32_t PSAT_TMP_BYTES = PSAT_FLOAT_CHUNK * sizeof(float) * 2U;

constexpr Reg::CastTrait PSAT_CAST_INT_TO_FLOAT = {
    Reg::RegLayout::ZERO,
    Reg::SatMode::NO_SAT,
    Reg::MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT,
};

constexpr Reg::CastTrait PSAT_CAST_FLOAT_TO_INT = {
    Reg::RegLayout::ZERO,
    Reg::SatMode::NO_SAT,
    Reg::MaskMergeMode::ZEROING,
    RoundMode::CAST_TRUNC,
};

constexpr Reg::DivSpecificMode PSAT_DIV_HIGH_PRECISION = {Reg::MaskMergeMode::ZEROING, true};

enum PsatFloatMode : int32_t {
    PSAT_FLOAT_ONE = 0,
    PSAT_FLOAT_ZERO_INF = 1,
    PSAT_FLOAT_NEG_ONE = 2,
    PSAT_FLOAT_NAN = 3,
    PSAT_FLOAT_POS = 4,
    PSAT_FLOAT_NEG = 5,
};

enum PsatIntBaseMode : int32_t {
    PSAT_BASE_INT_ONE = 0,
    PSAT_BASE_INT_NEG_ONE = 1,
    PSAT_BASE_INT_ZERO = 2,
    PSAT_BASE_INT_GENERAL = 3,
};

__aicore__ inline float PsatInfinity()
{
    uint32_t bits = 0x7F800000u;
    float value;
    __builtin_memcpy(&value, &bits, sizeof(value));
    return value;
}

__aicore__ inline float PsatQNaN()
{
    uint32_t bits = 0x7FC00000u;
    float value;
    __builtin_memcpy(&value, &bits, sizeof(value));
    return value;
}

__aicore__ inline float PsatFloatFromBits(uint32_t bits)
{
    float value;
    __builtin_memcpy(&value, &bits, sizeof(value));
    return value;
}

__aicore__ inline uint32_t PsatFloatToBits(float value)
{
    uint32_t bits;
    __builtin_memcpy(&bits, &value, sizeof(bits));
    return bits;
}

// Reference powf(value): odd finite integer test using trunc(y * 0.5) on the vector
// unit, matching the SIMT powf helper semantics for large magnitudes and infinities.
__simd_callee__ inline void PsatDetectOddInteger(Reg::MaskReg& oddMask, Reg::RegTensor<float, Reg::RegTraitNumOne>& yf,
                                                 Reg::RegTensor<float, Reg::RegTraitNumOne>& tmp0,
                                                 Reg::RegTensor<float, Reg::RegTraitNumOne>& tmp1, Reg::MaskReg& mask)
{
    Reg::Muls(tmp0, yf, 0.5f, mask);
    Reg::Truncate<float, RoundMode::CAST_TRUNC, Reg::MaskMergeMode::ZEROING>(tmp0, tmp0, mask);
    Reg::Add(tmp1, tmp0, tmp0, mask);
    Reg::Sub(tmp0, yf, tmp1, mask);
    Reg::Abs(tmp0, tmp0, mask);
    Reg::Compares<float, CMPMODE::EQ>(oddMask, tmp0, 1.0f, mask);
}

__simd_callee__ inline void PsatComputeLog2Base(float absBase, Reg::MaskReg& fullMask,
                                                Reg::RegTensor<float, Reg::RegTraitNumOne>& l2sum,
                                                Reg::RegTensor<float, Reg::RegTraitNumOne>& l2delta)
{
    Reg::RegTensor<float, Reg::RegTraitNumOne> xabs, scaled, xin, expBase, neg24;
    Reg::RegTensor<float, Reg::RegTraitNumOne> mant, m1, mp1, recip, oneFull, redHi, redSq, logPoly;
    Reg::RegTensor<float, Reg::RegTraitNumOne> l2hi, l2lo, redErr, redLo, tmp0, tmp1;
    Reg::RegTensor<float, Reg::RegTraitNumOne> log2eHi, log2eLo, negRedHi;
    Reg::RegTensor<uint32_t, Reg::RegTraitNumOne> bits, red, mantBits, sqrtHalf, redMask;
    Reg::MaskReg normalMask;

    Reg::Duplicate(xabs, absBase, fullMask);
    Reg::Compares<float, CMPMODE::GE>(normalMask, xabs, 1.17549435e-38f, fullMask);
    Reg::Muls(scaled, xabs, 16777216.0f, fullMask);
    Reg::Select(xin, xabs, scaled, normalMask);
    Reg::Duplicate(neg24, -24.0f, fullMask);
    Reg::Duplicate(expBase, 0.0f, fullMask);
    Reg::Select(expBase, expBase, neg24, normalMask);

    Reg::Move(bits, reinterpret_cast<Reg::RegTensor<uint32_t, Reg::RegTraitNumOne>&>(xin));
    Reg::Duplicate(sqrtHalf, 0x3F3504F3u, fullMask);
    Reg::Duplicate(redMask, 0xFF800000u, fullMask);
    Reg::Sub(red, bits, sqrtHalf, fullMask);
    Reg::And(red, red, redMask, fullMask);
    Reg::Sub(mantBits, bits, red, fullMask);
    mant = reinterpret_cast<Reg::RegTensor<float, Reg::RegTraitNumOne>&>(mantBits);

    Reg::Cast<float, int32_t, PSAT_CAST_INT_TO_FLOAT>(
        tmp0, reinterpret_cast<Reg::RegTensor<int32_t, Reg::RegTraitNumOne>&>(red), fullMask);
    Reg::Axpy(expBase, tmp0, 1.1920928955078125e-07f, fullMask);

    Reg::Adds(m1, mant, -1.0f, fullMask);
    Reg::Adds(mp1, mant, 1.0f, fullMask);
    Reg::Duplicate(oneFull, 1.0f, fullMask);
    Reg::Div<float, &PSAT_DIV_HIGH_PRECISION>(recip, oneFull, mp1, fullMask);
    Reg::Add(tmp0, m1, m1, fullMask);
    Reg::Mul(redHi, recip, tmp0, fullMask);
    Reg::Mul(redSq, redHi, redHi, fullMask);

    Reg::Duplicate(logPoly, 0.0006568862590938807f, fullMask);
    Reg::Duplicate(tmp1, 0.0032181653659790754318f, fullMask);
    Reg::FusedMulDstAdd(logPoly, redSq, tmp1, fullMask);
    Reg::Duplicate(tmp1, 0.018033718690276145935f, fullMask);
    Reg::FusedMulDstAdd(logPoly, redSq, tmp1, fullMask);
    Reg::Duplicate(tmp1, 0.12022458761930465698f, fullMask);
    Reg::FusedMulDstAdd(logPoly, redSq, tmp1, fullMask);
    Reg::Mul(logPoly, logPoly, redSq, fullMask);

    Reg::Duplicate(log2eHi, 1.4426950216293334961f, fullMask);
    Reg::Duplicate(log2eLo, 1.9251366722983220825e-08f, fullMask);
    Reg::Move(l2hi, expBase);
    Reg::MulAddDst(l2hi, redHi, log2eHi, fullMask);

    Reg::Sub(redErr, m1, redHi, fullMask);
    Reg::Add(redErr, redErr, redErr, fullMask);
    Reg::Neg(negRedHi, redHi, fullMask);
    Reg::MulAddDst(redErr, m1, negRedHi, fullMask);
    Reg::Mul(redLo, recip, redErr, fullMask);

    Reg::Sub(l2lo, expBase, l2hi, fullMask);
    Reg::MulAddDst(l2lo, redHi, log2eHi, fullMask);
    Reg::MulAddDst(l2lo, redLo, log2eHi, fullMask);
    Reg::MulAddDst(l2lo, redHi, log2eLo, fullMask);
    Reg::Muls(tmp0, logPoly, 3.0f, fullMask);
    Reg::MulAddDst(l2lo, redLo, tmp0, fullMask);
    Reg::MulAddDst(l2lo, redHi, logPoly, fullMask);

    Reg::Add(l2sum, l2hi, l2lo, fullMask);
    Reg::Sub(tmp0, l2sum, l2hi, fullMask);
    Reg::Sub(l2delta, l2lo, tmp0, fullMask);
}

__simd_callee__ inline void PsatExp2Poly(Reg::RegTensor<float, Reg::RegTraitNumOne>& poly,
                                         Reg::RegTensor<float, Reg::RegTraitNumOne>& frac, Reg::MaskReg& mask)
{
    Reg::RegTensor<float, Reg::RegTraitNumOne> cReg;
    Reg::Duplicate(poly, 0.00015239251661114395f, mask);
    Reg::Duplicate(cReg, 0.0013391353422775864601f, mask);
    Reg::FusedMulDstAdd(poly, frac, cReg, mask);
    Reg::Duplicate(cReg, 0.0096188392490148544312f, mask);
    Reg::FusedMulDstAdd(poly, frac, cReg, mask);
    Reg::Duplicate(cReg, 0.055503588169813156128f, mask);
    Reg::FusedMulDstAdd(poly, frac, cReg, mask);
    Reg::Duplicate(cReg, 0.24022644758224487305f, mask);
    Reg::FusedMulDstAdd(poly, frac, cReg, mask);
    Reg::Duplicate(cReg, 0.69314718246459960938f, mask);
    Reg::FusedMulDstAdd(poly, frac, cReg, mask);
    Reg::Duplicate(cReg, 1.0f, mask);
    Reg::FusedMulDstAdd(poly, frac, cReg, mask);
}

__simd_callee__ inline void PsatExp2Reconstruct(Reg::RegTensor<float, Reg::RegTraitNumOne>& yf,
                                                Reg::RegTensor<float, Reg::RegTraitNumOne>& poly,
                                                Reg::RegTensor<float, Reg::RegTraitNumOne>& rounded, Reg::MaskReg& mask)
{
    Reg::RegTensor<int32_t, Reg::RegTraitNumOne> exp2I;
    Reg::RegTensor<uint32_t, Reg::RegTraitNumOne> scaleHiBits, scaleAdjust, shiftedBits, zeroU, scaleHiPosBits, exp2U;
    Reg::MaskReg posMask;
    Reg::Compares<float, CMPMODE::GT>(posMask, rounded, 0.0f, mask);
    Reg::Cast<int32_t, float, PSAT_CAST_FLOAT_TO_INT>(exp2I, rounded, mask);
    Reg::Duplicate(scaleHiBits, 0x02000000u, mask);
    Reg::Duplicate(scaleHiPosBits, 0x7F000000u, mask);
    Reg::Select(scaleHiBits, scaleHiPosBits, scaleHiBits, posMask);
    Reg::Duplicate(scaleAdjust, 0x83000000u, mask);
    Reg::Duplicate(zeroU, 0u, mask);
    Reg::Select(scaleAdjust, zeroU, scaleAdjust, posMask);
    Reg::Move(exp2U, reinterpret_cast<Reg::RegTensor<uint32_t, Reg::RegTraitNumOne>&>(exp2I));
    Reg::ShiftLefts(shiftedBits, exp2U, static_cast<int16_t>(23), mask);
    Reg::Sub(shiftedBits, shiftedBits, scaleAdjust, mask);
    Reg::Mul(yf, poly, reinterpret_cast<Reg::RegTensor<float, Reg::RegTraitNumOne>&>(scaleHiBits), mask);
    Reg::Mul(yf, yf, reinterpret_cast<Reg::RegTensor<float, Reg::RegTraitNumOne>&>(shiftedBits), mask);
}

__simd_callee__ inline void PsatApplyNegativeBase(Reg::RegTensor<float, Reg::RegTraitNumOne>& yf,
                                                  Reg::RegTensor<float, Reg::RegTraitNumOne>& xf, float nanValue,
                                                  Reg::MaskReg& mask)
{
    Reg::RegTensor<float, Reg::RegTraitNumOne> floorY, tmpF, tmpF2, nanReg;
    Reg::MaskReg nonIntMask, oddMask;
    Reg::Truncate<float, RoundMode::CAST_FLOOR, Reg::MaskMergeMode::ZEROING>(floorY, xf, mask);
    Reg::Compare<float, CMPMODE::NE>(nonIntMask, floorY, xf, mask);
    PsatDetectOddInteger(oddMask, xf, tmpF, tmpF2, mask);
    Reg::Neg(tmpF, yf, mask);
    Reg::Select(yf, tmpF, yf, oddMask);
    Reg::Duplicate(nanReg, nanValue, mask);
    Reg::Select(yf, nanReg, yf, nonIntMask);
}

__simd_callee__ inline void PsatApplyFiniteSpecial(Reg::RegTensor<float, Reg::RegTraitNumOne>& yf,
                                                   Reg::RegTensor<float, Reg::RegTraitNumOne>& xf,
                                                   Reg::RegTensor<float, Reg::RegTraitNumOne>& absY, float infFilter,
                                                   float infValue, float nanValue, Reg::MaskReg& mask)
{
    Reg::RegTensor<float, Reg::RegTraitNumOne> tmpF, infReg, zeroReg, oneReg, nanReg;
    Reg::MaskReg yZeroMask, yInfMask, yNanMask, selMask;

    Reg::Compares<float, CMPMODE::EQ>(yZeroMask, xf, 0.0f, mask);
    Reg::Duplicate(oneReg, 1.0f, mask);
    Reg::Select(yf, oneReg, yf, yZeroMask);

    Reg::Compares<float, CMPMODE::EQ>(yInfMask, absY, infValue, mask);
    Reg::Muls(tmpF, xf, infFilter, mask);
    Reg::Compares<float, CMPMODE::GT>(selMask, tmpF, 0.0f, mask);
    Reg::Duplicate(infReg, infValue, mask);
    Reg::Duplicate(zeroReg, 0.0f, mask);
    Reg::Select(tmpF, infReg, zeroReg, selMask);
    Reg::Select(yf, tmpF, yf, yInfMask);

    Reg::Compare<float, CMPMODE::NE>(yNanMask, xf, xf, mask);
    Reg::Duplicate(nanReg, nanValue, mask);
    Reg::Select(yf, nanReg, yf, yNanMask);
}

__simd_callee__ inline void PsatPowModeNan(Reg::RegTensor<float, Reg::RegTraitNumOne>& yf,
                                           Reg::RegTensor<float, Reg::RegTraitNumOne>& xf, float nanValue,
                                           Reg::MaskReg& mask)
{
    Reg::RegTensor<float, Reg::RegTraitNumOne> oneReg;
    Reg::MaskReg yZeroMask;
    Reg::Compares<float, CMPMODE::EQ>(yZeroMask, xf, 0.0f, mask);
    Reg::Duplicate(yf, nanValue, mask);
    Reg::Duplicate(oneReg, 1.0f, mask);
    Reg::Select(yf, oneReg, yf, yZeroMask);
}

__simd_callee__ inline void PsatPowModeZeroInf(Reg::RegTensor<float, Reg::RegTraitNumOne>& yf,
                                               Reg::RegTensor<float, Reg::RegTraitNumOne>& xf, float baseDouble,
                                               float baseNegSpecial, float nanValue, Reg::MaskReg& mask)
{
    Reg::RegTensor<float, Reg::RegTraitNumOne> absY, tmpF, tmpF2, specialReg, oneReg, nanReg;
    Reg::MaskReg yZeroMask, yNanMask, yNegMask, oddMask;
    Reg::Abs(absY, xf, mask);
    Reg::Compares<float, CMPMODE::EQ>(yZeroMask, xf, 0.0f, mask);
    Reg::Compare<float, CMPMODE::NE>(yNanMask, xf, xf, mask);
    Reg::Compares<float, CMPMODE::LT>(yNegMask, xf, 0.0f, mask);
    PsatDetectOddInteger(oddMask, xf, tmpF, tmpF2, mask);
    Reg::Duplicate(specialReg, baseNegSpecial, mask);
    Reg::Duplicate(tmpF, baseDouble, mask);
    Reg::Select(specialReg, specialReg, tmpF, yNegMask);
    Reg::Abs(tmpF, specialReg, mask);
    Reg::Select(yf, specialReg, tmpF, oddMask);
    Reg::Duplicate(nanReg, nanValue, mask);
    Reg::Select(yf, nanReg, yf, yNanMask);
    Reg::Duplicate(oneReg, 1.0f, mask);
    Reg::Select(yf, oneReg, yf, yZeroMask);
}

__simd_callee__ inline void PsatPowModeNegOne(Reg::RegTensor<float, Reg::RegTraitNumOne>& yf,
                                              Reg::RegTensor<float, Reg::RegTraitNumOne>& xf, float infValue,
                                              float nanValue, Reg::MaskReg& mask)
{
    Reg::RegTensor<float, Reg::RegTraitNumOne> absY, floorY, tmpF, tmpF2, oneReg, negOneReg, nanReg;
    Reg::MaskReg yZeroMask, yInfMask, nonIntMask, oddMask;
    Reg::Abs(absY, xf, mask);
    Reg::Compares<float, CMPMODE::EQ>(yZeroMask, xf, 0.0f, mask);
    Reg::Compares<float, CMPMODE::EQ>(yInfMask, absY, infValue, mask);
    Reg::Truncate<float, RoundMode::CAST_FLOOR, Reg::MaskMergeMode::ZEROING>(floorY, xf, mask);
    Reg::Compare<float, CMPMODE::NE>(nonIntMask, floorY, xf, mask);
    PsatDetectOddInteger(oddMask, xf, tmpF, tmpF2, mask);
    Reg::Duplicate(yf, 1.0f, mask);
    Reg::Duplicate(negOneReg, -1.0f, mask);
    Reg::Select(yf, negOneReg, yf, oddMask);
    Reg::Duplicate(nanReg, nanValue, mask);
    Reg::Select(yf, nanReg, yf, nonIntMask);
    Reg::Duplicate(oneReg, 1.0f, mask);
    Reg::Select(yf, oneReg, yf, yZeroMask);
    Reg::Select(yf, oneReg, yf, yInfMask);
}

template <int32_t MODE>
__simd_callee__ inline void PsatPowFinite(Reg::RegTensor<float, Reg::RegTraitNumOne>& yf,
                                          Reg::RegTensor<float, Reg::RegTraitNumOne>& xf,
                                          Reg::RegTensor<float, Reg::RegTraitNumOne>& l2sum,
                                          Reg::RegTensor<float, Reg::RegTraitNumOne>& l2delta, float infFilter,
                                          float infValue, float nanValue, Reg::MaskReg& mask)
{
    Reg::RegTensor<float, Reg::RegTraitNumOne> absY, prodHi, prodLo, rounded, frac, poly, tmpF, infReg, zeroReg;
    Reg::MaskReg selMask, selMask2;

    Reg::Abs(absY, xf, mask);
    // product = y * (log2_hi + log2_lo) with residual preserving split.
    Reg::Mul(prodHi, l2sum, xf, mask);
    Reg::Neg(prodLo, prodHi, mask);
    Reg::MulAddDst(prodLo, l2sum, xf, mask);
    Reg::MulAddDst(prodLo, l2delta, xf, mask);

    Reg::Truncate<float, RoundMode::CAST_ROUND, Reg::MaskMergeMode::ZEROING>(rounded, prodHi, mask);
    Reg::Sub(tmpF, prodHi, rounded, mask);
    Reg::Add(frac, tmpF, prodLo, mask);

    PsatExp2Poly(poly, frac, mask);
    PsatExp2Reconstruct(yf, poly, rounded, mask);

    // Overflow / underflow guard beyond the reconstruct range.
    Reg::Abs(tmpF, prodHi, mask);
    Reg::Compares<float, CMPMODE::GT>(selMask, tmpF, 152.0f, mask);
    Reg::Compares<float, CMPMODE::GE>(selMask2, prodHi, 0.0f, mask);
    Reg::Duplicate(infReg, infValue, mask);
    Reg::Duplicate(zeroReg, 0.0f, mask);
    Reg::Select(tmpF, infReg, zeroReg, selMask2);
    Reg::Select(yf, tmpF, yf, selMask);

    if constexpr (MODE == PSAT_FLOAT_NEG) {
        PsatApplyNegativeBase(yf, xf, nanValue, mask);
    }
    PsatApplyFiniteSpecial(yf, xf, absY, infFilter, infValue, nanValue, mask);
}

template <int32_t MODE>
__simd_vf__ inline void PsatPowFloatVF(__ubuf__ float* expAddr, __ubuf__ float* outAddr, float absBase, float infFilter,
                                       float baseDouble, float baseNegSpecial, uint32_t dataCount, float infValue,
                                       float nanValue)
{
    const uint16_t repeatTimes = static_cast<uint16_t>((dataCount + PSAT_VL - 1U) / PSAT_VL);
    uint32_t remain = dataCount;
    Reg::MaskReg mask;
    Reg::RegTensor<float, Reg::RegTraitNumOne> xf, yf;
    Reg::RegTensor<float, Reg::RegTraitNumOne> l2sum, l2delta;

    if constexpr (MODE == PSAT_FLOAT_POS || MODE == PSAT_FLOAT_NEG) {
        Reg::MaskReg fullMask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        PsatComputeLog2Base(absBase, fullMask, l2sum, l2delta);
    }

    for (uint16_t i = 0; i < repeatTimes; ++i) {
        mask = Reg::UpdateMask<float, Reg::RegTraitNumOne>(remain);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(xf, expAddr + i * PSAT_VL);

        if constexpr (MODE == PSAT_FLOAT_ONE) {
            Reg::Duplicate(yf, 1.0f, mask);
        } else if constexpr (MODE == PSAT_FLOAT_NAN) {
            PsatPowModeNan(yf, xf, nanValue, mask);
        } else if constexpr (MODE == PSAT_FLOAT_ZERO_INF) {
            PsatPowModeZeroInf(yf, xf, baseDouble, baseNegSpecial, nanValue, mask);
        } else if constexpr (MODE == PSAT_FLOAT_NEG_ONE) {
            PsatPowModeNegOne(yf, xf, infValue, nanValue, mask);
        } else {
            PsatPowFinite<MODE>(yf, xf, l2sum, l2delta, infFilter, infValue, nanValue, mask);
        }
        Reg::StoreAlign<float, Reg::StoreDist::DIST_NORM_B32>(outAddr + i * PSAT_VL, yf, mask);
    }
}

template <int32_t MODE>
__simd_callee__ inline void PsatIntEval(Reg::RegTensor<int32_t, Reg::RegTraitNumOne>& acc,
                                        Reg::RegTensor<int32_t, Reg::RegTraitNumOne>& xInt, int32_t base,
                                        Reg::MaskReg& mask)
{
    Reg::RegTensor<int32_t, Reg::RegTraitNumOne> factor, one, shifted, andReg, selected;
    Reg::MaskReg bitMask, negMask;
    if constexpr (MODE == PSAT_BASE_INT_ONE) {
        Reg::Duplicate(acc, 1, mask);
    } else if constexpr (MODE == PSAT_BASE_INT_ZERO) {
        Reg::Compares<int32_t, CMPMODE::EQ>(bitMask, xInt, 0, mask);
        Reg::Duplicate(acc, 0, mask);
        Reg::Duplicate(one, 1, mask);
        Reg::Select(acc, one, acc, bitMask);
    } else if constexpr (MODE == PSAT_BASE_INT_NEG_ONE) {
        Reg::Duplicate(one, 1, mask);
        Reg::And(andReg, xInt, one, mask);
        Reg::Compares<int32_t, CMPMODE::EQ>(bitMask, andReg, 0, mask);
        Reg::Duplicate(acc, -1, mask);
        Reg::Select(acc, one, acc, bitMask);
    } else {
        Reg::Duplicate(one, 1, mask);
        Reg::Duplicate(acc, 1, mask);
        Reg::Duplicate(factor, base, mask);
        for (int32_t bit = 0; bit < 31; ++bit) {
            Reg::ShiftRights(shifted, xInt, static_cast<int16_t>(bit), mask);
            Reg::And(andReg, shifted, one, mask);
            Reg::Compares<int32_t, CMPMODE::EQ>(bitMask, andReg, 1, mask);
            Reg::Select(selected, factor, one, bitMask);
            Reg::Mul(acc, acc, selected, mask);
            Reg::Mul(factor, factor, factor, mask);
        }
        Reg::Compares<int32_t, CMPMODE::LT>(negMask, xInt, 0, mask);
        Reg::Duplicate(one, 0, mask);
        Reg::Select(acc, one, acc, negMask);
    }
}

template <typename T, int32_t MODE>
__simd_vf__ inline void PsatIntVF(__ubuf__ T* inAddr, __ubuf__ T* outAddr, int32_t base, uint32_t dataCount)
{
    const uint16_t repeatTimes = static_cast<uint16_t>((dataCount + PSAT_VL - 1U) / PSAT_VL);
    uint32_t remain = dataCount;
    __ubuf__ int32_t* inPtr = reinterpret_cast<__ubuf__ int32_t*>(inAddr);
    __ubuf__ int32_t* outPtr = reinterpret_cast<__ubuf__ int32_t*>(outAddr);

    for (uint16_t i = 0; i < repeatTimes; ++i) {
        Reg::MaskReg mask = Reg::UpdateMask<int32_t, Reg::RegTraitNumOne>(remain);
        Reg::RegTensor<int32_t, Reg::RegTraitNumOne> xInt, acc;
        Reg::LoadAlign<int32_t, Reg::LoadDist::DIST_NORM>(xInt, inPtr + i * PSAT_VL);
        PsatIntEval<MODE>(acc, xInt, base, mask);
        Reg::StoreAlign<int32_t, Reg::StoreDist::DIST_NORM_B32>(outPtr + i * PSAT_VL, acc, mask);
    }
}

__aicore__ inline void PsatDispatchFloat(__ubuf__ float* inAddr, __ubuf__ float* outAddr, float base,
                                         uint32_t dataCount)
{
    if (dataCount == 0U) {
        return;
    }
    uint32_t bits = PsatFloatToBits(base);
    uint32_t absBits = bits & 0x7FFFFFFFu;
    float absBase = PsatFloatFromBits(absBits);
    float baseDouble = base + base;
    uint32_t negSpecialBits = (bits & 0x80000000u) | ((absBits == 0x7F800000u) ? 0u : 0x7F800000u);
    float baseNegSpecial = PsatFloatFromBits(negSpecialBits);
    float infFilter = absBase > 1.0f ? 1.0f : -1.0f;
    const float infValue = PsatInfinity();
    const float nanValue = PsatQNaN();

    if (base != base) {
        PsatPowFloatVF<PSAT_FLOAT_NAN>(inAddr, outAddr, absBase, infFilter, baseDouble, baseNegSpecial, dataCount,
                                       infValue, nanValue);
    } else if (base == 1.0f) {
        PsatPowFloatVF<PSAT_FLOAT_ONE>(inAddr, outAddr, absBase, infFilter, baseDouble, baseNegSpecial, dataCount,
                                       infValue, nanValue);
    } else if (base == -1.0f) {
        PsatPowFloatVF<PSAT_FLOAT_NEG_ONE>(inAddr, outAddr, absBase, infFilter, baseDouble, baseNegSpecial, dataCount,
                                           infValue, nanValue);
    } else if (absBits == 0x7F800000u || absBase == 0.0f) {
        PsatPowFloatVF<PSAT_FLOAT_ZERO_INF>(inAddr, outAddr, absBase, infFilter, baseDouble, baseNegSpecial, dataCount,
                                            infValue, nanValue);
    } else if (base > 0.0f) {
        PsatPowFloatVF<PSAT_FLOAT_POS>(inAddr, outAddr, absBase, infFilter, baseDouble, baseNegSpecial, dataCount,
                                       infValue, nanValue);
    } else {
        PsatPowFloatVF<PSAT_FLOAT_NEG>(inAddr, outAddr, absBase, infFilter, baseDouble, baseNegSpecial, dataCount,
                                       infValue, nanValue);
    }
}

template <typename T, typename ScalarT>
struct PowScalarAndTensorPolicy {
    static constexpr bool kUsesExtraUb = false;
    static constexpr bool kScalarBatchEnabled = true;
    static constexpr uint32_t kTmpBytes = (IsSameType<T, float>::value || IsSameType<T, int32_t>::value) ?
                                              0U :
                                              PSAT_TMP_BYTES;

    __aicore__ static inline void RunWithTmp(LocalTensor<T>* inputs, LocalTensor<T> output, ScalarT scalar,
                                             uint32_t dataCount, LocalTensor<uint8_t> tmp)
    {
        if (dataCount == 0U) {
            return;
        }
        if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
            float base = static_cast<float>(scalar); // GPU opmath: raw fp32 base, no narrow dtype round
            LocalTensor<float> floatScratch = tmp.ReinterpretCast<float>();
            LocalTensor<float> expLocal = floatScratch;
            expLocal.SetSize(PSAT_FLOAT_CHUNK);
            LocalTensor<float> outLocal = floatScratch[PSAT_FLOAT_CHUNK];
            outLocal.SetSize(PSAT_FLOAT_CHUNK);
            for (uint32_t offset = 0U; offset < dataCount; offset += PSAT_FLOAT_CHUNK) {
                uint32_t chunk = dataCount - offset < PSAT_FLOAT_CHUNK ? dataCount - offset : PSAT_FLOAT_CHUNK;
                LocalTensor<T> inSlice = inputs[0][offset];
                LocalTensor<T> outSlice = output[offset];
                Cast(expLocal, inSlice, RoundMode::CAST_NONE, chunk);
                PipeBarrier<PIPE_V>();
                PsatDispatchFloat(reinterpret_cast<__ubuf__ float*>(expLocal.GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ float*>(outLocal.GetPhyAddr()), base, chunk);
                PipeBarrier<PIPE_V>();
                Cast(outSlice, outLocal, RoundMode::CAST_RINT, chunk);
                PipeBarrier<PIPE_V>();
            }
        } else {
            Run(inputs, output, scalar, dataCount);
        }
    }

    __aicore__ static inline void Run(LocalTensor<T>* inputs, LocalTensor<T> output, ScalarT scalar, uint32_t dataCount)
    {
        if (dataCount == 0U) {
            return;
        }
        if constexpr (IsSameType<T, float>::value) {
            PsatDispatchFloat(reinterpret_cast<__ubuf__ float*>(inputs[0].GetPhyAddr()),
                              reinterpret_cast<__ubuf__ float*>(output.GetPhyAddr()), static_cast<float>(scalar),
                              dataCount);
        } else if constexpr (IsSameType<T, int32_t>::value) {
            __ubuf__ T* inAddr = reinterpret_cast<__ubuf__ T*>(inputs[0].GetPhyAddr());
            __ubuf__ T* outAddr = reinterpret_cast<__ubuf__ T*>(output.GetPhyAddr());
            int64_t base = static_cast<int64_t>(scalar);
            if (base == 1) {
                PsatIntVF<T, PSAT_BASE_INT_ONE>(inAddr, outAddr, 1, dataCount);
            } else if (base == -1) {
                PsatIntVF<T, PSAT_BASE_INT_NEG_ONE>(inAddr, outAddr, -1, dataCount);
            } else if (base == 0) {
                PsatIntVF<T, PSAT_BASE_INT_ZERO>(inAddr, outAddr, 0, dataCount);
            } else {
                PsatIntVF<T, PSAT_BASE_INT_GENERAL>(inAddr, outAddr, static_cast<int32_t>(base), dataCount);
            }
        }
    }
};

} // namespace NsForeachPowScalarAndTensorRegbase

#endif // FOREACH_POW_SCALAR_AND_TENSOR_REGBASE_H
