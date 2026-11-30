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
 * \file ada_layer_norm_grad_common_arch35.h
 * \brief shared Reg helpers (load/copy/reduce-to-scalar) for the arch35 kernels.
 */
#ifndef ADA_LAYER_NORM_GRAD_COMMON_ARCH35_H
#define ADA_LAYER_NORM_GRAD_COMMON_ARCH35_H

#include "ada_layer_norm_grad_utils.h"

namespace AdaLayerNormGrad {
using namespace AscendC;
using namespace AscendC::Reg;

constexpr uint16_t V_LENGTH = VECTOR_REG_WIDTH / sizeof(float);

constexpr CastTrait castTraitB16ToB32 = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr CastTrait castTraitB32ToB16 = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING,
                                         RoundMode::CAST_RINT};

template <typename T>
__simd_callee__ inline void LoadTensor(RegTensor<float>& dst, __ubuf__ T* srcAddr, MaskReg& pregLoop)
{
    if constexpr (std::is_same_v<T, float>) {
        DataCopy(dst, srcAddr);
    } else {
        RegTensor<T> tmpB16;
        DataCopy<T, LoadDist::DIST_UNPACK_B16>(tmpB16, srcAddr);
        Cast<float, T, castTraitB16ToB32>(dst, tmpB16, pregLoop);
    }
}

template <typename T>
__simd_callee__ inline void CopyToTensor(__ubuf__ T* dstAddr, RegTensor<float>& src, MaskReg& pregLoop)
{
    if constexpr (std::is_same_v<T, float>) {
        DataCopy(dstAddr, src, pregLoop);
    } else {
        RegTensor<T> tmpB16;
        Cast<T, float, castTraitB32ToB16>(tmpB16, src, pregLoop);
        DataCopy<T, StoreDist::DIST_PACK_B32>(dstAddr, tmpB16, pregLoop);
    }
}

// Track the rounding error explicitly in long reductions and cancellation.
__simd_callee__ inline void FiniteResidual(RegTensor<float>& value, MaskReg& mask)
{
    RegTensor<float> magnitude, zero;
    MaskReg finite;
    Abs(magnitude, value, mask);
    CompareScalar<float, CMPMODE::LT>(finite, magnitude, __builtin_inff(), mask);
    Duplicate(zero, 0.0f, mask);
    Select(value, value, zero, finite);
}

__simd_callee__ inline void TwoSum(RegTensor<float>& hi, RegTensor<float>& lo, RegTensor<float>& a, RegTensor<float>& b,
                                   MaskReg& mask)
{
    RegTensor<float> back, temp;
    Add(hi, a, b, mask);
    Sub(back, hi, a, mask);
    Sub(temp, hi, back, mask);
    Sub(temp, a, temp, mask);
    Sub(back, b, back, mask);
    Add(lo, temp, back, mask);
    FiniteResidual(lo, mask);
}

__simd_callee__ inline void TwoProduct(RegTensor<float>& hi, RegTensor<float>& lo, RegTensor<float>& a,
                                       RegTensor<float>& b, MaskReg& mask)
{
    Mul(hi, a, b, mask);
    Muls(lo, hi, -1.0f, mask);
    MulAddDst(lo, a, b, mask);
    FiniteResidual(lo, mask);
}

__simd_callee__ inline void Accumulate(RegTensor<float>& hi, RegTensor<float>& lo, RegTensor<float>& term,
                                       RegTensor<float>& residual, MaskReg& mask)
{
    RegTensor<float> total, err;
    TwoSum(total, err, hi, term, mask);
    Add(err, err, lo, mask);
    Add(err, err, residual, mask);
    TwoSum(hi, lo, total, err, mask);
}

__simd_callee__ inline void AddPair(__ubuf__ float* sumAddr, __ubuf__ float* corrAddr, RegTensor<float>& value,
                                    RegTensor<float>& residual, MaskReg& mask)
{
    RegTensor<float> hi, lo;
    LoadTensor(hi, sumAddr, mask);
    LoadTensor(lo, corrAddr, mask);
    Accumulate(hi, lo, value, residual, mask);
    CopyToTensor(sumAddr, hi, mask);
    CopyToTensor(corrAddr, lo, mask);
}

__simd_callee__ inline void AddWithCorrection(__ubuf__ float* sumAddr, __ubuf__ float* corrAddr,
                                              RegTensor<float>& value, MaskReg& mask)
{
    RegTensor<float> zero;
    Duplicate(zero, 0.0f, mask);
    AddPair(sumAddr, corrAddr, value, zero, mask);
}

// (a+b) * c, including the low bits of both the sum and product.
__simd_callee__ inline void SumTimes(RegTensor<float>& hi, RegTensor<float>& lo, RegTensor<float>& a,
                                     RegTensor<float>& b, RegTensor<float>& c, MaskReg& m)
{
    RegTensor<float> sum, err, prod, tail;
    TwoSum(sum, err, a, b, m);
    TwoProduct(prod, tail, sum, c, m);
    MulAddDst(tail, err, c, m);
    FiniteResidual(tail, m);
    TwoSum(hi, lo, prod, tail, m);
}

__simd_callee__ inline void PairTimes(RegTensor<float>& hi, RegTensor<float>& lo, RegTensor<float>& a,
                                      RegTensor<float>& al, RegTensor<float>& b, RegTensor<float>& bl, MaskReg& m)
{
    RegTensor<float> prod, err;
    TwoProduct(prod, err, a, b, m);
    MulAddDst(err, al, b, m);
    MulAddDst(err, a, bl, m);
    FiniteResidual(err, m);
    TwoSum(hi, lo, prod, err, m);
}

__simd_callee__ inline void AffineGradientTerms(RegTensor<float>& weightTerm, RegTensor<float>& weightTail,
                                                RegTensor<float>& biasTerm, RegTensor<float>& biasTail,
                                                RegTensor<float>& scaleTerm, RegTensor<float>& scaleTail,
                                                RegTensor<float>& y, RegTensor<float>& yl, RegTensor<float>& dy,
                                                RegTensor<float>& x, RegTensor<float>& mean, RegTensor<float>& rstd,
                                                RegTensor<float>& scale, RegTensor<float>& weight,
                                                RegTensor<float>& bias, MaskReg& m)
{
    RegTensor<float> negMean, one, zero, affine, affineLo, t, tl;
    Duplicate(one, 1.0f, m);
    Duplicate(zero, 0.0f, m);
    Muls(negMean, mean, -1.0f, m);
    SumTimes(y, yl, x, negMean, rstd, m);
    SumTimes(biasTerm, biasTail, one, scale, dy, m);
    PairTimes(weightTerm, weightTail, biasTerm, biasTail, y, yl, m);
    PairTimes(affine, affineLo, y, yl, weight, zero, m);
    Accumulate(affine, affineLo, bias, zero, m);
    PairTimes(scaleTerm, scaleTail, affine, affineLo, dy, zero, m);
}

// Sum packed column tiles in two FP32 registers. Masked lanes must contribute zero.
__simd_callee__ inline void AccumulateColumn(RegTensor<float>& hi, RegTensor<float>& lo, RegTensor<float>& v,
                                             RegTensor<float>& vl, MaskReg& mask, MaskReg& full)
{
    RegTensor<float> zero, h, l;
    Duplicate(zero, 0.0f, full);
    Select(h, v, zero, mask);
    Select(l, vl, zero, mask);
    Accumulate(hi, lo, h, l, full);
}

__simd_callee__ inline void FinishColumn(RegTensor<float>& hi, RegTensor<float>& lo, __ubuf__ float* dst, MaskReg& full)
{
    RegTensor<float> a, b, al, bl;
    for (uint16_t width = V_LENGTH; width > 1; width >>= 1) {
        DeInterleave<float>(a, b, hi, hi);
        DeInterleave<float>(al, bl, lo, lo);
        Accumulate(a, al, b, bl, full);
        Move(hi, a, full);
        Move(lo, al, full);
    }
    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dst, hi, full);
    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dst + 1, lo, full);
}

__simd_callee__ inline void DividePair(RegTensor<float>& q, RegTensor<float>& ql, float h, float l, float denom,
                                       float denomLow, MaskReg& m)
{
    RegTensor<float> den, dl, orig, low, rounded, neg, residual;
    Duplicate(den, denom, m);
    Duplicate(dl, denomLow, m);
    Duplicate(orig, h, m);
    Duplicate(low, l, m);
    Div(rounded, orig, den, m);
    Muls(neg, rounded, -1.0f, m);
    Move(residual, orig, m);
    MulAddDst(residual, neg, den, m);
    Add(residual, residual, low, m);
    MulAddDst(residual, neg, dl, m);
    Div(residual, residual, den, m);
    FiniteResidual(residual, m);
    TwoSum(q, ql, rounded, residual, m);
}

__simd_callee__ inline void InputGradient(RegTensor<float>& dx, RegTensor<float>& dy, RegTensor<float>& x,
                                          RegTensor<float>& gamma, RegTensor<float>& scale, RegTensor<float>& mean,
                                          RegTensor<float>& rstd, RegTensor<float>& meanV, RegTensor<float>& meanVl,
                                          RegTensor<float>& meanVY, RegTensor<float>& meanVYl, MaskReg& m)
{
    RegTensor<float> one, zero, negMean, y, yl, g, gl, v, vl, t, tl, neg, negl, low;
    Duplicate(one, 1.0f, m);
    Duplicate(zero, 0.0f, m);
    Muls(negMean, mean, -1.0f, m);
    SumTimes(y, yl, x, negMean, rstd, m);
    SumTimes(g, gl, one, scale, dy, m);
    PairTimes(v, vl, g, gl, gamma, zero, m);
    Muls(neg, meanV, -1.0f, m);
    Muls(negl, meanVl, -1.0f, m);
    Accumulate(v, vl, neg, negl, m);
    PairTimes(t, tl, y, yl, meanVY, meanVYl, m);
    Muls(neg, t, -1.0f, m);
    Muls(negl, tl, -1.0f, m);
    Accumulate(v, vl, neg, negl, m);
    PairTimes(dx, low, v, vl, rstd, zero, m);
}

__simd_callee__ inline void ReduceSumToScalar(RegTensor<float>& acc, __ubuf__ float* tmpAddr, MaskReg& pregReduce,
                                              MaskReg& pregMerge)
{
    ReduceSum(acc, acc, pregReduce);
    DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(tmpAddr, acc, pregMerge);
}

__simd_callee__ inline void BroadcastScalar(RegTensor<float>& dst, __ubuf__ float* srcAddr)
{
    DataCopy<float, LoadDist::DIST_BRC_B32>(dst, srcAddr);
}

} // namespace AdaLayerNormGrad

#endif // ADA_LAYER_NORM_GRAD_COMMON_ARCH35_H
