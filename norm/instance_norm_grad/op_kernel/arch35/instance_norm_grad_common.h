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
 * \file instance_norm_grad_common.h
 * \brief regbase VF helpers for InstanceNormGrad (NDHWC channel-last, column-wise reduction over M).
 */
#ifndef INSTANCE_NORM_GRAD_COMMON_H
#define INSTANCE_NORM_GRAD_COMMON_H
#pragma once

#include "kernel_operator.h"
#include "../inc/kernel_utils.h"

namespace InstanceNormGrad {
using namespace AscendC;
using AscendC::Reg::Compare;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadDist;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::RegTensor;
using AscendC::Reg::Select;
using AscendC::Reg::StoreDist;
using AscendC::Reg::UpdateMask;
using ops::CeilAlign;

constexpr int DOUBLE_BUFFER = 2;
constexpr float INSTANCE_NORM_GRAD_EPS = 1e-6f;

__aicore__ inline constexpr uint32_t GetVRegSizeBytes()
{
#if __CCE_AICORE__ == 310 || __CCE_AICORE__ == 920
    return AscendC::VECTOR_REG_WIDTH;
#else
    return 256U;
#endif
}
__aicore__ inline constexpr uint32_t GetUbBlockSize() { return 32U; }

constexpr uint32_t VL_FP32 = GetVRegSizeBytes() / sizeof(float);
constexpr uint32_t BLK_B32 = GetUbBlockSize() / sizeof(float);

constexpr AscendC::Reg::CastTrait castTraitB162B32 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};
constexpr AscendC::Reg::CastTrait castTraitB322B16 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

// Load T (fp16/fp32) from UB into an fp32 register (fp16 is unpacked+cast).
template <typename T>
__aicore__ inline void LoadTAsF32(__local_mem__ T* src, RegTensor<float>& dst, MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, float>::value) {
        DataCopy<float, LoadDist::DIST_NORM>(dst, src + offset);
    } else {
        RegTensor<T> tmp;
        DataCopy<T, LoadDist::DIST_UNPACK_B16>(tmp, src + offset);
        Cast<float, T, castTraitB162B32>(dst, tmp, preg);
    }
}

// Store an fp32 register into UB as T (fp16 is cast+packed).
template <typename T>
__aicore__ inline void StoreF32AsT(__local_mem__ T* dst, RegTensor<float>& src, MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, float>::value) {
        DataCopy<float, StoreDist::DIST_NORM>(dst + offset, src, preg);
    } else {
        RegTensor<T> tmp;
        Cast<T, float, castTraitB322B16>(tmp, src, preg);
        DataCopy<T, StoreDist::DIST_PACK_B32>(dst + offset, tmp, preg);
    }
}

// A non-overlapping high/low expansion retains rounding residuals through
// cancellation and the final FP16 conversion.
struct FloatPair {
    RegTensor<float> hi;
    RegTensor<float> lo;
};

__simd_callee__ inline void PairSet(FloatPair& dst, RegTensor<float>& value, MaskReg& p)
{
    Move(dst.hi, value, p);
    Duplicate(dst.lo, 0.0f, p);
}

__simd_callee__ inline void PairAdd(FloatPair& dst, FloatPair& a, FloatPair& b, MaskReg& p)
{
    RegTensor<float> s, v, e, tmp, low, h, l, zero;
    Add(s, a.hi, b.hi, p);
    Sub(v, s, a.hi, p);
    Sub(tmp, s, v, p);
    Sub(e, a.hi, tmp, p);
    Sub(tmp, b.hi, v, p);
    Add(e, e, tmp, p);
    Add(low, a.lo, b.lo, p);
    Add(e, e, low, p);
    Add(h, s, e, p);
    Sub(tmp, h, s, p);
    Sub(l, e, tmp, p);
    Duplicate(zero, 0.0f, p);
    MaskReg valid;
    Compare<float, CMPMODE::EQ>(valid, l, l, p);
    Select(h, h, s, valid);
    Select(l, l, zero, valid);
    Move(dst.hi, h, p);
    Move(dst.lo, l, p);
}

__simd_callee__ inline void PairMul(FloatPair& dst, FloatPair& a, FloatPair& b, MaskReg& p)
{
    RegTensor<float> h, e, tmp, hh, ll, zero;
    Mul(h, a.hi, b.hi, p);
    Muls(e, h, -1.0f, p);
    MulAddDst(e, a.hi, b.hi, p);
    Mul(tmp, a.hi, b.lo, p);
    Add(e, e, tmp, p);
    Mul(tmp, a.lo, b.hi, p);
    Add(e, e, tmp, p);
    Mul(tmp, a.lo, b.lo, p);
    Add(e, e, tmp, p);
    Add(hh, h, e, p);
    Sub(tmp, hh, h, p);
    Sub(ll, e, tmp, p);
    // Preserve IEEE nonfinite products: residual inf-inf is not a new NaN.
    Duplicate(zero, 0.0f, p);
    MaskReg valid;
    Compare<float, CMPMODE::EQ>(valid, e, e, p);
    Select(hh, hh, h, valid);
    Select(ll, ll, zero, valid);
    Move(dst.hi, hh, p);
    Move(dst.lo, ll, p);
}

// Dense lanes index true channels, rather than the unused 32B row padding.
// For lane < 64 and 1 <= cLen <= 16, ceil(2^16/cLen) gives an exact integer quotient.
__simd_callee__ inline void DenseLaneMap(RegTensor<uint32_t>& channel, RegTensor<uint32_t>& row,
                                         RegTensor<uint32_t>& safeChannel, uint32_t cLen, uint32_t reciprocal,
                                         MaskReg& packed, MaskReg& all)
{
    RegTensor<int32_t> lane;
    RegTensor<uint32_t> product, zero;
    AscendC::Reg::Arange<int32_t>(lane, 0);
    Muls(product, (RegTensor<uint32_t>&)lane, reciprocal, all);
    AscendC::Reg::ShiftRights(row, product, static_cast<int16_t>(16), all);
    Muls(product, row, cLen, all);
    Sub(channel, (RegTensor<uint32_t>&)lane, product, all);
    Duplicate(zero, 0u, all);
    AscendC::Reg::Select(safeChannel, channel, zero, packed);
}

template <typename T>
__simd_callee__ inline void DenseLoad(__local_mem__ T* base, RegTensor<float>& dst, RegTensor<uint32_t>& elementIndex,
                                      MaskReg& active)
{
    if constexpr (IsSameType<T, float>::value) {
        AscendC::Reg::Gather<float, float, uint32_t>(dst, base, elementIndex, active);
    } else {
        // Gather aligned 32-bit words; Cast ZERO consumes the selected low FP16 in each word.
        RegTensor<uint32_t> index, word, upper, parity;
        AscendC::Reg::ShiftRights(index, elementIndex, static_cast<int16_t>(1), active);
        AscendC::Reg::Gather<uint32_t, uint32_t, uint32_t>(word, (__local_mem__ uint32_t*)base, index, active);
        Duplicate(parity, 1u, active);
        AscendC::Reg::And(parity, elementIndex, parity, active);
        MaskReg odd;
        AscendC::Reg::Compares<uint32_t, CMPMODE::EQ>(odd, parity, 1u, active);
        AscendC::Reg::ShiftRights(upper, word, static_cast<int16_t>(16), active);
        AscendC::Reg::Select(word, upper, word, odd);
        Cast<float, half, castTraitB162B32>(dst, (RegTensor<half>&)word, active);
    }
}

template <typename T, bool Compact = false>
__simd_callee__ inline void DenseStore(__local_mem__ T* base, RegTensor<float>& src, RegTensor<uint32_t>& elementIndex,
                                       RegTensor<uint32_t>& channel, uint32_t cLen, MaskReg& active, MaskReg& all,
                                       uint32_t elementCount, uint32_t packedElements)
{
    if constexpr (IsSameType<T, float>::value) {
        AscendC::Reg::Scatter<float, uint32_t>(base, src, elementIndex, active);
    } else {
        // One writer owns each aligned word. An odd last channel may zero only UB padding.
        RegTensor<half> value;
        Cast<half, float, castTraitB322B16>(value, src, active);
        RegTensor<int32_t> lane;
        RegTensor<uint32_t> next, zero, upper, word, index, parity;
        AscendC::Reg::Arange<int32_t>(lane, 0);
        Adds(next, (RegTensor<uint32_t>&)lane, 1u, all);
        Duplicate(zero, 0u, all);
        MaskReg hasNext, even, store;
        if constexpr (Compact) {
            MaskReg hasElement;
            RegTensor<uint32_t> nextElement;
            AscendC::Reg::Compares<uint32_t, CMPMODE::LT>(hasNext, (RegTensor<uint32_t>&)lane, packedElements - 1, all);
            Adds(nextElement, elementIndex, 1u, all);
            AscendC::Reg::Compares<uint32_t, CMPMODE::LT>(hasElement, nextElement, elementCount, all);
            AscendC::Reg::And(hasNext, hasNext, hasElement, all);
        } else {
            AscendC::Reg::Compares<uint32_t, CMPMODE::LT>(hasNext, channel, cLen - 1, all);
        }
        AscendC::Reg::Select(next, next, zero, hasNext);
        Duplicate(parity, 0xffffu, all);
        AscendC::Reg::And(word, (RegTensor<uint32_t>&)value, parity, all);
        AscendC::Reg::Gather<uint32_t, uint32_t>(upper, word, next);
        AscendC::Reg::ShiftLefts(upper, upper, static_cast<int16_t>(16), all);
        AscendC::Reg::Select(upper, upper, zero, hasNext);
        AscendC::Reg::Or(word, word, upper, all);
        Duplicate(parity, 1u, all);
        if constexpr (Compact) {
            AscendC::Reg::And(parity, elementIndex, parity, all);
        } else {
            AscendC::Reg::And(parity, channel, parity, all);
        }
        AscendC::Reg::Compares<uint32_t, CMPMODE::EQ>(even, parity, 0u, all);
        AscendC::Reg::And(store, active, even, all);
        AscendC::Reg::ShiftRights(index, elementIndex, static_cast<int16_t>(1), all);
        AscendC::Reg::Scatter<uint32_t, uint32_t>((__local_mem__ uint32_t*)base, word, index, store);
    }
}

// rstd = (variance + eps)^(-1/2) over cLen fp32 elements (var/rstd are separate fp32 UB buffers).
// 支持原地(varUb == rstdUb):每块先整块 DataCopy 进寄存器再计算写回,读写不重叠。
__aicore__ inline void ComputeRstd(__local_mem__ float* varUb, __local_mem__ float* rstdUb,
                                   __local_mem__ float* rstdLoUb, uint32_t cLen)
{
    uint16_t loopCnt = (cLen + VL_FP32 - 1) / VL_FP32;
    __VEC_SCOPE__
    {
        uint32_t remaining = cLen;
        for (uint16_t i = 0; i < loopCnt; ++i) {
            MaskReg p = UpdateMask<float>(remaining);
            RegTensor<float> var, eps, epsLo, one, root, y, minusOne, half;
            DataCopy(var, varUb + i * VL_FP32);
            Duplicate(eps, INSTANCE_NORM_GRAD_EPS, p);
            Duplicate(epsLo, 2.5247572468697606e-15f, p);
            Duplicate(one, 1.0f, p);
            Duplicate(minusOne, -1.0f, p);
            Duplicate(half, 0.5f, p);
            FloatPair a, e, yy, product, residual, unity, negative, correction, halfPair;
            PairSet(a, var, p);
            PairSet(e, eps, p);
            Move(e.lo, epsLo, p);
            PairAdd(a, a, e, p);
            Sqrt(root, a.hi, p);
            Div(y, one, root, p);
            PairSet(yy, y, p);
            PairMul(product, yy, yy, p);
            PairMul(product, a, product, p);
            PairSet(negative, minusOne, p);
            PairMul(product, product, negative, p);
            PairSet(unity, one, p);
            PairAdd(residual, unity, product, p);
            PairSet(halfPair, half, p);
            PairMul(correction, yy, residual, p);
            PairMul(correction, correction, halfPair, p);
            PairAdd(yy, yy, correction, p);
            DataCopy(rstdUb + i * VL_FP32, yy.hi, p);
            DataCopy(rstdLoUb + i * VL_FP32, yy.lo, p);
        }
    }
}

// Zero a length-cLen fp32 accumulator buffer.
__aicore__ inline void ZeroF32(__local_mem__ float* buf, uint32_t cLen)
{
    uint16_t loopCnt = (cLen + VL_FP32 - 1) / VL_FP32;
    __VEC_SCOPE__
    {
        RegTensor<float> zero;
        MaskReg preg;
        uint32_t sreg = cLen;
        for (uint16_t i = 0; i < loopCnt; ++i) {
            preg = UpdateMask<float>(sreg);
            Duplicate(zero, 0.0f, preg);
            DataCopy(buf + i * VL_FP32, zero, preg);
        }
    }
}

/*
 * Pass1: fold `rows` M-rows into length-cLen fp32 column accumulators.
 *   accPdVar  += -0.5 * (dy*gamma) * (x-mean) * rstd^3
 *   accPdMean += -1.0 * (dy*gamma) * rstd
 *   accDgamma += dy * ((x-mean)*rstd)
 *   accDbeta  += dy
 * x/dy are T tiles laid out [rows, rowStride] (rowStride in T elements, >= cLen, 32B aligned).
 * mean/rstd/gamma and the four accumulators are fp32 UB buffers of length cAlign(>= cLen).
 */

template <typename T>
__aicore__ inline void Pass1AccumulateDense(__local_mem__ T* xUb, __local_mem__ T* dyUb, __local_mem__ float* meanUb,
                                            __local_mem__ float* rstdUb, __local_mem__ float* rstdLoUb,
                                            __local_mem__ float* accPdVarUb, __local_mem__ float* accPdMeanUb,
                                            __local_mem__ float* accDgammaUb, __local_mem__ float* accDbetaUb,
                                            __local_mem__ float* cDgammaUb, __local_mem__ float* cDbetaUb,
                                            __local_mem__ float* cPdVarUb, __local_mem__ float* cPdMeanUb,
                                            uint32_t rows, uint32_t cLen, uint32_t rowStride)
{
    uint32_t laneRows = VL_FP32 / cLen;
    uint16_t segmentRows = static_cast<uint16_t>((rows + laneRows - 1) / laneRows);
    uint16_t segments = static_cast<uint16_t>((rows + segmentRows - 1) / segmentRows);
    uint32_t packedCount = static_cast<uint32_t>(segments) * cLen;
    uint32_t reciprocal = (65536u + cLen - 1) / cLen;
    uint16_t treeLevels = 0;
    uint16_t treeCapacity = 1;
    while (treeCapacity < segments) {
        treeCapacity <<= 1;
        ++treeLevels;
    }
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg packed = UpdateMask<float>(packedCount);
        uint32_t coefficientCount = cLen;
        MaskReg coef = UpdateMask<float>(coefficientCount);
        RegTensor<uint32_t> channel, part, safeChannel, baseRow, physicalRow, offset, zeroIndex;
        DenseLaneMap(channel, part, safeChannel, cLen, reciprocal, packed, all);
        Muls(baseRow, part, static_cast<uint32_t>(segmentRows), all);
        Duplicate(zeroIndex, 0u, all);
        RegTensor<float> mean, repeated, zero, x, dy;
        DataCopy(mean, meanUb);
        Muls(mean, mean, -1.0f, coef);
        AscendC::Reg::Gather<float, uint32_t>(repeated, mean, safeChannel);
        FloatPair meanPair, partialXY, partialDy, xc, dx, term;
        PairSet(meanPair, repeated, packed);
        Duplicate(zero, 0.0f, packed);
        PairSet(partialXY, zero, packed);
        PairSet(partialDy, zero, packed);
        for (uint16_t r = 0; r < segmentRows; ++r) {
            Adds(physicalRow, baseRow, static_cast<uint32_t>(r), all);
            MaskReg valid, active;
            AscendC::Reg::Compares<uint32_t, CMPMODE::LT>(valid, physicalRow, rows, all);
            AscendC::Reg::And(active, packed, valid, all);
            Muls(offset, physicalRow, rowStride, all);
            Add(offset, offset, channel, all);
            AscendC::Reg::Select(offset, offset, zeroIndex, active);
            DenseLoad<T>(xUb, x, offset, active);
            DenseLoad<T>(dyUb, dy, offset, active);
            PairSet(xc, x, active);
            PairAdd(xc, xc, meanPair, active);
            PairSet(dx, dy, active);
            PairMul(term, dx, xc, active);
            PairAdd(partialXY, partialXY, term, active);
            PairAdd(partialDy, partialDy, dx, active);
        }
        // Merge neighboring contiguous segments in a compensated tree.
        // Only group leaders are updated; an unmatched tail retains its pair.
        FloatPair rowXY, rowDy;
        for (uint16_t level = 0; level < treeLevels; ++level) {
            uint32_t step = 1u << level;
            RegTensor<uint32_t> partner, index, bits, group;
            Adds(partner, part, step, all);
            Duplicate(bits, (step << 1) - 1u, all);
            AscendC::Reg::And(group, part, bits, all);
            MaskReg leader, hasPartner, merge;
            AscendC::Reg::Compares<uint32_t, CMPMODE::EQ>(leader, group, 0u, all);
            AscendC::Reg::Compares<uint32_t, CMPMODE::LT>(hasPartner, partner, static_cast<uint32_t>(segments), all);
            AscendC::Reg::And(merge, leader, hasPartner, all);
            AscendC::Reg::And(merge, merge, packed, all);
            Muls(index, partner, cLen, all);
            Add(index, index, safeChannel, all);
            AscendC::Reg::Select(index, index, zeroIndex, merge);
            AscendC::Reg::Gather<float, uint32_t>(rowXY.hi, partialXY.hi, index);
            AscendC::Reg::Gather<float, uint32_t>(rowXY.lo, partialXY.lo, index);
            AscendC::Reg::Gather<float, uint32_t>(rowDy.hi, partialDy.hi, index);
            AscendC::Reg::Gather<float, uint32_t>(rowDy.lo, partialDy.lo, index);
            PairAdd(partialXY, partialXY, rowXY, merge);
            PairAdd(partialDy, partialDy, rowDy, merge);
        }
        FloatPair sumXY, sumDy, rstd, dg;
        DataCopy(sumXY.hi, accPdVarUb);
        DataCopy(sumXY.lo, cPdVarUb);
        DataCopy(sumDy.hi, accPdMeanUb);
        DataCopy(sumDy.lo, cPdMeanUb);
        PairAdd(sumXY, sumXY, partialXY, coef);
        PairAdd(sumDy, sumDy, partialDy, coef);
        DataCopy(rstd.hi, rstdUb);
        DataCopy(rstd.lo, rstdLoUb);
        PairMul(dg, sumXY, rstd, coef);
        DataCopy(accPdVarUb, sumXY.hi, coef);
        DataCopy(cPdVarUb, sumXY.lo, coef);
        DataCopy(accPdMeanUb, sumDy.hi, coef);
        DataCopy(cPdMeanUb, sumDy.lo, coef);
        DataCopy(accDgammaUb, dg.hi, coef);
        DataCopy(cDgammaUb, dg.lo, coef);
        DataCopy(accDbetaUb, sumDy.hi, coef);
        DataCopy(cDbetaUb, sumDy.lo, coef);
    }
}

template <typename T, uint32_t RowsPerVector>
__aicore__ inline void Pass1AccumulateRows(__local_mem__ T* xUb, __local_mem__ T* dyUb, __local_mem__ float* meanUb,
                                           __local_mem__ float* rstdUb, __local_mem__ float* rstdLoUb,
                                           __local_mem__ float* gammaUb, __local_mem__ float* accPdVarUb,
                                           __local_mem__ float* accPdMeanUb, __local_mem__ float* accDgammaUb,
                                           __local_mem__ float* accDbetaUb, __local_mem__ float* cDgammaUb,
                                           __local_mem__ float* cDbetaUb, __local_mem__ float* cPdVarUb,
                                           __local_mem__ float* cPdMeanUb, uint32_t rows, uint32_t cLen,
                                           uint32_t rowStride)
{
    uint16_t cLoop = (cLen + VL_FP32 - 1) / VL_FP32;
    uint16_t rowGroups = static_cast<uint16_t>(rows / RowsPerVector);
    uint16_t tailRows = static_cast<uint16_t>(rows % RowsPerVector);
    __VEC_SCOPE__
    {
        uint32_t remaining = cLen;
        for (uint16_t c = 0; c < cLoop; ++c) {
            MaskReg p = UpdateMask<float>(remaining);
            uint32_t offC = c * VL_FP32;
            RegTensor<float> mean, x, dy, negMean;
            FloatPair sumXY, sumDy, xc, dx, rstd, term, dg;
            DataCopy(mean, meanUb + offC);
            Muls(negMean, mean, -1.0f, p);
            DataCopy(rstd.hi, rstdUb + offC);
            DataCopy(rstd.lo, rstdLoUb + offC);
            DataCopy(sumXY.hi, accPdVarUb + offC);
            DataCopy(sumXY.lo, cPdVarUb + offC);
            DataCopy(sumDy.hi, accPdMeanUb + offC);
            DataCopy(sumDy.lo, cPdMeanUb + offC);
            FloatPair meanPair;
            PairSet(meanPair, negMean, p);
            MaskReg packedColumns;
            MaskReg fullMask;
            RegTensor<uint32_t> gatherIndex;
            if constexpr (RowsPerVector == 4) {
                fullMask = CreateMask<float, MaskPattern::ALL>();
                RegTensor<int32_t> lanes;
                RegTensor<uint32_t> column, rowMask, zeroIndex;
                AscendC::Reg::Arange<int32_t>(lanes, 0);
                Duplicate(rowMask, 15u, fullMask);
                AscendC::Reg::And<uint32_t>(column, (RegTensor<uint32_t>&)lanes, rowMask, fullMask);
                AscendC::Reg::Compares<uint32_t, CMPMODE::LT>(packedColumns, column, cLen, fullMask);
                Duplicate(zeroIndex, 0u, fullMask);
                AscendC::Reg::Select<uint32_t>(gatherIndex, column, zeroIndex, packedColumns);
                RegTensor<float> repeated;
                AscendC::Reg::Gather<float, uint32_t>(repeated, meanPair.hi, gatherIndex);
                Move(meanPair.hi, repeated, fullMask);
                Duplicate(meanPair.lo, 0.0f, fullMask);
            }
            for (uint16_t group = 0; group < rowGroups; ++group) {
                uint32_t m = static_cast<uint32_t>(group) * RowsPerVector;
                MaskReg workMask = p;
                if constexpr (RowsPerVector == 4) {
                    workMask = packedColumns;
                }
                uint32_t offset = m * rowStride + offC;
                LoadTAsF32<T>(xUb, x, workMask, offset);
                LoadTAsF32<T>(dyUb, dy, workMask, offset);
                PairSet(xc, x, workMask);
                PairAdd(xc, xc, meanPair, workMask);
                PairSet(dx, dy, workMask);
                PairMul(term, dx, xc, workMask);
                if constexpr (RowsPerVector == 4) {
                    // Form independent terms in parallel, but merge each row in original M order.
                    // No tree reduction or lane-striped accumulator changes the FloatPair recurrence.
                    for (uint16_t r = 0; r < 4; ++r) {
                        RegTensor<uint32_t> rowIndex;
                        AscendC::Reg::Adds<uint32_t>(rowIndex, gatherIndex, static_cast<uint32_t>(r) * 16u, fullMask);
                        FloatPair rowTerm, rowDy;
                        AscendC::Reg::Gather<float, uint32_t>(rowTerm.hi, term.hi, rowIndex);
                        AscendC::Reg::Gather<float, uint32_t>(rowTerm.lo, term.lo, rowIndex);
                        AscendC::Reg::Gather<float, uint32_t>(rowDy.hi, dx.hi, rowIndex);
                        Duplicate(rowDy.lo, 0.0f, p);
                        PairAdd(sumXY, sumXY, rowTerm, p);
                        PairAdd(sumDy, sumDy, rowDy, p);
                    }
                } else {
                    PairAdd(sumXY, sumXY, term, p);
                    PairAdd(sumDy, sumDy, dx, p);
                }
            }
            if constexpr (RowsPerVector == 4) {
                // A scalar-sized tail uses the original one-row recurrence with no extra padded-row merges.
                for (uint16_t tail = 0; tail < tailRows; ++tail) {
                    uint32_t m = static_cast<uint32_t>(rowGroups) * RowsPerVector + tail;
                    uint32_t offset = m * rowStride + offC;
                    LoadTAsF32<T>(xUb, x, p, offset);
                    LoadTAsF32<T>(dyUb, dy, p, offset);
                    PairSet(xc, x, p);
                    PairAdd(xc, xc, meanPair, p);
                    PairSet(dx, dy, p);
                    PairMul(term, dx, xc, p);
                    PairAdd(sumXY, sumXY, term, p);
                    PairAdd(sumDy, sumDy, dx, p);
                }
            }
            PairMul(dg, sumXY, rstd, p);
            DataCopy(accPdVarUb + offC, sumXY.hi, p);
            DataCopy(cPdVarUb + offC, sumXY.lo, p);
            DataCopy(accPdMeanUb + offC, sumDy.hi, p);
            DataCopy(cPdMeanUb + offC, sumDy.lo, p);
            DataCopy(accDgammaUb + offC, dg.hi, p);
            DataCopy(cDgammaUb + offC, dg.lo, p);
            DataCopy(accDbetaUb + offC, sumDy.hi, p);
            DataCopy(cDbetaUb + offC, sumDy.lo, p);
        }
    }
}

template <typename T>
__aicore__ inline void Pass1Accumulate(__local_mem__ T* xUb, __local_mem__ T* dyUb, __local_mem__ float* meanUb,
                                       __local_mem__ float* rstdUb, __local_mem__ float* rstdLoUb,
                                       __local_mem__ float* gammaUb, __local_mem__ float* accPdVarUb,
                                       __local_mem__ float* accPdMeanUb, __local_mem__ float* accDgammaUb,
                                       __local_mem__ float* accDbetaUb, __local_mem__ float* cDgammaUb,
                                       __local_mem__ float* cDbetaUb, __local_mem__ float* cPdVarUb,
                                       __local_mem__ float* cPdMeanUb, uint32_t rows, uint32_t cLen, uint32_t rowStride)
{
    if (cLen > 0 && cLen <= 16 && cLen <= rowStride && rowStride * sizeof(T) <= 2 * GetUbBlockSize() &&
        ((cLen <= 3 && rowStride == cLen) || rows >= 4 * (VL_FP32 / cLen))) {
        Pass1AccumulateDense<T>(xUb, dyUb, meanUb, rstdUb, rstdLoUb, accPdVarUb, accPdMeanUb, accDgammaUb, accDbetaUb,
                                cDgammaUb, cDbetaUb, cPdVarUb, cPdMeanUb, rows, cLen, rowStride);
        return;
    }

    if constexpr (IsSameType<T, half>::value) {
        if (rowStride == 16 && cLen > 0 && cLen <= 16 && rows >= 4) {
            Pass1AccumulateRows<T, 4>(xUb, dyUb, meanUb, rstdUb, rstdLoUb, gammaUb, accPdVarUb, accPdMeanUb,
                                      accDgammaUb, accDbetaUb, cDgammaUb, cDbetaUb, cPdVarUb, cPdMeanUb, rows, cLen,
                                      rowStride);
            return;
        }
    }
    Pass1AccumulateRows<T, 1>(xUb, dyUb, meanUb, rstdUb, rstdLoUb, gammaUb, accPdVarUb, accPdMeanUb, accDgammaUb,
                              accDbetaUb, cDgammaUb, cDbetaUb, cPdVarUb, cPdMeanUb, rows, cLen, rowStride);
}

/*
 * Pass2: pd_x[m,c] = (dy*gamma)*rstd + pdVar*(2/M)*(x-mean) + pdMean*(1/M)
 * pdVar/pdMean are the FINAL per-channel reductions (fp32 UB); pd_x written as T.
 */
template <typename T, uint32_t RowsPerVector>
__aicore__ inline void ComputePdxRows(__local_mem__ T* xUb, __local_mem__ T* dyUb, __local_mem__ T* pdxUb,
                                      __local_mem__ float* meanUb, __local_mem__ float* rstdUb,
                                      __local_mem__ float* rstdLoUb, __local_mem__ float* gammaUb,
                                      __local_mem__ float* pdVarUb, __local_mem__ float* pdMeanUb,
                                      __local_mem__ float* cPdVarUb, __local_mem__ float* cPdMeanUb, uint32_t rows,
                                      uint32_t cLen, uint32_t rowStride, float twoOverM, float oneOverM, float mSize)
{
    uint16_t cLoop = (cLen + VL_FP32 - 1) / VL_FP32;
    uint16_t rowGroups = static_cast<uint16_t>((rows + RowsPerVector - 1) / RowsPerVector);
    __VEC_SCOPE__
    {
        uint32_t remaining = cLen;
        for (uint16_t c = 0; c < cLoop; ++c) {
            MaskReg p = UpdateMask<float>(remaining);
            uint32_t offC = c * VL_FP32;
            RegTensor<float> mean, gamma, x, dy, minus, scalar, size, err;
            FloatPair rs, sumXY, sumDy, invM, negative, scaleXY, scaleDy, gam, xc, result, term, mp, dx;
            DataCopy(mean, meanUb + offC);
            DataCopy(gamma, gammaUb + offC);
            DataCopy(rs.hi, rstdUb + offC);
            DataCopy(rs.lo, rstdLoUb + offC);
            DataCopy(sumXY.hi, pdVarUb + offC);
            DataCopy(sumXY.lo, cPdVarUb + offC);
            DataCopy(sumDy.hi, pdMeanUb + offC);
            DataCopy(sumDy.lo, cPdMeanUb + offC);
            Duplicate(scalar, oneOverM, p);
            PairSet(invM, scalar, p);
            Duplicate(size, mSize, p);
            Duplicate(err, 1.0f, p);
            Muls(size, size, -1.0f, p);
            MulAddDst(err, size, scalar, p);
            Mul(invM.lo, err, scalar, p);
            Duplicate(minus, -1.0f, p);
            PairSet(negative, minus, p);
            PairMul(scaleXY, sumXY, invM, p);
            PairMul(scaleXY, scaleXY, rs, p);
            PairMul(scaleXY, scaleXY, rs, p);
            PairMul(scaleXY, scaleXY, rs, p);
            PairMul(scaleXY, scaleXY, negative, p);
            PairMul(scaleDy, sumDy, invM, p);
            PairMul(scaleDy, scaleDy, rs, p);
            PairMul(scaleDy, scaleDy, negative, p);
            PairSet(gam, gamma, p);
            Muls(mean, mean, -1.0f, p);
            PairSet(mp, mean, p);
            MaskReg packedColumns;
            MaskReg fullMask;
            if constexpr (RowsPerVector == 4) {
                fullMask = CreateMask<float, MaskPattern::ALL>();
                RegTensor<int32_t> lanes;
                RegTensor<uint32_t> column, rowMask, zeroIndex, gatherIndex;
                AscendC::Reg::Arange<int32_t>(lanes, 0);
                Duplicate(rowMask, 15u, fullMask);
                AscendC::Reg::And<uint32_t>(column, (RegTensor<uint32_t>&)lanes, rowMask, fullMask);
                AscendC::Reg::Compares<uint32_t, CMPMODE::LT>(packedColumns, column, cLen, fullMask);
                Duplicate(zeroIndex, 0u, fullMask);
                AscendC::Reg::Select<uint32_t>(gatherIndex, column, zeroIndex, packedColumns);
                // Repeat only initialized channel coefficients across four padded UB rows.
                // Inactive columns select channel zero, so Gather never consumes UB padding.
                RegTensor<float> repeated;
                AscendC::Reg::Gather<float, uint32_t>(repeated, rs.hi, gatherIndex);
                Move(rs.hi, repeated, fullMask);
                AscendC::Reg::Gather<float, uint32_t>(repeated, rs.lo, gatherIndex);
                Move(rs.lo, repeated, fullMask);
                AscendC::Reg::Gather<float, uint32_t>(repeated, scaleXY.hi, gatherIndex);
                Move(scaleXY.hi, repeated, fullMask);
                AscendC::Reg::Gather<float, uint32_t>(repeated, scaleXY.lo, gatherIndex);
                Move(scaleXY.lo, repeated, fullMask);
                AscendC::Reg::Gather<float, uint32_t>(repeated, scaleDy.hi, gatherIndex);
                Move(scaleDy.hi, repeated, fullMask);
                AscendC::Reg::Gather<float, uint32_t>(repeated, scaleDy.lo, gatherIndex);
                Move(scaleDy.lo, repeated, fullMask);
                AscendC::Reg::Gather<float, uint32_t>(repeated, gam.hi, gatherIndex);
                Move(gam.hi, repeated, fullMask);
                AscendC::Reg::Gather<float, uint32_t>(repeated, gam.lo, gatherIndex);
                Move(gam.lo, repeated, fullMask);
                AscendC::Reg::Gather<float, uint32_t>(repeated, mp.hi, gatherIndex);
                Move(mp.hi, repeated, fullMask);
                AscendC::Reg::Gather<float, uint32_t>(repeated, mp.lo, gatherIndex);
                Move(mp.lo, repeated, fullMask);
            }
            for (uint16_t group = 0; group < rowGroups; ++group) {
                uint32_t m = static_cast<uint32_t>(group) * RowsPerVector;
                MaskReg workMask = p;
                if constexpr (RowsPerVector == 4) {
                    uint32_t remainingSlots = (rows - m) * rowStride;
                    MaskReg validRows = UpdateMask<float>(remainingSlots);
                    AscendC::Reg::And(workMask, packedColumns, validRows, fullMask);
                }
                uint32_t offset = m * rowStride + offC;
                LoadTAsF32<T>(xUb, x, workMask, offset);
                LoadTAsF32<T>(dyUb, dy, workMask, offset);
                PairSet(xc, x, workMask);
                PairAdd(xc, xc, mp, workMask);
                PairSet(dx, dy, workMask);
                PairMul(result, dx, rs, workMask);
                PairMul(term, scaleXY, xc, workMask);
                PairAdd(result, result, term, workMask);
                PairAdd(result, result, scaleDy, workMask);
                PairMul(result, result, gam, workMask);
                StoreF32AsT<T>(pdxUb, result.hi, workMask, offset);
            }
        }
    }
}

// The four-row route changes vector lane assignment only. All FloatPair arithmetic,
// spatial reductions, UB allocations, and output casts stay identical to the v5 path.
template <typename T, bool Compact = false>
__aicore__ inline void ComputePdxDense(__local_mem__ T* xUb, __local_mem__ T* dyUb, __local_mem__ T* pdxUb,
                                       __local_mem__ float* meanUb, __local_mem__ float* rstdUb,
                                       __local_mem__ float* rstdLoUb, __local_mem__ float* gammaUb,
                                       __local_mem__ float* pdVarUb, __local_mem__ float* pdMeanUb,
                                       __local_mem__ float* cPdVarUb, __local_mem__ float* cPdMeanUb, uint32_t rows,
                                       uint32_t cLen, uint32_t rowStride, float oneOverM, float mSize)
{
    uint32_t laneRows = VL_FP32 / cLen;
    if constexpr (Compact && IsSameType<T, half>::value) {
        laneRows &= ~1u;
    }
    const uint32_t packedElements = laneRows * cLen;
    uint16_t groups = static_cast<uint16_t>((rows + laneRows - 1) / laneRows);
    uint32_t packedCount = laneRows * cLen;
    uint32_t reciprocal = (65536u + cLen - 1) / cLen;
    __VEC_SCOPE__
    {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg packed = UpdateMask<float>(packedCount);
        uint32_t count = cLen;
        MaskReg p = UpdateMask<float>(count);
        uint32_t offC = 0;
        RegTensor<float> mean, gamma, x, dy, minus, scalar, size, err;
        FloatPair rs, sumXY, sumDy, invM, negative, scaleXY, scaleDy, gam, xc, result, term, mp, dx;
        DataCopy(mean, meanUb + offC);
        DataCopy(gamma, gammaUb + offC);
        DataCopy(rs.hi, rstdUb + offC);
        DataCopy(rs.lo, rstdLoUb + offC);
        DataCopy(sumXY.hi, pdVarUb + offC);
        DataCopy(sumXY.lo, cPdVarUb + offC);
        DataCopy(sumDy.hi, pdMeanUb + offC);
        DataCopy(sumDy.lo, cPdMeanUb + offC);
        Duplicate(scalar, oneOverM, p);
        PairSet(invM, scalar, p);
        Duplicate(size, mSize, p);
        Duplicate(err, 1.0f, p);
        Muls(size, size, -1.0f, p);
        MulAddDst(err, size, scalar, p);
        Mul(invM.lo, err, scalar, p);
        Duplicate(minus, -1.0f, p);
        PairSet(negative, minus, p);
        PairMul(scaleXY, sumXY, invM, p);
        PairMul(scaleXY, scaleXY, rs, p);
        PairMul(scaleXY, scaleXY, rs, p);
        PairMul(scaleXY, scaleXY, rs, p);
        PairMul(scaleXY, scaleXY, negative, p);
        PairMul(scaleDy, sumDy, invM, p);
        PairMul(scaleDy, scaleDy, rs, p);
        PairMul(scaleDy, scaleDy, negative, p);
        PairSet(gam, gamma, p);
        Muls(mean, mean, -1.0f, p);
        PairSet(mp, mean, p);

        RegTensor<uint32_t> channel, laneRow, safeChannel, physicalRow, offset, zeroIndex;
        DenseLaneMap(channel, laneRow, safeChannel, cLen, reciprocal, packed, all);
        Duplicate(zeroIndex, 0u, all);
        RegTensor<float> repeated;
        AscendC::Reg::Gather<float, uint32_t>(repeated, rs.hi, safeChannel);
        Move(rs.hi, repeated, all);
        AscendC::Reg::Gather<float, uint32_t>(repeated, rs.lo, safeChannel);
        Move(rs.lo, repeated, all);
        AscendC::Reg::Gather<float, uint32_t>(repeated, scaleXY.hi, safeChannel);
        Move(scaleXY.hi, repeated, all);
        AscendC::Reg::Gather<float, uint32_t>(repeated, scaleXY.lo, safeChannel);
        Move(scaleXY.lo, repeated, all);
        AscendC::Reg::Gather<float, uint32_t>(repeated, scaleDy.hi, safeChannel);
        Move(scaleDy.hi, repeated, all);
        AscendC::Reg::Gather<float, uint32_t>(repeated, scaleDy.lo, safeChannel);
        Move(scaleDy.lo, repeated, all);
        AscendC::Reg::Gather<float, uint32_t>(repeated, gam.hi, safeChannel);
        Move(gam.hi, repeated, all);
        AscendC::Reg::Gather<float, uint32_t>(repeated, gam.lo, safeChannel);
        Move(gam.lo, repeated, all);
        AscendC::Reg::Gather<float, uint32_t>(repeated, mp.hi, safeChannel);
        Move(mp.hi, repeated, all);
        AscendC::Reg::Gather<float, uint32_t>(repeated, mp.lo, safeChannel);
        Move(mp.lo, repeated, all);

        for (uint16_t group = 0; group < groups; ++group) {
            Adds(physicalRow, laneRow, static_cast<uint32_t>(group) * laneRows, all);
            MaskReg valid, active;
            AscendC::Reg::Compares<uint32_t, CMPMODE::LT>(valid, physicalRow, rows, all);
            AscendC::Reg::And(active, packed, valid, all);
            Muls(offset, physicalRow, rowStride, all);
            Add(offset, offset, channel, all);
            AscendC::Reg::Select(offset, offset, zeroIndex, active);
            DenseLoad<T>(xUb, x, offset, active);
            DenseLoad<T>(dyUb, dy, offset, active);
            PairSet(xc, x, active);
            PairAdd(xc, xc, mp, active);
            PairSet(dx, dy, active);
            PairMul(result, dx, rs, active);
            PairMul(term, scaleXY, xc, active);
            PairAdd(result, result, term, active);
            PairAdd(result, result, scaleDy, active);
            PairMul(result, result, gam, active);
            DenseStore<T, Compact>(pdxUb, result.hi, offset, channel, cLen, active, all, rows * cLen, packedElements);
        }
    }
}

template <typename T>
__aicore__ inline void ComputePdx(__local_mem__ T* xUb, __local_mem__ T* dyUb, __local_mem__ T* pdxUb,
                                  __local_mem__ float* meanUb, __local_mem__ float* rstdUb,
                                  __local_mem__ float* rstdLoUb, __local_mem__ float* gammaUb,
                                  __local_mem__ float* pdVarUb, __local_mem__ float* pdMeanUb,
                                  __local_mem__ float* cPdVarUb, __local_mem__ float* cPdMeanUb, uint32_t rows,
                                  uint32_t cLen, uint32_t rowStride, float twoOverM, float oneOverM, float mSize)
{
    if (cLen > 0 && cLen <= 3 && rowStride == cLen) {
        ComputePdxDense<T, true>(xUb, dyUb, pdxUb, meanUb, rstdUb, rstdLoUb, gammaUb, pdVarUb, pdMeanUb, cPdVarUb,
                                 cPdMeanUb, rows, cLen, rowStride, oneOverM, mSize);
        return;
    }
    if (cLen > 0 && cLen <= 16 && cLen <= rowStride && rowStride * sizeof(T) <= 2 * GetUbBlockSize() &&
        rows >= 4 * (VL_FP32 / cLen)) {
        ComputePdxDense<T>(xUb, dyUb, pdxUb, meanUb, rstdUb, rstdLoUb, gammaUb, pdVarUb, pdMeanUb, cPdVarUb, cPdMeanUb,
                           rows, cLen, rowStride, oneOverM, mSize);
        return;
    }

    if constexpr (IsSameType<T, half>::value) {
        if (rowStride == 16 && cLen > 0 && cLen <= 16 && rows >= 4) {
            ComputePdxRows<T, 4>(xUb, dyUb, pdxUb, meanUb, rstdUb, rstdLoUb, gammaUb, pdVarUb, pdMeanUb, cPdVarUb,
                                 cPdMeanUb, rows, cLen, rowStride, twoOverM, oneOverM, mSize);
            return;
        }
    }
    ComputePdxRows<T, 1>(xUb, dyUb, pdxUb, meanUb, rstdUb, rstdLoUb, gammaUb, pdVarUb, pdMeanUb, cPdVarUb, cPdMeanUb,
                         rows, cLen, rowStride, twoOverM, oneOverM, mSize);
}

// Cast a length-cLen fp32 buffer to T (used for writing dgamma/dbeta directly when N == 1).
template <typename T>
__aicore__ inline void CastF32ToT(__local_mem__ float* srcUb, __local_mem__ T* dstUb, uint32_t cLen)
{
    uint16_t loopCnt = (cLen + VL_FP32 - 1) / VL_FP32;
    __VEC_SCOPE__
    {
        RegTensor<float> v;
        MaskReg preg;
        uint32_t sreg = cLen;
        for (uint16_t i = 0; i < loopCnt; ++i) {
            preg = UpdateMask<float>(sreg);
            DataCopy(v, srcUb + i * VL_FP32);
            StoreF32AsT<T>(dstUb, v, preg, i * VL_FP32);
        }
    }
}
} // namespace InstanceNormGrad
#endif // INSTANCE_NORM_GRAD_COMMON_H
