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
 * \file situ_glu_group_grad_kernel.h
 * \brief SituGluGroupGrad Arch35 (Ascend 950/960) kernel (VF backward + VF group-index reduce).
 *
 * Forward:  y = w * situ_a(gate) * up'(up)
 * Backward, with t = tanh(gate/beta), s = sigmoid(gate), situ_a = beta*t*s,
 * up' = linear_beta*tanh(up/linear_beta) (linear_beta > 0) else up:
 * grad_gate = grad_y * up' * s * [(1 - t^2) + beta*t*(1 - s)]   (* w when weight present)
 * grad_up   = grad_y * situ_a * (1 - tanh^2(up/linear_beta))     (linear_beta > 0) (* w)
 * grad_up   = grad_y * situ_a                                    (linear_beta <= 0) (* w)
 * grad_w[n] = sum_h grad_y[n,h] * up'[n,h] * situ_a[n,h]         (unweighted, only when weight present)
 * grad_x = [grad_gate | grad_up] laid out like x (gate/up halves chosen by activate_left). Only the first
 * realBs = min(groupRows, bs) rows are computed and written when group_index is present, where groupRows is
 * group_index[-1] in cumsum mode (group_list_type 0, the default) and sum(group_index) in count mode (1).
 */

#ifndef SITU_GLU_GROUP_GRAD_KERNEL_H
#define SITU_GLU_GROUP_GRAD_KERNEL_H

#include "kernel_operator.h"

namespace SituGluGroupGradOp {
using namespace AscendC;
using namespace AscendC::Reg;
using AscendC::Reg::MaskReg;
using AscendC::Reg::RegTensor;
constexpr int32_t BLOCK_SIZE = 32;
constexpr int32_t DOUBLE_BUFFER_NUM = 2;
constexpr uint32_t REPEAT_SIZE = 256;
constexpr uint16_t FOUR_UNFOLD = 4;
constexpr uint32_t TBUF_POOL_DEPTH = 16;
// Rows per grad_weight zero-fill DMA on the d == 0 early-exit path (4 KB of float).
constexpr int64_t GRADW_ZERO_FILL_ROWS = 1024;
// Dispatcher mask bits: bit0 = weight present (also drives grad_weight), bit1 = linear_beta active.
constexpr int32_t MASK_HAS_WEIGHT = 0b01;
constexpr int32_t MASK_HAS_LINEAR_BETA = 0b10;
// group_list_type: 0 (default) = cumsum, group_index[-1] is the total row count;
// 1 = count, sum(group_index) is the total row count.
constexpr int64_t GROUP_LIST_TYPE_COUNT = 1;

__aicore__ inline int32_t CeilDiv(int32_t a, int b)
{
    if (b == 0) {
        return a;
    }
    return (a + b - 1) / b;
}

// int64 overload: row counts / d extents are int64_t on the host side; using the int32 version
// silently truncates very large shapes.
__aicore__ inline int64_t CeilDiv(int64_t a, int64_t b)
{
    if (b == 0) {
        return a;
    }
    return (a + b - 1) / b;
}

template <typename T>
__aicore__ inline int64_t RoundUp(int64_t num)
{
    int64_t elemNum = BLOCK_SIZE / static_cast<int64_t>(sizeof(T));
    return (num + elemNum - 1) / elemNum * elemNum;
}

// ---------------------------------------------------------------------------
// VF (RegBase) backward path, modeled on the SituGluGroup Arch35 forward kernel.
// The whole row stays in vector registers: half/bf16 are unpacked/packed in
// registers, weight is broadcast with DIST_B32, so there is no per-row scalar
// GetValue and no fp32 UB scratch buffer for the activation itself.
// ---------------------------------------------------------------------------
constexpr int32_t VL_FP32 = 64;
constexpr float TANH_CLAMP = 8.8f;
constexpr float TANH_TWO = 2.0f;
// |x| below this switches to the Taylor branch: (exp(2x) - 1) cancels badly for small x
// (exp(2x) rounds to 1, losing ~log10(1/x) digits), e.g. rel err ~4e-4 at x = 6e-5.
constexpr float TANH_SMALL = 0.0625f;
constexpr float TANH_POLY_C1 = 1.0f / 3.0f;
constexpr float TANH_POLY_C2 = 2.0f / 15.0f;
constexpr float FLOAT_MAX = 3.402823466e+38F;

constexpr AscendC::Reg::CastTrait castTraitB162B32Even = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
                                                          AscendC::Reg::MaskMergeMode::ZEROING,
                                                          AscendC::RoundMode::UNKNOWN};

constexpr AscendC::Reg::CastTrait castTraitB322B16Even = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
                                                          AscendC::Reg::MaskMergeMode::ZEROING,
                                                          AscendC::RoundMode::CAST_RINT};

template <typename T>
__simd_callee__ inline void LoadInputData(RegTensor<float>& dst, __ubuf__ T* src, MaskReg preg, uint32_t srcOffset)
{
    if constexpr (IsSameType<T, float>::value) {
        AscendC::Reg::LoadAlign(dst, src + srcOffset);
    } else {
        RegTensor<T> tmp;
        AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(tmp, src + srcOffset);
        AscendC::Reg::Cast<float, T, castTraitB162B32Even>(dst, tmp, preg);
    }
}

template <typename T>
__simd_callee__ inline void StoreOutputData(__ubuf__ T* dst, RegTensor<float>& src, MaskReg preg, uint32_t dstOffset)
{
    if constexpr (IsSameType<T, float>::value) {
        AscendC::Reg::StoreAlign(dst + dstOffset, src, preg);
    } else {
        RegTensor<T> tmp;
        AscendC::Reg::Cast<T, float, castTraitB322B16Even>(tmp, src, preg);
        AscendC::Reg::StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst + dstOffset, tmp, preg);
    }
}

// tanh(x) = (exp(2x) - 1) / (exp(2x) + 1); clamp to [-8.8, 8.8] keeps exp finite.
// For |x| < TANH_SMALL use x - x^3/3 + 2x^5/15 (rel err < 1e-8 on that range), because the
// exp form's subtract-one step loses most significant digits as x -> 0.
__simd_callee__ inline void VFTanhVf(RegTensor<float>& dst, RegTensor<float>& src, RegTensor<float>& tmp, MaskReg preg)
{
    RegTensor<float> poly;
    // small-|x| Taylor branch: x * (1 - x^2/3 + 2x^4/15)
    AscendC::Reg::Mul(tmp, src, src, preg);
    AscendC::Reg::Muls(poly, tmp, -TANH_POLY_C2, preg);
    AscendC::Reg::Adds(poly, poly, TANH_POLY_C1, preg);
    AscendC::Reg::Mul(poly, poly, tmp, preg);
    AscendC::Reg::Muls(poly, poly, -1.0f, preg);
    AscendC::Reg::Adds(poly, poly, 1.0f, preg);
    AscendC::Reg::Mul(poly, poly, src, preg);

    // large-|x| branch: (exp(2x) - 1) / (exp(2x) + 1)
    AscendC::Reg::Mins(dst, src, TANH_CLAMP, preg);
    AscendC::Reg::Maxs(dst, dst, -TANH_CLAMP, preg);
    AscendC::Reg::Muls(tmp, dst, TANH_TWO, preg);
    AscendC::Reg::Exp(dst, tmp, preg);
    AscendC::Reg::Adds(tmp, dst, -1.0f, preg);
    AscendC::Reg::Adds(dst, dst, 1.0f, preg);
    AscendC::Reg::Div(dst, tmp, dst, preg);

    MaskReg small;
    AscendC::Reg::Abs(tmp, src, preg);
    AscendC::Reg::Compares<float, AscendC::CMPMODE::LT>(small, tmp, TANH_SMALL, preg);
    // src1 aliases dst so inactive/small-false lanes keep the exp-branch value.
    AscendC::Reg::Select<float>(dst, poly, dst, small);
}

// sigmoid(x) = 1 / (1 + exp(-x))
__simd_callee__ inline void VFSigmoidVf(RegTensor<float>& dst, RegTensor<float>& src, RegTensor<float>& tmp,
                                        MaskReg preg)
{
    AscendC::Reg::Muls(dst, src, -1.0f, preg);
    AscendC::Reg::Exp(dst, dst, preg);
    AscendC::Reg::Adds(dst, dst, 1.0f, preg);
    AscendC::Reg::Duplicate(tmp, 1.0f, preg);
    AscendC::Reg::Div(dst, tmp, dst, preg);
}

// One (row, VL-chunk) of the backward. grad_gate / grad_up are stored to UB; the unweighted
// grad_weight integrand (partial = grad_y * up' * situ_a) is returned in `partial` for the caller
// to reduce. Every op carries preg, whose ZEROING merge clears the lanes past the valid column
// count, so the per-row reduce never sums UB tail garbage (fp32 LoadAlign itself is unmasked).
template <typename T, bool hasWeight, bool hasLinearBeta>
__simd_callee__ inline void VFSituGradRowVf(__ubuf__ T* gradGateAddr, __ubuf__ T* gradUpAddr, __ubuf__ T* gradYAddr,
                                            __ubuf__ T* gateAddr, __ubuf__ T* upAddr, RegTensor<float>& weight,
                                            RegTensor<float>& partial, uint32_t srcOffset, MaskReg preg, float beta,
                                            float invBeta, float linearBeta, float invLinearBeta)
{
    RegTensor<float> gradY;
    RegTensor<float> gate;
    RegTensor<float> up;
    RegTensor<float> t;     // tanh(gate / beta)
    RegTensor<float> s;     // sigmoid(gate)
    RegTensor<float> situA; // beta * t * s
    RegTensor<float> tU;    // tanh(up / linear_beta)
    RegTensor<float> tmp;
    RegTensor<float> gradSituA;
    RegTensor<float> gradUpPrime;
    RegTensor<float> gradGate;
    RegTensor<float> gradUp;

    LoadInputData<T>(gradY, gradYAddr, preg, srcOffset);
    LoadInputData<T>(gate, gateAddr, preg, srcOffset);
    LoadInputData<T>(up, upAddr, preg, srcOffset);

    // t = tanh(gate / beta); s = sigmoid(gate)
    AscendC::Reg::Muls(tmp, gate, invBeta, preg);
    VFTanhVf(t, tmp, s, preg);
    VFSigmoidVf(s, gate, tmp, preg);

    // situ_a = (beta * t) * s: multiply beta into t before s so a large |beta| does not
    // push the intermediate t*s into subnormal range and lose precision.
    AscendC::Reg::Muls(tmp, t, beta, preg);
    AscendC::Reg::Mul(situA, tmp, s, preg);

    // up' = linear_beta * tanh(up / linear_beta) when linear_beta > 0, else up. After this block
    // `up` always holds up'; tU holds tanh(up/linear_beta) only on the linear-beta path.
    if constexpr (hasLinearBeta) {
        AscendC::Reg::Muls(tmp, up, invLinearBeta, preg);
        VFTanhVf(tU, tmp, gradGate, preg);
        AscendC::Reg::Muls(up, tU, linearBeta, preg);
    }

    // grad_situ_a = grad_y * up'; grad_up_prime = grad_y * situ_a
    AscendC::Reg::Mul(gradSituA, gradY, up, preg);
    AscendC::Reg::Mul(gradUpPrime, gradY, situA, preg);

    // partial = grad_y * up' * situ_a (unweighted grad_weight integrand)
    if constexpr (hasWeight) {
        AscendC::Reg::Mul(partial, gradSituA, situA, preg);
    }

    // grad_gate = grad_situ_a * s * [(1 - t^2) + beta*t*(1 - s)]
    AscendC::Reg::Mul(situA, t, t, preg);
    AscendC::Reg::Muls(situA, situA, -1.0f, preg);
    AscendC::Reg::Adds(situA, situA, 1.0f, preg); // situA = 1 - t^2
    AscendC::Reg::Muls(tmp, s, -1.0f, preg);
    AscendC::Reg::Adds(tmp, tmp, 1.0f, preg); // tmp = 1 - s
    AscendC::Reg::Mul(tmp, tmp, t, preg);
    AscendC::Reg::Muls(tmp, tmp, beta, preg);   // tmp = beta * t * (1 - s)
    AscendC::Reg::Add(situA, situA, tmp, preg); // situA = bracket
    AscendC::Reg::Mul(gradGate, gradSituA, s, preg);
    AscendC::Reg::Mul(gradGate, gradGate, situA, preg);

    // grad_up = grad_up_prime * (1 - t_u^2) (linear_beta > 0) else grad_up_prime
    if constexpr (hasLinearBeta) {
        AscendC::Reg::Mul(tmp, tU, tU, preg);
        AscendC::Reg::Muls(tmp, tmp, -1.0f, preg);
        AscendC::Reg::Adds(tmp, tmp, 1.0f, preg); // tmp = 1 - t_u^2
        AscendC::Reg::Mul(gradUp, gradUpPrime, tmp, preg);
    } else {
        AscendC::Reg::Muls(gradUp, gradUpPrime, 1.0f, preg);
    }

    if constexpr (hasWeight) {
        AscendC::Reg::Mul(gradGate, gradGate, weight, preg);
        AscendC::Reg::Mul(gradUp, gradUp, weight, preg);
    }
    StoreOutputData<T>(gradGateAddr, gradGate, preg, srcOffset);
    StoreOutputData<T>(gradUpAddr, gradUp, preg, srcOffset);
}

template <typename T, bool hasWeight, bool hasLinearBeta, bool singleLoop>
__simd_vf__ inline void VFSituGradVf(__ubuf__ T* gradGateAddr, __ubuf__ T* gradUpAddr, __ubuf__ T* gradYAddr,
                                     __ubuf__ T* gateAddr, __ubuf__ T* upAddr, __ubuf__ float* weightAddr,
                                     __ubuf__ float* gradWAccAddr, __ubuf__ float* gradWCompAddr, uint16_t loopCount,
                                     uint32_t sregNum, uint32_t curColAlign, uint16_t curRowNum, bool firstChunk,
                                     float beta, float invBeta, float linearBeta, float invLinearBeta)
{
    MaskReg pregMain = CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    MaskReg pregMerge = CreateMask<float, AscendC::Reg::MaskPattern::VL1>();
    // RegTensors are declared once at function scope (the VF register allocator resolves them);
    // they are reused across rows / VL-chunks exactly like the SituGluGroup forward kernel.
    RegTensor<float> weight;
    RegTensor<float> partialAcc;
    RegTensor<float> partial;
    RegTensor<float> rowSum;
    RegTensor<float> origin;
    RegTensor<float> kahanC;
    RegTensor<float> kahanY;
    RegTensor<float> kahanT;
    MaskReg preg;
    MaskReg gmask;
    for (uint16_t i = 0; i < curRowNum; i++) {
        // Load the per-row weight once; it is reused for every VL-chunk of this row. partialAcc is
        // the per-row running sum of the unweighted grad_weight integrand across the VL-chunks.
        if constexpr (hasWeight) {
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(weight, weightAddr + i);
            AscendC::Reg::Duplicate(partialAcc, 0.0f, pregMain);
        }
        uint32_t remaining = sregNum;
        if constexpr (singleLoop) {
            uint32_t cnt = remaining > static_cast<uint32_t>(VL_FP32) ? static_cast<uint32_t>(VL_FP32) : remaining;
            preg = AscendC::Reg::UpdateMask<float>(cnt);
            VFSituGradRowVf<T, hasWeight, hasLinearBeta>(gradGateAddr, gradUpAddr, gradYAddr, gateAddr, upAddr, weight,
                                                         partial, i * curColAlign, preg, beta, invBeta, linearBeta,
                                                         invLinearBeta);
            if constexpr (hasWeight) {
                AscendC::Reg::Add(partialAcc, partialAcc, partial, pregMain);
            }
        } else {
            for (uint16_t j = 0; j < loopCount; j++) {
                uint32_t cnt = remaining > static_cast<uint32_t>(VL_FP32) ? static_cast<uint32_t>(VL_FP32) : remaining;
                preg = AscendC::Reg::UpdateMask<float>(cnt);
                VFSituGradRowVf<T, hasWeight, hasLinearBeta>(gradGateAddr, gradUpAddr, gradYAddr, gateAddr, upAddr,
                                                             weight, partial, j * VL_FP32 + i * curColAlign, preg, beta,
                                                             invBeta, linearBeta, invLinearBeta);
                if constexpr (hasWeight) {
                    AscendC::Reg::Add(partialAcc, partialAcc, partial, pregMain);
                }
                remaining = (remaining > static_cast<uint32_t>(VL_FP32)) ? (remaining - VL_FP32) : 0;
            }
        }
        // grad_weight[row] accumulates the per-row partial sum across d-chunks; the first chunk
        // overwrites, later chunks add into the running value held in the UB accumulator.
        if constexpr (hasWeight) {
            AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(rowSum, partialAcc, pregMain);
            // Compensated accumulation of the per-d-chunk sums across the d loop. A plain
            // fp32 add here makes the outer reduction the dominant error for very long rows.
            if (firstChunk) {
                AscendC::Reg::Duplicate(kahanT, 0.0f, pregMerge);
                AscendC::Reg::Store(gradWAccAddr + i, rowSum, 1);
                AscendC::Reg::Store(gradWCompAddr + i, kahanT, 1);
            } else {
                AscendC::Reg::Load(origin, gradWAccAddr + i);
                AscendC::Reg::Load(kahanT, gradWCompAddr + i);
                AscendC::Reg::Sub(kahanY, rowSum, kahanT, pregMerge);
                AscendC::Reg::Add(kahanC, origin, kahanY, pregMerge);
                AscendC::Reg::Sub(partialAcc, kahanC, origin, pregMerge);
                AscendC::Reg::Sub(kahanT, partialAcc, kahanY, pregMerge);
                // Kahan breaks on non-finite values (inf - inf -> NaN). Keep the running sum
                // correct for inf/NaN inputs by dropping the compensation term when it is not finite.
                AscendC::Reg::Abs(kahanY, kahanT, pregMerge);
                AscendC::Reg::Compares<float, AscendC::CMPMODE::LE>(gmask, kahanY, FLOAT_MAX, pregMerge);
                AscendC::Reg::Duplicate(kahanY, 0.0f, pregMerge);
                AscendC::Reg::Select<float>(kahanT, kahanT, kahanY, gmask);
                AscendC::Reg::Store(gradWAccAddr + i, kahanC, 1);
                AscendC::Reg::Store(gradWCompAddr + i, kahanT, 1);
            }
        }
    }
}

// Batched no-weight backward: processes curRowNum * curColNum contiguous elements in VL_FP32
// chunks so every vector lane is filled. The per-row VFSituGradVf path only fills curColNum lanes
// per call; when curColNum < VL_FP32 (e.g. splitD == 8) it wastes 7/8 of the vector width and is
// vector-bound. This path is only valid when (a) there is no weight (grad_weight needs a per-row
// reduction that cannot span rows) and (b) there is no inter-row padding (curColNum == curColAlign,
// so the UB rows are contiguous and a VL_FP32 chunk maps to whole rows). The elementwise math is
// identical to VFSituGradRowVf, so the result is bit-identical.
//
// Optimization: use a constant ALL mask for full VL_FP32 chunks instead of UpdateMask per chunk.
// UpdateMask is a scalar op that stalls the vector pipeline; calling it once per 64 elements
// adds significant overhead for large workloads (millions of elements). The tail chunk still
// needs a partial mask.
template <typename T, bool hasLinearBeta>
__simd_vf__ inline void VFSituGradBatchedVf(__ubuf__ T* gradGateAddr, __ubuf__ T* gradUpAddr, __ubuf__ T* gradYAddr,
                                            __ubuf__ T* gateAddr, __ubuf__ T* upAddr, uint32_t totalElements,
                                            float beta, float invBeta, float linearBeta, float invLinearBeta)
{
    // weight/partial are unused on the no-weight path; declared only to satisfy the RowVf signature.
    RegTensor<float> weight;
    RegTensor<float> partial;
    MaskReg pregFull = CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    MaskReg preg;
    uint32_t off = 0;
    uint32_t fullCount = totalElements / static_cast<uint32_t>(VL_FP32) * static_cast<uint32_t>(VL_FP32);
    // Full chunks: use the constant ALL mask, no UpdateMask needed.
    for (; off < fullCount; off += static_cast<uint32_t>(VL_FP32)) {
        VFSituGradRowVf<T, false, hasLinearBeta>(gradGateAddr, gradUpAddr, gradYAddr, gateAddr, upAddr, weight, partial,
                                                 off, pregFull, beta, invBeta, linearBeta, invLinearBeta);
    }
    // Tail chunk: partial mask required.
    if (off < totalElements) {
        uint32_t cnt = totalElements - off;
        preg = AscendC::Reg::UpdateMask<float>(cnt);
        VFSituGradRowVf<T, false, hasLinearBeta>(gradGateAddr, gradUpAddr, gradYAddr, gateAddr, upAddr, weight, partial,
                                                 off, preg, beta, invBeta, linearBeta, invLinearBeta);
    }
}

template <typename T, bool hasWeight, bool hasLinearBeta>
__aicore__ inline void VFSituGrad(const LocalTensor<T>& gradGateLocal, const LocalTensor<T>& gradUpLocal,
                                  const LocalTensor<T>& gradYLocal, const LocalTensor<T>& gateLocal,
                                  const LocalTensor<T>& upLocal, const LocalTensor<float>& weightLocal,
                                  const LocalTensor<float>& gradWAccLocal, int64_t gradWCompOffset, uint16_t curRowNum,
                                  uint32_t curColNum, bool firstChunk, float beta, float linearBeta)
{
    __ubuf__ T* gradGateAddr = (__ubuf__ T*)gradGateLocal.GetPhyAddr();
    __ubuf__ T* gradUpAddr = (__ubuf__ T*)gradUpLocal.GetPhyAddr();
    __ubuf__ T* gradYAddr = (__ubuf__ T*)gradYLocal.GetPhyAddr();
    __ubuf__ T* gateAddr = (__ubuf__ T*)gateLocal.GetPhyAddr();
    __ubuf__ T* upAddr = (__ubuf__ T*)upLocal.GetPhyAddr();
    __ubuf__ float* weightAddr = hasWeight ? (__ubuf__ float*)weightLocal.GetPhyAddr() : nullptr;
    __ubuf__ float* gradWAccAddr = hasWeight ? (__ubuf__ float*)gradWAccLocal.GetPhyAddr() : nullptr;
    __ubuf__ float* gradWCompAddr = hasWeight ? (gradWAccAddr + gradWCompOffset) : nullptr;
    uint16_t loopCount = static_cast<uint16_t>(CeilDiv(curColNum, VL_FP32));
    uint32_t sregNum = curColNum;
    uint32_t curColAlign = static_cast<uint32_t>(RoundUp<T>(static_cast<int64_t>(curColNum)));
    float invBeta = 1.0f / beta;
    float invLinearBeta = hasLinearBeta ? (1.0f / linearBeta) : 0.0f;
    // No-weight, no-padding: batch whole rows into full 64-lane vectors instead of the per-row
    // path that only fills curColNum lanes (vector-bound when curColNum < VL_FP32). Elementwise
    // math is identical, so precision is preserved.
    if constexpr (!hasWeight) {
        if (curColNum == curColAlign) {
            uint32_t totalElements = static_cast<uint32_t>(curRowNum) * curColNum;
            AscendC::VF_CALL<VFSituGradBatchedVf<T, hasLinearBeta>>(gradGateAddr, gradUpAddr, gradYAddr, gateAddr,
                                                                    upAddr, totalElements, beta, invBeta, linearBeta,
                                                                    invLinearBeta);
            return;
        }
    }
    if (loopCount == 1) {
        AscendC::VF_CALL<VFSituGradVf<T, hasWeight, hasLinearBeta, true>>(
            gradGateAddr, gradUpAddr, gradYAddr, gateAddr, upAddr, weightAddr, gradWAccAddr, gradWCompAddr, loopCount,
            sregNum, curColAlign, curRowNum, firstChunk, beta, invBeta, linearBeta, invLinearBeta);
    } else {
        AscendC::VF_CALL<VFSituGradVf<T, hasWeight, hasLinearBeta, false>>(
            gradGateAddr, gradUpAddr, gradYAddr, gateAddr, upAddr, weightAddr, gradWAccAddr, gradWCompAddr, loopCount,
            sregNum, curColAlign, curRowNum, firstChunk, beta, invBeta, linearBeta, invLinearBeta);
    }
}

template <typename T>
__aicore__ inline void SituGluGroupGradDispatcher(const LocalTensor<T>& gradGateLocal,
                                                  const LocalTensor<T>& gradUpLocal, const LocalTensor<T>& gradYLocal,
                                                  const LocalTensor<T>& gateLocal, const LocalTensor<T>& upLocal,
                                                  const LocalTensor<float>& weightLocal,
                                                  const LocalTensor<float>& gradWAccLocal, int64_t gradWCompOffset,
                                                  uint16_t curRowNum, uint32_t curColNum, bool firstChunk, float beta,
                                                  float linearBeta, int32_t maskBit)
{
    if (maskBit == 0) {
        VFSituGrad<T, false, false>(gradGateLocal, gradUpLocal, gradYLocal, gateLocal, upLocal, weightLocal,
                                    gradWAccLocal, gradWCompOffset, curRowNum, curColNum, firstChunk, beta, linearBeta);
    } else if (maskBit == MASK_HAS_WEIGHT) {
        VFSituGrad<T, true, false>(gradGateLocal, gradUpLocal, gradYLocal, gateLocal, upLocal, weightLocal,
                                   gradWAccLocal, gradWCompOffset, curRowNum, curColNum, firstChunk, beta, linearBeta);
    } else if (maskBit == MASK_HAS_LINEAR_BETA) {
        VFSituGrad<T, false, true>(gradGateLocal, gradUpLocal, gradYLocal, gateLocal, upLocal, weightLocal,
                                   gradWAccLocal, gradWCompOffset, curRowNum, curColNum, firstChunk, beta, linearBeta);
    } else {
        VFSituGrad<T, true, true>(gradGateLocal, gradUpLocal, gradYLocal, gateLocal, upLocal, weightLocal,
                                  gradWAccLocal, gradWCompOffset, curRowNum, curColNum, firstChunk, beta, linearBeta);
    }
}

// ---------------------------------------------------------------------------
// Flat fast path for splitD == 1 (d == 2). Every row is one gate/up pair, so the
// whole tile is processed as a flat 1-D elementwise backward over rows:
//   * x is loaded contiguously and deinterleaved (DINTLV) into gate/up buffers,
//   * the backward runs across full 64-lane vectors (no per-row loop),
//   * grad_x is re-interleaved (INTLV) and stored contiguously,
//   * grad_weight[row] is the per-lane integrand (h == 1, no reduction/Kahan).
// Rows are padded up to a multiple of the 128-lane 16-bit vector width; padded
// lanes are computed on stale UB and never written back to GM.
// ---------------------------------------------------------------------------
template <typename T, bool activateLeft>
__simd_vf__ inline void VFDeinterleaveGluVf(__ubuf__ T* gateAddr, __ubuf__ T* upAddr, __ubuf__ T* xAddr,
                                            uint32_t numGroups)
{
    constexpr uint32_t vlT = 256 / sizeof(T);
    RegTensor<T> first;
    RegTensor<T> second;
    MaskReg full = CreateMask<T, MaskPattern::ALL>();
    for (uint32_t g = 0; g < numGroups; g++) {
        // DINTLV: first = even lanes, second = odd lanes of the packed [a0,b0,a1,b1,...] stream.
        if constexpr (sizeof(T) == 4) {
            LoadAlign<T, LoadDist::DIST_DINTLV_B32>(first, second, xAddr + g * vlT * 2);
        } else {
            LoadAlign<T, LoadDist::DIST_DINTLV_B16>(first, second, xAddr + g * vlT * 2);
        }
        uint32_t dstOff = g * vlT;
        if constexpr (activateLeft) {
            StoreAlign<T, StoreDist::DIST_NORM>(gateAddr + dstOff, first, full);
            StoreAlign<T, StoreDist::DIST_NORM>(upAddr + dstOff, second, full);
        } else {
            StoreAlign<T, StoreDist::DIST_NORM>(gateAddr + dstOff, second, full);
            StoreAlign<T, StoreDist::DIST_NORM>(upAddr + dstOff, first, full);
        }
    }
}

template <typename T, bool activateLeft>
__simd_vf__ inline void VFInterleaveGluVf(__ubuf__ T* outAddr, __ubuf__ T* gateAddr, __ubuf__ T* upAddr,
                                          uint32_t numGroups)
{
    constexpr uint32_t vlT = 256 / sizeof(T);
    RegTensor<T> gateReg;
    RegTensor<T> upReg;
    MaskReg full = CreateMask<T, MaskPattern::ALL>();
    for (uint32_t g = 0; g < numGroups; g++) {
        uint32_t srcOff = g * vlT;
        LoadAlign<T, LoadDist::DIST_NORM>(gateReg, gateAddr + srcOff);
        LoadAlign<T, LoadDist::DIST_NORM>(upReg, upAddr + srcOff);
        // INTLV: write [grad_gate, grad_up] pairs, matching the x layout for activate_left, else
        // [grad_up, grad_gate].
        if constexpr (sizeof(T) == 4) {
            if constexpr (activateLeft) {
                StoreAlign<T, StoreDist::DIST_INTLV_B32>(outAddr + g * vlT * 2, gateReg, upReg, full);
            } else {
                StoreAlign<T, StoreDist::DIST_INTLV_B32>(outAddr + g * vlT * 2, upReg, gateReg, full);
            }
        } else {
            if constexpr (activateLeft) {
                StoreAlign<T, StoreDist::DIST_INTLV_B16>(outAddr + g * vlT * 2, gateReg, upReg, full);
            } else {
                StoreAlign<T, StoreDist::DIST_INTLV_B16>(outAddr + g * vlT * 2, upReg, gateReg, full);
            }
        }
    }
}

template <typename T, bool hasWeight, bool hasLinearBeta>
__simd_vf__ inline void VFSituGradFlatVf(__ubuf__ T* gradGateAddr, __ubuf__ T* gradUpAddr, __ubuf__ T* gradYAddr,
                                         __ubuf__ T* gateAddr, __ubuf__ T* upAddr, __ubuf__ float* weightAddr,
                                         __ubuf__ float* gradWAddr, uint32_t rows, float beta, float invBeta,
                                         float linearBeta, float invLinearBeta)
{
    MaskReg preg = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> weight;
    RegTensor<float> partial;
    for (uint32_t off = 0; off < rows; off += static_cast<uint32_t>(VL_FP32)) {
        if constexpr (hasWeight) {
            LoadAlign<float, LoadDist::DIST_NORM>(weight, weightAddr + off);
        }
        VFSituGradRowVf<T, hasWeight, hasLinearBeta>(gradGateAddr, gradUpAddr, gradYAddr, gateAddr, upAddr, weight,
                                                     partial, off, preg, beta, invBeta, linearBeta, invLinearBeta);
        if constexpr (hasWeight) {
            // h == 1: the per-lane integrand is exactly grad_weight[row]; store it directly.
            StoreAlign<float, StoreDist::DIST_NORM>(gradWAddr + off, partial, preg);
        }
    }
}

template <typename T>
__aicore__ inline void VFDeinterleaveGlu(const LocalTensor<T>& gateLocal, const LocalTensor<T>& upLocal,
                                         const LocalTensor<T>& xLocal, uint32_t numGroups, bool activateLeft)
{
    __ubuf__ T* gateAddr = (__ubuf__ T*)gateLocal.GetPhyAddr();
    __ubuf__ T* upAddr = (__ubuf__ T*)upLocal.GetPhyAddr();
    __ubuf__ T* xAddr = (__ubuf__ T*)xLocal.GetPhyAddr();
    if (activateLeft) {
        AscendC::VF_CALL<VFDeinterleaveGluVf<T, true>>(gateAddr, upAddr, xAddr, numGroups);
    } else {
        AscendC::VF_CALL<VFDeinterleaveGluVf<T, false>>(gateAddr, upAddr, xAddr, numGroups);
    }
}

template <typename T>
__aicore__ inline void VFInterleaveGlu(const LocalTensor<T>& outLocal, const LocalTensor<T>& gateLocal,
                                       const LocalTensor<T>& upLocal, uint32_t numGroups, bool activateLeft)
{
    __ubuf__ T* outAddr = (__ubuf__ T*)outLocal.GetPhyAddr();
    __ubuf__ T* gateAddr = (__ubuf__ T*)gateLocal.GetPhyAddr();
    __ubuf__ T* upAddr = (__ubuf__ T*)upLocal.GetPhyAddr();
    if (activateLeft) {
        AscendC::VF_CALL<VFInterleaveGluVf<T, true>>(outAddr, gateAddr, upAddr, numGroups);
    } else {
        AscendC::VF_CALL<VFInterleaveGluVf<T, false>>(outAddr, gateAddr, upAddr, numGroups);
    }
}

template <typename T>
__aicore__ inline void VFSituGradFlat(const LocalTensor<T>& gradGateLocal, const LocalTensor<T>& gradUpLocal,
                                      const LocalTensor<T>& gradYLocal, const LocalTensor<T>& gateLocal,
                                      const LocalTensor<T>& upLocal, const LocalTensor<float>& weightLocal,
                                      const LocalTensor<float>& gradWAccLocal, uint32_t rows, float beta,
                                      float linearBeta, int32_t maskBit)
{
    __ubuf__ T* gradGateAddr = (__ubuf__ T*)gradGateLocal.GetPhyAddr();
    __ubuf__ T* gradUpAddr = (__ubuf__ T*)gradUpLocal.GetPhyAddr();
    __ubuf__ T* gradYAddr = (__ubuf__ T*)gradYLocal.GetPhyAddr();
    __ubuf__ T* gateAddr = (__ubuf__ T*)gateLocal.GetPhyAddr();
    __ubuf__ T* upAddr = (__ubuf__ T*)upLocal.GetPhyAddr();
    __ubuf__ float* weightAddr = (maskBit & MASK_HAS_WEIGHT) ? (__ubuf__ float*)weightLocal.GetPhyAddr() : nullptr;
    __ubuf__ float* gradWAddr = (maskBit & MASK_HAS_WEIGHT) ? (__ubuf__ float*)gradWAccLocal.GetPhyAddr() : nullptr;
    float invBeta = 1.0f / beta;
    float invLinearBeta = (maskBit & MASK_HAS_LINEAR_BETA) ? (1.0f / linearBeta) : 0.0f;
    if (maskBit == (MASK_HAS_WEIGHT | MASK_HAS_LINEAR_BETA)) {
        AscendC::VF_CALL<VFSituGradFlatVf<T, true, true>>(gradGateAddr, gradUpAddr, gradYAddr, gateAddr, upAddr,
                                                          weightAddr, gradWAddr, rows, beta, invBeta, linearBeta,
                                                          invLinearBeta);
    } else if (maskBit == MASK_HAS_WEIGHT) {
        AscendC::VF_CALL<VFSituGradFlatVf<T, true, false>>(gradGateAddr, gradUpAddr, gradYAddr, gateAddr, upAddr,
                                                           weightAddr, gradWAddr, rows, beta, invBeta, linearBeta,
                                                           invLinearBeta);
    } else if (maskBit == MASK_HAS_LINEAR_BETA) {
        AscendC::VF_CALL<VFSituGradFlatVf<T, false, true>>(gradGateAddr, gradUpAddr, gradYAddr, gateAddr, upAddr,
                                                           weightAddr, gradWAddr, rows, beta, invBeta, linearBeta,
                                                           invLinearBeta);
    } else {
        AscendC::VF_CALL<VFSituGradFlatVf<T, false, false>>(gradGateAddr, gradUpAddr, gradYAddr, gateAddr, upAddr,
                                                            weightAddr, gradWAddr, rows, beta, invBeta, linearBeta,
                                                            invLinearBeta);
    }
}

// ---------------------------------------------------------------------------
// Flat splitD == 2 (d == 4) fast path, BIT-IDENTICAL to the per-row weighted path.
// A merged row is [c0,c1 | c2,c3] (first half = splitD=2, second half = splitD=2). The whole
// tile is loaded contiguously and 2-level DINTLV'd into the four column streams; the SAME
// VFSituGradRowVf runs per column over full 64-lane vectors (no per-row loop, no 2/64 lane waste).
//   * grad_x is the elementwise result re-interleaved back to the x layout -> identical per element.
//   * grad_weight[row] = integrand[pos0] + integrand[pos1]. The generic path computes it via a
//     Reduce SUM over the 2 valid lanes (+ zeroed lanes); adding zeros is exact, so a direct
//     a+b is bit-identical.
// ---------------------------------------------------------------------------
constexpr int64_t SPLITD2_CHUNK_ROWS = 512;

template <typename T>
__simd_vf__ inline void VFRawDintlvVf(__ubuf__ T* dstA, __ubuf__ T* dstB, __ubuf__ T* src, uint32_t numGroups)
{
    constexpr uint32_t vlT = 256 / sizeof(T);
    RegTensor<T> first;
    RegTensor<T> second;
    MaskReg full = CreateMask<T, AscendC::Reg::MaskPattern::ALL>();
    for (uint32_t g = 0; g < numGroups; g++) {
        if constexpr (sizeof(T) == 4) {
            LoadAlign<T, LoadDist::DIST_DINTLV_B32>(first, second, src + g * vlT * 2);
        } else {
            LoadAlign<T, LoadDist::DIST_DINTLV_B16>(first, second, src + g * vlT * 2);
        }
        StoreAlign<T, StoreDist::DIST_NORM>(dstA + g * vlT, first, full);
        StoreAlign<T, StoreDist::DIST_NORM>(dstB + g * vlT, second, full);
    }
}

template <typename T>
__simd_vf__ inline void VFRawIntlvVf(__ubuf__ T* dst, __ubuf__ T* srcA, __ubuf__ T* srcB, uint32_t numGroups)
{
    constexpr uint32_t vlT = 256 / sizeof(T);
    RegTensor<T> a;
    RegTensor<T> b;
    MaskReg full = CreateMask<T, AscendC::Reg::MaskPattern::ALL>();
    for (uint32_t g = 0; g < numGroups; g++) {
        LoadAlign<T, LoadDist::DIST_NORM>(a, srcA + g * vlT);
        LoadAlign<T, LoadDist::DIST_NORM>(b, srcB + g * vlT);
        if constexpr (sizeof(T) == 4) {
            StoreAlign<T, StoreDist::DIST_INTLV_B32>(dst + g * vlT * 2, a, b, full);
        } else {
            StoreAlign<T, StoreDist::DIST_INTLV_B16>(dst + g * vlT * 2, a, b, full);
        }
    }
}

template <typename T, bool hasWeight, bool hasLinearBeta, bool activateLeft>
__simd_vf__ inline void VFSituGradSplitD2ComputeVf(__ubuf__ T* gg0, __ubuf__ T* gu0, __ubuf__ T* gg1, __ubuf__ T* gu1,
                                                   __ubuf__ T* gy0, __ubuf__ T* gy1, __ubuf__ T* s0, __ubuf__ T* s1,
                                                   __ubuf__ T* s2, __ubuf__ T* s3, __ubuf__ float* wAddr,
                                                   __ubuf__ float* gwAddr, uint32_t n, float beta, float invBeta,
                                                   float linearBeta, float invLinearBeta)
{
    RegTensor<float> weight;
    RegTensor<float> p0;
    RegTensor<float> p1;
    MaskReg full = CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    // activate_left: gate = first half (s0,s1), up = second half (s2,s3); else swapped.
    __ubuf__ T* gA = activateLeft ? s0 : s2;
    __ubuf__ T* uA = activateLeft ? s2 : s0;
    __ubuf__ T* gB = activateLeft ? s1 : s3;
    __ubuf__ T* uB = activateLeft ? s3 : s1;
    for (uint32_t off = 0; off < n; off += static_cast<uint32_t>(VL_FP32)) {
        if constexpr (hasWeight) {
            AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(weight, wAddr + off);
        }
        VFSituGradRowVf<T, hasWeight, hasLinearBeta>(gg0, gu0, gy0, gA, uA, weight, p0, off, full, beta, invBeta,
                                                     linearBeta, invLinearBeta);
        VFSituGradRowVf<T, hasWeight, hasLinearBeta>(gg1, gu1, gy1, gB, uB, weight, p1, off, full, beta, invBeta,
                                                     linearBeta, invLinearBeta);
        if constexpr (hasWeight) {
            AscendC::Reg::Add(p0, p0, p1, full);
            AscendC::Reg::StoreAlign<float, AscendC::Reg::StoreDist::DIST_NORM>(gwAddr + off, p0, full);
        }
    }
}

template <typename T>
__aicore__ inline void VFSituGradSplitD2Compute(__ubuf__ T* gg0, __ubuf__ T* gu0, __ubuf__ T* gg1, __ubuf__ T* gu1,
                                                __ubuf__ T* gy0, __ubuf__ T* gy1, __ubuf__ T* s0, __ubuf__ T* s1,
                                                __ubuf__ T* s2, __ubuf__ T* s3, __ubuf__ float* wAddr,
                                                __ubuf__ float* gwAddr, uint32_t n, float beta, float linearBeta,
                                                bool hasLinearBeta, bool activateLeft)
{
    float invBeta = 1.0f / beta;
    float invLinearBeta = hasLinearBeta ? (1.0f / linearBeta) : 0.0f;
    if (activateLeft) {
        if (hasLinearBeta) {
            AscendC::VF_CALL<VFSituGradSplitD2ComputeVf<T, true, true, true>>(gg0, gu0, gg1, gu1, gy0, gy1, s0, s1, s2,
                                                                              s3, wAddr, gwAddr, n, beta, invBeta,
                                                                              linearBeta, invLinearBeta);
        } else {
            AscendC::VF_CALL<VFSituGradSplitD2ComputeVf<T, true, false, true>>(gg0, gu0, gg1, gu1, gy0, gy1, s0, s1, s2,
                                                                               s3, wAddr, gwAddr, n, beta, invBeta,
                                                                               linearBeta, invLinearBeta);
        }
    } else {
        if (hasLinearBeta) {
            AscendC::VF_CALL<VFSituGradSplitD2ComputeVf<T, true, true, false>>(gg0, gu0, gg1, gu1, gy0, gy1, s0, s1, s2,
                                                                               s3, wAddr, gwAddr, n, beta, invBeta,
                                                                               linearBeta, invLinearBeta);
        } else {
            AscendC::VF_CALL<VFSituGradSplitD2ComputeVf<T, true, false, false>>(gg0, gu0, gg1, gu1, gy0, gy1, s0, s1,
                                                                                s2, s3, wAddr, gwAddr, n, beta, invBeta,
                                                                                linearBeta, invLinearBeta);
        }
    }
}

template <typename T>
__aicore__ inline void VFRawDintlv(const LocalTensor<T>& a, const LocalTensor<T>& b, const LocalTensor<T>& src,
                                   uint32_t numGroups)
{
    AscendC::VF_CALL<VFRawDintlvVf<T>>((__ubuf__ T*)a.GetPhyAddr(), (__ubuf__ T*)b.GetPhyAddr(),
                                       (__ubuf__ T*)src.GetPhyAddr(), numGroups);
}

template <typename T>
__aicore__ inline void VFRawIntlv(const LocalTensor<T>& dst, const LocalTensor<T>& srcA, const LocalTensor<T>& srcB,
                                  uint32_t numGroups)
{
    AscendC::VF_CALL<VFRawIntlvVf<T>>((__ubuf__ T*)dst.GetPhyAddr(), (__ubuf__ T*)srcA.GetPhyAddr(),
                                      (__ubuf__ T*)srcB.GetPhyAddr(), numGroups);
}

// group_index (count mode) helpers, mirrored from the SituGluGroup forward: realBs = min(sum(group_index), bs).
template <typename T, bool withUbReduce = false>
__simd_vf__ inline void VFProcessGroupIndexSmallVf(__ubuf__ T* sumAddr, __ubuf__ T* srcAddr, uint16_t colNum,
                                                   uint16_t vecLenPerRep, uint16_t loopNum)
{
    RegTensor<T> xVal;
    RegTensor<T> sumVal;
    MaskReg pregAll = CreateMask<T, AscendC::Reg::MaskPattern::ALL>();
    MaskReg pregVl1 = CreateMask<T, AscendC::Reg::MaskPattern::VL1>();
    Duplicate(sumVal, static_cast<T>(0), pregAll);
    uint32_t sregVal = colNum;
    MaskReg pregCur;
    for (uint16_t k = 0; k < loopNum; k++) {
        pregCur = UpdateMask<T>(sregVal);
        LoadAlign(xVal, srcAddr + k * vecLenPerRep);
        Adds(xVal, xVal, static_cast<T>(0), pregCur);
        Add(sumVal, sumVal, xVal, pregAll);
    }
    Reduce<ReduceType::SUM>(sumVal, sumVal, pregAll);
    if constexpr (withUbReduce) {
        RegTensor<T> originVal;
        LoadAlign(originVal, sumAddr);
        Add(sumVal, sumVal, originVal, pregVl1);
    }
    StoreAlign(sumAddr, sumVal, pregVl1);
}

template <typename T, bool withUbReduce = false>
__simd_vf__ inline void VFProcessGroupIndexLargeVf(__ubuf__ T* sumAddr, __ubuf__ T* srcAddr, uint16_t vecLenPerRep,
                                                   uint16_t quadLoopCount, uint16_t tailLoopCount, uint32_t tailElems)
{
    RegTensor<T> xv0;
    RegTensor<T> xv1;
    RegTensor<T> xv2;
    RegTensor<T> xv3;
    RegTensor<T> acc0;
    RegTensor<T> acc1;
    RegTensor<T> acc2;
    RegTensor<T> acc3;
    MaskReg pregAll = CreateMask<T, AscendC::Reg::MaskPattern::ALL>();
    MaskReg pregVl1 = CreateMask<T, AscendC::Reg::MaskPattern::VL1>();
    Duplicate(acc0, static_cast<T>(0), pregAll);
    Duplicate(acc1, static_cast<T>(0), pregAll);
    Duplicate(acc2, static_cast<T>(0), pregAll);
    Duplicate(acc3, static_cast<T>(0), pregAll);
    MaskReg pregCur;
    for (uint16_t k = 0; k < quadLoopCount; k++) {
        LoadAlign(xv0, srcAddr + k * FOUR_UNFOLD * vecLenPerRep);
        Add(acc0, acc0, xv0, pregAll);
        LoadAlign(xv1, srcAddr + (k * FOUR_UNFOLD + 1) * vecLenPerRep);
        Add(acc1, acc1, xv1, pregAll);
        LoadAlign(xv2, srcAddr + (k * FOUR_UNFOLD + 2) * vecLenPerRep);
        Add(acc2, acc2, xv2, pregAll);
        LoadAlign(xv3, srcAddr + (k * FOUR_UNFOLD + 3) * vecLenPerRep);
        Add(acc3, acc3, xv3, pregAll);
    }
    uint32_t sregVal = tailElems;
    for (uint16_t k = 0; k < tailLoopCount; k++) {
        pregCur = UpdateMask<T>(sregVal);
        LoadAlign(xv0, srcAddr + (quadLoopCount * FOUR_UNFOLD + k) * vecLenPerRep);
        Adds(xv0, xv0, static_cast<T>(0), pregCur);
        Add(acc0, acc0, xv0, pregAll);
    }
    Add(acc0, acc0, acc1, pregAll);
    Add(acc2, acc2, acc3, pregAll);
    Add(acc0, acc0, acc2, pregAll);
    Reduce<ReduceType::SUM>(acc0, acc0, pregAll);
    if constexpr (withUbReduce) {
        RegTensor<T> originVal;
        LoadAlign(originVal, sumAddr);
        Add(acc0, acc0, originVal, pregVl1);
    }
    StoreAlign(sumAddr, acc0, pregVl1);
}

template <typename T, bool withUbReduce = false>
__aicore__ inline void VFProcessGroupIndex(const LocalTensor<T>& yTensor, const LocalTensor<T>& xTensor,
                                           uint16_t colNum)
{
    __ubuf__ T* sumAddr = (__ubuf__ T*)yTensor.GetPhyAddr();
    __ubuf__ T* srcAddr = (__ubuf__ T*)xTensor.GetPhyAddr();
    uint16_t vecLenPerRep = REPEAT_SIZE / sizeof(T);
    uint16_t loopNum = CeilDiv(colNum, vecLenPerRep);
    uint16_t fullVecCount = colNum / vecLenPerRep;
    uint16_t quadLoopCount = fullVecCount / FOUR_UNFOLD;
    uint16_t tailLoopCount = loopNum - quadLoopCount * FOUR_UNFOLD;
    uint32_t tailElems = colNum - quadLoopCount * vecLenPerRep * FOUR_UNFOLD;
    if (loopNum < FOUR_UNFOLD) {
        AscendC::VF_CALL<VFProcessGroupIndexSmallVf<T, withUbReduce>>(sumAddr, srcAddr, colNum, vecLenPerRep, loopNum);
    } else {
        AscendC::VF_CALL<VFProcessGroupIndexLargeVf<T, withUbReduce>>(sumAddr, srcAddr, vecLenPerRep, quadLoopCount,
                                                                      tailLoopCount, tailElems);
    }
}

template <typename T>
__aicore__ inline void CopyIn(const GlobalTensor<T>& inputGm, const LocalTensor<T>& inputTensor, const uint16_t nBurst,
                              const uint32_t copyLen, uint32_t srcStride = 0)
{
    DataCopyPadExtParams<T> extPadParams;
    extPadParams.isPad = false;
    extPadParams.leftPadding = 0;
    extPadParams.rightPadding = 0;
    extPadParams.paddingValue = 0;

    DataCopyExtParams dataCopyExtParams;
    dataCopyExtParams.blockCount = nBurst;
    dataCopyExtParams.blockLen = copyLen * sizeof(T);
    dataCopyExtParams.srcStride = srcStride * sizeof(T);
    dataCopyExtParams.dstStride = 0;
    DataCopyPad(inputTensor, inputGm, dataCopyExtParams, extPadParams);
}

__aicore__ inline void SetDefaultBlockTiling(const SituGluGroupGradTilingData* tilingPtr, int64_t& usedCoreNums,
                                             int64_t& rowOfFormerBlock, int64_t& rowOfTailBlock,
                                             int64_t& rowLoopOfFormerBlock, int64_t& rowLoopOfTailBlock,
                                             int64_t& tailRowFactorOfFormerBlock, int64_t& tailRowFactorOfTailBlock)
{
    rowOfFormerBlock = tilingPtr->rowOfFormerBlock;
    rowOfTailBlock = tilingPtr->rowOfTailBlock;
    rowLoopOfFormerBlock = tilingPtr->rowLoopOfFormerBlock;
    rowLoopOfTailBlock = tilingPtr->rowLoopOfTailBlock;
    tailRowFactorOfFormerBlock = tilingPtr->tailRowFactorOfFormerBlock;
    tailRowFactorOfTailBlock = tilingPtr->tailRowFactorOfTailBlock;
    // Total launched blocks = rowCores * dCoreNum when the d loop was split across cores, so the
    // row-core count is GetBlockNum()/dCoreNum (dCoreNum is 1 for every non-split case).
    const int64_t dCoreNum = tilingPtr->dCoreNum > 0 ? tilingPtr->dCoreNum : 1;
    usedCoreNums = static_cast<int64_t>(GetBlockNum()) / dCoreNum;
    if (usedCoreNums <= 0) {
        usedCoreNums = GetBlockNum();
    }
}

__aicore__ inline void SetGroupIndexBlockTiling(const SituGluGroupGradTilingData* tilingPtr, int64_t realRowCount,
                                                int64_t& usedCoreNums, int64_t& rowOfFormerBlock,
                                                int64_t& rowOfTailBlock, int64_t& rowLoopOfFormerBlock,
                                                int64_t& rowLoopOfTailBlock, int64_t& tailRowFactorOfFormerBlock,
                                                int64_t& tailRowFactorOfTailBlock)
{
    if (realRowCount <= 0) {
        usedCoreNums = 0;
        return;
    }

    // Split over the row-core count actually launched, not tilingPtr->coreNum.  Host sets
    // blockDim = coreNum, but the runtime may enable fewer blocks; also, when the d loop is split
    // across cores the launched blocks are rowCores * dCoreNum, so the row split must use
    // GetBlockNum() / dCoreNum. Rows assigned to blocks that do not exist would be silently skipped.
    const int64_t dCoreNum = tilingPtr->dCoreNum > 0 ? tilingPtr->dCoreNum : 1;
    int64_t blockTotal = static_cast<int64_t>(GetBlockNum()) / dCoreNum;
    if (blockTotal <= 0) {
        blockTotal = static_cast<int64_t>(GetBlockNum());
    }
    rowOfFormerBlock = CeilDiv(realRowCount, blockTotal);
    int64_t blocksNeeded = CeilDiv(realRowCount, rowOfFormerBlock);
    usedCoreNums = blocksNeeded < blockTotal ? blocksNeeded : blockTotal;
    rowOfTailBlock = realRowCount - (usedCoreNums - 1) * rowOfFormerBlock;

    rowLoopOfFormerBlock = CeilDiv(rowOfFormerBlock, tilingPtr->rowFactor);
    rowLoopOfTailBlock = CeilDiv(rowOfTailBlock, tilingPtr->rowFactor);
    tailRowFactorOfFormerBlock = rowOfFormerBlock % tilingPtr->rowFactor == 0 ? tilingPtr->rowFactor :
                                                                                rowOfFormerBlock % tilingPtr->rowFactor;
    tailRowFactorOfTailBlock = rowOfTailBlock % tilingPtr->rowFactor == 0 ? tilingPtr->rowFactor :
                                                                            rowOfTailBlock % tilingPtr->rowFactor;
}

template <typename TBufPoolType>
__aicore__ inline void ProcessGroupIndexTiling(GM_ADDR groupIndex, const SituGluGroupGradTilingData* tilingData,
                                               TBufPoolType& tBufPool, TQue<QuePosition::VECIN, 1>& groupIndexQue,
                                               TBuf<QuePosition::VECCALC>& groupIndexSumBuf,
                                               GlobalTensor<int64_t>& groupIndexGm, LocalTensor<int64_t>& groupSumLocal,
                                               int64_t& usedCoreNums, int64_t& rowOfFormerBlock,
                                               int64_t& rowOfTailBlock, int64_t& rowLoopOfFormerBlock,
                                               int64_t& rowLoopOfTailBlock, int64_t& tailRowFactorOfFormerBlock,
                                               int64_t& tailRowFactorOfTailBlock, int64_t& validRows)
{
    // Follow the host-side presence decision: a non-null pointer with a null shape is treated as
    // absent by Tiling (no groupIndexLoop/groupIndexFactor), so the kernel must take the default
    // path instead of reading an uninitialized group sum.
    if (tilingData->hasGroupIndex == 0) {
        SetDefaultBlockTiling(tilingData, usedCoreNums, rowOfFormerBlock, rowOfTailBlock, rowLoopOfFormerBlock,
                              rowLoopOfTailBlock, tailRowFactorOfFormerBlock, tailRowFactorOfTailBlock);
        validRows = tilingData->bs;
        return;
    }
    if (groupIndex == nullptr) {
        // Tiling said group_index is present but the runtime pointer is null (inconsistent state).
        // Do not fall back to GetBlockNum(): with group_index the blockDim equals coreNum while the
        // row tiling is based on usedCoreNums, so treating all blocks as active would read/write
        // past bs. Compute nothing instead of risking an out-of-bounds access.
        usedCoreNums = 0;
        validRows = 0;
        return;
    }

    groupIndexGm.SetGlobalBuffer((__gm__ int64_t*)groupIndex);
    int64_t groupRows = 0;
    if (tilingData->groupListType == GROUP_LIST_TYPE_COUNT) {
        // count mode: group_index holds per-group row counts, so the total is their sum.
        tBufPool.InitBuffer(groupIndexQue, DOUBLE_BUFFER_NUM,
                            RoundUp<int64_t>(tilingData->groupIndexFactor) * sizeof(int64_t));
        tBufPool.InitBuffer(groupIndexSumBuf, BLOCK_SIZE);
        groupSumLocal = groupIndexSumBuf.Get<int64_t>();
        // Ascend950/960 (RegBase) provides Mutex; use it for the V->S edge instead of SetFlag/WaitFlag<V_S>.
        MutexID mutexId = AscendC::AllocMutexID();
        AscendC::Mutex::Lock<PIPE_V>(mutexId);
        for (int64_t idx = 0; idx < tilingData->groupIndexLoop; idx++) {
            int64_t curGroupIndexFactor = (idx == tilingData->groupIndexLoop - 1) ? tilingData->tailGroupIndexFactor :
                                                                                    tilingData->groupIndexFactor;
            LocalTensor<int64_t> groupIndexLocal = groupIndexQue.template AllocTensor<int64_t>();
            CopyIn(groupIndexGm[idx * tilingData->groupIndexFactor], groupIndexLocal, 1, curGroupIndexFactor);
            groupIndexQue.template EnQue(groupIndexLocal);
            groupIndexLocal = groupIndexQue.template DeQue<int64_t>();
            if (idx == 0) {
                VFProcessGroupIndex<int64_t, false>(groupSumLocal, groupIndexLocal, curGroupIndexFactor);
            } else {
                VFProcessGroupIndex<int64_t, true>(groupSumLocal, groupIndexLocal, curGroupIndexFactor);
            }
            groupIndexQue.template FreeTensor(groupIndexLocal);
        }
        AscendC::Mutex::Unlock<PIPE_V>(mutexId);
        AscendC::Mutex::Lock<PIPE_S>(mutexId);
        groupRows = groupSumLocal.GetValue(0);
        AscendC::Mutex::Unlock<PIPE_S>(mutexId);
        AscendC::ReleaseMutexID(mutexId);
        tBufPool.Reset();
    } else {
        // cumsum mode (group_list_type 0, the default): group_index holds cumulative row counts, so
        // its last element already is the total. One scalar GM read replaces the chunked VF reduce,
        // hence no UB buffer and no V->S handshake. Tiling rejects an empty group_index, so the
        // index below is never negative.
        groupRows = groupIndexGm.GetValue(static_cast<uint64_t>(tilingData->groupIndexElemNum - 1));
    }
    int64_t realBs = groupRows > tilingData->bs ? tilingData->bs : groupRows;
    // Rows the op owns an output for: [0, realBs) with group_index, [0, bs) without. Rows past it
    // are padding and are deliberately left untouched, so validRows never exceeds them.
    validRows = realBs > 0 ? realBs : 0;
    SetGroupIndexBlockTiling(tilingData, realBs, usedCoreNums, rowOfFormerBlock, rowOfTailBlock, rowLoopOfFormerBlock,
                             rowLoopOfTailBlock, tailRowFactorOfFormerBlock, tailRowFactorOfTailBlock);
}

template <typename T, AscendC::PaddingMode mode = AscendC::PaddingMode::Normal>
__aicore__ inline void CopyOut(const LocalTensor<T>& outputTensor, const GlobalTensor<T>& outputGm,
                               const uint16_t nBurst, const uint32_t copyLen, uint32_t dstStride = 0)
{
    DataCopyExtParams outCopyParams;
    outCopyParams.blockCount = nBurst;
    outCopyParams.blockLen = copyLen * sizeof(T);
    outCopyParams.srcStride = 0;
    outCopyParams.dstStride = dstStride * sizeof(T);
    DataCopyPad<T, mode>(outputGm, outputTensor, outCopyParams);
}

// Preserve the left-to-right FP32 addition order, including the initial addition to +0.
__simd_vf__ inline void VFCombineGradWeight(__ubuf__ float* dst, __ubuf__ float* partials, uint16_t count)
{
    MaskReg first = CreateMask<float, AscendC::Reg::MaskPattern::VL1>();
    RegTensor<float> sum;
    RegTensor<float> value;
    AscendC::Reg::Duplicate(sum, 0.0f, first);
    for (uint16_t d = 0; d < count; ++d) {
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(value, partials + d);
        AscendC::Reg::Add(sum, sum, value, first);
    }
    AscendC::Reg::Store(dst, sum, 1);
}

template <typename T, bool syncGradWeight>
class SituGluGroupGradKernel {
public:
    __aicore__ inline SituGluGroupGradKernel() {}

    __aicore__ inline void Init(GM_ADDR gradY, GM_ADDR x, GM_ADDR weight, GM_ADDR groupIndex, GM_ADDR gradX,
                                GM_ADDR gradWeight, GM_ADDR workspace, const SituGluGroupGradTilingData* tilingDataPtr,
                                TPipe* pipePtr)
    {
        pipe_ = pipePtr;
        tilingData_ = tilingDataPtr;

        gradYGm.SetGlobalBuffer((__gm__ T*)gradY);
        xGm.SetGlobalBuffer((__gm__ T*)x);
        gradXGm.SetGlobalBuffer((__gm__ T*)gradX);

        pipe_->InitBufPool(tBufPool, tilingData_->ubSize);
        ProcessGroupIndexTiling(groupIndex, tilingData_, tBufPool, groupIndexQue, groupIndexSumBuf, groupIndexGm,
                                groupSumLocal, usedCoreNums_, rowOfFormerBlock_, rowOfTailBlock_, rowLoopOfFormerBlock_,
                                rowLoopOfTailBlock_, tailRowFactorOfFormerBlock_, tailRowFactorOfTailBlock_,
                                validRows_);

        hasLinearBeta_ = (tilingData_->linearBeta > 0.0f);
        // activateLeft == 1: gate is the front half [0, splitD); otherwise gate is the back half.
        gateHalfOffset_ = (tilingData_->activateLeft == 1) ? 0 : tilingData_->splitD;
        upHalfOffset_ = (tilingData_->activateLeft == 1) ? tilingData_->splitD : 0;

        // Follow the Tiling decision: Tiling sets hasWeight only when the weight shape is present.
        // The kernel still guards the pointer so an inconsistent present-but-null weight can never
        // reach DataCopyPad with a null GM address.
        if (tilingData_->hasWeight != 0) {
            if (weight == nullptr || gradWeight == nullptr) {
                usedCoreNums_ = 0;
                return;
            }
            hasWeight_ = true;
            hasGradW_ = true;
            weightGm.SetGlobalBuffer((__gm__ float*)weight);
            gradWeightGm.SetGlobalBuffer((__gm__ float*)gradWeight);
            if constexpr (syncGradWeight) {
                GM_ADDR userWs = GetUserWorkspace(workspace);
                gradWeightPartialGm.SetGlobalBuffer((__gm__ float*)userWs,
                                                    static_cast<uint64_t>(tilingData_->dCoreNum * tilingData_->bs));
            }
        }

        // splitD == 1 (d == 2) makes every row a single gate/up pair. The generic row-per-column
        // path then issues 2-byte strided bursts and one-lane vectors, which is far below peak for
        // the many-row case; take the flat (contiguous DMA + row-vectorized) path instead. The row
        // range comes from the block/group tiling (realBs when group_index is present), and the
        // padded tail is never written back to GM, so group_index cases are safe here too.
        fastSplitD1_ = !syncGradWeight && (tilingData_->splitD == 1) && (tilingData_->d == 2) &&
                       ((sizeof(T) == 2) || (sizeof(T) == 4)) && (tilingData_->rowFactor > 0);
        if (fastSplitD1_) {
            // Pad to a whole number of vector regs of T (128 elements for 16-bit, 64 for fp32).
            const int64_t vecRows = static_cast<int64_t>(256 / sizeof(T));
            const int64_t paddedRows = CeilDiv(tilingData_->rowFactor, vecRows) * vecRows;
            fastPaddedRows_ = paddedRows;
            const int64_t slackElems = 256;
            tBufPool.InitBuffer(xTileQue, 1, (paddedRows * 2 + slackElems) * sizeof(T));
            tBufPool.InitBuffer(xOutQue, 1, (paddedRows * 2 + slackElems) * sizeof(T));
            tBufPool.InitBuffer(gradYQue, 1, paddedRows * sizeof(T));
            tBufPool.InitBuffer(gateBuf_, paddedRows * sizeof(T));
            tBufPool.InitBuffer(upBuf_, paddedRows * sizeof(T));
            tBufPool.InitBuffer(gradGateBuf_, paddedRows * sizeof(T));
            tBufPool.InitBuffer(gradUpBuf_, paddedRows * sizeof(T));
            if (hasWeight_) {
                gradWAccRows_ = paddedRows;
                tBufPool.InitBuffer(weightQue, 1, paddedRows * sizeof(float));
                tBufPool.InitBuffer(gradWAccQue, 1, paddedRows * sizeof(float));
            }
            return;
        }

        // Flat splitD == 2 (d == 4) weighted fast path (bit-identical to the per-row path).
        fastSplitD2_ = !syncGradWeight && hasGradW_ && (tilingData_->splitD == 2) && (tilingData_->d == 4) &&
                       (tilingData_->rowFactor > 0);
        if (fastSplitD2_) {
            constexpr int64_t P = SPLITD2_CHUNK_ROWS;
            constexpr int64_t slack = 256;
            const int64_t cp = P + slack;
            tBufPool.InitBuffer(xTileD2Que, 1, (4 * P + slack) * sizeof(T));
            tBufPool.InitBuffer(outD2Que, 1, (4 * P + slack) * sizeof(T));
            tBufPool.InitBuffer(gyD2Que, 1, (2 * P + slack) * sizeof(T));
            tBufPool.InitBuffer(wD2Que, 1, cp * sizeof(float));
            tBufPool.InitBuffer(gwD2Que, 1, cp * sizeof(float));
            tBufPool.InitBuffer(d2EBuf_, (2 * P + slack) * sizeof(T));
            tBufPool.InitBuffer(d2OBuf_, (2 * P + slack) * sizeof(T));
            tBufPool.InitBuffer(d2C0Buf_, cp * sizeof(T));
            tBufPool.InitBuffer(d2C1Buf_, cp * sizeof(T));
            tBufPool.InitBuffer(d2C2Buf_, cp * sizeof(T));
            tBufPool.InitBuffer(d2C3Buf_, cp * sizeof(T));
            tBufPool.InitBuffer(d2Gy0Buf_, cp * sizeof(T));
            tBufPool.InitBuffer(d2Gy1Buf_, cp * sizeof(T));
            tBufPool.InitBuffer(d2Gg0Buf_, cp * sizeof(T));
            tBufPool.InitBuffer(d2Gg1Buf_, cp * sizeof(T));
            tBufPool.InitBuffer(d2Gu0Buf_, cp * sizeof(T));
            tBufPool.InitBuffer(d2Gu1Buf_, cp * sizeof(T));
            return;
        }

        if (tilingData_->hasWeight != 0) {
            tBufPool.InitBuffer(weightQue, DOUBLE_BUFFER_NUM, RoundUp<float>(tilingData_->rowFactor) * sizeof(float));
            // grad_weight accumulator (one float per row of the tile). A queued VECOUT tensor keeps
            // the MTE3 copy-out ordered against the vector writes; d == 0 reuses it as the zero
            // source, and Tiling pins rowFactor/dFactor to 1 there so the UB budget is unchanged.
            int64_t gradWAccRows = RoundUp<float>(tilingData_->rowFactor);
            if (tilingData_->splitD == 0 && validRows_ > 0) {
                // d == 0: grad_weight is all zeros over validRows rows. Fill in as few, large chunks as
                // the UB budget allows (gradWAccQue is chunk * 2 * float) instead of the old 1024-float
                // cap, which degenerated to per-1024-element pipeline churn on large row counts.
                int64_t zeroFillCap = static_cast<int64_t>(tilingData_->ubSize) / (2 * sizeof(float));
                zeroFillCap -= 128; // headroom so chunk * 2 * float still fits ubSize
                if (zeroFillCap < GRADW_ZERO_FILL_ROWS) {
                    zeroFillCap = GRADW_ZERO_FILL_ROWS;
                }
                const int64_t zeroFillRows = validRows_ < zeroFillCap ? validRows_ : zeroFillCap;
                gradWZeroChunkRows_ = RoundUp<float>(zeroFillRows);
                gradWAccRows = gradWZeroChunkRows_;
            }
            gradWAccRows_ = gradWAccRows;
            tBufPool.InitBuffer(gradWAccQue, 1, gradWAccRows * 2 * sizeof(float));
        }

        const int64_t tileBufElems = tilingData_->rowFactor * RoundUp<T>(tilingData_->dFactor);
        tBufPool.InitBuffer(gradYQue, DOUBLE_BUFFER_NUM, tileBufElems * sizeof(T));
        tBufPool.InitBuffer(gateQue, DOUBLE_BUFFER_NUM, tileBufElems * sizeof(T));
        tBufPool.InitBuffer(upQue, DOUBLE_BUFFER_NUM, tileBufElems * sizeof(T));
        tBufPool.InitBuffer(gradGateQue, DOUBLE_BUFFER_NUM, tileBufElems * sizeof(T));
        tBufPool.InitBuffer(gradUpQue, DOUBLE_BUFFER_NUM, tileBufElems * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        if constexpr (!syncGradWeight) {
            if (fastSplitD1_) {
                ProcessFastSplitD1();
                return;
            }
            if (fastSplitD2_) {
                ProcessFastSplitD2();
                return;
            }
            if (tilingData_->bs == 0 || tilingData_->splitD == 0) {
                // Empty input (zero row count or zero cut-dim extent): nothing to compute. grad_weight is
                // still owed zeros when d == 0 leaves rows behind (bs == 0 makes it empty as well).
                ZeroFillGradWeight();
                return;
            }
        }
        // Block mapping: total blocks = rowCores * dCoreNum (dCoreNum == 1 unless the d loop was
        // split). row = blockIdx / dCoreNum, d-chunk slice = blockIdx % dCoreNum.
        int64_t dCoreNum = tilingData_->dCoreNum > 0 ? tilingData_->dCoreNum : 1;
        int64_t curBlockIdx = static_cast<int64_t>(GetBlockIdx()) / dCoreNum;
        int64_t dCoreIdx = static_cast<int64_t>(GetBlockIdx()) % dCoreNum;
        int64_t dLoopPerCore = tilingData_->dLoopPerCore > 0 ? tilingData_->dLoopPerCore : tilingData_->dLoop;
        int64_t dLoopStart = dCoreIdx * dLoopPerCore;
        int64_t dLoopEnd = dLoopStart + dLoopPerCore;
        if (dLoopEnd > tilingData_->dLoop) {
            dLoopEnd = tilingData_->dLoop;
        }
        if (curBlockIdx < usedCoreNums_ && dLoopStart < dLoopEnd) {
            ProcessRows(curBlockIdx, dCoreIdx, dLoopStart, dLoopEnd);
        }

        if constexpr (syncGradWeight) {
            // All launched blocks participate, including idle rows and empty trailing d slices.
            AscendC::SyncAll();
            if (curBlockIdx < usedCoreNums_ && dCoreIdx == 0) {
                // Nonempty slices form a prefix. Never read the unused workspace slots.
                CombineGradWeightPartials(curBlockIdx, CeilDiv(tilingData_->dLoop, dLoopPerCore));
            }
        }
    }

    __aicore__ inline void ProcessRows(int64_t curBlockIdx, int64_t dCoreIdx, int64_t dLoopStart, int64_t dLoopEnd)
    {
        int64_t rowOuterLoop = (curBlockIdx == usedCoreNums_ - 1) ? rowLoopOfTailBlock_ : rowLoopOfFormerBlock_;
        int64_t tailRowFactor = (curBlockIdx == usedCoreNums_ - 1) ? tailRowFactorOfTailBlock_ :
                                                                     tailRowFactorOfFormerBlock_;
        int64_t rowGmBase = curBlockIdx * rowOfFormerBlock_;
        // x / grad_x are d wide per row; grad_y is splitD wide per row.
        int64_t xGmBaseOffset = rowGmBase * tilingData_->d;
        int64_t gradYGmBaseOffset = rowGmBase * tilingData_->splitD;
        int64_t weightGmBaseOffset = rowGmBase;
        for (int64_t rowOuterIdx = 0; rowOuterIdx < rowOuterLoop; rowOuterIdx++) {
            int64_t curRowFactor = (rowOuterIdx == rowOuterLoop - 1) ? tailRowFactor : tilingData_->rowFactor;
            int64_t rowBase = rowOuterIdx * tilingData_->rowFactor;
            if (hasWeight_) {
                weightLocal = weightQue.template AllocTensor<float>();
                CopyIn(weightGm[weightGmBaseOffset + rowBase], weightLocal, 1, curRowFactor);
                weightQue.template EnQue(weightLocal);
                weightLocal = weightQue.template DeQue<float>();
            }
            if (hasGradW_) {
                // The accumulator is allocated once per tile so the d-chunk loop can accumulate into it;
                // AllocTensor waits for the previous tile's grad_weight copy-out to release the buffer.
                gradWAccLocal = gradWAccQue.template AllocTensor<float>();
            }

            for (int64_t dLoopIdx = dLoopStart; dLoopIdx < dLoopEnd; dLoopIdx++) {
                int64_t curDFactor = (dLoopIdx == tilingData_->dLoop - 1) ? tilingData_->tailDFactor :
                                                                            tilingData_->dFactor;
                int64_t dColOffset = dLoopIdx * tilingData_->dFactor;
                int64_t xRowOffset = rowBase * tilingData_->d + dColOffset;
                int64_t gradYRowOffset = rowBase * tilingData_->splitD + dColOffset;

                gradYLocal = gradYQue.template AllocTensor<T>();
                CopyIn(gradYGm[gradYGmBaseOffset + gradYRowOffset], gradYLocal, curRowFactor, curDFactor,
                       tilingData_->splitD - curDFactor);
                gradYQue.template EnQue(gradYLocal);
                gradYLocal = gradYQue.template DeQue<T>();

                gateLocal = gateQue.template AllocTensor<T>();
                CopyIn(xGm[xGmBaseOffset + xRowOffset + gateHalfOffset_], gateLocal, curRowFactor, curDFactor,
                       tilingData_->d - curDFactor);
                gateQue.template EnQue(gateLocal);
                gateLocal = gateQue.template DeQue<T>();

                upLocal = upQue.template AllocTensor<T>();
                CopyIn(xGm[xGmBaseOffset + xRowOffset + upHalfOffset_], upLocal, curRowFactor, curDFactor,
                       tilingData_->d - curDFactor);
                upQue.template EnQue(upLocal);
                upLocal = upQue.template DeQue<T>();

                gradGateLocal = gradGateQue.template AllocTensor<T>();
                gradUpLocal = gradUpQue.template AllocTensor<T>();

                ComputeVf(gradGateLocal, gradUpLocal, gradYLocal, gateLocal, upLocal, weightLocal, gradWAccLocal,
                          curRowFactor, curDFactor, dLoopIdx == dLoopStart);

                gradYQue.template FreeTensor(gradYLocal);
                gateQue.template FreeTensor(gateLocal);
                upQue.template FreeTensor(upLocal);

                gradGateQue.template EnQue(gradGateLocal);
                gradGateLocal = gradGateQue.template DeQue<T>();
                CopyOut(gradGateLocal, gradXGm[xGmBaseOffset + xRowOffset + gateHalfOffset_], curRowFactor, curDFactor,
                        tilingData_->d - curDFactor);
                gradGateQue.template FreeTensor(gradGateLocal);

                gradUpQue.template EnQue(gradUpLocal);
                gradUpLocal = gradUpQue.template DeQue<T>();
                CopyOut(gradUpLocal, gradXGm[xGmBaseOffset + xRowOffset + upHalfOffset_], curRowFactor, curDFactor,
                        tilingData_->d - curDFactor);
                gradUpQue.template FreeTensor(gradUpLocal);
            }

            if (hasGradW_) {
                gradWAccQue.template EnQue(gradWAccLocal);
                gradWAccLocal = gradWAccQue.template DeQue<float>();
                if constexpr (syncGradWeight) {
                    // Weighted d-split assigns exactly one row to each row-core.
                    CopyOut(gradWAccLocal, gradWeightPartialGm[curBlockIdx * tilingData_->dCoreNum + dCoreIdx], 1, 1);
                } else {
                    CopyOut(gradWAccLocal, gradWeightGm[weightGmBaseOffset + rowBase], 1, curRowFactor);
                }
                gradWAccQue.template FreeTensor(gradWAccLocal);
            }
            if (hasWeight_) {
                weightQue.template FreeTensor(weightLocal);
            }
        }
    }

    // Flat splitD == 2 (d == 4) driver: contiguous load -> 2-level deinterleave -> per-column
    // row-vectorized compute -> 2-level interleave -> contiguous store. Bit-identical to the
    // per-row weighted path (grad_weight = integrand[pos0] + integrand[pos1], exact 2-term sum).
    __aicore__ inline void ProcessFastSplitD2()
    {
        if (tilingData_->bs == 0 || tilingData_->splitD == 0) {
            ZeroFillGradWeight();
            return;
        }
        if (GetBlockIdx() >= usedCoreNums_) {
            return;
        }
        int64_t curBlockIdx = GetBlockIdx();
        int64_t rowsThisCore = (curBlockIdx == usedCoreNums_ - 1) ? rowOfTailBlock_ : rowOfFormerBlock_;
        int64_t rowGmBase = curBlockIdx * rowOfFormerBlock_;
        for (int64_t r = 0; r < rowsThisCore; r += SPLITD2_CHUNK_ROWS) {
            int64_t curRows = rowsThisCore - r;
            if (curRows > SPLITD2_CHUNK_ROWS) {
                curRows = SPLITD2_CHUNK_ROWS;
            }
            if (curRows <= 0) {
                continue;
            }
            ProcessFastTileD2(rowGmBase + r, curRows);
        }
    }

    __aicore__ inline void ProcessFastTileD2(int64_t rowBase, int64_t curRows)
    {
        constexpr uint32_t vlT = 256 / sizeof(T);
        int64_t paddedRows = CeilDiv(curRows, static_cast<int64_t>(vlT)) * static_cast<int64_t>(vlT);
        uint32_t P = static_cast<uint32_t>(paddedRows);
        int64_t xGmOff = rowBase * tilingData_->d; // d == 4
        int64_t gyGmOff = rowBase * tilingData_->splitD;

        LocalTensor<T> xTile = xTileD2Que.template AllocTensor<T>();
        CopyIn(xGm[xGmOff], xTile, 1, static_cast<uint32_t>(curRows * 4));
        xTileD2Que.template EnQue(xTile);
        xTile = xTileD2Que.template DeQue<T>();

        LocalTensor<T> gyTile = gyD2Que.template AllocTensor<T>();
        CopyIn(gradYGm[gyGmOff], gyTile, 1, static_cast<uint32_t>(curRows * 2));
        gyD2Que.template EnQue(gyTile);
        gyTile = gyD2Que.template DeQue<T>();

        LocalTensor<float> wTile = wD2Que.template AllocTensor<float>();
        CopyIn(weightGm[rowBase], wTile, 1, static_cast<uint32_t>(curRows));
        wD2Que.template EnQue(wTile);
        wTile = wD2Que.template DeQue<float>();

        LocalTensor<T> eL = d2EBuf_.Get<T>();
        LocalTensor<T> oL = d2OBuf_.Get<T>();
        LocalTensor<T> c0 = d2C0Buf_.Get<T>();
        LocalTensor<T> c1 = d2C1Buf_.Get<T>();
        LocalTensor<T> c2 = d2C2Buf_.Get<T>();
        LocalTensor<T> c3 = d2C3Buf_.Get<T>();
        LocalTensor<T> gy0 = d2Gy0Buf_.Get<T>();
        LocalTensor<T> gy1 = d2Gy1Buf_.Get<T>();
        LocalTensor<T> gg0 = d2Gg0Buf_.Get<T>();
        LocalTensor<T> gg1 = d2Gg1Buf_.Get<T>();
        LocalTensor<T> gu0 = d2Gu0Buf_.Get<T>();
        LocalTensor<T> gu1 = d2Gu1Buf_.Get<T>();

        // x (4P) --level1--> E1,O1 (2P each) --level2--> c0,c2 (from E1) and c1,c3 (from O1).
        VFRawDintlv<T>(eL, oL, xTile, (4 * P) / (2 * vlT));
        xTileD2Que.template FreeTensor(xTile);
        VFRawDintlv<T>(c0, c2, eL, (2 * P) / (2 * vlT));
        VFRawDintlv<T>(c1, c3, oL, (2 * P) / (2 * vlT));
        // grad_y (2P) --> gy0, gy1.
        VFRawDintlv<T>(gy0, gy1, gyTile, (2 * P) / (2 * vlT));
        gyD2Que.template FreeTensor(gyTile);

        LocalTensor<float> gwTile = gwD2Que.template AllocTensor<float>();
        VFSituGradSplitD2Compute<T>(
            (__ubuf__ T*)gg0.GetPhyAddr(), (__ubuf__ T*)gu0.GetPhyAddr(), (__ubuf__ T*)gg1.GetPhyAddr(),
            (__ubuf__ T*)gu1.GetPhyAddr(), (__ubuf__ T*)gy0.GetPhyAddr(), (__ubuf__ T*)gy1.GetPhyAddr(),
            (__ubuf__ T*)c0.GetPhyAddr(), (__ubuf__ T*)c1.GetPhyAddr(), (__ubuf__ T*)c2.GetPhyAddr(),
            (__ubuf__ T*)c3.GetPhyAddr(), (__ubuf__ float*)wTile.GetPhyAddr(), (__ubuf__ float*)gwTile.GetPhyAddr(), P,
            tilingData_->beta, tilingData_->linearBeta, hasLinearBeta_, tilingData_->activateLeft == 1);
        wD2Que.template FreeTensor(wTile);

        // grad_x: E'=INTLV(firstA,secondA); O'=INTLV(firstB,secondB); out=INTLV(E',O').
        // activate_left: first half=gate (gg), second half=up (gu); x col0..3 = [gate0,gate1,up0,up1].
        LocalTensor<T> outTile = outD2Que.template AllocTensor<T>();
        if (tilingData_->activateLeft == 1) {
            VFRawIntlv<T>(eL, gg0, gu0, P / vlT);
            VFRawIntlv<T>(oL, gg1, gu1, P / vlT);
        } else {
            VFRawIntlv<T>(eL, gu0, gg0, P / vlT);
            VFRawIntlv<T>(oL, gu1, gg1, P / vlT);
        }
        VFRawIntlv<T>(outTile, eL, oL, (2 * P) / vlT);

        outD2Que.template EnQue(outTile);
        outTile = outD2Que.template DeQue<T>();
        CopyOut(outTile, gradXGm[xGmOff], 1, static_cast<uint32_t>(curRows * 4));
        outD2Que.template FreeTensor(outTile);

        gwD2Que.template EnQue(gwTile);
        gwTile = gwD2Que.template DeQue<float>();
        CopyOut(gwTile, gradWeightGm[rowBase], 1, static_cast<uint32_t>(curRows));
        gwD2Que.template FreeTensor(gwTile);
    }

    // Flat splitD == 1 (d == 2) driver: same per-core row split as Process(), but each tile is one
    // contiguous load -> deinterleave -> row-vectorized compute -> interleave -> contiguous store.
    __aicore__ inline void ProcessFastSplitD1()
    {
        if (tilingData_->bs == 0 || tilingData_->splitD == 0) {
            ZeroFillGradWeight();
            return;
        }
        if (GetBlockIdx() >= usedCoreNums_) {
            return;
        }
        int64_t curBlockIdx = GetBlockIdx();
        int64_t rowOuterLoop = (curBlockIdx == usedCoreNums_ - 1) ? rowLoopOfTailBlock_ : rowLoopOfFormerBlock_;
        int64_t tailRowFactor = (curBlockIdx == usedCoreNums_ - 1) ? tailRowFactorOfTailBlock_ :
                                                                     tailRowFactorOfFormerBlock_;
        int64_t rowGmBase = curBlockIdx * rowOfFormerBlock_;
        for (int64_t rowOuterIdx = 0; rowOuterIdx < rowOuterLoop; rowOuterIdx++) {
            int64_t curRows = (rowOuterIdx == rowOuterLoop - 1) ? tailRowFactor : tilingData_->rowFactor;
            if (curRows <= 0) {
                continue;
            }
            int64_t rowBase = rowGmBase + rowOuterIdx * tilingData_->rowFactor;
            ProcessFastTile(rowBase, curRows);
        }
    }

    __aicore__ inline void ProcessFastTile(int64_t rowBase, int64_t curRows)
    {
        const int64_t vecRows = static_cast<int64_t>(256 / sizeof(T));
        int64_t paddedRows = CeilDiv(curRows, vecRows) * vecRows;
        uint32_t numGroups = static_cast<uint32_t>(paddedRows / vecRows);
        int64_t xGmOff = rowBase * tilingData_->d;

        LocalTensor<T> xTile = xTileQue.template AllocTensor<T>();
        CopyIn(xGm[xGmOff], xTile, 1, static_cast<uint32_t>(curRows * 2));
        xTileQue.template EnQue(xTile);
        xTile = xTileQue.template DeQue<T>();

        LocalTensor<T> gateLocal = gateBuf_.Get<T>();
        LocalTensor<T> upLocal = upBuf_.Get<T>();
        VFDeinterleaveGlu<T>(gateLocal, upLocal, xTile, numGroups, tilingData_->activateLeft == 1);
        xTileQue.template FreeTensor(xTile);

        LocalTensor<T> gradYLocal = gradYQue.template AllocTensor<T>();
        CopyIn(gradYGm[rowBase], gradYLocal, 1, static_cast<uint32_t>(curRows));
        gradYQue.template EnQue(gradYLocal);
        gradYLocal = gradYQue.template DeQue<T>();

        LocalTensor<float> weightLocal;
        if (hasWeight_) {
            weightLocal = weightQue.template AllocTensor<float>();
            CopyIn(weightGm[rowBase], weightLocal, 1, static_cast<uint32_t>(curRows));
            weightQue.template EnQue(weightLocal);
            weightLocal = weightQue.template DeQue<float>();
        }

        LocalTensor<T> gradGateLocal = gradGateBuf_.Get<T>();
        LocalTensor<T> gradUpLocal = gradUpBuf_.Get<T>();
        LocalTensor<float> gradWLocal;
        if (hasWeight_) {
            gradWLocal = gradWAccQue.template AllocTensor<float>();
        }
        int32_t maskBit = (hasLinearBeta_ ? MASK_HAS_LINEAR_BETA : 0) | (hasWeight_ ? MASK_HAS_WEIGHT : 0);
        VFSituGradFlat<T>(gradGateLocal, gradUpLocal, gradYLocal, gateLocal, upLocal, weightLocal, gradWLocal,
                          static_cast<uint32_t>(paddedRows), tilingData_->beta, tilingData_->linearBeta, maskBit);
        gradYQue.template FreeTensor(gradYLocal);
        if (hasWeight_) {
            weightQue.template FreeTensor(weightLocal);
        }

        LocalTensor<T> xOut = xOutQue.template AllocTensor<T>();
        VFInterleaveGlu<T>(xOut, gradGateLocal, gradUpLocal, numGroups, tilingData_->activateLeft == 1);
        xOutQue.template EnQue(xOut);
        xOut = xOutQue.template DeQue<T>();
        CopyOut(xOut, gradXGm[xGmOff], 1, static_cast<uint32_t>(curRows * 2));
        xOutQue.template FreeTensor(xOut);

        if (hasWeight_) {
            gradWAccQue.template EnQue(gradWLocal);
            gradWLocal = gradWAccQue.template DeQue<float>();
            CopyOut(gradWLocal, gradWeightGm[rowBase], 1, static_cast<uint32_t>(curRows));
            gradWAccQue.template FreeTensor(gradWLocal);
        }
    }

    __aicore__ inline void CombineGradWeightPartials(int64_t row, int64_t count)
    {
        // ProcessRows has released the grad_y buffers. Tiling guarantees one tile fits the entire row of partials.
        LocalTensor<float> partials = gradYQue.template AllocTensor<float>();
        CopyIn(gradWeightPartialGm[row * tilingData_->dCoreNum], partials, 1, static_cast<uint32_t>(count));
        gradYQue.template EnQue(partials);
        partials = gradYQue.template DeQue<float>();
        gradWAccLocal = gradWAccQue.template AllocTensor<float>();
        AscendC::VF_CALL<VFCombineGradWeight>((__ubuf__ float*)gradWAccLocal.GetPhyAddr(),
                                              (__ubuf__ float*)partials.GetPhyAddr(), static_cast<uint16_t>(count));
        gradYQue.template FreeTensor(partials);
        gradWAccQue.template EnQue(gradWAccLocal);
        gradWAccLocal = gradWAccQue.template DeQue<float>();
        CopyOut(gradWAccLocal, gradWeightGm[row], 1, 1);
        gradWAccQue.template FreeTensor(gradWAccLocal);
    }

    // d == 0 makes grad_weight[n] = sum over an empty cut dim, i.e. 0, for every valid row. The main
    // loop cannot produce it (there is no data to load), so the zeros are written here. The rows are
    // partitioned over the blocks actually launched instead of reusing the row tiling, which Tiling
    // degenerates to 0 for the empty case.
    __aicore__ inline void ZeroFillGradWeight()
    {
        if (gradWZeroChunkRows_ == 0) {
            return;
        }
        const int64_t rowsPerBlock = CeilDiv(validRows_, static_cast<int64_t>(GetBlockNum()));
        const int64_t rowBegin = static_cast<int64_t>(GetBlockIdx()) * rowsPerBlock;
        if (rowBegin >= validRows_) {
            return;
        }
        const int64_t blockRowEnd = rowBegin + rowsPerBlock;
        const int64_t rowLimit = blockRowEnd < validRows_ ? blockRowEnd : validRows_;
        for (int64_t rowBase = rowBegin; rowBase < rowLimit; rowBase += gradWZeroChunkRows_) {
            const int64_t rowsLeft = rowLimit - rowBase;
            const int64_t curRows = rowsLeft < gradWZeroChunkRows_ ? rowsLeft : gradWZeroChunkRows_;
            gradWAccLocal = gradWAccQue.template AllocTensor<float>();
            Duplicate(gradWAccLocal, 0.0f, static_cast<int32_t>(curRows));
            gradWAccQue.template EnQue(gradWAccLocal);
            gradWAccLocal = gradWAccQue.template DeQue<float>();
            CopyOut(gradWAccLocal, gradWeightGm[rowBase], 1, static_cast<uint32_t>(curRows));
            gradWAccQue.template FreeTensor(gradWAccLocal);
        }
    }

    __aicore__ inline void ComputeVf(const LocalTensor<T>& gradGateLocal, const LocalTensor<T>& gradUpLocal,
                                     const LocalTensor<T>& gradYLocal, const LocalTensor<T>& gateLocal,
                                     const LocalTensor<T>& upLocal, const LocalTensor<float>& weightLocal,
                                     const LocalTensor<float>& gradWAccLocal, int64_t curRowFactor, int64_t curDFactor,
                                     bool firstChunk)
    {
        int32_t maskBit = (hasLinearBeta_ ? MASK_HAS_LINEAR_BETA : 0) | (hasWeight_ ? MASK_HAS_WEIGHT : 0);
        SituGluGroupGradDispatcher<T>(gradGateLocal, gradUpLocal, gradYLocal, gateLocal, upLocal, weightLocal,
                                      gradWAccLocal, gradWAccRows_, static_cast<uint16_t>(curRowFactor),
                                      static_cast<uint32_t>(curDFactor), firstChunk, tilingData_->beta,
                                      tilingData_->linearBeta, maskBit);
    }

private:
    TPipe* pipe_;
    const SituGluGroupGradTilingData* tilingData_;
    GlobalTensor<T> gradYGm;
    GlobalTensor<T> xGm;
    GlobalTensor<T> gradXGm;
    GlobalTensor<float> weightGm;
    GlobalTensor<float> gradWeightGm;
    GlobalTensor<float> gradWeightPartialGm;
    GlobalTensor<int64_t> groupIndexGm;

    TQue<QuePosition::VECIN, 1> gradYQue;
    TQue<QuePosition::VECIN, 1> gateQue;
    TQue<QuePosition::VECIN, 1> upQue;
    TQue<QuePosition::VECOUT, 1> gradGateQue;
    TQue<QuePosition::VECOUT, 1> gradUpQue;
    TQue<QuePosition::VECIN, 1> weightQue;

    // Flat splitD == 1 fast path buffers (in/out go through queues to get the MTE<->V sync;
    // gate/up/gradGate/gradUp are pure vector intermediates, so plain VECCALC TBufs suffice).
    TQue<QuePosition::VECIN, 1> xTileQue;
    TQue<QuePosition::VECOUT, 1> xOutQue;
    TBuf<QuePosition::VECCALC> gateBuf_;
    TBuf<QuePosition::VECCALC> upBuf_;
    TBuf<QuePosition::VECCALC> gradGateBuf_;
    TBuf<QuePosition::VECCALC> gradUpBuf_;

    // Flat splitD == 2 (d == 4) fast path buffers (sized for SPLITD2_CHUNK_ROWS rows).
    TQue<QuePosition::VECIN, 1> xTileD2Que;
    TQue<QuePosition::VECOUT, 1> outD2Que;
    TQue<QuePosition::VECIN, 1> gyD2Que;
    TQue<QuePosition::VECIN, 1> wD2Que;
    TQue<QuePosition::VECOUT, 1> gwD2Que;
    TBuf<QuePosition::VECCALC> d2EBuf_;
    TBuf<QuePosition::VECCALC> d2OBuf_;
    TBuf<QuePosition::VECCALC> d2C0Buf_;
    TBuf<QuePosition::VECCALC> d2C1Buf_;
    TBuf<QuePosition::VECCALC> d2C2Buf_;
    TBuf<QuePosition::VECCALC> d2C3Buf_;
    TBuf<QuePosition::VECCALC> d2Gy0Buf_;
    TBuf<QuePosition::VECCALC> d2Gy1Buf_;
    TBuf<QuePosition::VECCALC> d2Gg0Buf_;
    TBuf<QuePosition::VECCALC> d2Gg1Buf_;
    TBuf<QuePosition::VECCALC> d2Gu0Buf_;
    TBuf<QuePosition::VECCALC> d2Gu1Buf_;

    TQue<QuePosition::VECIN, 1> groupIndexQue;
    TBuf<QuePosition::VECCALC> groupIndexSumBuf;
    TQue<QuePosition::VECOUT, 1> gradWAccQue;
    TBufPool<QuePosition::VECCALC, TBUF_POOL_DEPTH> tBufPool;

    LocalTensor<T> gradYLocal;
    LocalTensor<T> gateLocal;
    LocalTensor<T> upLocal;
    LocalTensor<T> gradGateLocal;
    LocalTensor<T> gradUpLocal;
    LocalTensor<float> weightLocal;
    LocalTensor<float> gradWAccLocal;

    LocalTensor<int64_t> groupSumLocal;

    bool hasWeight_ = false;
    bool hasGradW_ = false;
    bool hasLinearBeta_ = false;
    bool fastSplitD1_ = false;
    bool fastSplitD2_ = false;
    int64_t fastPaddedRows_ = 0;
    int64_t gateHalfOffset_ = 0;
    int64_t upHalfOffset_ = 0;

    int64_t tailRowFactorOfTailBlock_ = 0;
    int64_t tailRowFactorOfFormerBlock_ = 0;
    int64_t rowLoopOfTailBlock_ = 0;
    int64_t rowLoopOfFormerBlock_ = 0;
    int64_t usedCoreNums_ = 0;
    int64_t rowOfFormerBlock_ = 0;
    int64_t rowOfTailBlock_ = 0;
    // Rows grad_weight owes a value for: bs, or realBs = min(groupRows, bs) when group_index is present.
    int64_t validRows_ = 0;
    // Zero-fill chunk rows for the d == 0 early exit; 0 when no zeros are owed.
    int64_t gradWZeroChunkRows_ = 0;
    // Rows in the grad_weight accumulator (+ its compensation half) allocated per tile.
    int64_t gradWAccRows_ = 0;
};

} // namespace SituGluGroupGradOp

#endif // SITU_GLU_GROUP_GRAD_KERNEL_H
