/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// =============================================================================
// bn3d_training_update_grad_package/op_kernel/arch35/bn3d_training_update_grad_base_kernel.h
// =============================================================================
//
// Ascend C kernel implementation for BN3DTrainingUpdateGrad on arch35 (Ascend950).
// Reduction (binary-cache-tree) + Broadcast (mean NDDMA / inv_std UB broadcast) paradigm.
//
//   This header carries the shared kernel utilities (namespace-level constants,
//   Bn3d* arithmetic helpers, __simd_vf__ VF kernels) plus the base kernel
//   BN3DTrainingUpdateGradBaseKernel (tilingKey 0). The group / empty variants
//   live in bn3d_training_update_grad_group_kernel.h /
//   bn3d_training_update_grad_empty_kernel.h and reuse these utilities.
//
//   Math (per golden.py):
//     rstd_c      = 1 / sqrt(batch_variance_c + epsilon)          (per channel C=A axis)
//     x_norm      = (x - batch_mean) * rstd                       (broadcast mean/rstd over R)
//     diff_scale  = sum_over_R( grads * x_norm )                  (keep C)
//     diff_offset = sum_over_R( grads )                           (keep C)
//
//   tuple-reduce: two serial passes over the same UB-split / binary-cache-tree:
//     processIdx 0 (p_offset): preOut = cast(grads)          -> Sum_R -> diff_offset
//     processIdx 1 (p_scale) : preOut = cast(grads) * x_norm -> Sum_R -> diff_scale
//       lanes whose x_norm overflows fp32 (|x_norm| > FLT_MAX, while g * x_norm is finite in
//       exact arithmetic) are re-evaluated as (cast(grads) * rstd) * (cast(x) - batch_mean).
//
//   Structurally adapted from the reduction binary-base reference kernel
//   (euclidean_norm_base.h): TBuf + Mutex Lock/Unlock segment sync, ReduceSum(AR/RA),
//   DataCopyPad+Loop transpose CopyIn, NDDMA broadcast, __simd_vf__ + asc_vf_call VF.
//
//   NOTE (epsilon): 「eps 由 host 透传」, the attr epsilon is
//   read on host (GetFloat(0), nullptr→default 0.0001) into TilingData.epsilon and the
//   kernel consumes td_->epsilon per case for rstd=1/sqrt(batch_variance+epsilon).
// =============================================================================

#ifndef BN3D_TRAINING_UPDATE_GRAD_BASE_KERNEL_H_
#define BN3D_TRAINING_UPDATE_GRAD_BASE_KERNEL_H_

#include "kernel_operator.h"
#include "adv_api/reduce/reduce.h"
#include "bn3d_training_update_grad_tiling_struct.h"
#include "bn3d_training_update_grad_struct.h"

using namespace AscendC;

// ---------------------------------------------------------------------------
// Namespace-level constants / helpers (Ascend950 fixed platform params).
// ---------------------------------------------------------------------------
constexpr uint32_t kVlBytes = 256;                     // vector register width (bytes)
constexpr uint32_t kRepF32 = kVlBytes / sizeof(float); // 64 fp32 lanes / repeat
constexpr uint16_t kRepF32U16 = static_cast<uint16_t>(kRepF32);
constexpr uint32_t kUbBlockBytes = 32;                          // UB block granularity (bytes)
constexpr uint32_t kUbBlockF32 = kUbBlockBytes / sizeof(float); // 8
constexpr int32_t kAxisInterval = 2;                            // even idx=A, odd idx=R
constexpr size_t kBytesPerB16 = 2;
constexpr size_t kReduceShapeDim = 2;
constexpr float kPadClearValue = 0.0f; // sum reducer pad value

__aicore__ inline int64_t Bn3dCeilDiv(int64_t a, int64_t b) { return (b == 0) ? 0 : (a + b - 1) / b; }
__aicore__ inline int64_t Bn3dCeilAlign(int64_t v, int64_t f) { return (f == 0) ? v : Bn3dCeilDiv(v, f) * f; }

// Binary-cache-tree helpers (loop form).
__aicore__ inline int64_t Bn3dFindNearestPower2(int64_t v)
{
    if (v == 0)
        return 0;
    if (v <= 2)
        return 1;
    int64_t p = 1;
    // cap p at 2^62: (p << 1) would leave the int64 range once v > 2^62; the
    // loop then stops at 2^62, the largest power-of-2 strictly less than such v.
    while (p < (INT64_MAX >> 1) && (p << 1) < v)
        p <<= 1; // largest power-of-2 strictly less than v
    return p;
}
__aicore__ inline uint16_t Bn3dGetCacheID(int64_t idx)
{
    int64_t x = idx ^ (idx + 1); // trailing run of 1s -> 0..011..1
    int32_t c = 0;
    while (x) {
        c += static_cast<int32_t>(x & 1);
        x >>= 1;
    }
    return static_cast<uint16_t>(c - 1);
}
__aicore__ inline int64_t Bn3dCalLog2(int64_t v)
{
    int64_t l = 0;
    while ((static_cast<int64_t>(1) << (l + 1)) <= v)
        ++l;
    return l;
}

// b16 -> fp32 widen / fp32 -> b16 narrow cast traits.
constexpr AscendC::Reg::CastTrait kCastTraitToFp32{AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
                                                   AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_NONE};

template <typename T>
__aicore__ inline constexpr bool Bn3dNeedCast()
{
    return !std::is_same_v<T, float>;
}

// ===========================================================================
// __simd_vf__ VF impls (C-style free functions; no class members, no runtime if).
// ===========================================================================

// p_offset PreElewise: g_f32 = cast(grads) -> preOut (flat).
template <typename DType>
__simd_vf__ inline void Bn3dCastGradsVfImpl(__ubuf__ DType* src, __ubuf__ float* dst, uint32_t totalElems,
                                            uint16_t repeatTime)
{
    AscendC::Reg::RegTensor<float> f32Reg;
    AscendC::Reg::MaskReg mask;
    uint32_t remaining = totalElems;
    for (uint16_t i = 0; i < repeatTime; ++i) {
        int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        if constexpr (Bn3dNeedCast<DType>()) {
            AscendC::Reg::RegTensor<DType> bReg;
            AscendC::Reg::LoadAlign<DType, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(bReg, src + off);
            AscendC::Reg::Cast<float, DType, kCastTraitToFp32>(f32Reg, bReg, mask);
        } else {
            AscendC::Reg::LoadAlign(f32Reg, reinterpret_cast<__ubuf__ float*>(src) + off);
        }
        AscendC::Reg::StoreAlign(dst + off, f32Reg, mask);
    }
}

// p_scale invStd (per-A): var_eps = var + eps -> std = sqrt(var_eps) -> invStd = 1/std.
// Subnormal guard: the default INTRINSIC Sqrt flushes a subnormal input (var+eps in
// (0, 2^-126)) to zero, which yields invStd = 1/0 = +Inf while the true 1/sqrt(var+eps)
// is finite (~[9.2e18, 2.7e22]). Lanes in that domain re-evaluate invStd as
// (1 / sqrt((var+eps) * 2^126)) * 2^63: both scale factors are exact powers of two, so
// every intermediate stays in the normal range (no flush applies) and the mantissa path
// of the direct evaluation is preserved. All other lanes keep the direct result
// bit-for-bit (mask bit 0 side of the Select).
// Overflow guard: var and eps are each finite but their fp32 sum can saturate to +Inf
// (var+eps > FLT_MAX while the true sum is finite, e.g. var = eps = 2e38); the direct
// path then yields invStd = 1/sqrt(+Inf) = 0 while the true value is finite. Lanes in
// that domain re-evaluate invStd as (1 / sqrt(var*0.5 + eps*0.5)) * 2^-0.5: the halved
// sum stays within the fp32 range and the identity sqrt(var+eps) = sqrt(2) *
// sqrt(var*0.5 + eps*0.5) holds exactly in real arithmetic, so the reassociated result
// carries the direct mantissa path to ~1 ulp. All other lanes keep the direct result
// bit-for-bit (mask bit 0 side of the Select).
constexpr float kFp32MinNormal = 1.17549435e-38f;        // 2^-126, min positive normal fp32
constexpr float kSubnormScaleUp = 8.50705917e+37f;       // 2^126, lifts subnormal into normal range
constexpr float kSubnormScaleDown = 9.22337204e+18f;     // 2^63, compensates sqrt(2^126)
constexpr float kFp32Max = 3.40282347e+38f;              // FLT_MAX, fp32 finite upper bound
constexpr float kOvfScaleDown = 0.70710678118654752440f; // 2^-0.5, compensates sqrt(var*0.5+eps*0.5)
__simd_vf__ inline void Bn3dInvStdPerAVfImpl(__ubuf__ float* varUb, __ubuf__ float* invStdOut, float eps,
                                             uint32_t laneAValid, uint16_t repeatTime)
{
    AscendC::Reg::RegTensor<float> vReg, oneReg, sReg, fbReg, hReg;
    AscendC::Reg::MaskReg mask, subMask, posMask, subnMask, ovfMask;
    AscendC::Reg::Duplicate(oneReg, 1.0f);
    uint32_t remaining = laneAValid;
    for (uint16_t i = 0; i < repeatTime; ++i) {
        int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        AscendC::Reg::LoadAlign(vReg, varUb + off);
        AscendC::Reg::Muls(hReg, vReg, 0.5f, mask);       // var*0.5 (exact power of two)
        AscendC::Reg::Adds(hReg, hReg, eps * 0.5f, mask); // var*0.5 + eps*0.5 (no saturation)
        AscendC::Reg::Adds(vReg, vReg, eps, mask);        // var + eps
        AscendC::Reg::Compares<float, AscendC::CMPMODE::GT>(ovfMask, vReg, kFp32Max, mask); // == +Inf
        AscendC::Reg::Compares<float, AscendC::CMPMODE::LT>(subMask, vReg, kFp32MinNormal, mask);
        AscendC::Reg::Compares<float, AscendC::CMPMODE::GT>(posMask, vReg, 0.0f, mask);
        AscendC::Reg::And(subnMask, subMask, posMask, mask);       // 0 < var+eps < 2^-126
        AscendC::Reg::Muls(sReg, vReg, kSubnormScaleUp, mask);     // (var+eps)*2^126 (normal)
        AscendC::Reg::Sqrt(vReg, vReg, mask);                      // std = sqrt(var+eps)
        AscendC::Reg::Div(vReg, oneReg, vReg, mask);               // invStd = 1 / std
        AscendC::Reg::Sqrt(hReg, hReg, mask);                      // sqrt(halved sum), in range
        AscendC::Reg::Div(hReg, oneReg, hReg, mask);               // 1 / sqrt(halved sum)
        AscendC::Reg::Muls(hReg, hReg, kOvfScaleDown, mask);       // * 2^-0.5
        AscendC::Reg::Select(vReg, hReg, vReg, ovfMask);           // saturated lanes <- reassociated
        AscendC::Reg::Sqrt(sReg, sReg, mask);                      // sqrt(s), s normal
        AscendC::Reg::Div(fbReg, oneReg, sReg, mask);              // 1 / sqrt(s)
        AscendC::Reg::Muls(fbReg, fbReg, kSubnormScaleDown, mask); // * 2^63
        AscendC::Reg::Select(vReg, fbReg, vReg, subnMask);         // subnormal lanes <- scaled
        AscendC::Reg::StoreAlign(invStdOut + off, vReg, mask);
    }
}

// p_scale VFCHAIN_001 (tail-R / AB): x_f32=cast(x); x_centered=x_f32-mean_bc; x_norm=x_centered*inv_std_bc.
// xCtrOut additionally saves halfDiff = (x*0.5)-(m*0.5) (same tile layout as x_norm) for the fallback chain:
// the halved subtraction is the exact value (x-m)*0.5 rounded once and never overflows (|x-m| <= 2*FLT_MAX),
// while the full subtraction saturates to +-Inf when x and m are opposite-sign extremes.
// x_norm itself keeps the original (x-m)*invstd evaluation bit-for-bit.
template <typename DType>
__simd_vf__ inline void Bn3dXNormTailRVfImpl(__ubuf__ DType* xUb, __ubuf__ float* meanBc, __ubuf__ float* invStdPerA,
                                             __ubuf__ float* xNormOut, __ubuf__ float* xCtrOut, uint32_t rBundle,
                                             uint16_t aEntriesU16, uint16_t repPerRow)
{
    AscendC::Reg::RegTensor<float> xReg, mReg, invReg, hxReg, hdReg;
    AscendC::Reg::MaskReg mask;
    for (uint16_t a = 0; a < aEntriesU16; ++a) {
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(invReg,
                                                                             invStdPerA + a); // read1->all lanes
        int32_t rowBase = static_cast<int32_t>(a) * static_cast<int32_t>(rBundle);
        uint32_t remaining = rBundle;
        for (uint16_t r = 0; r < repPerRow; ++r) {
            int32_t off = rowBase + static_cast<int32_t>(r) * static_cast<int32_t>(kRepF32);
            mask = AscendC::Reg::UpdateMask<float>(remaining);
            if constexpr (Bn3dNeedCast<DType>()) {
                AscendC::Reg::RegTensor<DType> bReg;
                AscendC::Reg::LoadAlign<DType, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(bReg, xUb + off);
                AscendC::Reg::Cast<float, DType, kCastTraitToFp32>(xReg, bReg, mask);
            } else {
                AscendC::Reg::LoadAlign(xReg, reinterpret_cast<__ubuf__ float*>(xUb) + off);
            }
            AscendC::Reg::LoadAlign(mReg, meanBc + off);
            AscendC::Reg::Muls(hxReg, xReg, 0.5f, mask);  // x*0.5 (exact power of two)
            AscendC::Reg::Muls(hdReg, mReg, 0.5f, mask);  // m*0.5 (exact power of two)
            AscendC::Reg::Sub(hdReg, hxReg, hdReg, mask); // halfDiff = (x-m)*0.5, no overflow
            AscendC::Reg::StoreAlign(xCtrOut + off, hdReg, mask);
            AscendC::Reg::Sub(xReg, xReg, mReg, mask); // x-m (may saturate, feeds x_norm only)
            AscendC::Reg::Mul(xReg, xReg, invReg, mask);
            AscendC::Reg::StoreAlign(xNormOut + off, xReg, mask);
        }
    }
}

// p_scale VFCHAIN_001 (tail-A / BA): inv_std varies along inner A (tail axis), repeats along outer R rows.
// xCtrOut saves halfDiff = (x*0.5)-(m*0.5) (overflow-free (x-m)*0.5), mirror of the tail-R variant.
template <typename DType>
__simd_vf__ inline void Bn3dXNormTailAVfImpl(__ubuf__ DType* xUb, __ubuf__ float* meanBc, __ubuf__ float* invStdPerA,
                                             __ubuf__ float* xNormOut, __ubuf__ float* xCtrOut, uint32_t aBundle,
                                             uint16_t rRowsU16, uint16_t repPerRow)
{
    AscendC::Reg::RegTensor<float> xReg, mReg, invReg, hxReg, hdReg;
    AscendC::Reg::MaskReg mask;
    for (uint16_t r = 0; r < rRowsU16; ++r) {
        int32_t rowBase = static_cast<int32_t>(r) * static_cast<int32_t>(aBundle);
        uint32_t remaining = aBundle;
        for (uint16_t j = 0; j < repPerRow; ++j) {
            int32_t segOff = static_cast<int32_t>(j) * static_cast<int32_t>(kRepF32);
            int32_t off = rowBase + segOff;
            mask = AscendC::Reg::UpdateMask<float>(remaining);
            if constexpr (Bn3dNeedCast<DType>()) {
                AscendC::Reg::RegTensor<DType> bReg;
                AscendC::Reg::LoadAlign<DType, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(bReg, xUb + off);
                AscendC::Reg::Cast<float, DType, kCastTraitToFp32>(xReg, bReg, mask);
            } else {
                AscendC::Reg::LoadAlign(xReg, reinterpret_cast<__ubuf__ float*>(xUb) + off);
            }
            AscendC::Reg::LoadAlign(mReg, meanBc + off);
            AscendC::Reg::LoadAlign(invReg, invStdPerA + segOff);
            AscendC::Reg::Muls(hxReg, xReg, 0.5f, mask);  // x*0.5 (exact power of two)
            AscendC::Reg::Muls(hdReg, mReg, 0.5f, mask);  // m*0.5 (exact power of two)
            AscendC::Reg::Sub(hdReg, hxReg, hdReg, mask); // halfDiff = (x-m)*0.5, no overflow
            AscendC::Reg::StoreAlign(xCtrOut + off, hdReg, mask);
            AscendC::Reg::Sub(xReg, xReg, mReg, mask); // x-m (may saturate, feeds x_norm only)
            AscendC::Reg::Mul(xReg, xReg, invReg, mask);
            AscendC::Reg::StoreAlign(xNormOut + off, xReg, mask);
        }
    }
}

// p_scale VFCHAIN_000: g_f32=cast(grads); scale_mul = g_f32 * x_norm -> preOut (flat).
template <typename DType>
__simd_vf__ inline void Bn3dScaleMulVfImpl(__ubuf__ DType* gradsUb, __ubuf__ float* xNorm, __ubuf__ float* preOut,
                                           uint32_t totalElems, uint16_t repeatTime)
{
    AscendC::Reg::RegTensor<float> gReg, xnReg;
    AscendC::Reg::MaskReg mask;
    uint32_t remaining = totalElems;
    for (uint16_t i = 0; i < repeatTime; ++i) {
        int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        if constexpr (Bn3dNeedCast<DType>()) {
            AscendC::Reg::RegTensor<DType> bReg;
            AscendC::Reg::LoadAlign<DType, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(bReg, gradsUb + off);
            AscendC::Reg::Cast<float, DType, kCastTraitToFp32>(gReg, bReg, mask);
        } else {
            AscendC::Reg::LoadAlign(gReg, reinterpret_cast<__ubuf__ float*>(gradsUb) + off);
        }
        AscendC::Reg::LoadAlign(xnReg, xNorm + off);
        AscendC::Reg::Mul(gReg, gReg, xnReg, mask);
        AscendC::Reg::StoreAlign(preOut + off, gReg, mask);
    }
}

// Largest finite fp32 value; |x_norm| is strictly greater only when x_norm is +-Inf.
constexpr float kXNormFltMax = 3.402823466e+38f;

// p_scale VFCHAIN_002 (tail-R / AB) overflow fallback: on lanes with |x_norm| > FLT_MAX, overwrite preOut with
// ((g_f32*inv_std_bc)*2)*halfDiff through the lane mask; every other lane keeps its VFCHAIN_000 value.
// halfDiff = (x-m)*0.5 (from Bn3dXNormTailRVfImpl) is always finite for finite x/m, so the halved form evaluates
// the mathematically identical (g*invstd)*(x-m) without the 0*Inf=NaN saturation the full-width subtraction
// suffers on opposite-sign-extreme inputs (g=0 -> true contribution 0). When x or m itself is NaN/+-Inf,
// halfDiff is NaN/+-Inf and IEEE propagation (incl. 0*Inf=NaN) is preserved bit-for-bit.
template <typename DType>
__simd_vf__ inline void Bn3dScaleMulFallbackTailRVfImpl(__ubuf__ DType* gradsUb, __ubuf__ float* invStdPerA,
                                                        __ubuf__ float* xCtr, __ubuf__ float* xNorm,
                                                        __ubuf__ float* preOut, uint32_t rBundle, uint16_t aEntriesU16,
                                                        uint16_t repPerRow)
{
    AscendC::Reg::RegTensor<float> gReg, hdReg, invReg, xnReg, gInvReg;
    AscendC::Reg::MaskReg mask, badMask, ovfMask;
    auto allMask = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    for (uint16_t a = 0; a < aEntriesU16; ++a) {
        AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(invReg,
                                                                             invStdPerA + a); // read1->all lanes
        int32_t rowBase = static_cast<int32_t>(a) * static_cast<int32_t>(rBundle);
        uint32_t remaining = rBundle;
        for (uint16_t r = 0; r < repPerRow; ++r) {
            int32_t off = rowBase + static_cast<int32_t>(r) * static_cast<int32_t>(kRepF32);
            mask = AscendC::Reg::UpdateMask<float>(remaining);
            if constexpr (Bn3dNeedCast<DType>()) {
                AscendC::Reg::RegTensor<DType> bReg;
                AscendC::Reg::LoadAlign<DType, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(bReg, gradsUb + off);
                AscendC::Reg::Cast<float, DType, kCastTraitToFp32>(gReg, bReg, mask);
            } else {
                AscendC::Reg::LoadAlign(gReg, reinterpret_cast<__ubuf__ float*>(gradsUb) + off);
            }
            AscendC::Reg::LoadAlign(hdReg, xCtr + off);
            AscendC::Reg::Mul(gInvReg, gReg, invReg, mask); // gInv = g*invstd
            AscendC::Reg::Muls(gReg, gInvReg, 2.0f, mask);  // gInv*2 (exact power of two)
            AscendC::Reg::Mul(gReg, gReg, hdReg, mask);     // (gInv*2)*halfDiff == gInv*(x-m)
            AscendC::Reg::LoadAlign(xnReg, xNorm + off);
            AscendC::Reg::Abs(xnReg, xnReg, mask);
            AscendC::Reg::Compares<float, AscendC::CMPMODE::GT>(badMask, xnReg, kXNormFltMax, mask);
            AscendC::Reg::And(ovfMask, badMask, mask, allMask);
            AscendC::Reg::StoreAlign(preOut + off, gReg, ovfMask);
        }
    }
}

// p_scale VFCHAIN_002 (tail-A / BA) overflow fallback: same rule as tail-R, inv_std taken per inner-A segment.
template <typename DType>
__simd_vf__ inline void Bn3dScaleMulFallbackTailAVfImpl(__ubuf__ DType* gradsUb, __ubuf__ float* invStdPerA,
                                                        __ubuf__ float* xCtr, __ubuf__ float* xNorm,
                                                        __ubuf__ float* preOut, uint32_t aBundle, uint16_t rRowsU16,
                                                        uint16_t repPerRow)
{
    AscendC::Reg::RegTensor<float> gReg, hdReg, invReg, xnReg, gInvReg;
    AscendC::Reg::MaskReg mask, badMask, ovfMask;
    auto allMask = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    for (uint16_t r = 0; r < rRowsU16; ++r) {
        int32_t rowBase = static_cast<int32_t>(r) * static_cast<int32_t>(aBundle);
        uint32_t remaining = aBundle;
        for (uint16_t j = 0; j < repPerRow; ++j) {
            int32_t segOff = static_cast<int32_t>(j) * static_cast<int32_t>(kRepF32);
            int32_t off = rowBase + segOff;
            mask = AscendC::Reg::UpdateMask<float>(remaining);
            if constexpr (Bn3dNeedCast<DType>()) {
                AscendC::Reg::RegTensor<DType> bReg;
                AscendC::Reg::LoadAlign<DType, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(bReg, gradsUb + off);
                AscendC::Reg::Cast<float, DType, kCastTraitToFp32>(gReg, bReg, mask);
            } else {
                AscendC::Reg::LoadAlign(gReg, reinterpret_cast<__ubuf__ float*>(gradsUb) + off);
            }
            AscendC::Reg::LoadAlign(hdReg, xCtr + off);
            AscendC::Reg::LoadAlign(invReg, invStdPerA + segOff);
            AscendC::Reg::Mul(gInvReg, gReg, invReg, mask); // gInv = g*invstd
            AscendC::Reg::Muls(gReg, gInvReg, 2.0f, mask);  // gInv*2 (exact power of two)
            AscendC::Reg::Mul(gReg, gReg, hdReg, mask);     // (gInv*2)*halfDiff == gInv*(x-m)
            AscendC::Reg::LoadAlign(xnReg, xNorm + off);
            AscendC::Reg::Abs(xnReg, xnReg, mask);
            AscendC::Reg::Compares<float, AscendC::CMPMODE::GT>(badMask, xnReg, kXNormFltMax, mask);
            AscendC::Reg::And(ovfMask, badMask, mask, allMask);
            AscendC::Reg::StoreAlign(preOut + off, gReg, ovfMask);
        }
    }
}

// tail-R ExtensionPad clear (per A-bundle row, [extStart, paddedWidth)).
__simd_vf__ inline void Bn3dClearChunkExtTailRVfImpl(__ubuf__ float* base, uint32_t extStart, uint32_t aStride,
                                                     uint32_t extLanes, uint16_t aU16, uint16_t repPerA)
{
    AscendC::Reg::RegTensor<float> idReg;
    AscendC::Reg::Duplicate(idReg, kPadClearValue);
    for (uint16_t a = 0; a < aU16; ++a) {
        int32_t aOff = static_cast<int32_t>(a) * static_cast<int32_t>(aStride);
        uint32_t remaining = extLanes;
        for (uint16_t r = 0; r < repPerA; ++r) {
            int32_t off = aOff + static_cast<int32_t>(extStart) +
                          static_cast<int32_t>(r) * static_cast<int32_t>(kRepF32);
            auto mask = AscendC::Reg::UpdateMask<float>(remaining);
            AscendC::Reg::StoreAlign(base + off, idReg, mask);
        }
    }
}

// tail-A ExtensionPad clear (single contiguous stale region).
__simd_vf__ inline void Bn3dClearChunkExtTailAVfImpl(__ubuf__ float* base, uint32_t startElem, uint32_t totalClear,
                                                     uint16_t repCount)
{
    AscendC::Reg::RegTensor<float> idReg;
    AscendC::Reg::Duplicate(idReg, kPadClearValue);
    AscendC::Reg::MaskReg mask;
    uint32_t remaining = totalClear;
    for (uint16_t i = 0; i < repCount; ++i) {
        int32_t off = static_cast<int32_t>(startElem) + static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        AscendC::Reg::StoreAlign(base + off, idReg, mask);
    }
}

// BurstPad clear (tail-R burst-tail block pad window per row).
__simd_vf__ inline void Bn3dClearInnerBurstTailPadVfImpl(__ubuf__ float* base, uint16_t rowCntU16, int32_t rowStrideI,
                                                         int32_t windowOff, uint32_t padEnd,
                                                         uint32_t partialStartInBlock)
{
    AscendC::Reg::RegTensor<float> idReg;
    AscendC::Reg::Duplicate(idReg, kPadClearValue);
    uint32_t cntEnd = padEnd;
    uint32_t cntStart = partialStartInBlock;
    auto maskEnd = AscendC::Reg::UpdateMask<float>(cntEnd);
    auto maskStart = AscendC::Reg::UpdateMask<float>(cntStart);
    auto allMask = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg notStart, padMask;
    AscendC::Reg::Not(notStart, maskStart, allMask);
    AscendC::Reg::And(padMask, maskEnd, notStart, allMask);
    for (uint16_t row = 0; row < rowCntU16; ++row) {
        int32_t rowOff = static_cast<int32_t>(row) * rowStrideI;
        AscendC::Reg::StoreAlign(base + rowOff + windowOff, idReg, padMask);
    }
}

// Phase A tail merge: mainBuf += tailBuf (element-wise).
__simd_vf__ inline void Bn3dMergeTmpBufVfImpl(__ubuf__ float* mainBuf, __ubuf__ float* tailBuf, uint32_t totalElems,
                                              uint16_t repeatTime)
{
    AscendC::Reg::RegTensor<float> aReg, bReg;
    AscendC::Reg::MaskReg mask;
    uint32_t remaining = totalElems;
    for (uint16_t i = 0; i < repeatTime; ++i) {
        int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        AscendC::Reg::LoadAlign(aReg, mainBuf + off);
        AscendC::Reg::LoadAlign(bReg, tailBuf + off);
        AscendC::Reg::Add(aReg, aReg, bReg, mask);
        AscendC::Reg::StoreAlign(mainBuf + off, aReg, mask);
    }
}

// Binary-cache-tree absorb: cacheBuf[levelOff] += sum(cacheBuf[0..cacheLevelCnt-1]) then overwrite.
__simd_vf__ inline void Bn3dDoCachingVfImpl(__ubuf__ float* cacheBuf, uint32_t laneN, uint32_t levelStride,
                                            int32_t levelOff, uint16_t repeatTime, uint16_t cacheLevelCnt)
{
    AscendC::Reg::RegTensor<float> aReg, bReg;
    AscendC::Reg::MaskReg mask;
    uint32_t remaining = laneN;
    for (uint16_t i = 0; i < repeatTime; ++i) {
        int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        AscendC::Reg::LoadAlign(aReg, cacheBuf + levelOff + off);
        for (uint16_t j = 0; j < cacheLevelCnt; ++j) {
            int32_t lowerOff = static_cast<int32_t>(j) * static_cast<int32_t>(levelStride) + off;
            AscendC::Reg::LoadAlign(bReg, cacheBuf + lowerOff);
            AscendC::Reg::Add(aReg, aReg, bReg, mask);
        }
        AscendC::Reg::StoreAlign(cacheBuf + levelOff + off, aReg, mask);
    }
}

// empty branch: duplicate fixed value (0.0f) into output buffer.
template <typename DType>
__simd_vf__ inline void Bn3dDuplicateVfImpl(__ubuf__ DType* outPtr, DType value, uint32_t totalElems,
                                            uint16_t repeatTime)
{
    constexpr uint32_t repPerVf = kVlBytes / sizeof(DType);
    AscendC::Reg::RegTensor<DType> dReg;
    AscendC::Reg::Duplicate(dReg, value);
    AscendC::Reg::MaskReg mask;
    uint32_t remaining = totalElems;
    for (uint16_t i = 0; i < repeatTime; ++i) {
        int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(repPerVf);
        mask = AscendC::Reg::UpdateMask<DType>(remaining);
        AscendC::Reg::StoreAlign(outPtr + off, dReg, mask);
    }
}

// Scaled-reduction guard (retest#74 hole-2): in-place multiply a fp32 tile by an exact power of two.
// Scaling by 2^k is lossless (exponent shift only), keeps +-Inf/NaN lanes propagating untouched, and lets the
// reduction tree accumulate partial sums that would otherwise saturate to +-Inf and collide into NaN.
__simd_vf__ inline void Bn3dMulsVfImpl(__ubuf__ float* src, __ubuf__ float* dst, float scale, uint32_t totalElems,
                                       uint16_t repeatTime)
{
    AscendC::Reg::RegTensor<float> vReg;
    AscendC::Reg::MaskReg mask;
    uint32_t remaining = totalElems;
    for (uint16_t i = 0; i < repeatTime; ++i) {
        int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        AscendC::Reg::LoadAlign(vReg, src + off);
        AscendC::Reg::Muls(vReg, vReg, scale, mask);
        AscendC::Reg::StoreAlign(dst + off, vReg, mask);
    }
}

// Scaled-reduction guard: |v| with non-finite lanes (NaN/+-Inf) zeroed out.
// Used to derive the magnitude bound from finite terms only (Inf terms cannot be rescued by any scaling and
// their true partial sum is already +-Inf/NaN, which the tree reproduces).
__simd_vf__ inline void Bn3dAbsFiniteVfImpl(__ubuf__ float* src, __ubuf__ float* dst, uint32_t totalElems,
                                            uint16_t repeatTime)
{
    AscendC::Reg::RegTensor<float> vReg, aReg, zeroReg;
    AscendC::Reg::MaskReg mask, leMask, eqMask, finMask;
    AscendC::Reg::Duplicate(zeroReg, 0.0f);
    uint32_t remaining = totalElems;
    for (uint16_t i = 0; i < repeatTime; ++i) {
        int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        AscendC::Reg::LoadAlign(vReg, src + off);
        AscendC::Reg::Abs(aReg, vReg, mask); // |v| (NaN stays NaN, compares false)
        AscendC::Reg::Compares<float, AscendC::CMPMODE::LE>(leMask, aReg, kXNormFltMax, mask);
        AscendC::Reg::Compare<float, AscendC::CMPMODE::EQ>(eqMask, vReg, vReg, mask); // NaN != NaN
        AscendC::Reg::And(finMask, leMask, eqMask, mask);
        AscendC::Reg::Select(aReg, aReg, zeroReg, finMask); // finite -> |v|, else 0
        AscendC::Reg::StoreAlign(dst + off, aReg, mask);
    }
}

// Scaled-reduction guard: element-wise max accumulation (acc = max(acc, rhs), both tiles totalElems wide).
__simd_vf__ inline void Bn3dMaxVfImpl(__ubuf__ float* acc, __ubuf__ float* rhs, uint32_t totalElems,
                                      uint16_t repeatTime)
{
    AscendC::Reg::RegTensor<float> aReg, bReg;
    AscendC::Reg::MaskReg mask;
    uint32_t remaining = totalElems;
    for (uint16_t i = 0; i < repeatTime; ++i) {
        int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(kRepF32);
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        AscendC::Reg::LoadAlign(aReg, acc + off);
        AscendC::Reg::LoadAlign(bReg, rhs + off);
        AscendC::Reg::Max(aReg, aReg, bReg, mask);
        AscendC::Reg::StoreAlign(acc + off, aReg, mask);
    }
}

// Scaled-reduction guard: make preceding vector-pipe stores visible to the scalar pipe before UB scalar
// reads (asc_vf_call/vector intrinsics are asynchronously executed; a plain scalar load may observe stale
// memory). The V->S hardware event pair is the official fence for this direction.
__aicore__ inline void Bn3dVfToScalarSync()
{
    AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
}

// Scaled-reduction guard: power-of-two down-shift k so that (max |term| * addendCount) * 2^-k < 2^127 <=
// FLT_MAX — every partial sum of the scaled tree stays in the finite fp32 range. k is derived from the biased
// exponent of maxAbs (maxAbs < 2^(eMax+1)) and ceil(log2(addendCount)) (addendCount <= 2^eR), with +1 slack.
__aicore__ inline int32_t Bn3dComputeOverflowShift(float maxAbs, int64_t addendCount)
{
    union Bn3dFloatBits {
        float f;
        uint32_t u;
    };
    Bn3dFloatBits b;
    b.f = maxAbs;
    if (!(b.f > 0.0f)) { // 0 / NaN / negative -> no scaling possible or needed
        return 0;
    }
    const int32_t eMax = static_cast<int32_t>((b.u >> 23) & 0xFFu) - 127;
    int32_t eR = 0;
    while ((static_cast<int64_t>(1) << eR) < addendCount && eR < 62) {
        ++eR;
    }
    int32_t k = eMax + eR - 126; // 2^(eMax+1) * 2^eR * 2^-k < 2^127
    if (k < 0) {
        return 0;
    }
    return (k > 126) ? 126 : k;
}

// Scaled-reduction guard: exact 2^e for e in [-126, 126] (normal range, exponent-field construction).
__aicore__ inline float Bn3dPow2i(int32_t e)
{
    union Bn3dFloatBits {
        float f;
        uint32_t u;
    };
    Bn3dFloatBits b;
    if (e < -126) {
        e = -126;
    }
    if (e > 126) {
        e = 126;
    }
    b.u = static_cast<uint32_t>(e + 127) << 23;
    return b.f;
}

// GM->UB axis mapping descriptor.
struct Bn3dUBAxisDesc {
    int32_t gmIdx;
    int64_t actualNum;
    int64_t paddedNum;
    int64_t gmStride;
};

// ===========================================================================
// BN3DTrainingUpdateGradBaseKernel<DType> — base template (tilingKey 0).
// ===========================================================================
template <typename DType>
class BN3DTrainingUpdateGradBaseKernel {
public:
    using DT = DType;
    __aicore__ inline BN3DTrainingUpdateGradBaseKernel() {}

    __aicore__ inline void Init(GM_ADDR grads, GM_ADDR x, GM_ADDR batchMean, GM_ADDR batchVariance, GM_ADDR diffScale,
                                GM_ADDR diffOffset, const BN3DTrainingUpdateGradTilingData* td, TPipe* pipe)
    {
        td_ = td;
        isTailR_ = (td_->axisNum % kAxisInterval == 0);
        rSplitChunkCnt_ = Bn3dCeilDiv(td_->axisShape[td_->rSplitIdx], td_->rUbFactor);
        bisectionPos_ = Bn3dFindNearestPower2(td_->rLoopCntTotal);
        bisectionTail_ = td_->rLoopCntTotal - bisectionPos_;
        cacheCount_ = Bn3dCalLog2(bisectionPos_) + 1;
        rTotal_ = 1; // total R elements per channel (upper bound of addends per reduced lane)
        for (int32_t i = 1; i < td_->axisNum; i += kAxisInterval) {
            rTotal_ *= td_->axisShape[i];
        }

        int64_t acc = 1;
        for (int32_t i = td_->axisNum - 1; i >= 0; --i) {
            if (i % kAxisInterval == 0) {
                outStride_[i] = acc;
                acc *= td_->axisShape[i];
            }
        }

        gradsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT*>(grads));
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DT*>(x));
        batchMeanGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(batchMean));
        batchVarianceGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(batchVariance));
        diffScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(diffScale));
        diffOffsetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(diffOffset));

        pipe_ = pipe;
        pipe_->InitBuffer(meanBcBuf_, td_->preBufSize);           // SLOT_000
        pipe_->InitBuffer(varBuf_, td_->preBufSize);              // SLOT_004 (variance tile, then x_centered tile)
        pipe_->InitBuffer(preInBuf_, td_->preBufSize);            // SLOT_005
        pipe_->InitBuffer(invStdBuf_, td_->preBufSize);           // SLOT_006
        pipe_->InitBuffer(xNormBuf_, td_->preBufSize);            // SLOT_007
        pipe_->InitBuffer(preReduceResult_, td_->preBufSize);     // SLOT_002
        pipe_->InitBuffer(preReduceResultTail_, td_->preBufSize); // SLOT_003
        pipe_->InitBuffer(cacheBuf_, td_->cacheBufUbSize);        // SLOT_001

        AscendC::NdDmaDci(); // NDDMA cache prefetch (no write-after-read dep at Init)
    }

    __aicore__ inline void Process()
    {
        const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
        if (blockIdx >= static_cast<int64_t>(td_->usedCoreNum)) {
            return;
        }

        int64_t aLoopStart = 0, aLoopEnd = 0;
        UnravelBlockLoop(aLoopStart, aLoopEnd);

        const int64_t aSplitAxisSize = td_->axisShape[td_->aSplitIdx];
        const int64_t aSplitStride = td_->axisStride[td_->aSplitIdx];
        const int64_t aSplitOutStr = outStride_[td_->aSplitIdx];

        mutexId_ = AscendC::AllocMutexID();

        for (int32_t processIdx = 0; processIdx < 2; ++processIdx) { // p_offset(0) -> p_scale(1)
            for (int64_t aLoopIdx = aLoopStart; aLoopIdx < aLoopEnd; ++aLoopIdx) {
                int64_t aIdx[MAX_PATTERN_RANK] = {0};
                int64_t aSplitChunkIdx = 0;
                UnravelALoop(aLoopIdx, aIdx, aSplitChunkIdx);

                int64_t chunkGmOff = 0, chunkOutOff = 0;
                for (int32_t k = td_->aSplitIdx - kAxisInterval; k >= 0; k -= kAxisInterval) {
                    chunkGmOff += aIdx[k] * td_->axisStride[k];
                    chunkOutOff += aIdx[k] * outStride_[k];
                }
                const int64_t aChunkStart = aSplitChunkIdx * td_->aUbFactor;
                const int64_t aEnd = aChunkStart + td_->aUbFactor;
                const int64_t aLen = (aEnd > aSplitAxisSize) ? (aSplitAxisSize - aChunkStart) : td_->aUbFactor;
                chunkGmOff += aChunkStart * aSplitStride;
                chunkOutOff += aChunkStart * aSplitOutStr;

                DoOneAChunk(processIdx, chunkGmOff, aLen, aIdx, aSplitChunkIdx);

                AscendC::Mutex::Lock<PIPE_MTE3>(mutexId_);
                CopyOut(processIdx, chunkOutOff, aLen);
                AscendC::Mutex::Unlock<PIPE_MTE3>(mutexId_);
            }
        }

        AscendC::ReleaseMutexID(mutexId_);
    }

private:
    __aicore__ inline int32_t LastAAxis() const
    {
        for (int32_t i = td_->axisNum - 1; i >= 0; --i) {
            if (i % kAxisInterval == 0)
                return i;
        }
        return 0;
    }
    __aicore__ inline int32_t LastRAxis() const
    {
        for (int32_t i = td_->axisNum - 1; i >= 0; --i) {
            if (i % kAxisInterval == 1)
                return i;
        }
        return 1;
    }
    // innerAProd = product of A axes strictly inside aSplitIdx (real, not padded).
    __aicore__ inline int64_t InnerAProd() const
    {
        int64_t p = 1;
        for (int32_t k = td_->aSplitIdx + kAxisInterval; k <= LastAAxis(); k += kAxisInterval)
            p *= td_->axisShape[k];
        return p;
    }

    __aicore__ inline void UnravelBlockLoop(int64_t& aLoopStart, int64_t& aLoopEnd)
    {
        const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
        if (blockIdx < static_cast<int64_t>(td_->aBigCoreCnt)) {
            aLoopStart = blockIdx * td_->aBigCoreLoopCnt;
            aLoopEnd = aLoopStart + td_->aBigCoreLoopCnt;
        } else {
            aLoopStart = static_cast<int64_t>(td_->aBigCoreCnt) * td_->aBigCoreLoopCnt +
                         (blockIdx - static_cast<int64_t>(td_->aBigCoreCnt)) * td_->aSmallCoreLoopCnt;
            aLoopEnd = aLoopStart + td_->aSmallCoreLoopCnt;
        }
    }
    __aicore__ inline void UnravelALoop(int64_t aLoopIdx, int64_t aIdx[], int64_t& aSplitChunkIdx)
    {
        int64_t rem = aLoopIdx;
        aSplitChunkIdx = rem % td_->aSplitChunkCnt;
        rem /= td_->aSplitChunkCnt;
        for (int32_t k = td_->aSplitIdx - kAxisInterval; k >= 0; k -= kAxisInterval) {
            aIdx[k] = rem % td_->axisShape[k];
            rem /= td_->axisShape[k];
        }
    }
    __aicore__ inline int64_t UnravelRLoop(int64_t rIdx, int64_t rOuterIdx[], int64_t& rChunkIdx, int64_t& rLen)
    {
        rChunkIdx = rIdx % rSplitChunkCnt_;
        int64_t rem = rIdx / rSplitChunkCnt_;
        int64_t gmOff = 0;
        for (int32_t k = td_->rSplitIdx - kAxisInterval; k >= 1; k -= kAxisInterval) {
            rOuterIdx[k] = rem % td_->axisShape[k];
            rem /= td_->axisShape[k];
            gmOff += rOuterIdx[k] * td_->axisStride[k];
        }
        const int64_t rAxisSize = td_->axisShape[td_->rSplitIdx];
        const int64_t start = rChunkIdx * td_->rUbFactor;
        rLen = (start + td_->rUbFactor > rAxisSize) ? (rAxisSize - start) : td_->rUbFactor;
        return gmOff + start * td_->axisStride[td_->rSplitIdx];
    }

    // Pure-A dense offset (channel index) for mean/variance (only A axes, no R).
    __aicore__ inline int64_t CalcStatOffset(const int64_t aIdx[], int64_t aSplitChunkIdx)
    {
        int64_t off = 0, ostride = 1;
        for (int32_t k = LastAAxis(); k >= 0; k -= kAxisInterval) {
            if (k == td_->aSplitIdx)
                off += aSplitChunkIdx * td_->aUbFactor * ostride;
            else
                off += aIdx[k] * ostride;
            ostride *= td_->axisShape[k];
        }
        return off;
    }

    __aicore__ inline void DoOneAChunk(int32_t processIdx, int64_t chunkGmOff, int64_t aLen, const int64_t aIdx[],
                                       int64_t aSplitChunkIdx)
    {
        // p_scale resident statistics (once per A-chunk, reused across R chunks).
        if (processIdx == 1) {
            AscendC::Mutex::Lock<PIPE_MTE2>(mutexId_);
            NddmaBroadcastMean(aIdx, aSplitChunkIdx, aLen);
            CopyInVarianceTile(aIdx, aSplitChunkIdx, aLen);
            AscendC::Mutex::Unlock<PIPE_MTE2>(mutexId_);

            AscendC::Mutex::Lock<PIPE_V>(mutexId_);
            ComputeInvStdPerA(aLen);
            AscendC::Mutex::Unlock<PIPE_V>(mutexId_);
        }

        __ubuf__ float* preRes = reinterpret_cast<__ubuf__ float*>(preReduceResult_.Get<float>().GetPhyAddr());
        __ubuf__ float* preResTail = reinterpret_cast<__ubuf__ float*>(preReduceResultTail_.Get<float>().GetPhyAddr());

        const uint32_t laneA = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign);
        const uint32_t levelStride = static_cast<uint32_t>(Bn3dCeilAlign(laneA, kUbBlockF32));

        for (int64_t rIdx = 0; rIdx < bisectionPos_; ++rIdx) {
            int64_t rOuterIdx[MAX_PATTERN_RANK] = {0};
            int64_t rChunkIdxMain = 0, rLenMain = 0;
            const int64_t rOffMain = UnravelRLoop(rIdx, rOuterIdx, rChunkIdxMain, rLenMain);
            ProcessOneRChunk(processIdx, chunkGmOff + rOffMain, aLen, rLenMain, preRes);

            if (rIdx < bisectionTail_) {
                int64_t rOuterIdxTail[MAX_PATTERN_RANK] = {0};
                int64_t rChunkIdxTail = 0, rLenTail = 0;
                const int64_t rOffTail = UnravelRLoop(rIdx + bisectionPos_, rOuterIdxTail, rChunkIdxTail, rLenTail);
                ProcessOneRChunk(processIdx, chunkGmOff + rOffTail, aLen, rLenTail, preResTail);

                AscendC::Mutex::Lock<PIPE_V>(mutexId_);
                MergeTmpBufVf(preRes, preResTail);
                AscendC::Mutex::Unlock<PIPE_V>(mutexId_);
            }

            const uint16_t cacheID = Bn3dGetCacheID(rIdx);
            const int32_t levelOff = static_cast<int32_t>(cacheID) * static_cast<int32_t>(levelStride);

            AscendC::Mutex::Lock<PIPE_V>(mutexId_);
            if (isTailR_) {
                uint32_t srcShape[kReduceShapeDim] = {
                    laneA, static_cast<uint32_t>(td_->rUbFactorAlign * td_->innerRProdAlign)};
                AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, /*isReuseSource=*/true>(
                    cacheBuf_.Get<float>()[levelOff], preReduceResult_.Get<float>(),
                    preReduceResultTail_.Get<uint8_t>(), srcShape, /*srcInnerPad=*/true);
            } else {
                uint32_t srcShape[kReduceShapeDim] = {static_cast<uint32_t>(td_->rUbFactorAlign * td_->innerRProdAlign),
                                                      laneA};
                AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, /*isReuseSource=*/true>(
                    cacheBuf_.Get<float>()[levelOff], preReduceResult_.Get<float>(),
                    preReduceResultTail_.Get<uint8_t>(), srcShape, /*srcInnerPad=*/true);
            }
            DoCachingVf(cacheID);
            AscendC::Mutex::Unlock<PIPE_V>(mutexId_);
        }

        // ── Scaled-reduction guard (retest#74 hole-2) ──
        // fp32 partial sums that saturate to +-Inf and collide (+Inf + -Inf) destroy the true finite value as
        // NaN. When the tree root carries any non-finite lane, re-derive the magnitude bound (max |finite term|),
        // pick an exact power-of-two down-shift k with Bn3dComputeOverflowShift, and redo the whole reduction
        // with every term scaled by 2^-k; the rebuilt root is then scaled back by 2^k. Power-of-two scaling is
        // lossless, so cases whose unscaled tree never overflowed keep bit-identical results (this whole block
        // is skipped), and cases whose true value exceeds fp32 legitimately round back to +-Inf.
        if (RootNonFinite(levelStride, laneA)) {
            const float maxAbs = ScanMaxLoop(processIdx, chunkGmOff, aLen);
            int32_t shift = Bn3dComputeOverflowShift(maxAbs, rTotal_);
            if (shift == 0) {
                // The scan pass overwrote the root level (cache level 0 doubles as the running-max slot when
                // the tree has a single level), so the tree is always rebuilt; shift 1 is an exact power of
                // two and reproduces the unscaled tree bit-for-bit (including its +-Inf/NaN propagation).
                shift = 1;
            }
            ScaledReduceLoop(processIdx, chunkGmOff, aLen, Bn3dPow2i(-shift));
            RootRescaleMuls(cacheCount_ - 1, levelStride, laneA, shift);
        }
    }

    // One R chunk: CopyIn + PreElewise VF chain + pad clear -> preOut (in one MTE2/V segment pair).
    __aicore__ inline void ProcessOneRChunk(int32_t processIdx, int64_t baseGmOff, int64_t aLen, int64_t rLen,
                                            __ubuf__ float* preOut)
    {
        __ubuf__ DT* preIn = reinterpret_cast<__ubuf__ DT*>(preInBuf_.Get<DT>().GetPhyAddr());

        if (processIdx == 1) { // p_scale: x -> x_norm; grads -> scale_mul (+ x_norm overflow fallback)
            __ubuf__ float* meanBc = reinterpret_cast<__ubuf__ float*>(meanBcBuf_.Get<float>().GetPhyAddr());
            __ubuf__ float* invStd = reinterpret_cast<__ubuf__ float*>(invStdBuf_.Get<float>().GetPhyAddr());
            __ubuf__ float* xCtr = reinterpret_cast<__ubuf__ float*>(varBuf_.Get<float>().GetPhyAddr());
            __ubuf__ float* xNorm = reinterpret_cast<__ubuf__ float*>(xNormBuf_.Get<float>().GetPhyAddr());

            AscendC::Mutex::Lock<PIPE_MTE2>(mutexId_);
            DoCopyInTile(xGm_, baseGmOff, aLen, rLen);
            AscendC::Mutex::Unlock<PIPE_MTE2>(mutexId_);

            AscendC::Mutex::Lock<PIPE_V>(mutexId_);
            XNormChainVf(preIn, meanBc, invStd, xNorm, xCtr, aLen);
            AscendC::Mutex::Unlock<PIPE_V>(mutexId_);

            AscendC::Mutex::Lock<PIPE_MTE2>(mutexId_);
            DoCopyInTile(gradsGm_, baseGmOff, aLen, rLen);
            AscendC::Mutex::Unlock<PIPE_MTE2>(mutexId_);

            AscendC::Mutex::Lock<PIPE_V>(mutexId_);
            ScaleMulChainVf(preIn, xNorm, preOut);
            ScaleMulFallbackChainVf(preIn, invStd, xCtr, xNorm, preOut, aLen);
            ClearChunkExtensionVf(preOut, rLen);
            if (isTailR_) {
                ClearInnerBurstTailPadVf(preOut, rLen);
            }
            AscendC::Mutex::Unlock<PIPE_V>(mutexId_);
        } else { // p_offset: grads -> cast
            AscendC::Mutex::Lock<PIPE_MTE2>(mutexId_);
            DoCopyInTile(gradsGm_, baseGmOff, aLen, rLen);
            AscendC::Mutex::Unlock<PIPE_MTE2>(mutexId_);

            AscendC::Mutex::Lock<PIPE_V>(mutexId_);
            CastGradsChainVf(preIn, preOut);
            ClearChunkExtensionVf(preOut, rLen);
            if (isTailR_) {
                ClearInnerBurstTailPadVf(preOut, rLen);
            }
            AscendC::Mutex::Unlock<PIPE_V>(mutexId_);
        }
    }

    // ── CopyIn: batch_mean NDDMA broadcast along R -> meanBcBuf_ (SLOT_000) ──
    __aicore__ inline void NddmaBroadcastMean(const int64_t aIdx[], int64_t aSplitChunkIdx, int64_t aLen)
    {
        const int64_t meanOff = CalcStatOffset(aIdx, aSplitChunkIdx);
        auto meanBc = meanBcBuf_.Get<float>();
        const uint32_t aBundle = static_cast<uint32_t>(aLen) * static_cast<uint32_t>(InnerAProd());
        const uint32_t rBundle = static_cast<uint32_t>(td_->rUbFactorAlign) *
                                 static_cast<uint32_t>(td_->innerRProdAlign);
        if (isTailR_) {
            AscendC::NdDmaLoopInfo<2> lp{/*loopSrcStride*/ {0, 1}, /*loopDstStride*/ {1, rBundle},
                                         /*loopSize*/ {rBundle, aBundle}, /*loopLpSize*/ {0, 0}, /*loopRpSize*/ {0, 0}};
            AscendC::NdDmaParams<float, 2> params{lp, 0.0f};
            AscendC::DataCopy<float, 2>(meanBc, batchMeanGm_[meanOff], params);
        } else {
            // tail-A：UB = [R 外, A 内]。dst 外层（R）行 stride 必须是 **padded** laneA
            // (=aUbFactor*innerAProdAlign)，与 x-tile 行 stride 一致；inner 只读 aBundle 个
            // 真实通道（避免 batch_mean GM 越界读），padding lane 留脏且被 A 独立归约隔离。
            const uint32_t laneAPadded = static_cast<uint32_t>(td_->aUbFactor) *
                                         static_cast<uint32_t>(td_->innerAProdAlign);
            AscendC::NdDmaLoopInfo<2> lp{/*loopSrcStride*/ {1, 0}, /*loopDstStride*/ {1, laneAPadded},
                                         /*loopSize*/ {aBundle, rBundle}, /*loopLpSize*/ {0, 0}, /*loopRpSize*/ {0, 0}};
            AscendC::NdDmaParams<float, 2> params{lp, 0.0f};
            AscendC::DataCopy<float, 2>(meanBc, batchMeanGm_[meanOff], params);
        }
    }

    // ── CopyIn: batch_variance per-A dense -> varBuf_ (SLOT_004) ──
    __aicore__ inline void CopyInVarianceTile(const int64_t aIdx[], int64_t aSplitChunkIdx, int64_t aLen)
    {
        const int64_t varOff = CalcStatOffset(aIdx, aSplitChunkIdx);
        auto varUb = varBuf_.Get<float>();
        const int64_t aValid = aLen * InnerAProd();
        DataCopyExtParams ext;
        ext.blockCount = 1;
        ext.blockLen = static_cast<uint32_t>(aValid * static_cast<int64_t>(sizeof(float)));
        ext.srcStride = 0;
        ext.dstStride = 0;
        DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
        DataCopyPad(varUb, batchVarianceGm_[varOff], ext, padParams);
    }

    // ── PreElewise VF wrappers ──
    __aicore__ inline void ComputeInvStdPerA(int64_t aLen)
    {
        __ubuf__ float* varUb = reinterpret_cast<__ubuf__ float*>(varBuf_.Get<float>().GetPhyAddr());
        __ubuf__ float* invStd = reinterpret_cast<__ubuf__ float*>(invStdBuf_.Get<float>().GetPhyAddr());
        const uint32_t laneAValid = static_cast<uint32_t>(aLen * InnerAProd());
        const uint16_t repeatTime = static_cast<uint16_t>(Bn3dCeilDiv(laneAValid, kRepF32U16));
        asc_vf_call<Bn3dInvStdPerAVfImpl>(varUb, invStd, td_->epsilon, laneAValid, repeatTime);
    }
    __aicore__ inline void CastGradsChainVf(__ubuf__ DT* gradsUb, __ubuf__ float* preOut)
    {
        const uint32_t totalElems = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign * td_->rUbFactorAlign *
                                                          td_->innerRProdAlign);
        const uint16_t repeatTime = static_cast<uint16_t>(Bn3dCeilDiv(totalElems, kRepF32U16));
        asc_vf_call<Bn3dCastGradsVfImpl<DT>>(gradsUb, preOut, totalElems, repeatTime);
    }
    __aicore__ inline void XNormChainVf(__ubuf__ DT* xUb, __ubuf__ float* meanBc, __ubuf__ float* invStd,
                                        __ubuf__ float* xNorm, __ubuf__ float* xCtr, int64_t aLen)
    {
        const uint32_t laneA = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign);
        const uint32_t rBundle = static_cast<uint32_t>(td_->rUbFactorAlign * td_->innerRProdAlign);
        if (isTailR_) {
            const uint16_t repPerRow = static_cast<uint16_t>(Bn3dCeilDiv(rBundle, kRepF32U16));
            asc_vf_call<Bn3dXNormTailRVfImpl<DT>>(xUb, meanBc, invStd, xNorm, xCtr, rBundle,
                                                  static_cast<uint16_t>(laneA), repPerRow);
        } else {
            const uint16_t repPerRow = static_cast<uint16_t>(Bn3dCeilDiv(laneA, kRepF32U16));
            asc_vf_call<Bn3dXNormTailAVfImpl<DT>>(xUb, meanBc, invStd, xNorm, xCtr, laneA,
                                                  static_cast<uint16_t>(rBundle), repPerRow);
        }
    }
    __aicore__ inline void ScaleMulChainVf(__ubuf__ DT* gradsUb, __ubuf__ float* xNorm, __ubuf__ float* preOut)
    {
        const uint32_t totalElems = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign * td_->rUbFactorAlign *
                                                          td_->innerRProdAlign);
        const uint16_t repeatTime = static_cast<uint16_t>(Bn3dCeilDiv(totalElems, kRepF32U16));
        asc_vf_call<Bn3dScaleMulVfImpl<DT>>(gradsUb, xNorm, preOut, totalElems, repeatTime);
    }
    __aicore__ inline void ScaleMulFallbackChainVf(__ubuf__ DT* gradsUb, __ubuf__ float* invStd, __ubuf__ float* xCtr,
                                                   __ubuf__ float* xNorm, __ubuf__ float* preOut, int64_t aLen)
    {
        const uint32_t laneA = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign);
        const uint32_t rBundle = static_cast<uint32_t>(td_->rUbFactorAlign * td_->innerRProdAlign);
        if (isTailR_) {
            const uint16_t repPerRow = static_cast<uint16_t>(Bn3dCeilDiv(rBundle, kRepF32U16));
            asc_vf_call<Bn3dScaleMulFallbackTailRVfImpl<DT>>(gradsUb, invStd, xCtr, xNorm, preOut, rBundle,
                                                             static_cast<uint16_t>(laneA), repPerRow);
        } else {
            const uint16_t repPerRow = static_cast<uint16_t>(Bn3dCeilDiv(laneA, kRepF32U16));
            asc_vf_call<Bn3dScaleMulFallbackTailAVfImpl<DT>>(gradsUb, invStd, xCtr, xNorm, preOut, laneA,
                                                             static_cast<uint16_t>(rBundle), repPerRow);
        }
    }
    __aicore__ inline void MergeTmpBufVf(__ubuf__ float* mainBuf, __ubuf__ float* tailBuf)
    {
        const uint32_t totalElems = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign * td_->rUbFactorAlign *
                                                          td_->innerRProdAlign);
        const uint16_t repeatTime = static_cast<uint16_t>(Bn3dCeilDiv(totalElems, kRepF32U16));
        asc_vf_call<Bn3dMergeTmpBufVfImpl>(mainBuf, tailBuf, totalElems, repeatTime);
    }
    __aicore__ inline void DoCachingVf(uint16_t cacheID)
    {
        const uint32_t laneN = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign);
        const uint32_t levelStride = static_cast<uint32_t>(Bn3dCeilAlign(laneN, kUbBlockF32));
        const int32_t levelOff = static_cast<int32_t>(cacheID) * static_cast<int32_t>(levelStride);
        const uint16_t repeatTime = static_cast<uint16_t>(Bn3dCeilDiv(laneN, kRepF32U16));
        __ubuf__ float* cachePtr = reinterpret_cast<__ubuf__ float*>(cacheBuf_.Get<float>().GetPhyAddr());
        asc_vf_call<Bn3dDoCachingVfImpl>(cachePtr, laneN, levelStride, levelOff, repeatTime, cacheID);
    }

    // ── Scaled-reduction guard helpers (retest#74 hole-2) ──
    // Non-finite detection reads the root lanes directly from the scalar side (NaN fails both <= FLT_MAX
    // comparisons, so every non-finite lane is caught); runs once per A-chunk only on the slow path check.
    __aicore__ inline bool RootNonFinite(uint32_t levelStride, uint32_t laneN)
    {
        const int32_t rootOff = static_cast<int32_t>(cacheCount_ - 1) * static_cast<int32_t>(levelStride);
        Bn3dVfToScalarSync(); // tree-root stores from the normal pass must be visible to the scalar read
        auto root = cacheBuf_.Get<float>();
        for (uint32_t i = 0; i < laneN; ++i) {
            const float v = root.GetValue(static_cast<uint32_t>(rootOff) + i);
            if (!(v >= -kXNormFltMax && v <= kXNormFltMax)) {
                return true; // NaN (all compares false) or +-Inf
            }
        }
        return false;
    }

    // Magnitude scan: redo the per-chunk elementwise chain (not the reduction), copy |finite term| into the
    // dead preInBuf_ tile, reduce per-A-lane max with the same AR/RA srcShape the main ReduceSum uses (dst =
    // cache root level, the scan pass builds no tree so the whole cacheBuf is idle), accumulate the running
    // per-lane max into cache level 0, and fold the global max on the scalar side once at the end.
    __aicore__ inline float ScanMaxLoop(int32_t processIdx, int64_t chunkGmOff, int64_t aLen)
    {
        __ubuf__ float* preRes = reinterpret_cast<__ubuf__ float*>(preReduceResult_.Get<float>().GetPhyAddr());
        __ubuf__ float* preResTail = reinterpret_cast<__ubuf__ float*>(preReduceResultTail_.Get<float>().GetPhyAddr());
        __ubuf__ float* scanTmp = reinterpret_cast<__ubuf__ float*>(preInBuf_.Get<float>().GetPhyAddr());
        const uint32_t laneA = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign);
        const uint32_t levelStride = static_cast<uint32_t>(Bn3dCeilAlign(laneA, kUbBlockF32));
        const int32_t rootOff = static_cast<int32_t>(cacheCount_ - 1) * static_cast<int32_t>(levelStride);
        __ubuf__ float* maxAcc = reinterpret_cast<__ubuf__ float*>(cacheBuf_.Get<float>().GetPhyAddr());
        __ubuf__ float* chunkMax = maxAcc + rootOff;
        const uint32_t totalElems = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign * td_->rUbFactorAlign *
                                                          td_->innerRProdAlign);
        const uint16_t repeatTime = static_cast<uint16_t>(Bn3dCeilDiv(totalElems, kRepF32U16));
        const uint16_t accRep = static_cast<uint16_t>(Bn3dCeilDiv(laneA, kRepF32U16));

        AscendC::Mutex::Lock<PIPE_V>(mutexId_);
        asc_vf_call<Bn3dDuplicateVfImpl<float>>(maxAcc, 0.0f, laneA, accRep);
        AscendC::Mutex::Unlock<PIPE_V>(mutexId_);

        for (int64_t rIdx = 0; rIdx < bisectionPos_; ++rIdx) {
            int64_t rOuterIdx[MAX_PATTERN_RANK] = {0};
            int64_t rChunkIdxMain = 0, rLenMain = 0;
            const int64_t rOffMain = UnravelRLoop(rIdx, rOuterIdx, rChunkIdxMain, rLenMain);
            ProcessOneRChunk(processIdx, chunkGmOff + rOffMain, aLen, rLenMain, preRes);

            if (rIdx < bisectionTail_) {
                int64_t rOuterIdxTail[MAX_PATTERN_RANK] = {0};
                int64_t rChunkIdxTail = 0, rLenTail = 0;
                const int64_t rOffTail = UnravelRLoop(rIdx + bisectionPos_, rOuterIdxTail, rChunkIdxTail, rLenTail);
                ProcessOneRChunk(processIdx, chunkGmOff + rOffTail, aLen, rLenTail, preResTail);

                AscendC::Mutex::Lock<PIPE_V>(mutexId_);
                MergeTmpBufVf(preRes, preResTail);
                AscendC::Mutex::Unlock<PIPE_V>(mutexId_);
            }

            AscendC::Mutex::Lock<PIPE_V>(mutexId_);
            asc_vf_call<Bn3dAbsFiniteVfImpl>(preRes, scanTmp, totalElems, repeatTime);
            if (isTailR_) {
                uint32_t srcShape[kReduceShapeDim] = {
                    laneA, static_cast<uint32_t>(td_->rUbFactorAlign * td_->innerRProdAlign)};
                AscendC::ReduceMax<float, AscendC::Pattern::Reduce::AR, /*isReuseSource=*/false>(
                    cacheBuf_.Get<float>()[rootOff], preInBuf_.Get<float>(), preReduceResultTail_.Get<uint8_t>(),
                    srcShape, /*srcInnerPad=*/true);
            } else {
                uint32_t srcShape[kReduceShapeDim] = {static_cast<uint32_t>(td_->rUbFactorAlign * td_->innerRProdAlign),
                                                      laneA};
                AscendC::ReduceMax<float, AscendC::Pattern::Reduce::RA, /*isReuseSource=*/false>(
                    cacheBuf_.Get<float>()[rootOff], preInBuf_.Get<float>(), preReduceResultTail_.Get<uint8_t>(),
                    srcShape, /*srcInnerPad=*/true);
            }
            asc_vf_call<Bn3dMaxVfImpl>(maxAcc, chunkMax, laneA, accRep);
            AscendC::Mutex::Unlock<PIPE_V>(mutexId_);
        }
        Bn3dVfToScalarSync(); // vector maxAcc stores must be visible before the scalar fold below
        float maxSoFar = 0.0f;
        for (uint32_t i = 0; i < laneA; ++i) {
            const float v = cacheBuf_.Get<float>().GetValue(i);
            if (v > maxSoFar) {
                maxSoFar = v;
            }
        }
        return maxSoFar;
    }

    // Scaled redo of the full reduction: same chunk pipeline, but preOut is scaled by an exact power of two
    // before entering ReduceSum/DoCaching, so no partial sum saturates.
    __aicore__ inline void ScaledReduceLoop(int32_t processIdx, int64_t chunkGmOff, int64_t aLen, float scaleDown)
    {
        __ubuf__ float* preRes = reinterpret_cast<__ubuf__ float*>(preReduceResult_.Get<float>().GetPhyAddr());
        __ubuf__ float* preResTail = reinterpret_cast<__ubuf__ float*>(preReduceResultTail_.Get<float>().GetPhyAddr());
        const uint32_t laneA = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign);
        const uint32_t levelStride = static_cast<uint32_t>(Bn3dCeilAlign(laneA, kUbBlockF32));
        const uint32_t totalElems = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign * td_->rUbFactorAlign *
                                                          td_->innerRProdAlign);
        const uint16_t repeatTime = static_cast<uint16_t>(Bn3dCeilDiv(totalElems, kRepF32U16));
        for (int64_t rIdx = 0; rIdx < bisectionPos_; ++rIdx) {
            int64_t rOuterIdx[MAX_PATTERN_RANK] = {0};
            int64_t rChunkIdxMain = 0, rLenMain = 0;
            const int64_t rOffMain = UnravelRLoop(rIdx, rOuterIdx, rChunkIdxMain, rLenMain);
            ProcessOneRChunk(processIdx, chunkGmOff + rOffMain, aLen, rLenMain, preRes);

            if (rIdx < bisectionTail_) {
                int64_t rOuterIdxTail[MAX_PATTERN_RANK] = {0};
                int64_t rChunkIdxTail = 0, rLenTail = 0;
                const int64_t rOffTail = UnravelRLoop(rIdx + bisectionPos_, rOuterIdxTail, rChunkIdxTail, rLenTail);
                ProcessOneRChunk(processIdx, chunkGmOff + rOffTail, aLen, rLenTail, preResTail);

                AscendC::Mutex::Lock<PIPE_V>(mutexId_);
                MergeTmpBufVf(preRes, preResTail);
                AscendC::Mutex::Unlock<PIPE_V>(mutexId_);
            }

            const uint16_t cacheID = Bn3dGetCacheID(rIdx);
            const int32_t levelOff = static_cast<int32_t>(cacheID) * static_cast<int32_t>(levelStride);

            AscendC::Mutex::Lock<PIPE_V>(mutexId_);
            asc_vf_call<Bn3dMulsVfImpl>(preRes, preRes, scaleDown, totalElems, repeatTime);
            if (isTailR_) {
                uint32_t srcShape[kReduceShapeDim] = {
                    laneA, static_cast<uint32_t>(td_->rUbFactorAlign * td_->innerRProdAlign)};
                AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, /*isReuseSource=*/true>(
                    cacheBuf_.Get<float>()[levelOff], preReduceResult_.Get<float>(),
                    preReduceResultTail_.Get<uint8_t>(), srcShape, /*srcInnerPad=*/true);
            } else {
                uint32_t srcShape[kReduceShapeDim] = {static_cast<uint32_t>(td_->rUbFactorAlign * td_->innerRProdAlign),
                                                      laneA};
                AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, /*isReuseSource=*/true>(
                    cacheBuf_.Get<float>()[levelOff], preReduceResult_.Get<float>(),
                    preReduceResultTail_.Get<uint8_t>(), srcShape, /*srcInnerPad=*/true);
            }
            DoCachingVf(cacheID);
            AscendC::Mutex::Unlock<PIPE_V>(mutexId_);
        }
    }

    // Scale the rebuilt tree root back by 2^shift (exact power of two; overflow of the true value lands on
    // the correct +-Inf, cancellation-free finite values are restored losslessly).
    __aicore__ inline void RootRescaleMuls(int32_t rootLevel, uint32_t levelStride, uint32_t laneN, int32_t shift)
    {
        const int32_t rootOff = rootLevel * static_cast<int32_t>(levelStride);
        const uint16_t repeatTime = static_cast<uint16_t>(Bn3dCeilDiv(laneN, kRepF32U16));
        __ubuf__ float* root = reinterpret_cast<__ubuf__ float*>(cacheBuf_.Get<float>().GetPhyAddr()) + rootOff;
        AscendC::Mutex::Lock<PIPE_V>(mutexId_);
        asc_vf_call<Bn3dMulsVfImpl>(root, root, Bn3dPow2i(shift), laneN, repeatTime);
        AscendC::Mutex::Unlock<PIPE_V>(mutexId_);
    }

    // ── ExtensionPad / BurstPad clear (sum reducer, fp32) ──
    __aicore__ inline void ClearChunkExtensionVf(__ubuf__ float* base, int64_t rLen)
    {
        if (rLen >= td_->rUbFactor) {
            return;
        }
        if (isTailR_) {
            const uint32_t aBundleEntries = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign);
            const uint32_t innerRPA = static_cast<uint32_t>(td_->innerRProdAlign);
            const uint32_t rLenInner = static_cast<uint32_t>(rLen) * innerRPA;
            const uint32_t extStart = static_cast<uint32_t>(Bn3dCeilAlign(rLenInner, kUbBlockF32));
            const uint32_t aStride = static_cast<uint32_t>(td_->rUbFactorAlign) * innerRPA;
            if (extStart >= aStride) {
                return;
            }
            const uint32_t extLanes = aStride - extStart;
            const uint32_t repPerA = static_cast<uint32_t>(Bn3dCeilDiv(extLanes, kRepF32));
            asc_vf_call<Bn3dClearChunkExtTailRVfImpl>(base, extStart, aStride, extLanes,
                                                      static_cast<uint16_t>(aBundleEntries),
                                                      static_cast<uint16_t>(repPerA));
        } else {
            const uint32_t cellElems = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign *
                                                             td_->innerRProdAlign);
            const uint32_t startElem = static_cast<uint32_t>(rLen) * cellElems;
            const uint32_t totalClear = (static_cast<uint32_t>(td_->rUbFactor) - static_cast<uint32_t>(rLen)) *
                                        cellElems;
            const uint32_t repCount = static_cast<uint32_t>(Bn3dCeilDiv(totalClear, kRepF32));
            asc_vf_call<Bn3dClearChunkExtTailAVfImpl>(base, startElem, totalClear, static_cast<uint16_t>(repCount));
        }
    }
    __aicore__ inline void ClearInnerBurstTailPadVf(__ubuf__ float* base, int64_t rLen)
    {
        const uint32_t bsInput = kUbBlockBytes / static_cast<uint32_t>(sizeof(DT));
        const int32_t lastR = LastRAxis();
        const uint32_t validR = (td_->rSplitIdx == lastR) ? static_cast<uint32_t>(rLen) :
                                                            static_cast<uint32_t>(td_->axisShape[lastR]);
        if (validR % bsInput == 0) {
            return;
        }
        const uint32_t rowStride = (td_->rSplitIdx == lastR) ?
                                       static_cast<uint32_t>(td_->rUbFactorAlign * td_->innerRProdAlign) :
                                       static_cast<uint32_t>(
                                           Bn3dCeilAlign(td_->axisShape[lastR], static_cast<int64_t>(bsInput)));
        const uint32_t rowCnt = (td_->rSplitIdx == lastR) ?
                                    static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign) :
                                    static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign * td_->rUbFactorAlign *
                                                          td_->innerRProdAlign) /
                                        rowStride;
        const uint32_t padEndInRow = static_cast<uint32_t>(Bn3dCeilAlign(validR, static_cast<int64_t>(bsInput)));
        const uint32_t partialBlockIdx = validR / kUbBlockF32;
        const uint32_t partialStartInBlock = validR % kUbBlockF32;
        const uint32_t padEnd = padEndInRow - partialBlockIdx * kUbBlockF32;
        asc_vf_call<Bn3dClearInnerBurstTailPadVfImpl>(
            base, static_cast<uint16_t>(rowCnt), static_cast<int32_t>(rowStride),
            static_cast<int32_t>(partialBlockIdx * kUbBlockF32), padEnd, partialStartInBlock);
    }

    // ── CopyIn: grads/x DataCopyPad + Loop transpose装入 -> preInBuf_ (SLOT_005) ──
    __aicore__ inline int32_t BuildUBAxes(int64_t aLen, int64_t rLen, Bn3dUBAxisDesc out[])
    {
        int32_t k = 0;
        const int32_t lastA = LastAAxis();
        const int32_t lastR = LastRAxis();
        const int64_t bsElem = static_cast<int64_t>(kUbBlockBytes) / static_cast<int64_t>(sizeof(DT));
        if (isTailR_) {
            for (int32_t i = td_->axisNum - 1; i >= td_->rSplitIdx; --i) {
                if (i % kAxisInterval != 1) {
                    continue;
                }
                int64_t actual, padded;
                if (i == td_->rSplitIdx) {
                    actual = rLen;
                    padded = td_->rUbFactorAlign;
                } else if (i == lastR) {
                    actual = td_->axisShape[i];
                    padded = Bn3dCeilAlign(actual, bsElem);
                } else {
                    actual = td_->axisShape[i];
                    padded = actual;
                }
                out[k++] = Bn3dUBAxisDesc{i, actual, padded, td_->axisStride[i]};
            }
            for (int32_t i = td_->axisNum - 1; i >= td_->aSplitIdx; --i) {
                if (i % kAxisInterval != 0) {
                    continue;
                }
                int64_t actual, padded;
                if (i == td_->aSplitIdx) {
                    actual = aLen;
                    padded = td_->aUbFactor;
                } else {
                    actual = td_->axisShape[i];
                    padded = actual;
                }
                out[k++] = Bn3dUBAxisDesc{i, actual, padded, td_->axisStride[i]};
            }
        } else {
            for (int32_t i = td_->axisNum - 1; i >= td_->aSplitIdx; --i) {
                if (i % kAxisInterval != 0) {
                    continue;
                }
                int64_t actual, padded;
                if (i == td_->aSplitIdx) {
                    actual = aLen;
                    padded = td_->aUbFactor;
                } else if (i == lastA) {
                    actual = td_->axisShape[i];
                    padded = Bn3dCeilAlign(actual, bsElem);
                } else {
                    actual = td_->axisShape[i];
                    padded = actual;
                }
                out[k++] = Bn3dUBAxisDesc{i, actual, padded, td_->axisStride[i]};
            }
            for (int32_t i = td_->axisNum - 1; i >= td_->rSplitIdx; --i) {
                if (i % kAxisInterval != 1) {
                    continue;
                }
                int64_t actual, padded;
                if (i == td_->rSplitIdx) {
                    actual = rLen;
                    padded = td_->rUbFactorAlign;
                } else {
                    actual = td_->axisShape[i];
                    padded = actual;
                }
                out[k++] = Bn3dUBAxisDesc{i, actual, padded, td_->axisStride[i]};
            }
        }
        return k;
    }
    __aicore__ inline void DoCopyInTile(const AscendC::GlobalTensor<DT>& srcGm, int64_t baseGmOff, int64_t aLen,
                                        int64_t rLen)
    {
        Bn3dUBAxisDesc ubAxes[MAX_PATTERN_RANK];
        const int32_t axisCnt = BuildUBAxes(aLen, rLen, ubAxes);
        const int64_t dtBytes = static_cast<int64_t>(sizeof(DT));

        DataCopyExtParams ext;
        LoopModeParams lp;
        ext.blockLen = static_cast<uint32_t>(ubAxes[0].actualNum * dtBytes);
        DataCopyPadExtParams<DT> padParams{false, 0, 0, 0};
        const int64_t copyPadBytes = Bn3dCeilAlign(static_cast<int64_t>(ext.blockLen),
                                                   static_cast<int64_t>(kUbBlockBytes));
        const int64_t target0Bytes = ubAxes[0].paddedNum * dtBytes;
        ext.dstStride = (target0Bytes - copyPadBytes) / static_cast<int64_t>(kUbBlockBytes);

        int64_t srcStrideBytes = 0;
        if (axisCnt > 1) {
            ext.blockCount = static_cast<uint16_t>(ubAxes[1].actualNum);
            // ext.srcStride is a uint32 field: the byte stride between blocks must fit
            // uint32. Compute it in int64 first, then narrow explicitly.
            srcStrideBytes = ubAxes[1].gmStride * dtBytes - static_cast<int64_t>(ext.blockLen);
            ext.srcStride = static_cast<uint32_t>(srcStrideBytes);
        } else {
            ext.blockCount = 1;
            ext.srcStride = 0;
        }
        // A byte stride outside [0, 0xFFFFFFFF] cannot be expressed by the hardware
        // stride field: fold the ubAxes[1] block loop into a software loop with int64
        // offsets. Positive overflow is a true stride >= 2^32; a negative value can
        // only arise when ubAxes[1].gmStride * dtBytes wraps int64 (inner GM extent
        // beyond ~2^61 elements), so both int64-overflow directions divert here.
        const bool srcStrideOverflow = (axisCnt > 1) && (srcStrideBytes > 0xFFFFFFFFLL || srcStrideBytes < 0);

        int64_t ubStride[MAX_PATTERN_RANK] = {0};
        ubStride[0] = dtBytes;
        for (int32_t i = 1; i < axisCnt; ++i) {
            ubStride[i] = ubStride[i - 1] * ubAxes[i - 1].paddedNum;
        }

        if (axisCnt > 2) {
            lp.loop1Size = static_cast<uint32_t>(ubAxes[2].actualNum);
            lp.loop1SrcStride = static_cast<uint64_t>(ubAxes[2].gmStride) * static_cast<uint64_t>(dtBytes);
            lp.loop1DstStride = static_cast<uint64_t>(ubStride[2]);
            lp.loop2Size = 1;
        }
        if (axisCnt > 3) {
            lp.loop2Size = static_cast<uint32_t>(ubAxes[3].actualNum);
            lp.loop2SrcStride = static_cast<uint64_t>(ubAxes[3].gmStride) * static_cast<uint64_t>(dtBytes);
            lp.loop2DstStride = static_cast<uint64_t>(ubStride[3]);
        }

        const bool useLoopMode = (axisCnt > 2);
        if (useLoopMode) {
            SetLoopModePara(lp, DataCopyMVType::OUT_TO_UB);
        }

        int64_t outerProd = 1;
        for (int32_t k = 4; k < axisCnt; ++k) {
            outerProd *= ubAxes[k].actualNum;
        }
        auto preInLocal = preInBuf_.Get<DT>();
        for (int64_t flat = 0; flat < outerProd; ++flat) {
            int64_t addGm = 0, addUbBytes = 0, cur = flat;
            for (int32_t k = 4; k < axisCnt; ++k) {
                const int64_t sz = ubAxes[k].actualNum;
                const int64_t ix = cur % sz;
                cur /= sz;
                addGm += ix * ubAxes[k].gmStride;
                addUbBytes += ix * ubStride[k];
            }
            if (srcStrideOverflow) {
                // Software block loop: per-block copy with explicit int64 GM/UB offsets.
                // Source block step = ubAxes[1].gmStride elements (= blockLen + srcStride);
                // destination block step = target0Bytes bytes, the same layout the
                // hardware block loop lays out via dstStride.
                DataCopyExtParams seg = ext;
                seg.blockCount = 1;
                seg.srcStride = 0;
                seg.dstStride = 0;
                const int64_t blockCnt = static_cast<int64_t>(ubAxes[1].actualNum);
                for (int64_t b = 0; b < blockCnt; ++b) {
                    const int64_t srcOff = baseGmOff + addGm + b * ubAxes[1].gmStride;
                    const int64_t dstBytes = addUbBytes + b * target0Bytes;
                    DataCopyPad(preInLocal[dstBytes / dtBytes], srcGm[srcOff], seg, padParams);
                }
            } else {
                DataCopyPad(preInLocal[addUbBytes / dtBytes], srcGm[baseGmOff + addGm], ext, padParams);
            }
        }
        if (useLoopMode) {
            ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
        }
    }

    // ── CopyOut: cacheBuf tree root (fp32 identity) -> diff_offset / diff_scale GM ──
    __aicore__ inline void CopyOut(int32_t processIdx, int64_t outerOutOff, int64_t aLen)
    {
        const uint32_t laneA = static_cast<uint32_t>(td_->aUbFactor * td_->innerAProdAlign);
        const uint32_t levelStride = static_cast<uint32_t>(Bn3dCeilAlign(laneA, kUbBlockF32));
        const int32_t rootOff = static_cast<int32_t>(cacheCount_ - 1) * static_cast<int32_t>(levelStride);
        auto rootLocal = cacheBuf_.Get<float>()[rootOff];

        const int64_t innerAProd = InnerAProd();
        DataCopyExtParams outParams;
        if (isTailR_) {
            outParams.blockLen = static_cast<uint32_t>(aLen * innerAProd * static_cast<int64_t>(sizeof(float)));
            outParams.blockCount = 1;
        } else {
            const int32_t lastA = LastAAxis();
            const int64_t lastASize = td_->axisShape[lastA];
            if (td_->aSplitIdx == lastA) {
                outParams.blockLen = static_cast<uint32_t>(aLen * static_cast<int64_t>(sizeof(float)));
                outParams.blockCount = 1;
            } else {
                outParams.blockLen = static_cast<uint32_t>(lastASize * static_cast<int64_t>(sizeof(float)));
                outParams.blockCount = static_cast<uint16_t>(aLen * innerAProd / lastASize);
            }
        }
        outParams.srcStride = 0;
        outParams.dstStride = 0;
        if (processIdx == 0) {
            DataCopyPad(diffOffsetGm_[outerOutOff], rootLocal, outParams);
        } else {
            DataCopyPad(diffScaleGm_[outerOutOff], rootLocal, outParams);
        }
    }

    const BN3DTrainingUpdateGradTilingData* td_ = nullptr;
    bool isTailR_ = false;
    int64_t rSplitChunkCnt_ = 0;
    int64_t bisectionPos_ = 0;
    int64_t bisectionTail_ = 0;
    int64_t cacheCount_ = 0;
    int64_t rTotal_ = 1;
    int64_t outStride_[MAX_PATTERN_RANK] = {0};

    GlobalTensor<DT> gradsGm_, xGm_;
    GlobalTensor<float> batchMeanGm_, batchVarianceGm_, diffScaleGm_, diffOffsetGm_;
    TPipe* pipe_ = nullptr;
    TBuf<QuePosition::VECCALC> meanBcBuf_;           // SLOT_000
    TBuf<QuePosition::VECCALC> varBuf_;              // SLOT_004 (variance tile -> x_centered tile, p_scale)
    TBuf<QuePosition::VECCALC> preInBuf_;            // SLOT_005
    TBuf<QuePosition::VECCALC> invStdBuf_;           // SLOT_006
    TBuf<QuePosition::VECCALC> xNormBuf_;            // SLOT_007
    TBuf<QuePosition::VECCALC> preReduceResult_;     // SLOT_002
    TBuf<QuePosition::VECCALC> preReduceResultTail_; // SLOT_003 (+ ReduceSum sharedTmp)
    TBuf<QuePosition::VECCALC> cacheBuf_;            // SLOT_001
    uint8_t mutexId_ = 0;
};

#endif // BN3D_TRAINING_UPDATE_GRAD_BASE_KERNEL_H_
