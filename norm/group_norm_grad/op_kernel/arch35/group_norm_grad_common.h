/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file group_norm_grad_common.h
 * \brief
 */
#ifndef GROUP_NORM_GRAD_COMMON_H
#define GROUP_NORM_GRAD_COMMON_H
#pragma once

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "../../norm_common/reduce_common_regbase.h"

namespace GroupNormGrad {
using namespace AscendC;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadDist;
using AscendC::Reg::LoadUnAlignPre;
using AscendC::Reg::LocalMemBar;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::MemType;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreDist;
using AscendC::Reg::StoreUnAlignPost;
using AscendC::Reg::UnalignRegForLoad;
using AscendC::Reg::UnalignRegForStore;
using AscendC::Reg::UpdateMask;
using namespace NormCommon;
using namespace NormCommon::NormCommonRegbase;

constexpr int DOUBLE_BUFFER = 2;
constexpr int TRIPLE_BUFFER = 3;

__aicore__ inline constexpr uint32_t GetVRegSize() { return Ops::Base::GetVRegSize(); }

__aicore__ inline constexpr uint32_t GetUbBlockSize() { return Ops::Base::GetUbBlockSize(); }

constexpr static AscendC::Reg::CastTrait castTraitB162B32 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr static AscendC::Reg::CastTrait castTraitB322B16 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

template <typename T>
__aicore__ inline void LoadTwoTensorForDtypeT(__ubuf__ T* src1, __ubuf__ T* src2, RegTensor<float>& dst1,
                                              RegTensor<float>& dst2, MaskReg& dst1Preg, MaskReg& dst2Preg,
                                              uint32_t src1Offset, uint32_t src2Offset)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> xFp16Q;
        RegTensor<half> xFp16R;
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(xFp16Q, ((__ubuf__ half*)(src1) + (src1Offset)));
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(xFp16R, ((__ubuf__ half*)(src2) + (src2Offset)));
        Cast<float, half, castTraitB162B32>(dst1, xFp16Q, dst1Preg);
        Cast<float, half, castTraitB162B32>(dst2, xFp16R, dst2Preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> xFp16Q;
        RegTensor<bfloat16_t> xFp16R;
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xFp16Q, ((__ubuf__ bfloat16_t*)(src1) + (src1Offset)));
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xFp16R, ((__ubuf__ bfloat16_t*)(src2) + (src2Offset)));
        Cast<float, bfloat16_t, castTraitB162B32>(dst1, xFp16Q, dst1Preg);
        Cast<float, bfloat16_t, castTraitB162B32>(dst2, xFp16R, dst2Preg);
    } else {
        LoadAlign(dst1, ((__ubuf__ float*)(src1) + (src1Offset)));
        LoadAlign(dst2, ((__ubuf__ float*)(src2) + (src2Offset)));
    }
}

template <typename T>
__aicore__ inline void LoadOneTensorForDtypeT(__ubuf__ T* input, RegTensor<float>& dst, MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> xFp16;
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(xFp16, ((__ubuf__ half*)(input) + (offset)));
        Cast<float, half, castTraitB162B32>(dst, xFp16, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> xBf16;
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xBf16, ((__ubuf__ bfloat16_t*)(input) + (offset)));
        Cast<float, bfloat16_t, castTraitB162B32>(dst, xBf16, preg);
    } else {
        LoadAlign(dst, ((__ubuf__ float*)(input) + (offset)));
    }
}

// 同上重载，偏移由 AddrReg 给出
template <typename T>
__aicore__ inline void LoadOneTensorForDtypeT(__ubuf__ T* input, RegTensor<float>& dst, MaskReg& preg,
                                              Reg::AddrReg addrReg)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> xFp16;
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(xFp16, (__ubuf__ half*)(input), addrReg);
        Cast<float, half, castTraitB162B32>(dst, xFp16, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> xBf16;
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xBf16, (__ubuf__ bfloat16_t*)(input), addrReg);
        Cast<float, bfloat16_t, castTraitB162B32>(dst, xBf16, preg);
    } else {
        LoadAlign(dst, (__ubuf__ float*)(input), addrReg);
    }
}

template <typename T>
__aicore__ inline void LoadUnAlignOneTensor(__ubuf__ T*& input, RegTensor<float>& dst, UnalignRegForLoad& uSrc,
                                            MaskReg& preg, uint32_t postUpdateStride)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> xFp16;
        RegTensor<half> xFp16UnPack;
        LoadUnAlign(xFp16, uSrc, input, postUpdateStride);
        UnPack((RegTensor<uint32_t>&)xFp16UnPack, (RegTensor<uint16_t>&)xFp16);
        Cast<float, half, castTraitB162B32>(dst, xFp16UnPack, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> xBf16;
        RegTensor<bfloat16_t> xBf16UnPack;
        LoadUnAlign(xBf16, uSrc, input, postUpdateStride);
        UnPack((RegTensor<uint32_t>&)xBf16UnPack, (RegTensor<uint16_t>&)xBf16);
        Cast<float, bfloat16_t, castTraitB162B32>(dst, xBf16UnPack, preg);
    } else {
        LoadUnAlign(dst, uSrc, input, postUpdateStride);
    }
}

template <typename T>
__aicore__ inline void StoreOneTensorForDtypeT(__ubuf__ T* output, RegTensor<float>& src, MaskReg& preg,
                                               uint32_t offset)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> xFp16;
        Cast<half, float, castTraitB322B16>(xFp16, src, preg);
        StoreAlign<half, StoreDist::DIST_PACK_B32>(((__ubuf__ half*)(output) + offset), xFp16, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> xBf16;
        Cast<bfloat16_t, float, castTraitB322B16>(xBf16, src, preg);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(output + offset, xBf16, preg);
    } else {
        StoreAlign(output + offset, src, preg);
    }
}

// 同上重载（store 侧），偏移由 AddrReg 给出
template <typename T>
__aicore__ inline void StoreOneTensorForDtypeT(__ubuf__ T* output, RegTensor<float>& src, MaskReg& preg,
                                               Reg::AddrReg addrReg)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> xFp16;
        Cast<half, float, castTraitB322B16>(xFp16, src, preg);
        StoreAlign<half, StoreDist::DIST_PACK_B32>((__ubuf__ half*)(output), xFp16, addrReg, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> xBf16;
        Cast<bfloat16_t, float, castTraitB322B16>(xBf16, src, preg);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(output, xBf16, addrReg, preg);
    } else {
        StoreAlign(output, src, addrReg, preg);
    }
}

template <typename T>
__aicore__ inline void StoreUnAlignOneTensor(__ubuf__ T*& output, RegTensor<float>& src, UnalignRegForStore& uValue,
                                             MaskReg& preg, uint32_t postUpdateStride)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> xFp16;
        RegTensor<half> xFp16Pack;
        Cast<half, float, castTraitB322B16>(xFp16, src, preg);
        Pack((RegTensor<uint16_t>&)xFp16Pack, (RegTensor<uint32_t>&)xFp16);
        StoreUnAlign(output, xFp16Pack, uValue, postUpdateStride);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> xBf16;
        RegTensor<bfloat16_t> xBf16Pack;
        Cast<bfloat16_t, float, castTraitB322B16>(xBf16, src, preg);
        Pack((RegTensor<uint16_t>&)xBf16Pack, (RegTensor<uint32_t>&)xBf16);
        StoreUnAlign(output, xBf16Pack, uValue, postUpdateStride);
    } else {
        StoreUnAlign(output, src, uValue, postUpdateStride);
    }
}

template <typename T>
__aicore__ inline void VFCastFloat2T(const __ubuf__ T* ubAddrOut, const __ubuf__ float* ubAddrIn, const uint32_t length,
                                     const uint32_t vecLen)
{
    uint16_t loopCnt = CeilDiv(length, vecLen);
    __VEC_SCOPE__
    {
        __ubuf__ float* srcAddr = (__ubuf__ float*)ubAddrIn;
        __ubuf__ T* dstAddr = (__ubuf__ T*)ubAddrOut;
        uint32_t sregMask = (uint32_t)length;
        MaskReg preg;
        uint32_t sregvl = (uint32_t)vecLen;
        RegTensor<float> vregF32;
        RegTensor<half> vregB16;
        RegTensor<bfloat16_t> vregBF16;
        Reg::AddrReg aSrc; // fp32 源
        Reg::AddrReg aDst; // T 目标

        for (uint16_t i = 0; i < loopCnt; ++i) {
            preg = UpdateMask<float>(sregMask);
            aSrc = Reg::CreateAddrReg<float>(i, sregvl);
            aDst = Reg::CreateAddrReg<T>(i, sregvl);
            if constexpr (IsSameType<T, half>::value) {
                LoadAlign(vregF32, srcAddr, aSrc);
                Cast<half, float, castTraitB322B16>(vregB16, vregF32, preg);
                StoreAlign<half, StoreDist::DIST_PACK_B32>(dstAddr, vregB16, aDst, preg);
            } else if constexpr (IsSameType<T, bfloat16_t>::value) {
                LoadAlign(vregF32, srcAddr, aSrc);
                Cast<bfloat16_t, float, castTraitB322B16>(vregBF16, vregF32, preg);
                StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dstAddr, vregBF16, aDst, preg);
            }
        }
    }
}

template <typename T>
__aicore__ inline void VFCastT2Float(const __ubuf__ float* ubAddrOut, const __ubuf__ T* ubAddrIn, const uint32_t length,
                                     const uint32_t vecLen)
{
    __ubuf__ T* srcAddr = (__ubuf__ T*)ubAddrIn;
    __ubuf__ float* dstAddr = (__ubuf__ float*)ubAddrOut;
    uint16_t loopCnt = CeilDiv(length, vecLen);
    __VEC_SCOPE__
    {
        uint32_t sregMask = (uint32_t)length;
        MaskReg preg;
        uint32_t sregvl = (uint32_t)vecLen;
        RegTensor<float> vregF32;
        RegTensor<half> vregB16;
        RegTensor<bfloat16_t> vregBF16;
        Reg::AddrReg aSrc; // T 源
        Reg::AddrReg aDst; // fp32 目标

        for (uint16_t i = 0; i < loopCnt; ++i) {
            preg = UpdateMask<float>(sregMask);
            aSrc = Reg::CreateAddrReg<T>(i, sregvl);
            aDst = Reg::CreateAddrReg<float>(i, sregvl);
            if constexpr (IsSameType<T, half>::value) {
                LoadAlign<half, LoadDist::DIST_UNPACK_B16>(vregB16, srcAddr, aSrc);
                Cast<float, half, castTraitB162B32>(vregF32, vregB16, preg);
                StoreAlign(dstAddr, vregF32, aDst, preg);
            } else if constexpr (IsSameType<T, bfloat16_t>::value) {
                LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(vregBF16, srcAddr, aSrc);
                Cast<float, bfloat16_t, castTraitB162B32>(vregF32, vregBF16, preg);
                StoreAlign(dstAddr, vregF32, aDst, preg);
            }
        }
    }
}

/*
  dbeta = reduceSum(dy)
  dgamma = reduceSum(dy * x)
*/
template <typename T>
__aicore__ inline void VFComputeDbetaDs(const LocalTensor<T>& x, const LocalTensor<T>& dy,
                                        const LocalTensor<float>& dbeta, const LocalTensor<float>& dgamma,
                                        uint32_t eleNumPerC, uint32_t vecLen, uint32_t storeBaseOffset,
                                        uint16_t loopCount)
{
    __ubuf__ T* ubX = (__ubuf__ T*)x.GetPhyAddr();
    __ubuf__ T* ubDy = (__ubuf__ T*)dy.GetPhyAddr();
    __ubuf__ float* ubDbeta = (__ubuf__ float*)dbeta.GetPhyAddr();
    __ubuf__ float* ubDgamma = (__ubuf__ float*)dgamma.GetPhyAddr();
    uint16_t repeatTimes = CeilDiv(eleNumPerC, vecLen);
    __ubuf__ T* curUbX;
    __ubuf__ T* curUbDy;

    __VEC_SCOPE__
    {
        UnalignRegForLoad uSrcX;
        UnalignRegForLoad uSrcDy;
        RegTensor<float> vregDbeta;
        RegTensor<float> vregDgamma;
        RegTensor<float> tempDbeta;
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        MaskReg preg;
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
        for (uint16_t idx = 0; idx < loopCount; idx++) {
            uint32_t sreg = (uint32_t)eleNumPerC;
            uint32_t sregvl = (uint32_t)vecLen;
            uint32_t ubOffSet = idx * eleNumPerC;
            curUbX = ubX + ubOffSet;
            curUbDy = ubDy + ubOffSet;
            Duplicate(vregDbeta, 0, pregAll);
            Duplicate(vregDgamma, 0, pregAll);
            LoadUnAlignPre(uSrcX, curUbX);
            LoadUnAlignPre(uSrcDy, curUbDy);
            for (uint16_t i = 0; i < (uint16_t)repeatTimes; ++i) {
                preg = UpdateMask<float>(sreg);
                LoadUnAlignOneTensor<T>(curUbX, vregX, uSrcX, preg, sregvl);
                LoadUnAlignOneTensor<T>(curUbDy, vregDy, uSrcDy, preg, sregvl);
                MulDstAdd(vregX, vregDy, vregDgamma, preg);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
                Add<float, AscendC::Reg::MaskMergeMode::MERGING>(vregDbeta, vregDbeta, vregDy, preg);
#else
                Add(tempDbeta, vregDbeta, vregDy, preg);
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregDbeta, tempDbeta, preg);
#endif
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregDgamma, vregX, preg);
            }
            Reduce<AscendC::Reg::ReduceType::SUM>(vregDbeta, vregDbeta, pregAll);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubDbeta + storeBaseOffset + idx, vregDbeta, pregMerge);
            Reduce<AscendC::Reg::ReduceType::SUM>(vregDgamma, vregDgamma, pregAll);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubDgamma + storeBaseOffset + idx, vregDgamma,
                                                                 pregMerge);
        }
    }
}

template <typename U>
__aicore__ inline void UpdateCacheStage2Mode2(const LocalTensor<U>& dstTensor, const LocalTensor<U>& srcTensor,
                                              const int64_t cacheId, const int64_t stride, const int64_t count)
{
    uint16_t outerLoopTimes = CeilDiv(static_cast<int64_t>(count * sizeof(U)), static_cast<int64_t>(GetVRegSize()));
    uint16_t innerLoopTimes = cacheId;
    uint32_t outerLoopStride = GetVRegSize() / sizeof(U);
    uint32_t innerLoopStride = stride;
    __ubuf__ U* dst = (__ubuf__ U*)dstTensor.GetPhyAddr();
    __ubuf__ U* cache = (__ubuf__ U*)dstTensor.GetPhyAddr() + cacheId * stride;
    __ubuf__ U* src = (__ubuf__ U*)srcTensor.GetPhyAddr();
    __VEC_SCOPE__
    {
        uint32_t sreg = static_cast<uint32_t>(count);
        RegTensor<U> aReg, bReg;
        MaskReg pMask;
        Reg::AddrReg aSrc;
        Reg::AddrReg aDst;
        for (uint16_t i = 0; i < outerLoopTimes; ++i) {
            pMask = UpdateMask<U>(sreg);
            aSrc = Reg::CreateAddrReg<U>(i, outerLoopStride);
            LoadAlign(aReg, (__ubuf__ U*)src, aSrc);
            for (uint16_t j = 0; j < innerLoopTimes; ++j) {
                aDst = Reg::CreateAddrReg<U>(i, outerLoopStride, j, innerLoopStride);
                LoadAlign(bReg, (__ubuf__ U*)dst, aDst);
                Add<U, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
            }
            StoreAlign((__ubuf__ U*)cache, aReg, aSrc, pMask);
        }
    }
}

__aicore__ inline int64_t GetCacheId(const int64_t idx) { return ScalarGetCountOfValue<1>(idx ^ (idx + 1)) - 1; }

// 不超过value的最近二次幂（0/1/2/4...；value<=1时为0）
__aicore__ inline int64_t FindNearestPower2(const int64_t value)
{
    constexpr int64_t CONST_ONE = 1;
    constexpr int64_t CONST_TWO = 2;
    constexpr int64_t CONST_FOUR = 4;
    constexpr int64_t CONST_SIXTY_THREE = 63;
    if (value <= CONST_ONE) {
        return 0;
    } else if (value <= CONST_TWO) {
        return CONST_ONE;
    } else if (value <= CONST_FOUR) {
        return CONST_TWO;
    } else {
        const int64_t num = value - CONST_ONE;
        const int64_t pow = CONST_SIXTY_THREE - ScalarCountLeadingZero(num);
        return (CONST_ONE << pow);
    }
}

// 每行rSize(<=2*VL)连续元素求和到dst[aSize]，行距stride
__aicore__ inline void LastReduceSumSmallR(const LocalTensor<float>& dstTensor, const LocalTensor<float>& srcTensor,
                                           const int64_t aSize, const int64_t rSize, const int64_t stride)
{
    constexpr int64_t CONST_TWO = 2;
    if (aSize <= 0 || rSize <= 0 || rSize > CONST_TWO * VecLen_) {
        return;
    }
    uint16_t loopTimes = static_cast<uint16_t>(aSize);
    uint32_t strideNum = static_cast<uint32_t>(stride);
    if (rSize <= VecLen_) {
        __VEC_SCOPE__
        {
            __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
            __ubuf__ float* src = (__ubuf__ float*)srcTensor.GetPhyAddr();
            uint32_t count = static_cast<uint32_t>(rSize);
            RegTensor<float> aReg, bReg;
            MaskReg pMask = UpdateMask<float>(count);
            UnalignRegForStore UReg;
            Reg::AddrReg aRow; // 源行偏移
            for (uint16_t i = 0; i < loopTimes; ++i) {
                aRow = Reg::CreateAddrReg<float>(i, strideNum);
                LoadAlign(aReg, (__ubuf__ float*)src, aRow);
                Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pMask);
                StoreUnAlign((__ubuf__ float*&)dst, bReg, UReg, 1);
            }
            StoreUnAlignPost((__ubuf__ float*&)dst, UReg, 0);
        }
    } else {
        __VEC_SCOPE__
        {
            __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
            __ubuf__ float* src0 = (__ubuf__ float*)srcTensor.GetPhyAddr();
            __ubuf__ float* src1 = (__ubuf__ float*)srcTensor.GetPhyAddr() + VecLen_;
            uint32_t count = static_cast<uint32_t>(rSize - VecLen_);
            RegTensor<float> aReg, bReg, cReg;
            UnalignRegForStore UReg;
            MaskReg pMask = UpdateMask<float>(count);
            MaskReg pFull = CreateMask<float, MaskPattern::ALL>();
            Reg::AddrReg aRow;
            for (uint16_t i = 0; i < loopTimes; ++i) {
                aRow = Reg::CreateAddrReg<float>(i, strideNum);
                LoadAlign(aReg, (__ubuf__ float*)src0, aRow);
                LoadAlign(bReg, (__ubuf__ float*)src1, aRow);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, cReg, pMask);
                Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pFull);
                StoreUnAlign((__ubuf__ float*&)dst, bReg, UReg, 1);
            }
            StoreUnAlignPost((__ubuf__ float*&)dst, UReg, 0);
        }
    }
}

// dst[aSize] = 每行rSize元素求和，行距stride
__aicore__ inline void LastReduceSum(const LocalTensor<float>& dstTensor, const LocalTensor<float>& srcTensor,
                                     const LocalTensor<float>& reduceSumTempTensor, const int64_t aSize,
                                     const int64_t rSize, const int64_t stride)
{
    constexpr int64_t CONST_TWO = 2;
    if (aSize <= 0 || rSize <= 0) {
        return;
    }
    if (rSize <= CONST_TWO * VecLen_) {
        LastReduceSumSmallR(dstTensor, srcTensor, aSize, rSize, stride);
        return;
    }
    int64_t ceilVLCount = CeilDiv(rSize, static_cast<int64_t>(VecLen_));
    int64_t floorVLCount = rSize / VecLen_;
    int64_t foldPoint = FindNearestPower2(ceilVLCount);

    uint16_t outerLoopTimes = static_cast<uint16_t>(aSize);
    uint16_t tailFoldLoopTimes = static_cast<uint16_t>(ceilVLCount - floorVLCount);
    uint32_t tailFoldElemCount = static_cast<uint32_t>(rSize - floorVLCount * VecLen_);
    uint16_t mainFoldLoopTimes = static_cast<uint16_t>(floorVLCount - foldPoint);
    uint16_t unFoldLoopTimes = static_cast<uint16_t>(foldPoint + foldPoint - ceilVLCount);
    uint32_t outerLoopStride = static_cast<uint32_t>(stride);
    uint32_t innerLoopStride = VecLen_;
    uint32_t outerLoopDstStride = Aligned(static_cast<int64_t>(foldPoint),
                                          static_cast<int64_t>(BLOCK_BYTES / sizeof(float)));

    int64_t foldSrcBOffset = foldPoint * VecLen_;
    int64_t tailSrcAOffset = mainFoldLoopTimes * VecLen_;
    int64_t tailSrcBOffset = floorVLCount * VecLen_;
    int64_t unFoldSrcOffset = (mainFoldLoopTimes + tailFoldLoopTimes) * VecLen_;

    __VEC_SCOPE__
    {
        __ubuf__ float* dst = (__ubuf__ float*)reduceSumTempTensor.GetPhyAddr();
        __ubuf__ float* foldSrcA = (__ubuf__ float*)srcTensor.GetPhyAddr();
        __ubuf__ float* foldSrcB = (__ubuf__ float*)srcTensor.GetPhyAddr() + foldSrcBOffset;
        __ubuf__ float* tailSrcA = (__ubuf__ float*)srcTensor.GetPhyAddr() + tailSrcAOffset;
        __ubuf__ float* tailSrcB = (__ubuf__ float*)srcTensor.GetPhyAddr() + tailSrcBOffset;
        __ubuf__ float* unFoldSrc = (__ubuf__ float*)srcTensor.GetPhyAddr() + unFoldSrcOffset;
        MaskReg pFull = CreateMask<float, MaskPattern::ALL>();
        UnalignRegForStore UReg;
        uint32_t count = 0;
        RegTensor<float> aReg;
        RegTensor<float> bReg;
        RegTensor<float> cReg;
        RegTensor<float> dReg;
        MaskReg pMask;
        Reg::AddrReg aFold;

        int32_t rowJump = static_cast<int32_t>(outerLoopDstStride) - static_cast<int32_t>(foldPoint);
        for (uint16_t i = 0; i < outerLoopTimes; ++i) {
            for (uint16_t j = 0; j < mainFoldLoopTimes; ++j) {
                aFold = Reg::CreateAddrReg<float>(i, outerLoopStride, j, innerLoopStride);
                LoadAlign(aReg, (__ubuf__ float*)foldSrcA, aFold);
                LoadAlign(bReg, (__ubuf__ float*)foldSrcB, aFold);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pFull);
                Reduce<AscendC::Reg::ReduceType::SUM>(dReg, cReg, pFull);
                StoreUnAlign((__ubuf__ float*&)dst, dReg, UReg, 1);
            }
            for (uint16_t j = 0; j < tailFoldLoopTimes; ++j) {
                count = tailFoldElemCount;
                pMask = UpdateMask<float>(count);
                aFold = Reg::CreateAddrReg<float>(i, outerLoopStride, j, innerLoopStride);
                LoadAlign(aReg, (__ubuf__ float*)tailSrcA, aFold);
                LoadAlign(bReg, (__ubuf__ float*)tailSrcB, aFold);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, cReg, pMask);
                Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pFull);
                StoreUnAlign((__ubuf__ float*&)dst, bReg, UReg, 1);
            }
            for (uint16_t j = 0; j < unFoldLoopTimes; ++j) {
                aFold = Reg::CreateAddrReg<float>(i, outerLoopStride, j, innerLoopStride);
                LoadAlign(aReg, (__ubuf__ float*)unFoldSrc, aFold);
                Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pFull);
                StoreUnAlign((__ubuf__ float*&)dst, bReg, UReg, 1);
            }
            StoreUnAlignPost((__ubuf__ float*&)dst, UReg, rowJump);
        }
    }
    LastReduceSumSmallR(dstTensor, reduceSumTempTensor, aSize, foldPoint, outerLoopDstStride);
}

// cache[cacheID] = src + sum_{j<cacheID} cache[j]
__aicore__ inline void UpdateCache(const LocalTensor<float>& dstTensor, const LocalTensor<float>& srcTensor,
                                   const int64_t cacheID, const int64_t stride, const int64_t count)
{
    uint16_t outerLoopTimes = CeilDiv(static_cast<int64_t>(count * sizeof(float)), static_cast<int64_t>(GetVRegSize()));
    uint16_t innerLoopTimes = static_cast<uint16_t>(cacheID);
    uint32_t outerLoopStride = VecLen_;
    uint32_t innerLoopStride = static_cast<uint32_t>(stride);
    constexpr uint16_t ACCUM_ONE_ROW = 1;
    constexpr uint16_t ACCUM_TWO_ROWS = 2;
    if (innerLoopTimes == ACCUM_ONE_ROW) {
        __VEC_SCOPE__
        {
            __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
            __ubuf__ float* cah = (__ubuf__ float*)dstTensor.GetPhyAddr() + cacheID * stride;
            __ubuf__ float* src = (__ubuf__ float*)srcTensor.GetPhyAddr();
            uint32_t sreg = static_cast<uint32_t>(count);
            RegTensor<float> aReg, bReg;
            MaskReg pMask;
            Reg::AddrReg aRow;
            for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                pMask = UpdateMask<float>(sreg);
                aRow = Reg::CreateAddrReg<float>(i, outerLoopStride);
                LoadAlign(aReg, (__ubuf__ float*)src, aRow);
                LoadAlign(bReg, (__ubuf__ float*)dst, aRow);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
                StoreAlign((__ubuf__ float*)cah, aReg, aRow, pMask);
            }
        }
    } else if (innerLoopTimes == ACCUM_TWO_ROWS) {
        __VEC_SCOPE__
        {
            __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
            __ubuf__ float* dst1 = dst + innerLoopStride;
            __ubuf__ float* cah = (__ubuf__ float*)dstTensor.GetPhyAddr() + cacheID * stride;
            __ubuf__ float* src = (__ubuf__ float*)srcTensor.GetPhyAddr();
            uint32_t sreg = static_cast<uint32_t>(count);
            RegTensor<float> aReg, bReg;
            MaskReg pMask;
            Reg::AddrReg aRow;
            for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                pMask = UpdateMask<float>(sreg);
                aRow = Reg::CreateAddrReg<float>(i, outerLoopStride);
                LoadAlign(aReg, (__ubuf__ float*)src, aRow);
                LoadAlign(bReg, (__ubuf__ float*)dst, aRow);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
                LoadAlign(bReg, (__ubuf__ float*)dst1, aRow);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
                StoreAlign((__ubuf__ float*)cah, aReg, aRow, pMask);
            }
        }
    } else {
        __VEC_SCOPE__
        {
            __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
            __ubuf__ float* cah = (__ubuf__ float*)dstTensor.GetPhyAddr() + cacheID * stride;
            __ubuf__ float* src = (__ubuf__ float*)srcTensor.GetPhyAddr();
            uint32_t sreg = static_cast<uint32_t>(count);
            RegTensor<float> aReg, bReg;
            MaskReg pMask;
            Reg::AddrReg aRow;
            Reg::AddrReg aCache;
            for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                pMask = UpdateMask<float>(sreg);
                aRow = Reg::CreateAddrReg<float>(i, outerLoopStride);
                LoadAlign(aReg, (__ubuf__ float*)src, aRow);
                for (uint16_t j = 0; j < innerLoopTimes; ++j) {
                    aCache = Reg::CreateAddrReg<float>(i, outerLoopStride, j, innerLoopStride);
                    LoadAlign(bReg, (__ubuf__ float*)dst, aCache);
                    Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
                }
                StoreAlign((__ubuf__ float*)cah, aReg, aRow, pMask);
            }
        }
    }
}

// dst[j][i] = src0[j][i] + src1[j][i]，j为mSize行，行距stride
__aicore__ inline void VectorAdd(const LocalTensor<float>& dstTensor, const LocalTensor<float>& src0Tensor,
                                 const LocalTensor<float>& src1Tensor, const int64_t mSize, const int64_t nSize,
                                 const int64_t stride)
{
    if (mSize <= 0 || nSize <= 0) {
        return;
    }
    uint16_t outerLoopTimes = CeilDiv(static_cast<int64_t>(nSize * sizeof(float)), static_cast<int64_t>(GetVRegSize()));
    uint16_t innerLoopTimes = static_cast<uint16_t>(mSize);
    uint32_t outerLoopStride = VecLen_;
    uint32_t innerLoopStride = static_cast<uint32_t>(stride);
    __VEC_SCOPE__
    {
        __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
        __ubuf__ float* src0 = (__ubuf__ float*)src0Tensor.GetPhyAddr();
        __ubuf__ float* src1 = (__ubuf__ float*)src1Tensor.GetPhyAddr();
        uint32_t count = static_cast<uint32_t>(nSize);
        RegTensor<float> aReg, bReg, cReg;
        MaskReg pMask;
        Reg::AddrReg aRow;
        for (uint16_t i = 0; i < outerLoopTimes; ++i) {
            pMask = UpdateMask<float>(count);
            for (uint16_t j = 0; j < innerLoopTimes; ++j) {
                aRow = Reg::CreateAddrReg<float>(i, outerLoopStride, j, innerLoopStride);
                LoadAlign(aReg, (__ubuf__ float*)src0, aRow);
                LoadAlign(bReg, (__ubuf__ float*)src1, aRow);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, cReg, pMask);
                StoreAlign((__ubuf__ float*)dst, aReg, aRow, pMask);
            }
        }
    }
}

// b16 转 fp32（fp32 时为空操作）
template <typename U>
__aicore__ inline void CastToFp32From(const LocalTensor<float>& dstTensor, const LocalTensor<U>& srcTensor,
                                      const int64_t count)
{
    if constexpr (IsSameType<U, half>::value || IsSameType<U, bfloat16_t>::value) {
        __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
        __ubuf__ U* src = (__ubuf__ U*)srcTensor.GetPhyAddr();
        uint16_t innerLoopTimes = CeilDiv(static_cast<int64_t>(count * sizeof(float)),
                                          static_cast<int64_t>(GetVRegSize()));
        __VEC_SCOPE__
        {
            RegTensor<float> fp32Reg;
            RegTensor<U> b16Reg;
            MaskReg pMask;
            uint32_t sreg = static_cast<uint32_t>(count);
            Reg::AddrReg aSrc; // b16 源
            Reg::AddrReg aDst; // fp32 目标
            for (uint16_t j = 0; j < innerLoopTimes; ++j) {
                pMask = UpdateMask<float>(sreg);
                aSrc = Reg::CreateAddrReg<U>(j, VecLen_);
                aDst = Reg::CreateAddrReg<float>(j, VecLen_);
                LoadAlign<U, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(b16Reg, (__ubuf__ U*)src, aSrc);
                Cast<float, U, castTraitB162B32>(fp32Reg, b16Reg, pMask);
                StoreAlign((__ubuf__ float*)dst, fp32Reg, aDst, pMask);
            }
        }
    }
}

// UB内拷贝
__aicore__ inline void CopyUB2UB(const LocalTensor<float>& dstTensor, const LocalTensor<float>& srcTensor,
                                 const int64_t count)
{
    DataCopy(dstTensor, srcTensor,
             Aligned(static_cast<int64_t>(count), static_cast<int64_t>(BLOCK_BYTES / sizeof(float))));
}

// ============================ 统一搬运 ============================

// 1D连续搬入：rowSize个元素
template <typename V>
__aicore__ inline void CopyIn(const LocalTensor<V>& dstTensor, const GlobalTensor<V>& srcTensor, const int64_t rowSize)
{
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = rowSize * sizeof(V);
    DataCopyPadExtParams<V> padParams;
    padParams.isPad = false;
    DataCopyPad(dstTensor, srcTensor, params, padParams);
}

// 2D按行搬入：rowSize行 x colSize列（GM行距srcStride、UB行距dstStride，单位元素）
template <typename V>
__aicore__ inline void CopyIn(const LocalTensor<V>& dstTensor, const GlobalTensor<V>& srcTensor, const int64_t rowSize,
                              const int64_t colSize, const int64_t dstStride, const int64_t srcStride)
{
    DataCopyExtParams params;
    params.blockCount = rowSize;
    params.blockLen = colSize * sizeof(V);
    params.srcStride = srcStride * sizeof(V) - params.blockLen;
    params.dstStride = (dstStride * sizeof(V) -
                        Aligned(static_cast<int64_t>(params.blockLen), static_cast<int64_t>(BLOCK_BYTES))) /
                       BLOCK_BYTES;
    DataCopyPadExtParams<V> padParams;
    padParams.isPad = false;
    DataCopyPad(dstTensor, srcTensor, params, padParams);
}

// 1D连续搬出：rowSize个元素
template <typename V>
__aicore__ inline void CopyOut(const GlobalTensor<V>& dstTensor, const LocalTensor<V>& srcTensor, const int64_t rowSize)
{
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = rowSize * sizeof(V);
    DataCopyPad(dstTensor, srcTensor, params);
}

// 2D按行搬出：rowSize行 x colSize列（GM行距dstStride、UB行距srcStride，单位元素）
template <typename V>
__aicore__ inline void CopyOut(const GlobalTensor<V>& dstTensor, const LocalTensor<V>& srcTensor, const int64_t rowSize,
                               const int64_t colSize, const int64_t dstStride, const int64_t srcStride)
{
    DataCopyExtParams params;
    params.blockCount = rowSize;
    params.blockLen = colSize * sizeof(V);
    params.dstStride = dstStride * sizeof(V) - params.blockLen;
    params.srcStride = (srcStride * sizeof(V) -
                        Aligned(static_cast<int64_t>(params.blockLen), static_cast<int64_t>(BLOCK_BYTES))) /
                       BLOCK_BYTES;
    DataCopyPad(dstTensor, srcTensor, params);
}

} // namespace GroupNormGrad
#endif
