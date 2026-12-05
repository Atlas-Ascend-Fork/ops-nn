/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the 'License').
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file dynamic_quant_regbase_full_load.h
 * \brief
 */
#ifndef DYNAMIC_QUANT_REGBASE_PERCHANNEL_FULL_LOAD_H
#define DYNAMIC_QUANT_REGBASE_PERCHANNEL_FULL_LOAD_H

#include "dynamic_quant_regbase_base.h"
#include "dynamic_quant_regbase_perchannel_base.h"
#include "../inc/kernel_utils.h"

namespace DynamicQuantPerChannel {
using namespace AscendC;
constexpr uint32_t ALIGN_NUMBER_FP32 = 8;
constexpr uint32_t ALIGN_NUMBER_FP16 = 16;
constexpr uint32_t ALIGN_NUMBER_FP8 = 32;
constexpr uint32_t ALIGN_NUMBER_IN4 = 64;

template <typename xDtype, typename yDtype, bool hasSmooth, bool isSymmetrical>
class DynamicQuantRegbasePerChannnelFullLoad {
public:
    __aicore__ inline DynamicQuantRegbasePerChannnelFullLoad(TPipe* pipe) { pPipe = pipe; }
    // 没有group_index输入
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR smooth_scales, GM_ADDR y, GM_ADDR scale, GM_ADDR offset,
                                GM_ADDR workSpace, const DynamicQuantTilingDataArch35* __restrict tilingData);
    __aicore__ inline void Process();

private:
    using yCopyDtype = std::conditional_t<IsSameType<yDtype, int4b_t>::value, uint8_t, yDtype>;
    __aicore__ inline void ParseTilingData(const DynamicQuantTilingDataArch35* tilingData);
    __aicore__ inline void ProcessSingleBlock(int64_t batchBlockIdx, int64_t nBlockIdx, uint32_t bBlockSize,
                                              uint32_t nBlockSize);
    __aicore__ inline void CopyIn(uint32_t bBlockSize, uint32_t nBlockSize, int64_t xOffset, int64_t smoothOffset);
    __aicore__ inline void Compute(uint32_t bBlockSize, uint32_t nBlockSize);
    __aicore__ inline void ComputeVFforSymmetric(__ubuf__ xDtype* inAddr, __ubuf__ xDtype* smoothAddr,
                                                 __ubuf__ yCopyDtype* yAddr, __ubuf__ float* scaleAddr,
                                                 uint32_t bBlockSize, uint32_t nBlockSize);
    __aicore__ inline void ComputeVFforNoSymmetric(__ubuf__ xDtype* inAddr, __ubuf__ xDtype* smoothAddr,
                                                   __ubuf__ yCopyDtype* yAddr, __ubuf__ float* scaleAddr,
                                                   __ubuf__ float* offsetAddr, uint32_t bBlockSize,
                                                   uint32_t nBlockSize);
    __aicore__ inline void CopyOut(uint32_t bBlockSize, uint32_t nBlockSize, int64_t xOffset, int64_t scaleOffset);

    /* ascendc variable */
    TQue<QuePosition::VECIN, USE_BUFFER_NUM> inQueue_;
    TQue<QuePosition::VECIN, USE_BUFFER_NUM> smoothQueue_;
    TQue<QuePosition::VECOUT, USE_BUFFER_NUM> offsetQueue_;
    TQue<QuePosition::VECOUT, USE_BUFFER_NUM> outQueue_;
    TQue<QuePosition::VECOUT, USE_BUFFER_NUM> scaleQueue_;
    TPipe* pPipe = nullptr;
    /* global memory address */
    GlobalTensor<xDtype> inGm, smoothGm;

    GlobalTensor<float> offsetGm, scaleGm;
    GlobalTensor<yCopyDtype> outGm;

    int64_t coreNum_ = 0;
    int64_t headCoreNum_ = 0;
    int64_t totalBatchLen_ = 0;
    int64_t mLen_ = 0;
    int64_t nLen_ = 0;
    uint32_t nBlockSize_ = 0;
    uint32_t nTailBlockSize_ = 0;
    int64_t nBlockNum_ = 0;
    int64_t nBaseLoopNum_ = 0;
    int64_t blockPerHead_ = 0;
    int64_t blockPerTail_ = 0;
    int64_t totalBlockNum_ = 0;
    uint32_t nBaseSize_ = 0;
    int64_t blockIdx = 0;
    int64_t curCoreProcessNum_ = 0;
    int64_t blockStart_ = 0;
    int64_t blockEnd_ = 0;
    uint32_t outBufferSize_ = 0;
    float maxValue = 0.0;
    float maxValueDiv = 0.0;
    float offsetDivValue = 0.0;
    int64_t batchBlockSize_ = 1;
    uint32_t mLen32_ = 0;
    int64_t batchTailBlockSize_ = 1;
    int64_t batchBlockNum_ = 1;
    float dstTypeMax = 0.0;
};

template <typename xDtype, typename yDtype, bool hasSmooth, bool isSymmetrical>
__aicore__ inline void DynamicQuantRegbasePerChannnelFullLoad<xDtype, yDtype, hasSmooth, isSymmetrical>::Init(
    GM_ADDR x, GM_ADDR smooth_scales, GM_ADDR y, GM_ADDR scale, GM_ADDR offset, GM_ADDR workSpace,
    const DynamicQuantTilingDataArch35* __restrict tilingData)
{
    DynamicQuantNDOpt::SetFloatOverflowModeForRegbase<yDtype>();
    ParseTilingData(tilingData);
    blockIdx = GetBlockIdx();
    if (blockIdx >= coreNum_) {
        return;
    }
    SetMaxValue<yDtype>(maxValueDiv, maxValue, offsetDivValue, dstTypeMax);

    // calc params
    curCoreProcessNum_ = blockIdx < headCoreNum_ ? blockPerHead_ : blockPerTail_;
    blockStart_ = blockIdx < headCoreNum_ ? blockIdx * blockPerHead_ :
                                            headCoreNum_ * blockPerHead_ + (blockIdx - headCoreNum_) * blockPerTail_;
    blockEnd_ = blockStart_ + curCoreProcessNum_;

    // init buffers
    inGm.SetGlobalBuffer((__gm__ xDtype*)x);
    outGm.SetGlobalBuffer((__gm__ yCopyDtype*)y);
    scaleGm.SetGlobalBuffer((__gm__ float*)scale);

    if constexpr (hasSmooth) {
        smoothGm.SetGlobalBuffer((__gm__ xDtype*)smooth_scales);
        // smooth_scale is col-wise
        pPipe->InitBuffer(smoothQueue_, USE_BUFFER_NUM, mLen_ * sizeof(xDtype));
    }

    pPipe->InitBuffer(inQueue_, USE_BUFFER_NUM, batchBlockSize_ * mLen_ * nBlockSize_ * sizeof(xDtype));
    pPipe->InitBuffer(outQueue_, USE_BUFFER_NUM, outBufferSize_ * sizeof(yCopyDtype));
    pPipe->InitBuffer(scaleQueue_, USE_BUFFER_NUM, batchBlockSize_ * nBlockSize_ * sizeof(float));
    if constexpr (isSymmetrical == false) {
        offsetGm.SetGlobalBuffer((__gm__ float*)offset);
        pPipe->InitBuffer(offsetQueue_, USE_BUFFER_NUM, batchBlockSize_ * nBlockSize_ * sizeof(float));
    }
}

template <typename xDtype, typename yDtype, bool hasSmooth, bool isSymmetrical>
__aicore__ inline void
DynamicQuantRegbasePerChannnelFullLoad<xDtype, yDtype, hasSmooth, isSymmetrical>::ParseTilingData(
    const DynamicQuantTilingDataArch35* tilingData)
{
    coreNum_ = tilingData->coreNum;
    headCoreNum_ = tilingData->headCoreNum;
    totalBatchLen_ = tilingData->totalBatchLen;
    mLen_ = tilingData->mLen;
    mLen32_ = static_cast<uint32_t>(tilingData->mLen);
    nLen_ = tilingData->nLen;
    nBlockSize_ = tilingData->nBlockSize;
    nTailBlockSize_ = tilingData->nTailBlockSize;
    nBlockNum_ = tilingData->nBlockNum;
    nBaseSize_ = tilingData->nBaseSize;
    nBaseLoopNum_ = tilingData->nBaseLoopNum;
    blockPerHead_ = tilingData->blockPerHead;
    blockPerTail_ = tilingData->blockPerTail;
    totalBlockNum_ = tilingData->totalBlockNum;
    batchBlockSize_ = tilingData->batchBlockSize;
    batchTailBlockSize_ = tilingData->batchTailBlockSize;
    batchBlockNum_ = tilingData->batchBlockNum;
    dstTypeMax = tilingData->dstTypeMax;
    if constexpr (IsSameType<yDtype, int4b_t>::value) {
        outBufferSize_ = static_cast<uint32_t>(batchBlockSize_ * mLen_ * nBlockSize_ / 2);
    } else {
        outBufferSize_ = static_cast<uint32_t>(batchBlockSize_ * mLen_ * nBlockSize_);
    }
}

template <typename xDtype, typename yDtype, bool hasSmooth, bool isSymmetrical>
__aicore__ inline void DynamicQuantRegbasePerChannnelFullLoad<xDtype, yDtype, hasSmooth, isSymmetrical>::Process()
{
    if (blockIdx >= coreNum_) {
        return;
    }
    for (int64_t i = blockStart_; i < blockEnd_; i++) {
        int64_t nBlockIdx = i / batchBlockNum_;
        int64_t batchBlockIdx = i - nBlockIdx * batchBlockNum_;
        uint32_t nBlockSize = (nBlockIdx + 1) == nBlockNum_ ? nTailBlockSize_ : nBlockSize_;
        uint32_t bBlockSize = static_cast<uint32_t>((batchBlockIdx + 1) == batchBlockNum_ ? batchTailBlockSize_ :
                                                                                            batchBlockSize_);
        ProcessSingleBlock(batchBlockIdx, nBlockIdx, bBlockSize, nBlockSize);
    }
}

template <typename xDtype, typename yDtype, bool hasSmooth, bool isSymmetrical>
__aicore__ inline void
DynamicQuantRegbasePerChannnelFullLoad<xDtype, yDtype, hasSmooth, isSymmetrical>::ProcessSingleBlock(
    int64_t batchBlockIdx, int64_t nBlockIdx, uint32_t bBlockSize, uint32_t nBlockSize)
{
    int64_t xOffset = batchBlockIdx * batchBlockSize_ * nLen_ * mLen_ + nBlockIdx * nBlockSize_;
    int64_t smoothOffset = 0;
    int64_t scaleOffset = batchBlockIdx * batchBlockSize_ * nLen_ + nBlockIdx * nBlockSize_;
    CopyIn(bBlockSize, nBlockSize, xOffset, smoothOffset);
    Compute(bBlockSize, nBlockSize);
    CopyOut(bBlockSize, nBlockSize, xOffset, scaleOffset);
}

template <typename xDtype, typename yDtype, bool hasSmooth, bool isSymmetrical>
__aicore__ inline void DynamicQuantRegbasePerChannnelFullLoad<xDtype, yDtype, hasSmooth, isSymmetrical>::CopyIn(
    uint32_t bBlockSize, uint32_t nBlockSize, int64_t xOffset, int64_t smoothOffset)
{
    uint8_t copyPadNumPerRow = ops::CeilAlign<int64_t>(nBlockSize, ALIGN_NUMBER_FP16) - nBlockSize;
    LocalTensor<xDtype> inLocal = inQueue_.AllocTensor<xDtype>();
    DataCopyExtParams copyParams = {static_cast<uint16_t>(mLen32_ * bBlockSize),
                                    static_cast<uint32_t>(nBlockSize * sizeof(xDtype)),
                                    static_cast<int64_t>((nLen_ - nBlockSize) * sizeof(xDtype)), 0, 0};
    DataCopyPadExtParams<xDtype> padParams{true, 0, copyPadNumPerRow, 0};
    DataCopyPad(inLocal, inGm[xOffset], copyParams, padParams);
    inQueue_.EnQue(inLocal);
    if constexpr (hasSmooth) {
        LocalTensor<xDtype> smoothLocal = smoothQueue_.AllocTensor<xDtype>();
        DataCopyExtParams smoothCopyParams = {1, static_cast<uint32_t>(mLen_ * sizeof(xDtype)), 0, 0, 0};
        DataCopyPadExtParams<xDtype> smoothPadParams{true, 0, 0, 0};
        DataCopyPad(smoothLocal, smoothGm[smoothOffset], smoothCopyParams, smoothPadParams);
        smoothQueue_.EnQue(smoothLocal);
    }
}

template <typename xDtype, typename yDtype, bool hasSmooth, bool isSymmetrical>
__aicore__ inline void DynamicQuantRegbasePerChannnelFullLoad<xDtype, yDtype, hasSmooth, isSymmetrical>::Compute(
    uint32_t bBlockSize, uint32_t nBlockSize)
{
    LocalTensor<xDtype> inLocal = inQueue_.DeQue<xDtype>();
    __ubuf__ xDtype* inAddr = (__ubuf__ xDtype*)inLocal.GetPhyAddr();
    __ubuf__ xDtype* smoothAddr{nullptr};
    LocalTensor<xDtype> smoothLocal;
    LocalTensor<yCopyDtype> outLocal = outQueue_.AllocTensor<yCopyDtype>();
    LocalTensor<float> scaleLocal = scaleQueue_.AllocTensor<float>();

    if constexpr (hasSmooth) {
        smoothLocal = smoothQueue_.DeQue<xDtype>();
        smoothAddr = (__ubuf__ xDtype*)smoothLocal.GetPhyAddr();
    }
    __ubuf__ yCopyDtype* outAddr = (__ubuf__ yCopyDtype*)outLocal.GetPhyAddr();
    __ubuf__ float* scaleAddr = (__ubuf__ float*)scaleLocal.GetPhyAddr();
    __ubuf__ float* offsetAddr;

    LocalTensor<float> offsetLocal;
    if constexpr (isSymmetrical == false) {
        offsetLocal = offsetQueue_.AllocTensor<float>();
        offsetAddr = (__ubuf__ float*)offsetLocal.GetPhyAddr();
    }
    if constexpr (isSymmetrical)
        ComputeVFforSymmetric(inAddr, smoothAddr, outAddr, scaleAddr, bBlockSize, nBlockSize);
    else
        ComputeVFforNoSymmetric(inAddr, smoothAddr, outAddr, scaleAddr, offsetAddr, bBlockSize, nBlockSize);

    outQueue_.EnQue(outLocal);
    scaleQueue_.EnQue(scaleLocal);
    if constexpr (hasSmooth) {
        smoothQueue_.FreeTensor(smoothLocal);
    }
    if constexpr (isSymmetrical == false) {
        offsetQueue_.EnQue(offsetLocal);
    }
    inQueue_.FreeTensor(inLocal);
}

template <typename xDtype, typename yDtype, bool hasSmooth, bool isSymmetrical>
__aicore__ inline void
DynamicQuantRegbasePerChannnelFullLoad<xDtype, yDtype, hasSmooth, isSymmetrical>::ComputeVFforSymmetric(
    __ubuf__ xDtype* inAddr, __ubuf__ xDtype* smoothAddr, __ubuf__ yCopyDtype* yAddr, __ubuf__ float* scaleAddr,
    uint32_t bBlockSize, uint32_t nBlockSize)
{
    uint32_t nSizeScale = static_cast<uint32_t>(ops::CeilAlign<int64_t>(nBlockSize, ALIGN_NUMBER_FP32));
    uint32_t nSize = static_cast<uint32_t>(ops::CeilAlign<int64_t>(nBlockSize, ALIGN_NUMBER_FP16));
    uint32_t nSizeOut = static_cast<uint32_t>(ops::CeilAlign<int64_t>(nBlockSize, ALIGN_NUMBER_FP8));
    if constexpr (IsSameType<yDtype, int4b_t>::value) {
        nSizeOut = static_cast<uint32_t>(ops::CeilAlign<int64_t>(nBlockSize, ALIGN_NUMBER_IN4));
    }
    uint16_t mLoopNum = static_cast<uint16_t>(mLen32_);
    uint16_t nLoopNum = static_cast<uint16_t>(ops::CeilDiv<int64_t>(nSize, REG_LEN));
    uint16_t baBlockSize = static_cast<uint16_t>(bBlockSize);
    __VEC_SCOPE__
    {
        Reg::RegTensor<xDtype> vregIn;
        Reg::RegTensor<float> vregInFp32;
        Reg::RegTensor<xDtype> vregSmooth;
        Reg::RegTensor<float> vregSmoothFp32;
        Reg::RegTensor<float> vregAbs;
        Reg::RegTensor<float> vregOutScale;
        Reg::RegTensor<float> vregColMax;
        Reg::RegTensor<int16_t> vregCastI16;
        Reg::RegTensor<half> vregCastF16;
        Reg::RegTensor<yCopyDtype> vregOut;
        Reg::RegTensor<float> vregOutFp32;
        Reg::RegTensor<float> vregMaxFactor;
        // scale 是每列一个常量，在 m 循环内不变。循环外求倒数，循环内用
        // 「乘法 + Markstein 修正」得到与 0 ULP 除法逐位一致的结果。
        Reg::RegTensor<float> vregScaleRecip;
        Reg::RegTensor<float> vregNegScale;
        Reg::RegTensor<float> vregQuot;
        Reg::RegTensor<float> vregOne;
        Reg::MaskReg preg0;
        Reg::MaskReg pregAll = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::MaskReg pregH = Reg::CreateMask<float, Reg::MaskPattern::H>();
        Reg::Duplicate<float>(vregMaxFactor, maxValueDiv, pregAll);
        Reg::Duplicate<float>(vregOne, 1.0f, pregAll);
        for (uint16_t bIdx = 0; bIdx < baBlockSize; bIdx++) {
            uint32_t sregN = nSize;
            for (uint16_t i = 0; i < nLoopNum; i++) {
                preg0 = Reg::UpdateMask<float>(sregN);
                Reg::Duplicate<float>(vregColMax, NEG_INFINITY, preg0);
                for (uint16_t j = 0; j < mLoopNum; j++) {
                    Reg::LoadAlign<xDtype, Reg::LoadDist::DIST_UNPACK_B16>(
                        vregIn, (__ubuf__ xDtype*)(inAddr + i * REG_LEN + j * nSize + bIdx * mLen32_ * nSize));
                    Reg::Cast<float, xDtype, castTraitB16ToB32>(vregInFp32, vregIn, preg0);
                    if constexpr (hasSmooth) {
                        Reg::LoadAlign<xDtype, Reg::LoadDist::DIST_BRC_B16>(vregSmooth,
                                                                            (__ubuf__ xDtype*)(smoothAddr + j));
                        Reg::Cast<float, xDtype, castTraitB16ToB32>(vregSmoothFp32, vregSmooth, preg0);
                        Reg::Mul<float>(vregInFp32, vregInFp32, vregSmoothFp32, preg0);
                    }
                    Reg::Abs<float>(vregAbs, vregInFp32, preg0);
                    Reg::Max<float>(vregColMax, vregAbs, vregColMax, preg0);
                }
                Reg::Mul(vregOutScale, vregColMax, vregMaxFactor, preg0);
                // 每列只做一次 0 ULP 除法，得到倒数与 -scale，供 m 循环内做 Markstein 修正除法
                Reg::Div<float, &divHighPrecisionMode>(vregScaleRecip, vregOne, vregOutScale, preg0);
                Reg::Muls(vregNegScale, vregOutScale, -1.0f, preg0);
                for (uint16_t k = 0; k < mLoopNum; k++) {
                    auto addr = yAddr + i * REG_LEN + (bIdx * mLoopNum + k) * nSizeOut;
                    Reg::LoadAlign<xDtype, Reg::LoadDist::DIST_UNPACK_B16>(
                        vregIn, (__ubuf__ xDtype*)(inAddr + i * REG_LEN + k * nSize + bIdx * mLen32_ * nSize));
                    Reg::Cast<float, xDtype, castTraitB16ToB32>(vregInFp32, vregIn, preg0);
                    if constexpr (hasSmooth) {
                        Reg::LoadAlign<xDtype, Reg::LoadDist::DIST_BRC_B16>(vregSmooth,
                                                                            (__ubuf__ xDtype*)(smoothAddr + k));
                        Reg::Cast<float, xDtype, castTraitB16ToB32>(vregSmoothFp32, vregSmooth, preg0);
                        Reg::Mul<float>(vregInFp32, vregInFp32, vregSmoothFp32, preg0);
                    }
                    // Markstein 修正除法：q0 = x*recip，rem = x - q0*scale（FMA，单次舍入），q = q0 + rem*recip
                    // 结果与 0 ULP 除法逐位一致，默认 Div 非 0ULP，商差 1ulp 时 round 后 y 差 1
                    Reg::Mul<float>(vregQuot, vregInFp32, vregScaleRecip, preg0);
                    Reg::MulAddDst<float>(vregInFp32, vregQuot, vregNegScale, preg0);
                    Reg::MulAddDst<float>(vregQuot, vregInFp32, vregScaleRecip, preg0);
                    CastToDstType<yDtype, yCopyDtype>(vregQuot, vregOut, preg0);
                    if constexpr (IsSameType<yDtype, int4b_t>::value) {
                        addr = yAddr + (i * REG_LEN + (bIdx * mLen32_ + k) * nSizeOut) / 2;
                        Reg::StoreAlign<yCopyDtype, Reg::StoreDist::DIST_PACK4_B32>(addr, vregOut, pregH);
                    } else {
                        Reg::StoreAlign<yCopyDtype, Reg::StoreDist::DIST_PACK4_B32>(addr, vregOut, preg0);
                    }
                }
                Reg::StoreAlign<float>((__ubuf__ float*)(scaleAddr + i * REG_LEN + bIdx * nSizeScale), vregOutScale,
                                       preg0);
            }
        }
    }
}

template <typename xDtype, typename yDtype, bool hasSmooth, bool isSymmetrical>
__aicore__ inline void
DynamicQuantRegbasePerChannnelFullLoad<xDtype, yDtype, hasSmooth, isSymmetrical>::ComputeVFforNoSymmetric(
    __ubuf__ xDtype* inAddr, __ubuf__ xDtype* smoothAddr, __ubuf__ yCopyDtype* yAddr, __ubuf__ float* scaleAddr,
    __ubuf__ float* offsetAddr, uint32_t bBlockSize, uint32_t nBlockSize)
{
    uint32_t nSizeScale = static_cast<uint32_t>(ops::CeilAlign<int64_t>(nBlockSize, ALIGN_NUMBER_FP32));
    uint32_t nSize = static_cast<uint32_t>(ops::CeilAlign<int64_t>(nBlockSize, ALIGN_NUMBER_FP16));
    uint32_t nSizeOut = static_cast<uint32_t>(ops::CeilAlign<int64_t>(nBlockSize, ALIGN_NUMBER_FP8));
    if constexpr (IsSameType<yDtype, int4b_t>::value) {
        nSizeOut = static_cast<uint32_t>(ops::CeilAlign<int64_t>(nBlockSize, ALIGN_NUMBER_IN4));
    }
    uint16_t mLoopNum = static_cast<uint16_t>(mLen32_);
    uint16_t nLoopNum = static_cast<uint16_t>(ops::CeilDiv<int64_t>(nSize, REG_LEN));
    uint16_t baBlockSize = static_cast<uint16_t>(bBlockSize);

    __VEC_SCOPE__
    {
        Reg::RegTensor<xDtype> vregIn;
        Reg::RegTensor<float> vregInFp32;
        Reg::RegTensor<xDtype> vregSmooth;
        Reg::RegTensor<float> vregSmoothFp32;
        Reg::RegTensor<float> vregResult;
        Reg::RegTensor<float> vregOutScale;
        Reg::RegTensor<float> vregColMax;
        Reg::RegTensor<float> vregColMin;
        Reg::RegTensor<float> vregDivScale;
        Reg::RegTensor<float> vregOffset;
        Reg::RegTensor<float> vregMaxFactor;
        Reg::RegTensor<int16_t> vregCastI16;
        Reg::RegTensor<half> vregCastF16;
        Reg::RegTensor<yCopyDtype> vregOut;
        Reg::RegTensor<float> vregOutFp32;
        Reg::RegTensor<float> vregDiv;
        Reg::RegTensor<float> vregOffsetDivVal;
        Reg::MaskReg preg0;
        Reg::MaskReg pregAll = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::MaskReg pregH = Reg::CreateMask<float, Reg::MaskPattern::H>();
        Reg::Duplicate<float>(vregMaxFactor, maxValue, pregAll);

        Reg::Duplicate<float>(vregOffsetDivVal, offsetDivValue, pregAll);

        for (uint16_t bIdx = 0; bIdx < baBlockSize; bIdx++) {
            uint32_t sregN = nSize;
            for (uint16_t i = 0; i < nLoopNum; i++) {
                preg0 = Reg::UpdateMask<float>(sregN);
                Reg::Duplicate<float>(vregColMax, NEG_INFINITY, preg0);
                Reg::Duplicate<float>(vregColMin, POS_INFINITY, preg0);
                for (uint16_t j = 0; j < mLoopNum; j++) {
                    Reg::LoadAlign<xDtype, Reg::LoadDist::DIST_UNPACK_B16>(
                        vregIn, (__ubuf__ xDtype*)(inAddr + i * REG_LEN + (j + bIdx * mLen32_) * nSize));
                    Reg::Cast<float, xDtype, castTraitB16ToB32>(vregInFp32, vregIn, preg0);
                    if constexpr (hasSmooth) {
                        Reg::LoadAlign<xDtype, Reg::LoadDist::DIST_BRC_B16>(vregSmooth,
                                                                            (__ubuf__ xDtype*)(smoothAddr + j));
                        Reg::Cast<float, xDtype, castTraitB16ToB32>(vregSmoothFp32, vregSmooth, preg0);
                        Reg::Mul<float>(vregInFp32, vregInFp32, vregSmoothFp32, preg0);
                    }
                    Reg::Max<float>(vregColMax, vregInFp32, vregColMax, preg0);
                    Reg::Min<float>(vregColMin, vregInFp32, vregColMin, preg0);
                }
                Reg::Sub(vregResult, vregColMax, vregColMin, preg0);
                Reg::Mul(vregOutScale, vregResult, vregOffsetDivVal, preg0);
                Reg::Div<float, &divHighPrecisionMode>(vregDivScale, vregColMax, vregOutScale, preg0);
                Reg::Sub<float>(vregOffset, vregMaxFactor, vregDivScale, preg0);

                for (uint16_t k = 0; k < mLoopNum; k++) {
                    auto addr = yAddr + i * REG_LEN + (k + bIdx * mLen32_) * nSizeOut;
                    Reg::LoadAlign<xDtype, Reg::LoadDist::DIST_UNPACK_B16>(
                        vregIn, (__ubuf__ xDtype*)(inAddr + i * REG_LEN + (k + bIdx * mLen_) * nSize));
                    Reg::Cast<float, xDtype, castTraitB16ToB32>(vregInFp32, vregIn, preg0);
                    if constexpr (hasSmooth) {
                        Reg::LoadAlign<xDtype, Reg::LoadDist::DIST_BRC_B16>(vregSmooth,
                                                                            (__ubuf__ xDtype*)(smoothAddr + k));
                        Reg::Cast<float, xDtype, castTraitB16ToB32>(vregSmoothFp32, vregSmooth, preg0);
                        Reg::Mul<float>(vregInFp32, vregInFp32, vregSmoothFp32, preg0);
                    }
                    Reg::Div<float, &divHighPrecisionMode>(vregDiv, vregInFp32, vregOutScale, preg0);
                    Reg::Add<float>(vregOutFp32, vregDiv, vregOffset, preg0);

                    CastToDstType<yDtype, yCopyDtype>(vregOutFp32, vregOut, preg0);
                    if constexpr (IsSameType<yDtype, int4b_t>::value) {
                        addr = yAddr + (i * REG_LEN + (k + bIdx * mLen32_) * nSizeOut) / 2;
                        Reg::StoreAlign<yCopyDtype, Reg::StoreDist::DIST_PACK4_B32>(addr, vregOut, pregH);
                    } else {
                        Reg::StoreAlign<yCopyDtype, Reg::StoreDist::DIST_PACK4_B32>(addr, vregOut, preg0);
                    }
                }
                Reg::StoreAlign<float>((__ubuf__ float*)scaleAddr + i * REG_LEN + bIdx * nSizeScale, vregOutScale,
                                       preg0);
                Reg::StoreAlign<float>((__ubuf__ float*)offsetAddr + i * REG_LEN + bIdx * nSizeScale, vregOffset,
                                       preg0);
            }
        }
    }
}

template <typename xDtype, typename yDtype, bool hasSmooth, bool isSymmetrical>
__aicore__ inline void DynamicQuantRegbasePerChannnelFullLoad<xDtype, yDtype, hasSmooth, isSymmetrical>::CopyOut(
    uint32_t bBlockSize, uint32_t nBlockSize, int64_t xOffset, int64_t scaleOffset)
{
    LocalTensor<yCopyDtype> yLocal = outQueue_.DeQue<yCopyDtype>();
    LocalTensor<float> scaleLocal = scaleQueue_.DeQue<float>();
    DataCopyExtParams scaleCopyParams{static_cast<uint16_t>(bBlockSize),
                                      static_cast<uint32_t>(nBlockSize * sizeof(float)), 0,
                                      static_cast<int64_t>((nLen_ - nBlockSize) * sizeof(float)), 0};
    DataCopyPad(scaleGm[scaleOffset], scaleLocal, scaleCopyParams);

    LocalTensor<float> offsetLocal;
    if constexpr (isSymmetrical == false) {
        offsetLocal = offsetQueue_.DeQue<float>();
        DataCopyPad(offsetGm[scaleOffset], offsetLocal, scaleCopyParams);
        offsetQueue_.FreeTensor(offsetLocal);
    }
    DataCopyExtParams copyParams{static_cast<uint16_t>(mLen32_ * bBlockSize),
                                 static_cast<uint32_t>(nBlockSize * sizeof(yCopyDtype)), 0,
                                 static_cast<int64_t>((nLen_ - nBlockSize) * sizeof(yCopyDtype)), 0};
    if constexpr (IsSameType<yDtype, int4b_t>::value) {
        copyParams.blockLen = copyParams.blockLen >> 1;
        copyParams.dstStride = copyParams.dstStride >> 1;
        DataCopyPad(outGm[xOffset / 2], yLocal, copyParams);
    } else {
        DataCopyPad(outGm[xOffset], yLocal, copyParams);
    }
    outQueue_.FreeTensor(yLocal);
    scaleQueue_.FreeTensor(scaleLocal);
}

} // namespace DynamicQuantPerChannel
#endif // DYNAMIC_QUANT_REGBASE_PERCHANNEL_FULL_LOAD_H
