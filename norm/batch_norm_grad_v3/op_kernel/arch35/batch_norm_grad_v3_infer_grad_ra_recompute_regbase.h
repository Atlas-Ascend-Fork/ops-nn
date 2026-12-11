/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file batch_norm_grad_v3_infer_grad_ra_recompute_regbase.h
 * \brief
 */

#ifndef __BATCH_NORM_GRAD_V3_INFER_GRAD_RA_RECOMPUTE_REGBASE_H__
#define __BATCH_NORM_GRAD_V3_INFER_GRAD_RA_RECOMPUTE_REGBASE_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "batch_norm_grad_v3_infer_grad_common.h"

namespace BNGV3InferGradRARecompute {
using namespace BatchNormGradV3;
BNG_V3_INFER_GRAD_COMMON_USINGS;
using AscendC::Reg::LocalMemBar;
using AscendC::Reg::MemType;

// Inference copy of the RA recompute training kernel. dbeta/dgamma keep the training computation;
// rstd comes from running_var and dx is dy * rstd * gamma, so the dx pass no longer reloads x.
template <typename DY_TYPE, typename WEIGHT_TYPE, typename MEAN_TYPE, typename VAR_TYPE, int BUFFER_NUM = 1>
class BatchNormGradV3InferGradRARecompute {
public:
    int64_t outputMask_ = OUTPUT_MASK_ALL;

    __aicore__ inline BatchNormGradV3InferGradRARecompute(TPipe* pipe) { pipe_ = pipe; }

    __aicore__ inline void Init(__gm__ uint8_t* dy, __gm__ uint8_t* x, __gm__ uint8_t* runningMean,
                                __gm__ uint8_t* runningVar, __gm__ uint8_t* gamma, __gm__ uint8_t* dx,
                                __gm__ uint8_t* dgamma, __gm__ uint8_t* dbeta, __gm__ uint8_t* workspace,
                                const BatchNormGradV3InferGradRARecomputeTilingData* tilingData)
    {
        outputMask_ = tilingData->outputMask;
        if (outputMask_ == OUTPUT_MASK_NONE) {
            return;
        }
        epsilon_ = tilingData->epsilon;
        needDx_ = (outputMask_ & OUTPUT_MASK_DX) != OUTPUT_MASK_NONE;
        // dgamma 依赖 x，dbias 只依赖 dy：未请求的输出连输入带计算一起跳过。
        needDgamma_ = (outputMask_ & OUTPUT_MASK_DGAMMA) != OUTPUT_MASK_NONE;
        needDbeta_ = (outputMask_ & OUTPUT_MASK_DBETA) != OUTPUT_MASK_NONE;
        const BatchNormGradV3BaseTilingData& baseTilingData = tilingData->baseTilingData;
        rDim_ = baseTilingData.r1Dim;
        aDim_ = baseTilingData.aDim;
        numBlocks = tilingData->numBlocks;
        mainBlockCount = tilingData->mainBlockCount;
        mainBlockFactor = tilingData->mainBlockFactor;
        tailBlockFactor = tilingData->tailBlockFactor;
        blockFactor = GetBlockIdx() >= mainBlockCount ? tailBlockFactor : mainBlockFactor;

        aLoopFactor = tilingData->aLoopFactor;
        aLoopFactorAligned = tilingData->aLoopFactorAligned;
        aLoopTimes = blockFactor / aLoopFactor;
        aLoopTail = blockFactor - aLoopTimes * aLoopFactor;
        rLoopFactor = tilingData->rLoopFactor;
        rLoopTimes = tilingData->rLoopTimes;
        rLoopTail = tilingData->rLoopTail;

        binaryFoldPoint = tilingData->binaryFoldPoint;
        binaryBlockCount = tilingData->binaryBlockCount;
        binaryTailBlock = tilingData->binaryTailBlock;
        cacheBufferCount = tilingData->cacheBufferCount;
        reciprocal = tilingData->reciprocal;
        resultCacheId = GetCacheID(binaryFoldPoint - 1);

        // init gm tensor
        int64_t offset = tilingData->mainBlockFactor * GetBlockIdx();
        dyGm_.SetGlobalBuffer((__gm__ DY_TYPE*)dy + offset);
        xGm_.SetGlobalBuffer((__gm__ DY_TYPE*)x + offset);
        meanGm_.SetGlobalBuffer((__gm__ MEAN_TYPE*)runningMean + offset);
        runningVarGm_.SetGlobalBuffer((__gm__ VAR_TYPE*)runningVar + offset);
        gammaGm_.SetGlobalBuffer((__gm__ WEIGHT_TYPE*)gamma + offset);
        dxGm_.SetGlobalBuffer((__gm__ DY_TYPE*)dx + offset);
        dgammaGm_.SetGlobalBuffer((__gm__ WEIGHT_TYPE*)dgamma + offset);
        dbetaGm_.SetGlobalBuffer((__gm__ WEIGHT_TYPE*)dbeta + offset);

        // init queue
        int64_t feat_bytes = rLoopFactor * aLoopFactorAligned * sizeof(float);
        int64_t para_bytes = aLoopFactorAligned * sizeof(float);
        feat_bytes = RoundUpOneBlock(feat_bytes);
        para_bytes = RoundUpOneBlock(para_bytes);
        pipe_->InitBuffer(dyInQue_, BUFFER_NUM, feat_bytes);
        pipe_->InitBuffer(xInQue_, BUFFER_NUM, feat_bytes);
        pipe_->InitBuffer(meanInQue_, BUFFER_NUM, para_bytes);
        pipe_->InitBuffer(rstdInQue_, BUFFER_NUM, para_bytes);
        pipe_->InitBuffer(gammaInQue_, BUFFER_NUM, para_bytes);
        pipe_->InitBuffer(dxOutQue_, BUFFER_NUM, feat_bytes);
        pipe_->InitBuffer(dbetaOutQue_, BUFFER_NUM, para_bytes * cacheBufferCount);
        pipe_->InitBuffer(dgammaOutQue_, BUFFER_NUM, para_bytes * cacheBufferCount);
    }

    __aicore__ inline void Process()
    {
        if (outputMask_ == OUTPUT_MASK_NONE) {
            return;
        }
        if (GetBlockIdx() >= numBlocks) {
            return;
        }

        for (int64_t i = 0; i < aLoopTimes; ++i) {
            ProcessOneRAFactor(i * aLoopFactor, aLoopFactor);
        }
        if (aLoopTail > 0) {
            ProcessOneRAFactor(aLoopTimes * aLoopFactor, aLoopTail);
        }
    }

public:
    __aicore__ inline void ProcessMainBlock(int64_t baseOffset, int64_t binaryLoopIdx, int64_t rLength, int64_t aLength)
    {
        int64_t offset = baseOffset + binaryLoopIdx * rLoopFactor * aDim_;
        dyMain = dyInQue_.template AllocTensor<float>();
        if (needDgamma_) {
            xMain = xInQue_.template AllocTensor<float>();
        }

        dyFold = dyInQue_.template AllocTensor<float>();
        LocalTensor<DY_TYPE> dyFoldType = dyFold.template ReinterpretCast<DY_TYPE>();
        CopyIn(dyFoldType, dyGm_[offset], rLength, aLength, aLoopFactorAligned, aDim_);
        dyInQue_.EnQue(dyFold);
        dyFold = dyInQue_.template DeQue<float>();

        if (needDgamma_) {
            xFold = xInQue_.template AllocTensor<float>();
            LocalTensor<DY_TYPE> xFoldType = xFold.template ReinterpretCast<DY_TYPE>();
            CopyIn(xFoldType, xGm_[offset], rLength, aLength, aLoopFactorAligned, aDim_);
            xInQue_.EnQue(xFold);
            xFold = xInQue_.template DeQue<float>();
        }

        meanTensor = meanInQue_.template AllocTensor<float>();
        CopyIn<MEAN_TYPE>(meanTensor.template ReinterpretCast<MEAN_TYPE>(), meanGm_[baseOffset], aLength);
        meanInQue_.EnQue(meanTensor);
        meanTensor = meanInQue_.template DeQue<float>();
        ConvertRunningMean<MEAN_TYPE>(meanTensor, aLength);

        rstdTensor = rstdInQue_.template AllocTensor<float>();
        CopyIn<VAR_TYPE>(rstdTensor.template ReinterpretCast<VAR_TYPE>(), runningVarGm_[baseOffset], aLength);
        rstdInQue_.EnQue(rstdTensor);
        rstdTensor = rstdInQue_.template DeQue<float>();
        ConvertRunningVarToRstd<VAR_TYPE>(rstdTensor, aLength, epsilon_);

        uint16_t outerLoopTimes = CeilDiv(aLength, VL_FP32);
        uint16_t innerLoopTimes = rLength;
        uint16_t outerLoopStride = VL_FP32;
        uint16_t innerLoopStride = aLoopFactorAligned;
        uint32_t factor = aLength;
        // 分支放在循环外：needDgamma_ 为真时保持与训练版一致的指令顺序，不引入逐元素分支。
        if (needDgamma_) {
            __VEC_SCOPE__
            {
                __ubuf__ float* xMainAddr = (__ubuf__ float*)xMain.GetPhyAddr();
                __ubuf__ float* dyMainAddr = (__ubuf__ float*)dyMain.GetPhyAddr();
                __ubuf__ float* xFoldAddr = (__ubuf__ float*)xFold.GetPhyAddr();
                __ubuf__ float* dyFoldAddr = (__ubuf__ float*)dyFold.GetPhyAddr();
                __ubuf__ float* meanAddr = (__ubuf__ float*)meanTensor.GetPhyAddr();
                __ubuf__ float* rstdAddr = (__ubuf__ float*)rstdTensor.GetPhyAddr();
                AscendC::Reg::MaskReg pMask;
                uint32_t count = factor;
                AscendC::Reg::RegTensor<float> xMainReg, dyMainReg, meanReg, rstdReg;
                for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                    pMask = AscendC::Reg::UpdateMask<float>(count);
                    LoadOneTensor<float>(meanAddr, meanReg, pMask, i * outerLoopStride);
                    LoadOneTensor<float>(rstdAddr, rstdReg, pMask, i * outerLoopStride);
                    for (uint16_t j = 0; j < innerLoopTimes; ++j) {
                        uint32_t offset = i * outerLoopStride + j * innerLoopStride;
                        LoadOneTensor<DY_TYPE>(xFoldAddr, xMainReg, pMask, offset);
                        LoadOneTensor<DY_TYPE>(dyFoldAddr, dyMainReg, pMask, offset);
                        AscendC::Reg::Sub<float, AscendC::Reg::MaskMergeMode::ZEROING>(xMainReg, xMainReg, meanReg,
                                                                                       pMask);
                        AscendC::Reg::Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(xMainReg, xMainReg, dyMainReg,
                                                                                       pMask);
                        AscendC::Reg::Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(xMainReg, xMainReg, rstdReg,
                                                                                       pMask);
                        StoreOneTensor<float>(xMainAddr, xMainReg, pMask, offset);
                        StoreOneTensor<float>(dyMainAddr, dyMainReg, pMask, offset);
                    }
                }
            }
        } else {
            __VEC_SCOPE__
            {
                __ubuf__ float* dyMainAddr = (__ubuf__ float*)dyMain.GetPhyAddr();
                __ubuf__ float* dyFoldAddr = (__ubuf__ float*)dyFold.GetPhyAddr();
                AscendC::Reg::MaskReg pMask;
                uint32_t count = factor;
                AscendC::Reg::RegTensor<float> dyMainReg;
                for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                    pMask = AscendC::Reg::UpdateMask<float>(count);
                    for (uint16_t j = 0; j < innerLoopTimes; ++j) {
                        uint32_t offset = i * outerLoopStride + j * innerLoopStride;
                        LoadOneTensor<DY_TYPE>(dyFoldAddr, dyMainReg, pMask, offset);
                        StoreOneTensor<float>(dyMainAddr, dyMainReg, pMask, offset);
                    }
                }
            }
        }
        dyInQue_.FreeTensor(dyFold);
        if (needDgamma_) {
            xInQue_.FreeTensor(xFold);
        }
    }

    __aicore__ inline void ProcessFoldBlock(int64_t baseOffset, int64_t binaryLoopIdx, int64_t rLength, int64_t aLength)
    {
        int64_t offset = baseOffset + (binaryLoopIdx + binaryFoldPoint) * rLoopFactor * aDim_;
        dyFold = dyInQue_.template AllocTensor<float>();
        LocalTensor<DY_TYPE> dyFoldType = dyFold.template ReinterpretCast<DY_TYPE>();
        CopyIn(dyFoldType, dyGm_[offset], rLength, aLength, aLoopFactorAligned, aDim_);
        dyInQue_.EnQue(dyFold);
        dyFold = dyInQue_.template DeQue<float>();

        if (needDgamma_) {
            xFold = xInQue_.template AllocTensor<float>();
            LocalTensor<DY_TYPE> xFoldType = xFold.template ReinterpretCast<DY_TYPE>();
            CopyIn(xFoldType, xGm_[offset], rLength, aLength, aLoopFactorAligned, aDim_);
            xInQue_.EnQue(xFold);
            xFold = xInQue_.template DeQue<float>();
        }

        uint16_t outerLoopTimes = CeilDiv(aLength, VL_FP32);
        uint16_t innerLoopTimes = rLength;
        uint16_t outerLoopStride = VL_FP32;
        uint16_t innerLoopStride = aLoopFactorAligned;
        uint32_t factor = aLength;
        // 分支放在循环外：needDgamma_ 为真时保持与训练版一致的指令顺序，不引入逐元素分支。
        if (needDgamma_) {
            __VEC_SCOPE__
            {
                __ubuf__ float* dyMainAddr = (__ubuf__ float*)dyMain.GetPhyAddr();
                __ubuf__ float* dyFoldAddr = (__ubuf__ float*)dyFold.GetPhyAddr();
                __ubuf__ float* xMainAddr = (__ubuf__ float*)xMain.GetPhyAddr();
                __ubuf__ float* xFoldAddr = (__ubuf__ float*)xFold.GetPhyAddr();
                __ubuf__ float* meanAddr = (__ubuf__ float*)meanTensor.GetPhyAddr();
                __ubuf__ float* rstdAddr = (__ubuf__ float*)rstdTensor.GetPhyAddr();
                AscendC::Reg::MaskReg pMask;
                uint32_t count = factor;
                AscendC::Reg::RegTensor<float> dyMainReg, dyFoldReg, xMainReg, xFoldReg, meanReg, rstdReg;
                for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                    pMask = AscendC::Reg::UpdateMask<float>(count);
                    LoadOneTensor<float>(meanAddr, meanReg, pMask, i * outerLoopStride);
                    LoadOneTensor<float>(rstdAddr, rstdReg, pMask, i * outerLoopStride);
                    for (uint16_t j = 0; j < innerLoopTimes; ++j) {
                        uint32_t offset = i * outerLoopStride + j * innerLoopStride;
                        LoadOneTensor<float>(dyMainAddr, dyMainReg, pMask, offset);
                        LoadOneTensor<DY_TYPE>(dyFoldAddr, dyFoldReg, pMask, offset);
                        AscendC::Reg::Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(dyMainReg, dyMainReg, dyFoldReg,
                                                                                       pMask);
                        StoreOneTensor<float>(dyMainAddr, dyMainReg, pMask, offset);
                        LoadOneTensor<float>(xMainAddr, xMainReg, pMask, offset);
                        LoadOneTensor<DY_TYPE>(xFoldAddr, xFoldReg, pMask, offset);
                        AscendC::Reg::Sub<float, AscendC::Reg::MaskMergeMode::ZEROING>(xFoldReg, xFoldReg, meanReg,
                                                                                       pMask);
                        AscendC::Reg::Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(xFoldReg, xFoldReg, dyFoldReg,
                                                                                       pMask);
                        AscendC::Reg::Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(xFoldReg, xFoldReg, rstdReg,
                                                                                       pMask);
                        AscendC::Reg::Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(xMainReg, xMainReg, xFoldReg,
                                                                                       pMask);
                        StoreOneTensor<float>(xMainAddr, xMainReg, pMask, offset);
                    }
                }
            }
        } else {
            __VEC_SCOPE__
            {
                __ubuf__ float* dyMainAddr = (__ubuf__ float*)dyMain.GetPhyAddr();
                __ubuf__ float* dyFoldAddr = (__ubuf__ float*)dyFold.GetPhyAddr();
                AscendC::Reg::MaskReg pMask;
                uint32_t count = factor;
                AscendC::Reg::RegTensor<float> dyMainReg, dyFoldReg;
                for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                    pMask = AscendC::Reg::UpdateMask<float>(count);
                    for (uint16_t j = 0; j < innerLoopTimes; ++j) {
                        uint32_t offset = i * outerLoopStride + j * innerLoopStride;
                        LoadOneTensor<float>(dyMainAddr, dyMainReg, pMask, offset);
                        LoadOneTensor<DY_TYPE>(dyFoldAddr, dyFoldReg, pMask, offset);
                        AscendC::Reg::Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(dyMainReg, dyMainReg, dyFoldReg,
                                                                                       pMask);
                        StoreOneTensor<float>(dyMainAddr, dyMainReg, pMask, offset);
                    }
                }
            }
        }
        dyInQue_.FreeTensor(dyFold);
        if (needDgamma_) {
            xInQue_.FreeTensor(xFold);
        }
    }

    __aicore__ inline void ProcessSummation(int64_t blkIdx, int64_t rLength, int64_t aLength)
    {
        int64_t cacheId = GetCacheID(blkIdx);
        meanInQue_.FreeTensor(meanTensor);
        rstdInQue_.FreeTensor(rstdTensor);
        uint16_t outerLoopTimes = CeilDiv(aLength, VL_FP32);
        uint16_t cacheIdLoop = cacheId;
        uint16_t outerLoopStride = VL_FP32;
        uint16_t innerLoopStride = aLoopFactorAligned;
        uint32_t factor = aLength;
        uint16_t reductionRows = rLoopFactor;
        uint16_t recursionTimes = 0;
        constexpr int FINAL_REDUCTION_ROWS = 2;
        for (int64_t rows = rLoopFactor; rows > FINAL_REDUCTION_ROWS; rows /= TWO) {
            ++recursionTimes;
        }
        // 分支放在循环外：两个都算时保持与训练版一致的指令顺序；只请求一个时只做那一条归约。
        if (needDgamma_ && needDbeta_) {
            __VEC_SCOPE__
            {
                __ubuf__ float* dbetaAddr = (__ubuf__ float*)dbetaTensor.GetPhyAddr();
                __ubuf__ float* dgammaAddr = (__ubuf__ float*)dgammaTensor.GetPhyAddr();
                __ubuf__ float* dyMainAddr = (__ubuf__ float*)dyMain.GetPhyAddr();
                __ubuf__ float* xMainAddr = (__ubuf__ float*)xMain.GetPhyAddr();
                AscendC::Reg::MaskReg pMask;
                uint32_t count = factor;
                AscendC::Reg::RegTensor<float> dbetaReg, dgammaReg;
                AscendC::Reg::RegTensor<float> dbetaCacheReg, dgammaCacheReg;
                AscendC::Reg::RegTensor<float> dyMainReg, xMainReg;
                for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                    pMask = AscendC::Reg::UpdateMask<float>(count);
                    uint16_t loopTimes = reductionRows;
                    for (uint16_t k = 0; k < recursionTimes; ++k) {
                        loopTimes = loopTimes >> 1;
                        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
                        for (uint16_t j = 0; j < loopTimes; ++j) {
                            LoadTwoTensorSum(dyMainAddr, dyMainReg, pMask, i * outerLoopStride + j * innerLoopStride,
                                             i * outerLoopStride + (j + loopTimes) * innerLoopStride);
                            StoreOneTensor<float>(dyMainAddr, dyMainReg, pMask,
                                                  i * outerLoopStride + j * innerLoopStride);
                            LoadTwoTensorSum(xMainAddr, xMainReg, pMask, i * outerLoopStride + j * innerLoopStride,
                                             i * outerLoopStride + (j + loopTimes) * innerLoopStride);
                            StoreOneTensor<float>(xMainAddr, xMainReg, pMask,
                                                  i * outerLoopStride + j * innerLoopStride);
                        }
                    }
                    {
                        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
                        LoadTwoTensorSum(dyMainAddr, dbetaReg, pMask, i * outerLoopStride,
                                         i * outerLoopStride + innerLoopStride);
                        LoadTwoTensorSum(xMainAddr, dgammaReg, pMask, i * outerLoopStride,
                                         i * outerLoopStride + innerLoopStride);
                    }

                    for (uint16_t j = 0; j < cacheIdLoop; ++j) { // update cache
                        uint32_t offset = i * outerLoopStride + j * innerLoopStride;
                        LoadOneTensor<float>(dbetaAddr, dbetaCacheReg, pMask, offset);
                        LoadOneTensor<float>(dgammaAddr, dgammaCacheReg, pMask, offset);
                        AscendC::Reg::Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(dbetaReg, dbetaReg,
                                                                                       dbetaCacheReg, pMask);
                        AscendC::Reg::Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(dgammaReg, dgammaReg,
                                                                                       dgammaCacheReg, pMask);
                    }
                    StoreOneTensor<float>(dbetaAddr, dbetaReg, pMask,
                                          i * outerLoopStride + cacheIdLoop * innerLoopStride);
                    StoreOneTensor<float>(dgammaAddr, dgammaReg, pMask,
                                          i * outerLoopStride + cacheIdLoop * innerLoopStride);
                }
            }
        } else if (needDgamma_) {
            // 只请求 dweight：dyMain 已在上游建好（dgamma 需要 dy），但它的二分折叠与 cache 全部跳过。
            __VEC_SCOPE__
            {
                __ubuf__ float* dgammaAddr = (__ubuf__ float*)dgammaTensor.GetPhyAddr();
                __ubuf__ float* xMainAddr = (__ubuf__ float*)xMain.GetPhyAddr();
                AscendC::Reg::MaskReg pMask;
                uint32_t count = factor;
                AscendC::Reg::RegTensor<float> dgammaReg, dgammaCacheReg, xMainReg;
                for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                    pMask = AscendC::Reg::UpdateMask<float>(count);
                    uint16_t loopTimes = reductionRows;
                    for (uint16_t k = 0; k < recursionTimes; ++k) {
                        loopTimes = loopTimes >> 1;
                        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
                        for (uint16_t j = 0; j < loopTimes; ++j) {
                            LoadTwoTensorSum(xMainAddr, xMainReg, pMask, i * outerLoopStride + j * innerLoopStride,
                                             i * outerLoopStride + (j + loopTimes) * innerLoopStride);
                            StoreOneTensor<float>(xMainAddr, xMainReg, pMask,
                                                  i * outerLoopStride + j * innerLoopStride);
                        }
                    }
                    {
                        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
                        LoadTwoTensorSum(xMainAddr, dgammaReg, pMask, i * outerLoopStride,
                                         i * outerLoopStride + innerLoopStride);
                    }
                    for (uint16_t j = 0; j < cacheIdLoop; ++j) { // update cache
                        uint32_t offset = i * outerLoopStride + j * innerLoopStride;
                        LoadOneTensor<float>(dgammaAddr, dgammaCacheReg, pMask, offset);
                        AscendC::Reg::Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(dgammaReg, dgammaReg,
                                                                                       dgammaCacheReg, pMask);
                    }
                    StoreOneTensor<float>(dgammaAddr, dgammaReg, pMask,
                                          i * outerLoopStride + cacheIdLoop * innerLoopStride);
                }
            }
        } else {
            __VEC_SCOPE__
            {
                __ubuf__ float* dbetaAddr = (__ubuf__ float*)dbetaTensor.GetPhyAddr();
                __ubuf__ float* dyMainAddr = (__ubuf__ float*)dyMain.GetPhyAddr();
                AscendC::Reg::MaskReg pMask;
                uint32_t count = factor;
                AscendC::Reg::RegTensor<float> dbetaReg, dbetaCacheReg, dyMainReg;
                for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                    pMask = AscendC::Reg::UpdateMask<float>(count);
                    uint16_t loopTimes = reductionRows;
                    for (uint16_t k = 0; k < recursionTimes; ++k) {
                        loopTimes = loopTimes >> 1;
                        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
                        for (uint16_t j = 0; j < loopTimes; ++j) {
                            LoadTwoTensorSum(dyMainAddr, dyMainReg, pMask, i * outerLoopStride + j * innerLoopStride,
                                             i * outerLoopStride + (j + loopTimes) * innerLoopStride);
                            StoreOneTensor<float>(dyMainAddr, dyMainReg, pMask,
                                                  i * outerLoopStride + j * innerLoopStride);
                        }
                    }
                    {
                        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
                        LoadTwoTensorSum(dyMainAddr, dbetaReg, pMask, i * outerLoopStride,
                                         i * outerLoopStride + innerLoopStride);
                    }
                    for (uint16_t j = 0; j < cacheIdLoop; ++j) { // update cache
                        uint32_t offset = i * outerLoopStride + j * innerLoopStride;
                        LoadOneTensor<float>(dbetaAddr, dbetaCacheReg, pMask, offset);
                        AscendC::Reg::Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(dbetaReg, dbetaReg,
                                                                                       dbetaCacheReg, pMask);
                    }
                    StoreOneTensor<float>(dbetaAddr, dbetaReg, pMask,
                                          i * outerLoopStride + cacheIdLoop * innerLoopStride);
                }
            }
        }
        dyInQue_.FreeTensor(dyMain);
        if (needDgamma_) {
            xInQue_.FreeTensor(xMain);
        }
    }

    // dx = dy * rstd * gamma; x is not reloaded for the inference formula.
    __aicore__ inline void ProcessDx(int64_t baseOffset, int64_t blkIdx, int64_t rLength, int64_t aLength)
    {
        int64_t offset = baseOffset + blkIdx * rLoopFactor * aDim_;
        dyTensor = dyInQue_.template AllocTensor<DY_TYPE>();
        CopyIn(dyTensor, dyGm_[offset], rLength, aLength, aLoopFactorAligned, aDim_);
        dyInQue_.EnQue(dyTensor);
        dyTensor = dyInQue_.template DeQue<DY_TYPE>();

        dxTensor = dxOutQue_.template AllocTensor<DY_TYPE>();
        uint16_t outerLoopTimes = CeilDiv(aLength, VL_FP32);
        uint16_t innerLoopTimes = rLength;
        uint16_t outerLoopStride = VL_FP32;
        uint16_t innerLoopStride = aLoopFactorAligned;
        uint32_t factor = aLength;
        __VEC_SCOPE__
        {
            __ubuf__ float* dyAddr = (__ubuf__ float*)dyTensor.GetPhyAddr();
            __ubuf__ float* rstdAddr = (__ubuf__ float*)rstdTensor.GetPhyAddr();
            __ubuf__ float* gammaAddr = (__ubuf__ float*)gammaTensor.GetPhyAddr();
            __ubuf__ float* dxAddr = (__ubuf__ float*)dxTensor.GetPhyAddr();
            AscendC::Reg::MaskReg pMask;
            uint32_t count = factor;
            AscendC::Reg::RegTensor<float> dyReg, rstdReg, gammaReg, dxReg;
            AscendC::Reg::RegTensor<float> rstdMulGammaReg;
            for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                pMask = AscendC::Reg::UpdateMask<float>(count);
                LoadOneTensor<float>(rstdAddr, rstdReg, pMask, i * outerLoopStride);
                LoadOneTensor<WEIGHT_TYPE>(gammaAddr, gammaReg, pMask, i * outerLoopStride);
                // rstd and gamma are invariant along R. Reuse their FP32 product for every row in this channel vector.
                AscendC::Reg::Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(rstdMulGammaReg, rstdReg, gammaReg,
                                                                               pMask);
                for (uint16_t j = 0; j < innerLoopTimes; ++j) {
                    uint32_t offset = i * outerLoopStride + j * innerLoopStride;
                    LoadOneTensor<DY_TYPE>(dyAddr, dyReg, pMask, offset);
                    // dx = dy * rstd * gamma
                    AscendC::Reg::Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(dxReg, rstdMulGammaReg, dyReg,
                                                                                   pMask);
                    StoreOneTensor<DY_TYPE>(dxAddr, dxReg, pMask, offset);
                }
            }
        }
        dyInQue_.FreeTensor(dyTensor);
        // Copy Out dxTensor
        dxOutQue_.EnQue(dxTensor);
        dxTensor = dxOutQue_.template DeQue<DY_TYPE>();
        if ((outputMask_ & OUTPUT_MASK_DX) != OUTPUT_MASK_NONE) {
            CopyOut(dxGm_[offset], dxTensor, rLength, aLength, aDim_, aLoopFactorAligned);
        }
        dxOutQue_.FreeTensor(dxTensor);
    }

    __aicore__ inline void ProcessOneRAFactor(int64_t gmOffset, int64_t aLength)
    {
        // ProcessOneRAFactor
        dbetaTensor = dbetaOutQue_.template AllocTensor<float>();
        dgammaTensor = dgammaOutQue_.template AllocTensor<float>();

        int64_t hasBinaryTailBlock = binaryTailBlock > 0 ? 1 : 0;
        int64_t loop1 = binaryBlockCount - binaryFoldPoint - hasBinaryTailBlock;
        for (int64_t binaryIdx = 0; binaryIdx < loop1; ++binaryIdx) {
            ProcessMainBlock(gmOffset, binaryIdx, rLoopFactor, aLength);
            ProcessFoldBlock(gmOffset, binaryIdx, rLoopFactor, aLength);
            ProcessSummation(binaryIdx, rLoopFactor, aLength);
        }
        int64_t loop2 = hasBinaryTailBlock;
        for (int64_t binaryIdx = 0; binaryIdx < loop2; ++binaryIdx) {
            ProcessMainBlock(gmOffset, loop1, rLoopFactor, aLength);
            ProcessFoldBlock(gmOffset, loop1, binaryTailBlock, aLength);
            ProcessSummation(loop1, rLoopFactor, aLength);
        }
        for (int64_t binaryIdx = loop1 + loop2; binaryIdx < binaryFoldPoint; ++binaryIdx) {
            ProcessMainBlock(gmOffset, binaryIdx, rLoopFactor, aLength);
            ProcessSummation(binaryIdx, rLoopFactor, aLength);
        }

        if (needDx_) {
            // Copy In gamma
            gammaTensor = gammaInQue_.template AllocTensor<WEIGHT_TYPE>();
            CopyIn(gammaTensor, gammaGm_[gmOffset], aLength);
            gammaInQue_.EnQue(gammaTensor);
            gammaTensor = gammaInQue_.template DeQue<WEIGHT_TYPE>();

            // Copy In rstd
            rstdTensor = rstdInQue_.template AllocTensor<float>();
            CopyIn<VAR_TYPE>(rstdTensor.template ReinterpretCast<VAR_TYPE>(), runningVarGm_[gmOffset], aLength);
            rstdInQue_.EnQue(rstdTensor);
            rstdTensor = rstdInQue_.template DeQue<float>();
            ConvertRunningVarToRstd<VAR_TYPE>(rstdTensor, aLength, epsilon_);

            for (int64_t i = 0; i < rLoopTimes; i++) {
                ProcessDx(gmOffset, i, rLoopFactor, aLength);
            }
            if (rLoopTail > 0) {
                ProcessDx(gmOffset, rLoopTimes, rLoopTail, aLength);
            }
        }

        int64_t resultOffset = resultCacheId * aLoopFactorAligned;
        uint16_t outputLoopTimes = CeilDiv(aLength, VL_FP32);
        uint32_t outputElements = aLength;
        __VEC_SCOPE__
        {
            __ubuf__ float* dbetaAddr = (__ubuf__ float*)dbetaTensor.GetPhyAddr() + resultOffset;
            __ubuf__ float* dgammaAddr = (__ubuf__ float*)dgammaTensor.GetPhyAddr() + resultOffset;
            __ubuf__ WEIGHT_TYPE* dbetaTypeAddr = (__ubuf__ WEIGHT_TYPE*)dbetaTensor.GetPhyAddr();
            __ubuf__ WEIGHT_TYPE* dgammaTypeAddr = (__ubuf__ WEIGHT_TYPE*)dgammaTensor.GetPhyAddr();
            AscendC::Reg::MaskReg pMask;
            AscendC::Reg::RegTensor<float> dbetaReg, dgammaReg;
            uint32_t count = outputElements;
            for (uint16_t i = 0; i < outputLoopTimes; ++i) {
                pMask = AscendC::Reg::UpdateMask<float>(count);
                uint32_t offset = i * VL_FP32;
                LoadOneTensor<float>(dbetaAddr, dbetaReg, pMask, offset);
                LoadOneTensor<float>(dgammaAddr, dgammaReg, pMask, offset);
                StoreOneTensor<WEIGHT_TYPE>(dbetaTypeAddr, dbetaReg, pMask, offset);
                StoreOneTensor<WEIGHT_TYPE>(dgammaTypeAddr, dgammaReg, pMask, offset);
            }
        }

        dbetaOutQue_.EnQue(dbetaTensor);
        dbetaTensor = dbetaOutQue_.template DeQue<float>();
        LocalTensor<WEIGHT_TYPE> dbetaType = dbetaTensor.template ReinterpretCast<WEIGHT_TYPE>();
        if ((outputMask_ & OUTPUT_MASK_DBETA) != OUTPUT_MASK_NONE) {
            CopyOut(dbetaGm_[gmOffset], dbetaType, aLength);
        }
        dgammaOutQue_.EnQue(dgammaTensor);
        dgammaTensor = dgammaOutQue_.template DeQue<float>();
        LocalTensor<WEIGHT_TYPE> dgammaType = dgammaTensor.template ReinterpretCast<WEIGHT_TYPE>();
        if ((outputMask_ & OUTPUT_MASK_DGAMMA) != OUTPUT_MASK_NONE) {
            CopyOut(dgammaGm_[gmOffset], dgammaType, aLength);
        }

        if (needDx_) {
            gammaInQue_.FreeTensor(gammaTensor);
            rstdInQue_.FreeTensor(rstdTensor);
        }
        dbetaOutQue_.FreeTensor(dbetaTensor);
        dgammaOutQue_.FreeTensor(dgammaTensor);
    }

private:
    TPipe* pipe_ = nullptr;
    int64_t rDim_;
    int64_t aDim_;
    int64_t numBlocks;
    int64_t mainBlockCount;
    int64_t mainBlockFactor;
    int64_t tailBlockFactor;
    int64_t blockFactor;

    int64_t aLoopFactor;
    int64_t aLoopFactorAligned;
    int64_t aLoopTimes;
    int64_t aLoopTail;
    int64_t rLoopFactor;
    int64_t rLoopTimes;
    int64_t rLoopTail;

    int64_t binaryFoldPoint;
    int64_t binaryBlockCount;
    int64_t binaryTailBlock;
    int64_t cacheBufferCount;
    int64_t resultCacheId;
    float reciprocal;

    // global tensor
    GlobalTensor<DY_TYPE> dyGm_, xGm_, dxGm_;
    GlobalTensor<WEIGHT_TYPE> gammaGm_, dgammaGm_, dbetaGm_;
    GlobalTensor<MEAN_TYPE> meanGm_;
    GlobalTensor<VAR_TYPE> runningVarGm_;
    GlobalTensor<float> workspaceGm_;
    float epsilon_ = 0.0f;
    bool needDx_ = false;
    bool needDgamma_ = false;
    bool needDbeta_ = false;

    // local tensor
    LocalTensor<float> dyMain, dyFold, xMain, xFold;
    LocalTensor<float> meanTensor, rstdTensor;
    LocalTensor<float> dbetaTensor, dgammaTensor;
    LocalTensor<WEIGHT_TYPE> gammaTensor;
    LocalTensor<DY_TYPE> dxTensor, dyTensor, xTensor;

    // queue
    TQue<QuePosition::VECIN, BUFFER_NUM> dyInQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> xInQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> meanInQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> rstdInQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> gammaInQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> dxOutQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> dbetaOutQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> dgammaOutQue_;
};

} // namespace BNGV3InferGradRARecompute
#endif // __BATCH_NORM_GRAD_V3_INFER_GRAD_RA_RECOMPUTE_REGBASE_H__
