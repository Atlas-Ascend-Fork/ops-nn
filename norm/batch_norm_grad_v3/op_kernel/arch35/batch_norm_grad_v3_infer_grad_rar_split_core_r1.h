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
 * \file batch_norm_grad_v3_infer_grad_rar_split_core_r1.h
 * \brief
 */

#ifndef __BATCH_NORM_GRAD_V3_INFER_GRAD_RAR_SPLIT_CORE_R1_H__
#define __BATCH_NORM_GRAD_V3_INFER_GRAD_RAR_SPLIT_CORE_R1_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "batch_norm_grad_v3_infer_grad_common.h"

namespace BNGV3InferGradRARSplitCoreR1 {
using namespace BatchNormGradV3;
BNG_V3_INFER_GRAD_COMMON_USINGS;
using namespace AscendC::Reg;

static constexpr int64_t CONST_ONE = 1;
static constexpr int64_t CONST_TWO = 2;
static constexpr int64_t ULONG_BIT_LEN = 64;
static constexpr int32_t BUFFER_NUM = 2;
static constexpr int32_t BUFFER_DEPTH = 1;
static constexpr int64_t BLOCK_SIZE = platform::GetUbBlockSize();
static constexpr int32_t BLOCK_FP32_NUMS = BLOCK_SIZE / sizeof(float);

// Inference copy of the RAR split-core training kernel. dbeta/dgamma keep the training computation;
// rstd comes from running_var and dx is dy * rstd * gamma, so stage 2 loads dy, rstd and gamma only.
template <typename DY_DTYPE, typename WEIGHT_DTYPE, typename MEAN_TYPE, typename VAR_TYPE>
class BatchNormGradV3InferGradRARSplitCoreR1 {
public:
    int64_t outputMask_ = OUTPUT_MASK_ALL;

    __aicore__ inline BatchNormGradV3InferGradRARSplitCoreR1(
        TPipe* pipeIn, const BatchNormGradV3InferGradRARSplitCoreR1TilingData* tilingDataIn)
    {
        pipe_ = pipeIn;
        tilingData_ = tilingDataIn;
    }

    __aicore__ inline void Init(GM_ADDR dy, GM_ADDR x, GM_ADDR runningMean, GM_ADDR runningVar, GM_ADDR gamma,
                                GM_ADDR dx, GM_ADDR dgamma, GM_ADDR dbeta, GM_ADDR workspace)
    {
        outputMask_ = tilingData_->outputMask;
        if (outputMask_ == OUTPUT_MASK_NONE) {
            return;
        }
        epsilon_ = tilingData_->epsilon;
        needDx_ = (outputMask_ & OUTPUT_MASK_DX) != OUTPUT_MASK_NONE;
        // dgamma 依赖 x，dbias 只依赖 dy：未请求的输出连输入带计算一起跳过。
        needDgamma_ = (outputMask_ & OUTPUT_MASK_DGAMMA) != OUTPUT_MASK_NONE;
        needDbeta_ = (outputMask_ & OUTPUT_MASK_DBETA) != OUTPUT_MASK_NONE;
        blkIdx_ = GetBlockIdx();
        isLastCore_ = blkIdx_ == (tilingData_->usedCoreNums - 1) ? true : false;

        meanGm_.SetGlobalBuffer((__gm__ MEAN_TYPE*)(runningMean));
        runningVarGm_.SetGlobalBuffer((__gm__ VAR_TYPE*)(runningVar));
        gammaGm_.SetGlobalBuffer((__gm__ WEIGHT_DTYPE*)(gamma));
        dgammaGm_.SetGlobalBuffer((__gm__ WEIGHT_DTYPE*)(dgamma));
        dbetaGm_.SetGlobalBuffer((__gm__ WEIGHT_DTYPE*)(dbeta));

        dbetaTmpGm_.SetGlobalBuffer((__gm__ float*)(workspace));
        dgammaTmpGm_.SetGlobalBuffer((__gm__ float*)(workspace) +
                                     tilingData_->usedCoreNums * tilingData_->aDimAligned * sizeof(float));

        // stg0、stg2相同
        int64_t dyOffset = blkIdx_ * tilingData_->r1Inner * tilingData_->r0Dim * tilingData_->aDim;
        dyGm_.SetGlobalBuffer((__gm__ DY_DTYPE*)(dy) + dyOffset);
        xGm_.SetGlobalBuffer((__gm__ DY_DTYPE*)(x) + dyOffset);
        dxGm_.SetGlobalBuffer((__gm__ DY_DTYPE*)(dx) + dyOffset);
    }

    __aicore__ inline void Stage0InitBuffer()
    {
        // 二分相关buff初始化
        int64_t dyLen = tilingData_->r0InnerStg0 * tilingData_->r1InnerInnerStg0 * tilingData_->aInnerStg0;
        int64_t meanSize = tilingData_->aInnerAlignedStg0 * sizeof(float);

        pipe_->InitBuffer(dyInQue_, BUFFER_NUM, dyLen * sizeof(DY_DTYPE));
        pipe_->InitBuffer(xInQue_, BUFFER_NUM, dyLen * sizeof(DY_DTYPE));

        // fp16 增加dy cast结果的空间
        if constexpr (IsSameType<DY_DTYPE, float>::value) {
            pipe_->InitBuffer(reduceInTmpBuffer_, dyLen * sizeof(float));
        } else {
            pipe_->InitBuffer(reduceInTmpBuffer_, dyLen * sizeof(float) * CONST_TWO);
            reduceTmpBufOffset_ = dyLen;
        }

        pipe_->InitBuffer(meanInQue_, BUFFER_NUM, meanSize);
        pipe_->InitBuffer(rstdInQue_, BUFFER_NUM, meanSize);

        pipe_->InitBuffer(dbetaTmpOutQue_, BUFFER_NUM, meanSize);
        pipe_->InitBuffer(dgammaTmpOutQue_, BUFFER_NUM, meanSize);

        // 核内reducesum结果block对齐存储
        pipe_->InitBuffer(dbetaCacheBuffer_, meanSize * tilingData_->binAddCacheBufferCount);
        pipe_->InitBuffer(dgammaCacheBuffer_, meanSize * tilingData_->binAddCacheBufferCount);
    }

    __aicore__ inline void Stage1InitBuffer()
    {
        pipe_->Reset();

        int64_t aSizeIn = tilingData_->aInnerStg1 * sizeof(float) * tilingData_->usedCoreNums;
        pipe_->InitBuffer(dbetaTmpInQue_, BUFFER_NUM, aSizeIn);
        pipe_->InitBuffer(dgammaTmpInQue_, BUFFER_NUM, aSizeIn);

        pipe_->InitBuffer(dbetaTmpOutQue_, BUFFER_NUM, tilingData_->aInnerStg1 * sizeof(float));
        pipe_->InitBuffer(rstdInQue_, 1, tilingData_->aInnerStg1 * sizeof(float)); // 归约终点 rstd
        pipe_->InitBuffer(dgammaTmpOutQue_, BUFFER_NUM, tilingData_->aInnerStg1 * sizeof(float));
        pipe_->InitBuffer(dbetaOutQue_, BUFFER_NUM, tilingData_->aInnerStg1 * sizeof(WEIGHT_DTYPE));
        pipe_->InitBuffer(dgammaOutQue_, BUFFER_NUM, tilingData_->aInnerStg1 * sizeof(WEIGHT_DTYPE));
    }

    __aicore__ inline void Stage2InitBuffer()
    {
        pipe_->Reset();

        int64_t dyLen = tilingData_->r0InnerStg2 * tilingData_->r1InnerInnerStg2 * tilingData_->aInnerStg2;
        int64_t meanSize = tilingData_->aInnerAlignedStg2 * sizeof(float);

        // The inference dx pass reads dy, rstd and gamma only.
        pipe_->InitBuffer(dyInQue_, BUFFER_NUM, dyLen * sizeof(DY_DTYPE));
        pipe_->InitBuffer(dxOutQue_, BUFFER_NUM, dyLen * sizeof(DY_DTYPE));

        pipe_->InitBuffer(rstdInQue_, BUFFER_NUM, meanSize);
        pipe_->InitBuffer(gammaInQue_, BUFFER_NUM, meanSize);
    }

    __aicore__ inline void Process()
    {
        if (outputMask_ == OUTPUT_MASK_NONE) {
            return;
        }
        // stage 0： 核内二分累加dbeta/dgamma
        Stage0InitBuffer();
        CalcDbetaDgammaInCore();

        // stage 1: 计算核间dbeta/dgamma
        SyncAll();
        if (blkIdx_ == 0) {
            Stage1InitBuffer();
            CalcDbetaDgamma();
        }

        // stage 2: 计算输出
        SyncAll();
        if (needDx_) {
            Stage2InitBuffer();
            CalcOutput();
        }
    }

    // stage 0
    __aicore__ inline void CalcDbetaDgammaInCore()
    {
        for (int64_t i = 0; i < tilingData_->aOuterStg0; i++) {
            uint32_t curAInnerLen = i != (tilingData_->aOuterStg0 - 1) ? tilingData_->aInnerStg0 :
                                                                         tilingData_->aTailStg0;
            int64_t aOffset = i * tilingData_->aInnerStg0;

            CopyInMeanAndRstd(aOffset, curAInnerLen);
            LocalTensor<float> meanTensor = meanInQue_.template DeQue<float>();
            LocalTensor<float> rstdTensor = rstdInQue_.template DeQue<float>();
            ConvertRunningMean<MEAN_TYPE>(meanTensor, curAInnerLen);
            ConvertRunningVarToRstd<VAR_TYPE>(rstdTensor, curAInnerLen, epsilon_);
            __ubuf__ float* meanLocal = (__ubuf__ float*)meanTensor.GetPhyAddr();
            __ubuf__ float* rstdLocal = (__ubuf__ float*)rstdTensor.GetPhyAddr();

            CalcReduceSum(curAInnerLen, aOffset, meanLocal, rstdLocal);

            meanInQue_.FreeTensor(meanTensor);
            rstdInQue_.FreeTensor(rstdTensor);

            CopyOutDbetaDgammaTmp(curAInnerLen, aOffset);
        }
    }

    __aicore__ inline void CalcReduceSum(uint32_t curAInnerLen, int64_t aOffset, __ubuf__ float* meanLocal,
                                         __ubuf__ float* rstdLocal)
    {
        LocalTensor<float> dbetaCacheTensor = dbetaCacheBuffer_.Get<float>();
        LocalTensor<float> dgammaCacheTensor = dgammaCacheBuffer_.Get<float>();
        reduceInTmpTensor_ = reduceInTmpBuffer_.Get<float>();

        dbetaMainTmpTensor_ = dbetaTmpOutQue_.template AllocTensor<float>();
        dgammaMainTmpTensor_ = dgammaTmpOutQue_.template AllocTensor<float>();

        int64_t r1OuterInCore = tilingData_->r1InnerOuterStg0;
        int64_t r1InerIncore = tilingData_->r1InnerInnerStg0;
        int64_t r1TailIncore = tilingData_->r1InnerTailStg0;
        int64_t basicLoop = tilingData_->binAddBasicBlockLoop;
        int64_t mainLoop = tilingData_->binAddMainFoldCount;

        if (isLastCore_) {
            r1OuterInCore = tilingData_->r1TailOuterStg0;
            r1TailIncore = tilingData_->r1TailTailStg0;
            basicLoop = tilingData_->lastCoreBinAddBasicBlockLoop;
            mainLoop = tilingData_->lastCoreBinAddMainFoldCount;
        }

        for (int64_t basicBlockIdx = 0; basicBlockIdx < basicLoop; basicBlockIdx++) {
            int64_t r1OuterIdx = basicBlockIdx / tilingData_->r0OuterStg0;
            int64_t r0OuterIdx = basicBlockIdx % tilingData_->r0OuterStg0;

            uint32_t curR1Len = r1OuterIdx != (r1OuterInCore - 1) ? r1InerIncore : r1TailIncore;

            int64_t dyOffset = r1OuterIdx * tilingData_->aDim * tilingData_->r0Dim * r1InerIncore +
                               aOffset * tilingData_->r0Dim + r0OuterIdx * tilingData_->r0InnerStg0;

            uint32_t curR0Len = tilingData_->r0InnerStg0;
            uint32_t curR0AlignedLen = tilingData_->r0InnerStg0;
            if (r0OuterIdx == (tilingData_->r0OuterStg0 - 1)) {
                curR0Len = tilingData_->r0TailStg0;
                curR0AlignedLen = tilingData_->r0TailAlignedStg0;
            }

            ProcessMainBlock(meanLocal, rstdLocal, curAInnerLen, curR1Len, curR0Len, curR0AlignedLen, dyOffset);

            if (basicBlockIdx < mainLoop) {
                int64_t r1OuterIdxFold = (basicBlockIdx + basicLoop) / tilingData_->r0OuterStg0;
                int64_t r0OuterIdxFold = (basicBlockIdx + basicLoop) % tilingData_->r0OuterStg0;

                uint32_t curR1LenFold = r1OuterIdxFold != (r1OuterInCore - 1) ? r1InerIncore : r1TailIncore;

                int64_t dyOffsetFold = r1OuterIdxFold * tilingData_->aDim * tilingData_->r0Dim * r1InerIncore +
                                       aOffset * tilingData_->r0Dim + r0OuterIdxFold * tilingData_->r0InnerStg0;

                uint32_t curR0LenFold = tilingData_->r0InnerStg0;
                uint32_t curR0AlignedLenFold = tilingData_->r0InnerStg0;
                if (r0OuterIdxFold == (tilingData_->r0OuterStg0 - 1)) {
                    curR0LenFold = tilingData_->r0TailStg0;
                    curR0AlignedLenFold = tilingData_->r0TailAlignedStg0;
                }

                ProcessFoldBlock(meanLocal, rstdLocal, curAInnerLen, curR1LenFold, curR0LenFold, curR0AlignedLenFold,
                                 dyOffsetFold);
            }
            int64_t cacheID = GetCacheID(basicBlockIdx);
            UpdateCache(dbetaCacheTensor, dbetaMainTmpTensor_, cacheID, tilingData_->aInnerAlignedStg0,
                        tilingData_->aInnerAlignedStg0);
            UpdateCache(dgammaCacheTensor, dgammaMainTmpTensor_, cacheID, tilingData_->aInnerAlignedStg0,
                        tilingData_->aInnerAlignedStg0);
        }

        if (basicLoop == 0) { // 直接输出到dbetaMainTmpTensor_，dgammaMainTmpTensor_
            int64_t dyOffset = aOffset * tilingData_->r0Dim;
            ProcessMainBlock(meanLocal, rstdLocal, curAInnerLen, r1TailIncore, tilingData_->r0TailStg0,
                             tilingData_->r0TailAlignedStg0, dyOffset);
        } else {
            // ub to ub copy
            uint32_t resCacheId = isLastCore_ ? tilingData_->lastCoreBinAddResultCacheID :
                                                tilingData_->binAddResultCacheID;
            DataCopy(dbetaMainTmpTensor_, dbetaCacheTensor[resCacheId * tilingData_->aInnerAlignedStg0],
                     tilingData_->aInnerAlignedStg0); // curAInnerLen < tilingData_->aInnerAlignedStg0
            DataCopy(dgammaMainTmpTensor_, dgammaCacheTensor[resCacheId * tilingData_->aInnerAlignedStg0],
                     tilingData_->aInnerAlignedStg0);
        }

        dbetaTmpOutQue_.EnQue(dbetaMainTmpTensor_);
        dgammaTmpOutQue_.EnQue(dgammaMainTmpTensor_);
    }

    __aicore__ inline void ProcessMainBlock(__ubuf__ float* meanLocal, __ubuf__ float* rstdLocal,
                                            const uint32_t curAInnerLen, const uint32_t curR1Len,
                                            const uint32_t curR0Len, const uint32_t curR0AlignedLen,
                                            const int64_t dyOffset)
    {
        if (needDgamma_) {
            CopyInDyAndX(curAInnerLen, curR1Len, curR0Len, curR0AlignedLen, dyOffset);
        } else {
            CopyInDy(curAInnerLen, curR1Len, curR0Len, curR0AlignedLen, dyOffset);
        }

        LocalTensor<DY_DTYPE> dyTensor = dyInQue_.DeQue<DY_DTYPE>();
        if (needDgamma_) {
            LocalTensor<DY_DTYPE> xTensor = xInQue_.DeQue<DY_DTYPE>();
            // 不需要 dgamma 时 xTensor 传 dyTensor 占位，CalcDyAndX 不会解引用它。
            CalcDyAndX(dyTensor, xTensor, reduceInTmpTensor_, meanLocal, curR0AlignedLen, curAInnerLen, curR1Len);
            xInQue_.FreeTensor(xTensor);
        } else {
            if constexpr (!IsSameType<DY_DTYPE, float>::value) {
                CalcDyAndX(dyTensor, dyTensor, reduceInTmpTensor_, meanLocal, curR0AlignedLen, curAInnerLen, curR1Len);
            }
        }
        if constexpr (!IsSameType<DY_DTYPE, float>::value) {
            dyInQue_.FreeTensor(dyTensor);
        }

        uint32_t fusedRLen = curR0AlignedLen * curR1Len;
        uint32_t srcShape[2] = {curAInnerLen, fusedRLen};

        // ReduceSum高阶api只输出A轴大小，按block补齐部分仍是0
        Duplicate(dbetaMainTmpTensor_, float(0.0), tilingData_->aInnerAlignedStg0);
        Duplicate(dgammaMainTmpTensor_, float(0.0), tilingData_->aInnerAlignedStg0);

        if (needDbeta_) {
            if constexpr (IsSameType<DY_DTYPE, float>::value) {
                AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(dbetaMainTmpTensor_, dyTensor, srcShape,
                                                                              false);
            } else {
                AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(
                    dbetaMainTmpTensor_, reduceInTmpTensor_[reduceTmpBufOffset_], srcShape, false);
            }
        }
        if constexpr (IsSameType<DY_DTYPE, float>::value) {
            dyInQue_.FreeTensor(dyTensor);
        }

        if (needDgamma_) {
            AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(dgammaMainTmpTensor_, reduceInTmpTensor_[0],
                                                                          srcShape, false);
        }
    }

    // fold cast fp32 加到main
    __aicore__ inline void ProcessFoldBlock(__ubuf__ float* meanLocal, __ubuf__ float* rstdLocal,
                                            const uint32_t curAInnerLen, const uint32_t curR1Len,
                                            const uint32_t curR0Len, const uint32_t curR0AlignedLen,
                                            const int64_t dyOffset)
    {
        if (needDgamma_) {
            CopyInDyAndX(curAInnerLen, curR1Len, curR0Len, curR0AlignedLen, dyOffset);
        } else {
            CopyInDy(curAInnerLen, curR1Len, curR0Len, curR0AlignedLen, dyOffset);
        }

        LocalTensor<DY_DTYPE> dyTensor = dyInQue_.DeQue<DY_DTYPE>();
        if (needDgamma_) {
            LocalTensor<DY_DTYPE> xTensor = xInQue_.DeQue<DY_DTYPE>();
            CalcDyAndX(dyTensor, xTensor, reduceInTmpTensor_, meanLocal, curR0AlignedLen, curAInnerLen, curR1Len);
            xInQue_.FreeTensor(xTensor);
        } else {
            if constexpr (!IsSameType<DY_DTYPE, float>::value) {
                CalcDyAndX(dyTensor, dyTensor, reduceInTmpTensor_, meanLocal, curR0AlignedLen, curAInnerLen, curR1Len);
            }
        }
        if constexpr (!IsSameType<DY_DTYPE, float>::value) {
            dyInQue_.FreeTensor(dyTensor);
        }

        uint32_t fusedRLen = curR0AlignedLen * curR1Len;
        uint32_t srcShape[2] = {curAInnerLen, fusedRLen};

        LocalTensor<float> dbetaFoldTmpTensor = dbetaTmpOutQue_.template AllocTensor<float>();
        LocalTensor<float> dgammaFoldTmpTensor = dgammaTmpOutQue_.template AllocTensor<float>();

        // ReduceSum高阶api只输出A轴大小，按block补齐部分仍是0
        Duplicate(dbetaFoldTmpTensor, float(0.0), tilingData_->aInnerAlignedStg0);
        Duplicate(dgammaFoldTmpTensor, float(0.0), tilingData_->aInnerAlignedStg0);

        if (needDbeta_) {
            if constexpr (IsSameType<DY_DTYPE, float>::value) {
                AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(dbetaFoldTmpTensor, dyTensor, srcShape,
                                                                              false);
            } else {
                AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(
                    dbetaFoldTmpTensor, reduceInTmpTensor_[reduceTmpBufOffset_], srcShape, false);
            }
        }
        if constexpr (IsSameType<DY_DTYPE, float>::value) {
            dyInQue_.FreeTensor(dyTensor);
        }

        if (needDgamma_) {
            AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(dgammaFoldTmpTensor, reduceInTmpTensor_[0],
                                                                          srcShape, false);
        }

        Add(dbetaMainTmpTensor_, dbetaMainTmpTensor_, dbetaFoldTmpTensor, tilingData_->aInnerAlignedStg0);
        Add(dgammaMainTmpTensor_, dgammaMainTmpTensor_, dgammaFoldTmpTensor, tilingData_->aInnerAlignedStg0);

        dbetaTmpOutQue_.FreeTensor(dbetaFoldTmpTensor);
        dgammaTmpOutQue_.FreeTensor(dgammaFoldTmpTensor);
    }

    // withDgamma 为 false 时不读 x（xTensor 仅占位），只做 fp16/bf16 的 dy 转 fp32。
    __aicore__ inline void CalcDyAndX(LocalTensor<DY_DTYPE>& dyTensor, LocalTensor<DY_DTYPE>& xTensor,
                                      LocalTensor<float>& reduceTmpBufferTensor, __ubuf__ float* meanLocal,
                                      uint32_t curR0AlignedLen, uint16_t curAInnerLen, uint16_t curR1Len)
    {
        __ubuf__ DY_DTYPE* dyLocal = (__ubuf__ DY_DTYPE*)dyTensor.GetPhyAddr();
        __ubuf__ DY_DTYPE* xLocal = (__ubuf__ DY_DTYPE*)xTensor.GetPhyAddr();
        __ubuf__ float* dgammaReduceTmpLocal = (__ubuf__ float*)reduceTmpBufferTensor.GetPhyAddr();

        __ubuf__ float* dbetaReduceTmpLocal = (__ubuf__ float*)reduceTmpBufferTensor.GetPhyAddr() + reduceTmpBufOffset_;

        uint16_t loopNum = ops::CeilDiv(curR0AlignedLen, VL_FP32);

        // 分支放在循环外：需要 dgamma 时保持与训练版一致的指令顺序，不引入逐元素分支。
        if (needDgamma_) {
            __VEC_SCOPE__
            {
                MaskReg pregMask;
                MaskReg pregMaskAll = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
                RegTensor<float> regMean, regDy, regX;

                for (uint16_t i = 0; i < curAInnerLen; i++) {
                    uint32_t sreg = curR0AlignedLen;
                    LoadsTensorForDtypeT<float>(meanLocal, regMean, pregMaskAll, i);
                    for (uint16_t j = 0; j < loopNum; j++) {
                        pregMask = UpdateMask<float>(sreg);
                        for (uint16_t k = 0; k < curR1Len; k++) {
                            uint32_t offset = i * curR1Len * curR0AlignedLen + k * curR0AlignedLen + j * VL_FP32;
                            LoadOneTensor<DY_DTYPE>(xLocal, regX, pregMask, offset);
                            LoadOneTensor<DY_DTYPE>(dyLocal, regDy, pregMask, offset);

                            Sub(regX, regX, regMean, pregMask);
                            Mul(regX, regX, regDy, pregMask);
                            // dgamma 先归约后乘 rstd（段内不乘，归约终点统一乘一次）
                            StoreAlign((__ubuf__ float*)dgammaReduceTmpLocal + offset, regX, pregMask);

                            if constexpr (!IsSameType<DY_DTYPE, float>::value) {
                                if (needDbeta_) {
                                    StoreAlign((__ubuf__ float*)dbetaReduceTmpLocal + offset, regDy, pregMask);
                                }
                            }
                        }
                    }
                }
            }
        } else {
            __VEC_SCOPE__
            {
                MaskReg pregMask;
                RegTensor<float> regDy;

                for (uint16_t i = 0; i < curAInnerLen; i++) {
                    uint32_t sreg = curR0AlignedLen;
                    for (uint16_t j = 0; j < loopNum; j++) {
                        pregMask = UpdateMask<float>(sreg);
                        for (uint16_t k = 0; k < curR1Len; k++) {
                            uint32_t offset = i * curR1Len * curR0AlignedLen + k * curR0AlignedLen + j * VL_FP32;
                            LoadOneTensor<DY_DTYPE>(dyLocal, regDy, pregMask, offset);

                            if constexpr (!IsSameType<DY_DTYPE, float>::value) {
                                if (needDbeta_) {
                                    StoreAlign((__ubuf__ float*)dbetaReduceTmpLocal + offset, regDy, pregMask);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    __aicore__ inline void CopyOutDbetaDgammaTmp(const uint32_t curAInnerLen, const int64_t aOffset)
    {
        int64_t gmOffset = blkIdx_ * tilingData_->aDimAligned + aOffset;
        DataCopyExtParams copyOutParams;
        copyOutParams.blockCount = 1;
        copyOutParams.blockLen = curAInnerLen * sizeof(float);
        copyOutParams.srcStride = 0;
        copyOutParams.dstStride = 0;

        LocalTensor<float> dbetaOutTmpTensor = dbetaTmpOutQue_.DeQue<float>();
        DataCopyPad<float, PaddingMode::Normal>(dbetaTmpGm_[gmOffset], dbetaOutTmpTensor, copyOutParams);
        dbetaTmpOutQue_.FreeTensor(dbetaOutTmpTensor);

        LocalTensor<float> dgammaOutTmpTensor = dgammaTmpOutQue_.DeQue<float>();
        DataCopyPad<float, PaddingMode::Normal>(dgammaTmpGm_[gmOffset], dgammaOutTmpTensor, copyOutParams);
        dgammaTmpOutQue_.FreeTensor(dgammaOutTmpTensor);
    }

    __aicore__ inline int64_t GetCacheID(const int64_t idx)
    {
        return ScalarGetCountOfValue<1>(idx ^ (idx + CONST_ONE)) - CONST_ONE;
    }

    __aicore__ inline void UpdateCache(const LocalTensor<float>& dstTensor, const LocalTensor<float>& srcTensor,
                                       const int64_t cacheID, const uint32_t stride, const uint32_t count)
    {
        uint16_t outerLoopTimes = ops::CeilDiv(count, VL_FP32);
        uint16_t innerLoopTimes = cacheID;
        uint32_t outerLoopStride = VL_FP32;
        uint32_t innerLoopStride = stride;

        __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
        __ubuf__ float* cah = (__ubuf__ float*)dstTensor.GetPhyAddr() + cacheID * stride;
        __ubuf__ float* src = (__ubuf__ float*)srcTensor.GetPhyAddr();

        __VEC_SCOPE__
        {
            uint32_t sreg = static_cast<uint32_t>(count);
            AscendC::Reg::RegTensor<float> aReg, bReg;
            AscendC::Reg::MaskReg pMask;
            for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                pMask = AscendC::Reg::UpdateMask<float>(sreg);
                LoadAlign(aReg, (__ubuf__ float*)src + i * outerLoopStride);
                for (uint16_t j = 0; j < innerLoopTimes; ++j) {
                    LoadAlign(bReg, (__ubuf__ float*)dst + i * outerLoopStride + j * innerLoopStride);
                    Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
                }
                StoreAlign((__ubuf__ float*)cah + i * outerLoopStride, aReg, pMask);
            }
        }
    }

    // stage 1
    __aicore__ inline void CalcDbetaDgamma()
    {
        for (int64_t i = 0; i < tilingData_->aOuterStg1; i++) {
            uint16_t curAInnerLen = i != (tilingData_->aOuterStg1 - 1) ? tilingData_->aInnerStg1 :
                                                                         tilingData_->aTailStg1;

            int64_t offset = i * tilingData_->aInnerStg1;
            CopyInDbetaDgammaTmp(offset, curAInnerLen);
            // 加载 rstd[offset..+curAInnerLen) 供归约终点统一乘（先归约后乘）
            LocalTensor<float> rstdLocal = rstdInQue_.AllocTensor<float>();
            DataCopyExtParams rstdCopyParams;
            rstdCopyParams.blockCount = 1;
            rstdCopyParams.blockLen = curAInnerLen * sizeof(VAR_TYPE);
            rstdCopyParams.srcStride = 0;
            rstdCopyParams.dstStride = 0;
            DataCopyPadExtParams<VAR_TYPE> rstdPadParams{false, 0, 0, 0};
            DataCopyPad(rstdLocal.template ReinterpretCast<VAR_TYPE>(), runningVarGm_[offset], rstdCopyParams,
                        rstdPadParams);
            rstdInQue_.EnQue(rstdLocal);
            rstdLocal = rstdInQue_.template DeQue<float>();
            ConvertRunningVarToRstd<VAR_TYPE>(rstdLocal, curAInnerLen, epsilon_);
            __ubuf__ float* rstdLocalAddr = (__ubuf__ float*)rstdLocal.GetPhyAddr();

            LocalTensor<float> dbetaTmpIn = dbetaTmpInQue_.template DeQue<float>();
            LocalTensor<float> dgammaTmpIn = dgammaTmpInQue_.template DeQue<float>();
            LocalTensor<float> dbetaTmpOutTensor = dbetaTmpOutQue_.AllocTensor<float>();
            LocalTensor<float> dgammaTmpOutTensor = dgammaTmpOutQue_.AllocTensor<float>();

            uint32_t srcShape[2] = {static_cast<uint32_t>(tilingData_->usedCoreNums),
                                    static_cast<uint32_t>(tilingData_->aInnerStg1)};

            ReduceSum<float, AscendC::Pattern::Reduce::RA, true>(dbetaTmpOutTensor, dbetaTmpIn, srcShape, false);
            ReduceSum<float, AscendC::Pattern::Reduce::RA, true>(dgammaTmpOutTensor, dgammaTmpIn, srcShape, false);

            dbetaTmpInQue_.FreeTensor(dbetaTmpIn);
            dgammaTmpInQue_.FreeTensor(dgammaTmpIn);

            // 小shape输出处理
            LocalTensor<WEIGHT_DTYPE> dbetaOutTensor = dbetaOutQue_.AllocTensor<WEIGHT_DTYPE>();
            LocalTensor<WEIGHT_DTYPE> dgammaOutTensor = dgammaOutQue_.AllocTensor<WEIGHT_DTYPE>();

            __ubuf__ float* dbetaTmpOutLocal = (__ubuf__ float*)dbetaTmpOutTensor.GetPhyAddr();
            __ubuf__ float* dgammaTmpOutLocal = (__ubuf__ float*)dgammaTmpOutTensor.GetPhyAddr();
            __ubuf__ WEIGHT_DTYPE* dbetaOutLocal = (__ubuf__ WEIGHT_DTYPE*)dbetaOutTensor.GetPhyAddr();
            __ubuf__ WEIGHT_DTYPE* dgammaOutLocal = (__ubuf__ WEIGHT_DTYPE*)dgammaOutTensor.GetPhyAddr();

            uint16_t loopNum = ops::CeilDiv(static_cast<uint32_t>(curAInnerLen), VL_FP32);

            __VEC_SCOPE__
            {
                MaskReg pregMask;
                uint32_t sreg = curAInnerLen;
                RegTensor<float> regDbeta, regDgamma;

                RegTensor<float> regRstd;
                for (uint16_t i = 0; i < loopNum; i++) {
                    pregMask = UpdateMask<float>(sreg);
                    uint32_t offset = i * VL_FP32;
                    LoadOneTensor<float>(dbetaTmpOutLocal, regDbeta, pregMask, offset);
                    LoadOneTensor<float>(dgammaTmpOutLocal, regDgamma, pregMask, offset);
                    LoadOneTensor<float>(rstdLocalAddr, regRstd, pregMask, offset);
                    Mul(regDgamma, regDgamma, regRstd, pregMask);
                    StoreOneTensor<WEIGHT_DTYPE>(dbetaOutLocal, regDbeta, pregMask, offset);
                    StoreOneTensor<WEIGHT_DTYPE>(dgammaOutLocal, regDgamma, pregMask, offset);
                }
            }

            dbetaTmpOutQue_.EnQue(dbetaTmpOutTensor);
            dgammaTmpOutQue_.EnQue(dgammaTmpOutTensor);

            dbetaOutQue_.EnQue(dbetaOutTensor);
            dgammaOutQue_.EnQue(dgammaOutTensor);

            rstdInQue_.FreeTensor(rstdLocal); // 归约终点 rstd 用毕释放

            CopyOutDbetaDgamma(offset, curAInnerLen);
        }
    }

    __aicore__ inline void CopyInDbetaDgammaTmp(int64_t offset, int64_t curALen)
    {
        DataCopyPadExtParams<float> dataCopyPadExtParams;
        dataCopyPadExtParams.isPad = false;
        dataCopyPadExtParams.leftPadding = 0;
        dataCopyPadExtParams.rightPadding = 0;
        dataCopyPadExtParams.paddingValue = 0;

        DataCopyExtParams copyInParams;
        copyInParams.blockCount = tilingData_->usedCoreNums;
        copyInParams.blockLen = curALen * sizeof(float);
        copyInParams.srcStride = (tilingData_->aDimAligned - curALen) * sizeof(float);
        copyInParams.dstStride = (tilingData_->aInnerStg1 - curALen) * sizeof(float) / BLOCK_SIZE;

        LocalTensor<float> dbetaTmpTensor = dbetaTmpInQue_.AllocTensor<float>();
        DataCopyPad<float, PaddingMode::Normal>(dbetaTmpTensor, dbetaTmpGm_[offset], copyInParams,
                                                dataCopyPadExtParams);
        dbetaTmpInQue_.EnQue(dbetaTmpTensor);

        LocalTensor<float> dgammaTmpTensor = dgammaTmpInQue_.AllocTensor<float>();
        DataCopyPad<float, PaddingMode::Normal>(dgammaTmpTensor, dgammaTmpGm_[offset], copyInParams,
                                                dataCopyPadExtParams);
        dgammaTmpInQue_.EnQue(dgammaTmpTensor);
    }

    __aicore__ inline void CopyOutDbetaDgamma(int64_t offset, uint32_t curAInnerLen)
    {
        // 小shape输出
        DataCopyExtParams copyOutParams;
        copyOutParams.blockCount = 1;
        copyOutParams.blockLen = curAInnerLen * sizeof(WEIGHT_DTYPE);
        copyOutParams.srcStride = 0;
        copyOutParams.dstStride = 0;

        LocalTensor<WEIGHT_DTYPE> dbeta = dbetaOutQue_.DeQue<WEIGHT_DTYPE>();
        if ((outputMask_ & OUTPUT_MASK_DBETA) != OUTPUT_MASK_NONE) {
            DataCopyPad<WEIGHT_DTYPE, PaddingMode::Normal>(dbetaGm_[offset], dbeta, copyOutParams);
        }
        dbetaOutQue_.FreeTensor(dbeta);

        LocalTensor<WEIGHT_DTYPE> dgamma = dgammaOutQue_.DeQue<WEIGHT_DTYPE>();
        if ((outputMask_ & OUTPUT_MASK_DGAMMA) != OUTPUT_MASK_NONE) {
            DataCopyPad<WEIGHT_DTYPE, PaddingMode::Normal>(dgammaGm_[offset], dgamma, copyOutParams);
        }
        dgammaOutQue_.FreeTensor(dgamma);

        // The reduced FP32 values stay in UB: the inference dx does not read them back from the workspace.
        LocalTensor<float> dbetaTmp = dbetaTmpOutQue_.DeQue<float>();
        dbetaTmpOutQue_.FreeTensor(dbetaTmp);

        LocalTensor<float> dgammaTmp = dgammaTmpOutQue_.DeQue<float>();
        dgammaTmpOutQue_.FreeTensor(dgammaTmp);
    }

    // stage 2
    __aicore__ inline void CalcOutput()
    {
        for (int64_t i = 0; i < tilingData_->aOuterStg2; i++) {
            uint16_t curAInnerLen = i != (tilingData_->aOuterStg2 - 1) ? tilingData_->aInnerStg2 :
                                                                         tilingData_->aTailStg2;
            int64_t aOffset = i * tilingData_->aInnerStg2;
            CopyInDxParams(aOffset, curAInnerLen);

            LocalTensor<float> rstd = rstdInQue_.template DeQue<float>();
            ConvertRunningVarToRstd<VAR_TYPE>(rstd, curAInnerLen, epsilon_);
            LocalTensor<WEIGHT_DTYPE> gamma = gammaInQue_.template DeQue<WEIGHT_DTYPE>();

            __ubuf__ float* rstdAddr = (__ubuf__ float*)rstd.GetPhyAddr();
            __ubuf__ WEIGHT_DTYPE* gammaAddr = (__ubuf__ WEIGHT_DTYPE*)gamma.GetPhyAddr();

            int64_t r1OuterInCore = tilingData_->r1InnerOuterStg2;
            int64_t r1InerIncore = tilingData_->r1InnerInnerStg2;
            int64_t r1TailIncore = tilingData_->r1InnerTailStg2;
            if (isLastCore_) {
                r1OuterInCore = tilingData_->r1TailOuterStg2;
                r1TailIncore = tilingData_->r1TailTailStg2;
            }

            for (int64_t j = 0; j < r1OuterInCore; j++) {
                uint16_t curR1Len = j != (r1OuterInCore - 1) ? r1InerIncore : r1TailIncore;
                for (int64_t k = 0; k < tilingData_->r0OuterStg2; k++) {
                    int64_t dyOffset = j * tilingData_->aDim * tilingData_->r0Dim * r1InerIncore +
                                       i * tilingData_->aInnerStg2 * tilingData_->r0Dim + k * tilingData_->r0InnerStg2;

                    uint32_t curR0Len = tilingData_->r0InnerStg2;
                    uint32_t curR0AlignedLen = tilingData_->r0InnerStg2;
                    if (k == (tilingData_->r0OuterStg2 - 1)) {
                        curR0Len = tilingData_->r0TailStg2;
                        curR0AlignedLen = tilingData_->r0TailAlignedStg2;
                    }

                    CopyInDy(curAInnerLen, curR1Len, curR0Len, curR0AlignedLen, dyOffset);

                    LocalTensor<DY_DTYPE> dyTensor = dyInQue_.DeQue<DY_DTYPE>();
                    __ubuf__ DY_DTYPE* dyLocal = (__ubuf__ DY_DTYPE*)dyTensor.GetPhyAddr();

                    LocalTensor<DY_DTYPE> dxTensor = dxOutQue_.AllocTensor<DY_DTYPE>();
                    __ubuf__ DY_DTYPE* dxLocal = (__ubuf__ DY_DTYPE*)dxTensor.GetPhyAddr();

                    uint16_t loopNum = ops::CeilDiv(curR0Len, VL_FP32);

                    __VEC_SCOPE__
                    {
                        MaskReg pregMaskAll = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();

                        MaskReg pregMask;

                        RegTensor<float> regRstd, regGamma, regDy;
                        RegTensor<float> regGs;

                        for (uint16_t i = 0; i < curAInnerLen; i++) {
                            LoadsTensorForDtypeT<float>(rstdAddr, regRstd, pregMaskAll, i);
                            LoadsTensorForDtypeT<WEIGHT_DTYPE>(gammaAddr, regGamma, pregMaskAll, i);
                            // dx = dy * rstd * gamma, grad_scale = rstd * gamma（j 循环外每通道一次）
                            Mul(regGs, regRstd, regGamma, pregMaskAll);

                            uint32_t sreg = curR0Len;
                            for (uint16_t j = 0; j < loopNum; j++) { // r0
                                pregMask = UpdateMask<float>(sreg);
                                for (uint16_t k = 0; k < curR1Len; k++) {
                                    uint32_t offset = i * curR1Len * curR0AlignedLen + k * curR0AlignedLen +
                                                      j * VL_FP32;
                                    LoadOneTensor<DY_DTYPE>(dyLocal, regDy, pregMask, offset);
                                    Mul(regDy, regDy, regGs, pregMask);
                                    StoreOneTensor<DY_DTYPE>(dxLocal, regDy, pregMask, offset);
                                }
                            }
                        }
                    }
                    dyInQue_.FreeTensor(dyTensor);

                    dxOutQue_.EnQue(dxTensor);
                    CopyOutDx(curAInnerLen, curR1Len, curR0Len, curR0AlignedLen, dyOffset);
                }
            }

            rstdInQue_.FreeTensor(rstd);
            gammaInQue_.FreeTensor(gamma);
        }
    }

    __aicore__ inline void CopyInDyAndX(uint32_t curAInnerLen, uint32_t curR1Len, uint32_t curR0Len,
                                        uint32_t curR0AlignedLen, int64_t gmOffset)
    {
        // RAR -> AR
        LoopModeParams loopParams;
        loopParams.loop2Size = 1;
        loopParams.loop1Size = curAInnerLen;
        loopParams.loop2SrcStride = 0;
        loopParams.loop2DstStride = 0;
        loopParams.loop1SrcStride = tilingData_->r0Dim * sizeof(DY_DTYPE);
        loopParams.loop1DstStride = curR0AlignedLen * curR1Len * sizeof(DY_DTYPE);

        DataCopyPadExtParams<DY_DTYPE> dataCopyPadExtParams;
        dataCopyPadExtParams.isPad = true;
        dataCopyPadExtParams.leftPadding = 0;
        dataCopyPadExtParams.rightPadding = 0; // 默认补齐到block对齐，实际大小（curR0AlignedLen - curR0Len）;
        dataCopyPadExtParams.paddingValue = 0;

        DataCopyExtParams copyInParams;
        copyInParams.blockCount = curR1Len;
        copyInParams.blockLen = curR0Len * sizeof(DY_DTYPE);
        copyInParams.srcStride = (tilingData_->r0Dim * tilingData_->aDim - curR0Len) * sizeof(DY_DTYPE);
        copyInParams.dstStride = (curR0AlignedLen - curR0Len) * sizeof(DY_DTYPE) / BLOCK_SIZE;

        LocalTensor<DY_DTYPE> x = xInQue_.template AllocTensor<DY_DTYPE>();
        SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
        DataCopyPad<DY_DTYPE, PaddingMode::Normal>(x, xGm_[gmOffset], copyInParams, dataCopyPadExtParams);
        ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
        xInQue_.EnQue(x);

        LocalTensor<DY_DTYPE> dy = dyInQue_.template AllocTensor<DY_DTYPE>();
        SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
        DataCopyPad<DY_DTYPE, PaddingMode::Normal>(dy, dyGm_[gmOffset], copyInParams, dataCopyPadExtParams);
        ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
        dyInQue_.EnQue(dy);
    }

    __aicore__ inline void CopyOutDx(uint32_t curAInnerLen, uint32_t curR1Len, uint32_t curR0Len,
                                     uint32_t curR0AlignedLen, int64_t offset)
    {
        // AR-> RAR
        LoopModeParams loopParams;
        loopParams.loop2Size = 1;
        loopParams.loop1Size = curAInnerLen;
        loopParams.loop2SrcStride = 0;
        loopParams.loop2DstStride = 0;
        loopParams.loop1SrcStride = curR0AlignedLen * curR1Len * sizeof(DY_DTYPE);
        loopParams.loop1DstStride = tilingData_->r0Dim * sizeof(DY_DTYPE);

        DataCopyExtParams copyOutParams;
        copyOutParams.blockCount = curR1Len;
        copyOutParams.blockLen = curR0Len * sizeof(DY_DTYPE);
        copyOutParams.srcStride = (curR0AlignedLen - curR0Len) * sizeof(DY_DTYPE) / BLOCK_SIZE;
        copyOutParams.dstStride = (tilingData_->r0Dim * tilingData_->aDim - curR0Len) * sizeof(DY_DTYPE);

        SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);

        LocalTensor<DY_DTYPE> dxTensor = dxOutQue_.DeQue<DY_DTYPE>();
        if ((outputMask_ & OUTPUT_MASK_DX) != OUTPUT_MASK_NONE) {
            DataCopyPad<DY_DTYPE, PaddingMode::Normal>(dxGm_[offset], dxTensor, copyOutParams);
        }
        dxOutQue_.FreeTensor(dxTensor);

        ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    }

    // The inference dx pass needs dy only.
    __aicore__ inline void CopyInDy(uint32_t curAInnerLen, uint32_t curR1Len, uint32_t curR0Len,
                                    uint32_t curR0AlignedLen, int64_t gmOffset)
    {
        // RAR -> AR
        LoopModeParams loopParams;
        loopParams.loop2Size = 1;
        loopParams.loop1Size = curAInnerLen;
        loopParams.loop2SrcStride = 0;
        loopParams.loop2DstStride = 0;
        loopParams.loop1SrcStride = tilingData_->r0Dim * sizeof(DY_DTYPE);
        loopParams.loop1DstStride = curR0AlignedLen * curR1Len * sizeof(DY_DTYPE);

        DataCopyPadExtParams<DY_DTYPE> dataCopyPadExtParams;
        dataCopyPadExtParams.isPad = true;
        dataCopyPadExtParams.leftPadding = 0;
        dataCopyPadExtParams.rightPadding = 0; // 默认补齐到block对齐，实际大小（curR0AlignedLen - curR0Len）;
        dataCopyPadExtParams.paddingValue = 0;

        DataCopyExtParams copyInParams;
        copyInParams.blockCount = curR1Len;
        copyInParams.blockLen = curR0Len * sizeof(DY_DTYPE);
        copyInParams.srcStride = (tilingData_->r0Dim * tilingData_->aDim - curR0Len) * sizeof(DY_DTYPE);
        copyInParams.dstStride = (curR0AlignedLen - curR0Len) * sizeof(DY_DTYPE) / BLOCK_SIZE;

        LocalTensor<DY_DTYPE> dy = dyInQue_.template AllocTensor<DY_DTYPE>();
        SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
        DataCopyPad<DY_DTYPE, PaddingMode::Normal>(dy, dyGm_[gmOffset], copyInParams, dataCopyPadExtParams);
        ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
        dyInQue_.EnQue(dy);
    }

    // Running statistics are copied compactly into the FP32 queues and converted after the DeQue.
    __aicore__ inline void CopyInMeanAndRstd(int64_t offset, uint32_t dataLen)
    {
        DataCopyPadExtParams<MEAN_TYPE> meanPadParams;
        meanPadParams.isPad = false;
        meanPadParams.leftPadding = 0;
        meanPadParams.rightPadding = 0;
        meanPadParams.paddingValue = 0;
        DataCopyExtParams meanCopyParams;
        meanCopyParams.blockCount = 1;
        meanCopyParams.blockLen = dataLen * sizeof(MEAN_TYPE);
        meanCopyParams.srcStride = 0;
        meanCopyParams.dstStride = 0;

        DataCopyPadExtParams<VAR_TYPE> varPadParams;
        varPadParams.isPad = false;
        varPadParams.leftPadding = 0;
        varPadParams.rightPadding = 0;
        varPadParams.paddingValue = 0;
        DataCopyExtParams varCopyParams;
        varCopyParams.blockCount = 1;
        varCopyParams.blockLen = dataLen * sizeof(VAR_TYPE);
        varCopyParams.srcStride = 0;
        varCopyParams.dstStride = 0;

        LocalTensor<float> mean = meanInQue_.template AllocTensor<float>();
        DataCopyPad(mean.template ReinterpretCast<MEAN_TYPE>(), meanGm_[offset], meanCopyParams, meanPadParams);
        meanInQue_.EnQue(mean);

        LocalTensor<float> rstd = rstdInQue_.template AllocTensor<float>();
        DataCopyPad(rstd.template ReinterpretCast<VAR_TYPE>(), runningVarGm_[offset], varCopyParams, varPadParams);
        rstdInQue_.EnQue(rstd);
    }

    // The inference dx pass needs rstd and gamma only. Running statistics are copied compactly into the
    // FP32 queue and converted after the DeQue.
    __aicore__ inline void CopyInDxParams(int64_t offset, uint32_t dataLen)
    {
        DataCopyExtParams rstdCopyParams;
        rstdCopyParams.blockCount = 1;
        rstdCopyParams.blockLen = dataLen * sizeof(VAR_TYPE);
        rstdCopyParams.srcStride = 0;
        rstdCopyParams.dstStride = 0;
        DataCopyPadExtParams<VAR_TYPE> rstdPadParams{false, 0, 0, 0};
        LocalTensor<float> rstd = rstdInQue_.template AllocTensor<float>();
        DataCopyPad(rstd.template ReinterpretCast<VAR_TYPE>(), runningVarGm_[offset], rstdCopyParams, rstdPadParams);
        rstdInQue_.EnQue(rstd);

        DataCopyExtParams gammaCopyParams;
        gammaCopyParams.blockCount = 1;
        gammaCopyParams.blockLen = dataLen * sizeof(WEIGHT_DTYPE);
        gammaCopyParams.srcStride = 0;
        gammaCopyParams.dstStride = 0;
        DataCopyPadExtParams<WEIGHT_DTYPE> gammaPadParams{false, 0, 0, 0};
        LocalTensor<WEIGHT_DTYPE> gamma = gammaInQue_.template AllocTensor<WEIGHT_DTYPE>();
        DataCopyPad(gamma, gammaGm_[offset], gammaCopyParams, gammaPadParams);
        gammaInQue_.EnQue(gamma);
    }

private:
    const BatchNormGradV3InferGradRARSplitCoreR1TilingData* tilingData_{nullptr};
    TPipe* pipe_{nullptr};

    GlobalTensor<DY_DTYPE> dyGm_;
    GlobalTensor<DY_DTYPE> xGm_;
    GlobalTensor<MEAN_TYPE> meanGm_;
    GlobalTensor<VAR_TYPE> runningVarGm_;
    GlobalTensor<float> dbetaTmpGm_;
    GlobalTensor<float> dgammaTmpGm_;

    TQue<QuePosition::VECIN, BUFFER_DEPTH> dyInQue_;
    TQue<QuePosition::VECIN, BUFFER_DEPTH> xInQue_;
    TQue<QuePosition::VECIN, BUFFER_DEPTH> meanInQue_;
    TQue<QuePosition::VECIN, BUFFER_DEPTH> rstdInQue_;
    TBuf<TPosition::VECCALC> dbetaCacheBuffer_;
    TBuf<TPosition::VECCALC> dgammaCacheBuffer_;
    TBuf<TPosition::VECCALC> reduceInTmpBuffer_;
    TQue<QuePosition::VECOUT, BUFFER_DEPTH> dbetaTmpOutQue_;
    TQue<QuePosition::VECOUT, BUFFER_DEPTH> dgammaTmpOutQue_;

    LocalTensor<float> reduceInTmpTensor_;
    LocalTensor<float> dbetaMainTmpTensor_;
    LocalTensor<float> dgammaMainTmpTensor_;

    TQue<QuePosition::VECIN, BUFFER_DEPTH> dbetaTmpInQue_;
    TQue<QuePosition::VECIN, BUFFER_DEPTH> dgammaTmpInQue_;
    TQue<QuePosition::VECOUT, BUFFER_DEPTH> dbetaOutQue_;
    TQue<QuePosition::VECOUT, BUFFER_DEPTH> dgammaOutQue_;

    GlobalTensor<WEIGHT_DTYPE> gammaGm_;
    GlobalTensor<WEIGHT_DTYPE> dgammaGm_;
    GlobalTensor<WEIGHT_DTYPE> dbetaGm_;
    GlobalTensor<DY_DTYPE> dxGm_;
    TQue<QuePosition::VECIN, BUFFER_DEPTH> gammaInQue_;
    TQue<QuePosition::VECOUT, BUFFER_DEPTH> dxOutQue_;

    int64_t blkIdx_{0};
    int64_t reduceTmpBufOffset_{0};
    float epsilon_{0.0f};
    bool needDx_{false};
    bool needDgamma_{false};
    bool needDbeta_{false};
    bool isLastCore_{false};
};
} // namespace BNGV3InferGradRARSplitCoreR1
#endif // __BATCH_NORM_GRAD_V3_INFER_GRAD_RAR_SPLIT_CORE_R1_H__
