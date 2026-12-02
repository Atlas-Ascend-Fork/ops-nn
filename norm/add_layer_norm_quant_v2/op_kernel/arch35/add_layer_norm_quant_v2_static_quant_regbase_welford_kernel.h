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
 * \file add_layer_norm_quant_v2_static_quant_regbase_welford_kernel.h
 * \brief
 */

#ifndef ADD_LAYER_NORM_QUANT_V2_STATIC_QUANT_REGBASE_WELFORD_H
#define ADD_LAYER_NORM_QUANT_V2_STATIC_QUANT_REGBASE_WELFORD_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "add_layer_norm_quant_v2_regbase_helper.h"

namespace AddLayerNormQuantRegbase {
template <typename X1_TYPE, typename SCALE_TYPE, int32_t TILING_KEY, int32_t OPT_CODE, int32_t BUFFER_NUM = 1>
class KernelAddLayerNormV2StaticQuantRegbaseWelford {
public:
    __aicore__ inline KernelAddLayerNormV2StaticQuantRegbaseWelford(TPipe* pipe) { pipe_ = pipe; }

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR beta, GM_ADDR bias, GM_ADDR scale1,
                                GM_ADDR scale2, GM_ADDR zeroOffset1, GM_ADDR zeroOffset2, GM_ADDR y1, GM_ADDR y2,
                                GM_ADDR x, GM_ADDR layernormRes, GM_ADDR workspace,
                                const AddLayerNormQuantV2RegbaseTilingData* tilingData)
    {
        uint32_t coreIdx = GetBlockIdx();

        cols_ = tilingData->cols;
        colsLo_ = tilingData->colsLo;
        colsTail_ = tilingData->colsTail;
        colsPerLoop_ = tilingData->colsPerLoop;
        colsLoopCount_ = tilingData->colsLoopCount;
        eps_ = tilingData->eps;
        binaryAddNum_ = tilingData->binaryAddNum;
        binaryAddK_ = tilingData->binaryAddK;
        binaryAddLastNum_ = tilingData->binaryAddLastNum;
        outputX_ = tilingData->outputX;

        powerOfTwo_ = 1;
        while (powerOfTwo_ < colsPerLoop_) {
            powerOfTwo_ *= AddLayerNorm::NUM_TWO;
        }

        uint64_t gmOffset = (tilingData->rowsPerCore * cols_) * coreIdx;
        if (coreIdx < GetBlockNum() - 1) {
            // non-tail cores
            rowsPerCore_ = tilingData->rowsPerCore;
        } else {
            // tail cores
            rowsPerCore_ = tilingData->rowsPerTailCore;
        }

        x1Gm_.SetGlobalBuffer((__gm__ X1_TYPE*)(x1) + gmOffset);
        x2Gm_.SetGlobalBuffer((__gm__ X1_TYPE*)(x2) + gmOffset);
        if constexpr (IS_BIAS_ELEWISE) {
            biasGm_.SetGlobalBuffer((__gm__ X1_TYPE*)(bias) + gmOffset);
        } else if constexpr (IS_BIAS_BROADCAST) {
            biasGm_.SetGlobalBuffer((__gm__ X1_TYPE*)bias);
        }
        gammaGm_.SetGlobalBuffer((__gm__ X1_TYPE*)gamma);
        betaGm_.SetGlobalBuffer((__gm__ X1_TYPE*)beta);
        scale1Gm_.SetGlobalBuffer((__gm__ SCALE_TYPE*)scale1);
        CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, scale2Gm_.SetGlobalBuffer((__gm__ SCALE_TYPE*)scale2));
        CONST_CONDITIONAL_EXPR(IS_OFFSET1_EXIST, zeroOffset1Gm_.SetGlobalBuffer((__gm__ SCALE_TYPE*)zeroOffset1));
        CONST_CONDITIONAL_EXPR(IS_OFFSET2_EXIST, zeroOffset2Gm_.SetGlobalBuffer((__gm__ SCALE_TYPE*)zeroOffset2));

        y1Gm_.SetGlobalBuffer((__gm__ int8_t*)(y1) + gmOffset);
        y2Gm_.SetGlobalBuffer((__gm__ int8_t*)(y2) + gmOffset);
        xGm_.SetGlobalBuffer((__gm__ X1_TYPE*)(x) + gmOffset);
        if constexpr (IS_LAYERNORM_RES_EXIST) {
            layernormResGm_.SetGlobalBuffer((__gm__ X1_TYPE*)(layernormRes) + gmOffset);
        }

        colsPerLoopAlign_ = BLOCK_ALIGN(colsPerLoop_ * sizeof(X1_TYPE), blockSize_) / sizeof(X1_TYPE);

        pipe_->InitBuffer(x1Queue_, BUFFER_NUM, (colsPerLoopAlign_ * sizeof(X1_TYPE)));
        pipe_->InitBuffer(x2Queue_, BUFFER_NUM, (colsPerLoopAlign_ * sizeof(X1_TYPE)));
        if constexpr (IS_BIAS_ELEWISE || IS_BIAS_BROADCAST) {
            pipe_->InitBuffer(biasQueue_, BUFFER_NUM, (colsPerLoopAlign_ * sizeof(X1_TYPE)));
        }
        pipe_->InitBuffer(xQueue_, BUFFER_NUM, (colsPerLoopAlign_ * sizeof(X1_TYPE)));
        pipe_->InitBuffer(y1Queue_, BUFFER_NUM, (colsPerLoopAlign_ * sizeof(int8_t)));
        pipe_->InitBuffer(betaQueue_, BUFFER_NUM, (colsPerLoopAlign_ * sizeof(X1_TYPE)));
        pipe_->InitBuffer(gammaQueue_, BUFFER_NUM, (colsPerLoopAlign_ * sizeof(X1_TYPE)));
        pipe_->InitBuffer(scale1Queue_, BUFFER_NUM, (colsPerLoopAlign_ * sizeof(SCALE_TYPE)));

        CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST,
                               pipe_->InitBuffer(y2Queue_, BUFFER_NUM, (colsPerLoopAlign_ * sizeof(int8_t))));
        CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST,
                               pipe_->InitBuffer(scale2Queue_, BUFFER_NUM, (colsPerLoopAlign_ * sizeof(SCALE_TYPE))));
        CONST_CONDITIONAL_EXPR(IS_OFFSET1_EXIST, pipe_->InitBuffer(zeroOffset1Queue_, BUFFER_NUM,
                                                                   (colsPerLoopAlign_ * sizeof(SCALE_TYPE))));
        CONST_CONDITIONAL_EXPR(IS_OFFSET2_EXIST, pipe_->InitBuffer(zeroOffset2Queue_, BUFFER_NUM,
                                                                   (colsPerLoopAlign_ * sizeof(SCALE_TYPE))));

        pipe_->InitBuffer(meanTmpBuf_, blockSize_);
        pipe_->InitBuffer(rstdTmpBuf_, blockSize_);
        // 精确行和的逐 lane 补偿累加：[0,VL) accHi；[VL,2VL) accLo；[2VL] 中心化基准 x0
        pipe_->InitBuffer(meanAccBuf_, (9 * vlFp32_ + 24) * sizeof(float));
    }

    __aicore__ inline void CopyInputsToUB(LocalTensor<X1_TYPE> x1Local, LocalTensor<X1_TYPE> x2Local,
                                          LocalTensor<X1_TYPE> biasLocal, int64_t inputOffset, int64_t biasOffset,
                                          int32_t copyLen)
    {
        DataCopyPadExtParams<X1_TYPE> padParams = MakeZeroPadParams<X1_TYPE>(copyLen, blockSize_);
        DataCopyExtParams dataCopyParams = MakeDataCopyParams<X1_TYPE>(copyLen);
        DataCopyPad(x1Local, x1Gm_[inputOffset], dataCopyParams, padParams);
        x1Queue_.EnQue(x1Local);
        DataCopyPad(x2Local, x2Gm_[inputOffset], dataCopyParams, padParams);
        x2Queue_.EnQue(x2Local);
        if constexpr (IS_BIAS_ELEWISE || IS_BIAS_BROADCAST) {
            DataCopyPad(biasLocal, biasGm_[biasOffset], dataCopyParams, padParams);
            biasQueue_.EnQue(biasLocal);
        }
    }

    __aicore__ inline void CopyXToGm(LocalTensor<X1_TYPE> xLocal, int64_t xOffset, int32_t copyLen)
    {
        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = 1;
        dataCopyParams.blockLen = copyLen * sizeof(X1_TYPE);
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;

        DataCopyPad(xGm_[xOffset], xLocal, dataCopyParams);
    }

    __aicore__ inline void CopyXFromGm(LocalTensor<X1_TYPE> xLocal, int64_t xOffset, int32_t copyLen)
    {
        // 读回 pass1 已写出的 x 输出（fp32 原值逐位一致），供第二遍/y 复用，省掉 x1/x2(+bias) 重读
        DataCopyPadExtParams<X1_TYPE> padParams = MakeZeroPadParams<X1_TYPE>(copyLen, blockSize_);
        DataCopyExtParams dataCopyParams = MakeDataCopyParams<X1_TYPE>(copyLen);
        DataCopyPad(xLocal, xGm_[xOffset], dataCopyParams, padParams);
        x1Queue_.EnQue(xLocal);
    }

    __aicore__ inline void CopyLayernormResToGm(LocalTensor<X1_TYPE> resLocal, int64_t resOffset, int32_t copyLen)
    {
        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = 1;
        dataCopyParams.blockLen = copyLen * sizeof(X1_TYPE);
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;

        DataCopyPad(layernormResGm_[resOffset], resLocal, dataCopyParams);
    }

    __aicore__ inline void CopyYToGm(LocalTensor<int8_t> y1Local, LocalTensor<int8_t> y2Local, int64_t yOffset,
                                     int32_t copyLen)
    {
        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = 1;
        dataCopyParams.blockLen = copyLen * sizeof(int8_t);
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;

        DataCopyPad(y1Gm_[yOffset], y1Local, dataCopyParams);
        CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, DataCopyPad(y2Gm_[yOffset], y2Local, dataCopyParams));
    }

    __aicore__ inline void CopyQuantParams2UB(LocalTensor<SCALE_TYPE> scale1Local, LocalTensor<SCALE_TYPE> scale2Local,
                                              LocalTensor<SCALE_TYPE> offset1Local,
                                              LocalTensor<SCALE_TYPE> offset2Local, int64_t offset, int32_t copyLen)
    {
        // static per-tensor：GM 中只有 1 个元素，只搬首元素（后续由 LoadScalarQuantParam 广播）
        int32_t realCopyLen = IS_PER_TENSOR_SCALE ? 1 : copyLen;
        int64_t realOffset = IS_PER_TENSOR_SCALE ? 0 : offset;

        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = 1;
        dataCopyParams.blockLen = realCopyLen * sizeof(SCALE_TYPE);
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;
        DataCopyPad(scale1Local, scale1Gm_[realOffset], dataCopyParams, {});
        scale1Queue_.EnQue(scale1Local);
        if constexpr (IS_SCALE2_EXIST) {
            DataCopyPad(scale2Local, scale2Gm_[realOffset], dataCopyParams, {});
            scale2Queue_.EnQue(scale2Local);
        }
        if constexpr (IS_OFFSET1_EXIST) {
            DataCopyPad(offset1Local, zeroOffset1Gm_[realOffset], dataCopyParams, {});
            zeroOffset1Queue_.EnQue(offset1Local);
        }
        if constexpr (IS_OFFSET2_EXIST) {
            DataCopyPad(offset2Local, zeroOffset2Gm_[realOffset], dataCopyParams, {});
            zeroOffset2Queue_.EnQue(offset2Local);
        }
    }

    // FROM_X=true：x1Local 里已是 pass1 写出的精确 fp32 x（x1+x2+bias 原值），只装载这一张量；
    // x2/bias 不申请、不解引用。仅 fp32 + 需要 x 输出时启用（见 Process）。数值与重读完全一致。
    template <bool FROM_X>
    static __aicore__ inline void VFCalcYQuant(
        LocalTensor<X1_TYPE>& x1Local, LocalTensor<X1_TYPE>& x2Local, LocalTensor<X1_TYPE>& biasLocal,
        LocalTensor<X1_TYPE>& betaLocal, LocalTensor<X1_TYPE>& gammaLocal, LocalTensor<SCALE_TYPE>& scale1Local,
        LocalTensor<SCALE_TYPE>& scale2Local, LocalTensor<SCALE_TYPE>& offset1Local,
        LocalTensor<SCALE_TYPE>& offset2Local, float mean, float rstd, float x0Shift, LocalTensor<X1_TYPE>& yOutLocal,
        LocalTensor<int8_t>& y1Local, LocalTensor<int8_t>& y2Local, uint32_t colsCount, uint32_t vlFp32,
        __ubuf__ X1_TYPE* layernormResAddr = nullptr)
    {
        __ubuf__ X1_TYPE* x1Addr = (__ubuf__ X1_TYPE*)x1Local[0].GetPhyAddr();
        __ubuf__ X1_TYPE* x2Addr = nullptr;
        __ubuf__ X1_TYPE* betaAddr = (__ubuf__ X1_TYPE*)betaLocal[0].GetPhyAddr();
        __ubuf__ X1_TYPE* gammaAddr = (__ubuf__ X1_TYPE*)gammaLocal[0].GetPhyAddr();
        __ubuf__ SCALE_TYPE* scale1Addr = (__ubuf__ SCALE_TYPE*)scale1Local[0].GetPhyAddr();
        __ubuf__ int8_t* quant1OutAddr = (__ubuf__ int8_t*)y1Local[0].GetPhyAddr();

        __ubuf__ X1_TYPE* biasAddr = nullptr;
        __ubuf__ int8_t* quant2OutAddr;
        __ubuf__ SCALE_TYPE* scale2Addr;
        __ubuf__ SCALE_TYPE* offset1Addr;
        __ubuf__ SCALE_TYPE* offset2Addr;

        if constexpr (!FROM_X) {
            x2Addr = (__ubuf__ X1_TYPE*)x2Local[0].GetPhyAddr();
            if constexpr (IS_BIAS_ELEWISE || IS_BIAS_BROADCAST) {
                biasAddr = (__ubuf__ X1_TYPE*)biasLocal[0].GetPhyAddr();
            }
        }
        CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, quant2OutAddr, (__ubuf__ int8_t*)y2Local[0].GetPhyAddr());
        CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, scale2Addr, (__ubuf__ SCALE_TYPE*)scale2Local[0].GetPhyAddr());
        CONST_CONDITIONAL_ASSIGN(IS_OFFSET1_EXIST, offset1Addr, (__ubuf__ SCALE_TYPE*)offset1Local[0].GetPhyAddr());
        CONST_CONDITIONAL_ASSIGN(IS_OFFSET2_EXIST, offset2Addr, (__ubuf__ SCALE_TYPE*)offset2Local[0].GetPhyAddr());

        // uint32_t vlFp32 = vlFp32_;
        uint16_t colsLoopCount = CEIL_DIV(colsCount, vlFp32);

        __VEC_SCOPE__
        {
            RegTensor<float> x;
            RegTensor<float> y;
            RegTensor<float> beta;
            RegTensor<float> gamma;
            RegTensor<float> scale1;
            RegTensor<float> scale2;
            RegTensor<float> offset1;
            RegTensor<float> offset2;
            RegTensor<int8_t> quantOut1;
            RegTensor<int8_t> quantOut2;

            MaskReg pregLoop;
            MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();

            // static per-tensor：标量参数只广播一次，所有 col 分块复用
            if constexpr (IS_PER_TENSOR_SCALE) {
                LoadScalarQuantParam(scale1Addr, scale1, pregMain);
                CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, LoadScalarQuantParam(scale2Addr, scale2, pregMain));
                CONST_CONDITIONAL_EXPR(IS_OFFSET1_EXIST, LoadScalarQuantParam(offset1Addr, offset1, pregMain));
                CONST_CONDITIONAL_EXPR(IS_OFFSET2_EXIST, LoadScalarQuantParam(offset2Addr, offset2, pregMain));
            }

            uint32_t sreg0 = colsCount;
            for (uint16_t i = 0; i < colsLoopCount; i++) {
                pregLoop = UpdateMask<float>(sreg0);
                if constexpr (FROM_X) {
                    LoadInputToFp32V2<X1_TYPE>(x1Addr, i * vlFp32, x, pregLoop);
                } else {
                    LoadInputsToRegX1X2First<X1_TYPE, X1_TYPE, X1_TYPE, TILING_KEY>(
                        x1Addr, x2Addr, biasAddr, x, pregLoop, i * vlFp32, i * vlFp32, i * vlFp32);
                }
                LoadGammaBeta(gammaAddr, betaAddr, gamma, beta, pregLoop, i * vlFp32);
                if constexpr (!IS_PER_TENSOR_SCALE) {
                    LoadQuantParams(scale1Addr, scale1, pregLoop, i * vlFp32);
                    CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, LoadQuantParams(scale2Addr, scale2, pregLoop, i * vlFp32));
                    CONST_CONDITIONAL_EXPR(IS_OFFSET1_EXIST,
                                           LoadQuantParams(offset1Addr, offset1, pregLoop, i * vlFp32));
                    CONST_CONDITIONAL_EXPR(IS_OFFSET2_EXIST,
                                           LoadQuantParams(offset2Addr, offset2, pregLoop, i * vlFp32));
                }

                // dev = (x - x0) - mean(x-x0)：两段减法均精确（x0 为本行首元素，与 golden 的
                // xd = x - x[:, :1] 同域）；直接用 x - mean(x) 在 |x| >> 行内波动时会灾难性消去。
                Adds(x, x, -x0Shift, pregLoop);
                Adds(x, x, mean, pregLoop);
                Muls(y, x, rstd, pregLoop);
                Mul(y, y, gamma, pregLoop);
                Add(y, y, beta, pregLoop); // LayerNorm result
                SaturateFiniteToOutputRange<X1_TYPE>(y, pregLoop);
                if constexpr (IS_LAYERNORM_RES_EXIST) {
                    StoreRegToOutput<X1_TYPE>(layernormResAddr, y, pregLoop, i * vlFp32);
                }

                // Do Quant1
                if constexpr (IS_DIV_SCALE) {
                    Div(x, y, scale1, pregLoop);
                    CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, Div(y, y, scale2, pregLoop));
                } else {
                    Mul(x, y, scale1, pregLoop);
                    CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, Mul(y, y, scale2, pregLoop));
                }
                CONST_CONDITIONAL_EXPR(IS_OFFSET1_EXIST, Add(x, x, offset1, pregLoop));
                CONST_CONDITIONAL_EXPR(IS_OFFSET2_EXIST, Add(y, y, offset2, pregLoop));

                Round2Int8(quantOut1, x, pregLoop);
                CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, Round2Int8(quantOut2, y, pregLoop));

                StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>((__ubuf__ int8_t*)quant1OutAddr + i * vlFp32, quantOut1,
                                                              pregLoop);
                CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST,
                                       (StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(
                                           (__ubuf__ int8_t*)quant2OutAddr + i * vlFp32, quantOut2, pregLoop)));
            }
        }
    }

    __aicore__ inline void Process()
    {
        uint32_t coreIdx = GetBlockIdx();
        [[maybe_unused]] event_t eIdMte3ToVecRes{};
        if constexpr (IS_LAYERNORM_RES_EXIST) {
            eIdMte3ToVecRes = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>());
        }

        // 仅 fp32 且需要 x 输出时复用 pass1 写出的 x（原值逐位一致）：第二遍与 y 阶段改读它，
        // 省掉 x1/x2(+bias) 的两次 GM 重读。其他 dtype 的 x 输出会经历窄化 Cast，不能复用。
        bool fromX = false;
        if constexpr (IsSameType<X1_TYPE, float>::value) {
            fromX = outputX_;
        }
        [[maybe_unused]] event_t eIdMte3ToMte2X{};
        if (fromX) {
            eIdMte3ToMte2X = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE3_MTE2>());
        }

        int64_t inputOffset = 0;
        int64_t outputOffset = 0;

        for (int64_t i = 0; i < rowsPerCore_; i++) {
            int64_t inputOffsetTemp = inputOffset;
            int64_t outputOffsetTemp = outputOffset;
            int64_t biasOffset = 0;
            if constexpr (IS_BIAS_ELEWISE) {
                biasOffset = inputOffsetTemp;
            }

            LocalTensor<float> meanLocal = meanTmpBuf_.Get<float>();
            LocalTensor<float> rstdLocal = rstdTmpBuf_.Get<float>();
            LocalTensor<float> meanAccLocal = meanAccBuf_.Get<float>();

            for (int64_t j = 0; j < colsLoopCount_; j++) {
                int32_t copyLen = (j == colsLoopCount_ - 1) ? colsTail_ : colsPerLoop_;

                LocalTensor<X1_TYPE> x1Local = x1Queue_.template AllocTensor<X1_TYPE>();
                LocalTensor<X1_TYPE> x2Local = x2Queue_.template AllocTensor<X1_TYPE>();
                LocalTensor<X1_TYPE> biasLocal;
                if constexpr (IS_BIAS_ELEWISE || IS_BIAS_BROADCAST) {
                    biasLocal = biasQueue_.template AllocTensor<X1_TYPE>();
                }
                // copy in x1, x2, bias
                CopyInputsToUB(x1Local, x2Local, biasLocal, inputOffsetTemp, biasOffset, copyLen);

                x1Local = x1Queue_.template DeQue<X1_TYPE>();
                x2Local = x2Queue_.template DeQue<X1_TYPE>();

                if constexpr (IS_BIAS_ELEWISE || IS_BIAS_BROADCAST) {
                    biasLocal = biasQueue_.template DeQue<X1_TYPE>();
                }

                LocalTensor<X1_TYPE> xLocal = xQueue_.template AllocTensor<X1_TYPE>();

                uint16_t loopCount = CEIL_DIV(copyLen, vlFp32_);

                if (j == 0) {
                    VFWelfordParallelUpdateCommon<true, X1_TYPE, TILING_KEY>(x1Local, x2Local, biasLocal, xLocal,
                                                                             copyLen, loopCount, meanAccLocal,
                                                                             static_cast<float>(cols_));
                } else {
                    VFWelfordParallelUpdateCommon<false, X1_TYPE, TILING_KEY>(x1Local, x2Local, biasLocal, xLocal,
                                                                              copyLen, loopCount, meanAccLocal,
                                                                              static_cast<float>(cols_));
                }

                // copy out x
                if (outputX_) {
                    xQueue_.EnQue(xLocal);
                    xLocal = xQueue_.template DeQue<X1_TYPE>();
                    CopyXToGm(xLocal, outputOffsetTemp, copyLen);
                    if constexpr (IS_LAYERNORM_RES_EXIST) {
                        // 复用同一缓冲：x 已发出 MTE3 搬运，VF 随后要覆写它 -> 必须等 MTE3 读完
                        SetFlag<HardEvent::MTE3_V>(eIdMte3ToVecRes);
                        WaitFlag<HardEvent::MTE3_V>(eIdMte3ToVecRes);
                    }
                }

                xQueue_.FreeTensor(xLocal);
                x1Queue_.FreeTensor(x1Local);
                x2Queue_.FreeTensor(x2Local);
                if constexpr (IS_BIAS_ELEWISE || IS_BIAS_BROADCAST) {
                    biasQueue_.FreeTensor(biasLocal);
                }

                inputOffsetTemp += copyLen;
                outputOffsetTemp = inputOffsetTemp;
                biasOffset += copyLen;
            }

            if (fromX) {
                // pass1 的 x 输出由 MTE3 写出；第二遍/y 用 MTE2 读回，必须等写完成
                SetFlag<HardEvent::MTE3_MTE2>(eIdMte3ToMte2X);
                WaitFlag<HardEvent::MTE3_MTE2>(eIdMte3ToMte2X);
            }

            // 用逐 lane 补偿累加结果重算 mean / rstd（等价参考侧 fp64 统计量），见 VFRefineStatsFromAcc 注释
            VFRefineStatsFromAcc<X1_TYPE>(meanLocal, rstdLocal, meanAccLocal, 1, static_cast<float>(cols_),
                                          static_cast<uint32_t>(cols_), colsLo_, eps_);

            // 第二遍：用精修 mean 重算 var = fl32(Σ fl32(dev²)/n) 并据此得 rstd（参考侧同式），
            // 见 VFAccVarFromX / VFRefineVarFromAcc 注释。x 不驻留 UB，需再读一遍输入。
            inputOffsetTemp = inputOffset;
            biasOffset = 0;
            if constexpr (IS_BIAS_ELEWISE) {
                biasOffset = inputOffsetTemp;
            }
            {
                __ubuf__ float* meanAddr = (__ubuf__ float*)meanLocal[0].GetPhyAddr();
                __ubuf__ float* accAddr = (__ubuf__ float*)meanAccLocal.GetPhyAddr();
                for (int64_t j = 0; j < colsLoopCount_; j++) {
                    int32_t copyLen = (j == colsLoopCount_ - 1) ? colsTail_ : colsPerLoop_;
                    LocalTensor<X1_TYPE> x1Local = x1Queue_.template AllocTensor<X1_TYPE>();
                    LocalTensor<X1_TYPE> x2Local;
                    LocalTensor<X1_TYPE> biasLocal;
                    if (fromX) {
                        CopyXFromGm(x1Local, inputOffsetTemp, copyLen);
                        x1Local = x1Queue_.template DeQue<X1_TYPE>();
                    } else {
                        x2Local = x2Queue_.template AllocTensor<X1_TYPE>();
                        if constexpr (IS_BIAS_ELEWISE || IS_BIAS_BROADCAST) {
                            biasLocal = biasQueue_.template AllocTensor<X1_TYPE>();
                        }
                        CopyInputsToUB(x1Local, x2Local, biasLocal, inputOffsetTemp, biasOffset, copyLen);
                        x1Local = x1Queue_.template DeQue<X1_TYPE>();
                        x2Local = x2Queue_.template DeQue<X1_TYPE>();
                        if constexpr (IS_BIAS_ELEWISE || IS_BIAS_BROADCAST) {
                            biasLocal = biasQueue_.template DeQue<X1_TYPE>();
                        }
                    }
                    __ubuf__ X1_TYPE* biasAddr = nullptr;
                    if constexpr (IS_BIAS_ELEWISE || IS_BIAS_BROADCAST) {
                        if (!fromX) {
                            biasAddr = (__ubuf__ X1_TYPE*)biasLocal[0].GetPhyAddr();
                        }
                    }
                    if constexpr (IsSameType<X1_TYPE, float>::value) {
                        if (fromX) {
                            VFAccVarFromX<X1_TYPE, TILING_KEY, true>(
                                (__ubuf__ X1_TYPE*)x1Local[0].GetPhyAddr(), nullptr, nullptr, meanAddr, accAddr,
                                static_cast<uint64_t>(copyLen), CEIL_DIV(copyLen, vlFp32_), j == 0, vlFp32_);
                        } else {
                            VFAccVarFromX<X1_TYPE, TILING_KEY, false>(
                                (__ubuf__ X1_TYPE*)x1Local[0].GetPhyAddr(), (__ubuf__ X1_TYPE*)x2Local[0].GetPhyAddr(),
                                biasAddr, meanAddr, accAddr, static_cast<uint64_t>(copyLen), CEIL_DIV(copyLen, vlFp32_),
                                j == 0, vlFp32_);
                        }
                    } else {
                        VFAccVarFromX<X1_TYPE, TILING_KEY, false>((__ubuf__ X1_TYPE*)x1Local[0].GetPhyAddr(),
                                                                  (__ubuf__ X1_TYPE*)x2Local[0].GetPhyAddr(), biasAddr,
                                                                  meanAddr, accAddr, static_cast<uint64_t>(copyLen),
                                                                  CEIL_DIV(copyLen, vlFp32_), j == 0, vlFp32_);
                    }
                    x1Queue_.FreeTensor(x1Local);
                    if (!fromX) {
                        x2Queue_.FreeTensor(x2Local);
                        if constexpr (IS_BIAS_ELEWISE || IS_BIAS_BROADCAST) {
                            biasQueue_.FreeTensor(biasLocal);
                        }
                    }
                    inputOffsetTemp += copyLen;
                    biasOffset += copyLen;
                }
            }
            VFRefineVarFromAcc<X1_TYPE>(meanLocal, rstdLocal, meanAccLocal, static_cast<float>(cols_),
                                        static_cast<uint32_t>(cols_), colsLo_, eps_);

            event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
            SetFlag<HardEvent::V_S>(eventId);
            WaitFlag<HardEvent::V_S>(eventId);
            float mean = meanLocal(0) * float(-1.0);
            float rstd = rstdLocal(0);
            // 中心化基准 x0（VFRefineStatsFromAcc 从 meanAccBuf_ 转存到 meanLocal(1)）
            float x0Shift = meanLocal(1);

            // calc y with VF
            inputOffsetTemp = inputOffset;
            outputOffsetTemp = outputOffset;
            biasOffset = 0;
            if constexpr (IS_BIAS_ELEWISE) {
                biasOffset = inputOffsetTemp;
            }
            int64_t inputOffsetGamma = 0;
            for (int64_t j = 0; j < colsLoopCount_; j++) {
                int32_t copyLen = (j == colsLoopCount_ - 1) ? colsTail_ : colsPerLoop_;
                LocalTensor<X1_TYPE> x1Local = x1Queue_.template AllocTensor<X1_TYPE>();
                LocalTensor<X1_TYPE> x2Local;
                LocalTensor<X1_TYPE> biasLocal;
                if (!fromX) {
                    x2Local = x2Queue_.template AllocTensor<X1_TYPE>();
                    if constexpr (IS_BIAS_ELEWISE || IS_BIAS_BROADCAST) {
                        biasLocal = biasQueue_.template AllocTensor<X1_TYPE>();
                    }
                }
                LocalTensor<X1_TYPE> gammaLocal = gammaQueue_.template AllocTensor<X1_TYPE>();
                LocalTensor<X1_TYPE> betaLocal = betaQueue_.template AllocTensor<X1_TYPE>();

                LocalTensor<SCALE_TYPE> scale1Local = scale1Queue_.template AllocTensor<SCALE_TYPE>();
                LocalTensor<SCALE_TYPE> scale2Local;
                LocalTensor<SCALE_TYPE> offset1Local;
                LocalTensor<SCALE_TYPE> offset2Local;
                CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, scale2Local, scale2Queue_.template AllocTensor<SCALE_TYPE>());
                CONST_CONDITIONAL_ASSIGN(IS_OFFSET1_EXIST, offset1Local,
                                         zeroOffset1Queue_.template AllocTensor<SCALE_TYPE>());
                CONST_CONDITIONAL_ASSIGN(IS_OFFSET2_EXIST, offset2Local,
                                         zeroOffset2Queue_.template AllocTensor<SCALE_TYPE>());

                // copy in x1, x2, bias（fromX 时只从 x 输出读回单张量）
                if (fromX) {
                    CopyXFromGm(x1Local, inputOffsetTemp, copyLen);
                } else {
                    CopyInputsToUB(x1Local, x2Local, biasLocal, inputOffsetTemp, biasOffset, copyLen);
                }
                // copy in gamma, beta
                CopyGammaAndBetaToUBCommon(gammaLocal, betaLocal, gammaGm_, betaGm_, gammaQueue_, betaQueue_,
                                           inputOffsetGamma, copyLen, blockSize_);
                // copy in scale/offset
                CopyQuantParams2UB(scale1Local, scale2Local, offset1Local, offset2Local, inputOffsetGamma, copyLen);

                x1Local = x1Queue_.template DeQue<X1_TYPE>();
                if (!fromX) {
                    x2Local = x2Queue_.template DeQue<X1_TYPE>();
                    if constexpr (IS_BIAS_ELEWISE || IS_BIAS_BROADCAST) {
                        biasLocal = biasQueue_.template DeQue<X1_TYPE>();
                    }
                }

                gammaLocal = gammaQueue_.template DeQue<X1_TYPE>();
                betaLocal = betaQueue_.template DeQue<X1_TYPE>();

                scale1Local = scale1Queue_.template DeQue<SCALE_TYPE>();
                CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, scale2Local, scale2Queue_.template DeQue<SCALE_TYPE>());
                CONST_CONDITIONAL_ASSIGN(IS_OFFSET1_EXIST, offset1Local,
                                         zeroOffset1Queue_.template DeQue<SCALE_TYPE>());
                CONST_CONDITIONAL_ASSIGN(IS_OFFSET2_EXIST, offset2Local,
                                         zeroOffset2Queue_.template DeQue<SCALE_TYPE>());

                LocalTensor<int8_t> y1Local = y1Queue_.template AllocTensor<int8_t>();
                LocalTensor<int8_t> y2Local;
                CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, y2Local, y2Queue_.template AllocTensor<int8_t>());

                // layernorm_res 复用 xQueue_ 的一格暂存（x 已在本行/本块的归约阶段拷出，该 queue 此刻空闲）
                [[maybe_unused]] LocalTensor<X1_TYPE> layernormResLocal;
                __ubuf__ X1_TYPE* layernormResAddr = nullptr;
                if constexpr (IS_LAYERNORM_RES_EXIST) {
                    layernormResLocal = xQueue_.template AllocTensor<X1_TYPE>();
                    layernormResAddr = (__ubuf__ X1_TYPE*)layernormResLocal[0].GetPhyAddr();
                }

                if constexpr (IsSameType<X1_TYPE, float>::value) {
                    if (fromX) {
                        VFCalcYQuant<true>(x1Local, x2Local, biasLocal, betaLocal, gammaLocal, scale1Local, scale2Local,
                                           offset1Local, offset2Local, mean, rstd, x0Shift, x1Local, y1Local, y2Local,
                                           copyLen, vlFp32_, layernormResAddr);
                    } else {
                        VFCalcYQuant<false>(x1Local, x2Local, biasLocal, betaLocal, gammaLocal, scale1Local,
                                            scale2Local, offset1Local, offset2Local, mean, rstd, x0Shift, x1Local,
                                            y1Local, y2Local, copyLen, vlFp32_, layernormResAddr);
                    }
                } else {
                    VFCalcYQuant<false>(x1Local, x2Local, biasLocal, betaLocal, gammaLocal, scale1Local, scale2Local,
                                        offset1Local, offset2Local, mean, rstd, x0Shift, x1Local, y1Local, y2Local,
                                        copyLen, vlFp32_, layernormResAddr);
                }

                // copy out y
                y1Queue_.EnQue(y1Local);
                y1Local = y1Queue_.template DeQue<int8_t>();
                CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, y2Queue_.EnQue(y2Local));
                CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, y2Local, y2Queue_.template DeQue<int8_t>());
                CopyYToGm(y1Local, y2Local, outputOffsetTemp, copyLen);
                y1Queue_.FreeTensor(y1Local);
                CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, y2Queue_.FreeTensor(y2Local););

                if constexpr (IS_LAYERNORM_RES_EXIST) {
                    xQueue_.EnQue(layernormResLocal);
                    layernormResLocal = xQueue_.template DeQue<X1_TYPE>();
                    CopyLayernormResToGm(layernormResLocal, outputOffsetTemp, copyLen);
                    xQueue_.FreeTensor(layernormResLocal);
                }

                x1Queue_.FreeTensor(x1Local);
                if (!fromX) {
                    x2Queue_.FreeTensor(x2Local);
                    if constexpr (IS_BIAS_ELEWISE || IS_BIAS_BROADCAST) {
                        biasQueue_.FreeTensor(biasLocal);
                    }
                }

                betaQueue_.FreeTensor(betaLocal);
                gammaQueue_.FreeTensor(gammaLocal);

                scale1Queue_.FreeTensor(scale1Local);
                CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, scale2Queue_.FreeTensor(scale2Local));
                CONST_CONDITIONAL_EXPR(IS_OFFSET1_EXIST, zeroOffset1Queue_.FreeTensor(offset1Local));
                CONST_CONDITIONAL_EXPR(IS_OFFSET2_EXIST, zeroOffset2Queue_.FreeTensor(offset2Local));

                inputOffsetTemp += copyLen;
                outputOffsetTemp = inputOffsetTemp;
                inputOffsetGamma += copyLen;
                biasOffset += copyLen;
            }
            inputOffset = inputOffsetTemp;
            outputOffset = outputOffsetTemp;
        }
        if constexpr (IS_LAYERNORM_RES_EXIST) {
            GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_V>(eIdMte3ToVecRes);
        }
    }

private:
    TQue<QuePosition::VECIN, BUFFER_NUM> x1Queue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> x2Queue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> biasQueue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> gammaQueue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> betaQueue_;

    TQue<QuePosition::VECIN, BUFFER_NUM> scale1Queue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> scale2Queue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> zeroOffset1Queue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> zeroOffset2Queue_;

    TQue<QuePosition::VECOUT, BUFFER_NUM> y1Queue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> y2Queue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> xQueue_;

    TBuf<TPosition::VECCALC> meanTmpBuf_;
    TBuf<TPosition::VECCALC> rstdTmpBuf_;
    TBuf<TPosition::VECCALC> meanAccBuf_;

    GlobalTensor<X1_TYPE> x1Gm_;
    GlobalTensor<X1_TYPE> x2Gm_;
    GlobalTensor<X1_TYPE> biasGm_;
    GlobalTensor<X1_TYPE> gammaGm_;
    GlobalTensor<X1_TYPE> betaGm_;

    GlobalTensor<SCALE_TYPE> scale1Gm_;
    GlobalTensor<SCALE_TYPE> scale2Gm_;
    GlobalTensor<SCALE_TYPE> zeroOffset1Gm_;
    GlobalTensor<SCALE_TYPE> zeroOffset2Gm_;

    GlobalTensor<int8_t> y1Gm_;
    GlobalTensor<int8_t> y2Gm_;
    GlobalTensor<X1_TYPE> xGm_;
    GlobalTensor<X1_TYPE> layernormResGm_;

    uint32_t tailCoreStartIndex_;
    int64_t cols_;
    float colsLo_ = 0.0f; // n - fl32(n)，host 下发
    int64_t colsTail_;
    int64_t colsLoopCount_;
    int64_t colsPerLoop_;
    int64_t colsPerLoopAlign_;
    int64_t colsPerLoopAlignB16_;
    int64_t colsPerLoopAlignB32_;
    int64_t colsPerLoopAlignBias_;
    int64_t rowsPerCore_;
    int64_t binaryAddNum_;
    int64_t binaryAddK_;
    int64_t binaryAddLastNum_;
    int64_t powerOfTwo_;
    float eps_;

    bool outputX_;
    TPipe* pipe_ = nullptr;
};
} // namespace AddLayerNormQuantRegbase
#endif // ADD_LAYER_NORM_QUANT_V2_STATIC_QUANT_REGBASE_WELFORD_H
