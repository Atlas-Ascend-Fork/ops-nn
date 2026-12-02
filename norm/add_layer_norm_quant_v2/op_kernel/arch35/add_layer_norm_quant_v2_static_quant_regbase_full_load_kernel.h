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
 * \file add_layer_norm_quant_v2_static_quant_regbase_full_load_kernel.h
 * \brief
 */

#ifndef ADD_LAYER_NORM_QUANT_V2_STATIC_QUANT_REGBASE_FULL_LOAD_H
#define ADD_LAYER_NORM_QUANT_V2_STATIC_QUANT_REGBASE_FULL_LOAD_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "add_layer_norm_quant_v2_regbase_helper.h"

namespace AddLayerNormQuantRegbase {
template <typename X1_TYPE, typename SCALE_TYPE, int32_t TILING_KEY, int32_t OPT_CODE, int32_t BUFFER_NUM = 1>
class KernelAddLayerNormV2StaticQuantRegbaseFullLoad {
public:
    // 短行列转置通路上限与 y 的 fp32 行主序列宽（=int8 输出每行 32B 对齐）
    static constexpr uint32_t SMALL_COLS_MAX = 128U;
    static constexpr uint32_t SMALL_COLS_Y_PAD_ALIGN = 32U;
    // TransDataTo5HD 地址表长度与 fp32 每元素占用的 B16 槽数
    static constexpr int32_t TRANS_ADDR_LIST_SIZE = NCHW_CONV_ADDR_LIST_SIZE;
    static constexpr int32_t TRANS_B16_PER_B32 = 2;
    static constexpr int32_t TRANS_FP32_GROUP = TRANS_ADDR_LIST_SIZE / TRANS_B16_PER_B32;

    __aicore__ inline KernelAddLayerNormV2StaticQuantRegbaseFullLoad(TPipe* pipe) { pipe_ = pipe; }

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR beta, GM_ADDR bias, GM_ADDR scale1,
                                GM_ADDR scale2, GM_ADDR zeroOffset1, GM_ADDR zeroOffset2, GM_ADDR y1, GM_ADDR y2,
                                GM_ADDR x, GM_ADDR layernormRes, GM_ADDR workspace,
                                const AddLayerNormQuantV2RegbaseTilingData* tilingData)
    {
        uint32_t coreIdx = GetBlockIdx();

        colsPerLoop_ = tilingData->colsPerLoop;
        eps_ = tilingData->eps;
        binaryAddNum_ = tilingData->binaryAddNum;
        binaryAddK_ = tilingData->binaryAddK;
        binaryAddLastNum_ = tilingData->binaryAddLastNum;
        outputX_ = tilingData->outputX;

        powerOfTwo_ = 1;
        while (powerOfTwo_ < colsPerLoop_) {
            powerOfTwo_ *= AddLayerNorm::NUM_TWO;
        }

        int32_t rem = colsPerLoop_ % blockSize_;
        int32_t eleNumPerBlock = blockSize_ / sizeof(X1_TYPE); // 8 or 16
        dmaStride_ = (rem == 0) ? 0 : (blockSize_ - rem) / eleNumPerBlock;

        uint64_t gmOffset;
        uint64_t meanOffset;
        if (coreIdx < GetBlockNum() - 1) {
            // non-tail cores
            rowsPerCore_ = tilingData->rowsPerCore;
            rowsPerLoop_ = tilingData->rowsPerLoop;
            gmOffset = (tilingData->rowsPerCore * colsPerLoop_) * coreIdx;
            meanOffset = gmOffset / colsPerLoop_;
        } else {
            // tail cores
            rowsPerCore_ = tilingData->rowsPerTailCore;
            rowsPerLoop_ = tilingData->rowsPerLoop;
            gmOffset = (tilingData->rowsPerCore * colsPerLoop_) * coreIdx;
            meanOffset = gmOffset / colsPerLoop_;
        }
        rowsTail_ = (rowsPerCore_ % rowsPerLoop_ == 0) ? rowsPerLoop_ : (rowsPerCore_ % rowsPerLoop_);
        rowsLoopCount_ = CEIL_DIV(rowsPerCore_, rowsPerLoop_);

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

        // cols==1 走 lane-packed 通路：行就是 1 个元素，用紧致布局（无 32B 补齐），
        // 使一个 VL 向量正好覆盖 VL 行，搬运、计算、出参全部变成连续整块操作。
        colsPerLoopAlign_ = (colsPerLoop_ == 1U) ? 1U : BLOCK_ALIGN(colsPerLoop_, blockSize_);

        // cols==1 打包通路按 VL 整块读写，尾部会多读一个向量，统一留一个 VL 余量
        int64_t packedPadRows = (colsPerLoop_ == 1U) ? static_cast<int64_t>(vlFp32_) : 0;
        // gamma / beta / scales / zero-points 队列两条通路共用（每核只搬 cols 个元素）
        pipe_->InitBuffer(betaQueue_, 1, (colsPerLoopAlign_ * sizeof(X1_TYPE)));
        pipe_->InitBuffer(gammaQueue_, 1, (colsPerLoopAlign_ * sizeof(X1_TYPE)));
        pipe_->InitBuffer(scale1Queue_, 1, (colsPerLoopAlign_ * sizeof(SCALE_TYPE)));
        CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST,
                               pipe_->InitBuffer(scale2Queue_, 1, (colsPerLoopAlign_ * sizeof(SCALE_TYPE))));
        CONST_CONDITIONAL_EXPR(IS_OFFSET1_EXIST,
                               pipe_->InitBuffer(zeroOffset1Queue_, 1, (colsPerLoopAlign_ * sizeof(SCALE_TYPE))));
        CONST_CONDITIONAL_EXPR(IS_OFFSET2_EXIST,
                               pipe_->InitBuffer(zeroOffset2Queue_, 1, (colsPerLoopAlign_ * sizeof(SCALE_TYPE))));

        smallColsPath_ = (colsPerLoop_ > 1U && colsPerLoop_ <= static_cast<int64_t>(SMALL_COLS_MAX) &&
                          tilingData->smallColsRows > 0);
        if (smallColsPath_) {
            // ================= 短行列转置通路 UB =================
            // 按原生类型的最小 32B 行对齐（fp32→8, fp16/bf16→16）作为转置源/目的列数；
            // y 的 fp32 转置按 32 个 int8 一行的 32B 对齐补到 Ypad = ceil(cols/32)*32 列，
            // 量化后可直接按 32B 行距 DataCopyPad 写出（行首天然 32B 对齐）。
            const int64_t R = static_cast<int64_t>(tilingData->smallColsRows);
            smallColsR_ = R;
            smallColsPad_ = CEIL_DIV(colsPerLoop_, 32) * 32;
            int64_t rTileBase = static_cast<int64_t>(blockSize_ / sizeof(X1_TYPE));
            rTileBase = (rTileBase > 0) ? rTileBase : 1;
            smallColsNativeCols_ = ((colsPerLoop_ + rTileBase - 1) / rTileBase) * rTileBase;
            const int64_t C = colsPerLoop_;
            const int64_t N = smallColsNativeCols_;
            const int64_t PADY = smallColsPad_;
            // [3][C][R] 原生：x1/x2/bias 的转置输入暂存（按实际 cols，不按上限分配）
            pipe_->InitBuffer(smallColsInBuf_, 3 * C * R * sizeof(X1_TYPE));
            // [C][R] float：xd / dev 暂存
            pipe_->InitBuffer(smallColsXdBuf_, C * R * sizeof(float));
            // [native][R] 原生：x / layernorm_res 的转置源
            pipe_->InitBuffer(smallColsXSrcBuf_, N * R * sizeof(X1_TYPE));
            pipe_->InitBuffer(smallColsLnSrcBuf_, N * R * sizeof(X1_TYPE));
            // [PADY][R] float：饱和后 y 的 fp32 转置源
            pipe_->InitBuffer(smallColsYSrcBuf_, PADY * R * sizeof(float));
            // 转置目的：行主序 [R][native] / [R][PADY]；yRow 末尾多留一个 VL，尾部多读一个向量
            pipe_->InitBuffer(smallColsXRowBuf_, R * N * sizeof(X1_TYPE));
            pipe_->InitBuffer(smallColsLnRowBuf_, R * N * sizeof(X1_TYPE));
            pipe_->InitBuffer(smallColsYRowBuf_,
                              R * PADY * sizeof(float) + static_cast<int64_t>(vlFp32_) * sizeof(float));
            pipe_->InitBuffer(smallColsY1RowBuf_, R * PADY * sizeof(int8_t));
            CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, pipe_->InitBuffer(smallColsY2RowBuf_, R * PADY * sizeof(int8_t)));
            // 量化用的按列周期参数（长度 2*PADY 的 fp32 向量，元素 i = param[i % PADY]）
            pipe_->InitBuffer(smallColsS1XBuf_, 2 * PADY * sizeof(float));
            CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, pipe_->InitBuffer(smallColsS2XBuf_, 2 * PADY * sizeof(float)));
            CONST_CONDITIONAL_EXPR(IS_OFFSET1_EXIST, pipe_->InitBuffer(smallColsO1XBuf_, 2 * PADY * sizeof(float)));
            CONST_CONDITIONAL_EXPR(IS_OFFSET2_EXIST, pipe_->InitBuffer(smallColsO2XBuf_, 2 * PADY * sizeof(float)));
            if constexpr (IS_BIAS_BROADCAST) {
                pipe_->InitBuffer(biasQueue_, 1, (colsPerLoopAlign_ * sizeof(X1_TYPE)));
            }
        } else {
            smallColsR_ = 0;
            smallColsPad_ = 0;
            pipe_->InitBuffer(x1Queue_, BUFFER_NUM,
                              ((rowsPerLoop_ + packedPadRows) * colsPerLoopAlign_ * sizeof(X1_TYPE)));
            pipe_->InitBuffer(x2Queue_, BUFFER_NUM,
                              ((rowsPerLoop_ + packedPadRows) * colsPerLoopAlign_ * sizeof(X1_TYPE)));
            if constexpr (IS_BIAS_ELEWISE) {
                pipe_->InitBuffer(biasQueue_, BUFFER_NUM,
                                  ((rowsPerLoop_ + packedPadRows) * colsPerLoopAlign_ * sizeof(X1_TYPE)));
            } else if constexpr (IS_BIAS_BROADCAST) {
                pipe_->InitBuffer(biasQueue_, 1, (colsPerLoopAlign_ * sizeof(X1_TYPE)));
            }
            pipe_->InitBuffer(xQueue_, BUFFER_NUM,
                              ((rowsPerLoop_ + packedPadRows) * colsPerLoopAlign_ * sizeof(X1_TYPE)));
            pipe_->InitBuffer(y1Queue_, BUFFER_NUM,
                              ((rowsPerLoop_ + packedPadRows) * colsPerLoopAlign_ * sizeof(int8_t)));
            pipe_->InitBuffer(x32Queue_, ((rowsPerLoop_ + packedPadRows) * colsPerLoopAlign_ * sizeof(float)));
            CONST_CONDITIONAL_EXPR(
                IS_SCALE2_EXIST,
                pipe_->InitBuffer(y2Queue_, BUFFER_NUM, (rowsPerLoop_ * colsPerLoopAlign_ * sizeof(int8_t))));

            int64_t binaryAddBufSize = BLOCK_ALIGN((binaryAddNum_ / vlFp32_) * sizeof(float), blockSize_);
            if (binaryAddBufSize > 0) {
                pipe_->InitBuffer(binaryAddBuf_, binaryAddBufSize);
            }
            pipe_->InitBuffer(meanBuf_, BLOCK_ALIGN(rowsPerLoop_ * sizeof(float), blockSize_));
            // 精确跨 lane 归约的 scratch + lo（2*VL + 8 个 float）
            // 2*MEAN_REFINE_GROUP 个 lane 块（每行 hi/lo 各一）+ 每行 (hi,lo) 双字结果 + 对齐余量
            pipe_->InitBuffer(
                meanScratchBuf_,
                (2 * MEAN_REFINE_GROUP * vlFp32_ + 2 * MEAN_REFINE_GROUP + MEAN_REFINE_GROUP) * sizeof(float));
            pipe_->InitBuffer(rstdBuf_, BLOCK_ALIGN(rowsPerLoop_ * sizeof(float), blockSize_));
        }
    }

    __aicore__ inline void CopyBiasToUB(LocalTensor<X1_TYPE> biasLocal, int32_t copyLen)
    {
        DataCopyPadExtParams<X1_TYPE> padParams = MakeZeroPadParams<X1_TYPE>(copyLen, blockSize_);
        DataCopyExtParams dataCopyParams = MakeDataCopyParams<X1_TYPE>(copyLen);
        DataCopyPad(biasLocal, biasGm_[0], dataCopyParams, padParams);
        biasQueue_.EnQue(biasLocal);
    }

    __aicore__ inline void CopyInputsToUB(LocalTensor<X1_TYPE> x1Local, LocalTensor<X1_TYPE> x2Local,
                                          LocalTensor<X1_TYPE> biasLocal, int64_t inputOffset, int32_t copyLen,
                                          int32_t rowsCount)
    {
        DataCopyPadExtParams<X1_TYPE> padParams = MakeZeroPadParams<X1_TYPE>(copyLen, blockSize_);
        DataCopyExtParams dataCopyParams = MakeDataCopyParams<X1_TYPE>(copyLen, rowsCount, dmaStride_);
        if (colsPerLoop_ == 1U) { // 紧致布局：rowsCount 行就是 rowsCount 个连续元素
            dataCopyParams = MakeDataCopyParams<X1_TYPE>(rowsCount);
            padParams = MakeZeroPadParams<X1_TYPE>(rowsCount, blockSize_);
        }
        DataCopyPad(x1Local, x1Gm_[inputOffset], dataCopyParams, padParams);
        x1Queue_.EnQue(x1Local);
        DataCopyPad(x2Local, x2Gm_[inputOffset], dataCopyParams, padParams);
        x2Queue_.EnQue(x2Local);
        if constexpr (IS_BIAS_ELEWISE) {
            DataCopyPad(biasLocal, biasGm_[inputOffset], dataCopyParams, padParams);
            biasQueue_.EnQue(biasLocal);
        }
    }

    __aicore__ inline void CopyXToGm(LocalTensor<X1_TYPE> xLocal, int64_t xOffset, int32_t copyLen, int32_t rowsCount)
    {
        DataCopyExtParams xCopyParams;
        xCopyParams.blockCount = (colsPerLoop_ == 1U) ? 1 : rowsCount;
        xCopyParams.blockLen = ((colsPerLoop_ == 1U) ? rowsCount : copyLen) * sizeof(X1_TYPE);
        xCopyParams.srcStride = (colsPerLoop_ == 1U) ? 0 : dmaStride_;
        xCopyParams.dstStride = 0;

        DataCopyPad(xGm_[xOffset], xLocal, xCopyParams);
    }

    __aicore__ inline void CopyLayernormResToGm(LocalTensor<X1_TYPE> resLocal, int64_t resOffset, int32_t copyLen,
                                                int32_t rowsCount)
    {
        DataCopyExtParams resCopyParams;
        resCopyParams.blockCount = (colsPerLoop_ == 1U) ? 1 : rowsCount;
        resCopyParams.blockLen = ((colsPerLoop_ == 1U) ? rowsCount : copyLen) * sizeof(X1_TYPE);
        resCopyParams.srcStride = (colsPerLoop_ == 1U) ? 0 : dmaStride_;
        resCopyParams.dstStride = 0;

        DataCopyPad(layernormResGm_[resOffset], resLocal, resCopyParams);
    }

    __aicore__ inline void CopyYToGm(LocalTensor<int8_t> y1Local, LocalTensor<int8_t> y2Local, int64_t yOffset,
                                     int32_t copyLen, int32_t rowsCount)
    {
        DataCopyExtParams yCopyParams;
        yCopyParams.blockCount = (colsPerLoop_ == 1U) ? 1 : rowsCount;
        yCopyParams.blockLen = ((colsPerLoop_ == 1U) ? rowsCount : copyLen) * sizeof(int8_t);
        yCopyParams.srcStride = 0;
        yCopyParams.dstStride = 0;

        DataCopyPad(y1Gm_[yOffset], y1Local, yCopyParams);
        CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, DataCopyPad(y2Gm_[yOffset], y2Local, yCopyParams));
    }

    __aicore__ inline void CopyQuantParams2UB(LocalTensor<SCALE_TYPE> scale1Local, LocalTensor<SCALE_TYPE> scale2Local,
                                              LocalTensor<SCALE_TYPE> offset1Local,
                                              LocalTensor<SCALE_TYPE> offset2Local, int64_t offset, int32_t copyLen)
    {
        // static per-tensor：GM 中只有 1 个元素，只搬首元素（后续由 LoadScalarQuantParam 广播）
        int32_t realCopyLen = IS_PER_TENSOR_SCALE ? 1 : copyLen;
        int64_t realOffset = IS_PER_TENSOR_SCALE ? 0 : offset;

        DataCopyExtParams quantCopyParams;
        quantCopyParams.blockCount = 1;
        quantCopyParams.blockLen = realCopyLen * sizeof(SCALE_TYPE);
        quantCopyParams.srcStride = 0;
        quantCopyParams.dstStride = 0;
        DataCopyPad(scale1Local, scale1Gm_[realOffset], quantCopyParams, {});
        scale1Queue_.EnQue(scale1Local);

        if constexpr (IS_SCALE2_EXIST) {
            DataCopyPad(scale2Local, scale2Gm_[realOffset], quantCopyParams, {});
            scale2Queue_.EnQue(scale2Local);
        }
        if constexpr (IS_OFFSET1_EXIST) {
            DataCopyPad(offset1Local, zeroOffset1Gm_[realOffset], quantCopyParams, {});
            zeroOffset1Queue_.EnQue(offset1Local);
        }
        if constexpr (IS_OFFSET2_EXIST) {
            DataCopyPad(offset2Local, zeroOffset2Gm_[realOffset], quantCopyParams, {});
            zeroOffset2Queue_.EnQue(offset2Local);
        }
    }

    static __aicore__ inline void VFCalcYQuant(LocalTensor<float>& x32Local, LocalTensor<X1_TYPE>& betaLocal,
                                               LocalTensor<X1_TYPE>& gammaLocal, LocalTensor<float>& meanLocal,
                                               LocalTensor<float>& rstdLocal, LocalTensor<SCALE_TYPE>& scale1Local,
                                               LocalTensor<SCALE_TYPE>& scale2Local,
                                               LocalTensor<SCALE_TYPE>& offset1Local,
                                               LocalTensor<SCALE_TYPE>& offset2Local, LocalTensor<X1_TYPE>& yOutLocal,
                                               LocalTensor<int8_t>& y1Local, LocalTensor<int8_t>& y2Local,
                                               uint32_t rowsCount, uint32_t colsCount, uint32_t colsPerLoopAlign,
                                               uint32_t vlFp32, __ubuf__ X1_TYPE* layernormResAddr = nullptr)
    {
        __ubuf__ float* x32Addr = (__ubuf__ float*)x32Local[0].GetPhyAddr();
        __ubuf__ float* meanAddr = (__ubuf__ float*)meanLocal[0].GetPhyAddr();
        __ubuf__ float* rstdAddr = (__ubuf__ float*)rstdLocal[0].GetPhyAddr();
        __ubuf__ X1_TYPE* betaAddr = (__ubuf__ X1_TYPE*)betaLocal[0].GetPhyAddr();
        __ubuf__ X1_TYPE* gammaAddr = (__ubuf__ X1_TYPE*)gammaLocal[0].GetPhyAddr();
        __ubuf__ int8_t* quant1OutAddr = (__ubuf__ int8_t*)y1Local[0].GetPhyAddr();
        __ubuf__ SCALE_TYPE* scale1Addr = (__ubuf__ SCALE_TYPE*)scale1Local[0].GetPhyAddr();

        __ubuf__ int8_t* quant2OutAddr;
        __ubuf__ SCALE_TYPE* scale2Addr;
        __ubuf__ SCALE_TYPE* offset1Addr;
        __ubuf__ SCALE_TYPE* offset2Addr;

        CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, quant2OutAddr, (__ubuf__ int8_t*)y2Local[0].GetPhyAddr());
        CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, scale2Addr, (__ubuf__ SCALE_TYPE*)scale2Local[0].GetPhyAddr());
        CONST_CONDITIONAL_ASSIGN(IS_OFFSET1_EXIST, offset1Addr, (__ubuf__ SCALE_TYPE*)offset1Local[0].GetPhyAddr());
        CONST_CONDITIONAL_ASSIGN(IS_OFFSET2_EXIST, offset2Addr, (__ubuf__ SCALE_TYPE*)offset2Local[0].GetPhyAddr());

        uint16_t colsLoopCount = CEIL_DIV(colsCount, vlFp32);

        __VEC_SCOPE__
        {
            RegTensor<float> x;
            RegTensor<float> y;
            RegTensor<float> mean;
            RegTensor<float> rstd;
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

            // static per-tensor：标量参数只广播一次，所有 row/col 分块复用
            if constexpr (IS_PER_TENSOR_SCALE) {
                LoadScalarQuantParam(scale1Addr, scale1, pregMain);
                CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, LoadScalarQuantParam(scale2Addr, scale2, pregMain));
                CONST_CONDITIONAL_EXPR(IS_OFFSET1_EXIST, LoadScalarQuantParam(offset1Addr, offset1, pregMain));
                CONST_CONDITIONAL_EXPR(IS_OFFSET2_EXIST, LoadScalarQuantParam(offset2Addr, offset2, pregMain));
            }

            for (uint16_t k = 0; k < (uint16_t)rowsCount; k++) {
                uint32_t sreg0 = colsCount;
                uint32_t sreg1 = colsCount * 2;
                for (uint16_t i = 0; i < colsLoopCount; i++) {
                    pregLoop = UpdateMask<float>(sreg0);
                    LoadGammaBeta(gammaAddr, betaAddr, gamma, beta, pregLoop, i * vlFp32);
                    if constexpr (!IS_PER_TENSOR_SCALE) {
                        LoadQuantParams(scale1Addr, scale1, pregLoop, i * vlFp32);
                        CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST,
                                               LoadQuantParams(scale2Addr, scale2, pregLoop, i * vlFp32));
                        CONST_CONDITIONAL_EXPR(IS_OFFSET1_EXIST,
                                               LoadQuantParams(offset1Addr, offset1, pregLoop, i * vlFp32));
                        CONST_CONDITIONAL_EXPR(IS_OFFSET2_EXIST,
                                               LoadQuantParams(offset2Addr, offset2, pregLoop, i * vlFp32));
                    }

                    LoadAlign(x, ((__ubuf__ float*)x32Addr + i * vlFp32 + k * colsPerLoopAlign));
                    LoadAlign<float, LoadDist::DIST_BRC_B32>(mean, ((__ubuf__ float*)meanAddr + k));
                    LoadAlign<float, LoadDist::DIST_BRC_B32>(rstd, ((__ubuf__ float*)rstdAddr + k));
                    Sub(x, x, mean, pregLoop);
                    Mul(y, x, rstd, pregLoop);
                    Mul(y, y, gamma, pregLoop);
                    Add(y, y, beta, pregLoop); // LayerNorm result
                    SaturateFiniteToOutputRange<X1_TYPE>(y, pregLoop);
                    if constexpr (IS_LAYERNORM_RES_EXIST) {
                        StoreRegToOutput<X1_TYPE>(layernormResAddr, y, pregLoop, i * vlFp32 + k * colsPerLoopAlign);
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
                    StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(
                        (__ubuf__ int8_t*)quant1OutAddr + i * vlFp32 + k * colsPerLoopAlign, quantOut1, pregLoop);
                    CONST_CONDITIONAL_EXPR(
                        IS_SCALE2_EXIST,
                        (StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(
                            (__ubuf__ int8_t*)quant2OutAddr + i * vlFp32 + k * colsPerLoopAlign, quantOut2, pregLoop)));
                }
            }
        }
    }

    // ================= cols==1 lane-packed 通路 =================
    // cols==1 时行与行之间没有任何耦合：xd = fl32(x - x0) = x - x ≡ 0（±inf/NaN 输入为 NaN），
    // mean = fl32(Σxd/1) ≡ xd，dev = fl32(xd - mean) ≡ 0（或 NaN），var = fl32(dev²) ≡ 0（或 NaN），
    // rstd = 1/sqrt(var+eps)，y = ((dev·rstd)·γ)+β —— 全部逐 lane 成立。
    // 因此这里按「一个 VL 向量覆盖 VL 行」整块处理，没有跨 lane 归约、补偿累加或按行同步。
    // 与参考侧逐位一致：mean/var 的精确和只含一个元素，除法恒等，rstd 与出参都与原路径同式。
    static __aicore__ inline void VFColsOneX(__ubuf__ X1_TYPE* x1Addr, __ubuf__ X1_TYPE* x2Addr,
                                             __ubuf__ X1_TYPE* biasAddr, __ubuf__ X1_TYPE* xOutAddr,
                                             __ubuf__ float* x32Addr, uint32_t count, uint32_t vlFp32)
    {
        uint16_t loopCount = static_cast<uint16_t>(CEIL_DIV(count, vlFp32));
        __VEC_SCOPE__
        {
            RegTensor<float> x1;
            RegTensor<float> x2;
            RegTensor<float> bias;
            RegTensor<float> x;
            MaskReg pregLoop;
            MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
            if constexpr (IS_BIAS_BROADCAST) {
                LoadInputBroadcastToFp32V2(biasAddr, 0, bias, pregMain);
            }
            uint32_t sreg0 = count;
            for (uint16_t i = 0; i < loopCount; i++) {
                pregLoop = UpdateMask<float>(sreg0);
                LoadInputToFp32V2(x1Addr, i * vlFp32, x1, pregLoop);
                LoadInputToFp32V2(x2Addr, i * vlFp32, x2, pregLoop);
                Add(x, x1, x2, pregLoop);
                if constexpr (IS_BIAS_ELEWISE) {
                    LoadInputToFp32V2(biasAddr, i * vlFp32, bias, pregLoop);
                    Add(x, x, bias, pregLoop);
                } else if constexpr (IS_BIAS_BROADCAST) {
                    Add(x, x, bias, pregLoop);
                }
                StoreRegToOutput(xOutAddr, x, pregLoop, i * vlFp32);
                StoreAlign<float>(x32Addr + i * vlFp32, x, pregLoop);
            }
        }
    }

    static __aicore__ inline void VFColsOneYQuant(__ubuf__ float* x32Addr, __ubuf__ X1_TYPE* gammaAddr,
                                                  __ubuf__ X1_TYPE* betaAddr, __ubuf__ SCALE_TYPE* scale1Addr,
                                                  __ubuf__ SCALE_TYPE* scale2Addr, __ubuf__ SCALE_TYPE* offset1Addr,
                                                  __ubuf__ SCALE_TYPE* offset2Addr, __ubuf__ X1_TYPE* resAddr,
                                                  __ubuf__ int8_t* y1Addr, __ubuf__ int8_t* y2Addr, uint32_t count,
                                                  uint32_t vlFp32, float eps)
    {
        uint16_t loopCount = static_cast<uint16_t>(CEIL_DIV(count, vlFp32));
        __VEC_SCOPE__
        {
            RegTensor<float> x;
            RegTensor<float> xd;
            RegTensor<float> dev;
            RegTensor<float> sq;
            RegTensor<float> rstd;
            RegTensor<float> y;
            RegTensor<float> tmp;
            RegTensor<float> gamma;
            RegTensor<float> beta;
            RegTensor<float> scale1;
            RegTensor<float> scale2;
            RegTensor<float> offset1;
            RegTensor<float> offset2;
            RegTensor<int8_t> quantOut1;
            RegTensor<int8_t> quantOut2;
            MaskReg pregLoop;
            MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
            // cols==1 时 gamma/beta/scales/zero_points 都只有一个元素，统一走标量广播
            LoadScalarQuantParam(gammaAddr, gamma, pregMain);
            LoadScalarQuantParam(betaAddr, beta, pregMain);
            LoadScalarQuantParam(scale1Addr, scale1, pregMain);
            CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, LoadScalarQuantParam(scale2Addr, scale2, pregMain));
            CONST_CONDITIONAL_EXPR(IS_OFFSET1_EXIST, LoadScalarQuantParam(offset1Addr, offset1, pregMain));
            CONST_CONDITIONAL_EXPR(IS_OFFSET2_EXIST, LoadScalarQuantParam(offset2Addr, offset2, pregMain));
            uint32_t sreg0 = count;
            for (uint16_t i = 0; i < loopCount; i++) {
                pregLoop = UpdateMask<float>(sreg0);
                LoadAlign(x, x32Addr + i * vlFp32);
                Sub(xd, x, x, pregLoop);    // ≡ x - x0
                Sub(dev, xd, xd, pregLoop); // ≡ xd - mean ≡ 0（NaN 输入保持 NaN）
                Mul(sq, dev, dev, pregLoop);
                CalcRstdExact(rstd, sq, eps, pregMain);
                Mul(y, dev, rstd, pregLoop);
                Mul(y, y, gamma, pregLoop);
                Add(y, y, beta, pregLoop);
                SaturateFiniteToOutputRange<X1_TYPE>(y, pregLoop);
                if constexpr (IS_LAYERNORM_RES_EXIST) {
                    StoreRegToOutput<X1_TYPE>(resAddr, y, pregLoop, i * vlFp32);
                }
                if constexpr (IS_DIV_SCALE) {
                    Div(tmp, y, scale1, pregLoop);
                    CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, Div(y, y, scale2, pregLoop));
                } else {
                    Mul(tmp, y, scale1, pregLoop);
                    CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, Mul(y, y, scale2, pregLoop));
                }
                CONST_CONDITIONAL_EXPR(IS_OFFSET1_EXIST, Add(tmp, tmp, offset1, pregLoop));
                CONST_CONDITIONAL_EXPR(IS_OFFSET2_EXIST, Add(y, y, offset2, pregLoop));
                Round2Int8(quantOut1, tmp, pregLoop);
                CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, Round2Int8(quantOut2, y, pregLoop));
                StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>((__ubuf__ int8_t*)y1Addr + i * vlFp32, quantOut1,
                                                              pregLoop);
                CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST,
                                       (StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(
                                           (__ubuf__ int8_t*)y2Addr + i * vlFp32, quantOut2, pregLoop)));
            }
        }
    }

    // ================= 短行（2 <= cols <= SMALL_COLS_MAX）列转置通路 =================
    // 逐行处理时一行只占 cols/64 个 lane（cols=7 → 11%），但每行的装载/归约/精修固定开销不变：
    // 实测 cols=7 用例比主线慢 26 倍（11.1ms vs 0.42ms），vec_ratio≈1.0，是纯指令浪费。
    // 本通路用 NdDma 把 tile 按「列」搬进 UB：第 c 列的 rows 个元素在 UB 内连续，一个 VL 向量 = VL 行，
    // 于是行统计量退化为「逐 lane 相加 cols 次」，不需要任何跨 lane 归约或按行同步；
    // 出参再用 TransDataTo5HD 在 UB 内转回行主序，按 32B 行距 DataCopyPad 写出。
    // 数值口径完全不变：Σxd / Σdev² 仍用 Neumaier 补偿累加（cols<=8 项时精确），
    // mean/var 仍走双字除法（RefinedMeanDiv），rstd 仍走精确 1/sqrt（CalcRstdExact），
    // 出口仍做 SaturateFiniteToOutputRange、量化仍走 Round2Int8 —— 与 golden 的口径同值。

    // 按列搬入：GM [rows][cols] 的第 c 列（跨 rows 行）→ UB dst[dstOff + c*R ...] 连续 rows 个元素。
    // NdDma 是元素级 stride 的二维搬运，不会做 32B 补齐，这正是旧 DataCopyPad 方案失败的原因。
    __aicore__ inline void NdDmaCol(GlobalTensor<X1_TYPE>& gm, LocalTensor<X1_TYPE> dst, int64_t dstOff,
                                    int64_t elemBase, uint32_t rows)
    {
        static constexpr NdDmaConfig config = {false};
        NdDmaLoopInfo<2> info;
        info.loopSrcStride[0] = 1;
        info.loopSrcStride[1] = static_cast<uint64_t>(colsPerLoop_);
        info.loopDstStride[0] = static_cast<uint32_t>(smallColsR_);
        info.loopDstStride[1] = 1;
        info.loopSize[0] = static_cast<uint32_t>(colsPerLoop_);
        info.loopSize[1] = rows;
        NdDmaParams<X1_TYPE, 2> params = {info, 0};
        AscendC::DataCopy<X1_TYPE, 2, config>(dst[dstOff], gm[elemBase], params);
    }

    // UB 内 fp32 [rAligned][colStride] → [rows][rAligned] 转置（范式同 rms_norm_regbase_trans.h）。
    __aicore__ inline void ScTransposeFp32(LocalTensor<float>& src, LocalTensor<float>& dst, uint32_t curRows,
                                           uint32_t rAligned, uint32_t colStride)
    {
        int rRepeatTimes = static_cast<int>((static_cast<int64_t>(rAligned) + TRANS_FP32_GROUP - 1) / TRANS_FP32_GROUP);
        for (int i = 0; i < rRepeatTimes; i++) {
            TransDataTo5HDParams params;
            LocalTensor<float> srcList[TRANS_ADDR_LIST_SIZE];
            LocalTensor<float> dstList[TRANS_ADDR_LIST_SIZE];
            uint32_t aRepeatTimes = (curRows + TRANS_ADDR_LIST_SIZE - 1) / TRANS_ADDR_LIST_SIZE;
            params.repeatTimes = static_cast<uint8_t>(aRepeatTimes);
            params.srcRepStride = (aRepeatTimes == 1) ? 0 : TRANS_B16_PER_B32;
            params.dstRepStride = (aRepeatTimes == 1) ? 0 : (TRANS_ADDR_LIST_SIZE * rRepeatTimes);
            for (int j = 0; j < TRANS_FP32_GROUP; j++) {
                uint32_t offset = TRANS_FP32_GROUP * colStride * i + colStride * j;
                srcList[j] = src[offset];
                srcList[j + TRANS_FP32_GROUP] = src[offset + TRANS_FP32_GROUP];
            }
            for (int j = 0; j < TRANS_FP32_GROUP; j++) {
                uint32_t offset = TRANS_FP32_GROUP * i + TRANS_FP32_GROUP * rRepeatTimes * j;
                dstList[j * TRANS_B16_PER_B32] = dst[offset];
                dstList[j * TRANS_B16_PER_B32 + 1] = dst[offset + TRANS_FP32_GROUP * TRANS_FP32_GROUP * rRepeatTimes];
            }
            AscendC::TransDataTo5HD<float>(dstList, srcList, params);
        }
    }

    // UB 内 16bit [rAligned][colStride] → [rows][rAligned] 转置（fp16/bf16）。
    __aicore__ inline void ScTransposeB16(LocalTensor<X1_TYPE>& src, LocalTensor<X1_TYPE>& dst, uint32_t curRows,
                                          uint32_t rAligned, uint32_t colStride, uint32_t rTileBase)
    {
        int rRepeatTimes = static_cast<int>((static_cast<int64_t>(rAligned) + rTileBase - 1) / rTileBase);
        uint32_t aRepeatTimes = (curRows + rTileBase - 1) / rTileBase;
        for (int i = 0; i < rRepeatTimes; i++) {
            TransDataTo5HDParams params;
            LocalTensor<X1_TYPE> srcList[TRANS_ADDR_LIST_SIZE];
            LocalTensor<X1_TYPE> dstList[TRANS_ADDR_LIST_SIZE];
            params.repeatTimes = static_cast<uint8_t>(aRepeatTimes);
            params.srcRepStride = (aRepeatTimes == 1) ? 0 : 1;
            params.dstRepStride = (aRepeatTimes == 1) ? 0 : static_cast<uint16_t>(rTileBase * rRepeatTimes);
            for (int j = 0; j < TRANS_ADDR_LIST_SIZE; j++) {
                srcList[j] = src[rTileBase * colStride * i + colStride * j];
            }
            for (int j = 0; j < TRANS_ADDR_LIST_SIZE; j++) {
                dstList[j] = dst[rTileBase * i + rAligned * j];
            }
            AscendC::TransDataTo5HD<X1_TYPE>(dstList, srcList, params);
        }
    }

    __aicore__ inline void ScTransposeNative(LocalTensor<X1_TYPE>& src, LocalTensor<X1_TYPE>& dst, uint32_t curRows,
                                             uint32_t rAligned, uint32_t colStride, uint32_t rTileBase)
    {
        if constexpr (IsSameType<X1_TYPE, float>::value) {
            ScTransposeFp32(src, dst, curRows, rAligned, colStride);
        } else {
            ScTransposeB16(src, dst, curRows, rAligned, colStride, rTileBase);
        }
    }

    // 把按列量化参数展开成长度 2*PADY 的周期向量（元素 i = param[i % PADY]），供行主序量化整块复用。
    // cols<=PADY：真实列参数覆盖 [0,cols)，其余补 1.0（padding 列只写不拷出，值任意但需有限）。
    template <typename ST>
    __aicore__ inline void BuildPeriodicParam(__ubuf__ ST* srcAddr, __ubuf__ float* dstAddr, uint32_t cols,
                                              uint32_t padY)
    {
        __VEC_SCOPE__
        {
            RegTensor<float> v;
            RegTensor<float> one;
            MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregLoop;
            Duplicate(one, 1.0f, pregAll);
            for (uint16_t off = 0; off < static_cast<uint16_t>(2 * padY); off += static_cast<uint16_t>(vlFp32_)) {
                StoreAlign(dstAddr + off, one, pregAll);
            }
            if constexpr (IS_PER_TENSOR_SCALE) {
                LoadScalarQuantParam(srcAddr, v, pregAll);
                // 只写满 padY 个 lane（StoreAlign 的未激活 lane 不落盘），避免写穿 2*padY 缓冲
                for (uint16_t off = 0; off < static_cast<uint16_t>(padY); off += static_cast<uint16_t>(vlFp32_)) {
                    uint32_t n = padY - off;
                    n = (n > static_cast<uint32_t>(vlFp32_)) ? static_cast<uint32_t>(vlFp32_) : n;
                    uint32_t s0 = n;
                    pregLoop = UpdateMask<float>(s0);
                    StoreAlign(dstAddr + off, v, pregLoop);
                    StoreAlign(dstAddr + padY + off, v, pregLoop);
                }
            } else {
                for (uint16_t off = 0; off < static_cast<uint16_t>(cols); off += static_cast<uint16_t>(vlFp32_)) {
                    uint32_t s0 = cols - off;
                    pregLoop = UpdateMask<float>(s0);
                    LoadQuantParams(srcAddr, v, pregLoop, off);
                    StoreAlign(dstAddr + off, v, pregLoop);
                    StoreAlign(dstAddr + padY + off, v, pregLoop);
                }
            }
        }
    }

    // 行主序 y（fp32 [rows][PADY]）→ 量化 int8，按 32B 行距写出。
    // PADY<=VL 时一次覆盖多个整行；PADY>VL 时每行分多个 VL 块。量化参数为周期向量（元素 i = param[i%PADY]）。
    __aicore__ inline void ScQuantRowMajor(uint32_t rows)
    {
        __ubuf__ float* yAddr = (__ubuf__ float*)smallColsYRowBuf_.Get<float>().GetPhyAddr();
        __ubuf__ int8_t* y1Addr = (__ubuf__ int8_t*)smallColsY1RowBuf_.Get<int8_t>().GetPhyAddr();
        __ubuf__ int8_t* y2Addr = nullptr;
        CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, y2Addr,
                                 (__ubuf__ int8_t*)smallColsY2RowBuf_.Get<int8_t>().GetPhyAddr());
        __ubuf__ float* s1Addr = (__ubuf__ float*)smallColsS1XBuf_.Get<float>().GetPhyAddr();
        __ubuf__ float* s2Addr = nullptr;
        __ubuf__ float* o1Addr = nullptr;
        __ubuf__ float* o2Addr = nullptr;
        CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, s2Addr, (__ubuf__ float*)smallColsS2XBuf_.Get<float>().GetPhyAddr());
        CONST_CONDITIONAL_ASSIGN(IS_OFFSET1_EXIST, o1Addr, (__ubuf__ float*)smallColsO1XBuf_.Get<float>().GetPhyAddr());
        CONST_CONDITIONAL_ASSIGN(IS_OFFSET2_EXIST, o2Addr, (__ubuf__ float*)smallColsO2XBuf_.Get<float>().GetPhyAddr());
        const uint32_t padY = static_cast<uint32_t>(smallColsPad_);
        const uint32_t vl = static_cast<uint32_t>(vlFp32_);
        uint32_t rowsPerVec = vl / padY;
        rowsPerVec = (rowsPerVec == 0U) ? 1U : rowsPerVec;
        __VEC_SCOPE__
        {
            RegTensor<float> s1;
            RegTensor<float> s2;
            RegTensor<float> o1;
            RegTensor<float> o2;
            RegTensor<float> yv;
            RegTensor<float> q;
            RegTensor<int8_t> q1;
            RegTensor<int8_t> q2;
            MaskReg pregLoop;
            // 向量循环的归纳变量必须是 uint16_t（regbase VEC_SCOPE 约束）
            for (uint16_t a = 0; a < static_cast<uint16_t>(rows); a += static_cast<uint16_t>(rowsPerVec)) {
                uint32_t remainRows = static_cast<uint32_t>(rows) - a;
                uint32_t floatCount = remainRows * padY;
                uint32_t span = rowsPerVec * padY;
                floatCount = (floatCount < span) ? floatCount : span;
                for (uint16_t off = 0; off < static_cast<uint16_t>(span); off += static_cast<uint16_t>(vl)) {
                    uint32_t n = floatCount - off;
                    n = (n > vl) ? vl : n;
                    uint32_t s0 = n;
                    pregLoop = UpdateMask<float>(s0);
                    LoadAlign(s1, s1Addr + off);
                    CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, LoadAlign(s2, s2Addr + off));
                    CONST_CONDITIONAL_EXPR(IS_OFFSET1_EXIST, LoadAlign(o1, o1Addr + off));
                    CONST_CONDITIONAL_EXPR(IS_OFFSET2_EXIST, LoadAlign(o2, o2Addr + off));
                    LoadAlign(yv, yAddr + a * padY + off);
                    if constexpr (IS_DIV_SCALE) {
                        Div(q, yv, s1, pregLoop);
                    } else {
                        Mul(q, yv, s1, pregLoop);
                    }
                    CONST_CONDITIONAL_EXPR(IS_OFFSET1_EXIST, Add(q, q, o1, pregLoop));
                    Round2Int8(q1, q, pregLoop);
                    StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(y1Addr + a * padY + off, q1, pregLoop);
                    if constexpr (IS_SCALE2_EXIST) {
                        if constexpr (IS_DIV_SCALE) {
                            Div(q, yv, s2, pregLoop);
                        } else {
                            Mul(q, yv, s2, pregLoop);
                        }
                        CONST_CONDITIONAL_EXPR(IS_OFFSET2_EXIST, Add(q, q, o2, pregLoop));
                        Round2Int8(q2, q, pregLoop);
                        StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(y2Addr + a * padY + off, q2, pregLoop);
                    }
                }
            }
        }
    }

    __aicore__ inline void CopyOutNativeRow(LocalTensor<X1_TYPE>& rowT, GlobalTensor<X1_TYPE>& gm, int64_t elemBase,
                                            uint32_t rows)
    {
        DataCopyExtParams p;
        p.blockCount = static_cast<uint16_t>(rows);
        p.blockLen = static_cast<uint32_t>(colsPerLoop_ * sizeof(X1_TYPE));
        p.srcStride = 0;
        p.dstStride = 0;
        DataCopyPad(gm[elemBase], rowT, p);
    }

    __aicore__ inline void CopyOutInt8Row(LocalTensor<int8_t>& rowT, GlobalTensor<int8_t>& gm, int64_t elemBase,
                                          uint32_t rows)
    {
        DataCopyExtParams p;
        p.blockCount = static_cast<uint16_t>(rows);
        p.blockLen = static_cast<uint32_t>(colsPerLoop_);
        p.srcStride = 0;
        p.dstStride = 0;
        DataCopyPad(gm[elemBase], rowT, p);
    }

    __aicore__ inline void ProcessSmallCols()
    {
        const uint32_t cols = static_cast<uint32_t>(colsPerLoop_);
        const uint32_t R = static_cast<uint32_t>(smallColsR_);
        const uint32_t nativeCols = static_cast<uint32_t>(smallColsNativeCols_);
        const uint32_t padY = static_cast<uint32_t>(smallColsPad_);
        const uint32_t rTileBase = static_cast<uint32_t>(blockSize_ / sizeof(X1_TYPE));

        LocalTensor<X1_TYPE> inT = smallColsInBuf_.Get<X1_TYPE>();
        LocalTensor<float> xdT = smallColsXdBuf_.Get<float>();
        LocalTensor<X1_TYPE> xSrcT = smallColsXSrcBuf_.Get<X1_TYPE>();
        LocalTensor<X1_TYPE> lnSrcT = smallColsLnSrcBuf_.Get<X1_TYPE>();
        LocalTensor<float> ySrcT = smallColsYSrcBuf_.Get<float>();
        LocalTensor<X1_TYPE> xRowT = smallColsXRowBuf_.Get<X1_TYPE>();
        LocalTensor<X1_TYPE> lnRowT = smallColsLnRowBuf_.Get<X1_TYPE>();
        LocalTensor<float> yRowT = smallColsYRowBuf_.Get<float>();
        LocalTensor<int8_t> y1RowT = smallColsY1RowBuf_.Get<int8_t>();
        LocalTensor<int8_t> y2RowT;
        CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, y2RowT, smallColsY2RowBuf_.Get<int8_t>());

        __ubuf__ X1_TYPE* xSrcAddr = (__ubuf__ X1_TYPE*)xSrcT.GetPhyAddr();
        __ubuf__ X1_TYPE* lnSrcAddr = (__ubuf__ X1_TYPE*)lnSrcT.GetPhyAddr();
        __ubuf__ float* xdAddr = (__ubuf__ float*)xdT.GetPhyAddr();
        __ubuf__ float* ySrcAddr = (__ubuf__ float*)ySrcT.GetPhyAddr();

        LocalTensor<X1_TYPE> gammaLocal = gammaQueue_.template AllocTensor<X1_TYPE>();
        LocalTensor<X1_TYPE> betaLocal = betaQueue_.template AllocTensor<X1_TYPE>();
        LocalTensor<SCALE_TYPE> s1L = scale1Queue_.template AllocTensor<SCALE_TYPE>();
        LocalTensor<SCALE_TYPE> s2L;
        LocalTensor<SCALE_TYPE> o1L;
        LocalTensor<SCALE_TYPE> o2L;
        CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, s2L, scale2Queue_.template AllocTensor<SCALE_TYPE>());
        CONST_CONDITIONAL_ASSIGN(IS_OFFSET1_EXIST, o1L, zeroOffset1Queue_.template AllocTensor<SCALE_TYPE>());
        CONST_CONDITIONAL_ASSIGN(IS_OFFSET2_EXIST, o2L, zeroOffset2Queue_.template AllocTensor<SCALE_TYPE>());
        CopyGammaAndBetaToUBCommon(gammaLocal, betaLocal, gammaGm_, betaGm_, gammaQueue_, betaQueue_, 0,
                                   static_cast<int32_t>(cols), blockSize_);
        CopyQuantParams2UB(s1L, s2L, o1L, o2L, 0, static_cast<int32_t>(cols));
        gammaLocal = gammaQueue_.template DeQue<X1_TYPE>();
        betaLocal = betaQueue_.template DeQue<X1_TYPE>();
        s1L = scale1Queue_.template DeQue<SCALE_TYPE>();
        CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, s2L, scale2Queue_.template DeQue<SCALE_TYPE>());
        CONST_CONDITIONAL_ASSIGN(IS_OFFSET1_EXIST, o1L, zeroOffset1Queue_.template DeQue<SCALE_TYPE>());
        CONST_CONDITIONAL_ASSIGN(IS_OFFSET2_EXIST, o2L, zeroOffset2Queue_.template DeQue<SCALE_TYPE>());
        __ubuf__ X1_TYPE* gammaAddr = (__ubuf__ X1_TYPE*)gammaLocal[0].GetPhyAddr();
        __ubuf__ X1_TYPE* betaAddr = (__ubuf__ X1_TYPE*)betaLocal[0].GetPhyAddr();
        __ubuf__ SCALE_TYPE* s1Addr = (__ubuf__ SCALE_TYPE*)s1L[0].GetPhyAddr();
        __ubuf__ SCALE_TYPE* s2Addr = nullptr;
        __ubuf__ SCALE_TYPE* o1Addr = nullptr;
        __ubuf__ SCALE_TYPE* o2Addr = nullptr;
        CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, s2Addr, (__ubuf__ SCALE_TYPE*)s2L[0].GetPhyAddr());
        CONST_CONDITIONAL_ASSIGN(IS_OFFSET1_EXIST, o1Addr, (__ubuf__ SCALE_TYPE*)o1L[0].GetPhyAddr());
        CONST_CONDITIONAL_ASSIGN(IS_OFFSET2_EXIST, o2Addr, (__ubuf__ SCALE_TYPE*)o2L[0].GetPhyAddr());

        // broadcast bias：整个 tile 共用一个标量
        __ubuf__ X1_TYPE* biasScalarAddr = nullptr;
        LocalTensor<X1_TYPE> biasLocal;
        if constexpr (IS_BIAS_BROADCAST) {
            biasLocal = biasQueue_.template AllocTensor<X1_TYPE>();
            CopyBiasToUB(biasLocal, static_cast<int32_t>(cols));
            biasLocal = biasQueue_.template DeQue<X1_TYPE>();
            biasScalarAddr = (__ubuf__ X1_TYPE*)biasLocal[0].GetPhyAddr();
        }

        // 逐列量化参数展开为周期向量（每核一次）
        BuildPeriodicParam<SCALE_TYPE>(s1Addr, (__ubuf__ float*)smallColsS1XBuf_.Get<float>().GetPhyAddr(), cols, padY);
        CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST,
                               (BuildPeriodicParam<SCALE_TYPE>(
                                   s2Addr, (__ubuf__ float*)smallColsS2XBuf_.Get<float>().GetPhyAddr(), cols, padY)));
        CONST_CONDITIONAL_EXPR(IS_OFFSET1_EXIST,
                               (BuildPeriodicParam<SCALE_TYPE>(
                                   o1Addr, (__ubuf__ float*)smallColsO1XBuf_.Get<float>().GetPhyAddr(), cols, padY)));
        CONST_CONDITIONAL_EXPR(IS_OFFSET2_EXIST,
                               (BuildPeriodicParam<SCALE_TYPE>(
                                   o2Addr, (__ubuf__ float*)smallColsO2XBuf_.Get<float>().GetPhyAddr(), cols, padY)));

        event_t evIn = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        event_t evOut = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        event_t evReuse = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));

        // NDDMA 首次访问 GM 前刷新一次 DataCache
        NdDmaDci();

        int64_t rowBase = 0;
        while (rowBase < rowsPerCore_) {
            int64_t rowsL = rowsPerCore_ - rowBase;
            uint32_t rows = static_cast<uint32_t>(rowsL < static_cast<int64_t>(R) ? rowsL : static_cast<int64_t>(R));
            const int64_t base = rowBase * static_cast<int64_t>(cols);

            NdDmaCol(x1Gm_, inT, 0, base, rows);
            NdDmaCol(x2Gm_, inT, static_cast<int64_t>(cols) * R, base, rows);
            if constexpr (IS_BIAS_ELEWISE) {
                NdDmaCol(biasGm_, inT, 2 * static_cast<int64_t>(cols) * R, base, rows);
            }
            SetFlag<HardEvent::MTE2_V>(evIn);
            WaitFlag<HardEvent::MTE2_V>(evIn);

            __VEC_SCOPE__
            {
                RegTensor<float> x1r;
                RegTensor<float> x2r;
                RegTensor<float> br;
                RegTensor<float> xr;
                RegTensor<float> x0r;
                RegTensor<float> xdr;
                RegTensor<float> scaled;
                RegTensor<float> dev;
                RegTensor<float> accHi;
                RegTensor<float> accLo;
                RegTensor<float> accScaleHi;
                RegTensor<float> accScaleLo;
                RegTensor<float> acc2Hi;
                RegTensor<float> acc2Lo;
                RegTensor<float> acc2ScaleHi;
                RegTensor<float> acc2ScaleLo;
                RegTensor<float> mean;
                RegTensor<float> var;
                RegTensor<float> rstd;
                RegTensor<float> y;
                RegTensor<float> gr;
                RegTensor<float> btr;
                RegTensor<float> q;
                RegTensor<float> scaledSum;
                RegTensor<float> scaledMean;
                RegTensor<float> absHi;
                RegTensor<float> posInf;
                RegTensor<float> zero;
                MaskReg pregLoop;
                MaskReg finiteM;
                MaskReg infVarMask;
                const float nCols = static_cast<float>(cols);
                uint32_t sreg0 = rows;
                pregLoop = UpdateMask<float>(sreg0);
                Duplicate(posInf, POS_INF_FP32, pregLoop);
                Duplicate(zero, 0.0f, pregLoop);
                Duplicate(accHi, 0.0f, pregLoop);
                Duplicate(accLo, 0.0f, pregLoop);
                Duplicate(accScaleHi, 0.0f, pregLoop);
                Duplicate(accScaleLo, 0.0f, pregLoop);
                // 第 0 列同时给出中心化基准 x0
                LoadInputToFp32V2((__ubuf__ X1_TYPE*)inT.GetPhyAddr(), 0, x1r, pregLoop);
                LoadInputToFp32V2((__ubuf__ X1_TYPE*)inT.GetPhyAddr(), cols * R, x2r, pregLoop);
                Add(x0r, x1r, x2r, pregLoop);
                if constexpr (IS_BIAS_ELEWISE) {
                    LoadInputToFp32V2((__ubuf__ X1_TYPE*)inT.GetPhyAddr(), 2U * cols * R, br, pregLoop);
                    Add(x0r, x0r, br, pregLoop);
                } else if constexpr (IS_BIAS_BROADCAST) {
                    LoadInputBroadcastToFp32V2(biasScalarAddr, 0, br, pregLoop);
                    Add(x0r, x0r, br, pregLoop);
                }
                for (uint16_t c = 0; c < static_cast<uint16_t>(cols); c++) {
                    LoadInputToFp32V2((__ubuf__ X1_TYPE*)inT.GetPhyAddr(), c * R, x1r, pregLoop);
                    LoadInputToFp32V2((__ubuf__ X1_TYPE*)inT.GetPhyAddr(), (cols + c) * R, x2r, pregLoop);
                    Add(xr, x1r, x2r, pregLoop);
                    if constexpr (IS_BIAS_ELEWISE) {
                        LoadInputToFp32V2((__ubuf__ X1_TYPE*)inT.GetPhyAddr(), (2U * cols + c) * R, br, pregLoop);
                        Add(xr, xr, br, pregLoop);
                    } else if constexpr (IS_BIAS_BROADCAST) {
                        // broadcast bias 的形状与 gamma 相同（逐列），列转置后每列需广播自己的 bias[c]
                        LoadInputBroadcastToFp32V2(biasScalarAddr, c, br, pregLoop);
                        Add(xr, xr, br, pregLoop);
                    }
                    // 始终落一份原生 x（outputX_ 只在 VF 外决定是否转置/写出，VF 内不能有标量分支）
                    StoreRegToOutput<X1_TYPE>(xSrcAddr, xr, pregLoop, c * R);
                    Sub(xdr, xr, x0r, pregLoop);
                    CompensatedAdd(accHi, accLo, xdr, pregLoop);
                    // 行和上溢兜底：同步累加一份 xd×2^-100 的补偿和（口径同 VFRefineRowStatsFromX32）
                    Muls(scaled, xdr, SUM_SCALE_IN, pregLoop);
                    CompensatedAdd(accScaleHi, accScaleLo, scaled, pregLoop);
                    StoreAlign<float>(xdAddr + c * R, xdr, pregLoop);
                }
                // mean = fl32(精确和/n)；行和 ±inf 时改用 2^-100 缩放和恢复（与 golden 同值）
                RefinedMeanDiv(mean, accHi, accLo, nCols, pregLoop);
                Add(scaledSum, accScaleHi, accScaleLo, pregLoop);
                Abs(absHi, accScaleHi, pregLoop);
                AscendC::Reg::Compare<float, AscendC::CMPMODE::LT>(finiteM, absHi, posInf, pregLoop);
                Select(scaledSum, scaledSum, accScaleHi, finiteM); // 有限: hi+lo；否则仅 hi
                CalcScaledMean(scaledMean, scaledSum, nCols, pregLoop);
                Abs(absHi, accHi, pregLoop);
                AscendC::Reg::Compare<float, AscendC::CMPMODE::LT>(finiteM, absHi, posInf, pregLoop);
                Select(mean, mean, scaledMean, finiteM);
                Duplicate(acc2Hi, 0.0f, pregLoop);
                Duplicate(acc2Lo, 0.0f, pregLoop);
                Duplicate(acc2ScaleHi, 0.0f, pregLoop);
                Duplicate(acc2ScaleLo, 0.0f, pregLoop);
                for (uint16_t c = 0; c < static_cast<uint16_t>(cols); c++) {
                    LoadAlign(dev, xdAddr + c * R);
                    Sub(dev, dev, mean, pregLoop);
                    Mul(q, dev, dev, pregLoop);
                    CompensatedAdd(acc2Hi, acc2Lo, q, pregLoop);
                    Muls(scaled, q, SUM_SCALE_IN, pregLoop);
                    CompensatedAdd(acc2ScaleHi, acc2ScaleLo, scaled, pregLoop);
                    StoreAlign<float>(xdAddr + c * R, dev, pregLoop);
                }
                // var = fl32(Σdev²/n)；Σdev² 上溢时用缩放和兜底、+inf→rstd=0（都是 golden 口径）
                RefinedMeanDiv(var, acc2Hi, acc2Lo, nCols, pregLoop);
                Add(scaledSum, acc2ScaleHi, acc2ScaleLo, pregLoop);
                Abs(absHi, acc2ScaleHi, pregLoop);
                AscendC::Reg::Compare<float, AscendC::CMPMODE::LT>(finiteM, absHi, posInf, pregLoop);
                Select(scaledSum, scaledSum, acc2ScaleHi, finiteM);
                CalcScaledMean(scaledMean, scaledSum, nCols, pregLoop);
                Abs(absHi, acc2Hi, pregLoop);
                AscendC::Reg::Compare<float, AscendC::CMPMODE::LT>(finiteM, absHi, posInf, pregLoop);
                Select(var, var, scaledMean, finiteM);
                AscendC::Reg::Compare<float, AscendC::CMPMODE::EQ>(infVarMask, var, posInf, pregLoop);
                CalcRstdExact(rstd, var, eps_, pregLoop);
                Select(rstd, zero, rstd, infVarMask);
                for (uint16_t c = 0; c < static_cast<uint16_t>(cols); c++) {
                    LoadAlign(dev, xdAddr + c * R);
                    LoadScalarQuantParam(gammaAddr + c, gr, pregLoop);
                    LoadScalarQuantParam(betaAddr + c, btr, pregLoop);
                    Mul(y, dev, rstd, pregLoop);
                    Mul(y, y, gr, pregLoop);
                    Add(y, y, btr, pregLoop);
                    SaturateFiniteToOutputRange<X1_TYPE>(y, pregLoop);
                    StoreRegToOutput<X1_TYPE>(lnSrcAddr, y, pregLoop, c * R);
                    StoreAlign<float>(ySrcAddr + c * R, y, pregLoop);
                }
            }

            // 出参：UB 内转回行主序（V 流水），再按 32B 行距 DataCopyPad 写出
            if (outputX_) {
                ScTransposeNative(xSrcT, xRowT, rows, nativeCols, R, rTileBase);
            }
            ScTransposeNative(lnSrcT, lnRowT, rows, nativeCols, R, rTileBase);
            ScTransposeFp32(ySrcT, yRowT, rows, padY, R);
            ScQuantRowMajor(rows);

            SetFlag<HardEvent::V_MTE3>(evOut);
            WaitFlag<HardEvent::V_MTE3>(evOut);
            if (outputX_) {
                CopyOutNativeRow(xRowT, xGm_, base, rows);
            }
            CopyOutNativeRow(lnRowT, layernormResGm_, base, rows);
            CopyOutInt8Row(y1RowT, y1Gm_, base, rows);
            CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, (CopyOutInt8Row(y2RowT, y2Gm_, base, rows)));
            SetFlag<HardEvent::MTE3_V>(evReuse);
            WaitFlag<HardEvent::MTE3_V>(evReuse);
            rowBase += rows;
        }
        gammaQueue_.FreeTensor(gammaLocal);
        betaQueue_.FreeTensor(betaLocal);
        scale1Queue_.FreeTensor(s1L);
        CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, scale2Queue_.FreeTensor(s2L));
        CONST_CONDITIONAL_EXPR(IS_OFFSET1_EXIST, zeroOffset1Queue_.FreeTensor(o1L));
        CONST_CONDITIONAL_EXPR(IS_OFFSET2_EXIST, zeroOffset2Queue_.FreeTensor(o2L));
        if constexpr (IS_BIAS_BROADCAST) {
            biasQueue_.FreeTensor(biasLocal);
        }
    }

    __aicore__ inline void Process()
    {
        // 短行（2<=cols<=SMALL_COLS_MAX）走列转置通路：NdDma 把 [rows][cols] 搬成 UB [cols][rows]，
        // 逐 lane 完成行统计量，再用 TransDataTo5HD 转回行主序出参。数值口径与主线逐位一致。
        if (smallColsPath_) {
            ProcessSmallCols();
            return;
        }
        uint32_t coreIdx = GetBlockIdx();
        [[maybe_unused]] event_t eIdMte3ToVecRes{};
        if constexpr (IS_LAYERNORM_RES_EXIST) {
            eIdMte3ToVecRes = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>());
        }

        int64_t inputOffset = 0;
        int64_t outputOffset = 0;
        int64_t xOffset = 0;
        int64_t meanOffset = 0;

        LocalTensor<X1_TYPE> gammaLocal = gammaQueue_.template AllocTensor<X1_TYPE>();
        LocalTensor<X1_TYPE> betaLocal = betaQueue_.template AllocTensor<X1_TYPE>();

        LocalTensor<SCALE_TYPE> scale1Local = scale1Queue_.template AllocTensor<SCALE_TYPE>();
        LocalTensor<SCALE_TYPE> scale2Local;
        LocalTensor<SCALE_TYPE> offset1Local;
        LocalTensor<SCALE_TYPE> offset2Local;
        CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, scale2Local, scale2Queue_.template AllocTensor<SCALE_TYPE>());
        CONST_CONDITIONAL_ASSIGN(IS_OFFSET1_EXIST, offset1Local, zeroOffset1Queue_.template AllocTensor<SCALE_TYPE>());
        CONST_CONDITIONAL_ASSIGN(IS_OFFSET2_EXIST, offset2Local, zeroOffset2Queue_.template AllocTensor<SCALE_TYPE>());

        LocalTensor<X1_TYPE> biasLocal;
        if constexpr (IS_BIAS_BROADCAST) {
            biasLocal = biasQueue_.template AllocTensor<X1_TYPE>();
            CopyBiasToUB(biasLocal, colsPerLoop_);
        }
        LocalTensor<float> binaryAddLocal = binaryAddBuf_.Get<float>();

        for (int64_t i = 0; i < rowsLoopCount_; i++) {
            int32_t rowsCount = i < rowsLoopCount_ - 1 ? rowsPerLoop_ : rowsTail_;

            LocalTensor<X1_TYPE> x1Local = x1Queue_.template AllocTensor<X1_TYPE>();
            LocalTensor<X1_TYPE> x2Local = x2Queue_.template AllocTensor<X1_TYPE>();
            if constexpr (IS_BIAS_ELEWISE) {
                biasLocal = biasQueue_.template AllocTensor<X1_TYPE>();
            }
            // copy in x1, x2, bias
            CopyInputsToUB(x1Local, x2Local, biasLocal, inputOffset, colsPerLoop_, rowsCount);

            x1Local = x1Queue_.template DeQue<X1_TYPE>();
            x2Local = x2Queue_.template DeQue<X1_TYPE>();

            if constexpr (IS_BIAS_ELEWISE) {
                biasLocal = biasQueue_.template DeQue<X1_TYPE>();
            } else if constexpr (IS_BIAS_BROADCAST) {
                if (i == 0) {
                    biasLocal = biasQueue_.template DeQue<X1_TYPE>();
                }
            }

            LocalTensor<X1_TYPE> xOutLocal = xQueue_.template AllocTensor<X1_TYPE>();
            LocalTensor<float> x32Local = x32Queue_.Get<float>();
            LocalTensor<float> meanLocal = meanBuf_.Get<float>();
            LocalTensor<float> meanScratchLocal = meanScratchBuf_.Get<float>();
            LocalTensor<float> rstdLocal = rstdBuf_.Get<float>();

            __ubuf__ X1_TYPE* biasRawAddr = nullptr;
            if constexpr (IS_BIAS_ELEWISE || IS_BIAS_BROADCAST) {
                biasRawAddr = (__ubuf__ X1_TYPE*)biasLocal[0].GetPhyAddr();
            }
            if (colsPerLoop_ == 1U) {
                // cols==1：整块 lane-wise 计算 x（无统计量，见 VFColsOneX 注释）
                VFColsOneX((__ubuf__ X1_TYPE*)x1Local[0].GetPhyAddr(), (__ubuf__ X1_TYPE*)x2Local[0].GetPhyAddr(),
                           biasRawAddr, (__ubuf__ X1_TYPE*)xOutLocal[0].GetPhyAddr(),
                           (__ubuf__ float*)x32Local[0].GetPhyAddr(), rowsCount, vlFp32_);
            } else if (colsPerLoop_ <= vlFp32_) {
                VFCalcMeanVarFast<X1_TYPE, TILING_KEY>(x1Local, x2Local, biasLocal, xOutLocal, x32Local, meanLocal,
                                                       rstdLocal, rowsCount, powerOfTwo_, colsPerLoop_,
                                                       colsPerLoopAlign_, vlFp32_);
            } else {
                VFCalcMeanVar<X1_TYPE, TILING_KEY>(x1Local, x2Local, biasLocal, xOutLocal, x32Local, meanLocal,
                                                   rstdLocal, binaryAddLocal, rowsCount, powerOfTwo_, colsPerLoop_,
                                                   colsPerLoopAlign_, vlFp32_, binaryAddLastNum_, binaryAddNum_,
                                                   binaryAddK_);
            }
            // 用 UB 里的中心化行数据重算 mean/var/rstd（与参考侧 fp64 统计量同值），见 VFRefineRowStatsFromX32。
            // cols==1 时该精修是纯冗余：单元素行的精确 mean 就等于该元素（xd），dev≡0、var≡0、
            // rstd=1/sqrt(eps)，与 VFCalcMeanVar 的结果逐位相同；且 y=(0·rstd)·γ+β≡β 与 rstd 末位无关。
            // 该形态（实测 L1_218：968 万行）下 VFCalcMeanVar 之后还跑 6 阶段精修会把内核打成
            // 100% 向量 bound（vec_ratio 0.906，141ms vs 主线 8.1ms），跳过即恢复到主线同量级。
            if (colsPerLoop_ != 1U) {
                VFRefineRowStatsFromX32<X1_TYPE>(x32Local, meanLocal, rstdLocal, meanScratchLocal, rowsCount,
                                                 colsPerLoop_, colsPerLoopAlign_, vlFp32_, eps_, 0.0f);
            }

            x1Queue_.FreeTensor(x1Local);
            x2Queue_.FreeTensor(x2Local);
            if constexpr (IS_BIAS_ELEWISE) {
                biasQueue_.FreeTensor(biasLocal);
            }
            // copy out x
            if (outputX_) {
                xQueue_.EnQue(xOutLocal);
                xOutLocal = xQueue_.template DeQue<X1_TYPE>();
                CopyXToGm(xOutLocal, inputOffset, colsPerLoop_, rowsCount);
                if constexpr (IS_LAYERNORM_RES_EXIST) {
                    // 复用同一缓冲：x 已发出 MTE3 搬运，VF 随后要覆写它 -> 必须等 MTE3 读完
                    SetFlag<HardEvent::MTE3_V>(eIdMte3ToVecRes);
                    WaitFlag<HardEvent::MTE3_V>(eIdMte3ToVecRes);
                }
            }

            // rstd 已由 VFRefineRowStatsFromX32 按参考侧口径算出（见该函数注释）

            // copy in gamma, beta
            if (i == 0) {
                CopyGammaAndBetaToUBCommon(gammaLocal, betaLocal, gammaGm_, betaGm_, gammaQueue_, betaQueue_, 0,
                                           colsPerLoop_, blockSize_);
                CopyQuantParams2UB(scale1Local, scale2Local, offset1Local, offset2Local, 0, colsPerLoop_);
                gammaLocal = gammaQueue_.template DeQue<X1_TYPE>();
                betaLocal = betaQueue_.template DeQue<X1_TYPE>();

                scale1Local = scale1Queue_.template DeQue<SCALE_TYPE>();
                CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, scale2Local, scale2Queue_.template DeQue<SCALE_TYPE>());
                CONST_CONDITIONAL_ASSIGN(IS_OFFSET1_EXIST, offset1Local,
                                         zeroOffset1Queue_.template DeQue<SCALE_TYPE>());
                CONST_CONDITIONAL_ASSIGN(IS_OFFSET2_EXIST, offset2Local,
                                         zeroOffset2Queue_.template DeQue<SCALE_TYPE>());
            }
            LocalTensor<int8_t> y1Local = y1Queue_.template AllocTensor<int8_t>();
            LocalTensor<int8_t> y2Local;
            CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, y2Local, y2Queue_.template AllocTensor<int8_t>());

            // layernorm_res 复用 xOutLocal 暂存（x 已拷出、该缓冲此刻空闲）
            __ubuf__ X1_TYPE* layernormResAddr = nullptr;
            if constexpr (IS_LAYERNORM_RES_EXIST) {
                layernormResAddr = (__ubuf__ X1_TYPE*)xOutLocal[0].GetPhyAddr();
            }

            // calc y with VF
            if (colsPerLoop_ == 1U) {
                // cols==1：整块 lane-wise 出参（y/lnres/int8），无按行循环
                __ubuf__ SCALE_TYPE* s2Addr = nullptr;
                __ubuf__ SCALE_TYPE* o1Addr = nullptr;
                __ubuf__ SCALE_TYPE* o2Addr = nullptr;
                __ubuf__ int8_t* y2Addr = nullptr;
                CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, s2Addr, (__ubuf__ SCALE_TYPE*)scale2Local[0].GetPhyAddr());
                CONST_CONDITIONAL_ASSIGN(IS_OFFSET1_EXIST, o1Addr, (__ubuf__ SCALE_TYPE*)offset1Local[0].GetPhyAddr());
                CONST_CONDITIONAL_ASSIGN(IS_OFFSET2_EXIST, o2Addr, (__ubuf__ SCALE_TYPE*)offset2Local[0].GetPhyAddr());
                CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, y2Addr, (__ubuf__ int8_t*)y2Local[0].GetPhyAddr());
                VFColsOneYQuant(
                    (__ubuf__ float*)x32Local[0].GetPhyAddr(), (__ubuf__ X1_TYPE*)gammaLocal[0].GetPhyAddr(),
                    (__ubuf__ X1_TYPE*)betaLocal[0].GetPhyAddr(), (__ubuf__ SCALE_TYPE*)scale1Local[0].GetPhyAddr(),
                    s2Addr, o1Addr, o2Addr, layernormResAddr, (__ubuf__ int8_t*)y1Local[0].GetPhyAddr(), y2Addr,
                    rowsCount, vlFp32_, eps_);
            } else {
                VFCalcYQuant(x32Local, betaLocal, gammaLocal, meanLocal, rstdLocal, scale1Local, scale2Local,
                             offset1Local, offset2Local, xOutLocal, y1Local, y2Local, rowsCount, colsPerLoop_,
                             colsPerLoopAlign_, vlFp32_, layernormResAddr);
            }

            // copy out y
            y1Queue_.EnQue(y1Local);
            y1Local = y1Queue_.template DeQue<int8_t>();
            if constexpr (IS_SCALE2_EXIST) {
                y2Queue_.EnQue(y2Local);
                y2Local = y2Queue_.template DeQue<int8_t>();
            }
            CopyYToGm(y1Local, y2Local, outputOffset, colsPerLoop_, rowsCount);

            if constexpr (IS_LAYERNORM_RES_EXIST) {
                xQueue_.EnQue(xOutLocal);
                xOutLocal = xQueue_.template DeQue<X1_TYPE>();
                CopyLayernormResToGm(xOutLocal, outputOffset, colsPerLoop_, rowsCount);
            }
            xQueue_.FreeTensor(xOutLocal);

            inputOffset += rowsCount * colsPerLoop_;
            outputOffset = inputOffset;
            meanOffset += rowsCount;

            y1Queue_.FreeTensor(y1Local);
            CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, y2Queue_.FreeTensor(y2Local));
        }
        if constexpr (IS_BIAS_BROADCAST) {
            biasQueue_.FreeTensor(biasLocal);
        }
        gammaQueue_.FreeTensor(gammaLocal);
        betaQueue_.FreeTensor(betaLocal);
        scale1Queue_.FreeTensor(scale1Local);
        CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, scale2Queue_.FreeTensor(scale2Local));
        CONST_CONDITIONAL_EXPR(IS_OFFSET1_EXIST, zeroOffset1Queue_.FreeTensor(offset1Local));
        CONST_CONDITIONAL_EXPR(IS_OFFSET2_EXIST, zeroOffset2Queue_.FreeTensor(offset2Local));
        if constexpr (IS_LAYERNORM_RES_EXIST) {
            GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_V>(eIdMte3ToVecRes);
        }
    }

private:
    TQue<QuePosition::VECIN, BUFFER_NUM> x1Queue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> x2Queue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> biasQueue_;
    TQue<QuePosition::VECIN, 1> gammaQueue_;
    TQue<QuePosition::VECIN, 1> betaQueue_;

    TQue<QuePosition::VECIN, 1> scale1Queue_;
    TQue<QuePosition::VECIN, 1> scale2Queue_;
    TQue<QuePosition::VECIN, 1> zeroOffset1Queue_;
    TQue<QuePosition::VECIN, 1> zeroOffset2Queue_;

    TQue<QuePosition::VECOUT, BUFFER_NUM> y1Queue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> y2Queue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> xQueue_;

    TBuf<TPosition::VECCALC> binaryAddBuf_;
    TBuf<QuePosition::VECCALC> x32Queue_;

    TBuf<TPosition::VECCALC> meanScratchBuf_;
    // 短行列转置通路缓冲（仅 smallColsPath_ 时分配）
    TBuf<TPosition::VECCALC> smallColsInBuf_;    // [3][SC][R] 原生：x1/x2/bias 转置输入
    TBuf<TPosition::VECCALC> smallColsXdBuf_;    // [cols][R] float：xd / dev
    TBuf<TPosition::VECCALC> smallColsXSrcBuf_;  // [native][R] 原生：x 转置源
    TBuf<TPosition::VECCALC> smallColsLnSrcBuf_; // [native][R] 原生：layernorm_res 转置源
    TBuf<TPosition::VECCALC> smallColsYSrcBuf_;  // [PADY][R] float：饱和 y 转置源
    TBuf<TPosition::VECCALC> smallColsXRowBuf_;  // [R][native] 原生：x 行主序
    TBuf<TPosition::VECCALC> smallColsLnRowBuf_; // [R][native] 原生：layernorm_res 行主序
    TBuf<TPosition::VECCALC> smallColsYRowBuf_;  // [R][PADY] float：y 行主序
    TBuf<TPosition::VECCALC> smallColsY1RowBuf_; // [R][PADY] int8：y1 行主序
    TBuf<TPosition::VECCALC> smallColsY2RowBuf_; // [R][PADY] int8：y2 行主序
    TBuf<TPosition::VECCALC> smallColsS1XBuf_;   // 2*PADY float：scale1 周期向量
    TBuf<TPosition::VECCALC> smallColsS2XBuf_;   // 2*PADY float：scale2 周期向量
    TBuf<TPosition::VECCALC> smallColsO1XBuf_;   // 2*PADY float：zeroOffset1 周期向量
    TBuf<TPosition::VECCALC> smallColsO2XBuf_;   // 2*PADY float：zeroOffset2 周期向量
    TBuf<TPosition::VECCALC> meanBuf_;
    TBuf<TPosition::VECCALC> rstdBuf_;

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

    int64_t colsPerLoop_;
    int64_t colsPerLoopAlign_;
    int64_t colsPerLoopAlignB16_;
    int64_t colsPerLoopAlignB32_;
    int64_t colsPerLoopAlignBias_;
    int64_t rowsPerCore_;
    int64_t rowsPerLoop_;
    int64_t rowsTail_;
    int64_t rowsLoopCount_;
    int64_t binaryAddNum_;
    int64_t binaryAddK_;
    int64_t binaryAddLastNum_;
    int64_t powerOfTwo_;
    float eps_;
    bool outputX_;
    bool smallColsPath_ = false;
    int64_t smallColsNativeCols_ = 0;
    int64_t smallColsR_ = 0;
    int64_t smallColsPad_ = 0;

    TPipe* pipe_ = nullptr;

    int32_t dmaStride_;
};
} // namespace AddLayerNormQuantRegbase
#endif // ADD_LAYER_NORM_QUANT_V2_STATIC_QUANT_REGBASE_FULL_LOAD_H
