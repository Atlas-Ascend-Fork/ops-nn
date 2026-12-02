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
 * \file add_layer_norm_quant_v2_dynamic_quant_regbase_full_load_kernel.h
 * \brief
 */

#ifndef ADD_LAYER_NORM_QUANT_V2_DYNAMIC_QUANT_REGBASE_FULL_LOAD_H
#define ADD_LAYER_NORM_QUANT_V2_DYNAMIC_QUANT_REGBASE_FULL_LOAD_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "add_layer_norm_quant_v2_regbase_helper.h"

namespace AddLayerNormQuantRegbase {
template <typename X1_TYPE, typename SMOOTH_TYPE, int32_t TILING_KEY, int32_t OPT_CODE, int32_t BUFFER_NUM = 1>
class KernelAddLayerNormV2DynamicQuantRegbaseFullLoad {
#define COLS_PER_LOOP_ (tilingData_->colsPerLoop)
#define EPS_ (tilingData_->eps)
#define BINARY_ADD_NUM_ (tilingData_->binaryAddNum)
#define BINARY_ADD_K_ (tilingData_->binaryAddK)
#define BINARY_ADD_LAST_NUM_ (tilingData_->binaryAddLastNum)
#define OUT_PUT_X_ (tilingData_->outputX)
#define ROWS_PER_LOOP_ (tilingData_->rowsPerLoop)

public:
    // 短行列转置通路上限与 y 的 fp32 行主序行宽（=int8 输出每行 32B 对齐）
    static constexpr uint32_t SMALL_COLS_MAX = 128U;
    static constexpr int32_t TRANS_ADDR_LIST_SIZE = NCHW_CONV_ADDR_LIST_SIZE;
    static constexpr int32_t TRANS_B16_PER_B32 = 2;
    static constexpr int32_t TRANS_FP32_GROUP = TRANS_ADDR_LIST_SIZE / TRANS_B16_PER_B32;

    __aicore__ inline KernelAddLayerNormV2DynamicQuantRegbaseFullLoad(TPipe* pipe) { pipe_ = pipe; }

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR beta, GM_ADDR bias, GM_ADDR smooth1,
                                GM_ADDR smooth2, GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR outScale1,
                                GM_ADDR outScale2, GM_ADDR layernormRes, GM_ADDR workspace,
                                const AddLayerNormQuantV2RegbaseTilingData* tilingData)
    {
        uint32_t coreIdx = GetBlockIdx();
        tilingData_ = tilingData;

        powerOfTwo_ = 1;
        while (powerOfTwo_ < COLS_PER_LOOP_) {
            powerOfTwo_ *= AddLayerNorm::NUM_TWO;
        }

        int32_t rem = COLS_PER_LOOP_ % blockSize_;
        int32_t eleNumPerBlock = blockSize_ / sizeof(X1_TYPE); // 8 or 16
        dmaStride_ = (rem == 0) ? 0 : (blockSize_ - rem) / eleNumPerBlock;

        uint64_t gmOffset;
        uint64_t outScaleOffset;
        if (coreIdx < GetBlockNum() - 1) {
            // non-tail cores
            rowsPerCore_ = tilingData->rowsPerCore;
        } else {
            // tail cores
            rowsPerCore_ = tilingData->rowsPerTailCore;
        }
        gmOffset = (tilingData->rowsPerCore * COLS_PER_LOOP_) * coreIdx;
        outScaleOffset = gmOffset / COLS_PER_LOOP_;
        rowsTail_ = (rowsPerCore_ % ROWS_PER_LOOP_ == 0) ? ROWS_PER_LOOP_ : (rowsPerCore_ % ROWS_PER_LOOP_);
        rowsLoopCount_ = CEIL_DIV(rowsPerCore_, ROWS_PER_LOOP_);

        x1Gm_.SetGlobalBuffer((__gm__ X1_TYPE*)(x1) + gmOffset);
        x2Gm_.SetGlobalBuffer((__gm__ X1_TYPE*)(x2) + gmOffset);
        if constexpr (IS_BIAS_ELEWISE) {
            biasGm_.SetGlobalBuffer((__gm__ X1_TYPE*)(bias) + gmOffset);
        } else if constexpr (IS_BIAS_BROADCAST) {
            biasGm_.SetGlobalBuffer((__gm__ X1_TYPE*)bias);
        }
        gammaGm_.SetGlobalBuffer((__gm__ X1_TYPE*)gamma);
        betaGm_.SetGlobalBuffer((__gm__ X1_TYPE*)beta);
        CONST_CONDITIONAL_EXPR(IS_SCALE1_EXIST, smooth1Gm_.SetGlobalBuffer((__gm__ SMOOTH_TYPE*)smooth1));
        CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, smooth2Gm_.SetGlobalBuffer((__gm__ SMOOTH_TYPE*)smooth2));

        this->useWs_ = ((1 == tilingData->rowsPerCore) && (GetBlockNum() > 1));

        y1Gm_.SetGlobalBuffer((__gm__ int8_t*)(y1) + gmOffset);
        xGm_.SetGlobalBuffer((__gm__ X1_TYPE*)(x) + gmOffset);
        outScale1Gm_.SetGlobalBuffer((__gm__ float*)(outScale1) + outScaleOffset);
        ws1Gm_.SetGlobalBuffer((__gm__ float*)(workspace + GetBlockIdx() * 128));
        if constexpr (IS_SCALE2_EXIST) {
            y2Gm_.SetGlobalBuffer((__gm__ int8_t*)(y2) + gmOffset);
            outScale2Gm_.SetGlobalBuffer((__gm__ float*)(outScale2) + outScaleOffset);
            ws2Gm_.SetGlobalBuffer((__gm__ float*)(workspace + (GetBlockIdx() + GetBlockNum()) * 128));
        }

        colsPerLoopAlign_ = BLOCK_ALIGN(COLS_PER_LOOP_, blockSize_); // 32 element aligned

        if constexpr (IS_LAYERNORM_RES_EXIST) {
            layernormResGm_.SetGlobalBuffer((__gm__ X1_TYPE*)(layernormRes) + gmOffset);
        }

        // 短行（2<=cols<=128）列转置通路：与 static 版同构，host 已把该通路的 UB 需求计入预算，
        // smallColsRows = 0 或 useWs 归并场景仍走原逐行主线。
        smallColsPath_ = (COLS_PER_LOOP_ > 1 && COLS_PER_LOOP_ <= static_cast<int64_t>(SMALL_COLS_MAX) &&
                          tilingData->smallColsRows > 0 && !useWs_);

        // gamma / beta / smooth 队列两条通路共用（每核只搬 cols 个元素）
        pipe_->InitBuffer(betaQueue_, 1, (colsPerLoopAlign_ * sizeof(X1_TYPE)));
        pipe_->InitBuffer(gammaQueue_, 1, (colsPerLoopAlign_ * sizeof(X1_TYPE)));
        CONST_CONDITIONAL_EXPR(IS_SCALE1_EXIST,
                               pipe_->InitBuffer(smooth1Queue_, 1, (colsPerLoopAlign_ * sizeof(SMOOTH_TYPE))));
        CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST,
                               pipe_->InitBuffer(smooth2Queue_, 1, (colsPerLoopAlign_ * sizeof(SMOOTH_TYPE))));
        if constexpr (IS_BIAS_BROADCAST) {
            pipe_->InitBuffer(biasQueue_, 1, (colsPerLoopAlign_ * sizeof(X1_TYPE)));
        }

        if (smallColsPath_) {
            InitSmallCols();
            return;
        }
        smallColsR_ = 0;

        pipe_->InitBuffer(x1Queue_, BUFFER_NUM, (ROWS_PER_LOOP_ * colsPerLoopAlign_ * sizeof(X1_TYPE)));
        pipe_->InitBuffer(x2Queue_, BUFFER_NUM, (ROWS_PER_LOOP_ * colsPerLoopAlign_ * sizeof(X1_TYPE)));
        if constexpr (IS_BIAS_ELEWISE) {
            pipe_->InitBuffer(biasQueue_, BUFFER_NUM, (ROWS_PER_LOOP_ * colsPerLoopAlign_ * sizeof(X1_TYPE)));
        }
        pipe_->InitBuffer(xQueue_, BUFFER_NUM, (ROWS_PER_LOOP_ * colsPerLoopAlign_ * sizeof(X1_TYPE)));
        pipe_->InitBuffer(y1Queue_, BUFFER_NUM, (ROWS_PER_LOOP_ * colsPerLoopAlign_ * sizeof(int8_t)));
        pipe_->InitBuffer(outScale1Queue_, BUFFER_NUM, (ROWS_PER_LOOP_ * sizeof(float)));
        // x32Buf_ is also used as the compact-copy staging area in MergeOutScales.
        // That copy writes one float per active core (two vectors when scales2 exists),
        // which can be larger than the per-row compute buffer for rowsPerCore == 1.
        // The second vector starts at the block-size aligned offset used by MergeOutScales,
        // so the allocation has to cover scale2Offset + GetBlockNum() floats.
        int64_t x32ComputeFloats = ROWS_PER_LOOP_ * colsPerLoopAlign_;
        int64_t x32MergeFloats = GetBlockNum();
        if constexpr (IS_SCALE2_EXIST) {
            int64_t scale2Offset = BLOCK_ALIGN(GetBlockNum() * sizeof(float), blockSize_) / sizeof(float);
            x32MergeFloats = scale2Offset + GetBlockNum();
        }
        int64_t x32Floats = (x32ComputeFloats > x32MergeFloats) ? x32ComputeFloats : x32MergeFloats;
        pipe_->InitBuffer(x32Buf_, x32Floats * sizeof(float));

        CONST_CONDITIONAL_EXPR(
            IS_SCALE2_EXIST,
            pipe_->InitBuffer(y2Queue_, BUFFER_NUM, (ROWS_PER_LOOP_ * colsPerLoopAlign_ * sizeof(int8_t))));
        CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST,
                               pipe_->InitBuffer(outScale2Queue_, BUFFER_NUM, (ROWS_PER_LOOP_ * sizeof(float))));

        int64_t binaryAddBufSize = BLOCK_ALIGN((BINARY_ADD_NUM_ / vlFp32_) * sizeof(float), blockSize_);
        if (binaryAddBufSize > 0) {
            pipe_->InitBuffer(binaryAddBuf_, binaryAddBufSize);
        }
        pipe_->InitBuffer(meanBuf_, BLOCK_ALIGN(ROWS_PER_LOOP_ * sizeof(float), blockSize_));
        // 精确跨 lane 归约的 scratch + lo（2*VL + 8 个 float）
        // 2*MEAN_REFINE_GROUP 个 lane 块（每行 hi/lo 各一）+ 每行 (hi,lo) 双字结果 + 对齐余量
        pipe_->InitBuffer(
            meanScratchBuf_,
            (2 * MEAN_REFINE_GROUP * vlFp32_ + 2 * MEAN_REFINE_GROUP + MEAN_REFINE_GROUP) * sizeof(float));
        pipe_->InitBuffer(rstdBuf_, BLOCK_ALIGN(ROWS_PER_LOOP_ * sizeof(float), blockSize_));
    }

    __aicore__ inline void CopyBiasToUB(LocalTensor<X1_TYPE> biasLocal, int32_t copyLen)
    {
        DataCopyPadExtParams<X1_TYPE> biasPadParams = MakeZeroPadParams<X1_TYPE>(copyLen, blockSize_);
        DataCopyExtParams biasCopyParams = MakeDataCopyParams<X1_TYPE>(copyLen);
        DataCopyPad(biasLocal, biasGm_[0], biasCopyParams, biasPadParams);
        biasQueue_.EnQue(biasLocal);
    }

    __aicore__ inline void CopyInputsToUB(LocalTensor<X1_TYPE> x1Local, LocalTensor<X1_TYPE> x2Local,
                                          LocalTensor<X1_TYPE> biasLocal, int64_t inputOffset, int32_t copyLen,
                                          int32_t rowsCount)
    {
        DataCopyPadExtParams<X1_TYPE> inputPadParams = MakeZeroPadParams<X1_TYPE>(copyLen, blockSize_);
        DataCopyExtParams inputCopyParams = MakeDataCopyParams<X1_TYPE>(copyLen, rowsCount, dmaStride_);
        DataCopyPad(x1Local, x1Gm_[inputOffset], inputCopyParams, inputPadParams);
        x1Queue_.EnQue(x1Local);
        DataCopyPad(x2Local, x2Gm_[inputOffset], inputCopyParams, inputPadParams);
        x2Queue_.EnQue(x2Local);
        if constexpr (IS_BIAS_ELEWISE) {
            DataCopyPad(biasLocal, biasGm_[inputOffset], inputCopyParams, inputPadParams);
            biasQueue_.EnQue(biasLocal);
        }
    }

    __aicore__ inline void CopyXToGm(LocalTensor<X1_TYPE> xLocal, int64_t xOffset, int32_t copyLen, int32_t rowsCount)
    {
        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = rowsCount;
        dataCopyParams.blockLen = copyLen * sizeof(X1_TYPE);
        dataCopyParams.srcStride = dmaStride_;
        dataCopyParams.dstStride = 0;

        DataCopyPad(xGm_[xOffset], xLocal, dataCopyParams);
    }

    __aicore__ inline void CopyLayernormResToGm(LocalTensor<X1_TYPE> resLocal, int64_t resOffset, int32_t copyLen,
                                                int32_t rowsCount)
    {
        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = rowsCount;
        dataCopyParams.blockLen = copyLen * sizeof(X1_TYPE);
        dataCopyParams.srcStride = dmaStride_;
        dataCopyParams.dstStride = 0;

        DataCopyPad(layernormResGm_[resOffset], resLocal, dataCopyParams);
    }

    __aicore__ inline void CopyYToGm(LocalTensor<int8_t> y1Local, LocalTensor<int8_t> y2Local, int64_t yOffset,
                                     int32_t copyLen, int32_t rowsCount)
    {
        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = rowsCount;
        dataCopyParams.blockLen = copyLen * sizeof(int8_t);
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;

        DataCopyPad(y1Gm_[yOffset], y1Local, dataCopyParams);
        CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, DataCopyPad(y2Gm_[yOffset], y2Local, dataCopyParams));
    }

    __aicore__ inline void CopyOutScaleToGm(LocalTensor<float> outScale1Local, LocalTensor<float> outScale2Local,
                                            int64_t outScaleOffset, int32_t rowsCount)
    {
        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = 1;
        dataCopyParams.blockLen = rowsCount * sizeof(float);
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;

        if (useWs_) {
            DataCopyPad(ws1Gm_[outScaleOffset], outScale1Local, dataCopyParams);
            CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST,
                                   DataCopyPad(ws2Gm_[outScaleOffset], outScale2Local, dataCopyParams));
        } else {
            DataCopyPad(outScale1Gm_[outScaleOffset], outScale1Local, dataCopyParams);
            CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST,
                                   DataCopyPad(outScale2Gm_[outScaleOffset], outScale2Local, dataCopyParams));
        }
    }

    __aicore__ inline void CopyQuantParams2UB(LocalTensor<SMOOTH_TYPE> smooth1Local,
                                              LocalTensor<SMOOTH_TYPE> smooth2Local, int64_t offset, int32_t copyLen)
    {
        if constexpr (IS_SCALE1_EXIST) {
            DataCopyExtParams dataCopyParams;
            dataCopyParams.blockCount = 1;
            dataCopyParams.blockLen = copyLen * sizeof(SMOOTH_TYPE);
            dataCopyParams.srcStride = 0;
            dataCopyParams.dstStride = 0;
            DataCopyPad(smooth1Local, smooth1Gm_[offset], dataCopyParams, {});
            smooth1Queue_.EnQue(smooth1Local);

            if constexpr (IS_SCALE2_EXIST) {
                DataCopyPad(smooth2Local, smooth2Gm_[offset], dataCopyParams, {});
                smooth2Queue_.EnQue(smooth2Local);
            }
        }
    }

    // ================= 短行（2 <= cols <= 128）列转置通路 =================
    // 与 static 版同构：NdDma 按列把 GM [rows][cols] 搬成 UB [cols][R]，逐 lane 完成行统计量，
    // 出参用 TransDataTo5HD 转回行主序。动态量化的 out_scale = max|y*smooth|/127 在列向量上
    // 做逐 lane Max 归并（每 lane 是一行，列循环结束后即该行在 cols 内的 max，语义与逐行 Reduce(MAX) 等价）。
    __aicore__ inline void InitSmallCols()
    {
        const int64_t R = tilingData_->smallColsRows;
        const int64_t C = COLS_PER_LOOP_;
        smallColsR_ = R;
        smallColsPad_ = CEIL_DIV(C, 32) * 32;
        int64_t rTileBase = static_cast<int64_t>(blockSize_ / sizeof(X1_TYPE));
        rTileBase = (rTileBase > 0) ? rTileBase : 1;
        smallColsNativeCols_ = ((C + rTileBase - 1) / rTileBase) * rTileBase;
        const int64_t N = smallColsNativeCols_;
        const int64_t PADY = smallColsPad_;

        pipe_->InitBuffer(smallColsInBuf_, 3 * C * R * sizeof(X1_TYPE));
        // [PADY][R] float：dev 暂存，随后被同位置的 y 覆盖（两阶段共享一份）
        pipe_->InitBuffer(smallColsYdBuf_, PADY * R * sizeof(float));
        pipe_->InitBuffer(smallColsXSrcBuf_, N * R * sizeof(X1_TYPE));
        pipe_->InitBuffer(smallColsLnSrcBuf_, N * R * sizeof(X1_TYPE));
        pipe_->InitBuffer(smallColsXRowBuf_, R * N * sizeof(X1_TYPE));
        pipe_->InitBuffer(smallColsLnRowBuf_, R * N * sizeof(X1_TYPE));
        pipe_->InitBuffer(smallColsYRowBuf_, R * PADY * sizeof(float) + static_cast<int64_t>(vlFp32_) * sizeof(float));
        pipe_->InitBuffer(smallColsY1RowBuf_, R * PADY * sizeof(int8_t));
        CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, pipe_->InitBuffer(smallColsY2RowBuf_, R * PADY * sizeof(int8_t)));
        CONST_CONDITIONAL_EXPR(IS_SCALE1_EXIST, pipe_->InitBuffer(smallColsS1XBuf_, 2 * PADY * sizeof(float)));
        CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, pipe_->InitBuffer(smallColsS2XBuf_, 2 * PADY * sizeof(float)));
        pipe_->InitBuffer(smallColsOutScale1Buf_, R * sizeof(float));
        CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, pipe_->InitBuffer(smallColsOutScale2Buf_, R * sizeof(float)));
        // mean/rstd 以整 VL 装载（尾部多读一个向量），留出 VL 余量
        pipe_->InitBuffer(meanBuf_, R * sizeof(float) + static_cast<int64_t>(vlFp32_) * sizeof(float));
        pipe_->InitBuffer(rstdBuf_, R * sizeof(float) + static_cast<int64_t>(vlFp32_) * sizeof(float));
    }

    // 按列搬入：GM [rows][cols] 的第 c 列（跨 rows 行）→ UB dst[dstOff + c*R ...] 连续 rows 个元素。
    __aicore__ inline void NdDmaCol(GlobalTensor<X1_TYPE>& gm, LocalTensor<X1_TYPE> dst, int64_t dstOff,
                                    int64_t elemBase, uint32_t rows)
    {
        static constexpr NdDmaConfig config = {false};
        NdDmaLoopInfo<2> info;
        info.loopSrcStride[0] = 1;
        info.loopSrcStride[1] = static_cast<uint64_t>(COLS_PER_LOOP_);
        info.loopDstStride[0] = static_cast<uint32_t>(smallColsR_);
        info.loopDstStride[1] = 1;
        info.loopSize[0] = static_cast<uint32_t>(COLS_PER_LOOP_);
        info.loopSize[1] = rows;
        NdDmaParams<X1_TYPE, 2> params = {info, 0};
        AscendC::DataCopy<X1_TYPE, 2, config>(dst[dstOff], gm[elemBase], params);
    }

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
            for (uint16_t off = 0; off < static_cast<uint16_t>(cols); off += static_cast<uint16_t>(vlFp32_)) {
                uint32_t s0 = cols - off;
                pregLoop = UpdateMask<float>(s0);
                LoadQuantParams(srcAddr, v, pregLoop, off);
                StoreAlign(dstAddr + off, v, pregLoop);
                StoreAlign(dstAddr + padY + off, v, pregLoop);
            }
        }
    }

    // 列向量上的统计分析：x → xd(=x-x0) → mean → dev → var → y。
    // 数值口径与主线一致（Neumaier 补偿和 + 2^-100 缩放兜底 + 双字除法 + 精确 1/sqrt + 出口饱和）。
    __aicore__ inline void VFComputeSmallCols(__ubuf__ X1_TYPE* inAddr, __ubuf__ float* ydAddr,
                                              __ubuf__ X1_TYPE* xSrcAddr, __ubuf__ X1_TYPE* lnSrcAddr,
                                              __ubuf__ X1_TYPE* gammaAddr, __ubuf__ X1_TYPE* betaAddr,
                                              __ubuf__ SMOOTH_TYPE* sm1Addr, __ubuf__ SMOOTH_TYPE* sm2Addr,
                                              __ubuf__ X1_TYPE* biasScalarAddr, __ubuf__ float* meanAddr,
                                              __ubuf__ float* rstdAddr, __ubuf__ float* outScale1Addr,
                                              __ubuf__ float* outScale2Addr, uint32_t cols, uint32_t rows, float eps)
    {
        const uint32_t R = static_cast<uint32_t>(smallColsR_);
        const float nCols = static_cast<float>(cols);
        constexpr float quantConst = static_cast<float>(1.0 / 127.0);
        // 阶段 1：x / xd / Σxd / mean，并把 xd 暂存
        __VEC_SCOPE__
        {
            RegTensor<float> x1r;
            RegTensor<float> x2r;
            RegTensor<float> br;
            RegTensor<float> xr;
            RegTensor<float> x0r;
            RegTensor<float> xdr;
            RegTensor<float> scaled;
            RegTensor<float> accHi;
            RegTensor<float> accLo;
            RegTensor<float> accScaleHi;
            RegTensor<float> accScaleLo;
            RegTensor<float> mean;
            RegTensor<float> scaledSum;
            RegTensor<float> scaledMean;
            RegTensor<float> absHi;
            RegTensor<float> posInf;
            MaskReg pregLoop;
            MaskReg finiteM;
            uint32_t sreg0 = rows;
            pregLoop = UpdateMask<float>(sreg0);
            Duplicate(posInf, POS_INF_FP32, pregLoop);
            Duplicate(accHi, 0.0f, pregLoop);
            Duplicate(accLo, 0.0f, pregLoop);
            Duplicate(accScaleHi, 0.0f, pregLoop);
            Duplicate(accScaleLo, 0.0f, pregLoop);
            LoadInputToFp32V2(inAddr, 0, x1r, pregLoop);
            LoadInputToFp32V2(inAddr, cols * R, x2r, pregLoop);
            Add(x0r, x1r, x2r, pregLoop);
            if constexpr (IS_BIAS_ELEWISE) {
                LoadInputToFp32V2(inAddr, 2U * cols * R, br, pregLoop);
                Add(x0r, x0r, br, pregLoop);
            } else if constexpr (IS_BIAS_BROADCAST) {
                LoadInputBroadcastToFp32V2(biasScalarAddr, 0, br, pregLoop);
                Add(x0r, x0r, br, pregLoop);
            }
            for (uint16_t c = 0; c < static_cast<uint16_t>(cols); c++) {
                LoadInputToFp32V2(inAddr, c * R, x1r, pregLoop);
                LoadInputToFp32V2(inAddr, (cols + c) * R, x2r, pregLoop);
                Add(xr, x1r, x2r, pregLoop);
                if constexpr (IS_BIAS_ELEWISE) {
                    LoadInputToFp32V2(inAddr, (2U * cols + c) * R, br, pregLoop);
                    Add(xr, xr, br, pregLoop);
                } else if constexpr (IS_BIAS_BROADCAST) {
                    // broadcast bias 的形状与 gamma 相同（逐列），列转置后每列需广播自己的 bias[c]
                    LoadInputBroadcastToFp32V2(biasScalarAddr, c, br, pregLoop);
                    Add(xr, xr, br, pregLoop);
                }
                StoreRegToOutput<X1_TYPE>(xSrcAddr, xr, pregLoop, c * R);
                Sub(xdr, xr, x0r, pregLoop);
                CompensatedAdd(accHi, accLo, xdr, pregLoop);
                Muls(scaled, xdr, SUM_SCALE_IN, pregLoop);
                CompensatedAdd(accScaleHi, accScaleLo, scaled, pregLoop);
                StoreAlign<float>(ydAddr + c * R, xdr, pregLoop);
            }
            RefinedMeanDiv(mean, accHi, accLo, nCols, pregLoop);
            Add(scaledSum, accScaleHi, accScaleLo, pregLoop);
            Abs(absHi, accScaleHi, pregLoop);
            AscendC::Reg::Compare<float, AscendC::CMPMODE::LT>(finiteM, absHi, posInf, pregLoop);
            Select(scaledSum, scaledSum, accScaleHi, finiteM);
            CalcScaledMean(scaledMean, scaledSum, nCols, pregLoop);
            Abs(absHi, accHi, pregLoop);
            AscendC::Reg::Compare<float, AscendC::CMPMODE::LT>(finiteM, absHi, posInf, pregLoop);
            Select(mean, mean, scaledMean, finiteM);
            StoreAlign<float>(meanAddr, mean, pregLoop);
        }
        // 阶段 2：dev = xd - mean，Σdev²，var，rstd
        __VEC_SCOPE__
        {
            RegTensor<float> dev;
            RegTensor<float> mean;
            RegTensor<float> q;
            RegTensor<float> scaled;
            RegTensor<float> acc2Hi;
            RegTensor<float> acc2Lo;
            RegTensor<float> acc2ScaleHi;
            RegTensor<float> acc2ScaleLo;
            RegTensor<float> var;
            RegTensor<float> rstd;
            RegTensor<float> scaledSum;
            RegTensor<float> scaledMean;
            RegTensor<float> absHi;
            RegTensor<float> posInf;
            RegTensor<float> zero;
            MaskReg pregLoop;
            MaskReg finiteM;
            MaskReg infVarMask;
            uint32_t sreg0 = rows;
            pregLoop = UpdateMask<float>(sreg0);
            Duplicate(posInf, POS_INF_FP32, pregLoop);
            Duplicate(zero, 0.0f, pregLoop);
            Duplicate(acc2Hi, 0.0f, pregLoop);
            Duplicate(acc2Lo, 0.0f, pregLoop);
            Duplicate(acc2ScaleHi, 0.0f, pregLoop);
            Duplicate(acc2ScaleLo, 0.0f, pregLoop);
            LoadAlign(mean, meanAddr);
            for (uint16_t c = 0; c < static_cast<uint16_t>(cols); c++) {
                LoadAlign(dev, ydAddr + c * R);
                Sub(dev, dev, mean, pregLoop);
                Mul(q, dev, dev, pregLoop);
                CompensatedAdd(acc2Hi, acc2Lo, q, pregLoop);
                Muls(scaled, q, SUM_SCALE_IN, pregLoop);
                CompensatedAdd(acc2ScaleHi, acc2ScaleLo, scaled, pregLoop);
                StoreAlign<float>(ydAddr + c * R, dev, pregLoop);
            }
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
            CalcRstdExact(rstd, var, eps, pregLoop);
            Select(rstd, zero, rstd, infVarMask);
            StoreAlign<float>(rstdAddr, rstd, pregLoop);
        }
        // 阶段 3：y = (dev·rstd)·γ+β → 饱和 → layernorm_res 原值；动态量化的行 max 逐 lane 归并
        __VEC_SCOPE__
        {
            RegTensor<float> dev;
            RegTensor<float> rstd;
            RegTensor<float> gr;
            RegTensor<float> btr;
            RegTensor<float> y;
            RegTensor<float> sm1;
            RegTensor<float> sm2;
            RegTensor<float> on1;
            RegTensor<float> on2;
            RegTensor<float> max1;
            RegTensor<float> max2;
            RegTensor<float> os1;
            RegTensor<float> os2;
            MaskReg pregLoop;
            MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
            uint32_t sreg0 = rows;
            pregLoop = UpdateMask<float>(sreg0);
            Duplicate(max1, 0.0f, pregAll);
            CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, Duplicate(max2, 0.0f, pregAll));
            LoadAlign(rstd, rstdAddr);
            for (uint16_t c = 0; c < static_cast<uint16_t>(cols); c++) {
                LoadAlign(dev, ydAddr + c * R);
                LoadScalarQuantParam(gammaAddr + c, gr, pregLoop);
                LoadScalarQuantParam(betaAddr + c, btr, pregLoop);
                Mul(y, dev, rstd, pregLoop);
                Mul(y, y, gr, pregLoop);
                Add(y, y, btr, pregLoop);
                SaturateFiniteToOutputRange<X1_TYPE>(y, pregLoop);
                if constexpr (IS_LAYERNORM_RES_EXIST) {
                    StoreRegToOutput<X1_TYPE>(lnSrcAddr, y, pregLoop, c * R);
                }
                if constexpr (IS_SCALE2_EXIST) {
                    LoadScalarQuantParam(sm1Addr + c, sm1, pregLoop);
                    LoadScalarQuantParam(sm2Addr + c, sm2, pregLoop);
                    Mul(on1, y, sm1, pregLoop);
                    Abs(on1, on1, pregLoop);
                    Max(max1, max1, on1, pregAll);
                    Mul(on2, y, sm2, pregLoop);
                    Abs(on2, on2, pregLoop);
                    Max(max2, max2, on2, pregAll);
                } else if constexpr (IS_SCALE1_EXIST) {
                    LoadScalarQuantParam(sm1Addr + c, sm1, pregLoop);
                    Mul(y, y, sm1, pregLoop);
                    Abs(on1, y, pregLoop);
                    Max(max1, max1, on1, pregAll);
                } else {
                    Abs(on1, y, pregLoop);
                    Max(max1, max1, on1, pregAll);
                }
                StoreAlign<float>(ydAddr + c * R, y, pregLoop);
            }
            Muls(os1, max1, quantConst, pregLoop);
            StoreAlign<float>(outScale1Addr, os1, pregLoop);
            CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, (Muls(os2, max2, quantConst, pregLoop),
                                                     StoreAlign<float>(outScale2Addr, os2, pregLoop)));
        }
    }

    // 行主序 y（fp32 [rows][PADY]）→ 动态量化 int8。out_scale 为每行一个标量（广播），
    // smooth 为按列周期向量；量化序列沿用 CalcQuantRescale + ComputeDynamicQuantWith*。
    __aicore__ inline void ScQuantRowMajorDynamic(uint32_t rows)
    {
        __ubuf__ float* yAddr = (__ubuf__ float*)smallColsYRowBuf_.Get<float>().GetPhyAddr();
        __ubuf__ int8_t* y1Addr = (__ubuf__ int8_t*)smallColsY1RowBuf_.Get<int8_t>().GetPhyAddr();
        __ubuf__ int8_t* y2Addr = nullptr;
        CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, y2Addr,
                                 (__ubuf__ int8_t*)smallColsY2RowBuf_.Get<int8_t>().GetPhyAddr());
        __ubuf__ float* os1Addr = (__ubuf__ float*)smallColsOutScale1Buf_.Get<float>().GetPhyAddr();
        __ubuf__ float* os2Addr = nullptr;
        CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, os2Addr,
                                 (__ubuf__ float*)smallColsOutScale2Buf_.Get<float>().GetPhyAddr());
        __ubuf__ float* sm1Addr = nullptr;
        __ubuf__ float* sm2Addr = nullptr;
        CONST_CONDITIONAL_ASSIGN(IS_SCALE1_EXIST, sm1Addr, (__ubuf__ float*)smallColsS1XBuf_.Get<float>().GetPhyAddr());
        CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, sm2Addr, (__ubuf__ float*)smallColsS2XBuf_.Get<float>().GetPhyAddr());
        const uint32_t padY = static_cast<uint32_t>(smallColsPad_);
        const uint32_t vl = static_cast<uint32_t>(vlFp32_);
        __VEC_SCOPE__
        {
            RegTensor<float> yv;
            RegTensor<float> os1;
            RegTensor<float> os2;
            RegTensor<float> rescale;
            RegTensor<float> sm1;
            RegTensor<float> sm2;
            RegTensor<float> q;
            RegTensor<int8_t> q1;
            RegTensor<int8_t> q2;
            MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregLoop;
            for (uint16_t r = 0; r < static_cast<uint16_t>(rows); r++) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(os1, os1Addr + r);
                CalcQuantRescale(rescale, os1, pregAll);
                if constexpr (IS_SCALE2_EXIST) {
                    LoadAlign<float, LoadDist::DIST_BRC_B32>(os2, os2Addr + r);
                    Mul(os2, os2, rescale, pregAll);
                }
                for (uint16_t off = 0; off < static_cast<uint16_t>(padY); off += static_cast<uint16_t>(vl)) {
                    uint32_t n = padY - off;
                    n = (n > vl) ? vl : n;
                    uint32_t s0 = n;
                    pregLoop = UpdateMask<float>(s0);
                    LoadAlign(yv, yAddr + r * padY + off);
                    Mul(yv, yv, rescale, pregLoop);
                    if constexpr (IS_SCALE2_EXIST) {
                        LoadAlign(sm1, sm1Addr + off);
                        LoadAlign(sm2, sm2Addr + off);
                        Mul(q, yv, sm1, pregLoop);
                        Div(q, q, os1, pregLoop);
                        Round2Int8(q1, q, pregLoop);
                        StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(y1Addr + r * padY + off, q1, pregLoop);
                        Mul(q, yv, sm2, pregLoop);
                        Div(q, q, os2, pregLoop);
                        Round2Int8(q2, q, pregLoop);
                        StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(y2Addr + r * padY + off, q2, pregLoop);
                    } else {
                        Div(q, yv, os1, pregLoop);
                        Round2Int8(q1, q, pregLoop);
                        StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(y1Addr + r * padY + off, q1, pregLoop);
                    }
                }
            }
        }
    }

    __aicore__ inline void CopyOutSmallNative(LocalTensor<X1_TYPE>& rowT, GlobalTensor<X1_TYPE>& gm, int64_t elemBase,
                                              uint32_t rows)
    {
        DataCopyExtParams p;
        p.blockCount = static_cast<uint16_t>(rows);
        p.blockLen = static_cast<uint32_t>(COLS_PER_LOOP_ * sizeof(X1_TYPE));
        p.srcStride = 0;
        p.dstStride = 0;
        DataCopyPad(gm[elemBase], rowT, p);
    }

    __aicore__ inline void CopyOutSmallInt8(LocalTensor<int8_t>& rowT, GlobalTensor<int8_t>& gm, int64_t elemBase,
                                            uint32_t rows)
    {
        DataCopyExtParams p;
        p.blockCount = static_cast<uint16_t>(rows);
        p.blockLen = static_cast<uint32_t>(COLS_PER_LOOP_);
        p.srcStride = 0;
        p.dstStride = 0;
        DataCopyPad(gm[elemBase], rowT, p);
    }

    __aicore__ inline void ProcessSmallCols()
    {
        const uint32_t cols = static_cast<uint32_t>(COLS_PER_LOOP_);
        const uint32_t R = static_cast<uint32_t>(smallColsR_);
        const uint32_t nativeCols = static_cast<uint32_t>(smallColsNativeCols_);
        const uint32_t padY = static_cast<uint32_t>(smallColsPad_);
        const uint32_t rTileBase = static_cast<uint32_t>(blockSize_ / sizeof(X1_TYPE));

        LocalTensor<X1_TYPE> inT = smallColsInBuf_.Get<X1_TYPE>();
        LocalTensor<float> ydT = smallColsYdBuf_.Get<float>();
        LocalTensor<X1_TYPE> xSrcT = smallColsXSrcBuf_.Get<X1_TYPE>();
        LocalTensor<X1_TYPE> lnSrcT = smallColsLnSrcBuf_.Get<X1_TYPE>();
        LocalTensor<X1_TYPE> xRowT = smallColsXRowBuf_.Get<X1_TYPE>();
        LocalTensor<X1_TYPE> lnRowT = smallColsLnRowBuf_.Get<X1_TYPE>();
        LocalTensor<float> yRowT = smallColsYRowBuf_.Get<float>();
        LocalTensor<int8_t> y1RowT = smallColsY1RowBuf_.Get<int8_t>();
        LocalTensor<int8_t> y2RowT;
        CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, y2RowT, smallColsY2RowBuf_.Get<int8_t>());
        LocalTensor<float> outScale1T = smallColsOutScale1Buf_.Get<float>();
        LocalTensor<float> outScale2T;
        CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, outScale2T, smallColsOutScale2Buf_.Get<float>());

        __ubuf__ X1_TYPE* inAddr = (__ubuf__ X1_TYPE*)inT.GetPhyAddr();
        __ubuf__ float* ydAddr = (__ubuf__ float*)ydT.GetPhyAddr();
        __ubuf__ X1_TYPE* xSrcAddr = (__ubuf__ X1_TYPE*)xSrcT.GetPhyAddr();
        __ubuf__ X1_TYPE* lnSrcAddr = (__ubuf__ X1_TYPE*)lnSrcT.GetPhyAddr();
        __ubuf__ float* meanAddr = (__ubuf__ float*)meanBuf_.Get<float>().GetPhyAddr();
        __ubuf__ float* rstdAddr = (__ubuf__ float*)rstdBuf_.Get<float>().GetPhyAddr();
        __ubuf__ float* os1Addr = (__ubuf__ float*)outScale1T.GetPhyAddr();
        __ubuf__ float* os2Addr = nullptr;
        CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, os2Addr, (__ubuf__ float*)outScale2T.GetPhyAddr());

        LocalTensor<X1_TYPE> gammaLocal = gammaQueue_.template AllocTensor<X1_TYPE>();
        LocalTensor<X1_TYPE> betaLocal = betaQueue_.template AllocTensor<X1_TYPE>();
        LocalTensor<SMOOTH_TYPE> sm1L;
        LocalTensor<SMOOTH_TYPE> sm2L;
        CONST_CONDITIONAL_ASSIGN(IS_SCALE1_EXIST, sm1L, smooth1Queue_.template AllocTensor<SMOOTH_TYPE>());
        CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, sm2L, smooth2Queue_.template AllocTensor<SMOOTH_TYPE>());
        CopyGammaAndBetaToUBCommon(gammaLocal, betaLocal, gammaGm_, betaGm_, gammaQueue_, betaQueue_, 0,
                                   static_cast<int32_t>(cols), blockSize_);
        CopyQuantParams2UB(sm1L, sm2L, 0, static_cast<int32_t>(cols));
        gammaLocal = gammaQueue_.template DeQue<X1_TYPE>();
        betaLocal = betaQueue_.template DeQue<X1_TYPE>();
        CONST_CONDITIONAL_ASSIGN(IS_SCALE1_EXIST, sm1L, smooth1Queue_.template DeQue<SMOOTH_TYPE>());
        CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, sm2L, smooth2Queue_.template DeQue<SMOOTH_TYPE>());
        __ubuf__ X1_TYPE* gammaAddr = (__ubuf__ X1_TYPE*)gammaLocal[0].GetPhyAddr();
        __ubuf__ X1_TYPE* betaAddr = (__ubuf__ X1_TYPE*)betaLocal[0].GetPhyAddr();
        __ubuf__ SMOOTH_TYPE* sm1Addr = nullptr;
        __ubuf__ SMOOTH_TYPE* sm2Addr = nullptr;
        CONST_CONDITIONAL_ASSIGN(IS_SCALE1_EXIST, sm1Addr, (__ubuf__ SMOOTH_TYPE*)sm1L[0].GetPhyAddr());
        CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, sm2Addr, (__ubuf__ SMOOTH_TYPE*)sm2L[0].GetPhyAddr());

        __ubuf__ X1_TYPE* biasScalarAddr = nullptr;
        LocalTensor<X1_TYPE> biasLocal;
        if constexpr (IS_BIAS_BROADCAST) {
            biasLocal = biasQueue_.template AllocTensor<X1_TYPE>();
            CopyBiasToUB(biasLocal, static_cast<int32_t>(cols));
            biasLocal = biasQueue_.template DeQue<X1_TYPE>();
            biasScalarAddr = (__ubuf__ X1_TYPE*)biasLocal[0].GetPhyAddr();
        }

        if constexpr (IS_SCALE1_EXIST) {
            BuildPeriodicParam<SMOOTH_TYPE>(sm1Addr, (__ubuf__ float*)smallColsS1XBuf_.Get<float>().GetPhyAddr(), cols,
                                            padY);
        }
        if constexpr (IS_SCALE2_EXIST) {
            BuildPeriodicParam<SMOOTH_TYPE>(sm2Addr, (__ubuf__ float*)smallColsS2XBuf_.Get<float>().GetPhyAddr(), cols,
                                            padY);
        }

        event_t evIn = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        event_t evOut = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        event_t evReuse = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));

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

            VFComputeSmallCols(inAddr, ydAddr, xSrcAddr, lnSrcAddr, gammaAddr, betaAddr, sm1Addr, sm2Addr,
                               biasScalarAddr, meanAddr, rstdAddr, os1Addr, os2Addr, cols, rows, EPS_);

            if (OUT_PUT_X_) {
                ScTransposeNative(xSrcT, xRowT, rows, nativeCols, R, rTileBase);
            }
            ScTransposeNative(lnSrcT, lnRowT, rows, nativeCols, R, rTileBase);
            ScTransposeFp32(ydT, yRowT, rows, padY, R);
            ScQuantRowMajorDynamic(rows);

            SetFlag<HardEvent::V_MTE3>(evOut);
            WaitFlag<HardEvent::V_MTE3>(evOut);
            if (OUT_PUT_X_) {
                CopyOutSmallNative(xRowT, xGm_, base, rows);
            }
            CopyOutSmallNative(lnRowT, layernormResGm_, base, rows);
            CopyOutSmallInt8(y1RowT, y1Gm_, base, rows);
            CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, (CopyOutSmallInt8(y2RowT, y2Gm_, base, rows)));
            CopyOutScaleToGm(outScale1T, outScale2T, rowBase, static_cast<int32_t>(rows));
            SetFlag<HardEvent::MTE3_V>(evReuse);
            WaitFlag<HardEvent::MTE3_V>(evReuse);
            rowBase += rows;
        }
        gammaQueue_.FreeTensor(gammaLocal);
        betaQueue_.FreeTensor(betaLocal);
        CONST_CONDITIONAL_EXPR(IS_SCALE1_EXIST, smooth1Queue_.FreeTensor(sm1L));
        CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, smooth2Queue_.FreeTensor(sm2L));
        if constexpr (IS_BIAS_BROADCAST) {
            biasQueue_.FreeTensor(biasLocal);
        }
    }

    static __aicore__ inline void VFCalcYNormlization(
        LocalTensor<float>& x32Local, LocalTensor<X1_TYPE>& betaLocal, LocalTensor<X1_TYPE>& gammaLocal,
        LocalTensor<float>& meanLocal, LocalTensor<float>& rstdLocal, LocalTensor<SMOOTH_TYPE>& smooth1Local,
        LocalTensor<SMOOTH_TYPE>& smooth2Local, LocalTensor<X1_TYPE>& yOutLocal, LocalTensor<float>& outScale1Local,
        LocalTensor<float>& outScale2Local, uint32_t rowsCount, uint32_t colsCount, uint32_t colsPerLoopAlign,
        uint32_t vlFp32, __ubuf__ X1_TYPE* layernormResAddr = nullptr)
    {
        __ubuf__ float* x32Addr = (__ubuf__ float*)x32Local[0].GetPhyAddr();
        __ubuf__ float* meanAddr = (__ubuf__ float*)meanLocal[0].GetPhyAddr();
        __ubuf__ float* rstdAddr = (__ubuf__ float*)rstdLocal[0].GetPhyAddr();
        __ubuf__ X1_TYPE* betaAddr = (__ubuf__ X1_TYPE*)betaLocal[0].GetPhyAddr();
        __ubuf__ X1_TYPE* gammaAddr = (__ubuf__ X1_TYPE*)gammaLocal[0].GetPhyAddr();
        __ubuf__ float* outScale1Addr = (__ubuf__ float*)outScale1Local[0].GetPhyAddr();

        __ubuf__ SMOOTH_TYPE* smooth1Addr;
        __ubuf__ float* outScale2Addr;
        __ubuf__ SMOOTH_TYPE* smooth2Addr;

        CONST_CONDITIONAL_ASSIGN(IS_SCALE1_EXIST, smooth1Addr, (__ubuf__ SMOOTH_TYPE*)smooth1Local[0].GetPhyAddr());
        CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, outScale2Addr, (__ubuf__ float*)outScale2Local[0].GetPhyAddr());
        CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, smooth2Addr, (__ubuf__ SMOOTH_TYPE*)smooth2Local[0].GetPhyAddr());

        uint16_t colsLoopCount = CEIL_DIV(colsCount, vlFp32);
        constexpr float quantConst = static_cast<float>(1.0 / 127.0);

        __VEC_SCOPE__
        {
            RegTensor<float> x;
            RegTensor<float> y;
            RegTensor<float> mean;
            RegTensor<float> rstd;
            RegTensor<float> beta;
            RegTensor<float> gamma;
            RegTensor<float> smooth1;
            RegTensor<float> smooth2;

            RegTensor<float> tmpMax1;
            RegTensor<float> tmpMax2;

            RegTensor<float> outNorm1;
            RegTensor<float> outNorm2;

            RegTensor<float> outScale1;
            RegTensor<float> outScale2;

            MaskReg pregLoop;
            MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();

            for (uint16_t k = 0; k < (uint16_t)rowsCount; k++) {
                uint32_t sreg0 = colsCount;
                uint32_t sreg1 = colsCount * 2;
                Duplicate(tmpMax1, static_cast<float>(0.0));
                CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, Duplicate(tmpMax2, static_cast<float>(0.0)));

                for (uint16_t i = 0; i < colsLoopCount; i++) {
                    pregLoop = UpdateMask<float>(sreg0);
                    LoadGammaBeta(gammaAddr, betaAddr, gamma, beta, pregLoop, i * vlFp32);
                    CONST_CONDITIONAL_EXPR(IS_SCALE1_EXIST,
                                           LoadQuantParams(smooth1Addr, smooth1, pregLoop, i * vlFp32));
                    CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST,
                                           LoadQuantParams(smooth2Addr, smooth2, pregLoop, i * vlFp32));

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

                    // Do LocalMax1:
                    if constexpr (IS_SCALE2_EXIST) {
                        Mul(outNorm1, y, smooth1, pregLoop);
                        Mul(outNorm2, y, smooth2, pregLoop);
                        Abs(outNorm1, outNorm1, pregLoop);
                        Abs(outNorm2, outNorm2, pregLoop);
                        Max(tmpMax1, tmpMax1, outNorm1, pregAll);
                        Max(tmpMax2, tmpMax2, outNorm2, pregAll);
                    } else {
                        CONST_CONDITIONAL_EXPR(IS_SCALE1_EXIST, Mul(y, y, smooth1, pregLoop));
                        Abs(outNorm1, y, pregLoop);
                        Max(tmpMax1, tmpMax1, outNorm1, pregAll);
                    }
                    StoreAlign(((__ubuf__ float*)x32Addr + i * vlFp32 + k * colsPerLoopAlign), y, pregLoop);
                }
                // compute row max
                Reduce<AscendC::Reg::ReduceType::MAX>(outScale1, tmpMax1, pregAll);
                CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST,
                                       Reduce<AscendC::Reg::ReduceType::MAX>(outScale2, tmpMax2, pregAll));
                // compute scale
                Muls(outScale1, outScale1, quantConst, pregOne);
                CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, Muls(outScale2, outScale2, quantConst, pregOne));

                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>((__ubuf__ float*)outScale1Addr + k, outScale1,
                                                                     pregOne);
                CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, (StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                                                            (__ubuf__ float*)outScale2Addr + k, outScale2, pregOne)));
            }
        }
    }

    static __aicore__ inline void VFCalcYQuant(LocalTensor<float>& x32Local, LocalTensor<SMOOTH_TYPE>& smooth1Local,
                                               LocalTensor<SMOOTH_TYPE>& smooth2Local, LocalTensor<X1_TYPE>& yOutLocal,
                                               LocalTensor<float>& outScale1Local, LocalTensor<float>& outScale2Local,
                                               LocalTensor<int8_t>& y1Local, LocalTensor<int8_t>& y2Local,
                                               uint32_t rowsCount, uint32_t colsCount, uint32_t colsPerLoopAlign,
                                               uint32_t vlFp32)
    {
        __ubuf__ float* x32Addr = (__ubuf__ float*)x32Local[0].GetPhyAddr();
        __ubuf__ float* outScale1Addr = (__ubuf__ float*)outScale1Local[0].GetPhyAddr();
        __ubuf__ int8_t* y1Addr = (__ubuf__ int8_t*)y1Local[0].GetPhyAddr();

        __ubuf__ SMOOTH_TYPE* smooth1Addr;
        __ubuf__ SMOOTH_TYPE* smooth2Addr;
        __ubuf__ float* outScale2Addr;
        __ubuf__ int8_t* y2Addr;

        CONST_CONDITIONAL_ASSIGN(IS_SCALE1_EXIST, smooth1Addr, (__ubuf__ SMOOTH_TYPE*)smooth1Local[0].GetPhyAddr());
        CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, smooth2Addr, (__ubuf__ SMOOTH_TYPE*)smooth2Local[0].GetPhyAddr());
        CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, outScale2Addr, (__ubuf__ float*)outScale2Local[0].GetPhyAddr());
        CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, y2Addr, (__ubuf__ int8_t*)y2Local[0].GetPhyAddr());

        uint16_t colsLoopCount = CEIL_DIV(colsCount, vlFp32);
        __VEC_SCOPE__
        {
            RegTensor<float> x;
            RegTensor<float> outScale1;
            RegTensor<float> outScale2;
            RegTensor<float> smooth1;
            RegTensor<float> smooth2;
            RegTensor<int8_t> q1;
            RegTensor<int8_t> q2;

            RegTensor<float> rescale;
            MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregLoop;

            for (uint16_t k = 0; k < (uint16_t)rowsCount; k++) {
                uint32_t sreg0 = colsCount;
                uint32_t sreg1 = colsCount * 2;
                for (uint16_t i = 0; i < colsLoopCount; i++) {
                    pregLoop = UpdateMask<float>(sreg0);
                    LoadAlign(x, ((__ubuf__ float*)x32Addr + i * vlFp32 + k * colsPerLoopAlign));
                    LoadAlign<float, LoadDist::DIST_BRC_B32>(outScale1, ((__ubuf__ float*)outScale1Addr + k));

                    CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, (LoadAlign<float, LoadDist::DIST_BRC_B32>(
                                                                outScale2, ((__ubuf__ float*)outScale2Addr + k))));
                    // outScale 落入次正规区时同比放大被除数/除数（见 CalcQuantRescale 注释）
                    CalcQuantRescale(rescale, outScale1, pregMain);
                    CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, (Mul(outScale2, outScale2, rescale, pregMain)));
                    Mul(x, x, rescale, pregLoop);

                    if constexpr (IS_SCALE2_EXIST) {
                        // Dual Quant need to re-compute smooth
                        LoadQuantParams(smooth1Addr, smooth1, pregLoop, i * vlFp32);
                        LoadQuantParams(smooth2Addr, smooth2, pregLoop, i * vlFp32);
                        ComputeDynamicQuantWithSmooth(q1, x, smooth1, outScale1, pregLoop);
                        ComputeDynamicQuantWithSmooth(q2, x, smooth2, outScale2, pregLoop);
                    } else {
                        ComputeDynamicQuantWithOutSmooth(q1, x, outScale1, pregLoop);
                    }
                    StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(
                        (__ubuf__ int8_t*)y1Addr + i * vlFp32 + k * colsPerLoopAlign, q1, pregLoop);
                    CONST_CONDITIONAL_EXPR(
                        IS_SCALE2_EXIST,
                        (StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(
                            (__ubuf__ int8_t*)y2Addr + i * vlFp32 + k * colsPerLoopAlign, q2, pregLoop)));
                }
            }
        }
    }

    __aicore__ inline void Process()
    {
        // 短行列转置通路（2<=cols<=128，非 useWs）：NdDma 列主序搬入 + 列向量统计 + UB 内转置出参。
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
        int64_t outScaleOffset = 0;

        LocalTensor<float> x32Local = x32Buf_.Get<float>();
        LocalTensor<float> meanLocal = meanBuf_.Get<float>();
        LocalTensor<float> meanScratchLocal = meanScratchBuf_.Get<float>();
        LocalTensor<float> rstdLocal = rstdBuf_.Get<float>();

        LocalTensor<X1_TYPE> gammaLocal = gammaQueue_.template AllocTensor<X1_TYPE>();
        LocalTensor<X1_TYPE> betaLocal = betaQueue_.template AllocTensor<X1_TYPE>();

        LocalTensor<SMOOTH_TYPE> smooth1Local;
        LocalTensor<SMOOTH_TYPE> smooth2Local;
        CONST_CONDITIONAL_ASSIGN(IS_SCALE1_EXIST, smooth1Local, smooth1Queue_.template AllocTensor<SMOOTH_TYPE>());
        CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, smooth2Local, smooth2Queue_.template AllocTensor<SMOOTH_TYPE>());

        LocalTensor<X1_TYPE> biasLocal;
        if constexpr (IS_BIAS_BROADCAST) {
            biasLocal = biasQueue_.template AllocTensor<X1_TYPE>();
            CopyBiasToUB(biasLocal, COLS_PER_LOOP_);
        }
        LocalTensor<float> binaryAddLocal = binaryAddBuf_.Get<float>();

        for (int64_t i = 0; i < rowsLoopCount_; i++) {
            int32_t rowsCount = i < rowsLoopCount_ - 1 ? ROWS_PER_LOOP_ : rowsTail_;

            LocalTensor<X1_TYPE> x1Local = x1Queue_.template AllocTensor<X1_TYPE>();
            LocalTensor<X1_TYPE> x2Local = x2Queue_.template AllocTensor<X1_TYPE>();
            if constexpr (IS_BIAS_ELEWISE) {
                biasLocal = biasQueue_.template AllocTensor<X1_TYPE>();
            }
            // copy in x1, x2, bias
            CopyInputsToUB(x1Local, x2Local, biasLocal, inputOffset, COLS_PER_LOOP_, rowsCount);

            x1Local = x1Queue_.template DeQue<X1_TYPE>();
            x2Local = x2Queue_.template DeQue<X1_TYPE>();

            if constexpr (IS_BIAS_ELEWISE) {
                biasLocal = biasQueue_.template DeQue<X1_TYPE>();
            } else if constexpr (IS_BIAS_BROADCAST) {
                if (unlikely((i == 0))) {
                    biasLocal = biasQueue_.template DeQue<X1_TYPE>();
                }
            }

            LocalTensor<X1_TYPE> xOutLocal = xQueue_.template AllocTensor<X1_TYPE>();

            if (COLS_PER_LOOP_ <= vlFp32_) {
                VFCalcMeanVarFast<X1_TYPE, TILING_KEY>(x1Local, x2Local, biasLocal, xOutLocal, x32Local, meanLocal,
                                                       rstdLocal, rowsCount, powerOfTwo_, COLS_PER_LOOP_,
                                                       colsPerLoopAlign_, vlFp32_);
            } else {
                VFCalcMeanVar<X1_TYPE, TILING_KEY>(x1Local, x2Local, biasLocal, xOutLocal, x32Local, meanLocal,
                                                   rstdLocal, binaryAddLocal, rowsCount, powerOfTwo_, COLS_PER_LOOP_,
                                                   colsPerLoopAlign_, vlFp32_, BINARY_ADD_LAST_NUM_, BINARY_ADD_NUM_,
                                                   BINARY_ADD_K_);
            }
            // 用 UB 里的中心化行数据重算 mean/var/rstd（与参考侧 fp64 统计量同值），见 VFRefineRowStatsFromX32。
            // cols==1 时冗余，理由见 static 版本同处注释（y=(0·rstd)·γ+β≡β，唯一输出 out_scales 亦与之无关）。
            if (COLS_PER_LOOP_ != 1U) {
                VFRefineRowStatsFromX32<X1_TYPE>(x32Local, meanLocal, rstdLocal, meanScratchLocal, rowsCount,
                                                 COLS_PER_LOOP_, colsPerLoopAlign_, vlFp32_, EPS_, 0.0f);
            }

            x1Queue_.FreeTensor(x1Local);
            x2Queue_.FreeTensor(x2Local);
            if constexpr (IS_BIAS_ELEWISE) {
                biasQueue_.FreeTensor(biasLocal);
            }
            // copy out x
            if (OUT_PUT_X_) {
                xQueue_.EnQue(xOutLocal);
                xOutLocal = xQueue_.template DeQue<X1_TYPE>();
                CopyXToGm(xOutLocal, inputOffset, COLS_PER_LOOP_, rowsCount);
                if constexpr (IS_LAYERNORM_RES_EXIST) {
                    // 复用同一缓冲：x 已发出 MTE3 搬运，VF 随后要覆写它 -> 必须等 MTE3 读完
                    SetFlag<HardEvent::MTE3_V>(eIdMte3ToVecRes);
                    WaitFlag<HardEvent::MTE3_V>(eIdMte3ToVecRes);
                }
            }

            // rstd 已由 VFRefineRowStatsFromX32 按参考侧口径算出（见该函数注释）

            // copy in gamma, beta
            if (unlikely((i == 0))) {
                CopyGammaAndBetaToUBCommon(gammaLocal, betaLocal, gammaGm_, betaGm_, gammaQueue_, betaQueue_, 0,
                                           COLS_PER_LOOP_, blockSize_);
                CopyQuantParams2UB(smooth1Local, smooth2Local, 0, COLS_PER_LOOP_);
                gammaLocal = gammaQueue_.template DeQue<X1_TYPE>();
                betaLocal = betaQueue_.template DeQue<X1_TYPE>();
                CONST_CONDITIONAL_ASSIGN(IS_SCALE1_EXIST, smooth1Local, smooth1Queue_.template DeQue<SMOOTH_TYPE>());
                CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, smooth2Local, smooth2Queue_.template DeQue<SMOOTH_TYPE>());
            }

            LocalTensor<float> outScale1Local = outScale1Queue_.template AllocTensor<float>();
            LocalTensor<float> outScale2Local;
            CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, outScale2Local, outScale2Queue_.template AllocTensor<float>());

            // layernorm_res 复用 xOutLocal 暂存（x 已拷出、该缓冲此刻空闲）
            __ubuf__ X1_TYPE* layernormResAddr = nullptr;
            if constexpr (IS_LAYERNORM_RES_EXIST) {
                layernormResAddr = (__ubuf__ X1_TYPE*)xOutLocal[0].GetPhyAddr();
            }

            // calc outScale with VF
            VFCalcYNormlization(x32Local, betaLocal, gammaLocal, meanLocal, rstdLocal, smooth1Local, smooth2Local,
                                xOutLocal, outScale1Local, outScale2Local, rowsCount, COLS_PER_LOOP_, colsPerLoopAlign_,
                                vlFp32_, layernormResAddr);

            // calc quant with VF
            LocalTensor<int8_t> y1Local = y1Queue_.template AllocTensor<int8_t>();
            LocalTensor<int8_t> y2Local;
            CONST_CONDITIONAL_ASSIGN(IS_SCALE2_EXIST, y2Local, y2Queue_.template AllocTensor<int8_t>());
            VFCalcYQuant(x32Local, smooth1Local, smooth2Local, xOutLocal, outScale1Local, outScale2Local, y1Local,
                         y2Local, rowsCount, COLS_PER_LOOP_, colsPerLoopAlign_, vlFp32_);

            // copy out y
            y1Queue_.EnQue(y1Local);
            outScale1Queue_.EnQue(outScale1Local);
            y1Local = y1Queue_.template DeQue<int8_t>();
            outScale1Local = outScale1Queue_.template DeQue<float>();
            if constexpr (IS_SCALE2_EXIST) {
                y2Queue_.EnQue(y2Local);
                outScale2Queue_.EnQue(outScale2Local);
                y2Local = y2Queue_.template DeQue<int8_t>();
                outScale2Local = outScale2Queue_.template DeQue<float>();
            }
            CopyYToGm(y1Local, y2Local, outputOffset, COLS_PER_LOOP_, rowsCount);
            if constexpr (IS_LAYERNORM_RES_EXIST) {
                xQueue_.EnQue(xOutLocal);
                xOutLocal = xQueue_.template DeQue<X1_TYPE>();
                CopyLayernormResToGm(xOutLocal, outputOffset, COLS_PER_LOOP_, rowsCount);
            }
            xQueue_.FreeTensor(xOutLocal);
            CopyOutScaleToGm(outScale1Local, outScale2Local, outScaleOffset, rowsCount);
            inputOffset += rowsCount * COLS_PER_LOOP_;
            outputOffset = inputOffset;
            outScaleOffset += rowsCount;

            y1Queue_.FreeTensor(y1Local);
            outScale1Queue_.FreeTensor(outScale1Local);
            CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, y2Queue_.FreeTensor(y2Local));
            CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, outScale2Queue_.FreeTensor(outScale2Local));
        }

        gammaQueue_.FreeTensor(gammaLocal);
        betaQueue_.FreeTensor(betaLocal);
        CONST_CONDITIONAL_EXPR(IS_BIAS_BROADCAST, biasQueue_.FreeTensor(biasLocal));
        CONST_CONDITIONAL_EXPR(IS_SCALE1_EXIST, smooth1Queue_.FreeTensor(smooth1Local));
        CONST_CONDITIONAL_EXPR(IS_SCALE2_EXIST, smooth2Queue_.FreeTensor(smooth2Local));

        if (useWs_) {
            SyncAll();
            LocalTensor<float> tmpLocal = x32Buf_.Get<float>();
            MergeOutScales<IS_SCALE2_EXIST>(tmpLocal, ws1Gm_, ws2Gm_, outScale1Gm_, outScale2Gm_);
        }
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
    TQue<QuePosition::VECIN, 1> smooth1Queue_;
    TQue<QuePosition::VECIN, 1> smooth2Queue_;

    TQue<QuePosition::VECOUT, BUFFER_NUM> y1Queue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> y2Queue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> xQueue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outScale1Queue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outScale2Queue_;

    TBuf<TPosition::VECCALC> binaryAddBuf_;
    TBuf<QuePosition::VECCALC> x32Buf_;

    TBuf<TPosition::VECCALC> meanScratchBuf_;
    TBuf<TPosition::VECCALC> meanBuf_;
    TBuf<TPosition::VECCALC> rstdBuf_;
    // 短行列转置通路缓冲（仅 smallColsPath_ 时分配）
    TBuf<TPosition::VECCALC> smallColsInBuf_;
    TBuf<TPosition::VECCALC> smallColsYdBuf_;
    TBuf<TPosition::VECCALC> smallColsXSrcBuf_;
    TBuf<TPosition::VECCALC> smallColsLnSrcBuf_;
    TBuf<TPosition::VECCALC> smallColsXRowBuf_;
    TBuf<TPosition::VECCALC> smallColsLnRowBuf_;
    TBuf<TPosition::VECCALC> smallColsYRowBuf_;
    TBuf<TPosition::VECCALC> smallColsY1RowBuf_;
    TBuf<TPosition::VECCALC> smallColsY2RowBuf_;
    TBuf<TPosition::VECCALC> smallColsS1XBuf_;
    TBuf<TPosition::VECCALC> smallColsS2XBuf_;
    TBuf<TPosition::VECCALC> smallColsOutScale1Buf_;
    TBuf<TPosition::VECCALC> smallColsOutScale2Buf_;

    GlobalTensor<X1_TYPE> x1Gm_;
    GlobalTensor<X1_TYPE> x2Gm_;
    GlobalTensor<X1_TYPE> biasGm_;
    GlobalTensor<X1_TYPE> gammaGm_;
    GlobalTensor<X1_TYPE> betaGm_;

    GlobalTensor<SMOOTH_TYPE> smooth1Gm_;
    GlobalTensor<SMOOTH_TYPE> smooth2Gm_;

    GlobalTensor<int8_t> y1Gm_;
    GlobalTensor<int8_t> y2Gm_;
    GlobalTensor<X1_TYPE> xGm_;
    GlobalTensor<X1_TYPE> layernormResGm_;
    GlobalTensor<float> outScale1Gm_;
    GlobalTensor<float> outScale2Gm_;
    GlobalTensor<float> ws1Gm_;
    GlobalTensor<float> ws2Gm_;

    int64_t colsPerLoopAlign_;
    int64_t colsPerLoopAlignB16_;
    int64_t colsPerLoopAlignB32_;
    int64_t colsPerLoopAlignBias_;
    int64_t rowsPerCore_;
    int64_t rowsTail_;
    int64_t rowsLoopCount_;
    int64_t powerOfTwo_;
    bool useWs_;
    bool smallColsPath_ = false;
    int64_t smallColsNativeCols_ = 0;
    int64_t smallColsR_ = 0;
    int64_t smallColsPad_ = 0;
    int32_t dmaStride_;

    TPipe* pipe_ = nullptr;
    const AddLayerNormQuantV2RegbaseTilingData* tilingData_;
};
#undef COLS_PER_LOOP_
#undef EPS_
#undef BINARY_ADD_NUM_
#undef BINARY_ADD_K_
#undef BINARY_ADD_LAST_NUM_
#undef OUT_PUT_X_
} // namespace AddLayerNormQuantRegbase
#endif // ADD_LAYER_NORM_QUANT_V2_DYNAMIC_QUANT_REGBASE_FULL_LOAD_H
