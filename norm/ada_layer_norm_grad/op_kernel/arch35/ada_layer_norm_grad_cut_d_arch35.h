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
 * \file ada_layer_norm_grad_cut_d_arch35.h
 * \brief large-col kernels: cutD + batch-split (KernelCutDBS) / cutD + row-split (KernelCutDRow).
 *        Two-pass per row: Pass1 accumulates reduce2/reduce3 scalars and flushes the four
 *        reduction-output chunk contributions; Pass2 recomputes and writes pd_x.
 */
#ifndef ADA_LAYER_NORM_GRAD_CUT_D_ARCH35_H
#define ADA_LAYER_NORM_GRAD_CUT_D_ARCH35_H

#include "ada_layer_norm_grad_common_arch35.h"
#include "ada_layer_norm_grad_determinstic_compute_arch35.h"

namespace AdaLayerNormGrad {
using namespace AscendC;
using namespace AscendC::Reg;

template <typename T, typename U, int TILING_KEY>
class KernelCutD {
public:
    __aicore__ inline KernelCutD() {}

    __aicore__ inline void Init(GM_ADDR dy, GM_ADDR x, GM_ADDR rstd, GM_ADDR mean, GM_ADDR scale, GM_ADDR gamma,
                                GM_ADDR beta, GM_ADDR pd_x, GM_ADDR pd_scale, GM_ADDR pd_shift, GM_ADDR pd_gamma,
                                GM_ADDR pd_beta, const AdaLayerNormGradTilingDataArch35 tiling, GM_ADDR workspace)
    {
        selfTiling = tiling;
        myStartRow = GetBlockIdx() * tiling.blockFormer;
        myRows = myStartRow < tiling.row ? MIN(tiling.row - myStartRow, tiling.blockFormer) : 0;
        isComputedCore = myRows != 0;
        dyGm.SetGlobalBuffer((__gm__ T*)dy);
        xGm.SetGlobalBuffer((__gm__ T*)x);
        rstdGm.SetGlobalBuffer((__gm__ float*)rstd);
        meanGm.SetGlobalBuffer((__gm__ float*)mean);
        pdXGm.SetGlobalBuffer((__gm__ T*)pd_x);
        scaleGm.SetGlobalBuffer((__gm__ T*)scale, static_cast<uint64_t>(tiling.batch) * tiling.col);
        gammaGm.SetGlobalBuffer((__gm__ U*)gamma, tiling.col);
        betaGm.SetGlobalBuffer((__gm__ U*)beta, tiling.col);
        pdScaleGm.SetGlobalBuffer((__gm__ T*)pd_scale, static_cast<uint64_t>(tiling.batch) * tiling.col);
        pdShiftGm.SetGlobalBuffer((__gm__ T*)pd_shift, static_cast<uint64_t>(tiling.batch) * tiling.col);
        pdGammaGm.SetGlobalBuffer((__gm__ U*)pd_gamma, tiling.col);
        pdBetaGm.SetGlobalBuffer((__gm__ U*)pd_beta, tiling.col);

        if (isComputedCore) {
            pipe.InitBuffer(tmpBuf, 32 * sizeof(float));
            InitOutputQueue();
            InitInputQueue();
        }
    }

    __aicore__ inline void Process()
    {
        if (isComputedCore) {
            int64_t dInnerLengthChunk = selfTiling.dInnerLength;
            int64_t dOuterLength = selfTiling.dOuterLength;

            for (int64_t rowIndex = 0; rowIndex < myRows; ++rowIndex) {
                int64_t batch = (myStartRow + rowIndex) / selfTiling.seq;
                LoadRowScalars(myStartRow + rowIndex);
                LocalTensor<float> inputRstd = rstdQue.DeQue<float>();
                LocalTensor<float> inputMean = meanQue.DeQue<float>();

                LocalTensor<float> tmpLocal = tmpBuf.Get<float>();
                tmpLocal.SetValue(0, 0.0f);
                tmpLocal.SetValue(1, 0.0f);
                tmpLocal.SetValue(2, 0.0f);
                tmpLocal.SetValue(3, 0.0f);
                PipeBarrier<PIPE_V>();

                // Pass 1: accumulate reduce2/reduce3 partials and flush the four chunk accumulators
                for (int64_t dOuterUbIndex = 0; dOuterUbIndex < dOuterLength; ++dOuterUbIndex) {
                    int64_t dInOnceUb = (dOuterUbIndex != dOuterLength - 1) ? dInnerLengthChunk :
                                                                              selfTiling.dInnerLengthTail;
                    int64_t offsetUbXY = (myStartRow + rowIndex) * selfTiling.col + dOuterUbIndex * dInnerLengthChunk;
                    int64_t offsetUbGamma = dOuterUbIndex * dInnerLengthChunk;
                    CopyInChunk(offsetUbXY, offsetUbGamma, batch, dInOnceUb);
                    ComputePass1Chunk(offsetUbGamma, dInOnceUb, inputRstd, inputMean);
                }

                // Pass 2: recompute dy_g / y and write pd_x
                for (int64_t dOuterUbIndex = 0; dOuterUbIndex < dOuterLength; ++dOuterUbIndex) {
                    int64_t dInOnceUb = (dOuterUbIndex != dOuterLength - 1) ? dInnerLengthChunk :
                                                                              selfTiling.dInnerLengthTail;
                    int64_t offsetUbXY = (myStartRow + rowIndex) * selfTiling.col + dOuterUbIndex * dInnerLengthChunk;
                    int64_t offsetUbGamma = dOuterUbIndex * dInnerLengthChunk;
                    CopyInChunk(offsetUbXY, offsetUbGamma, batch, dInOnceUb);
                    ComputePass2Chunk(rowIndex, offsetUbXY, dInOnceUb, inputRstd, inputMean);
                }
                rstdQue.FreeTensor(inputRstd);
                meanQue.FreeTensor(inputMean);
            }
        }
        // The row and column passes write disjoint outputs.
        pipe.Reset();
        ColumnPass();
    }

private:
    // A column tile owns all its scale/shift and affine results. Holding both
    // parts of each sum until the final cast avoids atomics and GM partials.
    enum ColumnSlot {
        WEIGHT_SUM,
        WEIGHT_ERROR,
        BIAS_SUM,
        BIAS_ERROR,
        SCALE_SUM,
        SCALE_ERROR,
        SHIFT_SUM,
        SHIFT_ERROR,
        DY_FACTOR,
        AFFINE_FACTOR,
        DY,
        X,
        SCALE,
        WEIGHT,
        BIAS,
        OUTPUT,
        SLOTS
    };

    template <typename V>
    __aicore__ inline LocalTensor<V> ColumnData(ColumnSlot slot)
    {
        return columnBuf.Get<float>()[static_cast<int64_t>(slot) * columnWidth].template ReinterpretCast<V>();
    }

    template <typename V>
    __aicore__ inline void ReadColumn(ColumnSlot slot, GlobalTensor<V> src, int32_t count)
    {
        DataCopyPad(ColumnData<V>(slot), src, DataCopyParams{1, static_cast<uint16_t>(count * sizeof(V)), 0, 0},
                    DataCopyPadParams{false, 0, 0, 0});
    }

    __aicore__ inline void InitFactors(int64_t col, int32_t count)
    {
        LocalTensor<float> factors = ColumnData<float>(DY_FACTOR);
        Duplicate(factors, 1.0f, count);
        PipeBarrier<PIPE_ALL>();
        auto factorAddr = (__ubuf__ float*)factors.GetPhyAddr();
        auto dyAddr = (__ubuf__ T*)ColumnData<T>(DY).GetPhyAddr();
        uint16_t loops = (count + V_LENGTH - 1) / V_LENGTH;
        // A single power of two per column keeps partial products representable.
        // FP16 does not reach the threshold.
        if constexpr (!std::is_same_v<T, half>) {
            for (int64_t row = 0; row < selfTiling.row; ++row) {
                ReadColumn(DY, dyGm[row * selfTiling.col + col], count);
                PipeBarrier<PIPE_ALL>();
                __VEC_SCOPE__
                {
                    for (uint16_t j = 0; j < loops; ++j) {
                        uint32_t remaining = count - j * V_LENGTH;
                        MaskReg mask = UpdateMask<float>(remaining);
                        MaskReg large;
                        RegTensor<float> v, factor, down;
                        uint32_t i = j * V_LENGTH;
                        LoadTensor(v, dyAddr + i, mask);
                        Abs(v, v, mask);
                        CompareScalar<float, CMPMODE::GT>(large, v, 0x1p96f, mask);
                        LoadTensor(factor, factorAddr + i, mask);
                        Duplicate(down, 0x1p-64f, mask);
                        Select(factor, down, factor, large);
                        CopyToTensor(factorAddr + i, factor, mask);
                    }
                }
                PipeBarrier<PIPE_ALL>();
            }
        }
        ReadColumn(WEIGHT, gammaGm[col], count);
        ReadColumn(BIAS, betaGm[col], count);
        PipeBarrier<PIPE_ALL>();
        auto gamma = (__ubuf__ U*)ColumnData<U>(WEIGHT).GetPhyAddr();
        auto beta = (__ubuf__ U*)ColumnData<U>(BIAS).GetPhyAddr();
        auto affineFactor = (__ubuf__ float*)ColumnData<float>(AFFINE_FACTOR).GetPhyAddr();
        __VEC_SCOPE__
        {
            for (uint16_t j = 0; j < loops; ++j) {
                uint32_t remaining = count - j * V_LENGTH;
                MaskReg mask = UpdateMask<float>(remaining), large;
                RegTensor<float> g, b, factor, down;
                uint32_t i = j * V_LENGTH;
                LoadTensor(g, gamma + i, mask);
                LoadTensor(b, beta + i, mask);
                Abs(g, g, mask);
                Abs(b, b, mask);
                Max(g, g, b, mask);
                CompareScalar<float, CMPMODE::GT>(large, g, 0x1p96f, mask);
                Duplicate(factor, 1.0f, mask);
                Duplicate(down, 0x1p-64f, mask);
                Select(factor, down, factor, large);
                CopyToTensor(affineFactor + i, factor, mask);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void AddColumnRow(int64_t row, int64_t col, int32_t count)
    {
        ReadColumn(DY, dyGm[row * selfTiling.col + col], count);
        ReadColumn(X, xGm[row * selfTiling.col + col], count);
        PipeBarrier<PIPE_ALL>();
        float rstd = rstdGm.GetValue(row), mean = meanGm.GetValue(row);
        auto gIn = (__ubuf__ T*)ColumnData<T>(DY).GetPhyAddr();
        auto xIn = (__ubuf__ T*)ColumnData<T>(X).GetPhyAddr();
        auto scaleIn = (__ubuf__ T*)ColumnData<T>(SCALE).GetPhyAddr();
        auto wIn = (__ubuf__ U*)ColumnData<U>(WEIGHT).GetPhyAddr();
        auto bIn = (__ubuf__ U*)ColumnData<U>(BIAS).GetPhyAddr();
        auto state = (__ubuf__ float*)columnBuf.Get<float>().GetPhyAddr();
        uint32_t step = columnWidth;
        uint16_t loops = (count + V_LENGTH - 1) / V_LENGTH;
        __VEC_SCOPE__
        {
            for (uint16_t j = 0; j < loops; ++j) {
                uint32_t remaining = count - j * V_LENGTH;
                MaskReg m = UpdateMask<float>(remaining);
                uint32_t i = j * V_LENGTH;
                RegTensor<float> x, g, w, b, s, inv, mu, factor, y, yl, dw, dwl, db, dbl, ds, dsl;
                LoadTensor(x, xIn + i, m);
                LoadTensor(g, gIn + i, m);
                LoadTensor(w, wIn + i, m);
                LoadTensor(b, bIn + i, m);
                LoadTensor(s, scaleIn + i, m);
                LoadTensor(factor, state + DY_FACTOR * step + i, m);
                Mul(g, g, factor, m);
                LoadTensor(factor, state + AFFINE_FACTOR * step + i, m);
                Mul(w, w, factor, m);
                Mul(b, b, factor, m);
                Duplicate(inv, rstd, m);
                Duplicate(mu, mean, m);
                AffineGradientTerms(dw, dwl, db, dbl, ds, dsl, y, yl, g, x, mu, inv, s, w, b, m);
                AddPair(state + WEIGHT_SUM * step + i, state + WEIGHT_ERROR * step + i, dw, dwl, m);
                AddPair(state + BIAS_SUM * step + i, state + BIAS_ERROR * step + i, db, dbl, m);
                AddPair(state + SCALE_SUM * step + i, state + SCALE_ERROR * step + i, ds, dsl, m);
                AddWithCorrection(state + SHIFT_SUM * step + i, state + SHIFT_ERROR * step + i, g, m);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

    template <typename V>
    __aicore__ inline void WriteColumn(ColumnSlot slot, GlobalTensor<V> dst, int32_t count)
    {
        auto src = (__ubuf__ float*)ColumnData<float>(slot).GetPhyAddr();
        auto dyFactor = (__ubuf__ float*)ColumnData<float>(DY_FACTOR).GetPhyAddr();
        auto abFactor = (__ubuf__ float*)ColumnData<float>(AFFINE_FACTOR).GetPhyAddr();
        LocalTensor<V> temp = ColumnData<V>(OUTPUT);
        auto out = (__ubuf__ V*)temp.GetPhyAddr();
        uint16_t loops = (count + V_LENGTH - 1) / V_LENGTH;
        __VEC_SCOPE__
        {
            for (uint16_t j = 0; j < loops; ++j) {
                uint32_t remaining = count - j * V_LENGTH;
                MaskReg m = UpdateMask<float>(remaining);
                RegTensor<float> v, factor;
                uint32_t i = j * V_LENGTH;
                LoadTensor(v, src + i, m);
                LoadTensor(factor, dyFactor + i, m);
                Div(v, v, factor, m);
                if (slot == SCALE_SUM) {
                    LoadTensor(factor, abFactor + i, m);
                    Div(v, v, factor, m);
                }
                CopyToTensor(out + i, v, m);
            }
        }
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(dst, temp, DataCopyParams{1, static_cast<uint16_t>(count * sizeof(V)), 0, 0});
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void ColumnPass()
    {
        int64_t perCore = (selfTiling.col + GetBlockNum() - 1) / GetBlockNum();
        columnWidth = MIN(1024L, ROUND_UP(perCore, V_LENGTH));
        pipe.InitBuffer(columnBuf, SLOTS * columnWidth * sizeof(float));
        for (int64_t col = GetBlockIdx() * columnWidth; col < selfTiling.col; col += GetBlockNum() * columnWidth) {
            int32_t count = MIN(columnWidth, selfTiling.col - col);
            InitFactors(col, count);
            Duplicate(ColumnData<float>(WEIGHT_SUM), 0.0f, 4 * columnWidth);
            for (int64_t b = 0; b < selfTiling.batch; ++b) {
                Duplicate(ColumnData<float>(SCALE_SUM), 0.0f, 4 * columnWidth);
                ReadColumn(SCALE, scaleGm[b * selfTiling.col + col], count);
                PipeBarrier<PIPE_ALL>();
                for (int64_t t = 0; t < selfTiling.seq; ++t) {
                    AddColumnRow(b * selfTiling.seq + t, col, count);
                }
                WriteColumn(SCALE_SUM, pdScaleGm[b * selfTiling.col + col], count);
                WriteColumn(SHIFT_SUM, pdShiftGm[b * selfTiling.col + col], count);
            }
            WriteColumn(WEIGHT_SUM, pdGammaGm[col], count);
            WriteColumn(BIAS_SUM, pdBetaGm[col], count);
        }
    }

    __aicore__ inline void InitOutputQueue()
    {
        pipe.InitBuffer(pdXQue, BUFFER_NUM, ROUND_UP(selfTiling.dInnerLength, blockNumTdtype) * sizeof(T));
    }

    __aicore__ inline void InitInputQueue()
    {
        pipe.InitBuffer(dyQue, BUFFER_NUM, ROUND_UP(selfTiling.dInnerLength, blockNumTdtype) * sizeof(T));
        pipe.InitBuffer(xQue, BUFFER_NUM, ROUND_UP(selfTiling.dInnerLength, blockNumTdtype) * sizeof(T));
        pipe.InitBuffer(scaleQue, BUFFER_NUM, ROUND_UP(selfTiling.dInnerLength, blockNumTdtype) * sizeof(T));
        pipe.InitBuffer(gammaQue, BUFFER_NUM, ROUND_UP(selfTiling.dInnerLength, blockNumUdtype) * sizeof(U));
        pipe.InitBuffer(rstdQue, BUFFER_NUM, roundUp1Dtype * sizeof(float));
        pipe.InitBuffer(meanQue, BUFFER_NUM, roundUp1Dtype * sizeof(float));
    }

    __aicore__ inline void LoadRowScalars(const int64_t rowIndex)
    {
        LocalTensor<float> rstdLocal = rstdQue.AllocTensor<float>();
        LocalTensor<float> meanLocal = meanQue.AllocTensor<float>();
        DataCopyPad(rstdLocal, rstdGm[rowIndex], DataCopyParams{1, (uint16_t)sizeof(float), 0, 0},
                    DataCopyPadParams{true, 0, (uint8_t)(roundUp1Dtype - 1), 0});
        DataCopyPad(meanLocal, meanGm[rowIndex], DataCopyParams{1, (uint16_t)sizeof(float), 0, 0},
                    DataCopyPadParams{true, 0, (uint8_t)(roundUp1Dtype - 1), 0});
        rstdQue.EnQue(rstdLocal);
        meanQue.EnQue(meanLocal);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void CopyInChunk(const int64_t offsetUbXY, const int64_t offsetUbGamma, const int64_t batch,
                                       const int64_t dInOnceUb)
    {
        LocalTensor<T> dyLocal = dyQue.AllocTensor<T>();
        LocalTensor<T> xLocal = xQue.AllocTensor<T>();
        LocalTensor<T> scaleLocal = scaleQue.AllocTensor<T>();
        LocalTensor<U> gammaLocal = gammaQue.AllocTensor<U>();
        DataCopyParams copyParams{1, (uint16_t)(dInOnceUb * sizeof(T)), 0, 0};
        uint8_t padRight = ROUND_UP(dInOnceUb, blockNumTdtype) - dInOnceUb;
        DataCopyPadParams padParams{true, 0, padRight, 0};
        // gamma/beta carry dtype U, not the dy dtype T: using the T block length/alignment truncates the
        // load (e.g. fp32 gamma under b16 dy) and can push rightPadding past a full 32B block (MTE2 fault).
        DataCopyParams copyParamsU{1, (uint16_t)(dInOnceUb * sizeof(U)), 0, 0};
        uint8_t padRightU = ROUND_UP(dInOnceUb, blockNumUdtype) - dInOnceUb;
        DataCopyPadParams padParamsU{true, 0, padRightU, 0};
        DataCopyPad(dyLocal, dyGm[offsetUbXY], copyParams, padParams);
        DataCopyPad(xLocal, xGm[offsetUbXY], copyParams, padParams);
        DataCopyPad(scaleLocal, scaleGm[batch * selfTiling.col + offsetUbGamma], copyParams, padParams);
        DataCopyPad(gammaLocal, gammaGm[offsetUbGamma], copyParamsU, padParamsU);
        dyQue.EnQue(dyLocal);
        xQue.EnQue(xLocal);
        scaleQue.EnQue(scaleLocal);
        gammaQue.EnQue(gammaLocal);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void ComputePass1Chunk(const int64_t offsetUbGamma, const int64_t dInOnceUb,
                                             const LocalTensor<float>& inputRstd, const LocalTensor<float>& inputMean)
    {
        LocalTensor<T> inputDy = dyQue.DeQue<T>();
        LocalTensor<T> inputX = xQue.DeQue<T>();
        LocalTensor<T> inputScale = scaleQue.DeQue<T>();
        LocalTensor<U> inputGamma = gammaQue.DeQue<U>();

        __ubuf__ T* dyTAddr = (__ubuf__ T*)inputDy.GetPhyAddr();
        __ubuf__ T* xTAddr = (__ubuf__ T*)inputX.GetPhyAddr();
        __ubuf__ T* scaleTAddr = (__ubuf__ T*)inputScale.GetPhyAddr();
        __ubuf__ U* gammaTAddr = (__ubuf__ U*)inputGamma.GetPhyAddr();
        __ubuf__ float* rstdAddr = (__ubuf__ float*)inputRstd.GetPhyAddr();
        __ubuf__ float* meanAddr = (__ubuf__ float*)inputMean.GetPhyAddr();

        LocalTensor<float> tmpLocal = tmpBuf.Get<float>();

        auto tmpAddr = (__ubuf__ float*)tmpLocal.GetPhyAddr();
        uint16_t colLoopTimes = static_cast<uint16_t>((dInOnceUb + V_LENGTH - 1) / V_LENGTH);

        __VEC_SCOPE__
        {
            RegTensor<float> meanReg;
            RegTensor<float> rstdReg;
            RegTensor<float> dy;
            RegTensor<float> x;
            RegTensor<float> gamma;
            RegTensor<float> beta;
            RegTensor<float> scale;
            RegTensor<float> scaleP1;
            RegTensor<float> dyScaleP1;
            RegTensor<float> xCentered;
            RegTensor<float> y;
            RegTensor<float> dyGY;
            RegTensor<float> yGamma;
            RegTensor<float> yGammaBeta;
            RegTensor<float> dyYGB;
            RegTensor<float> dyG;

            MaskReg pregLoop;
            MaskReg full = CreateMask<float, MaskPattern::ALL>();
            RegTensor<float> zero, sumV, sumVl, sumVY, sumVYl;
            Duplicate(zero, 0.0f, full);
            Duplicate(sumV, 0.0f, full);
            Duplicate(sumVl, 0.0f, full);
            Duplicate(sumVY, 0.0f, full);
            Duplicate(sumVYl, 0.0f, full);
            DataCopy<float, LoadDist::DIST_BRC_B32>(meanReg, meanAddr);
            DataCopy<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr);

            for (uint16_t j = 0; j < colLoopTimes; ++j) {
                uint32_t remainElem = dInOnceUb - j * V_LENGTH;
                pregLoop = UpdateMask<float>(remainElem);
                uint32_t chunkBase = j * V_LENGTH;

                LoadTensor(dy, dyTAddr + chunkBase, pregLoop);
                LoadTensor(x, xTAddr + chunkBase, pregLoop);
                LoadTensor(gamma, gammaTAddr + chunkBase, pregLoop);
                LoadTensor(scale, scaleTAddr + chunkBase, pregLoop);

                RegTensor<float> yl, bl, one, negMean;
                Duplicate(one, 1.0f, pregLoop);
                Muls(negMean, meanReg, -1.0f, pregLoop);
                SumTimes(y, yl, x, negMean, rstdReg, pregLoop);
                SumTimes(dyScaleP1, bl, one, scale, dy, pregLoop);
                RegTensor<float> vl, vy, vyl;
                PairTimes(dyG, vl, dyScaleP1, bl, gamma, zero, pregLoop);
                PairTimes(vy, vyl, dyG, vl, y, yl, pregLoop);
                AccumulateColumn(sumV, sumVl, dyG, vl, pregLoop, full);
                AccumulateColumn(sumVY, sumVYl, vy, vyl, pregLoop, full);
            }
            FinishColumn(sumV, sumVl, tmpAddr + 8, full);
            FinishColumn(sumVY, sumVYl, tmpAddr + 10, full);
        }
        PipeBarrier<PIPE_V>();
        PipeBarrier<PIPE_ALL>();
        AddChunkSum(tmpLocal, 0, tmpLocal.GetValue(8), tmpLocal.GetValue(9));
        AddChunkSum(tmpLocal, 1, tmpLocal.GetValue(10), tmpLocal.GetValue(11));

        dyQue.FreeTensor(inputDy);
        xQue.FreeTensor(inputX);
        scaleQue.FreeTensor(inputScale);
        gammaQue.FreeTensor(inputGamma);
    }

    __aicore__ inline void AddChunkSum(LocalTensor<float> state, int32_t slot, float h, float l)
    {
        float a = state.GetValue(slot);
        float sum = a + h;
        float back = sum - a;
        float error = ((a - (sum - back)) + (h - back)) + state.GetValue(slot + 2) + l;
        error = __builtin_isfinite(error) ? error : 0.0f;
        float total = sum + error;
        float low = error - (total - sum);
        state.SetValue(slot, total);
        state.SetValue(slot + 2, __builtin_isfinite(low) ? low : 0.0f);
    }

    __aicore__ inline void ComputePass2Chunk(const int64_t rowIndex, const int64_t offsetUbXY, const int64_t dInOnceUb,
                                             const LocalTensor<float>& inputRstd, const LocalTensor<float>& inputMean)
    {
        LocalTensor<T> inputDy = dyQue.DeQue<T>();
        LocalTensor<T> inputX = xQue.DeQue<T>();
        LocalTensor<T> inputScale = scaleQue.DeQue<T>();
        LocalTensor<U> inputGamma = gammaQue.DeQue<U>();

        __ubuf__ T* dyTAddr = (__ubuf__ T*)inputDy.GetPhyAddr();
        __ubuf__ T* xTAddr = (__ubuf__ T*)inputX.GetPhyAddr();
        __ubuf__ T* scaleTAddr = (__ubuf__ T*)inputScale.GetPhyAddr();
        __ubuf__ U* gammaTAddr = (__ubuf__ U*)inputGamma.GetPhyAddr();
        __ubuf__ float* rstdAddr = (__ubuf__ float*)inputRstd.GetPhyAddr();
        __ubuf__ float* meanAddr = (__ubuf__ float*)inputMean.GetPhyAddr();

        LocalTensor<float> tmpLocal = tmpBuf.Get<float>();
        float sum2 = tmpLocal.GetValue(0);
        float sum3 = tmpLocal.GetValue(1);
        float low2 = tmpLocal.GetValue(2);
        float low3 = tmpLocal.GetValue(3);

        LocalTensor<T> outputPdX = pdXQue.AllocTensor<T>();
        __ubuf__ T* pdXTAddr = (__ubuf__ T*)outputPdX.GetPhyAddr();

        uint16_t colLoopTimes = static_cast<uint16_t>((dInOnceUb + V_LENGTH - 1) / V_LENGTH);

        float denom = static_cast<float>(selfTiling.col);
        float denomLo = static_cast<float>(selfTiling.col - static_cast<int64_t>(denom));
        __VEC_SCOPE__
        {
            RegTensor<float> meanReg;
            RegTensor<float> rstdReg;
            RegTensor<float> reduce2Reg, reduce2Lo, reduce3Lo;
            RegTensor<float> reduce3Reg;
            RegTensor<float> dy;
            RegTensor<float> x;
            RegTensor<float> gamma;
            RegTensor<float> scale;
            RegTensor<float> scaleP1;
            RegTensor<float> dyG;
            RegTensor<float> xCentered;
            RegTensor<float> y;
            RegTensor<float> pdX;
            RegTensor<float> tmp;

            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregLoop;
            DataCopy<float, LoadDist::DIST_BRC_B32>(meanReg, meanAddr);
            DataCopy<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr);
            DividePair(reduce2Reg, reduce2Lo, sum2, low2, denom, denomLo, pregFull);
            DividePair(reduce3Reg, reduce3Lo, sum3, low3, denom, denomLo, pregFull);

            for (uint16_t j = 0; j < colLoopTimes; ++j) {
                uint32_t remainElem = dInOnceUb - j * V_LENGTH;
                pregLoop = UpdateMask<float>(remainElem);
                uint32_t chunkBase = j * V_LENGTH;

                LoadTensor(dy, dyTAddr + chunkBase, pregLoop);
                LoadTensor(x, xTAddr + chunkBase, pregLoop);
                LoadTensor(gamma, gammaTAddr + chunkBase, pregLoop);
                LoadTensor(scale, scaleTAddr + chunkBase, pregLoop);

                InputGradient(pdX, dy, x, gamma, scale, meanReg, rstdReg, reduce2Reg, reduce2Lo, reduce3Reg, reduce3Lo,
                              pregLoop);
                CopyToTensor(pdXTAddr + chunkBase, pdX, pregLoop);
            }
        }
        PipeBarrier<PIPE_V>();

        dyQue.FreeTensor(inputDy);
        xQue.FreeTensor(inputX);
        scaleQue.FreeTensor(inputScale);
        gammaQue.FreeTensor(inputGamma);
        pdXQue.EnQue(outputPdX);
        CopyOutPdX(rowIndex, offsetUbXY, dInOnceUb);
    }

    __aicore__ inline void CopyOutPdX(const int64_t rowIndex, const int64_t offsetUbXY, const int64_t dInOnceUb)
    {
        LocalTensor<T> outputPdX = pdXQue.DeQue<T>();
        DataCopyPad(pdXGm[offsetUbXY], outputPdX, DataCopyParams{1, (uint16_t)(dInOnceUb * sizeof(T)), 0, 0});
        PipeBarrier<PIPE_ALL>();
        pdXQue.FreeTensor(outputPdX);
    }

private:
    TPipe pipe;
    AdaLayerNormGradTilingDataArch35 selfTiling;
    TQue<QuePosition::VECIN, BUFFER_NUM> dyQue;
    TQue<QuePosition::VECIN, BUFFER_NUM> xQue;
    TQue<QuePosition::VECIN, BUFFER_NUM> scaleQue;
    TQue<QuePosition::VECIN, BUFFER_NUM> gammaQue;
    TQue<QuePosition::VECIN, BUFFER_NUM> rstdQue;
    TQue<QuePosition::VECIN, BUFFER_NUM> meanQue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> pdXQue;
    TBuf<TPosition::VECCALC> tmpBuf;
    TBuf<TPosition::VECCALC> columnBuf;
    int64_t columnWidth = 0;

    GlobalTensor<T> dyGm;
    GlobalTensor<T> xGm;
    GlobalTensor<float> rstdGm;
    GlobalTensor<float> meanGm;
    GlobalTensor<T> scaleGm;
    GlobalTensor<U> gammaGm;
    GlobalTensor<U> betaGm;
    GlobalTensor<T> pdXGm;
    GlobalTensor<T> pdScaleGm;
    GlobalTensor<T> pdShiftGm;
    GlobalTensor<U> pdGammaGm;
    GlobalTensor<U> pdBetaGm;
    uint32_t roundUp1Dtype = BLOCK_ALIGN_B / sizeof(float);
    uint32_t blockNumTdtype = BLOCK_ALIGN_B / sizeof(T);
    uint32_t blockNumUdtype = BLOCK_ALIGN_B / sizeof(U);
    int64_t myRows = 0;
    int64_t myStartRow = 0;
    bool isComputedCore = false;
};

} // namespace AdaLayerNormGrad

#endif // ADA_LAYER_NORM_GRAD_CUT_D_ARCH35_H
