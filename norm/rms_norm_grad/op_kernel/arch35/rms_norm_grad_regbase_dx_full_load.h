/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rms_norm_grad_regbase_dx_full_load.h
 * \brief RmsNormGrad Regbase DX Full Load kernel File
 */

#ifndef RMS_NORM_GRAD_REGBASE_DX_FULL_LOAD_H
#define RMS_NORM_GRAD_REGBASE_DX_FULL_LOAD_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "rms_norm_grad_regbase_common.h"

namespace RmsNormGrad {
using namespace AscendC;
template <typename T_DY, typename T_X, typename T_GAMMA, typename T_DGAMMA>
class RegbaseDxFullLoad {
public:
    __aicore__ inline RegbaseDxFullLoad(TPipe* pipe, const RmsNormGradRegbaseDxTilingData* tilingData)
        : Ppipe_(pipe), tiling_(tilingData)
    {}

    __aicore__ inline void Init(__gm__ uint8_t* dy, __gm__ uint8_t* x, __gm__ uint8_t* rstd, __gm__ uint8_t* gamma,
                                __gm__ uint8_t* dx, __gm__ uint8_t* dgamma)
    {
        uint32_t coreIdx = GetBlockIdx();
        usedCoreNum_ = tiling_->usedCoreNumDx;
        if (coreIdx >= usedCoreNum_) {
            return;
        }
        cols_ = tiling_->cols;
        rows_ = tiling_->rows;
        blockFactor_ = tiling_->blockFactorDx;

        colsAlignBlock_ = IsSameType<T_X, float>::value ? AlignUp(cols_, FLOAT_NUM_BLOCK) :
                                                          AlignUp(cols_, HALF_NUM_BLOCK);
        colsAlign2VL_ = AlignUp(cols_, FLOAT_NUM_2VL);

        ubFactor_ = UB_FACTOR_DX_FULL_LOAD;
        ubFactorD_ = colsAlign2VL_;
        ubFactorN_ = ubFactor_ / ubFactorD_;
        colsFloat_ = static_cast<float>(cols_);
        avgFactor1_ = 1.0f / colsFloat_;

        dyGm_.SetGlobalBuffer((__gm__ T_DY*)dy + coreIdx * blockFactor_ * cols_);
        xGm_.SetGlobalBuffer((__gm__ T_X*)x + coreIdx * blockFactor_ * cols_);
        rstdGm_.SetGlobalBuffer((__gm__ float*)rstd + coreIdx * blockFactor_);
        gammaGm_.SetGlobalBuffer((__gm__ T_GAMMA*)gamma);
        dxGm_.SetGlobalBuffer((__gm__ T_X*)dx + coreIdx * blockFactor_ * cols_);

        Ppipe_->InitBuffer(inQueueDy_, DB_NUM, ubFactor_ * sizeof(float));
        Ppipe_->InitBuffer(inQueueX_, DB_NUM, ubFactor_ * sizeof(float));
        Ppipe_->InitBuffer(inQueueRstd_, DB_NUM, AlignUp(ubFactorN_, V_LENGTH) * sizeof(float));
        Ppipe_->InitBuffer(outQueueDx_, DB_NUM, ubFactor_ * sizeof(float));
        Ppipe_->InitBuffer(gammaBuf_, ubFactor_ * sizeof(float));
        Ppipe_->InitBuffer(reduceBuf_, ubFactorN_ * colsAlign2VL_ * sizeof(float));
        Ppipe_->InitBuffer(tmpSumBuf_, AlignUp(ubFactorN_, V_LENGTH) * sizeof(float));
    }
    __aicore__ inline void Process()
    {
        uint32_t coreIdx = GetBlockIdx();
        if (coreIdx >= usedCoreNum_) {
            return;
        }
        int64_t blockTail = rows_ - (usedCoreNum_ - 1) * blockFactor_;
        int64_t calcRowNum = coreIdx == usedCoreNum_ - 1 ? blockTail : blockFactor_;
        int64_t calcRowNumRemain = calcRowNum;
        for (int64_t rowIdx = 0; rowIdx < calcRowNum; rowIdx += ubFactorN_) {
            int64_t calcRowNumSub = Min(ubFactorN_, calcRowNumRemain);
            SubProcess(rowIdx, calcRowNumSub);
            calcRowNumRemain -= ubFactorN_;
        }
    }

    __aicore__ inline void SubProcess(int64_t rowIdx, int64_t calcRowNumSub)
    {
        if (rowIdx == 0) {
            CopyInGamma();
        }
        CopyInDy(rowIdx, calcRowNumSub);
        LocalTensor<float> dyLocal = inQueueDy_.DeQue<float>();
        CopyInX(rowIdx, calcRowNumSub);
        LocalTensor<float> xLocal = inQueueX_.DeQue<float>();
        CopyInRstdCommon(inQueueRstd_, rstdGm_, rowIdx, calcRowNumSub);
        LocalTensor<float> rstdLocal = inQueueRstd_.DeQue<float>();
        LocalTensor<T_GAMMA> gammaLocal = gammaBuf_.Get<T_GAMMA>();
        LocalTensor<float> tmpSumLocal = tmpSumBuf_.Get<float>();

        LocalTensor<float> reduceLocal = reduceBuf_.Get<float>();
        uint16_t loopRow = calcRowNumSub;

        constexpr uint32_t oneRepeat = V_LENGTH;
        int64_t cols = colsAlignBlock_;
        uint16_t repeatCount = DivCeil(cols_, oneRepeat);
        uint16_t fullRepeat = static_cast<uint16_t>(cols_ / oneRepeat);
        uint32_t tailCols = static_cast<uint32_t>(cols_ - static_cast<int64_t>(fullRepeat) * oneRepeat);
        __ubuf__ T_GAMMA* gammaAddr = (__ubuf__ T_GAMMA*)gammaLocal.GetPhyAddr();
        __ubuf__ T_DY* dyAddr = (__ubuf__ T_DY*)dyLocal.GetPhyAddr();
        __ubuf__ T_X* xAddr = (__ubuf__ T_X*)xLocal.GetPhyAddr();
        __ubuf__ float* rstdAddr = (__ubuf__ float*)rstdLocal.GetPhyAddr();
        __ubuf__ float* reduceAddr = (__ubuf__ float*)reduceLocal.GetPhyAddr();
        if (tailCols == 0) {
            __VEC_SCOPE__
            {
                RegTensor<float> gammaReg, dyReg, xReg, rstdReg, mulReg0, mulReg2, mulReg3;
                MaskReg maskAll = CreateMask<float, MaskPattern::ALL>();
                for (uint16_t r = 0; r < loopRow; r++) {
                    LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + static_cast<uint32_t>(r));
                    for (uint16_t i = 0; i < fullRepeat; i++) {
                        LoadAndCast(gammaReg, gammaAddr, maskAll, i * oneRepeat);
                        LoadAndCast(dyReg, dyAddr, maskAll, r * cols + i * oneRepeat);
                        Mul(mulReg2, dyReg, gammaReg, maskAll);
                        LoadAndCast(xReg, xAddr, maskAll, r * cols + i * oneRepeat);
                        Mul(mulReg0, mulReg2, xReg, maskAll);
                        Mul(mulReg3, mulReg0, rstdReg, maskAll);
                        StoreAlign(reduceAddr + static_cast<uint32_t>(r * colsAlign2VL_ + i * oneRepeat), mulReg3,
                                   maskAll);
                    }
                }
            }
        } else {
            __VEC_SCOPE__
            {
                RegTensor<float> gammaReg, dyReg, xReg, rstdReg, mulReg0, mulReg2, mulReg3;
                MaskReg maskAll = CreateMask<float, MaskPattern::ALL>();
                uint32_t tailSreg = tailCols;
                MaskReg tailMask = UpdateMask<float>(tailSreg);
                uint32_t tailOffset = static_cast<uint32_t>(fullRepeat) * oneRepeat;
                for (uint16_t r = 0; r < loopRow; r++) {
                    LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + static_cast<uint32_t>(r));
                    for (uint16_t i = 0; i < fullRepeat; i++) {
                        LoadAndCast(gammaReg, gammaAddr, maskAll, i * oneRepeat);
                        LoadAndCast(dyReg, dyAddr, maskAll, r * cols + i * oneRepeat);
                        Mul(mulReg2, dyReg, gammaReg, maskAll);
                        LoadAndCast(xReg, xAddr, maskAll, r * cols + i * oneRepeat);
                        Mul(mulReg0, mulReg2, xReg, maskAll);
                        Mul(mulReg3, mulReg0, rstdReg, maskAll);
                        StoreAlign(reduceAddr + static_cast<uint32_t>(r * colsAlign2VL_ + i * oneRepeat), mulReg3,
                                   maskAll);
                    }
                    LoadAndCast(gammaReg, gammaAddr, tailMask, tailOffset);
                    LoadAndCast(dyReg, dyAddr, tailMask, static_cast<uint32_t>(r * cols) + tailOffset);
                    Mul(mulReg2, dyReg, gammaReg, tailMask);
                    LoadAndCast(xReg, xAddr, tailMask, static_cast<uint32_t>(r * cols) + tailOffset);
                    Mul(mulReg0, mulReg2, xReg, tailMask);
                    Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(mulReg3, mulReg0, rstdReg, tailMask);
                    StoreAlign(reduceAddr + static_cast<uint32_t>(r * colsAlign2VL_) + tailOffset, mulReg3, maskAll);
                }
            }
        }

        MultiReduceSum(tmpSumLocal, reduceLocal, calcRowNumSub);

        LocalTensor<float> dxLocal = outQueueDx_.AllocTensor<float>();
        __ubuf__ float* meanAddr = (__ubuf__ float*)tmpSumLocal.GetPhyAddr();
        __ubuf__ T_X* dxAddr = (__ubuf__ T_X*)dxLocal.GetPhyAddr();
        __VEC_SCOPE__
        {
            RegTensor<float> gammaReg, dyReg, xReg, rstdReg, term1Reg, negSumReg, dxReg, mulReg0, mulReg2;
            for (uint16_t r = 0; r < loopRow; r++) {
                uint32_t sreg = cols_;
                int64_t cols = colsAlignBlock_;
                MaskReg maskReg = CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
                LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + static_cast<uint32_t>(r));
                Muls(term1Reg, rstdReg, avgFactor1_, maskReg);
                LoadAlign<float, LoadDist::DIST_BRC_B32>(negSumReg, meanAddr + static_cast<uint32_t>(r));
                Muls(negSumReg, negSumReg, NEG_ONE, maskReg);
                for (uint16_t i = 0; i < repeatCount; i++) {
                    maskReg = UpdateMask<float>(sreg);
                    LoadAndCast(gammaReg, gammaAddr, maskReg, i * oneRepeat);
                    Muls(gammaReg, gammaReg, colsFloat_, maskReg);

                    LoadAndCast(dyReg, dyAddr, maskReg, r * cols + i * oneRepeat);
                    LoadAndCast(xReg, xAddr, maskReg, r * cols + i * oneRepeat);
                    Mul(mulReg0, xReg, rstdReg, maskReg);
                    Mul(mulReg2, mulReg0, negSumReg, maskReg);
                    // Keep (1 / D) outside subtraction via FMA: fma(D * gamma, dy, -(x * rstd) * sum) * ((1 / D) *
                    // rstd).
                    AscendC::Reg::MulAddDst(mulReg2, gammaReg, dyReg, maskReg);
                    Mul(dxReg, mulReg2, term1Reg, maskReg);
                    if constexpr (IsSameType<T_X, float>::value) {
                        StoreAlign(dxAddr + static_cast<uint32_t>(r * cols + i * oneRepeat), dxReg, maskReg);
                    } else {
                        RegTensor<T_X> dxRegB16;
                        Cast<T_X, float, castTraitB322B16>(dxRegB16, dxReg, maskReg);
                        StoreAlign<T_X, StoreDist::DIST_PACK_B32>(
                            dxAddr + static_cast<uint32_t>(r * cols + i * oneRepeat), dxRegB16, maskReg);
                    }
                }
            }
        }
        inQueueDy_.FreeTensor(dyLocal);
        inQueueX_.FreeTensor(xLocal);
        inQueueRstd_.FreeTensor(rstdLocal);
        outQueueDx_.EnQue(dxLocal);
        CopyOutDx(rowIdx, calcRowNumSub);
    }

    __aicore__ inline void CopyInGamma()
    {
        LocalTensor<T_GAMMA> gammaLocal = gammaBuf_.Get<T_GAMMA>();
        DataCopyExtParams copyParams{
            1,                                              // blockCount
            static_cast<uint32_t>(cols_ * sizeof(T_GAMMA)), // blockLen
            0,                                              // srcStride
            0,                                              // dstStride
            0                                               // rsv
        };

        DataCopyPad(gammaLocal, gammaGm_, copyParams, {true, 0, 0, 0});
    }

    __aicore__ inline void CopyInDy(int64_t rowIdx, int64_t calcRow)
    {
        LocalTensor<T_DY> dyLocal = inQueueDy_.AllocTensor<T_DY>();
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(calcRow),              // blockCount
            static_cast<uint32_t>(cols_ * sizeof(T_DY)), // blockLen
            0,                                           // srcStride
            0,                                           // dstStride
            0                                            // rsv
        };

        DataCopyPad(dyLocal, dyGm_[rowIdx * cols_], copyParams, {true, 0, 0, 0});
        inQueueDy_.EnQue(dyLocal);
    }

    __aicore__ inline void CopyInX(int64_t rowIdx, int64_t calcRow)
    {
        LocalTensor<T_X> xLocal = inQueueX_.AllocTensor<T_X>();
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(calcRow),             // blockCount
            static_cast<uint32_t>(cols_ * sizeof(T_X)), // blockLen
            0,                                          // srcStride
            0,                                          // dstStride
            0                                           // rsv
        };

        DataCopyPad(xLocal, xGm_[rowIdx * cols_], copyParams, {true, 0, 0, 0});
        inQueueX_.EnQue(xLocal);
    }

    __aicore__ inline void MultiReduceSum(LocalTensor<float>& dstLocal, LocalTensor<float>& srcLocal, int64_t rows)
    {
        __ubuf__ float* srcAddr = (__ubuf__ float*)srcLocal.GetPhyAddr();
        // Pass 1 zeros inactive lanes within [0, AlignUp(cols_, V_LENGTH)). Because colsAlign2VL_ = AlignUp(cols_, 2 *
        // V_LENGTH), colsTail is strictly 0 or V_LENGTH; when nonzero, maskAll writes the exact disjoint trailing VL up
        // to the colsAlign2VL_ row boundary without out-of-bounds access.
        constexpr uint32_t oneRepeat = V_LENGTH;
        int64_t colsAlignVL = AlignUp(cols_, static_cast<int64_t>(oneRepeat));
        uint32_t colsTail = static_cast<uint32_t>(colsAlign2VL_ - colsAlignVL);
        if (colsTail > 0) {
            __VEC_SCOPE__
            {
                RegTensor<float> srcReg;
                MaskReg maskAll = CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
                Duplicate(srcReg, 0.0f, maskAll);
                for (uint16_t r = 0; r < static_cast<uint16_t>(rows); r++) {
                    StoreAlign(srcAddr + static_cast<uint32_t>(r * colsAlign2VL_ + colsAlignVL), srcReg, maskAll);
                }
            }
        }
        uint32_t srcShape[2] = {uint32_t(rows), uint32_t(colsAlign2VL_)};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(dstLocal, srcLocal, srcShape, false);
    }

    __aicore__ inline void CopyOutDx(int64_t rowIdx, int64_t calcRow)
    {
        LocalTensor<T_X> dxLocal = outQueueDx_.DeQue<T_X>();
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(calcRow),             // blockCount
            static_cast<uint32_t>(cols_ * sizeof(T_X)), // blockLen
            0,                                          // srcStride
            0,                                          // dstStride
            0                                           // rsv
        };
        DataCopyPad(dxGm_[rowIdx * cols_], dxLocal, copyParams);
        outQueueDx_.FreeTensor(dxLocal);
    }

private:
    TPipe* Ppipe_;
    const RmsNormGradRegbaseDxTilingData* tiling_;
    GlobalTensor<T_DY> dyGm_;
    GlobalTensor<T_X> xGm_;
    GlobalTensor<T_GAMMA> gammaGm_;
    GlobalTensor<float> rstdGm_;
    GlobalTensor<T_X> dxGm_;
    TQue<QuePosition::VECIN, DEPTH_TWO> inQueueDy_;
    TQue<QuePosition::VECIN, DEPTH_TWO> inQueueX_;
    TQue<QuePosition::VECIN, DEPTH_TWO> inQueueRstd_;
    TQue<QuePosition::VECOUT, DEPTH_TWO> outQueueDx_;
    TBuf<TPosition::VECCALC> gammaBuf_;
    TBuf<TPosition::VECCALC> reduceBuf_;
    TBuf<TPosition::VECCALC> tmpSumBuf_;

    uint32_t usedCoreNum_;
    int64_t rows_;
    int64_t cols_;
    int64_t colsAlignBlock_;
    int64_t colsAlign2VL_;
    int64_t blockFactor_;
    int64_t ubFactor_;
    int64_t ubFactorN_;
    int64_t ubFactorD_;
    float colsFloat_;
    float avgFactor1_;
};
} // namespace RmsNormGrad
#endif // RMS_NORM_GRAD_REGBASE_DX_FULL_LOAD_H
