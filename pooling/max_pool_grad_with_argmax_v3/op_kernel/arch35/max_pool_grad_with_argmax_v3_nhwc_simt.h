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
 * \file max_pool_grad_with_argmax_v3_nhwc_simt.h
 * \brief max_pool_grad_with_argmax_v3 NHWC implied by simt
 */

#ifndef MAX_POOL_GRAD_WITH_ARGMAX_V3_NHWC_SIMT_H
#define MAX_POOL_GRAD_WITH_ARGMAX_V3_NHWC_SIMT_H

#include "max_pool_grad_with_argmax_v3_simt_common.h"

constexpr size_t NHWC_PARAM_NUM = 10;

template <typename VALUE_T, typename INDICES_T, typename FORMAT_TYPE, typename DIV_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(SimtProc::THREAD_DIM) inline void MaxPoolGradWithArgmaxNhwc(
    __ubuf__ const DIV_T* SimtParam, const __gm__ VALUE_T* bottomData, FORMAT_TYPE count, FORMAT_TYPE hDim,
    FORMAT_TYPE wDim, FORMAT_TYPE hOutDim, FORMAT_TYPE wOutDim, FORMAT_TYPE kernelH, FORMAT_TYPE kernelW,
    FORMAT_TYPE padH, FORMAT_TYPE padW, FORMAT_TYPE dilationH, FORMAT_TYPE dilationW, FORMAT_TYPE cDim,
    __gm__ VALUE_T* topData, __gm__ INDICES_T* topMask);

template <typename VALUE_T, typename INDICES_T, typename FORMAT_TYPE, typename DIV_T>
class MaxPoolGradWithArgmaxV3NhwcSimt {
public:
    __aicore__ inline MaxPoolGradWithArgmaxV3NhwcSimt(
        TPipe* pipe,
        const MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxSimtTilingCommonData* __restrict tilingData)
        : pipe_(pipe), tilingData_(tilingData)
    {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR grad, GM_ADDR argmax, GM_ADDR y)
    {
        x_.SetGlobalBuffer((__gm__ VALUE_T*)(x));
        grad_.SetGlobalBuffer((__gm__ VALUE_T*)(grad));
        argmax_.SetGlobalBuffer((__gm__ INDICES_T*)(argmax));
        y_.SetGlobalBuffer((__gm__ VALUE_T*)(y));
        pipe_->InitBuffer(paramBuf_, NHWC_PARAM_NUM * sizeof(DIV_T));
    }

    __aicore__ inline void Process();

private:
    TPipe* pipe_;
    AscendC::GlobalTensor<VALUE_T> x_;
    AscendC::GlobalTensor<VALUE_T> grad_;
    AscendC::GlobalTensor<INDICES_T> argmax_;
    AscendC::GlobalTensor<VALUE_T> y_;
    const MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxSimtTilingCommonData* tilingData_;
    TBuf<TPosition::VECCALC> paramBuf_;
};

template <typename VALUE_T, typename INDICES_T, typename FORMAT_TYPE, typename DIV_T>
__aicore__ inline void MaxPoolGradWithArgmaxV3NhwcSimt<VALUE_T, INDICES_T, FORMAT_TYPE, DIV_T>::Process()
{
    LocalTensor<DIV_T> SimtParam = paramBuf_.Get<DIV_T>();
    const FORMAT_TYPE count = tilingData_->hInDim * tilingData_->wInDim * tilingData_->nDim * tilingData_->cDim;
    DIV_T hW = tilingData_->hInDim * tilingData_->wInDim;
    DIV_T magicHW = 0, shiftHW = 0, magicW = 0, shiftW = 0;
    DIV_T magicStrideH = 0, shiftStrideH = 0, magicStrideW = 0, shiftStrideW = 0;
    GetUintDivMagicAndShift<DIV_T>(magicHW, shiftHW, hW);
    GetUintDivMagicAndShift<DIV_T>(magicW, shiftW, tilingData_->wInDim);
    GetUintDivMagicAndShift<DIV_T>(magicStrideH, shiftStrideH, tilingData_->stridesH);
    GetUintDivMagicAndShift<DIV_T>(magicStrideW, shiftStrideW, tilingData_->stridesW);
    SimtParam.SetValue(0, magicHW);
    SimtParam.SetValue(1, shiftHW);
    SimtParam.SetValue(2, magicW);
    SimtParam.SetValue(3, shiftW);
    SimtParam.SetValue(4, magicStrideH);
    SimtParam.SetValue(5, shiftStrideH);
    SimtParam.SetValue(6, magicStrideW);
    SimtParam.SetValue(7, shiftStrideW);
    DIV_T magicC = 0, shiftC = 0;
    GetUintDivMagicAndShift<DIV_T>(magicC, shiftC, tilingData_->cDim);
    SimtParam.SetValue(8, magicC);
    SimtParam.SetValue(9, shiftC);
    DataSyncBarrier<MemDsbT::UB>();
    auto gradData = (__gm__ VALUE_T*)grad_.GetPhyAddr();
    auto outputData = (__gm__ VALUE_T*)y_.GetPhyAddr();
    auto indicesData = (__gm__ INDICES_T*)argmax_.GetPhyAddr();
    constexpr uint32_t smallThreadDim = 128;
    const uint32_t threadDim = static_cast<uint64_t>(count) < static_cast<uint64_t>(GetBlockNum()) * smallThreadDim ?
                                   smallThreadDim :
                                   SimtProc::THREAD_DIM;
    asc_vf_call<MaxPoolGradWithArgmaxNhwc<VALUE_T, INDICES_T, FORMAT_TYPE, DIV_T>>(
        dim3(threadDim), (__ubuf__ const DIV_T*)SimtParam.GetPhyAddr(), gradData, count,
        static_cast<FORMAT_TYPE>(tilingData_->hInDim), static_cast<FORMAT_TYPE>(tilingData_->wInDim),
        static_cast<FORMAT_TYPE>(tilingData_->hOutDim), static_cast<FORMAT_TYPE>(tilingData_->wOutDim),
        static_cast<FORMAT_TYPE>(tilingData_->kSizeH), static_cast<FORMAT_TYPE>(tilingData_->kSizeW),
        static_cast<FORMAT_TYPE>(tilingData_->padH), static_cast<FORMAT_TYPE>(tilingData_->padW),
        static_cast<FORMAT_TYPE>(tilingData_->dilationH), static_cast<FORMAT_TYPE>(tilingData_->dilationW),
        static_cast<FORMAT_TYPE>(tilingData_->cDim), outputData, indicesData);
}

template <typename VALUE_T, typename INDICES_T, typename FORMAT_TYPE, typename DIV_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(SimtProc::THREAD_DIM) inline void MaxPoolGradWithArgmaxNhwc(
    __ubuf__ const DIV_T* SimtParam, const __gm__ VALUE_T* bottomData, FORMAT_TYPE count, FORMAT_TYPE hDim,
    FORMAT_TYPE wDim, FORMAT_TYPE hOutDim, FORMAT_TYPE wOutDim, FORMAT_TYPE kernelH, FORMAT_TYPE kernelW,
    FORMAT_TYPE padH, FORMAT_TYPE padW, FORMAT_TYPE dilationH, FORMAT_TYPE dilationW, FORMAT_TYPE cDim,
    __gm__ VALUE_T* topData, __gm__ INDICES_T* topMask)
{
    const DIV_T magicHW = SimtParam[0];
    const DIV_T shiftHW = SimtParam[1];
    const DIV_T magicW = SimtParam[2];
    const DIV_T shiftW = SimtParam[3];
    const DIV_T magicStrideH = SimtParam[4];
    const DIV_T shiftStrideH = SimtParam[5];
    const DIV_T magicStrideW = SimtParam[6];
    const DIV_T shiftStrideW = SimtParam[7];
    const DIV_T magicC = SimtParam[8];
    const DIV_T shiftC = SimtParam[9];

    // One thread owns each output element: no atomics or window-sized UB allocation.
    for (DIV_T index = blockIdx.x * blockDim.x + threadIdx.x; index < static_cast<DIV_T>(count);
         index += gridDim.x * blockDim.x) {
        const DIV_T spatial = Simt::UintDiv<DIV_T>(index, magicC, shiftC);
        const DIV_T c = index - spatial * cDim;
        const DIV_T n = Simt::UintDiv<DIV_T>(spatial, magicHW, shiftHW);
        const DIV_T hw = spatial - n * hDim * wDim;
        const DIV_T h = Simt::UintDiv<DIV_T>(hw, magicW, shiftW);
        const DIV_T w = hw - h * wDim;
        const FORMAT_TYPE phStart = SimtProc::PStart<FORMAT_TYPE, DIV_T>(h, padH, kernelH, dilationH, magicStrideH,
                                                                         shiftStrideH);
        const FORMAT_TYPE phEnd = SimtProc::PEnd<FORMAT_TYPE, DIV_T>(h, padH, hOutDim, magicStrideH, shiftStrideH);
        const FORMAT_TYPE pwStart = SimtProc::PStart<FORMAT_TYPE, DIV_T>(w, padW, kernelW, dilationW, magicStrideW,
                                                                         shiftStrideW);
        const FORMAT_TYPE pwEnd = SimtProc::PEnd<FORMAT_TYPE, DIV_T>(w, padW, wOutDim, magicStrideW, shiftStrideW);
        float gradient = 0.0f;
        for (FORMAT_TYPE ph = phStart; ph < phEnd; ++ph) {
            for (FORMAT_TYPE pw = pwStart; pw < pwEnd; ++pw) {
                const DIV_T gradIndex = ((n * hOutDim + ph) * wOutDim + pw) * cDim + c;
                // V3 argmax stores h * W + w for both layouts (no channel or batch offset).
                if (topMask[gradIndex] == hw) {
                    gradient += static_cast<float>(bottomData[gradIndex]);
                }
            }
        }
        topData[index] = static_cast<VALUE_T>(gradient);
    }
}

#endif // MAX_POOL_GRAD_WITH_ARGMAX_V3_NHWC_SIMT_H
