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
 * \file fake_quant_affine_cachemask_fp32.h
 * \brief
 */
#ifndef _FAKE_QUANT_AFFINE_CACHEMASK_FP32_H_
#define _FAKE_QUANT_AFFINE_CACHEMASK_FP32_H_
#include "fake_quant_affine_cachemask_base.h"

namespace FakeQuantAffineCachemaskN {
using namespace AscendC;
using namespace std;

template <typename yType, typename ZpType = DTYPE_ZERO_POINT>
class FakeQuantAffineCachemaskFp32 : public FakeQuantAffineCachemaskBase<yType> {
public:
    __aicore__ inline FakeQuantAffineCachemaskFp32() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR scale, GM_ADDR zero_point, GM_ADDR y, GM_ADDR mask,
                                const FakeQuantAffineCachemaskTilingData* tilingData)
    {
        this->BaseMemberDataInit(tilingData);
        if (this->tileNum == 0) {
            return;
        }

        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ yType*>(x) + this->offset, this->blockLength);
        scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ yType*>(scale) + this->scaleOffset, this->circleNum);
        zeroGm.SetGlobalBuffer(reinterpret_cast<__gm__ ZpType*>(zero_point) + this->scaleOffset, this->circleNum);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ yType*>(y) + this->offset, this->blockLength);
        maskGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(mask) + this->offset, this->blockLength);

        // pipe alloc memory to queue, the unit is Bytes
        const uint32_t bitMaskBytes = this->CalcBitMaskBytes(this->tileLength);
        pipe.InitBuffer(inQueueData, BUFFER_NUM, this->tileLength * sizeof(yType));
        pipe.InitBuffer(outQueueOut, BUFFER_NUM, this->tileLength * sizeof(yType));
        pipe.InitBuffer(outQueueMask, BUFFER_NUM, this->tileLength * sizeof(uint8_t));
        pipe.InitBuffer(calcBuf, this->tileLength * sizeof(yType));
        pipe.InitBuffer(calcInt32Buf, this->tileLength * sizeof(int32_t));
        pipe.InitBuffer(calcHf16Buf, this->tileLength * sizeof(half));
        pipe.InitBuffer(oneBuf, this->tileLength * sizeof(yType));
        pipe.InitBuffer(scaleBuf, BYTE_ALIGN);
        pipe.InitBuffer(maskBuf, bitMaskBytes);
        pipe.InitBuffer(maskTmpBuf, bitMaskBytes);
    }

    __aicore__ inline void Process()
    {
        if (this->tileNum == 0) {
            return;
        }
        const uint32_t oneInitLen = (this->tileNum > 1U) ? this->tileLength :
                                                           this->AlignUpMask(this->lastActulTileLength);
        this->InitOneBuffer(oneBuf, oneTensor, oneInitLen);
        this->ZeroInitBitMaskBuffers(maskBuf, maskTmpBuf, this->CalcBitMaskBytes(this->tileLength));
        scaleTensor = scaleBuf.Get<float>();

        for (uint64_t i = 0; i < this->circleNum; i++) {
            scaleValue = static_cast<float>(scaleGm.GetValue(i));
            zpFloat = static_cast<float>(zeroGm.GetValue(i));
            negZeroPoint = -zpFloat;
            if (scaleValue != 0.0f) {
                Duplicate<float>(scaleTensor, scaleValue, BYTE_ALIGN / sizeof(float));
                PipeBarrier<PIPE_V>();
            }

            const uint64_t dataOffset = i * this->calcLength;
            for (uint32_t j = 0; j < this->tileNum; j++) {
                const int64_t calcOffset = static_cast<int64_t>(dataOffset +
                                                                static_cast<uint64_t>(j) * this->tileLength);
                const uint32_t curLen = (j + 1U == this->tileNum) ? this->lastActulTileLength : this->tileLength;
                const uint32_t computeLen = (j + 1U == this->tileNum) ? this->AlignUpMask(curLen) : this->tileLength;
                this->CommonCopyIn(inQueueData, xGm, calcOffset, curLen);
                Compute(curLen, computeLen);
                this->CommonCopyOut(outQueueOut, outQueueMask, yGm, maskGm, calcOffset, curLen);
            }
        }
    }

private:
    __aicore__ inline void Compute(uint32_t actualLen, uint32_t calCount)
    {
        LocalTensor<yType> xLocal = inQueueData.DeQue<yType>();
        LocalTensor<yType> yLocal = outQueueOut.AllocTensor<yType>();
        LocalTensor<uint8_t> maskLocal = outQueueMask.AllocTensor<uint8_t>();

        if (scaleValue == 0.0f) {
            this->FillZeroTensor(yLocal, calCount);
            this->FillZeroBytes(maskLocal, calCount);
            outQueueOut.EnQue<yType>(yLocal);
            outQueueMask.EnQue<uint8_t>(maskLocal);
            inQueueData.FreeTensor(xLocal);
            return;
        }

        this->PadTailElements(xLocal, actualLen, calCount);

        curTemp = calcBuf.Get<yType>();
        curInt32Temp = calcInt32Buf.Get<int32_t>();
        curHf16Temp = calcHf16Buf.Get<half>();
        maskTemp = maskBuf.Get<uint8_t>();
        maskTmpTemp = maskTmpBuf.Get<uint8_t>();

        this->DivByScale(curTemp, xLocal, scaleTensor, calCount);
        if constexpr (IsSameType<ZpType, int32_t>::value) {
            // tmp = round(x / scale) + zero_point
            Cast(curInt32Temp, curTemp, RoundMode::CAST_RINT, calCount);
            PipeBarrier<PIPE_V>();
            Cast(curTemp, curInt32Temp, RoundMode::CAST_NONE, calCount);
            PipeBarrier<PIPE_V>();
            Adds(curTemp, curTemp, static_cast<yType>(zpFloat), calCount);
            PipeBarrier<PIPE_V>();
            Cast(curInt32Temp, curTemp, RoundMode::CAST_RINT, calCount);
        } else {
            // tmp = lrintf(x / scale + zero_point)
            Adds(curTemp, curTemp, static_cast<yType>(zpFloat), calCount);
            PipeBarrier<PIPE_V>();
            Cast(curInt32Temp, curTemp, RoundMode::CAST_RINT, calCount);
            PipeBarrier<PIPE_V>();
            Cast(curTemp, curInt32Temp, RoundMode::CAST_NONE, calCount);
        }
        PipeBarrier<PIPE_V>();

        // maskTemp = (round(curTemp) >= quant_min) & (round(curTemp) <= quant_max) & !isnan(x)
        CompareScalar(maskTemp, curTemp, static_cast<yType>(static_cast<float>(this->quantMin)), CMPMODE::GE, calCount);
        CompareScalar(maskTmpTemp, curTemp, static_cast<yType>(static_cast<float>(this->quantMax)), CMPMODE::LE,
                      calCount);
        PipeBarrier<PIPE_V>();

        this->BitMaskAnd(maskBuf, maskTmpBuf, calCount);

        // NaN is not in range, even though its qval may have been rounded to 0 above.
        // Preserve maskTmpTemp as (xLocal == xLocal) for NaN output clamping below.
        Compare(maskTmpTemp, xLocal, xLocal, CMPMODE::EQ, calCount);
        PipeBarrier<PIPE_V>();
        this->BitMaskAnd(maskBuf, maskTmpBuf, calCount);

        // Reuse yLocal (dead until final Muls) as zero tensor for VSEL_TENSOR_TENSOR_MODE.
        this->FillZeroTensor(yLocal, calCount);
        // curTemp is dead after CompareScalar; reuse it for single Select + fp32 -> fp16 -> uint8.
        this->SelectTensorTensor(curTemp, maskTemp, oneTensor, yLocal, calCount);
        Cast(curHf16Temp, curTemp, RoundMode::CAST_RINT, calCount);
        PipeBarrier<PIPE_V>();
        Cast(maskLocal, curHf16Temp, RoundMode::CAST_NONE, calCount);
        PipeBarrier<PIPE_V>();

        // output = (Mins(Maxs(tmp, quant_min), quant_max) - zero_point) * scale
        Maxs(curInt32Temp, curInt32Temp, static_cast<int32_t>(this->quantMin), calCount);
        PipeBarrier<PIPE_V>();
        Mins(curInt32Temp, curInt32Temp, static_cast<int32_t>(this->quantMax), calCount);
        PipeBarrier<PIPE_V>();
        Cast(curTemp, curInt32Temp, RoundMode::CAST_ROUND, calCount);
        // Reuse yLocal (still dead until final Muls) as quant_min tensor for NaN clamping.
        Duplicate(yLocal, static_cast<yType>(static_cast<float>(this->quantMin)), calCount);
        PipeBarrier<PIPE_V>();
        // PyTorch semantics: NaN is clamped to quant_min instead of being propagated.
        this->SelectTensorTensor(curTemp, maskTmpTemp, curTemp, yLocal, calCount);
        Adds(curTemp, curTemp, static_cast<yType>(negZeroPoint), calCount);
        PipeBarrier<PIPE_V>();
        Muls(yLocal, curTemp, static_cast<yType>(scaleValue), calCount);
        PipeBarrier<PIPE_V>();

        outQueueOut.EnQue<yType>(yLocal);
        outQueueMask.EnQue<uint8_t>(maskLocal);
        inQueueData.FreeTensor(xLocal);
    }

private:
    TPipe pipe;

    float scaleValue = 1.0f;
    float zpFloat = 0.0f;
    float negZeroPoint = 0.0f;

    GlobalTensor<yType> xGm, scaleGm, yGm;
    GlobalTensor<ZpType> zeroGm;
    GlobalTensor<uint8_t> maskGm;

    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueData;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueOut, outQueueMask;
    TBuf<QuePosition::VECCALC> calcBuf, calcInt32Buf, calcHf16Buf, oneBuf, scaleBuf, maskBuf, maskTmpBuf;

    LocalTensor<yType> curTemp, oneTensor;
    LocalTensor<float> scaleTensor;
    LocalTensor<int32_t> curInt32Temp;
    LocalTensor<half> curHf16Temp;
    LocalTensor<uint8_t> maskTemp, maskTmpTemp;
};
} // namespace FakeQuantAffineCachemaskN
#endif // _FAKE_QUANT_AFFINE_CACHEMASK_FP32_H_
