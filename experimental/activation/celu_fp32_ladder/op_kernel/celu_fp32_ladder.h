/**
 * Copyright (c) 2026 sohnkee and dhltat.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file celu_fp32_ladder.h
 * \brief CeluFp32Ladder kernel implementation.
 */

#ifndef CELUFP32LADDER_H
#define CELUFP32LADDER_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "celu_fp32_ladder_tiling_data.h"
#include "celu_fp32_ladder_tiling_key.h"

namespace NsCeluFp32Ladder {

using namespace AscendC;

constexpr int32_t SINGLE_BUFFER_NUM = 1;
constexpr int32_t DOUBLE_BUFFER_NUM = 2;
constexpr int32_t NON_PIPELINE_DOUBLE_TQUE_DEPTH = 2;
constexpr int32_t PIPELINE_DOUBLE_TQUE_DEPTH = 2;
constexpr int64_t PIPELINE_MIN_FULL_TILES = 3;

template <typename T, int32_t QUEUE_BUFFER_NUM = DOUBLE_BUFFER_NUM, bool BALANCED_TILE = false,
          bool PIPELINE_CAPABLE = false, int32_t QUEUE_DEPTH = QUEUE_BUFFER_NUM>
class CeluFp32Ladder {
public:
    __aicore__ inline CeluFp32Ladder(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const CeluFp32LadderTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyInAligned(int64_t offset, int64_t currentNum);
    __aicore__ inline void CopyIn(int64_t offset, int64_t currentNum);
    __aicore__ inline void CopyOutAligned(int64_t offset, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t offset, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void ComputeStable(LocalTensor<T> x, LocalTensor<T> y, uint32_t count)
    {
        // Split at z = -1/16. Near zero, evaluate x * (expm1(z) / z) without subtracting 1.
        constexpr T split = -0.0625F;
        constexpr T expSplit = 0.9394130628134758F; // exp(-1/16)
        LocalTensor<T> z = ratioBuffer_.Get<T>();
        // Keep both factors normal even if 1 / alpha alone would be subnormal.
        const T scale = alphaValue_ > 0x1p126F ? 4.0F : 1.0F;
        const T reciprocal = scale / alphaValue_;
        Mins(z, x, static_cast<T>(0), count);
        if (scale != 1.0F) {
            Muls(z, z, static_cast<T>(0.25F), count);
        }
        Muls(z, z, reciprocal, count);
        Maxs(z, z, split, count);

        // Horner polynomial through z^4. At z=0 the factor is exactly 1, including x >= 0.
        Muls(y, z, static_cast<T>(1.0F / 120.0F), count);
        Adds(y, y, static_cast<T>(1.0F / 24.0F), count);
        Mul(y, y, z, count);
        Adds(y, y, static_cast<T>(1.0F / 6.0F), count);
        Mul(y, y, z, count);
        Adds(y, y, static_cast<T>(0.5F), count);
        Mul(y, y, z, count);
        Adds(y, y, static_cast<T>(1.0F), count);
        Maxs(z, x, split * alphaValue_, count);
        Mul(y, y, z, count);

        // Below the split, add alpha * (exp(x / alpha) - exp(split)) to the boundary value.
        Mins(x, x, static_cast<T>(0), count);
        if (scale != 1.0F) {
            Muls(x, x, static_cast<T>(0.25F), count);
        }
        Muls(x, x, reciprocal, count);
        Exp(x, x, count);
        Mins(x, x, expSplit, count);
        Adds(x, x, -expSplit, count);
        Muls(x, x, alphaValue_, count);
        Add(y, y, x, count);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, QUEUE_DEPTH> inputQueueX;
    TQue<QuePosition::VECOUT, QUEUE_DEPTH> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockStart_;
    int64_t blockLength_;
    int64_t ubLength_;
    T alphaValue_;
    TBuf<QuePosition::VECCALC> ratioBuffer_;
    bool enablePipeline_;
};

template <typename T, int32_t QUEUE_BUFFER_NUM, bool BALANCED_TILE, bool PIPELINE_CAPABLE, int32_t QUEUE_DEPTH>
__aicore__ inline void CeluFp32Ladder<T, QUEUE_BUFFER_NUM, BALANCED_TILE, PIPELINE_CAPABLE, QUEUE_DEPTH>::Init(
    GM_ADDR x, GM_ADDR y, const CeluFp32LadderTilingData* tilingData)
{
    inputGMX.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    outputGMY.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));

    const int64_t totalNum = tilingData->totalNum;
    ubLength_ = tilingData->ubFactor;
    blockLength_ = 0;
    alphaValue_ = static_cast<T>(tilingData->alpha);
    enablePipeline_ = PIPELINE_CAPABLE && ((tilingData->reserved & CELUFP32LADDER_RESERVED_PIPELINE_FLAG) != 0);

    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    if constexpr (BALANCED_TILE) {
        const int64_t baseTileNum = tilingData->baseTileNum;
        const int64_t extraTileNum = tilingData->extraTileNum;
        const int64_t currentTileNum = baseTileNum + (blockIdx < extraTileNum ? 1 : 0);
        const int64_t tileStart = blockIdx * baseTileNum + (blockIdx < extraTileNum ? blockIdx : extraTileNum);
        blockStart_ = tileStart * ubLength_;
        blockLength_ = currentTileNum * ubLength_;
        if (blockStart_ >= totalNum) {
            blockLength_ = 0;
        }
    } else {
        const int64_t blockFactor = tilingData->blockFactor;
        blockStart_ = blockIdx * blockFactor;
        if (blockStart_ < totalNum) {
            const int64_t remain = totalNum - blockStart_;
            blockLength_ = remain < blockFactor ? remain : blockFactor;
        }
    }

    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }
    pipe.InitBuffer(inputQueueX, QUEUE_BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueueY, QUEUE_BUFFER_NUM, ubLength_ * sizeof(T));
    pipe.InitBuffer(ratioBuffer_, ubLength_ * sizeof(T));
}

template <typename T, int32_t QUEUE_BUFFER_NUM, bool BALANCED_TILE, bool PIPELINE_CAPABLE, int32_t QUEUE_DEPTH>
__aicore__ inline void CeluFp32Ladder<T, QUEUE_BUFFER_NUM, BALANCED_TILE, PIPELINE_CAPABLE, QUEUE_DEPTH>::CopyInAligned(
    int64_t offset, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.template AllocTensor<T>();
    DataCopy(xLocal, inputGMX[offset], static_cast<uint32_t>(currentNum));
    inputQueueX.template EnQue<T>(xLocal);
}

template <typename T, int32_t QUEUE_BUFFER_NUM, bool BALANCED_TILE, bool PIPELINE_CAPABLE, int32_t QUEUE_DEPTH>
__aicore__ inline void CeluFp32Ladder<T, QUEUE_BUFFER_NUM, BALANCED_TILE, PIPELINE_CAPABLE, QUEUE_DEPTH>::CopyIn(
    int64_t offset, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.template AllocTensor<T>();
    const uint32_t count = static_cast<uint32_t>(currentNum);
    constexpr int64_t blockElems = 32 / sizeof(T);
    if (offset % blockElems == 0 && currentNum % blockElems == 0) {
        DataCopy(xLocal, inputGMX[offset], count);
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};
        DataCopyPad(xLocal, inputGMX[offset], copyParams, padParams);
    }
    inputQueueX.template EnQue<T>(xLocal);
}

template <typename T, int32_t QUEUE_BUFFER_NUM, bool BALANCED_TILE, bool PIPELINE_CAPABLE, int32_t QUEUE_DEPTH>
__aicore__ inline void CeluFp32Ladder<T, QUEUE_BUFFER_NUM, BALANCED_TILE, PIPELINE_CAPABLE, QUEUE_DEPTH>::Compute(
    int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueueX.template DeQue<T>();
    LocalTensor<T> yLocal = outputQueueY.template AllocTensor<T>();

    const uint32_t count = static_cast<uint32_t>(currentNum);
    if (alphaValue_ < 0x1p-126F) {
        // Avoid reciprocating a subnormal. The absolute error is bounded by alpha / e.
        Maxs(yLocal, xLocal, -alphaValue_, count);
    } else if (alphaValue_ <= 1.0F) {
        // Here exp roundoff is not amplified. Saturate before division to avoid overflow.
        Mins(yLocal, xLocal, static_cast<T>(0), count);
        Maxs(yLocal, yLocal, -32.0F * alphaValue_, count);
        Muls(yLocal, yLocal, static_cast<T>(1.0F / alphaValue_), count);
        Exp(yLocal, yLocal, count);
        Adds(yLocal, yLocal, static_cast<T>(-1), count);
        Muls(yLocal, yLocal, alphaValue_, count);
        Maxs(xLocal, xLocal, static_cast<T>(0), count);
        Add(yLocal, yLocal, xLocal, count);
    } else {
        ComputeStable(xLocal, yLocal, count);
    }

    inputQueueX.template FreeTensor<T>(xLocal);
    outputQueueY.template EnQue<T>(yLocal);
}

template <typename T, int32_t QUEUE_BUFFER_NUM, bool BALANCED_TILE, bool PIPELINE_CAPABLE, int32_t QUEUE_DEPTH>
__aicore__ inline void
CeluFp32Ladder<T, QUEUE_BUFFER_NUM, BALANCED_TILE, PIPELINE_CAPABLE, QUEUE_DEPTH>::CopyOutAligned(int64_t offset,
                                                                                                  int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.template DeQue<T>();
    DataCopy(outputGMY[offset], yLocal, static_cast<uint32_t>(currentNum));
    outputQueueY.template FreeTensor<T>(yLocal);
}

template <typename T, int32_t QUEUE_BUFFER_NUM, bool BALANCED_TILE, bool PIPELINE_CAPABLE, int32_t QUEUE_DEPTH>
__aicore__ inline void CeluFp32Ladder<T, QUEUE_BUFFER_NUM, BALANCED_TILE, PIPELINE_CAPABLE, QUEUE_DEPTH>::CopyOut(
    int64_t offset, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueueY.template DeQue<T>();
    const uint32_t count = static_cast<uint32_t>(currentNum);
    constexpr int64_t blockElems = 32 / sizeof(T);
    if (offset % blockElems == 0 && currentNum % blockElems == 0) {
        DataCopy(outputGMY[offset], yLocal, count);
    } else {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGMY[offset], yLocal, copyParams);
    }
    outputQueueY.template FreeTensor<T>(yLocal);
}

template <typename T, int32_t QUEUE_BUFFER_NUM, bool BALANCED_TILE, bool PIPELINE_CAPABLE, int32_t QUEUE_DEPTH>
__aicore__ inline void CeluFp32Ladder<T, QUEUE_BUFFER_NUM, BALANCED_TILE, PIPELINE_CAPABLE, QUEUE_DEPTH>::Process()
{
    if (blockLength_ <= 0 || ubLength_ <= 0) {
        return;
    }

    if (blockLength_ <= ubLength_) {
        if (blockLength_ == ubLength_) {
            CopyInAligned(blockStart_, blockLength_);
            Compute(blockLength_);
            CopyOutAligned(blockStart_, blockLength_);
            return;
        }
        CopyIn(blockStart_, blockLength_);
        Compute(blockLength_);
        CopyOut(blockStart_, blockLength_);
        return;
    }

    const int64_t fullLength = (blockLength_ / ubLength_) * ubLength_;
    if constexpr (QUEUE_BUFFER_NUM > 1 && PIPELINE_CAPABLE) {
        if (enablePipeline_ && fullLength >= PIPELINE_MIN_FULL_TILES * ubLength_) {
            int64_t done = 0;
            int64_t currentOffset = blockStart_;
            CopyInAligned(currentOffset, ubLength_);
            done += ubLength_;

            for (; done < fullLength; done += ubLength_) {
                const int64_t nextOffset = blockStart_ + done;
                CopyInAligned(nextOffset, ubLength_);
                Compute(ubLength_);
                CopyOutAligned(currentOffset, ubLength_);
                currentOffset = nextOffset;
            }

            if (fullLength < blockLength_) {
                const int64_t offset = blockStart_ + fullLength;
                const int64_t currentNum = blockLength_ - fullLength;
                CopyIn(offset, currentNum);
                Compute(ubLength_);
                CopyOutAligned(currentOffset, ubLength_);
                Compute(currentNum);
                CopyOut(offset, currentNum);
                return;
            }

            Compute(ubLength_);
            CopyOutAligned(currentOffset, ubLength_);
            return;
        }
    }

    for (int64_t done = 0; done < fullLength; done += ubLength_) {
        const int64_t offset = blockStart_ + done;
        CopyInAligned(offset, ubLength_);
        Compute(ubLength_);
        CopyOutAligned(offset, ubLength_);
    }

    if (fullLength < blockLength_) {
        const int64_t offset = blockStart_ + fullLength;
        const int64_t currentNum = blockLength_ - fullLength;
        CopyIn(offset, currentNum);
        Compute(currentNum);
        CopyOut(offset, currentNum);
    }
}

} // namespace NsCeluFp32Ladder
#endif // CELUFP32LADDER_H
