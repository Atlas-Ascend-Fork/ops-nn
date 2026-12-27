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
 * \file fake_quant_affine_cachemask_base.h
 * \brief
 */
#ifndef _FAKE_QUANT_AFFINE_CACHEMASK_BASE_H_
#define _FAKE_QUANT_AFFINE_CACHEMASK_BASE_H_

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

namespace FakeQuantAffineCachemaskN {
using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr uint64_t SUB_CORE_ALIGN = 32;
constexpr uint32_t BYTE_ALIGN = 32;
constexpr uint32_t BITMASK_ALIGN = 256;

template <typename yType>
class FakeQuantAffineCachemaskBase {
public:
    __aicore__ inline FakeQuantAffineCachemaskBase() {}
    __aicore__ inline void BaseMemberDataInit(const FakeQuantAffineCachemaskTilingData* tilingData)
    {
        loopNum = tilingData->loopNum;
        remainNum = tilingData->remainNum;
        calcLength = tilingData->calcLength;
        headNum = tilingData->headNum;
        totalLengthAligned = tilingData->totalLengthAligned;
        tileLength = tilingData->tileLength;
        quantMin = static_cast<int32_t>(tilingData->quantMin);
        quantMax = static_cast<int32_t>(tilingData->quantMax);
        mask = tilingData->dataPerRepeat;
        offset = 0;
        scaleOffset = 0;
        circleNum = 0;
        blockLength = 0;
        tileNum = 0;
        lastActulTileLength = 0;

        // calcLength==0 的空张量或非法 tiling：tileNum 为 0，避免 lastActulTileLength 下溢直接早退
        if (calcLength == 0 || headNum == 0 || tileLength == 0 || mask == 0) {
            return;
        }

        const uint64_t blockNum = static_cast<uint64_t>(GetBlockNum());
        const uint64_t blockIdx = static_cast<uint64_t>(GetBlockIdx());
        if (blockNum == 0 || blockIdx >= blockNum) {
            return;
        }
        if (blockNum > headNum) {
            // Sub-channel parallel split with interior cuts aligned to global 32-element (= 32B uint8_t mask)
            // boundaries. Under host tiling (headNum==1 || calcLength%32==0), firstAligned==0; the nonzero-prefix
            // branch defensively preserves global 32-element cut alignment for direct kernel launches.
            const uint64_t coresPerHead = blockNum / headNum;
            const uint64_t activeCores = headNum * coresPerHead;
            if (blockIdx >= activeCores) {
                return;
            }
            const uint64_t headIdx = blockIdx / coresPerHead;
            const uint64_t subIdx = blockIdx % coresPerHead;
            const uint64_t chanBase = headIdx * calcLength;
            const uint64_t firstAligned = (SUB_CORE_ALIGN - (chanBase % SUB_CORE_ALIGN)) % SUB_CORE_ALIGN;

            uint64_t subStart = 0;
            uint64_t subEnd = 0;
            if (calcLength <= firstAligned) {
                if (subIdx != 0) {
                    return;
                }
                subStart = 0;
                subEnd = calcLength;
            } else {
                const uint64_t alignedTail = calcLength - firstAligned;
                const uint64_t totalBlocks = (alignedTail + SUB_CORE_ALIGN - 1) / SUB_CORE_ALIGN;
                const uint64_t baseBlocks = totalBlocks / coresPerHead;
                const uint64_t remBlocks = totalBlocks % coresPerHead;
                const uint64_t startBlock = (subIdx < remBlocks) ?
                                                (subIdx * (baseBlocks + 1)) :
                                                (remBlocks * (baseBlocks + 1) + (subIdx - remBlocks) * baseBlocks);
                const uint64_t myBlocks = (subIdx < remBlocks) ? (baseBlocks + 1) : baseBlocks;
                if (subIdx == 0) {
                    subStart = 0;
                    subEnd = firstAligned + myBlocks * SUB_CORE_ALIGN;
                } else {
                    if (myBlocks == 0) {
                        return;
                    }
                    subStart = firstAligned + startBlock * SUB_CORE_ALIGN;
                    if (subStart >= calcLength) {
                        return;
                    }
                    subEnd = subStart + myBlocks * SUB_CORE_ALIGN;
                }
                if (subEnd > calcLength) {
                    subEnd = calcLength;
                }
            }
            const uint64_t subLen = subEnd - subStart;
            circleNum = 1;
            scaleOffset = headIdx;
            offset = chanBase + subStart;
            calcLength = subLen;
            blockLength = subLen;
            tileNum = static_cast<uint32_t>((subLen + tileLength - 1) / tileLength);
            lastActulTileLength = static_cast<uint32_t>(subLen - static_cast<uint64_t>(tileNum - 1) * tileLength);
            return;
        }

        circleNum = loopNum;
        if (remainNum == 0) {
            offset = calcLength * loopNum * blockIdx;
            scaleOffset = loopNum * blockIdx;
        } else if (blockIdx < remainNum) {
            offset = calcLength * (loopNum + 1) * blockIdx;
            scaleOffset = (loopNum + 1) * blockIdx;
            circleNum = loopNum + 1;
        } else {
            offset = calcLength * (remainNum + blockIdx * loopNum);
            scaleOffset = remainNum + blockIdx * loopNum;
        }
        if (circleNum == 0) {
            return;
        }
        blockLength = calcLength * circleNum;
        tileNum = static_cast<uint32_t>((calcLength + tileLength - 1) / tileLength);
        lastActulTileLength = static_cast<uint32_t>(calcLength - static_cast<uint64_t>(tileNum - 1) * tileLength);
    }

    __aicore__ inline uint32_t CalcBitMaskBytes(uint32_t elemCount) const
    {
        const uint32_t rawBytes = (elemCount + 7U) / 8U;
        return ((rawBytes + BITMASK_ALIGN - 1U) / BITMASK_ALIGN) * BITMASK_ALIGN;
    }

    __aicore__ inline uint32_t AlignUpMask(uint32_t len) const
    {
        const uint32_t maskVal = static_cast<uint32_t>(mask);
        uint32_t aligned = ((len + maskVal - 1U) / maskVal) * maskVal;
        return (aligned > tileLength) ? tileLength : aligned;
    }

    template <typename T>
    __aicore__ inline void InitOneBuffer(TBuf<QuePosition::VECCALC>& oneBuf, LocalTensor<T>& oneTensor,
                                         uint32_t elemCount)
    {
        if constexpr (sizeof(T) == sizeof(half)) {
            if ((elemCount & 1U) == 0U) {
                Duplicate<int32_t>(oneBuf.Get<int32_t>(), static_cast<int32_t>(0x3C003C00), elemCount / 2U);
                PipeBarrier<PIPE_V>();
                oneTensor = oneBuf.Get<T>();
                return;
            }
        }
        oneTensor = oneBuf.Get<T>();
        Duplicate(oneTensor, static_cast<T>(1.0f), elemCount);
        PipeBarrier<PIPE_V>();
    }

    template <typename T>
    __aicore__ inline void FillZeroTensor(LocalTensor<T> dst, uint32_t elemCount)
    {
        if constexpr (sizeof(T) == sizeof(half)) {
            if ((elemCount & 1U) == 0U) {
                Duplicate<int32_t>(dst.template ReinterpretCast<int32_t>(), 0, elemCount / 2U);
                PipeBarrier<PIPE_V>();
                return;
            }
        }
        Duplicate(dst, static_cast<T>(0.0f), elemCount);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void FillZeroBytes(LocalTensor<uint8_t>& dst, uint32_t byteCount)
    {
        const uint32_t wordCount = byteCount / sizeof(int32_t);
        if (wordCount > 0U) {
            Duplicate<int32_t>(dst.template ReinterpretCast<int32_t>(), 0, wordCount);
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t i = wordCount * sizeof(int32_t); i < byteCount; ++i) {
            dst.SetValue(i, static_cast<uint8_t>(0));
        }
    }

    __aicore__ inline void ZeroInitBitMaskBuffers(TBuf<QuePosition::VECCALC>& maskBuf,
                                                  TBuf<QuePosition::VECCALC>& maskTmpBuf, uint32_t bitMaskBytes)
    {
        const uint32_t floatCount = bitMaskBytes / sizeof(float);
        if (floatCount > 0U) {
            Duplicate<float>(maskBuf.Get<float>(), 0.0f, floatCount);
            Duplicate<float>(maskTmpBuf.Get<float>(), 0.0f, floatCount);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void BitMaskAnd(TBuf<QuePosition::VECCALC>& dstBuf, TBuf<QuePosition::VECCALC>& srcBuf,
                                      uint32_t calCount)
    {
        constexpr uint32_t U16_PER_REP = 128U; // 256B = 2048 mask bits per repeat
        constexpr uint32_t BITS_PER_REP = U16_PER_REP * 16U;
        constexpr uint32_t MAX_REP = 255U;
        const BinaryRepeatParams andParams(1, 1, 1, 8, 8, 8);
        LocalTensor<uint16_t> dstU16 = dstBuf.Get<uint16_t>();
        LocalTensor<uint16_t> srcU16 = srcBuf.Get<uint16_t>();
        const uint32_t totalReps = (calCount + BITS_PER_REP - 1U) / BITS_PER_REP;
        uint32_t repDone = 0U;
        while (repDone < totalReps) {
            const uint32_t rep = (totalReps - repDone > MAX_REP) ? MAX_REP : (totalReps - repDone);
            const uint32_t u16Off = repDone * U16_PER_REP;
            And(dstU16[u16Off], dstU16[u16Off], srcU16[u16Off], static_cast<uint64_t>(U16_PER_REP),
                static_cast<uint8_t>(rep), andParams);
            repDone += rep;
        }
        PipeBarrier<PIPE_V>();
    }

    template <typename T>
    __aicore__ inline void SelectTensorTensor(LocalTensor<T>& dst, LocalTensor<uint8_t>& selMask, LocalTensor<T>& src0,
                                              LocalTensor<T>& src1, uint32_t calCount)
    {
        constexpr uint32_t ELEM_PER_REP = 256U / sizeof(T);
        // 256 elements correspond to 32B of bitmask, keeping selMask[done / 8U] strictly 32B-aligned
        // for every hardware VSEL_TENSOR_TENSOR_MODE call.
        constexpr uint32_t MASK_ALIGN_ELEMS = BYTE_ALIGN * 8U;
        // Cap each VSEL_TENSOR_TENSOR_MODE call at 1024 elements (16 repeats for float, 8 repeats for half) so
        // selMask byte offset advances by 128B (strictly 32B-aligned) and repeatTimes stays well within uint8_t.
        constexpr uint32_t CHUNK_ELEMS = 1024U;
        const BinaryRepeatParams repeatParams(1, 1, 1, 8, 8, 8);
        uint32_t done = 0U;
        while (done < calCount) {
            const uint32_t remaining = calCount - done;
            if (remaining >= CHUNK_ELEMS) {
                Select(dst[done], selMask[done / 8U], src0[done], src1[done], SELMODE::VSEL_TENSOR_TENSOR_MODE,
                       static_cast<uint64_t>(ELEM_PER_REP), static_cast<uint8_t>(CHUNK_ELEMS / ELEM_PER_REP),
                       repeatParams);
                done += CHUNK_ELEMS;
                continue;
            }
            if ((remaining % ELEM_PER_REP) == 0U) {
                // done is a multiple of 1024 -> selMask[done / 8U] is 128B-aligned (32B-aligned).
                Select(dst[done], selMask[done / 8U], src0[done], src1[done], SELMODE::VSEL_TENSOR_TENSOR_MODE,
                       static_cast<uint64_t>(ELEM_PER_REP), static_cast<uint8_t>(remaining / ELEM_PER_REP),
                       repeatParams);
                done += remaining;
                break;
            }
            // Non-repeat-aligned tail: first advance by a multiple of 256 elements (32B of selMask) so
            // selMask[done / 8U] remains strictly 32B-aligned for the final sub-256 tail.
            const uint32_t aligned256 = (remaining / MASK_ALIGN_ELEMS) * MASK_ALIGN_ELEMS;
            if (aligned256 > 0U) {
                Select(dst[done], selMask[done / 8U], src0[done], src1[done], SELMODE::VSEL_TENSOR_TENSOR_MODE,
                       static_cast<uint64_t>(ELEM_PER_REP), static_cast<uint8_t>(aligned256 / ELEM_PER_REP),
                       repeatParams);
                done += aligned256;
            }
            const uint32_t tail = calCount - done;
            const uint32_t tailFullReps = tail / ELEM_PER_REP;
            const uint32_t tailRem = tail % ELEM_PER_REP;
            if (tailFullReps > 0U) {
                Select(dst[done], selMask[done / 8U], src0[done], src1[done], SELMODE::VSEL_TENSOR_TENSOR_MODE,
                       static_cast<uint64_t>(ELEM_PER_REP), static_cast<uint8_t>(tailFullReps), repeatParams);
                done += tailFullReps * ELEM_PER_REP;
            }
            if (tailRem > 0U) {
                if (tailFullReps == 0U) {
                    Select(dst[done], selMask[done / 8U], src0[done], src1[done], SELMODE::VSEL_TENSOR_TENSOR_MODE,
                           static_cast<uint64_t>(tailRem), 1U, repeatParams);
                } else {
                    // tailFullReps > 0 leaves done / 8U unaligned to 32B (8B or 16B step); use a scalar
                    // bitmask fallback for the final < ELEM_PER_REP elements instead of an unaligned Select.
                    PipeBarrier<PIPE_ALL>();
                    for (uint32_t k = 0U; k < tailRem; ++k) {
                        const uint32_t elemIdx = done + k;
                        const uint8_t bit = static_cast<uint8_t>((selMask.GetValue(elemIdx >> 3U) >> (elemIdx & 7U)) &
                                                                 1U);
                        dst.SetValue(elemIdx, (bit != 0U) ? src0.GetValue(elemIdx) : src1.GetValue(elemIdx));
                    }
                    PipeBarrier<PIPE_ALL>();
                }
                done += tailRem;
            }
            break;
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void DivByScale(LocalTensor<float>& dst, LocalTensor<float>& src, LocalTensor<float>& scaleBlock,
                                      uint32_t calCount)
    {
        constexpr uint32_t ELEM_PER_REP = 64U;
        constexpr uint32_t MAX_REP = 255U;
        constexpr uint32_t MAX_ELEMS = ELEM_PER_REP * MAX_REP;
        const BinaryRepeatParams divParams(1, 1, 0, 8, 8, 0);
        uint32_t done = 0U;
        while (done < calCount) {
            const uint32_t chunk = (calCount - done > MAX_ELEMS) ? MAX_ELEMS : (calCount - done);
            const uint32_t fullReps = chunk / ELEM_PER_REP;
            const uint32_t rem = chunk % ELEM_PER_REP;
            if (fullReps > 0U) {
                Div(dst[done], src[done], scaleBlock, static_cast<uint64_t>(ELEM_PER_REP),
                    static_cast<uint8_t>(fullReps), divParams);
                done += fullReps * ELEM_PER_REP;
            }
            if (rem > 0U) {
                Div(dst[done], src[done], scaleBlock, static_cast<uint64_t>(rem), 1U, divParams);
                done += rem;
            }
        }
        PipeBarrier<PIPE_V>();
    }

    template <typename T>
    __aicore__ inline void PadTailElements(LocalTensor<T>& xLocal, uint32_t actualLen, uint32_t calCount)
    {
        if (actualLen < calCount) {
            constexpr uint32_t alignElem = BYTE_ALIGN / sizeof(T);
            const uint32_t paddedLen = ((actualLen + alignElem - 1U) / alignElem) * alignElem;
            if (paddedLen < calCount) {
                this->FillZeroTensor(xLocal[paddedLen], calCount - paddedLen);
            }
        }
    }

    template <typename T>
    __aicore__ inline void CommonCopyIn(TQue<QuePosition::VECIN, BUFFER_NUM>& inQueueData, GlobalTensor<T>& xGm,
                                        int64_t calcOffset, uint32_t coreLength)
    {
        // alloc tensor from queue memory
        LocalTensor<T> xLocal = inQueueData.AllocTensor<T>();

        // copy progress_th tile from global tensor to local tensor
        constexpr uint32_t alignElem = BYTE_ALIGN / sizeof(T);
        const uint8_t rightPad = static_cast<uint8_t>((alignElem - (coreLength % alignElem)) % alignElem);
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(coreLength * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{rightPad != 0U, 0, rightPad, static_cast<T>(0.0f)};
        DataCopyPad(xLocal, xGm[calcOffset], copyParams, padParams);

        // enque input tensors to VECIN queue
        inQueueData.EnQue(xLocal);
    }

    template <typename T>
    __aicore__ inline void CommonCopyOut(TQue<QuePosition::VECOUT, BUFFER_NUM>& outQueueOut,
                                         TQue<QuePosition::VECOUT, BUFFER_NUM>& outQueueMask, GlobalTensor<T>& yGm,
                                         GlobalTensor<uint8_t>& maskGm, int64_t calcOffset, uint32_t coreLength)
    {
        // deque output tensor from VECOUT queue
        LocalTensor<T> yLocal = outQueueOut.DeQue<T>();
        LocalTensor<uint8_t> maskLocal = outQueueMask.DeQue<uint8_t>();
        DataCopyExtParams outCopyOutParams;
        outCopyOutParams.blockCount = 1;
        outCopyOutParams.blockLen = coreLength * sizeof(T);
        outCopyOutParams.dstStride = 0;
        outCopyOutParams.srcStride = 0;
        outCopyOutParams.rsv = 0;
        DataCopyExtParams maskCopyOutParams;
        maskCopyOutParams.blockCount = 1;
        maskCopyOutParams.blockLen = coreLength * sizeof(uint8_t);
        maskCopyOutParams.dstStride = 0;
        maskCopyOutParams.srcStride = 0;
        maskCopyOutParams.rsv = 0;

        DataCopyPad(yGm[calcOffset], yLocal, outCopyOutParams);
        DataCopyPad(maskGm[calcOffset], maskLocal, maskCopyOutParams);

        // free output tensor for reuse
        outQueueOut.FreeTensor(yLocal);
        outQueueMask.FreeTensor(maskLocal);
    }

protected:
    uint64_t loopNum, headNum, calcLength, totalLengthAligned, circleNum, blockLength, offset, scaleOffset;
    uint32_t remainNum, tileNum, tileLength, lastActulTileLength;
    int64_t quantMin, quantMax;
    uint64_t mask;
};
} // namespace FakeQuantAffineCachemaskN
#endif // _FAKE_QUANT_AFFINE_CACHEMASK_BASE_H_
