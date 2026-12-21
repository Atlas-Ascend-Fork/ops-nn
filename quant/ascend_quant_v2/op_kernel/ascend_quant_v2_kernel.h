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
 * \file ascend_quant_v2_kernel.h
 * \brief
 */

#ifndef ASCEND_QUANT_V2_KERNEL_H
#define ASCEND_QUANT_V2_KERNEL_H

#include "kernel_operator.h"
#include "kernel_operator_intf.h"

namespace AscendQuantV2 {
using namespace AscendC;

template <typename T>
class AscendQuantV2Base {
public:
    __aicore__ inline AscendQuantV2Base(){};

protected:
    __aicore__ inline void ParseTilingData(const AscendQuantV2TilingData* tilingData,
                                           AscendQuantV2TilingData& runTilingData);
    __aicore__ inline void ParseCoreBlocks(const AscendQuantV2TilingData& runTilingData, int32_t blockIdx,
                                           int64_t& blockN, int64_t& blockLen);
    __aicore__ inline void GetXInCopyParams(const AscendQuantV2TilingData& runTilingData, int64_t xN, int64_t xLen,
                                            int64_t lastDimLen, DataCopyExtParams& copyParams);
    __aicore__ inline void GetOutCopyParams(const AscendQuantV2TilingData& runTilingData, int64_t yN, int64_t yLen,
                                            int64_t lastDimLen, DataCopyExtParams& copyParams);
    __aicore__ inline void CastOut(const AscendQuantV2TilingData& runTilingData, int64_t dataCount, int64_t outOffset,
                                   int64_t inOffset, LocalTensor<int8_t>& outLocal, LocalTensor<float>& xLocal);
    __aicore__ inline void MoveOutY(LocalTensor<int8_t>& outLocal, GlobalTensor<int8_t>& outGm,
                                    LocalTensor<int8_t>& outTempLocal, AscendQuantV2TilingData& runTilingData,
                                    int64_t yN, int64_t yLen, int64_t yOutOffset);
#if defined(__DAV_M200__)
    __aicore__ inline void PrepareTailCopy(const AscendQuantV2TilingData& runTilingData, int64_t& tailLen,
                                           int64_t& tailOffset);
    __aicore__ inline void CopyInSafe(LocalTensor<T> dst, GlobalTensor<T> src, int64_t offset, int64_t count,
                                      int64_t total);
    template <HardEvent event>
    __aicore__ inline void SyncPipe();
    __aicore__ inline int64_t GetRowTailBorrowLen(const AscendQuantV2TilingData& runTilingData, int64_t nLoopTail);
#endif
    __aicore__ inline int64_t CeilAlign(int64_t a, int64_t b);

protected:
    constexpr static int32_t BLOCK_SIZE = 32;
    constexpr static int32_t FLOAT_NUMS_IN_ONE_BLOCK = 8;
    constexpr static int32_t VEC_INTRI_FP16_NUM = 128;
    constexpr static int16_t MODE_ROUND = 0;
    constexpr static int16_t MODE_FLOOR = 1;
    constexpr static int16_t MODE_CEIL = 2;
    constexpr static int16_t MODE_TRUNC = 3;
    constexpr static int64_t INT4_NUMS_IN_INT8_SPACE = 2;
};

template <typename T>
__aicore__ inline void AscendQuantV2Base<T>::ParseTilingData(const AscendQuantV2TilingData* tilingData,
                                                             AscendQuantV2TilingData& runTilingData)
{
    runTilingData = *tilingData;
}

template <typename T>
__aicore__ inline void AscendQuantV2Base<T>::ParseCoreBlocks(const AscendQuantV2TilingData& runTilingData,
                                                             int32_t blockIdx, int64_t& blockN, int64_t& blockLen)
{
    if (runTilingData.blockUnion > 1) {
        if (blockIdx >= runTilingData.numCore) {
            blockN = 0;
        } else {
            int64_t yCoreNum = runTilingData.numCore / runTilingData.dim0;
            if (blockIdx % runTilingData.blockUnion >= yCoreNum) {
                blockN = 0;
            } else if (blockIdx % runTilingData.blockUnion == yCoreNum - 1) {
                blockN = 1;
                blockLen = runTilingData.blockTailFactor;
            } else {
                blockN = 1;
                blockLen = runTilingData.blockFactor;
            }
        }
    } else {
        if (runTilingData.blockAxis == 0) {
            if (blockIdx == runTilingData.numCore - 1) {
                blockN = runTilingData.blockTailFactor;
            } else {
                blockN = runTilingData.blockFactor;
            }
            blockLen = runTilingData.dim1;
        } else if (runTilingData.blockAxis == 1) {
            blockN = runTilingData.dim0;
            if (blockIdx == runTilingData.numCore - 1) {
                blockLen = runTilingData.blockTailFactor;
            } else {
                blockLen = runTilingData.blockFactor;
            }
        }
    }
}

template <typename T>
__aicore__ inline void AscendQuantV2Base<T>::GetXInCopyParams(const AscendQuantV2TilingData& runTilingData, int64_t xN,
                                                              int64_t xLen, int64_t lastDimLen,
                                                              DataCopyExtParams& copyParams)
{
    copyParams.blockCount = xN;
    copyParams.blockLen = xLen * sizeof(T);
    if (runTilingData.baseLen > xLen) {
        copyParams.dstStride = (runTilingData.baseLen - xLen) * sizeof(T) / BLOCK_SIZE;
    } else {
        copyParams.dstStride = 0;
    }
    if (lastDimLen > xLen) {
        copyParams.srcStride = (lastDimLen - xLen) * sizeof(T);
    } else {
        copyParams.srcStride = 0;
    }
}

template <typename T>
__aicore__ inline void AscendQuantV2Base<T>::GetOutCopyParams(const AscendQuantV2TilingData& runTilingData, int64_t yN,
                                                              int64_t yLen, int64_t lastDimLen,
                                                              DataCopyExtParams& copyParams)
{
    int64_t yLenReal = yLen;
    if (ORIG_DTYPE_Y == DT_INT4) {
        yLenReal = yLenReal / INT4_NUMS_IN_INT8_SPACE;
    }

    copyParams.blockCount = yN;
    copyParams.blockLen = yLenReal * sizeof(int8_t);
    if (lastDimLen > yLen) {
        if (ORIG_DTYPE_Y == DT_INT4) {
            copyParams.dstStride = (lastDimLen - yLen) * sizeof(int8_t) / INT4_NUMS_IN_INT8_SPACE;
        } else {
            copyParams.dstStride = (lastDimLen - yLen) * sizeof(int8_t);
        }
    } else {
        copyParams.dstStride = 0;
    }
    if (runTilingData.baseLen > yLenReal) {
        copyParams.srcStride = (runTilingData.baseLen - yLenReal) * sizeof(int8_t) / BLOCK_SIZE;
    } else {
        copyParams.srcStride = 0;
    }
}

template <typename T>
__aicore__ inline void AscendQuantV2Base<T>::CastOut(const AscendQuantV2TilingData& runTilingData, int64_t dataCount,
                                                     int64_t outOffset, int64_t inOffset, LocalTensor<int8_t>& outLocal,
                                                     LocalTensor<float>& xLocal)
{
    if (runTilingData.roundMode == MODE_ROUND) {
        Cast(xLocal[inOffset].ReinterpretCast<int32_t>(), xLocal[inOffset], RoundMode::CAST_RINT, dataCount);
    } else if (runTilingData.roundMode == MODE_FLOOR) {
        Cast(xLocal[inOffset].ReinterpretCast<int32_t>(), xLocal[inOffset], RoundMode::CAST_FLOOR, dataCount);
    } else if (runTilingData.roundMode == MODE_CEIL) {
        Cast(xLocal[inOffset].ReinterpretCast<int32_t>(), xLocal[inOffset], RoundMode::CAST_CEIL, dataCount);
    } else if (runTilingData.roundMode == MODE_TRUNC) {
        Cast(xLocal[inOffset].ReinterpretCast<int32_t>(), xLocal[inOffset], RoundMode::CAST_TRUNC, dataCount);
    }
    PipeBarrier<PIPE_V>();
    SetDeqScale((half)1.000000e+00f);
    PipeBarrier<PIPE_V>();
    Cast(xLocal[inOffset].ReinterpretCast<half>(), xLocal[inOffset].ReinterpretCast<int32_t>(), RoundMode::CAST_NONE,
         dataCount);
    PipeBarrier<PIPE_V>();

    if (ORIG_DTYPE_Y == DT_INT4) {
        Cast(outLocal[outOffset].ReinterpretCast<int4b_t>(), xLocal[inOffset].ReinterpretCast<half>(),
             RoundMode::CAST_RINT, dataCount);
        return;
    }

    if (runTilingData.roundMode == MODE_ROUND) {
#if defined(__DAV_M200__)
        Cast(outLocal[outOffset], xLocal[inOffset].ReinterpretCast<half>(), RoundMode::CAST_ROUND, dataCount);
#else
        Cast(outLocal[outOffset], xLocal[inOffset].ReinterpretCast<half>(), RoundMode::CAST_RINT, dataCount);
#endif
    } else if (runTilingData.roundMode == MODE_FLOOR) {
        Cast(outLocal[outOffset], xLocal[inOffset].ReinterpretCast<half>(), RoundMode::CAST_FLOOR, dataCount);
    } else if (runTilingData.roundMode == MODE_CEIL) {
        Cast(outLocal[outOffset], xLocal[inOffset].ReinterpretCast<half>(), RoundMode::CAST_CEIL, dataCount);
    } else if (runTilingData.roundMode == MODE_TRUNC) {
        Cast(outLocal[outOffset], xLocal[inOffset].ReinterpretCast<half>(), RoundMode::CAST_TRUNC, dataCount);
    }
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void AscendQuantV2Base<T>::MoveOutY(LocalTensor<int8_t>& outLocal, GlobalTensor<int8_t>& outGm,
                                                      LocalTensor<int8_t>& outTempLocal,
                                                      AscendQuantV2TilingData& runTilingData, int64_t yN, int64_t yLen,
                                                      int64_t yOutOffset)
{
#if defined(__DAV_M200__)
    if (yN <= 0 || yLen <= 0) {
        return;
    }
    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = (yLen * sizeof(int8_t) + BLOCK_SIZE - 1) / BLOCK_SIZE;
    copyParams.dstStride = 0;
    copyParams.srcStride = 0;
    __ubuf__ int8_t* outTempBuf = (__ubuf__ int8_t*)outTempLocal.GetPhyAddr();
    __ubuf__ int8_t* outBuf = (__ubuf__ int8_t*)outLocal.GetPhyAddr();
    int64_t totalDim1 = BLOCK_SIZE / yLen;
    // A full short row is packed across rows. Column tails are expanded before computation.
    bool rowSmallBlock = yLen == runTilingData.dim1 && yLen < BLOCK_SIZE && yN <= totalDim1;
    if (rowSmallBlock && yN * yLen < BLOCK_SIZE) {
        // The complete output is smaller than a block and is owned by one core.
        event_t eventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(eventID);
        WaitFlag<HardEvent::V_S>(eventID);
        for (int64_t nIdx = 0; nIdx < yN; ++nIdx) {
            for (int64_t j = 0; j < yLen; ++j) {
                outGm.SetValue(yOutOffset + nIdx * yLen + j, *(outBuf + nIdx * runTilingData.baseLen + j));
            }
        }
        DataCacheCleanAndInvalid<int8_t, CacheLine::ENTIRE_DATA_CACHE>(outGm);
        SyncPipe<HardEvent::S_V>();
        return;
    }
    if (yLen * sizeof(int8_t) % BLOCK_SIZE == 0 || (yN <= totalDim1 && !rowSmallBlock)) {
        for (int64_t nIdx = 0; nIdx < yN; ++nIdx) {
            DataCopy(outGm[yOutOffset + nIdx * runTilingData.dim1], outLocal[nIdx * runTilingData.baseLen], copyParams);
            PipeBarrier<PIPE_MTE3>();
        }
    } else {
        int64_t lastDim = totalDim1 == 0 ? yN - 1 : yN - totalDim1;
        for (int64_t nIdx = 0; nIdx < lastDim; ++nIdx) {
            if (runTilingData.blockAxis == 0 || yLen == runTilingData.dim1) {
                DataCopy(outGm[yOutOffset + nIdx * runTilingData.dim1], outLocal[nIdx * runTilingData.baseLen],
                         copyParams);
                PipeBarrier<PIPE_MTE3>();
            } else {
                DataCopy(outGm[yOutOffset + nIdx * runTilingData.dim1], outLocal[nIdx * runTilingData.baseLen],
                         {1, static_cast<uint16_t>(yLen / BLOCK_SIZE), 0, 0});
                SyncPipe<HardEvent::V_S>();
                SyncPipe<HardEvent::MTE3_S>();
                for (uint64_t i = 0; i < BLOCK_SIZE; i++) {
                    *(outTempBuf + i) = *(outBuf + nIdx * runTilingData.baseLen + yLen - BLOCK_SIZE + i);
                }
                SyncPipe<HardEvent::S_MTE3>();
                DataCopy(outGm[yOutOffset + nIdx * runTilingData.dim1 + yLen - BLOCK_SIZE], outTempLocal, {1, 1, 0, 0});
                PipeBarrier<PIPE_MTE3>();
            }
        }
        int64_t yTempOffset = yOutOffset + (yN - 1) * runTilingData.dim1;
        int64_t yLastOffset = yTempOffset + yLen;
        int64_t outTempOffset = (yN - 1) * runTilingData.baseLen;
        int64_t outLastOffset = outTempOffset + yLen;
        SyncPipe<HardEvent::V_S>();
        SyncPipe<HardEvent::MTE3_S>();
        // back to yN - totalDim1
        if (yLen / BLOCK_SIZE > 0) {
            DataCopy(outGm[yTempOffset], outLocal[outTempOffset], {1, static_cast<uint16_t>(yLen / BLOCK_SIZE), 0, 0});
            SyncPipe<HardEvent::MTE3_S>();
            for (uint64_t i = 0; i < BLOCK_SIZE; i++) {
                *(outTempBuf + i) = *(outBuf + outLastOffset - BLOCK_SIZE + i);
            }
            SyncPipe<HardEvent::S_MTE3>();
            DataCopy(outGm[yLastOffset - BLOCK_SIZE], outTempLocal, {1, 1, 0, 0});
        } else {
            int64_t first = yN * yLen - BLOCK_SIZE;
            for (int64_t i = 0; i < BLOCK_SIZE; ++i) {
                int64_t index = first + i;
                outTempBuf[i] = outBuf[(index / yLen) * runTilingData.baseLen + index % yLen];
            }
            SyncPipe<HardEvent::S_MTE3>();
            DataCopy(outGm[yLastOffset - BLOCK_SIZE], outTempLocal, {1, 1, 0, 0});
        }
    }
#endif
}

#if defined(__DAV_M200__)
template <typename T>
template <HardEvent event>
__aicore__ inline void AscendQuantV2Base<T>::SyncPipe()
{
    event_t eventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(event));
    SetFlag<event>(eventID);
    WaitFlag<event>(eventID);
}

// Extend a short tail to a complete row or a 32-column window inside that row.
template <typename T>
__aicore__ inline void AscendQuantV2Base<T>::PrepareTailCopy(const AscendQuantV2TilingData& runTilingData,
                                                             int64_t& tailLen, int64_t& tailOffset)
{
    if (tailLen > 0 && tailLen < BLOCK_SIZE && runTilingData.dim1 > 0) {
        int64_t tailCol = tailOffset % runTilingData.dim1;
        int64_t windowLen = runTilingData.dim1 < BLOCK_SIZE ? runTilingData.dim1 : BLOCK_SIZE;
        int64_t borrow = windowLen - tailLen;
        tailOffset -= tailCol < borrow ? tailCol : borrow;
        tailLen = windowLen;
    }
}

template <typename T>
__aicore__ inline void AscendQuantV2Base<T>::CopyInSafe(LocalTensor<T> dst, GlobalTensor<T> src, int64_t offset,
                                                        int64_t count, int64_t total)
{
    int64_t rounded = CeilAlign(count * sizeof(T), BLOCK_SIZE) / sizeof(T);
    if (rounded <= total - offset) {
        DataCopy(dst, src[offset], {1, static_cast<uint16_t>(rounded * sizeof(T) / BLOCK_SIZE), 0, 0});
    } else {
        int64_t blockElems = BLOCK_SIZE / sizeof(T);
        int64_t bulkCount = count / blockElems * blockElems;
        if (bulkCount > 0) {
            DataCopy(dst, src[offset], {1, static_cast<uint16_t>(bulkCount / blockElems), 0, 0});
        }
        // The queue buffer may still be in use by a previous vector operation.
        event_t beforeWrite = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(beforeWrite);
        WaitFlag<HardEvent::V_S>(beforeWrite);
        for (int64_t i = bulkCount; i < count; ++i) {
            dst.SetValue(i, src.GetValue(offset + i));
        }
        event_t eventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(eventID);
        WaitFlag<HardEvent::S_V>(eventID);
    }
}
#endif

#if defined(__DAV_M200__)
// M200的GM DataCopy按32B DataBlock粒度写出：行切分(blockAxis==0)且dim1<32时，不足32B的尾批行块
// 走fast会逐行写整32B块越界(跨核竞争+末行越过张量尾)，走else打包又会读负偏移。尾批把行范围前移
// 借行补齐到blockBind行(>=32B)，使MoveOutY改道else按块尾对齐打包；借用行以相同向量指令重算，与
// 所有权核写入相同值(MTE直写无cache，同值重叠写幂等)。约束：totalElems>=32时前移不越行首——
// 多核尾核行起点>=blockFactor>=blockBind行、多批核借自本核前一批、单核小批必有前批；借行数<
// blockBind<=32<=baseN(见tiling的baseN钳制)，不超过批容量。
template <typename T>
__aicore__ inline int64_t AscendQuantV2Base<T>::GetRowTailBorrowLen(const AscendQuantV2TilingData& runTilingData,
                                                                    int64_t nLoopTail)
{
    if (runTilingData.blockAxis != 0 || runTilingData.dim1 <= 0 || runTilingData.dim1 >= BLOCK_SIZE) {
        return 0;
    }
    int64_t totalElems = runTilingData.dim0 * runTilingData.dim1;
    int64_t blockBind = (BLOCK_SIZE + runTilingData.dim1 - 1) / runTilingData.dim1;
    if (nLoopTail > 0 && nLoopTail < blockBind && totalElems >= BLOCK_SIZE) {
        return blockBind - nLoopTail;
    }
    return 0;
}
#endif

template <typename T>
__aicore__ inline int64_t AscendQuantV2Base<T>::CeilAlign(int64_t a, int64_t b)
{
    if (b == 0) {
        return 0;
    }
    return (a + b - 1) / b * b;
}
} // namespace AscendQuantV2

#endif
