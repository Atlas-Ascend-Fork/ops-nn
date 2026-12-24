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
 * \file foreach_copy_arch35.h
 * \brief Arch35 flat tiling ForeachCopy kernel implementation.
 */
#ifndef FOREACH_COPY_ARCH35_H
#define FOREACH_COPY_ARCH35_H

#include <type_traits>
#include "kernel_operator.h"
#include "../../foreach_utils/arch35/foreach_flat_tiling_data.h"

namespace ForeachCopyArch35 {
using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1;

template <typename T>
class ForeachCopyNDFlat {
public:
    __aicore__ inline ForeachCopyNDFlat(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, const ForeachFlatTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ParseTilingData(const ForeachFlatTilingData* tilingData);
    __aicore__ inline void SingleTensorProcess(int64_t dataCount, bool alignedBase);
    __aicore__ inline void CopyIn(uint16_t index, int64_t dataCount, bool isRemainder, bool alignedBase);
    __aicore__ inline void ComputeAndCopyOut(uint16_t index, int64_t dataCount, bool isRemainder, bool alignedBase);
    __aicore__ inline __gm__ T* GetTensorAddr(uint16_t index, GM_ADDR tensorPtr);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> dataQueue;

    GlobalTensor<T> inTensorsGM;
    GlobalTensor<T> outTensorsGM;

    GM_ADDR inTensorsPtr = nullptr;
    GM_ADDR outTensorsPtr = nullptr;

    int64_t blockIdx = 0;
    uint32_t maxDataCount = {0};
    const int64_t* tensorDataCountList = nullptr;
    int64_t tensorStartOffset = {0};
    int64_t tensorEndOffset = {0};
    uint16_t tensorStart = {0};
    uint16_t tensorEnd = {0};
};

template <typename T>
__aicore__ inline void ForeachCopyNDFlat<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR workspace,
                                                  const ForeachFlatTilingData* tilingData)
{
    blockIdx = GetBlockIdx();
    inTensorsPtr = x;
    outTensorsPtr = y;
    ParseTilingData(tilingData);
    pipe.InitBuffer(dataQueue, BUFFER_NUM, maxDataCount * sizeof(T));
}

template <typename T>
__aicore__ inline void ForeachCopyNDFlat<T>::ParseTilingData(const ForeachFlatTilingData* tilingData)
{
    maxDataCount = tilingData->tileElems;
    tensorDataCountList = tilingData->tensorDataCountList;
    tensorStart = tilingData->tensorStartList[blockIdx];
    tensorEnd = tilingData->tensorEndList[blockIdx];
    tensorStartOffset = tilingData->tensorStartOffsetList[blockIdx];
    tensorEndOffset = tilingData->tensorEndOffsetList[blockIdx];
}

template <typename T>
__aicore__ inline void ForeachCopyNDFlat<T>::Process()
{
    for (uint16_t i = tensorStart; i <= tensorEnd; i++) {
        int64_t cursorStart = 0;
        int64_t cursorEnd = tensorDataCountList[i] - 1;
        if (i == tensorStart) {
            cursorStart = tensorStartOffset;
        }
        if (i == tensorEnd) {
            cursorEnd = tensorEndOffset;
        }
        int64_t dataCount = cursorEnd - cursorStart + 1;
        if (dataCount <= 0) {
            continue;
        }
        inTensorsGM.SetGlobalBuffer(GetTensorAddr(i, inTensorsPtr) + cursorStart);
        outTensorsGM.SetGlobalBuffer(GetTensorAddr(i, outTensorsPtr) + cursorStart);
        bool alignedBase = ((static_cast<uint64_t>(cursorStart) * sizeof(T)) % 32ULL) == 0U;
        SingleTensorProcess(dataCount, alignedBase);
    }
}

template <typename T>
__aicore__ inline void ForeachCopyNDFlat<T>::SingleTensorProcess(int64_t dataCount, bool alignedBase)
{
    uint32_t copyTimes = dataCount / maxDataCount;
    uint32_t copyTimesRemainder = dataCount % maxDataCount;
    uint32_t tempDataCount = maxDataCount;
    if (copyTimesRemainder > 0) {
        copyTimes++;
    }
    for (uint32_t i = 0; i < copyTimes; i++) {
        bool isRemainder = false;
        if (i == copyTimes - 1 && copyTimesRemainder > 0) {
            tempDataCount = copyTimesRemainder;
            isRemainder = true;
        }
        CopyIn(i, tempDataCount, isRemainder, alignedBase);
        ComputeAndCopyOut(i, tempDataCount, isRemainder, alignedBase);
    }
}

template <typename T>
__aicore__ inline void ForeachCopyNDFlat<T>::CopyIn(uint16_t index, int64_t dataCount, bool isRemainder,
                                                    bool alignedBase)
{
    LocalTensor<T> dataLocal = dataQueue.AllocTensor<T>();
    if (isRemainder || !alignedBase) {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(dataCount * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(dataLocal, inTensorsGM[1ULL * index * maxDataCount], copyParams, padParams);
    } else {
        DataCopy(dataLocal, inTensorsGM[1ULL * index * maxDataCount], dataCount);
    }
    dataQueue.EnQue(dataLocal);
}

template <typename T>
__aicore__ inline void ForeachCopyNDFlat<T>::ComputeAndCopyOut(uint16_t index, int64_t dataCount, bool isRemainder,
                                                               bool alignedBase)
{
    LocalTensor<T> dataLocal = dataQueue.DeQue<T>();

    event_t eventIDVToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventIDVToMTE3);
    WaitFlag<HardEvent::V_MTE3>(eventIDVToMTE3);

    if (isRemainder || !alignedBase) {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(dataCount * sizeof(T)), 0, 0, 0};
        DataCopyPad(outTensorsGM[1ULL * index * maxDataCount], dataLocal, copyParams);
    } else {
        DataCopy(outTensorsGM[1ULL * index * maxDataCount], dataLocal, dataCount);
    }

    event_t eventIDMTE3ToMTE2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
    SetFlag<HardEvent::MTE3_MTE2>(eventIDMTE3ToMTE2);
    WaitFlag<HardEvent::MTE3_MTE2>(eventIDMTE3ToMTE2);

    dataQueue.FreeTensor(dataLocal);
}

template <typename T>
__aicore__ inline __gm__ T* ForeachCopyNDFlat<T>::GetTensorAddr(uint16_t index, GM_ADDR tensorPtr)
{
    __gm__ uint64_t* dataAddr = reinterpret_cast<__gm__ uint64_t*>(tensorPtr);
    uint64_t tensorPtrOffset = *dataAddr;
    __gm__ uint64_t* retPtr = dataAddr + (tensorPtrOffset >> 3);
    return reinterpret_cast<__gm__ T*>(*(retPtr + index));
}
} // namespace ForeachCopyArch35

#endif // FOREACH_COPY_ARCH35_H
