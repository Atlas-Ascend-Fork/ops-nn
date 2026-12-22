/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef EXPERIMENTAL_NORM_GROUP_NORM_KERNEL_IMPL_H_
#define EXPERIMENTAL_NORM_GROUP_NORM_KERNEL_IMPL_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "group_norm_tiling_data.h"
#include "group_norm_tiling_key.h"

namespace GroupNormKernel {
using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2U;
constexpr uint32_t UB_ALIGN_BYTES = 32U;
constexpr uint32_t FLOAT_ALIGN_ELEMS = 8U;

__aicore__ inline uint32_t AlignUpU32(uint32_t value, uint32_t align)
{
    if (align == 0U) {
        return value;
    }
    return ((value + align - 1U) / align) * align;
}

__aicore__ inline void AccumulateKahan(float value, float& sum, float& sumComp, float& squareSum, float& squareSumComp)
{
    float sumInput = value - sumComp;
    float sumNext = sum + sumInput;
    sumComp = (sumNext - sum) - sumInput;
    sum = sumNext;
    float squareInput = value * value - squareSumComp;
    float squareNext = squareSum + squareInput;
    squareSumComp = (squareNext - squareSum) - squareInput;
    squareSum = squareNext;
}

template <typename T, uint32_t schMode>
class GroupNorm {
public:
    __aicore__ inline GroupNorm() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean, GM_ADDR rstd,
                                GM_ADDR workspace, GroupNormTilingData* tiling);
    __aicore__ inline void Process();

private:
    template <HardEvent Ev>
    __aicore__ inline void SyncPipe();
    __aicore__ inline void ProcessSingleElementGroups();
    __aicore__ inline void WriteSingleElemY(uint32_t offset, uint32_t currentCount, float defaultYVal);
    __aicore__ inline void WriteSingleElemTile(uint32_t offset, uint32_t currentCount, float rstdVal,
                                               float defaultYVal);
    __aicore__ inline void NormalizeAlignedSegment(LocalTensor<float>& dstLocal, LocalTensor<float>& srcLocal,
                                                   uint32_t start, uint32_t count, float meanVal, float scaleVal,
                                                   float betaVal);
    __aicore__ inline void ProcessOneGroup(uint32_t groupIndex);
    __aicore__ inline void CalcMeanAndVariance(uint64_t groupOffset, uint64_t dataCount, float& meanVal,
                                               float& meanOutVal, float& rstdVal);
    __aicore__ inline void NormalizeAndCopyOut(uint64_t groupOffset, uint32_t channelBase, uint64_t dataCount,
                                               float meanVal, float rstdVal);
    __aicore__ inline bool NormalizeFloatTile(LocalTensor<float>& srcLocal, LocalTensor<float>& dstLocal,
                                              uint64_t offset, uint32_t channelBase, uint32_t currentCount,
                                              float meanVal, float rstdVal);
    __aicore__ inline float LoadScalarAsFloat(GlobalTensor<T>& gm, uint32_t index);
    __aicore__ inline void CopyInPad(LocalTensor<T>& dstLocal, uint64_t gmOffset, uint32_t count);
    __aicore__ inline void CopyOutPad(GlobalTensor<T>& gm, uint64_t gmOffset, LocalTensor<T>& srcLocal, uint32_t count);
    __aicore__ inline void StoreScalar(GlobalTensor<T>& gm, uint32_t index, float value);
    __aicore__ inline uint64_t GetGroupOffset(uint32_t groupIndex) const;
    __aicore__ inline uint32_t GetChannelBase(uint32_t groupIndex) const;

private:
    GlobalTensor<T> xGm;
    GlobalTensor<T> gammaGm;
    GlobalTensor<T> betaGm;
    GlobalTensor<T> yGm;
    GlobalTensor<T> meanGm;
    GlobalTensor<T> rstdGm;

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    TBuf<TPosition::VECCALC> xFloatBuf;
    TBuf<TPosition::VECCALC> yFloatBuf;
    TBuf<TPosition::VECCALC> scalarRawBuf;
    TBuf<TPosition::VECCALC> scalarFloatBuf;

    GroupNormTilingData tilingData{};
    uint32_t startGroup{0};
    uint32_t groupCount{0};
    bool active_{false};
};

template <typename T, uint32_t schMode>
template <HardEvent Ev>
__aicore__ inline void GroupNorm<T, schMode>::SyncPipe()
{
    const event_t evId = static_cast<event_t>(pipe.AllocEventID<Ev>());
    SetFlag<Ev>(evId);
    WaitFlag<Ev>(evId);
    pipe.ReleaseEventID<Ev>(evId);
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean,
                                                   GM_ADDR rstd, GM_ADDR workspace, GroupNormTilingData* tiling)
{
    (void)workspace;
    active_ = false;
    if (tiling == nullptr || tiling->n == 0U || tiling->c == 0U || tiling->hxw == 0U || tiling->numGroups == 0U ||
        tiling->channelsPerGroup == 0U || tiling->elementsPerGroup == 0U || tiling->groupNum == 0U ||
        tiling->tileLength == 0U) {
        return;
    }
    tilingData = *tiling;

    uint32_t blockIdx = GetBlockIdx();
    groupCount = tilingData.groupPerCore + (blockIdx < tilingData.groupTailCore ? 1U : 0U);
    startGroup = blockIdx * tilingData.groupPerCore +
                 (blockIdx < tilingData.groupTailCore ? blockIdx : tilingData.groupTailCore);
    if (groupCount == 0U) {
        return;
    }

    uint64_t totalNum = static_cast<uint64_t>(tilingData.n) * tilingData.c * tilingData.hxw;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), totalNum);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), totalNum);
    gammaGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(gamma), tilingData.c);
    betaGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(beta), tilingData.c);
    meanGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(mean), tilingData.groupNum);
    rstdGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(rstd), tilingData.groupNum);

    const uint32_t tileRawBytes = AlignUpU32(tilingData.tileLength * static_cast<uint32_t>(sizeof(T)), UB_ALIGN_BYTES);
    const uint32_t tileFloatBytes = AlignUpU32(tilingData.tileLength * static_cast<uint32_t>(sizeof(float)),
                                               UB_ALIGN_BYTES);
    pipe.InitBuffer(inQueue, BUFFER_NUM, tileRawBytes);
    pipe.InitBuffer(outQueue, BUFFER_NUM, tileRawBytes);
    pipe.InitBuffer(xFloatBuf, tileFloatBytes);
    pipe.InitBuffer(yFloatBuf, tileFloatBytes);
    pipe.InitBuffer(scalarRawBuf, UB_ALIGN_BYTES);
    pipe.InitBuffer(scalarFloatBuf, UB_ALIGN_BYTES);
    active_ = true;
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::Process()
{
    if (!active_) {
        return;
    }
    if (tilingData.elementsPerGroup == 1U) {
        ProcessSingleElementGroups();
        return;
    }
    if constexpr (schMode == GROUP_NORM_SCH_SMALL_GROUP) {
        for (uint32_t i = 0; i < groupCount; ++i) {
            ProcessOneGroup(startGroup + i);
        }
    } else {
        for (uint32_t i = 0; i < groupCount; ++i) {
            ProcessOneGroup(startGroup + i);
        }
    }
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::WriteSingleElemY(uint32_t offset, uint32_t currentCount,
                                                               float defaultYVal)
{
    LocalTensor<T> yLocal = outQueue.AllocTensor<T>();
    const bool scalarBeta = (tilingData.c != 1U && tilingData.hasBeta != 0U);
    if constexpr (IsSameType<T, float>::value) {
        if (!scalarBeta) {
            Duplicate(yLocal, defaultYVal, currentCount);
        } else {
            for (uint32_t i = 0; i < currentCount; ++i) {
                yLocal.SetValue(i, LoadScalarAsFloat(betaGm, (offset + i) % tilingData.c));
            }
            SyncPipe<HardEvent::S_MTE3>();
        }
    } else {
        LocalTensor<float> yFloat = yFloatBuf.Get<float>();
        if (!scalarBeta) {
            Duplicate(yFloat, defaultYVal, currentCount);
            PipeBarrier<PIPE_V>();
        } else {
            SyncPipe<HardEvent::V_S>();
            for (uint32_t i = 0; i < currentCount; ++i) {
                yFloat.SetValue(i, LoadScalarAsFloat(betaGm, (offset + i) % tilingData.c));
            }
            SyncPipe<HardEvent::S_V>();
        }
        Cast(yLocal, yFloat, RoundMode::CAST_ROUND, currentCount);
    }
    outQueue.EnQue(yLocal);
    yLocal = outQueue.DeQue<T>();
    CopyOutPad(yGm, offset, yLocal, currentCount);
    if constexpr (IsSameType<T, float>::value) {
        if (scalarBeta) {
            SyncPipe<HardEvent::MTE3_S>();
        }
    }
    outQueue.FreeTensor(yLocal);
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::WriteSingleElemTile(uint32_t offset, uint32_t currentCount, float rstdVal,
                                                                  float defaultYVal)
{
    LocalTensor<T> xLocal = inQueue.AllocTensor<T>();
    CopyInPad(xLocal, offset, currentCount);
    inQueue.EnQue(xLocal);
    xLocal = inQueue.DeQue<T>();
    SyncPipe<HardEvent::MTE2_MTE3>();
    CopyOutPad(meanGm, offset, xLocal, currentCount);
    SyncPipe<HardEvent::MTE3_MTE2>();
    inQueue.FreeTensor(xLocal);

    LocalTensor<T> rstdLocal = outQueue.AllocTensor<T>();
    if constexpr (IsSameType<T, float>::value) {
        Duplicate(rstdLocal, rstdVal, currentCount);
    } else {
        LocalTensor<float> yFloat = yFloatBuf.Get<float>();
        Duplicate(yFloat, rstdVal, currentCount);
        PipeBarrier<PIPE_V>();
        Cast(rstdLocal, yFloat, RoundMode::CAST_ROUND, currentCount);
        PipeBarrier<PIPE_V>();
    }
    outQueue.EnQue(rstdLocal);
    rstdLocal = outQueue.DeQue<T>();
    CopyOutPad(rstdGm, offset, rstdLocal, currentCount);
    SyncPipe<HardEvent::MTE3_S>();
    outQueue.FreeTensor(rstdLocal);

    WriteSingleElemY(offset, currentCount, defaultYVal);
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::ProcessSingleElementGroups()
{
    const uint32_t start = startGroup;
    const uint32_t end = startGroup + groupCount;
    const float epsRoot = sqrt(tilingData.eps);
    const float rstdVal = (epsRoot > 0.0f) ? (1.0f / epsRoot) : 0.0f;
    const float defaultYVal = tilingData.hasBeta == 0U ? 0.0f : LoadScalarAsFloat(betaGm, 0U);
    for (uint32_t offset = start; offset < end; offset += tilingData.tileLength) {
        uint32_t currentCount = tilingData.tileLength;
        if (offset + currentCount > end) {
            currentCount = end - offset;
        }
        WriteSingleElemTile(offset, currentCount, rstdVal, defaultYVal);
    }
}

template <typename T, uint32_t schMode>
__aicore__ inline uint64_t GroupNorm<T, schMode>::GetGroupOffset(uint32_t groupIndex) const
{
    uint32_t nIndex = groupIndex / tilingData.numGroups;
    uint32_t gIndex = groupIndex % tilingData.numGroups;
    return static_cast<uint64_t>(nIndex) * tilingData.c * tilingData.hxw +
           static_cast<uint64_t>(gIndex) * tilingData.channelsPerGroup * tilingData.hxw;
}

template <typename T, uint32_t schMode>
__aicore__ inline uint32_t GroupNorm<T, schMode>::GetChannelBase(uint32_t groupIndex) const
{
    return (groupIndex % tilingData.numGroups) * tilingData.channelsPerGroup;
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::ProcessOneGroup(uint32_t groupIndex)
{
    float meanVal = 0.0f;
    float meanOutVal = 0.0f;
    float rstdVal = 0.0f;
    uint64_t groupOffset = GetGroupOffset(groupIndex);
    CalcMeanAndVariance(groupOffset, tilingData.elementsPerGroup, meanVal, meanOutVal, rstdVal);
    StoreScalar(meanGm, groupIndex, meanOutVal);
    StoreScalar(rstdGm, groupIndex, rstdVal);
    NormalizeAndCopyOut(groupOffset, GetChannelBase(groupIndex), tilingData.elementsPerGroup, meanVal, rstdVal);
}

template <typename T, uint32_t schMode>
__aicore__ inline float GroupNorm<T, schMode>::LoadScalarAsFloat(GlobalTensor<T>& gm, uint32_t index)
{
    LocalTensor<T> scalarRaw = scalarRawBuf.Get<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(scalarRaw, gm[index], copyParams, padParams);

    float value = 0.0f;
    if constexpr (IsSameType<T, float>::value) {
        SyncPipe<HardEvent::MTE2_S>();
        value = scalarRaw.GetValue(0);
        SyncPipe<HardEvent::S_MTE2>();
    } else {
        LocalTensor<float> scalarFloat = scalarFloatBuf.Get<float>();
        SyncPipe<HardEvent::MTE2_V>();
        Cast(scalarFloat, scalarRaw, RoundMode::CAST_NONE, 1);
        SyncPipe<HardEvent::V_S>();
        value = scalarFloat.GetValue(0);
        SyncPipe<HardEvent::S_V>();
        SyncPipe<HardEvent::V_MTE2>();
    }
    return value;
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::StoreScalar(GlobalTensor<T>& gm, uint32_t index, float value)
{
    LocalTensor<T> scalarLocal = outQueue.AllocTensor<T>();
    if constexpr (IsSameType<T, float>::value) {
        scalarLocal.SetValue(0, value);
        SyncPipe<HardEvent::S_MTE3>();
    } else {
        LocalTensor<float> scalarFloat = scalarFloatBuf.Get<float>();
        scalarFloat.SetValue(0, value);
        SyncPipe<HardEvent::S_V>();
        Cast(scalarLocal, scalarFloat, RoundMode::CAST_ROUND, 1);
        SyncPipe<HardEvent::V_S>();
    }
    outQueue.EnQue(scalarLocal);
    scalarLocal = outQueue.DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
    DataCopyPad(gm[index], scalarLocal, copyParams);
    if constexpr (IsSameType<T, float>::value) {
        SyncPipe<HardEvent::MTE3_S>();
    }
    outQueue.FreeTensor(scalarLocal);
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::CopyInPad(LocalTensor<T>& dstLocal, uint64_t gmOffset, uint32_t count)
{
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(dstLocal, xGm[gmOffset], copyParams, padParams);
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::CopyOutPad(GlobalTensor<T>& gm, uint64_t gmOffset,
                                                         LocalTensor<T>& srcLocal, uint32_t count)
{
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    DataCopyPad(gm[gmOffset], srcLocal, copyParams);
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::CalcMeanAndVariance(uint64_t groupOffset, uint64_t dataCount,
                                                                  float& meanVal, float& meanOutVal, float& rstdVal)
{
    float sum = 0.0f;
    float sumComp = 0.0f;
    float squareSum = 0.0f;
    float squareSumComp = 0.0f;
    for (uint64_t offset = 0; offset < dataCount; offset += tilingData.tileLength) {
        uint64_t currentCount64 = tilingData.tileLength;
        if (offset + currentCount64 > dataCount) {
            currentCount64 = dataCount - offset;
        }
        uint32_t currentCount = static_cast<uint32_t>(currentCount64);
        LocalTensor<T> xLocal = inQueue.AllocTensor<T>();
        CopyInPad(xLocal, groupOffset + offset, currentCount);
        inQueue.EnQue(xLocal);
        xLocal = inQueue.DeQue<T>();

        if constexpr (IsSameType<T, float>::value) {
            SyncPipe<HardEvent::MTE2_S>();
            for (uint32_t i = 0; i < currentCount; ++i) {
                AccumulateKahan(xLocal.GetValue(i), sum, sumComp, squareSum, squareSumComp);
            }
            SyncPipe<HardEvent::S_MTE2>();
        } else {
            LocalTensor<float> xFloat = xFloatBuf.Get<float>();
            Cast(xFloat, xLocal, RoundMode::CAST_NONE, currentCount);
            SyncPipe<HardEvent::V_S>();
            for (uint32_t i = 0; i < currentCount; ++i) {
                AccumulateKahan(xFloat.GetValue(i), sum, sumComp, squareSum, squareSumComp);
            }
            SyncPipe<HardEvent::S_V>();
        }
        inQueue.FreeTensor(xLocal);
    }
    meanVal = sum * tilingData.invElementsPerGroup;
    meanOutVal = meanVal;
    float variance = squareSum * tilingData.invElementsPerGroup - meanVal * meanVal;
    variance = variance < 0.0f ? 0.0f : variance;
    const float denom = sqrt(variance + tilingData.eps);
    rstdVal = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::NormalizeAlignedSegment(LocalTensor<float>& dstLocal,
                                                                      LocalTensor<float>& srcLocal, uint32_t start,
                                                                      uint32_t count, float meanVal, float scaleVal,
                                                                      float betaVal)
{
    Adds(dstLocal[start], srcLocal[start], -meanVal, count);
    PipeBarrier<PIPE_V>();
    Muls(dstLocal[start], dstLocal[start], scaleVal, count);
    PipeBarrier<PIPE_V>();
    Adds(dstLocal[start], dstLocal[start], betaVal, count);
    PipeBarrier<PIPE_V>();
}

template <typename T, uint32_t schMode>
__aicore__ inline bool GroupNorm<T, schMode>::NormalizeFloatTile(LocalTensor<float>& srcLocal,
                                                                 LocalTensor<float>& dstLocal, uint64_t offset,
                                                                 uint32_t channelBase, uint32_t currentCount,
                                                                 float meanVal, float rstdVal)
{
    bool usedScalarSrc = false;
    bool usedScalarDst = false;
    for (uint32_t i = 0; i < currentCount;) {
        uint32_t channelInGroup = static_cast<uint32_t>((offset + i) / tilingData.hxw);
        uint32_t channel = channelBase + channelInGroup;
        uint64_t nextChannelOffset = static_cast<uint64_t>(channelInGroup + 1U) * tilingData.hxw;
        uint32_t segmentEnd = nextChannelOffset > offset + currentCount ?
                                  currentCount :
                                  static_cast<uint32_t>(nextChannelOffset - offset);
        float gammaVal = tilingData.hasGamma == 0U ? 1.0f : LoadScalarAsFloat(gammaGm, channel);
        float betaVal = tilingData.hasBeta == 0U ? 0.0f : LoadScalarAsFloat(betaGm, channel);
        float scaleVal = rstdVal * gammaVal;

        if ((i & (FLOAT_ALIGN_ELEMS - 1U)) != 0U) {
            if (!usedScalarSrc && IsSameType<T, float>::value) {
                SyncPipe<HardEvent::MTE2_S>();
            }
            usedScalarSrc = true;
            // Wait for any prior PIPE_V writes sharing this 32B block (and non-float Cast to srcLocal).
            SyncPipe<HardEvent::V_S>();
            const uint32_t alignedStart = AlignUpU32(i, FLOAT_ALIGN_ELEMS);
            const uint32_t scalarEnd = (alignedStart < segmentEnd) ? alignedStart : segmentEnd;
            for (uint32_t k = i; k < scalarEnd; ++k) {
                dstLocal.SetValue(k, (srcLocal.GetValue(k) - meanVal) * scaleVal + betaVal);
            }
            SyncPipe<HardEvent::S_V>();
            usedScalarDst = true;
            i = scalarEnd;
        }
        if (i < segmentEnd) {
            NormalizeAlignedSegment(dstLocal, srcLocal, i, segmentEnd - i, meanVal, scaleVal, betaVal);
            i = segmentEnd;
        }
    }
    if constexpr (IsSameType<T, float>::value) {
        if (usedScalarSrc) {
            SyncPipe<HardEvent::S_MTE2>();
        }
        if (usedScalarDst) {
            SyncPipe<HardEvent::S_MTE3>();
        }
    }
    return usedScalarDst;
}

template <typename T, uint32_t schMode>
__aicore__ inline void GroupNorm<T, schMode>::NormalizeAndCopyOut(uint64_t groupOffset, uint32_t channelBase,
                                                                  uint64_t dataCount, float meanVal, float rstdVal)
{
    for (uint64_t offset = 0; offset < dataCount; offset += tilingData.tileLength) {
        uint64_t currentCount64 = tilingData.tileLength;
        if (offset + currentCount64 > dataCount) {
            currentCount64 = dataCount - offset;
        }
        uint32_t currentCount = static_cast<uint32_t>(currentCount64);
        LocalTensor<T> xLocal = inQueue.AllocTensor<T>();
        LocalTensor<T> yLocal = outQueue.AllocTensor<T>();
        CopyInPad(xLocal, groupOffset + offset, currentCount);
        inQueue.EnQue(xLocal);
        xLocal = inQueue.DeQue<T>();

        bool usedScalarDst = false;
        if constexpr (IsSameType<T, float>::value) {
            usedScalarDst = NormalizeFloatTile(xLocal, yLocal, offset, channelBase, currentCount, meanVal, rstdVal);
        } else {
            LocalTensor<float> xFloat = xFloatBuf.Get<float>();
            LocalTensor<float> yFloat = yFloatBuf.Get<float>();
            Cast(xFloat, xLocal, RoundMode::CAST_NONE, currentCount);
            PipeBarrier<PIPE_V>();
            usedScalarDst = NormalizeFloatTile(xFloat, yFloat, offset, channelBase, currentCount, meanVal, rstdVal);
            Cast(yLocal, yFloat, RoundMode::CAST_ROUND, currentCount);
        }
        outQueue.EnQue(yLocal);
        yLocal = outQueue.DeQue<T>();
        CopyOutPad(yGm, groupOffset + offset, yLocal, currentCount);
        if constexpr (IsSameType<T, float>::value) {
            if (usedScalarDst) {
                SyncPipe<HardEvent::MTE3_S>();
            }
        }
        inQueue.FreeTensor(xLocal);
        outQueue.FreeTensor(yLocal);
    }
}

} // namespace GroupNormKernel

#endif // EXPERIMENTAL_NORM_GROUP_NORM_KERNEL_IMPL_H_
