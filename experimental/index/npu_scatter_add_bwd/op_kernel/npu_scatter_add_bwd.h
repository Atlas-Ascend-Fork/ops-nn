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
 * \file npu_scatter_add_bwd.h
 * \brief NpuScatterAddBwd kernel 实现：按行计算 x_grad 与 s_grad
 */
#ifndef _NPU_SCATTER_ADD_BWD_H_
#define _NPU_SCATTER_ADD_BWD_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace AscendC;

namespace NpuScatterAddBwdKernel {

constexpr uint32_t REDUCE_REPEAT_FLOATS = 64U;
constexpr uint32_t UB_ALIGN_BYTES = 32U;

__aicore__ inline uint32_t CalcReduceWorkBytes(uint32_t alignHiddenState)
{
    const uint32_t repeats = (alignHiddenState + REDUCE_REPEAT_FLOATS - 1U) / REDUCE_REPEAT_FLOATS;
    const uint32_t rawBytes = repeats * static_cast<uint32_t>(sizeof(float));
    return ((rawBytes + UB_ALIGN_BYTES - 1U) / UB_ALIGN_BYTES) * UB_ALIGN_BYTES;
}

template <typename DataType>
class NpuScatterAddBwd {
public:
    __aicore__ NpuScatterAddBwd(const NpuScatterAddBwdTilingData& tiling, GM_ADDR yGrad, GM_ADDR x, GM_ADDR s,
                                GM_ADDR indices, GM_ADDR xGrad, GM_ADDR sGrad, GM_ADDR workspace)
        : tiling_(tiling)
    {
        (void)workspace;
        rowsPerCore_ = tiling.rowsPerCore;
        totalRows_ = tiling.totalRows;
        hiddenState_ = tiling.hiddenState;
        alignHiddenState_ = tiling.alignHiddenState;
        useCoreNum_ = tiling.usedCoreNum;

        if (rowsPerCore_ == 0U || totalRows_ == 0U || hiddenState_ == 0U || alignHiddenState_ < hiddenState_ ||
            useCoreNum_ == 0U) {
            return;
        }
        valid_ = true;
        workBufBytes_ = CalcReduceWorkBytes(alignHiddenState_);

        yGradGm_.SetGlobalBuffer((__gm__ DataType*)(yGrad));
        xGm_.SetGlobalBuffer((__gm__ DataType*)(x));
        sGm_.SetGlobalBuffer((__gm__ DataType*)(s));
        indicesGm_.SetGlobalBuffer((__gm__ int*)(indices));
        xGradGm_.SetGlobalBuffer((__gm__ DataType*)xGrad);
        sGradGm_.SetGlobalBuffer((__gm__ DataType*)(sGrad));

        InitBuffers();
    }

    __aicore__ void ProcessTask(uint64_t startRow, uint64_t endRow)
    {
        if (startRow >= endRow) {
            return;
        }

        const TEventID mte3ToMte2 = pipe_.AllocEventID<HardEvent::MTE3_MTE2>();
        bool hasPendingMte3 = false;
        for (uint64_t row = startRow; row < endRow; ++row) {
            if (hasPendingMte3) {
                WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2);
                hasPendingMte3 = false;
            }
            if (ProcessSingleRow(row)) {
                if (row + 1ULL < endRow) {
                    SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2);
                    hasPendingMte3 = true;
                }
            }
        }
        pipe_.ReleaseEventID<HardEvent::MTE3_MTE2>(mte3ToMte2);
    }

    __aicore__ void Process()
    {
        if (!valid_) {
            return;
        }
        if ASCEND_IS_AIV {
            const uint64_t startRow = static_cast<uint64_t>(GetBlockIdx()) * static_cast<uint64_t>(rowsPerCore_);
            uint64_t endRow = startRow + static_cast<uint64_t>(rowsPerCore_);
            if (endRow > static_cast<uint64_t>(totalRows_)) {
                endRow = static_cast<uint64_t>(totalRows_);
            }
            ProcessTask(startRow, endRow);
        }
    }

private:
    template <HardEvent EVENT>
    __aicore__ inline void SyncHardEvent()
    {
        const TEventID eventId = pipe_.AllocEventID<EVENT>();
        SetFlag<EVENT>(eventId);
        WaitFlag<EVENT>(eventId);
        pipe_.ReleaseEventID<EVENT>(eventId);
    }

    __aicore__ inline void InitBuffers()
    {
        pipe_.InitBuffer(yGradBuf_, sizeof(DataType) * alignHiddenState_);
        pipe_.InitBuffer(xBuf_, sizeof(DataType) * alignHiddenState_);
        pipe_.InitBuffer(yGradFp32Buf_, sizeof(float) * alignHiddenState_);
        pipe_.InitBuffer(xFp32Buf_, sizeof(float) * alignHiddenState_);
        pipe_.InitBuffer(xGradFp32Buf_, sizeof(float) * alignHiddenState_);
        pipe_.InitBuffer(sGradFp32Buf_, sizeof(float) * alignHiddenState_);
        pipe_.InitBuffer(xGradBuf_, sizeof(DataType) * alignHiddenState_);
        pipe_.InitBuffer(sGradBuf_, sizeof(DataType) * alignHiddenState_);
        pipe_.InitBuffer(workBuf_, workBufBytes_);
    }

    __aicore__ inline float ReadScaleValue(uint64_t sIdx)
    {
        if constexpr (std::is_same<DataType, bfloat16_t>::value) {
            return ToFloat(sGm_[sIdx].GetValue(0));
        }
        return static_cast<float>(sGm_[sIdx].GetValue(0));
    }

    __aicore__ inline bool ProcessSingleRow(uint64_t row)
    {
        const int64_t yIdxRaw = static_cast<int64_t>(indicesGm_.GetValue(row));
        if (yIdxRaw < 0) {
            return false;
        }
        const uint64_t yOffset = static_cast<uint64_t>(yIdxRaw) * static_cast<uint64_t>(hiddenState_);
        const uint64_t xOffset = row * static_cast<uint64_t>(hiddenState_);
        const uint32_t rowBytes = static_cast<uint32_t>(hiddenState_ * sizeof(DataType));

        yGradLocal_ = yGradBuf_.Get<DataType>(alignHiddenState_);
        DataCopyPad(yGradLocal_, yGradGm_[yOffset], {static_cast<uint16_t>(1), rowBytes, 0, 0, 0}, {false, 0, 0, 0});
        xLocal_ = xBuf_.Get<DataType>(alignHiddenState_);
        DataCopyPad(xLocal_, xGm_[xOffset], {static_cast<uint16_t>(1), rowBytes, 0, 0, 0}, {false, 0, 0, 0});

        const float sFp32 = ReadScaleValue(row);
        SyncHardEvent<HardEvent::MTE2_V>();

        ComputeRowGrads(sFp32);
        SyncHardEvent<HardEvent::V_MTE3>();

        DataCopyPad(xGradGm_[xOffset], xGradLocal_, {static_cast<uint16_t>(1), rowBytes, 0, 0, 0});
        DataCopyPad(sGradGm_[row], sGradLocal_,
                    {static_cast<uint16_t>(1), static_cast<uint32_t>(sizeof(DataType)), 0, 0, 0});
        return true;
    }

    __aicore__ inline void ComputeRowGrads(float sFp32)
    {
        yGradFp32Local_ = yGradFp32Buf_.Get<float>(alignHiddenState_);
        xFp32Local_ = xFp32Buf_.Get<float>(alignHiddenState_);
        Cast(yGradFp32Local_, yGradLocal_, RoundMode::CAST_NONE, alignHiddenState_);
        Cast(xFp32Local_, xLocal_, RoundMode::CAST_NONE, alignHiddenState_);
        PipeBarrier<PIPE_V>();

        Mul(xFp32Local_, xFp32Local_, yGradFp32Local_, alignHiddenState_);
        PipeBarrier<PIPE_V>();

        sGradFp32Local_ = sGradFp32Buf_.Get<float>(alignHiddenState_);
        workLocal_ = workBuf_.Get<float>(workBufBytes_ / static_cast<uint32_t>(sizeof(float)));
        ReduceSum(sGradFp32Local_, xFp32Local_, workLocal_, hiddenState_);
        PipeBarrier<PIPE_V>();

        xGradFp32Local_ = xGradFp32Buf_.Get<float>(alignHiddenState_);
        Muls(xGradFp32Local_, yGradFp32Local_, sFp32, hiddenState_);
        PipeBarrier<PIPE_V>();

        xGradLocal_ = xGradBuf_.Get<DataType>(alignHiddenState_);
        sGradLocal_ = sGradBuf_.Get<DataType>(alignHiddenState_);
        Cast(xGradLocal_, xGradFp32Local_, RoundMode::CAST_RINT, alignHiddenState_);
        Cast(sGradLocal_, sGradFp32Local_, RoundMode::CAST_RINT, 1);
        PipeBarrier<PIPE_V>();
    }

private:
    TPipe pipe_;
    const NpuScatterAddBwdTilingData& tiling_;

    GlobalTensor<DataType> yGradGm_;
    GlobalTensor<DataType> xGm_;
    GlobalTensor<DataType> sGm_;
    GlobalTensor<int> indicesGm_;
    GlobalTensor<DataType> xGradGm_;
    GlobalTensor<DataType> sGradGm_;

    TBuf<> yGradBuf_;
    TBuf<> xBuf_;
    TBuf<> yGradFp32Buf_;
    TBuf<> xFp32Buf_;
    TBuf<> xGradFp32Buf_;
    TBuf<> sGradFp32Buf_;
    TBuf<> xGradBuf_;
    TBuf<> sGradBuf_;
    TBuf<> workBuf_;

    LocalTensor<DataType> yGradLocal_;
    LocalTensor<DataType> xLocal_;
    LocalTensor<float> yGradFp32Local_;
    LocalTensor<float> xFp32Local_;
    LocalTensor<float> xGradFp32Local_;
    LocalTensor<float> sGradFp32Local_;
    LocalTensor<DataType> xGradLocal_;
    LocalTensor<DataType> sGradLocal_;
    LocalTensor<float> workLocal_;

    uint32_t rowsPerCore_ = 0U;
    uint32_t totalRows_ = 0U;
    uint32_t hiddenState_ = 0U;
    uint32_t alignHiddenState_ = 0U;
    uint32_t useCoreNum_ = 0U;
    uint32_t workBufBytes_ = UB_ALIGN_BYTES;
    bool valid_ = false;
};

} // namespace NpuScatterAddBwdKernel

#endif // _NPU_SCATTER_ADD_BWD_H_
