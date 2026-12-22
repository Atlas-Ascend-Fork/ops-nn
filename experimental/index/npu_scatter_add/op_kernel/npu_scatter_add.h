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
 * \file npu_scatter_add.h
 * \brief NpuScatterAdd kernel 实现：按 sort_idx 排序遍历，workspace 缓存同一目标行的累加中间结果
 */
#ifndef _NPU_SCATTER_ADD_H_
#define _NPU_SCATTER_ADD_H_

#include <cstdint>
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace AscendC;

namespace NpuScatterAddKernel {

template <typename DataType, bool WithScale = true, bool UseHighPrecision = false>
class NpuScatterAdd {
public:
    __aicore__ NpuScatterAdd(const NpuScatterAddTilingData& tiling, GM_ADDR x, GM_ADDR y, GM_ADDR s, GM_ADDR indices,
                             GM_ADDR sortIdx, GM_ADDR validTokenNum, GM_ADDR workspace)
        : tiling_(tiling)
    {
        total_rows_ = tiling.totalRows;
        x_rows_ = tiling.totalRows;
        y_rows_ = tiling.yRows;
        hidden_state_ = tiling.hiddenState;
        align_hidden_state_ = tiling.alignHiddenState;
        use_core_num_ = tiling.usedCoreNum;
        reduce_row_id_ = -1;

        if (use_core_num_ == 0U || hidden_state_ == 0U || align_hidden_state_ < hidden_state_ || y_rows_ == 0U) {
            return;
        }
        if (tiling_.withValid != 0) {
            GlobalTensor<int32_t> validNumTensor;
            validNumTensor.SetGlobalBuffer((__gm__ int32_t*)(validTokenNum));
            const int32_t validRaw = validNumTensor.GetValue(0);
            if (validRaw <= 0) {
                total_rows_ = 0U;
            } else {
                const uint32_t validU32 = static_cast<uint32_t>(validRaw);
                total_rows_ = (validU32 < total_rows_) ? validU32 : total_rows_;
            }
        }
        valid_ = true;
        rows_per_core_ = static_cast<uint32_t>((static_cast<uint64_t>(total_rows_) + use_core_num_ - 1ULL) /
                                               use_core_num_);

        InitGlobalAndUbBuffers(x, y, s, indices, sortIdx, workspace);
    }

    __aicore__ void ProcessTask(int64_t startRow, int64_t endRow)
    {
        if (startRow > endRow) {
            return;
        }
        bool hasIdxChange = false;
        const int64_t endSrcIdx = static_cast<int64_t>(sort_idx_gm_.GetValue(static_cast<uint64_t>(endRow)));
        if (endSrcIdx >= 0 && static_cast<uint64_t>(endSrcIdx) < static_cast<uint64_t>(x_rows_)) {
            const int32_t endDstIdx = indices_gm_.GetValue(static_cast<uint64_t>(endSrcIdx));
            if (endDstIdx >= 0 && static_cast<uint64_t>(endDstIdx) < static_cast<uint64_t>(y_rows_)) {
                reduce_row_id_ = endDstIdx;
            }
        }

        const TEventID mte3ToMte2 = pipe_.AllocEventID<HardEvent::MTE3_MTE2>();
        bool hasPendingMte3 = false;
        for (int64_t i = endRow; i >= startRow; --i) {
            if (hasPendingMte3) {
                WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2);
                hasPendingMte3 = false;
            }
            if (ProcessSingleRow(i, endRow, hasIdxChange)) {
                if (i > startRow) {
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
            const uint64_t startRowU = static_cast<uint64_t>(GetBlockIdx()) * static_cast<uint64_t>(rows_per_core_);
            uint64_t endRowExcl = startRowU + static_cast<uint64_t>(rows_per_core_);
            if (endRowExcl > static_cast<uint64_t>(total_rows_)) {
                endRowExcl = static_cast<uint64_t>(total_rows_);
            }
            if (startRowU < endRowExcl) {
                ProcessTask(static_cast<int64_t>(startRowU), static_cast<int64_t>(endRowExcl - 1ULL));
            }

            reduce_row_id_local_ = reduce_row_id_buf_.Get<int32_t>();
            reduce_row_id_local_.SetValue(0, reduce_row_id_);
            SyncHardEvent<HardEvent::S_MTE3>();
            DataCopyPad(token_idx_gm_[GetBlockIdx()], reduce_row_id_local_,
                        {static_cast<uint16_t>(1), static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0});
            SyncHardEvent<HardEvent::MTE3_S>();

            SyncAll();
            SyncHardEvent<HardEvent::S_MTE2>();
            if (GetBlockIdx() == 0) {
                ReduceAcrossCores();
            }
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

    __aicore__ inline void InitGlobalAndUbBuffers(GM_ADDR x, GM_ADDR y, GM_ADDR s, GM_ADDR indices, GM_ADDR sortIdx,
                                                  GM_ADDR workspace)
    {
        x_gm_.SetGlobalBuffer((__gm__ DataType*)(x));
        y_gm_.SetGlobalBuffer((__gm__ DataType*)(y));
        if constexpr (WithScale) {
            s_gm_.SetGlobalBuffer((__gm__ DataType*)(s));
        }
        indices_gm_.SetGlobalBuffer((__gm__ int32_t*)(indices));
        sort_idx_gm_.SetGlobalBuffer((__gm__ int32_t*)(sortIdx));

        const uint64_t reduceOffset = static_cast<uint64_t>(GetBlockIdx()) * sizeof(DataType) * align_hidden_state_;
        const uint64_t tokenOffset = static_cast<uint64_t>(sizeof(DataType)) * align_hidden_state_ * use_core_num_;
        reduce_gm_.SetGlobalBuffer((__gm__ DataType*)(workspace + reduceOffset));
        token_idx_gm_.SetGlobalBuffer((__gm__ int32_t*)(workspace + tokenOffset));

        pipe_.InitBuffer(x_buf_, sizeof(DataType) * align_hidden_state_);
        pipe_.InitBuffer(y_buf_, sizeof(DataType) * align_hidden_state_);
        pipe_.InitBuffer(reduce_buf_, sizeof(DataType) * align_hidden_state_);
        pipe_.InitBuffer(x_fp32_buf_, sizeof(float) * align_hidden_state_);
        pipe_.InitBuffer(y_fp32_buf_, sizeof(float) * align_hidden_state_);
        pipe_.InitBuffer(reduce_fp32_buf_, sizeof(float) * align_hidden_state_);
        pipe_.InitBuffer(reduce_row_id_buf_, 32);
    }

    __aicore__ inline float ReadScaleValue(uint64_t srcIdx)
    {
        if constexpr (std::is_same<DataType, bfloat16_t>::value) {
            return ToFloat(s_gm_[srcIdx].GetValue(0));
        }
        return static_cast<float>(s_gm_[srcIdx].GetValue(0));
    }

    __aicore__ inline bool ProcessSingleRow(int64_t row, int64_t endRow, bool& hasIdxChange)
    {
        const int64_t srcIdxRaw = static_cast<int64_t>(sort_idx_gm_.GetValue(static_cast<uint64_t>(row)));
        if (srcIdxRaw < 0 || static_cast<uint64_t>(srcIdxRaw) >= static_cast<uint64_t>(x_rows_)) {
            return false;
        }
        const int64_t dstIdxRaw = static_cast<int64_t>(indices_gm_.GetValue(static_cast<uint64_t>(srcIdxRaw)));
        if (dstIdxRaw < 0 || static_cast<uint64_t>(dstIdxRaw) >= static_cast<uint64_t>(y_rows_)) {
            return false;
        }
        if (dstIdxRaw != static_cast<int64_t>(reduce_row_id_)) {
            hasIdxChange = true;
        }

        const uint64_t srcOffset = static_cast<uint64_t>(srcIdxRaw) * static_cast<uint64_t>(hidden_state_);
        const uint64_t dstOffset = static_cast<uint64_t>(dstIdxRaw) * static_cast<uint64_t>(hidden_state_);
        const uint32_t rowBytes = static_cast<uint32_t>(hidden_state_ * sizeof(DataType));
        const uint8_t padElems = static_cast<uint8_t>(align_hidden_state_ - hidden_state_);

        x_local_ = x_buf_.Get<DataType>(align_hidden_state_);
        y_local_ = y_buf_.Get<DataType>(align_hidden_state_);
        DataCopyPad(x_local_, x_gm_[srcOffset], {static_cast<uint16_t>(1), rowBytes, 0, 0, 0}, {false, 0, 0, 0});
        if (row != endRow) {
            const DataCopyPadExtParams<DataType> padParams{padElems != 0U, 0U, padElems, static_cast<DataType>(0)};
            if (!hasIdxChange) {
                DataCopyPad(y_local_, reduce_gm_, {static_cast<uint16_t>(1), rowBytes, 0, 0, 0}, padParams);
            } else {
                DataCopyPad(y_local_, y_gm_[dstOffset], {static_cast<uint16_t>(1), rowBytes, 0, 0, 0}, padParams);
            }
        }
        SyncHardEvent<HardEvent::MTE2_V>();

        ComputeRowAccum(row == endRow, static_cast<uint64_t>(srcIdxRaw));
        SyncHardEvent<HardEvent::V_MTE3>();

        const DataCopyExtParams outParams{static_cast<uint16_t>(1), rowBytes, 0, 0, 0};
        if (hasIdxChange) {
            DataCopyPad(y_gm_[dstOffset], y_local_, outParams);
        } else {
            DataCopyPad(reduce_gm_, y_local_, outParams);
        }
        return true;
    }

    __aicore__ inline void ComputeRowAccum(bool isFirstRow, uint64_t srcIdx)
    {
        x_fp32_local_ = x_fp32_buf_.Get<float>(align_hidden_state_);
        y_fp32_local_ = y_fp32_buf_.Get<float>(align_hidden_state_);
        Cast(x_fp32_local_, x_local_, RoundMode::CAST_NONE, align_hidden_state_);
        if (isFirstRow) {
            Duplicate(y_fp32_local_, 0.0f, align_hidden_state_);
        } else {
            Cast(y_fp32_local_, y_local_, RoundMode::CAST_NONE, align_hidden_state_);
        }
        PipeBarrier<PIPE_V>();

        if constexpr (WithScale) {
            const float scaleFp32 = ReadScaleValue(srcIdx);
            Muls(x_fp32_local_, x_fp32_local_, scaleFp32, align_hidden_state_);
            PipeBarrier<PIPE_V>();
            if constexpr (!UseHighPrecision) {
                Cast(x_local_, x_fp32_local_, RoundMode::CAST_RINT, align_hidden_state_);
                PipeBarrier<PIPE_V>();
                Cast(x_fp32_local_, x_local_, RoundMode::CAST_NONE, align_hidden_state_);
                PipeBarrier<PIPE_V>();
            }
        }
        Add(y_fp32_local_, x_fp32_local_, y_fp32_local_, align_hidden_state_);
        PipeBarrier<PIPE_V>();
        Cast(y_local_, y_fp32_local_, RoundMode::CAST_RINT, align_hidden_state_);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ReduceAcrossCores()
    {
        const TEventID mte3ToMte2 = pipe_.AllocEventID<HardEvent::MTE3_MTE2>();
        const uint32_t rowBytes = static_cast<uint32_t>(hidden_state_ * sizeof(DataType));
        bool hasPendingMte3 = false;
        for (uint32_t c = 0U; c < use_core_num_; ++c) {
            const int32_t dstIdx = token_idx_gm_.GetValue(c);
            if (dstIdx < 0 || static_cast<uint64_t>(dstIdx) >= static_cast<uint64_t>(y_rows_)) {
                continue;
            }
            if (hasPendingMte3) {
                WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2);
                hasPendingMte3 = false;
            }
            const uint64_t dstOffset = static_cast<uint64_t>(dstIdx) * static_cast<uint64_t>(hidden_state_);
            const uint64_t reduceGmOffset = static_cast<uint64_t>(c) * static_cast<uint64_t>(align_hidden_state_);
            y_local_ = y_buf_.Get<DataType>(align_hidden_state_);
            reduce_local_ = reduce_buf_.Get<DataType>(align_hidden_state_);
            DataCopyPad(y_local_, y_gm_[dstOffset], {static_cast<uint16_t>(1), rowBytes, 0, 0, 0}, {false, 0, 0, 0});
            DataCopyPad(reduce_local_, reduce_gm_[reduceGmOffset], {static_cast<uint16_t>(1), rowBytes, 0, 0, 0},
                        {false, 0, 0, 0});
            SyncHardEvent<HardEvent::MTE2_V>();

            x_fp32_local_ = x_fp32_buf_.Get<float>(align_hidden_state_);
            y_fp32_local_ = y_fp32_buf_.Get<float>(align_hidden_state_);
            Cast(x_fp32_local_, reduce_local_, RoundMode::CAST_NONE, align_hidden_state_);
            Cast(y_fp32_local_, y_local_, RoundMode::CAST_NONE, align_hidden_state_);
            PipeBarrier<PIPE_V>();
            Add(y_fp32_local_, x_fp32_local_, y_fp32_local_, align_hidden_state_);
            PipeBarrier<PIPE_V>();
            Cast(y_local_, y_fp32_local_, RoundMode::CAST_RINT, align_hidden_state_);
            PipeBarrier<PIPE_V>();

            SyncHardEvent<HardEvent::V_MTE3>();
            DataCopyPad(y_gm_[dstOffset], y_local_, {static_cast<uint16_t>(1), rowBytes, 0, 0, 0});
            SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2);
            hasPendingMte3 = true;
        }
        if (hasPendingMte3) {
            WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2);
        }
        pipe_.ReleaseEventID<HardEvent::MTE3_MTE2>(mte3ToMte2);
    }

private:
    TPipe pipe_;
    const NpuScatterAddTilingData& tiling_;

    GlobalTensor<DataType> x_gm_;
    GlobalTensor<DataType> y_gm_;
    GlobalTensor<DataType> s_gm_;
    GlobalTensor<int32_t> indices_gm_;
    GlobalTensor<int32_t> sort_idx_gm_;
    GlobalTensor<DataType> reduce_gm_;
    GlobalTensor<int32_t> token_idx_gm_;

    TBuf<> x_buf_;
    TBuf<> y_buf_;
    TBuf<> reduce_buf_;
    TBuf<> x_fp32_buf_;
    TBuf<> y_fp32_buf_;
    TBuf<> reduce_fp32_buf_;
    TBuf<> reduce_row_id_buf_;

    LocalTensor<DataType> x_local_;
    LocalTensor<DataType> y_local_;
    LocalTensor<DataType> reduce_local_;
    LocalTensor<float> x_fp32_local_;
    LocalTensor<float> y_fp32_local_;
    LocalTensor<int32_t> reduce_row_id_local_;

    uint32_t rows_per_core_ = 0U;
    uint32_t total_rows_ = 0U;
    uint32_t x_rows_ = 0U;
    uint32_t y_rows_ = 0U;
    uint32_t hidden_state_ = 0U;
    uint32_t align_hidden_state_ = 0U;
    uint32_t use_core_num_ = 0U;
    int32_t reduce_row_id_ = -1;
    bool valid_ = false;
};

} // namespace NpuScatterAddKernel

#endif // _NPU_SCATTER_ADD_H_
