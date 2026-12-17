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
 * \file qbmm_int4_to_int8_preprocess.h
 * \brief Preprocess class for converting int4 inputs (x1, x2) to int8 before matrix multiplication.
 *        Core splitting: cores are split between x1 and x2 by m:n ratio.
 *        Each core processes ONLY x1 or x2.
 *        Single-core fallback: when only one AIV is available (Ascend960, AIC:AIV = 1:1,
 *        blockDim == 1), the sole AIV converts x1 and then x2 serially.
 *        Pipeline: CopyIn -> Compute (int4->half->int8) -> CopyOut
 */

#pragma once

#include "../quant_batch_matmul_v3_base.h"
#include "quant_batch_matmul_v3_tiling_data.h"

using namespace AscendC;

namespace {
constexpr uint64_t ALIGN_SIZE_128 = 128u;
constexpr uint64_t TILE_ELEMS_16K = 16 * 1024u;
constexpr uint32_t ELEM_ALIGN_64 = 64u;
constexpr uint64_t NUM_2 = 2u;
} // namespace

class QbmmInt4ToInt8Preprocess {
public:
    __aicore__ inline QbmmInt4ToInt8Preprocess() {}

    __aicore__ inline void Init(GM_ADDR x1In, GM_ADDR x2In, GM_ADDR workspace, TPipe& pipe, uint64_t m, uint64_t n,
                                uint64_t k, uint64_t batchC);
    __aicore__ inline void Process();

private:
    // ---- bind task[taskIdx] to this core's global tensors and refresh blockLength_ ----
    __aicore__ inline void BindTask(uint32_t taskIdx);
    __aicore__ inline void CopyIn(uint64_t progress, uint32_t currentNum);
    __aicore__ inline void Compute(uint32_t currentNum);
    __aicore__ inline void CopyOut(uint64_t progress, uint32_t currentNum);

private:
    // Queues
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueInt4_;
    TQue<QuePosition::VECCALC, BUFFER_NUM> computeQueueHalf_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueInt8_;

    GlobalTensor<int8_t> srcInt4Global_;
    GlobalTensor<int8_t> dstInt8Global_;

    // Task list: multi-core -> 1 task per core (its own 64-aligned slice of x1 or x2);
    // single AIV (totalCores <= 1, Ascend960) -> 2 tasks, x1 and x2 converted serially.
    __gm__ int8_t* taskSrc_[2];
    __gm__ int8_t* taskDst_[2];
    uint64_t taskElems_[2];    // ceil64-aligned per-task element count, drives the loop/CopyOut
    uint64_t taskEffElems_[2]; // valid (non-aligned) per-task element count, bounds GM reads
    uint32_t taskNum_ = 0;

    uint64_t blockLength_ = 0; // element count of the currently bound task (int8 semantics, 64-aligned)
    uint64_t effElems_ = 0;    // valid element count of the currently bound task, bounds GM reads
    uint32_t ubLength_ = 0;
};

__aicore__ inline void QbmmInt4ToInt8Preprocess::Init(GM_ADDR x1In, GM_ADDR x2In, GM_ADDR workspace, TPipe& pipe,
                                                      uint64_t m, uint64_t n, uint64_t k, uint64_t batchC)
{
    uint64_t x1TotalElems = batchC * m * k;
    uint64_t x2TotalElems = k * n;

    GM_ADDR x1Out = workspace;
    GM_ADDR x2Out = workspace + DequantBmm::Align(x1TotalElems * sizeof(int8_t), ALIGN_SIZE_128);

    // ---- core assignment by m:n ratio ----
    uint64_t totalCores = GetBlockNum();
    if ASCEND_IS_AIV {
        totalCores = totalCores * GetTaskRation();
    }

    if (totalCores <= 1) {
        // Ascend960 (AIC:AIV = 1:1): with blockDim == 1 only one AIV enters this preprocess and
        // the m:n split cannot cover both x1 and x2. Bind both matrices to this core and convert
        // them serially, regardless of the GetBlockIdx() value it happens to observe.
        taskSrc_[0] = (__gm__ int8_t*)x1In;
        taskDst_[0] = (__gm__ int8_t*)x1Out;
        taskElems_[0] = x1TotalElems;
        taskEffElems_[0] = x1TotalElems;
        taskSrc_[1] = (__gm__ int8_t*)x2In;
        taskDst_[1] = (__gm__ int8_t*)x2Out;
        taskElems_[1] = x2TotalElems;
        taskEffElems_[1] = x2TotalElems;
        taskNum_ = 2;
    } else {
        uint64_t coresForX1 = (totalCores * batchC * m + (batchC * m + n) / NUM_2) / (batchC * m + n);
        if (coresForX1 < 1)
            coresForX1 = 1;
        if (coresForX1 >= totalCores)
            coresForX1 = totalCores - 1;

        uint64_t coreIdx = GetBlockIdx();
        if (coreIdx >= totalCores) {
            taskNum_ = 0; // redundant core: nothing to convert
            return;
        }
        bool isX1Core = (coreIdx < coresForX1);

        // ---- compute this core's element range ----
        uint64_t totalElems = isX1Core ? x1TotalElems : x2TotalElems;
        uint64_t groupCores = isX1Core ? coresForX1 : totalCores - coresForX1;
        uint64_t localId = isX1Core ? coreIdx : coreIdx - coresForX1;

        uint64_t totalBlocks = DequantBmm::Align(totalElems, static_cast<uint64_t>(ELEM_ALIGN_64));
        uint64_t numChunks = totalBlocks / ELEM_ALIGN_64;
        uint64_t baseChunks = numChunks / groupCores;
        uint64_t remainChunks = numChunks % groupCores;

        uint64_t chunkStart = localId * baseChunks + DequantBmm::Min(localId, remainChunks);
        uint64_t chunkEnd = chunkStart + baseChunks + (localId < remainChunks ? 1u : 0u);

        uint64_t elemStart = chunkStart * ELEM_ALIGN_64;
        uint64_t elemEnd = chunkEnd * ELEM_ALIGN_64;

        taskSrc_[0] = (isX1Core ? (__gm__ int8_t*)x1In : (__gm__ int8_t*)x2In) + elemStart / NUM_2;
        taskDst_[0] = (isX1Core ? (__gm__ int8_t*)x1Out : (__gm__ int8_t*)x2Out) + elemStart;
        taskElems_[0] = elemEnd - elemStart;
        // The last chunk of the last core may extend past the valid elements (ceil64); record
        // the valid count so CopyIn never reads the input GM beyond it.
        taskEffElems_[0] = (elemEnd > totalElems ? totalElems : elemEnd) - elemStart;
        taskNum_ = 1;
    }

    // ---- ub budget over the largest bound task; queues are initialized once and reused across tasks ----
    uint64_t maxElems = 0;
    for (uint32_t t = 0; t < taskNum_; t++) {
        maxElems = DequantBmm::Max(maxElems, taskElems_[t]);
    }
    uint64_t tileSize = DequantBmm::Min(maxElems, TILE_ELEMS_16K);
    uint64_t alignUb = DequantBmm::Align(tileSize, static_cast<uint64_t>(ELEM_ALIGN_64));
    ubLength_ = DequantBmm::Max(ELEM_ALIGN_64, static_cast<uint32_t>(alignUb));

    // ---- init queues ----
    pipe.InitBuffer(inQueueInt4_, BUFFER_NUM, static_cast<uint32_t>(ubLength_) / NUM_2);
    pipe.InitBuffer(computeQueueHalf_, BUFFER_NUM, static_cast<uint32_t>(ubLength_) * sizeof(half));
    pipe.InitBuffer(outQueueInt8_, BUFFER_NUM, static_cast<uint32_t>(ubLength_) * sizeof(int8_t));
}

__aicore__ inline void QbmmInt4ToInt8Preprocess::BindTask(uint32_t taskIdx)
{
    // 64-align up so the loop/CopyOut keep the same FloorAlign/ELEM_ALIGN_64 behavior as the
    // multi-core path; the padded output tail stays inside the 128-aligned workspace layout.
    // Input-side reads are bounded by effElems_ (see CopyIn), not by the aligned length.
    blockLength_ = DequantBmm::Align(taskElems_[taskIdx], static_cast<uint64_t>(ELEM_ALIGN_64));
    effElems_ = taskEffElems_[taskIdx];
    srcInt4Global_.SetGlobalBuffer(taskSrc_[taskIdx], effElems_ / NUM_2);
    dstInt8Global_.SetGlobalBuffer(taskDst_[taskIdx], blockLength_);
}

__aicore__ inline void QbmmInt4ToInt8Preprocess::Process()
{
    for (uint32_t t = 0; t < taskNum_; t++) {
        BindTask(t);
        if (blockLength_ == 0)
            continue;

        uint64_t loopCount = DequantBmm::CeilDiv(blockLength_, static_cast<uint64_t>(ubLength_));
        for (uint64_t i = 0; i < loopCount; i++) {
            uint64_t remaining = blockLength_ - ubLength_ * i;
            uint32_t currentNum = static_cast<uint32_t>(DequantBmm::Min(remaining, static_cast<uint64_t>(ubLength_)));

            currentNum = DequantBmm::FloorAlign(currentNum, ELEM_ALIGN_64);
            if (currentNum == 0)
                break;

            CopyIn(i, currentNum);
            Compute(currentNum);
            CopyOut(i, currentNum);
        }
    }
}

__aicore__ inline void QbmmInt4ToInt8Preprocess::CopyIn(uint64_t progress, uint32_t currentNum)
{
    LocalTensor<int8_t> int4Local = inQueueInt4_.AllocTensor<int8_t>();
    // Copy strictly the valid packed bytes of this chunk and zero-pad the aligned tail inside
    // UB: INT4 inputs are only guaranteed even on the last axis (e.g. m=1, k=66 -> 33B), so the
    // 64-aligned compute length must never be read from the input GM. Padded 0x00 nibbles
    // convert to int8 0 and land in the 128B-aligned workspace padding, out of the matmul's
    // valid region.
    uint64_t validElems = progress * ubLength_ >= effElems_ ? 0 : effElems_ - progress * ubLength_;
    uint32_t validBytes = static_cast<uint32_t>(DequantBmm::Min(validElems, static_cast<uint64_t>(currentNum))) / NUM_2;
    if (validBytes == currentNum / NUM_2) {
        DataCopy(int4Local, srcInt4Global_[progress * ubLength_ / NUM_2], validBytes);
    } else {
        DataCopyExtParams copyParams{1, validBytes, 0, 0, 0};
        DataCopyPadExtParams<int8_t> padParams{true, 0, static_cast<uint8_t>(currentNum / NUM_2 - validBytes),
                                               static_cast<int8_t>(0)};
        DataCopyPad(int4Local, srcInt4Global_[progress * ubLength_ / NUM_2], copyParams, padParams);
    }
    inQueueInt4_.EnQue<int8_t>(int4Local);
}

__aicore__ inline void QbmmInt4ToInt8Preprocess::Compute(uint32_t currentNum)
{
    LocalTensor<int8_t> int4Local = inQueueInt4_.DeQue<int8_t>();
    LocalTensor<int4b_t> int4View = int4Local.ReinterpretCast<int4b_t>();

    // ---- int4 -> half ----
    LocalTensor<half> halfLocal = computeQueueHalf_.AllocTensor<half>();
    Cast<half, int4b_t>(halfLocal, int4View, RoundMode::CAST_NONE, static_cast<uint32_t>(currentNum));
    inQueueInt4_.FreeTensor(int4Local);
    computeQueueHalf_.EnQue<half>(halfLocal);

    // ---- half -> int8 ----
    LocalTensor<half> halfSrc = computeQueueHalf_.DeQue<half>();
    LocalTensor<int8_t> int8Local = outQueueInt8_.AllocTensor<int8_t>();
    Cast<int8_t, half>(int8Local, halfSrc, RoundMode::CAST_ROUND, static_cast<uint32_t>(currentNum));
    computeQueueHalf_.FreeTensor(halfSrc);
    outQueueInt8_.EnQue<int8_t>(int8Local);
}

__aicore__ inline void QbmmInt4ToInt8Preprocess::CopyOut(uint64_t progress, uint32_t currentNum)
{
    LocalTensor<int8_t> int8Local = outQueueInt8_.DeQue<int8_t>();
    DataCopy(dstInt8Global_[progress * ubLength_], int8Local, static_cast<uint32_t>(currentNum * sizeof(int8_t)));
    outQueueInt8_.FreeTensor(int8Local);
}
