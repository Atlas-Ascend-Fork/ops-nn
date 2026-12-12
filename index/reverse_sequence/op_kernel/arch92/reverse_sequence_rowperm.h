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
 * \file reverse_sequence_rowperm.h
 * \brief arch92 (ascend960dt/pr) 专属行置换模板:
 *        POST(最内连续段)≥8KB 的大 shape 形态, out 行 (s,b) = in 行 (perm_b(s), b),
 *        整行按 chunk 连续 GM 搬入/搬出(VECIN/VECOUT 双缓冲中继), 无 UB 计算;
 *        sDim==1 时整体恒等搬运(pureCopy), 不读 seqlen。
 *        工作单元 = (行, 行内 chunk), 按 core 均分; 连续单元共享行, seqlen 逐行读取。
 */

#ifndef REVERSE_SEQUENCE_ROWPERM_KERNEL_H_
#define REVERSE_SEQUENCE_ROWPERM_KERNEL_H_

#include "kernel_operator.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "../arch35/reverse_sequence_struct.h"

namespace ReverseSequence {

using namespace AscendC;

static constexpr int64_t RP_BUFFER_NUM = 2;

template <typename T, typename SeqType>
class ReverseSequenceRowPerm {
public:
    __aicore__ inline ReverseSequenceRowPerm(TPipe* pipe, const ReverseSequenceRowPermTilingData* tilingData)
        : pipe_(pipe), tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR seqLengths, GM_ADDR y);
    __aicore__ inline void Process();

private:
    TPipe* pipe_;
    const ReverseSequenceRowPermTilingData* tilingData_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, RP_BUFFER_NUM> dataQueue_;
    GlobalTensor<T> xGm_;
    GlobalTensor<SeqType> seqGm_;
    GlobalTensor<T> yGm_;
};

template <typename T, typename SeqType>
__aicore__ inline void ReverseSequenceRowPerm<T, SeqType>::Init(GM_ADDR x, GM_ADDR seqLengths, GM_ADDR y)
{
    xGm_.SetGlobalBuffer((__gm__ T*)x);
    seqGm_.SetGlobalBuffer((__gm__ SeqType*)seqLengths);
    yGm_.SetGlobalBuffer((__gm__ T*)y);
    pipe_->InitBuffer(dataQueue_, RP_BUFFER_NUM, tilingData_->chunkElems * static_cast<int64_t>(sizeof(T)));
}

template <typename T, typename SeqType>
__aicore__ inline void ReverseSequenceRowPerm<T, SeqType>::Process()
{
    if (GetBlockIdx() >= tilingData_->usedCoreNum) {
        return;
    }
    int64_t startIdx = 0;
    int64_t endIdx = 0;
    if (GetBlockIdx() < tilingData_->blockTail) {
        startIdx = GetBlockIdx() * (tilingData_->blockFactor + 1);
        endIdx = startIdx + tilingData_->blockFactor + 1;
    } else {
        startIdx = GetBlockIdx() * tilingData_->blockFactor + tilingData_->blockTail;
        endIdx = startIdx + tilingData_->blockFactor;
    }
    const int64_t aLenElems = tilingData_->aLenElems;
    const int64_t chunksPerRow = tilingData_->chunksPerRow;
    const int64_t chunkElems = tilingData_->chunkElems;
    const int64_t dtypeSize = tilingData_->dtypeSize;
    int64_t lastB = -1;
    int64_t lastSeqLen = 0;
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyExtParams copyExtParams;
    copyExtParams.blockCount = 1;
    copyExtParams.srcStride = 0;
    copyExtParams.dstStride = 0;
    for (int64_t loopIdx = startIdx; loopIdx < endIdx; loopIdx++) {
        int64_t row = loopIdx / chunksPerRow;
        int64_t chunk = loopIdx - row * chunksPerRow;
        int64_t srcRow = row;
        if (tilingData_->pureCopy == 0) {
            int64_t s = (row / tilingData_->sStride) % tilingData_->sDim;
            int64_t b = (row / tilingData_->bStride) % tilingData_->bDim;
            if (b != lastB) {
                int64_t seqLen = static_cast<int64_t>(seqGm_.GetValue(b));
                if (seqLen <= 1) {
                    seqLen = 0;
                }
                if (seqLen > tilingData_->sDim) {
                    seqLen = tilingData_->sDim;
                }
                lastB = b;
                lastSeqLen = seqLen;
            }
            // L<=1 钳位为 0 后 srcS==s; L>sDim 钳位为 sDim
            int64_t srcS = (s < lastSeqLen) ? (lastSeqLen - 1 - s) : s;
            srcRow = row + (srcS - s) * tilingData_->sStride;
        }
        int64_t offElems = chunk * chunkElems;
        int64_t lenElems = aLenElems - offElems;
        if (lenElems > chunkElems) {
            lenElems = chunkElems;
        }
        if (lenElems <= 0) {
            continue;
        }
        copyExtParams.blockLen = lenElems * dtypeSize;
        LocalTensor<T> xLocal = dataQueue_.AllocTensor<T>();
        DataCopyPad(xLocal, xGm_[srcRow * aLenElems + offElems], copyExtParams, padParams);
        dataQueue_.EnQue<T>(xLocal);
        LocalTensor<T> yLocal = dataQueue_.DeQue<T>();
        DataCopyPad(yGm_[row * aLenElems + offElems], yLocal, copyExtParams);
        dataQueue_.FreeTensor(yLocal);
    }
}

} // namespace ReverseSequence

#endif // REVERSE_SEQUENCE_ROWPERM_KERNEL_H_
