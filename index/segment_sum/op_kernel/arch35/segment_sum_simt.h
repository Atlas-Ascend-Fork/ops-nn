/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SEGMENT_SUM_SIMT_H
#define SEGMENT_SUM_SIMT_H

#include "kernel_operator.h"
#include "../inc/platform.h"
#include "simt_api/common_functions.h"
#include "simt_api/asc_simt.h"
#include "simt_api/asc_fp16.h"
#include "simt_api/asc_bf16.h"
#include "segment_sum_struct.h"
#include "segment_sum_acc_type.h"

namespace SegmentSum {
constexpr uint32_t TMP_ROWS_PER_CORE = 2;
constexpr uint32_t CARRY_ROWS_PER_CORE = 2;
constexpr uint32_t MAX_THREAD_NUM = 2048;
constexpr uint32_t UINT32_MAX_VALUE = 4294967295;
using namespace AscendC;

template <typename TX, typename Index, typename IdxT>
class SegmentSumSimt {
public:
    __aicore__ inline SegmentSumSimt(const SegmentSumSimtTilingData* __restrict tilingData, TPipe* pipe)
        : tilingData_(tilingData), pipe_(pipe){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR segmentIds, GM_ADDR output, GM_ADDR workspace);
    __aicore__ inline void Process();
    __aicore__ inline void CopySegmentIdsIn(LocalTensor<Index> segmentIdsLocal, int64_t offset, int32_t length);
    __aicore__ inline int32_t GetUniqueSegIdCount(uint32_t segmentIdsNum);
    __aicore__ inline void ProcessEachLoop(uint32_t segmentIdsNum, uint64_t baseOffset);
    __aicore__ inline void ProcessEachLoopForDeterminstic(uint32_t segmentIdsNum, uint64_t baseOffset, Index firstId,
                                                          uint32_t loopIdx, bool lastLoop);

private:
    using TAcc = SegmentSumAccType<TX>;
    GlobalTensor<TX> xGm, outputGm, outputGmInit;
    GlobalTensor<TAcc> tmpRowWs;
    TBuf<TPosition::VECCALC> carryBuf_;
    LocalTensor<TAcc> carryLocal;
    GlobalTensor<Index> segmentIdsGm, tmpIdWs;
    TBuf<TPosition::VECCALC> uniqueIdPosBuf_;
    TBuf<TPosition::VECCALC> segmentIdsBuf_;
    TPipe* pipe_;
    const SegmentSumSimtTilingData* tilingData_;
    int32_t loopTimes;
    uint32_t segIds, tailSegIds; // 整/尾循环处理的id个数
    uint32_t threadNum, threadBlock;
    LocalTensor<int32_t> uniqueIdPosLocal;
    LocalTensor<Index> segmentIdsLocalShift, segmentIdsLocal;
    int32_t coreId;
    int32_t coreNum;
};

template <typename TX, typename Index, typename IdxT>
__aicore__ inline void SegmentSumSimt<TX, Index, IdxT>::Init(GM_ADDR x, GM_ADDR segmentIds, GM_ADDR output,
                                                             GM_ADDR workspace)
{
    // common
    coreId = GetBlockIdx();
    coreNum = GetBlockNum();
    xGm.SetGlobalBuffer((__gm__ TX*)(x));
    segmentIdsGm.SetGlobalBuffer((__gm__ Index*)(segmentIds));
    outputGm.SetGlobalBuffer((__gm__ TX*)(output));
    pipe_->InitBuffer(uniqueIdPosBuf_, tilingData_->maxSegIdsInUb * sizeof(Index));
    pipe_->InitBuffer(segmentIdsBuf_, tilingData_->maxSegIdsInUb * sizeof(Index) + platform::GetUbBlockSize());
    // determinstic
    if (tilingData_->isDeterministic == 1) {
        pipe_->InitBuffer(carryBuf_, CARRY_ROWS_PER_CORE * tilingData_->innerDim * sizeof(TAcc));
        carryLocal = carryBuf_.Get<TAcc>();
        tmpIdWs.SetGlobalBuffer((__gm__ Index*)(workspace));
        tmpRowWs.SetGlobalBuffer((__gm__ TAcc*)((__gm__ Index*)workspace + coreNum * TMP_ROWS_PER_CORE));
    }
    // clear
    uint64_t initCoreReal = coreId == (coreNum - 1) ? tilingData_->initNumTailCore : tilingData_->initNumPerCore;
    uint64_t outputGmOffset = coreId * tilingData_->initNumPerCore;
    outputGmInit.SetGlobalBuffer((__gm__ TX*)(output) + outputGmOffset);
    InitGlobalMemory(outputGmInit, initCoreReal, static_cast<TX>(0));
    SyncAll();
}

template <typename TX, typename Index, typename IdxT>
__aicore__ inline void SegmentSumSimt<TX, Index, IdxT>::CopySegmentIdsIn(LocalTensor<Index> segmentIdsLocal,
                                                                         int64_t offset, int32_t length)
{
    DataCopyPadExtParams<Index> dataCopyPadExtParams = {false, 0, 0, 0};
    DataCopyExtParams dataCoptExtParams;
    dataCoptExtParams.blockCount = 1;
    dataCoptExtParams.blockLen = length * sizeof(Index);
    dataCoptExtParams.srcStride = 0;
    dataCoptExtParams.dstStride = 0;

    DataCopyPad(segmentIdsLocal, segmentIdsGm[offset], dataCoptExtParams, dataCopyPadExtParams);
    return;
}

template <typename TX, typename Index, typename IdxT>
__aicore__ inline int32_t SegmentSumSimt<TX, Index, IdxT>::GetUniqueSegIdCount(uint32_t segmentIdsNum)
{
    __ubuf__ Index* segmentIdsAddr = (__ubuf__ Index*)segmentIdsLocalShift.GetPhyAddr();
    __ubuf__ int32_t* segIdsPosAddr = (__ubuf__ int32_t*)uniqueIdPosLocal.GetPhyAddr();
    uint32_t vl = platform::GetVRegSize() / sizeof(Index);
    uint16_t loopCnt = (uint16_t)(ops::CeilDiv(static_cast<uint32_t>(segmentIdsNum), vl));
    uint32_t maskCount = segmentIdsNum;
    uint32_t offset = platform::GetUbBlockSize() / sizeof(Index);
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<int32_t> orderReg;
        AscendC::Reg::RegTensor<int32_t> selReg;
        AscendC::Reg::RegTensor<Index> indicesReg;
        AscendC::Reg::RegTensor<Index> indicesShiftOneReg;
        AscendC::Reg::MaskReg cmpMask;
        AscendC::Reg::MaskReg maskRegUpdate;
        AscendC::Reg::UnalignRegForLoad u0;
        Reg::UnalignRegForStore ureg;
        AscendC::Reg::ClearSpr<AscendC::SpecialPurposeReg::AR>();
        int32_t vciStart = 0;
        for (uint16_t i = 0; i < loopCnt; ++i) {
            vciStart = i * vl;
            auto segIdsOffset = segmentIdsAddr + offset + i * vl;
            AscendC::Reg::Arange(orderReg, vciStart);
            maskRegUpdate = AscendC::Reg::UpdateMask<Index>(maskCount);
            AscendC::Reg::LoadAlign(indicesReg, segIdsOffset);
            AscendC::Reg::LoadUnAlignPre(u0, segIdsOffset - 1);
            AscendC::Reg::LoadUnAlign<Index>(indicesShiftOneReg, u0, segIdsOffset - 1);
            AscendC::Reg::Compare<Index, CMPMODE::NE>(cmpMask, indicesReg, indicesShiftOneReg, maskRegUpdate);

            if constexpr (IsSameType<Index, int64_t>::value) {
                AscendC::Reg::MaskReg maskHalf;
                AscendC::Reg::Pack<AscendC::Reg::HighLowPart::LOWEST>(maskHalf, cmpMask);
                // vSQZ
                AscendC::Reg::Squeeze<int32_t, AscendC::Reg::GatherMaskMode::STORE_REG>(selReg, orderReg, maskHalf);
            } else {
                // vSQZ
                AscendC::Reg::Squeeze<int32_t, AscendC::Reg::GatherMaskMode::STORE_REG>(selReg, orderReg, cmpMask);
            }
            AscendC::Reg::StoreUnAlign<int32_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(segIdsPosAddr, selReg,
                                                                                             ureg);
        }
        AscendC::Reg::StoreUnAlignPost(segIdsPosAddr, ureg);
    }
    return ((AscendC::Reg::GetSpr<AscendC::SpecialPurposeReg::AR>()) / sizeof(int32_t));
}

template <typename TX, typename Index, typename IdxT>
__simt_vf__ __launch_bounds__(MAX_THREAD_NUM) inline void Compute(__gm__ TX* xAddr, __gm__ Index* segmentIdsAddr,
                                                                  __gm__ TX* outputAddr,
                                                                  __ubuf__ uint32_t* uniqueIdPosAddr, IdxT colSize,
                                                                  uint32_t uniqueIdNum, IdxT baseOffset,
                                                                  uint32_t idsNum)
{
    using TAcc = SegmentSumAccType<TX>;
    for (uint32_t i = threadIdx.y; i < uniqueIdNum; i += blockDim.y) {
        TAcc res = 0;
        uint32_t nextIdPos = (i != uniqueIdNum - 1) ? uniqueIdPosAddr[i + 1] : idsNum;
        for (int32_t j = uniqueIdPosAddr[i]; j < nextIdPos; j++) {
            IdxT offset = (baseOffset + j) * colSize + threadIdx.x;
            res += xAddr[offset];
        }
        IdxT outputOffset = segmentIdsAddr[baseOffset + uniqueIdPosAddr[i]] * colSize + threadIdx.x;
        if (i == 0 || i == uniqueIdNum - 1) {
            asc_atomic_add(outputAddr + outputOffset, static_cast<TX>(res));
        } else {
            outputAddr[outputOffset] = static_cast<TX>(res);
        }
    }
    return;
}

// 例如本核分两轮处理 [1, 1, 3] 和 [3, 3, 5]：第一轮把 ID 3 的部分和留在 UB，
// 第二轮合并后直接写 output。只有本核首段 1 和尾段 5 可能跨核，需写 workspace。
template <typename TX, typename Index, typename IdxT>
__simt_vf__ __launch_bounds__(MAX_THREAD_NUM) inline void ComputeForDeterminstic(
    __gm__ TX* xAddr, __gm__ Index* segmentIdsAddr, __gm__ TX* outputAddr, __ubuf__ uint32_t* uniqueIdPosAddr,
    __ubuf__ SegmentSumAccType<TX>* carryAddr, __gm__ SegmentSumAccType<TX>* tmpRowWs, __gm__ Index* tmpIdWs,
    IdxT colSize, uint32_t uniqueIdNum, IdxT baseOffset, uint32_t idsNum, Index firstId, uint32_t loopIdx,
    bool lastLoop)
{
    const IdxT slot = static_cast<IdxT>(get_block_idx()) * TMP_ROWS_PER_CORE;
    // 本轮首段和尾段可能由不同线程组并行处理，读上一轮和写本轮必须用不同的 UB 行。
    const IdxT readRow = (loopIdx + 1) % CARRY_ROWS_PER_CORE;
    const IdxT writeRow = loopIdx % CARRY_ROWS_PER_CORE;

    // 最后一轮由一个线程写两个 ID，避免清空尾槽与写有效 ID 竞争。
    // ID 有序，首尾相同说明本核只有一段，只用首槽，尾槽标为 -1 防止重复归并。
    if (lastLoop && threadIdx.x == 0 && threadIdx.y == 0) {
        Index lastId = segmentIdsAddr[baseOffset + idsNum - 1];
        tmpIdWs[slot] = firstId;
        tmpIdWs[slot + 1] = lastId == firstId ? static_cast<Index>(-1) : lastId;
    }

    for (uint32_t i = threadIdx.y; i < uniqueIdNum; i += blockDim.y) {
        uint32_t start = uniqueIdPosAddr[i];
        uint32_t end = (i + 1 < uniqueIdNum) ? uniqueIdPosAddr[i + 1] : idsNum;
        Index id = segmentIdsAddr[baseOffset + start];
        SegmentSumAccType<TX> res = 0;
        for (uint32_t j = start; j < end; ++j) {
            res += xAddr[(baseOffset + j) * colSize + threadIdx.x];
        }

        // ID 有序，本轮中间段不跨轮也不跨核，可直接写出。
        const bool chunkTail = i + 1 == uniqueIdNum;
        if (i != 0 && !chunkTail) {
            outputAddr[static_cast<IdxT>(id) * colSize + threadIdx.x] = static_cast<TX>(res);
            continue;
        }

        // 只有本轮首段可能接上上一轮尾段。先算本轮部分和，再加上 UB 中的历史值。
        if (i == 0 && loopIdx != 0 && segmentIdsAddr[baseOffset - 1] == id) {
            res += carryAddr[readRow * colSize + threadIdx.x];
        }

        // 若本轮尾段延续到下一轮，暂不写出。即使同一 ID 跨越多轮，也只保留一份累计值。
        if (chunkTail && !lastLoop && segmentIdsAddr[baseOffset + idsNum] == id) {
            carryAddr[writeRow * colSize + threadIdx.x] = res;
            continue;
        }

        // 到这里，该 ID 在本核的贡献已算完。判断的是整个核的首尾段，不是每轮的首尾段。
        // 首段可能跨多轮，所以按本核首 ID 判断；尾段则是最后一轮的最后一段。
        if (id == firstId || (chunkTail && lastLoop)) {
            IdxT row = id == firstId ? slot : slot + 1;
            tmpRowWs[row * colSize + threadIdx.x] = res;
        } else {
            outputAddr[static_cast<IdxT>(id) * colSize + threadIdx.x] = static_cast<TX>(res);
        }
    }
}

template <typename TX, typename Index, typename IdxT>
__simt_vf__ __launch_bounds__(MAX_THREAD_NUM) inline void ComputeInWs(__gm__ SegmentSumAccType<TX>* tmpRowWs,
                                                                      __gm__ Index* segmentIdsWs, __gm__ TX* outputAddr,
                                                                      IdxT colSize)
{
    using TAcc = SegmentSumAccType<TX>;
    const uint32_t rowsInWorkspace = get_block_num() * TMP_ROWS_PER_CORE;
    for (uint32_t i = threadIdx.y; i < rowsInWorkspace; i += blockDim.y) {
        if (segmentIdsWs[i] == -1) {
            continue;
        }
        if (i > 0) {
            int32_t prevId = (segmentIdsWs[i - 1] == -1) ? (i - 2) : (i - 1);
            if (segmentIdsWs[i] == segmentIdsWs[prevId]) { // 如果当前线程组对应id非0且跟前一行id相同，则跳过
                continue;
            }
        }
        TAcc res = tmpRowWs[i * colSize +
                            threadIdx.x]; // 走到这里要么是第0组的线程，要么是当前线程组对应的id跟上一个非-1
                                          // id不同，就是一个新id的起始
        for (Index j = i + 1; j < rowsInWorkspace; j++) {
            if (segmentIdsWs[j] == -1) {
                continue;
            }
            if (segmentIdsWs[i] != segmentIdsWs[j]) {
                break;
            }
            res += tmpRowWs[j * colSize + threadIdx.x];
        }
        // 同一 ID 的所有核边界部分和已归并，只有一个线程写该输出元素，无需逐轮原子累加。
        outputAddr[static_cast<IdxT>(segmentIdsWs[i]) * colSize + threadIdx.x] = static_cast<TX>(res);
    }
}

template <typename TX, typename Index, typename IdxT>
__aicore__ inline void SegmentSumSimt<TX, Index, IdxT>::ProcessEachLoop(uint32_t segmentIdsNum, uint64_t baseOffset)
{
    auto vectorWaitMTE2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(vectorWaitMTE2);
    WaitFlag<HardEvent::MTE2_V>(vectorWaitMTE2);
    Duplicate(segmentIdsLocalShift, static_cast<Index>(-1), platform::GetUbBlockSize() / sizeof(Index));
    uint32_t uniqueIdNum = GetUniqueSegIdCount(segmentIdsNum);
    asc_vf_call<Compute<TX, Index, IdxT>>(
        dim3{threadNum, threadBlock}, (__gm__ TX*)xGm.GetPhyAddr(), (__gm__ Index*)segmentIdsGm.GetPhyAddr(),
        (__gm__ TX*)outputGm.GetPhyAddr(), (__ubuf__ uint32_t*)(uniqueIdPosLocal.GetPhyAddr()),
        static_cast<IdxT>(tilingData_->innerDim), uniqueIdNum, static_cast<IdxT>(baseOffset), segmentIdsNum);
}

template <typename TX, typename Index, typename IdxT>
__aicore__ inline void SegmentSumSimt<TX, Index, IdxT>::ProcessEachLoopForDeterminstic(uint32_t segmentIdsNum,
                                                                                       uint64_t baseOffset,
                                                                                       Index firstId, uint32_t loopIdx,
                                                                                       bool lastLoop)
{
    auto vectorWaitMTE2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(vectorWaitMTE2);
    WaitFlag<HardEvent::MTE2_V>(vectorWaitMTE2);
    Duplicate(segmentIdsLocalShift, static_cast<Index>(-1), platform::GetUbBlockSize() / sizeof(Index));
    uint32_t uniqueIdNum = GetUniqueSegIdCount(segmentIdsNum);
    asc_vf_call<ComputeForDeterminstic<TX, Index, IdxT>>(
        dim3{threadNum, threadBlock}, (__gm__ TX*)xGm.GetPhyAddr(), (__gm__ Index*)segmentIdsGm.GetPhyAddr(),
        (__gm__ TX*)outputGm.GetPhyAddr(), (__ubuf__ uint32_t*)uniqueIdPosLocal.GetPhyAddr(),
        (__ubuf__ TAcc*)carryLocal.GetPhyAddr(), (__gm__ TAcc*)tmpRowWs.GetPhyAddr(),
        (__gm__ Index*)tmpIdWs.GetPhyAddr(), static_cast<IdxT>(tilingData_->innerDim), uniqueIdNum,
        static_cast<IdxT>(baseOffset), segmentIdsNum, firstId, loopIdx, lastLoop);
}

template <typename TX, typename Index, typename IdxT>
__aicore__ inline void SegmentSumSimt<TX, Index, IdxT>::Process()
{
    uniqueIdPosLocal = uniqueIdPosBuf_.Get<int32_t>();
    segmentIdsLocalShift = segmentIdsBuf_.Get<Index>();
    segmentIdsLocal = segmentIdsLocalShift[platform::GetUbBlockSize() / sizeof(Index)];

    threadNum = MAX_THREAD_NUM > tilingData_->innerDim ? tilingData_->innerDim : MAX_THREAD_NUM;
    threadBlock = MAX_THREAD_NUM / threadNum;

    loopTimes = coreId == (coreNum - 1) ? tilingData_->loopTimesTailCore : tilingData_->loopTimes;
    segIds = coreId == (coreNum - 1) ? tilingData_->segIdsPerLoopTailCore : tilingData_->segIdsPerLoop;
    tailSegIds = coreId == (coreNum - 1) ? tilingData_->segIdsTailLoopTailCore : tilingData_->segIdsTailLoop;

    uint64_t segIdsPerCore = tilingData_->outerDim / coreNum;
    uint64_t baseOffset = coreId * segIdsPerCore;
    if (tilingData_->isDeterministic == 1) {
        const Index firstId = segmentIdsGm.GetValue(baseOffset);
        for (int32_t i = 0; i < loopTimes; ++i) {
            uint32_t length = (i + 1 == loopTimes) ? tailSegIds : segIds;
            uint64_t offset = baseOffset + static_cast<uint64_t>(i) * segIds;
            CopySegmentIdsIn(segmentIdsLocal, offset, length);
            ProcessEachLoopForDeterminstic(length, offset, firstId, i, i + 1 == loopTimes);
        }
        // 尾核可能多算一轮，因此在循环外统一同步。核 0 开始归并后，其他核不再改写 workspace。
        SyncAll();
        if (coreId == 0) {
            asc_vf_call<ComputeInWs<TX, Index, IdxT>>(
                dim3{threadNum, threadBlock}, (__gm__ TAcc*)tmpRowWs.GetPhyAddr(), (__gm__ Index*)tmpIdWs.GetPhyAddr(),
                (__gm__ TX*)outputGm.GetPhyAddr(), static_cast<IdxT>(tilingData_->innerDim));
        }
    } else {
        for (int32_t i = 0; i < loopTimes - 1; i++) {
            CopySegmentIdsIn(segmentIdsLocal, baseOffset + static_cast<uint64_t>(i) * segIds, segIds);
            ProcessEachLoop(segIds, baseOffset + static_cast<uint64_t>(i) * segIds);
        }
        CopySegmentIdsIn(segmentIdsLocal, baseOffset + static_cast<uint64_t>(loopTimes - 1) * segIds, tailSegIds);
        ProcessEachLoop(tailSegIds, baseOffset + static_cast<uint64_t>(loopTimes - 1) * segIds);
    }
}
} // namespace SegmentSum
#endif
