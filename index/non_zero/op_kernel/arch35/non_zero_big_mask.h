/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file non_zero_big_mask.h
 * \brief
 */

#ifndef CANN_NON_ZERO_BIG_MASK_H
#define CANN_NON_ZERO_BIG_MASK_H

#include "op_kernel/platform_util.h"
#include "kernel_operator.h"
#include "non_zero_core_num.h"

namespace NonZero {
using namespace Ops::Base;
using namespace AscendC;
using AscendC::Reg::AddrReg;
using AscendC::Reg::MaskReg;
using AscendC::Reg::RegTensor;
using AscendC::Reg::UnPack;

const int32_t BUFFER_NUM = 2;
const int32_t MULTIP_UB_SIZE = 32 * 3;

constexpr uint64_t NON_ZERO_OUTSHAPE_DIM = 0x80000002;
constexpr int32_t IDX_NUM_0 = 0;
constexpr int32_t IDX_NUM_1 = 1;
constexpr int32_t IDX_NUM_2 = 2;
constexpr int32_t IDX_NUM_3 = 3;
constexpr int32_t IDX_NUM_4 = 4;
constexpr int32_t IDX_NUM_5 = 5;
constexpr int32_t IDX_NUM_6 = 6;
constexpr int32_t IDX_NUM_7 = 7;
constexpr int32_t IDX_NUM_8 = 8;
constexpr int32_t IDX_NUM_9 = 9;
constexpr int32_t IDX_NUM_10 = 10;
constexpr int32_t IDX_NUM_11 = 11;
constexpr int32_t IDX_NUM_12 = 12;
constexpr int32_t IDX_NUM_13 = 13;
constexpr int32_t IDX_NUM_14 = 14;
constexpr int32_t IDX_NUM_15 = 15;
constexpr int32_t IDX_NUM_16 = 16;
constexpr int32_t IDX_NUM_17 = 17;
constexpr int32_t IDX_NUM_18 = 18;
constexpr int32_t IDX_NUM_19 = 19;
constexpr int32_t IDX_NUM_20 = 20;
constexpr int32_t IDX_NUM_21 = 21;
constexpr int32_t IDX_NUM_22 = 22;
constexpr int32_t IDX_NUM_23 = 23;
constexpr uint32_t DIM8_COORD_COUNT = IDX_NUM_8;
constexpr uint32_t DIM8_DECODE_COUNT = IDX_NUM_7;
constexpr int32_t OFFSET_NUM_16 = 16;
constexpr int32_t OFFSET_NUM_32 = 32;
constexpr int32_t OFFSET_NUM_128 = 128;
constexpr int64_t INT32_MAX_NUM = 2147483647;

template <bool cacheParams>
__simd_vf__ inline void TransOutputDim8Vf(__ubuf__ uint32_t* srcPtr, __ubuf__ uint32_t* dstPtr,
                                          __ubuf__ uint32_t* multipDimPtr, uint32_t vectorLen, uint16_t fullGroups)
{
    AscendC::Reg::MaskReg activeMask = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::RegTensor<uint32_t> remainderReg;
    AscendC::Reg::RegTensor<uint32_t> dividendReg;
    AscendC::Reg::RegTensor<uint32_t> magicReg;
    AscendC::Reg::RegTensor<uint32_t> productReg;
    AscendC::Reg::RegTensor<uint32_t> coordinateReg[DIM8_DECODE_COUNT];
    AscendC::Reg::RegTensor<uint32_t> interleaveFirst0Reg;
    AscendC::Reg::RegTensor<uint32_t> interleaveFirst1Reg;
    AscendC::Reg::RegTensor<uint32_t> interleaveSecond0Reg;
    AscendC::Reg::RegTensor<uint32_t> interleaveSecond1Reg;
    AscendC::Reg::RegTensor<uint32_t> interleaveThird0Reg;
    AscendC::Reg::RegTensor<uint32_t> interleaveThird1Reg;
    AscendC::Reg::RegTensor<uint32_t> interleaveFourth0Reg;
    AscendC::Reg::RegTensor<uint32_t> interleaveFourth1Reg;
    AscendC::Reg::RegTensor<uint32_t> discardReg;

    uint32_t strides[DIM8_DECODE_COUNT];
    uint32_t magic[DIM8_DECODE_COUNT];
    int16_t shifts[DIM8_DECODE_COUNT];
    if constexpr (cacheParams) {
#pragma unroll
        for (uint16_t dimIdx = 0; dimIdx < DIM8_DECODE_COUNT; dimIdx++) {
            strides[dimIdx] = multipDimPtr[dimIdx];
            magic[dimIdx] = multipDimPtr[dimIdx + IDX_NUM_16];
            shifts[dimIdx] = static_cast<int16_t>(multipDimPtr[dimIdx + IDX_NUM_8]);
        }
    }

    for (uint16_t groupIdx = 0; groupIdx < fullGroups; groupIdx++) {
        AscendC::Reg::LoadAlign(remainderReg, srcPtr + static_cast<uint64_t>(groupIdx) * vectorLen);
#pragma unroll
        for (uint16_t dimIdx = 0; dimIdx < DIM8_DECODE_COUNT; dimIdx++) {
            uint32_t stride;
            uint32_t multiplier;
            int16_t shift;
            if constexpr (cacheParams) {
                stride = strides[dimIdx];
                multiplier = magic[dimIdx];
                shift = shifts[dimIdx];
            } else {
                stride = multipDimPtr[dimIdx];
                multiplier = multipDimPtr[dimIdx + IDX_NUM_16];
                shift = static_cast<int16_t>(multipDimPtr[dimIdx + IDX_NUM_8]);
            }
            Duplicate(magicReg, multiplier);
            Mull(dividendReg, coordinateReg[dimIdx], remainderReg, magicReg, activeMask);
            Add(dividendReg, remainderReg, coordinateReg[dimIdx], activeMask);
            ShiftRights(coordinateReg[dimIdx], dividendReg, shift, activeMask);
            Muls(productReg, coordinateReg[dimIdx], stride, activeMask);
            Sub(remainderReg, remainderReg, productReg, activeMask);
        }

        AscendC::Reg::Interleave(interleaveFirst0Reg, discardReg, coordinateReg[IDX_NUM_0], coordinateReg[IDX_NUM_4]);
        AscendC::Reg::Interleave(interleaveFirst1Reg, discardReg, coordinateReg[IDX_NUM_1], coordinateReg[IDX_NUM_5]);
        AscendC::Reg::Interleave(interleaveSecond0Reg, discardReg, coordinateReg[IDX_NUM_2], coordinateReg[IDX_NUM_6]);
        AscendC::Reg::Interleave(interleaveSecond1Reg, discardReg, coordinateReg[IDX_NUM_3], remainderReg);
        AscendC::Reg::Interleave(interleaveThird0Reg, interleaveThird1Reg, interleaveFirst0Reg, interleaveSecond0Reg);
        AscendC::Reg::Interleave(interleaveFourth0Reg, interleaveFourth1Reg, interleaveFirst1Reg, interleaveSecond1Reg);
        AscendC::Reg::Interleave(discardReg, interleaveFirst0Reg, interleaveThird0Reg, interleaveFourth0Reg);

        uint64_t outputRowOffset = static_cast<uint64_t>(groupIdx) * vectorLen * DIM8_COORD_COUNT;
        AscendC::Reg::StoreAlign(dstPtr + outputRowOffset, discardReg, activeMask);
        AscendC::Reg::StoreAlign(dstPtr + outputRowOffset + vectorLen, interleaveFirst0Reg, activeMask);
        AscendC::Reg::Interleave(discardReg, interleaveFirst0Reg, interleaveThird1Reg, interleaveFourth1Reg);
        AscendC::Reg::StoreAlign(dstPtr + outputRowOffset + vectorLen * IDX_NUM_2, discardReg, activeMask);
        AscendC::Reg::StoreAlign(dstPtr + outputRowOffset + vectorLen * IDX_NUM_3, interleaveFirst0Reg, activeMask);

        AscendC::Reg::Interleave(discardReg, interleaveFirst0Reg, coordinateReg[IDX_NUM_0], coordinateReg[IDX_NUM_4]);
        AscendC::Reg::Interleave(discardReg, interleaveFirst1Reg, coordinateReg[IDX_NUM_1], coordinateReg[IDX_NUM_5]);
        AscendC::Reg::Interleave(discardReg, interleaveSecond0Reg, coordinateReg[IDX_NUM_2], coordinateReg[IDX_NUM_6]);
        AscendC::Reg::Interleave(discardReg, interleaveSecond1Reg, coordinateReg[IDX_NUM_3], remainderReg);
        AscendC::Reg::Interleave(interleaveThird0Reg, interleaveThird1Reg, interleaveFirst0Reg, interleaveSecond0Reg);
        AscendC::Reg::Interleave(interleaveFourth0Reg, interleaveFourth1Reg, interleaveFirst1Reg, interleaveSecond1Reg);
        AscendC::Reg::Interleave(discardReg, interleaveFirst0Reg, interleaveThird0Reg, interleaveFourth0Reg);
        AscendC::Reg::StoreAlign(dstPtr + outputRowOffset + vectorLen * IDX_NUM_4, discardReg, activeMask);
        AscendC::Reg::StoreAlign(dstPtr + outputRowOffset + vectorLen * IDX_NUM_5, interleaveFirst0Reg, activeMask);
        AscendC::Reg::Interleave(discardReg, interleaveFirst0Reg, interleaveThird1Reg, interleaveFourth1Reg);
        AscendC::Reg::StoreAlign(dstPtr + outputRowOffset + vectorLen * IDX_NUM_6, discardReg, activeMask);
        AscendC::Reg::StoreAlign(dstPtr + outputRowOffset + vectorLen * IDX_NUM_7, interleaveFirst0Reg, activeMask);
    }
}

template <typename T1, typename T2>
class NonZeroBigMask {
public:
    __aicore__ inline NonZeroBigMask(){};
    __aicore__ inline void InitBase(GM_ADDR x, GM_ADDR y, GM_ADDR outShape, GM_ADDR workspace,
                                    const NonZeroTilingData* tilingData);
    template <typename CLS_NAME, void (CLS_NAME::*ComputeOutputPtr)(LocalTensor<int32_t>& yUb)>
    __aicore__ inline void ProcessBase(CLS_NAME* objPtr);

protected:
    __aicore__ inline void ComputeOutputBaseFunc(__ubuf__ uint32_t* srcPtr, __ubuf__ uint32_t* dstPtr,
                                                 __ubuf__ uint32_t* dstLastPtr, MaskReg& preg, AddrReg& vagReg,
                                                 RegTensor<uint32_t>& srcReg, RegTensor<uint32_t>& subReg,
                                                 RegTensor<uint32_t>& shapeReg, RegTensor<uint32_t>& mulReg,
                                                 RegTensor<uint32_t>& mReg, RegTensor<uint32_t>& divReg0,
                                                 RegTensor<uint32_t>& divReg1, uint32_t sValue, uint32_t mValue,
                                                 int16_t kValue);
    __aicore__ inline void CastOutput(LocalTensor<int32_t>& yUb, int32_t srcOffset, int32_t num, uint16_t dims);

private:
    __aicore__ inline void CalcNonZeroNumPerCore();
    __aicore__ inline void CalcNonZeroNumPerCoreB64();
    __aicore__ inline void SetMultipDim();
    __aicore__ inline void GetAllNumAndOffset();
    __aicore__ inline void GetAllNumAndOffsetB64();
    __aicore__ inline void ProcessOutputShape();
    __aicore__ inline void CopyInAndCalcNum(LocalTensor<int32_t>& addUbSize, int32_t copyNum, int32_t idxOutter,
                                            int32_t idxInner);
    __aicore__ inline void CopyInAndCalcNumB64(LocalTensor<int64_t>& addUbSize, int32_t copyNum, int32_t idxOutter,
                                               int32_t idxInner);
    __aicore__ inline void GetNonZeroNumB8(int32_t processNum, __ubuf__ T1* xUbPtr, __ubuf__ int32_t* dstUbPtr);
    __aicore__ inline void GetNonZeroNumB16(int32_t processNum, __ubuf__ T1* xUbPtr, __ubuf__ int32_t* dstUbPtr);
    __aicore__ inline void GetNonZeroNumB32(int32_t processNum, __ubuf__ T1* xUbPtr, __ubuf__ int32_t* dstUbPtr);
    __aicore__ inline void GetNonZeroNumB64(int32_t processNum, __ubuf__ T1* xUbPtr, __ubuf__ int64_t* dstUbPtr);
    __aicore__ inline void VfReduceSum(LocalTensor<int32_t>& addUbSize, int32_t num);
    __aicore__ inline void VfReduceSumB64(LocalTensor<int64_t>& addUbSize, int32_t num);
    __aicore__ inline void ClacAllNum(LocalTensor<int32_t>& addUbSize);
    __aicore__ inline void ClacAllNumB64(LocalTensor<int64_t>& addUbSize);
    __aicore__ inline void CopyIn(int32_t num, int32_t idx);
    __aicore__ inline void SqzNonZeroNumB8(int32_t processNum, __ubuf__ T1* xUbPtr, __ubuf__ int32_t* yUbPtr,
                                           int32_t idx);
    __aicore__ inline void SqzNonZeroNumB16(int32_t processNum, __ubuf__ T1* xUbPtr, __ubuf__ int32_t* yUbPtr,
                                            int32_t idx);
    __aicore__ inline void SqzNonZeroNumB32(int32_t processNum, __ubuf__ T1* xUbPtr, __ubuf__ int32_t* yUbPtr,
                                            int32_t idx);
    __aicore__ inline void SqzNonZeroNumB64(int32_t processNum, __ubuf__ T1* xUbPtr, __ubuf__ int32_t* yUbPtr,
                                            int32_t idx);
    __aicore__ inline void ComputeOutputAndTrans(LocalTensor<int32_t>& yUb);
    __aicore__ inline void TransOutputDim2(__ubuf__ uint32_t* srcPtr, __ubuf__ uint32_t* dstPtr);
    __aicore__ inline void TransOutputDim4(__ubuf__ uint32_t* srcPtr, __ubuf__ uint32_t* dstPtr);
    __aicore__ inline void TransOutput(__ubuf__ uint32_t* srcPtr, __ubuf__ uint32_t* dstPtr);
    __aicore__ inline void TransOutputGeneral(__ubuf__ uint32_t* srcPtr, __ubuf__ uint32_t* dstPtr, uint32_t rows);
    __aicore__ inline void TransOutputDim8(__ubuf__ uint32_t* srcPtr, __ubuf__ uint32_t* dstPtr, uint16_t fullGroups);
    __aicore__ inline void CopyOutWithTrans();
    __aicore__ inline void ComputeOutput(LocalTensor<int32_t>& yUb);
    __aicore__ inline void CopyOut();
    __aicore__ inline void CopyOutDim1(LocalTensor<int32_t>& yUb);
    __aicore__ inline void AddTileBaseToInt64(__ubuf__ int64_t* dstPtr);
    template <bool Interleaved>
    __aicore__ inline void AddTileBaseToCoord(__ubuf__ int64_t* dstPtr, __ubuf__ uint32_t* carryPtr);
    __aicore__ inline void AddTileBaseToCoord32(LocalTensor<int32_t>& yUb, bool interleaved);

    template <typename CLS_NAME, void (CLS_NAME::*ComputeOutputPtr)(LocalTensor<int32_t>& yUb)>
    __aicore__ inline void ProcessPerFactor(CLS_NAME* objPtr);
    template <typename CLS_NAME, void (CLS_NAME::*ComputeOutputPtr)(LocalTensor<int32_t>& yUb)>
    __aicore__ inline void ComputeAndCopyOut(int32_t num, int32_t idx, CLS_NAME* objPtr);

protected:
    const NonZeroTilingData* tiling_;
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueX_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueY_;
    GlobalTensor<T1> xGm_;
    GlobalTensor<uint64_t> shapeGm_;
    GlobalTensor<int32_t> yGm_, workspaceGm_;
    GlobalTensor<int64_t> workspaceGmB64_;
    TBuf<QuePosition::VECCALC> addUb, multipDimUb;
    DataCopyExtParams copyParams_;
    DataCopyPadExtParams<T1> padParams_{false, 0, 0, 0};
    uint64_t gmOffset_ = 0;
    uint64_t allNum_ = 0;

    int64_t blkProcessNum_ = 0;
    int64_t blockOffset_ = 0;
    int32_t processSize_ = 1;
    uint32_t repeatElmB32_ = GetVRegSize() / sizeof(int32_t);
    uint32_t repeatElmB64_ = GetVRegSize() / sizeof(int64_t);
    uint32_t repeatElmB16_ = GetVRegSize() / sizeof(uint16_t);
    uint32_t repeatElmB8_ = GetVRegSize() / sizeof(uint8_t);
    uint32_t repeatElmT1_ = GetVRegSize() / sizeof(T1);
    uint64_t arNum_ = 0;
    uint64_t arOffset_ = 0;
    uint32_t blockIdx_ = 0;
    uint16_t shapeDim_ = 3;
    int32_t elementPerBlock_ = 32 / sizeof(T2);
    int64_t nonZeroNum_ = 0;
    bool relativeIdx_ = false;
    int64_t tileStart_ = 0;
    int64_t dimSize_[IDX_NUM_8] = {0};
    int64_t baseCoord_[IDX_NUM_8] = {0};
};

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::InitBase(GM_ADDR x, GM_ADDR y, GM_ADDR outShape, GM_ADDR workspace,
                                                        const NonZeroTilingData* tilingData)
{
    xGm_.SetGlobalBuffer((__gm__ T1*)x);
    yGm_.SetGlobalBuffer((__gm__ int32_t*)y);
    shapeGm_.SetGlobalBuffer((__gm__ uint64_t*)outShape);
    // 归约区按实际参与计算的核数分配，核数不超过 CORE_NUM_CAP 时与历史大小一致
    int32_t reduceRegionSize = GetReduceRegionSize(tilingData->realCoreNum, REDUCE_SLOT_NUM_BIG);
    blockIdx_ = GetBlockIdx();
    tiling_ = tilingData;
    processSize_ = tiling_->ubFactorNum;
    shapeDim_ = tiling_->inputDims;
    int64_t totalNum = tiling_->numPerCore * tiling_->realCoreNum + tiling_->numTailCore;
    // relativeIdx_ 表示"元素总数超 int32"：此时原始线性下标无法用 int32 表示，必须使用
    // 相对本 tile 的下标，并在坐标反解后回加 tile 基址；跨核非零计数也必须走 64 位通道。
    // 该判断与输出 dtype 无关：int32 输出的每个坐标值仍可落在 int32 范围内（维度 <= INT32_MAX）。
    relativeIdx_ = totalNum > INT32_MAX_NUM;
    if constexpr (sizeof(T1) == sizeof(int64_t)) {
        workspaceGmB64_.SetGlobalBuffer((__gm__ int64_t*)workspace, reduceRegionSize);
    } else if (relativeIdx_) {
        workspaceGmB64_.SetGlobalBuffer((__gm__ int64_t*)workspace, reduceRegionSize);
    } else {
        workspaceGm_.SetGlobalBuffer((__gm__ int32_t*)workspace, reduceRegionSize);
    }
    if (IsSameType<T2, int64_t>::value || relativeIdx_) {
        dimSize_[IDX_NUM_0] = totalNum / tiling_->mulInDimRList[IDX_NUM_0];
        for (int32_t j = 1; j < shapeDim_; j++) {
            int64_t stride = j + 1 < shapeDim_ ? tiling_->mulInDimRList[j] : 1;
            dimSize_[j] = tiling_->mulInDimRList[j - 1] / stride;
        }
    }

    int32_t xInputSize = processSize_ * sizeof(T1);                                  // inputx 需要的ub大小
    int32_t yOutputSize = processSize_ * (sizeof(int32_t) + shapeDim_ * sizeof(T2)); // 输出所需的ub大小

    pipe.InitBuffer(inQueX_, BUFFER_NUM, xInputSize);
    pipe.InitBuffer(outQueY_, BUFFER_NUM, yOutputSize);
    pipe.InitBuffer(addUb, reduceRegionSize);
    pipe.InitBuffer(multipDimUb, MULTIP_UB_SIZE);
}

template <typename T1, typename T2>
template <typename CLS_NAME, void (CLS_NAME::*ComputeOutputPtr)(LocalTensor<int32_t>& yUb)>
__aicore__ inline void NonZeroBigMask<T1, T2>::ProcessBase(CLS_NAME* objPtr)
{
    if (blockIdx_ >= tiling_->realCoreNum) {
        return;
    }

    blkProcessNum_ = tiling_->numPerCore;
    blockOffset_ = blockIdx_ * tiling_->numPerCore;
    if (blockIdx_ < tiling_->numTailCore) {
        blkProcessNum_ += 1;
        blockOffset_ += blockIdx_;
    } else {
        blockOffset_ += tiling_->numTailCore;
    }

    if constexpr (sizeof(T1) == sizeof(int64_t)) {
        CalcNonZeroNumPerCoreB64();
    } else {
        CalcNonZeroNumPerCore();
    }
    SyncAll(); // 多核同步
    SetMultipDim();
    if constexpr (sizeof(T1) == sizeof(int64_t)) {
        GetAllNumAndOffsetB64();
    } else if (relativeIdx_) {
        GetAllNumAndOffsetB64();
    } else {
        GetAllNumAndOffset();
    }
    if (allNum_ == 0) {
        ProcessOutputShape();
        return;
    }
    ProcessPerFactor<CLS_NAME, ComputeOutputPtr>(objPtr);
    ProcessOutputShape();
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::CalcNonZeroNumPerCore()
{
    int64_t loopInner64 = (blkProcessNum_ + static_cast<int64_t>(processSize_) - 1) /
                          static_cast<int64_t>(processSize_);
    int32_t loopInner = static_cast<int32_t>(loopInner64);
    int32_t tailSize = static_cast<int32_t>(blkProcessNum_ - (loopInner64 - 1) * processSize_);

    int32_t loopOutter = CeilDivision(loopInner, repeatElmB32_);
    int32_t tailLoop = loopInner - (loopOutter - 1) * repeatElmB32_;

    LocalTensor<int32_t> addUbSize = addUb.Get<int32_t>();
    // 外层循环，非尾循环
    for (int32_t idxOutter = 0; idxOutter < loopOutter - 1; idxOutter++) {
        for (int32_t idxInner = 0; idxInner < repeatElmB32_; idxInner++) { // 每次处理processSize_
            CopyInAndCalcNum(addUbSize, processSize_, idxOutter, idxInner);
        }
        // reducesum 64个数
        VfReduceSum(addUbSize, repeatElmB32_);
    }

    // 外层循环，尾循环
    for (int32_t idxInner = 0; idxInner < tailLoop; idxInner++) {
        if (idxInner != tailLoop - 1) { // 每次处理processSize_
            CopyInAndCalcNum(addUbSize, processSize_, loopOutter - 1, idxInner);
        } else { // 处理tailSize
            CopyInAndCalcNum(addUbSize, tailSize, loopOutter - 1, idxInner);
        }
    }
    // vcadd tailOutter个数
    VfReduceSum(addUbSize, tailLoop);
    // 搬运到workspace
    if (relativeIdx_) {
        // 非零总数可能超过 INT32_MAX：每核计数按 int64 落盘，供跨核 64 位归约使用
        LocalTensor<int64_t> addUbSizeB64 = addUb.Get<int64_t>();
        addUbSizeB64.SetValue(0, nonZeroNum_);
        event_t eventIdS2Mte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
        SetFlag<HardEvent::S_MTE3>(eventIdS2Mte3);
        WaitFlag<HardEvent::S_MTE3>(eventIdS2Mte3);
        DataCopyPad(workspaceGmB64_[blockIdx_ * OFFSET_NUM_16], addUbSizeB64, {1, sizeof(int64_t), 0, 0});
        return;
    }
    addUbSize.SetValue(0, nonZeroNum_);
    event_t eventIdS2Mte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
    SetFlag<HardEvent::S_MTE3>(eventIdS2Mte3);
    WaitFlag<HardEvent::S_MTE3>(eventIdS2Mte3);
    DataCopyPad(workspaceGm_[blockIdx_ * OFFSET_NUM_32], addUbSize, {1, 4, 0, 0});
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::CalcNonZeroNumPerCoreB64()
{
    int64_t loopInner64 = (blkProcessNum_ + static_cast<int64_t>(processSize_) - 1) /
                          static_cast<int64_t>(processSize_);
    int32_t loopInner = static_cast<int32_t>(loopInner64);
    int32_t tailSize = static_cast<int32_t>(blkProcessNum_ - (loopInner64 - 1) * processSize_);

    int32_t loopOutter = CeilDivision(loopInner, repeatElmB64_);
    int32_t tailLoop = loopInner - (loopOutter - 1) * repeatElmB64_;

    LocalTensor<int64_t> addUbSize = addUb.Get<int64_t>();
    // 外层循环，非尾循环
    for (int32_t idxOutter = 0; idxOutter < loopOutter - 1; idxOutter++) {
        for (int32_t idxInner = 0; idxInner < repeatElmB64_; idxInner++) { // 每次处理processSize_
            CopyInAndCalcNumB64(addUbSize, processSize_, idxOutter, idxInner);
        }
        // reducesum 64个数
        VfReduceSumB64(addUbSize, repeatElmB64_);
    }

    // 外层循环，尾循环
    for (int32_t idxInner = 0; idxInner < tailLoop; idxInner++) {
        if (idxInner != tailLoop - 1) { // 每次处理processSize_
            CopyInAndCalcNumB64(addUbSize, processSize_, loopOutter - 1, idxInner);
        } else { // 处理tailSize
            CopyInAndCalcNumB64(addUbSize, tailSize, loopOutter - 1, idxInner);
        }
    }
    // vcadd tailOutter个数
    VfReduceSumB64(addUbSize, tailLoop);
    // 搬运到workspace
    addUbSize.SetValue(0, nonZeroNum_);
    event_t eventIdS2Mte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
    SetFlag<HardEvent::S_MTE3>(eventIdS2Mte3);
    WaitFlag<HardEvent::S_MTE3>(eventIdS2Mte3);
    DataCopyPad(workspaceGmB64_[blockIdx_ * OFFSET_NUM_16], addUbSize, {1, sizeof(int64_t), 0, 0});
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::SetMultipDim()
{
    // set multipDimUb
    LocalTensor<uint32_t> multipDim = multipDimUb.Get<uint32_t>();
    for (uint32_t i = 0; i < shapeDim_; i++) {
        // Tile-relative indices are smaller than INT32_MAX. A larger stride always
        // has quotient zero; use 2^31 to keep the 32-bit quick division valid.
        if (relativeIdx_ && tiling_->mulInDimRList[i] > INT32_MAX_NUM) {
            multipDim.SetValue(i, static_cast<uint32_t>(INT32_MAX_NUM) + 1U);
            multipDim.SetValue(i + IDX_NUM_8, 31);
            multipDim.SetValue(i + IDX_NUM_16, 0);
        } else {
            multipDim.SetValue(i, tiling_->mulInDimRList[i]);
            multipDim.SetValue(i + IDX_NUM_8, tiling_->quickDivRKList[i]);
            multipDim.SetValue(i + IDX_NUM_16, tiling_->quickDivRMList[i]);
        }
    }
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::GetAllNumAndOffset()
{
    LocalTensor<int32_t> addUbSize = addUb.Get<int32_t>();
    copyParams_.blockCount = 1;
    copyParams_.blockLen = tiling_->realCoreNum * OFFSET_NUM_128;
    copyParams_.srcStride = 0;
    copyParams_.dstStride = 0;

    DataCopyPadExtParams<int32_t> padParams{false, 0, 0, 0};
    DataCopyPad(addUbSize, workspaceGm_, copyParams_, padParams);
    event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
    WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
    ClacAllNum(addUbSize);
    event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIdVToS);
    WaitFlag<HardEvent::V_S>(eventIdVToS);
    gmOffset_ = tiling_->needTranspose ?
                    static_cast<uint64_t>(addUbSize.GetValue(8)) * static_cast<uint64_t>(shapeDim_) :
                    static_cast<uint64_t>(addUbSize.GetValue(8));
    allNum_ = addUbSize.GetValue(0);
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::GetAllNumAndOffsetB64()
{
    LocalTensor<int64_t> addUbSize = addUb.Get<int64_t>();
    copyParams_.blockCount = 1;
    copyParams_.blockLen = tiling_->realCoreNum * OFFSET_NUM_128;
    copyParams_.srcStride = 0;
    copyParams_.dstStride = 0;

    DataCopyPadExtParams<int64_t> padParams{false, 0, 0, 0};
    DataCopyPad(addUbSize, workspaceGmB64_, copyParams_, padParams);

    event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
    WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
    ClacAllNumB64(addUbSize);

    event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIdVToS);
    WaitFlag<HardEvent::V_S>(eventIdVToS);
    gmOffset_ = tiling_->needTranspose ? addUbSize.GetValue(8) * shapeDim_ : addUbSize.GetValue(8);
    allNum_ = addUbSize.GetValue(0);
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::ProcessOutputShape()
{
    LocalTensor<int32_t> outShapeUb = addUb.Get<int32_t>();
    LocalTensor<uint64_t> castOutShape = outShapeUb.ReinterpretCast<uint64_t>();
    if (tiling_->needTranspose) {
        castOutShape.SetValue(0, NON_ZERO_OUTSHAPE_DIM);
        castOutShape.SetValue(1, allNum_);
        castOutShape.SetValue(2, shapeDim_);
    } else {
        castOutShape.SetValue(0, NON_ZERO_OUTSHAPE_DIM);
        castOutShape.SetValue(1, shapeDim_);
        castOutShape.SetValue(2, allNum_);
    }
    if (blockIdx_ == 0) {
        event_t eventIdSToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
        SetFlag<HardEvent::S_MTE3>(eventIdSToMte3);
        WaitFlag<HardEvent::S_MTE3>(eventIdSToMte3);
        DataCopyPad(shapeGm_, castOutShape, {1, 24, 0, 0});
    }
}

template <typename T1, typename T2>
template <typename CLS_NAME, void (CLS_NAME::*ComputeOutputPtr)(LocalTensor<int32_t>& yUb)>
__aicore__ inline void NonZeroBigMask<T1, T2>::ProcessPerFactor(CLS_NAME* objPtr)
{
    int64_t loopInner64 = blkProcessNum_ / static_cast<int64_t>(processSize_);
    int32_t loopInner = static_cast<int32_t>(loopInner64);
    int32_t tailSize = static_cast<int32_t>(blkProcessNum_ - loopInner64 * processSize_);
    for (int32_t idx = 0; idx < loopInner; idx++) {
        CopyIn(processSize_, idx);
        ComputeAndCopyOut<CLS_NAME, ComputeOutputPtr>(processSize_, idx, objPtr);
    }
    // process tail
    if (tailSize > 0) {
        CopyIn(tailSize, loopInner);
        ComputeAndCopyOut<CLS_NAME, ComputeOutputPtr>(tailSize, loopInner, objPtr);
    }
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::CopyInAndCalcNum(LocalTensor<int32_t>& addUbSize, int32_t copyNum,
                                                                int32_t idxOutter, int32_t idxInner)
{
    LocalTensor<T1> xUb = inQueX_.AllocTensor<T1>();
    copyParams_.blockCount = 1;
    copyParams_.blockLen = copyNum * sizeof(T1);
    copyParams_.srcStride = 0;
    copyParams_.dstStride = 0;
    DataCopyPad(xUb, xGm_[blockOffset_ + (static_cast<int64_t>(idxOutter) * repeatElmB32_ + idxInner) * processSize_],
                copyParams_, padParams_);
    inQueX_.EnQue(xUb);
    LocalTensor<T1> xUbCalc = inQueX_.DeQue<T1>();
    if constexpr (sizeof(T1) == sizeof(int8_t)) {
        GetNonZeroNumB8(copyNum, (__ubuf__ T1*)xUbCalc.GetPhyAddr(),
                        (__ubuf__ int32_t*)addUbSize[idxInner].GetPhyAddr());
    } else if constexpr (sizeof(T1) == sizeof(int16_t)) {
        GetNonZeroNumB16(copyNum, (__ubuf__ T1*)xUbCalc.GetPhyAddr(),
                         (__ubuf__ int32_t*)addUbSize[idxInner].GetPhyAddr());
    } else if constexpr (sizeof(T1) == sizeof(int32_t)) {
        GetNonZeroNumB32(copyNum, (__ubuf__ T1*)xUbCalc.GetPhyAddr(),
                         (__ubuf__ int32_t*)addUbSize[idxInner].GetPhyAddr());
    }
    inQueX_.FreeTensor(xUbCalc);
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::CopyInAndCalcNumB64(LocalTensor<int64_t>& addUbSize, int32_t copyNum,
                                                                   int32_t idxOutter, int32_t idxInner)
{
    LocalTensor<T1> xUb = inQueX_.AllocTensor<T1>();
    copyParams_.blockCount = 1;
    copyParams_.blockLen = copyNum * sizeof(T1);
    copyParams_.srcStride = 0;
    copyParams_.dstStride = 0;
    DataCopyPad(xUb, xGm_[blockOffset_ + (static_cast<int64_t>(idxOutter) * repeatElmB64_ + idxInner) * processSize_],
                copyParams_, padParams_);
    inQueX_.EnQue(xUb);
    LocalTensor<T1> xUbCalc = inQueX_.DeQue<T1>();
    GetNonZeroNumB64(copyNum, (__ubuf__ T1*)xUbCalc.GetPhyAddr(), (__ubuf__ int64_t*)addUbSize[idxInner].GetPhyAddr());
    inQueX_.FreeTensor(xUbCalc);
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::VfReduceSum(LocalTensor<int32_t>& addUbSize, int32_t num)
{
    auto addUbPtr = (__ubuf__ int32_t*)addUbSize.GetPhyAddr();
    uint32_t allMask = num;
    uint32_t oneMask = 1;
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<int32_t> addReg;
        AscendC::Reg::RegTensor<int32_t> dstReg;
        AscendC::Reg::MaskReg addMask = AscendC::Reg::UpdateMask<int32_t>(allMask);
        AscendC::Reg::MaskReg oneMaskReg = AscendC::Reg::UpdateMask<int32_t>(oneMask);
        AscendC::Reg::LoadAlign(addReg, addUbPtr);
        AscendC::Reg::Reduce<Reg::ReduceType::SUM>(dstReg, addReg, addMask);
        AscendC::Reg::StoreAlign(addUbPtr, dstReg, oneMaskReg);
    }
    event_t eventIdS2V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIdS2V);
    WaitFlag<HardEvent::V_S>(eventIdS2V);
    // vcadd的值做累加, 得到非0的总数
    nonZeroNum_ += addUbSize.GetValue(0);
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::VfReduceSumB64(LocalTensor<int64_t>& addUbSize, int32_t num)
{
    auto addUbPtr = (__ubuf__ int64_t*)addUbSize.GetPhyAddr();
    uint32_t allMask = num;
    uint32_t oneMask = 1;
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<int64_t> addReg;
        AscendC::Reg::RegTensor<int64_t> dstReg;
        AscendC::Reg::MaskReg addMask = AscendC::Reg::UpdateMask<int64_t>(allMask);
        AscendC::Reg::MaskReg oneMaskReg = AscendC::Reg::UpdateMask<int64_t>(oneMask);
        AscendC::Reg::LoadAlign(addReg, addUbPtr);
        AscendC::Reg::Reduce<Reg::ReduceType::SUM>(dstReg, addReg, addMask);
        AscendC::Reg::StoreAlign(addUbPtr, dstReg, oneMaskReg);
    }
    event_t eventIdS2V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIdS2V);
    WaitFlag<HardEvent::V_S>(eventIdS2V);
    // vcadd的值做累加, 得到非0的总数
    nonZeroNum_ += addUbSize.GetValue(0);
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::ClacAllNum(LocalTensor<int32_t>& addUbSize)
{
    auto addUbPtr = (__ubuf__ int32_t*)addUbSize.GetPhyAddr();
    uint32_t realCoreNum = tiling_->realCoreNum;
    uint32_t oneMask = 1;
    uint32_t blockNum = blockIdx_;
    uint16_t loopNum = CeilDivision(realCoreNum, repeatElmB32_);
    uint32_t repeatElmB32 = repeatElmB32_;
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<int32_t> idxReg;
        AscendC::Reg::RegTensor<int32_t> dstReg;
        AscendC::Reg::RegTensor<int32_t> offsetReg;
        Duplicate(dstReg, 0);
        Duplicate(offsetReg, 0);
        AscendC::Reg::MaskReg coreMask;
        AscendC::Reg::MaskReg oneMaskReg;
        AscendC::Reg::MaskReg blockMask;
        oneMaskReg = AscendC::Reg::UpdateMask<int32_t>(oneMask);
        AscendC::Reg::Arange(idxReg, 0);
        for (uint16_t i = 0; i < loopNum; i++) {
            AscendC::Reg::RegTensor<int32_t> addReg, idxRegTmp;
            AscendC::Reg::RegTensor<int32_t> dstRegTmp;
            AscendC::Reg::RegTensor<int32_t> offsetRegTmp;
            coreMask = AscendC::Reg::UpdateMask<int32_t>(realCoreNum);
            blockMask = AscendC::Reg::UpdateMask<int32_t>(blockNum);
            Muls(idxRegTmp, idxReg, OFFSET_NUM_32, coreMask);
            AscendC::Reg::Gather(addReg, addUbPtr, (AscendC::Reg::RegTensor<uint32_t>&)idxRegTmp, coreMask);
            AscendC::Reg::Reduce<Reg::ReduceType::SUM>(dstRegTmp, addReg, coreMask);
            AscendC::Reg::Reduce<Reg::ReduceType::SUM>(offsetRegTmp, addReg, blockMask);
            Add(dstReg, dstReg, dstRegTmp, oneMaskReg);
            Add(offsetReg, offsetReg, offsetRegTmp, oneMaskReg);
            AscendC::Reg::Adds(idxReg, idxReg, repeatElmB32, coreMask);
        }
        AscendC::Reg::StoreAlign(addUbPtr, dstReg, oneMaskReg);
        AscendC::Reg::StoreAlign(addUbPtr + 8, offsetReg, oneMaskReg);
    }
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::ClacAllNumB64(LocalTensor<int64_t>& addUbSize)
{
    auto addUbPtr = (__ubuf__ int64_t*)addUbSize.GetPhyAddr();
    uint32_t realCoreNum = tiling_->realCoreNum;
    uint32_t oneMask = 1;
    uint32_t blockNum = blockIdx_;
    uint16_t loopNum = CeilDivision(realCoreNum, repeatElmB64_);
    uint32_t repeatElm = repeatElmB64_;
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<int64_t> idxReg;
        AscendC::Reg::RegTensor<int64_t> dstReg;
        AscendC::Reg::RegTensor<int64_t> offsetReg;
        Duplicate(dstReg, 0);
        Duplicate(offsetReg, 0);
        AscendC::Reg::MaskReg coreMask;
        AscendC::Reg::MaskReg oneMaskReg;
        AscendC::Reg::MaskReg blockMask;
        oneMaskReg = AscendC::Reg::UpdateMask<int64_t>(oneMask);
        AscendC::Reg::Arange(idxReg, 0);
        for (uint16_t i = 0; i < loopNum; i++) {
            AscendC::Reg::RegTensor<int64_t> addReg, idxRegTmp;
            AscendC::Reg::RegTensor<int64_t> dstRegTmp;
            AscendC::Reg::RegTensor<int64_t> offsetRegTmp;
            coreMask = AscendC::Reg::UpdateMask<int64_t>(realCoreNum);
            blockMask = AscendC::Reg::UpdateMask<int64_t>(blockNum);
            Muls(idxRegTmp, idxReg, OFFSET_NUM_16, coreMask);
            AscendC::Reg::Gather(addReg, addUbPtr, (AscendC::Reg::RegTensor<uint64_t>&)idxRegTmp, coreMask);
            AscendC::Reg::Reduce<Reg::ReduceType::SUM>(dstRegTmp, addReg, coreMask);
            AscendC::Reg::Reduce<Reg::ReduceType::SUM>(offsetRegTmp, addReg, blockMask);
            Add(dstReg, dstReg, dstRegTmp, oneMaskReg);
            Add(offsetReg, offsetReg, offsetRegTmp, oneMaskReg);
            AscendC::Reg::Adds(idxReg, idxReg, repeatElm, coreMask);
        }
        AscendC::Reg::StoreAlign(addUbPtr, dstReg, oneMaskReg);
        AscendC::Reg::StoreAlign(addUbPtr + 8, offsetReg, oneMaskReg);
    }
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::CopyIn(int32_t num, int32_t idx)
{
    LocalTensor<T1> xUb = inQueX_.AllocTensor<T1>();
    copyParams_.blockCount = 1;
    copyParams_.blockLen = num * sizeof(T1);
    copyParams_.srcStride = 0;
    copyParams_.dstStride = 0;
    DataCopyPad(xUb, xGm_[blockOffset_ + static_cast<int64_t>(idx) * processSize_], copyParams_, padParams_);
    inQueX_.EnQue(xUb);
}

template <typename T1, typename T2>
template <typename CLS_NAME, void (CLS_NAME::*ComputeOutputPtr)(LocalTensor<int32_t>& yUb)>
__aicore__ inline void NonZeroBigMask<T1, T2>::ComputeAndCopyOut(int32_t num, int32_t idx, CLS_NAME* objPtr)
{
    tileStart_ = blockOffset_ + static_cast<int64_t>(idx) * processSize_;
    LocalTensor<int32_t> yUb = outQueY_.AllocTensor<int32_t>();
    LocalTensor<T1> xUbCalc = inQueX_.DeQue<T1>();
    if constexpr (sizeof(T1) == sizeof(int8_t)) {
        SqzNonZeroNumB8(num, (__ubuf__ T1*)xUbCalc.GetPhyAddr(), (__ubuf__ int32_t*)yUb.GetPhyAddr(), idx);
    } else if constexpr (sizeof(T1) == sizeof(int16_t)) {
        SqzNonZeroNumB16(num, (__ubuf__ T1*)xUbCalc.GetPhyAddr(), (__ubuf__ int32_t*)yUb.GetPhyAddr(), idx);
    } else if constexpr (sizeof(T1) == sizeof(int32_t)) {
        SqzNonZeroNumB32(num, (__ubuf__ T1*)xUbCalc.GetPhyAddr(), (__ubuf__ int32_t*)yUb.GetPhyAddr(), idx);
    } else if constexpr (sizeof(T1) == sizeof(int64_t)) {
        SqzNonZeroNumB64(num, (__ubuf__ T1*)xUbCalc.GetPhyAddr(), (__ubuf__ int32_t*)yUb.GetPhyAddr(), idx);
    }
    inQueX_.FreeTensor(xUbCalc);

    if (arNum_ == 0) {
        outQueY_.FreeTensor(yUb);
        return;
    }

    if (shapeDim_ == 1) {
        CopyOutDim1(yUb);
        arOffset_ += arNum_;
    } else if (tiling_->needTranspose) {
        ComputeOutputAndTrans(yUb);
        CopyOutWithTrans();
        arOffset_ += arNum_ * shapeDim_;
    } else {
        (objPtr->*ComputeOutputPtr)(yUb);
        CopyOut();
        arOffset_ += arNum_;
    }

    outQueY_.FreeTensor(yUb);
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::ComputeOutputAndTrans(LocalTensor<int32_t>& yUb)
{
    auto srcPtr = (__ubuf__ uint32_t*)yUb.GetPhyAddr();
    __ubuf__ uint32_t* dstPtr = nullptr;
    if constexpr (IsSameType<T2, int64_t>::value) {
        dstPtr = (__ubuf__ uint32_t*)yUb[processSize_ * (shapeDim_ + 1)].GetPhyAddr();
    } else {
        dstPtr = (__ubuf__ uint32_t*)yUb[processSize_].GetPhyAddr();
    }

    if (shapeDim_ == 2) {
        TransOutputDim2(srcPtr, dstPtr);
    } else if (shapeDim_ == 4) {
        TransOutputDim4(srcPtr, dstPtr);
    } else {
        TransOutput(srcPtr, dstPtr);
    }

    CastOutput(yUb, processSize_ * (shapeDim_ + 1), arNum_ * shapeDim_, 1);
    outQueY_.EnQue(yUb);
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::TransOutputDim2(__ubuf__ uint32_t* srcPtr, __ubuf__ uint32_t* dstPtr)
{
    uint16_t repeatTimes = arNum_ / repeatElmB32_;
    uint16_t tailNum = arNum_ - repeatTimes * repeatElmB32_;
    uint16_t tailLoop = tailNum > 0 ? 1 : 0;
    uint32_t sreg = (uint32_t)tailNum * 2;
    LocalTensor<uint32_t> multipDim = multipDimUb.Get<uint32_t>();
    __VEC_SCOPE__
    {
        AscendC::Reg::MaskReg preg, preg1, preg2;
        AscendC::Reg::RegTensor<uint32_t> srcReg, divReg, shapeReg, subReg, mulReg, mReg, divReg0;
        AscendC::Reg::RegTensor<uint32_t> trans1Reg, trans2Reg;
        preg = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
        Duplicate(shapeReg, multipDim.GetValue(IDX_NUM_0));
        Duplicate(mReg, multipDim.GetValue(IDX_NUM_16));
        int16_t kValue = multipDim.GetValue(IDX_NUM_8);
        for (uint16_t i = 0; i < repeatTimes; i++) {
            AscendC::Reg::LoadAlign(srcReg, srcPtr + i * repeatElmB32_);
            Mull(divReg0, divReg, srcReg, mReg, preg);
            Add(divReg0, srcReg, divReg, preg);
            ShiftRights(divReg, divReg0, kValue, preg);
            Mul(mulReg, divReg, shapeReg, preg);
            Sub(subReg, srcReg, mulReg, preg);
            // 2维转置
            Interleave(trans1Reg, trans2Reg, divReg, subReg);
            AscendC::Reg::StoreAlign(dstPtr + i * repeatElmB32_ * 2, trans1Reg, preg);
            AscendC::Reg::StoreAlign(dstPtr + i * repeatElmB32_ * 2 + repeatElmB32_, trans2Reg, preg);
        }
        for (uint16_t i = 0; i < tailLoop; i++) {
            preg1 = AscendC::Reg::UpdateMask<int32_t>(sreg);
            preg2 = AscendC::Reg::UpdateMask<int32_t>(sreg);
            AscendC::Reg::LoadAlign(srcReg, srcPtr + repeatTimes * repeatElmB32_);
            Mull(divReg0, divReg, srcReg, mReg, preg);
            Add(divReg0, srcReg, divReg, preg);
            ShiftRights(divReg, divReg0, kValue, preg);
            Mul(mulReg, divReg, shapeReg, preg);
            Sub(subReg, srcReg, mulReg, preg);
            // 2维转置
            Interleave(trans1Reg, trans2Reg, divReg, subReg);
            AscendC::Reg::StoreAlign(dstPtr + repeatTimes * repeatElmB32_ * 2, trans1Reg, preg1);
            AscendC::Reg::StoreAlign(dstPtr + repeatTimes * repeatElmB32_ * 2 + repeatElmB32_, trans2Reg, preg2);
        }
    }
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::TransOutputDim4(__ubuf__ uint32_t* srcPtr, __ubuf__ uint32_t* dstPtr)
{
    uint16_t repeatTimes = arNum_ / repeatElmB32_;
    uint16_t tailNum = arNum_ - repeatTimes * repeatElmB32_;
    uint16_t tailLoop = tailNum > 0 ? 1 : 0;
    uint32_t sreg = (uint32_t)tailNum * 4;
    LocalTensor<uint32_t> multipDim = multipDimUb.Get<uint32_t>();
    __VEC_SCOPE__
    {
        uint32_t repeatElm = repeatElmB32_;
        AscendC::Reg::MaskReg preg, preg1, preg2, preg3, preg4;
        AscendC::Reg::RegTensor<uint32_t> srcReg, divReg, shapeReg0, shapeReg1, shapeReg2, subReg, mulReg;
        AscendC::Reg::RegTensor<uint32_t> divReg1, divReg2, trans1Reg, trans2Reg, trans3Reg, trans4Reg;
        AscendC::Reg::RegTensor<uint32_t> mReg0, mReg1, mReg2, divReg0;
        Duplicate(shapeReg0, multipDim.GetValue(IDX_NUM_0));
        Duplicate(shapeReg1, multipDim.GetValue(IDX_NUM_1));
        Duplicate(shapeReg2, multipDim.GetValue(IDX_NUM_2));
        Duplicate(mReg0, multipDim.GetValue(IDX_NUM_16));
        Duplicate(mReg1, multipDim.GetValue(IDX_NUM_16 + 1));
        Duplicate(mReg2, multipDim.GetValue(IDX_NUM_16 + 2));
        preg = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
        int16_t kValue0 = multipDim.GetValue(IDX_NUM_8);
        int16_t kValue1 = multipDim.GetValue(IDX_NUM_8 + 1);
        int16_t kValue2 = multipDim.GetValue(IDX_NUM_8 + 2);
        for (uint16_t i = 0; i < repeatTimes; i++) {
            AscendC::Reg::LoadAlign(srcReg, srcPtr + i * repeatElm);
            Mull(divReg0, divReg, srcReg, mReg0, preg);
            Add(divReg0, srcReg, divReg, preg);
            ShiftRights(divReg, divReg0, kValue0, preg);

            Mul(mulReg, divReg, shapeReg0, preg);
            Sub(subReg, srcReg, mulReg, preg);

            Mull(divReg0, divReg1, subReg, mReg1, preg);
            Add(divReg0, subReg, divReg1, preg);
            ShiftRights(divReg1, divReg0, kValue1, preg);
            Mul(mulReg, divReg1, shapeReg1, preg);
            Sub(subReg, subReg, mulReg, preg);

            Mull(divReg0, divReg2, subReg, mReg2, preg);
            Add(divReg0, subReg, divReg2, preg);
            ShiftRights(divReg2, divReg0, kValue2, preg);

            Mul(mulReg, divReg2, shapeReg2, preg);
            Sub(subReg, subReg, mulReg, preg);
            // 4维度转置
            Interleave(trans1Reg, trans2Reg, divReg, divReg2);
            Interleave(trans3Reg, trans4Reg, divReg1, subReg);
            Interleave(divReg, divReg1, trans1Reg, trans3Reg);
            Interleave(divReg2, subReg, trans2Reg, trans4Reg);

            AscendC::Reg::StoreAlign(dstPtr + i * repeatElm * 4, divReg, preg);
            AscendC::Reg::StoreAlign(dstPtr + i * repeatElm * 4 + repeatElm, divReg1, preg);
            AscendC::Reg::StoreAlign(dstPtr + i * repeatElm * 4 + repeatElm * 2, divReg2, preg);
            AscendC::Reg::StoreAlign(dstPtr + i * repeatElm * 4 + repeatElm * 3, subReg, preg);
        }
        // process tail
        for (uint16_t i = 0; i < tailLoop; i++) {
            AscendC::Reg::LoadAlign(srcReg, srcPtr + repeatTimes * repeatElm);
            Mull(divReg0, divReg, srcReg, mReg0, preg);
            Add(divReg0, srcReg, divReg, preg);
            ShiftRights(divReg, divReg0, kValue0, preg);

            Mul(mulReg, divReg, shapeReg0, preg);
            Sub(subReg, srcReg, mulReg, preg);

            Mull(divReg0, divReg1, subReg, mReg1, preg);
            Add(divReg0, subReg, divReg1, preg);
            ShiftRights(divReg1, divReg0, kValue1, preg);
            Mul(mulReg, divReg1, shapeReg1, preg);
            Sub(subReg, subReg, mulReg, preg);

            Mull(divReg0, divReg2, subReg, mReg2, preg);
            Add(divReg0, subReg, divReg2, preg);
            ShiftRights(divReg2, divReg0, kValue2, preg);

            Mul(mulReg, divReg2, shapeReg2, preg);
            Sub(subReg, subReg, mulReg, preg);

            Interleave(trans1Reg, trans2Reg, divReg, divReg2);
            Interleave(trans3Reg, trans4Reg, divReg1, subReg);
            Interleave(divReg, divReg1, trans1Reg, trans3Reg);
            Interleave(divReg2, subReg, trans2Reg, trans4Reg);
            preg1 = AscendC::Reg::UpdateMask<int32_t>(sreg);
            preg2 = AscendC::Reg::UpdateMask<int32_t>(sreg);
            preg3 = AscendC::Reg::UpdateMask<int32_t>(sreg);
            preg4 = AscendC::Reg::UpdateMask<int32_t>(sreg);
            AscendC::Reg::StoreAlign(dstPtr + repeatTimes * repeatElm * 4, divReg, preg1);
            AscendC::Reg::StoreAlign(dstPtr + repeatTimes * repeatElm * 4 + repeatElm, divReg1, preg2);
            AscendC::Reg::StoreAlign(dstPtr + repeatTimes * repeatElm * 4 + repeatElm * 2, divReg2, preg3);
            AscendC::Reg::StoreAlign(dstPtr + repeatTimes * repeatElm * 4 + repeatElm * 3, subReg, preg4);
        }
    }
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::TransOutput(__ubuf__ uint32_t* srcPtr, __ubuf__ uint32_t* dstPtr)
{
    if (shapeDim_ == DIM8_COORD_COUNT) {
        uint16_t fullGroups = static_cast<uint16_t>(arNum_ / repeatElmB32_);
        uint32_t tailRows = static_cast<uint32_t>(arNum_ % repeatElmB32_);
        if (fullGroups > 0) {
            TransOutputDim8(srcPtr, dstPtr, fullGroups);
        }
        if (tailRows > 0) {
            uint64_t srcOffset = static_cast<uint64_t>(fullGroups) * repeatElmB32_;
            uint64_t dstOffset = srcOffset * DIM8_COORD_COUNT;
            TransOutputGeneral(srcPtr + srcOffset, dstPtr + dstOffset, tailRows);
        }
        return;
    }
    TransOutputGeneral(srcPtr, dstPtr, static_cast<uint32_t>(arNum_));
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::TransOutputDim8(__ubuf__ uint32_t* srcPtr, __ubuf__ uint32_t* dstPtr,
                                                               uint16_t fullGroups)
{
    LocalTensor<uint32_t> multipDim = multipDimUb.Get<uint32_t>();
    const uint32_t vectorLen = repeatElmB32_;
    auto* params = reinterpret_cast<__ubuf__ uint32_t*>(multipDim.GetPhyAddr());
    if (fullGroups == 1) {
        asc_vf_call<TransOutputDim8Vf<false>>(srcPtr, dstPtr, params, vectorLen, fullGroups);
    } else {
        asc_vf_call<TransOutputDim8Vf<true>>(srcPtr, dstPtr, params, vectorLen, fullGroups);
    }
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::TransOutputGeneral(__ubuf__ uint32_t* srcPtr, __ubuf__ uint32_t* dstPtr,
                                                                  uint32_t rows)
{
    uint16_t repeatTimes = CeilDivision(rows, repeatElmB32_);
    uint16_t loopShape = shapeDim_ - 2;
    uint32_t sreg = rows;
    uint32_t repeatElmB32 = repeatElmB32_;
    LocalTensor<uint32_t> multipDim = multipDimUb.Get<uint32_t>();
    __VEC_SCOPE__
    {
        AscendC::Reg::MaskReg preg;
        AscendC::Reg::RegTensor<uint32_t> srcReg, divReg1, divReg, shape12Reg, shape2Reg, mReg, divReg0;
        AscendC::Reg::RegTensor<uint32_t> mulReg, mul2Reg, subReg, idxTransReg, addidxReg, mReg1;
        AscendC::Reg::RegTensor<int32_t> idxReg;
        Duplicate(shape12Reg, multipDim.GetValue(IDX_NUM_0));
        Duplicate(mReg, multipDim.GetValue(IDX_NUM_16));
        int16_t kValue = (int16_t)(multipDim.GetValue(IDX_NUM_8));
        AscendC::Reg::Arange(idxReg, 0);
        for (uint16_t i = 0; i < repeatTimes; i++) {
            preg = AscendC::Reg::UpdateMask<int32_t>(sreg);
            AscendC::Reg::LoadAlign(srcReg, srcPtr + i * repeatElmB32);
            // first output
            Mull(divReg0, divReg, srcReg, mReg, preg);
            Add(divReg0, srcReg, divReg, preg);
            ShiftRights(divReg, divReg0, kValue, preg);

            Mul(mulReg, divReg, shape12Reg, preg);
            Sub(subReg, srcReg, mulReg, preg);
            Muls(idxTransReg, (AscendC::Reg::RegTensor<uint32_t>&)idxReg, shapeDim_, preg);
            AscendC::Reg::Scatter(dstPtr, divReg, idxTransReg, preg);
            AscendC::Reg::Adds(idxReg, idxReg, repeatElmB32, preg);
            // middle outputs
            for (uint16_t j = 0; j < loopShape; j++) {
                Duplicate(shape2Reg, multipDim.GetValue(j + 1));
                Duplicate(mReg1, multipDim.GetValue(j + IDX_NUM_16 + 1));
                Mull(divReg0, divReg1, subReg, mReg1, preg);
                Add(divReg0, subReg, divReg1, preg);
                ShiftRights(divReg1, divReg0, (int16_t)(multipDim.GetValue(j + IDX_NUM_8 + 1)), preg);
                Mul(mul2Reg, divReg1, shape2Reg, preg);
                Sub(subReg, subReg, mul2Reg, preg);
                Adds(addidxReg, idxTransReg, j + 1, preg);
                AscendC::Reg::Scatter(dstPtr, divReg1, addidxReg, preg);
            }
            // last output
            Adds(addidxReg, idxTransReg, loopShape + 1, preg);
            AscendC::Reg::Scatter(dstPtr, subReg, addidxReg, preg);
        }
    }
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::CopyOutWithTrans()
{
    LocalTensor<int32_t> yUb = outQueY_.DeQue<int32_t>();

    DataCopyExtParams copyOutIndiceParams{1, 0, 0, 0, 0};
    copyOutIndiceParams.blockCount = 1;
    copyOutIndiceParams.blockLen = arNum_ * shapeDim_ * sizeof(T2);
    copyOutIndiceParams.srcStride = 0;
    copyOutIndiceParams.dstStride = 0;

    uint64_t offset = gmOffset_ + arOffset_;
    if constexpr (IsSameType<T2, int64_t>::value) {
        offset *= 2;
    }
    DataCopyPad(yGm_[offset], yUb[processSize_], copyOutIndiceParams);
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::ComputeOutputBaseFunc(
    __ubuf__ uint32_t* srcPtr, __ubuf__ uint32_t* dstPtr, __ubuf__ uint32_t* dstLastPtr, MaskReg& preg, AddrReg& vagReg,
    RegTensor<uint32_t>& srcReg, RegTensor<uint32_t>& subReg, RegTensor<uint32_t>& shapeReg,
    RegTensor<uint32_t>& mulReg, RegTensor<uint32_t>& mReg, RegTensor<uint32_t>& divReg0, RegTensor<uint32_t>& divReg1,
    uint32_t sValue, uint32_t mValue, int16_t kValue)
{
    AscendC::Reg::LoadAlign(srcReg, srcPtr, vagReg);
    Duplicate(shapeReg, sValue);
    Duplicate(mReg, mValue);
    Mull(divReg0, divReg1, srcReg, mReg, preg);
    Add(divReg0, srcReg, divReg1, preg);
    ShiftRights(divReg1, divReg0, kValue, preg);
    AscendC::Reg::StoreAlign(dstPtr, divReg1, vagReg, preg);
    Mul(mulReg, divReg1, shapeReg, preg);
    Sub(subReg, srcReg, mulReg, preg);
    AscendC::Reg::StoreAlign(dstLastPtr, subReg, vagReg, preg);
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::ComputeOutput(LocalTensor<int32_t>& yUb)
{
    LocalTensor<uint32_t> multipDim = multipDimUb.Get<uint32_t>();
    uint16_t repeatTimes = CeilDivision(arNum_, repeatElmB32_);
    uint16_t loopShape = shapeDim_ - 2;
    uint32_t sreg = (uint32_t)arNum_;
    auto srcPtr = (__ubuf__ uint32_t*)yUb.GetPhyAddr();
    __ubuf__ uint32_t* dstPtr = nullptr;
    if constexpr (IsSameType<T2, int64_t>::value) {
        dstPtr = (__ubuf__ uint32_t*)yUb[processSize_ * (shapeDim_ + 1)].GetPhyAddr();
    } else {
        dstPtr = (__ubuf__ uint32_t*)yUb[processSize_].GetPhyAddr();
    }

    __VEC_SCOPE__
    {
        AscendC::Reg::MaskReg preg;
        AscendC::Reg::RegTensor<uint32_t> srcReg, subReg, divReg, divReg1, shapeReg0, shape2Reg;
        AscendC::Reg::RegTensor<uint32_t> mulReg, mReg0, mReg1, divReg0;
        AscendC::Reg::RegTensor<uint32_t> mul2Reg;
        Duplicate(shapeReg0, multipDim.GetValue(IDX_NUM_0));
        Duplicate(mReg0, multipDim.GetValue(IDX_NUM_16));
        int16_t kValue = (int16_t)(multipDim.GetValue(IDX_NUM_8));
        for (uint16_t i = 0; i < repeatTimes; i++) {
            preg = AscendC::Reg::UpdateMask<int32_t>(sreg);
            AscendC::Reg::LoadAlign(srcReg, srcPtr + i * repeatElmB32_);
            // first output
            Mull(divReg0, divReg, srcReg, mReg0, preg);
            Add(divReg0, srcReg, divReg, preg);
            ShiftRights(divReg, divReg0, kValue, preg);
            AscendC::Reg::StoreAlign(dstPtr + i * repeatElmB32_, divReg, preg);
            Mul(mulReg, divReg, shapeReg0, preg);
            Sub(subReg, srcReg, mulReg, preg);
            // middle outputs
            for (uint16_t j = 0; j < loopShape; j++) {
                Duplicate(shape2Reg, multipDim.GetValue(j + 1));
                Duplicate(mReg1, multipDim.GetValue(j + IDX_NUM_16 + 1));
                Mull(divReg0, divReg1, subReg, mReg1, preg);
                Add(divReg0, subReg, divReg1, preg);
                ShiftRights(divReg1, divReg0, (int16_t)(multipDim.GetValue(j + IDX_NUM_8 + 1)), preg);
                AscendC::Reg::StoreAlign(dstPtr + processSize_ * (j + 1) + i * repeatElmB32_, divReg1, preg);
                Mul(mul2Reg, divReg1, shape2Reg, preg);
                Sub(subReg, subReg, mul2Reg, preg);
            }
            // last output
            AscendC::Reg::StoreAlign(dstPtr + processSize_ * (shapeDim_ - 1) + i * repeatElmB32_, subReg, preg);
        }
    }
    CastOutput(yUb, processSize_ * (shapeDim_ + 1), arNum_, shapeDim_);
    outQueY_.EnQue(yUb);
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::CopyOut()
{
    LocalTensor<int32_t> yUb = outQueY_.DeQue<int32_t>();

    DataCopyExtParams copyOutIndiceParams{1, 0, 0, 0, 0};
    copyOutIndiceParams.blockCount = shapeDim_;
    copyOutIndiceParams.blockLen = arNum_ * sizeof(T2);
    int32_t alignNum = CeilDivision(arNum_, elementPerBlock_) * elementPerBlock_;
    copyOutIndiceParams.srcStride = (processSize_ - alignNum) / elementPerBlock_;
    copyOutIndiceParams.dstStride = (allNum_ - arNum_) * sizeof(T2);
    uint64_t offset = gmOffset_ + arOffset_;
    if constexpr (IsSameType<T2, int64_t>::value) {
        offset *= 2;
    }
    DataCopyPad(yGm_[offset], yUb[processSize_], copyOutIndiceParams);
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::CopyOutDim1(LocalTensor<int32_t>& yUb)
{
    CastOutput(yUb, 0, arNum_, 1);
    outQueY_.EnQue(yUb);
    LocalTensor<int32_t> yUbOut = outQueY_.DeQue<int32_t>();

    DataCopyExtParams copyOutIndiceParams{1, 0, 0, 0, 0};
    copyOutIndiceParams.blockCount = 1;
    copyOutIndiceParams.blockLen = arNum_ * sizeof(T2);
    copyOutIndiceParams.srcStride = 0;
    copyOutIndiceParams.dstStride = (allNum_ - arNum_) * sizeof(T2);

    if constexpr (IsSameType<T2, int64_t>::value) {
        DataCopyPad(yGm_[(gmOffset_ + arOffset_) * 2], yUbOut[processSize_], copyOutIndiceParams);
    } else {
        DataCopyPad(yGm_[gmOffset_ + arOffset_], yUbOut, copyOutIndiceParams);
    }
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::CastOutput(LocalTensor<int32_t>& yUb, int32_t srcOffset, int32_t num,
                                                          uint16_t dims)
{
    if constexpr (IsSameType<T2, int64_t>::value) {
        // need cast to int64
        uint16_t repeatTimes = CeilDivision(num, repeatElmB64_);
        uint16_t tail = num % repeatElmB64_ * 2;
        tail = tail == 0 ? repeatElmB64_ * 2 : tail;
        auto srcPtr = (__ubuf__ int32_t*)yUb[srcOffset].GetPhyAddr();
        auto dstPtr = (__ubuf__ int32_t*)yUb[processSize_].GetPhyAddr();
        uint16_t srcOffsetJ = processSize_;
        uint16_t dstOffsetJ = processSize_ * 2;
        uint16_t srcOffsetI = repeatElmB64_;
        uint16_t dstOffsetI = repeatElmB32_;
        __VEC_SCOPE__
        {
            AscendC::Reg::MaskReg pregTail, pregAll, preg;
            AscendC::Reg::RegTensor<int32_t> srcReg;
            AscendC::Reg::RegTensor<int64_t> dstReg;
            for (uint16_t j = 0; j < dims; j++) {
                uint32_t sreg = num * 2;
                for (uint16_t i = 0; i < repeatTimes; i++) {
                    preg = AscendC::Reg::UpdateMask<int32_t>(sreg);
                    AscendC::Reg::AddrReg srcAreg = AscendC::Reg::CreateAddrReg<uint32_t>(j, srcOffsetJ, i, srcOffsetI);
                    AscendC::Reg::AddrReg dstAreg = AscendC::Reg::CreateAddrReg<uint32_t>(j, dstOffsetJ, i, dstOffsetI);
                    AscendC::Reg::LoadAlign<int32_t, AscendC::Reg::LoadDist::DIST_UNPACK_B32>(srcReg, srcPtr, srcAreg);
                    AscendC::Reg::StoreAlign(dstPtr, srcReg, dstAreg, preg);
                }
            }
        }
        if (relativeIdx_) {
            if (shapeDim_ == 1) {
                AddTileBaseToInt64(reinterpret_cast<__ubuf__ int64_t*>(dstPtr));
            } else if (dims == 1) {
                AddTileBaseToCoord<true>(reinterpret_cast<__ubuf__ int64_t*>(dstPtr),
                                         reinterpret_cast<__ubuf__ uint32_t*>(yUb.GetPhyAddr()));
            } else {
                AddTileBaseToCoord<false>(reinterpret_cast<__ubuf__ int64_t*>(dstPtr),
                                          reinterpret_cast<__ubuf__ uint32_t*>(yUb.GetPhyAddr()));
            }
        }
    } else if (relativeIdx_) {
        // int32 输出：坐标先按相对本 tile 的下标反解（可 int32 表示），再回加 tile 基址。
        // 仅当元素总数超 int32 时才需要该补偿；此时维度必须 <= INT32_MAX（Host 侧校验）。
        bool interleaved = (dims == 1) && (shapeDim_ > 1);
        AddTileBaseToCoord32(yUb, interleaved);
    }
}

__simd_vf__ inline void AddNonZeroTileBaseVf(__ubuf__ int64_t* dstPtr, int64_t base, uint32_t count,
                                             uint32_t repeatSize, uint16_t repeats)
{
    AscendC::Reg::RegTensor<int64_t> dstReg;
    AscendC::Reg::RegTensor<int64_t> baseReg;
    AscendC::Reg::Duplicate(baseReg, base);
    for (uint16_t i = 0; i < repeats; i++) {
        auto mask = AscendC::Reg::UpdateMask<int64_t>(count);
        AscendC::Reg::LoadAlign(dstReg, dstPtr + i * repeatSize);
        AscendC::Reg::Add(dstReg, dstReg, baseReg, mask);
        AscendC::Reg::StoreAlign(dstPtr + i * repeatSize, dstReg, mask);
    }
}

template <bool HasCarryIn>
__simd_vf__ inline void AddNonZeroCoordBaseVf(__ubuf__ int64_t* coordPtr, __ubuf__ uint32_t* carryPtr, uint32_t step,
                                              int64_t base, int64_t dimSize, uint32_t count, uint32_t repeatSize,
                                              uint16_t repeats)
{
    AscendC::Reg::RegTensor<int64_t, AscendC::Reg::RegTraitNumTwo> coordReg;
    AscendC::Reg::RegTensor<int64_t, AscendC::Reg::RegTraitNumTwo> baseReg;
    AscendC::Reg::RegTensor<int64_t, AscendC::Reg::RegTraitNumTwo> dimReg;
    AscendC::Reg::RegTensor<int64_t, AscendC::Reg::RegTraitNumTwo> carryReg;
    AscendC::Reg::RegTensor<int64_t, AscendC::Reg::RegTraitNumTwo> zeroReg;
    AscendC::Reg::RegTensor<uint32_t> indexReg;
    AscendC::Reg::RegTensor<int32_t> sequenceReg;
    AscendC::Reg::RegTensor<uint32_t> carryOutReg;
    AscendC::Reg::RegTensor<uint32_t> oneReg;
    AscendC::Reg::RegTensor<uint32_t> zero32Reg;
    AscendC::Reg::MaskReg cmpMask;
    AscendC::Reg::Duplicate(baseReg, base);
    AscendC::Reg::Duplicate(dimReg, dimSize);
    AscendC::Reg::Duplicate(zeroReg, static_cast<int64_t>(0));
    AscendC::Reg::Duplicate(oneReg, 1U);
    AscendC::Reg::Duplicate(zero32Reg, 0U);
    AscendC::Reg::Arange(sequenceReg, 0);
    auto allMask = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::Muls(indexReg, reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>&>(sequenceReg), step, allMask);
    for (uint16_t i = 0; i < repeats; i++) {
        // Two-register int64 tensors have repeatSize (32-bit register width) lanes.
        auto mask = AscendC::Reg::UpdateMask<uint32_t>(count);
        AscendC::Reg::Gather(coordReg, coordPtr + i * repeatSize * step, indexReg, mask);
        AscendC::Reg::Add(coordReg, coordReg, baseReg, mask);
        if constexpr (HasCarryIn) {
            AscendC::Reg::Duplicate(carryReg, static_cast<int64_t>(0));
            AscendC::Reg::LoadAlign(reinterpret_cast<AscendC::Reg::RegTensor<uint32_t>&>(carryReg.reg[0]),
                                    carryPtr + i * repeatSize);
            AscendC::Reg::Add(coordReg, coordReg, carryReg, mask);
        }
        AscendC::Reg::Compare<int64_t, CMPMODE::GE>(cmpMask, coordReg, dimReg, mask);
        AscendC::Reg::Select(carryReg, dimReg, zeroReg, cmpMask);
        AscendC::Reg::Sub(coordReg, coordReg, carryReg, mask);
        AscendC::Reg::Select(carryOutReg, oneReg, zero32Reg, cmpMask);
        AscendC::Reg::StoreAlign(carryPtr + i * repeatSize, carryOutReg, mask);
        AscendC::Reg::Scatter(coordPtr + i * repeatSize * step, coordReg, indexReg, mask);
    }
}

template <bool HasCarryIn>
__simd_vf__ inline void AddNonZeroCoordBaseVfU32(__ubuf__ uint32_t* coordPtr, __ubuf__ uint32_t* carryPtr,
                                                 uint32_t step, uint32_t base, uint32_t dimSize, uint32_t count,
                                                 uint32_t repeatSize, uint16_t repeats)
{
    AscendC::Reg::RegTensor<uint32_t> coordReg;
    AscendC::Reg::RegTensor<uint32_t> baseReg;
    AscendC::Reg::RegTensor<uint32_t> dimReg;
    AscendC::Reg::RegTensor<uint32_t> carryReg;
    AscendC::Reg::RegTensor<uint32_t> zeroReg;
    AscendC::Reg::RegTensor<uint32_t> indexReg;
    AscendC::Reg::RegTensor<uint32_t> sequenceReg;
    AscendC::Reg::RegTensor<uint32_t> carryOutReg;
    AscendC::Reg::RegTensor<uint32_t> oneReg;
    AscendC::Reg::RegTensor<uint32_t> zero32Reg;
    AscendC::Reg::MaskReg cmpMask;
    AscendC::Reg::Duplicate(baseReg, base);
    AscendC::Reg::Duplicate(dimReg, dimSize);
    AscendC::Reg::Duplicate(zeroReg, 0U);
    AscendC::Reg::Duplicate(oneReg, 1U);
    AscendC::Reg::Duplicate(zero32Reg, 0U);
    AscendC::Reg::Arange(reinterpret_cast<AscendC::Reg::RegTensor<int32_t>&>(sequenceReg), 0);
    auto allMask = AscendC::Reg::CreateMask<uint32_t, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::Muls(indexReg, sequenceReg, step, allMask);
    for (uint16_t i = 0; i < repeats; i++) {
        auto mask = AscendC::Reg::UpdateMask<uint32_t>(count);
        AscendC::Reg::Gather(coordReg, coordPtr + i * repeatSize * step, indexReg, mask);
        // coord/base 均 < dimSize <= INT32_MAX，累加和 < 2^32，用 uint32 运算不会回绕
        AscendC::Reg::Add(coordReg, coordReg, baseReg, mask);
        if constexpr (HasCarryIn) {
            AscendC::Reg::LoadAlign(carryReg, carryPtr + i * repeatSize);
            AscendC::Reg::Add(coordReg, coordReg, carryReg, mask);
        }
        AscendC::Reg::Compare<uint32_t, CMPMODE::GE>(cmpMask, coordReg, dimReg, mask);
        AscendC::Reg::Select(carryReg, dimReg, zeroReg, cmpMask);
        AscendC::Reg::Sub(coordReg, coordReg, carryReg, mask);
        AscendC::Reg::Select(carryOutReg, oneReg, zero32Reg, cmpMask);
        AscendC::Reg::StoreAlign(carryPtr + i * repeatSize, carryOutReg, mask);
        AscendC::Reg::Scatter(coordPtr + i * repeatSize * step, coordReg, indexReg, mask);
    }
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::AddTileBaseToInt64(__ubuf__ int64_t* dstPtr)
{
    asc_vf_call<AddNonZeroTileBaseVf>(dstPtr, tileStart_, static_cast<uint32_t>(arNum_),
                                      static_cast<uint32_t>(repeatElmB64_),
                                      static_cast<uint16_t>(CeilDivision(arNum_, repeatElmB64_)));
}

template <typename T1, typename T2>
template <bool Interleaved>
__aicore__ inline void NonZeroBigMask<T1, T2>::AddTileBaseToCoord(__ubuf__ int64_t* dstPtr, __ubuf__ uint32_t* carryPtr)
{
    int64_t rem = tileStart_;
    for (int32_t j = 0; j < shapeDim_; j++) {
        int64_t stride = j + 1 < shapeDim_ ? tiling_->mulInDimRList[j] : 1;
        baseCoord_[j] = rem / stride;
        rem %= stride;
    }
    uint32_t step = Interleaved ? shapeDim_ : 1;
    uint16_t repeats = CeilDivision(arNum_, repeatElmB32_);
    for (int32_t j = shapeDim_ - 1; j >= 0; j--) {
        __ubuf__ int64_t* coordPtr = Interleaved ? dstPtr + j : dstPtr + j * processSize_;
        if (j == shapeDim_ - 1) {
            asc_vf_call<AddNonZeroCoordBaseVf<false>>(coordPtr, carryPtr, step, baseCoord_[j], dimSize_[j],
                                                      static_cast<uint32_t>(arNum_),
                                                      static_cast<uint32_t>(repeatElmB32_), repeats);
        } else {
            asc_vf_call<AddNonZeroCoordBaseVf<true>>(coordPtr, carryPtr, step, baseCoord_[j], dimSize_[j],
                                                     static_cast<uint32_t>(arNum_),
                                                     static_cast<uint32_t>(repeatElmB32_), repeats);
        }
    }
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::AddTileBaseToCoord32(LocalTensor<int32_t>& yUb, bool interleaved)
{
    int64_t rem = tileStart_;
    for (int32_t j = 0; j < shapeDim_; j++) {
        int64_t stride = j + 1 < shapeDim_ ? tiling_->mulInDimRList[j] : 1;
        baseCoord_[j] = rem / stride;
        rem %= stride;
    }
    // int32 输出的坐标区从 yUb[processSize_] 开始（原始下标区在 yUb 起始，已不再使用，可复用为进位缓冲）
    auto coordBase = reinterpret_cast<__ubuf__ uint32_t*>(yUb[processSize_].GetPhyAddr());
    auto carryPtr = reinterpret_cast<__ubuf__ uint32_t*>(yUb.GetPhyAddr());
    uint32_t step = interleaved ? shapeDim_ : 1U;
    uint16_t repeats = static_cast<uint16_t>(
        CeilDivision(static_cast<int32_t>(arNum_), static_cast<int32_t>(repeatElmB32_)));
    for (int32_t j = shapeDim_ - 1; j >= 0; j--) {
        __ubuf__ uint32_t* coordPtr = interleaved ? coordBase + j : coordBase + static_cast<int64_t>(j) * processSize_;
        if (j == shapeDim_ - 1) {
            asc_vf_call<AddNonZeroCoordBaseVfU32<false>>(coordPtr, carryPtr, step, static_cast<uint32_t>(baseCoord_[j]),
                                                         static_cast<uint32_t>(dimSize_[j]),
                                                         static_cast<uint32_t>(arNum_), repeatElmB32_, repeats);
        } else {
            asc_vf_call<AddNonZeroCoordBaseVfU32<true>>(coordPtr, carryPtr, step, static_cast<uint32_t>(baseCoord_[j]),
                                                        static_cast<uint32_t>(dimSize_[j]),
                                                        static_cast<uint32_t>(arNum_), repeatElmB32_, repeats);
        }
    }
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::SqzNonZeroNumB8(int32_t processNum, __ubuf__ T1* xUbPtr,
                                                               __ubuf__ int32_t* yUbPtr, int32_t idx)
{
    uint16_t repeatTimes = CeilDivision(processNum, repeatElmB8_);
    int32_t startIdx = relativeIdx_ ? 0 : static_cast<int32_t>(blockOffset_ + static_cast<int64_t>(idx) * processSize_);
    int32_t repeatElmB8 = repeatElmB8_;
    int32_t offsetValue = GetVRegSize() / sizeof(int32_t);
    int32_t offsetNumSub = offsetValue - static_cast<int32_t>(GetVRegSize());
    int32_t offsetNum = offsetNumSub + repeatElmB8;
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<T1> xSrcReg;
        uint32_t sreg = processNum;
        AscendC::Reg::ClearSpr<SpecialPurposeReg::AR>();
        AscendC::Reg::MaskReg preg, preg1, cmpReg, pregLower, pregHigher, maskReg1, maskReg2, maskReg3, maskReg4;
        AscendC::Reg::UnalignRegForStore ureg0;
        RegTensor<int32_t> vsqzReg;
        RegTensor<int32_t> idsReg;
        preg1 = AscendC::Reg::CreateMask<int32_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::Arange(idsReg, startIdx);
        for (uint16_t i = 0; i < repeatTimes; i++) {
            preg = AscendC::Reg::UpdateMask<T1>(sreg);
            AscendC::Reg::LoadAlign(xSrcReg, xUbPtr + i * repeatElmB8);
            Reg::Compares<T1, CMPMODE::NE>(cmpReg, xSrcReg, (T1)0, preg);

            AscendC::Reg::UnPack<AscendC::Reg::HighLowPart::LOWEST>(pregLower, cmpReg);
            AscendC::Reg::UnPack<AscendC::Reg::HighLowPart::LOWEST>(maskReg1, pregLower);
            AscendC::Reg::UnPack<AscendC::Reg::HighLowPart::HIGHEST>(maskReg2, pregLower);

            AscendC::Reg::UnPack<AscendC::Reg::HighLowPart::HIGHEST>(pregHigher, cmpReg);
            AscendC::Reg::UnPack<AscendC::Reg::HighLowPart::LOWEST>(maskReg3, pregHigher);
            AscendC::Reg::UnPack<AscendC::Reg::HighLowPart::HIGHEST>(maskReg4, pregHigher);

            AscendC::Reg::Squeeze<int32_t, Reg::GatherMaskMode::STORE_REG>(vsqzReg, idsReg, maskReg1);
            AscendC::Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(yUbPtr, vsqzReg, ureg0);

            AscendC::Reg::Adds(idsReg, idsReg, offsetValue, preg1);
            AscendC::Reg::Squeeze<int32_t, Reg::GatherMaskMode::STORE_REG>(vsqzReg, idsReg, maskReg2);
            AscendC::Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(yUbPtr, vsqzReg, ureg0);

            AscendC::Reg::Adds(idsReg, idsReg, offsetValue, preg1);
            AscendC::Reg::Squeeze<int32_t, Reg::GatherMaskMode::STORE_REG>(vsqzReg, idsReg, maskReg3);
            AscendC::Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(yUbPtr, vsqzReg, ureg0);

            AscendC::Reg::Adds(idsReg, idsReg, offsetValue, preg1);
            AscendC::Reg::Squeeze<int32_t, Reg::GatherMaskMode::STORE_REG>(vsqzReg, idsReg, maskReg4);
            AscendC::Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(yUbPtr, vsqzReg, ureg0);

            AscendC::Reg::Adds(idsReg, idsReg, offsetNum, preg1);
        }
        AscendC::Reg::StoreUnAlignPost(yUbPtr, ureg0);
    }
    arNum_ = (AscendC::Reg::GetSpr<SpecialPurposeReg::AR>()) / 4;
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::SqzNonZeroNumB16(int32_t processNum, __ubuf__ T1* xUbPtr,
                                                                __ubuf__ int32_t* yUbPtr, int32_t idx)
{
    uint16_t repeatTimes = CeilDivision(processNum, repeatElmB16_);
    int32_t startIdx = relativeIdx_ ? 0 : static_cast<int32_t>(blockOffset_ + static_cast<int64_t>(idx) * processSize_);
    int32_t repeatElmB16 = repeatElmB16_;
    int32_t offsetValue = GetVRegSize() / sizeof(int32_t);
    int32_t offsetNum = repeatElmB16 - offsetValue;
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<T1> xSrcReg;
        uint32_t sreg = processNum;
        AscendC::Reg::ClearSpr<SpecialPurposeReg::AR>();
        AscendC::Reg::MaskReg preg, preg1, cmpReg, pregLower, pregHigher;
        Reg::UnalignRegForStore ureg0;
        RegTensor<int32_t> vsqzReg;
        RegTensor<int32_t> idsReg;
        preg1 = AscendC::Reg::CreateMask<int32_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::Arange(idsReg, startIdx);
        for (uint16_t i = 0; i < repeatTimes; i++) {
            preg = AscendC::Reg::UpdateMask<T1>(sreg);
            AscendC::Reg::LoadAlign(xSrcReg, xUbPtr + i * repeatElmB16_);
            Reg::Compares<T1, CMPMODE::NE>(cmpReg, xSrcReg, (T1)0, preg);

            AscendC::Reg::UnPack<AscendC::Reg::HighLowPart::LOWEST>(pregLower, cmpReg);
            AscendC::Reg::UnPack<AscendC::Reg::HighLowPart::HIGHEST>(pregHigher, cmpReg);

            AscendC::Reg::Squeeze<int32_t, Reg::GatherMaskMode::STORE_REG>(vsqzReg, idsReg, pregLower);
            AscendC::Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(yUbPtr, vsqzReg, ureg0);

            AscendC::Reg::Adds(idsReg, idsReg, offsetValue, preg1);
            AscendC::Reg::Squeeze<int32_t, Reg::GatherMaskMode::STORE_REG>(vsqzReg, idsReg, pregHigher);
            AscendC::Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(yUbPtr, vsqzReg, ureg0);

            AscendC::Reg::Adds(idsReg, idsReg, offsetNum, preg1);
        }
        AscendC::Reg::StoreUnAlignPost(yUbPtr, ureg0);
    }
    arNum_ = (AscendC::Reg::GetSpr<SpecialPurposeReg::AR>()) / 4;
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::SqzNonZeroNumB32(int32_t processNum, __ubuf__ T1* xUbPtr,
                                                                __ubuf__ int32_t* yUbPtr, int32_t idx)
{
    uint16_t repeatTimes = CeilDivision(processNum, repeatElmB32_);
    int32_t startIdx = relativeIdx_ ? 0 : static_cast<int32_t>(blockOffset_ + static_cast<int64_t>(idx) * processSize_);
    int32_t repeatElmB32 = repeatElmB32_;
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<T1> xSrcReg;
        uint32_t sreg = processNum;
        AscendC::Reg::ClearSpr<SpecialPurposeReg::AR>();
        AscendC::Reg::MaskReg preg, preg1, cmpReg;
        Reg::UnalignRegForStore ureg0;
        RegTensor<int32_t> vsqzReg;
        RegTensor<int32_t> idsReg;
        preg1 = AscendC::Reg::CreateMask<int32_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::Arange(idsReg, startIdx);
        for (uint16_t i = 0; i < repeatTimes; i++) {
            preg = AscendC::Reg::UpdateMask<T1>(sreg);
            AscendC::Reg::LoadAlign(xSrcReg, xUbPtr + i * repeatElmB32);
            Reg::Compares<T1, CMPMODE::NE>(cmpReg, xSrcReg, (T1)0, preg);
            AscendC::Reg::Squeeze<int32_t, Reg::GatherMaskMode::STORE_REG>(vsqzReg, idsReg, cmpReg);
            AscendC::Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(yUbPtr, vsqzReg, ureg0);
            AscendC::Reg::Adds(idsReg, idsReg, repeatElmB32, preg1);
        }
        AscendC::Reg::StoreUnAlignPost(yUbPtr, ureg0);
    }
    arNum_ = (AscendC::Reg::GetSpr<SpecialPurposeReg::AR>()) / 4;
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::SqzNonZeroNumB64(int32_t processNum, __ubuf__ T1* xUbPtr,
                                                                __ubuf__ int32_t* yUbPtr, int32_t idx)
{
    uint16_t repeatTimes = CeilDivision(processNum, repeatElmB64_);
    uint64_t startIdx = relativeIdx_ ? 0 :
                                       static_cast<uint64_t>(blockOffset_ + static_cast<int64_t>(idx) * processSize_);
    int32_t repeatElmB64 = repeatElmB64_;
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<T1> xSrcReg;
        uint32_t sreg = processNum;
        AscendC::Reg::ClearSpr<SpecialPurposeReg::AR>();
        AscendC::Reg::MaskReg preg, preg1, cmpReg;
        Reg::UnalignRegForStore ureg0;
        RegTensor<int32_t> vsqzReg;
        RegTensor<int32_t> idsReg;
        preg1 = AscendC::Reg::CreateMask<int32_t, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::Arange(idsReg, startIdx);
        for (uint16_t i = 0; i < repeatTimes; i++) {
            preg = AscendC::Reg::UpdateMask<T1>(sreg);
            AscendC::Reg::LoadAlign(xSrcReg, xUbPtr + i * repeatElmB64);
            Reg::Compares<T1, CMPMODE::NE>(cmpReg, xSrcReg, (T1)0, preg);
            AscendC::Reg::MaskReg maskHalf;
            AscendC::Reg::Pack<Reg::HighLowPart::LOWEST>(maskHalf, cmpReg);
            AscendC::Reg::Squeeze<int32_t, Reg::GatherMaskMode::STORE_REG>(vsqzReg, idsReg, maskHalf);
            AscendC::Reg::StoreUnAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(yUbPtr, vsqzReg, ureg0);

            AscendC::Reg::Adds(idsReg, idsReg, repeatElmB64, preg1);
        }
        AscendC::Reg::StoreUnAlignPost(yUbPtr, ureg0);
    }
    arNum_ = (AscendC::Reg::GetSpr<SpecialPurposeReg::AR>()) / 4;
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::GetNonZeroNumB8(int32_t processNum, __ubuf__ T1* xUbPtr,
                                                               __ubuf__ int32_t* dstUbPtr)
{
    uint16_t repeatTimes = CeilDivision(processNum, repeatElmB8_);
    uint32_t addMask = repeatElmB32_;
    int32_t oneMask = 1;
    __VEC_SCOPE__
    {
        uint32_t sreg = processNum;
        AscendC::Reg::MaskReg preg, cmpReg, addComReg;
        AscendC::Reg::RegTensor<T1> xSrcReg;
        AscendC::Reg::RegTensor<int8_t> src1Reg, src0Reg, selectReg;
        AscendC::Reg::RegTensor<int16_t> uint16Reg0, uint16Reg1;
        AscendC::Reg::RegTensor<int32_t> dstReg, addReg, uint32Reg0, uint32Reg1, uint32Reg2, uint32Reg3;
        AscendC::Reg::UnalignRegForStore u0;
        Duplicate(src1Reg, (uint8_t)1);
        Duplicate(src0Reg, (uint8_t)0);
        Duplicate(addReg, (int32_t)0);
        addComReg = AscendC::Reg::UpdateMask<int32_t>(addMask);
        for (uint16_t i = 0; i < repeatTimes; i++) {
            preg = AscendC::Reg::UpdateMask<T1>(sreg);
            AscendC::Reg::LoadAlign(xSrcReg, xUbPtr + i * repeatElmB8_);
            Reg::Compares<T1, CMPMODE::NE>(cmpReg, xSrcReg, (T1)0, preg);
            Select(selectReg, src1Reg, src0Reg, cmpReg);

            UnPack<int16_t, int8_t, AscendC::Reg::HighLowPart::LOWEST>(uint16Reg0, selectReg);
            UnPack<int32_t, int16_t, AscendC::Reg::HighLowPart::LOWEST>(uint32Reg0, uint16Reg0);
            UnPack<int32_t, int16_t, AscendC::Reg::HighLowPart::HIGHEST>(uint32Reg1, uint16Reg0);
            Add(uint32Reg0, uint32Reg0, uint32Reg1, addComReg);

            UnPack<int16_t, int8_t, AscendC::Reg::HighLowPart::HIGHEST>(uint16Reg1, selectReg);
            UnPack<int32_t, int16_t, AscendC::Reg::HighLowPart::LOWEST>(uint32Reg2, uint16Reg1);
            UnPack<int32_t, int16_t, AscendC::Reg::HighLowPart::HIGHEST>(uint32Reg3, uint16Reg1);
            Add(uint32Reg2, uint32Reg2, uint32Reg3, addComReg);

            Add(addReg, addReg, uint32Reg0, addComReg);
            Add(addReg, addReg, uint32Reg2, addComReg);
        }
        AscendC::Reg::Reduce<Reg::ReduceType::SUM>(dstReg, addReg, addComReg);
        AscendC::Reg::StoreUnAlign(dstUbPtr, dstReg, u0, 1);
        AscendC::Reg::StoreUnAlignPost(dstUbPtr, u0, 0);
    }
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::GetNonZeroNumB16(int32_t processNum, __ubuf__ T1* xUbPtr,
                                                                __ubuf__ int32_t* dstUbPtr)
{
    uint16_t repeatTimes = CeilDivision(processNum, repeatElmB16_);
    uint32_t addMask = repeatElmB32_;
    int32_t oneMask = 1;
    __VEC_SCOPE__
    {
        uint32_t sreg = processNum;
        AscendC::Reg::MaskReg preg, cmpReg, addComReg;
        AscendC::Reg::RegTensor<T1> xSrcReg;
        AscendC::Reg::RegTensor<int16_t> src1Reg, src0Reg, selectReg;
        AscendC::Reg::RegTensor<int32_t> dstReg, addReg, uint32Reg0, uint32Reg1;
        AscendC::Reg::UnalignRegForStore u0;
        Duplicate(src1Reg, (uint16_t)1);
        Duplicate(src0Reg, (uint16_t)0);
        Duplicate(addReg, (int32_t)0);
        addComReg = AscendC::Reg::UpdateMask<int32_t>(addMask);
        for (uint16_t i = 0; i < repeatTimes; i++) {
            preg = AscendC::Reg::UpdateMask<T1>(sreg);
            AscendC::Reg::LoadAlign(xSrcReg, xUbPtr + i * repeatElmB16_);
            Reg::Compares<T1, CMPMODE::NE>(cmpReg, xSrcReg, (T1)0, preg);
            Select(selectReg, src1Reg, src0Reg, cmpReg);

            UnPack<int32_t, int16_t, AscendC::Reg::HighLowPart::LOWEST>(uint32Reg0, selectReg);
            Add(addReg, addReg, uint32Reg0, addComReg);
            UnPack<int32_t, int16_t, AscendC::Reg::HighLowPart::HIGHEST>(uint32Reg1, selectReg);
            Add(addReg, addReg, uint32Reg1, addComReg);
        }
        AscendC::Reg::Reduce<Reg::ReduceType::SUM>(dstReg, addReg, addComReg);
        AscendC::Reg::StoreUnAlign(dstUbPtr, dstReg, u0, 1);
        AscendC::Reg::StoreUnAlignPost(dstUbPtr, u0, 0);
    }
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::GetNonZeroNumB32(int32_t processNum, __ubuf__ T1* xUbPtr,
                                                                __ubuf__ int32_t* dstUbPtr)
{
    uint32_t addMask = repeatElmB32_;
    uint16_t repeatTimes = CeilDivision(processNum, repeatElmB32_);
    __VEC_SCOPE__
    {
        uint32_t sreg = processNum;
        AscendC::Reg::MaskReg preg, cmpReg, addComReg;
        AscendC::Reg::RegTensor<T1> xSrcReg;
        AscendC::Reg::RegTensor<int32_t> src0Reg, src1Reg, selectReg, dstReg, addReg;
        AscendC::Reg::UnalignRegForStore u0;
        Duplicate(src1Reg, (int32_t)1);
        Duplicate(src0Reg, (int32_t)0);
        Duplicate(addReg, (int32_t)0);
        addComReg = AscendC::Reg::UpdateMask<int32_t>(addMask);
        for (uint16_t i = 0; i < repeatTimes; i++) {
            preg = AscendC::Reg::UpdateMask<T1>(sreg);
            AscendC::Reg::LoadAlign(xSrcReg, xUbPtr + i * repeatElmB32_);
            Reg::Compares<T1, CMPMODE::NE>(cmpReg, xSrcReg, (T1)0, preg);
            Select(selectReg, src1Reg, src0Reg, cmpReg);
            Add(addReg, addReg, selectReg, addComReg);
        }
        AscendC::Reg::Reduce<Reg::ReduceType::SUM>(dstReg, addReg, addComReg);
        AscendC::Reg::StoreUnAlign(dstUbPtr, dstReg, u0, 1);
        AscendC::Reg::StoreUnAlignPost(dstUbPtr, u0, 0);
    }
}

template <typename T1, typename T2>
__aicore__ inline void NonZeroBigMask<T1, T2>::GetNonZeroNumB64(int32_t processNum, __ubuf__ T1* xUbPtr,
                                                                __ubuf__ int64_t* dstUbPtr)
{
    uint32_t addMask = repeatElmB64_;
    uint16_t repeatTimes = CeilDivision(processNum, repeatElmB64_);
    __VEC_SCOPE__
    {
        uint32_t sreg = processNum;
        AscendC::Reg::MaskReg preg, cmpReg, addComReg;
        AscendC::Reg::RegTensor<T1> xSrcReg;
        AscendC::Reg::RegTensor<int64_t> src0Reg, src1Reg, selectReg, dstReg, addReg;
        AscendC::Reg::UnalignRegForStore u0;
        Duplicate(src1Reg, (int64_t)1);
        Duplicate(src0Reg, (int64_t)0);
        Duplicate(addReg, (int64_t)0);
        addComReg = AscendC::Reg::UpdateMask<int64_t>(addMask);
        for (uint16_t i = 0; i < repeatTimes; i++) {
            preg = AscendC::Reg::UpdateMask<T1>(sreg);
            AscendC::Reg::LoadAlign(xSrcReg, xUbPtr + i * repeatElmB64_);
            Reg::Compares<T1, CMPMODE::NE>(cmpReg, xSrcReg, (T1)0, preg);
            Select(selectReg, src1Reg, src0Reg, cmpReg);
            Add(addReg, addReg, selectReg, addComReg);
        }
        AscendC::Reg::Reduce<Reg::ReduceType::SUM>(dstReg, addReg, addComReg);
        AscendC::Reg::StoreUnAlign(dstUbPtr, dstReg, u0, 1);
        AscendC::Reg::StoreUnAlignPost(dstUbPtr, u0, 0);
    }
}

} // namespace NonZero

#endif // CANN_NON_ZERO_BIG_MASK_H
