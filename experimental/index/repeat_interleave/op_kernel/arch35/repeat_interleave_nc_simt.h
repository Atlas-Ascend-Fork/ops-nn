/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef REPEAT_INTERLEAVE_SIMT_H
#define REPEAT_INTERLEAVE_SIMT_H

#include "op_kernel/platform_util.h"
#include "kernel_operator.h"
#include "op_kernel/math_util.h"
#include "simt_api/asc_simt.h"
#include "cum_sum_exclusive.h"

#include <type_traits>

namespace RepeatInterleave {
using namespace AscendC;

template <typename IdxT>
using SimtUDivT = typename std::make_unsigned<IdxT>::type;

constexpr uint32_t SIMT_THREAD_NUM_MAX = 2048;
constexpr uint32_t SIMT_MAX_DIM_NUM = 4;

template <typename IdxT>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM_MAX) inline void RepeatInterleaveExpandSrcRowTabGm(
    __gm__ IdxT* prefix, __gm__ IdxT* srcRowTab, uint32_t coreIdx, uint32_t coreNum, uint32_t threadNum,
    int64_t repeatAxisSize, int64_t totalRepeatSum)
{
    uint32_t gid = threadIdx.x * coreNum + coreIdx;
    uint32_t stride = coreNum * threadNum;
    for (int64_t i = gid; i < repeatAxisSize; i += stride) {
        int64_t base = static_cast<int64_t>(prefix[i]);
        int64_t end = (i + 1 < repeatAxisSize) ? static_cast<int64_t>(prefix[i + 1]) : totalRepeatSum;
        for (int64_t r = base; r < end; r++) {
            srcRowTab[r] = static_cast<IdxT>(i);
        }
    }
}

template <typename IdxT>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM_MAX) inline void RepeatInterleaveExpandSrcRowTabUb(
    __ubuf__ IdxT* inclPrefix, __gm__ IdxT* srcRowTab, uint32_t coreIdx, uint32_t coreNum, uint32_t threadNum,
    int64_t repeatAxisSize)
{
    uint32_t gid = threadIdx.x * coreNum + coreIdx;
    uint32_t stride = coreNum * threadNum;
    for (int64_t i = gid; i < repeatAxisSize; i += stride) {
        int64_t base = (i == 0) ? 0 : static_cast<int64_t>(inclPrefix[i - 1]);
        int64_t end = static_cast<int64_t>(inclPrefix[i]);
        for (int64_t r = base; r < end; r++) {
            srcRowTab[r] = static_cast<IdxT>(i);
        }
    }
}

template <typename T, typename IdxT, bool kScalarRepeat, uint32_t kRank>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM_MAX) inline void RepeatInterleaveSimtCopy(
    __gm__ T* xGm, __gm__ IdxT* srcRowTab, __gm__ T* yGm, __ubuf__ SimtUDivT<IdxT>* outStrides,
    __ubuf__ SimtUDivT<IdxT>* outMagic, __ubuf__ SimtUDivT<IdxT>* outShift, __ubuf__ SimtUDivT<IdxT>* xStrides,
    SimtUDivT<IdxT> coreOffset, SimtUDivT<IdxT> outEnd, uint32_t axis, SimtUDivT<IdxT> r0Magic, SimtUDivT<IdxT> r0Shift)
{
    static_assert(kRank >= 1 && kRank <= SIMT_MAX_DIM_NUM, "invalid simt rank");
    using UDivT = SimtUDivT<IdxT>;
    for (UDivT out = coreOffset + threadIdx.x; out < outEnd; out += blockDim.x) {
        UDivT rem = out;
        UDivT srcOffset = 0;
#pragma unroll
        for (uint32_t k = 0; k + 1 < kRank; k++) {
            UDivT dimIdx = Simt::UintDiv(rem, outMagic[k], outShift[k]);
            rem -= dimIdx * outStrides[k];
            if (k == axis) {
                if constexpr (kScalarRepeat) {
                    srcOffset += Simt::UintDiv(dimIdx, r0Magic, r0Shift) * xStrides[k];
                } else {
                    srcOffset += static_cast<UDivT>(srcRowTab[dimIdx]) * xStrides[k];
                }
            } else {
                srcOffset += dimIdx * xStrides[k];
            }
        }
        if (kRank - 1 == axis) {
            if constexpr (kScalarRepeat) {
                srcOffset += Simt::UintDiv(rem, r0Magic, r0Shift) * xStrides[kRank - 1];
            } else {
                srcOffset += static_cast<UDivT>(srcRowTab[rem]) * xStrides[kRank - 1];
            }
        } else {
            srcOffset += rem * xStrides[kRank - 1];
        }
        yGm[out] = xGm[srcOffset];
    }
}

template <typename T, typename U, typename IdxT, bool kPrefixInUb>
class RepeatInterleaveSimtImpl {
public:
    __aicore__ inline RepeatInterleaveSimtImpl(TPipe& pipe, const RepeatInterleaveTilingKernelDataSimt& tilingData)
        : pipe_(pipe), tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR repeats, GM_ADDR y, GM_ADDR workspace);
    __aicore__ inline void Process();

private:
    template <typename V>
    __aicore__ inline void ScanPrefixUb();
    __aicore__ inline void ExpandSrcRowTab(uint32_t coreIdx, uint32_t coreNum);
    __aicore__ inline void CopyScalar(uint32_t coreIdx, uint32_t coreNum);
    __aicore__ inline void CopyTable(uint32_t coreIdx, uint32_t coreNum);
    template <bool kScalarRepeat, uint32_t kRank>
    __aicore__ inline void LaunchCopy(__gm__ IdxT* srcRowTab, SimtUDivT<IdxT> coreOffset, SimtUDivT<IdxT> outEnd,
                                      SimtUDivT<IdxT> r0Magic, SimtUDivT<IdxT> r0Shift, uint32_t copyThreads);
    template <bool kScalarRepeat>
    __aicore__ inline void DispatchCopy(__gm__ IdxT* srcRowTab, SimtUDivT<IdxT> coreOffset, SimtUDivT<IdxT> outEnd,
                                        SimtUDivT<IdxT> r0Magic, SimtUDivT<IdxT> r0Shift, uint32_t copyThreads);

private:
    TPipe& pipe_;
    TBuf<TPosition::VECCALC> outStrideBuf_;
    TBuf<TPosition::VECCALC> outMagicBuf_;
    TBuf<TPosition::VECCALC> outShiftBuf_;
    TBuf<TPosition::VECCALC> xStrideBuf_;
    TBuf<TPosition::VECCALC> repeatsUbBuf_;
    TBuf<TPosition::VECCALC> scanTmpUbBuf_;
    TBuf<TPosition::VECCALC> prefixUbBuf_;
    AscendC::GlobalTensor<T> xGm_;
    AscendC::GlobalTensor<U> repeatsGm_;
    AscendC::GlobalTensor<T> yGm_;
    const RepeatInterleaveTilingKernelDataSimt& tilingData_;
    __gm__ uint32_t* prefixAddr_ = nullptr;
    __gm__ int32_t* srcRowTabAddr_ = nullptr;
    __ubuf__ uint8_t* inclPrefixUb_ = nullptr;
    __ubuf__ SimtUDivT<IdxT>* outStridesUb_ = nullptr;
    __ubuf__ SimtUDivT<IdxT>* outMagicUb_ = nullptr;
    __ubuf__ SimtUDivT<IdxT>* outShiftUb_ = nullptr;
    __ubuf__ SimtUDivT<IdxT>* xStridesUb_ = nullptr;
    IdxT outBase_ = 0;
    int64_t formerCoreOutNum_ = 0;
    int64_t tailCoreOutNum_ = 0;
    int64_t r0_ = 0;
    uint32_t rank_ = 0;
    uint32_t axis_ = 0;
};

template <typename T, typename U, typename IdxT, bool kPrefixInUb>
__aicore__ inline void RepeatInterleaveSimtImpl<T, U, IdxT, kPrefixInUb>::Init(GM_ADDR x, GM_ADDR repeats, GM_ADDR y,
                                                                               GM_ADDR workspace)
{
    xGm_.SetGlobalBuffer((__gm__ T*)x);
    repeatsGm_.SetGlobalBuffer((__gm__ U*)repeats);
    if (tilingData_.totalOutSize == 0) {
        return;
    }
    int64_t usedCoreNum = tilingData_.usedCoreNum > 0 ? tilingData_.usedCoreNum : 1;
    formerCoreOutNum_ = (tilingData_.totalOutSize + usedCoreNum - 1) / usedCoreNum;
    tailCoreOutNum_ = tilingData_.totalOutSize - formerCoreOutNum_ * (usedCoreNum - 1);
    if (tilingData_.isRepeatScalar != 0 && tilingData_.repeatAxisSize > 0) {
        r0_ = tilingData_.totalRepeatSum / tilingData_.repeatAxisSize;
    }
    uint32_t coreIdx = static_cast<uint32_t>(GetBlockIdx());
    outBase_ = static_cast<IdxT>(coreIdx) * static_cast<IdxT>(formerCoreOutNum_);
    yGm_.SetGlobalBuffer((__gm__ T*)y);

    __gm__ uint8_t* userWs = (__gm__ uint8_t*)workspace;
    prefixAddr_ = reinterpret_cast<__gm__ uint32_t*>(userWs);
    srcRowTabAddr_ = reinterpret_cast<__gm__ int32_t*>(userWs + tilingData_.srcRowTabOffset);

    rank_ = tilingData_.rank;
    axis_ = tilingData_.axis;

    using UDivT = SimtUDivT<IdxT>;
    pipe_.InitBuffer(outStrideBuf_, SIMT_MAX_DIM_NUM * static_cast<uint32_t>(sizeof(IdxT)));
    pipe_.InitBuffer(outMagicBuf_, SIMT_MAX_DIM_NUM * static_cast<uint32_t>(sizeof(IdxT)));
    pipe_.InitBuffer(outShiftBuf_, SIMT_MAX_DIM_NUM * static_cast<uint32_t>(sizeof(IdxT)));
    pipe_.InitBuffer(xStrideBuf_, SIMT_MAX_DIM_NUM * static_cast<uint32_t>(sizeof(IdxT)));
    LocalTensor<UDivT> outStrideLocal = outStrideBuf_.Get<UDivT>();
    LocalTensor<UDivT> outMagicLocal = outMagicBuf_.Get<UDivT>();
    LocalTensor<UDivT> outShiftLocal = outShiftBuf_.Get<UDivT>();
    LocalTensor<UDivT> xStrideLocal = xStrideBuf_.Get<UDivT>();
    for (uint32_t k = 0; k < SIMT_MAX_DIM_NUM; k++) {
        outStrideLocal(k) = static_cast<UDivT>(tilingData_.outStrides[k]);
        xStrideLocal(k) = static_cast<UDivT>(tilingData_.xStrides[k]);
    }
    for (uint32_t k = 0; k + 1 < rank_; k++) {
        UDivT magic = 0;
        UDivT shift = 0;
        GetUintDivMagicAndShift(magic, shift, static_cast<UDivT>(tilingData_.outStrides[k]));
        outMagicLocal(k) = magic;
        outShiftLocal(k) = shift;
    }
    DataSyncBarrier<MemDsbT::UB>();
    outStridesUb_ = (__ubuf__ UDivT*)(outStrideLocal.GetPhyAddr());
    outMagicUb_ = (__ubuf__ UDivT*)(outMagicLocal.GetPhyAddr());
    outShiftUb_ = (__ubuf__ UDivT*)(outShiftLocal.GetPhyAddr());
    xStridesUb_ = (__ubuf__ UDivT*)(xStrideLocal.GetPhyAddr());

    if constexpr (kPrefixInUb) {
        if (tilingData_.isRepeatScalar == 0) {
            uint32_t m = static_cast<uint32_t>(tilingData_.repeatAxisSize);
            constexpr uint32_t vBytes = static_cast<uint32_t>(sizeof(IdxT));
            uint32_t uBytes = static_cast<uint32_t>(sizeof(U));
            pipe_.InitBuffer(repeatsUbBuf_, Ops::Base::CeilAlign(m * uBytes, static_cast<uint32_t>(32)) + 32);
            pipe_.InitBuffer(scanTmpUbBuf_, Ops::Base::CeilAlign(m * vBytes, static_cast<uint32_t>(32)) + 32);
            if constexpr (!std::is_same_v<U, int64_t> && sizeof(IdxT) == 8) {
                pipe_.InitBuffer(prefixUbBuf_, Ops::Base::CeilAlign(m * vBytes, static_cast<uint32_t>(32)) + 32);
            }
        }
    }
}

template <typename T, typename U, typename IdxT, bool kPrefixInUb>
template <typename V>
__aicore__ inline void RepeatInterleaveSimtImpl<T, U, IdxT, kPrefixInUb>::ScanPrefixUb()
{
    uint32_t srcRowNum = static_cast<uint32_t>(tilingData_.repeatAxisSize);
    DataCopyPadExtParams<U> padParams;
    padParams.isPad = false;
    padParams.leftPadding = 0;
    padParams.rightPadding = 0;
    padParams.paddingValue = 0;
    DataCopyExtParams inParams;
    inParams.blockCount = 1;
    inParams.blockLen = srcRowNum * static_cast<uint32_t>(sizeof(U));
    inParams.srcStride = 0;
    inParams.dstStride = 0;

    LocalTensor<U> repeatsLocal = repeatsUbBuf_.Get<U>();
    DataCopyPad(repeatsLocal, repeatsGm_, inParams, padParams);
    auto vWaitMTEEventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(vWaitMTEEventID);
    WaitFlag<HardEvent::MTE2_V>(vWaitMTEEventID);

    auto repeatsAddr = (__ubuf__ U*)repeatsLocal.GetPhyAddr();
    __ubuf__ V* prefixAddr = nullptr;
    if constexpr (std::is_same_v<U, V>) {
        prefixAddr = reinterpret_cast<__ubuf__ V*>(repeatsAddr);
    } else {
        prefixAddr = (__ubuf__ V*)prefixUbBuf_.Get<V>().GetPhyAddr();
    }
    auto tmpAddr = (__ubuf__ V*)scanTmpUbBuf_.Get<V>().GetPhyAddr();

    uint32_t vfLen = Ops::Base::GetVRegSize() / sizeof(int32_t);
    uint32_t vfLenB64 = Ops::Base::GetVRegSize() / sizeof(int64_t);
    uint32_t rows = vfLen;
    uint32_t cols = (srcRowNum + vfLen - 1) / vfLen;
    uint32_t widenLoopCnt = (srcRowNum + vfLenB64 - 1) / vfLenB64;
    uint16_t colScanCnt = static_cast<uint16_t>(cols);
    uint16_t rowScanTileCnt = static_cast<uint16_t>(cols / vfLen);
    uint16_t rowScanTailCnt = static_cast<uint16_t>(cols - rowScanTileCnt * vfLen);
    if (rowScanTailCnt == 0) {
        rowScanTileCnt--;
        rowScanTailCnt = static_cast<uint16_t>(vfLen);
    }
    ComputeSingleLoopPrefixSumVf<U, V>(repeatsAddr, prefixAddr, tmpAddr, vfLen, rows, cols, colScanCnt, rowScanTileCnt,
                                       rowScanTailCnt, vfLenB64, static_cast<uint16_t>(widenLoopCnt));
    inclPrefixUb_ = reinterpret_cast<__ubuf__ uint8_t*>(prefixAddr);
    DataSyncBarrier<MemDsbT::UB>();
}

template <typename T, typename U, typename IdxT, bool kPrefixInUb>
__aicore__ inline void RepeatInterleaveSimtImpl<T, U, IdxT, kPrefixInUb>::ExpandSrcRowTab(uint32_t coreIdx,
                                                                                          uint32_t coreNum)
{
    int64_t repeatAxisSize = tilingData_.repeatAxisSize;
    int64_t totalRepeatSum = tilingData_.totalRepeatSum;
    uint32_t expandThreads = repeatAxisSize < SIMT_THREAD_NUM_MAX ? repeatAxisSize : SIMT_THREAD_NUM_MAX;
    if (coreIdx < coreNum) {
        if constexpr (kPrefixInUb) {
            ScanPrefixUb<IdxT>();
            asc_vf_call<RepeatInterleaveExpandSrcRowTabUb<IdxT>>(
                dim3(expandThreads), reinterpret_cast<__ubuf__ IdxT*>(inclPrefixUb_),
                reinterpret_cast<__gm__ IdxT*>(srcRowTabAddr_), coreIdx, coreNum, expandThreads, repeatAxisSize);
        } else {
            asc_vf_call<RepeatInterleaveExpandSrcRowTabGm<IdxT>>(
                dim3(expandThreads), reinterpret_cast<__gm__ IdxT*>(prefixAddr_),
                reinterpret_cast<__gm__ IdxT*>(srcRowTabAddr_), coreIdx, coreNum, expandThreads, repeatAxisSize,
                totalRepeatSum);
        }
    }
    SyncAll();
}

template <typename T, typename U, typename IdxT, bool kPrefixInUb>
template <bool kScalarRepeat, uint32_t kRank>
__aicore__ inline void RepeatInterleaveSimtImpl<T, U, IdxT, kPrefixInUb>::LaunchCopy(
    __gm__ IdxT* srcRowTab, SimtUDivT<IdxT> coreOffset, SimtUDivT<IdxT> outEnd, SimtUDivT<IdxT> r0Magic,
    SimtUDivT<IdxT> r0Shift, uint32_t copyThreads)
{
    asc_vf_call<RepeatInterleaveSimtCopy<T, IdxT, kScalarRepeat, kRank>>(
        dim3(copyThreads), (__gm__ T*)(xGm_.GetPhyAddr()), srcRowTab, (__gm__ T*)(yGm_.GetPhyAddr()), outStridesUb_,
        outMagicUb_, outShiftUb_, xStridesUb_, coreOffset, outEnd, axis_, r0Magic, r0Shift);
}

template <typename T, typename U, typename IdxT, bool kPrefixInUb>
template <bool kScalarRepeat>
__aicore__ inline void RepeatInterleaveSimtImpl<T, U, IdxT, kPrefixInUb>::DispatchCopy(
    __gm__ IdxT* srcRowTab, SimtUDivT<IdxT> coreOffset, SimtUDivT<IdxT> outEnd, SimtUDivT<IdxT> r0Magic,
    SimtUDivT<IdxT> r0Shift, uint32_t copyThreads)
{
    switch (rank_) {
        case 1:
            LaunchCopy<kScalarRepeat, 1>(srcRowTab, coreOffset, outEnd, r0Magic, r0Shift, copyThreads);
            break;
        case 2:
            LaunchCopy<kScalarRepeat, 2>(srcRowTab, coreOffset, outEnd, r0Magic, r0Shift, copyThreads);
            break;
        case 3:
            LaunchCopy<kScalarRepeat, 3>(srcRowTab, coreOffset, outEnd, r0Magic, r0Shift, copyThreads);
            break;
        default:
            LaunchCopy<kScalarRepeat, 4>(srcRowTab, coreOffset, outEnd, r0Magic, r0Shift, copyThreads);
            break;
    }
}

template <typename T, typename U, typename IdxT, bool kPrefixInUb>
__aicore__ inline void RepeatInterleaveSimtImpl<T, U, IdxT, kPrefixInUb>::CopyScalar(uint32_t coreIdx, uint32_t coreNum)
{
    int64_t r0 = r0_;
    SimtUDivT<IdxT> r0Magic = 0;
    SimtUDivT<IdxT> r0Shift = 0;
    if (r0 > 0) {
        GetUintDivMagicAndShift(r0Magic, r0Shift, static_cast<SimtUDivT<IdxT>>(r0));
    }
    if (coreIdx >= coreNum) {
        return;
    }
    IdxT coreOutNum = (coreIdx == coreNum - 1) ? static_cast<IdxT>(tailCoreOutNum_) :
                                                 static_cast<IdxT>(formerCoreOutNum_);
    if (coreOutNum <= 0) {
        return;
    }
    uint32_t copyThreads = coreOutNum < SIMT_THREAD_NUM_MAX ? coreOutNum : SIMT_THREAD_NUM_MAX;
    DispatchCopy<true>(nullptr, static_cast<SimtUDivT<IdxT>>(outBase_),
                       static_cast<SimtUDivT<IdxT>>(outBase_ + coreOutNum), r0Magic, r0Shift, copyThreads);
}

template <typename T, typename U, typename IdxT, bool kPrefixInUb>
__aicore__ inline void RepeatInterleaveSimtImpl<T, U, IdxT, kPrefixInUb>::CopyTable(uint32_t coreIdx, uint32_t coreNum)
{
    IdxT coreOutNum = (coreIdx == coreNum - 1) ? static_cast<IdxT>(tailCoreOutNum_) :
                                                 static_cast<IdxT>(formerCoreOutNum_);
    if (coreOutNum <= 0) {
        return;
    }
    uint32_t copyThreads = coreOutNum < SIMT_THREAD_NUM_MAX ? coreOutNum : SIMT_THREAD_NUM_MAX;
    DispatchCopy<false>(reinterpret_cast<__gm__ IdxT*>(srcRowTabAddr_), static_cast<SimtUDivT<IdxT>>(outBase_),
                        static_cast<SimtUDivT<IdxT>>(outBase_ + coreOutNum), 0, 0, copyThreads);
}

template <typename T, typename U, typename IdxT, bool kPrefixInUb>
__aicore__ inline void RepeatInterleaveSimtImpl<T, U, IdxT, kPrefixInUb>::Process()
{
    uint32_t coreIdx = GetBlockIdx();
    uint32_t coreNum = tilingData_.usedCoreNum;

    if (tilingData_.totalOutSize == 0) {
        return;
    }

    if (tilingData_.isRepeatScalar != 0) {
        CopyScalar(coreIdx, coreNum);
        return;
    }
    ExpandSrcRowTab(coreIdx, coreNum);
    if (coreIdx >= coreNum) {
        return;
    }
    CopyTable(coreIdx, coreNum);
}
} // namespace RepeatInterleave

#endif // REPEAT_INTERLEAVE_SIMT_H
