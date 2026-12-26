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
 * \file uss_simd_dyn_sort.h
 * \brief uss_simd_dyn_sort
 */
#ifndef ASCENDC_USS_SIMD_DYN_SORT_ARCH92_H_
#define ASCENDC_USS_SIMD_DYN_SORT_ARCH92_H_

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "op_kernel/math_util.h"
#include "op_kernel/load_store_utils.h"
#include "unsorted_segment_base_arch92.h"
#include "kernel_tiling/kernel_tiling.h"

namespace UnsortedSegmentSum {
using namespace AscendC;
constexpr uint32_t X_QUE_BUF = 2;
constexpr uint32_t IDS_QUE_BUF = 1;
constexpr uint32_t SORT_PADDING = 64;
constexpr uint32_t HELP_FRE = 2;

constexpr AscendC::MicroAPI::CastTrait castTraitU32U16 = {
    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::NO_SAT, AscendC::MicroAPI::MaskMergeMode::ZEROING};

template <typename X_T, typename IDS_T, typename CAST_T, uint32_t castType>
class USSKernelSimdDynSort {
public:
    __aicore__ inline USSKernelSimdDynSort(const UnsortedSegmentSumSimdDynSortTilingData* tiling, TPipe* pipe)
        : td_(tiling), pipe_(pipe){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR segmentIds, GM_ADDR output);
    __aicore__ inline void ProcessIndices(uint64_t blockOffsetIdx, uint64_t sLoop, uint32_t rows, int64_t& arNum);
    __aicore__ inline void ScaleSortedIdx(uint32_t rows, uint32_t stride);
    template <typename VGatherIndexDType, bool preScaled>
    __aicore__ inline void ComputeXSum(uint32_t cols, uint32_t colsAlign, int64_t arNum);
    __aicore__ inline void CopyResToGm(uint32_t cols, uint32_t colsAlign, uint64_t ubOffset, int64_t& arNum);
    __aicore__ inline void IssueXCopyIn(uint64_t offset, uint64_t rows, uint64_t cols);
    template <typename VGatherIndexDType>
    __aicore__ inline void Compute();
    __aicore__ inline void Process();
    template <bool preScaled, typename VGatherIndexDType, typename VGatherIndexDTypeInt>
    __aicore__ inline void ProcessPerXGroup(__local_mem__ X_T* xLocalAddr, __local_mem__ X_T* resBufAddr,
                                            MicroAPI::MaskReg& maskRegUpdate,
                                            MicroAPI::RegTensor<VGatherIndexDTypeInt>& serReg,
                                            MicroAPI::AddrReg& addrReg, xAddParams& params);

private:
    AscendC::GlobalTensor<X_T> xGm_;
    AscendC::GlobalTensor<X_T> yGm_;
    AscendC::GlobalTensor<IDS_T> idsGm_;
    TQue<QuePosition::VECIN, X_QUE_BUF> xQue_;
    TQue<QuePosition::VECIN, IDS_QUE_BUF> idsQue_;
    TQue<QuePosition::VECOUT, 1> outQueueRes_;
    TBuf<QuePosition::VECCALC> noDupBuf_;
    TBuf<QuePosition::VECCALC> sortedIdxBuf_;
    TBuf<QuePosition::VECCALC> castKeyIdxBuf_;
    TBuf<QuePosition::VECCALC> sortedKeyBuf_;
    TBuf<QuePosition::VECCALC> sharedTmpBuf_;
    TPipe* pipe_ = nullptr;
    const UnsortedSegmentSumSimdDynSortTilingData* td_;
    static constexpr uint32_t vfLengthX_ = VF_SIZE / sizeof(X_T);
    static constexpr uint32_t shiftOffset_ = ONE_BLOCK_SIZE / sizeof(CAST_T);
    static constexpr uint32_t vfIndicesNum_ = VF_SIZE / sizeof(CAST_T);
};

template <typename X_T, typename IDS_T, typename CAST_T, uint32_t castType>
__aicore__ inline void USSKernelSimdDynSort<X_T, IDS_T, CAST_T, castType>::Init(GM_ADDR x, GM_ADDR segmentIds,
                                                                                GM_ADDR output)
{
    InitGm<X_T>(output, td_->outputOuterDim * td_->innerDim);

    xGm_.SetGlobalBuffer((__gm__ X_T*)(x));
    idsGm_.SetGlobalBuffer((__gm__ IDS_T*)(segmentIds));
    yGm_.SetGlobalBuffer((__gm__ X_T*)(output));

    uint64_t resBufRows = (td_->outputOuterDim + 1UL < td_->sortBaseS) ? (td_->outputOuterDim + 1UL) : td_->sortBaseS;
    pipe_->InitBuffer(xQue_, X_QUE_BUF, td_->sortBaseS * td_->sortBaseA * sizeof(X_T));
    pipe_->InitBuffer(outQueueRes_, 1, resBufRows * td_->sortBaseA * sizeof(X_T));

    uint64_t idsAlignB32 = Ops::Base::CeilAlign(static_cast<uint64_t>(td_->sortBaseS * sizeof(uint32_t)),
                                                ONE_BLOCK_SIZE);
    uint64_t idsAlign = Ops::Base::CeilAlign(static_cast<uint64_t>(td_->sortBaseS * sizeof(IDS_T)), ONE_BLOCK_SIZE);
    uint64_t idsAlignCast = Ops::Base::CeilAlign(static_cast<uint64_t>(td_->sortBaseS * sizeof(CAST_T)),
                                                 ONE_BLOCK_SIZE);

    pipe_->InitBuffer(idsQue_, IDS_QUE_BUF, idsAlign);
    pipe_->InitBuffer(noDupBuf_, idsAlignB32 + SORT_PADDING);
    pipe_->InitBuffer(sortedIdxBuf_, idsAlignB32);
    pipe_->InitBuffer(sharedTmpBuf_,
                      Ops::Base::CeilAlign(static_cast<uint64_t>(td_->sortSharedBufSize), ONE_BLOCK_SIZE));
    if constexpr (castType == CAST_NO) {
        pipe_->InitBuffer(sortedKeyBuf_, idsAlign + SORT_PADDING);
    } else {
        pipe_->InitBuffer(sortedKeyBuf_, idsAlignCast + SORT_PADDING);
        pipe_->InitBuffer(castKeyIdxBuf_, idsAlignCast);
    }
}

template <typename X_T, typename IDS_T, typename CAST_T, uint32_t castType>
__aicore__ inline void USSKernelSimdDynSort<X_T, IDS_T, CAST_T, castType>::ProcessIndices(uint64_t blockOffsetIdx,
                                                                                          uint64_t sLoop, uint32_t rows,
                                                                                          int64_t& arNum)
{
    LocalTensor<IDS_T> idsLocal = idsQue_.AllocTensor<IDS_T>();
    CopyIn(idsLocal, idsGm_, blockOffsetIdx + sLoop * td_->sortBaseS, 1, rows, 0);
    idsQue_.EnQue<IDS_T>(idsLocal);

    idsLocal = idsQue_.DeQue<IDS_T>();
    LocalTensor<uint32_t> sortedIdxLocal = sortedIdxBuf_.Get<uint32_t>();
    LocalTensor<int32_t> noDupRes = noDupBuf_.Get<int32_t>();
    LocalTensor<CAST_T> sortedKeyLocal = sortedKeyBuf_.Get<CAST_T>();
    LocalTensor<uint8_t> sharedTmpBuffer = sharedTmpBuf_.Get<uint8_t>();

    if constexpr (castType == CAST_NO) {
        Duplicate(sortedKeyLocal, static_cast<CAST_T>(-1), static_cast<uint32_t>(shiftOffset_ * HELP_FRE + rows));
        LocalTensor<CAST_T> sortedDstLocal = sortedKeyLocal[shiftOffset_];
        static constexpr SortConfig sortConfig{SortType::RADIX_SORT, false};
        AscendC::Sort<CAST_T, false, sortConfig>(sortedDstLocal, sortedIdxLocal, idsLocal, sharedTmpBuffer, rows);
        arNum = ComputeUniqueIdNum<CAST_T>(sortedKeyLocal, noDupRes, rows);
    } else {
        LocalTensor<CAST_T> indicesCastLocal = castKeyIdxBuf_.Get<CAST_T>();
        IndicesSortCast<IDS_T, CAST_T, castType>(idsLocal, indicesCastLocal, noDupRes, rows);
        Duplicate(sortedKeyLocal, static_cast<CAST_T>(-1), static_cast<uint32_t>(shiftOffset_ * HELP_FRE + rows));
        LocalTensor<CAST_T> sortedDstLocal = sortedKeyLocal[shiftOffset_];
        static constexpr SortConfig sortConfig{SortType::RADIX_SORT, false};
        AscendC::Sort<CAST_T, false, sortConfig>(sortedDstLocal, sortedIdxLocal, indicesCastLocal, sharedTmpBuffer,
                                                 rows);
        Duplicate(noDupRes, 0, rows);
        arNum = ComputeUniqueIdNum<CAST_T>(sortedKeyLocal, noDupRes, rows);
    }

    UniqueStat(noDupRes, arNum);
    idsQue_.FreeTensor(idsLocal);
}

template <typename X_T, typename IDS_T, typename CAST_T, uint32_t castType>
__aicore__ inline void USSKernelSimdDynSort<X_T, IDS_T, CAST_T, castType>::ScaleSortedIdx(uint32_t rows,
                                                                                          uint32_t stride)
{
    LocalTensor<uint32_t> sortedIdxLocal = sortedIdxBuf_.Get<uint32_t>();
    __local_mem__ uint32_t* addr = (__local_mem__ uint32_t*)sortedIdxLocal.GetPhyAddr();
    uint16_t loopCnt = static_cast<uint16_t>(
        Ops::Base::CeilDiv(static_cast<uint64_t>(rows), static_cast<uint64_t>(VF_B32)));
    uint32_t counter = rows;
    __VEC_SCOPE__
    {
        for (uint16_t i = 0; i < loopCnt; ++i) {
            MicroAPI::MaskReg mask = MicroAPI::UpdateMask<uint32_t>(counter);
            MicroAPI::RegTensor<uint32_t> idxReg;
            MicroAPI::DataCopy(idxReg, addr + i * VF_B32);
            MicroAPI::Muls(idxReg, idxReg, stride, mask);
            MicroAPI::DataCopy(addr + i * VF_B32, idxReg, mask);
        }
    }
}

template <typename X_T, typename IDS_T, typename CAST_T, uint32_t castType>
template <bool preScaled, typename VGatherIndexDType, typename VGatherIndexDTypeInt>
__aicore__ inline void USSKernelSimdDynSort<X_T, IDS_T, CAST_T, castType>::ProcessPerXGroup(
    __local_mem__ X_T* xLocalAddr, __local_mem__ X_T* resBufAddr, MicroAPI::MaskReg& maskRegUpdate,
    MicroAPI::RegTensor<VGatherIndexDTypeInt>& serReg, MicroAPI::AddrReg& addrReg, xAddParams& params)
{
    if constexpr (IsSameType<VGatherIndexDType, uint16_t>::value) {
        MicroAPI::RegTensor<VGatherIndexDType> initIdsReg, idsReg;
        MicroAPI::RegTensor<VGatherIndexDType> initIdsReg1;
        MicroAPI::RegTensor<uint32_t> tmReg;
        MicroAPI::RegTensor<X_T> gatherOut;
        MicroAPI::RegTensor<X_T> outReg;
        MicroAPI::MaskReg maskReg = MicroAPI::CreateMask<X_T, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg maskRegU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();

        MicroAPI::Duplicate(outReg, (X_T)0, maskReg);
        for (uint16_t pIdx = 0; pIdx < params.segCount; ++pIdx) {
            MicroAPI::DataCopy<uint32_t, MicroAPI::LoadDist::DIST_BRC_B32>(
                tmReg, params.sortedIdxAddr + (params.outGmIndex + pIdx));

            MicroAPI::Cast<uint16_t, uint32_t, castTraitU32U16>((MicroAPI::RegTensor<uint16_t>&)tmReg, tmReg,
                                                                maskRegU32);
            MicroAPI::Pack<uint16_t, uint32_t, MicroAPI::HighLowPart::HIGHEST>(
                (MicroAPI::RegTensor<uint16_t>&)initIdsReg, (MicroAPI::RegTensor<uint32_t>&)tmReg);
            MicroAPI::Pack<uint16_t, uint32_t, MicroAPI::HighLowPart::LOWEST>(
                (MicroAPI::RegTensor<uint16_t>&)initIdsReg1, (MicroAPI::RegTensor<uint32_t>&)tmReg);
            MicroAPI::Add(initIdsReg, initIdsReg, initIdsReg1, maskReg);
            MicroAPI::Muls(idsReg, initIdsReg, params.xPerRowNum, maskRegUpdate);
            MicroAPI::Add(idsReg, (MicroAPI::RegTensor<VGatherIndexDType>&)serReg, idsReg, maskRegUpdate);
            MicroAPI::DataCopyGather(gatherOut, xLocalAddr, idsReg, maskRegUpdate);
            MicroAPI::Add(outReg, outReg, gatherOut, maskRegUpdate);
        }

        MicroAPI::DataCopy(resBufAddr, outReg, addrReg, maskRegUpdate);
    } else {
        MicroAPI::RegTensor<VGatherIndexDType> initIdsReg, idsReg;
        MicroAPI::RegTensor<X_T> gatherOut;
        MicroAPI::RegTensor<X_T> outReg;
        MicroAPI::MaskReg maskReg = MicroAPI::CreateMask<X_T, MicroAPI::MaskPattern::ALL>();

        MicroAPI::Duplicate(outReg, (X_T)0, maskReg);
        for (uint16_t pIdx = 0; pIdx < params.segCount; ++pIdx) {
            MicroAPI::DataCopy<uint32_t, MicroAPI::LoadDist::DIST_BRC_B32>(
                (MicroAPI::RegTensor<uint32_t>&)initIdsReg, params.sortedIdxAddr + (params.outGmIndex + pIdx));
            if constexpr (preScaled) {
                MicroAPI::Add(idsReg, (MicroAPI::RegTensor<VGatherIndexDType>&)serReg, initIdsReg, maskRegUpdate);
            } else {
                MicroAPI::Muls(idsReg, initIdsReg, params.xPerRowNum, maskRegUpdate);
                MicroAPI::Add(idsReg, (MicroAPI::RegTensor<VGatherIndexDType>&)serReg, idsReg, maskRegUpdate);
            }
            MicroAPI::DataCopyGather(gatherOut, xLocalAddr, idsReg, maskRegUpdate);
            MicroAPI::Add(outReg, outReg, gatherOut, maskRegUpdate);
        }

        MicroAPI::DataCopy(resBufAddr, outReg, addrReg, maskRegUpdate);
    }
}

template <typename X_T, typename IDS_T, typename CAST_T, uint32_t castType>
template <typename VGatherIndexDType, bool preScaled>
__aicore__ inline void USSKernelSimdDynSort<X_T, IDS_T, CAST_T, castType>::ComputeXSum(uint32_t cols,
                                                                                       uint32_t colsAlign,
                                                                                       int64_t arNum)
{
    LocalTensor<uint32_t> sortedIdxLocal = sortedIdxBuf_.template Get<uint32_t>();
    LocalTensor<int32_t> noDupRes = noDupBuf_.template Get<int32_t>();
    LocalTensor<X_T> resLocal = outQueueRes_.AllocTensor<X_T>();
    LocalTensor<X_T> xLocal = xQue_.DeQue<X_T>();
    __local_mem__ X_T* xLocalAddr = (__ubuf__ X_T*)xLocal.GetPhyAddr();
    __local_mem__ X_T* resBufAddr = (__ubuf__ X_T*)resLocal.GetPhyAddr();
    __local_mem__ X_T* resBufBaseAddr = resBufAddr;

    int32_t sclar0 = 0;
    uint32_t loopPerRow = (cols + vfLengthX_ - 1) / vfLengthX_;

    xAddParams params;
    params.xPerRowNum = (cols == td_->innerDim) ? cols : colsAlign;
    params.outGmIndex = 0;
    params.sortedIdxAddr = (__ubuf__ uint32_t*)sortedIdxLocal.GetPhyAddr();
    using VGatherIndexDTypeInt = std::conditional_t<std::is_same_v<VGatherIndexDType, uint16_t>, int16_t, int32_t>;

    __VEC_SCOPE__
    {
        for (uint16_t i = 0; i < (uint16_t)arNum; ++i) {
            MicroAPI::RegTensor<VGatherIndexDTypeInt> serReg;
            MicroAPI::RegTensor<VGatherIndexDTypeInt> serRegBase;

            MicroAPI::Arange(serRegBase, (VGatherIndexDTypeInt)sclar0);

            params.segCount = static_cast<uint16_t>(noDupRes(i));

            uint32_t colCount = cols;
            resBufAddr = resBufBaseAddr + i * colsAlign;
            for (uint16_t j = 0; j < (uint16_t)loopPerRow; ++j) {
                MicroAPI::MaskReg maskRegUpdate = MicroAPI::UpdateMask<VGatherIndexDType>(colCount);
                auto addrReg = MicroAPI::CreateAddrReg<X_T>(j, static_cast<uint16_t>(vfLengthX_));
                MicroAPI::Adds(serReg, serRegBase, (VGatherIndexDTypeInt)(vfLengthX_ * j), maskRegUpdate);
                ProcessPerXGroup<preScaled, VGatherIndexDType, VGatherIndexDTypeInt>(
                    xLocalAddr, resBufAddr, maskRegUpdate, serReg, addrReg, params);
            }
            params.outGmIndex = params.outGmIndex + params.segCount;
        }
    }
    xQue_.FreeTensor<X_T>(xLocal);
    outQueueRes_.EnQue(resLocal);
}

template <typename X_T, typename IDS_T, typename CAST_T, uint32_t castType>
__aicore__ inline void USSKernelSimdDynSort<X_T, IDS_T, CAST_T, castType>::CopyResToGm(uint32_t cols,
                                                                                       uint32_t colsAlign,
                                                                                       uint64_t ubOffset,
                                                                                       int64_t& arNum)
{
    LocalTensor<X_T> resLocal = outQueueRes_.DeQue<X_T>();
    LocalTensor<CAST_T> sortedKeyLocal = sortedKeyBuf_.Get<CAST_T>();
    LocalTensor<int32_t> noDupRes = noDupBuf_.Get<int32_t>();

    int32_t tmpIndex = shiftOffset_;

    SetAtomicAdd<X_T>();
    for (uint32_t i = 0; i < static_cast<uint32_t>(arNum); i++) {
        int64_t dstIdx = static_cast<int64_t>(sortedKeyLocal(tmpIndex));
        tmpIndex = tmpIndex + noDupRes(i);
        if (dstIdx < 0 || dstIdx >= static_cast<int64_t>(td_->outputOuterDim)) {
            continue;
        }

        uint64_t offset = static_cast<uint64_t>(dstIdx) * td_->innerDim + ubOffset;
        CopyOut(yGm_, resLocal[i * colsAlign], offset, 1, cols);
    }
    SetAtomicNone();
    outQueueRes_.FreeTensor(resLocal);
}

template <typename X_T, typename IDS_T, typename CAST_T, uint32_t castType>
__aicore__ inline void USSKernelSimdDynSort<X_T, IDS_T, CAST_T, castType>::IssueXCopyIn(uint64_t offset, uint64_t rows,
                                                                                        uint64_t cols)
{
    LocalTensor<X_T> xLocal = xQue_.AllocTensor<X_T>();
    if (cols == td_->innerDim) {
        CopyIn(xLocal, xGm_, offset, 1, rows * cols, 0);
    } else {
        CopyIn(xLocal, xGm_, offset, rows, cols, td_->innerDim - cols);
    }
    xQue_.EnQue<X_T>(xLocal);
}

template <typename X_T, typename IDS_T, typename CAST_T, uint32_t castType>
template <typename VGatherIndexDType>
__aicore__ inline void USSKernelSimdDynSort<X_T, IDS_T, CAST_T, castType>::Compute()
{
    uint64_t sIdx = GetBlockIdx() / td_->aTileNum;
    uint64_t aIdx = GetBlockIdx() % td_->aTileNum;
    uint64_t curCoreRows = sIdx != (td_->sTileNum - 1) ? td_->normBlockS : td_->tailBlockS;
    uint64_t curCoreCols = aIdx != (td_->aTileNum - 1) ? td_->normBlockA : td_->tailBlockA;

    uint64_t blockOffsetIdx = sIdx * td_->normBlockS;
    uint64_t blockOffsetX = sIdx * td_->normBlockS * td_->innerDim + aIdx * td_->normBlockA;

    uint64_t aLoopNum = Ops::Base::CeilDiv(curCoreCols, td_->sortBaseA);
    uint64_t sLoopNum = Ops::Base::CeilDiv(curCoreRows, td_->sortBaseS);
    uint64_t totalTiles = sLoopNum * aLoopNum;
    if (totalTiles == 0) {
        return;
    }

    {
        uint64_t rows0 = (sLoopNum == 1) ? curCoreRows : td_->sortBaseS;
        uint64_t cols0 = (aLoopNum == 1) ? curCoreCols : td_->sortBaseA;
        IssueXCopyIn(blockOffsetX, rows0, cols0);
    }
    uint64_t tileIdx = 0;
    constexpr bool isU16GatherIdx = IsSameType<VGatherIndexDType, uint16_t>::value;
    for (uint64_t sLoop = 0; sLoop < sLoopNum; sLoop++) {
        uint32_t rows = (sLoop == sLoopNum - 1) ? (curCoreRows - sLoop * td_->sortBaseS) : td_->sortBaseS;
        int64_t arNum = 0;
        ProcessIndices(blockOffsetIdx, sLoop, rows, arNum);
        bool preScaled = (aLoopNum == 1) && !isU16GatherIdx;
        if (preScaled) {
            uint32_t cols0 = curCoreCols;
            uint32_t colsAlign0 = Ops::Base::CeilAlign(static_cast<uint64_t>(cols0 * sizeof(X_T)), ONE_BLOCK_SIZE) /
                                  sizeof(X_T);
            uint32_t stride = (cols0 == td_->innerDim) ? cols0 : colsAlign0;
            ScaleSortedIdx(rows, stride);
        }

        for (uint64_t aLoop = 0; aLoop < aLoopNum; aLoop++) {
            if (tileIdx + 1 < totalTiles) {
                uint64_t nextIdx = tileIdx + 1;
                uint64_t nextS = nextIdx / aLoopNum;
                uint64_t nextA = nextIdx % aLoopNum;
                uint64_t nextRows = (nextS == sLoopNum - 1) ? (curCoreRows - nextS * td_->sortBaseS) : td_->sortBaseS;
                uint64_t nextCols = (nextA == aLoopNum - 1) ? (curCoreCols - nextA * td_->sortBaseA) : td_->sortBaseA;
                uint64_t nextOffset = blockOffsetX + nextS * td_->sortBaseS * td_->innerDim + nextA * td_->sortBaseA;
                IssueXCopyIn(nextOffset, nextRows, nextCols);
            }
            uint32_t cols = (aLoop == aLoopNum - 1) ? (curCoreCols - aLoop * td_->sortBaseA) : td_->sortBaseA;
            uint32_t colsAlign = Ops::Base::CeilAlign(static_cast<uint64_t>(cols * sizeof(X_T)), ONE_BLOCK_SIZE) /
                                 sizeof(X_T);

            if (preScaled) {
                ComputeXSum<VGatherIndexDType, true>(cols, colsAlign, arNum);
            } else {
                ComputeXSum<VGatherIndexDType, false>(cols, colsAlign, arNum);
            }
            uint64_t ubOffset = aIdx * td_->normBlockA + aLoop * td_->sortBaseA;
            CopyResToGm(cols, colsAlign, ubOffset, arNum);
            tileIdx++;
        }
    }
}

template <typename X_T, typename IDS_T, typename CAST_T, uint32_t castType>
__aicore__ inline void USSKernelSimdDynSort<X_T, IDS_T, CAST_T, castType>::Process()
{
    if (GetBlockIdx() >= GetBlockNum()) {
        return;
    }

    if constexpr (IsSameType<X_T, half>::value || IsSameType<X_T, bfloat16_t>::value) {
        Compute<uint16_t>();
    } else if constexpr (IsSameType<X_T, float>::value || IsSameType<X_T, uint32_t>::value ||
                         IsSameType<X_T, int32_t>::value) {
        Compute<uint32_t>();
    } else {
        Compute<uint64_t>();
    }
}
} // namespace UnsortedSegmentSum

#endif
