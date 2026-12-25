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
 * \file scatter_non_aliasing_add_simd.h
 * \brief SIMD (DMA + vector register) kernel for scatter_non_aliasing_add.
 *
 * The kernel owns disjoint target slot ranges per core (same partition as the
 * existing tiling: perCoreElements = perCoreSlots * updateDataNum), so every
 * target element has a single writer and the original scatter order is kept
 * without atomics.
 *
 *  - FLOAT/INT32: copy x -> y with double-buffered DataCopyPad, then for each
 *    matching scatter row read-modify-write the y slice with a vector add VF.
 *  - FLOAT16 streaming: copy x -> y directly as fp16 with double-buffered
 *    DataCopyPad, then for each matching scatter row load the y slice and the
 *    updates row as fp16, add in float32 vector registers and round once back
 *    to fp16 (no GM workspace).
 */

#ifndef SCATTER_NON_ALIASING_ADD_SIMD_H
#define SCATTER_NON_ALIASING_ADD_SIMD_H

#include <type_traits>

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "../inc/load_store_utils.h"
#include "scatter_non_aliasing_add_tiling_data.h"
#include "scatter_non_aliasing_add_tiling_key.h"

namespace NsScatterNonAliasingAddSimd {

using namespace AscendC;

constexpr uint32_t SIMD_LARGE_BUF_BYTES = 32U * 1024U;
constexpr uint32_t SIMD_SMALL_BUF_BYTES = 16U * 1024U;
constexpr uint32_t SIMD_INDICES_BUF_BYTES = 16U * 1024U;
constexpr uint32_t SIMD_OFFSET_BUF_BYTES = 32U * 1024U;
constexpr uint32_t SIMD_STRIDE_BUF_BYTES = 256U;
constexpr int64_t SIMD_MAX_ROWS_CHUNK = 4096;
constexpr int64_t SIMD_FP16_TILE_ELEMS = 4096;

template <typename T>
__simd_vf__ inline void AddInPlaceVF(__ubuf__ T* dstAddr, __ubuf__ T* srcAddr, uint32_t count)
{
    constexpr uint32_t vfLen = platform::GetVRegSize() / sizeof(float);
    const uint16_t loopNum = static_cast<uint16_t>((count + vfLen - 1U) / vfLen);
    uint32_t remain = count;
    for (uint16_t i = 0; i < loopNum; ++i) {
        if constexpr (IsSameType<T, int32_t>::value) {
            Reg::MaskReg mask = Reg::UpdateMask<int32_t>(remain);
            Reg::RegTensor<int32_t> dstReg;
            Reg::RegTensor<int32_t> srcReg;
            Reg::RegTensor<int32_t> outReg;
            Reg::LoadAlign(dstReg, dstAddr + static_cast<uint32_t>(i) * vfLen);
            Reg::LoadAlign(srcReg, srcAddr + static_cast<uint32_t>(i) * vfLen);
            Reg::Add(outReg, dstReg, srcReg, mask);
            Reg::StoreAlign(dstAddr + static_cast<uint32_t>(i) * vfLen, outReg, mask);
        } else {
            Reg::MaskReg mask = Reg::UpdateMask<float>(remain);
            Reg::RegTensor<float> dstReg;
            Reg::RegTensor<float> srcReg;
            Reg::RegTensor<float> outReg;
            Reg::LoadAlign(dstReg, dstAddr + static_cast<uint32_t>(i) * vfLen);
            Reg::LoadAlign(srcReg, srcAddr + static_cast<uint32_t>(i) * vfLen);
            Reg::Add(outReg, dstReg, srcReg, mask);
            Reg::StoreAlign(dstAddr + static_cast<uint32_t>(i) * vfLen, outReg, mask);
        }
    }
}

__simd_vf__ inline void CastFp16ToFp32VF(__ubuf__ half* srcAddr, __ubuf__ float* dstAddr, uint32_t count)
{
    constexpr uint32_t vfLen = platform::GetVRegSize() / sizeof(float);
    const uint16_t loopNum = static_cast<uint16_t>((count + vfLen - 1U) / vfLen);
    uint32_t remain = count;
    for (uint16_t i = 0; i < loopNum; ++i) {
        Reg::MaskReg mask = Reg::UpdateMask<float>(remain);
        Reg::RegTensor<float> valueReg;
        const uint32_t offset = static_cast<uint32_t>(i) * vfLen;
        ops_vf::LoadOneTensorForDtypeT<half>(srcAddr, valueReg, mask, offset);
        Reg::StoreAlign(dstAddr + offset, valueReg, mask);
    }
}

__simd_vf__ inline void CastFp32ToFp16VF(__ubuf__ float* srcAddr, __ubuf__ half* dstAddr, uint32_t count)
{
    constexpr uint32_t vfLen = platform::GetVRegSize() / sizeof(float);
    const uint16_t loopNum = static_cast<uint16_t>((count + vfLen - 1U) / vfLen);
    uint32_t remain = count;
    for (uint16_t i = 0; i < loopNum; ++i) {
        Reg::MaskReg mask = Reg::UpdateMask<float>(remain);
        Reg::RegTensor<float> valueReg;
        const uint32_t offset = static_cast<uint32_t>(i) * vfLen;
        Reg::LoadAlign(valueReg, srcAddr + offset);
        ops_vf::StoreOneTensorForDtypeT<half>(dstAddr, valueReg, mask, offset);
    }
}

__simd_vf__ inline void AddFp16RowInFp32VF(__ubuf__ half* yAddr, __ubuf__ half* updAddr, uint32_t count)
{
    constexpr uint32_t vfLen = platform::GetVRegSize() / sizeof(float);
    const uint16_t loopNum = static_cast<uint16_t>((count + vfLen - 1U) / vfLen);
    uint32_t remain = count;
    for (uint16_t i = 0; i < loopNum; ++i) {
        Reg::MaskReg mask = Reg::UpdateMask<float>(remain);
        const uint32_t offset = static_cast<uint32_t>(i) * vfLen;
        Reg::RegTensor<float> yReg;
        Reg::RegTensor<float> updReg;
        ops_vf::LoadOneTensorForDtypeT<half>(yAddr, yReg, mask, offset);
        ops_vf::LoadOneTensorForDtypeT<half>(updAddr, updReg, mask, offset);
        Reg::Add(yReg, yReg, updReg, mask);
        ops_vf::StoreOneTensorForDtypeT<half>(yAddr, yReg, mask, offset);
    }
}

__simd_vf__ inline void AddFp16TileToFp32AccVF(__ubuf__ float* accAddr, __ubuf__ half* updAddr, uint32_t count)
{
    constexpr uint32_t vfLen = platform::GetVRegSize() / sizeof(float);
    const uint16_t loopNum = static_cast<uint16_t>((count + vfLen - 1U) / vfLen);
    uint32_t remain = count;
    for (uint16_t i = 0; i < loopNum; ++i) {
        Reg::MaskReg mask = Reg::UpdateMask<float>(remain);
        const uint32_t offset = static_cast<uint32_t>(i) * vfLen;
        Reg::RegTensor<float> accReg;
        Reg::RegTensor<float> updReg;
        Reg::LoadAlign(accReg, accAddr + offset);
        ops_vf::LoadOneTensorForDtypeT<half>(updAddr, updReg, mask, offset);
        Reg::Add(accReg, accReg, updReg, mask);
        Reg::StoreAlign(accAddr + offset, accReg, mask);
    }
}

__aicore__ inline int64_t ResidentAlign32(int64_t bytes)
{
    const int64_t align = SCATTER_RESIDENT_ALIGN_BYTES;
    return ((bytes + align - 1) / align) * align;
}

template <typename ACC_T, typename UPD_T>
__simd_vf__ inline void BatchAccumulateVF(__ubuf__ ACC_T* accBase, __ubuf__ UPD_T* stagingBase,
                                          __ubuf__ uint32_t* metaBase, uint16_t numRows, uint32_t dataNum,
                                          uint32_t pitchElems, uint32_t stagingRowPitchElems, uint16_t chunkLoops)
{
    constexpr uint32_t vfLen = platform::GetVRegSize() / sizeof(float);
    for (uint16_t r = 0; r < numRows; ++r) {
        const uint32_t accOff = metaBase[r];
        __ubuf__ ACC_T* accRow = accBase + accOff;
        __ubuf__ UPD_T* updRow = stagingBase + static_cast<uint32_t>(r) * stagingRowPitchElems;
        uint32_t remain = dataNum;
        for (uint16_t i = 0; i < chunkLoops; ++i) {
            const uint32_t offset = static_cast<uint32_t>(i) * vfLen;
            if constexpr (IsSameType<ACC_T, int32_t>::value) {
                Reg::MaskReg mask = Reg::UpdateMask<int32_t>(remain);
                Reg::RegTensor<int32_t> accReg;
                Reg::RegTensor<int32_t> updReg;
                Reg::LoadAlign(accReg, accRow + offset);
                Reg::LoadAlign(updReg, updRow + offset);
                Reg::Add(accReg, accReg, updReg, mask);
                Reg::StoreAlign(accRow + offset, accReg, mask);
            } else {
                Reg::MaskReg mask = Reg::UpdateMask<float>(remain);
                Reg::RegTensor<float> accReg;
                Reg::RegTensor<float> updReg;
                Reg::LoadAlign(accReg, accRow + offset);
                if constexpr (IsSameType<UPD_T, half>::value) {
                    ops_vf::LoadOneTensorForDtypeT<half>(reinterpret_cast<__ubuf__ half*>(updRow), updReg, mask,
                                                         offset);
                } else {
                    Reg::LoadAlign(updReg, updRow + offset);
                }
                Reg::Add(accReg, accReg, updReg, mask);
                Reg::StoreAlign(accRow + offset, accReg, mask);
            }
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }
}

template <typename U, typename InnerRegType, typename IndexRegType>
__simd_vf__ inline void ComputeSlotVF(__ubuf__ U* indicesLocalPtr, __ubuf__ U* slotLocalPtr,
                                      __ubuf__ U* slotStrideLocalPtr, uint32_t dataLen, uint32_t vfLen,
                                      uint16_t loopCnt, int32_t kDim)
{
    InnerRegType inReg;
    InnerRegType outReg;
    InnerRegType orderReg;
    IndexRegType indexReg;
    Reg::MaskReg pregLoop;
    const uint16_t kLoops = static_cast<uint16_t>(kDim);
    for (uint16_t i = 0; i < loopCnt; i++) {
        if constexpr (IsSameType<U, int64_t>::value) {
            pregLoop = Reg::UpdateMask<U, Reg::RegTraitNumTwo>(dataLen);
        } else {
            pregLoop = Reg::UpdateMask<U>(dataLen);
        }
        Reg::Duplicate(outReg, 0, pregLoop);
        Reg::Arange(orderReg, i * vfLen);
        Reg::Muls(orderReg, orderReg, kDim, pregLoop);
        for (uint16_t dim = 0; dim < kLoops; dim++) {
            U strideValue = slotStrideLocalPtr[dim];
            indexReg = (IndexRegType&)orderReg;
            Reg::Gather(inReg, indicesLocalPtr, indexReg, pregLoop);
            Reg::Muls(inReg, inReg, strideValue, pregLoop);
            Reg::Add(outReg, inReg, outReg, pregLoop);
            Reg::Adds(orderReg, orderReg, static_cast<U>(1), pregLoop);
        }
        auto slotAddr = slotLocalPtr + i * vfLen;
        Reg::StoreAlign(slotAddr, outReg, pregLoop);
    }
}

template <typename T, typename IDX_T>
class ScatterNonAliasingAddSimd {
public:
    using SlotInnerRegType = typename std::conditional<IsSameType<IDX_T, int64_t>::value,
                                                       typename Reg::RegTensor<int64_t, Reg::RegTraitNumTwo>,
                                                       typename Reg::RegTensor<int32_t>>::type;
    using SlotIndexRegType = typename std::conditional<IsSameType<IDX_T, int64_t>::value,
                                                       typename Reg::RegTensor<uint64_t, Reg::RegTraitNumTwo>,
                                                       typename Reg::RegTensor<uint32_t>>::type;
    using AccType = typename std::conditional<IsSameType<T, int32_t>::value, int32_t, float>::type;

    __aicore__ inline ScatterNonAliasingAddSimd(const ScatterNonAliasingAddTilingData& tilingData, TPipe& pipe)
        : tilingData_(tilingData), pipe_(pipe)
    {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR indices, GM_ADDR updates, GM_ADDR y, GM_ADDR workspace)
    {
        (void)workspace;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
        indicesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IDX_T*>(indices));
        updatesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(updates));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));

        totalElements_ = tilingData_.totalElements;
        perCoreElements_ = tilingData_.perCoreElements;
        totalScatters_ = tilingData_.totalScatters;
        updateDataNum_ = tilingData_.updateDataNum;
        kDim_ = tilingData_.K;

        const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
        const int64_t perCoreSlots = (updateDataNum_ > 0) ? (perCoreElements_ / updateDataNum_) : 0;
        const int64_t maxSlots = (updateDataNum_ > 0) ? (totalElements_ / updateDataNum_) : 0;
        coreSlotStart_ = blockIdx * perCoreSlots;
        coreSlotEnd_ = coreSlotStart_ + perCoreSlots;
        if (coreSlotEnd_ > maxSlots) {
            coreSlotEnd_ = maxSlots;
        }
        if (coreSlotStart_ > coreSlotEnd_) {
            coreSlotStart_ = coreSlotEnd_;
        }
        coreElemStart_ = coreSlotStart_ * updateDataNum_;
        coreElemEnd_ = coreSlotEnd_ * updateDataNum_;
    }

    __aicore__ inline void Process()
    {
        if (totalElements_ <= 0) {
            return;
        }
        if (tilingData_.colSplitMode != 0) {
            ProcessColSplit();
            return;
        }
        if (tilingData_.residentMode != 0) {
            ProcessResident();
            return;
        }
        InitBuffers();
        if constexpr (IsSameType<T, half>::value) {
            ProcessFp16();
        } else {
            ProcessDirect();
        }
    }

private:
    __aicore__ inline void InitBuffers()
    {
        pipe_.InitBuffer(largeBuf_, 2U * SIMD_LARGE_BUF_BYTES);
        pipe_.InitBuffer(smallBuf_, 2U * SIMD_SMALL_BUF_BYTES);
        pipe_.InitBuffer(indicesBuf_, SIMD_INDICES_BUF_BYTES);
        pipe_.InitBuffer(offsetBuf_, SIMD_OFFSET_BUF_BYTES);
        pipe_.InitBuffer(strideBuf_, SIMD_STRIDE_BUF_BYTES);
    }

    __aicore__ inline void InitBuffersResident(int64_t maxCoreSlots, int64_t pitchBytes)
    {
        const uint32_t accBytes = static_cast<uint32_t>(maxCoreSlots * pitchBytes +
                                                        static_cast<int64_t>(SCATTER_RESIDENT_SLACK_BYTES));
        pipe_.InitBuffer(accBuf_, accBytes);
        pipe_.InitBuffer(stagingBuf_, SCATTER_RESIDENT_STAGING_BYTES);
        pipe_.InitBuffer(indicesBuf_, SCATTER_RESIDENT_INDICES_BYTES);
        pipe_.InitBuffer(offsetBuf_, SCATTER_RESIDENT_OFFSET_BYTES);
        pipe_.InitBuffer(metaBuf_, SCATTER_RESIDENT_META_BYTES);
        pipe_.InitBuffer(strideBuf_, SCATTER_RESIDENT_STRIDE_BYTES);
    }

    __aicore__ inline int64_t ComputeRowsPerChunkResident(int64_t rowBytes) const
    {
        int64_t rows = SIMD_MAX_ROWS_CHUNK;
        if (rowBytes > 0) {
            rows = static_cast<int64_t>(SCATTER_RESIDENT_INDICES_BYTES) / rowBytes;
            if (rows > SIMD_MAX_ROWS_CHUNK) {
                rows = SIMD_MAX_ROWS_CHUNK;
            }
        }
        const int64_t maxRowsByOffset = static_cast<int64_t>(SCATTER_RESIDENT_OFFSET_BYTES) /
                                            static_cast<int64_t>(sizeof(IDX_T)) -
                                        64;
        if (rows > maxRowsByOffset) {
            rows = maxRowsByOffset;
        }
        if (rows < 1) {
            rows = 1;
        }
        return rows;
    }
    __aicore__ __attribute__((always_inline)) inline void FlushResidentBatchInline(
        __ubuf__ AccType* accBase, __ubuf__ T* stagingBase, __ubuf__ uint32_t* metaBase, uint16_t batchRows,
        uint32_t dataNum, uint32_t pitchElems, uint32_t stagingRowPitchElems, uint16_t chunkLoops, event_t metaReady,
        event_t metaFree, event_t mte2ToV, event_t updFree)
    {
        SetFlag<HardEvent::S_V>(metaReady);
        WaitFlag<HardEvent::S_V>(metaReady);
        SetFlag<HardEvent::MTE2_V>(mte2ToV);
        WaitFlag<HardEvent::MTE2_V>(mte2ToV);
        BatchAccumulateVF<AccType, T>(accBase, stagingBase, metaBase, batchRows, dataNum, pitchElems,
                                      stagingRowPitchElems, chunkLoops);
        SetFlag<HardEvent::V_S>(metaFree);
        SetFlag<HardEvent::V_MTE2>(updFree);
    }

    __aicore__ __attribute__((always_inline)) inline void FlushResidentRunInline(LocalTensor<T>& stagingLocal,
                                                                                 int64_t runSrcRow, int64_t runBatchRow,
                                                                                 int64_t runLen, int64_t dataNum,
                                                                                 uint32_t stagingRowPitchElems)
    {
        if (runLen > 0) {
            LocalTensor<T> updDst = stagingLocal[static_cast<uint32_t>(runBatchRow) * stagingRowPitchElems];
            DataCopyExtParams updParams{static_cast<uint16_t>(runLen),
                                        static_cast<uint32_t>(dataNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
            DataCopyPadExtParams<T> updPadParams{false, 0, 0, 0};
            DataCopyPad(updDst, updatesGm_[runSrcRow * dataNum], updParams, updPadParams);
        }
    }

    __aicore__ __attribute__((always_inline)) inline void AppendResidentRow(
        int64_t rowIndex, int64_t slot, LocalTensor<T>& stagingLocal, __ubuf__ T* stagingBase,
        __ubuf__ uint32_t* metaBase, __ubuf__ AccType* accBase, int64_t dataNum, uint32_t pitchElems,
        uint32_t stagingRowPitchElems, int64_t batchCap, int64_t& batchRows, int64_t& runSrcRow, int64_t& runBatchRow,
        int64_t& runLen, uint16_t chunkLoops, event_t metaReady, event_t metaFree, event_t slotMte2ToV, event_t updFree)
    {
        if (batchRows == 0) {
            WaitFlag<HardEvent::V_S>(metaFree);
            WaitFlag<HardEvent::V_MTE2>(updFree);
        }
        if (runLen > 0 && rowIndex != runSrcRow + runLen) {
            FlushResidentRunInline(stagingLocal, runSrcRow, runBatchRow, runLen, dataNum, stagingRowPitchElems);
            runLen = 0;
        }
        if (runLen == 0) {
            runSrcRow = rowIndex;
            runBatchRow = batchRows;
        }
        const uint32_t accOff = static_cast<uint32_t>((slot - coreSlotStart_) * static_cast<int64_t>(pitchElems));
        metaBase[static_cast<uint32_t>(batchRows)] = accOff;
        ++batchRows;
        ++runLen;
        if (batchRows == batchCap) {
            FlushResidentRunInline(stagingLocal, runSrcRow, runBatchRow, runLen, dataNum, stagingRowPitchElems);
            runLen = 0;
            FlushResidentBatchInline(accBase, stagingBase, metaBase, static_cast<uint16_t>(batchRows),
                                     static_cast<uint32_t>(dataNum), pitchElems, stagingRowPitchElems, chunkLoops,
                                     metaReady, metaFree, slotMte2ToV, updFree);
            batchRows = 0;
        }
    }

    __aicore__ inline void CopyStridedSlotsGmToUb(LocalTensor<T>& dst, int64_t gmBaseElem, uint32_t slots,
                                                  int64_t dataNum, uint32_t slotPitchElems)
    {
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        uint32_t done = 0;
        while (done < slots) {
            uint32_t chunk = slots - done;
            if (chunk > 65535U) {
                chunk = 65535U;
            }
            DataCopyExtParams params{static_cast<uint16_t>(chunk),
                                     static_cast<uint32_t>(dataNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
            LocalTensor<T> dstSlice = dst[done * slotPitchElems];
            DataCopyPad(dstSlice, xGm_[gmBaseElem + static_cast<int64_t>(done) * dataNum], params, padParams);
            done += chunk;
        }
    }

    __aicore__ inline void CopyStridedSlotsUbToGm(int64_t gmBaseElem, LocalTensor<T>& src, uint32_t slots,
                                                  int64_t dataNum, uint32_t slotPitchElems)
    {
        uint32_t done = 0;
        while (done < slots) {
            uint32_t chunk = slots - done;
            if (chunk > 65535U) {
                chunk = 65535U;
            }
            DataCopyExtParams params{static_cast<uint16_t>(chunk),
                                     static_cast<uint32_t>(dataNum * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
            LocalTensor<T> srcSlice = src[done * slotPitchElems];
            DataCopyPad(yGm_[gmBaseElem + static_cast<int64_t>(done) * dataNum], srcSlice, params);
            done += chunk;
        }
    }

    __aicore__ inline void IssueResidentXLoad(LocalTensor<T>& accLocal, int64_t dataNum, uint32_t slots,
                                              uint32_t slotPitchElems, event_t initMte2ToV)
    {
        const bool packed = ((dataNum * static_cast<int64_t>(SCATTER_RESIDENT_ACC_ELEM_BYTES)) %
                             SCATTER_RESIDENT_ALIGN_BYTES) == 0;
        if (packed) {
            DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
            DataCopyExtParams params{1, static_cast<uint32_t>(slots * static_cast<uint32_t>(dataNum) * 4U), 0, 0, 0};
            DataCopyPad(accLocal, xGm_[coreElemStart_], params, padParams);
        } else {
            CopyStridedSlotsGmToUb(accLocal, coreElemStart_, slots, dataNum, slotPitchElems);
        }
        SetFlag<HardEvent::MTE2_V>(initMte2ToV);
    }

    __aicore__ __attribute__((always_inline)) inline void ProcessResident()
    {
        const int64_t D = updateDataNum_;
        if (D <= 0 || coreSlotStart_ >= coreSlotEnd_) {
            return;
        }
        const int64_t perCoreSlots = perCoreElements_ / D;
        const int64_t maxSlots = totalElements_ / D;
        const int64_t maxCoreSlots = (perCoreSlots < maxSlots) ? perCoreSlots : maxSlots;
        const int64_t pitchBytes = ResidentAlign32(D * static_cast<int64_t>(SCATTER_RESIDENT_ACC_ELEM_BYTES));
        const uint32_t pitchElems = static_cast<uint32_t>(pitchBytes /
                                                          static_cast<int64_t>(SCATTER_RESIDENT_ACC_ELEM_BYTES));
        const int64_t stagingRowPitchBytes = ResidentAlign32(D * static_cast<int64_t>(sizeof(T)));
        const uint32_t stagingRowPitchElems = static_cast<uint32_t>(stagingRowPitchBytes /
                                                                    static_cast<int64_t>(sizeof(T)));
        const uint32_t ownedSlots = static_cast<uint32_t>(coreSlotEnd_ - coreSlotStart_);
        const int64_t batchRoom = (static_cast<int64_t>(SCATTER_RESIDENT_STAGING_BYTES) -
                                   static_cast<int64_t>(SCATTER_RESIDENT_SLACK_BYTES)) /
                                  stagingRowPitchBytes;
        int64_t batchCap = (batchRoom < SCATTER_RESIDENT_MAX_BATCH_ROWS) ? batchRoom : SCATTER_RESIDENT_MAX_BATCH_ROWS;
        if (batchCap < 1) {
            batchCap = 1;
        }
        InitBuffersResident(maxCoreSlots, pitchBytes);

        const event_t initMte2ToV = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_V>());
        event_t initVToMte2 = static_cast<event_t>(0);
        if constexpr (IsSameType<T, half>::value) {
            initVToMte2 = static_cast<event_t>(pipe_.AllocEventID<HardEvent::V_MTE2>());
        }
        const event_t slotMte2ToV = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_V>());
        const event_t slotVToS = static_cast<event_t>(pipe_.AllocEventID<HardEvent::V_S>());
        const event_t metaReady = static_cast<event_t>(pipe_.AllocEventID<HardEvent::S_V>());
        const event_t metaFree = static_cast<event_t>(pipe_.AllocEventID<HardEvent::V_S>());
        const event_t updFree = static_cast<event_t>(pipe_.AllocEventID<HardEvent::V_MTE2>());
        const event_t wbVToMte3 = static_cast<event_t>(pipe_.AllocEventID<HardEvent::V_MTE3>());

        LocalTensor<AccType> accLocal = accBuf_.Get<AccType>();
        LocalTensor<T> stagingLocal = stagingBuf_.Get<T>();
        LocalTensor<uint32_t> metaLocal = metaBuf_.Get<uint32_t>();
        __ubuf__ AccType* accBase = reinterpret_cast<__ubuf__ AccType*>(accLocal.GetPhyAddr());
        __ubuf__ T* stagingBase = reinterpret_cast<__ubuf__ T*>(stagingLocal.GetPhyAddr());
        __ubuf__ uint32_t* metaBase = reinterpret_cast<__ubuf__ uint32_t*>(metaLocal.GetPhyAddr());

        if constexpr (IsSameType<T, half>::value) {
            const int64_t halfRowPitchBytes = ResidentAlign32(D * 2);
            const uint32_t halfRowPitchElems = static_cast<uint32_t>(halfRowPitchBytes / 2);
            const bool packed = ((D * static_cast<int64_t>(SCATTER_RESIDENT_ACC_ELEM_BYTES)) %
                                 SCATTER_RESIDENT_ALIGN_BYTES) == 0;
            DataCopyPadExtParams<half> padParams{false, 0, 0, 0};
            if (packed) {
                DataCopyExtParams params{1, static_cast<uint32_t>(ownedSlots * static_cast<uint32_t>(D) * 2U), 0, 0, 0};
                DataCopyPad(stagingLocal, xGm_[coreElemStart_], params, padParams);
                SetFlag<HardEvent::MTE2_V>(initMte2ToV);
                WaitFlag<HardEvent::MTE2_V>(initMte2ToV);
                CastFp16ToFp32VF(reinterpret_cast<__ubuf__ half*>(stagingLocal.GetPhyAddr()), accBase,
                                 ownedSlots * static_cast<uint32_t>(D));
            } else {
                for (uint32_t i = 0; i < ownedSlots; ++i) {
                    const int64_t slot = coreSlotStart_ + static_cast<int64_t>(i);
                    LocalTensor<half> dst = stagingLocal[i * halfRowPitchElems];
                    DataCopyExtParams params{1, static_cast<uint32_t>(D * 2), 0, 0, 0};
                    DataCopyPad(dst, xGm_[slot * D], params, padParams);
                }
                SetFlag<HardEvent::MTE2_V>(initMte2ToV);
                WaitFlag<HardEvent::MTE2_V>(initMte2ToV);
                for (uint32_t i = 0; i < ownedSlots; ++i) {
                    CastFp16ToFp32VF(reinterpret_cast<__ubuf__ half*>(stagingLocal[i * halfRowPitchElems].GetPhyAddr()),
                                     accBase + static_cast<uint32_t>(i) * pitchElems, static_cast<uint32_t>(D));
                }
            }
            SetFlag<HardEvent::V_MTE2>(initVToMte2);
            WaitFlag<HardEvent::V_MTE2>(initVToMte2);
        }
        bool residentXLoadIssued = false;

        if (totalScatters_ > 0) {
            const int32_t K = kDim_;
            LocalTensor<IDX_T> strideLocal = strideBuf_.Get<IDX_T>();
            for (int32_t k = 0; k < K; ++k) {
                strideLocal(k) = static_cast<IDX_T>(tilingData_.strides[k] / D);
            }
            SetFlag<HardEvent::S_V>(metaReady);
            WaitFlag<HardEvent::S_V>(metaReady);

            LocalTensor<IDX_T> indicesLocal = indicesBuf_.Get<IDX_T>();
            LocalTensor<IDX_T> slotLocal = offsetBuf_.Get<IDX_T>();
            const int64_t rowBytes = static_cast<int64_t>(K) * static_cast<int64_t>(sizeof(IDX_T));
            const int64_t rowsPerChunk = ComputeRowsPerChunkResident(rowBytes);
            const uint32_t vfLen = static_cast<uint32_t>(platform::GetVRegSize() / sizeof(float));
            const uint16_t chunkLoops = static_cast<uint16_t>((static_cast<uint64_t>(D) + vfLen - 1U) / vfLen);

            SetFlag<HardEvent::V_S>(metaFree);
            SetFlag<HardEvent::V_MTE2>(updFree);
            __ubuf__ IDX_T* slotPtr = reinterpret_cast<__ubuf__ IDX_T*>(slotLocal.GetPhyAddr());
            int64_t batchRows = 0;
            int64_t runSrcRow = 0;
            int64_t runBatchRow = 0;
            int64_t runLen = 0;
            for (int64_t rowBase = 0; rowBase < totalScatters_; rowBase += rowsPerChunk) {
                const int64_t rows = LoadIndexChunk(rowBase, rowsPerChunk, indicesLocal, slotLocal, strideLocal,
                                                    slotMte2ToV, slotVToS);
                if constexpr (!IsSameType<T, half>::value) {
                    if (!residentXLoadIssued) {
                        IssueResidentXLoad(accLocal, D, ownedSlots, pitchElems, initMte2ToV);
                        residentXLoadIssued = true;
                    }
                }
                for (int64_t r = 0; r < rows; r += 4) {
                    const int64_t s0 = static_cast<int64_t>(slotPtr[r]);
                    const int64_t s1 = static_cast<int64_t>(slotPtr[r + 1]);
                    const int64_t s2 = static_cast<int64_t>(slotPtr[r + 2]);
                    const int64_t s3 = static_cast<int64_t>(slotPtr[r + 3]);
                    if (s0 >= coreSlotStart_ && s0 < coreSlotEnd_) {
                        AppendResidentRow(rowBase + r, s0, stagingLocal, stagingBase, metaBase, accBase, D, pitchElems,
                                          stagingRowPitchElems, batchCap, batchRows, runSrcRow, runBatchRow, runLen,
                                          chunkLoops, metaReady, metaFree, slotMte2ToV, updFree);
                    }
                    if (r + 1 < rows && s1 >= coreSlotStart_ && s1 < coreSlotEnd_) {
                        AppendResidentRow(rowBase + r + 1, s1, stagingLocal, stagingBase, metaBase, accBase, D,
                                          pitchElems, stagingRowPitchElems, batchCap, batchRows, runSrcRow, runBatchRow,
                                          runLen, chunkLoops, metaReady, metaFree, slotMte2ToV, updFree);
                    }
                    if (r + 2 < rows && s2 >= coreSlotStart_ && s2 < coreSlotEnd_) {
                        AppendResidentRow(rowBase + r + 2, s2, stagingLocal, stagingBase, metaBase, accBase, D,
                                          pitchElems, stagingRowPitchElems, batchCap, batchRows, runSrcRow, runBatchRow,
                                          runLen, chunkLoops, metaReady, metaFree, slotMte2ToV, updFree);
                    }
                    if (r + 3 < rows && s3 >= coreSlotStart_ && s3 < coreSlotEnd_) {
                        AppendResidentRow(rowBase + r + 3, s3, stagingLocal, stagingBase, metaBase, accBase, D,
                                          pitchElems, stagingRowPitchElems, batchCap, batchRows, runSrcRow, runBatchRow,
                                          runLen, chunkLoops, metaReady, metaFree, slotMte2ToV, updFree);
                    }
                }
                if (batchRows > 0) {
                    FlushResidentRunInline(stagingLocal, runSrcRow, runBatchRow, runLen, D, stagingRowPitchElems);
                    runLen = 0;
                    FlushResidentBatchInline(accBase, stagingBase, metaBase, static_cast<uint16_t>(batchRows),
                                             static_cast<uint32_t>(D), pitchElems, stagingRowPitchElems, chunkLoops,
                                             metaReady, metaFree, slotMte2ToV, updFree);
                    batchRows = 0;
                }
            }
        }
        if constexpr (!IsSameType<T, half>::value) {
            if (!residentXLoadIssued) {
                IssueResidentXLoad(accLocal, D, ownedSlots, pitchElems, initMte2ToV);
                residentXLoadIssued = true;
            }
        }

        if constexpr (IsSameType<T, half>::value) {
            const int64_t halfRowPitchBytes = ResidentAlign32(D * 2);
            const uint32_t halfRowPitchElems = static_cast<uint32_t>(halfRowPitchBytes / 2);
            const bool packed = ((D * static_cast<int64_t>(SCATTER_RESIDENT_ACC_ELEM_BYTES)) %
                                 SCATTER_RESIDENT_ALIGN_BYTES) == 0;
            if (packed) {
                CastFp32ToFp16VF(accBase, reinterpret_cast<__ubuf__ half*>(stagingLocal.GetPhyAddr()),
                                 ownedSlots * static_cast<uint32_t>(D));
                SetFlag<HardEvent::V_MTE3>(wbVToMte3);
                WaitFlag<HardEvent::V_MTE3>(wbVToMte3);
                DataCopyExtParams outParams{1, static_cast<uint32_t>(ownedSlots * static_cast<uint32_t>(D) * 2U), 0, 0,
                                            0};
                DataCopyPad(yGm_[coreElemStart_], stagingLocal, outParams);
            } else {
                for (uint32_t i = 0; i < ownedSlots; ++i) {
                    CastFp32ToFp16VF(accBase + static_cast<uint32_t>(i) * pitchElems,
                                     reinterpret_cast<__ubuf__ half*>(stagingLocal[i * halfRowPitchElems].GetPhyAddr()),
                                     static_cast<uint32_t>(D));
                }
                SetFlag<HardEvent::V_MTE3>(wbVToMte3);
                WaitFlag<HardEvent::V_MTE3>(wbVToMte3);
                for (uint32_t i = 0; i < ownedSlots; ++i) {
                    const int64_t slot = coreSlotStart_ + static_cast<int64_t>(i);
                    LocalTensor<half> src = stagingLocal[i * halfRowPitchElems];
                    DataCopyExtParams outParams{1, static_cast<uint32_t>(D * 2), 0, 0, 0};
                    DataCopyPad(yGm_[slot * D], src, outParams);
                }
            }
        } else {
            const bool packed = ((D * static_cast<int64_t>(SCATTER_RESIDENT_ACC_ELEM_BYTES)) %
                                 SCATTER_RESIDENT_ALIGN_BYTES) == 0;
            WaitFlag<HardEvent::MTE2_V>(initMte2ToV);
            SetFlag<HardEvent::V_MTE3>(wbVToMte3);
            WaitFlag<HardEvent::V_MTE3>(wbVToMte3);
            if (packed) {
                DataCopyExtParams outParams{1, static_cast<uint32_t>(ownedSlots * static_cast<uint32_t>(D) * 4U), 0, 0,
                                            0};
                DataCopyPad(yGm_[coreElemStart_], accLocal, outParams);
            } else {
                CopyStridedSlotsUbToGm(coreElemStart_, accLocal, ownedSlots, D, pitchElems);
            }
        }

        PipeBarrier<PIPE_ALL>();
        if (totalScatters_ > 0) {
            WaitFlag<HardEvent::V_S>(metaFree);
            WaitFlag<HardEvent::V_MTE2>(updFree);
        }
        pipe_.ReleaseEventID<HardEvent::MTE2_V>(initMte2ToV);
        if constexpr (IsSameType<T, half>::value) {
            pipe_.ReleaseEventID<HardEvent::V_MTE2>(initVToMte2);
        }
        pipe_.ReleaseEventID<HardEvent::MTE2_V>(slotMte2ToV);
        pipe_.ReleaseEventID<HardEvent::V_S>(slotVToS);
        pipe_.ReleaseEventID<HardEvent::S_V>(metaReady);
        pipe_.ReleaseEventID<HardEvent::V_S>(metaFree);
        pipe_.ReleaseEventID<HardEvent::V_MTE2>(updFree);
        pipe_.ReleaseEventID<HardEvent::V_MTE3>(wbVToMte3);
    }

    // ----------------------------------------------------------- col split
    // Large after-axis / few-slot path: every core owns a contiguous column
    // range across all slots, so all cores stay busy even when the slot count
    // is small.  Slots with updates are computed from x with all their update
    // rows accumulated in UB (fp32 for FLOAT16) before a single rounding
    // write-back; remaining slots are copied x -> y directly.
    __aicore__ inline void ProcessColSplit()
    {
        const int64_t D = updateDataNum_;
        if (D <= 0 || totalElements_ <= 0) {
            return;
        }
        const int64_t slots = totalElements_ / D;
        const int64_t perCols = perCoreElements_;
        const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
        const int64_t colStart = blockIdx * perCols;
        if (slots <= 0 || perCols <= 0 || colStart >= D) {
            return;
        }
        int64_t colEnd = colStart + perCols;
        if (colEnd > D) {
            colEnd = D;
        }
        constexpr int64_t TILE = IsSameType<T, half>::value ? SCATTER_COLSPLIT_TILE_FP16_ELEMS :
                                                              SCATTER_COLSPLIT_TILE_ELEMS;

        pipe_.InitBuffer(indicesBuf_, SCATTER_COLSPLIT_INDICES_BYTES);
        pipe_.InitBuffer(offsetBuf_, SCATTER_COLSPLIT_OFFSET_BYTES);
        pipe_.InitBuffer(headBuf_, SCATTER_COLSPLIT_HEAD_BYTES);
        pipe_.InitBuffer(nextBuf_, SCATTER_COLSPLIT_NEXT_BYTES);
        pipe_.InitBuffer(strideBuf_, SIMD_STRIDE_BUF_BYTES);
        pipe_.InitBuffer(largeBuf_, 2U * static_cast<uint32_t>(TILE) * static_cast<uint32_t>(sizeof(T)));
        if constexpr (IsSameType<T, half>::value) {
            pipe_.InitBuffer(accBuf_, static_cast<uint32_t>(TILE) * static_cast<uint32_t>(sizeof(float)));
            pipe_.InitBuffer(smallBuf_, 2U * static_cast<uint32_t>(TILE) * static_cast<uint32_t>(sizeof(half)));
        } else {
            pipe_.InitBuffer(accBuf_, 2U * static_cast<uint32_t>(TILE) * static_cast<uint32_t>(sizeof(AccType)));
        }

        const event_t idxReady = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_V>());
        const event_t strReady = static_cast<event_t>(pipe_.AllocEventID<HardEvent::S_V>());
        const event_t slotDone = static_cast<event_t>(pipe_.AllocEventID<HardEvent::V_S>());
        event_t copyFree[2] = {static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE3_MTE2>()),
                               static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE3_MTE2>())};
        const event_t copyReady = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE3>());
        event_t inFree[2] = {static_cast<event_t>(pipe_.AllocEventID<HardEvent::V_MTE2>()),
                             static_cast<event_t>(pipe_.AllocEventID<HardEvent::V_MTE2>())};
        event_t inReady[2] = {static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_V>()),
                              static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_V>())};
        const event_t xReady = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_V>());
        const event_t storeReady = static_cast<event_t>(pipe_.AllocEventID<HardEvent::V_MTE3>());
        event_t outFree[2];
        if constexpr (IsSameType<T, half>::value) {
            outFree[0] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE3_V>());
            outFree[1] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE3_V>());
        } else {
            outFree[0] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE3_MTE2>());
            outFree[1] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE3_MTE2>());
        }

        LocalTensor<IDX_T> indicesLocal = indicesBuf_.Get<IDX_T>();
        LocalTensor<IDX_T> slotLocal = offsetBuf_.Get<IDX_T>();
        LocalTensor<int32_t> headLocal = headBuf_.Get<int32_t>();
        LocalTensor<int32_t> nextLocal = nextBuf_.Get<int32_t>();
        LocalTensor<IDX_T> strideLocal = strideBuf_.Get<IDX_T>();
        LocalTensor<T> inAll = largeBuf_.Get<T>();
        LocalTensor<T> inBuf[2] = {inAll[0], inAll[TILE]};
        LocalTensor<AccType> accAll = accBuf_.Get<AccType>();
        LocalTensor<AccType> accTile[2];
        if constexpr (IsSameType<T, half>::value) {
            accTile[0] = accAll[0];
            accTile[1] = accAll[0];
        } else {
            accTile[0] = accAll[0];
            accTile[1] = accAll[TILE];
        }
        LocalTensor<T> outBuf[2];
        if constexpr (IsSameType<T, half>::value) {
            LocalTensor<T> outAll = smallBuf_.Get<T>();
            outBuf[0] = outAll[0];
            outBuf[1] = outAll[TILE];
        }

        __ubuf__ IDX_T* slotPtr = reinterpret_cast<__ubuf__ IDX_T*>(slotLocal.GetPhyAddr());
        __ubuf__ int32_t* headPtr = reinterpret_cast<__ubuf__ int32_t*>(headLocal.GetPhyAddr());
        __ubuf__ int32_t* nextPtr = reinterpret_cast<__ubuf__ int32_t*>(nextLocal.GetPhyAddr());
        for (int64_t s = 0; s < slots; ++s) {
            headPtr[s] = -1;
        }

        if (totalScatters_ > 0) {
            const uint64_t idxBytes = static_cast<uint64_t>(totalScatters_) * static_cast<uint64_t>(kDim_) *
                                      sizeof(IDX_T);
            DataCopyExtParams idxParams{1, static_cast<uint32_t>(idxBytes), 0, 0, 0};
            DataCopyPadExtParams<IDX_T> idxPad{false, 0, 0, 0};
            DataCopyPad(indicesLocal, indicesGm_[0], idxParams, idxPad);
            SetFlag<HardEvent::MTE2_V>(idxReady);
            WaitFlag<HardEvent::MTE2_V>(idxReady);
            for (int32_t k = 0; k < kDim_; ++k) {
                strideLocal.SetValue(k, static_cast<IDX_T>(tilingData_.strides[k] / D));
            }
            SetFlag<HardEvent::S_V>(strReady);
            WaitFlag<HardEvent::S_V>(strReady);
            __ubuf__ IDX_T* idxPtr = reinterpret_cast<__ubuf__ IDX_T*>(indicesLocal.GetPhyAddr());
            const uint32_t vfLen = static_cast<uint32_t>(platform::GetVRegSize() / sizeof(int32_t));
            const uint16_t loopCnt = static_cast<uint16_t>((static_cast<uint64_t>(totalScatters_) + vfLen - 1U) /
                                                           vfLen);
            ComputeSlotVF<IDX_T, SlotInnerRegType, SlotIndexRegType>(
                idxPtr, slotPtr, reinterpret_cast<__ubuf__ IDX_T*>(strideLocal.GetPhyAddr()),
                static_cast<uint32_t>(totalScatters_), vfLen, loopCnt, kDim_);
            SetFlag<HardEvent::V_S>(slotDone);
            WaitFlag<HardEvent::V_S>(slotDone);
            for (int64_t r = totalScatters_ - 1; r >= 0; --r) {
                const int64_t s = static_cast<int64_t>(slotPtr[r]);
                if (s < 0 || s >= slots) {
                    continue;
                }
                nextPtr[r] = headPtr[s];
                headPtr[s] = static_cast<int32_t>(r);
            }
        }

        // Phase A: copy x -> y for slots with no update rows.
        SetFlag<HardEvent::MTE3_MTE2>(copyFree[0]);
        SetFlag<HardEvent::MTE3_MTE2>(copyFree[1]);
        int64_t copyIdx = 0;
        for (int64_t s = 0; s < slots; ++s) {
            if (headPtr[s] >= 0) {
                continue;
            }
            for (int64_t off = colStart; off < colEnd; off += TILE) {
                int64_t len = colEnd - off;
                if (len > TILE) {
                    len = TILE;
                }
                const DataCopyExtParams params{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
                DataCopyPadExtParams<T> pad{false, 0, 0, 0};
                const int32_t b = static_cast<int32_t>(copyIdx & 1);
                WaitFlag<HardEvent::MTE3_MTE2>(copyFree[b]);
                DataCopyPad(inBuf[b], xGm_[s * D + off], params, pad);
                SetFlag<HardEvent::MTE2_MTE3>(copyReady);
                WaitFlag<HardEvent::MTE2_MTE3>(copyReady);
                DataCopyPad(yGm_[s * D + off], inBuf[b], params);
                SetFlag<HardEvent::MTE3_MTE2>(copyFree[b]);
                ++copyIdx;
            }
        }
        WaitFlag<HardEvent::MTE3_MTE2>(copyFree[0]);
        WaitFlag<HardEvent::MTE3_MTE2>(copyFree[1]);

        // Phase B: accumulate all update rows of each target slot per column
        // tile, then write y once (single rounding for FLOAT16).
        SetFlag<HardEvent::V_MTE2>(inFree[0]);
        SetFlag<HardEvent::V_MTE2>(inFree[1]);
        if constexpr (IsSameType<T, half>::value) {
            SetFlag<HardEvent::MTE3_V>(outFree[0]);
            SetFlag<HardEvent::MTE3_V>(outFree[1]);
        } else {
            SetFlag<HardEvent::MTE3_MTE2>(outFree[0]);
            SetFlag<HardEvent::MTE3_MTE2>(outFree[1]);
        }
        int64_t outIdx = 0;
        for (int64_t s = 0; s < slots; ++s) {
            const int32_t firstRow = headPtr[s];
            if (firstRow < 0) {
                continue;
            }
            for (int64_t off = colStart; off < colEnd; off += TILE) {
                int64_t len = colEnd - off;
                if (len > TILE) {
                    len = TILE;
                }
                const DataCopyExtParams params{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
                DataCopyPadExtParams<T> pad{false, 0, 0, 0};
                const int32_t ob = static_cast<int32_t>(outIdx & 1);
                ++outIdx;
                if constexpr (IsSameType<T, half>::value) {
                    WaitFlag<HardEvent::MTE3_V>(outFree[ob]);
                    WaitFlag<HardEvent::V_MTE2>(inFree[0]);
                    DataCopyPad(inBuf[0], xGm_[s * D + off], params, pad);
                    SetFlag<HardEvent::MTE2_V>(inReady[0]);
                    int32_t curRow = firstRow;
                    int32_t nextRow = nextPtr[firstRow];
                    WaitFlag<HardEvent::V_MTE2>(inFree[1]);
                    DataCopyPad(inBuf[1], updatesGm_[curRow * D + off], params, pad);
                    SetFlag<HardEvent::MTE2_V>(inReady[1]);
                    WaitFlag<HardEvent::MTE2_V>(inReady[0]);
                    CastFp16ToFp32VF(reinterpret_cast<__ubuf__ half*>(inBuf[0].GetPhyAddr()),
                                     reinterpret_cast<__ubuf__ float*>(accTile[0].GetPhyAddr()),
                                     static_cast<uint32_t>(len));
                    SetFlag<HardEvent::V_MTE2>(inFree[0]);
                    int32_t curBuf = 1;
                    while (true) {
                        const int32_t nextBuf = 1 - curBuf;
                        const bool hasNext = (nextRow >= 0);
                        if (hasNext) {
                            WaitFlag<HardEvent::V_MTE2>(inFree[nextBuf]);
                            DataCopyPad(inBuf[nextBuf], updatesGm_[nextRow * D + off], params, pad);
                            SetFlag<HardEvent::MTE2_V>(inReady[nextBuf]);
                        }
                        WaitFlag<HardEvent::MTE2_V>(inReady[curBuf]);
                        AddFp16TileToFp32AccVF(reinterpret_cast<__ubuf__ float*>(accTile[0].GetPhyAddr()),
                                               reinterpret_cast<__ubuf__ half*>(inBuf[curBuf].GetPhyAddr()),
                                               static_cast<uint32_t>(len));
                        SetFlag<HardEvent::V_MTE2>(inFree[curBuf]);
                        if (!hasNext) {
                            break;
                        }
                        curBuf = nextBuf;
                        curRow = nextRow;
                        nextRow = nextPtr[curRow];
                    }
                    CastFp32ToFp16VF(reinterpret_cast<__ubuf__ float*>(accTile[0].GetPhyAddr()),
                                     reinterpret_cast<__ubuf__ half*>(outBuf[ob].GetPhyAddr()),
                                     static_cast<uint32_t>(len));
                    SetFlag<HardEvent::V_MTE3>(storeReady);
                    WaitFlag<HardEvent::V_MTE3>(storeReady);
                    DataCopyPad(yGm_[s * D + off], outBuf[ob], params);
                    SetFlag<HardEvent::MTE3_V>(outFree[ob]);
                } else {
                    WaitFlag<HardEvent::MTE3_MTE2>(outFree[ob]);
                    DataCopyPad(accTile[ob], xGm_[s * D + off], params, pad);
                    SetFlag<HardEvent::MTE2_V>(xReady);
                    int32_t nextRow = nextPtr[firstRow];
                    WaitFlag<HardEvent::V_MTE2>(inFree[0]);
                    DataCopyPad(inBuf[0], updatesGm_[firstRow * D + off], params, pad);
                    SetFlag<HardEvent::MTE2_V>(inReady[0]);
                    WaitFlag<HardEvent::MTE2_V>(xReady);
                    int32_t curBuf = 0;
                    while (true) {
                        const int32_t nextBuf = 1 - curBuf;
                        const bool hasNext = (nextRow >= 0);
                        if (hasNext) {
                            WaitFlag<HardEvent::V_MTE2>(inFree[nextBuf]);
                            DataCopyPad(inBuf[nextBuf], updatesGm_[nextRow * D + off], params, pad);
                            SetFlag<HardEvent::MTE2_V>(inReady[nextBuf]);
                        }
                        WaitFlag<HardEvent::MTE2_V>(inReady[curBuf]);
                        AddInPlaceVF<T>(reinterpret_cast<__ubuf__ T*>(accTile[ob].GetPhyAddr()),
                                        reinterpret_cast<__ubuf__ T*>(inBuf[curBuf].GetPhyAddr()),
                                        static_cast<uint32_t>(len));
                        SetFlag<HardEvent::V_MTE2>(inFree[curBuf]);
                        if (!hasNext) {
                            break;
                        }
                        curBuf = nextBuf;
                        nextRow = nextPtr[nextRow];
                    }
                    SetFlag<HardEvent::V_MTE3>(storeReady);
                    WaitFlag<HardEvent::V_MTE3>(storeReady);
                    DataCopyPad(yGm_[s * D + off], accTile[ob], params);
                    SetFlag<HardEvent::MTE3_MTE2>(outFree[ob]);
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
        WaitFlag<HardEvent::V_MTE2>(inFree[0]);
        WaitFlag<HardEvent::V_MTE2>(inFree[1]);
        if constexpr (IsSameType<T, half>::value) {
            WaitFlag<HardEvent::MTE3_V>(outFree[0]);
            WaitFlag<HardEvent::MTE3_V>(outFree[1]);
        } else {
            WaitFlag<HardEvent::MTE3_MTE2>(outFree[0]);
            WaitFlag<HardEvent::MTE3_MTE2>(outFree[1]);
        }

        pipe_.ReleaseEventID<HardEvent::MTE2_V>(idxReady);
        pipe_.ReleaseEventID<HardEvent::S_V>(strReady);
        pipe_.ReleaseEventID<HardEvent::V_S>(slotDone);
        pipe_.ReleaseEventID<HardEvent::MTE3_MTE2>(copyFree[0]);
        pipe_.ReleaseEventID<HardEvent::MTE3_MTE2>(copyFree[1]);
        pipe_.ReleaseEventID<HardEvent::MTE2_MTE3>(copyReady);
        pipe_.ReleaseEventID<HardEvent::V_MTE2>(inFree[0]);
        pipe_.ReleaseEventID<HardEvent::V_MTE2>(inFree[1]);
        pipe_.ReleaseEventID<HardEvent::MTE2_V>(inReady[0]);
        pipe_.ReleaseEventID<HardEvent::MTE2_V>(inReady[1]);
        pipe_.ReleaseEventID<HardEvent::MTE2_V>(xReady);
        pipe_.ReleaseEventID<HardEvent::V_MTE3>(storeReady);
        if constexpr (IsSameType<T, half>::value) {
            pipe_.ReleaseEventID<HardEvent::MTE3_V>(outFree[0]);
            pipe_.ReleaseEventID<HardEvent::MTE3_V>(outFree[1]);
        } else {
            pipe_.ReleaseEventID<HardEvent::MTE3_MTE2>(outFree[0]);
            pipe_.ReleaseEventID<HardEvent::MTE3_MTE2>(outFree[1]);
        }
    }

    // ---------------------------------------------------------------- direct
    // FLOAT / INT32 path: copy x -> y, then read-modify-write y slices.
    __aicore__ inline void ProcessDirect()
    {
        event_t freeEvt[2] = {static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE3_MTE2>()),
                              static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE3_MTE2>())};
        const event_t readyEvt = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE3>());
        const event_t slotMte2ToV = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_V>());
        const event_t slotVToS = static_cast<event_t>(pipe_.AllocEventID<HardEvent::V_S>());
        const event_t strSToV = static_cast<event_t>(pipe_.AllocEventID<HardEvent::S_V>());
        const event_t rowVToMte3 = static_cast<event_t>(pipe_.AllocEventID<HardEvent::V_MTE3>());

        CopyPhase(freeEvt, readyEvt);
        if (totalScatters_ > 0 && coreSlotStart_ < coreSlotEnd_) {
            ScatterPhase(freeEvt[0], slotMte2ToV, slotVToS, strSToV, rowVToMte3);
        }
        FinishAndRelease(freeEvt, readyEvt, slotMte2ToV, slotVToS, strSToV, rowVToMte3);
    }

    __aicore__ inline void CopyPhase(event_t freeEvt[2], event_t readyEvt)
    {
        if (coreElemEnd_ <= coreElemStart_) {
            return;
        }
        constexpr int64_t copyElems = static_cast<int64_t>(SIMD_LARGE_BUF_BYTES) / static_cast<int64_t>(sizeof(T));
        LocalTensor<T> copyAll = largeBuf_.Get<T>();
        LocalTensor<T> copyLocal[2] = {copyAll[0], copyAll[copyElems]};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        const int64_t copyLength = coreElemEnd_ - coreElemStart_;
        const int64_t numChunks = (copyLength + copyElems - 1) / copyElems;

        SetFlag<HardEvent::MTE3_MTE2>(freeEvt[0]);
        SetFlag<HardEvent::MTE3_MTE2>(freeEvt[1]);
        for (int64_t chunk = 0; chunk < numChunks; ++chunk) {
            const int32_t buf = static_cast<int32_t>(chunk & 1);
            const int64_t offset = coreElemStart_ + chunk * copyElems;
            int64_t len = coreElemEnd_ - offset;
            if (len > copyElems) {
                len = copyElems;
            }
            const uint32_t bytes = static_cast<uint32_t>(len) * static_cast<uint32_t>(sizeof(T));
            DataCopyExtParams params{1, bytes, 0, 0, 0};
            WaitFlag<HardEvent::MTE3_MTE2>(freeEvt[buf]);
            DataCopyPad(copyLocal[buf], xGm_[offset], params, padParams);
            SetFlag<HardEvent::MTE2_MTE3>(readyEvt);
            WaitFlag<HardEvent::MTE2_MTE3>(readyEvt);
            DataCopyPad(yGm_[offset], copyLocal[buf], params);
            SetFlag<HardEvent::MTE3_MTE2>(freeEvt[buf]);
        }
        // Consume the trailing free signals; queued on MTE2 so the scatter
        // phase cannot read y before all copy stores finish.
        WaitFlag<HardEvent::MTE3_MTE2>(freeEvt[0]);
        WaitFlag<HardEvent::MTE3_MTE2>(freeEvt[1]);
    }

    __aicore__ inline void ProcessSliceDirect(LocalTensor<T>& yLocal, LocalTensor<T>& updLocal, int64_t srcElem,
                                              int64_t dstElem, int64_t len, event_t freeE, event_t mte2ToV,
                                              event_t vToMte3)
    {
        const uint32_t bytes = static_cast<uint32_t>(len) * static_cast<uint32_t>(sizeof(T));
        DataCopyExtParams params{1, bytes, 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        WaitFlag<HardEvent::MTE3_MTE2>(freeE);
        DataCopyPad(yLocal, yGm_[dstElem], params, padParams);
        DataCopyPad(updLocal, updatesGm_[srcElem], params, padParams);
        SetFlag<HardEvent::MTE2_V>(mte2ToV);
        WaitFlag<HardEvent::MTE2_V>(mte2ToV);
        AddInPlaceVF<T>(reinterpret_cast<__ubuf__ T*>(yLocal.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ T*>(updLocal.GetPhyAddr()), static_cast<uint32_t>(len));
        SetFlag<HardEvent::V_MTE3>(vToMte3);
        WaitFlag<HardEvent::V_MTE3>(vToMte3);
        DataCopyPad(yGm_[dstElem], yLocal, params);
        SetFlag<HardEvent::MTE3_MTE2>(freeE);
    }

    __aicore__ inline void ScatterPhase(event_t freeE, event_t slotMte2ToV, event_t slotVToS, event_t strSToV,
                                        event_t rowVToMte3)
    {
        const int64_t D = updateDataNum_;
        const int32_t K = kDim_;
        const int64_t coreStart = coreSlotStart_;
        const int64_t coreEnd = coreSlotEnd_;
        constexpr int64_t rowTileElems = static_cast<int64_t>(SIMD_SMALL_BUF_BYTES) / static_cast<int64_t>(sizeof(T));

        LocalTensor<IDX_T> strideLocal = strideBuf_.Get<IDX_T>();
        for (int32_t k = 0; k < K; ++k) {
            strideLocal(k) = static_cast<IDX_T>(tilingData_.strides[k] / D);
        }
        SetFlag<HardEvent::S_V>(strSToV);
        WaitFlag<HardEvent::S_V>(strSToV);

        LocalTensor<IDX_T> indicesLocal = indicesBuf_.Get<IDX_T>();
        LocalTensor<IDX_T> slotLocal = offsetBuf_.Get<IDX_T>();
        LocalTensor<T> rowAll = smallBuf_.Get<T>();
        LocalTensor<T> yLocal = rowAll[0];
        LocalTensor<T> updLocal = rowAll[rowTileElems];

        const int64_t rowBytes = static_cast<int64_t>(K) * static_cast<int64_t>(sizeof(IDX_T));
        int64_t rowsPerChunk = ComputeRowsPerChunk(rowBytes);

        SetFlag<HardEvent::MTE3_MTE2>(freeE);
        for (int64_t rowBase = 0; rowBase < totalScatters_; rowBase += rowsPerChunk) {
            const int64_t rows = LoadIndexChunk(rowBase, rowsPerChunk, indicesLocal, slotLocal, strideLocal,
                                                slotMte2ToV, slotVToS);
            for (int64_t r = 0; r < rows; ++r) {
                const int64_t slot = static_cast<int64_t>(slotLocal.GetValue(static_cast<int32_t>(r)));
                if (slot < coreStart || slot >= coreEnd) {
                    continue;
                }
                const int64_t dstBase = slot * D;
                const int64_t srcBase = (rowBase + r) * D;
                for (int64_t dOff = 0; dOff < D; dOff += rowTileElems) {
                    int64_t len = D - dOff;
                    if (len > rowTileElems) {
                        len = rowTileElems;
                    }
                    ProcessSliceDirect(yLocal, updLocal, srcBase + dOff, dstBase + dOff, len, freeE, slotMte2ToV,
                                       rowVToMte3);
                }
            }
        }
        WaitFlag<HardEvent::MTE3_MTE2>(freeE);
    }

    // ------------------------------------------------------------------ fp16
    // FLOAT16 streaming path: direct fp16 copy x -> y, then per-row fp32 add
    // in UB with a single fp16 round (no GM workspace).
    __aicore__ inline void ProcessFp16()
    {
        event_t copyFree[2] = {static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE3_MTE2>()),
                               static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE3_MTE2>())};
        const event_t copyReady = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE3>());
        event_t rowFree[2] = {static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE3_MTE2>()),
                              static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE3_MTE2>())};
        const event_t rowReady = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_V>());
        const event_t rowVToMte3 = static_cast<event_t>(pipe_.AllocEventID<HardEvent::V_MTE3>());
        const event_t slotMte2ToV = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_V>());
        const event_t slotVToS = static_cast<event_t>(pipe_.AllocEventID<HardEvent::V_S>());
        const event_t strSToV = static_cast<event_t>(pipe_.AllocEventID<HardEvent::S_V>());

        LocalTensor<half> smallAll = smallBuf_.Get<half>();
        LocalTensor<half> yLocal[2] = {smallAll[0], smallAll[2 * SIMD_FP16_TILE_ELEMS]};
        LocalTensor<half> updLocal[2] = {smallAll[SIMD_FP16_TILE_ELEMS], smallAll[3 * SIMD_FP16_TILE_ELEMS]};

        // CopyFp16Direct consumes its trailing free signals on MTE2, so the
        // scatter phase cannot read y before all copy stores finish.
        CopyFp16Direct(copyFree, copyReady);

        if (totalScatters_ > 0 && coreSlotStart_ < coreSlotEnd_) {
            ScatterPhaseFp16(yLocal, updLocal, rowFree, rowReady, rowVToMte3, slotMte2ToV, slotVToS, strSToV);
        }

        PipeBarrier<PIPE_ALL>();

        pipe_.ReleaseEventID<HardEvent::MTE3_MTE2>(copyFree[0]);
        pipe_.ReleaseEventID<HardEvent::MTE3_MTE2>(copyFree[1]);
        pipe_.ReleaseEventID<HardEvent::MTE2_MTE3>(copyReady);
        pipe_.ReleaseEventID<HardEvent::MTE3_MTE2>(rowFree[0]);
        pipe_.ReleaseEventID<HardEvent::MTE3_MTE2>(rowFree[1]);
        pipe_.ReleaseEventID<HardEvent::MTE2_V>(rowReady);
        pipe_.ReleaseEventID<HardEvent::V_MTE3>(rowVToMte3);
        pipe_.ReleaseEventID<HardEvent::MTE2_V>(slotMte2ToV);
        pipe_.ReleaseEventID<HardEvent::V_S>(slotVToS);
        pipe_.ReleaseEventID<HardEvent::S_V>(strSToV);
    }

    __aicore__ inline void CopyFp16Direct(event_t freeEvt[2], event_t readyEvt)
    {
        if (coreElemEnd_ <= coreElemStart_) {
            return;
        }
        constexpr int64_t copyElems = static_cast<int64_t>(SIMD_LARGE_BUF_BYTES) / static_cast<int64_t>(sizeof(T));
        LocalTensor<T> copyAll = largeBuf_.Get<T>();
        LocalTensor<T> copyLocal[2] = {copyAll[0], copyAll[copyElems]};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        const int64_t copyLength = coreElemEnd_ - coreElemStart_;
        const int64_t numChunks = (copyLength + copyElems - 1) / copyElems;

        SetFlag<HardEvent::MTE3_MTE2>(freeEvt[0]);
        SetFlag<HardEvent::MTE3_MTE2>(freeEvt[1]);
        for (int64_t chunk = 0; chunk < numChunks; ++chunk) {
            const int32_t buf = static_cast<int32_t>(chunk & 1);
            const int64_t offset = coreElemStart_ + chunk * copyElems;
            int64_t len = coreElemEnd_ - offset;
            if (len > copyElems) {
                len = copyElems;
            }
            const uint32_t bytes = static_cast<uint32_t>(len) * static_cast<uint32_t>(sizeof(T));
            DataCopyExtParams params{1, bytes, 0, 0, 0};
            WaitFlag<HardEvent::MTE3_MTE2>(freeEvt[buf]);
            DataCopyPad(copyLocal[buf], xGm_[offset], params, padParams);
            SetFlag<HardEvent::MTE2_MTE3>(readyEvt);
            WaitFlag<HardEvent::MTE2_MTE3>(readyEvt);
            DataCopyPad(yGm_[offset], copyLocal[buf], params);
            SetFlag<HardEvent::MTE3_MTE2>(freeEvt[buf]);
        }
        WaitFlag<HardEvent::MTE3_MTE2>(freeEvt[0]);
        WaitFlag<HardEvent::MTE3_MTE2>(freeEvt[1]);
    }

    __aicore__ inline void ScatterPhaseFp16(LocalTensor<half> yLocal[2], LocalTensor<half> updLocal[2],
                                            event_t rowFree[2], event_t rowReady, event_t rowVToMte3,
                                            event_t slotMte2ToV, event_t slotVToS, event_t strSToV)
    {
        const int64_t D = updateDataNum_;
        const int32_t K = kDim_;
        const int64_t coreStart = coreSlotStart_;
        const int64_t coreEnd = coreSlotEnd_;

        LocalTensor<IDX_T> strideLocal = strideBuf_.Get<IDX_T>();
        for (int32_t k = 0; k < K; ++k) {
            strideLocal(k) = static_cast<IDX_T>(tilingData_.strides[k] / D);
        }
        SetFlag<HardEvent::S_V>(strSToV);
        WaitFlag<HardEvent::S_V>(strSToV);

        LocalTensor<IDX_T> indicesLocal = indicesBuf_.Get<IDX_T>();
        LocalTensor<IDX_T> slotLocal = offsetBuf_.Get<IDX_T>();
        const int64_t rowBytes = static_cast<int64_t>(K) * static_cast<int64_t>(sizeof(IDX_T));
        int64_t rowsPerChunk = ComputeRowsPerChunk(rowBytes);

        __ubuf__ IDX_T* slotPtr = reinterpret_cast<__ubuf__ IDX_T*>(slotLocal.GetPhyAddr());
        int64_t lastSlot = -1;
        int32_t lastBuf = -1;
        SetFlag<HardEvent::MTE3_MTE2>(rowFree[0]);
        SetFlag<HardEvent::MTE3_MTE2>(rowFree[1]);
        for (int64_t rowBase = 0; rowBase < totalScatters_; rowBase += rowsPerChunk) {
            const int64_t rows = LoadIndexChunk(rowBase, rowsPerChunk, indicesLocal, slotLocal, strideLocal,
                                                slotMte2ToV, slotVToS);
            for (int64_t r = 0; r < rows; r += 4) {
                const int64_t s0 = static_cast<int64_t>(slotPtr[r]);
                const int64_t s1 = static_cast<int64_t>(slotPtr[r + 1]);
                const int64_t s2 = static_cast<int64_t>(slotPtr[r + 2]);
                const int64_t s3 = static_cast<int64_t>(slotPtr[r + 3]);
                if (s0 >= coreStart && s0 < coreEnd) {
                    ProcessFp16Row(rowBase + r, s0, yLocal, updLocal, D, rowFree, rowReady, rowVToMte3, lastSlot,
                                   lastBuf);
                }
                if (r + 1 < rows && s1 >= coreStart && s1 < coreEnd) {
                    ProcessFp16Row(rowBase + r + 1, s1, yLocal, updLocal, D, rowFree, rowReady, rowVToMte3, lastSlot,
                                   lastBuf);
                }
                if (r + 2 < rows && s2 >= coreStart && s2 < coreEnd) {
                    ProcessFp16Row(rowBase + r + 2, s2, yLocal, updLocal, D, rowFree, rowReady, rowVToMte3, lastSlot,
                                   lastBuf);
                }
                if (r + 3 < rows && s3 >= coreStart && s3 < coreEnd) {
                    ProcessFp16Row(rowBase + r + 3, s3, yLocal, updLocal, D, rowFree, rowReady, rowVToMte3, lastSlot,
                                   lastBuf);
                }
            }
        }
        WaitFlag<HardEvent::MTE3_MTE2>(rowFree[0]);
        WaitFlag<HardEvent::MTE3_MTE2>(rowFree[1]);
    }

    __aicore__ __attribute__((always_inline)) inline void ProcessFp16Row(
        int64_t srcRow, int64_t slot, LocalTensor<half> yLocal[2], LocalTensor<half> updLocal[2], int64_t D,
        event_t rowFree[2], event_t rowReady, event_t rowVToMte3, int64_t& lastSlot, int32_t& lastBuf)
    {
        const int64_t dstBase = slot * D;
        const int64_t srcBase = srcRow * D;
        for (int64_t dOff = 0; dOff < D; dOff += SIMD_FP16_TILE_ELEMS) {
            int64_t len = D - dOff;
            if (len > SIMD_FP16_TILE_ELEMS) {
                len = SIMD_FP16_TILE_ELEMS;
            }
            int32_t buf;
            if (lastBuf < 0 || slot != lastSlot) {
                buf = (lastBuf < 0) ? 0 : (1 - lastBuf);
            } else {
                buf = lastBuf;
            }
            lastBuf = buf;
            lastSlot = slot;
            ProcessSliceFp16(yLocal[buf], updLocal[buf], srcBase + dOff, dstBase + dOff, len, rowFree[buf], rowReady,
                             rowVToMte3);
        }
    }

    __aicore__ inline void ProcessSliceFp16(LocalTensor<half>& yLocal, LocalTensor<half>& updLocal, int64_t srcElem,
                                            int64_t dstElem, int64_t len, event_t freeE, event_t mte2ToV,
                                            event_t vToMte3)
    {
        DataCopyExtParams params{1, static_cast<uint32_t>(len) * 2U, 0, 0, 0};
        DataCopyPadExtParams<half> padParams{false, 0, 0, 0};
        WaitFlag<HardEvent::MTE3_MTE2>(freeE);
        DataCopyPad(yLocal, yGm_[dstElem], params, padParams);
        DataCopyPad(updLocal, updatesGm_[srcElem], params, padParams);
        SetFlag<HardEvent::MTE2_V>(mte2ToV);
        WaitFlag<HardEvent::MTE2_V>(mte2ToV);
        AddFp16RowInFp32VF(reinterpret_cast<__ubuf__ half*>(yLocal.GetPhyAddr()),
                           reinterpret_cast<__ubuf__ half*>(updLocal.GetPhyAddr()), static_cast<uint32_t>(len));
        SetFlag<HardEvent::V_MTE3>(vToMte3);
        WaitFlag<HardEvent::V_MTE3>(vToMte3);
        DataCopyPad(yGm_[dstElem], yLocal, params);
        SetFlag<HardEvent::MTE3_MTE2>(freeE);
    }

    // -------------------------------------------------------------- shared
    __aicore__ inline int64_t ComputeRowsPerChunk(int64_t rowBytes) const
    {
        int64_t rows = SIMD_MAX_ROWS_CHUNK;
        if (rowBytes > 0) {
            rows = static_cast<int64_t>(SIMD_INDICES_BUF_BYTES) / rowBytes;
            if (rows > SIMD_MAX_ROWS_CHUNK) {
                rows = SIMD_MAX_ROWS_CHUNK;
            }
        }
        // Reserve one vector of slack in the slot buffer for padded stores.
        const int64_t maxRowsByOffset = static_cast<int64_t>(SIMD_OFFSET_BUF_BYTES) /
                                            static_cast<int64_t>(sizeof(IDX_T)) -
                                        64;
        if (rows > maxRowsByOffset) {
            rows = maxRowsByOffset;
        }
        if (rows < 1) {
            rows = 1;
        }
        return rows;
    }

    __aicore__ inline int64_t LoadIndexChunk(int64_t rowBase, int64_t rowsPerChunk, LocalTensor<IDX_T>& indicesLocal,
                                             LocalTensor<IDX_T>& slotLocal, LocalTensor<IDX_T>& strideLocal,
                                             event_t slotMte2ToV, event_t slotVToS)
    {
        int64_t rows = totalScatters_ - rowBase;
        if (rows > rowsPerChunk) {
            rows = rowsPerChunk;
        }
        const int32_t K = kDim_;
        const int64_t rowBytes = static_cast<int64_t>(K) * static_cast<int64_t>(sizeof(IDX_T));
        if (rowBytes > 0) {
            DataCopyExtParams idxParams{1, static_cast<uint32_t>(rows * rowBytes), 0, 0, 0};
            DataCopyPadExtParams<IDX_T> idxPadParams{false, 0, 0, 0};
            DataCopyPad(indicesLocal, indicesGm_[rowBase * static_cast<int64_t>(K)], idxParams, idxPadParams);
            SetFlag<HardEvent::MTE2_V>(slotMte2ToV);
            WaitFlag<HardEvent::MTE2_V>(slotMte2ToV);
        }
        const uint32_t vfLen = static_cast<uint32_t>(platform::GetVRegSize() / sizeof(int32_t));
        const uint16_t loopCnt = static_cast<uint16_t>((rows + vfLen - 1) / vfLen);
        ComputeSlotVF<IDX_T, SlotInnerRegType, SlotIndexRegType>(
            reinterpret_cast<__ubuf__ IDX_T*>(indicesLocal.GetPhyAddr()),
            reinterpret_cast<__ubuf__ IDX_T*>(slotLocal.GetPhyAddr()),
            reinterpret_cast<__ubuf__ IDX_T*>(strideLocal.GetPhyAddr()), static_cast<uint32_t>(rows), vfLen, loopCnt,
            K);
        SetFlag<HardEvent::V_S>(slotVToS);
        WaitFlag<HardEvent::V_S>(slotVToS);
        return rows;
    }

    __aicore__ inline void FinishAndRelease(event_t freeEvt[2], event_t readyEvt, event_t slotMte2ToV, event_t slotVToS,
                                            event_t strSToV, event_t rowVToMte3)
    {
        PipeBarrier<PIPE_ALL>();
        pipe_.ReleaseEventID<HardEvent::MTE3_MTE2>(freeEvt[0]);
        pipe_.ReleaseEventID<HardEvent::MTE3_MTE2>(freeEvt[1]);
        pipe_.ReleaseEventID<HardEvent::MTE2_MTE3>(readyEvt);
        pipe_.ReleaseEventID<HardEvent::MTE2_V>(slotMte2ToV);
        pipe_.ReleaseEventID<HardEvent::V_S>(slotVToS);
        pipe_.ReleaseEventID<HardEvent::S_V>(strSToV);
        pipe_.ReleaseEventID<HardEvent::V_MTE3>(rowVToMte3);
    }

    GlobalTensor<T> xGm_;
    GlobalTensor<IDX_T> indicesGm_;
    GlobalTensor<T> updatesGm_;
    GlobalTensor<T> yGm_;
    TPipe& pipe_;
    const ScatterNonAliasingAddTilingData& tilingData_;

    TBuf<TPosition::VECCALC> largeBuf_;
    TBuf<TPosition::VECCALC> smallBuf_;
    TBuf<TPosition::VECCALC> indicesBuf_;
    TBuf<TPosition::VECCALC> offsetBuf_;
    TBuf<TPosition::VECCALC> strideBuf_;

    int64_t totalElements_{0};
    int64_t perCoreElements_{0};
    int64_t totalScatters_{0};
    int64_t updateDataNum_{0};
    int32_t kDim_{0};
    int64_t coreElemStart_{0};
    int64_t coreElemEnd_{0};
    int64_t coreSlotStart_{0};
    int64_t coreSlotEnd_{0};

    TBuf<TPosition::VECCALC> accBuf_;
    TBuf<TPosition::VECCALC> stagingBuf_;
    TBuf<TPosition::VECCALC> metaBuf_;
    TBuf<TPosition::VECCALC> headBuf_;
    TBuf<TPosition::VECCALC> nextBuf_;
};

} // namespace NsScatterNonAliasingAddSimd

#endif // SCATTER_NON_ALIASING_ADD_SIMD_H
