/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPP_SWIGLU_GROUP_GRAD_REGBASE_H
#define OPP_SWIGLU_GROUP_GRAD_REGBASE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "op_kernel/platform_util.h"
#include "swiglu_group_grad_tiling_key.h"

namespace SwigluGroupGradOps {
using namespace AscendC;
using namespace AscendC::Reg;
constexpr int64_t FP32_BLOCK_ELEMENTS = 8;
constexpr int64_t FP32_ELEMENT_BYTES = sizeof(float);
constexpr uint32_t FP32_VECTOR_LENGTH = Ops::Base::GetVRegSize() / sizeof(float);
constexpr uint32_t RECIPROCAL_SHIFT_BITS = 32;
constexpr uint64_t RECIPROCAL_MAX_NUMERATOR = 0xffffffffULL;
constexpr int64_t SIMD_ULTRAWIDE_SPLIT_MODE = 2;
constexpr int64_t ULTRA_WIDE_MERGE_PARTIAL_BYTES = 8 * FP32_BLOCK_ELEMENTS * FP32_ELEMENT_BYTES;
constexpr int64_t DATA_COPY_ALIGNMENT_BYTES = 32;
constexpr CastTrait CAST_TRAIT_B16_TO_B32 = {
    RegLayout::ZERO,
    SatMode::UNKNOWN,
    MaskMergeMode::ZEROING,
    RoundMode::UNKNOWN,
};
constexpr CastTrait CAST_TRAIT_B32_TO_B16 = {
    RegLayout::ZERO,
    SatMode::NO_SAT,
    MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT,
};

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
class SwigluGroupGradBase {
public:
    __aicore__ inline SwigluGroupGradBase() {}

    __aicore__ inline void Init(GM_ADDR gradY, GM_ADDR input, GM_ADDR weight, GM_ADDR yOrigin, GM_ADDR groupIndex,
                                GM_ADDR gradX, GM_ADDR gradWeight, GM_ADDR workspace,
                                const SwigluGroupGradTilingData* tilingData);
    __aicore__ inline void Process();

private:
    static __aicore__ inline int64_t AlignUp(int64_t value, int64_t alignment)
    {
        return ((value + alignment - 1) / alignment) * alignment;
    }

    __aicore__ inline int64_t ComputeValidRowCount();
    __aicore__ inline float GetRowMaskValue(int64_t rowIndex, int64_t validRowCount);
    __aicore__ inline void ProcessRowTiles(int64_t rowCount, int64_t validRowCount);
    __aicore__ inline void ComputeQueuedChunk(int64_t rowIndex, int64_t chunkElementCount, int64_t validRowCount);
    __aicore__ inline void ProcessCrossCoreTiles(int64_t rowCount, int64_t validRowCount);
    __aicore__ inline void ProcessUltraWideFixedTree(int64_t validRowCount);
    __aicore__ inline void ProcessUltraWideTask(int64_t rowIndex, int64_t taskIndex, int64_t taskOffset,
                                                int64_t taskElementCount, int64_t reservedHidden,
                                                int64_t validRowCount);
    __aicore__ inline void ProcessUltraWidePrefix(int64_t validRowCount);
    __aicore__ inline void LocateUltraWideTask(int64_t taskIndex, int64_t& taskOffset, int64_t& taskElementCount) const;
    __aicore__ inline int64_t GetUltraWideReservedHidden() const;
    __aicore__ inline void CopyTileIn(int64_t rowCount, int64_t globalRowOffset, int64_t chunkOffset, int64_t count);

    __aicore__ inline void CopyTileOut(int64_t rowCount, int64_t globalRowOffset, int64_t chunkOffset, int64_t count);
    __aicore__ inline void CopyGradWeightChunkIn(int64_t rowIndex, int64_t chunkOffset, int64_t chunkElementCount);
    __aicore__ inline void CopyUltraWideChunkOut(int64_t rowIndex, int64_t chunkOffset, int64_t chunkElementCount,
                                                 int64_t reservedHidden);
    // Reduction input and output are 32-byte aligned, with padded tail storage.
    template <bool VALID, bool HAS_TAIL>
    static __simd_vf__ inline void ReduceWeightVfImpl(__ubuf__ float* dataAddr, uint32_t count);
    static __aicore__ inline void ReduceWeightVf(__ubuf__ float* dataAddr, uint32_t count, bool valid);
    static __simd_callee__ inline void ReduceWeightInplace(__ubuf__ float* dataAddr, uint32_t count,
                                                           RegTensor<float>& reduced);
    static __simd_callee__ inline void PackWeightBlock(__ubuf__ float* input, __ubuf__ float* output, uint32_t count,
                                                       uint32_t rowStride, MaskReg& fullMask);
    template <bool HAS_TAIL>
    static __simd_vf__ inline void PackWeightRowsVfImpl(__ubuf__ float* inputBase, __ubuf__ float* output,
                                                        uint32_t rows, uint32_t rowStride);
    static __aicore__ inline void PackWeightRowsVf(__ubuf__ float* inputBase, __ubuf__ float* output, uint32_t rows,
                                                   uint32_t rowStride);
    template <bool FIRST_SLOT>
    static __simd_vf__ inline void StoreWeightPartialVfImpl(__ubuf__ float* source, __ubuf__ float* block,
                                                            uint32_t slot);
    static __aicore__ inline void StoreWeightPartialVf(__ubuf__ float* source, __ubuf__ float* partials,
                                                       uint32_t index);
    template <bool FIRST_SEGMENT>
    static __simd_vf__ inline void StoreWeightSegmentVf(__ubuf__ float* segmentSum, __ubuf__ float* partials);
    static __simd_vf__ inline void FoldWeightAccumulatorVf(__ubuf__ float* partials);
    __aicore__ inline void DequeMergeSegment(LocalTensor<float>& mergeLocal, int64_t scratchFloatOffset,
                                             int64_t segmentCount);
    template <HardEvent EVENT>
    static __aicore__ inline void Synchronize()
    {
        TEventID eventId = GetTPipePtr()->AllocEventID<EVENT>();
        SetFlag<EVENT>(eventId);
        WaitFlag<EVENT>(eventId);
        GetTPipePtr()->ReleaseEventID<EVENT>(eventId);
    }
    static __aicore__ inline uint32_t MakeTaskReciprocal(int64_t divisor);
    static __aicore__ inline int64_t ExactTaskDivide(int64_t numerator, int64_t divisor, uint32_t reciprocal);
    __aicore__ inline void ProcessOptionalRows(__ubuf__ DataType* gradYAddress, __ubuf__ DataType* inputAddress,
                                               __ubuf__ DataType* gradXAddress, __ubuf__ float* weightAddress,
                                               __ubuf__ DataType* yOriginAddress, __ubuf__ float* gradWeightAddress,
                                               int64_t currentTileRows, int64_t globalRowOffset, int64_t validRowCount,
                                               uint32_t hiddenSizeU32);
    __aicore__ inline int64_t ComputeChunkElementCount(int64_t chunkOffset) const;
    __aicore__ inline int64_t GetScratchFloatOffset(int64_t rowIndex) const;
    static __simd_callee__ inline void ClampClip(RegTensor<float>& gate, RegTensor<float>& up, float clampLimit,
                                                 MaskReg& activeMask);
    static __simd_callee__ inline void Sigmoid(RegTensor<float>& sigmoid, RegTensor<float>& gate,
                                               RegTensor<float>& ones, RegTensor<float>& zeros, MaskReg& activeMask);
    static __simd_callee__ inline void Silu(RegTensor<float>& gate, RegTensor<float>& sigmoid, RegTensor<float>& zeros,
                                            MaskReg& activeMask);
    template <bool COMPUTE_GRAD_WEIGHT, bool HAS_TAIL>
    static __simd_vf__ inline void ProcessRowVfImpl(__ubuf__ DataType* gradYAddress, __ubuf__ DataType* gateAddress,
                                                    __ubuf__ DataType* upAddress, __ubuf__ float* weightAddress,
                                                    __ubuf__ DataType* gradGateAddress,
                                                    __ubuf__ DataType* gradUpAddress,
                                                    __ubuf__ float* gradWeightProductAddress,
                                                    __ubuf__ DataType* yOriginAddress, float clampLimit,
                                                    float rowMaskValue, uint32_t elementCount);
    template <bool COMPUTE_GRAD_WEIGHT>
    static __aicore__ inline void ProcessRowVf(__ubuf__ DataType* gradYAddress, __ubuf__ DataType* gateAddress,
                                               __ubuf__ DataType* upAddress, __ubuf__ float* weightAddress,
                                               __ubuf__ DataType* gradGateAddress, __ubuf__ DataType* gradUpAddress,
                                               __ubuf__ float* gradWeightProductAddress,
                                               __ubuf__ DataType* yOriginAddress, float clampLimit, float rowMaskValue,
                                               uint32_t elementCount);
    template <bool WRITE_GRAD_WEIGHT, bool HAS_TAIL, bool VALID_ROW>
    static __simd_callee__ inline void ComputeRow(__ubuf__ DataType* gradYAddress, __ubuf__ DataType* gateAddress,
                                                  __ubuf__ DataType* upAddress, __ubuf__ float* weightAddress,
                                                  __ubuf__ DataType* gradGateAddress, __ubuf__ DataType* gradUpAddress,
                                                  __ubuf__ float* gradWeightProductAddress,
                                                  __ubuf__ DataType* yOriginAddress, float clampLimit,
                                                  float rowMaskValue, uint32_t elementCount, MaskReg& fullMask,
                                                  MaskReg& oneMask, RegTensor<float>& ones, RegTensor<float>& zeros);
    template <bool HAS_TAIL, bool VALID_ROW>
    static __simd_vf__ inline void ProcessOptionalTileVf(__ubuf__ DataType* gradYBase, __ubuf__ DataType* inputBase,
                                                         __ubuf__ DataType* gradXBase, __ubuf__ float* weightBase,
                                                         __ubuf__ DataType* yOriginBase, uint32_t rows, uint32_t hidden,
                                                         uint32_t rowStride, float clampLimit);
    template <bool VALID_ROW>
    __aicore__ inline void DispatchOptionalTile(__ubuf__ DataType* gradYBase, __ubuf__ DataType* inputBase,
                                                __ubuf__ DataType* gradXBase, __ubuf__ float* weightBase,
                                                __ubuf__ DataType* yOriginBase, uint32_t rows, uint32_t hidden,
                                                uint32_t rowStride);
    template <bool HAS_TAIL>
    static __simd_vf__ inline void ReduceChunkWeightVfImpl(__ubuf__ DataType* gradYAddress,
                                                           __ubuf__ DataType* gateAddress, __ubuf__ DataType* upAddress,
                                                           __ubuf__ DataType* yOriginAddress,
                                                           __ubuf__ float* resultAddress, float clampLimit,
                                                           uint32_t elementCount);
    static __aicore__ inline void ReduceChunkWeightVf(__ubuf__ DataType* gradYAddress, __ubuf__ DataType* gateAddress,
                                                      __ubuf__ DataType* upAddress, __ubuf__ DataType* yOriginAddress,
                                                      __ubuf__ float* resultAddress, float clampLimit,
                                                      uint32_t elementCount);
    static __simd_callee__ inline void LoadAsFp32(RegTensor<float>& dst, __ubuf__ DataType* src, MaskReg& mask);
    GlobalTensor<DataType> gradYGlobal_, inputGlobal_, gradXGlobal_, yOriginGlobal_;
    GlobalTensor<float> weightGlobal_, gradWeightGlobal_, gradWeightScratchGlobal_;
    GlobalTensor<int64_t> groupIndexGlobal_;
    TPipe pipe_;
    TQue<QuePosition::VECIN, 2> gradYQueue_, inputQueue_;
    TQue<QuePosition::VECIN, 2> weightQueue_;
    TQue<QuePosition::VECIN, 2> yOriginQueue_;
    TQue<QuePosition::VECOUT, 2> gradXQueue_;
    TQue<QuePosition::VECOUT, 2> gradWeightQueue_;
    TBuf<TPosition::VECCALC> gradWeightPartialBuffer_;
    const SwigluGroupGradTilingData* tilingData_ = nullptr;
    int64_t hiddenSize_ = 0;
    int64_t doubleHiddenSize_ = 0;
    int64_t splitHiddenMode_ = 0;
    int64_t hiddenChunkSize_ = 0;
    int64_t chunksPerRow_ = 0;
    uint32_t chunksPerRowReciprocal_ = 0;
    int64_t usedCoreNum_ = 1;
    float clampLimit_ = 0.0f;
    int64_t blockRowOffset_ = 0;
    int64_t blockRowCount_ = 0;
    int64_t rowsPerTile_ = 0;
};

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__aicore__ inline void SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN, HAS_GROUP_INDEX>::Init(
    GM_ADDR gradY, GM_ADDR input, GM_ADDR weight, GM_ADDR yOrigin, GM_ADDR groupIndex, GM_ADDR gradX,
    GM_ADDR gradWeight, GM_ADDR workspace, const SwigluGroupGradTilingData* tilingData)
{
    (void)workspace;
    tilingData_ = tilingData;
    hiddenSize_ = tilingData->hiddenSize;
    doubleHiddenSize_ = hiddenSize_ * 2;
    clampLimit_ = tilingData->clampLimit;
    splitHiddenMode_ = tilingData->splitHiddenMode;
    hiddenChunkSize_ = tilingData->hiddenChunkSize;
    chunksPerRow_ = tilingData->chunksPerRow;
    chunksPerRowReciprocal_ = MakeTaskReciprocal(chunksPerRow_);
    if (tilingData->totalRows == 0 || tilingData->rowsPerTile == 0) {
        blockRowOffset_ = 0;
        blockRowCount_ = 0;
        return;
    }
    usedCoreNum_ = tilingData->launchedCoreNum;
    if (usedCoreNum_ <= 0) {
        usedCoreNum_ = 1;
    }
    int64_t blockIndex = GetBlockIdx();
    if (splitHiddenMode_ == 0) {
        int64_t normalRows = tilingData->totalRows / usedCoreNum_;
        int64_t tailCoreNum = tilingData->totalRows % usedCoreNum_;
        blockRowCount_ = normalRows + (blockIndex < tailCoreNum ? 1 : 0);
        blockRowOffset_ = blockIndex * normalRows + (blockIndex < tailCoreNum ? blockIndex : tailCoreNum);
    } else {
        blockRowOffset_ = 0;
        blockRowCount_ = tilingData->totalRows;
    }
    rowsPerTile_ = tilingData->rowsPerTile;
    gradYGlobal_.SetGlobalBuffer((__gm__ DataType*)gradY);
    inputGlobal_.SetGlobalBuffer((__gm__ DataType*)input);
    gradXGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ DataType*>(gradX));
    gradWeightScratchGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gradX));
    if constexpr (HAS_WEIGHT && HAS_Y_ORIGIN) {
        yOriginGlobal_.SetGlobalBuffer((__gm__ DataType*)yOrigin);
    }
    if constexpr (HAS_WEIGHT) {
        weightGlobal_.SetGlobalBuffer((__gm__ float*)weight);
        gradWeightGlobal_.SetGlobalBuffer((__gm__ float*)gradWeight);
    }
    if constexpr (HAS_GROUP_INDEX) {
        groupIndexGlobal_.SetGlobalBuffer((__gm__ int64_t*)groupIndex);
    }
    const int64_t elements = rowsPerTile_ * hiddenChunkSize_;
    const int64_t planeBytes = elements * sizeof(DataType);
    const int64_t scalarBytes = AlignUp(rowsPerTile_ * FP32_ELEMENT_BYTES, DATA_COPY_ALIGNMENT_BYTES);
    // The fixed-tree scratch protocol requires a single slot.
    const int32_t depth = splitHiddenMode_ == SIMD_ULTRAWIDE_SPLIT_MODE ? 1 : 2;
    pipe_.InitBuffer(gradYQueue_, depth, planeBytes);
    pipe_.InitBuffer(inputQueue_, depth, 2 * planeBytes);
    pipe_.InitBuffer(gradXQueue_, depth, 2 * planeBytes);
    if constexpr (HAS_WEIGHT && HAS_Y_ORIGIN) {
        pipe_.InitBuffer(yOriginQueue_, depth, planeBytes);
    }
    if constexpr (HAS_WEIGHT) {
        pipe_.InitBuffer(weightQueue_, depth, scalarBytes);
        if (splitHiddenMode_ == 0) {
            pipe_.InitBuffer(gradWeightQueue_, 2, scalarBytes);
        }
        if (chunksPerRow_ > 1 || splitHiddenMode_ != 0) {
            const int64_t partialBytes = splitHiddenMode_ == SIMD_ULTRAWIDE_SPLIT_MODE ?
                                             ULTRA_WIDE_MERGE_PARTIAL_BYTES :
                                             AlignUp(chunksPerRow_ * FP32_ELEMENT_BYTES, DATA_COPY_ALIGNMENT_BYTES);
            pipe_.InitBuffer(gradWeightPartialBuffer_, partialBytes);
        }
    }
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__aicore__ inline int64_t
SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN, HAS_GROUP_INDEX>::ComputeValidRowCount()
{
    int64_t validRowCount = tilingData_->totalRows;
    if constexpr (HAS_GROUP_INDEX) {
        validRowCount = 0;
        for (int64_t groupIndex = 0; groupIndex < tilingData_->groupIndexG; groupIndex++) {
            int64_t groupRowCount = groupIndexGlobal_.GetValue(groupIndex);
            validRowCount += groupRowCount;
        }
        if (validRowCount > tilingData_->totalRows) {
            validRowCount = tilingData_->totalRows;
        }
        if (validRowCount < 0) {
            validRowCount = 0;
        }
    }
    return validRowCount;
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__aicore__ inline void SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN, HAS_GROUP_INDEX>::CopyTileIn(
    int64_t rowCount, int64_t globalRowOffset, int64_t chunkOffset, int64_t count)
{
    const uint32_t bytes = static_cast<uint32_t>(count * sizeof(DataType));
    const uint32_t rounded = AlignUp(bytes, DATA_COPY_ALIGNMENT_BYTES);
    const uint32_t gap = static_cast<uint32_t>((hiddenChunkSize_ * sizeof(DataType) - rounded) /
                                               DATA_COPY_ALIGNMENT_BYTES);
    const bool fullRow = count == hiddenSize_;
    const bool contiguous = fullRow && hiddenChunkSize_ == hiddenSize_;
    DataType zero{};
    DataCopyPadExtParams<DataType> pad = {true, 0, static_cast<uint8_t>((rounded - bytes) / sizeof(DataType)), zero};
    DataCopyPadExtParams<DataType> noPad = {false, 0, 0, zero};
    LocalTensor<DataType> dy = gradYQueue_.AllocTensor<DataType>();
    LocalTensor<DataType> x = inputQueue_.AllocTensor<DataType>();
    if (contiguous) {
        DataCopyExtParams dyParams = {1, static_cast<uint32_t>(rowCount * bytes), 0, 0, 0};
        DataCopyExtParams xParams = {1, static_cast<uint32_t>(2 * rowCount * bytes), 0, 0, 0};
        DataCopyPad(dy, gradYGlobal_[globalRowOffset * hiddenSize_], dyParams, noPad);
        DataCopyPad(x, inputGlobal_[globalRowOffset * doubleHiddenSize_], xParams, noPad);
    } else if (fullRow) {
        DataCopyExtParams dyParams = {static_cast<uint16_t>(rowCount), bytes, 0, gap, 0};
        DataCopyExtParams xParams = {static_cast<uint16_t>(2 * rowCount), bytes, 0, gap, 0};
        DataCopyPad(dy, gradYGlobal_[globalRowOffset * hiddenSize_], dyParams, pad);
        DataCopyPad(x, inputGlobal_[globalRowOffset * doubleHiddenSize_], xParams, pad);
    } else {
        // Split tiles own one row; gate and up have distinct GM offsets.
        DataCopyExtParams params = {1, bytes, 0, 0, 0};
        DataCopyPad(dy, gradYGlobal_[globalRowOffset * hiddenSize_ + chunkOffset], params, pad);
        DataCopyPad(x, inputGlobal_[globalRowOffset * doubleHiddenSize_ + chunkOffset], params, pad);
        DataCopyPad(x[hiddenChunkSize_], inputGlobal_[globalRowOffset * doubleHiddenSize_ + hiddenSize_ + chunkOffset],
                    params, pad);
    }
    gradYQueue_.EnQue(dy);
    inputQueue_.EnQue(x);

    if constexpr (HAS_WEIGHT && HAS_Y_ORIGIN) {
        LocalTensor<DataType> y = yOriginQueue_.AllocTensor<DataType>();
        if (contiguous) {
            DataCopyExtParams params = {1, static_cast<uint32_t>(rowCount * bytes), 0, 0, 0};
            DataCopyPad(y, yOriginGlobal_[globalRowOffset * hiddenSize_], params, noPad);
        } else {
            DataCopyExtParams params = {static_cast<uint16_t>(rowCount), bytes, 0, gap, 0};
            DataCopyPad(y, yOriginGlobal_[globalRowOffset * hiddenSize_ + chunkOffset], params, pad);
        }
        yOriginQueue_.EnQue(y);
    }
    if constexpr (HAS_WEIGHT) {
        const uint32_t weightBytes = static_cast<uint32_t>(rowCount * FP32_ELEMENT_BYTES);
        const uint32_t roundedWeightBytes = AlignUp(weightBytes, DATA_COPY_ALIGNMENT_BYTES);
        DataCopyExtParams params = {1, weightBytes, 0, 0, 0};
        DataCopyPadExtParams<float> weightPad = {
            true, 0, static_cast<uint8_t>((roundedWeightBytes - weightBytes) / FP32_ELEMENT_BYTES), 0.0f};
        LocalTensor<float> w = weightQueue_.AllocTensor<float>();
        DataCopyPad(w, weightGlobal_[globalRowOffset], params, weightPad);
        weightQueue_.EnQue(w);
    }
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__simd_callee__ inline void
SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN, HAS_GROUP_INDEX>::LoadAsFp32(RegTensor<float>& dst,
                                                                                                __ubuf__ DataType* src,
                                                                                                MaskReg& mask)
{
    if constexpr (IsSameType<DataType, float>::value) {
        (void)mask;
        LoadAlign(dst, src);
    } else {
        RegTensor<DataType> packed;
        LoadAlign<DataType, LoadDist::DIST_UNPACK_B16>(packed, src);
        Cast<float, DataType, CAST_TRAIT_B16_TO_B32>(dst, packed, mask);
    }
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__simd_callee__ inline void
SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN, HAS_GROUP_INDEX>::ClampClip(RegTensor<float>& gate,
                                                                                               RegTensor<float>& up,
                                                                                               float clampLimit,
                                                                                               MaskReg& activeMask)
{
    Mins(gate, gate, clampLimit, activeMask);
    Mins(up, up, clampLimit, activeMask);
    Maxs(up, up, float(-clampLimit), activeMask);
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__simd_callee__ inline void
SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN, HAS_GROUP_INDEX>::Sigmoid(RegTensor<float>& sigmoid,
                                                                                             RegTensor<float>& gate,
                                                                                             RegTensor<float>& ones,
                                                                                             RegTensor<float>& zeros,
                                                                                             MaskReg& activeMask)
{
    RegTensor<float> expNegativeGate;
    RegTensor<float> onePlusExp;
    // sigmoid = 1 / (1 + exp(-gate)).
    ExpSub(expNegativeGate, zeros, gate, activeMask);
    Adds(onePlusExp, expNegativeGate, float(1.0), activeMask);
    Div(sigmoid, ones, onePlusExp, activeMask);
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__simd_callee__ inline void SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN, HAS_GROUP_INDEX>::Silu(
    RegTensor<float>& gate, RegTensor<float>& sigmoid, RegTensor<float>& zeros, MaskReg& activeMask)
{
    MaskReg negInfMask;
    RegTensor<float> rawSilu;
    CompareScalar<float, CMPMODE::EQ>(negInfMask, gate, -__builtin_inff(), activeMask);
    Mul(rawSilu, gate, sigmoid, activeMask);
    Select<float>(gate, zeros, rawSilu, negInfMask);
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__aicore__ inline int64_t SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN,
                                              HAS_GROUP_INDEX>::ComputeChunkElementCount(int64_t chunkOffset) const
{
    int64_t remaining = hiddenSize_ - chunkOffset;
    return (remaining > hiddenChunkSize_) ? hiddenChunkSize_ : remaining;
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__aicore__ inline uint32_t
SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN, HAS_GROUP_INDEX>::MakeTaskReciprocal(int64_t divisor)
{
    return (divisor > 1) ?
               static_cast<uint32_t>((uint64_t{1} << RECIPROCAL_SHIFT_BITS) / static_cast<uint64_t>(divisor)) :
               0;
}

// Reciprocal division with exact correction for nonnegative 32-bit task indices.
template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__aicore__ inline int64_t SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN,
                                              HAS_GROUP_INDEX>::ExactTaskDivide(int64_t numerator, int64_t divisor,
                                                                                uint32_t reciprocal)
{
    if (divisor == 1) {
        return numerator;
    }
    if (static_cast<uint64_t>(numerator) > RECIPROCAL_MAX_NUMERATOR || reciprocal == 0) {
        return numerator / divisor;
    }
    const uint64_t quotient = (static_cast<uint64_t>(numerator) * reciprocal) >> RECIPROCAL_SHIFT_BITS;
    const uint64_t remainder = static_cast<uint64_t>(numerator) - quotient * static_cast<uint64_t>(divisor);
    return static_cast<int64_t>(quotient + (remainder >= static_cast<uint64_t>(divisor)));
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__aicore__ inline int64_t SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN,
                                              HAS_GROUP_INDEX>::GetScratchFloatOffset(int64_t rowIndex) const
{
    return rowIndex * doubleHiddenSize_ * static_cast<int64_t>(sizeof(DataType)) / FP32_ELEMENT_BYTES;
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__simd_callee__ inline void SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN,
                                                HAS_GROUP_INDEX>::ReduceWeightInplace(__ubuf__ float* dataAddr,
                                                                                      uint32_t count,
                                                                                      RegTensor<float>& reduced)
{
    // Compact each VL sum into the consumed prefix, then reduce the next level.
    // The caller supplies 32-byte aligned, block-padded storage and a positive count.
    for (uint32_t levelCount = count; levelCount > 1U;
         levelCount = (levelCount + FP32_VECTOR_LENGTH - 1U) / FP32_VECTOR_LENGTH) {
        __ubuf__ float* output = dataAddr;
        UnalignRegForStore storeReg;
        RegTensor<float> values;
        const uint32_t repeats = (levelCount + FP32_VECTOR_LENGTH - 1U) / FP32_VECTOR_LENGTH;
        for (uint32_t repeat = 0; repeat < repeats; ++repeat) {
            const uint32_t offset = repeat * FP32_VECTOR_LENGTH;
            uint32_t validCount = levelCount - offset;
            uint32_t loadCount = (validCount + FP32_BLOCK_ELEMENTS - 1U) & ~(FP32_BLOCK_ELEMENTS - 1U);
            MaskReg loadMask = UpdateMask<float>(loadCount);
            MaskReg activeMask = UpdateMask<float>(validCount);
            LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(values, dataAddr + offset, 1, loadMask);
            Reg::ReduceSum(reduced, values, activeMask);
            // Write only one FP32 value per VL; never overwrite unread input.
            Reg::LocalMemBar<Reg::MemType::VEC_LOAD, Reg::MemType::VEC_STORE>();
            Reg::StoreUnAlign(output, reduced, storeReg, 1);
        }
        Reg::StoreUnAlignPost(output, storeReg, 0);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }
    LoadAlign<float, LoadDist::DIST_BRC_B32>(reduced, dataAddr);
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
template <bool VALID, bool HAS_TAIL>
__simd_vf__ inline void SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN,
                                            HAS_GROUP_INDEX>::ReduceWeightVfImpl(__ubuf__ float* dataAddr,
                                                                                 uint32_t count)
{
    MaskReg fullMask = CreateMask<float, MaskPattern::ALL>();
    MaskReg oneMask = CreateMask<float, MaskPattern::VL1>();
    RegTensor<float> reduced;
    if constexpr (VALID) {
        ReduceWeightInplace(dataAddr, count, reduced);
    } else {
        Duplicate(reduced, 0.0f, fullMask);
    }
    StoreAlign(dataAddr, reduced, oneMask);
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__aicore__ inline void SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN,
                                           HAS_GROUP_INDEX>::ReduceWeightVf(__ubuf__ float* dataAddr, uint32_t count,
                                                                            bool valid)
{
    if (valid && count != 0U) {
        if ((count % FP32_VECTOR_LENGTH) != 0U) {
            ReduceWeightVfImpl<true, true>(dataAddr, count);
        } else {
            ReduceWeightVfImpl<true, false>(dataAddr, count);
        }
    } else {
        ReduceWeightVfImpl<false, false>(dataAddr, count);
    }
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__simd_callee__ inline void
SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN, HAS_GROUP_INDEX>::PackWeightBlock(
    __ubuf__ float* input, __ubuf__ float* output, uint32_t count, uint32_t rowStride, MaskReg& fullMask)
{
    RegTensor<float> packed, value, selected, zero;
    Duplicate(zero, 0.0f, fullMask);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(packed, input + (count - 1U) * rowStride);
    for (uint32_t i = count - 1U; i > 0U; --i) {
        uint32_t prefix = i;
        MaskReg mask = UpdateMask<float>(prefix);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(value, input + (i - 1U) * rowStride);
        Select<float>(selected, value, packed, mask);
        Select<float>(packed, selected, zero, fullMask);
    }
    uint32_t storeCount = count;
    MaskReg storeMask = UpdateMask<float>(storeCount);
    StoreAlign(output, packed, storeMask);
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
template <bool HAS_TAIL>
__simd_vf__ inline void SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN,
                                            HAS_GROUP_INDEX>::PackWeightRowsVfImpl(__ubuf__ float* inputBase,
                                                                                   __ubuf__ float* output,
                                                                                   uint32_t rows, uint32_t rowStride)
{
    MaskReg fullMask = CreateMask<float, MaskPattern::ALL>();
    const uint32_t fullRows = rows / FP32_BLOCK_ELEMENTS * FP32_BLOCK_ELEMENTS;
    for (uint32_t base = 0; base < fullRows; base += FP32_BLOCK_ELEMENTS) {
        PackWeightBlock(inputBase + base * rowStride, output + base, FP32_BLOCK_ELEMENTS, rowStride, fullMask);
    }
    if constexpr (HAS_TAIL) {
        PackWeightBlock(inputBase + fullRows * rowStride, output + fullRows, rows - fullRows, rowStride, fullMask);
    }
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__aicore__ inline void SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN,
                                           HAS_GROUP_INDEX>::PackWeightRowsVf(__ubuf__ float* inputBase,
                                                                              __ubuf__ float* output, uint32_t rows,
                                                                              uint32_t rowStride)
{
    if (rows % FP32_BLOCK_ELEMENTS == 0U) {
        PackWeightRowsVfImpl<false>(inputBase, output, rows, rowStride);
    } else {
        PackWeightRowsVfImpl<true>(inputBase, output, rows, rowStride);
    }
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
template <bool FIRST_SLOT>
__simd_vf__ inline void SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN,
                                            HAS_GROUP_INDEX>::StoreWeightPartialVfImpl(__ubuf__ float* source,
                                                                                       __ubuf__ float* block,
                                                                                       uint32_t slot)
{
    MaskReg fullMask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> zero, value, next;
    Duplicate(zero, 0.0f, fullMask);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(value, source);
    uint32_t blockCount = FP32_BLOCK_ELEMENTS;
    MaskReg blockMask = UpdateMask<float>(blockCount);
    if constexpr (FIRST_SLOT) {
        MaskReg oneMask = CreateMask<float, MaskPattern::VL1>();
        Select<float>(next, value, zero, oneMask);
        StoreAlign(block, next, blockMask);
    } else {
        uint32_t prefixCount = slot + 1U;
        MaskReg prefixMask = UpdateMask<float>(prefixCount);
        Select<float>(next, value, zero, prefixMask);
        uint32_t previousCount = slot;
        MaskReg previousMask = UpdateMask<float>(previousCount);
        RegTensor<float> previous, result;
        LoadAlign<float, DataCopyMode::DATA_BLOCK_COPY>(previous, block, 1, blockMask);
        Select<float>(result, previous, next, previousMask);
        StoreAlign(block, result, blockMask);
    }
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__aicore__ inline void SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN,
                                           HAS_GROUP_INDEX>::StoreWeightPartialVf(__ubuf__ float* source,
                                                                                  __ubuf__ float* partials,
                                                                                  uint32_t index)
{
    const uint32_t slot = index % FP32_BLOCK_ELEMENTS;
    __ubuf__ float* block = partials + index - slot;
    // Initialize each aligned block before any read-modify-write.
    if (slot == 0U) {
        StoreWeightPartialVfImpl<true>(source, block, slot);
    } else {
        StoreWeightPartialVfImpl<false>(source, block, slot);
    }
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
template <bool FIRST_SEGMENT>
__simd_vf__ inline void SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN,
                                            HAS_GROUP_INDEX>::StoreWeightSegmentVf(__ubuf__ float* segmentSum,
                                                                                   __ubuf__ float* partials)
{
    MaskReg oneMask = CreateMask<float, MaskPattern::VL1>();
    RegTensor<float> seg;
    LoadAlign<float, LoadDist::DIST_BRC_B32>(seg, segmentSum);
    if constexpr (FIRST_SEGMENT) {
        StoreAlign(partials + FP32_BLOCK_ELEMENTS, seg, oneMask);
    } else {
        RegTensor<float> total;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(total, partials + FP32_BLOCK_ELEMENTS);
        Add(total, total, seg, oneMask);
        StoreAlign(partials + FP32_BLOCK_ELEMENTS, total, oneMask);
    }
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__simd_vf__ inline void SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN,
                                            HAS_GROUP_INDEX>::FoldWeightAccumulatorVf(__ubuf__ float* partials)
{
    MaskReg oneMask = CreateMask<float, MaskPattern::VL1>();
    RegTensor<float> total;
    LoadAlign<float, LoadDist::DIST_BRC_B32>(total, partials + FP32_BLOCK_ELEMENTS);
    StoreAlign(partials, total, oneMask);
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__aicore__ inline void SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN,
                                           HAS_GROUP_INDEX>::DequeMergeSegment(LocalTensor<float>& mergeLocal,
                                                                               int64_t scratchFloatOffset,
                                                                               int64_t segmentCount)
{
    DataCopyPadExtParams<float> noPadParams = {false, 0, 0, 0.0f};
    DataCopyExtParams segmentCopyParams = {1, static_cast<uint32_t>(segmentCount * FP32_ELEMENT_BYTES), 0, 0, 0};
    mergeLocal = inputQueue_.AllocTensor<float>();
    DataCopyPad(mergeLocal, gradWeightScratchGlobal_[scratchFloatOffset], segmentCopyParams, noPadParams);
    inputQueue_.EnQue(mergeLocal);
    mergeLocal = inputQueue_.DeQue<float>();
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
template <bool COMPUTE_GRAD_WEIGHT, bool HAS_TAIL>
__simd_vf__ inline void
SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN, HAS_GROUP_INDEX>::ProcessRowVfImpl(
    __ubuf__ DataType* gradYAddress, __ubuf__ DataType* gateAddress, __ubuf__ DataType* upAddress,
    __ubuf__ float* weightAddress, __ubuf__ DataType* gradGateAddress, __ubuf__ DataType* gradUpAddress,
    __ubuf__ float* gradWeightProductAddress, __ubuf__ DataType* yOriginAddress, float clampLimit, float rowMaskValue,
    uint32_t elementCount)
{
    MaskReg fullMask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> ones, zeros;
    Duplicate(ones, 1.0f, fullMask);
    Duplicate(zeros, 0.0f, fullMask);
    MaskReg oneMask = CreateMask<float, MaskPattern::VL1>();
    ComputeRow<COMPUTE_GRAD_WEIGHT, HAS_TAIL, true>(
        gradYAddress, gateAddress, upAddress, weightAddress, gradGateAddress, gradUpAddress, gradWeightProductAddress,
        yOriginAddress, clampLimit, rowMaskValue, elementCount, fullMask, oneMask, ones, zeros);
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
template <bool COMPUTE_GRAD_WEIGHT>
__aicore__ inline void
SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN, HAS_GROUP_INDEX>::ProcessRowVf(
    __ubuf__ DataType* gradYAddress, __ubuf__ DataType* gateAddress, __ubuf__ DataType* upAddress,
    __ubuf__ float* weightAddress, __ubuf__ DataType* gradGateAddress, __ubuf__ DataType* gradUpAddress,
    __ubuf__ float* gradWeightProductAddress, __ubuf__ DataType* yOriginAddress, float clampLimit, float rowMaskValue,
    uint32_t elementCount)
{
    if (elementCount % FP32_VECTOR_LENGTH == 0U) {
        ProcessRowVfImpl<COMPUTE_GRAD_WEIGHT, false>(gradYAddress, gateAddress, upAddress, weightAddress,
                                                     gradGateAddress, gradUpAddress, gradWeightProductAddress,
                                                     yOriginAddress, clampLimit, rowMaskValue, elementCount);
    } else {
        ProcessRowVfImpl<COMPUTE_GRAD_WEIGHT, true>(gradYAddress, gateAddress, upAddress, weightAddress,
                                                    gradGateAddress, gradUpAddress, gradWeightProductAddress,
                                                    yOriginAddress, clampLimit, rowMaskValue, elementCount);
    }
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
template <bool WRITE_GRAD_WEIGHT, bool HAS_TAIL, bool VALID_ROW>
__simd_callee__ inline void
SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN, HAS_GROUP_INDEX>::ComputeRow(
    __ubuf__ DataType* gradYAddress, __ubuf__ DataType* gateAddress, __ubuf__ DataType* upAddress,
    __ubuf__ float* weightAddress, __ubuf__ DataType* gradGateAddress, __ubuf__ DataType* gradUpAddress,
    __ubuf__ float* gradWeightProductAddress, __ubuf__ DataType* yOriginAddress, float clampLimit, float rowMaskValue,
    uint32_t elementCount, MaskReg& fullMask, MaskReg& oneMask, RegTensor<float>& ones, RegTensor<float>& zeros)
{
    RegTensor<float> weight;
    __ubuf__ float* weightPartials = reinterpret_cast<__ubuf__ float*>(gateAddress);
    __ubuf__ float* partialWrite = weightPartials;
    UnalignRegForStore partialStore;
    if constexpr (HAS_WEIGHT) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(weight, weightAddress);
    }

    const uint32_t repeatCount = (elementCount + FP32_VECTOR_LENGTH - 1) / FP32_VECTOR_LENGTH;
    for (uint32_t repeat = 0; repeat < repeatCount; ++repeat) {
        const uint32_t offset = repeat * FP32_VECTOR_LENGTH;
        MaskReg activeMask = fullMask;
        if constexpr (HAS_TAIL) {
            uint32_t remaining = elementCount - offset;
            activeMask = UpdateMask<float>(remaining);
        }

        RegTensor<float> gradY, gate, up, sigmoid, gradGate, gradUp, gradWeightProduct;
        RegTensor<float> gateClampMask, upClampMask;
        LoadAsFp32(gradY, gradYAddress + offset, activeMask);
        LoadAsFp32(gate, gateAddress + offset, activeMask);
        LoadAsFp32(up, upAddress + offset, activeMask);

        if constexpr (WRITE_GRAD_WEIGHT && VALID_ROW && HAS_Y_ORIGIN) {
            RegTensor<float> yOrigin;
            LoadAsFp32(yOrigin, yOriginAddress + offset, activeMask);
            Mul(gradWeightProduct, gradY, yOrigin, activeMask);
        }
        if constexpr (HAS_CLAMP) {
            MaskReg gateInRange, upInRange;
            RegTensor<float> absUp;
            CompareScalar<float, CMPMODE::LT>(gateInRange, gate, clampLimit, activeMask);
            AscendC::Reg::Abs(absUp, up, activeMask);
            CompareScalar<float, CMPMODE::LT>(upInRange, absUp, clampLimit, activeMask);
            Select<float>(gateClampMask, ones, zeros, gateInRange);
            Select<float>(upClampMask, ones, zeros, upInRange);
            ClampClip(gate, up, clampLimit, activeMask);
        }

        Sigmoid(sigmoid, gate, ones, zeros, activeMask);
        Silu(gate, sigmoid, zeros, activeMask);
        Mul(gradUp, gradY, gate, activeMask);

        if constexpr (WRITE_GRAD_WEIGHT && VALID_ROW) {
            if constexpr (!HAS_Y_ORIGIN) {
                Mul(gradWeightProduct, gradUp, up, activeMask);
            }
            RegTensor<float> vlSum;
            Reg::ReduceSum(vlSum, gradWeightProduct, activeMask);
            // Gate VL has been loaded. Compact into its consumed prefix.
            Reg::LocalMemBar<Reg::MemType::VEC_LOAD, Reg::MemType::VEC_STORE>();
            Reg::StoreUnAlign(partialWrite, vlSum, partialStore, 1);
        }

        // SiLU derivative: sigmoid + silu * (1 - sigmoid); preserve the +Inf guard.
        MaskReg posInfMask;
        RegTensor<float> siluPrime, oneMinusSigmoid, rawSiluPrime;
        CompareScalar<float, CMPMODE::EQ>(posInfMask, gate, __builtin_inff(), activeMask);
        Sub(oneMinusSigmoid, ones, sigmoid, activeMask);
        Mul(rawSiluPrime, gate, oneMinusSigmoid, activeMask);
        Add(rawSiluPrime, sigmoid, rawSiluPrime, activeMask);
        Select<float>(siluPrime, ones, rawSiluPrime, posInfMask);
        Mul(gradGate, gradY, siluPrime, activeMask);
        Mul(gradGate, gradGate, up, activeMask);

        if constexpr (HAS_WEIGHT) {
            Mul(gradGate, gradGate, weight, activeMask);
            Mul(gradUp, gradUp, weight, activeMask);
        }
        if constexpr (HAS_CLAMP) {
            Mul(gradGate, gradGate, gateClampMask, activeMask);
            Mul(gradUp, gradUp, upClampMask, activeMask);
        }
        if constexpr (HAS_GROUP_INDEX) {
            Muls(gradGate, gradGate, rowMaskValue, activeMask);
            Muls(gradUp, gradUp, rowMaskValue, activeMask);
        }

        if constexpr (IsSameType<DataType, float>::value) {
            StoreAlign(gradGateAddress + offset, gradGate, activeMask);
            StoreAlign(gradUpAddress + offset, gradUp, activeMask);
        } else {
            RegTensor<DataType> output;
            Cast<DataType, float, CAST_TRAIT_B32_TO_B16>(output, gradGate, activeMask);
            DataCopy<DataType, StoreDist::DIST_PACK_B32>(gradGateAddress + offset, output, activeMask);
            Cast<DataType, float, CAST_TRAIT_B32_TO_B16>(output, gradUp, activeMask);
            DataCopy<DataType, StoreDist::DIST_PACK_B32>(gradUpAddress + offset, output, activeMask);
        }
    }

    if constexpr (WRITE_GRAD_WEIGHT) {
        RegTensor<float> reduced;
        if constexpr (VALID_ROW) {
            Reg::StoreUnAlignPost(partialWrite, partialStore, 0);
            Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
            ReduceWeightInplace(weightPartials, repeatCount, reduced);
        } else {
            Duplicate(reduced, 0.0f, fullMask);
        }
        StoreAlign(gradWeightProductAddress, reduced, oneMask);
    }
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
template <bool HAS_TAIL, bool VALID_ROW>
__simd_vf__ inline void
SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN, HAS_GROUP_INDEX>::ProcessOptionalTileVf(
    __ubuf__ DataType* gradYBase, __ubuf__ DataType* inputBase, __ubuf__ DataType* gradXBase,
    __ubuf__ float* weightBase, __ubuf__ DataType* yOriginBase, uint32_t rows, uint32_t hidden, uint32_t rowStride,
    float clampLimit)
{
    MaskReg fullMask = CreateMask<float, MaskPattern::ALL>();
    MaskReg oneMask = fullMask;
    if constexpr (HAS_WEIGHT) {
        oneMask = CreateMask<float, MaskPattern::VL1>();
    }
    RegTensor<float> ones, zeros;
    Duplicate(ones, 1.0f, fullMask);
    Duplicate(zeros, 0.0f, fullMask);
    constexpr float rowMaskValue = static_cast<float>(VALID_ROW);
    for (uint32_t row = 0; row < rows; ++row) {
        __ubuf__ DataType* gate = inputBase + row * 2 * rowStride;
        __ubuf__ DataType* dx = gradXBase + row * 2 * rowStride;
        __ubuf__ DataType* yOrigin = nullptr;
        __ubuf__ float* weight = nullptr;
        if constexpr (HAS_WEIGHT) {
            weight = weightBase + row;
            if constexpr (HAS_Y_ORIGIN) {
                yOrigin = yOriginBase + row * rowStride;
            }
        }
        // Reuse the consumed gate row for the aligned FP32 partial.
        ComputeRow<HAS_WEIGHT, HAS_TAIL, VALID_ROW>(gradYBase + row * rowStride, gate, gate + rowStride, weight, dx,
                                                    dx + rowStride, (__ubuf__ float*)gate, yOrigin, clampLimit,
                                                    rowMaskValue, hidden, fullMask, oneMask, ones, zeros);
    }
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
template <bool VALID_ROW>
__aicore__ inline void
SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN, HAS_GROUP_INDEX>::DispatchOptionalTile(
    __ubuf__ DataType* gradYBase, __ubuf__ DataType* inputBase, __ubuf__ DataType* gradXBase,
    __ubuf__ float* weightBase, __ubuf__ DataType* yOriginBase, uint32_t rows, uint32_t hidden, uint32_t rowStride)
{
    if (hidden % FP32_VECTOR_LENGTH == 0U) {
        ProcessOptionalTileVf<false, VALID_ROW>(gradYBase, inputBase, gradXBase, weightBase, yOriginBase, rows, hidden,
                                                rowStride, clampLimit_);
    } else {
        ProcessOptionalTileVf<true, VALID_ROW>(gradYBase, inputBase, gradXBase, weightBase, yOriginBase, rows, hidden,
                                               rowStride, clampLimit_);
    }
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__aicore__ inline void
SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN, HAS_GROUP_INDEX>::ProcessOptionalRows(
    __ubuf__ DataType* gradYAddress, __ubuf__ DataType* inputAddress, __ubuf__ DataType* gradXAddress,
    __ubuf__ float* weightAddress, __ubuf__ DataType* yOriginAddress, __ubuf__ float* gradWeightAddress,
    int64_t currentTileRows, int64_t globalRowOffset, int64_t validRowCount, uint32_t hiddenSizeU32)
{
    const uint32_t rows = static_cast<uint32_t>(currentTileRows);
    const uint32_t stride = static_cast<uint32_t>(hiddenChunkSize_);
    if constexpr (HAS_GROUP_INDEX) {
        const int64_t remaining = validRowCount - globalRowOffset;
        const uint32_t validRows = remaining <= 0 ?
                                       0U :
                                       (remaining < currentTileRows ? static_cast<uint32_t>(remaining) : rows);
        if (validRows > 0U) {
            DispatchOptionalTile<true>(gradYAddress, inputAddress, gradXAddress, weightAddress, yOriginAddress,
                                       validRows, hiddenSizeU32, stride);
        }
        if (validRows < rows) {
            __ubuf__ float* invalidWeight = nullptr;
            __ubuf__ DataType* invalidYOrigin = nullptr;
            if constexpr (HAS_WEIGHT) {
                invalidWeight = weightAddress + validRows;
                if constexpr (HAS_Y_ORIGIN) {
                    invalidYOrigin = yOriginAddress + validRows * stride;
                }
            }
            DispatchOptionalTile<false>(gradYAddress + validRows * stride, inputAddress + validRows * 2 * stride,
                                        gradXAddress + validRows * 2 * stride, invalidWeight, invalidYOrigin,
                                        rows - validRows, hiddenSizeU32, stride);
        }
    } else {
        DispatchOptionalTile<true>(gradYAddress, inputAddress, gradXAddress, weightAddress, yOriginAddress, rows,
                                   hiddenSizeU32, stride);
    }
    if constexpr (HAS_WEIGHT) {
        PipeBarrier<PIPE_V>();
        if (chunksPerRow_ == 1) {
            Synchronize<HardEvent::MTE3_S>();
            Synchronize<HardEvent::S_V>();
            PackWeightRowsVf((__ubuf__ float*)inputAddress, gradWeightAddress, rows,
                             static_cast<uint32_t>(2 * hiddenChunkSize_ * sizeof(DataType) / sizeof(float)));
            PipeBarrier<PIPE_V>();
            Synchronize<HardEvent::V_MTE3>();
        }
    }
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
template <bool HAS_TAIL>
__simd_vf__ inline void
SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN, HAS_GROUP_INDEX>::ReduceChunkWeightVfImpl(
    __ubuf__ DataType* gradYAddress, __ubuf__ DataType* gateAddress, __ubuf__ DataType* upAddress,
    __ubuf__ DataType* yOriginAddress, __ubuf__ float* resultAddress, float clampLimit, uint32_t elementCount)
{
    MaskReg fullMask = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> ones, zeros, gradY, gate, up, sigmoid, product, reduced;
    __ubuf__ float* weightPartials = reinterpret_cast<__ubuf__ float*>(gradYAddress);
    __ubuf__ float* partialWrite = weightPartials;
    UnalignRegForStore partialStore;
    Duplicate(ones, 1.0f, fullMask);
    Duplicate(zeros, 0.0f, fullMask);
    const uint32_t repeats = (elementCount + FP32_VECTOR_LENGTH - 1) / FP32_VECTOR_LENGTH;
    for (uint32_t i = 0; i < repeats; ++i) {
        const uint32_t offset = i * FP32_VECTOR_LENGTH;
        MaskReg active = fullMask;
        if constexpr (HAS_TAIL) {
            uint32_t remaining = elementCount - offset;
            active = UpdateMask<float>(remaining);
        }
        LoadAsFp32(gradY, gradYAddress + offset, active);
        if constexpr (HAS_Y_ORIGIN) {
            RegTensor<float> y;
            LoadAsFp32(y, yOriginAddress + offset, active);
            Mul(product, gradY, y, active);
        } else {
            LoadAsFp32(gate, gateAddress + offset, active);
            LoadAsFp32(up, upAddress + offset, active);
            if constexpr (HAS_CLAMP) {
                ClampClip(gate, up, clampLimit, active);
            }
            Sigmoid(sigmoid, gate, ones, zeros, active);
            Silu(gate, sigmoid, zeros, active);
            Mul(product, gradY, gate, active);
            Mul(product, product, up, active);
        }
        Reg::ReduceSum(reduced, product, active);
        Reg::LocalMemBar<Reg::MemType::VEC_LOAD, Reg::MemType::VEC_STORE>();
        Reg::StoreUnAlign(partialWrite, reduced, partialStore, 1);
    }
    Reg::StoreUnAlignPost(partialWrite, partialStore, 0);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    ReduceWeightInplace(weightPartials, repeats, reduced);
    MaskReg oneMask = CreateMask<float, MaskPattern::VL1>();
    StoreAlign(resultAddress, reduced, oneMask);
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__aicore__ inline void
SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN, HAS_GROUP_INDEX>::ReduceChunkWeightVf(
    __ubuf__ DataType* gradYAddress, __ubuf__ DataType* gateAddress, __ubuf__ DataType* upAddress,
    __ubuf__ DataType* yOriginAddress, __ubuf__ float* resultAddress, float clampLimit, uint32_t elementCount)
{
    if (elementCount % FP32_VECTOR_LENGTH == 0U) {
        ReduceChunkWeightVfImpl<false>(gradYAddress, gateAddress, upAddress, yOriginAddress, resultAddress, clampLimit,
                                       elementCount);
    } else {
        ReduceChunkWeightVfImpl<true>(gradYAddress, gateAddress, upAddress, yOriginAddress, resultAddress, clampLimit,
                                      elementCount);
    }
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__aicore__ inline void SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN, HAS_GROUP_INDEX>::CopyTileOut(
    int64_t rowCount, int64_t globalRowOffset, int64_t chunkOffset, int64_t count)
{
    LocalTensor<DataType> dx = gradXQueue_.DeQue<DataType>();
    const uint32_t bytes = static_cast<uint32_t>(count * sizeof(DataType));
    const uint32_t rounded = AlignUp(bytes, DATA_COPY_ALIGNMENT_BYTES);
    const uint32_t gap = static_cast<uint32_t>((hiddenChunkSize_ * sizeof(DataType) - rounded) /
                                               DATA_COPY_ALIGNMENT_BYTES);
    if (count == hiddenSize_) {
        if (hiddenChunkSize_ == hiddenSize_) {
            DataCopyExtParams p = {1, static_cast<uint32_t>(2 * rowCount * bytes), 0, 0, 0};
            DataCopyPad(gradXGlobal_[globalRowOffset * doubleHiddenSize_], dx, p);
        } else {
            DataCopyExtParams p = {static_cast<uint16_t>(2 * rowCount), bytes, gap, 0, 0};
            DataCopyPad(gradXGlobal_[globalRowOffset * doubleHiddenSize_], dx, p);
        }
    } else {
        DataCopyExtParams p = {1, bytes, 0, 0, 0};
        DataCopyPad(gradXGlobal_[globalRowOffset * doubleHiddenSize_ + chunkOffset], dx, p);
        DataCopyPad(gradXGlobal_[globalRowOffset * doubleHiddenSize_ + hiddenSize_ + chunkOffset], dx[hiddenChunkSize_],
                    p);
    }
    gradXQueue_.FreeTensor(dx);
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__aicore__ inline float SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN,
                                            HAS_GROUP_INDEX>::GetRowMaskValue(int64_t rowIndex, int64_t validRowCount)
{
    if constexpr (HAS_GROUP_INDEX) {
        return rowIndex < validRowCount ? 1.0f : 0.0f;
    }
    return 1.0f;
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__aicore__ inline void SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN, HAS_GROUP_INDEX>::Process()
{
    if (blockRowCount_ <= 0) {
        return;
    }
    const int64_t validRowCount = ComputeValidRowCount();
    if (splitHiddenMode_ == 0) {
        ProcessRowTiles(blockRowCount_, validRowCount);
    } else {
        ProcessCrossCoreTiles(blockRowCount_, validRowCount);
    }
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__aicore__ inline void SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN,
                                           HAS_GROUP_INDEX>::ProcessRowTiles(int64_t rowCount, int64_t validRowCount)
{
    if (rowCount <= 0 || rowsPerTile_ <= 0) {
        return;
    }
    int64_t rowOffset = 0;
    int64_t chunkIndex = 0;
    int64_t tileRows = rowCount < rowsPerTile_ ? rowCount : rowsPerTile_;
    int64_t count = ComputeChunkElementCount(0);
    LocalTensor<float> partialLocal;
    __ubuf__ float* partials = nullptr;
    if constexpr (HAS_WEIGHT) {
        if (chunksPerRow_ > 1) {
            partialLocal = gradWeightPartialBuffer_.Get<float>();
            partials = (__ubuf__ float*)partialLocal.GetPhyAddr();
        }
    }
    CopyTileIn(tileRows, blockRowOffset_, 0, count);
    while (rowOffset < rowCount) {
        const int64_t globalRow = blockRowOffset_ + rowOffset;
        const int64_t chunkOffset = chunkIndex * hiddenChunkSize_;
        int64_t nextChunk = chunkIndex + 1;
        int64_t nextRow = rowOffset;
        if (nextChunk == chunksPerRow_) {
            nextChunk = 0;
            nextRow += tileRows;
        }
        int64_t nextRows = rowCount - nextRow;
        if (nextRows > rowsPerTile_) {
            nextRows = rowsPerTile_;
        }
        const int64_t nextOffset = nextChunk * hiddenChunkSize_;
        const int64_t nextCount = ComputeChunkElementCount(nextOffset);
        LocalTensor<DataType> dy = gradYQueue_.DeQue<DataType>();
        LocalTensor<DataType> x = inputQueue_.DeQue<DataType>();
        LocalTensor<DataType> y;
        LocalTensor<float> w, dw;
        __ubuf__ DataType* yAddr = nullptr;
        __ubuf__ float* wAddr = nullptr;
        __ubuf__ float* dwAddr = nullptr;
        if constexpr (HAS_WEIGHT && HAS_Y_ORIGIN) {
            y = yOriginQueue_.DeQue<DataType>();
            yAddr = (__ubuf__ DataType*)y.GetPhyAddr();
        }
        if constexpr (HAS_WEIGHT) {
            w = weightQueue_.DeQue<float>();
            wAddr = (__ubuf__ float*)w.GetPhyAddr();
            if (nextChunk == 0) {
                dw = gradWeightQueue_.AllocTensor<float>();
                dwAddr = (__ubuf__ float*)dw.GetPhyAddr();
            }
        }
        if (nextRows > 0) {
            CopyTileIn(nextRows, blockRowOffset_ + nextRow, nextOffset, nextCount);
        }
        LocalTensor<DataType> dx = gradXQueue_.AllocTensor<DataType>();
        ProcessOptionalRows((__ubuf__ DataType*)dy.GetPhyAddr(), (__ubuf__ DataType*)x.GetPhyAddr(),
                            (__ubuf__ DataType*)dx.GetPhyAddr(), wAddr, yAddr, dwAddr, tileRows, globalRow,
                            validRowCount, static_cast<uint32_t>(count));
        if constexpr (HAS_WEIGHT) {
            if (chunksPerRow_ > 1) {
                // Split tiles have one row; partials are stored in increasing chunk order.
                StoreWeightPartialVf((__ubuf__ float*)x.GetPhyAddr(), partials, static_cast<uint32_t>(chunkIndex));
                PipeBarrier<PIPE_V>();
                if (nextChunk == 0) {
                    ReduceWeightVf(partials, static_cast<uint32_t>(chunksPerRow_),
                                   !HAS_GROUP_INDEX || globalRow < validRowCount);
                    PipeBarrier<PIPE_V>();
                    Synchronize<HardEvent::MTE3_S>();
                    Synchronize<HardEvent::S_V>();
                    PackWeightRowsVf(partials, dwAddr, 1U, 1U);
                    PipeBarrier<PIPE_V>();
                    Synchronize<HardEvent::V_MTE3>();
                }
            }
        }
        PipeBarrier<PIPE_V>();
        gradYQueue_.FreeTensor(dy);
        inputQueue_.FreeTensor(x);
        if constexpr (HAS_WEIGHT && HAS_Y_ORIGIN) {
            yOriginQueue_.FreeTensor(y);
        }
        if constexpr (HAS_WEIGHT) {
            weightQueue_.FreeTensor(w);
        }
        gradXQueue_.EnQue(dx);
        CopyTileOut(tileRows, globalRow, chunkOffset, count);
        if constexpr (HAS_WEIGHT) {
            if (nextChunk == 0) {
                gradWeightQueue_.EnQue(dw);
                LocalTensor<float> out = gradWeightQueue_.DeQue<float>();
                DataCopyExtParams p = {1, static_cast<uint32_t>(tileRows * FP32_ELEMENT_BYTES), 0, 0, 0};
                DataCopyPad(gradWeightGlobal_[globalRow], out, p);
                gradWeightQueue_.FreeTensor(out);
            }
        }
        rowOffset = nextRow;
        chunkIndex = nextChunk;
        tileRows = nextRows;
        count = nextCount;
    }
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__aicore__ inline void SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN,
                                           HAS_GROUP_INDEX>::LocateUltraWideTask(int64_t taskIndex, int64_t& taskOffset,
                                                                                 int64_t& taskElementCount) const
{
    taskOffset = 0;
    taskElementCount = hiddenSize_;
    int64_t nodeTaskCount = chunksPerRow_;
    while (nodeTaskCount > 1) {
        int64_t childTaskCount = nodeTaskCount >> 1;
        int64_t leftElementCount = taskElementCount / 2;
        leftElementCount -= leftElementCount % FP32_BLOCK_ELEMENTS;
        if (taskIndex < childTaskCount) {
            taskElementCount = leftElementCount;
        } else {
            taskIndex -= childTaskCount;
            taskOffset += leftElementCount;
            taskElementCount -= leftElementCount;
        }
        nodeTaskCount = childTaskCount;
    }
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__aicore__ inline int64_t
SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN, HAS_GROUP_INDEX>::GetUltraWideReservedHidden() const
{
    int64_t scratchBytes = chunksPerRow_ * FP32_ELEMENT_BYTES;
    return (scratchBytes + static_cast<int64_t>(sizeof(DataType)) - 1) / static_cast<int64_t>(sizeof(DataType));
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__aicore__ inline void SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN,
                                           HAS_GROUP_INDEX>::ProcessUltraWideFixedTree(int64_t validRowCount)
{
    if constexpr (!(HAS_WEIGHT && HAS_Y_ORIGIN)) {
        return;
    }

    int64_t reservedHidden = GetUltraWideReservedHidden();
    if (reservedHidden > hiddenSize_) {
        reservedHidden = hiddenSize_;
    }
    int64_t totalTasks = tilingData_->totalRows * chunksPerRow_;
    for (int64_t linearTask = GetBlockIdx(); linearTask < totalTasks; linearTask += usedCoreNum_) {
        int64_t rowIndex = ExactTaskDivide(linearTask, chunksPerRow_, chunksPerRowReciprocal_);
        int64_t taskIndex = linearTask - rowIndex * chunksPerRow_;
        int64_t taskOffset = 0;
        int64_t taskElementCount = 0;
        LocateUltraWideTask(taskIndex, taskOffset, taskElementCount);
        ProcessUltraWideTask(rowIndex, taskIndex, taskOffset, taskElementCount, reservedHidden, validRowCount);
    }

    AscendC::SyncAll();

    // One core writes gradWeight to avoid sharing a GM cache line.
    if (GetBlockIdx() == 0) {
        LocalTensor<float> partialLocal = gradWeightPartialBuffer_.Get<float>();
        __ubuf__ float* partialAddress = (__ubuf__ float*)partialLocal.GetPhyAddr();
        DataCopyExtParams gradWeightCopyParams = {1, static_cast<uint32_t>(FP32_ELEMENT_BYTES), 0, 0, 0};
        int64_t mergeSegmentCapacity = (2 * hiddenChunkSize_ * static_cast<int64_t>(sizeof(DataType))) /
                                       FP32_ELEMENT_BYTES;
        for (int64_t rowIndex = 0; rowIndex < tilingData_->totalRows; ++rowIndex) {
            int64_t scratchFloatOffset = GetScratchFloatOffset(rowIndex);
            bool rowValid = !HAS_GROUP_INDEX || rowIndex < validRowCount;
            int64_t firstSegmentCount = (chunksPerRow_ > mergeSegmentCapacity) ? mergeSegmentCapacity : chunksPerRow_;
            LocalTensor<float> firstLocal;
            DequeMergeSegment(firstLocal, scratchFloatOffset, firstSegmentCount);
            __ubuf__ float* firstAddress = (__ubuf__ float*)firstLocal.GetPhyAddr();
            ReduceWeightVf(firstAddress, static_cast<uint32_t>(firstSegmentCount), rowValid);
            PipeBarrier<PIPE_V>();
            StoreWeightSegmentVf<true>(firstAddress, partialAddress);
            PipeBarrier<PIPE_V>();
            inputQueue_.FreeTensor(firstLocal);
            for (int64_t segmentOffset = firstSegmentCount; segmentOffset < chunksPerRow_;
                 segmentOffset += mergeSegmentCapacity) {
                int64_t segmentCount = chunksPerRow_ - segmentOffset;
                segmentCount = (segmentCount > mergeSegmentCapacity) ? mergeSegmentCapacity : segmentCount;
                LocalTensor<float> segmentLocal;
                DequeMergeSegment(segmentLocal, scratchFloatOffset + segmentOffset, segmentCount);
                __ubuf__ float* segmentAddress = (__ubuf__ float*)segmentLocal.GetPhyAddr();
                ReduceWeightVf(segmentAddress, static_cast<uint32_t>(segmentCount), rowValid);
                PipeBarrier<PIPE_V>();
                StoreWeightSegmentVf<false>(segmentAddress, partialAddress);
                PipeBarrier<PIPE_V>();
                inputQueue_.FreeTensor(segmentLocal);
            }
            FoldWeightAccumulatorVf(partialAddress);
            PipeBarrier<PIPE_V>();
            Synchronize<HardEvent::V_MTE3>();
            DataCopyPad(gradWeightGlobal_[rowIndex], partialLocal, gradWeightCopyParams);
            Synchronize<HardEvent::MTE3_MTE2>();
            Synchronize<HardEvent::MTE3_S>();
            Synchronize<HardEvent::S_V>();
        }
    }
    AscendC::SyncAll();

    // Restore the gate prefix after all scratch reads finish.
    ProcessUltraWidePrefix(validRowCount);
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__aicore__ inline void
SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN, HAS_GROUP_INDEX>::ProcessUltraWideTask(
    int64_t rowIndex, int64_t taskIndex, int64_t taskOffset, int64_t taskElementCount, int64_t reservedHidden,
    int64_t validRowCount)
{
    if constexpr (HAS_WEIGHT && HAS_Y_ORIGIN) {
        CopyTileIn(1, rowIndex, taskOffset, taskElementCount);
        LocalTensor<float> w = weightQueue_.DeQue<float>();
        LocalTensor<DataType> dy = gradYQueue_.DeQue<DataType>();
        LocalTensor<DataType> x = inputQueue_.DeQue<DataType>();
        LocalTensor<DataType> y = yOriginQueue_.DeQue<DataType>();
        LocalTensor<DataType> dx = gradXQueue_.AllocTensor<DataType>();
        LocalTensor<float> partial = gradWeightPartialBuffer_.Get<float>();
        __ubuf__ DataType* xAddr = (__ubuf__ DataType*)x.GetPhyAddr();
        __ubuf__ DataType* dxAddr = (__ubuf__ DataType*)dx.GetPhyAddr();
        ProcessRowVf<true>((__ubuf__ DataType*)dy.GetPhyAddr(), xAddr, xAddr + hiddenChunkSize_,
                           (__ubuf__ float*)w.GetPhyAddr(), dxAddr, dxAddr + hiddenChunkSize_,
                           (__ubuf__ float*)partial.GetPhyAddr(), (__ubuf__ DataType*)y.GetPhyAddr(), clampLimit_,
                           GetRowMaskValue(rowIndex, validRowCount), static_cast<uint32_t>(taskElementCount));
        PipeBarrier<PIPE_V>();
        gradYQueue_.FreeTensor(dy);
        inputQueue_.FreeTensor(x);
        yOriginQueue_.FreeTensor(y);
        gradXQueue_.EnQue(dx);
        CopyUltraWideChunkOut(rowIndex, taskOffset, taskElementCount, reservedHidden);
        Synchronize<HardEvent::V_MTE3>();
        DataCopyExtParams p = {1, static_cast<uint32_t>(FP32_ELEMENT_BYTES), 0, 0, 0};
        DataCopyPad(gradWeightScratchGlobal_[GetScratchFloatOffset(rowIndex) + taskIndex], partial, p);
        Synchronize<HardEvent::MTE3_S>();
        Synchronize<HardEvent::S_V>();
        weightQueue_.FreeTensor(w);
    }
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__aicore__ inline void SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN,
                                           HAS_GROUP_INDEX>::ProcessUltraWidePrefix(int64_t validRowCount)
{
    if constexpr (HAS_WEIGHT && HAS_Y_ORIGIN) {
        constexpr int64_t cover = DATA_COPY_ALIGNMENT_BYTES / static_cast<int64_t>(sizeof(DataType));
        int64_t reserved = GetUltraWideReservedHidden();
        if (reserved > hiddenSize_) {
            reserved = hiddenSize_;
        }
        reserved += cover;
        if (reserved > hiddenSize_) {
            reserved = hiddenSize_;
        }
        const int64_t prefixChunks = (reserved + hiddenChunkSize_ - 1) / hiddenChunkSize_;
        const uint32_t reciprocal = MakeTaskReciprocal(prefixChunks);
        const int64_t tasks = tilingData_->totalRows * prefixChunks;
        for (int64_t task = GetBlockIdx(); task < tasks; task += usedCoreNum_) {
            const int64_t row = ExactTaskDivide(task, prefixChunks, reciprocal);
            const int64_t offset = (task - row * prefixChunks) * hiddenChunkSize_;
            int64_t count = reserved - offset;
            if (count > hiddenChunkSize_) {
                count = hiddenChunkSize_;
            }
            CopyTileIn(1, row, offset, count);
            ComputeQueuedChunk(row, count, validRowCount);
            CopyTileOut(1, row, offset, count);
        }
    }
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__aicore__ inline void SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN,
                                           HAS_GROUP_INDEX>::ComputeQueuedChunk(int64_t rowIndex,
                                                                                int64_t chunkElementCount,
                                                                                int64_t validRowCount)
{
    LocalTensor<DataType> dy = gradYQueue_.DeQue<DataType>();
    LocalTensor<DataType> x = inputQueue_.DeQue<DataType>();
    LocalTensor<DataType> y;
    LocalTensor<float> w;
    __ubuf__ DataType* yAddr = nullptr;
    __ubuf__ float* wAddr = nullptr;
    if constexpr (HAS_WEIGHT && HAS_Y_ORIGIN) {
        y = yOriginQueue_.DeQue<DataType>();
        yAddr = (__ubuf__ DataType*)y.GetPhyAddr();
    }
    if constexpr (HAS_WEIGHT) {
        w = weightQueue_.DeQue<float>();
        wAddr = (__ubuf__ float*)w.GetPhyAddr();
    }
    LocalTensor<DataType> dx = gradXQueue_.AllocTensor<DataType>();
    __ubuf__ DataType* xAddr = (__ubuf__ DataType*)x.GetPhyAddr();
    __ubuf__ DataType* dxAddr = (__ubuf__ DataType*)dx.GetPhyAddr();
    ProcessRowVf<false>((__ubuf__ DataType*)dy.GetPhyAddr(), xAddr, xAddr + hiddenChunkSize_, wAddr, dxAddr,
                        dxAddr + hiddenChunkSize_, nullptr, yAddr, clampLimit_,
                        GetRowMaskValue(rowIndex, validRowCount), static_cast<uint32_t>(chunkElementCount));
    PipeBarrier<PIPE_V>();
    gradYQueue_.FreeTensor(dy);
    inputQueue_.FreeTensor(x);
    if constexpr (HAS_WEIGHT && HAS_Y_ORIGIN) {
        yOriginQueue_.FreeTensor(y);
    }
    if constexpr (HAS_WEIGHT) {
        weightQueue_.FreeTensor(w);
    }
    gradXQueue_.EnQue(dx);
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__aicore__ inline void SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN,
                                           HAS_GROUP_INDEX>::ProcessCrossCoreTiles(int64_t rowCount,
                                                                                   int64_t validRowCount)
{
    (void)rowCount;
    if (splitHiddenMode_ == SIMD_ULTRAWIDE_SPLIT_MODE) {
        ProcessUltraWideFixedTree(validRowCount);
        return;
    }
    const int64_t totalTasks = tilingData_->totalRows * chunksPerRow_;
    int64_t task = GetBlockIdx();
    if (task < totalTasks) {
        int64_t row = ExactTaskDivide(task, chunksPerRow_, chunksPerRowReciprocal_);
        int64_t offset = (task - row * chunksPerRow_) * hiddenChunkSize_;
        int64_t count = ComputeChunkElementCount(offset);
        CopyTileIn(1, row, offset, count);
        while (task < totalTasks) {
            const int64_t next = task + usedCoreNum_;
            int64_t nextRow = 0, nextOffset = 0, nextCount = 0;
            if (next < totalTasks) {
                nextRow = ExactTaskDivide(next, chunksPerRow_, chunksPerRowReciprocal_);
                nextOffset = (next - nextRow * chunksPerRow_) * hiddenChunkSize_;
                nextCount = ComputeChunkElementCount(nextOffset);
                CopyTileIn(1, nextRow, nextOffset, nextCount);
            }
            ComputeQueuedChunk(row, count, validRowCount);
            CopyTileOut(1, row, offset, count);
            task = next;
            row = nextRow;
            offset = nextOffset;
            count = nextCount;
        }
    }
    if constexpr (HAS_WEIGHT) {
        // Each row owner computes its complete weight reduction.
        LocalTensor<float> partial = gradWeightPartialBuffer_.Get<float>();
        __ubuf__ float* partials = (__ubuf__ float*)partial.GetPhyAddr();
        for (int64_t row = GetBlockIdx(); row < tilingData_->totalRows; row += usedCoreNum_) {
            const bool rowValid = !HAS_GROUP_INDEX || row < validRowCount;
            const int64_t chunkCount = rowValid ? chunksPerRow_ : 0;
            for (int64_t chunk = 0; chunk < chunkCount; ++chunk) {
                const int64_t offset = chunk * hiddenChunkSize_;
                const int64_t count = ComputeChunkElementCount(offset);
                CopyGradWeightChunkIn(row, offset, count);
                LocalTensor<DataType> dy = gradYQueue_.DeQue<DataType>();
                LocalTensor<DataType> x, y;
                __ubuf__ DataType* gate = nullptr;
                __ubuf__ DataType* up = nullptr;
                __ubuf__ DataType* origin = nullptr;
                if constexpr (HAS_Y_ORIGIN) {
                    y = yOriginQueue_.DeQue<DataType>();
                    origin = (__ubuf__ DataType*)y.GetPhyAddr();
                } else {
                    x = inputQueue_.DeQue<DataType>();
                    gate = (__ubuf__ DataType*)x.GetPhyAddr();
                    up = gate + hiddenChunkSize_;
                }
                __ubuf__ DataType* dyAddr = (__ubuf__ DataType*)dy.GetPhyAddr();
                ReduceChunkWeightVf(dyAddr, gate, up, origin, (__ubuf__ float*)dyAddr, clampLimit_,
                                    static_cast<uint32_t>(count));
                PipeBarrier<PIPE_V>();
                StoreWeightPartialVf((__ubuf__ float*)dyAddr, partials, static_cast<uint32_t>(chunk));
                PipeBarrier<PIPE_V>();
                gradYQueue_.FreeTensor(dy);
                if constexpr (HAS_Y_ORIGIN) {
                    yOriginQueue_.FreeTensor(y);
                } else {
                    inputQueue_.FreeTensor(x);
                }
            }
            ReduceWeightVf(partials, static_cast<uint32_t>(chunksPerRow_), rowValid);
            Synchronize<HardEvent::V_MTE3>();
            DataCopyExtParams p = {1, static_cast<uint32_t>(FP32_ELEMENT_BYTES), 0, 0, 0};
            DataCopyPad(gradWeightGlobal_[row], partial, p);
            Synchronize<HardEvent::MTE3_S>();
            Synchronize<HardEvent::S_V>();
        }
    }
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__aicore__ inline void SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN,
                                           HAS_GROUP_INDEX>::CopyGradWeightChunkIn(int64_t rowIndex,
                                                                                   int64_t chunkOffset,
                                                                                   int64_t chunkElementCount)
{
    uint32_t chunkBytes = static_cast<uint32_t>(chunkElementCount * sizeof(DataType));
    uint32_t chunkPadBytes = AlignUp(chunkBytes, DATA_COPY_ALIGNMENT_BYTES) - chunkBytes;
    uint8_t rightPad = static_cast<uint8_t>(chunkPadBytes / sizeof(DataType));
    DataCopyExtParams chunkCopyParams = {1, chunkBytes, 0, 0, 0};
    DataType padValue{};
    DataCopyPadExtParams<DataType> chunkPadParams = {true, 0, rightPad, padValue};
    LocalTensor<DataType> gradYLocal = gradYQueue_.AllocTensor<DataType>();
    DataCopyPad(gradYLocal, gradYGlobal_[rowIndex * hiddenSize_ + chunkOffset], chunkCopyParams, chunkPadParams);
    gradYQueue_.EnQue(gradYLocal);
    if constexpr (HAS_Y_ORIGIN) {
        LocalTensor<DataType> yOriginLocal = yOriginQueue_.AllocTensor<DataType>();
        DataCopyPad(yOriginLocal, yOriginGlobal_[rowIndex * hiddenSize_ + chunkOffset], chunkCopyParams,
                    chunkPadParams);
        yOriginQueue_.EnQue(yOriginLocal);
    } else {
        LocalTensor<DataType> inputLocal = inputQueue_.AllocTensor<DataType>();
        DataCopyPad(inputLocal, inputGlobal_[rowIndex * doubleHiddenSize_ + chunkOffset], chunkCopyParams,
                    chunkPadParams);
        DataCopyPad(inputLocal[hiddenChunkSize_],
                    inputGlobal_[rowIndex * doubleHiddenSize_ + hiddenSize_ + chunkOffset], chunkCopyParams,
                    chunkPadParams);
        inputQueue_.EnQue(inputLocal);
    }
}

template <typename DataType, uint64_t HAS_CLAMP, uint64_t HAS_WEIGHT, uint64_t HAS_Y_ORIGIN, uint64_t HAS_GROUP_INDEX>
__aicore__ inline void
SwigluGroupGradBase<DataType, HAS_CLAMP, HAS_WEIGHT, HAS_Y_ORIGIN, HAS_GROUP_INDEX>::CopyUltraWideChunkOut(
    int64_t rowIndex, int64_t chunkOffset, int64_t chunkElementCount, int64_t reservedHidden)
{
    LocalTensor<DataType> gradXLocal = gradXQueue_.DeQue<DataType>();

    // The gate prefix is reserved for FP32 subtree partials until the second
    // SyncAll. No MTE3 write is issued to that region in phase one.
    constexpr int64_t mte3AlignElements = DATA_COPY_ALIGNMENT_BYTES / static_cast<int64_t>(sizeof(DataType));
    int64_t skippedGateElements = 0;
    if (chunkOffset < reservedHidden) {
        skippedGateElements = reservedHidden - chunkOffset;
        if (skippedGateElements > chunkElementCount) {
            skippedGateElements = chunkElementCount;
        } else if (skippedGateElements < chunkElementCount) {
            skippedGateElements = (skippedGateElements + mte3AlignElements - 1) / mte3AlignElements * mte3AlignElements;
            if (skippedGateElements > chunkElementCount) {
                skippedGateElements = chunkElementCount;
            }
        }
    }
    int64_t copiedGateElements = chunkElementCount - skippedGateElements;
    if (copiedGateElements > 0) {
        DataCopyExtParams gateCopyParams = {1, static_cast<uint32_t>(copiedGateElements * sizeof(DataType)), 0, 0, 0};
        DataCopyPad(gradXGlobal_[rowIndex * doubleHiddenSize_ + chunkOffset + skippedGateElements],
                    gradXLocal[skippedGateElements], gateCopyParams);
    }

    DataCopyExtParams upCopyParams = {1, static_cast<uint32_t>(chunkElementCount * sizeof(DataType)), 0, 0, 0};
    DataCopyPad(gradXGlobal_[rowIndex * doubleHiddenSize_ + hiddenSize_ + chunkOffset], gradXLocal[hiddenChunkSize_],
                upCopyParams);
    gradXQueue_.FreeTensor(gradXLocal);
}

} // namespace SwigluGroupGradOps
#endif
