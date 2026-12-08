/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef DYNAMIC_QUANT_UPDATE_SCATTER_REGBASE_H
#define DYNAMIC_QUANT_UPDATE_SCATTER_REGBASE_H

#include "kernel_operator.h"
#include "dynamic_quant_update_scatter_tiling_data.h"

namespace DynamicQuantUpdateScatterND {
using namespace AscendC;

constexpr uint32_t QUEUE_DEPTH = 1;
constexpr uint32_t BLOCK_BYTES = 32;
constexpr uint32_t VECTOR_LENGTH_FP32 = AscendC::VECTOR_REG_WIDTH / sizeof(float);
constexpr float QUANT_MAX = 127.0f;
// Thin-row (originalLastDim small) optimization: batch var_scale writes instead of
// issuing one 4B GM store + two barriers per quantized row.
constexpr int64_t SCALE_OUT_BATCH = 128;

template <typename IndicesType, typename UpdatesType, bool HasSmoothScales>
class DynamicQuantUpdateScatterRegbase {
public:
    __aicore__ inline DynamicQuantUpdateScatterRegbase() = default;

    __aicore__ inline void Init(GM_ADDR var, GM_ADDR varScale, GM_ADDR indices, GM_ADDR updates, GM_ADDR smoothScales,
                                const DynamicQuantUpdateScatterRegbaseTilingData* tiling)
    {
        tiling_ = tiling;
        blockIdx_ = GetBlockIdx();
        varGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(var), tiling_->varElements);
        varScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(varScale), tiling_->varScalesElements);
        indicesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IndicesType*>(indices), tiling_->indexElements);
        updatesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ UpdatesType*>(updates), tiling_->updatesElements);
        if constexpr (HasSmoothScales) {
            smoothScalesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ UpdatesType*>(smoothScales),
                                            tiling_->varOrigLastDimSize);
        }

        const uint32_t tileElements = static_cast<uint32_t>(tiling_->innerLoopEle);
        pipe_.InitBuffer(updatesQueue_, QUEUE_DEPTH, tileElements * sizeof(UpdatesType));
        if constexpr (HasSmoothScales) {
            pipe_.InitBuffer(smoothScalesQueue_, QUEUE_DEPTH, tileElements * sizeof(UpdatesType));
        }
        pipe_.InitBuffer(outputQueue_, QUEUE_DEPTH, tileElements * sizeof(int8_t));
        pipe_.InitBuffer(indicesQueue_, QUEUE_DEPTH, BLOCK_BYTES);
        pipe_.InitBuffer(scaleBuffer_, BLOCK_BYTES);
        pipe_.InitBuffer(scaleOutBuffer_, static_cast<uint32_t>(SCALE_OUT_BATCH * sizeof(float)));
    }

    __aicore__ inline void Process()
    {
        if (blockIdx_ >= tiling_->coreNum) {
            return;
        }
        const int64_t groupStart = blockIdx_ * tiling_->eachCoreBsNum;
        const int64_t groupCount = blockIdx_ == tiling_->coreNum - 1 ? tiling_->lastCoreBsNum : tiling_->eachCoreBsNum;
        for (int64_t localGroup = 0; localGroup < groupCount; ++localGroup) {
            const int64_t segmentStart = (groupStart + localGroup) * tiling_->quantReptNum;
            const bool packTwo = tiling_->varOrigLastDimSize == 32 && tiling_->quantReptNum >= 2;
            int64_t quantIndex = 0;
            while (quantIndex < tiling_->quantReptNum) {
                if (packTwo && quantIndex + 1 < tiling_->quantReptNum) {
                    ProcessTwoRows(segmentStart + quantIndex);
                    quantIndex += 2;
                } else {
                    ProcessSegment(segmentStart + quantIndex);
                    ++quantIndex;
                }
            }
            FlushPendingScales();
        }
        FlushPendingScales();
    }

protected:
    __aicore__ inline void ProcessSegment(int64_t segmentIndex)
    {
        const int64_t rowLength = tiling_->varOrigLastDimSize;
        const int64_t tileElements = tiling_->innerLoopEle;
        const int64_t updateOffset = segmentIndex * rowLength;
        int64_t outputOffset = 0;
        if (!GetOutputOffset(segmentIndex, outputOffset)) {
            return;
        }

        if (rowLength <= tileElements) {
            if (rowLength <= static_cast<int64_t>(VECTOR_LENGTH_FP32)) {
                ProcessSingleTileFused(updateOffset, outputOffset, static_cast<uint32_t>(rowLength));
            } else {
                ProcessSingleTile(updateOffset, outputOffset, static_cast<uint32_t>(rowLength));
            }
            return;
        }

        InitMaxValue();
        for (int64_t offset = 0; offset < rowLength; offset += tileElements) {
            const int64_t count = Min(tileElements, rowLength - offset);
            CopyIn(updateOffset + offset, offset, count);
            AccumulateMax(static_cast<uint32_t>(count));
        }

        FinalizeScale();
        CopyScaleOut(outputOffset / rowLength);

        for (int64_t offset = 0; offset < rowLength; offset += tileElements) {
            const int64_t count = Min(tileElements, rowLength - offset);
            CopyIn(updateOffset + offset, offset, count);
            Quantize(static_cast<uint32_t>(count));
            CopyOut(outputOffset + offset, count);
        }
    }

    // Load smooth_scales once per core and keep it resident in UB. It is identical for
    // every quantized row (one value per original last dim), so re-issuing the same 32/64
    // element GM copy for every row is pure redundant MTE2 traffic.
    __aicore__ inline void EnsureSmoothLoaded()
    {
        if constexpr (HasSmoothScales) {
            if (smoothLoaded_) {
                return;
            }
            const uint32_t n = static_cast<uint32_t>(tiling_->varOrigLastDimSize);
            const uint32_t blockElements = BLOCK_BYTES / sizeof(UpdatesType);
            const uint8_t rightPadding = static_cast<uint8_t>((blockElements - n % blockElements) % blockElements);
            LocalTensor<UpdatesType> s = smoothScalesQueue_.AllocTensor<UpdatesType>();
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(n * sizeof(UpdatesType)), 0, 0, 0};
            DataCopyPadExtParams<UpdatesType> padParams{true, 0, rightPadding, static_cast<UpdatesType>(0)};
            DataCopyPad(s, smoothScalesGm_[0], copyParams, padParams);
            // Two-row packing (n == 32) consumes 64 lanes; keep a second copy of the same
            // 32 values in [n, 2n) so a single UNPACK load covers both rows.
            if (n == 32 && static_cast<uint32_t>(tiling_->innerLoopEle) >= 2 * n) {
                DataCopyPad(s[n], smoothScalesGm_[0], copyParams, padParams);
            }
            smoothScalesQueue_.EnQue(s);
            smoothPersistLocal_ = smoothScalesQueue_.DeQue<UpdatesType>();
            smoothLoaded_ = true;
        }
    }

    __aicore__ inline void CopyInUpdatesOnly(int64_t updateOffset, uint32_t count)
    {
        LocalTensor<UpdatesType> updatesLocal = updatesQueue_.AllocTensor<UpdatesType>();
        const uint32_t blockElements = BLOCK_BYTES / sizeof(UpdatesType);
        const uint8_t rightPadding = static_cast<uint8_t>((blockElements - count % blockElements) % blockElements);
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(UpdatesType)), 0, 0, 0};
        DataCopyPadExtParams<UpdatesType> padParams{true, 0, rightPadding, static_cast<UpdatesType>(0)};
        DataCopyPad(updatesLocal, updatesGm_[updateOffset], copyParams, padParams);
        updatesQueue_.EnQue(updatesLocal);
    }

    // Two-row packing for rowLength==32: two consecutive quantized rows within the same
    // group occupy exactly one 64-lane fp32 vector (and their var/scale outputs are
    // contiguous). Reduces vector ops to full-lane utilization and halves the per-row
    // input/output DMA and queue sync count relative to the single-row path.
    __aicore__ inline void ProcessTwoRows(int64_t seg0)
    {
        const int64_t rowLength = tiling_->varOrigLastDimSize;
        int64_t outputOffset = 0;
        int64_t outputOffset1 = 0;
        const bool ok0 = GetOutputOffset(seg0, outputOffset);
        const bool ok1 = ok0 && GetOutputOffset(seg0 + 1, outputOffset1);
        // Only pack when both rows are valid and their outputs are strictly contiguous
        // (offset(seg0+1) == offset(seg0) + rowLength). Otherwise fall back to per-row
        // handling so an invalid/non-adjacent second segment is never written blindly.
        if (!ok1 || outputOffset1 != outputOffset + rowLength) {
            ProcessSegment(seg0);
            ProcessSegment(seg0 + 1);
            return;
        }
        const int64_t updateOffset = seg0 * rowLength;
        uint32_t count = static_cast<uint32_t>(2 * rowLength);

        CopyInUpdatesOnly(updateOffset, count);
        LocalTensor<UpdatesType> updatesLocal = updatesQueue_.DeQue<UpdatesType>();
        if constexpr (HasSmoothScales) {
            EnsureSmoothLoaded();
        }
        LocalTensor<int8_t> outputLocal = outputQueue_.AllocTensor<int8_t>();

        const int64_t scaleOffset = outputOffset / rowLength;
        if (pendingScaleCount_ + 2 > SCALE_OUT_BATCH) {
            FlushPendingScales();
        }
        if (pendingScaleCount_ > 0 && scaleOffset != pendingScaleGmOffset_ + pendingScaleCount_) {
            FlushPendingScales();
        }
        if (pendingScaleCount_ == 0) {
            pendingScaleGmOffset_ = scaleOffset;
        }
        const int64_t slot = pendingScaleCount_;

        LocalTensor<float> scaleOutLocal = scaleOutBuffer_.Get<float>();
        __local_mem__ UpdatesType* updatesAddr = reinterpret_cast<__local_mem__ UpdatesType*>(
            updatesLocal.GetPhyAddr());
        __local_mem__ UpdatesType* smoothAddr = nullptr;
        if constexpr (HasSmoothScales) {
            smoothAddr = reinterpret_cast<__local_mem__ UpdatesType*>(smoothPersistLocal_.GetPhyAddr());
        }
        __local_mem__ int8_t* outputAddr = reinterpret_cast<__local_mem__ int8_t*>(outputLocal.GetPhyAddr());
        __local_mem__ float* outScaleAddr = reinterpret_cast<__local_mem__ float*>(scaleOutLocal.GetPhyAddr()) + slot;
        __local_mem__ float* outScaleAddr1 = outScaleAddr + 1;

        __VEC_SCOPE__
        {
            Reg::RegTensor<UpdatesType> inputB16;
            Reg::RegTensor<UpdatesType> smoothB16;
            Reg::RegTensor<float> inputFp32;
            Reg::RegTensor<float> smoothFp32;
            Reg::RegTensor<float> absValue;
            Reg::RegTensor<float> max0;
            Reg::RegTensor<float> max1;
            Reg::RegTensor<float> max0All;
            Reg::RegTensor<float> max1All;
            Reg::RegTensor<float> maxAll;
            Reg::RegTensor<float> zero;
            Reg::RegTensor<float> one;
            Reg::RegTensor<float> safeMax;
            Reg::RegTensor<float> outputScale;
            Reg::RegTensor<float> scaleTmp0;
            Reg::RegTensor<float> scaleTmp1;
            Reg::RegTensor<float> quantMax;
            Reg::RegTensor<float> multiplier;
            Reg::RegTensor<float> quantizedFp32;
            Reg::RegTensor<int16_t> quantizedInt16;
            Reg::RegTensor<half> quantizedFp16;
            Reg::RegTensor<int8_t> quantizedInt8;
            Reg::MaskReg all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            Reg::MaskReg mask = Reg::UpdateMask<float>(count);
            Reg::MaskReg maskLow = Reg::CreateMask<float, Reg::MaskPattern::VL32>();
            Reg::MaskReg maskHigh;
            Reg::MaskReg zeroMask;
            Reg::UnalignReg u0;
            Reg::UnalignReg u1;
            Reg::Not(maskHigh, maskLow, all);

            Reg::DataCopy<UpdatesType, Reg::LoadDist::DIST_UNPACK_B16>(inputB16, updatesAddr);
            Reg::Cast<float, UpdatesType, CAST_B16_TO_FP32>(inputFp32, inputB16, mask);
            if constexpr (HasSmoothScales) {
                Reg::DataCopy<UpdatesType, Reg::LoadDist::DIST_UNPACK_B16>(smoothB16, smoothAddr);
                Reg::Cast<float, UpdatesType, CAST_B16_TO_FP32>(smoothFp32, smoothB16, mask);
                Reg::Mul(inputFp32, inputFp32, smoothFp32, mask);
            }
            Reg::Abs(absValue, inputFp32, all);
            Reg::ReduceMax(max0, absValue, maskLow);
            Reg::ReduceMax(max1, absValue, maskHigh);
            Reg::Duplicate<float, Reg::HighLowPart::LOWEST>(max0All, max0, all);
            Reg::Duplicate<float, Reg::HighLowPart::LOWEST>(max1All, max1, all);
            Reg::Select(maxAll, max0All, max1All, maskLow);

            Reg::Duplicate(zero, 0.0f, all);
            Reg::Duplicate(one, 1.0f, all);
            Reg::Duplicate(quantMax, QUANT_MAX, all);
            Reg::Compares<float, CMPMODE::EQ>(zeroMask, maxAll, 0.0f, all);
            Reg::Select(safeMax, one, maxAll, zeroMask);
            Reg::Div<float, &DIV_MODE>(multiplier, quantMax, safeMax, all);
            Reg::Div<float, &DIV_MODE>(outputScale, one, multiplier, all);
            Reg::Select(multiplier, zero, multiplier, zeroMask);
            Reg::Select(outputScale, zero, outputScale, zeroMask);

            Reg::Duplicate<float, Reg::HighLowPart::LOWEST>(scaleTmp0, outputScale, all);
            Reg::Duplicate<float, Reg::HighLowPart::HIGHEST>(scaleTmp1, outputScale, all);
            Reg::DataCopyUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(outScaleAddr, scaleTmp0, u0, 1);
            Reg::DataCopyUnAlignPost(outScaleAddr, u0, 0);
            Reg::DataCopyUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(outScaleAddr1, scaleTmp1, u1, 1);
            Reg::DataCopyUnAlignPost(outScaleAddr1, u1, 0);

            Reg::Mul(quantizedFp32, inputFp32, multiplier, all);
            Reg::Cast<int16_t, float, CAST_FP32_TO_INT16>(quantizedInt16, quantizedFp32, all);
            Reg::Cast<half, int16_t, CAST_INT16_TO_FP16>(quantizedFp16, quantizedInt16, all);
            Reg::Cast<int8_t, half, CAST_FP16_TO_INT8>(quantizedInt8, quantizedFp16, all);
            Reg::DataCopy<int8_t, Reg::StoreDist::DIST_PACK4_B32>(outputAddr, quantizedInt8, all);
            Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        }
        outputQueue_.EnQue(outputLocal);

        updatesQueue_.FreeTensor(updatesLocal);
        pendingScaleCount_ += 2;
        if (pendingScaleCount_ >= SCALE_OUT_BATCH) {
            FlushPendingScales();
        }
        CopyOut(outputOffset, count);
    }

    // Fused single-row fast path for thin rows (rowLength <= 64 fp32 lanes, i.e. one
    // vector iteration). Runs max-reduce, scale/multiplier derivation and quantization in
    // a single __VEC_SCOPE__ using register-only broadcast (Reg::Duplicate from lane0),
    // removing the per-row UB round-trips (max -> UB -> multiplier -> UB) and extra
    // LocalMemBar that the split AccumulateMax/FinalizeScale/Quantize path performed.
    __aicore__ inline void ProcessSingleTileFused(int64_t updateOffset, int64_t outputOffset, uint32_t count)
    {
        CopyInUpdatesOnly(updateOffset, count);
        LocalTensor<UpdatesType> updatesLocal = updatesQueue_.DeQue<UpdatesType>();
        if constexpr (HasSmoothScales) {
            EnsureSmoothLoaded();
        }
        LocalTensor<int8_t> outputLocal = outputQueue_.AllocTensor<int8_t>();

        const int64_t scaleOffset = outputOffset / tiling_->varOrigLastDimSize;
        if (pendingScaleCount_ > 0 && scaleOffset != pendingScaleGmOffset_ + pendingScaleCount_) {
            FlushPendingScales();
        }
        if (pendingScaleCount_ == 0) {
            pendingScaleGmOffset_ = scaleOffset;
        }
        const int64_t slot = pendingScaleCount_;

        LocalTensor<float> scaleOutLocal = scaleOutBuffer_.Get<float>();
        __local_mem__ UpdatesType* updatesAddr = reinterpret_cast<__local_mem__ UpdatesType*>(
            updatesLocal.GetPhyAddr());
        __local_mem__ UpdatesType* smoothAddr = nullptr;
        if constexpr (HasSmoothScales) {
            smoothAddr = reinterpret_cast<__local_mem__ UpdatesType*>(smoothPersistLocal_.GetPhyAddr());
        }
        __local_mem__ int8_t* outputAddr = reinterpret_cast<__local_mem__ int8_t*>(outputLocal.GetPhyAddr());
        __local_mem__ float* outScaleAddr = reinterpret_cast<__local_mem__ float*>(scaleOutLocal.GetPhyAddr()) + slot;

        __VEC_SCOPE__
        {
            Reg::RegTensor<UpdatesType> inputB16;
            Reg::RegTensor<UpdatesType> smoothB16;
            Reg::RegTensor<float> inputFp32;
            Reg::RegTensor<float> smoothFp32;
            Reg::RegTensor<float> absValue;
            Reg::RegTensor<float> maxValue;
            Reg::RegTensor<float> reducedMax;
            Reg::RegTensor<float> maxAll;
            Reg::RegTensor<float> zero;
            Reg::RegTensor<float> one;
            Reg::RegTensor<float> safeMax;
            Reg::RegTensor<float> outputScale;
            Reg::RegTensor<float> quantMax;
            Reg::RegTensor<float> multiplier;
            Reg::RegTensor<float> quantizedFp32;
            Reg::RegTensor<int16_t> quantizedInt16;
            Reg::RegTensor<half> quantizedFp16;
            Reg::RegTensor<int8_t> quantizedInt8;
            Reg::MaskReg all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            Reg::MaskReg mask = Reg::UpdateMask<float>(count);
            Reg::MaskReg zeroMask;
            Reg::UnalignReg unalign;

            Reg::DataCopy<UpdatesType, Reg::LoadDist::DIST_UNPACK_B16>(inputB16, updatesAddr);
            Reg::Cast<float, UpdatesType, CAST_B16_TO_FP32>(inputFp32, inputB16, mask);
            if constexpr (HasSmoothScales) {
                Reg::DataCopy<UpdatesType, Reg::LoadDist::DIST_UNPACK_B16>(smoothB16, smoothAddr);
                Reg::Cast<float, UpdatesType, CAST_B16_TO_FP32>(smoothFp32, smoothB16, mask);
                Reg::Mul(inputFp32, inputFp32, smoothFp32, mask);
            }
            Reg::Abs(absValue, inputFp32, mask);
            Reg::Duplicate(maxValue, 0.0f, all);
            Reg::Max(maxValue, absValue, maxValue, all);
            Reg::ReduceMax(reducedMax, maxValue, all);
            Reg::Duplicate<float, Reg::HighLowPart::LOWEST>(maxAll, reducedMax, all);

            Reg::Duplicate(zero, 0.0f, all);
            Reg::Duplicate(one, 1.0f, all);
            Reg::Duplicate(quantMax, QUANT_MAX, all);
            Reg::Compares<float, CMPMODE::EQ>(zeroMask, maxAll, 0.0f, all);
            Reg::Select(safeMax, one, maxAll, zeroMask);
            Reg::Div<float, &DIV_MODE>(multiplier, quantMax, safeMax, all);
            Reg::Div<float, &DIV_MODE>(outputScale, one, multiplier, all);
            Reg::Select(multiplier, zero, multiplier, zeroMask);
            Reg::Select(outputScale, zero, outputScale, zeroMask);
            Reg::DataCopyUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(outScaleAddr, outputScale, unalign, 1);
            Reg::DataCopyUnAlignPost(outScaleAddr, unalign, 0);

            Reg::Mul(quantizedFp32, inputFp32, multiplier, mask);
            Reg::Cast<int16_t, float, CAST_FP32_TO_INT16>(quantizedInt16, quantizedFp32, mask);
            Reg::Cast<half, int16_t, CAST_INT16_TO_FP16>(quantizedFp16, quantizedInt16, mask);
            Reg::Cast<int8_t, half, CAST_FP16_TO_INT8>(quantizedInt8, quantizedFp16, mask);
            Reg::DataCopy<int8_t, Reg::StoreDist::DIST_PACK4_B32>(outputAddr, quantizedInt8, mask);
            Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        }
        outputQueue_.EnQue(outputLocal);

        updatesQueue_.FreeTensor(updatesLocal);
        ++pendingScaleCount_;
        if (pendingScaleCount_ == SCALE_OUT_BATCH) {
            FlushPendingScales();
        }
        CopyOut(outputOffset, count);
    }

    __aicore__ inline void ProcessSingleTile(int64_t updateOffset, int64_t outputOffset, uint32_t count)
    {
        CopyIn(updateOffset, 0, count);
        LocalTensor<UpdatesType> updatesLocal = updatesQueue_.DeQue<UpdatesType>();
        LocalTensor<UpdatesType> smoothLocal;
        if constexpr (HasSmoothScales) {
            smoothLocal = smoothScalesQueue_.DeQue<UpdatesType>();
        }

        AccumulateMaxFromLocal<true>(updatesLocal, smoothLocal, count);

        // Batch var_scale: keep up to SCALE_OUT_BATCH per-row scales in UB and flush
        // with a single GM write instead of one 4-byte write (+2 barriers) per row.
        const int64_t scaleOffset = outputOffset / tiling_->varOrigLastDimSize;
        if (pendingScaleCount_ > 0 && scaleOffset != pendingScaleGmOffset_ + pendingScaleCount_) {
            FlushPendingScales();
        }
        if (pendingScaleCount_ == 0) {
            pendingScaleGmOffset_ = scaleOffset;
        }
        FinalizeScaleAndStash(pendingScaleCount_);
        ++pendingScaleCount_;
        if (pendingScaleCount_ == SCALE_OUT_BATCH) {
            FlushPendingScales();
        }

        QuantizeFromLocal(updatesLocal, smoothLocal, count);

        updatesQueue_.FreeTensor(updatesLocal);
        if constexpr (HasSmoothScales) {
            smoothScalesQueue_.FreeTensor(smoothLocal);
        }
        CopyOut(outputOffset, count);
    }

    __aicore__ inline void CacheIndices(int64_t updateBatchIndex)
    {
        if (cachedUpdateBatchIndex_ == updateBatchIndex) {
            return;
        }

        const uint32_t indexCount = tiling_->indicesShapeRank == 2 ? 2 : 1;
        const uint32_t blockElements = BLOCK_BYTES / sizeof(IndicesType);
        const uint8_t rightPadding = static_cast<uint8_t>(blockElements - indexCount);
        const int64_t indicesOffset = tiling_->indicesShapeRank == 2 ? updateBatchIndex * 2 : updateBatchIndex;
        LocalTensor<IndicesType> indicesLocal = indicesQueue_.AllocTensor<IndicesType>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(indexCount * sizeof(IndicesType)), 0, 0, 0};
        DataCopyPadExtParams<IndicesType> padParams{true, 0, rightPadding, static_cast<IndicesType>(0)};
        DataCopyPad(indicesLocal, indicesGm_[indicesOffset], copyParams, padParams);
        indicesQueue_.EnQue(indicesLocal);
        indicesLocal = indicesQueue_.DeQue<IndicesType>();
        event_t eventIdMte2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
        WaitFlag<HardEvent::MTE2_S>(eventIdMte2ToS);

        cachedOutputBatchIndex_ = updateBatchIndex;
        if (tiling_->indicesShapeRank == 2) {
            cachedOutputBatchIndex_ = static_cast<int64_t>(indicesLocal.GetValue(0));
            cachedOutputAxisIndex_ = static_cast<int64_t>(indicesLocal.GetValue(1));
        } else {
            cachedOutputAxisIndex_ = static_cast<int64_t>(indicesLocal.GetValue(0));
        }
        cachedUpdateBatchIndex_ = updateBatchIndex;
        indicesQueue_.FreeTensor(indicesLocal);
    }

    __aicore__ inline bool GetOutputOffset(int64_t segmentIndex, int64_t& outputOffset)
    {
        const int64_t quantIndex = segmentIndex % tiling_->quantReptNum;
        int64_t mergedIndex = segmentIndex / tiling_->quantReptNum;
        const int64_t updateAxisIndex = mergedIndex % tiling_->updateAxisShape;
        mergedIndex /= tiling_->updateAxisShape;
        const int64_t headIndex = mergedIndex % tiling_->numHead;
        const int64_t updateBatchIndex = mergedIndex / tiling_->numHead;

        CacheIndices(updateBatchIndex);
        const int64_t outputBatchIndex = cachedOutputBatchIndex_;
        int64_t outputAxisIndex = cachedOutputAxisIndex_;
        outputAxisIndex += updateAxisIndex;
        const int64_t batchStride = tiling_->numHead * tiling_->dataAxisShape * tiling_->sizePerHead;
        const int64_t outputBatchSize = batchStride == 0 ? 0 : tiling_->varElements / batchStride;
        if (outputBatchIndex < 0 || outputBatchIndex >= outputBatchSize || outputAxisIndex < 0 ||
            outputAxisIndex >= tiling_->dataAxisShape) {
            return false;
        }
        outputOffset = ((outputBatchIndex * tiling_->numHead + headIndex) * tiling_->dataAxisShape + outputAxisIndex) *
                           tiling_->sizePerHead +
                       quantIndex * tiling_->varOrigLastDimSize;
        return true;
    }

    __aicore__ inline void CopyIn(int64_t updateOffset, int64_t smoothOffset, int64_t count)
    {
        LocalTensor<UpdatesType> updatesLocal = updatesQueue_.AllocTensor<UpdatesType>();
        const uint32_t blockElements = BLOCK_BYTES / sizeof(UpdatesType);
        const uint8_t rightPadding = static_cast<uint8_t>((blockElements - count % blockElements) % blockElements);
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(UpdatesType)), 0, 0, 0};
        DataCopyPadExtParams<UpdatesType> padParams{true, 0, rightPadding, static_cast<UpdatesType>(0)};
        DataCopyPad(updatesLocal, updatesGm_[updateOffset], copyParams, padParams);
        updatesQueue_.EnQue(updatesLocal);
        if constexpr (HasSmoothScales) {
            LocalTensor<UpdatesType> smoothLocal = smoothScalesQueue_.AllocTensor<UpdatesType>();
            DataCopyPad(smoothLocal, smoothScalesGm_[smoothOffset], copyParams, padParams);
            smoothScalesQueue_.EnQue(smoothLocal);
        }
    }

    __aicore__ inline void InitMaxValue()
    {
        LocalTensor<float> scaleLocal = scaleBuffer_.Get<float>();
        __local_mem__ float* scaleAddr = reinterpret_cast<__local_mem__ float*>(scaleLocal.GetPhyAddr());
        __VEC_SCOPE__
        {
            Reg::RegTensor<float> zero;
            Reg::MaskReg all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            Reg::UnalignReg unalign;
            Reg::Duplicate(zero, 0.0f, all);
            Reg::DataCopyUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(scaleAddr, zero, unalign, 1);
            Reg::DataCopyUnAlignPost(scaleAddr, unalign, 0);
            Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        }
    }

    __aicore__ inline void AccumulateMax(uint32_t count)
    {
        LocalTensor<UpdatesType> updatesLocal = updatesQueue_.DeQue<UpdatesType>();
        LocalTensor<UpdatesType> smoothLocal;
        if constexpr (HasSmoothScales) {
            smoothLocal = smoothScalesQueue_.DeQue<UpdatesType>();
        }

        AccumulateMaxFromLocal<false>(updatesLocal, smoothLocal, count);
        updatesQueue_.FreeTensor(updatesLocal);
        if constexpr (HasSmoothScales) {
            smoothScalesQueue_.FreeTensor(smoothLocal);
        }
    }

    template <bool ResetMax>
    __aicore__ inline void AccumulateMaxFromLocal(LocalTensor<UpdatesType>& updatesLocal,
                                                  LocalTensor<UpdatesType>& smoothLocal, uint32_t count)
    {
        LocalTensor<float> scaleLocal = scaleBuffer_.Get<float>();
        __local_mem__ UpdatesType* updatesAddr = reinterpret_cast<__local_mem__ UpdatesType*>(
            updatesLocal.GetPhyAddr());
        __local_mem__ UpdatesType* smoothAddr = nullptr;
        if constexpr (HasSmoothScales) {
            smoothAddr = reinterpret_cast<__local_mem__ UpdatesType*>(smoothLocal.GetPhyAddr());
        }
        __local_mem__ float* scaleAddr = reinterpret_cast<__local_mem__ float*>(scaleLocal.GetPhyAddr());

        __VEC_SCOPE__
        {
            Reg::RegTensor<UpdatesType> inputB16;
            Reg::RegTensor<UpdatesType> smoothB16;
            Reg::RegTensor<float> inputFp32;
            Reg::RegTensor<float> smoothFp32;
            Reg::RegTensor<float> absValue;
            Reg::RegTensor<float> maxValue;
            Reg::RegTensor<float> reducedMax;
            Reg::MaskReg all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            Reg::MaskReg mask;
            Reg::UnalignReg unalign;
            if constexpr (ResetMax) {
                // Single-tile rows never accumulated a previous tile: initialize the running
                // max in-register instead of round-tripping a 0 through UB (InitMaxValue).
                Reg::Duplicate(maxValue, 0.0f, all);
            } else {
                Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(maxValue, scaleAddr);
            }
            uint32_t remaining = count;
            const uint16_t loops = static_cast<uint16_t>((count + VECTOR_LENGTH_FP32 - 1) / VECTOR_LENGTH_FP32);
            for (uint16_t loop = 0; loop < loops; ++loop) {
                mask = Reg::UpdateMask<float>(remaining);
                Reg::DataCopy<UpdatesType, Reg::LoadDist::DIST_UNPACK_B16>(inputB16,
                                                                           updatesAddr + loop * VECTOR_LENGTH_FP32);
                Reg::Cast<float, UpdatesType, CAST_B16_TO_FP32>(inputFp32, inputB16, mask);
                if constexpr (HasSmoothScales) {
                    Reg::DataCopy<UpdatesType, Reg::LoadDist::DIST_UNPACK_B16>(smoothB16,
                                                                               smoothAddr + loop * VECTOR_LENGTH_FP32);
                    Reg::Cast<float, UpdatesType, CAST_B16_TO_FP32>(smoothFp32, smoothB16, mask);
                    Reg::Mul(inputFp32, inputFp32, smoothFp32, mask);
                }
                Reg::Abs(absValue, inputFp32, mask);
                Reg::Max(maxValue, absValue, maxValue, all);
            }
            Reg::ReduceMax(reducedMax, maxValue, all);
            Reg::DataCopyUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(scaleAddr, reducedMax, unalign, 1);
            Reg::DataCopyUnAlignPost(scaleAddr, unalign, 0);
            Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        }
    }

    __aicore__ inline void FinalizeScale()
    {
        LocalTensor<float> scaleLocal = scaleBuffer_.Get<float>();
        __local_mem__ float* scaleAddr = reinterpret_cast<__local_mem__ float*>(scaleLocal.GetPhyAddr());
        __local_mem__ float* multiplierAddr = scaleAddr + 1;
        __VEC_SCOPE__
        {
            Reg::RegTensor<float> maxValue;
            Reg::RegTensor<float> zero;
            Reg::RegTensor<float> one;
            Reg::RegTensor<float> safeMax;
            Reg::RegTensor<float> outputScale;
            Reg::RegTensor<float> quantMax;
            Reg::RegTensor<float> multiplier;
            Reg::MaskReg all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            Reg::MaskReg zeroMask;
            Reg::UnalignReg scaleUnalign;
            Reg::UnalignReg multiplierUnalign;
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(maxValue, scaleAddr);
            Reg::Duplicate(zero, 0.0f, all);
            Reg::Duplicate(one, 1.0f, all);
            Reg::Duplicate(quantMax, QUANT_MAX, all);
            Reg::Compares<float, CMPMODE::EQ>(zeroMask, maxValue, 0.0f, all);
            Reg::Select(safeMax, one, maxValue, zeroMask);
            Reg::Div<float, &DIV_MODE>(multiplier, quantMax, safeMax, all);
            Reg::Div<float, &DIV_MODE>(outputScale, one, multiplier, all);
            Reg::Select(multiplier, zero, multiplier, zeroMask);
            Reg::Select(outputScale, zero, outputScale, zeroMask);
            Reg::DataCopyUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(scaleAddr, outputScale, scaleUnalign, 1);
            Reg::DataCopyUnAlignPost(scaleAddr, scaleUnalign, 0);
            Reg::DataCopyUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(multiplierAddr, multiplier,
                                                                            multiplierUnalign, 1);
            Reg::DataCopyUnAlignPost(multiplierAddr, multiplierUnalign, 0);
            Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        }
    }

    __aicore__ inline void FinalizeScaleAndStash(int64_t slot)
    {
        LocalTensor<float> scaleLocal = scaleBuffer_.Get<float>();
        LocalTensor<float> scaleOutLocal = scaleOutBuffer_.Get<float>();
        __local_mem__ float* scaleAddr = reinterpret_cast<__local_mem__ float*>(scaleLocal.GetPhyAddr());
        __local_mem__ float* multiplierAddr = scaleAddr + 1;
        __local_mem__ float* outAddr = reinterpret_cast<__local_mem__ float*>(scaleOutLocal.GetPhyAddr()) + slot;
        __VEC_SCOPE__
        {
            Reg::RegTensor<float> maxValue;
            Reg::RegTensor<float> zero;
            Reg::RegTensor<float> one;
            Reg::RegTensor<float> safeMax;
            Reg::RegTensor<float> outputScale;
            Reg::RegTensor<float> quantMax;
            Reg::RegTensor<float> multiplier;
            Reg::MaskReg all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
            Reg::MaskReg zeroMask;
            Reg::UnalignReg scaleUnalign;
            Reg::UnalignReg multiplierUnalign;
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(maxValue, scaleAddr);
            Reg::Duplicate(zero, 0.0f, all);
            Reg::Duplicate(one, 1.0f, all);
            Reg::Duplicate(quantMax, QUANT_MAX, all);
            Reg::Compares<float, CMPMODE::EQ>(zeroMask, maxValue, 0.0f, all);
            Reg::Select(safeMax, one, maxValue, zeroMask);
            Reg::Div<float, &DIV_MODE>(multiplier, quantMax, safeMax, all);
            Reg::Div<float, &DIV_MODE>(outputScale, one, multiplier, all);
            Reg::Select(multiplier, zero, multiplier, zeroMask);
            Reg::Select(outputScale, zero, outputScale, zeroMask);
            Reg::DataCopyUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(outAddr, outputScale, scaleUnalign, 1);
            Reg::DataCopyUnAlignPost(outAddr, scaleUnalign, 0);
            Reg::DataCopyUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(multiplierAddr, multiplier,
                                                                            multiplierUnalign, 1);
            Reg::DataCopyUnAlignPost(multiplierAddr, multiplierUnalign, 0);
            Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        }
    }

    __aicore__ inline void FlushPendingScales()
    {
        if (pendingScaleCount_ <= 0) {
            return;
        }
        LocalTensor<float> scaleOutLocal = scaleOutBuffer_.Get<float>();
        event_t vectorToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(vectorToMte3);
        WaitFlag<HardEvent::V_MTE3>(vectorToMte3);
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(pendingScaleCount_ * sizeof(float)), 0, 0, 0};
        DataCopyPad(varScaleGm_[pendingScaleGmOffset_], scaleOutLocal, copyParams);
        event_t mte3ToVector = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(mte3ToVector);
        WaitFlag<HardEvent::MTE3_V>(mte3ToVector);
        pendingScaleCount_ = 0;
        pendingScaleGmOffset_ = -1;
    }

    __aicore__ inline void CopyScaleOut(int64_t scaleOffset)
    {
        LocalTensor<float> scaleLocal = scaleBuffer_.Get<float>();
        event_t vectorToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(vectorToMte3);
        WaitFlag<HardEvent::V_MTE3>(vectorToMte3);
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPad(varScaleGm_[scaleOffset], scaleLocal, copyParams);
        event_t mte3ToVector = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(mte3ToVector);
        WaitFlag<HardEvent::MTE3_V>(mte3ToVector);
    }

    __aicore__ inline void Quantize(uint32_t count)
    {
        LocalTensor<UpdatesType> updatesLocal = updatesQueue_.DeQue<UpdatesType>();
        LocalTensor<UpdatesType> smoothLocal;
        if constexpr (HasSmoothScales) {
            smoothLocal = smoothScalesQueue_.DeQue<UpdatesType>();
        }

        QuantizeFromLocal(updatesLocal, smoothLocal, count);
        updatesQueue_.FreeTensor(updatesLocal);
        if constexpr (HasSmoothScales) {
            smoothScalesQueue_.FreeTensor(smoothLocal);
        }
    }

    __aicore__ inline void QuantizeFromLocal(LocalTensor<UpdatesType>& updatesLocal,
                                             LocalTensor<UpdatesType>& smoothLocal, uint32_t count)
    {
        LocalTensor<int8_t> outputLocal = outputQueue_.AllocTensor<int8_t>();
        LocalTensor<float> scaleLocal = scaleBuffer_.Get<float>();
        __local_mem__ UpdatesType* updatesAddr = reinterpret_cast<__local_mem__ UpdatesType*>(
            updatesLocal.GetPhyAddr());
        __local_mem__ UpdatesType* smoothAddr = nullptr;
        if constexpr (HasSmoothScales) {
            smoothAddr = reinterpret_cast<__local_mem__ UpdatesType*>(smoothLocal.GetPhyAddr());
        }
        __local_mem__ int8_t* outputAddr = reinterpret_cast<__local_mem__ int8_t*>(outputLocal.GetPhyAddr());
        __local_mem__ float* scaleAddr = reinterpret_cast<__local_mem__ float*>(scaleLocal.GetPhyAddr());

        __VEC_SCOPE__
        {
            Reg::RegTensor<UpdatesType> inputB16;
            Reg::RegTensor<UpdatesType> smoothB16;
            Reg::RegTensor<float> inputFp32;
            Reg::RegTensor<float> smoothFp32;
            Reg::RegTensor<float> multiplier;
            Reg::RegTensor<float> quantizedFp32;
            Reg::RegTensor<int16_t> quantizedInt16;
            Reg::RegTensor<half> quantizedFp16;
            Reg::RegTensor<int8_t> quantizedInt8;
            Reg::MaskReg mask;
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(multiplier, scaleAddr + 1);
            uint32_t remaining = count;
            const uint16_t loops = static_cast<uint16_t>((count + VECTOR_LENGTH_FP32 - 1) / VECTOR_LENGTH_FP32);
            for (uint16_t loop = 0; loop < loops; ++loop) {
                mask = Reg::UpdateMask<float>(remaining);
                Reg::DataCopy<UpdatesType, Reg::LoadDist::DIST_UNPACK_B16>(inputB16,
                                                                           updatesAddr + loop * VECTOR_LENGTH_FP32);
                Reg::Cast<float, UpdatesType, CAST_B16_TO_FP32>(inputFp32, inputB16, mask);
                if constexpr (HasSmoothScales) {
                    Reg::DataCopy<UpdatesType, Reg::LoadDist::DIST_UNPACK_B16>(smoothB16,
                                                                               smoothAddr + loop * VECTOR_LENGTH_FP32);
                    Reg::Cast<float, UpdatesType, CAST_B16_TO_FP32>(smoothFp32, smoothB16, mask);
                    Reg::Mul(inputFp32, inputFp32, smoothFp32, mask);
                }
                Reg::Mul(quantizedFp32, inputFp32, multiplier, mask);
                Reg::Cast<int16_t, float, CAST_FP32_TO_INT16>(quantizedInt16, quantizedFp32, mask);
                Reg::Cast<half, int16_t, CAST_INT16_TO_FP16>(quantizedFp16, quantizedInt16, mask);
                Reg::Cast<int8_t, half, CAST_FP16_TO_INT8>(quantizedInt8, quantizedFp16, mask);
                Reg::DataCopy<int8_t, Reg::StoreDist::DIST_PACK4_B32>(outputAddr + loop * VECTOR_LENGTH_FP32,
                                                                      quantizedInt8, mask);
            }
        }

        outputQueue_.EnQue(outputLocal);
    }

    __aicore__ inline void CopyOut(int64_t outputOffset, int64_t count)
    {
        LocalTensor<int8_t> outputLocal = outputQueue_.DeQue<int8_t>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(int8_t)), 0, 0, 0};
        DataCopyPad(varGm_[outputOffset], outputLocal, copyParams);
        outputQueue_.FreeTensor(outputLocal);
    }

    __aicore__ inline int64_t Min(int64_t lhs, int64_t rhs) const { return lhs < rhs ? lhs : rhs; }

protected:
    static constexpr Reg::DivSpecificMode DIV_MODE = {Reg::MaskMergeMode::ZEROING, true};
    static constexpr Reg::CastTrait CAST_B16_TO_FP32 = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                        Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait CAST_FP32_TO_INT16 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                                          Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait CAST_INT16_TO_FP16 = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                          Reg::MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};
    static constexpr Reg::CastTrait CAST_FP16_TO_INT8 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                                         Reg::MaskMergeMode::ZEROING, RoundMode::CAST_TRUNC};

    TPipe pipe_;
    TQue<QuePosition::VECIN, QUEUE_DEPTH> updatesQueue_;
    TQue<QuePosition::VECIN, QUEUE_DEPTH> smoothScalesQueue_;
    TQue<QuePosition::VECIN, QUEUE_DEPTH> indicesQueue_;
    TQue<QuePosition::VECOUT, QUEUE_DEPTH> outputQueue_;
    TBuf<TPosition::VECCALC> scaleBuffer_;
    TBuf<TPosition::VECCALC> scaleOutBuffer_;
    int64_t pendingScaleGmOffset_ = -1;
    int64_t pendingScaleCount_ = 0;
    bool smoothLoaded_ = false;
    LocalTensor<UpdatesType> smoothPersistLocal_;
    GlobalTensor<int8_t> varGm_;
    GlobalTensor<float> varScaleGm_;
    GlobalTensor<IndicesType> indicesGm_;
    GlobalTensor<UpdatesType> updatesGm_;
    GlobalTensor<UpdatesType> smoothScalesGm_;
    const DynamicQuantUpdateScatterRegbaseTilingData* tiling_ = nullptr;
    int64_t blockIdx_ = 0;
    int64_t cachedUpdateBatchIndex_ = -1;
    int64_t cachedOutputBatchIndex_ = 0;
    int64_t cachedOutputAxisIndex_ = 0;
};

// Segment-parallel software-pipelined variant, used ONLY for the few-group large-tail
// shapes selected by the tiling (innerLoopFullRpt==1). It derives from the base kernel
// (whose logic is left unchanged) and overrides Init/Process to add the cross-segment
// software pipeline. Normal shapes never instantiate this class.
template <typename IndicesType, typename UpdatesType, bool HasSmoothScales>
class DynamicQuantUpdateScatterRegbasePipelined
    : public DynamicQuantUpdateScatterRegbase<IndicesType, UpdatesType, HasSmoothScales> {
public:
    using Base = DynamicQuantUpdateScatterRegbase<IndicesType, UpdatesType, HasSmoothScales>;

    __aicore__ inline void Init(GM_ADDR var, GM_ADDR varScale, GM_ADDR indices, GM_ADDR updates, GM_ADDR smoothScales,
                                const DynamicQuantUpdateScatterRegbaseTilingData* tiling)
    {
        Base::Init(var, varScale, indices, updates, smoothScales, tiling);
        const uint32_t tileElements = static_cast<uint32_t>(tiling->innerLoopEle);
        this->pipe_.InitBuffer(pipeUpdatesQ_, PIPE_QUEUE_DEPTH, tileElements * sizeof(UpdatesType));
    }

    __aicore__ inline void Process()
    {
        if (this->blockIdx_ >= this->tiling_->coreNum) {
            return;
        }
        const int64_t segStart = this->blockIdx_ * this->tiling_->eachCoreBsNum;
        const int64_t segCount = this->blockIdx_ == this->tiling_->coreNum - 1 ? this->tiling_->lastCoreBsNum :
                                                                                 this->tiling_->eachCoreBsNum;
        if (this->tiling_->varOrigLastDimSize <= this->tiling_->innerLoopEle) {
            ProcessGroupSingleTilePipelined(segStart, segCount);
        } else {
            for (int64_t i = 0; i < segCount; ++i) {
                this->ProcessSegment(segStart + i);
            }
        }
    }

private:
    static constexpr uint32_t PIPE_QUEUE_DEPTH = 2;
    TQue<QuePosition::VECIN, PIPE_QUEUE_DEPTH> pipeUpdatesQ_;

    __aicore__ inline void ProcessGroupSingleTilePipelined(int64_t segmentStart, int64_t numSegs)
    {
        const int64_t rowLength = this->tiling_->varOrigLastDimSize;
        const uint32_t count = static_cast<uint32_t>(rowLength);
        LocalTensor<UpdatesType> smoothLocal;
        if constexpr (HasSmoothScales) {
            LoadSmooth();
            smoothLocal = this->smoothScalesQueue_.template DeQue<UpdatesType>();
        }
        CopyInUpdates(segmentStart * rowLength, count);
        for (int64_t i = 0; i < numSegs; ++i) {
            if (i + 1 < numSegs) {
                CopyInUpdates((segmentStart + i + 1) * rowLength, count);
            }
            int64_t outputOffset = 0;
            if (!this->GetOutputOffset(segmentStart + i, outputOffset)) {
                DropUpdates();
                continue;
            }
            this->InitMaxValue();
            LocalTensor<UpdatesType> updatesLocal = pipeUpdatesQ_.template DeQue<UpdatesType>();
            this->template AccumulateMaxFromLocal<false>(updatesLocal, smoothLocal, count);
            this->FinalizeScale();
            this->CopyScaleOut(outputOffset / rowLength);
            this->QuantizeFromLocal(updatesLocal, smoothLocal, count);
            pipeUpdatesQ_.FreeTensor(updatesLocal);
            this->CopyOut(outputOffset, count);
        }
        if constexpr (HasSmoothScales) {
            this->smoothScalesQueue_.FreeTensor(smoothLocal);
        }
    }

    __aicore__ inline void CopyInUpdates(int64_t updateOffset, int64_t count)
    {
        LocalTensor<UpdatesType> updatesLocal = pipeUpdatesQ_.template AllocTensor<UpdatesType>();
        const uint32_t blockElements = BLOCK_BYTES / sizeof(UpdatesType);
        const uint8_t rightPadding = static_cast<uint8_t>((blockElements - count % blockElements) % blockElements);
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(UpdatesType)), 0, 0, 0};
        DataCopyPadExtParams<UpdatesType> padParams{true, 0, rightPadding, static_cast<UpdatesType>(0)};
        DataCopyPad(updatesLocal, this->updatesGm_[updateOffset], copyParams, padParams);
        pipeUpdatesQ_.EnQue(updatesLocal);
    }

    __aicore__ inline void DropUpdates()
    {
        LocalTensor<UpdatesType> updatesLocal = pipeUpdatesQ_.template DeQue<UpdatesType>();
        pipeUpdatesQ_.FreeTensor(updatesLocal);
    }

    __aicore__ inline void LoadSmooth()
    {
        LocalTensor<UpdatesType> s = this->smoothScalesQueue_.template AllocTensor<UpdatesType>();
        const int64_t n = this->tiling_->varOrigLastDimSize;
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(n * sizeof(UpdatesType)), 0, 0, 0};
        DataCopyPadExtParams<UpdatesType> padParams{true, 0, 0, static_cast<UpdatesType>(0)};
        DataCopyPad(s, this->smoothScalesGm_[0], copyParams, padParams);
        this->smoothScalesQueue_.EnQue(s);
    }
};
} // namespace DynamicQuantUpdateScatterND

#endif // DYNAMIC_QUANT_UPDATE_SCATTER_REGBASE_H
