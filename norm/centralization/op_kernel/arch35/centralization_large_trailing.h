/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_NORM_CENTRALIZATION_LARGE_TRAILING_H_
#define OPS_NORM_CENTRALIZATION_LARGE_TRAILING_H_
#include "kernel_operator.h"
#include "../../norm_common/reduce_common_regbase.h"
#include "centralization_compensated_sum.h"
#include "centralization_exact_sum.h"
#include "centralization_tiling_data.h"

namespace Centralization {
using namespace AscendC;

template <typename T>
class LargeTrailing {
public:
    __aicore__ inline LargeTrailing(TPipe* pipe, const CentralizationTilingData* tiling) : pipe_(pipe), tiling_(tiling)
    {}

    __aicore__ inline void Init(__gm__ uint8_t* x, __gm__ uint8_t* y, __gm__ uint8_t* workspace)
    {
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));
        workspaceGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
        pipe_->InitBuffer(inQueue_, 2, tiling_->largeTrailingInputBufferBytes);
        pipe_->InitBuffer(outQueue_, 2, tiling_->largeTrailingOutputBufferBytes);
        pipe_->InitBuffer(calcBuf_, tiling_->largeTrailingCalcBufferBytes);
        pipe_->InitBuffer(meanBuf_, tiling_->largeTrailingMeanBufferBytes);
        pipe_->InitBuffer(sumBuf_, 128);
        eventMte2ToV_ = static_cast<event_t>(pipe_->FetchEventID(HardEvent::MTE2_V));
        eventVToS_ = static_cast<event_t>(pipe_->FetchEventID(HardEvent::V_S));
        eventSToMte3_ = static_cast<event_t>(pipe_->FetchEventID(HardEvent::S_MTE3));
        eventMte3ToMte2_ = static_cast<event_t>(pipe_->FetchEventID(HardEvent::MTE3_MTE2));
        eventMte2ToS_ = static_cast<event_t>(pipe_->FetchEventID(HardEvent::MTE2_S));
        // Larger tiles amortize queue and residual-fold costs when each core owns many complete tiles.
        constexpr int64_t largeTile = 4 * kBaseTileElements;
        if (tiling_->rowParallel == 0 && tiling_->reduceCount / tiling_->coresPerRow >= 4 * largeTile &&
            tiling_->largeTrailingCalcBufferBytes >= largeTile * sizeof(float)) {
            tileElements_ = largeTile;
        }
        InitScale();
    }

    __aicore__ inline void Process()
    {
        const uint32_t core = GetBlockIdx();
        const uint32_t cores = GetBlockNum();
        if (tiling_->rowParallel != 0) {
            ProcessRowParallel(core, cores);
            return;
        }
        ProcessMultiCoreReduce(core, cores);
    }

private:
    static constexpr int64_t kBaseTileElements = 1024;
    int64_t tileElements_ = kBaseTileElements;
    static constexpr int64_t kWorkspaceElements = 32 / sizeof(float);
    static constexpr uint16_t kMaxAccSlots = 16;
    // In a partial record this flag marks an exact sum pair. In a mean record it marks original input units.
    static constexpr uint32_t kExactFlagOffset = 2;
    static constexpr bool kUseCompensatedReduce = IsSameType<T, float>::value || IsSameType<T, half>::value;

    struct CompensatedSum {
        float sum;
        float correction;
        bool exact = true;
    };

    // Power-of-two scaling leaves headroom for partial sums. The regular path centers in scaled units.
    // Exact recovery produces a mean in original input units and centers the original input directly.
    float inputScale_ = 1.0f;
    float outputScale_ = 1.0f;
    uint32_t scaleShift_ = 1;

    __aicore__ inline void InitScale()
    {
        uint64_t power = 1;
        const uint64_t reduceCount = static_cast<uint64_t>(tiling_->reduceCount);
        while (power < reduceCount) {
            power <<= 1;
            ++scaleShift_;
        }
        power <<= 1; // 1 bit headroom
        inputScale_ = 1.0f / static_cast<float>(power);
        outputScale_ = static_cast<float>(power);
    }

    __aicore__ inline int64_t Min(int64_t lhs, int64_t rhs) const { return lhs < rhs ? lhs : rhs; }

    __aicore__ inline int64_t AlignToBlock(int64_t elements) const
    {
        constexpr int64_t blockElements = 32 / sizeof(T);
        return (elements + blockElements - 1) / blockElements * blockElements;
    }

    __aicore__ inline int64_t WorkspaceStride() const
    {
        return tiling_->alignedCoresPerRow > 0 ? tiling_->alignedCoresPerRow : kWorkspaceElements;
    }

    __aicore__ inline uint64_t WorkspaceOffset(int64_t row, int64_t slot) const
    {
        return static_cast<uint64_t>((row * WorkspaceStride() + slot) * kWorkspaceElements);
    }

    __aicore__ inline float Abs(float value) const { return value < 0.0f ? -value : value; }

    template <bool CheckExact = false>
    __aicore__ inline bool AddCompensated(CompensatedSum& acc, float value) const
    {
        const float next = acc.sum + value;
        if (!(Abs(next) <= 3.4028235e38f)) {
            acc.sum = next;
            acc.correction = 0.0f;
            return false;
        }
        const float residual = Abs(acc.sum) >= Abs(value) ? (acc.sum - next) + value : (value - next) + acc.sum;
        const float oldCorrection = acc.correction;
        acc.correction += residual;
        acc.sum = next;
        if constexpr (CheckExact) {
            // If rounding lost any bits, subtracting the larger operand cannot recover the smaller one.
            volatile float rounded = acc.correction;
            return rounded - oldCorrection == residual && rounded - residual == oldCorrection;
        }
        return true;
    }

    struct MeanHiLo {
        float hi;
        float lo;
        bool raw = false;
    };

    __aicore__ inline void MergeTile(CompensatedSum& destination, const CompensatedSum& source)
    {
        constexpr bool check = IsSameType<T, float>::value;
        const bool highExact = AddCompensated<check>(destination, source.sum);
        const bool lowExact = AddCompensated<check>(destination, source.correction);
        if constexpr (check) {
            destination.exact = destination.exact && source.exact && highExact && lowExact;
        }
    }

    __aicore__ inline void CollectExactRow(int64_t row, CentralizationExactSum& exact)
    {
        const int64_t count = tiling_->reduceCount;
        const int64_t base = RowBase(row);
        const int64_t cores = tiling_->rowParallel == 0 ? tiling_->coresPerRow : 1;
        const int64_t chunks = (count - 1) / tileElements_ + 1;
        for (int64_t core = 0; core < cores; ++core) {
            if (tiling_->rowParallel == 0) {
                LocalTensor<float> record = LoadWorkspaceTensor(row, core);
                const bool complete = record.GetValue(kExactFlagOffset) != 0.0f;
                if (complete) {
                    exact.Add(record.GetValue(0), scaleShift_);
                    exact.Add(record.GetValue(1), scaleShift_);
                }
                inQueue_.FreeTensor(record);
                if (complete) {
                    continue;
                }
            }
            // Recover only the tiles of a core whose partial sum could not retain the full residual.
            for (int64_t chunk = core; chunk < chunks; chunk += cores) {
                const int64_t col = chunk * tileElements_;
                const int64_t valid = Min(tileElements_, count - col);
                const CompensatedSum tile = ReduceTileCompensated(base + col, valid);
                if (tile.exact) {
                    exact.Add(tile.sum, scaleShift_);
                    exact.Add(tile.correction, scaleShift_);
                    continue;
                }
                // A rounded tile pair cannot recover the lost bits even in an exact accumulator.
                CopyInReduceTile(base + col, valid);
                LocalTensor<T> raw = inQueue_.DeQue<T>();
                SetFlag<HardEvent::MTE2_S>(eventMte2ToS_);
                WaitFlag<HardEvent::MTE2_S>(eventMte2ToS_);
                for (int64_t i = 0; i < valid; ++i) {
                    exact.Add(static_cast<float>(raw.GetValue(i)));
                }
                inQueue_.FreeTensor(raw);
            }
        }
    }

    __aicore__ inline MeanHiLo FinalizeMeanHiLo(const CompensatedSum& acc, int64_t row)
    {
        const int64_t count = tiling_->reduceCount;
        const float n = static_cast<float>(count);
        MeanHiLo out;
        out.hi = (acc.sum + acc.correction) / n;
        constexpr float kMaxFinite = 3.4028235e38f;
        if (!(out.hi <= kMaxFinite && out.hi >= -kMaxFinite)) {
            out.lo = 0.0f;
            return out;
        }
        const float r = MeanProductResidual(out.hi, n, acc.sum);
        // Recover the low part of the integer divisor after FP32 rounding.
        const float countLo = static_cast<float>(count - static_cast<int64_t>(n));
        const float remainder = (r + acc.correction) - out.hi * countLo;
        out.lo = remainder / n;
        if constexpr (IsSameType<T, float>::value) {
            constexpr float kLargeMeanLimit = 1.0e20f;
            // A nonzero remainder can lose significant bits during division in scaled coordinates.
            // Recover the mean in input units before centering the row.
            const bool subnormalLow = remainder != 0.0f && Abs(out.lo) < 0x1p-126f;
            if (!acc.exact || Abs(out.hi) > kLargeMeanLimit || subnormalLow) {
                CentralizationExactSum exact{};
                if (acc.exact) {
                    exact.Add(acc.sum, scaleShift_);
                    exact.Add(acc.correction, scaleShift_);
                } else {
                    CollectExactRow(row, exact);
                }
                exact.Mean(count, out.hi, out.lo);
                out.raw = true;
                return out;
            }
        }
        return out;
    }

    __aicore__ inline int64_t RowBase(int64_t row) const { return row * tiling_->reduceCount; }

    __aicore__ inline void CopyIn(LocalTensor<T>& input, int64_t offset, int64_t validElements)
    {
        const int64_t alignedElements = AlignToBlock(validElements);
        DataCopyExtParams copy{1, static_cast<uint32_t>(validElements * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{true, 0, static_cast<uint8_t>(alignedElements - validElements), static_cast<T>(0)};
        DataCopyPad(input, xGm_[static_cast<uint64_t>(offset)], copy, pad);
    }

    __aicore__ inline void CopyInReduceTile(int64_t offset, int64_t validElements)
    {
        LocalTensor<T> input = inQueue_.AllocTensor<T>();
        CopyIn(input, offset, validElements);
        inQueue_.EnQue(input);
    }

    __aicore__ inline float ComputeReduceTile(int64_t validElements)
    {
        const int64_t alignedElements = AlignToBlock(validElements);
        LocalTensor<T> input = inQueue_.DeQue<T>();
        LocalTensor<float> calc = calcBuf_.Get<float>();
        if constexpr (IsSameType<T, float>::value) {
            DataCopy(calc, input, static_cast<uint32_t>(alignedElements));
            SetFlag<HardEvent::MTE2_V>(eventMte2ToV_);
            WaitFlag<HardEvent::MTE2_V>(eventMte2ToV_);
        } else {
            Cast(calc, input, RoundMode::CAST_NONE, static_cast<uint32_t>(alignedElements));
            PipeBarrier<PIPE_V>();
        }

        Muls(calc, calc, inputScale_, static_cast<uint32_t>(alignedElements));
        PipeBarrier<PIPE_V>();
        LocalTensor<float> sum = sumBuf_.Get<float>();
        uint32_t srcShape[2] = {1, static_cast<uint32_t>(alignedElements)};
        ReduceSum<float, Pattern::Reduce::AR, true>(sum, calc, srcShape, true);
        SetFlag<HardEvent::V_S>(eventVToS_);
        WaitFlag<HardEvent::V_S>(eventVToS_);
        const float value = sum.GetValue(0);
        inQueue_.FreeTensor(input);
        return value;
    }

    __aicore__ inline float ReduceTile(int64_t offset, int64_t validElements)
    {
        CopyInReduceTile(offset, validElements);
        return ComputeReduceTile(validElements);
    }

    __aicore__ inline CompensatedSum ComputeReduceTileCompensated(int64_t validElements)
    {
        const int64_t alignedElements = AlignToBlock(validElements);
        LocalTensor<T> input = inQueue_.DeQue<T>();
        LocalTensor<float> calc = calcBuf_.Get<float>();
        if constexpr (IsSameType<T, float>::value) {
            DataCopy(calc, input, static_cast<uint32_t>(alignedElements));
            SetFlag<HardEvent::MTE2_V>(eventMte2ToV_);
            WaitFlag<HardEvent::MTE2_V>(eventMte2ToV_);
        } else {
            Cast(calc, input, RoundMode::CAST_NONE, static_cast<uint32_t>(alignedElements));
            PipeBarrier<PIPE_V>();
        }

        Muls(calc, calc, inputScale_, static_cast<uint32_t>(alignedElements));
        PipeBarrier<PIPE_V>();
        LocalTensor<float> sum = sumBuf_.Get<float>();
        if constexpr (IsSameType<T, float>::value) {
            auto* source = (__local_mem__ float*)input.GetPhyAddr();
            ReduceTileWithResidual<true>(calc, sum, static_cast<uint32_t>(validElements), source, outputScale_);
        } else {
            ReduceTileWithResidual(calc, sum, static_cast<uint32_t>(validElements));
        }
        SetFlag<HardEvent::V_S>(eventVToS_);
        WaitFlag<HardEvent::V_S>(eventVToS_);
        const float high = sum.GetValue(0);
        const float low = Abs(high) <= 3.4028235e38f ? sum.GetValue(kWorkspaceElements) : 0.0f;
        CompensatedSum partial{high, low};
        if constexpr (IsSameType<T, float>::value) {
            partial.exact = sum.GetValue(2 * kResidualOffset) == 0.0f;
        }
        inQueue_.FreeTensor(input);
        return partial;
    }

    __aicore__ inline CompensatedSum ReduceTileCompensated(int64_t offset, int64_t validElements)
    {
        CopyInReduceTile(offset, validElements);
        return ComputeReduceTileCompensated(validElements);
    }

    __aicore__ inline float ReduceRowSingleCore(int64_t row)
    {
        const int64_t chunkCount = (tiling_->reduceCount + tileElements_ - 1) / tileElements_;
        const int64_t rowBase = RowBase(row);
        const uint16_t numSlots = static_cast<uint16_t>(
            (tiling_->numAccSlots > 0 && tiling_->numAccSlots <= kMaxAccSlots) ? tiling_->numAccSlots : 1);
        float slots[kMaxAccSlots] = {0.0f};
        uint16_t slot = 0;
        for (int64_t chunk = 0; chunk < chunkCount; ++chunk) {
            const int64_t col = chunk * tileElements_;
            const int64_t validElements = Min(tileElements_, tiling_->reduceCount - col);
            slots[slot] += ReduceTile(rowBase + col, validElements);
            slot = static_cast<uint16_t>((slot + 1 == numSlots) ? 0 : (slot + 1));
        }
        for (uint16_t active = numSlots; active > 1; active = static_cast<uint16_t>(active / 2)) {
            const uint16_t half = static_cast<uint16_t>(active / 2);
            for (uint16_t g = 0; g < half; ++g) {
                slots[g] += slots[g + half];
            }
        }
        return slots[0] / static_cast<float>(tiling_->reduceCount);
    }

    __aicore__ inline MeanHiLo ReduceRowSingleCoreCompensated(int64_t row)
    {
        const int64_t chunkCount = (tiling_->reduceCount + tileElements_ - 1) / tileElements_;
        const int64_t rowBase = RowBase(row);
        const uint16_t numSlots = static_cast<uint16_t>(
            (tiling_->numAccSlots > 0 && tiling_->numAccSlots <= kMaxAccSlots) ? tiling_->numAccSlots : 1);
        CompensatedSum slots[kMaxAccSlots];
        for (uint16_t i = 0; i < kMaxAccSlots; ++i) {
            slots[i] = CompensatedSum{0.0f, 0.0f};
        }
        uint16_t slot = 0;
        for (int64_t chunk = 0; chunk < chunkCount; ++chunk) {
            const int64_t col = chunk * tileElements_;
            const int64_t validElements = Min(tileElements_, tiling_->reduceCount - col);
            const CompensatedSum tilePartial = ReduceTileCompensated(rowBase + col, validElements);
            MergeTile(slots[slot], tilePartial);
            slot = static_cast<uint16_t>((slot + 1 == numSlots) ? 0 : (slot + 1));
        }
        for (uint16_t active = numSlots; active > 1; active = static_cast<uint16_t>(active / 2)) {
            const uint16_t half = static_cast<uint16_t>(active / 2);
            for (uint16_t g = 0; g < half; ++g) {
                MergeTile(slots[g], slots[g + half]);
            }
        }
        return FinalizeMeanHiLo(slots[0], row);
    }

    __aicore__ inline void CopyInTile(int64_t offset, int64_t validElements)
    {
        LocalTensor<T> input = inQueue_.AllocTensor<T>();
        CopyIn(input, offset, validElements);
        inQueue_.EnQue(input);
    }

    __aicore__ inline void ComputeTile(int64_t validElements, float meanHi, float meanLo, bool raw = false)
    {
        const int64_t alignedElements = AlignToBlock(validElements);
        LocalTensor<T> input = inQueue_.DeQue<T>();

        LocalTensor<float> calc = calcBuf_.Get<float>();
        if constexpr (IsSameType<T, float>::value) {
            DataCopy(calc, input, static_cast<uint32_t>(alignedElements));
            SetFlag<HardEvent::MTE2_V>(eventMte2ToV_);
            WaitFlag<HardEvent::MTE2_V>(eventMte2ToV_);
        } else {
            Cast(calc, input, RoundMode::CAST_NONE, static_cast<uint32_t>(alignedElements));
            PipeBarrier<PIPE_V>();
        }

        if (!raw) {
            Muls(calc, calc, inputScale_, static_cast<uint32_t>(alignedElements));
            PipeBarrier<PIPE_V>();
        }
        CenterScaledTile(calc, alignedElements, meanHi, meanLo, raw);
        inQueue_.FreeTensor(input);
    }

    __aicore__ inline void CenterScaledTile(LocalTensor<float>& calc, int64_t alignedElements, float meanHi,
                                            float meanLo, bool raw = false)
    {
        if constexpr (IsSameType<T, float>::value) {
            using namespace AscendC::Reg;
            constexpr uint32_t lanes = NormCommon::V_LENGTH;
            const uint16_t blocks = static_cast<uint16_t>((alignedElements + lanes - 1) / lanes);
            const float scale = raw ? 1.0f : outputScale_;
            const uint32_t count = static_cast<uint32_t>(alignedElements);
            __local_mem__ float* addr = (__local_mem__ float*)calc.GetPhyAddr();
            __VEC_SCOPE__
            {
                MaskReg full = CreateMask<float, MaskPattern::ALL>();
                RegTensor<float> negativeHi;
                RegTensor<float> low;
                Duplicate(negativeHi, -meanHi, full);
                Duplicate(low, meanLo, full);
                uint32_t remaining = count;
                for (uint16_t block = 0; block < blocks; ++block) {
                    MaskReg active = UpdateMask<float>(remaining);
                    RegTensor<float> value;
                    LoadAlign(value, addr + block * lanes);
                    SubtractMeanWithResidual(value, negativeHi, low, active);
                    Muls(value, value, scale, active);
                    StoreAlign(addr + block * lanes, value, active);
                }
            }
        } else {
            LocalTensor<float> meanTensor = meanBuf_.Get<float>();
            Duplicate(meanTensor, meanHi, static_cast<int32_t>(alignedElements));
            PipeBarrier<PIPE_V>();
            Sub(calc, calc, meanTensor, static_cast<uint32_t>(alignedElements));
            PipeBarrier<PIPE_V>();
            Duplicate(meanTensor, meanLo, static_cast<int32_t>(alignedElements));
            PipeBarrier<PIPE_V>();
            Sub(calc, calc, meanTensor, static_cast<uint32_t>(alignedElements));
            PipeBarrier<PIPE_V>();
            Muls(calc, calc, outputScale_, static_cast<uint32_t>(alignedElements));
        }
        PipeBarrier<PIPE_V>();

        LocalTensor<T> output = outQueue_.AllocTensor<T>();
        if constexpr (IsSameType<T, float>::value) {
            DataCopy(output, calc, static_cast<uint32_t>(alignedElements));
        } else {
            Cast(output, calc, RoundMode::CAST_ROUND, static_cast<uint32_t>(alignedElements));
        }
        PipeBarrier<PIPE_V>();
        outQueue_.EnQue(output);
    }

    __aicore__ inline void CopyOutTile(int64_t offset, int64_t validElements)
    {
        LocalTensor<T> output = outQueue_.DeQue<T>();

        DataCopyExtParams copy{1, static_cast<uint32_t>(validElements * sizeof(T)), 0, 0, 0};
        DataCopyPad(yGm_[static_cast<uint64_t>(offset)], output, copy);
        outQueue_.FreeTensor(output);
    }

    __aicore__ inline void SubtractRowSingleCore(int64_t row, float meanHi, float meanLo, bool raw = false)
    {
        const int64_t chunkCount = (tiling_->reduceCount + tileElements_ - 1) / tileElements_;
        const int64_t rowBase = RowBase(row);
        for (int64_t stage = 0; stage < chunkCount + 2; ++stage) {
            if (stage < chunkCount) {
                const int64_t chunk = stage;
                const int64_t col = chunk * tileElements_;
                const int64_t validElements = Min(tileElements_, tiling_->reduceCount - col);
                CopyInTile(rowBase + col, validElements);
            }
            if (stage >= 1 && (stage - 1) < chunkCount) {
                const int64_t chunk = stage - 1;
                const int64_t col = chunk * tileElements_;
                const int64_t validElements = Min(tileElements_, tiling_->reduceCount - col);
                ComputeTile(validElements, meanHi, meanLo, raw);
            }
            if (stage >= 2 && (stage - 2) < chunkCount) {
                const int64_t chunk = stage - 2;
                const int64_t col = chunk * tileElements_;
                const int64_t validElements = Min(tileElements_, tiling_->reduceCount - col);
                CopyOutTile(rowBase + col, validElements);
            }
        }
    }

    __aicore__ inline float PartialReduceRow(int64_t row, uint32_t localCore, uint32_t coresPerRow)
    {
        const int64_t chunkCount = (tiling_->reduceCount + tileElements_ - 1) / tileElements_;
        const int64_t rowBase = RowBase(row);
        float partial = 0.0f;
        for (int64_t chunk = static_cast<int64_t>(localCore); chunk < chunkCount;
             chunk += static_cast<int64_t>(coresPerRow)) {
            const int64_t col = chunk * tileElements_;
            const int64_t validElements = Min(tileElements_, tiling_->reduceCount - col);
            partial += ReduceTile(rowBase + col, validElements);
        }
        return partial;
    }

    __aicore__ inline void StorePartialRowCompensated(int64_t row, uint32_t localCore, uint32_t coresPerRow)
    {
        const int64_t chunkCount = (tiling_->reduceCount + tileElements_ - 1) / tileElements_;
        const int64_t rowBase = RowBase(row);
        CompensatedSum partial{0.0f, 0.0f};
        for (int64_t chunk = static_cast<int64_t>(localCore); chunk < chunkCount;
             chunk += static_cast<int64_t>(coresPerRow)) {
            const int64_t col = chunk * tileElements_;
            const int64_t validElements = Min(tileElements_, tiling_->reduceCount - col);
            const CompensatedSum tilePartial = ReduceTileCompensated(rowBase + col, validElements);
            MergeTile(partial, tilePartial);
        }
        StoreWorkspaceCompensated(row, localCore, partial, partial.exact);
    }

    __aicore__ inline void StoreWorkspaceValue(int64_t row, int64_t slot, float value)
    {
        LocalTensor<float> output = outQueue_.AllocTensor<float>();
        Duplicate(output, static_cast<float>(0.0f), static_cast<int32_t>(kWorkspaceElements));
        SetFlag<HardEvent::V_S>(eventVToS_);
        WaitFlag<HardEvent::V_S>(eventVToS_);
        output.SetValue(0, value);
        outQueue_.EnQue(output);
        output = outQueue_.DeQue<float>();
        SetFlag<HardEvent::S_MTE3>(eventSToMte3_);
        WaitFlag<HardEvent::S_MTE3>(eventSToMte3_);
        DataCopy(workspaceGm_[WorkspaceOffset(row, slot)], output, static_cast<uint32_t>(kWorkspaceElements));
        SetFlag<HardEvent::MTE3_MTE2>(eventMte3ToMte2_);
        WaitFlag<HardEvent::MTE3_MTE2>(eventMte3ToMte2_);
        outQueue_.FreeTensor(output);
    }

    __aicore__ inline void StoreWorkspaceCompensated(int64_t row, int64_t slot, CompensatedSum value,
                                                     bool complete = false)
    {
        LocalTensor<float> output = outQueue_.AllocTensor<float>();
        Duplicate(output, static_cast<float>(0.0f), static_cast<int32_t>(kWorkspaceElements));
        SetFlag<HardEvent::V_S>(eventVToS_);
        WaitFlag<HardEvent::V_S>(eventVToS_);
        output.SetValue(0, value.sum);
        output.SetValue(1, value.correction);
        if constexpr (IsSameType<T, float>::value) {
            output.SetValue(kExactFlagOffset, complete ? 1.0f : 0.0f);
        }
        outQueue_.EnQue(output);
        output = outQueue_.DeQue<float>();
        SetFlag<HardEvent::S_MTE3>(eventSToMte3_);
        WaitFlag<HardEvent::S_MTE3>(eventSToMte3_);
        DataCopy(workspaceGm_[WorkspaceOffset(row, slot)], output, static_cast<uint32_t>(kWorkspaceElements));
        SetFlag<HardEvent::MTE3_MTE2>(eventMte3ToMte2_);
        WaitFlag<HardEvent::MTE3_MTE2>(eventMte3ToMte2_);
        outQueue_.FreeTensor(output);
    }

    __aicore__ inline LocalTensor<float> LoadWorkspaceTensor(int64_t row, int64_t slot)
    {
        LocalTensor<float> input = inQueue_.AllocTensor<float>();
        DataCopy(input, workspaceGm_[WorkspaceOffset(row, slot)], static_cast<uint32_t>(kWorkspaceElements));
        inQueue_.EnQue(input);
        input = inQueue_.DeQue<float>();
        SetFlag<HardEvent::MTE2_S>(eventMte2ToS_);
        WaitFlag<HardEvent::MTE2_S>(eventMte2ToS_);
        return input;
    }

    __aicore__ inline void StoreWorkspaceMean(int64_t row, MeanHiLo mean)
    {
        StoreWorkspaceCompensated(row, 0, CompensatedSum{mean.hi, mean.lo}, mean.raw);
    }

    __aicore__ inline MeanHiLo LoadWorkspaceMean(int64_t row)
    {
        LocalTensor<float> record = LoadWorkspaceTensor(row, 0);
        const MeanHiLo mean{record.GetValue(0), record.GetValue(1), record.GetValue(kExactFlagOffset) != 0.0f};
        inQueue_.FreeTensor(record);
        return mean;
    }

    __aicore__ inline void FinalizeMeanRow(int64_t row)
    {
        const int64_t partialElements = tiling_->coresPerRow * kWorkspaceElements;
        LocalTensor<float> partials = calcBuf_.Get<float>();
        DataCopy(partials, workspaceGm_[WorkspaceOffset(row, 0)], static_cast<uint32_t>(partialElements));
        SetFlag<HardEvent::MTE2_V>(eventMte2ToV_);
        WaitFlag<HardEvent::MTE2_V>(eventMte2ToV_);
        PipeBarrier<PIPE_V>();
        LocalTensor<float> sum = sumBuf_.Get<float>();
        uint32_t srcShape[2] = {1, static_cast<uint32_t>(partialElements)};
        ReduceSum<float, Pattern::Reduce::AR, true>(sum, partials, srcShape, true);
        SetFlag<HardEvent::V_S>(eventVToS_);
        WaitFlag<HardEvent::V_S>(eventVToS_);
        const float mean = sum.GetValue(0) / static_cast<float>(tiling_->reduceCount);
        StoreWorkspaceMean(row, MeanHiLo{mean, 0.0f});
    }

    __aicore__ inline void FinalizeMeanRowCompensated(int64_t row)
    {
        CompensatedSum partial{0.0f, 0.0f};
        const int64_t slots = tiling_->coresPerRow;
        const int64_t capacity = tiling_->largeTrailingCalcBufferBytes / (kWorkspaceElements * sizeof(float));
        LocalTensor<float> values = calcBuf_.Get<float>();
        for (int64_t start = 0; start < slots; start += capacity) {
            const int64_t count = Min(capacity, slots - start);
            DataCopy(values, workspaceGm_[WorkspaceOffset(row, start)],
                     static_cast<uint32_t>(count * kWorkspaceElements));
            SetFlag<HardEvent::MTE2_S>(eventMte2ToS_);
            WaitFlag<HardEvent::MTE2_S>(eventMte2ToS_);
            for (int64_t i = 0; i < count; ++i) {
                const int64_t offset = i * kWorkspaceElements;
                const CompensatedSum core{values.GetValue(offset), values.GetValue(offset + 1),
                                          values.GetValue(offset + kExactFlagOffset) != 0.0f};
                MergeTile(partial, core);
            }
        }
        StoreWorkspaceMean(row, FinalizeMeanHiLo(partial, row));
    }

    __aicore__ inline void ProcessRowParallel(uint32_t core, uint32_t cores)
    {
        for (int64_t row = core; row < tiling_->groupCount; row += cores) {
            if constexpr (kUseCompensatedReduce) {
                if (tiling_->reduceCount <= tileElements_) {
                    const int64_t count = tiling_->reduceCount;
                    const int64_t offset = RowBase(row);
                    const CompensatedSum partial = ReduceTileCompensated(offset, count);
                    const MeanHiLo mean = FinalizeMeanHiLo(partial, row);
                    if (mean.raw) {
                        CopyInTile(offset, count);
                        ComputeTile(count, mean.hi, mean.lo, true);
                    } else {
                        // The residual reduction leaves the scaled input ready for the output pass.
                        LocalTensor<float> calc = calcBuf_.Get<float>();
                        CenterScaledTile(calc, AlignToBlock(count), mean.hi, mean.lo);
                    }
                    CopyOutTile(offset, count);
                    continue;
                }
                const MeanHiLo mean = ReduceRowSingleCoreCompensated(row);
                SubtractRowSingleCore(row, mean.hi, mean.lo, mean.raw);
            } else {
                const float mean = ReduceRowSingleCore(row);
                SubtractRowSingleCore(row, mean, 0.0f);
            }
        }
    }

    // 每个核以实际启动核数为步长遍历 (row, localCore) 任务，覆盖所有行的归约分片。
    __aicore__ inline void ProcessMultiCoreReduce(uint32_t core, uint32_t cores)
    {
        const uint32_t coresPerRow = static_cast<uint32_t>(tiling_->coresPerRow);
        const int64_t taskCount = tiling_->groupCount * static_cast<int64_t>(coresPerRow);
        const int64_t nCores = static_cast<int64_t>(cores);
        if constexpr (kUseCompensatedReduce) {
            for (int64_t task = static_cast<int64_t>(core); task < taskCount; task += nCores) {
                const uint32_t localCore = static_cast<uint32_t>(task % static_cast<int64_t>(coresPerRow));
                StorePartialRowCompensated(task / static_cast<int64_t>(coresPerRow), localCore, coresPerRow);
            }
            SyncAll();
            for (int64_t task = static_cast<int64_t>(core); task < taskCount; task += nCores) {
                if (task % static_cast<int64_t>(coresPerRow) == 0) {
                    FinalizeMeanRowCompensated(task / static_cast<int64_t>(coresPerRow));
                }
            }
            SyncAll();
            for (int64_t task = static_cast<int64_t>(core); task < taskCount; task += nCores) {
                const uint32_t localCore = static_cast<uint32_t>(task % static_cast<int64_t>(coresPerRow));
                SubtractRow(task / static_cast<int64_t>(coresPerRow), localCore, coresPerRow);
            }
        } else {
            for (int64_t task = static_cast<int64_t>(core); task < taskCount; task += nCores) {
                const uint32_t localCore = static_cast<uint32_t>(task % static_cast<int64_t>(coresPerRow));
                const float partial = PartialReduceRow(task / static_cast<int64_t>(coresPerRow), localCore,
                                                       coresPerRow);
                StoreWorkspaceValue(task / static_cast<int64_t>(coresPerRow), static_cast<int64_t>(localCore), partial);
            }
            SyncAll();
            for (int64_t task = static_cast<int64_t>(core); task < taskCount; task += nCores) {
                if (task % static_cast<int64_t>(coresPerRow) == 0) {
                    FinalizeMeanRow(task / static_cast<int64_t>(coresPerRow));
                }
            }
            SyncAll();
            for (int64_t task = static_cast<int64_t>(core); task < taskCount; task += nCores) {
                const uint32_t localCore = static_cast<uint32_t>(task % static_cast<int64_t>(coresPerRow));
                SubtractRow(task / static_cast<int64_t>(coresPerRow), localCore, coresPerRow);
            }
        }
    }

    __aicore__ inline void SubtractRow(int64_t row, uint32_t localCore, uint32_t coresPerRow)
    {
        const int64_t chunkCount = (tiling_->reduceCount + tileElements_ - 1) / tileElements_;
        const MeanHiLo mean = LoadWorkspaceMean(row);
        const int64_t rowBase = RowBase(row);
        const int64_t tileCount = (chunkCount - static_cast<int64_t>(localCore) + static_cast<int64_t>(coresPerRow) -
                                   1) /
                                  static_cast<int64_t>(coresPerRow);
        if (tileCount <= 0) {
            return;
        }
        for (int64_t stage = 0; stage < tileCount + 2; ++stage) {
            if (stage < tileCount) {
                const int64_t localTile = stage;
                const int64_t chunk = static_cast<int64_t>(localCore) + localTile * static_cast<int64_t>(coresPerRow);
                const int64_t col = chunk * tileElements_;
                const int64_t validElements = Min(tileElements_, tiling_->reduceCount - col);
                CopyInTile(rowBase + col, validElements);
            }
            if (stage >= 1 && (stage - 1) < tileCount) {
                const int64_t localTile = stage - 1;
                const int64_t chunk = static_cast<int64_t>(localCore) + localTile * static_cast<int64_t>(coresPerRow);
                const int64_t col = chunk * tileElements_;
                const int64_t validElements = Min(tileElements_, tiling_->reduceCount - col);
                ComputeTile(validElements, mean.hi, mean.lo, mean.raw);
            }
            if (stage >= 2 && (stage - 2) < tileCount) {
                const int64_t localTile = stage - 2;
                const int64_t chunk = static_cast<int64_t>(localCore) + localTile * static_cast<int64_t>(coresPerRow);
                const int64_t col = chunk * tileElements_;
                const int64_t validElements = Min(tileElements_, tiling_->reduceCount - col);
                CopyOutTile(rowBase + col, validElements);
            }
        }
    }

    TPipe* pipe_;
    const CentralizationTilingData* tiling_;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<float> workspaceGm_;
    TQue<QuePosition::VECIN, 2> inQueue_;
    TQue<QuePosition::VECOUT, 2> outQueue_;
    TBuf<TPosition::VECCALC> calcBuf_;
    TBuf<TPosition::VECCALC> meanBuf_;
    TBuf<TPosition::VECCALC> sumBuf_;
    event_t eventMte2ToV_{};
    event_t eventVToS_{};
    event_t eventSToMte3_{};
    event_t eventMte3ToMte2_{};
    event_t eventMte2ToS_{};
};
} // namespace Centralization
#endif
