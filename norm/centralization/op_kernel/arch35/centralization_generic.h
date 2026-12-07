/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_NORM_CENTRALIZATION_GENERIC_H_
#define OPS_NORM_CENTRALIZATION_GENERIC_H_
#include "kernel_operator.h"
#include "../../norm_common/reduce_common_regbase.h"
#include "centralization_compensated_sum.h"
#include "centralization_exact_sum.h"
#include "centralization_tiling_data.h"

namespace Centralization {
using namespace AscendC;
using AscendC::MicroAPI::CreateMask;
using AscendC::MicroAPI::MaskPattern;
using AscendC::MicroAPI::MaskReg;
using AscendC::MicroAPI::RegTensor;
using AscendC::MicroAPI::UpdateMask;
using NormCommon::V_LENGTH;
using NormCommon::NormCommonRegbase::LoadRegForDtype;
using NormCommon::NormCommonRegbase::StoreRegForDtype;

template <typename T, bool Extended = false>
class Generic {
public:
    __aicore__ inline Generic(TPipe* pipe, const CentralizationTilingData* tiling) : pipe_(pipe), tiling_(tiling) {}
    __aicore__ inline void Init(__gm__ uint8_t* x, __gm__ uint8_t* y, __gm__ uint8_t* workspace)
    {
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));
        workspaceGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
        const bool smallContiguous = tiling_->smallContiguous != 0;
        const bool largeContiguousSmallInner = tiling_->largeContiguousSmallInner != 0;
        const uint32_t queueDepth = (smallContiguous || largeContiguousSmallInner) ? 1U : 2U;
        pipe_->InitBuffer(inQueue_, queueDepth, tiling_->genericInputBufferBytes);
        pipe_->InitBuffer(outQueue_, queueDepth, tiling_->genericOutputBufferBytes);
        pipe_->InitBuffer(sumBuf_, tiling_->genericSumBufferBytes);
        eventMte2ToS_ = pipe_->FetchEventID(HardEvent::MTE2_S);
        eventVToS_ = pipe_->FetchEventID(HardEvent::V_S);
        eventSToMte3_ = pipe_->FetchEventID(HardEvent::S_MTE3);
        eventMte3ToMte2_ = pipe_->FetchEventID(HardEvent::MTE3_MTE2);
        eventSToV_ = pipe_->FetchEventID(HardEvent::S_V);
        eventVToMte3_ = pipe_->FetchEventID(HardEvent::V_MTE3);
    }

    __aicore__ inline int64_t GroupBase(int64_t group) const
    {
        if constexpr (Extended) {
            return ExtendedOffset(group, 0, tiling_->keepRank);
        }
        int64_t base = 0;
        int64_t value = group;
        for (int64_t i = 0; i < tiling_->keepRank; ++i) {
            int64_t coord = value / tiling_->keepIndexStrides[i];
            value %= tiling_->keepIndexStrides[i];
            base += coord * tiling_->keepStrides[i];
        }
        return base;
    }

    __aicore__ inline int64_t ReduceOffset(int64_t reduced) const
    {
        if constexpr (Extended) {
            return ExtendedOffset(reduced, tiling_->keepRank, tiling_->keepRank + tiling_->reduceRank);
        }
        int64_t offset = 0;
        int64_t value = reduced;
        for (int64_t i = 0; i < tiling_->reduceRank; ++i) {
            int64_t coord = value / tiling_->reduceIndexStrides[i];
            value %= tiling_->reduceIndexStrides[i];
            offset += coord * tiling_->reduceStrides[i];
        }
        return offset;
    }

    __aicore__ inline void Process()
    {
        const uint32_t core = GetBlockIdx();
        const uint32_t cores = GetBlockNum();
        if constexpr (Extended) {
            ProcessScalar(core, cores);
            return;
        }
        if (tiling_->smallContiguous != 0) {
            ProcessSmallContiguous(core, cores);
            return;
        }
        if (tiling_->largeContiguousSmallInner != 0) {
            ProcessLargeContiguousSmallInner(core, cores);
            return;
        }
        if (tiling_->contiguousGeneric != 0) {
            ProcessContiguous(core, cores);
            return;
        }
        if (tiling_->irregularVectorizable != 0) {
            ProcessIrregularVector(core, cores);
            return;
        }
        if (tiling_->largePath != 0) {
            ProcessLarge(core, cores);
            return;
        }
        if (tiling_->groupVector != 0) {
            ProcessGroupVector(core, cores);
            return;
        }
        ProcessScalar(core, cores);
    }

private:
    __aicore__ inline void ProcessScalar(uint32_t core, uint32_t cores)
    {
        if (tiling_->meanCache != 0) {
            ComputeMeanCache(core, cores);
            SyncAll();
            ProcessOutputBlocks(core, cores, true);
            return;
        }
        ProcessOutputBlocks(core, cores, false);
    }

    __aicore__ inline int64_t ExtendedOffset(int64_t index, int64_t begin, int64_t end) const
    {
        int64_t offset = 0;
        for (int64_t i = end - 1; i >= begin; --i) {
            const int64_t dim = tiling_->segmentData[i];
            offset += (index % dim) * tiling_->segmentData[kLayoutCapacity + i];
            index /= dim;
        }
        return offset;
    }

    static constexpr int64_t kLargeChunkElements = 256;
    static constexpr int64_t kMaxExactFp32Count = int64_t{1} << 24;
    static constexpr int64_t kOutputTileBytes = 2048;
    static constexpr uint16_t kMaxAccSlots = 16;
    bool localMeanTable_ = false;
    static constexpr int64_t kMaxIrregularScalarKeepTile = 16;

    __aicore__ inline int64_t Min(int64_t lhs, int64_t rhs) const { return lhs < rhs ? lhs : rhs; }

    __aicore__ inline int64_t AlignToBlock(int64_t elements) const
    {
        constexpr int64_t blockElements = 32 / sizeof(T);
        return (elements + blockElements - 1) / blockElements * blockElements;
    }

    // 不足一个向量的行按 32 字节对齐，其余按 V_LENGTH 个元素对齐。
    __aicore__ inline int64_t OptimalRowStride(int64_t validElements) const
    {
        return validElements < V_LENGTH ? AlignToBlock(validElements) : AlignToVector(validElements);
    }

    __aicore__ inline int64_t AlignToVector(int64_t elements) const
    {
        return (elements + V_LENGTH - 1) / V_LENGTH * V_LENGTH;
    }

    __aicore__ inline int64_t WorkspaceStride() const
    {
        return tiling_->alignedCoresPerRow > 0 ? tiling_->alignedCoresPerRow : 32 / sizeof(float);
    }

    __aicore__ inline int64_t WorkspaceSlot(int64_t group, int64_t slot) const
    {
        return group * WorkspaceStride() + slot;
    }

    __aicore__ inline int64_t ContiguousBase(int64_t outer, int64_t innerOffset) const
    {
        return outer * tiling_->reduceCount * tiling_->contiguousInnerCount + innerOffset;
    }

    __aicore__ inline int64_t IrregularKeepOuterBase(int64_t keepOuter) const
    {
        int64_t base = 0;
        int64_t value = keepOuter;
        for (int64_t i = 0; i < tiling_->irregularKeepOuterRank; ++i) {
            const int64_t coord = value / tiling_->irregularKeepOuterIndexStrides[i];
            value %= tiling_->irregularKeepOuterIndexStrides[i];
            base += coord * tiling_->keepStrides[i];
        }
        return base;
    }

    __aicore__ inline int64_t IrregularReduceOuterOffset(int64_t reduceOuter, int64_t* coords = nullptr) const
    {
        int64_t offset = 0;
        int64_t value = reduceOuter;
        for (int64_t i = 0; i < tiling_->irregularReduceOuterRank; ++i) {
            const int64_t coord = value / tiling_->irregularReduceOuterIndexStrides[i];
            value %= tiling_->irregularReduceOuterIndexStrides[i];
            if (coords != nullptr) {
                coords[i] = coord;
            }
            offset += coord * tiling_->reduceStrides[i];
        }
        return offset;
    }

    __aicore__ inline void AdvanceReduceOffset(int64_t& currentOffset, int64_t* coords, int64_t rank) const
    {
        for (int64_t i = rank - 1; i >= 0; --i) {
            ++coords[i];
            currentOffset += tiling_->reduceStrides[i];
            if (coords[i] < tiling_->reduceDims[i]) {
                break;
            }
            currentOffset -= coords[i] * tiling_->reduceStrides[i];
            coords[i] = 0;
        }
    }

    __aicore__ inline void CopyInContiguous(int64_t offset, int64_t validElements)
    {
        LocalTensor<T> input = inQueue_.AllocTensor<T>();
        const int64_t alignedElements = AlignToBlock(validElements);
        DataCopyExtParams copy{1, static_cast<uint32_t>(validElements * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{true, 0, static_cast<uint8_t>(alignedElements - validElements), static_cast<T>(0)};
        DataCopyPad(input, xGm_[static_cast<uint64_t>(offset)], copy, pad);
        inQueue_.EnQue(input);
    }

    __aicore__ inline void ZeroSumTileAt(LocalTensor<float>& sum, int64_t sumOffset, int64_t validElements)
    {
        __local_mem__ float* sumAddr = (__local_mem__ float*)sum.GetPhyAddr();
        const uint16_t loops = static_cast<uint16_t>((validElements + V_LENGTH - 1) / V_LENGTH);
        __VEC_SCOPE__
        {
            RegTensor<float> zeroReg;
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            for (uint16_t loop = 0; loop < loops; ++loop) {
                const uint32_t offset = static_cast<uint32_t>(loop) * V_LENGTH;
                const uint32_t remaining = static_cast<uint32_t>(validElements) - offset;
                uint32_t activeCount = remaining < V_LENGTH ? remaining : V_LENGTH;
                MaskReg pregLoop = activeCount == V_LENGTH ? pregFull : UpdateMask<float>(activeCount);
                Duplicate(zeroReg, static_cast<float>(0.0f), pregLoop);
                StoreRegForDtype<float>(sumAddr, zeroReg, pregLoop, static_cast<uint32_t>(sumOffset) + offset);
            }
        }
    }

    __aicore__ inline void ZeroSumTile(LocalTensor<float>& sum, int64_t validElements)
    {
        ZeroSumTileAt(sum, 0, validElements);
    }

    __aicore__ inline void AccumulateContiguousAt(LocalTensor<T>& input, LocalTensor<float>& sum, int64_t sumOffset,
                                                  int64_t validElements, int64_t inputOffset = 0)
    {
        __local_mem__ T* inputAddr = (__local_mem__ T*)input.GetPhyAddr();
        __local_mem__ float* sumAddr = (__local_mem__ float*)sum.GetPhyAddr();
        const uint16_t loops = static_cast<uint16_t>((validElements + V_LENGTH - 1) / V_LENGTH);
        __VEC_SCOPE__
        {
            RegTensor<float> xReg;
            RegTensor<float> sumReg;
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            for (uint16_t loop = 0; loop < loops; ++loop) {
                const uint32_t offset = static_cast<uint32_t>(loop) * V_LENGTH;
                const uint32_t remaining = static_cast<uint32_t>(validElements) - offset;
                uint32_t activeCount = remaining < V_LENGTH ? remaining : V_LENGTH;
                MaskReg pregLoop = activeCount == V_LENGTH ? pregFull : UpdateMask<float>(activeCount);
                LoadRegForDtype<T>(inputAddr, xReg, pregLoop, static_cast<uint32_t>(inputOffset) + offset);
                LoadRegForDtype<float>(sumAddr, sumReg, pregLoop, static_cast<uint32_t>(sumOffset) + offset);
                Add(sumReg, sumReg, xReg, pregLoop);
                StoreRegForDtype<float>(sumAddr, sumReg, pregLoop, static_cast<uint32_t>(sumOffset) + offset);
            }
        }
    }

    __aicore__ inline void AccumulateContiguous(LocalTensor<T>& input, LocalTensor<float>& sum, int64_t validElements)
    {
        AccumulateContiguousAt(input, sum, 0, validElements);
    }

    __aicore__ inline uint16_t FoldLevelCount(uint16_t slots) const
    {
        uint16_t levels = 0;
        while (slots > 1) {
            slots >>= 1;
            ++levels;
        }
        return levels;
    }

    // 把 numSlots 个独立的 fp32 部分和按两两折叠归并到槽 0（通用树形归约）。
    // 与 norm_common 的 DichotomyAdd 同一思路，对所有 dtype 生效。
    __aicore__ inline void FoldAccumulatorSlots(LocalTensor<float>& sum, uint16_t numSlots, int64_t stride,
                                                int64_t validElements)
    {
        if (numSlots <= 1) {
            return;
        }
        __local_mem__ float* sumAddr = (__local_mem__ float*)sum.GetPhyAddr();
        const uint16_t loops = static_cast<uint16_t>((validElements + V_LENGTH - 1) / V_LENGTH);
        const uint16_t levels = FoldLevelCount(numSlots);
        __VEC_SCOPE__
        {
            RegTensor<float> lhsReg;
            RegTensor<float> rhsReg;
            RegTensor<float> outReg;
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            uint16_t active = numSlots;
            for (uint16_t pass = 0; pass < levels; ++pass) {
                const uint16_t half = static_cast<uint16_t>(active / 2);
                for (uint16_t g = 0; g < half; ++g) {
                    for (uint16_t loop = 0; loop < loops; ++loop) {
                        const uint32_t offset = static_cast<uint32_t>(loop) * V_LENGTH;
                        const uint32_t remaining = static_cast<uint32_t>(validElements) - offset;
                        uint32_t activeCount = remaining < V_LENGTH ? remaining : V_LENGTH;
                        MaskReg pregLoop = activeCount == V_LENGTH ? pregFull : UpdateMask<float>(activeCount);
                        const uint32_t lhsOffset = static_cast<uint32_t>(g) * static_cast<uint32_t>(stride) + offset;
                        const uint32_t rhsOffset = static_cast<uint32_t>(g + half) * static_cast<uint32_t>(stride) +
                                                   offset;
                        LoadRegForDtype<float>(sumAddr, lhsReg, pregLoop, lhsOffset);
                        LoadRegForDtype<float>(sumAddr, rhsReg, pregLoop, rhsOffset);
                        Add(outReg, lhsReg, rhsReg, pregLoop);
                        StoreRegForDtype<float>(sumAddr, outReg, pregLoop, lhsOffset);
                    }
                }
                LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
                active = half;
            }
        }
    }

    __aicore__ inline void ScaleSumToMeanAt(LocalTensor<float>& sum, int64_t sumOffset, int64_t validElements)
    {
        __local_mem__ float* sumAddr = (__local_mem__ float*)sum.GetPhyAddr();
        const float invReduce = 1.0f / static_cast<float>(tiling_->reduceCount);
        const uint16_t loops = static_cast<uint16_t>((validElements + V_LENGTH - 1) / V_LENGTH);
        __VEC_SCOPE__
        {
            RegTensor<float> meanReg;
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            for (uint16_t loop = 0; loop < loops; ++loop) {
                const uint32_t offset = static_cast<uint32_t>(loop) * V_LENGTH;
                const uint32_t remaining = static_cast<uint32_t>(validElements) - offset;
                uint32_t activeCount = remaining < V_LENGTH ? remaining : V_LENGTH;
                MaskReg pregLoop = activeCount == V_LENGTH ? pregFull : UpdateMask<float>(activeCount);
                LoadRegForDtype<float>(sumAddr, meanReg, pregLoop, static_cast<uint32_t>(sumOffset) + offset);
                Muls(meanReg, meanReg, invReduce, pregLoop);
                StoreRegForDtype<float>(sumAddr, meanReg, pregLoop, static_cast<uint32_t>(sumOffset) + offset);
            }
        }
    }

    __aicore__ inline void ScaleSumToMean(LocalTensor<float>& sum, int64_t validElements)
    {
        ScaleSumToMeanAt(sum, 0, validElements);
    }

    // ---- 连续路径补偿归约（Neumaier + hi/lo 均值）----
    __aicore__ inline void AccumulateContiguousNeumaierAt(LocalTensor<T>& input, LocalTensor<float>& sum,
                                                          int64_t sumOffset, int64_t corrOffset, int64_t validElements,
                                                          int64_t inputOffset = 0)
    {
        __local_mem__ T* inputAddr = (__local_mem__ T*)input.GetPhyAddr();
        __local_mem__ float* sumAddr = (__local_mem__ float*)sum.GetPhyAddr();
        const uint16_t loops = static_cast<uint16_t>((validElements + V_LENGTH - 1) / V_LENGTH);
        __VEC_SCOPE__
        {
            RegTensor<float> xReg;
            RegTensor<float> sumReg;
            RegTensor<float> corrReg;
            RegTensor<float> tReg;
            RegTensor<float> c1Reg;
            RegTensor<float> c2Reg;
            RegTensor<float> addReg;
            RegTensor<float> absSum;
            RegTensor<float> absX;
            MaskReg dom;
            MaskReg fin;
            RegTensor<float> zeroReg;
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            Duplicate(zeroReg, 0.0f, pregFull);
            for (uint16_t loop = 0; loop < loops; ++loop) {
                const uint32_t offset = static_cast<uint32_t>(loop) * V_LENGTH;
                const uint32_t remaining = static_cast<uint32_t>(validElements) - offset;
                uint32_t activeCount = remaining < V_LENGTH ? remaining : V_LENGTH;
                MaskReg pregLoop = activeCount == V_LENGTH ? pregFull : UpdateMask<float>(activeCount);
                LoadRegForDtype<T>(inputAddr, xReg, pregLoop, static_cast<uint32_t>(inputOffset) + offset);
                LoadRegForDtype<float>(sumAddr, sumReg, pregLoop, static_cast<uint32_t>(sumOffset) + offset);
                LoadRegForDtype<float>(sumAddr, corrReg, pregLoop, static_cast<uint32_t>(corrOffset) + offset);
                // 按 sum 和 x 的绝对值选择补偿公式，保留本次加法的舍入残差。
                Add(tReg, sumReg, xReg, pregLoop);
                Abs(absSum, sumReg, pregLoop);
                Abs(absX, xReg, pregLoop);
                Compare<float, CMPMODE::GE>(dom, absSum, absX, pregLoop);
                Sub(c1Reg, sumReg, tReg, pregLoop);
                Add(c1Reg, c1Reg, xReg, pregLoop);
                Sub(c2Reg, xReg, tReg, pregLoop);
                Add(c2Reg, c2Reg, sumReg, pregLoop);
                Select(addReg, c1Reg, c2Reg, dom);
                // t 非有限时，本次加法的残差取零。
                Abs(absSum, tReg, pregLoop);
                Compares<float, CMPMODE::LE>(fin, absSum, 3.4028235e38f, pregLoop);
                Select(addReg, addReg, zeroReg, fin);
                AddColumnCorrection<IsSameType<T, float>::value>(tReg, corrReg, addReg, pregLoop);
                StoreRegForDtype<float>(sumAddr, tReg, pregLoop, static_cast<uint32_t>(sumOffset) + offset);
                StoreRegForDtype<float>(sumAddr, corrReg, pregLoop, static_cast<uint32_t>(corrOffset) + offset);
            }
        }
    }

    __aicore__ inline void FoldAccumulatorSlotsNeumaier(LocalTensor<float>& sum, uint16_t numSlots, int64_t stride,
                                                        int64_t corrBase, int64_t validElements)
    {
        if (numSlots <= 1) {
            return;
        }
        __local_mem__ float* sumAddr = (__local_mem__ float*)sum.GetPhyAddr();
        const uint16_t loops = static_cast<uint16_t>((validElements + V_LENGTH - 1) / V_LENGTH);
        const uint16_t levels = FoldLevelCount(numSlots);
        __VEC_SCOPE__
        {
            RegTensor<float> lhsS;
            RegTensor<float> lhsC;
            RegTensor<float> rhsS;
            RegTensor<float> rhsC;
            RegTensor<float> tReg;
            RegTensor<float> c1Reg;
            RegTensor<float> c2Reg;
            RegTensor<float> addReg;
            RegTensor<float> absL;
            RegTensor<float> absR;
            MaskReg dom;
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            uint16_t active = numSlots;
            for (uint16_t pass = 0; pass < levels; ++pass) {
                const uint16_t half = static_cast<uint16_t>(active / 2);
                for (uint16_t g = 0; g < half; ++g) {
                    for (uint16_t loop = 0; loop < loops; ++loop) {
                        const uint32_t offset = static_cast<uint32_t>(loop) * V_LENGTH;
                        const uint32_t remaining = static_cast<uint32_t>(validElements) - offset;
                        uint32_t activeCount = remaining < V_LENGTH ? remaining : V_LENGTH;
                        MaskReg pregLoop = activeCount == V_LENGTH ? pregFull : UpdateMask<float>(activeCount);
                        const uint32_t lo = static_cast<uint32_t>(g) * static_cast<uint32_t>(stride) + offset;
                        const uint32_t hi = static_cast<uint32_t>(g + half) * static_cast<uint32_t>(stride) + offset;
                        const uint32_t clo = static_cast<uint32_t>(corrBase) + lo;
                        const uint32_t chi = static_cast<uint32_t>(corrBase) + hi;
                        LoadRegForDtype<float>(sumAddr, lhsS, pregLoop, lo);
                        LoadRegForDtype<float>(sumAddr, lhsC, pregLoop, clo);
                        LoadRegForDtype<float>(sumAddr, rhsS, pregLoop, hi);
                        LoadRegForDtype<float>(sumAddr, rhsC, pregLoop, chi);
                        Add(tReg, lhsS, rhsS, pregLoop);
                        Abs(absL, lhsS, pregLoop);
                        Abs(absR, rhsS, pregLoop);
                        Compare<float, CMPMODE::GE>(dom, absL, absR, pregLoop);
                        Sub(c1Reg, lhsS, tReg, pregLoop);
                        Add(c1Reg, c1Reg, rhsS, pregLoop);
                        Sub(c2Reg, rhsS, tReg, pregLoop);
                        Add(c2Reg, c2Reg, lhsS, pregLoop);
                        Select(addReg, c1Reg, c2Reg, dom);
                        AddColumnCorrection<IsSameType<T, float>::value>(tReg, lhsC, addReg, pregLoop);
                        AddColumnCorrection<IsSameType<T, float>::value>(tReg, lhsC, rhsC, pregLoop);
                        StoreRegForDtype<float>(sumAddr, tReg, pregLoop, lo);
                        StoreRegForDtype<float>(sumAddr, lhsC, pregLoop, clo);
                    }
                }
                LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
                active = half;
            }
        }
    }

    __aicore__ inline float ReductionCountLow(int64_t count, float roundedCount) const
    {
        // Rounding INT64_MAX up to 2^63 exceeds the range of the signed conversion.
        if (roundedCount == 0x1p63f) {
            return static_cast<float>((count - INT64_MAX) - 1);
        }
        return static_cast<float>(count - static_cast<int64_t>(roundedCount));
    }

    __aicore__ inline bool UseColumnRemainder() const
    {
        return IsSameType<T, float>::value && tiling_->reduceCount <= kMaxExactFp32Count;
    }

    // The overflow midpoint is FLT_MAX + 2^103. A smaller mean magnitude cannot reach it
    // even when the input is FLT_MAX. A nonzero residual can move a boundary result to either side.
    __aicore__ inline bool CanCrossOverflowMidpoint(float high, bool hasResidual) const
    {
        return hasResidual && (high >= 0x1p103f || high <= -0x1p103f);
    }

    __aicore__ inline bool AtOverflowEdge(float difference) const
    {
        return difference >= 0x1.fffffep127f || difference <= -0x1.fffffep127f;
    }

    __aicore__ inline bool NeedsColumnRecovery(LocalTensor<float>& sums, int64_t hi, int64_t lo, int64_t columns)
    {
        LocalTensor<uint32_t> flag = outQueue_.AllocTensor<uint32_t>();
        __local_mem__ float* data = (__local_mem__ float*)sums.GetPhyAddr();
        __local_mem__ uint32_t* result = (__local_mem__ uint32_t*)flag.GetPhyAddr();
        const uint16_t blocks = static_cast<uint16_t>((columns + V_LENGTH - 1) / V_LENGTH);
        __VEC_SCOPE__
        {
            using namespace AscendC::Reg;
            RegTensor<float> high;
            RegTensor<float> low;
            RegTensor<uint32_t> highBits;
            RegTensor<uint32_t> lowBits;
            RegTensor<uint32_t> mask;
            RegTensor<uint32_t> maximum;
            MaskReg full = CreateMask<uint32_t, MaskPattern::ALL>();
            MaskReg one = CreateMask<uint32_t, MaskPattern::VL1>();
            Duplicate(mask, 0x7fffffffU, full);
            Duplicate(maximum, 0U, one);
            uint32_t remaining = static_cast<uint32_t>(columns);
            for (uint16_t block = 0; block < blocks; ++block) {
                MaskReg active = UpdateMask<uint32_t>(remaining);
                const uint32_t offset = block * V_LENGTH;
                LoadRegForDtype<float>(data, high, active, static_cast<uint32_t>(hi) + offset);
                LoadRegForDtype<float>(data, low, active, static_cast<uint32_t>(lo) + offset);
                And(highBits, reinterpret_cast<RegTensor<uint32_t>&>(high), mask, active);
                And(lowBits, reinterpret_cast<RegTensor<uint32_t>&>(low), mask, active);
                Max(highBits, highBits, lowBits, active);
                Reduce<ReduceType::MAX>(highBits, highBits, active);
                Max(maximum, maximum, highBits, one);
            }
            StoreAlign(result, maximum, one);
        }
        SetFlag<HardEvent::V_S>(eventVToS_);
        WaitFlag<HardEvent::V_S>(eventVToS_);
        const uint32_t maxBits = flag.GetValue(0);
        outQueue_.FreeTensor(flag);
        if (maxBits >= 0x7f800000U) {
            return true;
        }
        // 0x73000000 encodes 2^103. Ordinary tiles only need the vector maximum above.
        if (maxBits >= 0x73000000U) {
            for (int64_t col = 0; col < columns; ++col) {
                if (CanCrossOverflowMidpoint(sums.GetValue(hi + col), sums.GetValue(lo + col) != 0.0f)) {
                    return true;
                }
            }
        }
        return false;
    }

    // A non-finite pair marks input NaN/Inf, accumulator overflow or a discarded compensation bit.
    __aicore__ inline bool FinalizeColumnMeans(LocalTensor<float>& sums, int64_t hi, int64_t lo, int64_t columns)
    {
        FinalizeMeanHiLoAt(sums, hi, lo, columns, UseColumnRemainder());
        if constexpr (IsSameType<T, float>::value) {
            PipeBarrier<PIPE_V>();
            return NeedsColumnRecovery(sums, hi, lo, columns);
        }
        return false;
    }

    // Each block owns both passes over its output columns. An inexact residual needs an integer
    // division for every value. With an exact residual, only outputs at the overflow edge need it.
    __aicore__ inline void CenterRecoveredColumns(LocalTensor<float>& sums, int64_t hi, int64_t lo, int64_t columns,
                                                  int64_t base, int64_t rowStride)
    {
        if constexpr (IsSameType<T, float>::value) {
            constexpr int64_t block = 32 / sizeof(float);
            const bool keepRemainder = UseColumnRemainder();
            const int64_t last = tiling_->reduceRank - 1;
            const int64_t gmStride = rowStride > 0 ? rowStride : tiling_->reduceStrides[last];
            const int64_t segment = rowStride > 0 ? tiling_->reduceCount : tiling_->reduceDims[last];
            const int64_t bytes = Min(tiling_->genericInputBufferBytes, tiling_->genericOutputBufferBytes);
            const int64_t capacity = Min(65535, bytes / (block * sizeof(float)));
            for (int64_t col = 0; col < columns; col += block) {
                const int64_t width = Min(block, columns - col);
                const bool stridedCopy = gmStride >= width && gmStride - width <= UINT32_MAX / sizeof(T);
                const int64_t rowsPerBatch = stridedCopy ? capacity : 1;
                bool recover[block] = {};
                bool inexact[block] = {};
                bool any = false;
                for (int64_t i = 0; i < width; ++i) {
                    const float high = sums.GetValue(hi + col + i);
                    const float low = sums.GetValue(lo + col + i);
                    recover[i] = !IsFinitePair(high, low) || CanCrossOverflowMidpoint(high, low != 0.0f);
                    any = any || recover[i];
                }
                CentralizationExactSum exact[block]{};
                if (any) {
                    for (int64_t row = 0; row < tiling_->reduceCount;) {
                        const int64_t rows = Min(rowsPerBatch, segment - row % segment);
                        const int64_t offset = base + col + (rowStride > 0 ? row * rowStride : ReduceOffset(row));
                        CopyInRowsPadded(offset, rows, width, block, rows > 1 ? gmStride : 0);
                        LocalTensor<T> input = inQueue_.DeQue<T>();
                        SetFlag<HardEvent::MTE2_S>(eventMte2ToS_);
                        WaitFlag<HardEvent::MTE2_S>(eventMte2ToS_);
                        for (int64_t r = 0; r < rows; ++r) {
                            for (int64_t i = 0; i < width; ++i) {
                                if (recover[i]) {
                                    exact[i].Add(input.GetValue(r * block + i));
                                }
                            }
                        }
                        inQueue_.FreeTensor(input);
                        row += rows;
                    }
                    any = false;
                    for (int64_t i = 0; i < width; ++i) {
                        if (recover[i]) {
                            float high, low;
                            inexact[i] = !exact[i].Mean(tiling_->reduceCount, high, low, keepRemainder);
                            recover[i] = inexact[i] || CanCrossOverflowMidpoint(high, low != 0.0f);
                            sums.SetValue(hi + col + i, high);
                            sums.SetValue(lo + col + i, low);
                            any = any || recover[i];
                        }
                    }
                    SetFlag<HardEvent::S_V>(eventSToV_);
                    WaitFlag<HardEvent::S_V>(eventSToV_);
                }
                for (int64_t row = 0; row < tiling_->reduceCount;) {
                    const int64_t rows = Min(rowsPerBatch, segment - row % segment);
                    const int64_t offset = base + col + (rowStride > 0 ? row * rowStride : ReduceOffset(row));
                    CopyInRowsPadded(offset, rows, width, block, rows > 1 ? gmStride : 0);
                    LocalTensor<T> input = inQueue_.DeQue<T>();
                    LocalTensor<T> output = outQueue_.AllocTensor<T>();
                    CentralizeRowsSmallInnerHiLo<true>(input, output, sums, hi + col, lo + col, rows, width, block, 0,
                                                       keepRemainder);
                    if (any) {
                        SetFlag<HardEvent::V_S>(eventVToS_);
                        WaitFlag<HardEvent::V_S>(eventVToS_);
                        for (int64_t r = 0; r < rows; ++r) {
                            for (int64_t i = 0; i < width; ++i) {
                                if (recover[i]) {
                                    const int64_t index = r * block + i;
                                    const float value = input.GetValue(index);
                                    if (inexact[i] || AtOverflowEdge(value - sums.GetValue(hi + col + i))) {
                                        output.SetValue(index, exact[i].Center(value, tiling_->reduceCount));
                                    }
                                }
                            }
                        }
                        SetFlag<HardEvent::S_MTE3>(eventSToMte3_);
                        WaitFlag<HardEvent::S_MTE3>(eventSToMte3_);
                    }
                    outQueue_.EnQue(output);
                    inQueue_.FreeTensor(input);
                    CopyOutRowsPadded(offset, rows, width, block, rows > 1 ? gmStride : 0);
                    row += rows;
                }
            }
        }
    }

    // A column output pass can use the undivided remainder to recover the final quotient rounding direction.
    __aicore__ inline void FinalizeMeanHiLoAt(LocalTensor<float>& sum, int64_t sumOffset, int64_t corrOffset,
                                              int64_t validElements, bool keepRemainder = false)
    {
        const int64_t count = tiling_->reduceCount;
        const float nValue = static_cast<float>(count);
        if (count > kMaxExactFp32Count) {
            FinalizeVectorMean<true, false>(sum, sumOffset, corrOffset, validElements, nValue,
                                            ReductionCountLow(count, nValue));
        } else if (keepRemainder) {
            FinalizeVectorMean<false, true>(sum, sumOffset, corrOffset, validElements, nValue, 0.0f);
        } else {
            FinalizeVectorMean<false, false>(sum, sumOffset, corrOffset, validElements, nValue, 0.0f);
        }
    }

    template <bool CorrectCount, bool KeepRemainder>
    __aicore__ inline void FinalizeVectorMean(LocalTensor<float>& sum, int64_t sumOffset, int64_t corrOffset,
                                              int64_t validElements, float nValue, float countLo)
    {
        __local_mem__ float* sumAddr = (__local_mem__ float*)sum.GetPhyAddr();
        const uint16_t loops = static_cast<uint16_t>((validElements + V_LENGTH - 1) / V_LENGTH);
        const float inverse = 1.0f / nValue;
        __VEC_SCOPE__
        {
            RegTensor<float> sumReg;
            RegTensor<float> corrReg;
            RegTensor<float> meanReg;
            RegTensor<float> meanLowReg;
            RegTensor<float> nReg;
            RegTensor<float> invReg;
            RegTensor<float> tmpReg;
            RegTensor<float> negMeanReg;
            RegTensor<float> absMeanReg;
            RegTensor<float> zeroReg;
            MaskReg fin;
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            Duplicate(zeroReg, 0.0f, pregFull);
            if constexpr (!CorrectCount && IsSameType<T, float>::value) {
                Duplicate(invReg, inverse, pregFull);
            }
            for (uint16_t loop = 0; loop < loops; ++loop) {
                const uint32_t offset = static_cast<uint32_t>(loop) * V_LENGTH;
                const uint32_t remaining = static_cast<uint32_t>(validElements) - offset;
                uint32_t activeCount = remaining < V_LENGTH ? remaining : V_LENGTH;
                MaskReg pregLoop = activeCount == V_LENGTH ? pregFull : UpdateMask<float>(activeCount);
                LoadRegForDtype<float>(sumAddr, sumReg, pregLoop, static_cast<uint32_t>(sumOffset) + offset);
                LoadRegForDtype<float>(sumAddr, corrReg, pregLoop, static_cast<uint32_t>(corrOffset) + offset);
                if constexpr (CorrectCount || IsSameType<T, float>::value) {
                    // Fold the correction into the sum before choosing the high part of the mean.
                    RenormalizeFiniteSum(sumReg, corrReg, pregLoop);
                }
                Duplicate(nReg, nValue, pregLoop);
                Div(meanReg, sumReg, nReg, pregLoop);
                // Use FMA to compute sum - mean * roundedCount before applying the count correction.
                Muls(negMeanReg, meanReg, -1.0f, pregLoop);
                MulDstAdd<float, AscendC::Reg::MaskMergeMode::ZEROING>(negMeanReg, nReg, sumReg, pregLoop);
                Add(tmpReg, negMeanReg, corrReg, pregLoop);
                if constexpr (CorrectCount) {
                    Muls(negMeanReg, meanReg, countLo, pregLoop);
                    Sub(tmpReg, tmpReg, negMeanReg, pregLoop);
                }
                if constexpr (!CorrectCount && IsSameType<T, float>::value) {
                    // Restore the quotient remainder about the rounded, compensated mean.
                    // This preserves the offset of an input close to the mean.
                    MulDstAdd<float, AscendC::Reg::MaskMergeMode::ZEROING>(tmpReg, invReg, meanReg, pregLoop);
                    Abs(absMeanReg, tmpReg, pregLoop);
                    Compares<float, CMPMODE::LE>(fin, absMeanReg, 0x1.fffffep127f, pregLoop);
                    Select(meanReg, tmpReg, meanReg, fin);
                    Muls(negMeanReg, meanReg, -1.0f, pregLoop);
                    MulDstAdd<float, AscendC::Reg::MaskMergeMode::ZEROING>(negMeanReg, nReg, sumReg, pregLoop);
                    // Rounding this last addition can change which side of an output midpoint the mean lies on.
                    tmpReg = negMeanReg;
                    AddColumnCorrection<KeepRemainder>(meanReg, tmpReg, corrReg, pregLoop);
                }
                if constexpr (KeepRemainder) {
                    meanLowReg = tmpReg;
                } else if constexpr (!CorrectCount && IsSameType<T, float>::value) {
                    DivideColumnRemainder(meanLowReg, negMeanReg, tmpReg, nReg, invReg, pregLoop);
                } else {
                    Div(meanLowReg, tmpReg, nReg, pregLoop);
                }
                // A non-finite mean has no usable division residual. Clear the low part before centering.
                Abs(absMeanReg, meanReg, pregLoop);
                Compares<float, CMPMODE::LE>(fin, absMeanReg, 3.4028235e38f, pregLoop);
                Select(meanLowReg, meanLowReg, zeroReg, fin);
                StoreRegForDtype<float>(sumAddr, meanReg, pregLoop, static_cast<uint32_t>(sumOffset) + offset);
                StoreRegForDtype<float>(sumAddr, meanLowReg, pregLoop, static_cast<uint32_t>(corrOffset) + offset);
            }
        }
    }

    __aicore__ inline void CentralizeContiguousHiLoAt(LocalTensor<T>& input, LocalTensor<T>& output,
                                                      LocalTensor<float>& mean, int64_t meanOffset,
                                                      int64_t meanLowOffset, int64_t validElements,
                                                      int64_t inputOffset = 0, int64_t outputOffset = 0)
    {
        __local_mem__ T* inputAddr = (__local_mem__ T*)input.GetPhyAddr();
        __local_mem__ T* outputAddr = (__local_mem__ T*)output.GetPhyAddr();
        __local_mem__ float* meanAddr = (__local_mem__ float*)mean.GetPhyAddr();
        const uint16_t loops = static_cast<uint16_t>((validElements + V_LENGTH - 1) / V_LENGTH);
        __VEC_SCOPE__
        {
            RegTensor<float> xReg;
            RegTensor<float> hiReg;
            RegTensor<float> loReg;
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            for (uint16_t loop = 0; loop < loops; ++loop) {
                const uint32_t offset = static_cast<uint32_t>(loop) * V_LENGTH;
                const uint32_t remaining = static_cast<uint32_t>(validElements) - offset;
                uint32_t activeCount = remaining < V_LENGTH ? remaining : V_LENGTH;
                MaskReg pregLoop = activeCount == V_LENGTH ? pregFull : UpdateMask<float>(activeCount);
                LoadRegForDtype<T>(inputAddr, xReg, pregLoop, static_cast<uint32_t>(inputOffset) + offset);
                LoadRegForDtype<float>(meanAddr, hiReg, pregLoop, static_cast<uint32_t>(meanOffset) + offset);
                LoadRegForDtype<float>(meanAddr, loReg, pregLoop, static_cast<uint32_t>(meanLowOffset) + offset);
                Sub(xReg, xReg, hiReg, pregLoop);
                Sub(xReg, xReg, loReg, pregLoop);
                StoreRegForDtype<T>(outputAddr, xReg, pregLoop, static_cast<uint32_t>(outputOffset) + offset);
            }
        }
    }

    __aicore__ inline void CentralizeContiguousAt(LocalTensor<T>& input, LocalTensor<T>& output,
                                                  LocalTensor<float>& mean, int64_t meanOffset, int64_t validElements,
                                                  int64_t inputOffset = 0, int64_t outputOffset = 0)
    {
        __local_mem__ T* inputAddr = (__local_mem__ T*)input.GetPhyAddr();
        __local_mem__ T* outputAddr = (__local_mem__ T*)output.GetPhyAddr();
        __local_mem__ float* meanAddr = (__local_mem__ float*)mean.GetPhyAddr();
        const uint16_t loops = static_cast<uint16_t>((validElements + V_LENGTH - 1) / V_LENGTH);
        __VEC_SCOPE__
        {
            RegTensor<float> xReg;
            RegTensor<float> meanReg;
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            for (uint16_t loop = 0; loop < loops; ++loop) {
                const uint32_t offset = static_cast<uint32_t>(loop) * V_LENGTH;
                const uint32_t remaining = static_cast<uint32_t>(validElements) - offset;
                uint32_t activeCount = remaining < V_LENGTH ? remaining : V_LENGTH;
                MaskReg pregLoop = activeCount == V_LENGTH ? pregFull : UpdateMask<float>(activeCount);
                LoadRegForDtype<T>(inputAddr, xReg, pregLoop, static_cast<uint32_t>(inputOffset) + offset);
                LoadRegForDtype<float>(meanAddr, meanReg, pregLoop, static_cast<uint32_t>(meanOffset) + offset);
                Sub(xReg, xReg, meanReg, pregLoop);
                StoreRegForDtype<T>(outputAddr, xReg, pregLoop, static_cast<uint32_t>(outputOffset) + offset);
            }
        }
    }

    __aicore__ inline void CentralizeContiguous(LocalTensor<T>& input, LocalTensor<T>& output, LocalTensor<float>& mean,
                                                int64_t validElements)
    {
        CentralizeContiguousAt(input, output, mean, 0, validElements);
    }

    __aicore__ inline void CopyOutContiguous(int64_t offset, int64_t validElements)
    {
        LocalTensor<T> output = outQueue_.DeQue<T>();
        DataCopyExtParams copy{1, static_cast<uint32_t>(validElements * sizeof(T)), 0, 0, 0};
        DataCopyPad(yGm_[static_cast<uint64_t>(offset)], output, copy);
        outQueue_.FreeTensor(output);
    }

    __aicore__ inline void CopyInSmallPadded(int64_t offset, int64_t rowElements, int64_t rowStride)
    {
        LocalTensor<T> input = inQueue_.AllocTensor<T>();
        const int64_t copyAlignedElements = AlignToBlock(rowElements);
        const uint32_t dstStride = static_cast<uint32_t>((rowStride - copyAlignedElements) * sizeof(T) / 32);
        DataCopyExtParams copy{static_cast<uint16_t>(tiling_->reduceCount),
                               static_cast<uint32_t>(rowElements * sizeof(T)), 0, dstStride, 0};
        DataCopyPadExtParams<T> pad{true, 0, static_cast<uint8_t>(copyAlignedElements - rowElements),
                                    static_cast<T>(0)};
        DataCopyPad(input, xGm_[static_cast<uint64_t>(offset)], copy, pad);
        inQueue_.EnQue(input);
    }

    __aicore__ inline void CopyOutSmallPadded(int64_t offset, int64_t rowElements, int64_t rowStride)
    {
        LocalTensor<T> output = outQueue_.DeQue<T>();
        const int64_t copyAlignedElements = AlignToBlock(rowElements);
        DataCopyExtParams copy{static_cast<uint16_t>(tiling_->reduceCount),
                               static_cast<uint32_t>(rowElements * sizeof(T)),
                               static_cast<uint32_t>((rowStride - copyAlignedElements) * sizeof(T) / 32), 0, 0};
        DataCopyPad(yGm_[static_cast<uint64_t>(offset)], output, copy);
        outQueue_.FreeTensor(output);
    }

    // gmRowStride > 0 表示 GM 侧相邻行按该元素步进排布（多 inner tile 时行间有缝）；
    // 0 表示 GM 行连续（整行搬运）。DataCopyPad 的 GM 侧 stride 单位是字节（CopyGmToUbufAlignV2
    // 的 unitOfBytes=1），UB 侧仍是 32B 单位——两侧换算不同，勿混。
    __aicore__ inline void CopyInRowsPadded(int64_t offset, int64_t rowCount, int64_t rowElements, int64_t rowStride,
                                            int64_t gmRowStride = 0)
    {
        LocalTensor<T> input = inQueue_.AllocTensor<T>();
        const int64_t copyAlignedElements = AlignToBlock(rowElements);
        const uint32_t dstStride = static_cast<uint32_t>((rowStride - copyAlignedElements) * sizeof(T) / 32);
        const int64_t gmAdvance = gmRowStride > 0 ? gmRowStride : rowElements;
        const uint32_t srcStride = static_cast<uint32_t>((gmAdvance - rowElements) * sizeof(T));
        DataCopyExtParams copy{static_cast<uint16_t>(rowCount), static_cast<uint32_t>(rowElements * sizeof(T)),
                               srcStride, dstStride, 0};
        DataCopyPadExtParams<T> pad{true, 0, static_cast<uint8_t>(copyAlignedElements - rowElements),
                                    static_cast<T>(0)};
        DataCopyPad(input, xGm_[static_cast<uint64_t>(offset)], copy, pad);
        inQueue_.EnQue(input);
    }

    __aicore__ inline void CopyOutRowsPadded(int64_t offset, int64_t rowCount, int64_t rowElements, int64_t rowStride,
                                             int64_t gmRowStride = 0)
    {
        LocalTensor<T> output = outQueue_.DeQue<T>();
        const int64_t copyAlignedElements = AlignToBlock(rowElements);
        const uint32_t srcStride = static_cast<uint32_t>((rowStride - copyAlignedElements) * sizeof(T) / 32);
        const int64_t gmAdvance = gmRowStride > 0 ? gmRowStride : rowElements;
        const uint32_t dstStride = static_cast<uint32_t>((gmAdvance - rowElements) * sizeof(T));
        DataCopyExtParams copy{static_cast<uint16_t>(rowCount), static_cast<uint32_t>(rowElements * sizeof(T)),
                               srcStride, dstStride, 0};
        DataCopyPad(yGm_[static_cast<uint64_t>(offset)], output, copy);
        outQueue_.FreeTensor(output);
    }

    __aicore__ inline float ReduceSegmentToScalar(LocalTensor<T>& input, int64_t validElements, int64_t inputOffset = 0)
    {
        LocalTensor<float> sumTensor = sumBuf_.Get<float>();
        __local_mem__ T* inputAddr = (__local_mem__ T*)input.GetPhyAddr();
        __local_mem__ float* sumAddr = (__local_mem__ float*)sumTensor.GetPhyAddr();
        const uint16_t loops = static_cast<uint16_t>((validElements + V_LENGTH - 1) / V_LENGTH);
        __VEC_SCOPE__
        {
            RegTensor<float> xReg;
            RegTensor<float> partialReg;
            RegTensor<float> sumReg;
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
            Duplicate(sumReg, static_cast<float>(0.0f), pregOne);
            for (uint16_t loop = 0; loop < loops; ++loop) {
                const uint32_t offset = static_cast<uint32_t>(loop) * V_LENGTH;
                const uint32_t remaining = static_cast<uint32_t>(validElements) - offset;
                uint32_t activeCount = remaining < V_LENGTH ? remaining : V_LENGTH;
                MaskReg pregLoop = activeCount == V_LENGTH ? pregFull : UpdateMask<float>(activeCount);
                LoadRegForDtype<T>(inputAddr, xReg, pregLoop, static_cast<uint32_t>(inputOffset) + offset);
                AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(partialReg, xReg, pregLoop);
                Add(sumReg, sumReg, partialReg, pregOne);
            }
            StoreRegForDtype<float>(sumAddr, sumReg, pregOne, 0);
        }
        SetFlag<HardEvent::V_S>(eventVToS_);
        WaitFlag<HardEvent::V_S>(eventVToS_);
        return sumTensor.GetValue(0);
    }

    __aicore__ inline void CentralizeSegmentScalar(LocalTensor<T>& input, LocalTensor<T>& output, int64_t validElements,
                                                   float mean, int64_t inputOffset = 0, int64_t outputOffset = 0)
    {
        __local_mem__ T* inputAddr = (__local_mem__ T*)input.GetPhyAddr();
        __local_mem__ T* outputAddr = (__local_mem__ T*)output.GetPhyAddr();
        const uint16_t loops = static_cast<uint16_t>((validElements + V_LENGTH - 1) / V_LENGTH);
        __VEC_SCOPE__
        {
            RegTensor<float> xReg;
            RegTensor<float> meanReg;
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            for (uint16_t loop = 0; loop < loops; ++loop) {
                const uint32_t offset = static_cast<uint32_t>(loop) * V_LENGTH;
                const uint32_t remaining = static_cast<uint32_t>(validElements) - offset;
                uint32_t activeCount = remaining < V_LENGTH ? remaining : V_LENGTH;
                MaskReg pregLoop = activeCount == V_LENGTH ? pregFull : UpdateMask<float>(activeCount);
                LoadRegForDtype<T>(inputAddr, xReg, pregLoop, static_cast<uint32_t>(inputOffset) + offset);
                Duplicate(meanReg, mean, pregLoop);
                Sub(xReg, xReg, meanReg, pregLoop);
                StoreRegForDtype<T>(outputAddr, xReg, pregLoop, static_cast<uint32_t>(outputOffset) + offset);
            }
        }
    }

    __aicore__ inline void CentralizeSegmentHiLo(LocalTensor<T>& input, LocalTensor<T>& output, int64_t validElements,
                                                 float meanHi, float meanLo, int64_t inputOffset = 0,
                                                 int64_t outputOffset = 0)
    {
        __local_mem__ T* inputAddr = (__local_mem__ T*)input.GetPhyAddr();
        __local_mem__ T* outputAddr = (__local_mem__ T*)output.GetPhyAddr();
        const uint16_t loops = static_cast<uint16_t>((validElements + V_LENGTH - 1) / V_LENGTH);
        __VEC_SCOPE__
        {
            RegTensor<float> xReg;
            RegTensor<float> hiReg;
            RegTensor<float> loReg;
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            for (uint16_t loop = 0; loop < loops; ++loop) {
                const uint32_t offset = static_cast<uint32_t>(loop) * V_LENGTH;
                const uint32_t remaining = static_cast<uint32_t>(validElements) - offset;
                uint32_t activeCount = remaining < V_LENGTH ? remaining : V_LENGTH;
                MaskReg pregLoop = activeCount == V_LENGTH ? pregFull : UpdateMask<float>(activeCount);
                LoadRegForDtype<T>(inputAddr, xReg, pregLoop, static_cast<uint32_t>(inputOffset) + offset);
                Duplicate(hiReg, -meanHi, pregLoop);
                Duplicate(loReg, meanLo, pregLoop);
                SubtractMeanWithResidual(xReg, hiReg, loReg, pregLoop);
                StoreRegForDtype<T>(outputAddr, xReg, pregLoop, static_cast<uint32_t>(outputOffset) + offset);
            }
        }
    }

#include "centralization_generic_contiguous_impl.h"
#include "centralization_generic_large_impl.h"
#include "centralization_generic_irregular_impl.h"
#include "centralization_generic_strided_impl.h"
#include "centralization_generic_interleaved_impl.h"
#include "centralization_generic_group_vector_impl.h"

    TPipe* pipe_;
    const CentralizationTilingData* tiling_;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<float> workspaceGm_;
    TQue<QuePosition::VECIN, 2> inQueue_;
    TQue<QuePosition::VECOUT, 2> outQueue_;
    TBuf<TPosition::VECCALC> sumBuf_;
    TEventID eventMte2ToS_{};
    TEventID eventVToS_{};
    TEventID eventSToMte3_{};
    TEventID eventMte3ToMte2_{};
    TEventID eventSToV_{};
    TEventID eventVToMte3_{};
};
} // namespace Centralization
#endif
