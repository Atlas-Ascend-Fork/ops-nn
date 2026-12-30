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
 * \file scatter_elements_v2_bucket.h
 * \brief Large 1D non-deterministic none bucket scatter kernel (500xxxx).
 */
#ifndef SCATTER_ELEMENTS_V2_BUCKET_H_
#define SCATTER_ELEMENTS_V2_BUCKET_H_

#include <type_traits>
#include "scatter_elements_v2_bucket_config.h"
#include "scatter_elements_v2_bucket_radix.h"
#include "scatter_elements_v2_common.h"

namespace ScatterElements {
namespace ScatterBucket {
using namespace ScatterBucketConfig;

constexpr uint32_t LANES = 32;
constexpr uint32_t DIR_BITS = 16;
constexpr uint32_t DIR_MASK = (1U << DIR_BITS) - 1U;
constexpr uint32_t SPARSE_LIMIT = 2048;
constexpr uint8_t INVALID_BUCKET = UINT8_MAX;

enum class ApplyMode { SPARSE, DENSE_SORTED, DENSE_ATOMIC };
enum class InputMode { ASSIGN_RANK, PACK_KEYS };

template <ApplyMode Mode>
constexpr uint32_t APPLY_THREADS = Mode == ApplyMode::DENSE_ATOMIC ? 2048U : USED_THREAD1024;

template <typename T>
using BucketValueBits = std::conditional_t<sizeof(T) == 1, uint8_t,
                                           std::conditional_t<sizeof(T) == 2, uint16_t, uint32_t>>;

template <typename ValueT>
using PackedRecord = std::conditional_t<sizeof(ValueT) == sizeof(uint32_t), uint64_t, uint32_t>;

template <typename ValueT, typename IndexT>
struct BucketTraits {
    static_assert(sizeof(ValueT) == 1 || sizeof(ValueT) == 2 || sizeof(ValueT) == 4);
    static_assert(sizeof(PackedRecord<ValueT>) == PackedRecordBytes(sizeof(ValueT)));
    static_assert(sizeof(IndexT) == sizeof(int32_t) || sizeof(IndexT) == sizeof(int64_t),
                  "Bucket scatter supports 32-bit and 64-bit indices");

    using Value = ValueT;
    using Index = IndexT;
    using UnsignedIndex = typename std::conditional<sizeof(IndexT) == sizeof(int32_t), uint32_t, uint64_t>::type;

    static constexpr uint32_t VALUE_BITS = sizeof(ValueT) * 8U;
    static constexpr uint32_t BUCKET_SIZE = BucketPolicy<sizeof(ValueT)>::BUCKET_SIZE;
    static constexpr uint32_t MAX_BUCKETS = BucketPolicy<sizeof(ValueT)>::MAX_BUCKETS;
    static constexpr uint32_t INDEX_SLOT_BYTES = MICRO * sizeof(IndexT);
    static constexpr uint32_t VALUE_SLOT_BYTES = MICRO * sizeof(ValueT);
    static constexpr uint32_t INPUT_SLOT_BYTES = INDEX_SLOT_BYTES + VALUE_SLOT_BYTES;

    static_assert(INDEX_SLOT_BYTES % UB_ALIGN_BYTES == 0 && VALUE_SLOT_BYTES % UB_ALIGN_BYTES == 0);
    static_assert(MAX_BUCKETS % LANES == 0);
    static_assert(ATOMIC_CHUNK < BUCKET_SIZE && SORT_CHUNK < BUCKET_SIZE && SMALL_CHUNK < BUCKET_SIZE);
};

__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void CountBucketUpdates(__ubuf__ uint32_t* directoryUb,
                                                                       uint32_t chunkCount)
{
    uint32_t updateCount = 0;
    for (uint32_t chunkIdx = threadIdx.x; chunkIdx < chunkCount; chunkIdx += LANES) {
        updateCount += directoryUb[chunkIdx] & DIR_MASK;
    }
    for (uint32_t laneOffset = LANES / 2; laneOffset > 0; laneOffset /= 2) {
        updateCount += asc_shfl_down(updateCount, laneOffset, LANES);
    }
    if (threadIdx.x == 0) {
        directoryUb[chunkCount] = updateCount;
    }
}

template <typename ValueT>
__simt_callee__ __aicore__ inline void ApplySortedSegment(__gm__ uint32_t* packedGmAddr,
                                                          __ubuf__ ValueT* bucketValuesUb, uint32_t segmentStart,
                                                          uint32_t segmentSize, uint32_t lane)
{
    constexpr uint32_t valueBits = sizeof(ValueT) * 8U;
    for (uint32_t warpOffset = 0; warpOffset < segmentSize; warpOffset += 2U * LANES) {
        const uint32_t segmentOffset = warpOffset + lane;
        if (segmentOffset < segmentSize) {
            const uint32_t firstRecord = asc_ldcg(packedGmAddr + segmentStart + segmentOffset);
            const bool hasSecond = segmentOffset + LANES < segmentSize;
            uint32_t secondRecord = 0;
            if (hasSecond) {
                secondRecord = asc_ldcg(packedGmAddr + segmentStart + segmentOffset + LANES);
            }
            bucketValuesUb[firstRecord >> valueBits] = static_cast<ValueT>(firstRecord);
            if (hasSecond) {
                bucketValuesUb[secondRecord >> valueBits] = static_cast<ValueT>(secondRecord);
            }
        }
    }
}

template <typename ValueT, ApplyMode Mode, uint32_t ChunkSize>
__simt_vf__ __aicore__ LAUNCH_BOUND(APPLY_THREADS<Mode>) inline void ApplyBucketUpdates(
    __gm__ PackedRecord<ValueT>* packedGmAddr, __ubuf__ uint32_t* directoryUb, __ubuf__ ValueT* bucketValuesUb,
    __gm__ ValueT* bucketValuesGm, uint32_t chunkCount)
{
    constexpr uint32_t valueBits = sizeof(ValueT) * 8U;
    const uint32_t lane = threadIdx.x % LANES;
    for (uint32_t chunkIdx = threadIdx.x / LANES; chunkIdx < chunkCount; chunkIdx += APPLY_THREADS<Mode> / LANES) {
        const uint32_t directoryEntry = directoryUb[chunkIdx];
        const uint32_t segmentSize = directoryEntry & DIR_MASK;
        const uint32_t segmentStart = chunkIdx * ChunkSize + (directoryEntry >> DIR_BITS);
        if constexpr (Mode == ApplyMode::DENSE_SORTED) {
            ApplySortedSegment<ValueT>(packedGmAddr, bucketValuesUb, segmentStart, segmentSize, lane);
        } else {
            for (uint32_t segmentOffset = lane; segmentOffset < segmentSize; segmentOffset += LANES) {
                const auto record = asc_ldcg(packedGmAddr + segmentStart + segmentOffset);
                const uint32_t localOffset = static_cast<uint32_t>(record >> valueBits);
                if constexpr (Mode == ApplyMode::SPARSE) {
                    asc_stcg(bucketValuesGm + localOffset, static_cast<ValueT>(record));
                } else {
                    bucketValuesUb[localOffset] = static_cast<ValueT>(record);
                }
            }
        }
    }
}

template <uint32_t MaxBuckets>
__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void ClearBucketCounts(__ubuf__ uint32_t* bucketCounts)
{
    if constexpr (MaxBuckets == 512U) {
        bucketCounts[threadIdx.x] = 0;
    } else {
        for (uint32_t bucketIdx = threadIdx.x; bucketIdx < MaxBuckets; bucketIdx += blockDim.x) {
            bucketCounts[bucketIdx] = 0;
        }
    }
}

template <typename ValueT, typename IndexT>
__simt_vf__ __aicore__ LAUNCH_BOUND(USED_THREAD1024) inline void AssignRank(
    __ubuf__ IndexT* indicesUb, __ubuf__ ValueT* updatesUb, __ubuf__ uint32_t* bucketCounts,
    __ubuf__ PackedRecord<ValueT>* packedRecords, __ubuf__ uint32_t* bucketRanks, uint32_t tileSize, uint32_t varSize)
{
    using Traits = BucketTraits<ValueT, IndexT>;
    for (uint32_t tileOffset = threadIdx.x; tileOffset < tileSize; tileOffset += blockDim.x) {
        typename Traits::UnsignedIndex rawIndex = 0;
        if (!NormalizeScatterIndex(indicesUb[tileOffset], static_cast<typename Traits::UnsignedIndex>(varSize),
                                   rawIndex)) {
            bucketRanks[tileOffset] = UINT32_MAX;
            continue;
        }
        const auto index = static_cast<uint32_t>(rawIndex);
        const uint32_t bucketIdx = index / Traits::BUCKET_SIZE;
        const uint32_t bucketRank = asc_atomic_add(bucketCounts + bucketIdx, 1U);
        const auto localOffset = static_cast<PackedRecord<ValueT>>(index % Traits::BUCKET_SIZE);
        packedRecords[tileOffset] = (localOffset << Traits::VALUE_BITS) | updatesUb[tileOffset];
        bucketRanks[tileOffset] = (bucketIdx << DIR_BITS) | bucketRank;
    }
}

template <uint32_t MaxBuckets>
__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void WriteBucketOffsets(__ubuf__ uint32_t* bucketCounts,
                                                                       __ubuf__ uint32_t* bucketStarts,
                                                                       __gm__ uint32_t* directoryGmAddr,
                                                                       uint32_t chunkIdx, uint32_t directoryStride,
                                                                       uint32_t bucketCount)
{
    constexpr uint32_t binsPerLane = MaxBuckets / LANES;
    const uint32_t lane = threadIdx.x;
    uint32_t laneCount = 0;
    for (uint32_t binIdx = 0; binIdx < binsPerLane; ++binIdx) {
        laneCount += bucketCounts[lane * binsPerLane + binIdx];
    }
    uint32_t bucketOffset = laneCount;
    for (uint32_t laneOffset = 1; laneOffset < LANES; laneOffset *= 2) {
        const uint32_t neighborCount = asc_shfl_up(bucketOffset, laneOffset, LANES);
        if (lane >= laneOffset) {
            bucketOffset += neighborCount;
        }
    }
    bucketOffset -= laneCount;
    for (uint32_t binIdx = 0; binIdx < binsPerLane; ++binIdx) {
        const uint32_t bucketIdx = lane * binsPerLane + binIdx;
        if (bucketIdx < bucketCount) {
            const uint32_t bucketLength = bucketCounts[bucketIdx];
            bucketStarts[bucketIdx] = bucketOffset;
            asc_stcg(directoryGmAddr + bucketIdx * directoryStride + chunkIdx,
                     (bucketOffset << DIR_BITS) | bucketLength);
            bucketOffset += bucketLength;
        }
    }
}

template <typename RecordT>
__simt_vf__ __aicore__ LAUNCH_BOUND(USED_THREAD1024) inline void GroupBucketRecords(__ubuf__ RecordT* packedRecords,
                                                                                    __ubuf__ uint32_t* bucketRanks,
                                                                                    __ubuf__ uint32_t* bucketStarts,
                                                                                    __ubuf__ RecordT* groupedRecords,
                                                                                    uint32_t chunkSize)
{
    for (uint32_t chunkOffset = threadIdx.x; chunkOffset < chunkSize; chunkOffset += blockDim.x) {
        const uint32_t bucketRank = bucketRanks[chunkOffset];
        if (bucketRank != UINT32_MAX) {
            groupedRecords[bucketStarts[bucketRank >> DIR_BITS] + (bucketRank & DIR_MASK)] = packedRecords[chunkOffset];
        }
    }
}

template <typename ValueT, typename IndexT>
__simt_vf__ __aicore__ LAUNCH_BOUND(USED_THREAD1024) inline void PackBucketKeys(__ubuf__ IndexT* indicesUb,
                                                                                __ubuf__ ValueT* updatesUb,
                                                                                __ubuf__ uint8_t* bucketKeys,
                                                                                __ubuf__ uint32_t* packedRecords,
                                                                                uint32_t tileSize, uint32_t varSize)
{
    using Traits = BucketTraits<ValueT, IndexT>;
    for (uint32_t tileOffset = threadIdx.x; tileOffset < tileSize; tileOffset += blockDim.x) {
        typename Traits::UnsignedIndex rawIndex = 0;
        const bool valid = NormalizeScatterIndex(indicesUb[tileOffset],
                                                 static_cast<typename Traits::UnsignedIndex>(varSize), rawIndex);
        bucketKeys[tileOffset] = valid ? static_cast<uint8_t>(rawIndex / Traits::BUCKET_SIZE) : INVALID_BUCKET;
        packedRecords[tileOffset] = ((static_cast<uint32_t>(rawIndex) % Traits::BUCKET_SIZE) << Traits::VALUE_BITS) |
                                    static_cast<uint32_t>(updatesUb[tileOffset]);
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void WriteSortedDirectory(__ubuf__ uint16_t* bucketStarts,
                                                                          __ubuf__ uint16_t* bucketCounts,
                                                                          __gm__ uint32_t* directoryGmAddr,
                                                                          uint32_t bucketCount,
                                                                          uint32_t directoryStride, uint32_t chunkIdx)
{
    const uint32_t bucket = threadIdx.x;
    if (bucket < bucketCount) {
        const uint32_t count = bucketCounts[bucket];
        asc_stcg(directoryGmAddr + bucket * directoryStride + chunkIdx,
                 count ? (static_cast<uint32_t>(bucketStarts[bucket]) << DIR_BITS) | count : 0U);
    }
}

template <typename ValueT, typename IndexT>
__simt_vf__ __aicore__ LAUNCH_BOUND(USED_THREAD1024) inline void DirectWithoutWorkspace(__gm__ ValueT* outputGm,
                                                                                        const __gm__ IndexT* indicesGm,
                                                                                        const __gm__ ValueT* updatesGm,
                                                                                        uint32_t count,
                                                                                        uint32_t varSize)
{
    using Traits = BucketTraits<ValueT, IndexT>;
    for (uint32_t updateIdx = blockIdx.x * blockDim.x + threadIdx.x; updateIdx < count;
         updateIdx += gridDim.x * blockDim.x) {
        typename Traits::UnsignedIndex outputIdx = 0;
        if (NormalizeScatterIndex(indicesGm[updateIdx], static_cast<typename Traits::UnsignedIndex>(varSize),
                                  outputIdx)) {
            outputGm[static_cast<uint32_t>(outputIdx)] = updatesGm[updateIdx];
        }
    }
}

template <typename ValueT, typename IndexT>
class KernelScatterElementsBucket {
public:
    using Traits = BucketTraits<ValueT, IndexT>;

    __aicore__ inline KernelScatterElementsBucket(const ScatterElementsV2BucketTilingData* tilingData, TPipe* pipe)
        : tilingData_(tilingData), pipe_(pipe)
    {}

    __aicore__ inline void Init(GM_ADDR output, GM_ADDR indices, GM_ADDR updates, GM_ADDR userWorkspace)
    {
        outputGmAddr_ = reinterpret_cast<__gm__ ValueT*>(output);
        userWorkspace_ = userWorkspace;
        indicesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ IndexT*>(indices), tilingData_->count);
        updatesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ ValueT*>(updates), tilingData_->count);
        if (userWorkspace_ == nullptr) {
            return;
        }
        indicesGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        updatesGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        InitBucketPools();
    }

    __aicore__ inline void Process()
    {
        if (userWorkspace_ == nullptr) {
            asc_vf_call<DirectWithoutWorkspace<ValueT, IndexT>>(dim3(USED_THREAD1024), outputGmAddr_,
                                                                indicesGm_.GetPhyAddr(), updatesGm_.GetPhyAddr(),
                                                                tilingData_->count, tilingData_->varSize);
            return;
        }
        if constexpr (sizeof(RecordT) == WORD_BYTES) {
            if (tilingData_->sorted != 0U) {
                if (tilingData_->chunk == SORT_CHUNK) {
                    RunBatches<SORT_CHUNK, true>();
                } else if (tilingData_->chunk == MEDIUM_SORT_CHUNK) {
                    RunBatches<MEDIUM_SORT_CHUNK, true>();
                } else {
                    RunBatches<SMALL_CHUNK, true>();
                }
                return;
            }
        }
        if (tilingData_->chunk == ATOMIC_CHUNK) {
            RunBatches<ATOMIC_CHUNK, false>();
        } else {
            RunBatches<SMALL_CHUNK, false>();
        }
    }

private:
    using RecordT = PackedRecord<ValueT>;

    __aicore__ inline void LoadInputTile(uint32_t chunkStart, uint32_t chunkSize, uint32_t tileIdx, uint32_t bufferIdx,
                                         event_t mte2ToVEvent)
    {
        const uint32_t tileOffset = tileIdx * MICRO;
        const uint32_t tileSize = AscendC::Std::min(MICRO, chunkSize - tileOffset);
        auto indicesLocal = workspaceLocal_[bufferIdx * Traits::INPUT_SLOT_BYTES].template ReinterpretCast<IndexT>();
        auto updatesLocal = workspaceLocal_[bufferIdx * Traits::INPUT_SLOT_BYTES + Traits::INDEX_SLOT_BYTES]
                                .template ReinterpretCast<ValueT>();
        indicesLocal.SetSize(MICRO);
        updatesLocal.SetSize(MICRO);
        DataCopyPad(indicesLocal, indicesGm_[chunkStart + tileOffset],
                    DataCopyExtParams{1, tileSize * static_cast<uint32_t>(sizeof(IndexT)), 0, 0, 0},
                    DataCopyPadExtParams<IndexT>{});
        DataCopyPad(updatesLocal, updatesGm_[chunkStart + tileOffset],
                    DataCopyExtParams{1, tileSize * static_cast<uint32_t>(sizeof(ValueT)), 0, 0, 0},
                    DataCopyPadExtParams<ValueT>{});
        SetFlag<HardEvent::MTE2_V>(mte2ToVEvent);
    }

    template <InputMode Mode>
    __aicore__ inline void StreamInputs(uint32_t chunkStart, uint32_t chunkSize, __ubuf__ uint32_t* bucketCounts,
                                        __ubuf__ RecordT* packedRecords, __ubuf__ uint32_t* bucketRanks,
                                        __ubuf__ uint8_t* bucketKeys = nullptr)
    {
        const uint32_t tileCount = (chunkSize + MICRO - 1U) / MICRO;
        const event_t inputReadyEvents[INPUT_BUFFERS] = {
            static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE2_V>()),
            static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE2_V>())};
        const event_t inputReuseEvents[INPUT_BUFFERS] = {
            static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_MTE2>()),
            static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_MTE2>())};

        LoadInputTile(chunkStart, chunkSize, 0U, 0U, inputReadyEvents[0]);
        for (uint32_t tileIdx = 0; tileIdx < tileCount; ++tileIdx) {
            const uint32_t bufferIdx = tileIdx & 1U;
            const uint32_t nextBufferIdx = bufferIdx ^ 1U;
            if (tileIdx + 1U < tileCount) {
                if (tileIdx >= 1U) {
                    WaitFlag<HardEvent::V_MTE2>(inputReuseEvents[nextBufferIdx]);
                }
                LoadInputTile(chunkStart, chunkSize, tileIdx + 1U, nextBufferIdx, inputReadyEvents[nextBufferIdx]);
            }
            WaitFlag<HardEvent::MTE2_V>(inputReadyEvents[bufferIdx]);
            const uint32_t tileOffset = tileIdx * MICRO;
            const uint32_t tileSize = AscendC::Std::min(MICRO, chunkSize - tileOffset);
            auto indicesUb = reinterpret_cast<__ubuf__ IndexT*>(
                workspaceLocal_[bufferIdx * Traits::INPUT_SLOT_BYTES].GetPhyAddr());
            auto updatesUb = reinterpret_cast<__ubuf__ ValueT*>(
                workspaceLocal_[bufferIdx * Traits::INPUT_SLOT_BYTES + Traits::INDEX_SLOT_BYTES].GetPhyAddr());
            if constexpr (Mode == InputMode::ASSIGN_RANK) {
                asc_vf_call<AssignRank<ValueT, IndexT>>(dim3(USED_THREAD1024), indicesUb, updatesUb, bucketCounts,
                                                        packedRecords + tileOffset, bucketRanks + tileOffset, tileSize,
                                                        tilingData_->varSize);
            } else {
                asc_vf_call<PackBucketKeys<ValueT, IndexT>>(dim3(USED_THREAD1024), indicesUb, updatesUb,
                                                            bucketKeys + tileOffset, packedRecords + tileOffset,
                                                            tileSize, tilingData_->varSize);
            }
            if (tileIdx + 2U < tileCount) {
                SetFlag<HardEvent::V_MTE2>(inputReuseEvents[bufferIdx]);
            }
        }

        for (uint32_t bufferIdx = 0; bufferIdx < INPUT_BUFFERS; ++bufferIdx) {
            pipe_->ReleaseEventID<HardEvent::MTE2_V>(inputReadyEvents[bufferIdx]);
            pipe_->ReleaseEventID<HardEvent::V_MTE2>(inputReuseEvents[bufferIdx]);
        }
    }

    template <uint32_t ChunkSize>
    __aicore__ inline void ProduceAtomicChunks(GlobalTensor<RecordT>& packedGm, __gm__ uint32_t* directoryGmAddr,
                                               uint32_t batchOffset, uint32_t batchSize, uint32_t bucketCount)
    {
        auto groupedRecordsLocal = workspaceLocal_.template ReinterpretCast<RecordT>();
        auto groupedRecordsUb = reinterpret_cast<__ubuf__ RecordT*>(groupedRecordsLocal.GetPhyAddr());
        auto packedRecords = reinterpret_cast<__ubuf__ RecordT*>(
            workspaceLocal_[tilingData_->recordOffset].GetPhyAddr());
        auto bucketRanks = reinterpret_cast<__ubuf__ uint32_t*>(workspaceLocal_[tilingData_->auxOffset].GetPhyAddr());
        auto bucketCounts = reinterpret_cast<__ubuf__ uint32_t*>(workspaceLocal_[tilingData_->tempOffset].GetPhyAddr());
        auto bucketStarts = bucketCounts + Traits::MAX_BUCKETS;
        const uint32_t chunkCount = (batchSize + ChunkSize - 1U) / ChunkSize;
        const uint32_t blockNum = GetBlockNum();
        const uint32_t firstChunkIdx = GetBlockIdx();
        const auto recordsReadyEvent = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_MTE3>());
        const auto recordsStoredEvent = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE3_MTE2>());

        for (uint32_t chunkIdx = firstChunkIdx; chunkIdx < chunkCount; chunkIdx += blockNum) {
            const uint32_t chunkSize = AscendC::Std::min(ChunkSize, batchSize - chunkIdx * ChunkSize);
            const bool hasNextChunk = (chunkIdx + blockNum < chunkCount);
            asc_vf_call<ClearBucketCounts<Traits::MAX_BUCKETS>>(dim3(512), bucketCounts);
            if (chunkIdx != firstChunkIdx) {
                WaitFlag<HardEvent::MTE3_MTE2>(recordsStoredEvent);
            }
            StreamInputs<InputMode::ASSIGN_RANK>(batchOffset + chunkIdx * ChunkSize, chunkSize, bucketCounts,
                                                 packedRecords, bucketRanks);
            asc_vf_call<WriteBucketOffsets<Traits::MAX_BUCKETS>>(
                dim3(LANES), bucketCounts, bucketStarts, directoryGmAddr, chunkIdx, tilingData_->pitch, bucketCount);
            asc_vf_call<GroupBucketRecords<RecordT>>(dim3(USED_THREAD1024), packedRecords, bucketRanks, bucketStarts,
                                                     groupedRecordsUb, chunkSize);
            SetFlag<HardEvent::V_MTE3>(recordsReadyEvent);
            WaitFlag<HardEvent::V_MTE3>(recordsReadyEvent);
            DataCopyPad(packedGm[chunkIdx * ChunkSize], groupedRecordsLocal,
                        DataCopyExtParams{1, chunkSize * static_cast<uint32_t>(sizeof(RecordT)), 0, 0, 0});
            if (hasNextChunk) {
                SetFlag<HardEvent::MTE3_MTE2>(recordsStoredEvent);
            }
        }
        pipe_->ReleaseEventID<HardEvent::V_MTE3>(recordsReadyEvent);
        pipe_->ReleaseEventID<HardEvent::MTE3_MTE2>(recordsStoredEvent);
    }

    template <uint32_t ChunkSize>
    __aicore__ inline void ProduceSortedChunks(GlobalTensor<uint32_t>& packedGm, __gm__ uint32_t* directoryGmAddr,
                                               uint32_t batchOffset, uint32_t batchSize, uint32_t bucketCount)
    {
        auto keys = reinterpret_cast<__ubuf__ uint8_t*>(workspaceLocal_[tilingData_->auxOffset].GetPhyAddr());
        auto records = reinterpret_cast<__ubuf__ uint32_t*>(workspaceLocal_[tilingData_->recordOffset].GetPhyAddr());
        auto sortedRecordsLocal = workspaceLocal_.template ReinterpretCast<uint32_t>();
        sortedRecordsLocal.SetSize(ChunkSize);
        auto sortedRecords = reinterpret_cast<__ubuf__ uint32_t*>(sortedRecordsLocal.GetPhyAddr());
        // Reuse the existing radix scratch: two byte vectors per record, then two 256-entry histograms.
        static_assert(ChunkSize <= UINT16_MAX && ChunkSize % VECTOR_LENGTH == 0);
        auto sortedKeys = reinterpret_cast<__ubuf__ uint8_t*>(workspaceLocal_[tilingData_->tempOffset].GetPhyAddr());
        auto localPermutation = sortedKeys + ChunkSize;
        auto bucketStarts = reinterpret_cast<__ubuf__ uint16_t*>(localPermutation + ChunkSize);
        auto bucketCounts = bucketStarts + RADIX_BINS;
        const uint32_t chunkCount = (batchSize + ChunkSize - 1U) / ChunkSize;
        const uint32_t blockNum = GetBlockNum();
        const uint32_t firstChunkIdx = GetBlockIdx();
        const auto recordsReadyEvent = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_MTE3>());
        const auto recordsStoredEvent = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE3_MTE2>());

        for (uint32_t chunkIdx = firstChunkIdx; chunkIdx < chunkCount; chunkIdx += blockNum) {
            const uint32_t chunkSize = AscendC::Std::min(ChunkSize, batchSize - chunkIdx * ChunkSize);
            const bool hasNextChunk = (chunkIdx + blockNum < chunkCount);
            if (chunkIdx != firstChunkIdx) {
                WaitFlag<HardEvent::MTE3_MTE2>(recordsStoredEvent);
            }
            StreamInputs<InputMode::PACK_KEYS>(batchOffset + chunkIdx * ChunkSize, chunkSize, nullptr, records, nullptr,
                                               keys);
            PipeBarrier<PIPE_V>();
            ByteRadix::BuildHistogramAndCopyKeys(keys, sortedKeys, bucketCounts, bucketStarts, chunkSize);
            PipeBarrier<PIPE_V>();
            ByteRadix::SortVectorKeys(sortedKeys, keys, localPermutation, chunkSize);
            PipeBarrier<PIPE_V>();
            ByteRadix::ScatterPackedRecords(sortedKeys, localPermutation, bucketStarts, records, sortedRecords,
                                            chunkSize);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(recordsReadyEvent);
            WaitFlag<HardEvent::V_MTE3>(recordsReadyEvent);
            DataCopyPad(packedGm[chunkIdx * ChunkSize], sortedRecordsLocal,
                        DataCopyExtParams{1, chunkSize * WORD_BYTES, 0, 0, 0});
            if (hasNextChunk) {
                SetFlag<HardEvent::MTE3_MTE2>(recordsStoredEvent);
            }
            asc_vf_call<WriteSortedDirectory>(dim3(256), bucketStarts, bucketCounts, directoryGmAddr, bucketCount,
                                              tilingData_->pitch, chunkIdx);
        }
        pipe_->ReleaseEventID<HardEvent::V_MTE3>(recordsReadyEvent);
        pipe_->ReleaseEventID<HardEvent::MTE3_MTE2>(recordsStoredEvent);
    }

    static constexpr uint32_t BUCKET_BYTES = Traits::BUCKET_SIZE * sizeof(ValueT);

    __aicore__ inline void InitBucketPools()
    {
        const uint32_t ubBytes = tilingData_->ubBytes;
        const uint32_t slotBytes = static_cast<uint32_t>(ConsumeSlotBytes(BUCKET_BYTES, tilingData_->pitch));
        consumeBufferNum_ = ubBytes >= DOUBLE_BUFFER_SLOTS * slotBytes ? DOUBLE_BUFFER_SLOTS : 1U;

        // Bind both pools before partitioning them. Only one pool is active in each batch phase.
        pipe_->InitBufPool(producePool_, ubBytes);
        pipe_->InitBufPool(consumePool_, ubBytes, producePool_);
        producePool_.InitBuffer(produceBuffer_, ubBytes);
        consumePool_.InitBuffer(valuesQueue_, consumeBufferNum_, BUCKET_BYTES);
        consumePool_.InitBuffer(directoryQueue_, consumeBufferNum_, slotBytes - BUCKET_BYTES);
    }

    struct BucketInput {
        LocalTensor<uint32_t> directory;
        LocalTensor<ValueT> values;
        uint32_t valueBytes = 0;
    };

    __aicore__ inline void LoadBucket(BucketInput& input, GlobalTensor<ValueT>& outputGm,
                                      GlobalTensor<uint32_t>& directoryGm, uint32_t bucketIdx, uint32_t chunkCount,
                                      event_t countReady)
    {
        auto directory = directoryQueue_.AllocTensor<uint32_t>();
        DataCopyPad(directory, directoryGm[bucketIdx * tilingData_->pitch],
                    DataCopyExtParams{1, chunkCount * WORD_BYTES, 0, 0, 0},
                    DataCopyPadExtParams<uint32_t>{false, 0, 0, 0});
        directoryQueue_.EnQue(directory);
        input.directory = directoryQueue_.DeQue<uint32_t>();
        auto directoryUb = reinterpret_cast<__ubuf__ uint32_t*>(input.directory.GetPhyAddr());
        asc_vf_call<CountBucketUpdates>(dim3(LANES), directoryUb, chunkCount);
        SetFlag<HardEvent::V_S>(countReady);
        WaitFlag<HardEvent::V_S>(countReady);
        DataSyncBarrier<MemDsbT::UB>();
        if (input.directory.GetValue(chunkCount) < SPARSE_LIMIT) {
            input.valueBytes = 0;
            return;
        }

        const uint32_t bucketStart = bucketIdx * Traits::BUCKET_SIZE;
        const uint32_t bucketSize = AscendC::Std::min(Traits::BUCKET_SIZE, tilingData_->varSize - bucketStart);
        input.valueBytes = bucketSize * sizeof(ValueT);
        input.values = valuesQueue_.AllocTensor<ValueT>();
        DataCopyPad(input.values, outputGm[bucketStart], DataCopyExtParams{1, input.valueBytes, 0, 0, 0},
                    DataCopyPadExtParams<ValueT>{false, 0, 0, 0});
    }

    template <uint32_t ChunkSize, bool UseSort>
    __aicore__ inline void ApplyBucket(BucketInput& current, GlobalTensor<ValueT>& outputGm,
                                       __gm__ RecordT* packedGmAddr, uint32_t bucketStart, uint32_t chunkCount)
    {
        auto directoryUb = reinterpret_cast<__ubuf__ uint32_t*>(current.directory.GetPhyAddr());
        if (current.valueBytes == 0) {
            constexpr auto mode = ApplyMode::SPARSE;
            __ubuf__ ValueT* unusedValues = nullptr;
            asc_vf_call<ApplyBucketUpdates<ValueT, mode, ChunkSize>>(dim3(APPLY_THREADS<mode>), packedGmAddr,
                                                                     directoryUb, unusedValues,
                                                                     outputGmAddr_ + bucketStart, chunkCount);
            directoryQueue_.FreeTensor(current.directory);
            return;
        }

        auto bucketValuesUb = reinterpret_cast<__ubuf__ ValueT*>(current.values.GetPhyAddr());
        constexpr auto mode = UseSort ? ApplyMode::DENSE_SORTED : ApplyMode::DENSE_ATOMIC;
        asc_vf_call<ApplyBucketUpdates<ValueT, mode, ChunkSize>>(dim3(APPLY_THREADS<mode>), packedGmAddr, directoryUb,
                                                                 bucketValuesUb, outputGmAddr_ + bucketStart,
                                                                 chunkCount);
        directoryQueue_.FreeTensor(current.directory);
        valuesQueue_.EnQue<TPosition::VECCALC, TPosition::VECOUT>(current.values);
        auto result = valuesQueue_.DeQue<TPosition::VECCALC, TPosition::VECOUT, ValueT>();
        DataCopyPad(outputGm[bucketStart], result, DataCopyExtParams{1, current.valueBytes, 0, 0, 0});
        valuesQueue_.FreeTensor(result);
    }

    template <uint32_t ChunkSize, bool UseSort>
    __aicore__ inline void ApplyBuckets(GlobalTensor<ValueT>& outputGm, __gm__ RecordT* packedGmAddr,
                                        GlobalTensor<uint32_t>& directoryGm, uint32_t batchSize, uint32_t bucketCount)
    {
        const uint32_t chunkCount = (batchSize + ChunkSize - 1U) / ChunkSize;
        const uint32_t blockNum = GetBlockNum();
        const uint32_t firstBucketIdx = GetBlockIdx();
        const bool prefetch = consumeBufferNum_ == DOUBLE_BUFFER_SLOTS;
        const auto countReady = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_S>());
        BucketInput pending;
        for (uint32_t bucketIdx = firstBucketIdx; bucketIdx < bucketCount; bucketIdx += blockNum) {
            if (!prefetch || bucketIdx == firstBucketIdx) {
                LoadBucket(pending, outputGm, directoryGm, bucketIdx, chunkCount, countReady);
            }
            BucketInput current;
            current.directory = pending.directory;
            current.valueBytes = pending.valueBytes;
            if (current.valueBytes != 0) {
                // Both directions share one FIFO. Publish the prefetched input only after the previous output
                // has been dequeued, so it cannot overtake that output.
                valuesQueue_.EnQue<TPosition::VECIN, TPosition::VECCALC>(pending.values);
                current.values = valuesQueue_.DeQue<TPosition::VECIN, TPosition::VECCALC, ValueT>();
            }
            const uint32_t nextBucketIdx = bucketIdx + blockNum;
            if (prefetch && nextBucketIdx < bucketCount) {
                LoadBucket(pending, outputGm, directoryGm, nextBucketIdx, chunkCount, countReady);
            }
            ApplyBucket<ChunkSize, UseSort>(current, outputGm, packedGmAddr, bucketIdx * Traits::BUCKET_SIZE,
                                            chunkCount);
        }
        pipe_->ReleaseEventID<HardEvent::V_S>(countReady);
    }

    template <uint32_t ChunkSize, bool UseSort>
    __aicore__ inline void RunBatches()
    {
        // Packed records and the bucket directory share USER_WORKSPACE_BYTES.
        const uint32_t directoryStride = tilingData_->pitch;
        const uint32_t count = tilingData_->count;
        const uint32_t varSize = tilingData_->varSize;
        const uint32_t bucketCount = (varSize + Traits::BUCKET_SIZE - 1U) / Traits::BUCKET_SIZE;
        const uint32_t batchCapacity = directoryStride * ChunkSize;
        auto packedGmAddr = reinterpret_cast<__gm__ RecordT*>(userWorkspace_);
        auto directoryGmAddr = reinterpret_cast<__gm__ uint32_t*>(packedGmAddr + batchCapacity);

        GlobalTensor<ValueT> outputGm;
        GlobalTensor<RecordT> packedGm;
        GlobalTensor<uint32_t> directoryGm;
        outputGm.SetGlobalBuffer(outputGmAddr_, varSize);
        packedGm.SetGlobalBuffer(packedGmAddr, batchCapacity);
        directoryGm.SetGlobalBuffer(directoryGmAddr, directoryStride * bucketCount);

        for (uint32_t batchOffset = 0; batchOffset < count; batchOffset += batchCapacity) {
            const uint32_t batchSize = AscendC::Std::min(batchCapacity, count - batchOffset);
            workspaceLocal_ = produceBuffer_.Get<uint8_t>();
            if constexpr (UseSort) {
                ProduceSortedChunks<ChunkSize>(packedGm, directoryGmAddr, batchOffset, batchSize, bucketCount);
            } else {
                ProduceAtomicChunks<ChunkSize>(packedGm, directoryGmAddr, batchOffset, batchSize, bucketCount);
            }
            // Reset hands the local UB to the next phase; SyncAll publishes GM records across cores.
            producePool_.Reset();
            SyncAll();
            ApplyBuckets<ChunkSize, UseSort>(outputGm, packedGmAddr, directoryGm, batchSize, bucketCount);
            consumePool_.Reset();
            if (batchOffset + batchCapacity < count) {
                SyncAll();
            }
        }
    }

    const ScatterElementsV2BucketTilingData* tilingData_;
    TPipe* pipe_;
    TBufPool<TPosition::VECCALC> producePool_;
    TBufPool<TPosition::VECCALC> consumePool_;
    TBuf<TPosition::VECCALC> produceBuffer_;
    LocalTensor<uint8_t> workspaceLocal_;
    // Queue depth is one per handoff. InitBuffer selects one or two physical buffers per queue.
    TQueBind<TPosition::VECIN, TPosition::VECOUT, 1> valuesQueue_;
    TQue<TPosition::VECIN, 1> directoryQueue_;
    uint8_t consumeBufferNum_ = 1;
    GlobalTensor<IndexT> indicesGm_;
    GlobalTensor<ValueT> updatesGm_;
    __gm__ ValueT* outputGmAddr_ = nullptr;
    GM_ADDR userWorkspace_ = nullptr;
};

} // namespace ScatterBucket
} // namespace ScatterElements
#endif // SCATTER_ELEMENTS_V2_BUCKET_H_
