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
 * \file scatter_elements_v2_bucket_config.h
 * \brief Shared Host/Kernel contract for arch35 1D bucket scatter (500xxxx).
 */
#ifndef SCATTER_ELEMENTS_V2_BUCKET_CONFIG_H_
#define SCATTER_ELEMENTS_V2_BUCKET_CONFIG_H_

#include <cstdint>

namespace ScatterBucketConfig {
// Reserve 4000000 for ScatterElements copy-only; use 500xxxx across both ScatterElements and ScatterElementsV2.
constexpr uint64_t BUCKET_KEY_BASE = 5000000;

constexpr uint64_t MakeBucketTilingKey(uint32_t indexBytes, uint32_t valueBytes)
{
    return BUCKET_KEY_BASE + (indexBytes == sizeof(int64_t) ? 1000U : 0U) + valueBytes;
}

constexpr uint64_t KEY_B8_IDX32 = MakeBucketTilingKey(sizeof(int32_t), sizeof(uint8_t));
constexpr uint64_t KEY_B16_IDX32 = MakeBucketTilingKey(sizeof(int32_t), sizeof(uint16_t));
constexpr uint64_t KEY_B16_IDX64 = MakeBucketTilingKey(sizeof(int64_t), sizeof(uint16_t));
constexpr uint64_t KEY_B32_IDX32 = MakeBucketTilingKey(sizeof(int32_t), sizeof(uint32_t));
constexpr uint64_t KEY_B32_IDX64 = MakeBucketTilingKey(sizeof(int64_t), sizeof(uint32_t));

// Each bucket occupies 128 KiB in UB. Each record contains the offset within it and the raw value bits.
struct BucketGeometry {
    uint32_t bucketSize;
    uint32_t maxBuckets;
};

template <uint32_t ValueBytes>
struct BucketPolicy;

template <>
struct BucketPolicy<sizeof(uint8_t)> {
    static constexpr uint32_t BUCKET_SIZE = 1U << 17;
    static constexpr uint32_t MAX_BUCKETS = 1024;
};

template <>
struct BucketPolicy<sizeof(uint16_t)> {
    static constexpr uint32_t BUCKET_SIZE = 1U << 16;
    static constexpr uint32_t MAX_BUCKETS = 512;
};

template <>
struct BucketPolicy<sizeof(uint32_t)> {
    static constexpr uint32_t BUCKET_SIZE = 1U << 15;
    static constexpr uint32_t MAX_BUCKETS = 1024;
};

constexpr BucketGeometry GetBucketGeometry(uint32_t valueBytes)
{
    if (valueBytes == sizeof(uint32_t)) {
        return {BucketPolicy<sizeof(uint32_t)>::BUCKET_SIZE, BucketPolicy<sizeof(uint32_t)>::MAX_BUCKETS};
    }
    return valueBytes == sizeof(uint8_t) ?
               BucketGeometry{BucketPolicy<sizeof(uint8_t)>::BUCKET_SIZE, BucketPolicy<sizeof(uint8_t)>::MAX_BUCKETS} :
               BucketGeometry{BucketPolicy<sizeof(uint16_t)>::BUCKET_SIZE, BucketPolicy<sizeof(uint16_t)>::MAX_BUCKETS};
}

constexpr uint32_t ATOMIC_CHUNK = 1U << 14;
constexpr uint32_t SORT_CHUNK = 16384;
constexpr uint32_t MEDIUM_SORT_CHUNK = 11264;
constexpr uint32_t RADIX_BINS = 256;

constexpr uint32_t BucketRadixScratchBytes(uint32_t chunk)
{
    // Temporary keys and lane permutations, plus 256 uint16 starts and 256 counts.
    return 2U * chunk + 2U * sizeof(uint16_t) * RADIX_BINS;
}
constexpr uint32_t SMALL_CHUNK = 8192;
constexpr uint32_t MICRO = 2048;
constexpr uint32_t INPUT_BUFFERS = 2;
constexpr uint32_t DOUBLE_BUFFER_SLOTS = 2;
constexpr uint32_t UB_ALIGN_BYTES = 32;
constexpr uint32_t WORD_BYTES = sizeof(uint32_t);
constexpr uint32_t ROW_ALIGN_WORDS = UB_ALIGN_BYTES / WORD_BYTES;
constexpr uint32_t USER_WORKSPACE_BYTES = 32U << 20;
constexpr uint32_t SORT_MIN_COUNT = USER_WORKSPACE_BYTES / WORD_BYTES;

constexpr uint32_t PackedRecordBytes(uint32_t valueBytes)
{
    return valueBytes == sizeof(uint32_t) ? sizeof(uint64_t) : sizeof(uint32_t);
}

constexpr uint32_t InputSlotBytes(uint32_t indexBytes, uint32_t valueBytes)
{
    return MICRO * (indexBytes + valueBytes);
}

constexpr uint32_t InputBufferBytes(uint32_t indexBytes, uint32_t valueBytes)
{
    return INPUT_BUFFERS * InputSlotBytes(indexBytes, valueBytes);
}

// Each Consume slot needs one value buffer and one independently aligned directory buffer.
// CountBucketUpdates writes one extra word after the active entries.
#if defined(__NPU_ARCH__)
__attribute__((cce_host)) __aicore__
#endif
    constexpr uint64_t
    ConsumeSlotBytes(uint64_t bucketBytes, uint32_t pitch)
{
    const uint64_t bytes = bucketBytes + (static_cast<uint64_t>(pitch) + 1U) * WORD_BYTES;
    return (bytes + UB_ALIGN_BYTES - 1U) / UB_ALIGN_BYTES * UB_ALIGN_BYTES;
}

struct BucketUbLayout {
    bool valid = false;
    uint32_t pitch = 0;
    uint32_t recordOffset = 0;
    uint32_t auxOffset = 0;
    uint32_t tempOffset = 0;
    uint32_t ubBytes = 0;
};

// Produce and Consume use separate pools backed by the same physical UB.
constexpr BucketUbLayout PlanBucketUbLayout(uint32_t indexBytes, uint32_t valueBytes, uint32_t bucketSize,
                                            uint32_t maxBuckets, uint32_t buckets, uint32_t chunk, bool sorted,
                                            uint64_t ubBudget)
{
    const uint32_t recordBytes = PackedRecordBytes(valueBytes);
    if (chunk == 0 || buckets == 0 || bucketSize == 0 || maxBuckets == 0 || (sorted && recordBytes != WORD_BYTES)) {
        return {};
    }
    // Each chunk owns one packed slot and one 32-bit directory entry per bucket.
    const uint32_t bytesPerChunk = chunk * recordBytes + buckets * WORD_BYTES;
    const uint32_t pitch = USER_WORKSPACE_BYTES / bytesPerChunk / ROW_ALIGN_WORDS * ROW_ALIGN_WORDS;
    if (pitch == 0) {
        return {};
    }
    const uint32_t inputBytes = InputBufferBytes(indexBytes, valueBytes);
    const uint32_t chunkWordsBytes = chunk * WORD_BYTES;
    const uint32_t packedBytes = chunk * recordBytes;
    // The input slots and grouped output are not live together. Packed input records follow both.
    const uint32_t recordOffset = inputBytes > packedBytes ? inputBytes : packedBytes;
    const uint32_t auxOffset = recordOffset + packedBytes;
    const uint32_t tempOffset = auxOffset + (sorted ? chunk : chunkWordsBytes);
    const uint64_t scratchBytes = sorted ? BucketRadixScratchBytes(chunk) : 2ULL * maxBuckets * WORD_BYTES;
    const uint64_t produceBytes = static_cast<uint64_t>(tempOffset) + scratchBytes;
    const uint64_t slotBytes = ConsumeSlotBytes(static_cast<uint64_t>(bucketSize) * valueBytes, pitch);
    const uint64_t doubleBufferBytes = DOUBLE_BUFFER_SLOTS * slotBytes;
    // Produce and Consume reuse the same UB. Never shrink a bucket or a chunk to enable ping-pong.
    const uint64_t consumeBytes = doubleBufferBytes <= ubBudget ? doubleBufferBytes : slotBytes;
    const uint64_t peakBytes = produceBytes > consumeBytes ? produceBytes : consumeBytes;
    const uint64_t alignedBytes = (peakBytes + UB_ALIGN_BYTES - 1U) / UB_ALIGN_BYTES * UB_ALIGN_BYTES;
    if (alignedBytes > ubBudget || alignedBytes > UINT32_MAX) {
        return {};
    }
    return {true, pitch, recordOffset, auxOffset, tempOffset, static_cast<uint32_t>(alignedBytes)};
}
} // namespace ScatterBucketConfig
#endif // SCATTER_ELEMENTS_V2_BUCKET_CONFIG_H_
