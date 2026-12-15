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
 * \file lru_cache_v2.h
 * \brief
 */

#ifndef LRU_CACHE_V2_KERNEL_H_
#define LRU_CACHE_V2_KERNEL_H_

#pragma once

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_atomic_functions.h"
#include "./lru_cache_v2_workspace_layout.h"

namespace Lru {
#ifdef __DAV_FPGA__
constexpr uint32_t THREAD_NUM = 128;
#else
constexpr uint32_t THREAD_NUM = 512;
#endif
constexpr uint32_t THREAD_NUM_LAUNCH_BOUND = 512;
constexpr int64_t WAY_NUM = 64;

__simt_callee__ __aicore__ inline int64_t LoadIdx(__gm__ int8_t* base, int64_t index, int64_t isInt64)
{
    if (isInt64 != 0) {
        return reinterpret_cast<__gm__ int64_t*>(base)[index];
    }
    return static_cast<int64_t>(reinterpret_cast<__gm__ int32_t*>(base)[index]);
}

__simt_callee__ __aicore__ inline void StoreIdx(__gm__ int8_t* base, int64_t index, int64_t value, int64_t isInt64)
{
    if (isInt64 != 0) {
        reinterpret_cast<__gm__ int64_t*>(base)[index] = value;
    } else {
        reinterpret_cast<__gm__ int32_t*>(base)[index] = static_cast<int32_t>(value);
    }
}

// Widest power-of-two access, in bytes, that both addresses and the row size
// allow. Tensor base addresses are aligned by the runtime; the per-row offset
// is a multiple of the row size, so the row size alone decides unless a base
// is not aligned.
__simt_callee__ __aicore__ inline int64_t CopyChunkBytes(int64_t bytes, __gm__ int8_t* a, __gm__ int8_t* b)
{
    const uint64_t addr = reinterpret_cast<uint64_t>(a) | reinterpret_cast<uint64_t>(b);
    for (int64_t chunk = 8; chunk > 1; chunk >>= 1) {
        if ((bytes & (chunk - 1)) == 0 && (addr & static_cast<uint64_t>(chunk - 1)) == 0) {
            return chunk;
        }
    }
    return 1;
}

__simt_callee__ __aicore__ inline void CopyChunk(__gm__ int8_t* dst, __gm__ int8_t* src, int64_t k, int64_t chunk)
{
    switch (chunk) {
        case 8:
            reinterpret_cast<__gm__ int64_t*>(dst)[k] = reinterpret_cast<__gm__ int64_t*>(src)[k];
            break;
        case 4:
            reinterpret_cast<__gm__ int32_t*>(dst)[k] = reinterpret_cast<__gm__ int32_t*>(src)[k];
            break;
        case 2:
            reinterpret_cast<__gm__ int16_t*>(dst)[k] = reinterpret_cast<__gm__ int16_t*>(src)[k];
            break;
        default:
            dst[k] = src[k];
            break;
    }
}

// Copies one embedding row with independent accesses issued in groups of four.
__simt_callee__ __aicore__ inline void CopyRow(__gm__ int8_t* dst, __gm__ int8_t* src, int64_t bytes, int64_t chunk)
{
    const int64_t n = bytes / chunk;
    int64_t k = 0;
    for (; k + 4 <= n; k += 4) {
        CopyChunk(dst, src, k, chunk);
        CopyChunk(dst, src, k + 1, chunk);
        CopyChunk(dst, src, k + 2, chunk);
        CopyChunk(dst, src, k + 3, chunk);
    }
    for (; k < n; ++k) {
        CopyChunk(dst, src, k, chunk);
    }
}

// User workspace layout (after the AscendC system workspace), int64-aligned:
//   ws[0]                        magic                          validates the persistent segment
//   ws[1]                        counter                        call counter (persists across calls)
//   ws[2 ..]                     stamps[setNumber * wayNumber]  recency stamp per slot (PERSISTS)
//   + setNumber * wayNumber      hitCnt[setNumber]              hit occurrences per set (per call)
//   + setNumber                  procCnt[setNumber]             exchanged misses per set (per call)
//   + setNumber                  overflowCnt[setNumber]         overflow misses per set (per call)
//   + setNumber                  overflowBase[setNumber]        first not_in_cache_index_list slot of the
//                                                               set (per call)
//   + setNumber                  plan[setNumber * wayNumber][3] victim slot, victim tag, missed index
//   + setNumber * wayNumber * 3  missBits[setNumber][wordsPerSet]
//                                                               one bit per index_list position: a miss of
//                                                               the set (per call; only when useBitmap != 0)
//   + setNumber * wordsPerSet    winner[dataRows]                 see "Write-back election" below
//                                                               (per call; only when useWinner != 0)
//   + dataRows                   hitLocal[setNumber][threads]    per-lane hit occurrences of the set
//                                                               (per call; only when useHitLocal != 0)
//   + setNumber * threads        missLocal[setNumber][threads]   per-lane misses of the set's bitmap words
//                                                               (per call; only when useMissLocal != 0)
//   + setNumber * threads        hitSlot[dataRows]               see "Tag lookup table" below
//                                                               (per call; only when useHitSlot != 0)
//   + dataRows                   exchWords[setNumber]            exchange/overflow boundary word per set
//   + setNumber                  exchInB[setNumber]              exchanges within the boundary word
//   + setNumber                  chunkBase[threads]              base slot of every lane's word range
//   + threads                    parallelOverflow[1]             1: word-parallel overflow path
//   + 1                          wordOverflow[wordsPerSet]       overflow misses per word (int32, per
//                                                               call; only when useWordOverflow != 0)
//   + wordsPerSet (rounded up
//     to int64; only when
//     useWordOverflow != 0)     missCnt[setNumber]             misses per set (per call); the last
//                                                               array, so every array before it keeps
//                                                               the offset it had without it
//
// The recency stamps and the call counter form the operator's cross-call
// state (recency stamps + call counter). They live
// in the workspace rather than in a tensor so that the operator prototype
// stays identical to the reference. Persistence of the workspace across
// calls is a runtime property (verified for the GE graph mode on Ascend
// 950PR: a fresh workspace is zero-initialised and a repeated RunGraph
// reuses it); the magic word guards the assumption — whenever it does not
// match (first call, a newly allocated workspace, or a different cache
// size) the stamps are reset and the operator degrades to within-call
// recency instead of reading stale words as timestamps.
// The magic folds in every static per-graph tiling field (see its
// computation in LruCacheV2Process), so a workspace recycled from a
// different case (batched single-op runs reuse the GE memory pool without
// zeroing) is treated as fresh. Cases that share every tiling field are not
// told apart: such a recycled workspace is still taken for a persistent one.
constexpr int64_t WS_MAGIC = static_cast<int64_t>(0x4C52555632565354LL);

// splitmix64 finalizer.
__simt_callee__ __aicore__ inline uint64_t MixMagic(uint64_t z)
{
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Write-back election. The reference resolves write-backs to one data row in
// a fixed order (flush: the highest slot; exchange: the replay order of the
// reference model), while lanes write concurrently. A row can be held by
// several slots of its set: an index that misses twice in one call is
// exchanged into two of them. When useWinner != 0 the lanes first elect that
// winner with atomicMax on winner[row] and only the winner performs the
// write-back. The rows a call writes back are reset to 0 right before the
// election, so the election never depends on the workspace being
// zero-initialised: the runtime may hand the kernel a recycled workspace
// (observed with batched single-op runs), and a stale entry that compares
// greater than this call's keys would silently suppress a write-back. The
// key packs the call number above the 29 bits that the slot and exchange
// fields need, so the election needs iterateTimestamp < 2^34. Without the
// election (no winner array, or a call number at that bound) a writer
// compares its row against the other candidates of the row's set itself;
// see the two write-back sites.
__simt_callee__ __aicore__ inline bool ElectionUsable(int64_t useWinner, int64_t iterateTimestamp)
{
    return useWinner != 0 && iterateTimestamp > 0 && iterateTimestamp < (static_cast<int64_t>(1) << 34);
}

__simt_callee__ __aicore__ inline int64_t ElectionKeyBase(int64_t iterateTimestamp) { return iterateTimestamp << 29; }

// Overflow reporting switches from the set-owner walk (one lane per set) to
// the word-parallel path once at least this many misses overflow: a lane
// needs several microseconds per entry, and below this count the extra
// passes over the bitmap cost more than they save.
constexpr int64_t PARALLEL_OVERFLOW_MIN = 4096;

// Tag lookup table. hitSlot[dataRows] maps a data row to the first cache
// slot of its home set that holds it, which is exactly the hit the 64-way
// tag search would find, so one load classifies an index instead of 64 tag
// loads (the dominant cost of a call). An entry is (call number << 24) |
// (maxSlot - slot): the call number in the high bits lets an entry of an
// earlier call be told apart without clearing the table per call, and
// taking the maximum over the slots of one row selects its smallest slot.
// The low field needs tag_num <= 2^24 and the key iterateTimestamp < 2^39.
// When useHitSlot != 0 the kernel builds the table in phase 0b and reads it
// in phase 1; otherwise it searches the tags of the index's set.

// Register image of one set's stamps. The owning lane loads the WAY_NUM
// stamps of a set once and then picks the victims of the set's exchanges
// without a further stamp load.
struct StampPlane {
    int64_t stamp[WAY_NUM];
    uint64_t taken; // bit `way`: already chosen as a victim
};

__simt_callee__ __aicore__ inline void LoadStampPlane(__gm__ int64_t* stamps, int64_t base, StampPlane& plane)
{
#pragma unroll
    for (int64_t way = 0; way < WAY_NUM; ++way) {
        plane.stamp[way] = stamps[base + way];
    }
    plane.taken = 0;
}

// Plans the exchange for the miss of rank `k` of a set (k below the set's
// exchange bound): the victim is the k-th way of the set in (ascending
// stamp, ties -> HIGHEST way) order — the reference sorts by stamp
// descending with a stable sort and reads from the end of the list.
// Repeated argmin with an upward scan and a `<=` comparison selects
// exactly that way; the chosen ways are masked out so none is picked twice.
// The chosen way is also stamped with this call's number (the largest
// stamp), which keeps it the most recent across calls.
__simt_callee__ __aicore__ inline void PlanExchange(StampPlane& plane, int64_t base, int64_t k, int64_t pos,
                                                    int64_t iterateTimestamp, __gm__ int64_t* stamps,
                                                    __gm__ int64_t* plan, __gm__ int8_t* tagRef,
                                                    __gm__ int8_t* indexList, int64_t isInt64)
{
    int64_t victimWay = 0;
    int64_t minTime = static_cast<int64_t>(0x7FFFFFFFFFFFFFFFULL);
#pragma unroll
    for (int64_t way = 0; way < WAY_NUM; ++way) {
        const int64_t wayTime = plane.stamp[way];
        if (((plane.taken >> way) & 1ULL) == 0 && wayTime <= minTime) {
            minTime = wayTime;
            victimWay = way;
        }
    }
    plane.taken |= 1ULL << victimWay;
    const int64_t victimSlot = base + victimWay;
    stamps[victimSlot] = iterateTimestamp;
    const int64_t planBase = (base + k) * PLAN_FIELDS;
    plan[planBase] = victimSlot;
    plan[planBase + 1] = LoadIdx(tagRef, victimSlot, isInt64);
    plan[planBase + 2] = LoadIdx(indexList, pos, isInt64);
}

// Sums `n` counters with eight independent accumulators, so that eight loads
// are in flight at a time instead of one load waiting for the one before it.
__simt_callee__ __aicore__ inline int64_t SumCounters(const __gm__ int64_t* counters, int64_t n)
{
    int64_t s0 = 0;
    int64_t s1 = 0;
    int64_t s2 = 0;
    int64_t s3 = 0;
    int64_t s4 = 0;
    int64_t s5 = 0;
    int64_t s6 = 0;
    int64_t s7 = 0;
    int64_t t = 0;
    for (; t + 8 <= n; t += 8) {
        s0 += counters[t];
        s1 += counters[t + 1];
        s2 += counters[t + 2];
        s3 += counters[t + 3];
        s4 += counters[t + 4];
        s5 += counters[t + 5];
        s6 += counters[t + 6];
        s7 += counters[t + 7];
    }
    int64_t sum = (s0 + s1) + (s2 + s3) + (s4 + s5) + (s6 + s7);
    for (; t < n; ++t) {
        sum += counters[t];
    }
    return sum;
}

__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM_LAUNCH_BOUND) inline void LruCacheV2Process(
    uint32_t blockId, uint32_t blockNum, int64_t setNumber, int64_t wayNumber, int64_t embeddingDim,
    int64_t embeddingBytes, int64_t indexListLen, int64_t preRouteShift, int64_t isInt64, int64_t dataRows,
    int64_t wordsPerSet, int64_t useBitmap, int64_t useWinner, int64_t useHitLocal, int64_t useMissLocal,
    int64_t useHitSlot, int64_t useWordOverflow, __gm__ int8_t* indexList, __gm__ int8_t* dataRef,
    __gm__ int8_t* cacheRef, __gm__ int8_t* tagRef, __gm__ int8_t* indexOffsetList, __gm__ int8_t* notInCacheIndexList,
    __gm__ int8_t* notInCacheNumber, __gm__ int8_t* isLastCall, __gm__ int64_t* ws)
{
    const uint64_t tid = static_cast<uint64_t>(blockId) * blockDim.x + threadIdx.x;
    const uint64_t totalThreadNum = static_cast<uint64_t>(blockNum) * blockDim.x;

    __gm__ int64_t* magic = ws;
    __gm__ int64_t* counter = ws + 1;
    __gm__ int64_t* stamps = ws + 2;
    __gm__ int64_t* hitCnt = stamps + setNumber * wayNumber;
    __gm__ int64_t* procCnt = hitCnt + setNumber;
    __gm__ int64_t* overflowCnt = procCnt + setNumber;
    __gm__ int64_t* overflowBase = overflowCnt + setNumber;
    __gm__ int64_t* plan = overflowBase + setNumber;
    __gm__ uint32_t* missBits = reinterpret_cast<__gm__ uint32_t*>(plan + setNumber * wayNumber * PLAN_FIELDS);
    // write-back election, one entry per data row (per call, only when useWinner != 0).
    // It follows the miss bitmap, which the host allocates only when useBitmap != 0
    // (the bitmap is a whole number of 32-bit words: round up to int64 alignment).
    const int64_t bitmapInt64 = useBitmap != 0 ? (setNumber * wordsPerSet * static_cast<int64_t>(sizeof(uint32_t)) +
                                                  WORKSPACE_ALIGN_BYTES - 1) /
                                                     WORKSPACE_ALIGN_BYTES :
                                                 0;
    __gm__ int64_t* winner = reinterpret_cast<__gm__ int64_t*>(plan + setNumber * wayNumber * PLAN_FIELDS) +
                             bitmapInt64;
    // per-lane hit counters, one row of `totalThreadNum` counters per set (per
    // call, only when useHitLocal != 0); they follow winner, whose size is
    // dataRows (0 when useWinner == 0). The tag lookup table follows them.
    __gm__ int64_t* hitLocal = winner + (useWinner != 0 ? dataRows : 0);
    // per-lane miss counts of the miss bitmap, one row of `totalThreadNum`
    // counts per set (per call, only when useMissLocal != 0)
    __gm__ int64_t* missLocal = hitLocal + (useHitLocal != 0 ? setNumber * static_cast<int64_t>(totalThreadNum) : 0);
    __gm__ int64_t* hitSlot = missLocal + (useMissLocal != 0 ? setNumber * static_cast<int64_t>(totalThreadNum) : 0);
    // Scratch of the word-parallel overflow path, all after the lookup table:
    // the exchange/overflow boundary per set, the base slot of every lane's
    // word range, the path flag, and the per-word overflow counts (the counts
    // only when useWordOverflow != 0).
    __gm__ int64_t* exchWords = hitSlot + (useHitSlot != 0 ? dataRows : 0);
    __gm__ int64_t* exchInB = exchWords + setNumber;
    __gm__ int64_t* chunkBase = exchInB + setNumber;
    __gm__ int64_t* parallelOverflow = chunkBase + static_cast<int64_t>(totalThreadNum);
    __gm__ int32_t* wordOverflow = reinterpret_cast<__gm__ int32_t*>(parallelOverflow + 1);
    // The last array of the workspace. The per-word counts are int32, so it
    // starts at the first int64 boundary after them. When the host could not
    // afford them (useWordOverflow == 0) they are not part of the workspace
    // and this array follows parallelOverflow directly.
    __gm__ int64_t* missCnt = parallelOverflow + 1 +
                              (useWordOverflow != 0 ?
                                   (wordsPerSet * static_cast<int64_t>(sizeof(int32_t)) + WORKSPACE_ALIGN_BYTES - 1) /
                                       WORKSPACE_ALIGN_BYTES :
                                   0);
    // Every static per-graph tiling field is folded into the magic, each with
    // its own odd multiplier so that different fields cannot cancel, and the
    // result goes through a splitmix64 finalizer: the XOR of the products has
    // structure of its own (the low k bits of a product depend on the low k
    // bits of its factor only), the finalizer makes every input bit move
    // about half of the output bits. A workspace recycled for a different
    // case (batched single-op runs reuse the GE memory pool without zeroing)
    // is thereby treated as fresh unless every field matches. The index_list
    // length is deliberately NOT folded: it changes from call to call within
    // one graph, and folding it would discard the LRU state of a legitimately
    // persistent workspace.
    const uint64_t magicMix = static_cast<uint64_t>(setNumber * wayNumber) * 0x9E3779B97F4A7C15ULL ^
                              static_cast<uint64_t>(embeddingDim) * 0xC2B2AE3D27D4EB4FULL ^
                              static_cast<uint64_t>(embeddingBytes) * 0x165667B19E3779F9ULL ^
                              static_cast<uint64_t>(preRouteShift) * 0x27D4EB2F165667C5ULL ^
                              static_cast<uint64_t>(isInt64) * 0x94D049BB133111EBULL ^
                              static_cast<uint64_t>(dataRows) * 0x2545F4914F6CDD1DULL;
    const int64_t expectedMagic = static_cast<int64_t>(MixMagic(static_cast<uint64_t>(WS_MAGIC) ^ magicMix));

    // Phase 0: validate the persistent segment and reset the per-call
    // scratch. Every lane reads the magic before anyone writes it; when it
    // does not match, each owning lane zeroes its own sets' stamps. Plain
    // stores are safe: every consumer runs after the barrier below. The call
    // counter is advanced by lane 0 before the barrier, so one barrier
    // serves both the reset and the counter.
    const bool fresh = magic[0] != expectedMagic;
    const int64_t isLast = LoadIdx(isLastCall, 0, isInt64);
    if (tid == 0) {
        StoreIdx(notInCacheNumber, 0, 0, isInt64);
        if (fresh) {
            counter[0] = 0;
        }
        asc_atomic_add(counter, static_cast<int64_t>(1));
    }
    for (int64_t set = static_cast<int64_t>(tid); set < setNumber; set += static_cast<int64_t>(totalThreadNum)) {
        if (fresh) {
            for (int64_t way = 0; way < wayNumber; ++way) {
                stamps[set * wayNumber + way] = 0;
            }
        }
        hitCnt[set] = 0;
        missCnt[set] = 0;
    }
    if (useBitmap != 0) {
        const int64_t totalWords = setNumber * wordsPerSet;
        for (int64_t w = static_cast<int64_t>(tid); w < totalWords; w += static_cast<int64_t>(totalThreadNum)) {
            missBits[w] = 0;
        }
    }
    // Scratch of the incremental path. The per-lane hit counters are per
    // call: every incremental call starts them at 0. The tag lookup table
    // is reset whenever the workspace is fresh, flush calls included: a
    // later call with the same tiling fields may reuse this workspace
    // without seeing it as fresh (the magic already matches), and it must
    // not read table words that this operator never wrote — a value larger
    // than its own key would survive the atomic max of phase 0b and make a
    // cached row read as a miss. After the reset the entries carry the call
    // number (phase 0b), so no per-call reset is needed.
    if (isLast != 1 && useHitLocal != 0) {
        const int64_t totalLocal = setNumber * static_cast<int64_t>(totalThreadNum);
        for (int64_t h = static_cast<int64_t>(tid); h < totalLocal; h += static_cast<int64_t>(totalThreadNum)) {
            hitLocal[h] = 0;
        }
    }
    if (useHitSlot != 0 && fresh) {
        for (int64_t r = static_cast<int64_t>(tid); r < dataRows; r += static_cast<int64_t>(totalThreadNum)) {
            hitSlot[r] = 0;
        }
    }
    asc_syncthreads();
    // Publish the magic only after every lane finished zeroing.
    if (tid == 0 && fresh) {
        magic[0] = expectedMagic;
    }
    const int64_t iterateTimestamp = counter[0];

    // Phase 0b (tag lookup table): hitSlot[row] holds, for a row cached in
    // its home set, (call number << 24) | (maxSlot - first slot of the row):
    // the maximum over the slots of a row is taken, so the smallest slot of
    // the row wins, which is the first matching way. A slot whose tag lies
    // outside [0, dataRows), or in a set other than the tag's home set, is
    // left out: the kernel only searches the index's own set, so such a
    // slot never matches. Entries of earlier calls carry their own call
    // number and read as misses.
    const int64_t maxSlot = setNumber * wayNumber - 1;
    if (useHitSlot != 0 && isLast != 1) {
        for (int64_t slot = static_cast<int64_t>(tid); slot <= maxSlot; slot += static_cast<int64_t>(totalThreadNum)) {
            const int64_t tagValue = LoadIdx(tagRef, slot, isInt64);
            // setNumber is a power of two and wayNumber is the constant
            // WAY_NUM, so the home set is a bit mask and the slot's set a shift.
            if (tagValue >= 0 && tagValue < dataRows &&
                ((tagValue >> preRouteShift) & (setNumber - 1)) == (slot / WAY_NUM)) {
                asc_atomic_max(hitSlot + tagValue, (iterateTimestamp << 24) | (maxSlot - slot));
            }
        }
        asc_syncthreads();
    }

    // Flush only on exactly 1, as in the reference kernel (is_last_call == 1);
    // any other value takes the incremental path below.
    if (isLast == 1) {
        const int64_t chunk = CopyChunkBytes(embeddingBytes, dataRef, cacheRef);
        const int64_t slotNumber = setNumber * wayNumber;
        const bool elect = ElectionUsable(useWinner, iterateTimestamp);
        if (elect) {
            // The reference writes the slots back in ascending order, so the
            // highest slot of a row holds the value that survives.
            const int64_t keyBase = ElectionKeyBase(iterateTimestamp);
            for (int64_t slot = static_cast<int64_t>(tid); slot < slotNumber;
                 slot += static_cast<int64_t>(totalThreadNum)) {
                const int64_t tagValue = LoadIdx(tagRef, slot, isInt64);
                if (tagValue >= 0 && tagValue < dataRows) {
                    winner[tagValue] = 0;
                }
            }
            asc_syncthreads();
            for (int64_t slot = static_cast<int64_t>(tid); slot < slotNumber;
                 slot += static_cast<int64_t>(totalThreadNum)) {
                const int64_t tagValue = LoadIdx(tagRef, slot, isInt64);
                if (tagValue >= 0 && tagValue < dataRows) {
                    asc_atomic_max(winner + tagValue, keyBase | slot);
                }
            }
            asc_syncthreads();
            for (int64_t slot = static_cast<int64_t>(tid); slot < slotNumber;
                 slot += static_cast<int64_t>(totalThreadNum)) {
                const int64_t tagValue = LoadIdx(tagRef, slot, isInt64);
                if (tagValue >= 0 && tagValue < dataRows && winner[tagValue] == (keyBase | slot)) {
                    CopyRow(dataRef + tagValue * embeddingBytes, cacheRef + slot * embeddingBytes, embeddingBytes,
                            chunk);
                }
            }
        } else {
            // No election array. The reference writes the slots back in
            // ascending order, so the highest slot of a row survives. With
            // well-formed tags every slot of a row lies in the row's home
            // set, so a slot is the survivor exactly when no higher slot of
            // its set holds the same tag; anything else would let several
            // lanes write one data row at once.
            for (int64_t slot = static_cast<int64_t>(tid); slot < slotNumber;
                 slot += static_cast<int64_t>(totalThreadNum)) {
                const int64_t tagValue = LoadIdx(tagRef, slot, isInt64);
                // Guard: an out-of-range tag would write-back to a foreign data row.
                if (tagValue < 0 || tagValue >= dataRows) {
                    continue;
                }
                const int64_t setEnd = slot - slot % WAY_NUM + WAY_NUM;
                bool superseded = false;
                for (int64_t other = slot + 1; other < setEnd; ++other) {
                    if (LoadIdx(tagRef, other, isInt64) == tagValue) {
                        superseded = true;
                        break;
                    }
                }
                if (!superseded) {
                    CopyRow(dataRef + tagValue * embeddingBytes, cacheRef + slot * embeddingBytes, embeddingBytes,
                            chunk);
                }
            }
        }
        // The reference kernel leaves index_offset_list / not_in_cache_index_list
        // untouched on a flush; define them as 0 so the outputs do not depend
        // on the output buffer's initial content (not_in_cache_number was
        // already zeroed in phase 0).
        for (int64_t i = static_cast<int64_t>(tid); i < indexListLen; i += static_cast<int64_t>(totalThreadNum)) {
            StoreIdx(indexOffsetList, i, 0, isInt64);
            StoreIdx(notInCacheIndexList, i, 0, isInt64);
        }
        return;
    }

    // Phase 1 (classify): the index list is processed word by word, 32
    // positions each, word w by lane w % totalThreadNum. Every position is
    // classified against the INITIAL tag state; no tag is modified here, so
    // an index that missed earlier in this call is still classified as a
    // miss when it repeats. A hit stamps its way with this call's number (so
    // it sorts as the most recent) and counts as ONE cache entry for the
    // exchange bound, repeats included (reference cache_cnt). The count is
    // kept per lane in hitLocal and summed in phase 2: a contended atomic
    // add per hit is a dominant cost of small calls. A miss is recorded,
    // one bit per index_list position, in the set's miss bitmap; a word of
    // the bitmap only receives bits of the lane that owns its positions, so
    // a plain read-modify-write replaces the atomic or.
    // Tag lookup: with hitSlot (see "Tag lookup table" above) a hit is one
    // load of the row's slot; otherwise the 64 tags of the index's set are
    // read with independent loads and the first equal way wins.
    // Counting folded into the loop: every lane records the total misses of
    // each of its words (reused by the word-parallel overflow path). With a
    // single set the lane's word is one bitmap word: the miss bits of its 32
    // positions are collected in a register and stored once instead of a
    // read-modify-write per miss, and the lane also sums its misses in a
    // register, so the separate counting pass below is skipped.
    const int64_t laneCount = static_cast<int64_t>(totalThreadNum);
    __gm__ int64_t* const myHit = useHitLocal != 0 ? hitLocal + static_cast<int64_t>(tid) : nullptr;
    const bool wordOwned = useBitmap != 0 && setNumber == 1;
    const bool missFolded = wordOwned && useMissLocal != 0;
    int64_t myMissTotal = 0;
    for (int64_t w = static_cast<int64_t>(tid); w < wordsPerSet; w += laneCount) {
        const int64_t posEnd = (w + 1) * BITMAP_BITS_PER_WORD < indexListLen ? (w + 1) * BITMAP_BITS_PER_WORD :
                                                                               indexListLen;
        uint32_t wordMask = 0;
        int64_t wordMisses = 0;
        for (int64_t i = w * BITMAP_BITS_PER_WORD; i < posEnd; ++i) {
            const int64_t index = LoadIdx(indexList, i, isInt64);
            // Guard: an out-of-range index would read a foreign data row on load.
            if (index < 0 || index >= dataRows) {
                StoreIdx(indexOffsetList, i, -1, isInt64);
                continue;
            }
            // setNumber is a power of two (the tiling rejects anything else),
            // so the home set is a bit mask.
            const int64_t set = (index >> preRouteShift) & (setNumber - 1);
            const int64_t base = set * wayNumber;
            int64_t hitWay = -1;
            if (useHitSlot != 0) {
                const int64_t entry = hitSlot[index];
                // A stale entry carries another call's number and is a miss.
                if ((entry >> 24) == iterateTimestamp) {
                    // the slot lies in the index's own set (phase 0b only
                    // tables slots of the tag's home set): back to a way
                    hitWay = maxSlot - (entry & 0xFFFFFF) - base;
                }
            } else {
#pragma unroll 8
                for (int64_t way = 0; way < WAY_NUM; ++way) {
                    const int64_t tagValue = LoadIdx(tagRef, base + way, isInt64);
                    if (tagValue == index && hitWay < 0) {
                        hitWay = way;
                    }
                }
            }
            if (hitWay >= 0) {
                StoreIdx(indexOffsetList, i, (base + hitWay) * embeddingDim, isInt64);
                if (useHitLocal != 0) {
                    myHit[set * laneCount] += 1;
                } else {
                    asc_atomic_add(hitCnt + set, static_cast<int64_t>(1));
                }
                stamps[base + hitWay] = iterateTimestamp;
            } else {
                StoreIdx(indexOffsetList, i, -1, isInt64);
                if (useBitmap != 0) {
                    if (wordOwned) {
                        wordMask |= 1U << (i & (BITMAP_BITS_PER_WORD - 1));
                    } else {
                        __gm__ uint32_t* word = missBits + set * wordsPerSet + w;
                        *word |= 1U << (i & (BITMAP_BITS_PER_WORD - 1));
                    }
                }
                ++wordMisses;
            }
        }
        if (wordOwned) {
            missBits[w] = wordMask;
        }
        if (useWordOverflow != 0) {
            wordOverflow[w] = static_cast<int32_t>(wordMisses);
        }
        myMissTotal += wordMisses;
    }
    if (missFolded) {
        // Single set: every lane adds its own register total, one atomic add
        // per lane with misses and no store / reload of the count.
        if (myMissTotal != 0) {
            asc_atomic_add(missCnt, myMissTotal);
        }
    }
    asc_syncthreads();

    // Miss counts per set without a serial walk over the bitmap: every lane
    // sums the misses of each set over its own range of words and stores one
    // count per set in missLocal[set][lane]; the counts of a set are then
    // totalled by the lanes themselves (see the reduction below). A lane
    // writes each of its counts once, so the array needs no reset. With a
    // single set phase 1 already produced the counts.
    if (useMissLocal != 0 && !missFolded) {
        const int64_t missRangeLen = (wordsPerSet + laneCount - 1) / laneCount;
        const int64_t missRangeLo = static_cast<int64_t>(tid) * missRangeLen;
        const int64_t missRangeHi = missRangeLo + missRangeLen < wordsPerSet ? missRangeLo + missRangeLen : wordsPerSet;
        __gm__ int64_t* const myMiss = missLocal + static_cast<int64_t>(tid);
        for (int64_t set = 0; set < setNumber; ++set) {
            const __gm__ uint32_t* bits = missBits + set * wordsPerSet;
            int64_t count = 0;
            for (int64_t w = missRangeLo; w < missRangeHi; ++w) {
                uint32_t word = bits[w];
                while (word != 0) {
                    word &= word - 1U;
                    ++count;
                }
            }
            myMiss[set * laneCount] = count;
        }
        asc_syncthreads();
    }

    // Per-lane counters -> per-set totals. No lane walks the (up to
    // laneCount) counters of a set one after another: the lanes are split
    // into groups of `lanesPerSet` lanes per set and every lane adds up one
    // contiguous range of its sets' counters, a single atomic add per set.
    // With few sets a lane reads one counter of a set; with many sets the
    // group is a single lane whose range is the whole row, so a lane never
    // reads more counters than the set's owner used to.
    if (useHitLocal != 0 || (useMissLocal != 0 && !missFolded)) {
        const int64_t lanesPerSet = setNumber < laneCount ? laneCount / setNumber : 1;
        const int64_t setsInFlight = laneCount / lanesPerSet;
        const int64_t range = laneCount / lanesPerSet;
        const int64_t lo = static_cast<int64_t>(tid) % lanesPerSet * range;
        for (int64_t set = static_cast<int64_t>(tid) / lanesPerSet; set < setNumber; set += setsInFlight) {
            if (useHitLocal != 0) {
                const int64_t hits = SumCounters(hitLocal + set * laneCount + lo, range);
                if (hits != 0) {
                    asc_atomic_add(hitCnt + set, hits);
                }
            }
            if (useMissLocal != 0 && !missFolded) {
                const int64_t misses = SumCounters(missLocal + set * laneCount + lo, range);
                if (misses != 0) {
                    asc_atomic_add(missCnt + set, misses);
                }
            }
        }
        asc_syncthreads();
    }

    // Phase 2 (plan), three steps separated by barriers.
    // 2a. Each owning lane bounds the exchanges of its sets by
    // (wayNumber - hit occurrences), as in the reference, using the set's hit
    // and miss totals. The first `processed` misses of a set in index_list
    // order are exchanged; the remaining ones are the set's OVERFLOW: not
    // exchanged, reported through not_in_cache_index_list /
    // not_in_cache_number.
    for (int64_t set = static_cast<int64_t>(tid); set < setNumber; set += laneCount) {
        const int64_t hits = hitCnt[set];
        int64_t quota = wayNumber - hits;
        if (quota < 0) {
            quota = 0;
        }
        int64_t miss = 0;
        if (useBitmap != 0) {
            if (useMissLocal != 0) {
                miss = missCnt[set];
            } else {
                // Too many sets for the per-lane counts: walk the set's
                // words directly.
                const __gm__ uint32_t* bits = missBits + set * wordsPerSet;
                for (int64_t w = 0; w < wordsPerSet; ++w) {
                    uint32_t word = bits[w];
                    while (word != 0) {
                        word &= word - 1U;
                        ++miss;
                    }
                }
            }
        } else {
            // Scan mode (bitmap too large for the workspace): position p is a
            // miss of this set iff it is in range, belongs to the set and
            // phase 1 wrote -1 for it.
            for (int64_t p = 0; p < indexListLen; ++p) {
                if (LoadIdx(indexOffsetList, p, isInt64) != -1) {
                    continue;
                }
                const int64_t index = LoadIdx(indexList, p, isInt64);
                if (index < 0 || index >= dataRows || ((index >> preRouteShift) & (setNumber - 1)) != set) {
                    continue;
                }
                ++miss;
            }
        }
        const int64_t processed = miss < quota ? miss : quota;
        procCnt[set] = processed;
        overflowCnt[set] = miss - processed;
    }
    asc_syncthreads();

    // 2b. Lane 0 lays the overflow out set by set: overflowBase[set] is the
    // set's first not_in_cache_index_list slot, so every overflow entry has
    // a fixed address and no atomic slot allocation is needed. The order of
    // the entries is not part of the contract (pre_compare sorts the first
    // not_in_cache_number entries on both sides).
    if (tid == 0) {
        int64_t overflowTotal = 0;
        for (int64_t set = 0; set < setNumber; ++set) {
            overflowBase[set] = overflowTotal;
            overflowTotal += overflowCnt[set];
        }
        StoreIdx(notInCacheNumber, 0, overflowTotal, isInt64);
        // The set-owner walk below takes one lane several microseconds per
        // overflow entry; with many of them every lane writes the overflow of
        // the words it owns instead (the second branch of 2c).
        parallelOverflow[0] = useWordOverflow != 0 && useBitmap != 0 && overflowTotal >= PARALLEL_OVERFLOW_MIN ? 1 : 0;
    }
    asc_syncthreads();

    if (parallelOverflow[0] == 0) {
        // 2c. Each owning lane walks its sets' misses in index_list order: the
        // first procCnt[set] of them are planned as exchanges (see
        // PlanExchange for the victim order), every later one is written to its
        // overflow slot.
        for (int64_t set = static_cast<int64_t>(tid); set < setNumber; set += laneCount) {
            const int64_t base = set * wayNumber;
            const int64_t processed = procCnt[set];
            const int64_t firstOverflow = overflowBase[set];
            StampPlane plane;
            if (processed > 0) {
                LoadStampPlane(stamps, base, plane);
            }
            int64_t ordinal = 0;
            if (useBitmap != 0) {
                const __gm__ uint32_t* bits = missBits + set * wordsPerSet;
                for (int64_t w = 0; w < wordsPerSet; ++w) {
                    uint32_t word = bits[w];
                    while (word != 0) {
                        int64_t bit = 0;
                        while (((word >> bit) & 1U) == 0) {
                            ++bit;
                        }
                        const int64_t pos = w * BITMAP_BITS_PER_WORD + bit;
                        if (ordinal < processed) {
                            PlanExchange(plane, base, ordinal, pos, iterateTimestamp, stamps, plan, tagRef, indexList,
                                         isInt64);
                        } else {
                            StoreIdx(notInCacheIndexList, firstOverflow + ordinal - processed,
                                     LoadIdx(indexList, pos, isInt64), isInt64);
                        }
                        ++ordinal;
                        word &= word - 1U;
                    }
                }
            } else {
                for (int64_t p = 0; p < indexListLen; ++p) {
                    if (LoadIdx(indexOffsetList, p, isInt64) != -1) {
                        continue;
                    }
                    const int64_t index = LoadIdx(indexList, p, isInt64);
                    if (index < 0 || index >= dataRows || ((index >> preRouteShift) & (setNumber - 1)) != set) {
                        continue;
                    }
                    if (ordinal < processed) {
                        PlanExchange(plane, base, ordinal, p, iterateTimestamp, stamps, plan, tagRef, indexList,
                                     isInt64);
                    } else {
                        StoreIdx(notInCacheIndexList, firstOverflow + ordinal - processed, index, isInt64);
                    }
                    ++ordinal;
                }
            }
        }
    } else {
        // 2c, word-parallel path.
        // (0) Each owning lane plans the exchanges of its sets and locates the
        // boundary: it walks the set's misses from the start until it has
        // seen procCnt[set] of them. exchWords[set] is the word holding the
        // last exchange and exchInB[set] the number of exchanges within that
        // word; every miss of the set in an earlier word is an exchange, every
        // later one overflows. A set without exchanges has exchWords -1.
        for (int64_t set = static_cast<int64_t>(tid); set < setNumber; set += laneCount) {
            const int64_t base = set * wayNumber;
            const int64_t processed = procCnt[set];
            const __gm__ uint32_t* bits = missBits + set * wordsPerSet;
            StampPlane plane;
            if (processed > 0) {
                LoadStampPlane(stamps, base, plane);
            }
            exchWords[set] = -1;
            exchInB[set] = 0;
            int64_t k = 0;
            for (int64_t w = 0; w < wordsPerSet && k < processed; ++w) {
                const int64_t before = k;
                uint32_t word = bits[w];
                while (word != 0 && k < processed) {
                    int64_t bit = 0;
                    while (((word >> bit) & 1U) == 0) {
                        ++bit;
                    }
                    PlanExchange(plane, base, k, w * BITMAP_BITS_PER_WORD + bit, iterateTimestamp, stamps, plan, tagRef,
                                 indexList, isInt64);
                    ++k;
                    word &= word - 1U;
                }
                if (k == processed && k > before) {
                    exchWords[set] = w;
                    exchInB[set] = k - before;
                }
            }
        }
        asc_syncthreads();

        // (1) Overflow misses of every word, over all sets: word w holds,
        // for each set, its misses except the exchanges (see step 0). Phase 1
        // left the total misses of every word in wordOverflow, so only the
        // exchanges are counted here.
        for (int64_t w = static_cast<int64_t>(tid); w < wordsPerSet; w += laneCount) {
            int64_t count = wordOverflow[w];
            for (int64_t set = 0; set < setNumber; ++set) {
                const int64_t exchWord = exchWords[set];
                int64_t exch = 0;
                if (w < exchWord) {
                    // every miss of the set in this word is an exchange
                    uint32_t word = missBits[set * wordsPerSet + w];
                    while (word != 0) {
                        word &= word - 1U;
                        ++exch;
                    }
                } else if (w == exchWord) {
                    exch = exchInB[set];
                }
                count -= exch;
            }
            wordOverflow[w] = static_cast<int32_t>(count);
        }
        asc_syncthreads();

        // (2) Two-level exclusive scan of the word counts, so that the
        // misses of word w are written from slot chunkBase[lane] plus the
        // count of the lane's earlier words on: every lane sums its own range
        // of words first, then lane 0 scans the (at most laneCount) range
        // sums, so no lane walks the whole index list.
        const int64_t rangeLen = (wordsPerSet + laneCount - 1) / laneCount;
        const int64_t rangeLo = static_cast<int64_t>(tid) * rangeLen;
        const int64_t rangeHi = rangeLo + rangeLen < wordsPerSet ? rangeLo + rangeLen : wordsPerSet;
        int64_t rangeSum = 0;
        for (int64_t w = rangeLo; w < rangeHi; ++w) {
            rangeSum += wordOverflow[w];
        }
        chunkBase[static_cast<int64_t>(tid)] = rangeSum;
        asc_syncthreads();
        if (tid == 0) {
            int64_t running = 0;
            for (int64_t t = 0; t < laneCount; ++t) {
                const int64_t sum = chunkBase[t];
                chunkBase[t] = running;
                running += sum;
            }
        }
        asc_syncthreads();

        // (3) Write: every lane writes the overflow of its own range of words,
        // word by word at the running slot offset.
        int64_t running = chunkBase[static_cast<int64_t>(tid)];
        for (int64_t w = rangeLo; w < rangeHi; ++w) {
            const int64_t start = running;
            int64_t written = 0;
            for (int64_t set = 0; set < setNumber; ++set) {
                uint32_t word = missBits[set * wordsPerSet + w];
                if (word == 0) {
                    continue;
                }
                // Misses of this word that are exchanges: all of them before
                // the boundary word, the first exchInB in it, none after.
                int64_t skip = 0;
                if (w < exchWords[set]) {
                    skip = WAY_NUM;
                } else if (w == exchWords[set]) {
                    skip = exchInB[set];
                }
                while (word != 0) {
                    int64_t bit = 0;
                    while (((word >> bit) & 1U) == 0) {
                        ++bit;
                    }
                    word &= word - 1U;
                    if (skip > 0) {
                        --skip;
                        continue;
                    }
                    StoreIdx(notInCacheIndexList, start + written,
                             LoadIdx(indexList, w * BITMAP_BITS_PER_WORD + bit, isInt64), isInt64);
                    ++written;
                }
            }
            running = start + written;
        }
    }
    asc_syncthreads();

    // Phase 3 (exchange): all lanes share the row copies; each job performs
    // one exchange. Within an exchange the write-back of every chunk precedes
    // its load, as the sequential reference does: both touch the same cache
    // row. When several exchanges write back to one data row (a row held by
    // several slots of its set), the election makes the exchange that comes
    // last in the reference replay order win: lane order first, then set,
    // then miss rank. With well-formed tags those exchanges all belong to
    // the row's home set, so without the election an exchange is the winner
    // exactly when no later exchange of the same set has the same victim
    // tag.
    const int64_t chunk = CopyChunkBytes(embeddingBytes, dataRef, cacheRef);
    const int64_t chunksPerRow = embeddingBytes / chunk;
    const int64_t exchangeNumber = setNumber * wayNumber;
    const bool elect = ElectionUsable(useWinner, iterateTimestamp);
    if (elect) {
        for (int64_t e = static_cast<int64_t>(tid); e < exchangeNumber; e += static_cast<int64_t>(totalThreadNum)) {
            const int64_t set = e / WAY_NUM;
            if (e % WAY_NUM >= procCnt[set]) {
                continue;
            }
            const int64_t victimTag = plan[e * PLAN_FIELDS + 1];
            if (victimTag >= 0 && victimTag < dataRows) {
                winner[victimTag] = 0;
            }
        }
        asc_syncthreads();
        for (int64_t e = static_cast<int64_t>(tid); e < exchangeNumber; e += static_cast<int64_t>(totalThreadNum)) {
            const int64_t set = e / WAY_NUM;
            if (e % WAY_NUM >= procCnt[set]) {
                continue;
            }
            const int64_t victimTag = plan[e * PLAN_FIELDS + 1];
            if (victimTag >= 0 && victimTag < dataRows) {
                const int64_t key = ElectionKeyBase(iterateTimestamp) |
                                    ((set % static_cast<int64_t>(totalThreadNum)) << 20) | (set << 6) | (e % WAY_NUM);
                asc_atomic_max(winner + victimTag, key);
            }
        }
        asc_syncthreads();
    }
    for (int64_t e = static_cast<int64_t>(tid); e < exchangeNumber; e += static_cast<int64_t>(totalThreadNum)) {
        // wayNumber is the constant WAY_NUM
        const int64_t set = e / WAY_NUM;
        const int64_t k = e % WAY_NUM;
        if (k >= procCnt[set]) {
            continue;
        }
        const int64_t victimSlot = plan[e * PLAN_FIELDS];
        const int64_t victimTag = plan[e * PLAN_FIELDS + 1];
        const int64_t index = plan[e * PLAN_FIELDS + 2];
        bool writeBack = victimTag >= 0 && victimTag < dataRows;
        if (writeBack && elect) {
            writeBack = winner[victimTag] == (ElectionKeyBase(iterateTimestamp) |
                                              ((set % static_cast<int64_t>(totalThreadNum)) << 20) | (set << 6) | k);
        } else if (writeBack) {
            const int64_t setBase = set * WAY_NUM;
            for (int64_t later = k + 1; later < procCnt[set]; ++later) {
                if (plan[(setBase + later) * PLAN_FIELDS + 1] == victimTag) {
                    writeBack = false;
                    break;
                }
            }
        }
        __gm__ int8_t* cacheRow = cacheRef + victimSlot * embeddingBytes;
        __gm__ int8_t* dataOut = dataRef + victimTag * embeddingBytes;
        __gm__ int8_t* dataIn = dataRef + index * embeddingBytes;
        for (int64_t c = 0; c < chunksPerRow; c += 4) {
            const int64_t cn = (c + 4 <= chunksPerRow) ? 4 : (chunksPerRow - c);
            if (writeBack) {
                for (int64_t j = 0; j < cn; ++j) {
                    CopyChunk(dataOut, cacheRow, c + j, chunk);
                }
            }
            // In-place load: data input and data output alias the same storage,
            // so this reads the row as updated by earlier write-backs.
            for (int64_t j = 0; j < cn; ++j) {
                CopyChunk(cacheRow, dataIn, c + j, chunk);
            }
        }
        StoreIdx(tagRef, victimSlot, index, isInt64);
    }
}

__aicore__ inline void LruCacheV2Launch(uint32_t blockId, uint32_t blockNum, int64_t setNumber, int64_t wayNumber,
                                        int64_t embeddingDim, int64_t embeddingBytes, int64_t indexListLen,
                                        int64_t preRouteShift, int64_t isInt64, int64_t dataRows, int64_t wordsPerSet,
                                        int64_t useBitmap, int64_t useWinner, int64_t useHitLocal, int64_t useMissLocal,
                                        int64_t useHitSlot, int64_t useWordOverflow, __gm__ int8_t* indexList,
                                        __gm__ int8_t* dataRef, __gm__ int8_t* cacheRef, __gm__ int8_t* tagRef,
                                        __gm__ int8_t* indexOffsetList, __gm__ int8_t* notInCacheIndexList,
                                        __gm__ int8_t* notInCacheNumber, __gm__ int8_t* isLastCall, __gm__ int64_t* ws)
{
    asc_vf_call<LruCacheV2Process>(dim3{static_cast<uint32_t>(THREAD_NUM)}, blockId, blockNum, setNumber, wayNumber,
                                   embeddingDim, embeddingBytes, indexListLen, preRouteShift, isInt64, dataRows,
                                   wordsPerSet, useBitmap, useWinner, useHitLocal, useMissLocal, useHitSlot,
                                   useWordOverflow, indexList, dataRef, cacheRef, tagRef, indexOffsetList,
                                   notInCacheIndexList, notInCacheNumber, isLastCall, ws);
}

} // namespace Lru

#endif // LRU_CACHE_V2_KERNEL_H_
