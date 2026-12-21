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
 * \file lru_cache_v2_multiblock.h
 * \brief Multi-block schedule of LRUCacheV2 (several AIV cores per call).
 */

#ifndef LRU_CACHE_V2_MULTIBLOCK_H_
#define LRU_CACHE_V2_MULTIBLOCK_H_

#pragma once

// Included at the end of lru_cache_v2.h, whose helpers it uses (LoadIdx,
// StoreIdx, the copy helpers, LoadStampPlane, PlanExchange). The single-block
// kernel of that file stays the implementation of one-block calls.
//
// Between two barriers no cache line may be written by more than one block:
// the blocks do not merge such writes (atomics included), so the last one to
// write a line back would drop the updates of the others. Every array of the
// multi-block workspace is therefore written by one block between barriers,
// and what all blocks need is produced by its one writer before the barrier
// that precedes the reads:
// - per-set results (procCnt, overflowCnt, plan, the stamps of a set) come
//   from the lane that owns the set;
// - per-block results (hit and miss counts, hit-way masks, the overflow
//   entries staged for the output, the write-back jobs) come from the lanes
//   of that block and are laid out block by block, so no line holds the data
//   of two blocks;
// - an output is written where consecutive lanes own consecutive elements
//   (index_offset_list, not_in_cache_index_list), by the owner of a set (tag,
//   cache), or by the one block that owns the data lines it lies in (data).
// Lanes of one block do share lines: within a block the counters are updated
// with atomic adds.
//
// Lanes of one block do share lines: a word of the miss and hit bitmaps and
// the per-lane records are written by one lane each, and the per-block
// records are padded to whole lines.
//
// A core also keeps what it read of a line: when another core rewrites the
// line in a later step, the first core still reads its old copy. So a line is
// read after its last rewrite only: every array is written in one step, and
// where a later step needs a new value it gets an array of its own.
//
// Two optimisations of the single-block kernel are not used here, because
// both update shared lines from every lane: the tag lookup table (the tags
// of the index's set are searched instead) and the write-back election (a
// write-back goes to the exchange that comes last within its set; rows held
// by several sets need the tags to be well-formed anyway). The hits of a set
// are recorded in a bitmap of their own and with the ways they hit; the
// owning lane counts them and applies the hit ways to the recency stamps.
// The write-backs are deferred to a step of their own: an exchange copies the
// row its slot held into the write-back stage of its block and records a job
// (data row, job); the block that owns the data lines of the row writes them.
// Nothing but the call counter is updated with an atomic operation, and
// nothing that one block updated atomically is read by another.

namespace Lru {

constexpr int64_t MB_LANES_PER_BLOCK = 512; // Lru::THREAD_NUM
// Words of the bitmaps per lane: a line of 32-bit words, so that the
// read-modify-write of a lane's words never shares a line with another lane.
constexpr int64_t MB_WORDS_PER_LANE = 16;

#define LRU_MB_FORMALS                                                                                          \
    uint32_t blockId, uint32_t blockNum, int64_t setNumber, int64_t wayNumber, int64_t embeddingDim,            \
        int64_t embeddingBytes, int64_t indexListLen, int64_t preRouteShift, int64_t isInt64, int64_t dataRows, \
        int64_t wordsPerSet, int64_t useBitmap, int64_t useWordOverflow, __gm__ int8_t *indexList,              \
        __gm__ int8_t *dataRef, __gm__ int8_t *cacheRef, __gm__ int8_t *tagRef, __gm__ int8_t *indexOffsetList, \
        __gm__ int8_t *notInCacheIndexList, __gm__ int8_t *notInCacheNumber, __gm__ int8_t *isLastCall,         \
        __gm__ int64_t *ws
#define LRU_MB_ACTUALS                                                                                            \
    blockId, blockNum, setNumber, wayNumber, embeddingDim, embeddingBytes, indexListLen, preRouteShift, isInt64,  \
        dataRows, wordsPerSet, useBitmap, useWordOverflow, indexList, dataRef, cacheRef, tagRef, indexOffsetList, \
        notInCacheIndexList, notInCacheNumber, isLastCall, ws

struct MbCtx {
    uint32_t tid;       // lane inside the block
    uint32_t lanes;     // lanes per block
    int64_t block;      // block index
    int64_t blockCount; // blocks of the launch
    int64_t gtid;       // lane over all blocks
    int64_t laneCount;  // lanes over all blocks
    int64_t setNumber;
    int64_t wayNumber;
    int64_t embeddingDim;
    int64_t embeddingBytes;
    int64_t indexListLen;
    int64_t preRouteShift;
    int64_t isInt64;
    int64_t dataRows;
    int64_t wordsPerSet;
    int64_t useBitmap;
    int64_t useWordOverflow;
    int64_t expectedMagic;
    int64_t jobCap;     // write-back jobs one block can record
    int64_t laneStride; // entries per lane of the overflow stage (word-parallel path)
    __gm__ int8_t* indexList;
    __gm__ int8_t* dataRef;
    __gm__ int8_t* cacheRef;
    __gm__ int8_t* tagRef;
    __gm__ int8_t* indexOffsetList;
    __gm__ int8_t* notInCacheIndexList;
    __gm__ int8_t* notInCacheNumber;
    __gm__ int8_t* isLastCall;
    __gm__ int64_t* magic;
    __gm__ int64_t* counter;
    __gm__ int64_t* parallelOverflow;
    __gm__ int64_t* stamps;
    __gm__ int64_t* procCnt;
    __gm__ int64_t* overflowCnt;
    __gm__ int64_t* plan;
    __gm__ uint32_t* missBits; // [setNumber][wordsPerSet]: miss positions
    __gm__ uint32_t* hitBits;  // [setNumber][wordsPerSet]: hit positions
    __gm__ uint64_t* hitMaskW; // [setNumber][wordsPerSet]: ways hit among the 32 positions
    __gm__ int64_t* exchWords;
    __gm__ int64_t* exchInB;
    __gm__ int64_t* ovBlk;     // [blockCount]: overflow entries of the block's sets
    __gm__ int64_t* ovBase;    // [blockCount]: first output entry of those entries
    __gm__ int64_t* rangeSum;  // [laneCount]: overflow of the lane's word range
    __gm__ int64_t* rangeBase; // [laneCount]: first output entry of the lane's range
    __gm__ int64_t* blkLane;   // [laneCount]: per-block prefix scratch
    __gm__ int64_t* laneOv;    // [laneCount]: overflow of a lane's sets
    __gm__ int64_t* laneJobs;  // [laneCount]: write-back jobs of a lane
    __gm__ int64_t* jobCount;  // [blockCount]
    __gm__ int64_t* ovBlk2;    // [blockCount]: as ovBlk, for the word ranges
    __gm__ int64_t* ovBase2;   // [blockCount]: as ovBase, for the word ranges
    __gm__ int64_t* jobRow;    // [blockCount][jobCap]: data row to write back
    __gm__ int64_t* jobSlot;   // [blockCount][jobCap]: cache slot (flush jobs; -1: staged row)
    __gm__ int32_t* wordOverflow;
    __gm__ int8_t* stage;   // overflow entries, block by block
    __gm__ int8_t* wbStage; // rows to write back, block by block
};

__simt_callee__ __aicore__ inline int64_t MbAlignUp(int64_t value, int64_t align)
{
    return (value + align - 1) / align * align;
}

// Words of index_list per lane: a whole line of bitmap words, or more when
// there are fewer lanes than lines of words.
__simt_callee__ __aicore__ inline int64_t MbWordsPerLane(const MbCtx& c)
{
    const int64_t needed = (c.wordsPerSet + c.laneCount - 1) / c.laneCount;
    return needed > MB_WORDS_PER_LANE ? needed : MB_WORDS_PER_LANE;
}

__simt_callee__ __aicore__ inline MbCtx MbMakeCtx(LRU_MB_FORMALS)
{
    MbCtx c{};
    c.tid = static_cast<uint32_t>(threadIdx.x);
    c.lanes = static_cast<uint32_t>(blockDim.x);
    c.block = blockId;
    c.blockCount = blockNum;
    c.gtid = static_cast<int64_t>(blockId) * c.lanes + c.tid;
    c.laneCount = static_cast<int64_t>(blockNum) * c.lanes;
    c.setNumber = setNumber;
    c.wayNumber = wayNumber;
    c.embeddingDim = embeddingDim;
    c.embeddingBytes = embeddingBytes;
    c.indexListLen = indexListLen;
    c.preRouteShift = preRouteShift;
    c.isInt64 = isInt64;
    c.dataRows = dataRows;
    c.wordsPerSet = wordsPerSet;
    c.useBitmap = useBitmap;
    c.useWordOverflow = useWordOverflow;
    c.indexList = indexList;
    c.dataRef = dataRef;
    c.cacheRef = cacheRef;
    c.tagRef = tagRef;
    c.indexOffsetList = indexOffsetList;
    c.notInCacheIndexList = notInCacheIndexList;
    c.notInCacheNumber = notInCacheNumber;
    c.isLastCall = isLastCall;
    c.magic = ws;
    c.counter = ws + 1;
    // The cross-call state lies where the single-block kernel puts it: the
    // incremental calls of a graph run that kernel and the flush runs this
    // schedule, both on the same workspace, so they must agree on the magic,
    // the call counter and the recency stamps. The schedule's scratch follows
    // the stamps on a padded record of its own: the overflow path flag is
    // read by every block in several steps and must not share a line with the
    // stamps, which take this call's number in between.
    c.stamps = ws + 2;
    c.parallelOverflow = ws + MbAlignUp(2 + setNumber * wayNumber, MB_BLK_STRIDE);
    __gm__ int64_t* scratch = c.parallelOverflow + MB_BLK_STRIDE;
    c.procCnt = scratch;
    c.overflowCnt = c.procCnt + setNumber;
    c.plan = c.overflowCnt + setNumber;
    const int64_t words = setNumber * wordsPerSet;
    // The three bitmaps take 16 bytes per set and word: missBits and hitBits
    // are 32-bit words, hitMaskW a 64-bit word per set and word. They are
    // placed behind each other only when useBitmap is set.
    const int64_t bitmapWords = useBitmap != 0 ? words : 0;
    c.missBits = reinterpret_cast<__gm__ uint32_t*>(c.plan + setNumber * wayNumber * PLAN_FIELDS);
    c.hitBits = c.missBits + bitmapWords;
    c.hitMaskW = reinterpret_cast<__gm__ uint64_t*>(c.hitBits + bitmapWords);
    c.exchWords = reinterpret_cast<__gm__ int64_t*>(c.hitMaskW + bitmapWords);
    c.exchInB = c.exchWords + setNumber;
    c.ovBlk = c.exchInB + setNumber;
    c.ovBase = c.ovBlk + blockNum * MB_BLK_STRIDE;
    c.rangeSum = c.ovBase + blockNum * MB_BLK_STRIDE;
    c.rangeBase = c.rangeSum + c.laneCount;
    c.blkLane = c.rangeBase + c.laneCount;
    c.laneOv = c.blkLane + c.laneCount;
    c.laneJobs = c.laneOv + c.laneCount;
    c.jobCount = c.laneJobs + c.laneCount;
    c.ovBlk2 = c.jobCount + blockNum * MB_BLK_STRIDE;
    c.ovBase2 = c.ovBlk2 + blockNum * MB_BLK_STRIDE;
    // Every exchange (every slot on a flush) is handled by one lane; a block's
    // lanes handle at most one exchange per 512 per round, plus slack.
    // A lane of the word-parallel path stages at most the misses of its word
    // range, in a region of its own that starts on a line.
    c.laneStride = MbAlignUp(32 * MbWordsPerLane(c) + 1, MB_STAGE_PAD);
    c.jobCap = (setNumber * wayNumber + c.laneCount - 1) / c.laneCount * MB_LANES_PER_BLOCK + MB_LANES_PER_BLOCK;
    c.jobRow = c.ovBase2 + blockNum * MB_BLK_STRIDE;
    c.jobSlot = c.jobRow + blockNum * c.jobCap;
    c.wordOverflow = reinterpret_cast<__gm__ int32_t*>(c.jobSlot + blockNum * c.jobCap);
    // The overflow stage follows: the entries of the call, block by block,
    // each block's region starting after the padding that separates it from
    // the previous region. The rows to write back are the last array. Both
    // belong to the incremental steps, which the kernel entry does not run
    // (it takes this schedule for the flush only), so the tiling reserves
    // no workspace for them and the flush steps never access them.
    c.stage = reinterpret_cast<__gm__ int8_t*>(
        c.jobSlot + blockNum * c.jobCap +
        (useWordOverflow != 0 ? MbAlignUp(wordsPerSet * static_cast<int64_t>(sizeof(int32_t)), WORKSPACE_ALIGN_BYTES) /
                                    WORKSPACE_ALIGN_BYTES :
                                0));
    const int64_t idxBytes = isInt64 != 0 ? 8 : 4;
    const int64_t laneEntries = c.laneCount * c.laneStride;
    const int64_t blockEntries = indexListLen + MB_STAGE_PAD * blockNum;
    const int64_t stageEntries = laneEntries > blockEntries ? laneEntries : blockEntries;
    c.wbStage = c.stage + MbAlignUp(stageEntries * idxBytes, WORKSPACE_ALIGN_BYTES);
    const uint64_t magicMix = static_cast<uint64_t>(setNumber * wayNumber) * 0x9E3779B97F4A7C15ULL ^
                              static_cast<uint64_t>(embeddingDim) * 0xC2B2AE3D27D4EB4FULL ^
                              static_cast<uint64_t>(embeddingBytes) * 0x165667B19E3779F9ULL ^
                              static_cast<uint64_t>(preRouteShift) * 0x27D4EB2F165667C5ULL ^
                              static_cast<uint64_t>(isInt64) * 0x94D049BB133111EBULL ^
                              static_cast<uint64_t>(dataRows) * 0x2545F4914F6CDD1DULL;
    // The same magic as the single-block kernel (see LruCacheV2Process).
    c.expectedMagic = static_cast<int64_t>(MixMagic(static_cast<uint64_t>(WS_MAGIC) ^ magicMix));
    return c;
}

__simt_callee__ __aicore__ inline int64_t MbPopcount(uint32_t word)
{
    int64_t count = 0;
    while (word != 0) {
        word &= word - 1U;
        ++count;
    }
    return count;
}

// First entry of a block's region of the overflow stage. The word-parallel
// path has totals of its own, so its bases live in an array of their own.
__simt_callee__ __aicore__ inline int64_t MbStageBase(const MbCtx& c, bool parallel)
{
    const __gm__ int64_t* bases = parallel ? c.ovBase2 : c.ovBase;
    return c.block * MB_STAGE_PAD + bases[c.block * MB_BLK_STRIDE];
}

// Step init: the persistent segment is validated and the per-call scratch is
// reset. Every lane reads the magic before anyone writes it; the call counter
// is advanced by lane 0. The magic is published by the next step, once every
// block has finished zeroing (the barrier in between). The bitmaps are zeroed
// by the lanes that own their words.
__simt_callee__ __aicore__ inline void MbStepInit(const MbCtx& c)
{
    const bool fresh = c.magic[0] != c.expectedMagic;
    if (c.gtid == 0) {
        StoreIdx(c.notInCacheNumber, 0, 0, c.isInt64);
        if (fresh) {
            c.counter[0] = 0;
        }
        asc_atomic_add(c.counter, static_cast<int64_t>(1));
    }
    // The stamps of a set belong to the lane that owns the set.
    for (int64_t set = c.gtid; set < c.setNumber; set += c.laneCount) {
        if (fresh) {
            for (int64_t way = 0; way < c.wayNumber; ++way) {
                c.stamps[set * c.wayNumber + way] = 0;
            }
        }
    }
    if (c.useBitmap != 0) {
        const int64_t totalWords = c.setNumber * c.wordsPerSet;
        for (int64_t w = c.gtid; w < totalWords; w += c.laneCount) {
            c.missBits[w] = 0;
            c.hitBits[w] = 0;
            c.hitMaskW[w] = 0;
        }
    }
}

// Step classify: every position of index_list is classified against the
// initial tags by the tags of its set (first equal way wins), and
// index_offset_list is written. A hit is recorded in the hit bitmap of its
// set with the way it hit, a miss in the miss bitmap; the bits of a word
// belong to the lane that owns the word's positions. With a single set the
// word is one bitmap word and its bits are collected in registers.
__simt_callee__ __aicore__ inline void MbStepClassify(const MbCtx& c)
{
    if (c.gtid == 0 && c.magic[0] != c.expectedMagic) {
        c.magic[0] = c.expectedMagic;
    }
    const bool wordOwned = c.setNumber == 1;
    const int64_t wordsPerLane = MbWordsPerLane(c);
    const int64_t wordLo = c.gtid * wordsPerLane;
    const int64_t wordHi = wordLo + wordsPerLane < c.wordsPerSet ? wordLo + wordsPerLane : c.wordsPerSet;
    for (int64_t w = wordLo; w < wordHi; ++w) {
        const int64_t posEnd = (w + 1) * BITMAP_BITS_PER_WORD < c.indexListLen ? (w + 1) * BITMAP_BITS_PER_WORD :
                                                                                 c.indexListLen;
        uint32_t wordMiss = 0;
        uint32_t wordHit = 0;
        uint64_t wordWays = 0;
        int64_t wordMisses = 0;
        for (int64_t i = w * BITMAP_BITS_PER_WORD; i < posEnd; ++i) {
            const int64_t index = LoadIdx(c.indexList, i, c.isInt64);
            // Guard: an out-of-range index would read a foreign data row on load.
            if (index < 0 || index >= c.dataRows) {
                StoreIdx(c.indexOffsetList, i, -1, c.isInt64);
                continue;
            }
            // setNumber is a power of two (the tiling rejects anything else).
            const int64_t set = (index >> c.preRouteShift) & (c.setNumber - 1);
            const int64_t base = set * c.wayNumber;
            int64_t hitWay = -1;
#pragma unroll 8
            for (int64_t way = 0; way < WAY_NUM; ++way) {
                const int64_t tagValue = LoadIdx(c.tagRef, base + way, c.isInt64);
                if (tagValue == index && hitWay < 0) {
                    hitWay = way;
                }
            }
            const uint32_t bit = 1U << (i & (BITMAP_BITS_PER_WORD - 1));
            if (hitWay >= 0) {
                StoreIdx(c.indexOffsetList, i, (base + hitWay) * c.embeddingDim, c.isInt64);
                if (wordOwned) {
                    wordHit |= bit;
                    wordWays |= 1ULL << hitWay;
                } else {
                    c.hitBits[set * c.wordsPerSet + w] |= bit;
                    c.hitMaskW[set * c.wordsPerSet + w] |= 1ULL << hitWay;
                }
            } else {
                StoreIdx(c.indexOffsetList, i, -1, c.isInt64);
                if (wordOwned) {
                    wordMiss |= bit;
                } else {
                    c.missBits[set * c.wordsPerSet + w] |= bit;
                }
                ++wordMisses;
            }
        }
        if (wordOwned) {
            c.missBits[w] = wordMiss;
            c.hitBits[w] = wordHit;
            c.hitMaskW[w] = wordWays;
        }
        if (c.useWordOverflow != 0) {
            c.wordOverflow[w] = static_cast<int32_t>(wordMisses);
        }
    }
}

// Step quota, by the lane that owns the set: the hit occurrences and the
// misses of the set are counted in its bitmaps; the stamps of the hit ways
// take this call's number, which makes them the most recent; the exchange
// bound (wayNumber - hit occurrences) and the overflow follow. The overflow of
// the lane's sets is left for the overflow base step.
__simt_callee__ __aicore__ inline void MbStepQuota(const MbCtx& c)
{
    const int64_t iterateTimestamp = c.counter[0];
    int64_t myOverflow = 0;
    for (int64_t set = c.gtid; set < c.setNumber; set += c.laneCount) {
        int64_t hits = 0;
        int64_t miss = 0;
        int64_t hitWays = 0;
        const __gm__ uint32_t* hitWords = c.hitBits + set * c.wordsPerSet;
        const __gm__ uint32_t* missWords = c.missBits + set * c.wordsPerSet;
        const __gm__ uint64_t* wayWords = c.hitMaskW + set * c.wordsPerSet;
        for (int64_t w = 0; w < c.wordsPerSet; ++w) {
            hits += MbPopcount(hitWords[w]);
            miss += MbPopcount(missWords[w]);
            hitWays |= static_cast<int64_t>(wayWords[w]);
        }
        const int64_t base = set * c.wayNumber;
        while (hitWays != 0) {
            int64_t way = 0;
            while (((hitWays >> way) & 1) == 0) {
                ++way;
            }
            c.stamps[base + way] = iterateTimestamp;
            hitWays &= hitWays - 1;
        }
        int64_t quota = c.wayNumber - hits;
        if (quota < 0) {
            quota = 0;
        }
        const int64_t processed = miss < quota ? miss : quota;
        c.procCnt[set] = processed;
        c.overflowCnt[set] = miss - processed;
        myOverflow += miss - processed;
    }
    c.laneOv[c.gtid] = myOverflow;
}

// Step overflow base: lane 0 lays the overflow out block by block from the
// lane totals of the quota step: ovBase[block] is the first output entry of
// the entries of the block's sets. Lane 0 also counts them and selects the
// overflow path of the call (see PARALLEL_OVERFLOW_MIN).
__simt_callee__ __aicore__ inline void MbStepOverflowBase(const MbCtx& c)
{
    if (c.gtid != 0) {
        return;
    }
    int64_t running = 0;
    for (int64_t b = 0; b < c.blockCount; ++b) {
        int64_t count = 0;
        for (int64_t t = b * c.lanes; t < (b + 1) * c.lanes; ++t) {
            count += c.laneOv[t];
        }
        c.ovBlk[b * MB_BLK_STRIDE] = count;
        c.ovBase[b * MB_BLK_STRIDE] = running;
        running += count;
    }
    StoreIdx(c.notInCacheNumber, 0, running, c.isInt64);
    c.parallelOverflow[0] = c.useWordOverflow != 0 && running >= PARALLEL_OVERFLOW_MIN ? 1 : 0;
}

// Step plan, by the lane that owns the set.
// Set-owner path: the lane plans the exchanges of its sets (see PlanExchange
// for the victim order) and writes their overflow misses to the block's region
// of the stage, after a per-block prefix over the sets of the block's lanes.
// Word-parallel path, step (0): the lane plans the exchanges and locates the
// boundary: exchWords[set] is the word holding the last exchange and
// exchInB[set] the number of exchanges within that word; every miss of the
// set in an earlier word is an exchange, every later one overflows. A set
// without exchanges has exchWords -1.
__simt_callee__ __aicore__ inline void MbStepPlan(const MbCtx& c)
{
    const int64_t iterateTimestamp = c.counter[0];
    if (c.parallelOverflow[0] != 0) {
        for (int64_t set = c.gtid; set < c.setNumber; set += c.laneCount) {
            const int64_t base = set * c.wayNumber;
            const int64_t processed = c.procCnt[set];
            const __gm__ uint32_t* bits = c.missBits + set * c.wordsPerSet;
            StampPlane plane;
            if (processed > 0) {
                LoadStampPlane(c.stamps, base, plane);
            }
            c.exchWords[set] = -1;
            c.exchInB[set] = 0;
            int64_t k = 0;
            for (int64_t w = 0; w < c.wordsPerSet && k < processed; ++w) {
                const int64_t before = k;
                uint32_t word = bits[w];
                while (word != 0 && k < processed) {
                    int64_t bit = 0;
                    while (((word >> bit) & 1U) == 0) {
                        ++bit;
                    }
                    PlanExchange(plane, base, k, w * BITMAP_BITS_PER_WORD + bit, iterateTimestamp, c.stamps, c.plan,
                                 c.tagRef, c.indexList, c.isInt64);
                    ++k;
                    word &= word - 1U;
                }
                if (k == processed && k > before) {
                    c.exchWords[set] = w;
                    c.exchInB[set] = k - before;
                }
            }
        }
        return;
    }
    // Per-block prefix: every lane sums the overflow of its sets, lane 0 of
    // the block scans the sums of the block's lanes.
    int64_t myOverflow = 0;
    for (int64_t set = c.gtid; set < c.setNumber; set += c.laneCount) {
        myOverflow += c.overflowCnt[set];
    }
    c.blkLane[c.gtid] = myOverflow;
    asc_syncthreads();
    if (c.tid == 0) {
        int64_t running = 0;
        for (int64_t t = 0; t < c.lanes; ++t) {
            const int64_t sum = c.blkLane[c.block * c.lanes + t];
            c.blkLane[c.block * c.lanes + t] = running;
            running += sum;
        }
    }
    asc_syncthreads();
    const int64_t stageBase = MbStageBase(c, false);
    int64_t offset = c.blkLane[c.gtid];
    for (int64_t set = c.gtid; set < c.setNumber; set += c.laneCount) {
        const int64_t base = set * c.wayNumber;
        const int64_t processed = c.procCnt[set];
        StampPlane plane;
        if (processed > 0) {
            LoadStampPlane(c.stamps, base, plane);
        }
        int64_t ordinal = 0;
        const __gm__ uint32_t* bits = c.missBits + set * c.wordsPerSet;
        for (int64_t w = 0; w < c.wordsPerSet; ++w) {
            uint32_t word = bits[w];
            while (word != 0) {
                int64_t bit = 0;
                while (((word >> bit) & 1U) == 0) {
                    ++bit;
                }
                const int64_t pos = w * BITMAP_BITS_PER_WORD + bit;
                if (ordinal < processed) {
                    PlanExchange(plane, base, ordinal, pos, iterateTimestamp, c.stamps, c.plan, c.tagRef, c.indexList,
                                 c.isInt64);
                } else {
                    StoreIdx(c.stage, stageBase + offset + ordinal - processed, LoadIdx(c.indexList, pos, c.isInt64),
                             c.isInt64);
                }
                ++ordinal;
                word &= word - 1U;
            }
        }
        offset += c.overflowCnt[set];
    }
}

// Word-parallel overflow path, step (1): word w holds, for each set, its
// misses except the exchanges (see the plan step); the classify step left the
// total misses of every word in wordOverflow, so only the exchanges are
// counted here. Every lane then sums the overflow of its own range of words.
__simt_callee__ __aicore__ inline void MbStepWordCount(const MbCtx& c)
{
    const int64_t rangeLen = MbWordsPerLane(c);
    const int64_t rangeLo = c.gtid * rangeLen;
    const int64_t rangeHi = rangeLo + rangeLen < c.wordsPerSet ? rangeLo + rangeLen : c.wordsPerSet;
    for (int64_t w = rangeLo; w < rangeHi; ++w) {
        // The misses of the word over all sets, from the bitmap, less the
        // exchanges of each set in it (see the plan step).
        int64_t count = 0;
        for (int64_t set = 0; set < c.setNumber; ++set) {
            const int64_t misses = MbPopcount(c.missBits[set * c.wordsPerSet + w]);
            const int64_t exchWord = c.exchWords[set];
            int64_t exch = 0;
            if (w < exchWord) {
                // every miss of the set in this word is an exchange
                exch = misses;
            } else if (w == exchWord) {
                exch = c.exchInB[set];
            }
            count += misses - exch;
        }
        c.wordOverflow[w] = static_cast<int32_t>(count);
    }
    int64_t rangeSum = 0;
    for (int64_t w = rangeLo; w < rangeHi; ++w) {
        rangeSum += c.wordOverflow[w];
    }
    c.rangeSum[c.gtid] = rangeSum;
}

// Word-parallel overflow path, step (2): lane 0 totalles the range sums per
// block (the lanes are ordered by block, so the entries of a block are one
// contiguous range), lays the blocks out (ovBase2[block] is the first output
// entry of the block's entries), counts the entries and turns the range sums
// into the first output entry of every lane's range.
__simt_callee__ __aicore__ inline void MbStepRangeBase(const MbCtx& c)
{
    if (c.gtid != 0) {
        return;
    }
    int64_t running = 0;
    for (int64_t b = 0; b < c.blockCount; ++b) {
        int64_t count = 0;
        for (int64_t t = b * c.lanes; t < (b + 1) * c.lanes; ++t) {
            const int64_t sum = c.rangeSum[t];
            c.rangeBase[t] = running;
            running += sum;
            count += sum;
        }
        c.ovBlk2[b * MB_BLK_STRIDE] = count;
        c.ovBase2[b * MB_BLK_STRIDE] = running - count;
    }
    StoreIdx(c.notInCacheNumber, 0, running, c.isInt64);
}

// Word-parallel overflow path, step (3): every lane writes the overflow of
// its own range of words to its region of the stage, a line-aligned region per
// lane, so no line of the stage is written by two lanes.
__simt_callee__ __aicore__ inline void MbStepWordWrite(const MbCtx& c)
{
    const int64_t rangeLen = MbWordsPerLane(c);
    const int64_t rangeLo = c.gtid * rangeLen;
    const int64_t rangeHi = rangeLo + rangeLen < c.wordsPerSet ? rangeLo + rangeLen : c.wordsPerSet;
    const int64_t stageBase = c.gtid * c.laneStride;
    int64_t running = 0;
    for (int64_t w = rangeLo; w < rangeHi; ++w) {
        const int64_t start = running;
        int64_t written = 0;
        for (int64_t set = 0; set < c.setNumber; ++set) {
            uint32_t word = c.missBits[set * c.wordsPerSet + w];
            if (word == 0) {
                continue;
            }
            // Misses of this word that are exchanges: all of them before the
            // boundary word, the first exchInB in it, none after.
            int64_t skip = 0;
            if (w < c.exchWords[set]) {
                skip = WAY_NUM;
            } else if (w == c.exchWords[set]) {
                skip = c.exchInB[set];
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
                StoreIdx(c.stage, stageBase + start + written,
                         LoadIdx(c.indexList, w * BITMAP_BITS_PER_WORD + bit, c.isInt64), c.isInt64);
                ++written;
            }
        }
        running = start + written;
    }
}

// Step overflow copy-out: the staged entries go to not_in_cache_index_list.
// Consecutive output entries belong to consecutive lanes, so no line of the
// output is written by two blocks. The entry of output slot i was staged by
// its owner: the lane whose word range holds i (word-parallel path) or the
// block that owns i (set-owner path).
__simt_callee__ __aicore__ inline void MbStepOverflowCopyOut(const MbCtx& c)
{
    const bool parallel = c.parallelOverflow[0] != 0;
    const __gm__ int64_t* bases = parallel ? c.ovBase2 : c.ovBase;
    const __gm__ int64_t* counts = parallel ? c.ovBlk2 : c.ovBlk;
    const int64_t last = c.blockCount - 1;
    const int64_t total = bases[last * MB_BLK_STRIDE] + counts[last * MB_BLK_STRIDE];
    for (int64_t idx = c.gtid; idx < total; idx += c.laneCount) {
        int64_t staged = 0;
        if (parallel) {
            // Largest lane whose first entry is not above idx.
            int64_t lo = 0;
            int64_t hi = c.laneCount - 1;
            while (lo < hi) {
                const int64_t mid = (lo + hi + 1) / 2;
                if (c.rangeBase[mid] <= idx) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            staged = lo * c.laneStride + idx - c.rangeBase[lo];
        } else {
            // Largest block whose first entry is not above idx.
            int64_t lo = 0;
            int64_t hi = last;
            while (lo < hi) {
                const int64_t mid = (lo + hi + 1) / 2;
                if (bases[mid * MB_BLK_STRIDE] <= idx) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            staged = lo * MB_STAGE_PAD + idx;
        }
        StoreIdx(c.notInCacheIndexList, idx, LoadIdx(c.stage, staged, c.isInt64), c.isInt64);
    }
}

// Whether the exchange writes its victim row back: the victim tag is a data
// row and no later exchange of the set has the same victim (the one that
// comes last in the replay order writes the row).
__simt_callee__ __aicore__ inline bool MbWritesBack(const MbCtx& c, int64_t e)
{
    const int64_t set = e / WAY_NUM;
    const int64_t k = e % WAY_NUM;
    if (k >= c.procCnt[set]) {
        return false;
    }
    const int64_t victimTag = c.plan[e * PLAN_FIELDS + 1];
    if (victimTag < 0 || victimTag >= c.dataRows) {
        return false;
    }
    const int64_t setBase = set * WAY_NUM;
    for (int64_t later = k + 1; later < c.procCnt[set]; ++later) {
        if (c.plan[(setBase + later) * PLAN_FIELDS + 1] == victimTag) {
            return false;
        }
    }
    return true;
}

// Job indices of a block's lanes: every lane counts its jobs, lane 0 of the
// block turns the counts into a prefix, and the block's job count is stored
// for the write-back step.
__simt_callee__ __aicore__ inline void MbJobPrefix(const MbCtx& c)
{
    c.blkLane[c.gtid] = c.laneJobs[c.gtid];
    asc_syncthreads();
    if (c.tid == 0) {
        int64_t running = 0;
        for (int64_t t = 0; t < c.lanes; ++t) {
            const int64_t count = c.blkLane[c.block * c.lanes + t];
            c.blkLane[c.block * c.lanes + t] = running;
            running += count;
        }
        c.jobCount[c.block * MB_BLK_STRIDE] = running;
    }
    asc_syncthreads();
}

// Step exchange: all lanes share the work; each job performs one exchange and
// loads the missed index into the cache row (the cache row and the tag belong
// to the owner of the set). The value the slot held so far is consumed before
// the load: an exchange that writes its row back copies the row into the
// write-back stage of its block and records the job.
__simt_callee__ __aicore__ inline void MbStepExchange(const MbCtx& c)
{
    const int64_t exchangeNumber = c.setNumber * c.wayNumber;
    int64_t myJobs = 0;
    for (int64_t e = c.gtid; e < exchangeNumber; e += c.laneCount) {
        myJobs += MbWritesBack(c, e) ? 1 : 0;
    }
    c.laneJobs[c.gtid] = myJobs;
    MbJobPrefix(c);
    const int64_t chunk = CopyChunkBytes(c.embeddingBytes, c.dataRef, c.cacheRef);
    const int64_t chunksPerRow = c.embeddingBytes / chunk;
    int64_t job = c.block * c.jobCap + c.blkLane[c.gtid];
    for (int64_t e = c.gtid; e < exchangeNumber; e += c.laneCount) {
        const int64_t set = e / WAY_NUM;
        const int64_t k = e % WAY_NUM;
        if (k >= c.procCnt[set]) {
            continue;
        }
        const int64_t victimSlot = c.plan[e * PLAN_FIELDS];
        const int64_t index = c.plan[e * PLAN_FIELDS + 2];
        __gm__ int8_t* cacheRow = c.cacheRef + victimSlot * c.embeddingBytes;
        __gm__ int8_t* dataIn = c.dataRef + index * c.embeddingBytes;
        if (MbWritesBack(c, e)) {
            c.jobRow[job] = c.plan[e * PLAN_FIELDS + 1];
            c.jobSlot[job] = -1;
            CopyRow(c.wbStage + job * c.embeddingBytes, cacheRow, c.embeddingBytes, chunk);
            ++job;
        }
        for (int64_t ch = 0; ch < chunksPerRow; ch += 4) {
            const int64_t cn = (ch + 4 <= chunksPerRow) ? 4 : (chunksPerRow - ch);
            for (int64_t j = 0; j < cn; ++j) {
                CopyChunk(cacheRow, dataIn, ch + j, chunk);
            }
        }
        StoreIdx(c.tagRef, victimSlot, index, c.isInt64);
    }
}

// Step flush direct (a flush call on a small cache): every block scans all
// the slots with its own lanes and writes the slots whose row lies in its
// data-line buckets, so that a data line is written by one block only; a
// slot is written back unless a higher slot of its set holds the same row
// (see FlushWritesBack). A small cache is scanned in one pass this way: the
// job records of the two-step flush below would cost a barrier and a scan of
// their own for the sake of a few slots. The outputs of a flush are 0. A
// flush may be the first call on a fresh workspace: the magic is published
// here as well (every block finished zeroing before the barrier).
__simt_callee__ __aicore__ inline void MbStepFlushDirect(const MbCtx& c)
{
    if (c.gtid == 0 && c.magic[0] != c.expectedMagic) {
        c.magic[0] = c.expectedMagic;
    }
    const int64_t chunk = CopyChunkBytes(c.embeddingBytes, c.dataRef, c.cacheRef);
    const int64_t slotNumber = c.setNumber * c.wayNumber;
    for (int64_t slot = c.tid; slot < slotNumber; slot += c.lanes) {
        const int64_t row = LoadIdx(c.tagRef, slot, c.isInt64);
        // Guard: an out-of-range tag would write back to a foreign data row.
        if (row < 0 || row >= c.dataRows) {
            continue;
        }
        if ((row * c.embeddingBytes / MB_LINE_BYTES) % c.blockCount == c.block &&
            FlushWritesBack(c.tagRef, slot, c.isInt64, c.dataRows)) {
            CopyRow(c.dataRef + row * c.embeddingBytes, c.cacheRef + slot * c.embeddingBytes, c.embeddingBytes, chunk);
        }
    }
    for (int64_t i = c.gtid; i < c.indexListLen; i += c.laneCount) {
        StoreIdx(c.indexOffsetList, i, 0, c.isInt64);
        StoreIdx(c.notInCacheIndexList, i, 0, c.isInt64);
    }
}

// Step flush jobs (a flush call), in two steps so that no block has to walk
// all the slots. The slots are shared out among the blocks, a block taking
// every blockCount-th group of lanes-wide ranges, so that a set never lies
// in two blocks. Each block's lanes walk their slots and record one job
// (data row, cache slot) for every slot that is written back: its tag is a
// data row and no higher slot of its set holds the same row (the reference
// writes the slots back in ascending order, so the highest slot of a row
// holds the value that survives). The outputs of a flush are 0. A flush may
// be the first call on a fresh workspace: the magic is published here as
// well (every block finished zeroing before the barrier).
__simt_callee__ __aicore__ inline void MbStepFlushJobs(const MbCtx& c)
{
    if (c.gtid == 0 && c.magic[0] != c.expectedMagic) {
        c.magic[0] = c.expectedMagic;
    }
    const int64_t slotNumber = c.setNumber * c.wayNumber;
    const int64_t stride = c.blockCount * c.lanes;
    // The jobs of a lane go to a range of its own, sized for the most slots a
    // lane can walk: no counter is shared while they are recorded.
    const int64_t perLane = (slotNumber + c.laneCount - 1) / c.laneCount + 1;
    int64_t job = c.block * c.jobCap + c.tid * perLane;
    int64_t myJobs = 0;
    for (int64_t slot = c.block * c.lanes + c.tid; slot < slotNumber; slot += stride) {
        const int64_t row = LoadIdx(c.tagRef, slot, c.isInt64);
        // Guard: an out-of-range tag would write back to a foreign data row.
        if (row < 0 || row >= c.dataRows) {
            continue;
        }
        if (FlushWritesBack(c.tagRef, slot, c.isInt64, c.dataRows)) {
            c.jobRow[job] = row;
            c.jobSlot[job] = slot;
            ++job;
            ++myJobs;
        }
    }
    c.laneJobs[c.gtid] = myJobs;
    for (int64_t i = c.gtid; i < c.indexListLen; i += c.laneCount) {
        StoreIdx(c.indexOffsetList, i, 0, c.isInt64);
        StoreIdx(c.notInCacheIndexList, i, 0, c.isInt64);
    }
}

// Step flush write-back (a flush call): every block scans the jobs of every
// block and performs those whose data row lies in its own data-line buckets
// (blocks of Lru::MB_LINE_BYTES bytes), so no data line is written by two
// blocks. A job reads the cache row of its slot directly: a flush loads
// nothing, so the slot still holds the value to write back.
__simt_callee__ __aicore__ inline void MbStepFlushWrite(const MbCtx& c)
{
    const int64_t chunk = CopyChunkBytes(c.embeddingBytes, c.dataRef, c.cacheRef);
    const int64_t perLane = (c.setNumber * c.wayNumber + c.laneCount - 1) / c.laneCount + 1;
    // Lane d of every block takes the job ranges of the lanes d, d + lanes,
    // ... of every block, so that no lane walks the job counts of all lanes.
    for (int64_t l = c.tid; l < c.blockCount * c.lanes; l += c.lanes) {
        const int64_t first = (l / c.lanes) * c.jobCap + (l % c.lanes) * perLane;
        const int64_t jobEnd = first + c.laneJobs[l];
        int64_t job = first;
        for (; job + 3 < jobEnd; job += 4) {
            int64_t row[4];
            int64_t slot[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                row[j] = c.jobRow[job + j];
                slot[j] = c.jobSlot[job + j];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if ((row[j] * c.embeddingBytes / MB_LINE_BYTES) % c.blockCount == c.block) {
                    CopyRow(c.dataRef + row[j] * c.embeddingBytes, c.cacheRef + slot[j] * c.embeddingBytes,
                            c.embeddingBytes, chunk);
                }
            }
        }
        for (; job < jobEnd; ++job) {
            const int64_t row = c.jobRow[job];
            if ((row * c.embeddingBytes / MB_LINE_BYTES) % c.blockCount == c.block) {
                CopyRow(c.dataRef + row * c.embeddingBytes, c.cacheRef + c.jobSlot[job] * c.embeddingBytes,
                        c.embeddingBytes, chunk);
            }
        }
    }
}

// Step write-back (incremental calls): the recorded jobs are performed by the
// block that owns the data lines of the row (rows of a block of Lru::MB_LINE_BYTES bytes), so no
// line of data is written by two blocks. The jobs come from every block, so
// every block scans them all and performs those of its own data-line blocks.
__simt_callee__ __aicore__ inline void MbStepWriteBack(const MbCtx& c)
{
    const int64_t chunk = CopyChunkBytes(c.embeddingBytes, c.dataRef, c.cacheRef);
    const int64_t jobNumber = c.blockCount * c.jobCap;
    for (int64_t job = c.tid; job < jobNumber; job += c.lanes) {
        const int64_t block = job / c.jobCap;
        if (job % c.jobCap >= c.jobCount[block * MB_BLK_STRIDE]) {
            continue;
        }
        const int64_t row = c.jobRow[job];
        const int64_t slot = c.jobSlot[job];
        if ((row * c.embeddingBytes / MB_LINE_BYTES) % c.blockCount == c.block) {
            __gm__ int8_t* value = slot < 0 ? c.wbStage + job * c.embeddingBytes : c.cacheRef + slot * c.embeddingBytes;
            CopyRow(c.dataRef + row * c.embeddingBytes, value, c.embeddingBytes, chunk);
        }
    }
}

// Scalar reads of the kernel entry, used by the schedule to skip the steps a
// call does not need. The words were written before the barrier that precedes
// the read.
__aicore__ inline int64_t LruReadWord(__gm__ int64_t* word)
{
    AscendC::GlobalTensor<int64_t> t;
    t.SetGlobalBuffer(word);
    return t.GetValue(0);
}

__aicore__ inline int64_t LruReadIdx(__gm__ int8_t* base, int64_t isInt64)
{
    if (isInt64 != 0) {
        return LruReadWord(reinterpret_cast<__gm__ int64_t*>(base));
    }
    AscendC::GlobalTensor<int32_t> t;
    t.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(base));
    return static_cast<int64_t>(t.GetValue(0));
}

// The steps as vector functions.
#define LRU_MB_VF(name, step)                                                                     \
    __simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM_LAUNCH_BOUND) inline void name(LRU_MB_FORMALS) \
    {                                                                                             \
        const MbCtx c = MbMakeCtx(LRU_MB_ACTUALS);                                                \
        step(c);                                                                                  \
    }
LRU_MB_VF(LruMbVfInit, MbStepInit)
LRU_MB_VF(LruMbVfClassify, MbStepClassify)
LRU_MB_VF(LruMbVfQuota, MbStepQuota)
LRU_MB_VF(LruMbVfOverflowBase, MbStepOverflowBase)
LRU_MB_VF(LruMbVfPlan, MbStepPlan)
LRU_MB_VF(LruMbVfWordCount, MbStepWordCount)
LRU_MB_VF(LruMbVfRangeBase, MbStepRangeBase)
LRU_MB_VF(LruMbVfWordWrite, MbStepWordWrite)
LRU_MB_VF(LruMbVfOverflowCopyOut, MbStepOverflowCopyOut)
LRU_MB_VF(LruMbVfExchange, MbStepExchange)
LRU_MB_VF(LruMbVfFlushDirect, MbStepFlushDirect)
LRU_MB_VF(LruMbVfFlushJobs, MbStepFlushJobs)
LRU_MB_VF(LruMbVfFlushWrite, MbStepFlushWrite)
LRU_MB_VF(LruMbVfWriteBack, MbStepWriteBack)
#undef LRU_MB_VF

// Several blocks: one vector function per step and a full-core barrier (the
// hardware SyncAll) after every step, the last one included: a kernel must not
// return while a vector function is still running (without the final barrier
// the device reports an AI Core error). Every block runs the same
// sequence of steps. The launched block count must not exceed the cores the
// operator runs on, otherwise the blocks would execute in more than one wave
// and the barriers would not complete (the tiling caps the block count at
// the AIV core number).
__aicore__ inline void LruCacheV2Run(__gm__ int8_t* indexList, __gm__ int8_t* dataRef, __gm__ int8_t* cacheRef,
                                     __gm__ int8_t* tagRef, __gm__ int8_t* indexOffsetList,
                                     __gm__ int8_t* notInCacheIndexList, __gm__ int8_t* notInCacheNumber,
                                     __gm__ int8_t* isLastCall, __gm__ int64_t* ws, int64_t setNumber,
                                     int64_t wayNumber, int64_t embeddingDim, int64_t embeddingBytes,
                                     int64_t indexListLen, int64_t preRouteShift, int64_t isInt64, int64_t dataRows,
                                     int64_t wordsPerSet, int64_t useBitmap, int64_t useWordOverflow)
{
    const uint32_t blockId = AscendC::GetBlockIdx();
    const uint32_t blockNum = AscendC::GetBlockNum();
#define LRU_MB_RUN(step)                                                                                              \
    asc_vf_call<step>(dim3{static_cast<uint32_t>(THREAD_NUM)}, blockId, blockNum, setNumber, wayNumber, embeddingDim, \
                      embeddingBytes, indexListLen, preRouteShift, isInt64, dataRows, wordsPerSet, useBitmap,         \
                      useWordOverflow, indexList, dataRef, cacheRef, tagRef, indexOffsetList, notInCacheIndexList,    \
                      notInCacheNumber, isLastCall, ws)
    LRU_MB_RUN(LruMbVfInit);
    AscendC::SyncAll();
    if (LruReadIdx(isLastCall, isInt64) == 1) {
        // Up to this many slots every block scans the whole cache in one pass;
        // beyond it the slots are shared out and recorded as jobs.
        constexpr int64_t DIRECT_FLUSH_SLOTS = 8192;
        if (setNumber * wayNumber <= DIRECT_FLUSH_SLOTS) {
            LRU_MB_RUN(LruMbVfFlushDirect);
            AscendC::SyncAll();
            return;
        }
        LRU_MB_RUN(LruMbVfFlushJobs);
        AscendC::SyncAll();
        LRU_MB_RUN(LruMbVfFlushWrite);
        AscendC::SyncAll();
        return;
    }
    LRU_MB_RUN(LruMbVfClassify);
    AscendC::SyncAll();
    LRU_MB_RUN(LruMbVfQuota);
    AscendC::SyncAll();
    LRU_MB_RUN(LruMbVfOverflowBase);
    AscendC::SyncAll();
    LRU_MB_RUN(LruMbVfPlan);
    if (LruReadWord(ws + MB_BLK_STRIDE) != 0) {
        // Word-parallel overflow path: bases of the word ranges, then the writes.
        AscendC::SyncAll();
        LRU_MB_RUN(LruMbVfWordCount);
        AscendC::SyncAll();
        LRU_MB_RUN(LruMbVfRangeBase);
        AscendC::SyncAll();
        LRU_MB_RUN(LruMbVfWordWrite);
    }
    AscendC::SyncAll();
    LRU_MB_RUN(LruMbVfOverflowCopyOut);
    AscendC::SyncAll();
    LRU_MB_RUN(LruMbVfExchange);
    AscendC::SyncAll();
    LRU_MB_RUN(LruMbVfWriteBack);
    AscendC::SyncAll();
#undef LRU_MB_RUN
}

} // namespace Lru

#endif // LRU_CACHE_V2_MULTIBLOCK_H_
