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
 * \file lru_cache_v2_tiling_arch35.cpp
 * \brief
 */

#include "lru_cache_v2_tiling_arch35.h"
#include "../../op_kernel/arch35/lru_cache_v2_workspace_layout.h"

#include <algorithm>
#include <cstdint>
#include <string>

#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"

namespace {
constexpr int64_t WAY_NUMBER = 64;
constexpr int64_t ATTR_PRE_ROUTE_COUNT_IDX = 0;
constexpr uint32_t ASCENDC_TOOLS_WORKSPACE = 16 * 1024 * 1024;

bool IsPowerOfTwo(int64_t value) { return value > 0 && (value & (value - 1)) == 0; }

int64_t Log2(int64_t value)
{
    int64_t shift = 0;
    while ((static_cast<int64_t>(1) << shift) < value) {
        ++shift;
    }
    return shift;
}

int64_t DtypeBytes(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
        case ge::DT_INT16:
        case ge::DT_UINT16:
            return 2;
        case ge::DT_FLOAT:
        case ge::DT_INT32:
        case ge::DT_UINT32:
            return 4;
        case ge::DT_INT64:
        case ge::DT_UINT64:
        case ge::DT_DOUBLE:
            return 8;
        default:
            return 0;
    }
}

} // namespace

namespace optiling {
ge::graphStatus TilingForLRUCacheV2(gert::TilingContext* context)
{
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    auto preRouteCount = attrs->GetAttrPointer<int64_t>(ATTR_PRE_ROUTE_COUNT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, preRouteCount);

    const gert::StorageShape* indexListShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, indexListShape);
    const gert::StorageShape* dataShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, dataShape);
    const gert::StorageShape* cacheShape = context->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, cacheShape);
    const gert::StorageShape* tagShape = context->GetInputShape(3);
    OP_CHECK_NULL_WITH_CONTEXT(context, tagShape);
    const gert::StorageShape* lastCallShape = context->GetInputShape(4);
    OP_CHECK_NULL_WITH_CONTEXT(context, lastCallShape);

    auto indexDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, indexDesc);
    auto dataDesc = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, dataDesc);
    auto cacheDesc = context->GetInputDesc(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, cacheDesc);
    auto tagDesc = context->GetInputDesc(3);
    OP_CHECK_NULL_WITH_CONTEXT(context, tagDesc);
    auto lastCallDesc = context->GetInputDesc(4);
    OP_CHECK_NULL_WITH_CONTEXT(context, lastCallDesc);

    OP_CHECK_IF(*preRouteCount <= 0 || !IsPowerOfTwo(*preRouteCount),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "pre_route_count",
                                                      std::to_string(*preRouteCount).c_str(),
                                                      "pre_route_count must be a positive power of 2"),
                return ge::GRAPH_FAILED);

    // Rank checks: index_list/tag/cache 1-D, data 2-D, is_last_call exactly [1].
    OP_CHECK_IF(indexListShape->GetStorageShape().GetDimNum() != 1,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    context->GetNodeName(), "index_list",
                    std::to_string(indexListShape->GetStorageShape().GetDimNum()) + "D", "index_list must be 1-D"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(dataShape->GetStorageShape().GetDimNum() != 2,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "data",
                                                         std::to_string(dataShape->GetStorageShape().GetDimNum()) + "D",
                                                         "data must be 2-D"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(cacheShape->GetStorageShape().GetDimNum() != 1,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    context->GetNodeName(), "cache", std::to_string(cacheShape->GetStorageShape().GetDimNum()) + "D",
                    "cache must be 1-D"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(tagShape->GetStorageShape().GetDimNum() != 1,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "tag",
                                                         std::to_string(tagShape->GetStorageShape().GetDimNum()) + "D",
                                                         "tag must be 1-D"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(lastCallShape->GetStorageShape().GetDimNum() != 1 || lastCallShape->GetStorageShape().GetDim(0) != 1,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "is_last_call",
                                                       Ops::Base::ToString(lastCallShape->GetStorageShape()).c_str(),
                                                       "is_last_call must be 1-D with exactly one element"),
                return ge::GRAPH_FAILED);

    // Dtype checks: exact identity per input, plus the registered combos
    // (index_list/tag/is_last_call share int width; data/cache share float type).
    const ge::DataType indexDtype = indexDesc->GetDataType();
    const ge::DataType dataDtype = dataDesc->GetDataType();
    OP_CHECK_IF(indexDtype != ge::DT_INT32 && indexDtype != ge::DT_INT64,
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "index_list", Ops::Base::ToString(indexDtype).c_str(),
                                          "int32 or int64"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(dataDtype != ge::DT_FLOAT16 && dataDtype != ge::DT_FLOAT,
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "data", Ops::Base::ToString(dataDtype).c_str(),
                                          "float16 or float32"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(cacheDesc->GetDataType() != dataDtype,
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                    context->GetNodeName(), "cache and data",
                    (Ops::Base::ToString(cacheDesc->GetDataType()) + " vs " + Ops::Base::ToString(dataDtype)).c_str(),
                    "cache dtype must equal data dtype (registered combos require the same float type)"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(tagDesc->GetDataType() != indexDtype,
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                    context->GetNodeName(), "tag and index_list",
                    (Ops::Base::ToString(tagDesc->GetDataType()) + " vs " + Ops::Base::ToString(indexDtype)).c_str(),
                    "tag dtype must equal index_list dtype (kernel reads both with one width flag)"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        lastCallDesc->GetDataType() != indexDtype,
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            context->GetNodeName(), "is_last_call and index_list",
            (Ops::Base::ToString(lastCallDesc->GetDataType()) + " vs " + Ops::Base::ToString(indexDtype)).c_str(),
            "is_last_call dtype must equal index_list dtype (kernel reads both with one width flag)"),
        return ge::GRAPH_FAILED);

    int64_t indexListLen = indexListShape->GetStorageShape().GetShapeSize();
    int64_t embeddingDim = dataShape->GetStorageShape().GetDim(1);
    int64_t tagSize = tagShape->GetStorageShape().GetShapeSize();
    int64_t cacheSize = cacheShape->GetStorageShape().GetShapeSize();

    OP_CHECK_IF(
        embeddingDim <= 0 || tagSize <= 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "embedding_dim and tag size",
                                              (std::to_string(embeddingDim) + ", " + std::to_string(tagSize)).c_str(),
                                              "embedding_dim and tag size must be positive"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(tagSize % WAY_NUMBER != 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "tag", std::to_string(tagSize).c_str(),
                                                      "tag size must be a multiple of way_number (64)"),
                return ge::GRAPH_FAILED);
    // Upper bound FIRST, before any product: the user workspace segment grows
    // linearly with tag_num and every later check multiplies by tag_size.
    constexpr int64_t MAX_TAG_NUM = 1 << 20; // 1M ways = 16K sets
    constexpr int64_t INT32_MAX_I64 = static_cast<int64_t>(INT32_MAX);
    OP_CHECK_IF(
        tagSize > MAX_TAG_NUM,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "tag size", std::to_string(tagSize).c_str(),
                                              "tag size exceeds the supported upper bound (1048576)"),
        return ge::GRAPH_FAILED);
    // embedding_dim has no natural bound, so every product involving it is
    // written in division form: an int64 overflow would be undefined behaviour
    // and could even make a check PASS by wrapping.
    int64_t dataBytes = DtypeBytes(dataDtype);
    OP_CHECK_IF(embeddingDim > INT64_MAX / dataBytes,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context->GetNodeName(), "embedding_dim", std::to_string(embeddingDim).c_str(),
                    "embedding_dim is too large (embedding_dim * dtype size would overflow int64)"),
                return ge::GRAPH_FAILED);
    // The kernel multiplies slot / row indices by embedding_dim * dtype size
    // into int64 GM byte offsets. Bound the two total byte sizes the tiling
    // accepts (cache: tag_size * embedding_dim, data: rows * embedding_dim)
    // so no such product can wrap; division form, never the product itself.
    const int64_t embeddingBytes = embeddingDim * dataBytes; // bounded by the check above
    OP_CHECK_IF(embeddingDim > INT64_MAX / dataBytes / tagSize,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context->GetNodeName(), "tag size and embedding_dim",
                    (std::to_string(tagSize) + ", " + std::to_string(embeddingDim)).c_str(),
                    "cache size in bytes (tag_size * embedding_dim * dtype size) would overflow int64"),
                return ge::GRAPH_FAILED);
    const int64_t dataRows = dataShape->GetStorageShape().GetDim(0);
    OP_CHECK_IF(dataRows > INT64_MAX / embeddingBytes,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context->GetNodeName(), "data rows", std::to_string(dataRows).c_str(),
                    "data size in bytes (rows * embedding_dim * dtype size) would overflow int64"),
                return ge::GRAPH_FAILED);
    // cacheSize == tagSize * embeddingDim, overflow-free (tagSize >= 64 here)
    OP_CHECK_IF(
        cacheSize % tagSize != 0 || cacheSize / tagSize != embeddingDim,
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context->GetNodeName(), "cache", std::to_string(cacheSize).c_str(),
                                                  ("cache size must equal tag size (" + std::to_string(tagSize) +
                                                   ") * embedding_dim (" + std::to_string(embeddingDim) + ")")
                                                      .c_str()),
        return ge::GRAPH_FAILED);

    int64_t setNumber = tagSize / WAY_NUMBER;
    OP_CHECK_IF(
        !IsPowerOfTwo(setNumber),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "set_number", std::to_string(setNumber).c_str(),
                                              "set_number (tag size / 64) must be a power of 2"),
        return ge::GRAPH_FAILED);
    // The int32 path writes offsets/counts back as int32: the index_list length
    // and the largest hit offset (tag_size - 1) * embedding_dim must both fit.
    OP_CHECK_IF(indexDtype == ge::DT_INT32 && indexListLen > INT32_MAX_I64,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context->GetNodeName(), "index_list length", std::to_string(indexListLen).c_str(),
                    "index_list length exceeds INT32_MAX on the int32 path (offset/count write-back would overflow)"),
                return ge::GRAPH_FAILED);
    // The miss bitmap rounds the index_list length up to whole 32-bit words
    // (indexListLen + 31). Bound the length before that addition: on the
    // int64 path nothing else limits it, and a signed overflow of the sum is
    // undefined behaviour.
    constexpr int64_t MAX_INDEX_LIST_LEN = INT64_MAX - 31;
    OP_CHECK_IF(indexListLen > MAX_INDEX_LIST_LEN,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context->GetNodeName(), "index_list length", std::to_string(indexListLen).c_str(),
                    "index_list length exceeds INT64_MAX - 31 (the miss bitmap word count would overflow)"),
                return ge::GRAPH_FAILED);
    // index_offset_list carries a flattened-cache ELEMENT offset whose largest
    // value is (tag_size - 1) * embedding_dim. On the int32 path it is written
    // back as int32, so a larger product would wrap to a value that is neither
    // a valid offset nor the -1 miss marker. Reject it; the int64 path is safe.
    OP_CHECK_IF(indexDtype == ge::DT_INT32 && embeddingDim > INT32_MAX_I64 / (tagSize - 1),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context->GetNodeName(), "tag size and embedding_dim",
                    (std::to_string(tagSize) + ", " + std::to_string(embeddingDim)).c_str(),
                    "(tag_size - 1) * embedding_dim exceeds INT32_MAX on the int32 path (index_offset_list would "
                    "overflow); use the int64 index dtype or shrink the cache"),
                return ge::GRAPH_FAILED);

    int64_t indexBytes = DtypeBytes(indexDtype);

    LRUCacheV2TilingData tiling;
    tiling.set_setNumber(setNumber);
    tiling.set_wayNumber(WAY_NUMBER);
    tiling.set_embeddingDim(embeddingDim);
    tiling.set_embeddingBytes(embeddingBytes);
    tiling.set_indexListLen(indexListLen);
    tiling.set_preRouteShift(Log2(*preRouteCount));
    tiling.set_indexInt64(indexBytes == 8 ? 1 : 0);
    tiling.set_dataRows(dataRows);
    // Miss bitmap: setNumber * ceil(index_list_len / 32) words. Bounded in
    // division form so the product itself cannot overflow; above the budget
    // the kernel uses the scan fallback (no bitmap).
    constexpr int64_t MAX_MISS_BITMAP_BYTES = 1 << 28; // 256 MB
    const int64_t wordsPerSet = (indexListLen + Lru::BITMAP_BITS_PER_WORD - 1) / Lru::BITMAP_BITS_PER_WORD;
    // Block count of the launch. The operator handles one 32-position word of
    // index_list per lane in its dominant phase and one set per lane in the
    // set-level phases, so it needs one block (Lru::THREAD_NUM = 512 lanes) per
    // 512 of the larger of the two. The multi-block schedule synchronises the
    // blocks with SyncAll and needs them all resident at once, so the count is
    // capped at the AIV core number. A platform that reports no core number
    // cannot vouch for any block being resident, so it gets one block.
    constexpr int64_t KERNEL_LANE_NUM = 512; // lanes per block (Lru::THREAD_NUM)
    const uint32_t aivCoreNum = Ops::Base::GetAivCoreNum(context);
    int64_t blockDim = std::max<int64_t>(1, (std::max(wordsPerSet, setNumber) + KERNEL_LANE_NUM - 1) / KERNEL_LANE_NUM);
    blockDim = aivCoreNum > 0 ? std::min<int64_t>(blockDim, static_cast<int64_t>(aivCoreNum)) : 1;
    // A flush is the only call that takes the several blocks (see below), and
    // its work grows with the number of cache slots: the launch has a block
    // per 512 of the larger of the index_list words and the sets, whatever
    // the index_list length is. A call whose overflow or write-back stage
    // would be too large stays on one block.
    constexpr int64_t MAX_STAGE_BYTES = static_cast<int64_t>(2) << 30; // 2 GB
    const int64_t writeBackJobs = (setNumber * WAY_NUMBER + blockDim * KERNEL_LANE_NUM - 1) /
                                      (blockDim * KERNEL_LANE_NUM) * KERNEL_LANE_NUM +
                                  KERNEL_LANE_NUM;
    // Tiling cannot see is_last_call, so the kernel entry picks the path per
    // call: only a flush (is_last_call == 1) takes the multi-block schedule,
    // and only when every precondition below holds; every other call runs the
    // single-block kernel on block 0 while the other blocks return.
    if ((indexListLen + Lru::MB_STAGE_PAD * blockDim) * indexBytes > MAX_STAGE_BYTES ||
        blockDim * writeBackJobs * embeddingBytes > MAX_STAGE_BYTES ||
        // The write-back step gives the data lines of a bucket to one block;
        // a row that straddles two buckets (a row size that does not divide
        // the bucket) would be written by two of them.
        Lru::MB_LINE_BYTES % embeddingBytes != 0) {
        blockDim = 1;
    }
    bool multiBlock = blockDim > 1;
    int64_t laneNum = blockDim * KERNEL_LANE_NUM;
    int64_t missBitmapBytes = 0;
    if (wordsPerSet != 0 && setNumber <= MAX_MISS_BITMAP_BYTES / static_cast<int64_t>(sizeof(uint32_t)) / wordsPerSet) {
        missBitmapBytes = setNumber * wordsPerSet * static_cast<int64_t>(sizeof(uint32_t));
    }
    tiling.set_wordsPerSet(wordsPerSet);
    // The multi-block schedule takes the flush only, and a flush classifies
    // nothing, so it does not need the bitmaps: their absence keeps the
    // incremental calls on the scan path of the single-block kernel but does
    // not keep the flush of the launch from several blocks.
    tiling.set_useBitmap(missBitmapBytes != 0 ? 1 : 0);
    // Per-lane hit counters: one int64 per kernel lane per set, in division
    // form (the multi-block schedule counts per block instead).
    constexpr int64_t MAX_HIT_LOCAL_BYTES = 1 << 24; // 16 MB
    int64_t hitLocalBytes = 0;
    if (setNumber <= MAX_HIT_LOCAL_BYTES / static_cast<int64_t>(sizeof(int64_t)) / KERNEL_LANE_NUM) {
        hitLocalBytes = setNumber * KERNEL_LANE_NUM * static_cast<int64_t>(sizeof(int64_t));
    }
    tiling.set_useHitLocal(hitLocalBytes != 0 ? 1 : 0);
    // Tag lookup table: one int64 per data row, in division form. Building
    // it costs about one access per row and per tag, the tag search it
    // replaces about 64 per index_list position; use it only when that is
    // clearly cheaper.
    constexpr int64_t MAX_HIT_SLOT_BYTES = 1 << 26; // 64 MB
    int64_t hitSlotBytes = 0;
    if (dataRows <= MAX_HIT_SLOT_BYTES / static_cast<int64_t>(sizeof(int64_t)) &&
        indexListLen >= (dataRows + tagSize) / 16) {
        hitSlotBytes = dataRows * static_cast<int64_t>(sizeof(int64_t));
    }
    tiling.set_useHitSlot(hitSlotBytes != 0 ? 1 : 0);
    // Per-lane miss counts: one int64 per kernel lane per set, in division
    // form; only useful with the miss bitmap.
    constexpr int64_t MAX_MISS_LOCAL_BYTES = 1 << 24; // 16 MB
    int64_t missLocalBytes = 0;
    if (missBitmapBytes != 0 &&
        setNumber <= MAX_MISS_LOCAL_BYTES / static_cast<int64_t>(sizeof(int64_t)) / KERNEL_LANE_NUM) {
        missLocalBytes = setNumber * KERNEL_LANE_NUM * static_cast<int64_t>(sizeof(int64_t));
    }
    tiling.set_useMissLocal(missLocalBytes != 0 ? 1 : 0);
    // Per-word overflow counts: one int32 per 32 index_list positions, in
    // division form.
    constexpr int64_t MAX_WORD_OVERFLOW_BYTES = 1 << 26; // 64 MB
    int64_t wordOverflowBytes = 0;
    if (wordsPerSet <= MAX_WORD_OVERFLOW_BYTES / static_cast<int64_t>(sizeof(int32_t))) {
        wordOverflowBytes = wordsPerSet * static_cast<int64_t>(sizeof(int32_t));
    }
    tiling.set_useWordOverflow(wordOverflowBytes != 0 ? 1 : 0);

    context->SetTilingKey(0);
    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    tiling.set_multiFlush(multiBlock ? 1 : 0);
    if (multiBlock) {
        // Schedule mode of kernels that synchronise their blocks with SyncAll.
        context->SetScheduleMode(1);
    }

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    // User workspace (after the AscendC system workspace). Two kernels share
    // it and the launch is sized for both: the single-block kernel
    // (lru_cache_v2.h), which handles every call but the flush, and the
    // multi-block schedule (lru_cache_v2_multiblock.h) of the flush. Their
    // cross-call state (magic, call counter, recency stamps) is at the same
    // offsets in both, so the calls of one graph see one LRU state.
    // Single-block kernel: magic | counter | stamps[setNumber * wayNumber]
    // (int64, the cross-call recency state) | hitCnt[setNumber] |
    // procCnt[setNumber] | overflowCnt[setNumber] | overflowBase[setNumber] |
    // plan[setNumber * wayNumber][3] (int64,
    // per call) | missBits[setNumber * wordsPerSet] (uint32, per call, only
    // when the bitmap fits the budget) | hitLocal[setNumber * 512] (int64, per call,
    // when it fits the budget) | hitSlot[dataRows] (int64, when it fits the
    // budget and is cheaper than the tag search) | missLocal[setNumber * 512] (int64,
    // per call, when it fits the budget and the bitmap exists) | exchWords[setNumber] |
    // exchInB[setNumber] | chunkBase[512] | parallelOverflow[1] (int64, per
    // call) | wordOverflow[wordsPerSet] (int32, per call, when it fits the
    // budget) | missCnt[setNumber] (int64, per call; the last array, after
    // the per-word counts rounded up to int64). Only the first wayNumber
    // misses of a set can be exchanged; the rest are the overflow report.
    // The variable-size int32 arrays are padded to the workspace alignment:
    // what follows them starts at an int64 boundary.
    const int64_t align = Lru::WORKSPACE_ALIGN_BYTES;
    const int64_t missBitmapAligned = (missBitmapBytes + align - 1) / align * align;
    const int64_t wordOverflowAligned = (wordOverflowBytes + align - 1) / align * align;
    int64_t singleBytes = 2 * static_cast<int64_t>(sizeof(int64_t)) +
                          (setNumber * WAY_NUMBER + Lru::PER_SET_INT64_ARRAYS * setNumber + KERNEL_LANE_NUM + 1) *
                              static_cast<int64_t>(sizeof(int64_t)) +
                          (Lru::PLAN_FIELDS * setNumber * WAY_NUMBER + setNumber) *
                              static_cast<int64_t>(sizeof(int64_t)) +
                          missBitmapAligned + hitLocalBytes + missLocalBytes + hitSlotBytes + wordOverflowAligned +
                          setNumber * static_cast<int64_t>(sizeof(int64_t));
    // Multi-block schedule: magic | counter | stamps (as above) | a padded
    // record with the overflow path flag, kept apart from the stamps, which
    // take this call's number while the blocks read the flag | procCnt |
    // overflowCnt | plan | missBits | hitBits | hitMaskW (16 bytes per set
    // and word) | exchWords | exchInB | overflow per block and its base |
    // range sums | range bases | per-block lane scratch | lane overflow
    // totals | lane job counts | job counts | overflow of the word ranges
    // per block and its base | write-back jobs (data row and cache slot of
    // every slot a block writes back) | wordOverflow. The overflow stage and
    // the staged write-back rows of the incremental path are not reserved:
    // the schedule takes the flush only, which needs neither.
    int64_t multiBytes = 0;
    if (multiBlock) {
        const int64_t jobCap = (setNumber * WAY_NUMBER + laneNum - 1) / laneNum * KERNEL_LANE_NUM + KERNEL_LANE_NUM;
        // The schedule's scratch starts on a padded record after the stamps.
        const int64_t scratchBase = (2 + setNumber * WAY_NUMBER + Lru::MB_BLK_STRIDE - 1) / Lru::MB_BLK_STRIDE *
                                    Lru::MB_BLK_STRIDE;
        multiBytes = (scratchBase + Lru::MB_BLK_STRIDE + 2 * setNumber + Lru::PLAN_FIELDS * setNumber * WAY_NUMBER +
                      (missBitmapBytes != 0 ? 2 * setNumber * wordsPerSet : 0) + 2 * setNumber +
                      5 * blockDim * Lru::MB_BLK_STRIDE + 5 * laneNum + 2 * blockDim * jobCap) *
                         static_cast<int64_t>(sizeof(int64_t)) +
                     wordOverflowAligned;
    }
    const int64_t wsBytes = singleBytes > multiBytes ? singleBytes : multiBytes;
    size_t* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = static_cast<size_t>(ASCENDC_TOOLS_WORKSPACE) + static_cast<size_t>(wsBytes);

    return ge::GRAPH_SUCCESS;
}

// TilingParse is mandatory for the high_performance binary path: without
// this registration the graph engine falls back to the python tiling
// interface and the op fails to build. The tiling launches a single block
// and needs no platform parameter, so the hook does nothing — platform
// values must never be pinned here at compile time (CODE.16).
static ge::graphStatus TilingPrepareForLRUCacheV2(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(LRUCacheV2).Tiling(TilingForLRUCacheV2).TilingParse<LRUCacheV2CompileInfo>(TilingPrepareForLRUCacheV2);
} // namespace optiling
