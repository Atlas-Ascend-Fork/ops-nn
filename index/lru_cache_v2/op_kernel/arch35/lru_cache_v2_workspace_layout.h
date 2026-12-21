/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file lru_cache_v2_workspace_layout.h
 * \brief Numbers of the user workspace layout that the host tiling and the kernel share.
 */

#ifndef LRU_CACHE_V2_WORKSPACE_LAYOUT_H_
#define LRU_CACHE_V2_WORKSPACE_LAYOUT_H_

#include <cstdint>

namespace Lru {
// The host tiling sizes the user workspace and the kernel places the arrays
// in it, so both must be built from the same numbers.
constexpr int64_t PLAN_FIELDS = 3;           // int64 per planned exchange: victim slot, victim tag, missed index
constexpr int64_t BITMAP_BITS_PER_WORD = 32; // index_list positions covered by one miss-bitmap word (uint32)
constexpr int64_t WORKSPACE_ALIGN_BYTES = 8; // every array starts at an int64 boundary
// Arrays of setNumber int64 that every configuration reserves: hitCnt,
// procCnt, overflowCnt, overflowBase, exchWords, exchInB.
constexpr int64_t PER_SET_INT64_ARRAYS = 6;
// Multi-block schedule (lru_cache_v2_multiblock.h).
constexpr int64_t MB_BLK_STRIDE = 128; // int64 per block record: the records of two blocks never share a line
constexpr int64_t MB_STAGE_PAD = 128;  // entries that separate the regions of two blocks in the overflow stage
constexpr int64_t MB_LINE_BYTES = 512; // size of the data-line buckets of the write-back step
} // namespace Lru

#endif // LRU_CACHE_V2_WORKSPACE_LAYOUT_H_
