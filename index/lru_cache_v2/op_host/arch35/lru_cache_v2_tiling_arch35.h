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
 * \file lru_cache_v2_tiling_arch35.h
 * \brief
 */

#ifndef LRU_CACHE_V2_TILING_ARCH35_H_
#define LRU_CACHE_V2_TILING_ARCH35_H_
#pragma once

#include "op_host/tiling_base.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(LRUCacheV2TilingData)
TILING_DATA_FIELD_DEF(int64_t, setNumber);
TILING_DATA_FIELD_DEF(int64_t, wayNumber);
TILING_DATA_FIELD_DEF(int64_t, embeddingDim);
TILING_DATA_FIELD_DEF(int64_t, embeddingBytes);
TILING_DATA_FIELD_DEF(int64_t, indexListLen);
TILING_DATA_FIELD_DEF(int64_t, preRouteShift);
TILING_DATA_FIELD_DEF(int64_t, indexInt64);
TILING_DATA_FIELD_DEF(int64_t, dataRows);
// Per-call miss bookkeeping: one bit per index_list position per set
// (wordsPerSet = ceil(index_list_len / 32)) when the bitmap fits the
// workspace budget; otherwise useBitmap is 0 and the kernel recovers the
// miss positions by scanning index_list.
TILING_DATA_FIELD_DEF(int64_t, wordsPerSet);
TILING_DATA_FIELD_DEF(int64_t, useBitmap);
// Per-row write-back election (8 bytes per data row), used to resolve
// concurrent write-backs to one row deterministically; 0 when the array
// would exceed the workspace budget (the kernel then writes back directly).
TILING_DATA_FIELD_DEF(int64_t, useWinner);
// Per-lane hit counters (8 bytes per lane per set), used to count the hits
// of a set without a contended atomic add per hit; 0 when the array would
// exceed the workspace budget (the kernel then counts with atomic adds).
TILING_DATA_FIELD_DEF(int64_t, useHitLocal);
// Tag lookup table (8 bytes per data row), with which one load classifies
// an index instead of 64 tag loads; 0 when the table would exceed the
// workspace budget or cost more than the tag search it replaces.
TILING_DATA_FIELD_DEF(int64_t, useHitSlot);
// Per-lane miss counts of the miss bitmap (8 bytes per lane per set), with
// which the kernel adds up the misses of a set instead of walking its whole
// bitmap with one lane; 0 when the array would exceed the workspace budget.
TILING_DATA_FIELD_DEF(int64_t, useMissLocal);
// Per-word overflow counts of the word-parallel overflow path (4 bytes per
// 32 index_list positions); 0 when the array would exceed the workspace
// budget (the kernel then reports the overflow set by set).
TILING_DATA_FIELD_DEF(int64_t, useWordOverflow);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(LRUCacheV2, LRUCacheV2TilingData)

// Compile info consumed by the graph engine's TilingParse hook. The
// high_performance binary path always runs TilingParse to decode the
// kernel's compile info; without the registration the engine falls back to
// the python tiling interface and the op fails to build.
struct LRUCacheV2CompileInfo {};
} // namespace optiling

#endif // LRU_CACHE_V2_TILING_ARCH35_H_
