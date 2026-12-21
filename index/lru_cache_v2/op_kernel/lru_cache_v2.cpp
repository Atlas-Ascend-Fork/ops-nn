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
 * \file lru_cache_v2.cpp
 * \brief
 */

#include "./arch35/lru_cache_v2.h"

extern "C" __global__ __aicore__ void lru_cache_v2(GM_ADDR index_list, GM_ADDR data, GM_ADDR cache, GM_ADDR tag,
                                                   GM_ADDR is_last_call, GM_ADDR dataRef, GM_ADDR cacheRef,
                                                   GM_ADDR tagRef, GM_ADDR index_offset_list,
                                                   GM_ADDR not_in_cache_index_list, GM_ADDR not_in_cache_number,
                                                   GM_ADDR workspace, GM_ADDR tiling)
{
    // Several blocks synchronise with the hardware SyncAll, which needs the mix kernel type.
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    if (workspace == nullptr) {
        return;
    }
    AscendC::SetSysWorkspace(workspace);

    GM_ADDR userWS = AscendC::GetUserWorkspace(workspace);
    if (userWS == nullptr) {
        return;
    }

    GET_TILING_DATA(tilingData, tiling);

    __gm__ int8_t* userBase = reinterpret_cast<__gm__ int8_t*>(userWS);
    // Base of the user workspace: the kernel splits it into the check word,
    // the call counter, the recency stamps and the per-call scratch.
    __gm__ int64_t* userWs = reinterpret_cast<__gm__ int64_t*>(userBase);

    uint32_t blockId = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();

    if (blockNum != 1) {
        // The launch has several blocks for the flush only: it takes the
        // multi-block schedule (one vector function per step, see
        // lru_cache_v2_multiblock.h). Any other call runs the single-block
        // kernel on block 0, and the other blocks have nothing to do.
        const bool flush = Lru::LruReadIdx(reinterpret_cast<__gm__ int8_t*>(is_last_call), tilingData.indexInt64) == 1;
        if (flush) {
            Lru::LruCacheV2Run(
                reinterpret_cast<__gm__ int8_t*>(index_list), reinterpret_cast<__gm__ int8_t*>(dataRef),
                reinterpret_cast<__gm__ int8_t*>(cacheRef), reinterpret_cast<__gm__ int8_t*>(tagRef),
                reinterpret_cast<__gm__ int8_t*>(index_offset_list),
                reinterpret_cast<__gm__ int8_t*>(not_in_cache_index_list),
                reinterpret_cast<__gm__ int8_t*>(not_in_cache_number), reinterpret_cast<__gm__ int8_t*>(is_last_call),
                userWs, tilingData.setNumber, tilingData.wayNumber, tilingData.embeddingDim, tilingData.embeddingBytes,
                tilingData.indexListLen, tilingData.preRouteShift, tilingData.indexInt64, tilingData.dataRows,
                tilingData.wordsPerSet, tilingData.useBitmap, tilingData.useWordOverflow);
            return;
        }
        if (blockId != 0) {
            return;
        }
        blockId = 0;
        blockNum = 1;
    }
    Lru::LruCacheV2Launch(
        blockId, blockNum, tilingData.setNumber, tilingData.wayNumber, tilingData.embeddingDim,
        tilingData.embeddingBytes, tilingData.indexListLen, tilingData.preRouteShift, tilingData.indexInt64,
        tilingData.dataRows, tilingData.wordsPerSet, tilingData.useBitmap, tilingData.useHitLocal,
        tilingData.useMissLocal, tilingData.useHitSlot, tilingData.useWordOverflow,
        reinterpret_cast<__gm__ int8_t*>(index_list), reinterpret_cast<__gm__ int8_t*>(dataRef),
        reinterpret_cast<__gm__ int8_t*>(cacheRef), reinterpret_cast<__gm__ int8_t*>(tagRef),
        reinterpret_cast<__gm__ int8_t*>(index_offset_list), reinterpret_cast<__gm__ int8_t*>(not_in_cache_index_list),
        reinterpret_cast<__gm__ int8_t*>(not_in_cache_number), reinterpret_cast<__gm__ int8_t*>(is_last_call), userWs);
}
