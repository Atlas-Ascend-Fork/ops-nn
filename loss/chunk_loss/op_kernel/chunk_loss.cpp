/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "lib/matmul_intf.h"
#include "chunk_loss_kernel.h"
#include "chunk_loss_tiling_data.h"

extern "C" __global__ __aicore__ void chunk_loss(GM_ADDR hidden, GM_ADDR weight, GM_ADDR labels, GM_ADDR loss,
                                                 GM_ADDR maxOut, GM_ADDR sumOut, GM_ADDR dH, GM_ADDR workspace,
                                                 GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(ChunkLossTilingData);
    GET_TILING_DATA_WITH_STRUCT(ChunkLossTilingData, tilingData, tiling);
    // Soft FFTS base (aclrtGetHardwareSyncAddr via tiling; legacy SoftSync fallback).
    constexpr uint64_t kDefaultSyncBaseAddr = 0xfee00000000ull;
    uint64_t syncAddr = tilingData.syncBaseAddr ? tilingData.syncBaseAddr : kDefaultSyncBaseAddr;
    AscendC::SetSyncBaseAddr(syncAddr);
    NsChunkLoss::Params params;
    params.hidden = hidden;
    params.weight = weight;
    params.labels = labels;
    params.loss = loss;
    params.maxOut = maxOut;
    params.sumOut = sumOut;
    params.dH = dH;
    params.workspace = AscendC::GetUserWorkspace(workspace);
    params.m = tilingData.m;
    params.mTileRows = tilingData.tileM;
    params.h = tilingData.h;
    params.v = tilingData.v;
    params.aicNum = tilingData.aicNum;
    params.nSplit = tilingData.nSplit < 1u ? 1u : tilingData.nSplit;
    params.skipMaxSum = 0;
    params.skipCe = 0;
    // Short V fits in the staging slots. For M=1, recompute logits in the second pass
    // instead of reusing the first-pass slots.
    constexpr uint32_t kTileN = 256u;
    constexpr uint32_t kStages = 2u;
    uint32_t nTiles = (tilingData.v + kTileN - 1u) / kTileN;
    bool shortV = (nTiles > 0u && nTiles <= kStages);
    params.rematZ = (shortV && tilingData.m <= 1u) ? 1u : 0u;
    params.logitAsZ = (shortV && tilingData.m > 1u) ? 1u : 0u;
    params.alpha = tilingData.alpha;
    params.ignoreIndex = tilingData.ignoreIndex;
    // Per-dtype binaries via DTYPE_HIDDEN (opc); avoid instantiating half+bf16 in one TU.
    // batchZ only when each core has enough N-tiles (amortizes delayed first AicDone).
#if defined(DTYPE_HIDDEN)
    constexpr bool kPreloadZ = true;
    constexpr bool kFullLoadH = true;
    constexpr bool kCallbackZ = true;
    constexpr uint32_t kBatchZMinNPer = 32u;
    uint32_t nSplit = params.nSplit < 1u ? 1u : params.nSplit;
    uint32_t nPer = (nTiles + nSplit - 1u) / nSplit;
    if (nPer >= kBatchZMinNPer) {
        NsChunkLoss::KernelChunkLoss<DTYPE_HIDDEN, NsChunkLoss::kTileMDefault, kPreloadZ, kFullLoadH, kCallbackZ, true>
            op;
        op(params);
    } else {
        NsChunkLoss::KernelChunkLoss<DTYPE_HIDDEN, NsChunkLoss::kTileMDefault, kPreloadZ, kFullLoadH, kCallbackZ, false>
            op;
        op(params);
    }
#endif
}
