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
 * \file chunk_loss.cpp
 * \brief ChunkLoss AscendC kernel 入口
 *
 * 从 TilingData 填充 Params，按 tileM / L0C→UB / UseCubePass2Dh 分发 arch35 Kernel。
 */
#include "lib/matmul_intf.h"
#include "chunk_loss_kernel_arch35.h"
#include "../chunk_loss_tiling_data.h"

extern "C" __global__ __aicore__ void chunk_loss(GM_ADDR hidden, GM_ADDR weight, GM_ADDR labels, GM_ADDR loss,
                                                 GM_ADDR maxOut, GM_ADDR sumOut, GM_ADDR dH, GM_ADDR workspace,
                                                 GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(ChunkLossTilingData);
    GET_TILING_DATA_WITH_STRUCT(ChunkLossTilingData, tilingData, tiling);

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
    params.h = tilingData.h;
    params.v = tilingData.v;
    params.aicNum = tilingData.aicNum;
    params.nSplit = tilingData.nSplit < 1u ? 1u : tilingData.nSplit;
    params.alpha = tilingData.alpha;
    params.ignoreIndex = tilingData.ignoreIndex;

    uint32_t tileM = tilingData.tileM;
    if (tileM != 32u && tileM != 64u && tileM != 112u && tileM != 128u) {
        tileM = NsChunkLoss::SelectTileM(params.m, params.aicNum, params.v);
    }
    auto scen = NsChunkLoss::SelectScenario(params.m, params.v, params.aicNum);
    const uint32_t rem = params.m % tileM;
    bool l0c = params.nSplit > 1u ? rem == 0u : scen.l0cToUb;
    if (params.m > tileM && rem != 0u && rem < 16u) {
        l0c = false;
    }
    // VecDh requires nSplit==1 and GM Pass2 (non-L0C); keep host/kernel aligned.
    if (!NsChunkLoss::UseCubePass2Dh(params.m, params.h, params.v, params.nSplit)) {
        l0c = false;
        params.nSplit = 1u;
    }

#if defined(DTYPE_HIDDEN)
#define CHUNKLOSS_ELEM_T DTYPE_HIDDEN
#elif defined(__CCE_KT_TEST__)
// The host-side kernel UT instantiates the FP16 operator without an OPC dtype macro.
#define CHUNKLOSS_ELEM_T half
#else
#error "DTYPE_HIDDEN must be defined for ChunkLoss per-dtype kernel binary"
#endif
#define CHUNKLOSS_DISPATCH_TILE(TM)                                       \
    do {                                                                  \
        if (l0c) {                                                        \
            NsChunkLoss::KernelChunkLoss<CHUNKLOSS_ELEM_T, TM, true> op;  \
            op(params);                                                   \
        } else {                                                          \
            NsChunkLoss::KernelChunkLoss<CHUNKLOSS_ELEM_T, TM, false> op; \
            op(params);                                                   \
        }                                                                 \
    } while (0)
    if (tileM <= 32u) {
        CHUNKLOSS_DISPATCH_TILE(32);
    } else if (tileM <= 64u) {
        CHUNKLOSS_DISPATCH_TILE(64);
    } else if (tileM <= 112u) {
        CHUNKLOSS_DISPATCH_TILE(112);
    } else {
        CHUNKLOSS_DISPATCH_TILE(128);
    }
#undef CHUNKLOSS_DISPATCH_TILE
#undef CHUNKLOSS_ELEM_T
}
