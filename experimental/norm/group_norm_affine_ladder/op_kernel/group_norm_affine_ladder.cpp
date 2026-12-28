/**
 * Copyright (c) 2026 weixin_63345884 and dhltat.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file group_norm_affine_ladder.cpp
 * \brief GroupNormAffineLadder kernel entry.
 */

#include "group_norm_affine_ladder.h"

template <uint32_t schMode>
__global__ __aicore__ void group_norm_affine_ladder(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                                    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if TILING_KEY_VAR == GROUPNORMAFFINELADDER_TPL_SCH_MODE_2 || \
    TILING_KEY_VAR == GROUPNORMAFFINELADDER_TPL_SCH_MODE_7 || TILING_KEY_VAR == GROUPNORMAFFINELADDER_TPL_SCH_MODE_8
    REGISTER_TILING_DEFAULT(GroupNormAffineLadderTinyTilingData);
    GET_TILING_DATA_WITH_STRUCT(GroupNormAffineLadderTinyTilingData, tilingData, tiling);
#elif TILING_KEY_VAR == GROUPNORMAFFINELADDER_TPL_SCH_MODE_9
    REGISTER_TILING_DEFAULT(GroupNormAffineLadderStaticShiftedTilingData);
    GET_TILING_DATA_WITH_STRUCT(GroupNormAffineLadderStaticShiftedTilingData, tilingData, tiling);
#elif TILING_KEY_VAR == GROUPNORMAFFINELADDER_TPL_SCH_MODE_10
    REGISTER_TILING_DEFAULT(GroupNormAffineLadderStaticRawTilingData);
    GET_TILING_DATA_WITH_STRUCT(GroupNormAffineLadderStaticRawTilingData, tilingData, tiling);
#elif TILING_KEY_VAR == GROUPNORMAFFINELADDER_TPL_SCH_MODE_11
    REGISTER_TILING_DEFAULT(GroupNormAffineLadderStaticPairTilingData);
    GET_TILING_DATA_WITH_STRUCT(GroupNormAffineLadderStaticPairTilingData, tilingData, tiling);
#else
    REGISTER_TILING_DEFAULT(GroupNormAffineLadderTilingData);
    GET_TILING_DATA_WITH_STRUCT(GroupNormAffineLadderTilingData, tilingData, tiling);
#endif
#if TILING_KEY_VAR == GROUPNORMAFFINELADDER_TPL_SCH_MODE_2
    if constexpr (schMode == GROUPNORMAFFINELADDER_TPL_SCH_MODE_2) {
        AscendC::InitSocState();
        NsGroupNormAffineLadder::TinyStaticGroupNormAffineLadder<DTYPE_X> op;
        op.Init(x, gamma, beta, y, &tilingData);
        op.Process();
    }
#elif TILING_KEY_VAR == GROUPNORMAFFINELADDER_TPL_SCH_MODE_7 || TILING_KEY_VAR == GROUPNORMAFFINELADDER_TPL_SCH_MODE_8
    if constexpr (schMode == GROUPNORMAFFINELADDER_TPL_SCH_MODE_7 || schMode == GROUPNORMAFFINELADDER_TPL_SCH_MODE_8) {
        AscendC::InitSocState();
        NsGroupNormAffineLadder::StaticResidentGroupNormAffineLadder<DTYPE_X,
                                                                     schMode == GROUPNORMAFFINELADDER_TPL_SCH_MODE_8>
            op;
        op.Init(x, gamma, beta, y, &tilingData);
        op.Process();
    }
#else
#if GROUPNORMAFFINELADDER_TPL_IS_STATIC_STORAGE_MODE
    AscendC::InitSocState();
#endif
    NsGroupNormAffineLadder::GroupNormAffineLadder<DTYPE_X> op;
    op.Init(x, gamma, beta, y, &tilingData);
#if GROUPNORMAFFINELADDER_TPL_IS_BOUND_MODE
    if constexpr (schMode == GROUPNORMAFFINELADDER_TPL_SCH_MODE_1 || schMode == GROUPNORMAFFINELADDER_TPL_SCH_MODE_4 ||
                  schMode == GROUPNORMAFFINELADDER_TPL_SCH_MODE_5 || schMode == GROUPNORMAFFINELADDER_TPL_SCH_MODE_6 ||
                  schMode == GROUPNORMAFFINELADDER_TPL_SCH_MODE_12) {
        op.ProcessLowAFirstTile();
#if TILING_KEY_VAR == GROUPNORMAFFINELADDER_TPL_SCH_MODE_12
        op.FinishStatic();
#endif
        return;
    }
#endif
#if GROUPNORMAFFINELADDER_TPL_IS_TWOBYTE_STREAM_MODE
    if constexpr (schMode == GROUPNORMAFFINELADDER_TPL_SCH_MODE_3 || schMode == GROUPNORMAFFINELADDER_TPL_SCH_MODE_9 ||
                  schMode == GROUPNORMAFFINELADDER_TPL_SCH_MODE_10) {
        op.ProcessTwoByteShiftedMoments();
#if GROUPNORMAFFINELADDER_TPL_IS_STATIC_STREAM_MODE
        op.FinishStatic();
#endif
        return;
    }
#endif
    op.Process();
#if GROUPNORMAFFINELADDER_TPL_IS_STATIC_STORAGE_MODE
    op.FinishStatic();
#endif
#endif
}
