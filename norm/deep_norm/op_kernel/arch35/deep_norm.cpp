/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file deep_norm_apt.cpp
 * \brief DeepNorm kernel entry (arch35 / Ascend950/Ascend960).
 *
 * The framework defines DTYPE_X for the x/gx/beta/gamma/y dtype and compiles one
 * binary per dtype variant; the kernel is templated on that macro.
 */

#include "deep_norm.h"
#include "deep_norm_partial_load.h"
#include "deep_norm_short_rows.h"
#include "deep_norm_split_row.h"
#include "deep_norm_tiling_key.h"

using namespace AscendC;

template <int32_t COMPUTE_MODE>
__global__ __aicore__ void deep_norm(GM_ADDR x, GM_ADDR gx, GM_ADDR beta, GM_ADDR gamma, GM_ADDR mean, GM_ADDR rstd,
                                     GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    // 任务类型由 ASCENDC_TPL_KERNEL_TYPE_SEL（deep_norm_tiling_key.h）按 COMPUTE_MODE 编译期决定：
    // 4 个非 split 模式为 AIV_ONLY，MODE_SPLIT_ROW 为 MIX_AIV_1_0（跨核拆行 + 二次归约）。
    REGISTER_TILING_DEFAULT(DeepNormTilingData);
    GET_TILING_DATA_WITH_STRUCT(DeepNormTilingData, tilingDataIn, tiling);
    const DeepNormTilingData* __restrict tilingData = &tilingDataIn;

    if constexpr (COMPUTE_MODE == DEEP_NORM_MODE_FULL_LOAD) {
        NsDeepNorm::DeepNorm<DTYPE_X, COMPUTE_MODE> op;
        op.Init(x, gx, beta, gamma, mean, rstd, y, tilingData);
        op.Process();
    } else if constexpr (COMPUTE_MODE == DEEP_NORM_MODE_PARTIAL_LOAD) {
        NsDeepNorm::DeepNormPartialLoad<DTYPE_X> op;
        op.Init(x, gx, beta, gamma, mean, rstd, y, tilingData);
        op.Process();
    } else if constexpr (COMPUTE_MODE == DEEP_NORM_MODE_REDUCE_EMPTY) {
        NsDeepNorm::DeepNormReduceEmpty op;
        op.Init(mean, rstd, tilingData);
        op.Process();
    } else if constexpr (COMPUTE_MODE == DEEP_NORM_MODE_SHORT_ROWS) {
        NsDeepNorm::DeepNormShortRows<DTYPE_X> op;
        op.Init(x, gx, beta, gamma, mean, rstd, y, tilingData);
        op.Process();
    } else if constexpr (COMPUTE_MODE == DEEP_NORM_MODE_SPLIT_ROW) {
        // 跨核拆行 + 二次归约：SEL 条目已声明 MIX_AIV_1_0，此处为 SEL 未覆盖时的兜底。
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
        NsDeepNorm::DeepNormSplitRow<DTYPE_X> op;
        op.Init(x, gx, beta, gamma, mean, rstd, y, GetUserWorkspace(workspace), tilingData);
        op.Process();
    }
}
