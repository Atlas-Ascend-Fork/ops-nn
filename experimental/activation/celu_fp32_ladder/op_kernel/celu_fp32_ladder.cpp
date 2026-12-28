/**
 * Copyright (c) 2026 sohnkee and dhltat.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file celu_fp32_ladder.cpp
 * \brief CeluFp32Ladder 算子 kernel 入口
 */

#include "celu_fp32_ladder.h"

template <uint32_t schMode>
__global__ __aicore__ void celu_fp32_ladder(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(CeluFp32LadderTilingData);
    GET_TILING_DATA_WITH_STRUCT(CeluFp32LadderTilingData, data, tiling);
    if constexpr (schMode == CELUFP32LADDER_TPL_SINGLE_BUFFER) {
        NsCeluFp32Ladder::CeluFp32Ladder<float, NsCeluFp32Ladder::SINGLE_BUFFER_NUM, false, true, 1> implementation;
        implementation.Init(x, y, &data);
        implementation.Process();
    } else if constexpr (schMode == CELUFP32LADDER_TPL_DOUBLE_BUFFER) {
        NsCeluFp32Ladder::CeluFp32Ladder<float, NsCeluFp32Ladder::DOUBLE_BUFFER_NUM, false, true,
                                         NsCeluFp32Ladder::PIPELINE_DOUBLE_TQUE_DEPTH>
            implementation;
        implementation.Init(x, y, &data);
        implementation.Process();
    }
}
