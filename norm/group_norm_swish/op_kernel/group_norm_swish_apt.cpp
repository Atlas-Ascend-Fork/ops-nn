/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file group_norm_swish_apt.cpp
 * \brief
 */

#include "arch35/group_norm_swish_hw1.h"
#include "arch35/group_norm_swish_small.h"
#include "arch35/group_norm_swish_norm.h"
#include "arch35/group_norm_swish_large.h"

using namespace GroupNormSwish;

extern "C" __global__ __aicore__ void group_norm_swish(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean,
                                                       GM_ADDR rstd, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;

    if (TILING_KEY_IS(111)) {
        GroupNormSwish::GroupNormSwishHW1<DTYPE_X, DTYPE_X> op;
        op.Init(x, gamma, beta, y, mean, rstd, &tilingData, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(112)) {
        GroupNormSwish::GroupNormSwishSmall<DTYPE_X, DTYPE_X> op;
        op.Init(x, gamma, beta, y, mean, rstd, &tilingData, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(113)) {
        GroupNormSwish::GroupNormSwishNorm<DTYPE_X, DTYPE_X> op;
        op.Init(x, gamma, beta, y, mean, rstd, &tilingData, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(114)) {
        GroupNormSwish::GroupNormSwishLarge<DTYPE_X, DTYPE_X> op;
        op.Init(x, gamma, beta, y, mean, rstd, &tilingData, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(121)) {
        GroupNormSwish::GroupNormSwishHW1<DTYPE_X, float> op;
        op.Init(x, gamma, beta, y, mean, rstd, &tilingData, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(122)) {
        GroupNormSwish::GroupNormSwishSmall<DTYPE_X, float> op;
        op.Init(x, gamma, beta, y, mean, rstd, &tilingData, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(123)) {
        GroupNormSwish::GroupNormSwishNorm<DTYPE_X, float> op;
        op.Init(x, gamma, beta, y, mean, rstd, &tilingData, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(124)) {
        GroupNormSwish::GroupNormSwishLarge<DTYPE_X, float> op;
        op.Init(x, gamma, beta, y, mean, rstd, &tilingData, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(211)) {
        GroupNormSwish::GroupNormSwishHW1<float, float> op;
        op.Init(x, gamma, beta, y, mean, rstd, &tilingData, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(212)) {
        GroupNormSwish::GroupNormSwishSmall<float, float> op;
        op.Init(x, gamma, beta, y, mean, rstd, &tilingData, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(213)) {
        GroupNormSwish::GroupNormSwishNorm<float, float> op;
        op.Init(x, gamma, beta, y, mean, rstd, &tilingData, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(214)) {
        GroupNormSwish::GroupNormSwishLarge<float, float> op;
        op.Init(x, gamma, beta, y, mean, rstd, &tilingData, &pipe);
        op.Process();
    }
}
