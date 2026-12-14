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
 * \file flat_quant_arch51.cpp
 * \brief
 */

#include "flat_quant_arch51.h"
#include "flat_quant_decode.h"

extern "C" __global__ __aicore__ void flat_quant(GM_ADDR x, GM_ADDR kronecker_p1, GM_ADDR kronecker_p2,
                                                 GM_ADDR group_list, GM_ADDR out, GM_ADDR quant_scale,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA_WITH_STRUCT(FlatQuantArch51TilingData, tilingData, tiling);
    if (TILING_KEY_IS(7)) {
        FlatQuantNS::FlatQuant op;
        op.Init(x, kronecker_p1, kronecker_p2, out, quant_scale, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(8)) {
        FlatQuantNS::FlatQuantDecode op;
        op.Init(x, kronecker_p1, kronecker_p2, out, quant_scale, &tilingData);
        op.Process();
    }
}
