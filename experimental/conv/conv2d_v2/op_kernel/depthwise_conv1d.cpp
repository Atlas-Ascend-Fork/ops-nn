/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "arch35/depthwise_conv1d_arch35.h"

extern "C" __global__ __aicore__ void depthwise_conv1d(GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR y,
                                                       GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(t, tiling);
    using namespace DepthwiseConv1dArch35;
    using T = DTYPE_X;
    if (TILING_KEY_IS(101)) {
        asc_vf_call<PairRows<T>>(dim3(128), (__gm__ T*)x, (__gm__ T*)weight, (__gm__ T*)bias, (__gm__ T*)y,
                                 static_cast<uint32_t>(t.batches * t.channels), static_cast<uint32_t>(t.channels),
                                 static_cast<uint32_t>(t.length), static_cast<uint32_t>(t.hasBias),
                                 static_cast<uint32_t>(t.hf32), static_cast<uint32_t>(AscendC::GetBlockIdx()),
                                 static_cast<uint32_t>(AscendC::GetBlockNum()));
    } else if (TILING_KEY_IS(102)) {
        AscendC::TPipe pipe;
        Rows<T> op;
        op.Run(pipe, x, weight, bias, y, t);
    } else if (TILING_KEY_IS(104)) {
        RunShort(x, weight, bias, y, t.hasBias);
    } else if (TILING_KEY_IS(103)) {
        AscendC::TPipe pipe;
        ChannelStream op;
        op.Run(pipe, x, weight, bias, y, t);
    }
}
#endif
