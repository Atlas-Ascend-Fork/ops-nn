/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file max_pool_grad_with_argmax_v3_simt.h
 * \brief max_pool_grad_with_argmax_v3 implied by simt
 */

#ifndef MAX_POOL_GRAD_WITH_ARGMAX_V3_SIMT_COMMON_H
#define MAX_POOL_GRAD_WITH_ARGMAX_V3_SIMT_COMMON_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

#include "simt_api/asc_simt.h"
#ifdef __CCE_KT_TEST__
#define LAUNCH_BOUND(threads)
#endif

using namespace AscendC;

namespace SimtProc {
constexpr static uint32_t THREAD_DIM = 1024;

template <typename FORMAT_TYPE, typename DIV_T>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline static FORMAT_TYPE PStart(
    FORMAT_TYPE size, FORMAT_TYPE pad, FORMAT_TYPE kernel, FORMAT_TYPE dilation, DIV_T magicStride, DIV_T shiftStride)
{
    const int64_t sizeWithPad = static_cast<int64_t>(size) + pad;
    const int64_t kernelSpan = static_cast<int64_t>(kernel - 1) * dilation + 1;
    if (sizeWithPad < kernelSpan) {
        return 0;
    } else {
        FORMAT_TYPE phStart = static_cast<FORMAT_TYPE>(sizeWithPad - kernelSpan);
        phStart = Simt::UintDiv<DIV_T>(phStart, magicStride, shiftStride);
        phStart += 1;
        return phStart;
    }
}

template <typename FORMAT_TYPE, typename DIV_T>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline static FORMAT_TYPE PEnd(
    FORMAT_TYPE size, FORMAT_TYPE pad, FORMAT_TYPE poolSize, DIV_T magicStride, DIV_T shiftStride)
{
    const int64_t sizeWithPad = static_cast<int64_t>(size) + pad;
    FORMAT_TYPE pEnd = static_cast<FORMAT_TYPE>(
        Simt::UintDiv<DIV_T>(static_cast<DIV_T>(sizeWithPad), magicStride, shiftStride));
    pEnd += 1;
    return pEnd > poolSize ? poolSize : pEnd;
}
} // namespace SimtProc

#endif // MAX_POOL_GRAD_WITH_ARGMAX_V3_SIMT_COMMON_H
