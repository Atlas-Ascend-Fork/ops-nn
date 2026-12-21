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
 * \file foreach_log1p.cpp
 * \brief
 */

#include "kernel_operator.h"

// op kernel building at build_out directory, it's not fully aligned with source code structure
// current op_kernel folder is absent in build_out directory, so the relative path to common has just one layer
#include "../foreach_utils/foreach_triangle.h"

using namespace AscendC;
using namespace Common::OpKernel;

// 精度口径与原实现保持一致：Adds(+1) 与 Log 都在 P（输入 / bf16 的 fp32 中间）dtype 上做。
// 仅修掉原实现的两个问题：
//   1) dst/src 别名（ForeachImplictOutput 传同一块 UB）→ TensorReuseLoopCheck abort；
//   2) Log 用 2 参重载导致 count 退化为 src.GetSize()。
template <typename T>
__aicore__ void Log1pAdapter(const LocalTensor<T>& dstLocal, const LocalTensor<T>& srcLocal, const uint32_t uValue)
{
    Adds(srcLocal, srcLocal, T(1), uValue);
    PipeBarrier<PIPE_V>();
    Log<T>(dstLocal, srcLocal, uValue);
}

extern "C" __global__ __aicore__ void foreach_log1p(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);

    // foreach(vector) not need workspace
    GM_ADDR userWS = nullptr;

    if (TILING_KEY_IS(1)) {
        ForeachTriangle<half, half, Log1pAdapter<half>, 1, 2> op;
        op.Init(x, y, userWS, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(2)) {
        ForeachTriangle<float, float, Log1pAdapter<float>, 1, 2> op;
        op.Init(x, y, userWS, &tilingData);
        op.Process();
#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
    } else if (TILING_KEY_IS(4)) {
        // 框架 InnerComputer<bfloat16_t, float, …>：Cast→fp32 → op → Cast 回（与原实现同口径）
        ForeachTriangle<bfloat16_t, float, Log1pAdapter<float>, 1, 2> op;
        op.Init(x, y, userWS, &tilingData);
        op.Process();
#endif
    }
}
