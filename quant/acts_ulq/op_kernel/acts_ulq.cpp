/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// ActsULQ kernel 入口
// 原型编译：OpDef 并行数组 4 形态驱动 codegen 各产一份二进制；
// DTYPE_X = 本实例输入 0 类型宏；mask 形态由 DTYPE_CLAMP_MIN_MASK 决定（BOOL/浮点）。
#include "kernel_operator.h"
#include "arch35/acts_ulq_tiling_data.h"
#include "arch35/acts_ulq.h"

__global__ __aicore__ void acts_ulq(GM_ADDR x, GM_ADDR clamp_min, GM_ADDR clamp_max, GM_ADDR y, GM_ADDR clamp_min_mask,
                                    GM_ADDR clamp_max_mask, GM_ADDR x_clamped_loss, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_NONE_TILING; // 对齐存量实现入口形式（tiling 结构体直传）
    GET_TILING_DATA_WITH_STRUCT(ActsULQTilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (tilingData.totalElements == 0) {
        return;
    }
    // mask 形态编译期推导（opc 逐 IO 注入 -DDTYPE_<名>=<C++类型>：BOOL 组合时 DTYPE_CLAMP_MIN_MASK=bool）
    constexpr bool kMaskIsBool = std::is_same_v<DTYPE_CLAMP_MIN_MASK, bool>;
    ActsULQ::ActsULQKernel<DTYPE_X, kMaskIsBool> op;
    op.Init(x, clamp_min, clamp_max, y, clamp_min_mask, clamp_max_mask, x_clamped_loss, &tilingData);
    op.Process();
}
