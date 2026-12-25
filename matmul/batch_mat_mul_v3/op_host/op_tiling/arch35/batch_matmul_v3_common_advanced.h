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
 * \file batch_matmul_v3_common_advanced.h
 * \brief
 */
#pragma once
#include "matmul/common/op_host/math_util_nn.h"

#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_common_advanced.h"

namespace optiling {
namespace batch_matmul_v3_advanced {

constexpr uint64_t BIAS_ZERO_DIM = 0;
constexpr uint64_t FINAL_SHAPE_DIM = 1;
constexpr uint64_t NO_BATCH_SHAPE_DIM = 2;
constexpr uint64_t ONE_BATCH_SHAPE_DIM = 3;
constexpr uint64_t TWO_BATCH_SHAPE_DIM = 4;
constexpr uint64_t THREE_BATCH_SHAPE_DIM = 5;
constexpr uint64_t FOUR_BATCH_SHAPE_DIM = 6;
constexpr uint64_t FIVE_BATCH_SHAPE_DIM = 7;
constexpr uint64_t SIX_BATCH_SHAPE_DIM = 8;
constexpr uint64_t ND_NZ_DIM_DIFF = 2;
constexpr uint64_t BATCH_DIM_MAX = 6;
// 六轴 batch 累乘守卫使用的最大 batch 轴数（来源：8 维输入 = 2 个矩阵轴 + 6 个 batch 轴）
constexpr uint64_t MAX_BATCH_AXES = 6UL;
constexpr uint64_t BATCH_DIM_MAX_BMM_V3 = 8;
constexpr uint64_t NUM_EIGHT = 8UL;
constexpr uint64_t MAX_BIAS_DIM = 3UL;

constexpr double MIN_RESIDENT_BATCH_BALANCE = 0.8;

// Same average/max-work metric used by IterBatch. Resident scheduling assigns
// whole independent batches; unlike IterBatch it has no iterBatchL1 grouping.
inline double GetResidentBatchBalance(uint64_t batch, uint64_t cores)
{
    if (batch == 0 || cores == 0) {
        return 0.0;
    }
    // 整 batch 分配下最忙核的任务数，用作均衡度分母。
    const uint64_t maxBatchesPerCore = ops::CeilDiv(batch, cores);
    return (static_cast<double>(batch) / static_cast<double>(cores)) / static_cast<double>(maxBatchesPerCore);
}
} // namespace batch_matmul_v3_advanced
} // namespace optiling
