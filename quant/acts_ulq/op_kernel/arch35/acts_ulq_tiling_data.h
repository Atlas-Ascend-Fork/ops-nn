/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef __ACTS_ULQ_TILING_DATA_H__
#define __ACTS_ULQ_TILING_DATA_H__

#include <cstdint>

// Elewise 线性切分：
// x 视为扁平连续元素序列（输入/输出 Tensor 仅支持连续 Tensor）；
// clamp_min/clamp_max 为 GM 标量张量，kernel 每 tile 从 GM 读取（不进 TilingData）。
struct ActsULQTilingData {
    uint32_t totalElements; // x 扁平总元素数；0 = 空 Tensor（tile 数 0，kernel 短路）
    uint32_t tileLength;    // 主 tile 元素数，128 对齐；取值域 [1, ubTileCapacity]
    uint32_t tileTail;      // 尾 tile 元素数（可非 128 对齐；0 = 无尾块）
    uint32_t tileCount;     // 总 tile 数 = CeilDiv(totalElements, tileLength)
    uint32_t tilesPerCore;  // 每核主 tile 数 = tileCount / usedCoreNum
    uint32_t coresTail;     // 尾核数（多处理 1 个 tile）
    uint32_t usedCoreNum;   // 实际使用 AIV 核数（运行时查询，无硬编码）
    uint32_t fixedMin;      // attr fixed_min 下沉（0/1）
    uint32_t numBits;       // attr num_bits 下沉（恒 8；观测字段：UT 断言承载，kernel 不消费；
                            // 属性值域校验由 tiling 侧直读 attr 承担）
};

#endif // __ACTS_ULQ_TILING_DATA_H__
