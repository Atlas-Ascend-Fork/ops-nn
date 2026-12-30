/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#ifndef __CCE_AICORE__
#include <cstdint>
#endif

// Seven residual tiles span two row groups. All other stripe counts
// describe disjoint column intervals spanning the full matrix height.
constexpr uint32_t FAST_BATCH_ROW_TILES = 7;

// Keep the launch descriptor within one cache line. Counts and widths are
// resolved on the host, including the boundary between whole and split tasks.
struct BatchMatMulFastTilingData {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t pitchA;
    uint32_t whole;
    uint32_t tasks;
    // Unsplit matrices can be 512 columns wide. K and grid steps fit in a byte.
    uint16_t width;
    uint8_t panelK;
    uint8_t stripeK;
    uint8_t stripes;
    uint8_t gridSize;
    uint8_t bypassL2; // Inputs only.
    uint8_t reserved;
};

static_assert(sizeof(BatchMatMulFastTilingData) == 32, "Unexpected fast tiling layout");
