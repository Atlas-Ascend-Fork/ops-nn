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

#pragma pack(push, 8)
struct alignas(8) GemmSymmTilingData {
    uint32_t usedCoreNum{1};
    uint32_t m{0};
    uint32_t k{0}; // reduction axis == a's symmetric axis
    uint32_t n{0}; // dense output column count
    uint32_t batch{1};
    uint32_t baseM{0}; // square A edge (== mL1 == kL1)
    uint32_t baseN{0}; // dense output N chunk (ASW baseN)
    uint32_t baseK{0}; // L0 K step (thin, <= block; inner kL0 split)
    float alpha{1.0F};
    float beta{1.0F};
    // Max diagonal images per mix core, computed on host and passed via params so
    // the kernel does not recompute the core-slot stride.
    uint32_t pairsPerCore{1};
    uint8_t isHf32{0}; // fp32 inplace runs the HF32 cube mode
};
#pragma pack(pop)
