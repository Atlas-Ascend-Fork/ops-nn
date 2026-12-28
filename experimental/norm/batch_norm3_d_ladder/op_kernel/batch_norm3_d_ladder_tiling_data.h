/**
 * Copyright (c) 2026 Chenxiupang and dhltat.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file batch_norm3_d_ladder_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _BATCHNORM3DLADDER_TILING_DATA_H_
#define _BATCHNORM3DLADDER_TILING_DATA_H_

#include <cstdint>

struct BatchNorm3DLadderTilingData {
    // N, C and D*H*W fit uint32_t under the validated public shape bounds.
    // Keep the hot fields in the first 32B of the tiling buffer.
    uint32_t batch = 0;
    uint32_t channels = 0;
    uint32_t spatial = 0;
    uint32_t blockDim = 0;
    float epsilon = 0.0F;
    float invReductionElements = 0.0F;
    uint64_t totalElements = 0;
    uint64_t reductionElements = 0;
    uint32_t tileElements = 0;
    uint32_t scheduleMode = 0;
};
#endif
