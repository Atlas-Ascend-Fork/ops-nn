/**
 * Copyright (c) 2026 sohnkee and dhltat.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file celu_fp32_ladder_tiling_data.h
 * \brief CeluFp32Ladder tiling data.
 */

#ifndef _CELUFP32LADDER_TILING_DATA_H_
#define _CELUFP32LADDER_TILING_DATA_H_

#include <cstdint>

constexpr int32_t CELUFP32LADDER_RESERVED_PIPELINE_FLAG = 1;
constexpr int32_t CELUFP32LADDER_RESERVED_BALANCED_TILE_FLAG = 2;

struct CeluFp32LadderTilingData {
    int64_t totalNum = 0;
    int64_t blockFactor = 0;
    int64_t ubFactor = 0;
    float alpha = 1.0f;
    int32_t reserved = 0;
    int64_t blockDim = 0;
    int64_t baseTileNum = 0;
    int64_t extraTileNum = 0;
};

#endif
