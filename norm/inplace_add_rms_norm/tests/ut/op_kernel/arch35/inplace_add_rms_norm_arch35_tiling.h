/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INPLACE_ADD_RMS_NORM_ARCH35_TILING_H_
#define INPLACE_ADD_RMS_NORM_ARCH35_TILING_H_

#include "kernel_tiling/kernel_tiling.h"

#define DT_BF16 bfloat16_t
#define ORIG_DTYPE_START DT_BF16
#define __CCE_UT_TEST__
#define DTYPE_X1 half

#pragma pack(1)

// 结构体字段顺序与 op_host/add_rms_norm_tiling.h 中的 TILING_DATA_DEF 保持一致。
struct AddRMSNormRegbaseRFullLoadTilingData {
    uint64_t numRow = 0;
    uint64_t numCol = 0;
    uint64_t numColAlign = 0;
    uint64_t blockFactor = 0;
    uint64_t rowFactor = 0;
    uint64_t binAddQuotient = 0;
    float epsilon = 0;
    float avgFactor = 0;
};

struct AddRMSNormRegbaseSplitARTilingData {
    uint64_t numRow = 0;
    uint64_t numCol = 0;
    uint64_t rBlockFactor = 0;
    uint64_t rBlockNum = 0;
    uint64_t tailR = 0;
    uint64_t binAddQuotient = 0;
    float epsilon = 0;
    float avgFactor = 0;
    uint64_t ubFactor = 0;
    uint64_t blockTailBinAddQuotient = 0;
    uint64_t tailBinAddQuotient = 0;
    uint64_t basicBlockLoop = 0;
    uint64_t mainFoldCount = 0;
    uint64_t tailBasicBlockLoop = 0;
    uint64_t tailMainFoldCount = 0;
    uint64_t numRowAlign = 0;
};

struct AddRMSNormRegbaseTransTilingData {
    uint64_t numRow = 0;
    uint64_t numCol = 0;
    uint64_t rAligned = 0;
    uint64_t rTileBase = 0;
    uint64_t totalTiles = 0;
    uint64_t tilesPerCore = 0;
    uint64_t tileALen = 0;
    uint64_t tileATail = 0;
    float epsilon = 0;
    float avgFactor = 0;
};

struct AddRMSNormRegbaseReduceEmptyTilingData {
    uint64_t numRow = 0;
    uint64_t usedCoreNum = 0;
    uint64_t rowsPerCore = 0;
    uint64_t rowsPerTailCore = 0;
    uint64_t tailCoreStartIndex = 0;
    uint64_t rowsPerLoop = 0;
};

struct AddRMSNormRegbaseTilingData {
    uint32_t numRow = 0;
    uint32_t numCol = 0;
    uint32_t numColAlign = 0;
    uint32_t blockFactor = 0;
    uint32_t rowFactor = 0;
    uint32_t ubFactor = 0;
    float epsilon = 0;
    float avgFactor = 0;
    uint32_t ubLoop = 0;
    uint32_t colBuferLength = 0;
    uint32_t multiNNum = 0;
    uint32_t isNddma = 0;
};

#pragma pack()

#define INPLACE_UT_DEFINE_INIT_TILING_DATA(tilingStruct)                 \
    inline void InitTilingData(uint8_t* tiling, tilingStruct* constData) \
    {                                                                    \
        memcpy(constData, tiling, sizeof(tilingStruct));                 \
    }

INPLACE_UT_DEFINE_INIT_TILING_DATA(AddRMSNormRegbaseRFullLoadTilingData)
INPLACE_UT_DEFINE_INIT_TILING_DATA(AddRMSNormRegbaseSplitARTilingData)
INPLACE_UT_DEFINE_INIT_TILING_DATA(AddRMSNormRegbaseTransTilingData)
INPLACE_UT_DEFINE_INIT_TILING_DATA(AddRMSNormRegbaseReduceEmptyTilingData)
INPLACE_UT_DEFINE_INIT_TILING_DATA(AddRMSNormRegbaseTilingData)

#define GET_TILING_DATA_WITH_STRUCT(tilingStruct, tilingData, tilingArg) \
    tilingStruct tilingData;                                             \
    InitTilingData(tilingArg, &tilingData)

#endif // INPLACE_ADD_RMS_NORM_ARCH35_TILING_H_
