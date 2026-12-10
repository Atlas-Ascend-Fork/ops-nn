/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_batch_norm_v3.h
 * \brief
 */

#ifndef BATCH_NORM_V3_TILING_H_
#define BATCH_NORM_V3_TILING_H_

#include "kernel_tiling/kernel_tiling.h"

#define DT_BF16 bfloat16_t
#define ORIG_DTYPE_START DT_BF16
#define __CCE_UT_TEST__
#define DTYPE_X float
#define DTYPE_WEIGHT float

#pragma pack(1)

struct BatchNormV3WelfordTilingData {
    int64_t patternR1 = 0;
    int64_t patternR0 = 0;
    int64_t patternA = 0;
    int64_t blockFactor = 0;
    int64_t tailCoreBlockFactor = 0;
    int64_t aUbFactor = 0;
    int64_t aUbLoop = 0;
    int64_t aUbTail = 0;
    int64_t tailCoreAUbLoop = 0;
    int64_t tailCoreAUbTail = 0;
    int64_t r0UbFactor = 0;
    int64_t r0UbLoop = 0;
    int64_t r0UbTail = 0;
    int64_t procNR0 = 0;
    int64_t nR0Loop = 0;
    int64_t lastLoopNR0 = 0;
    int64_t patternR0Align = 0;
    int64_t dichotomizeAddDiffSize = 0;
    float epsilon = 0;
    float momentum = 0;
    float momentumReverse = 0;
    float batchVarScale = 0;
};

struct BatchNormV3FullReduceTilingData {
    int64_t patternR1 = 0;
    int64_t patternR0 = 0;
    int64_t patternA = 0;
    int64_t patternR0Align = 0;
    int64_t blockFactor = 0;
    int64_t tailCoreBlockFactor = 0;
    int64_t aUbFactor = 0;
    int64_t aUbLoop = 0;
    int64_t aUbTail = 0;
    int64_t tailCoreAUbLoop = 0;
    int64_t tailCoreAUbTail = 0;
    int64_t aUbSize = 0;
    int64_t rUbSize = 0;
    int64_t dichotomizeAddDiffSize = 0;
    float epsilon = 0;
    float coefficient0 = 0;
    float coefficient1 = 0;
    float momentum = 0;
    float momentumReverse = 0;
    float batchVarScale = 0;
};

#pragma pack()

#ifdef __NPU_TILING__
inline[aicore] void InitTilingData(const __gm__ uint8_t* tiling, BatchNormV3WelfordTilingData* const_data)
{
    const __gm__ uint32_t* src = (const __gm__ uint32_t*)tiling;
    uint32_t* dst = (uint32_t*)const_data;
    for (auto i = 0; i < sizeof(BatchNormV3WelfordTilingData) / 4; i++) {
        *(dst + i) = *(src + i);
    }
}
#else
inline void InitTilingData(uint8_t* tiling, BatchNormV3WelfordTilingData* const_data)
{
    memcpy(const_data, tiling, sizeof(BatchNormV3WelfordTilingData));
}
#endif

#ifdef __NPU_TILING__
inline[aicore] void InitTilingData(const __gm__ uint8_t* tiling, BatchNormV3FullReduceTilingData* const_data)
{
    const __gm__ uint32_t* src = (const __gm__ uint32_t*)tiling;
    uint32_t* dst = (uint32_t*)const_data;
    for (auto i = 0; i < sizeof(BatchNormV3FullReduceTilingData) / 4; i++) {
        *(dst + i) = *(src + i);
    }
}
#else
inline void InitTilingData(uint8_t* tiling, BatchNormV3FullReduceTilingData* const_data)
{
    memcpy(const_data, tiling, sizeof(BatchNormV3FullReduceTilingData));
}
#endif

#define GET_TILING_DATA_WITH_STRUCT(tiling_struct, tiling_data, tiling_arg) \
    tiling_struct tiling_data;                                              \
    InitTilingData(tiling_arg, &tiling_data)

#pragma pack(1)

// ===== arch35 apt.cpp（RegBase 各模板）tiling struct 的 UT 镜像，由 op_host/batch_norm_v3_tiling.h 提取 =====

struct BatchNormV3FullReduceRegbaseTilingData {
    int64_t r1 = 0;
    int64_t r0 = 0;
    int64_t a = 0;
    int64_t aFactor = 0;
    int64_t aBlockFactor = 0;
    int64_t blockNum = 0;
    int64_t r1r0LoopCount = 0;
    int64_t binaryAddQuotient = 0;
    int64_t binaryAddK = 0;
    int64_t binaryAddLastNum = 0;
    int64_t powerOfTwoForR = 0;
    float epsilon = 0;
    float momentum = 0;
};

#ifdef __NPU_TILING__
inline[aicore] void InitTilingData(const __gm__ uint8_t* tiling, BatchNormV3FullReduceRegbaseTilingData* const_data)
{
    const __gm__ uint32_t* src = (const __gm__ uint32_t*)tiling;
    uint32_t* dst = (uint32_t*)const_data;
    for (auto i = 0; i < sizeof(BatchNormV3FullReduceRegbaseTilingData) / 4; i++) {
        *(dst + i) = *(src + i);
    }
}
#else
inline void InitTilingData(uint8_t* tiling, BatchNormV3FullReduceRegbaseTilingData* const_data)
{
    memcpy(const_data, tiling, sizeof(BatchNormV3FullReduceRegbaseTilingData));
}
#endif

struct BatchNormV3WelfordRegbaseTilingData {
    int64_t r1 = 0;
    int64_t r0 = 0;
    int64_t a0 = 0;
    int64_t loopR1outer = 0;
    int64_t r1Factor = 0;
    int64_t loopR0outer = 0;
    int64_t r0Factor = 0;
    int64_t realCoreNum = 0;
    int64_t numLastCore = 0;
    int64_t aBlockFactor = 0;
    int64_t aGatherLimit = 0;
    int64_t parallelN = 0;
    int64_t processSize = 0;
    int64_t ubSize = 0;
    int64_t elemNum = 0;
    int64_t vlLenFp32 = 0;
    int64_t cutR1OrR0 = 0;
    int64_t binaryAddK = 0;
    int64_t binaryAddLastNum = 0;
    int64_t binaryAddQuotient = 0;
    float epsilon = 0;
    float momentum = 0;
};

#ifdef __NPU_TILING__
inline[aicore] void InitTilingData(const __gm__ uint8_t* tiling, BatchNormV3WelfordRegbaseTilingData* const_data)
{
    const __gm__ uint32_t* src = (const __gm__ uint32_t*)tiling;
    uint32_t* dst = (uint32_t*)const_data;
    for (auto i = 0; i < sizeof(BatchNormV3WelfordRegbaseTilingData) / 4; i++) {
        *(dst + i) = *(src + i);
    }
}
#else
inline void InitTilingData(uint8_t* tiling, BatchNormV3WelfordRegbaseTilingData* const_data)
{
    memcpy(const_data, tiling, sizeof(BatchNormV3WelfordRegbaseTilingData));
}
#endif

struct BatchNormV3RAFullReduceTilingData {
    int64_t r1 = 0;
    int64_t a = 0;
    int64_t aFactor = 0;
    int64_t aBlockFactor = 0;
    int64_t blockNum = 0;
    int64_t binaryAddQuotient = 0;
    int64_t binaryAddK = 0;
    int64_t binaryAddLast = 0;
    int64_t powerOfTwoForR = 0;
    float epsilon = 0;
    float momentum = 0;
};

#ifdef __NPU_TILING__
inline[aicore] void InitTilingData(const __gm__ uint8_t* tiling, BatchNormV3RAFullReduceTilingData* const_data)
{
    const __gm__ uint32_t* src = (const __gm__ uint32_t*)tiling;
    uint32_t* dst = (uint32_t*)const_data;
    for (auto i = 0; i < sizeof(BatchNormV3RAFullReduceTilingData) / 4; i++) {
        *(dst + i) = *(src + i);
    }
}
#else
inline void InitTilingData(uint8_t* tiling, BatchNormV3RAFullReduceTilingData* const_data)
{
    memcpy(const_data, tiling, sizeof(BatchNormV3RAFullReduceTilingData));
}
#endif

struct BatchNormV3RAWelfordTilingData {
    int64_t r = 0;
    int64_t rFactor = 0;
    int64_t a = 0;
    int64_t aFactor = 0;
    int64_t aBlockFactor = 0;
    int64_t blockNum = 0;
    int64_t binaryAddQuotient = 0;
    int64_t binaryAddK = 0;
    int64_t binaryAddLast = 0;
    int64_t powerOfTwoForR = 0;
    float epsilon = 0;
    float momentum = 0;
};

#ifdef __NPU_TILING__
inline[aicore] void InitTilingData(const __gm__ uint8_t* tiling, BatchNormV3RAWelfordTilingData* const_data)
{
    const __gm__ uint32_t* src = (const __gm__ uint32_t*)tiling;
    uint32_t* dst = (uint32_t*)const_data;
    for (auto i = 0; i < sizeof(BatchNormV3RAWelfordTilingData) / 4; i++) {
        *(dst + i) = *(src + i);
    }
}
#else
inline void InitTilingData(uint8_t* tiling, BatchNormV3RAWelfordTilingData* const_data)
{
    memcpy(const_data, tiling, sizeof(BatchNormV3RAWelfordTilingData));
}
#endif

struct BatchNormV3InferLastChannelTilingData {
    int64_t totalTiles = 0;
    int64_t tilesPerCore = 0;
    int64_t usedCoreNums = 0;
    int64_t totalALen = 0;
    int64_t aOuter = 0;
    int64_t bOuter = 0;
    int64_t tileBlockALen = 0;
    int64_t tileBlockATail = 0;
    int64_t tileBlockAPaddingNum = 0;
    int64_t tileBlockBLen = 0;
    int64_t tileBlockBTail = 0;
    float epsilon = 0;
};

#ifdef __NPU_TILING__
inline[aicore] void InitTilingData(const __gm__ uint8_t* tiling, BatchNormV3InferLastChannelTilingData* const_data)
{
    const __gm__ uint32_t* src = (const __gm__ uint32_t*)tiling;
    uint32_t* dst = (uint32_t*)const_data;
    for (auto i = 0; i < sizeof(BatchNormV3InferLastChannelTilingData) / 4; i++) {
        *(dst + i) = *(src + i);
    }
}
#else
inline void InitTilingData(uint8_t* tiling, BatchNormV3InferLastChannelTilingData* const_data)
{
    memcpy(const_data, tiling, sizeof(BatchNormV3InferLastChannelTilingData));
}
#endif

struct BatchNormV3InferTilingData {
    int64_t totalTiles = 0;
    int64_t tilesPerCore = 0;
    int64_t usedCoreNums = 0;
    int64_t totalB0Len = 0;
    int64_t totalALen = 0;
    int64_t totalB1Len = 0;
    int64_t b0Outer = 0;
    int64_t aOuter = 0;
    int64_t b1Outer = 0;
    int64_t tileBlockB0Len = 0;
    int64_t tileBlockB0Tail = 0;
    int64_t tileBlockALen = 0;
    int64_t tileBlockATail = 0;
    int64_t tileBlockB1Len = 0;
    int64_t tileBlockB1Tail = 0;
    int64_t tileBlockAPaddingNum = 0;
    float epsilon = 0;
};

#ifdef __NPU_TILING__
inline[aicore] void InitTilingData(const __gm__ uint8_t* tiling, BatchNormV3InferTilingData* const_data)
{
    const __gm__ uint32_t* src = (const __gm__ uint32_t*)tiling;
    uint32_t* dst = (uint32_t*)const_data;
    for (auto i = 0; i < sizeof(BatchNormV3InferTilingData) / 4; i++) {
        *(dst + i) = *(src + i);
    }
}
#else
inline void InitTilingData(uint8_t* tiling, BatchNormV3InferTilingData* const_data)
{
    memcpy(const_data, tiling, sizeof(BatchNormV3InferTilingData));
}
#endif

struct BatchNormV3BlockSplitRTilingData {
    int64_t patternR = 0;
    int64_t patternA = 0;
    int64_t patternAAlign = 0;
    int64_t rUbFactor = 0;
    int64_t tBufUbFactor = 0;
    int64_t aUbFactor = 0;
    int64_t aUbLoop = 0;
    int64_t aUbTail = 0;
    int64_t formerCoreBlockFactor = 0;
    int64_t tailCoreBlockFactor = 0;
    int64_t formerCoreNums = 0;
    int64_t tailCoreNums = 0;
    int64_t tailR = 0;
    int64_t binaryAddQuotient = 0;
    int64_t binaryAddK = 0;
    int64_t binaryAddLast = 0;
    int64_t lastBinaryAddQuotient = 0;
    int64_t lastBinaryAddK = 0;
    int64_t lastBinaryAddLast = 0;
    float epsilon = 0;
    float momentum = 0;
    float momentumReverse = 0;
};

#ifdef __NPU_TILING__
inline[aicore] void InitTilingData(const __gm__ uint8_t* tiling, BatchNormV3BlockSplitRTilingData* const_data)
{
    const __gm__ uint32_t* src = (const __gm__ uint32_t*)tiling;
    uint32_t* dst = (uint32_t*)const_data;
    for (auto i = 0; i < sizeof(BatchNormV3BlockSplitRTilingData) / 4; i++) {
        *(dst + i) = *(src + i);
    }
}
#else
inline void InitTilingData(uint8_t* tiling, BatchNormV3BlockSplitRTilingData* const_data)
{
    memcpy(const_data, tiling, sizeof(BatchNormV3BlockSplitRTilingData));
}
#endif

struct BatchNormV3RARBlockSplitRTilingData {
    int64_t patternR1 = 0;
    int64_t patternA = 0;
    int64_t patternR0 = 0;
    int64_t patternAAlign = 0;
    int64_t blockSplitAxis = 0;
    int64_t formerBlockOuter = 0;
    int64_t tailBlockOuter = 0;
    int64_t blockInner = 0;
    int64_t ubFactor = 0;
    int64_t formerCoreUbSplitAxis = 0;
    int64_t formerCoreUbOuter = 0;
    int64_t formerCoreUbInner = 0;
    int64_t tailCoreUbSplitAxis = 0;
    int64_t tailCoreUbOuter = 0;
    int64_t tailCoreUbInner = 0;
    int64_t formerCoreBinaryAddQuotient = 0;
    int64_t tailCoreBinaryAddQuotient = 0;
    int64_t lastBinaryAddQuotient = 0;
    int64_t lastBinaryAddK = 0;
    int64_t lastBinaryAddLast = 0;
    float epsilon = 0;
    float momentum = 0;
    float momentumReverse = 0;
};

#ifdef __NPU_TILING__
inline[aicore] void InitTilingData(const __gm__ uint8_t* tiling, BatchNormV3RARBlockSplitRTilingData* const_data)
{
    const __gm__ uint32_t* src = (const __gm__ uint32_t*)tiling;
    uint32_t* dst = (uint32_t*)const_data;
    for (auto i = 0; i < sizeof(BatchNormV3RARBlockSplitRTilingData) / 4; i++) {
        *(dst + i) = *(src + i);
    }
}
#else
inline void InitTilingData(uint8_t* tiling, BatchNormV3RARBlockSplitRTilingData* const_data)
{
    memcpy(const_data, tiling, sizeof(BatchNormV3RARBlockSplitRTilingData));
}
#endif

#pragma pack()

#endif
