/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file dynamic_quant_tilingdata.h
 * \brief
 */
#ifndef DYNAMIC_QUANT_TILINGDATA_H
#define DYNAMIC_QUANT_TILINGDATA_H

#include <cstdint>

class DynamicQuantTilingDataArch35 {
public:
    int64_t coreNum;
    int64_t rowLen;
    int64_t headCoreNum;
    int64_t rowPerHeadCore;
    int64_t rowPerTailCore;
    int64_t multiRowNumHeadCore;
    int64_t multiRowNumTailCore;
    int64_t innerLoopEle;
    int64_t innerLoopTimes;
    int64_t innerLoopTail;
    int64_t groupNum;
    int64_t alignGroupNum;
    int64_t hasSmooth;
    int64_t unused;
    int64_t ubSize;
    int64_t sizeH;
    int64_t sizeX;
    int64_t sizeZOut;
    int64_t sizeCopyRow;
    int64_t numCopyRow;
    int64_t numHeadCore;
    int64_t numTailCore;
    int64_t numHeadTimes;
    int64_t numTailTimes;
    int64_t numLastTailRow;
    int64_t alignType;
    int64_t totalBatchLen;
    int64_t mLen;
    int64_t mBlockSize;
    int64_t mTailBlockSize;
    int64_t mBlockNum;
    int64_t nLen;
    int64_t nBlockSize;
    int64_t nTailBlockSize;
    int64_t nBlockNum;
    int64_t nBaseSize;
    int64_t nBaseLoopNum;
    int64_t blockPerHead;
    int64_t blockPerTail;
    int64_t totalBlockNum;
    int64_t batchBlockSize;
    int64_t batchTailBlockSize;
    int64_t batchBlockNum;
    float dstTypeMax;
};

#endif // DYNAMIC_QUANT_TILINGDATA_H
