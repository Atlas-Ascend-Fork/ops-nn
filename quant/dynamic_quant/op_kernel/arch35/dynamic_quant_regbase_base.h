/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the 'License').
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file dynamic_quant_regbase_base.h
 * \brief
 */
#ifndef DYNAMIC_QUANT_REGBASE_BASE_H
#define DYNAMIC_QUANT_REGBASE_BASE_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "dynamic_quant_arch35_tilingdata.h"
#define FLOAT_OVERFLOW_MODE_CTRL 60

namespace DynamicQuantNDOpt {
using namespace AscendC;

__aicore__ inline uint32_t GetReduceWorkspaceUbBytes(int64_t elementCount)
{
    // The last VF load reads a full vector, including masked lanes.
    constexpr int64_t vectorBytes = AscendC::VECTOR_REG_WIDTH;
    const int64_t bytes = elementCount * static_cast<int64_t>(sizeof(float));
    return static_cast<uint32_t>((bytes + vectorBytes - 1) / vectorBytes * vectorBytes);
}

constexpr uint32_t BUFFER_NUM = 1;
constexpr uint32_t DOUBLE_BUFFER_NUM = 2;
constexpr uint32_t FIFTEEN = 15;
constexpr uint32_t SIXTEEN = 16;
constexpr uint32_t SEVEN = 7;
constexpr uint32_t EIGHT = 8;
constexpr uint32_t THIRTY_ONE = 31;
constexpr uint32_t THIRTY_TWO = 32;
constexpr uint32_t SIXTY_THREE = 63;
constexpr uint32_t SIXTY_FOUR = 64;
constexpr uint32_t MAX_VALUE_NUM = 8;
constexpr int32_t ELEM_PER_REP_FP32 = 64;  // ONE_REPEAT_BYTE_SIZE / sizeof(float)
constexpr int32_t ELEM_PER_REP_HALF = 128; // ONE_REPEAT_BYTE_SIZE / sizeof(half)
constexpr float DYNAMIC_QUANT_INT8_SCALE = 255.0;
constexpr float DYNAMIC_QUANT_INT8_SYM_SCALE = 127.0;
constexpr float DYNAMIC_QUANT_INT8_OFFSET = 127.0;
constexpr float DYNAMIC_QUANT_INT4_SCALE = 15.0;
constexpr float DYNAMIC_QUANT_INT4_SYM_SCALE = 7.0;
constexpr float DYNAMIC_QUANT_INT4_OFFSET = 7.0;
constexpr float DYNAMIC_QUANT_EPSINON = 1e-12;
constexpr float MIN_FLOAT_VALUE = -3.4028235e+38f;
constexpr float MAX_FLOAT_VALUE = 3.402823466e+38f;
constexpr float SYM_RANGE_MULTI = 2;

template <typename yDtype>
__aicore__ inline void SetFloatOverflowModeForRegbase()
{
#if (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    if constexpr (IsSameType<yDtype, hifloat8_t>::value || IsSameType<yDtype, fp8_e5m2_t>::value ||
                  IsSameType<yDtype, fp8_e4m3fn_t>::value) {
        AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
    }
#endif
}

class DynamicQuantBase {
public:
    __aicore__ inline DynamicQuantBase() {}

    __aicore__ inline void ParseTilingData(const DynamicQuantTilingDataArch35* tilingData)
    {
        tilingData_.rowLen = tilingData->rowLen;
        tilingData_.coreNum = tilingData->coreNum;
        tilingData_.headCoreNum = tilingData->headCoreNum;
        tilingData_.rowPerHeadCore = tilingData->rowPerHeadCore;
        tilingData_.rowPerTailCore = tilingData->rowPerTailCore;
        tilingData_.multiRowNumTailCore = tilingData->multiRowNumTailCore;
        tilingData_.multiRowNumHeadCore = tilingData->multiRowNumHeadCore;
        tilingData_.innerLoopEle = tilingData->innerLoopEle;
        tilingData_.innerLoopTail = tilingData->innerLoopTail;
        tilingData_.innerLoopTimes = tilingData->innerLoopTimes;
        tilingData_.alignGroupNum = tilingData->alignGroupNum;
        tilingData_.groupNum = tilingData->groupNum;
        tilingData_.hasSmooth = tilingData->hasSmooth;
        tilingData_.dstTypeMax = tilingData->dstTypeMax;
    }

    // 所有载模板都使用
    // 设置headCore处理的元素总数lenHead
    // 设置tailCore处理的元素总数lenTail
    __aicore__ inline void InitCommonParams()
    {
        lenHead = rowPerHeadCore * tilingData_.rowLen;
        lenTail = rowPerTailCore * tilingData_.rowLen;
        if (ORIG_DTYPE_Y == DT_INT4) {
            outLenHead = lenHead >> 1;
            outLenTail = lenTail >> 1;
        } else {
            outLenHead = lenHead;
            outLenTail = lenTail;
        }
    }

    // 全载模板使用
    // 通过是否传入offset判断isAsymmetrical
    // 从tilingData取rowPerHeadCore，rowPerTailCore
    // 设置是否需要pad的isPad和pad数量rightPadding
    __aicore__ inline void InitParams(GM_ADDR offset)
    {
        blockIdx = GetBlockIdx();
        if (offset != nullptr) {
            isAsymmetrical = true;
        }
        rowPerHeadCore = tilingData_.rowPerHeadCore;
        rowPerTailCore = tilingData_.rowPerTailCore;

        // headCore的每次UB搬运处理的row数量multiRowNum，headCore的UB搬运次数loopCnt，headCore常规搬运结束后处理的row数量remainRow
        if (blockIdx < tilingData_.headCoreNum) {
            multiRowNum = tilingData_.multiRowNumHeadCore;
            loopCnt = rowPerHeadCore / multiRowNum;
            remainRow = rowPerHeadCore % multiRowNum;
            // 如果有tailCore的话
            // tailCore的每次UB搬运处理的row数量multiRowNum，tailCore的UB搬运次数loopCnt，tailCore常规搬运结束后处理的row数量remainRow
        } else if (blockIdx >= tilingData_.headCoreNum && blockIdx < tilingData_.coreNum) {
            multiRowNum = tilingData_.multiRowNumTailCore;
            loopCnt = rowPerTailCore / multiRowNum;
            remainRow = rowPerTailCore % multiRowNum;
        } else {
        }
        // rowLen向上16对齐，给个x输入的大小是2B，32B对齐所以是向上16个对齐
        sizeHalfLen = (tilingData_.rowLen + FIFTEEN) / SIXTEEN * SIXTEEN;
        // rowLen需要Padding的数量
        rightPadding = sizeHalfLen - tilingData_.rowLen;
        if (rightPadding > 0) {
            isPad = true;
        }
        if (ORIG_DTYPE_Y == DT_INT4) {
            outAlignLen = (tilingData_.rowLen + SIXTY_THREE) / SIXTY_FOUR * SIXTY_FOUR;
        } else {
            outAlignLen = (tilingData_.rowLen + THIRTY_ONE) / THIRTY_TWO * THIRTY_TWO;
        }
        sizeFloatLen = (multiRowNum + SEVEN) / EIGHT * EIGHT;
        lenMultiRow = multiRowNum * sizeHalfLen;
        lenGMMultiRow = multiRowNum * tilingData_.rowLen;
        outLen = multiRowNum * outAlignLen;
        InitCommonParams();
    }

protected:
    TPipe* pPipe = nullptr;
    /* tiling data */
    DynamicQuantTilingDataArch35 tilingData_;

    /* variable */
    int64_t blockIdx;
    uint32_t sizeFloatLen, sizeHalfLen, outAlignLen, multiRowNum;
    int64_t rowPerHeadCore, rowPerTailCore;
    int64_t lenHead, lenTail;
    uint32_t lenMultiRow, outLen;
    int64_t lenGMMultiRow;
    uint32_t outInt8PaddingLen, outInt4PaddingLen;
    int64_t outLenHead, outLenTail;
    int64_t originOutSize;
    int64_t loopCnt = 0;
    int64_t remainRow = 0;
    uint8_t rightPadding = 0;
    bool isPad = false;
    bool isAsymmetrical = false;
};
} // namespace DynamicQuantNDOpt
#endif // DynamicQuantRegbaseBase
