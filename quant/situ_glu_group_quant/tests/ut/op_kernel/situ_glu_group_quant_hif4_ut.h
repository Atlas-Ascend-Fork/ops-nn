/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file situ_glu_group_quant_hif4_ut.h
 * \brief Runner of the hifloat4 quantization kernel UT of SituGluGroupQuant. Include it after
 *        situ_glu_group_quant_tiling_def.h and the kernel entry source (under __CCE_KT_TEST__).
 */

#ifndef SITU_GLU_GROUP_QUANT_HIF4_UT_H
#define SITU_GLU_GROUP_QUANT_HIF4_UT_H

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include "gtest/gtest.h"
#include "tikicpulib.h"

namespace situ_glu_hif4_ut {
constexpr int64_t kGroupElems = 64;

// Fills the tiling data the way the hifloat4 tiling does: `rows` rows of `epr` activated elements,
// the row split into column chunks of `chunkElems` elements (a multiple of 512), all rows in one
// row batch.
inline void InitHiF4TilingData(SituGluGroupQuantTilingData* tilingData, int64_t rows, int64_t epr, int64_t chunkElems,
                               int64_t groupIndexCount, float beta, float linearBeta)
{
    memset(tilingData, 0, sizeof(SituGluGroupQuantTilingData));
    tilingData->quantMode = SITU_GLU_QUANT_MODE_HIFLOAT4;
    tilingData->beta = beta;
    tilingData->linearBeta = linearBeta;
    tilingData->groupIndexCount = groupIndexCount;
    tilingData->usedCoreNum = rows;
    tilingData->inputDimNeg1 = epr * 2;
    tilingData->inputDimNeg2 = rows;
    tilingData->outputYDimNeg1 = epr;
    tilingData->basicDimNeg1 = 512;
    tilingData->basicDimNeg2 = 1;
    tilingData->maxBasicNumUbDimNeg1 = chunkElems / 512;
    tilingData->maxBasicNumUbDimNeg2 = rows;
    tilingData->ubLoopPerRow = (epr + chunkElems - 1) / chunkElems;
    tilingData->ubTailPerRow = epr - (tilingData->ubLoopPerRow - 1) * chunkElems;
    // without group_index every core handles exactly one row
    tilingData->frontCoreNum = 0;
    tilingData->frontCoreBasicNumDimNeg2 = 1;
    tilingData->frontCoreLoopTimes = 1;
    tilingData->frontCoreLastLoopBasicNum = 1;
    tilingData->tailCoreBasicNumDimNeg2 = 1;
    tilingData->tailCoreLoopTimes = 1;
    tilingData->tailCoreLastLoopBasicNum = 1;
}

// Smoke test of one template instance: random input, the kernel must run to completion.
template <bool hasGroupIndex, bool hasWeight, bool kActivateLeft, bool kLinearDisabled>
void RunHiF4Kernel(int64_t rows, int64_t epr, int64_t chunkElems, float beta, float linearBeta)
{
    const int64_t groupIndexCount = hasGroupIndex ? 2 : 0;
    size_t inputSize = static_cast<size_t>(rows * epr * 2 * sizeof(uint16_t));
    size_t ySize = static_cast<size_t>(rows * epr / 2); // two fp4 values per byte
    size_t scaleSize = static_cast<size_t>(rows * (epr / kGroupElems) * sizeof(float));

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* weight = hasWeight ? (uint8_t*)AscendC::GmAlloc(rows * sizeof(float)) : nullptr;
    uint8_t* groupIndex = hasGroupIndex ? (uint8_t*)AscendC::GmAlloc(groupIndexCount * sizeof(int64_t)) : nullptr;
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* yScale = (uint8_t*)AscendC::GmAlloc(scaleSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(SituGluGroupQuantTilingData));
    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);
    ASSERT_NE(yScale, nullptr);
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(tiling, nullptr);

    for (size_t i = 0; i < inputSize; i++) {
        x[i] = static_cast<uint8_t>(rand() % 256);
    }
    if (hasGroupIndex) {
        // the two experts cover all rows
        int64_t* tokens = reinterpret_cast<int64_t*>(groupIndex);
        tokens[0] = rows / 2;
        tokens[1] = rows - rows / 2;
    }
    if (hasWeight) {
        float* weights = reinterpret_cast<float*>(weight);
        for (int64_t i = 0; i < rows; i++) {
            weights[i] = 0.5f + static_cast<float>(rand() % 1000) / 1000.0f;
        }
    }
    InitHiF4TilingData(reinterpret_cast<SituGluGroupQuantTilingData*>(tiling), rows, epr, chunkElems, groupIndexCount,
                       beta, linearBeta);

    constexpr uint64_t groupIndexMode = hasGroupIndex ? TPL_HAS_GROUP_INDEX : TPL_NO_GROUP_INDEX;
    constexpr uint64_t weightMode = hasWeight ? TPL_HAS_WEIGHT : TPL_NO_WEIGHT;
    constexpr uint64_t activateLeftMode = kActivateLeft ? TPL_ACTIVATE_LEFT : TPL_ACTIVATE_NOT_LEFT;
    constexpr uint64_t linearBetaMode = kLinearDisabled ? TPL_LINEAR_DISABLED : TPL_LINEAR_ENABLED;
    auto kernelFunc = [](GM_ADDR xIn, GM_ADDR weightIn, GM_ADDR groupIndexIn, GM_ADDR yOut, GM_ADDR yScaleOut,
                         GM_ADDR workspaceIn, GM_ADDR tilingIn) {
        ::situ_glu_group_quant<groupIndexMode, weightMode, activateLeftMode, TPL_GROUP_LIST_COUNT, linearBetaMode>(
            xIn, weightIn, groupIndexIn, yOut, yScaleOut, workspaceIn, tilingIn);
    };
    uint32_t blockDim = static_cast<uint32_t>(rows);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernelFunc, blockDim, x, weight, groupIndex, y, yScale, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(yScale);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    if (hasWeight) {
        AscendC::GmFree(weight);
    }
    if (hasGroupIndex) {
        AscendC::GmFree(groupIndex);
    }
}
} // namespace situ_glu_hif4_ut

#endif // SITU_GLU_GROUP_QUANT_HIF4_UT_H
