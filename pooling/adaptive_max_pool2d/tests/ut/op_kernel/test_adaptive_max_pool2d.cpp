/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <cstdint>
#include <cstring>

#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"

using namespace std;

extern "C" void adaptive_max_pool2d(GM_ADDR x, GM_ADDR y, GM_ADDR indices, GM_ADDR workspace, GM_ADDR tiling);

class AdaptiveMaxPool2dKernelTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "AdaptiveMaxPool2dKernelTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "AdaptiveMaxPool2dKernelTest TearDown" << std::endl; }
};

static void RunCase(uint64_t tilingKey)
{
    constexpr int64_t n = 1;
    constexpr int64_t c = 1;
    constexpr int64_t hi = 3;
    constexpr int64_t wi = 3;
    constexpr int64_t ho = 2;
    constexpr int64_t wo = 2;
    constexpr int64_t inputNum = n * c * hi * wi;
    constexpr int64_t outputNum = n * c * ho * wo;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputNum * sizeof(float));
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputNum * sizeof(float));
    uint8_t* indices = (uint8_t*)AscendC::GmAlloc(outputNum * sizeof(int32_t));
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(AdaptiveMaxPool2dTilingData));

    std::memset(y, 0, outputNum * sizeof(float));
    std::memset(indices, 0xFF, outputNum * sizeof(int32_t));
    std::memset(tiling, 0, sizeof(AdaptiveMaxPool2dTilingData));

    auto* tilingData = reinterpret_cast<AdaptiveMaxPool2dTilingData*>(tiling);
    tilingData->N = n;
    tilingData->C = c;
    tilingData->Hi = hi;
    tilingData->Wi = wi;
    tilingData->Ho = ho;
    tilingData->Wo = wo;
    tilingData->blockNums = 1;

    float* xData = reinterpret_cast<float*>(x);
    for (int64_t i = 0; i < inputNum; ++i) {
        xData[i] = static_cast<float>(i + 1);
    }

    ICPU_SET_TILING_KEY(tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(adaptive_max_pool2d, 1, x, y, indices, workspace, tiling);

    const float* yData = reinterpret_cast<const float*>(y);
    const int32_t* indexData = reinterpret_cast<const int32_t*>(indices);
    const std::array<float, 4> expectY = {5.0f, 6.0f, 8.0f, 9.0f};
    const std::array<int32_t, 4> expectIndex = {4, 5, 7, 8};
    for (int64_t i = 0; i < outputNum; ++i) {
        EXPECT_FLOAT_EQ(yData[i], expectY[i]) << "tilingKey=" << tilingKey << " y index=" << i;
        EXPECT_EQ(indexData[i], expectIndex[i]) << "tilingKey=" << tilingKey << " indices index=" << i;
    }

    AscendC::GmFree((void*)x);
    AscendC::GmFree((void*)y);
    AscendC::GmFree((void*)indices);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
}

TEST_F(AdaptiveMaxPool2dKernelTest, test_case_int32_tiling_key) { RunCase(0UL); }

TEST_F(AdaptiveMaxPool2dKernelTest, test_case_int64_tiling_key) { RunCase(1UL); }
