/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <cstring>
#include <vector>
#include <iostream>
#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#endif
#include "../../../op_kernel/prelu.cpp"
#include "../../../op_kernel/prelu_tiling_data.h"
#include "../../../op_kernel/prelu_tiling_key.h"

using namespace std;

class prelu_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "prelu_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "prelu_test TearDown\n" << endl; }
};

TEST_F(prelu_test, scalar_float32_success)
{
    constexpr uint32_t dataCount = 64;
    size_t inputByteSize = dataCount * sizeof(float);
    size_t weightByteSize = sizeof(float);
    size_t outputByteSize = dataCount * sizeof(float);
    size_t tilingDataSize = sizeof(PreluTilingData);
    uint32_t blockDim = 1;

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputByteSize);
    uint8_t* weight = (uint8_t*)AscendC::GmAlloc(weightByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    PreluTilingData* tilingData = reinterpret_cast<PreluTilingData*>(tiling);
    tilingData->totalLength = dataCount;
    tilingData->usedCoreNum = 1;
    tilingData->formerNum = 0;
    tilingData->formerLength = dataCount;
    tilingData->tailLength = dataCount;
    tilingData->tileLength = dataCount;

    auto PreluKernel = [](GM_ADDR x, GM_ADDR weight, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
        ::prelu<PRELU_TPL_SCALAR_MODE>(x, weight, y, workspace, tiling);
    };

    ICPU_SET_TILING_KEY(GET_TPL_TILING_KEY(PRELU_TPL_SCALAR_MODE));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(PreluKernel, blockDim, x, weight, y, workspace, (uint8_t*)(tilingData));

    AscendC::GmFree(x);
    AscendC::GmFree(weight);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(prelu_test, scalar_and_channel_nc_weight_reuse_golden_and_zero_guard)
{
    // 1) Channel NC weight reuse (N=2, C=3, L=5 -> unaligned FillWeightSpan + S_V + ComputeNc PIPE_V)
    constexpr int64_t kN = 2;
    constexpr int64_t kC = 3;
    constexpr int64_t kL = 5;
    constexpr int64_t kTotal = kN * kC * kL;
    constexpr int64_t kAlignedRow = 16; // ceil(15, 8)
    constexpr int64_t kTileLen = 32;    // 2 rows per tile

    uint8_t* x = static_cast<uint8_t*>(AscendC::GmAlloc(kTotal * sizeof(float)));
    uint8_t* w = static_cast<uint8_t*>(AscendC::GmAlloc(kC * sizeof(float)));
    uint8_t* y = static_cast<uint8_t*>(AscendC::GmAlloc(kTotal * sizeof(float)));
    uint8_t* ws = static_cast<uint8_t*>(AscendC::GmAlloc(1024));
    uint8_t* tl = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(PreluTilingData)));
    ASSERT_NE(x, nullptr);
    ASSERT_NE(w, nullptr);
    ASSERT_NE(y, nullptr);
    ASSERT_NE(ws, nullptr);
    ASSERT_NE(tl, nullptr);

    std::vector<float> xHost(kTotal);
    for (int64_t i = 0; i < kTotal; ++i) {
        xHost[i] = static_cast<float>(i - 15) * 0.5f;
    }
    const std::vector<float> wHost = {0.1f, 0.25f, -0.5f};
    std::memcpy(x, xHost.data(), kTotal * sizeof(float));
    std::memcpy(w, wHost.data(), kC * sizeof(float));
    std::memset(y, 0, kTotal * sizeof(float));

    auto* td = reinterpret_cast<PreluTilingData*>(tl);
    *td = PreluTilingData{};
    td->totalLength = kTotal;
    td->usedCoreNum = 1;
    td->tileLength = kTileLen;
    td->channelSize = kC;
    td->innerSize = kL;
    td->innerSizeAligned = kAlignedRow;
    td->baseRows = kN;
    td->extraRows = 0;

    auto ncKernel = [](GM_ADDR xBuf, GM_ADDR wBuf, GM_ADDR yBuf, GM_ADDR wsBuf, GM_ADDR tlBuf) {
        ::prelu<PRELU_TPL_CHANNEL_NC_WEIGHT_REUSE_MODE>(xBuf, wBuf, yBuf, wsBuf, tlBuf);
    };
    ICPU_SET_TILING_KEY(GET_TPL_TILING_KEY(PRELU_TPL_CHANNEL_NC_WEIGHT_REUSE_MODE));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(ncKernel, 1, x, w, y, ws, tl);

    const float* actual = reinterpret_cast<const float*>(y);
    for (int64_t n = 0; n < kN; ++n) {
        for (int64_t c = 0; c < kC; ++c) {
            for (int64_t l = 0; l < kL; ++l) {
                const int64_t idx = (n * kC + c) * kL + l;
                const float expected = xHost[idx] >= 0.0f ? xHost[idx] : xHost[idx] * wHost[c];
                EXPECT_NEAR(actual[idx], expected, 1e-5f) << "idx=" << idx;
            }
        }
    }

    // 2) Zero tileLength guard must no-op without divide-by-zero or mutating sentinel output.
    std::memset(y, 0xA5, kTotal * sizeof(float));
    *td = PreluTilingData{};
    auto scalarKernel = [](GM_ADDR xBuf, GM_ADDR wBuf, GM_ADDR yBuf, GM_ADDR wsBuf, GM_ADDR tlBuf) {
        ::prelu<PRELU_TPL_SCALAR_MODE>(xBuf, wBuf, yBuf, wsBuf, tlBuf);
    };
    ICPU_SET_TILING_KEY(GET_TPL_TILING_KEY(PRELU_TPL_SCALAR_MODE));
    ICPU_RUN_KF(scalarKernel, 1, x, w, y, ws, tl);
    for (size_t i = 0; i < kTotal * sizeof(float); ++i) {
        EXPECT_EQ(y[i], 0xA5U);
    }

    AscendC::GmFree(x);
    AscendC::GmFree(w);
    AscendC::GmFree(y);
    AscendC::GmFree(ws);
    AscendC::GmFree(tl);
}
