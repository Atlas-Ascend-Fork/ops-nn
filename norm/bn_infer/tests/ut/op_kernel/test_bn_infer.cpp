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
 * \file test_bn_infer.cpp
 * \brief BNInfer arch35 kernel UT.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>
#include "data_utils.h"
#include "gtest/gtest.h"
#include "tikicpulib.h"

extern "C" __global__ __aicore__ void bn_infer(GM_ADDR x, GM_ADDR scale, GM_ADDR offset, GM_ADDR mean, GM_ADDR variance,
                                               GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

using namespace std;

namespace {
constexpr float EPSILON = 1e-5f;
constexpr size_t WORKSPACE_BYTES = 16 * 1024 * 1024;

float Golden(float x, float scale, float offset, float mean, float variance)
{
    return scale * (x - mean) / std::sqrt(variance + EPSILON) + offset;
}

void FillParams(float* scale, float* offset, float* mean, float* variance, int64_t channel)
{
    for (int64_t c = 0; c < channel; ++c) {
        scale[c] = 0.5f + 0.25f * c;
        offset[c] = -0.2f + 0.1f * c;
        mean[c] = 0.1f * c;
        variance[c] = 0.5f + 0.2f * c;
    }
}

void CheckClose(const float* actual, const vector<float>& expected)
{
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(actual[i], expected[i], 1e-4f) << "mismatch at index " << i;
    }
}
} // namespace

class BNInferKernelTest : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "BNInferKernelTest SetUp" << endl; }
    static void TearDownTestCase() { cout << "BNInferKernelTest TearDown" << endl; }
};

TEST_F(BNInferKernelTest, fp32TilingKey910000ReusesChannelParamsAcrossBTiles)
{
    constexpr int64_t n = 3;
    constexpr int64_t c = 4;
    constexpr int64_t hw = 16;
    constexpr int64_t cTile = 2;
    constexpr int64_t hwTile = 8;
    constexpr int64_t total = n * c * hw;

    auto* x = reinterpret_cast<float*>(AscendC::GmAlloc(total * sizeof(float)));
    auto* scale = reinterpret_cast<float*>(AscendC::GmAlloc(c * sizeof(float)));
    auto* offset = reinterpret_cast<float*>(AscendC::GmAlloc(c * sizeof(float)));
    auto* mean = reinterpret_cast<float*>(AscendC::GmAlloc(c * sizeof(float)));
    auto* variance = reinterpret_cast<float*>(AscendC::GmAlloc(c * sizeof(float)));
    auto* y = reinterpret_cast<float*>(AscendC::GmAlloc(total * sizeof(float)));
    auto* workspace = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(WORKSPACE_BYTES));
    auto* tiling = reinterpret_cast<BNInferTilingData*>(AscendC::GmAlloc(sizeof(BNInferTilingData)));

    for (int64_t i = 0; i < total; ++i) {
        x[i] = -1.0f + 0.2f * i;
        y[i] = 0.0f;
    }
    FillParams(scale, offset, mean, variance, c);
    // Split core ownership inside a channel group as well as across channel groups.
    *tiling = {12, 7, c, hw, n, c / cTile, hw / hwTile, 1, 1, cTile, cTile, hwTile, hwTile, 0, EPSILON};

    ICPU_SET_TILING_KEY(910000);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(bn_infer, 2, reinterpret_cast<GM_ADDR>(x), reinterpret_cast<GM_ADDR>(scale),
                reinterpret_cast<GM_ADDR>(offset), reinterpret_cast<GM_ADDR>(mean), reinterpret_cast<GM_ADDR>(variance),
                reinterpret_cast<GM_ADDR>(y), reinterpret_cast<GM_ADDR>(workspace), reinterpret_cast<GM_ADDR>(tiling));

    vector<float> expected(total);
    for (int64_t ni = 0; ni < n; ++ni) {
        for (int64_t ci = 0; ci < c; ++ci) {
            for (int64_t hi = 0; hi < hw; ++hi) {
                int64_t idx = ni * c * hw + ci * hw + hi;
                expected[idx] = Golden(x[idx], scale[ci], offset[ci], mean[ci], variance[ci]);
            }
        }
    }
    CheckClose(y, expected);

    AscendC::GmFree(x);
    AscendC::GmFree(scale);
    AscendC::GmFree(offset);
    AscendC::GmFree(mean);
    AscendC::GmFree(variance);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(BNInferKernelTest, fp32TilingKey900000ReusesChannelParamsAcrossBTiles)
{
    constexpr int64_t b = 3;
    constexpr int64_t c = 24;
    constexpr int64_t cTile = 8;
    constexpr int64_t total = b * c;

    auto* x = reinterpret_cast<float*>(AscendC::GmAlloc(total * sizeof(float)));
    auto* scale = reinterpret_cast<float*>(AscendC::GmAlloc(c * sizeof(float)));
    auto* offset = reinterpret_cast<float*>(AscendC::GmAlloc(c * sizeof(float)));
    auto* mean = reinterpret_cast<float*>(AscendC::GmAlloc(c * sizeof(float)));
    auto* variance = reinterpret_cast<float*>(AscendC::GmAlloc(c * sizeof(float)));
    auto* y = reinterpret_cast<float*>(AscendC::GmAlloc(total * sizeof(float)));
    auto* workspace = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(WORKSPACE_BYTES));
    auto* tiling = reinterpret_cast<BNInferLastChannelTilingData*>(
        AscendC::GmAlloc(sizeof(BNInferLastChannelTilingData)));

    for (int64_t i = 0; i < total; ++i) {
        x[i] = 0.1f * (i + 1);
        y[i] = 0.0f;
    }
    FillParams(scale, offset, mean, variance, c);
    // The second core starts in the middle of the second channel group.
    *tiling = {9, 5, c, c / cTile, b, cTile, cTile, 0, 1, 1, EPSILON};

    ICPU_SET_TILING_KEY(900000);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(bn_infer, 2, reinterpret_cast<GM_ADDR>(x), reinterpret_cast<GM_ADDR>(scale),
                reinterpret_cast<GM_ADDR>(offset), reinterpret_cast<GM_ADDR>(mean), reinterpret_cast<GM_ADDR>(variance),
                reinterpret_cast<GM_ADDR>(y), reinterpret_cast<GM_ADDR>(workspace), reinterpret_cast<GM_ADDR>(tiling));

    vector<float> expected(total);
    for (int64_t bi = 0; bi < b; ++bi) {
        for (int64_t ci = 0; ci < c; ++ci) {
            int64_t idx = bi * c + ci;
            expected[idx] = Golden(x[idx], scale[ci], offset[ci], mean[ci], variance[ci]);
        }
    }
    CheckClose(y, expected);

    AscendC::GmFree(x);
    AscendC::GmFree(scale);
    AscendC::GmFree(offset);
    AscendC::GmFree(mean);
    AscendC::GmFree(variance);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

namespace {
void CheckCachedLastChannel(uint64_t tilingKey, int64_t c)
{
    constexpr int64_t b = 3;
    constexpr int64_t tileB = 2;
    const int64_t total = b * c;

    auto* x = reinterpret_cast<float*>(AscendC::GmAlloc(total * sizeof(float)));
    auto* scale = reinterpret_cast<float*>(AscendC::GmAlloc(c * sizeof(float)));
    auto* offset = reinterpret_cast<float*>(AscendC::GmAlloc(c * sizeof(float)));
    auto* mean = reinterpret_cast<float*>(AscendC::GmAlloc(c * sizeof(float)));
    auto* variance = reinterpret_cast<float*>(AscendC::GmAlloc(c * sizeof(float)));
    auto* y = reinterpret_cast<float*>(AscendC::GmAlloc(total * sizeof(float)));
    auto* workspace = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(WORKSPACE_BYTES));
    auto* tiling = reinterpret_cast<BNInferLastChannelTilingData*>(
        AscendC::GmAlloc(sizeof(BNInferLastChannelTilingData)));

    for (int64_t i = 0; i < total; ++i) {
        x[i] = -0.4f + 0.2f * i;
        y[i] = 0.0f;
    }
    FillParams(scale, offset, mean, variance, c);
    *tiling = {2, 2, c, 1, 2, c, c, 0, tileB, b - tileB, EPSILON};

    ICPU_SET_TILING_KEY(tilingKey);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(bn_infer, 1, reinterpret_cast<GM_ADDR>(x), reinterpret_cast<GM_ADDR>(scale),
                reinterpret_cast<GM_ADDR>(offset), reinterpret_cast<GM_ADDR>(mean), reinterpret_cast<GM_ADDR>(variance),
                reinterpret_cast<GM_ADDR>(y), reinterpret_cast<GM_ADDR>(workspace), reinterpret_cast<GM_ADDR>(tiling));

    vector<float> expected(total);
    for (int64_t i = 0; i < total; ++i) {
        expected[i] = Golden(x[i], scale[i % c], offset[i % c], mean[i % c], variance[i % c]);
    }
    CheckClose(y, expected);

    AscendC::GmFree(x);
    AscendC::GmFree(scale);
    AscendC::GmFree(offset);
    AscendC::GmFree(mean);
    AscendC::GmFree(variance);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
} // namespace

TEST_F(BNInferKernelTest, fp32TilingKey902000InitializesAlignedOffsetTail) { CheckCachedLastChannel(902000, 3); }

TEST_F(BNInferKernelTest, fp32TilingKey901000ReusesCachedParamsForTail) { CheckCachedLastChannel(901000, 65); }

TEST_F(BNInferKernelTest, fp32ScaleRangeAndSpecialValues)
{
    const float inf = std::numeric_limits<float>::infinity();
    const float max = std::numeric_limits<float>::max();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    struct Sample {
        float x;
        float scale;
        float mean;
        float variance;
        float expected;
    };
    const Sample samples[] = {
        {0x1p100f, 0x1p70f, 0, 0x1p100f, 0x1p120f},
        {0x1p100f, 0x1p70f, 0, inf, 0},
        {0x1p120f, 0x1p-90f, 0, 0x1p-60f, 0x1p60f},
        {0x1p-110f, 0x1p80f, 0, 0x1p110f, 0x1p-85f},
        {0x1p-100f, 0x1p90f, 0, 0x1p-100f, 0x1p40f},
        {0x1p110f, 0x1p-105f, 0, 0x1p100f, 0x1p-45f},
        {inf, 1, 0, inf, nan},
        {-inf, 1, 0, 1, -inf},
        {0, 1, inf, 0x1p127f, -inf},
        {0, 1, -inf, max, inf},
        {0x1p63f, 1, 0, 0x1p126f, 1},
        {0x1p63f, 1, 0, std::nextafter(0x1p126f, inf), 1},
        {0x1p64f, 1, 0, max, 1},
        {1, 1, 0, 0, inf},
        {0, 1, 0, 0, nan},
        {0x1p62f, 1, 0, 0x1p124f, 1},
    };
    constexpr int64_t c = sizeof(samples) / sizeof(samples[0]);

    auto* x = reinterpret_cast<float*>(AscendC::GmAlloc(c * sizeof(float)));
    auto* gamma = reinterpret_cast<float*>(AscendC::GmAlloc(c * sizeof(float)));
    auto* mean = reinterpret_cast<float*>(AscendC::GmAlloc(c * sizeof(float)));
    auto* zero = reinterpret_cast<float*>(AscendC::GmAlloc(c * sizeof(float)));
    auto* var = reinterpret_cast<float*>(AscendC::GmAlloc(c * sizeof(float)));
    auto* y = reinterpret_cast<float*>(AscendC::GmAlloc(c * sizeof(float)));
    auto* workspace = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(WORKSPACE_BYTES));
    auto* tiling = reinterpret_cast<BNInferLastChannelTilingData*>(
        AscendC::GmAlloc(sizeof(BNInferLastChannelTilingData)));
    for (int64_t i = 0; i < c; ++i) {
        x[i] = samples[i].x;
        gamma[i] = samples[i].scale;
        mean[i] = samples[i].mean;
        var[i] = samples[i].variance;
    }
    std::fill_n(zero, c, 0.0f);
    std::fill_n(y, c, 1.0f);
    *tiling = {1, 1, c, 1, 1, c, c, 0, 1, 1, 0.0f};

    ICPU_SET_TILING_KEY(900000);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(bn_infer, 1, reinterpret_cast<GM_ADDR>(x), reinterpret_cast<GM_ADDR>(gamma),
                reinterpret_cast<GM_ADDR>(zero), reinterpret_cast<GM_ADDR>(mean), reinterpret_cast<GM_ADDR>(var),
                reinterpret_cast<GM_ADDR>(y), reinterpret_cast<GM_ADDR>(workspace), reinterpret_cast<GM_ADDR>(tiling));
    for (int64_t i = 0; i < c; ++i) {
        if (std::isnan(samples[i].expected)) {
            EXPECT_TRUE(std::isnan(y[i])) << "channel " << i;
        } else if (std::isinf(samples[i].expected)) {
            EXPECT_EQ(y[i], samples[i].expected) << "channel " << i;
        } else {
            EXPECT_FLOAT_EQ(y[i], samples[i].expected) << "channel " << i;
        }
    }

    AscendC::GmFree(x);
    AscendC::GmFree(gamma);
    AscendC::GmFree(zero);
    AscendC::GmFree(mean);
    AscendC::GmFree(var);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
