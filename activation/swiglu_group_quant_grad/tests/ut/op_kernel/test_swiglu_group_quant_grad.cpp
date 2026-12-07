/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include "gtest/gtest.h"
#include "tikicpulib.h"

#include "../../../op_kernel/swiglu_group_quant_grad.h"

using namespace SwigluGroupQuantGradOp;

namespace {

constexpr uint32_t kUbSize = 262144; // 256KB, not consumed by the kernel

// tikicpulib CPU simulator executes the classic AscendC vector API natively,
// so these assertions run for real (no GTEST_SKIP needed).
void RunKernel(GM_ADDR gradY, GM_ADDR x, GM_ADDR weight, GM_ADDR yOrigin, GM_ADDR groupIndex, GM_ADDR gradX,
               GM_ADDR gradWeight, GM_ADDR workspace, GM_ADDR tiling)
{
    SwigluGroupQuantGrad<float> op;
    op.Init(gradY, x, weight, yOrigin, groupIndex, gradX, gradWeight, workspace, tiling);
    op.Process();
}

void InitTiling(SwigluGroupQuantGradTilingData* tiling, uint32_t totalTokens, uint32_t dimH, uint32_t hasClampLimit,
                float clampLimit, uint32_t hasWeight, uint32_t hasYOrigin, uint32_t hasGroupIndex, uint32_t groupNum)
{
    tiling->coreNumAll = 1;
    tiling->ubSize = kUbSize;
    tiling->totalTokens = totalTokens;
    tiling->dim2H = dimH * 2;
    tiling->dimH = dimH;
    tiling->hasWeight = hasWeight;
    tiling->hasYOrigin = hasYOrigin;
    tiling->hasGroupIndex = hasGroupIndex;
    tiling->hasClampLimit = hasClampLimit;
    tiling->needSplitH = 0;
    tiling->clampLimit = clampLimit;
    tiling->groupNum = groupNum;
    tiling->tileTokens = totalTokens;
    tiling->tileH = dimH;
    tiling->numHTiles = 1;
    std::memset(tiling->SwigluGroupQuantGradTilingDataPH, 0, sizeof(tiling->SwigluGroupQuantGradTilingDataPH));
}

struct KernelBuffers {
    float* gradY = nullptr;
    float* x = nullptr;
    float* weight = nullptr;
    float* yOrigin = nullptr;
    int64_t* groupIndex = nullptr;
    float* gradX = nullptr;
    float* gradWeight = nullptr;
    uint8_t* workspace = nullptr;
    uint8_t* tilingBuffer = nullptr;
    uint32_t rows = 0;
    uint32_t dimH = 0;
};

KernelBuffers AllocBuffers(uint32_t rows, uint32_t dimH, bool withWeight, bool withGroupIndex)
{
    KernelBuffers buf;
    buf.rows = rows;
    buf.dimH = dimH;
    buf.gradY = reinterpret_cast<float*>(AscendC::GmAlloc(rows * dimH * sizeof(float)));
    buf.x = reinterpret_cast<float*>(AscendC::GmAlloc(rows * dimH * 2 * sizeof(float)));
    buf.gradX = reinterpret_cast<float*>(AscendC::GmAlloc(rows * dimH * 2 * sizeof(float)));
    buf.workspace = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(1));
    buf.tilingBuffer = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(sizeof(SwigluGroupQuantGradTilingData)));
    if (withWeight) {
        buf.weight = reinterpret_cast<float*>(AscendC::GmAlloc(rows * sizeof(float)));
        buf.yOrigin = reinterpret_cast<float*>(AscendC::GmAlloc(rows * dimH * sizeof(float)));
        buf.gradWeight = reinterpret_cast<float*>(AscendC::GmAlloc(rows * sizeof(float)));
    }
    if (withGroupIndex) {
        buf.groupIndex = reinterpret_cast<int64_t*>(AscendC::GmAlloc(sizeof(int64_t)));
    }
    return buf;
}

void FreeBuffers(KernelBuffers& buf)
{
    AscendC::GmFree(buf.gradY);
    AscendC::GmFree(buf.x);
    AscendC::GmFree(buf.gradX);
    AscendC::GmFree(buf.workspace);
    AscendC::GmFree(buf.tilingBuffer);
    if (buf.weight != nullptr) {
        AscendC::GmFree(buf.weight);
        AscendC::GmFree(buf.yOrigin);
        AscendC::GmFree(buf.gradWeight);
    }
    if (buf.groupIndex != nullptr) {
        AscendC::GmFree(buf.groupIndex);
    }
}

void ExecuteKernel(KernelBuffers& buf, float clampLimit)
{
    const bool hasClamp = clampLimit > 0.0f;
    InitTiling(reinterpret_cast<SwigluGroupQuantGradTilingData*>(buf.tilingBuffer), buf.rows, buf.dimH,
               hasClamp ? 1U : 0U, clampLimit, buf.weight != nullptr ? 1U : 0U, buf.yOrigin != nullptr ? 1U : 0U,
               buf.groupIndex != nullptr ? 1U : 0U, buf.groupIndex != nullptr ? 1U : 0U);
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(RunKernel, 1, reinterpret_cast<uint8_t*>(buf.gradY), reinterpret_cast<uint8_t*>(buf.x),
                reinterpret_cast<uint8_t*>(buf.weight), reinterpret_cast<uint8_t*>(buf.yOrigin),
                reinterpret_cast<uint8_t*>(buf.groupIndex), reinterpret_cast<uint8_t*>(buf.gradX),
                reinterpret_cast<uint8_t*>(buf.gradWeight), buf.workspace, buf.tilingBuffer);
}

class SwigluGroupQuantGradKernelTest : public testing::Test {};

// Baseline: gradY=1, x0=0, x1=1 -> gradX0 = silu'(0) = 0.5, gradX1 = silu(0) = 0.
TEST_F(SwigluGroupQuantGradKernelTest, fp32_basic_matches_formula)
{
    constexpr uint32_t kRows = 1;
    constexpr uint32_t kDimH = 16;
    auto buf = AllocBuffers(kRows, kDimH, false, false);
    std::fill_n(buf.gradY, kRows * kDimH, 1.0f);
    std::fill_n(buf.x, kRows * kDimH * 2, 0.0f);
    std::fill_n(buf.gradX, kRows * kDimH * 2, -1.0f);
    for (uint32_t col = 0; col < kDimH; ++col) {
        buf.x[kDimH + col] = 1.0f;
    }

    ExecuteKernel(buf, -1.0f);

    for (uint32_t col = 0; col < kDimH; ++col) {
        EXPECT_FLOAT_EQ(buf.gradX[col], 0.5f);
        EXPECT_FLOAT_EQ(buf.gradX[kDimH + col], 0.0f);
    }
    FreeBuffers(buf);
}

// x0 > ~88.7 (fp32 exp overflow): naive sigmoid gives inf/inf=NaN;
// stable form gives gradX0 = 1, gradX1 = 100 (all finite).
TEST_F(SwigluGroupQuantGradKernelTest, fp32_x0_above_exp_overflow_threshold_stays_finite)
{
    constexpr uint32_t kRows = 1;
    constexpr uint32_t kDimH = 16;
    auto buf = AllocBuffers(kRows, kDimH, false, false);
    std::fill_n(buf.gradY, kRows * kDimH, 1.0f);
    std::fill_n(buf.gradX, kRows * kDimH * 2, -1.0f);
    for (uint32_t col = 0; col < kDimH; ++col) {
        buf.x[col] = 100.0f;
        buf.x[kDimH + col] = 1.0f;
    }

    ExecuteKernel(buf, -1.0f);

    for (uint32_t col = 0; col < kDimH; ++col) {
        EXPECT_FLOAT_EQ(buf.gradX[col], 1.0f);
        EXPECT_FLOAT_EQ(buf.gradX[kDimH + col], 100.0f);
    }
    FreeBuffers(buf);
}

// x0 = 1e38: same overflow path, grads stay finite (1, 1e38) like golden.
TEST_F(SwigluGroupQuantGradKernelTest, fp32_x0_1e38_stays_finite)
{
    constexpr uint32_t kRows = 1;
    constexpr uint32_t kDimH = 16;
    auto buf = AllocBuffers(kRows, kDimH, false, false);
    std::fill_n(buf.gradY, kRows * kDimH, 1.0f);
    std::fill_n(buf.gradX, kRows * kDimH * 2, -1.0f);
    for (uint32_t col = 0; col < kDimH; ++col) {
        buf.x[col] = 1e38f;
        buf.x[kDimH + col] = 1.0f;
    }

    ExecuteKernel(buf, -1.0f);

    for (uint32_t col = 0; col < kDimH; ++col) {
        EXPECT_FLOAT_EQ(buf.gradX[col], 1.0f);
        EXPECT_FLOAT_EQ(buf.gradX[kDimH + col], 1e38f);
    }
    FreeBuffers(buf);
}

// x0 = +inf: sigmoid(+inf)=1.0, so gradX1 = +inf; gradX0 = NaN since silu'(+inf)
// contains inf*0=NaN. Matches golden; pre-fix kernel gave NaN for both.
TEST_F(SwigluGroupQuantGradKernelTest, fp32_x0_pos_inf_matches_golden_special_pattern)
{
    constexpr uint32_t kRows = 1;
    constexpr uint32_t kDimH = 16;
    auto buf = AllocBuffers(kRows, kDimH, false, false);
    std::fill_n(buf.gradY, kRows * kDimH, 1.0f);
    std::fill_n(buf.gradX, kRows * kDimH * 2, -1.0f);
    for (uint32_t col = 0; col < kDimH; ++col) {
        buf.x[col] = std::numeric_limits<float>::infinity();
        buf.x[kDimH + col] = 1.0f;
    }

    ExecuteKernel(buf, -1.0f);

    for (uint32_t col = 0; col < kDimH; ++col) {
        EXPECT_TRUE(std::isnan(buf.gradX[col]));
        EXPECT_TRUE(std::isinf(buf.gradX[kDimH + col]));
        EXPECT_GT(buf.gradX[kDimH + col], 0.0f);
    }
    FreeBuffers(buf);
}

// x0 = -inf: sigmoid(-inf)=0, silu and silu' hit inf*0 / 0*inf = NaN, both grads NaN.
TEST_F(SwigluGroupQuantGradKernelTest, fp32_x0_neg_inf_propagates_nan_like_golden)
{
    constexpr uint32_t kRows = 1;
    constexpr uint32_t kDimH = 16;
    auto buf = AllocBuffers(kRows, kDimH, false, false);
    std::fill_n(buf.gradY, kRows * kDimH, 1.0f);
    std::fill_n(buf.gradX, kRows * kDimH * 2, -1.0f);
    for (uint32_t col = 0; col < kDimH; ++col) {
        buf.x[col] = -std::numeric_limits<float>::infinity();
        buf.x[kDimH + col] = 1.0f;
    }

    ExecuteKernel(buf, -1.0f);

    for (uint32_t col = 0; col < kDimH; ++col) {
        EXPECT_TRUE(std::isnan(buf.gradX[col]));
        EXPECT_TRUE(std::isnan(buf.gradX[kDimH + col]));
    }
    FreeBuffers(buf);
}

// x0 = NaN: all outputs NaN.
TEST_F(SwigluGroupQuantGradKernelTest, fp32_x0_nan_propagates_nan)
{
    constexpr uint32_t kRows = 1;
    constexpr uint32_t kDimH = 16;
    auto buf = AllocBuffers(kRows, kDimH, false, false);
    std::fill_n(buf.gradY, kRows * kDimH, 1.0f);
    std::fill_n(buf.gradX, kRows * kDimH * 2, -1.0f);
    for (uint32_t col = 0; col < kDimH; ++col) {
        buf.x[col] = std::numeric_limits<float>::quiet_NaN();
        buf.x[kDimH + col] = 1.0f;
    }

    ExecuteKernel(buf, -1.0f);

    for (uint32_t col = 0; col < kDimH; ++col) {
        EXPECT_TRUE(std::isnan(buf.gradX[col]));
        EXPECT_TRUE(std::isnan(buf.gradX[kDimH + col]));
    }
    FreeBuffers(buf);
}

// x = +inf with large clamp (65504): clamp caps x at 65504
// whose exp still overflows (pre-fix NaN); masks zero both grads. dimH=64 satisfies
// the CPU-debug-only 256B alignment assert of CompareScalar.
TEST_F(SwigluGroupQuantGradKernelTest, fp32_pos_inf_with_large_clamp_limit_masks_to_zero)
{
    constexpr uint32_t kRows = 1;
    constexpr uint32_t kDimH = 64;
    constexpr float kClampLimit = 65504.0f;
    auto buf = AllocBuffers(kRows, kDimH, false, false);
    std::fill_n(buf.gradY, kRows * kDimH, 1.0f);
    std::fill_n(buf.gradX, kRows * kDimH * 2, -1.0f);
    for (uint32_t col = 0; col < kDimH; ++col) {
        buf.x[col] = std::numeric_limits<float>::infinity();
        buf.x[kDimH + col] = std::numeric_limits<float>::infinity();
    }

    ExecuteKernel(buf, kClampLimit);

    for (uint32_t col = 0; col < kDimH; ++col) {
        EXPECT_FLOAT_EQ(buf.gradX[col], 0.0f);
        EXPECT_FLOAT_EQ(buf.gradX[kDimH + col], 0.0f);
    }
    FreeBuffers(buf);
}

// Optional inputs + row mask: gradWeight = sum(gradY*yOrigin) for rows < trunc,
// exact 0 beyond; gradX likewise zeroed.
TEST_F(SwigluGroupQuantGradKernelTest, fp32_weight_yorigin_groupindex_row_masking)
{
    constexpr uint32_t kRows = 4;
    constexpr uint32_t kDimH = 16;
    constexpr int64_t kValidRows = 2;
    auto buf = AllocBuffers(kRows, kDimH, true, true);
    std::fill_n(buf.gradY, kRows * kDimH, 1.0f);
    std::fill_n(buf.weight, kRows, 1.0f);
    std::fill_n(buf.yOrigin, kRows * kDimH, 2.0f);
    std::fill_n(buf.gradX, kRows * kDimH * 2, -1.0f);
    std::fill_n(buf.gradWeight, kRows, -1.0f);
    for (uint32_t row = 0; row < kRows; ++row) {
        for (uint32_t col = 0; col < kDimH; ++col) {
            buf.x[row * kDimH * 2 + col] = 0.0f;
            buf.x[row * kDimH * 2 + kDimH + col] = 1.0f;
        }
    }
    buf.groupIndex[0] = kValidRows;

    ExecuteKernel(buf, -1.0f);

    for (uint32_t row = 0; row < kRows; ++row) {
        const bool valid = row < static_cast<uint32_t>(kValidRows);
        for (uint32_t col = 0; col < kDimH; ++col) {
            EXPECT_FLOAT_EQ(buf.gradX[row * kDimH * 2 + col], valid ? 0.5f : 0.0f);
            EXPECT_FLOAT_EQ(buf.gradX[row * kDimH * 2 + kDimH + col], 0.0f);
        }
        EXPECT_FLOAT_EQ(buf.gradWeight[row], valid ? static_cast<float>(2 * kDimH) : 0.0f);
    }
    FreeBuffers(buf);
}

} // namespace
