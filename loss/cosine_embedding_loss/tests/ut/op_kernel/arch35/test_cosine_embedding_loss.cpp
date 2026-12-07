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
 * \file test_cosine_embedding_loss.cpp
 * \brief CosineEmbeddingLoss arch35 kernel UT.
 */

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "tikicpulib.h"

#include "../cosine_embedding_loss_tiling_def.h"
#include "../../../../op_kernel/arch35/cosine_embedding_loss.cpp"

namespace {
constexpr uint64_t WORKSPACE_SIZE = 32ULL * 1024ULL * 1024ULL;

int64_t Product(const std::vector<int64_t>& dims)
{
    int64_t result = 1;
    for (auto dim : dims) {
        result *= dim;
    }
    return result;
}

void FillStrides(int64_t dst[COSINE_EMBEDDING_LOSS_MAX_RANK], const std::vector<int64_t>& src)
{
    for (size_t i = 0; i < src.size(); ++i) {
        dst[i] = src[i];
    }
}

void FillCosineTiling(CosineEmbeddingLossTilingData& tilingData, const std::vector<int64_t>& outputShape,
                      int64_t reduceDim, const std::vector<int64_t>& x1OutStrides,
                      const std::vector<int64_t>& x2OutStrides, const std::vector<int64_t>& targetOutStrides,
                      int64_t x1ReduceStride, int64_t x2ReduceStride, uint32_t reduction, float margin,
                      uint32_t fastPath, int64_t featureTile, int64_t ubTileRows = 1, int64_t x1Num = 0,
                      int64_t x2Num = 0, int64_t targetNum = 0)
{
    tilingData = {};
    tilingData.n = Product(outputShape);
    tilingData.d = reduceDim;
    tilingData.dAlign = ((reduceDim + 15) / 16) * 16;
    tilingData.x1Num = x1Num;
    tilingData.x2Num = x2Num;
    tilingData.targetNum = targetNum;
    tilingData.rowsPerCore = tilingData.n;
    tilingData.tailRows = tilingData.n;
    tilingData.usedCoreNum = 1;
    tilingData.ubTileRows = ubTileRows;
    tilingData.featureTile = featureTile;
    tilingData.reduceTmpBytes = 0;
    tilingData.reduction = reduction;
    tilingData.fastPath = fastPath;
    tilingData.outputRank = static_cast<uint32_t>(outputShape.size());
    tilingData.xBroadcastRank = static_cast<uint32_t>(outputShape.size() + 1);
    tilingData.margin = margin;
    tilingData.meanCoef = (reduction == 2) ? (1.0f / static_cast<float>(tilingData.n)) : 1.0f;
    tilingData.eps = 1e-12f;
    FillStrides(tilingData.outputShape, outputShape);
    FillStrides(tilingData.x1OutStrides, x1OutStrides);
    FillStrides(tilingData.x2OutStrides, x2OutStrides);
    FillStrides(tilingData.targetOutStrides, targetOutStrides);
    tilingData.x1ReduceStride = x1ReduceStride;
    tilingData.x2ReduceStride = x2ReduceStride;
}

void RunCosineKernel(const std::vector<float>& x1Host, const std::vector<float>& x2Host,
                     const std::vector<float>& targetHost, const std::vector<int64_t>& outputShape, int64_t reduceDim,
                     const std::vector<int64_t>& x1OutStrides, const std::vector<int64_t>& x2OutStrides,
                     const std::vector<int64_t>& targetOutStrides, int64_t x1ReduceStride, int64_t x2ReduceStride,
                     uint32_t reduction, float margin, std::vector<float>& yHost,
                     uint32_t fastPath = COSINE_EMBEDDING_LOSS_GENERIC_PATH, int64_t featureTile = 0,
                     int64_t ubTileRows = 1, uint32_t blockDim = 1)
{
    const size_t x1Bytes = x1Host.size() * sizeof(float);
    const size_t x2Bytes = x2Host.size() * sizeof(float);
    const size_t targetBytes = targetHost.size() * sizeof(float);
    const size_t outputBytes = yHost.size() * sizeof(float);
    const size_t tilingBytes = sizeof(CosineEmbeddingLossTilingData);

    auto* x1 = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(x1Bytes));
    auto* x2 = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(x2Bytes));
    auto* target = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(targetBytes));
    auto* y = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(outputBytes));
    auto* workspace = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(WORKSPACE_SIZE));
    auto* tiling = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(tilingBytes));

    std::memcpy(x1, x1Host.data(), x1Bytes);
    std::memcpy(x2, x2Host.data(), x2Bytes);
    std::memcpy(target, targetHost.data(), targetBytes);
    std::memcpy(y, yHost.data(), outputBytes);
    std::memset(workspace, 0, WORKSPACE_SIZE);

    auto* tilingData = reinterpret_cast<CosineEmbeddingLossTilingData*>(tiling);
    FillCosineTiling(*tilingData, outputShape, reduceDim, x1OutStrides, x2OutStrides, targetOutStrides, x1ReduceStride,
                     x2ReduceStride, reduction, margin, fastPath, featureTile, ubTileRows,
                     static_cast<int64_t>(x1Host.size()), static_cast<int64_t>(x2Host.size()),
                     static_cast<int64_t>(targetHost.size()));

    tilingData->usedCoreNum = blockDim;
    tilingData->rowsPerCore = (tilingData->n + blockDim - 1) / blockDim;
    tilingData->tailRows = tilingData->n - tilingData->rowsPerCore * (blockDim - 1);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(0);
    ICPU_RUN_KF(cosine_embedding_loss, blockDim, x1, x2, target, y, workspace, tiling);

    std::memcpy(yHost.data(), y, outputBytes);

    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(target);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
} // namespace

class CosineEmbeddingLossArch35Kernel : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "CosineEmbeddingLossArch35Kernel SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "CosineEmbeddingLossArch35Kernel TearDown" << std::endl; }
};

TEST_F(CosineEmbeddingLossArch35Kernel, contiguous_feature_tile_boundaries)
{
    for (int64_t features : {3, 64, 65}) {
        SCOPED_TRACE(features);
        std::vector<float> x1(3 * features);
        std::vector<float> x2(3 * features);
        for (int64_t row = 0; row < 3; ++row) {
            for (int64_t feature = 0; feature < features; ++feature) {
                const int64_t index = row * features + feature;
                x1[index] = static_cast<float>(feature % 7 - 3) * 0.25f + static_cast<float>(row + 1) * 0.5f;
                x2[index] = static_cast<float>(feature % 5 - 2) * 0.5f + static_cast<float>(row) * 0.25f;
            }
            const int64_t last = (row + 1) * features - 1;
            x1[last] = 8.0f + 2.0f * static_cast<float>(row);
            x2[last] = row == 1 ? 7.0f : -6.0f;
        }
        const std::vector<float> target = {1.0f, -1.0f, 0.0f};
        std::vector<float> y(3, -99.0f);
        RunCosineKernel(x1, x2, target, {3}, features, {features}, {features}, {1}, 1, 1,
                        COSINE_EMBEDDING_LOSS_REDUCTION_NONE, 0.25f, y, COSINE_EMBEDDING_LOSS_CONTIG_2D_PATH, 64, 2);
        for (int64_t row = 0; row < 3; ++row) {
            SCOPED_TRACE(row);
            double dot = 0.0;
            double norm1 = 0.0;
            double norm2 = 0.0;
            for (int64_t feature = 0; feature < features; ++feature) {
                const double a = x1[row * features + feature];
                const double b = x2[row * features + feature];
                dot += a * b;
                norm1 += a * a;
                norm2 += b * b;
            }
            const double cosine = dot / (std::sqrt(norm1 + 1e-12) * std::sqrt(norm2 + 1e-12));
            const double expected = target[row] == 1.0f ? 1.0 - cosine :
                                                          (target[row] == -1.0f ? std::max(0.0, cosine - 0.25) : 0.0);
            EXPECT_NEAR(y[row], expected, 1e-5);
        }
    }
}

TEST_F(CosineEmbeddingLossArch35Kernel, nonfinite_margin_attribute)
{
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> x = {1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f};
    const std::vector<float> target = {1.0f, -1.0f, 0.0f};
    for (float margin : {inf, -inf, nan}) {
        SCOPED_TRACE(margin);
        for (uint32_t path : {COSINE_EMBEDDING_LOSS_GENERIC_PATH, COSINE_EMBEDDING_LOSS_CONTIG_2D_PATH}) {
            SCOPED_TRACE(path);
            std::vector<float> y(3, -99.0f);
            RunCosineKernel(x, x, target, {3}, 2, {2}, {2}, {1}, 1, 1, COSINE_EMBEDDING_LOSS_REDUCTION_NONE, margin, y,
                            path, 64, 2);
            EXPECT_NEAR(y[0], 0.0f, 1e-5f);
            if (std::isnan(margin)) {
                EXPECT_TRUE(std::isnan(y[1]));
            } else if (margin < 0.0f) {
                EXPECT_EQ(y[1], inf);
            } else {
                EXPECT_FLOAT_EQ(y[1], 0.0f);
            }
            EXPECT_FLOAT_EQ(y[2], 0.0f);
        }
    }
}

TEST_F(CosineEmbeddingLossArch35Kernel, finite_margin_outside_advisory_range)
{
    const std::vector<float> x = {1.0f, 0.0f};
    const std::vector<float> target = {-1.0f};
    for (float margin : {-2.0f, 2.0f}) {
        SCOPED_TRACE(margin);
        std::vector<float> y(1, -99.0f);
        RunCosineKernel(x, x, target, {1}, 2, {2}, {2}, {0}, 1, 1, COSINE_EMBEDDING_LOSS_REDUCTION_NONE, margin, y);
        EXPECT_NEAR(y[0], margin < 0.0f ? 3.0f : 0.0f, 1e-5f);
    }
}

TEST_F(CosineEmbeddingLossArch35Kernel, none_fp32_two_rows)
{
    std::vector<float> x1 = {1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f};
    std::vector<float> x2 = {1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f};
    std::vector<float> target = {1.0f, -1.0f};
    std::vector<float> y(2, 0.0f);

    RunCosineKernel(x1, x2, target, {2}, 3, {3}, {3}, {1}, 1, 1, 0, 0.2f, y);

    EXPECT_NEAR(y[0], 0.0f, 1e-4f);
    EXPECT_NEAR(y[1], 0.8f, 1e-4f);
}

TEST_F(CosineEmbeddingLossArch35Kernel, mean_fp32_two_rows)
{
    std::vector<float> x1 = {1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f};
    std::vector<float> x2 = {1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f};
    std::vector<float> target = {1.0f, -1.0f};
    std::vector<float> y(1, 0.0f);

    RunCosineKernel(x1, x2, target, {2}, 3, {3}, {3}, {1}, 1, 1, 2, 0.2f, y);

    EXPECT_NEAR(y[0], 0.4f, 1e-4f);
}

TEST_F(CosineEmbeddingLossArch35Kernel, none_fp32_ignores_non_pm_one_target)
{
    std::vector<float> x1 = {
        1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f,
    };
    std::vector<float> x2 = {
        0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 0.0f,
    };
    std::vector<float> target = {2.0f, 0.0f, -2.0f, 1.0f};
    std::vector<float> y(4, 0.0f);

    RunCosineKernel(x1, x2, target, {4}, 2, {2}, {2}, {1}, 1, 1, 0, 0.2f, y);

    EXPECT_NEAR(y[0], 0.0f, 1e-4f);
    EXPECT_NEAR(y[1], 0.0f, 1e-4f);
    EXPECT_NEAR(y[2], 0.0f, 1e-4f);
    EXPECT_NEAR(y[3], 0.0f, 1e-4f);
}

TEST_F(CosineEmbeddingLossArch35Kernel, none_fp32_axis1_3d)
{
    std::vector<float> x1 = {
        1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f,
    };
    std::vector<float> x2 = x1;
    std::vector<float> target = {1.0f, -1.0f, 2.0f, 1.0f};
    std::vector<float> y(4, 0.0f);

    RunCosineKernel(x1, x2, target, {2, 2}, 3, {6, 1}, {6, 1}, {2, 1}, 2, 2, 0, 0.2f, y);

    EXPECT_NEAR(y[0], 0.0f, 1e-4f);
    EXPECT_NEAR(y[1], 0.8f, 1e-4f);
    EXPECT_NEAR(y[2], 0.0f, 1e-4f);
    EXPECT_NEAR(y[3], 0.0f, 1e-4f);
}

TEST_F(CosineEmbeddingLossArch35Kernel, none_fp32_broadcast_x_and_target)
{
    std::vector<float> x1(6, 1.0f);            // shape [1, 3, 2]
    std::vector<float> x2(6, 1.0f);            // shape [2, 3, 1]
    std::vector<float> target = {1.0f, -1.0f}; // shape [2], broadcasts on output's last dim
    std::vector<float> y(4, 0.0f);

    RunCosineKernel(x1, x2, target, {2, 2}, 3, {0, 1}, {3, 0}, {0, 1}, 2, 1, 0, 0.2f, y);

    EXPECT_NEAR(y[0], 0.0f, 1e-4f);
    EXPECT_NEAR(y[1], 0.8f, 1e-4f);
    EXPECT_NEAR(y[2], 0.0f, 1e-4f);
    EXPECT_NEAR(y[3], 0.8f, 1e-4f);
}

TEST_F(CosineEmbeddingLossArch35Kernel, fast_none_fp32_feature_tail)
{
    constexpr int64_t featureSize = 70;
    std::vector<float> x1(2 * featureSize, 0.0f);
    std::vector<float> x2(2 * featureSize, 0.0f);
    x1[0] = 1.0f;
    x2[0] = 1.0f;
    x1[featureSize] = 1.0f;
    x2[featureSize + 1] = 1.0f;
    std::vector<float> target = {1.0f, -1.0f};
    std::vector<float> y(2, 0.0f);

    RunCosineKernel(x1, x2, target, {2}, featureSize, {featureSize}, {featureSize}, {1}, 1, 1, 0, 0.2f, y,
                    COSINE_EMBEDDING_LOSS_CONTIG_2D_PATH, 64);

    EXPECT_NEAR(y[0], 0.0f, 1e-4f);
    EXPECT_NEAR(y[1], 0.0f, 1e-4f);
}

TEST_F(CosineEmbeddingLossArch35Kernel, fast_sum_and_mean_fp32)
{
    constexpr int64_t featureSize = 70;
    std::vector<float> x1(2 * featureSize, 0.0f);
    std::vector<float> x2(2 * featureSize, 0.0f);
    x1[0] = 1.0f;
    x2[0] = 1.0f;
    x1[featureSize] = 1.0f;
    x2[featureSize] = 1.0f;
    std::vector<float> target = {1.0f, -1.0f};
    std::vector<float> sumY(1, 0.0f);
    std::vector<float> meanY(1, 0.0f);

    RunCosineKernel(x1, x2, target, {2}, featureSize, {featureSize}, {featureSize}, {1}, 1, 1, 1, 0.2f, sumY,
                    COSINE_EMBEDDING_LOSS_CONTIG_2D_PATH, 64);
    RunCosineKernel(x1, x2, target, {2}, featureSize, {featureSize}, {featureSize}, {1}, 1, 1, 2, 0.2f, meanY,
                    COSINE_EMBEDDING_LOSS_CONTIG_2D_PATH, 64);

    EXPECT_NEAR(sumY[0], 0.8f, 1e-4f);
    EXPECT_NEAR(meanY[0], 0.4f, 1e-4f);
}

TEST_F(CosineEmbeddingLossArch35Kernel, sum_fp32_multi_row_tiles)
{
    std::vector<float> x1(5 * 3, 1.0f);
    std::vector<float> x2(5 * 3, 1.0f);
    std::vector<float> target = {1.0f, -1.0f, 1.0f, -1.0f, 0.0f};
    std::vector<float> y(1, 0.0f);

    RunCosineKernel(x1, x2, target, {5}, 3, {3}, {3}, {1}, 1, 1, 1, 0.2f, y, COSINE_EMBEDDING_LOSS_GENERIC_PATH, 0, 2);

    EXPECT_NEAR(y[0], 1.6f, 1e-4f);
}

TEST_F(CosineEmbeddingLossArch35Kernel, const_reduction_path_writes_scaled_sum)
{
    std::vector<float> x1(4 * 3, 1.0f);
    std::vector<float> x2(4 * 3, 1.0f);
    std::vector<float> target(4, -1.0f);
    std::vector<float> y(1, 0.0f);

    RunCosineKernel(x1, x2, target, {4}, 3, {3}, {3}, {1}, 1, 1, 1, 0.2f, y, COSINE_EMBEDDING_LOSS_CONST_REDUCTION_PATH,
                    0, 2);

    EXPECT_NEAR(y[0], 3.2f, 1e-4f);
}

TEST_F(CosineEmbeddingLossArch35Kernel, const_reduction_path_falls_back_for_nonconstant_input)
{
    std::vector<float> x1 = {1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f};
    std::vector<float> x2 = x1;
    std::vector<float> target = {1.0f, -1.0f};
    std::vector<float> y(1, 0.0f);

    RunCosineKernel(x1, x2, target, {2}, 3, {3}, {3}, {1}, 1, 1, 1, 0.2f, y,
                    COSINE_EMBEDDING_LOSS_CONST_REDUCTION_PATH);

    EXPECT_NEAR(y[0], 0.8f, 1e-4f);
}

TEST_F(CosineEmbeddingLossArch35Kernel, reduction_fast_path_n_boundary_sum_and_mean)
{
    const int64_t threshold = COSINE_EMBEDDING_LOSS_CONST_REDUCTION_MIN_N;
    const std::vector<float> x1(2, 1.0f);
    const std::vector<float> x2(2, 1.0f);
    for (int64_t n : {threshold - 1, threshold, threshold + 1}) {
        const std::vector<float> target(n, -1.0f);
        for (uint32_t reduction : {COSINE_EMBEDDING_LOSS_REDUCTION_SUM, COSINE_EMBEDDING_LOSS_REDUCTION_MEAN}) {
            SCOPED_TRACE(std::to_string(n) + " " + std::to_string(reduction));
            const uint32_t path = n < threshold ? COSINE_EMBEDDING_LOSS_GENERIC_PATH :
                                                  COSINE_EMBEDDING_LOSS_CONST_REDUCTION_PATH;
            std::vector<float> y(1, -1.0f);
            RunCosineKernel(x1, x2, target, {1, n}, 2, {0, 0}, {0, 0}, {0, 1}, 1, 1, reduction, 0.25f, y, path);
            const float expected = reduction == COSINE_EMBEDDING_LOSS_REDUCTION_SUM ? 0.75f * n : 0.75f;
            EXPECT_NEAR(y[0], expected, reduction == COSINE_EMBEDDING_LOSS_REDUCTION_SUM ? 0.25f : 1e-6f);
        }
    }
}

TEST_F(CosineEmbeddingLossArch35Kernel, sorted_stats_boundary_nonuniform_sum_and_mean)
{
    const int64_t limit = COSINE_EMBEDDING_LOSS_MAX_SORTED_STATS;
    const std::vector<float> target = {-1.0f};
    for (int64_t columns : {limit - 1, limit, limit + 1}) {
        // The tiling UT checks the million-row gate; keep the scalar fallback small in CPU simulation.
        constexpr int64_t rows = 7;
        std::vector<float> x1(rows);
        std::vector<float> x2(2 * columns);
        for (int64_t row = 0; row < rows; ++row) {
            x1[row] = static_cast<float>(row % 7 - 3) * 0.25f;
        }
        double expectedSum = 0.0;
        for (int64_t col = 0; col < columns; ++col) {
            const double b0 = 0.5 + static_cast<double>(col % 5) * 0.125;
            const double b1 = -0.75 + static_cast<double>(col % 7) * 0.25;
            x2[2 * col] = static_cast<float>(b0);
            x2[2 * col + 1] = static_cast<float>(b1);
            for (const double a : x1) {
                const double cosine = a * (b0 + b1) /
                                      (std::sqrt(2.0 * a * a + 1e-12) * std::sqrt(b0 * b0 + b1 * b1 + 1e-12));
                expectedSum += std::max(0.0, cosine - 0.25);
            }
        }
        for (uint32_t reduction : {COSINE_EMBEDDING_LOSS_REDUCTION_SUM, COSINE_EMBEDDING_LOSS_REDUCTION_MEAN}) {
            SCOPED_TRACE(std::to_string(columns) + " " + std::to_string(reduction));
            const uint32_t path = columns <= limit ? COSINE_EMBEDDING_LOSS_FEATURE_BROADCAST_REDUCTION_PATH :
                                                     COSINE_EMBEDDING_LOSS_CONST_REDUCTION_PATH;
            std::vector<float> y(1, -1.0f);
            RunCosineKernel(x1, x2, target, {columns, rows}, 2, {0, 1}, {2, 0}, {0, 0}, 0, 1, reduction, 0.25f, y,
                            path);
            const double expected = reduction == COSINE_EMBEDDING_LOSS_REDUCTION_SUM ? expectedSum :
                                                                                       expectedSum / (columns * rows);
            EXPECT_NEAR(y[0], expected, std::max(1e-5, std::abs(expected) * 1e-5));
        }
    }
}

TEST_F(CosineEmbeddingLossArch35Kernel, feature_broadcast_reduction_matches_generic_sum)
{
    // x1 shape [shared=3, u=4], x2 shape [v=2, d=2, shared=3].
    std::vector<float> x1 = {
        -0.5f, 0.2f, 0.8f, -0.1f, 0.4f, -0.7f, 0.05f, 0.9f, -0.3f, 0.6f, -0.8f, 0.15f,
    };
    std::vector<float> x2 = {
        -0.2f, 0.3f, -0.6f, -0.4f, -0.5f, 0.7f, 0.9f, -0.1f, 0.2f, 0.5f, -0.8f, -0.3f,
    };
    std::vector<float> target = {-1.0f};
    std::vector<float> genericY(1, 0.0f);
    std::vector<float> fastY(1, 0.0f);

    RunCosineKernel(x1, x2, target, {2, 3, 4}, 2, {0, 4, 1}, {6, 1, 0}, {0, 0, 0}, 0, 3, 1, -0.25f, genericY,
                    COSINE_EMBEDDING_LOSS_GENERIC_PATH);
    RunCosineKernel(x1, x2, target, {2, 3, 4}, 2, {0, 4, 1}, {6, 1, 0}, {0, 0, 0}, 0, 3, 1, -0.25f, fastY,
                    COSINE_EMBEDDING_LOSS_FEATURE_BROADCAST_REDUCTION_PATH);

    EXPECT_NEAR(fastY[0], genericY[0], 1e-4f);
}

TEST_F(CosineEmbeddingLossArch35Kernel, feature_broadcast_reduction_falls_back_for_non_negative_target)
{
    std::vector<float> x1 = {
        -0.5f, 0.2f, 0.8f, -0.1f, 0.4f, -0.7f, 0.05f, 0.9f, -0.3f, 0.6f, -0.8f, 0.15f,
    };
    std::vector<float> x2 = {
        -0.2f, 0.3f, -0.6f, -0.4f, -0.5f, 0.7f, 0.9f, -0.1f, 0.2f, 0.5f, -0.8f, -0.3f,
    };
    std::vector<float> target = {
        -1.0f, 1.0f, -1.0f, 1.0f,  -1.0f, -1.0f, 1.0f, -1.0f, 1.0f,  -1.0f, -1.0f, 1.0f,
        -1.0f, 1.0f, -1.0f, -1.0f, 1.0f,  -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, 1.0f,  -1.0f,
    };
    std::vector<float> genericY(1, 0.0f);
    std::vector<float> fallbackY(1, 0.0f);

    RunCosineKernel(x1, x2, target, {2, 3, 4}, 2, {0, 4, 1}, {6, 1, 0}, {12, 4, 1}, 0, 3, 1, -0.25f, genericY,
                    COSINE_EMBEDDING_LOSS_GENERIC_PATH);
    RunCosineKernel(x1, x2, target, {2, 3, 4}, 2, {0, 4, 1}, {6, 1, 0}, {12, 4, 1}, 0, 3, 1, -0.25f, fallbackY,
                    COSINE_EMBEDDING_LOSS_FEATURE_BROADCAST_REDUCTION_PATH);

    EXPECT_NEAR(fallbackY[0], genericY[0], 1e-4f);
}

TEST_F(CosineEmbeddingLossArch35Kernel, feature_broadcast_reduction_includes_every_x1_value)
{
    constexpr int64_t hugeX1Count = (int64_t{1} << 20) + 1;
    std::vector<float> x1(hugeX1Count, 0.0f);
    for (int64_t i = 1; i < hugeX1Count; i += 2) {
        x1[i] = 1.0f;
    }
    std::vector<float> x2 = {1.0f, 1.0f, -1.0f, -1.0f};
    std::vector<float> target = {-1.0f};
    std::vector<float> y(1, 0.0f);

    RunCosineKernel(x1, x2, target, {2, hugeX1Count}, 2, {0, 1}, {2, 0}, {0, 0}, 0, 1, 1, 0.2f, y,
                    COSINE_EMBEDDING_LOSS_FEATURE_BROADCAST_REDUCTION_PATH);

    EXPECT_NEAR(y[0], 0.8f * static_cast<float>(hugeX1Count / 2), 0.25f);
}

TEST_F(CosineEmbeddingLossArch35Kernel, feature_broadcast_reduction_includes_every_shared_group)
{
    constexpr int64_t sharedCount = (int64_t{1} << 20) + 1;
    std::vector<float> x1(sharedCount * 2, 0.0f);
    for (int64_t i = 1; i < sharedCount; i += 2) {
        x1[2 * i] = 1.0f;
        x1[2 * i + 1] = 1.0f;
    }
    std::vector<float> x2(sharedCount * 4, 1.0f);
    std::vector<float> target = {-1.0f};
    std::vector<float> y(1, 0.0f);

    RunCosineKernel(x1, x2, target, {sharedCount, 2, 2}, 2, {2, 1, 0}, {4, 0, 1}, {0, 0, 0}, 0, 2, 1, 0.2f, y,
                    COSINE_EMBEDDING_LOSS_FEATURE_BROADCAST_REDUCTION_PATH);

    EXPECT_NEAR(y[0], 3.2f * static_cast<float>(sharedCount / 2), 1.0f);
}

TEST_F(CosineEmbeddingLossArch35Kernel, fast_none_fp32_multi_row_tiles)
{
    std::vector<float> x1(5 * 70, 0.0f);
    std::vector<float> x2(5 * 70, 0.0f);
    x1[0] = 1.0f;
    x2[0] = 1.0f;
    x1[70] = 1.0f;
    x2[70] = 1.0f;
    x1[140] = 1.0f;
    x2[140] = 1.0f;
    x1[210] = 1.0f;
    x2[210] = 1.0f;
    x1[280] = 1.0f;
    x2[280] = 1.0f;
    std::vector<float> target = {1.0f, -1.0f, 1.0f, -1.0f, 1.0f};
    std::vector<float> y(5, 0.0f);

    RunCosineKernel(x1, x2, target, {5}, 70, {70}, {70}, {1}, 1, 1, 0, 0.2f, y, COSINE_EMBEDDING_LOSS_CONTIG_2D_PATH,
                    64, 2);

    EXPECT_NEAR(y[0], 0.0f, 1e-4f);
    EXPECT_NEAR(y[1], 0.8f, 1e-4f);
    EXPECT_NEAR(y[2], 0.0f, 1e-4f);
    EXPECT_NEAR(y[3], 0.8f, 1e-4f);
    EXPECT_NEAR(y[4], 0.0f, 1e-4f);
}

TEST_F(CosineEmbeddingLossArch35Kernel, none_fp32_nan_inf_semantics)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    std::vector<float> x1 = {nan, 0.0f, inf, 0.0f, nan, 0.0f};
    std::vector<float> x2 = {1.0f, 0.0f, inf, 0.0f, 1.0f, 0.0f};
    std::vector<float> target = {-1.0f, 1.0f, 0.0f};
    std::vector<float> y(3, 1.0f);

    RunCosineKernel(x1, x2, target, {3}, 2, {2}, {2}, {1}, 1, 1, 0, 0.2f, y);

    EXPECT_TRUE(std::isnan(y[0]));
    EXPECT_TRUE(std::isnan(y[1]));
    EXPECT_FLOAT_EQ(y[2], 0.0f);
}

TEST_F(CosineEmbeddingLossArch35Kernel, fast_sum_fp32_nan_propagates)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> x1(64, 0.0f);
    std::vector<float> x2(64, 0.0f);
    x1[0] = nan;
    x2[0] = 1.0f;
    std::vector<float> target = {-1.0f};
    std::vector<float> y(1, 0.0f);

    RunCosineKernel(x1, x2, target, {1}, 64, {64}, {64}, {0}, 1, 1, 1, 0.2f, y, COSINE_EMBEDDING_LOSS_CONTIG_2D_PATH,
                    64);

    EXPECT_TRUE(std::isnan(y[0]));
}

TEST_F(CosineEmbeddingLossArch35Kernel, fast_mean_fp32_inf_produces_nan)
{
    const float inf = std::numeric_limits<float>::infinity();
    std::vector<float> x1(64, 0.0f);
    std::vector<float> x2(64, 0.0f);
    x1[0] = inf;
    x2[0] = inf;
    std::vector<float> target = {1.0f};
    std::vector<float> y(1, 0.0f);

    RunCosineKernel(x1, x2, target, {1}, 64, {64}, {64}, {0}, 1, 1, 2, 0.2f, y, COSINE_EMBEDDING_LOSS_CONTIG_2D_PATH,
                    64);

    EXPECT_TRUE(std::isnan(y[0]));
}

TEST_F(CosineEmbeddingLossArch35Kernel, generic_none_batched_output_with_tail_and_mixed_labels)
{
    constexpr int64_t width = 2051;
    std::vector<float> x1(2 * width, 0.0f);
    const std::vector<float> x2 = {1.0f, 0.0f};
    std::vector<float> target(width);
    std::vector<float> y(width, -99.0f);
    const float labels[] = {1.0f, -1.0f, 0.0f};
    const float expected[] = {1.0f, 0.25f, 0.0f};
    for (int64_t row = 0; row < width; ++row) {
        x1[width + row] = 1.0f;
        target[row] = labels[row % 3];
    }

    RunCosineKernel(x1, x2, target, {1, width}, 2, {0, 1}, {0, 0}, {0, 1}, width, 1,
                    COSINE_EMBEDDING_LOSS_REDUCTION_NONE, -0.25f, y);
    for (int64_t row = 0; row < width; ++row) {
        EXPECT_FLOAT_EQ(y[row], expected[row % 3]) << row;
    }
}

TEST_F(CosineEmbeddingLossArch35Kernel, generic_none_small_nonfinite_invalid_labels_write_all_zeros)
{
    constexpr int64_t width = 1025;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<float> x1 = {nan};
    const std::vector<float> x2(width, 1.0f);
    const std::vector<float> target = {0.0f, nan, inf, -inf};
    std::vector<float> y(4 * width, -99.0f);

    RunCosineKernel(x1, x2, target, {4, width}, 1, {0, 0}, {0, 1}, {1, 0}, 1, width,
                    COSINE_EMBEDDING_LOSS_REDUCTION_NONE, 0.5f, y);
    for (int64_t row = 0; row < 4 * width; ++row) {
        EXPECT_FLOAT_EQ(y[row], 0.0f) << row;
    }
}

TEST_F(CosineEmbeddingLossArch35Kernel, large_opposite_sign_reduction_short_circuits_to_zero)
{
    // Broadcast x1 (1, 2, 1024, 1) and x2 (1, 2, 1, 1024), then reduce feature axis 1.
    constexpr int64_t width = 1024;
    std::vector<float> x1(2 * width);
    std::vector<float> x2(2 * width);
    const std::vector<float> target = {-1.0f};
    std::vector<float> y(1, -99.0f);
    for (int64_t i = 0; i < 2 * width; ++i) {
        x1[i] = static_cast<float>(i % 7 + 1);
        x2[i] = -static_cast<float>(i % 5 + 1);
    }

    RunCosineKernel(x1, x2, target, {1, width, width}, 2, {0, 1, 0}, {0, 0, 1}, {0, 0, 0}, width, width,
                    COSINE_EMBEDDING_LOSS_REDUCTION_SUM, 0.125f, y, COSINE_EMBEDDING_LOSS_CONST_REDUCTION_PATH, 0,
                    width);
    EXPECT_FLOAT_EQ(y[0], 0.0f);
}

TEST_F(CosineEmbeddingLossArch35Kernel, large_opposite_sign_reduction_two_aivs)
{
    // Broadcast x1 (1, 2, 1024, 1) and x2 (1, 2, 1, 1024), then reduce feature axis 1.
    constexpr int64_t width = 1024;
    std::vector<float> x1(2 * width);
    std::vector<float> x2(2 * width);
    const std::vector<float> target = {-1.0f};
    std::vector<float> y(1, -99.0f);
    for (int64_t i = 0; i < 2 * width; ++i) {
        x1[i] = static_cast<float>(i % 7 + 1);
        x2[i] = -static_cast<float>(i % 5 + 1);
    }

    RunCosineKernel(x1, x2, target, {1, width, width}, 2, {0, 1, 0}, {0, 0, 1}, {0, 0, 0}, width, width,
                    COSINE_EMBEDDING_LOSS_REDUCTION_SUM, 0.125f, y, COSINE_EMBEDDING_LOSS_CONST_REDUCTION_PATH, 0,
                    width, 2);
    EXPECT_FLOAT_EQ(y[0], 0.0f);
}
