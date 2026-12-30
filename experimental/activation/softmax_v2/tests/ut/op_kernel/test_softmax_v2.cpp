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
#include <memory>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "softmax_v2_tiling_def.h"

extern "C" __global__ __aicore__ void softmax_v2(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

namespace {
auto AllocateGm(size_t bytes)
{
    return std::unique_ptr<uint8_t, decltype(&AscendC::GmFree)>(static_cast<uint8_t*>(AscendC::GmAlloc(bytes)),
                                                                AscendC::GmFree);
}

template <typename Tiling>
void CheckSoftmax(uint64_t key, uint32_t blocks, const Tiling& data, size_t rows, size_t width, size_t stride = 1)
{
    const size_t count = rows * width;
    const size_t bytes = (count * sizeof(float) + 31) / 32 * 32;
    auto x = AllocateGm(bytes);
    auto y = AllocateGm(bytes);
    auto workspace = AllocateGm(16 * 1024 * 1024);
    auto tiling = AllocateGm(sizeof(data));
    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);
    ASSERT_NE(workspace, nullptr);
    ASSERT_NE(tiling, nullptr);
    std::memcpy(tiling.get(), &data, sizeof(data));
    // Give the last element of every reduction twice the weight of its peers.
    const auto isLast = [=](size_t i) { return (i / stride) % width == width - 1; };
    auto* input = reinterpret_cast<float*>(x.get());
    for (size_t i = 0; i < count; ++i) {
        input[i] = isLast(i) ? std::log(2.0f) : 0.0f;
    }
    auto* output = reinterpret_cast<float*>(y.get());
    std::fill_n(output, count, -1.0f);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(key);
    ICPU_RUN_KF(softmax_v2, blocks, x.get(), y.get(), workspace.get(), tiling.get());

    for (size_t i = 0; i < count; ++i) {
        const float expected = (isLast(i) ? 2.0f : 1.0f) / (width + 1);
        ASSERT_NEAR(output[i], expected, 1e-6f) << "element " << i;
    }
}

TEST(softmax_v2_test, test_ar_small_r_float32)
{
    // The transpose tile is vector-aligned even when the last tile has fewer rows.
    const SoftmaxV2ArSmallRTilingData data = {32, 8, 1, 1, 64, 32, 8, 8};
    CheckSoftmax(500, 1, data, data.totalA0Len, data.totalRLen);
}

TEST(softmax_v2_test, test_ar_float32)
{
    const SoftmaxV2ARTilingData data = {4, 1024, 1024, 2, 2, 16, 64};
    CheckSoftmax(1000, 2, data, data.a, data.r);
}

TEST(softmax_v2_test, test_ar_recompute_float32)
{
    // Two full chunks fold into one basic block per row.
    const SoftmaxV2ArRecomputeTilingData data = {2, 2048, 1024, 0, 1, 2, 1, 1};
    CheckSoftmax(2000, 2, data, data.a, data.r);
}

TEST(softmax_v2_test, test_ara_float32)
{
    SoftmaxV2ARATilingData data{};
    data.totalA1Len = 2;
    data.totalRLen = 8;
    data.totalA0Len = 64;
    data.totalTiles = 2;
    data.tilesPerCore = 1;
    data.usedCoreNums = 2;
    data.a1Outer = 2;
    data.tileA1Len = 1;
    data.tileA1Tail = 2;
    data.a0Outer = 1;
    data.tileA0Len = 64;
    data.tileA0Tail = 64;
    CheckSoftmax(10000, data.usedCoreNums, data, data.totalA1Len * data.totalA0Len, data.totalRLen, data.totalA0Len);
}

TEST(softmax_v2_test, test_ara_recompute_float32)
{
    SoftmaxV2ARARecomputeTilingData data{};
    data.totalRLen = 256;
    data.totalA0Len = 16;
    data.totalTiles = 2;
    data.tilesPerCore = 1;
    data.usedCoreNums = 2;
    data.tileA0Outer = 2;
    data.tileA0Len = 8;
    data.tileA0Tail = 8;
    data.binAddRFactor = 128;
    data.binAddRLoop = 2;
    data.binAddRTotalLoop = 2;
    data.binAddRTail = 128;
    data.binAddBasicBlockLoop = 1;
    data.binAddMainFoldCount = 1;
    data.binAddCacheBufferCount = 1;
    data.binAddResultCacheID = 0;
    CheckSoftmax(20000, data.usedCoreNums, data, data.totalA0Len, data.totalRLen, data.totalA0Len);
}

TEST(softmax_v2_test, test_fast_tail_single_float32)
{
    const SoftmaxV2FixedTilingData data = {1, 137};
    CheckSoftmax(1020, 1, data, data.a, data.r);
}
} // namespace
