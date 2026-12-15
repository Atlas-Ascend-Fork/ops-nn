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
#include <memory>
#include <type_traits>
#include <vector>

#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "arch35/index_put_with_sort_v2_simd.h"

namespace {

template <typename T>
auto AllocateGm(size_t count)
{
    return std::unique_ptr<T[], decltype(&AscendC::GmFree)>(static_cast<T*>(AscendC::GmAlloc(count * sizeof(T))),
                                                            &AscendC::GmFree);
}

template <typename T, bool accumulate, bool cast>
void RunSimd(GM_ADDR output, GM_ADDR indices, GM_ADDR positions, GM_ADDR values, GM_ADDR workspace, GM_ADDR tiling)
{
    AscendC::TPipe pipe;
    using Acc = std::conditional_t<cast, float, T>;
    IndexPutWithSortV2::IndexPutWithSortV2SIMDKernel<T, int32_t, accumulate, cast, Acc> kernel(
        &pipe, reinterpret_cast<const IndexPutWithSortV2SimdTilingData*>(tiling));
    kernel.Init(output, indices, positions, values, output, workspace);
    kernel.Process();
}

template <typename T, bool accumulate, bool cast>
void CheckRepeatedIndices()
{
    constexpr int blocks = 3;
    constexpr int blockRows = 20;
    constexpr int updates = 59;
    constexpr int rows = 5;
    constexpr int cols = 256 / sizeof(T) + 1;
    // Each block loads 7 index rows at a time. Runs 1 and 2 cross blocks
    // and end in the second and third UB loads of the receiving block.
    constexpr std::array<int, 4> runEnds = {3, 30, 57, updates};
    auto output = AllocateGm<T>(rows * cols);
    auto values = AllocateGm<T>(updates * cols);
    auto indices = AllocateGm<int32_t>(updates);
    auto positions = AllocateGm<int32_t>(updates);
    auto tiling = AllocateGm<IndexPutWithSortV2SimdTilingData>(1);
    using Acc = std::conditional_t<cast, float, T>;
    constexpr int wsRowBytes = ((cols * sizeof(Acc) + 511) / 512) * 512;
    auto workspace = AllocateGm<uint8_t>(blocks * 2 * (wsRowBytes + 128));
    ASSERT_TRUE(output && values && indices && positions && tiling && workspace);

    std::vector<float> expected(rows * cols);
    for (int i = 0; i < rows * cols; ++i) {
        expected[i] = 1 + i % 5;
        output[i] = static_cast<T>(expected[i]);
    }
    for (int i = 0; i < updates * cols; ++i) {
        values[i] = static_cast<T>(1 + i % 7);
    }
    int begin = 0;
    for (size_t key = 0; key < runEnds.size(); ++key) {
        for (int i = begin; i < runEnds[key]; ++i) {
            indices[i] = key * cols;
            positions[i] = updates - 1 - i;
            for (int col = 0; col < cols; ++col) {
                const float value = static_cast<float>(values[positions[i] * cols + col]);
                if constexpr (accumulate) {
                    expected[key * cols + col] += value;
                } else if (i == begin) {
                    expected[key * cols + col] = value;
                }
            }
        }
        begin = runEnds[key];
    }

    auto& data = tiling[0];
    data.nonIndexedDimNum = 1;
    data.indexedDimSize = updates;
    data.nonIndexedDimSize = cols;
    data.indicesFactor = 16; // 8 aligned prefix entries and one lookahead leave 7 rows per load.
    data.ubFactor = cols;
    data.rowBlockFactor = blockRows;
    data.rowUseCoreNum = blocks;
    data.rowTailBlockFactor = updates - (blocks - 1) * blockRows;
    data.colBlockFactor = cols;
    data.colUseCoreNum = 1;
    data.colTailBlockFactor = cols;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF((RunSimd<T, accumulate, cast>), blocks, reinterpret_cast<GM_ADDR>(output.get()),
                reinterpret_cast<GM_ADDR>(indices.get()), reinterpret_cast<GM_ADDR>(positions.get()),
                reinterpret_cast<GM_ADDR>(values.get()), workspace.get(), reinterpret_cast<GM_ADDR>(tiling.get()));
    for (int i = 0; i < rows * cols; ++i) {
        ASSERT_EQ(static_cast<float>(output[i]), expected[i]) << "row " << i / cols << ", column " << i % cols;
    }
}

TEST(IndexPutWithSortV2Simd, AccumulateFloat32AcrossUbLoads) { CheckRepeatedIndices<float, true, false>(); }
TEST(IndexPutWithSortV2Simd, AccumulateFloat16AcrossUbLoads) { CheckRepeatedIndices<half, true, true>(); }
TEST(IndexPutWithSortV2Simd, ReplaceFloat32AcrossUbLoads) { CheckRepeatedIndices<float, false, false>(); }
TEST(IndexPutWithSortV2Simd, ReplaceFloat16AcrossUbLoads) { CheckRepeatedIndices<half, false, false>(); }

} // namespace
