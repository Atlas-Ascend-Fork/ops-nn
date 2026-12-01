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
#include <numeric>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "../../../../op_kernel/normalize_bbox.cpp"

namespace {
template <bool reversedBox>
void CheckShortBatch(int32_t frames)
{
    constexpr int32_t batchSize = 5;
    constexpr int32_t coordinates = 4;
    constexpr int32_t hwColumns = 3;
    constexpr uint32_t blocks = 2;
    const int32_t count = batchSize * frames * coordinates;
    auto* boxes = static_cast<float*>(AscendC::GmAlloc(count * sizeof(float)));
    auto* output = static_cast<float*>(AscendC::GmAlloc(count * sizeof(float)));
    auto* hw = static_cast<int32_t*>(AscendC::GmAlloc(batchSize * hwColumns * sizeof(int32_t)));
    auto* tiling = static_cast<NormalizeBBoxTilingData*>(AscendC::GmAlloc(sizeof(NormalizeBBoxTilingData)));

    std::iota(boxes, boxes + count, 1.0F);
    std::fill(output, output + count, 0.0F);
    for (int32_t b = 0; b < batchSize; ++b) {
        hw[b * hwColumns] = 1 << (b + 1);
        hw[b * hwColumns + 1] = 1 << (b + 2);
        hw[b * hwColumns + 2] = 1;
    }
    *tiling = {};
    tiling->num = frames;
    tiling->totalElements = count;
    auto kernel = normalize_bbox<reversedBox, true>;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, blocks, reinterpret_cast<GM_ADDR>(boxes), reinterpret_cast<GM_ADDR>(hw),
                reinterpret_cast<GM_ADDR>(output), nullptr, reinterpret_cast<GM_ADDR>(tiling));
    for (int32_t b = 0; b < batchSize; ++b) {
        for (int32_t frame = 0; frame < frames; ++frame) {
            for (int32_t coord = 0; coord < coordinates; ++coord) {
                int32_t offset = reversedBox ? (b * coordinates + coord) * frames + frame :
                                               (b * frames + frame) * coordinates + coord;
                EXPECT_EQ(output[offset], boxes[offset] / hw[b * hwColumns + coord % 2]) << offset;
            }
        }
    }
    AscendC::GmFree(boxes);
    AscendC::GmFree(output);
    AscendC::GmFree(hw);
    AscendC::GmFree(tiling);
}

TEST(NormalizeBBoxKernel, ShortBatchNonPowerOfTwo)
{
    CheckShortBatch<false>(127);
    CheckShortBatch<true>(127);
}

TEST(NormalizeBBoxKernel, ShortBatchAtUpperBound)
{
    CheckShortBatch<false>(128);
    CheckShortBatch<true>(128);
}
} // namespace
