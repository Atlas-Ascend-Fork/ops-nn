/**
 * Copyright (c) 2026 dhltat.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#include <gtest/gtest.h>
#include "infershape_test_util.h"
#include "tiling_case_executor.h"
#include "../../../op_kernel/celu_fp32_ladder_tiling_data.h"
#include "../../../op_kernel/celu_fp32_ladder_tiling_key.h"

namespace {
gert::TilingContextPara MakeContext(const std::vector<int64_t>& shape, uint64_t cores = 32, uint64_t ubBytes = 262144,
                                    ge::DataType dtype = ge::DT_FLOAT, float alpha = 1.0F)
{
    auto storage = CreateStorageShape(shape);
    std::vector<gert::TilingContextPara::OpAttr> attrs;
    attrs.emplace_back("alpha", Ops::NN::AnyValue::CreateFrom<float>(alpha));
    return gert::TilingContextPara("CeluFp32Ladder", {{storage, dtype, ge::FORMAT_ND}},
                                   {{storage, dtype, ge::FORMAT_ND}}, attrs, nullptr, cores, ubBytes);
}

TEST(CeluFp32LadderTiling, CoversAlignedOwnershipAndBufferBudgets)
{
    const std::vector<std::vector<int64_t>> shapes = {{},
                                                      {0},
                                                      {1},
                                                      {2},
                                                      {7},
                                                      {8},
                                                      {15},
                                                      {16},
                                                      {17},
                                                      {257},
                                                      {8193},
                                                      {262145},
                                                      {20000000},
                                                      {std::numeric_limits<int64_t>::max(), 2, 0},
                                                      {0, std::numeric_limits<int64_t>::max(), 2}};
    bool sawDoubleBuffer = false;
    for (const auto& shape : shapes) {
        int64_t expectedCount = 1;
        if (std::find(shape.begin(), shape.end(), 0) != shape.end()) {
            expectedCount = 0;
        } else {
            for (int64_t dimension : shape) {
                expectedCount *= dimension;
            }
        }
        for (const uint64_t cores : {1U, 32U, 48U}) {
            for (const uint64_t ubBytes : {32768U, 196352U, 262144U}) {
                SCOPED_TRACE(testing::Message()
                             << "count=" << expectedCount << " cores=" << cores << " ubBytes=" << ubBytes);
                TilingInfo info;
                ASSERT_TRUE(ExecuteTiling(MakeContext(shape, cores, ubBytes), info));
                ASSERT_EQ(info.tilingDataSize, sizeof(CeluFp32LadderTilingData));
                CeluFp32LadderTilingData data;
                std::memcpy(&data, info.tilingData.get(), sizeof(data));
                EXPECT_EQ(data.totalNum, expectedCount);
                EXPECT_EQ(info.blockNum, static_cast<size_t>(data.blockDim));
                EXPECT_GE(info.blockNum, 1U);
                EXPECT_LE(info.blockNum, cores);
                EXPECT_GT(data.ubFactor, 0);
                EXPECT_EQ(data.ubFactor % 8, 0);
                const bool doubleBuffer = info.tilingKey == GET_TPL_TILING_KEY(CELUFP32LADDER_TPL_DOUBLE_BUFFER);
                EXPECT_EQ(info.tilingKey, doubleBuffer ? GET_TPL_TILING_KEY(CELUFP32LADDER_TPL_DOUBLE_BUFFER) :
                                                         GET_TPL_TILING_KEY(CELUFP32LADDER_TPL_SINGLE_BUFFER));
                sawDoubleBuffer = sawDoubleBuffer || doubleBuffer;
                EXPECT_LE((doubleBuffer ? 5 : 3) * data.ubFactor * 4 + 16 * 1024, static_cast<int64_t>(ubBytes));
                int64_t covered = 0;
                for (int64_t core = 0; core < data.blockDim && expectedCount != 0; ++core) {
                    const int64_t begin = core * data.blockFactor;
                    EXPECT_EQ(begin, covered);
                    EXPECT_EQ(begin % 8, 0);
                    EXPECT_LT(begin, expectedCount);
                    covered += std::min(data.blockFactor, expectedCount - begin);
                }
                EXPECT_EQ(covered, expectedCount);
                ASSERT_EQ(info.workspaceSizes.size(), 1U);
                EXPECT_EQ(info.workspaceSizes[0], 0);
            }
        }
    }
    EXPECT_TRUE(sawDoubleBuffer);
}

TEST(CeluFp32LadderTiling, EqualElementCountsDoNotMatchSpecificShapePatterns)
{
    TilingInfo flat;
    TilingInfo matrix;
    ASSERT_TRUE(ExecuteTiling(MakeContext({20000000}), flat));
    ASSERT_TRUE(ExecuteTiling(MakeContext({4000, 5000}), matrix));
    EXPECT_EQ(flat.tilingKey, matrix.tilingKey);
    ASSERT_EQ(flat.tilingDataSize, matrix.tilingDataSize);
    CeluFp32LadderTilingData a;
    CeluFp32LadderTilingData b;
    std::memcpy(&a, flat.tilingData.get(), sizeof(a));
    std::memcpy(&b, matrix.tilingData.get(), sizeof(b));
    EXPECT_EQ(a.totalNum, b.totalNum);
    EXPECT_EQ(a.blockDim, b.blockDim);
    EXPECT_EQ(a.blockFactor, b.blockFactor);
    EXPECT_EQ(a.ubFactor, b.ubFactor);
    EXPECT_EQ(a.reserved, b.reserved);
}

TEST(CeluFp32LadderTiling, RejectsInvalidShapeAndResources)
{
    const auto maximum = std::numeric_limits<int64_t>::max();
    for (const auto& shape :
         {std::vector<int64_t>{-1, 16}, std::vector<int64_t>(9, 2), std::vector<int64_t>{maximum, 2},
          std::vector<int64_t>{maximum / 4 + 1}, std::vector<int64_t>{int64_t{1} << 31, int64_t{1} << 31}}) {
        TilingInfo info;
        EXPECT_FALSE(ExecuteTiling(MakeContext(shape), info));
    }
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(MakeContext({16}, 0), info));
    EXPECT_FALSE(ExecuteTiling(MakeContext({16}, 32, 16384), info));
    EXPECT_FALSE(ExecuteTiling(MakeContext({16}, 32, 262144, ge::DT_FLOAT16), info));
}

TEST(CeluFp32LadderTiling, AccountsForSharedRatioBuffer)
{
    TilingInfo info;
    constexpr uint64_t reservedBytes = 16 * 1024;
    constexpr uint64_t blockBytes = 32;
    EXPECT_FALSE(ExecuteTiling(MakeContext({8}, 1, reservedBytes + 2 * blockBytes), info));
    ASSERT_TRUE(ExecuteTiling(MakeContext({8}, 1, reservedBytes + 3 * blockBytes), info));
}

TEST(CeluFp32LadderTiling, PassesGeneralPositiveAlphaWithoutChangingSchedule)
{
    for (float alpha : {1.0e-40F, std::numeric_limits<float>::min(), 0.1F, 0.5F, 1.0F, 2.0F, 3.5F, 1.0e4F, 1.0e8F,
                        std::numeric_limits<float>::max()}) {
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(MakeContext({20000000}, 32, 262144, ge::DT_FLOAT, alpha), info));
        CeluFp32LadderTilingData data;
        std::memcpy(&data, info.tilingData.get(), sizeof(data));
        EXPECT_EQ(data.alpha, alpha);
    }
    for (float alpha : {0.0F, -1.0F, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        TilingInfo info;
        EXPECT_FALSE(ExecuteTiling(MakeContext({16}, 32, 262144, ge::DT_FLOAT, alpha), info));
    }
}

} // namespace
