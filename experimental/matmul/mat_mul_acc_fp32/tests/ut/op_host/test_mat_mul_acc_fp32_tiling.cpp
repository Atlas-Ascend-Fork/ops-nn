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
 * \file test_mat_mul_acc_fp32_tiling.cpp
 * \brief MatMulAccFp32 tiling UT.
 *
 * The tiling has two regimes, and the point of the operator is that a small/medium N is *never* split
 * across cores (splitting a narrow N collapses baseN/baseK and costs close to an order of magnitude):
 *
 *   N <= 1024 : N stays whole, only M is split; rows per core are ceil-aligned up to kBaseM = 256.
 *   N >  1024 : the shape is handed to the library's MultiCoreMatmulTiling splitter.
 *
 * The tests below pin that behaviour plus the internal consistency of the derived counters
 * (mTotalCnt / nTotalCnt / mBaseTail / nBaseTail), which the kernel uses directly as tile indices.
 */

#include <iostream>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "tiling_case_executor.h"
#include "tiling_context_faker.h"

#include "../../../op_kernel/mat_mul_acc_fp32_tiling_data.h"

using namespace std;
using namespace ge;

class MatMulAccFp32Tiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MatMulAccFp32Tiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "MatMulAccFp32Tiling TearDown" << std::endl; }
};

namespace {
// AIC count handed to the mock platform. 910B2C / 910_93 report 24 AIC per die, which is exactly what
// the tiling reads via GetCoreNumAic() to bound the M split.
constexpr uint64_t kMockAicNum = 24;
// UB size handed to the mock platform. The tiling deliberately does not query UB (the multi-core
// matmul splitter owns the buffer budget), so this value has no effect; the 256 B offset is kept so
// that a future UB-querying tiling still sees the real 192 KB (a TilingContextPara platform-faker
// quirk reports GetCoreMemSize(UB) as argument - 256).
constexpr uint64_t kMockUbSize = 196608 + 256;
// kBaseM in op_host/op_tiling/mat_mul_acc_fp32_tiling.cpp: rows per core are aligned up to it.
constexpr int32_t kBaseM = 256;
// kNStayWhole in op_host/op_tiling/mat_mul_acc_fp32_tiling.cpp: below/at this N the N axis is not split.
constexpr int32_t kNStayWhole = 1024;

gert::TilingContextPara MakePara(int64_t m, int64_t k, int64_t k2, int64_t n, void* compileInfo)
{
    return gert::TilingContextPara("MatMulAccFp32",
                                   {
                                       {{{m, k}, {m, k}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                       {{{k2, n}, {k2, n}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                   },
                                   {
                                       {{{m, n}, {m, n}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                   },
                                   compileInfo, kMockAicNum, kMockUbSize);
}

const MatMulAccFp32TilingData& RunOk(const gert::TilingContextPara& para, TilingInfo& info)
{
    EXPECT_TRUE(ExecuteTiling(para, info)) << "tiling rejected a shape it must accept";
    return *reinterpret_cast<const MatMulAccFp32TilingData*>(info.tilingData.get());
}

// Tile counters must reconstruct exactly the M/N extents the kernel was told about.
//
// Note: singleCoreM/singleCoreN are the *tile size*, not the covered extent, so they may legitimately
// exceed m/n when the shape is smaller than one tile (the kernel then passes mBaseTail/nBaseTail as
// the per-tile extent). Only the derived tail arithmetic is a hard invariant.
void ExpectCountersConsistent(const MatMulAccFp32TilingData& td)
{
    ASSERT_GT(td.cubeTiling.singleCoreM, 0);
    ASSERT_GT(td.cubeTiling.singleCoreN, 0);
    EXPECT_EQ(td.mTotalCnt, (td.m + td.cubeTiling.singleCoreM - 1) / td.cubeTiling.singleCoreM);
    EXPECT_EQ(td.nTotalCnt, (td.n + td.cubeTiling.singleCoreN - 1) / td.cubeTiling.singleCoreN);
    EXPECT_EQ(td.mBaseTail, td.m - (td.mTotalCnt - 1) * td.cubeTiling.singleCoreM);
    EXPECT_EQ(td.nBaseTail, td.n - (td.nTotalCnt - 1) * td.cubeTiling.singleCoreN);
    EXPECT_GT(td.mBaseTail, 0);
    EXPECT_GT(td.nBaseTail, 0);
    EXPECT_LE(td.mBaseTail, td.cubeTiling.singleCoreM);
    EXPECT_LE(td.nBaseTail, td.cubeTiling.singleCoreN);
    // blockDim is the core count the kernel launches with, and it must at least cover the M tiles
    // (the kernel assigns tile = coreIdx, advancing nIdx only past the last M tile).
    EXPECT_GT(td.blockDim, 0);
    EXPECT_GE(td.blockDim, td.mTotalCnt);
    // Every (m, n) tile must be owned by a launched core, otherwise part of the output would never be
    // written.
    EXPECT_LE(td.mTotalCnt * td.nTotalCnt, td.blockDim);
}
} // namespace

// Narrow N (the common epilogue case): the whole N stays on one core.
TEST_F(MatMulAccFp32Tiling, small_n_keeps_n_whole)
{
    struct MatMulAccFp32CompileInfo {
    } compileInfo;
    gert::TilingContextPara para = MakePara(1024, 512, 512, 128, &compileInfo);
    TilingInfo info;
    const auto& td = RunOk(para, info);

    EXPECT_EQ(td.m, 1024);
    EXPECT_EQ(td.k, 512);
    EXPECT_EQ(td.n, 128);
    EXPECT_EQ(td.cubeTiling.singleCoreN, 128); // N not split
    EXPECT_EQ(td.nTotalCnt, 1);
    EXPECT_EQ(td.nBaseTail, 128);
    ExpectCountersConsistent(td);
    EXPECT_EQ(info.blockNum, static_cast<uint64_t>(td.blockDim));
}

// Same regime, larger N: still one N tile, the M axis alone spreads over cores.
TEST_F(MatMulAccFp32Tiling, small_n_splits_m_only)
{
    struct MatMulAccFp32CompileInfo {
    } compileInfo;
    gert::TilingContextPara para = MakePara(2048, 256, 256, 256, &compileInfo);
    TilingInfo info;
    const auto& td = RunOk(para, info);

    EXPECT_EQ(td.cubeTiling.singleCoreN, 256);
    EXPECT_EQ(td.nTotalCnt, 1);
    EXPECT_GT(td.mTotalCnt, 1);                       // M really is split
    EXPECT_EQ(td.cubeTiling.singleCoreM % kBaseM, 0); // aligned up to kBaseM
    EXPECT_LE(td.cubeTiling.singleCoreM, td.m);       // and never larger than M
    ExpectCountersConsistent(td);
}

// N exactly at the keep-whole threshold still keeps N whole (the comparison is `N <= kNStayWhole`).
TEST_F(MatMulAccFp32Tiling, n_at_threshold_stays_whole)
{
    struct MatMulAccFp32CompileInfo {
    } compileInfo;
    gert::TilingContextPara para = MakePara(512, 64, 64, kNStayWhole, &compileInfo);
    TilingInfo info;
    const auto& td = RunOk(para, info);

    EXPECT_EQ(td.n, kNStayWhole);
    EXPECT_EQ(td.cubeTiling.singleCoreN, kNStayWhole);
    EXPECT_EQ(td.nTotalCnt, 1);
    ExpectCountersConsistent(td);
}

// Just past the threshold the library splitter takes over; the counters must still reconstruct N.
TEST_F(MatMulAccFp32Tiling, large_n_uses_library_splitter)
{
    struct MatMulAccFp32CompileInfo {
    } compileInfo;
    gert::TilingContextPara para = MakePara(512, 256, 256, 4096, &compileInfo);
    TilingInfo info;
    const auto& td = RunOk(para, info);

    EXPECT_EQ(td.n, 4096);
    EXPECT_GE(td.nTotalCnt, 1);
    EXPECT_LE(td.nBaseTail, td.cubeTiling.singleCoreN);
    ExpectCountersConsistent(td);
}

// Degenerate 1x1: single M tile, single N tile, tails equal to the full extent.
TEST_F(MatMulAccFp32Tiling, tiny_1x1)
{
    struct MatMulAccFp32CompileInfo {
    } compileInfo;
    gert::TilingContextPara para = MakePara(1, 16, 16, 1, &compileInfo);
    TilingInfo info;
    const auto& td = RunOk(para, info);

    EXPECT_EQ(td.m, 1);
    EXPECT_EQ(td.k, 16);
    EXPECT_EQ(td.n, 1);
    EXPECT_EQ(td.mTotalCnt, 1);
    EXPECT_EQ(td.nTotalCnt, 1);
    EXPECT_EQ(td.mBaseTail, 1);
    EXPECT_EQ(td.nBaseTail, 1);
    ExpectCountersConsistent(td);
}

// M not a multiple of kBaseM: the M tail must be the exact remainder, not a rounded tile.
// M = 1000 with 24 AIC: mCores = ceil(1000/256) = 4, coreM = ceil(1000/4) = 250 -> 256, so
// mTotalCnt = 4 and the last tile holds 1000 - 3*256 = 232 rows.
TEST_F(MatMulAccFp32Tiling, m_tail_exact_remainder)
{
    struct MatMulAccFp32CompileInfo {
    } compileInfo;
    gert::TilingContextPara para = MakePara(1000, 256, 256, 256, &compileInfo);
    TilingInfo info;
    const auto& td = RunOk(para, info);

    EXPECT_EQ(td.m, 1000);
    EXPECT_EQ(td.mTotalCnt, 4);
    EXPECT_EQ(td.cubeTiling.singleCoreM, kBaseM);
    EXPECT_EQ(td.mBaseTail, 232);
    EXPECT_EQ(td.mBaseTail, td.m - (td.mTotalCnt - 1) * td.cubeTiling.singleCoreM);
    ExpectCountersConsistent(td);
}

// a cols (K) != b rows must be rejected: emitting a kernel here would read past b.
TEST_F(MatMulAccFp32Tiling, k_mismatch_rejected)
{
    struct MatMulAccFp32CompileInfo {
    } compileInfo;
    gert::TilingContextPara para = MakePara(16, 32, /*k2=*/16, 16, &compileInfo);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

// a must be 2-D.
TEST_F(MatMulAccFp32Tiling, rank_wrong_rejected)
{
    struct MatMulAccFp32CompileInfo {
    } compileInfo;
    gert::TilingContextPara para("MatMulAccFp32",
                                 {
                                     {{{2, 8, 16}, {2, 8, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                     {{{16, 8}, {16, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                 },
                                 {
                                     {{{2, 8, 8}, {2, 8, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 &compileInfo, kMockAicNum, kMockUbSize);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

// A zero extent cannot produce a valid tile and must be rejected rather than divided by.
TEST_F(MatMulAccFp32Tiling, zero_m_rejected)
{
    struct MatMulAccFp32CompileInfo {
    } compileInfo;
    gert::TilingContextPara para = MakePara(0, 32, 32, 16, &compileInfo);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

// Workspace must cover the library API's needs; the kernel itself allocates none of its own.
TEST_F(MatMulAccFp32Tiling, workspace_reported)
{
    struct MatMulAccFp32CompileInfo {
    } compileInfo;
    gert::TilingContextPara para = MakePara(256, 512, 512, 128, &compileInfo);
    TilingInfo info;
    const auto& td = RunOk(para, info);
    (void)td;
    ASSERT_GE(info.workspaceSizes.size(), 1U);
    EXPECT_GE(info.workspaceSizes[0], 0U);
}
