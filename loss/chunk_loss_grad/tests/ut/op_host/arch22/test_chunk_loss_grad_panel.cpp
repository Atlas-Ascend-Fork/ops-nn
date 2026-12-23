/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "loss/chunk_loss_grad/op_host/chunk_loss_grad_large_h_tiling.h"
#include "loss/chunk_loss_grad/op_host/arch22/chunk_loss_grad_panel.h"
#include "loss/chunk_loss_grad/op_kernel/arch22/chunk_loss_grad_tiling_data_arch22.h"

namespace {
using namespace optiling::ChunkLossGradArch22;

TEST(ChunkLossGradPanel, NativeStride)
{
    EXPECT_TRUE(ValidDimensions(8058, 2048, 248320));
    EXPECT_TRUE(ValidDimensions(8193, 8320, 4096));
    EXPECT_TRUE(ValidDimensions(777, 8191, 4097));
    EXPECT_TRUE(ValidDimensions(777, 8320, 4097));
    EXPECT_TRUE(ValidDimensions(777, 8193, 4096));
    EXPECT_TRUE(ValidDimensions(128, 65535, 4096));
    EXPECT_TRUE(ValidDimensions(128, 65536, 4096));
    EXPECT_TRUE(ValidDimensions(128, 2048, 1));
    EXPECT_TRUE(ValidDimensions(INT32_MAX, 128, 128));
    EXPECT_TRUE(ValidDimensions(1, 1, 2));
    EXPECT_FALSE(ValidDimensions(0, 128, 128));
    EXPECT_FALSE(ValidDimensions(1, int64_t(INT32_MAX) + 1, 128));
}

TEST(ChunkLossGradPanel, HiddenPanelThreshold)
{
    using optiling::ChunkLossGradLargeH::IsLargeHiddenSmallVocab;
    EXPECT_FALSE(IsLargeHiddenSmallVocab(1, 65534, 2));
    EXPECT_FALSE(IsLargeHiddenSmallVocab(1, 65535, 2));
    EXPECT_TRUE(IsLargeHiddenSmallVocab(1, 65536, 2));
    EXPECT_FALSE(IsLargeHiddenSmallVocab(4097, 65536, 2));
}

TEST(ChunkLossGradPanel, BoundedReduction)
{
    constexpr uint32_t window = ChunkLossGradArch22TilingData::REDUCTION_TOKENS;
    EXPECT_EQ(PlanReduction(512, 128, 2, 20).bytes, 0U);
    EXPECT_EQ(PlanReduction(8192, 128, 2, 20).bytes, 0U);
    EXPECT_EQ(PlanReduction(8193, 128, 2, 20).bytes, 128U * NARROW_TILE * sizeof(float));
    EXPECT_EQ(PlanReduction(2 * window, 8193, 2, 20).columns, 8192U);
    EXPECT_EQ(PlanReduction(2 * window + 1, 8193, 2, 20).columns, 4096U);
    EXPECT_EQ(PlanReduction(4 * window, 8193, 2, 20).columns, 4096U);
    for (uint64_t n = window; n < INT32_MAX; n *= 2) {
        auto plan = PlanReduction(n + 1, INT32_MAX, 2, 20);
        EXPECT_GE(plan.columns, TILE);
        EXPECT_EQ(plan.columns % TILE, 0U);
        EXPECT_LE(plan.bytes, 2U * 1024 * 1024);
    }
}

TEST(ChunkLossGradPanel, KeepGWhenItFitsWithStreamingX)
{
    AscendC::tiling::TCubeTiling w{};
    w.baseM = 128;
    w.baseK = 64;
    w.baseN = 256;
    w.stepKa = 2;
    constexpr uint64_t l1 = 512 * 1024;
    PreferResidentG(w, 8064, l1);
    EXPECT_EQ(w.stepKa, 2);
    PreferResidentG(w, 1920, l1 - 1);
    EXPECT_EQ(w.stepKa, 2);
    PreferResidentG(w, 1920, l1);
    EXPECT_EQ(w.stepKa * w.baseK, 1920);
    EXPECT_EQ(w.depthA1, w.stepKa);
    EXPECT_EQ((w.depthA1 * w.baseM + w.depthB1 * w.baseN) * w.baseK * INPUT_BYTES, l1);
}

TEST(ChunkLossGradPanel, VocabPipelineNeedsLookaheadAndBoundedSlices)
{
    constexpr uint32_t groups = 20;
    constexpr uint64_t limit = MAX_PIPELINE_SLICES * LOGITS_ROWS;
    EXPECT_FALSE(UseVocabPipeline(TILE, 512, 21 * TILE, 0));
    EXPECT_FALSE(UseVocabPipeline(TILE, 512, groups * TILE + 1, groups));
    EXPECT_TRUE(UseVocabPipeline(TILE, 513, (groups + 1) * TILE + 1, groups));
    EXPECT_TRUE(UseVocabPipeline(limit, 2048, 64 * TILE, groups));
    EXPECT_FALSE(UseVocabPipeline(limit + TILE, 2048, 64 * TILE, groups));
    EXPECT_FALSE(UseVocabPipeline(limit, UINT16_MAX, 256 * TILE, 128));
}

TEST(ChunkLossGradPanel, SharedWorkspace)
{
    using optiling::GetChunkLossGradWorkspace;
    const auto large = GetChunkLossGradWorkspace(8064, 2048, TILE, LOGITS_ROWS);
    EXPECT_EQ(large.perCore, 3112960U);
    EXPECT_EQ(large.resultCols, 2048U);
    EXPECT_EQ(large.logitsGradBytes, 8064U * TILE * 2);
    EXPECT_EQ(large.perCore, large.logitsGradBytes + 2 * large.logitsBytes);
    // A single projection slot suffices for short N, but its FP32
    // workspace must still hold the largest output column tile.
    EXPECT_EQ(GetChunkLossGradWorkspace(512, 128, TILE, LOGITS_ROWS).perCore, 393216U);
    EXPECT_EQ(GetChunkLossGradWorkspace(512, 4097, TILE, LOGITS_ROWS).perCore, 655360U);
    EXPECT_EQ(GetChunkLossGradWorkspace(1152, 128, TILE, LOGITS_ROWS).perCore, 1343488U);
    EXPECT_FALSE(UseNarrowPanel(8064, 2048, 248320, 20));
}

TEST(ChunkLossGradPanel, HiddenTailWorkspace)
{
    using optiling::GetChunkLossGradWorkspace;
    // Two N windows share G and one FP32 stack level. Include both
    // in the comparison with the old 32-row workspace on 20 AICs.
    constexpr uint32_t window = ChunkLossGradArch22TilingData::REDUCTION_TOKENS;
    for (const uint64_t hidden : {4096, 4097, 7168, 7169, 7681, 8191, 8192}) {
        const auto plan = PlanReduction(16384, hidden, 2048, 20);
        const auto width = plan.wide ? TILE : NARROW_TILE;
        const auto panel = GetChunkLossGradWorkspace(window, hidden, width, LOGITS_ROWS);
        const auto generic = GetChunkLossGradWorkspace(32, hidden, TILE, 0);
        EXPECT_EQ(plan.columns, hidden);
        EXPECT_EQ(plan.wide, hidden >= 6144);
        EXPECT_LE((panel.perCore + plan.bytes) * (plan.wide ? 16 : 20), generic.perCore * 16);
        EXPECT_EQ(panel.logitsGradBytes, window * width * INPUT_BYTES);
        EXPECT_EQ(panel.resultCols, 2048U);
    }
}

TEST(ChunkLossGradPanel, LongSequenceWorkspace)
{
    constexpr uint32_t window = ChunkLossGradArch22TilingData::REDUCTION_TOKENS;
    const auto panel = optiling::GetChunkLossGradWorkspace(window, 1, NARROW_TILE, LOGITS_ROWS);
    for (uint64_t n : {1048576, 33554432, INT32_MAX}) {
        const auto plan = PlanReduction(n, 1, 2, 20);
        EXPECT_EQ(plan.columns, 1U);
        EXPECT_LT((panel.perCore + plan.bytes) * 20, 31U * 1024 * 1024);
    }
}

TEST(ChunkLossGradPanel, GenericWindowWorkspace)
{
    const auto generic = optiling::GetChunkLossGradWorkspace(32, 65536, TILE, 0, 16);
    EXPECT_EQ(generic.logitsRows, 32U);
    EXPECT_EQ(generic.resultCols, 65536U);
    EXPECT_EQ(generic.perCore, 16 * generic.logitsBytes + generic.logitsGradBytes + 2 * generic.partialBytes);
}

TEST(ChunkLossGradPanel, StreamedTilesKeepResidentOperands)
{
    AscendC::tiling::TCubeTiling w{};
    w.baseM = 128;
    w.baseN = 256;
    w.baseK = 64;
    w.stepM = 1;
    w.stepN = 1;
    w.stepKa = 2;
    w.stepKb = 2;
    TunePanelTransfers(w, 8058, 384 * 1024 - 1);
    EXPECT_EQ(w.stepKa, 2);
    TunePanelTransfers(w, 8058, 384 * 1024);
    EXPECT_EQ(w.stepKa, 4);
    EXPECT_EQ(w.stepKb, 4);
    EXPECT_EQ(w.depthA1, 8);
    EXPECT_EQ(w.depthB1, 8);
    w.stepKa = 16;
    w.depthA1 = 16;
    TunePanelTransfers(w, 1023, 512 * 1024);
    EXPECT_EQ(w.stepKa, 16);
    EXPECT_EQ(w.depthA1, 16);
}
} // namespace
