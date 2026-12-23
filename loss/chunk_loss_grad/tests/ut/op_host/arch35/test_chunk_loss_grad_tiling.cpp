/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or
 * modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 *
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS
 * SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT
 * NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of
 * the software repository for the full text of the License.
 */

#include "../chunk_loss_grad_tiling_test.h"
#include "loss/chunk_loss_grad/op_host/arch35/chunk_loss_grad_direct_tiling.h"
#include "loss/chunk_loss_grad/op_kernel/arch35/chunk_loss_grad_tiling_data_arch35.h"

TEST(ChunkLossGradTiling, TypedBufferArch35)
{
    ChunkLossGradArch35TilingData wire{};
    ChunkLossGradArch35TilingData data{};
    data.scheduleMode = 2;
    data.tokenPitch = 144;
    data.cacheElements = 192;
    data.residentAccum = 1;
    data.accumElements = 272;
    data.slotCount = 2;
    CheckChunkLossGradTilingData(data, wire);
    EXPECT_EQ(wire.scheduleMode, 2U);
    EXPECT_EQ(wire.tokenPitch, 144U);
    EXPECT_EQ(wire.cacheElements, 192U);
    EXPECT_EQ(wire.residentAccum, 1U);
    EXPECT_EQ(wire.accumElements, 272U);
    EXPECT_EQ(wire.slotCount, 2U);
}

TEST(ChunkLossGradTiling, TypedBufferArch35LargeHidden)
{
    ChunkLossGradArch35TilingData wire{};
    CheckChunkLossGradLargeHTilingData(wire);
}

TEST(ChunkLossGradTiling, VocabTileTracksCoreCount)
{
    using namespace optiling::ChunkLossGradDirectTiling;
    EXPECT_EQ(SelectVocabTile(17, 1), 16U);
    EXPECT_EQ(SelectVocabTile(128, 28), 16U);
    EXPECT_EQ(SelectVocabTile(512, 28), 32U);
    EXPECT_EQ(SelectVocabTile(1024, 28), 64U);
    EXPECT_EQ(SelectVocabTile(1792, 28), 64U);
    EXPECT_EQ(SelectVocabTile(1793, 28), 128U);
    EXPECT_EQ(SelectVocabTile(1793, 32), 64U);
    EXPECT_EQ(SelectVocabTile(248320, 28), 128U);
}

TEST(ChunkLossGradTiling, GradientFitsDoubleBufferedL1)
{
    using namespace optiling::ChunkLossGradDirectTiling;
    constexpr uint64_t l1 = 512 * 1024;
    constexpr uint64_t ub = 256 * 1024;
    for (uint32_t rows = MIN_ROWS; rows <= MAX_ROWS; rows *= 2) {
        const uint64_t tokens = (l1 - 2 * L1_STAGE_BYTES) / (2 * rows * sizeof(uint16_t));
        EXPECT_EQ(SelectStorage(tokens, rows, l1, ub, 0), Storage::L1_RESIDENT);
        EXPECT_EQ(SelectStorage(tokens + 1, rows, l1, ub, 0), Storage::GM_PANEL);
    }
    EXPECT_EQ(SelectStorage(512, 128, l1, 216 * 1024, 0), Storage::GM_PANEL);
    EXPECT_EQ(SelectStorage(512, 128, l1, 192 * 1024, 0), Storage::WINDOW);
    EXPECT_EQ(SelectStorage(8193, 128, l1, ub, 0), Storage::GM_PANEL);
    EXPECT_EQ(SelectStorage(65280, 128, l1, ub, 0), Storage::GM_PANEL);
    EXPECT_EQ(SelectStorage(65281, 128, l1, ub, 0), Storage::WINDOW);
}

TEST(ChunkLossGradTiling, SharedPanelBalance)
{
    using namespace optiling::ChunkLossGradDirectTiling;
    constexpr uint64_t l1 = 512 * 1024;
    constexpr uint64_t ub = 256 * 1024;
    // 16 V-only tasks vs 136 logits and 128 weight tasks on 28 cores.
    EXPECT_EQ(SelectSharedRows(4097, 4095, 1024, 64, 28, l1, ub, 0), 128U);
    EXPECT_EQ(SelectSharedRows(4097, 4095, 1024, 64, 16, l1, ub, 0), 0U);
    EXPECT_EQ(SelectSharedRows(4097, 4095, 1025, 64, 28, l1, ub, 0), 0U);
    EXPECT_EQ(SelectSharedRows(4097, 255, 1024, 64, 28, l1, ub, 0), 0U);
    EXPECT_EQ(SelectSharedRows(4097, 4095, 1024, 64, 28, l1, 192 * 1024, 0), 64U);
    EXPECT_EQ(SelectSharedRows(4097, 4095, 1024, 64, 28, l1 / 2, ub, 0), 0U);
    EXPECT_EQ(SelectSharedRows(65281, 4095, 1024, 64, 28, l1, ub, 0), 0U);
}

TEST(ChunkLossGradTiling, SharedPanelWaveBoundary)
{
    using namespace optiling::ChunkLossGradDirectTiling;
    // A partial final wave must beat the old distribution, not just tie.
    EXPECT_FALSE(ImprovesBalance(8, 3 * OUTPUT_COLS + 1, 16, 28));
    EXPECT_FALSE(ImprovesBalance(8, 4 * OUTPUT_COLS, 16, 28));
    EXPECT_TRUE(ImprovesBalance(8, 5 * OUTPUT_COLS, 16, 28));
    EXPECT_TRUE(ImprovesBalance(8, 4 * OUTPUT_COLS, 16, 32));
}
