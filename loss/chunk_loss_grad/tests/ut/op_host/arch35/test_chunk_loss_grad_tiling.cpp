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
