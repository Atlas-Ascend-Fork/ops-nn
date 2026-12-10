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

#pragma once
#include <cstring>
#include <type_traits>
#include <gtest/gtest.h>
#include "loss/chunk_loss_grad/op_host/chunk_loss_grad_tiling_common.h"
#include "platform/platform_infos_def.h"
#include "kernel_run_context_facker.h"

template <class TilingData>
void ReadWrittenTiling(const TilingData& data, TilingData& wire)
{
    static_assert(std::is_standard_layout_v<TilingData> && std::is_trivially_copyable_v<TilingData>);
    auto param = gert::TilingData::CreateCap(sizeof(TilingData));
    ASSERT_NE(param, nullptr);
    gert::StorageShape shape = {{1}, {1}};
    const optiling::ChunkLossGradCompileInfo compileInfo{};
    fe::PlatFormInfos platformInfo;
    auto workspaceStorage = gert::ContinuousVector::Create<size_t>(1);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceStorage.get());
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&shape})
                      .OutputShapes({&shape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(&platformInfo)
                      .TilingData(param.get())
                      .Workspace(workspace)
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_TRUE(optiling::WriteChunkLossGradTilingData(context, data));
    ASSERT_EQ(context->GetRawTilingData()->GetDataSize(), sizeof(wire));
    std::memcpy(&wire, context->GetRawTilingData()->GetData(), sizeof(wire));
}

template <class TilingData>
void CheckChunkLossGradTilingData(TilingData data, TilingData& wire)
{
    data.ignoreIndex = INT64_MIN + 3;
    data.alpha = 1.25f;
    data.logitsKTile = 1024U;
    data.numTokens = 129;
    data.hiddenDim = 4097;
    data.vocabSize = 257;
    data.coreNum = 3;
    data.tokenTile = 32;
    data.vocabTile = 128;
    data.vectorChunk = 4096;
    data.logitsBytes = 16384;
    data.logitsGradBytes = 8192;
    data.partialBytes = 2097664;
    data.coreWorkspaceBytes = 4219904;
    data.logitsTiling.M = 32;
    data.logitsTiling.N = 128;
    data.logitsTiling.Ka = 4097;
    data.logitsTiling.baseM = 16;
    data.logitsTiling.baseN = 64;
    data.logitsTiling.baseK = 256;
    data.weightTiling.M = 128;
    data.weightTiling.N = 4097;
    data.weightTiling.Ka = 32;
    data.weightTiling.baseM = 32;
    data.weightTiling.baseN = 128;
    data.weightTiling.baseK = 32;
    ASSERT_NO_FATAL_FAILURE(ReadWrittenTiling(data, wire));
    EXPECT_EQ(wire.ignoreIndex, INT64_MIN + 3);
    EXPECT_FLOAT_EQ(wire.alpha, 1.25f);
    EXPECT_EQ(wire.logitsKTile, 1024U);
    EXPECT_EQ(wire.numTokens, 129);
    EXPECT_EQ(wire.hiddenDim, 4097);
    EXPECT_EQ(wire.vocabSize, 257);
    EXPECT_EQ(wire.coreNum, 3);
    EXPECT_EQ(wire.tokenTile, 32);
    EXPECT_EQ(wire.vocabTile, 128);
    EXPECT_EQ(wire.vectorChunk, 4096);
    EXPECT_EQ(wire.logitsBytes, 16384);
    EXPECT_EQ(wire.logitsGradBytes, 8192);
    EXPECT_EQ(wire.partialBytes, 2097664);
    EXPECT_EQ(wire.coreWorkspaceBytes, 4219904);
    EXPECT_EQ(wire.logitsTiling.M, 32);
    EXPECT_EQ(wire.logitsTiling.N, 128);
    EXPECT_EQ(wire.logitsTiling.Ka, 4097);
    EXPECT_EQ(wire.logitsTiling.baseM, 16);
    EXPECT_EQ(wire.logitsTiling.baseN, 64);
    EXPECT_EQ(wire.logitsTiling.baseK, 256);
    EXPECT_EQ(wire.weightTiling.M, 128);
    EXPECT_EQ(wire.weightTiling.N, 4097);
    EXPECT_EQ(wire.weightTiling.Ka, 32);
    EXPECT_EQ(wire.weightTiling.baseM, 32);
    EXPECT_EQ(wire.weightTiling.baseN, 128);
    EXPECT_EQ(wire.weightTiling.baseK, 32);
}

template <class TilingData>
void CheckChunkLossGradLargeHTilingData(TilingData& wire)
{
    TilingData data{};
    data.largePanelWidth = 6656;
    data.largeVocabPitch = 208;
    data.largePanelHiddenBytes = 3421184;
    data.largePanelWeightBytes = 2662400;
    data.largePanelLogitsBytes = 205824;
    data.largeGBytes = 107008;
    data.largePanelPartialBytes = 5537792;
    data.largeLogitsTiling.M = 257;
    data.largeLogitsTiling.N = 200;
    data.largeLogitsTiling.Ka = 6656;
    data.largeLogitsTiling.baseM = 128;
    data.largeLogitsTiling.baseN = 128;
    data.largeLogitsTiling.baseK = 256;
    data.largeWeightTiling.M = 208;
    data.largeWeightTiling.N = 6656;
    data.largeWeightTiling.Ka = 257;
    data.largeWeightTiling.baseM = 128;
    data.largeWeightTiling.baseN = 256;
    data.largeWeightTiling.baseK = 64;
    ASSERT_NO_FATAL_FAILURE(ReadWrittenTiling(data, wire));
    EXPECT_EQ(wire.largePanelWidth, 6656);
    EXPECT_EQ(wire.largeVocabPitch, 208);
    EXPECT_EQ(wire.largePanelHiddenBytes, 3421184UL);
    EXPECT_EQ(wire.largePanelWeightBytes, 2662400UL);
    EXPECT_EQ(wire.largePanelLogitsBytes, 205824UL);
    EXPECT_EQ(wire.largeGBytes, 107008UL);
    EXPECT_EQ(wire.largePanelPartialBytes, 5537792UL);
    EXPECT_EQ(wire.largeLogitsTiling.M, 257);
    EXPECT_EQ(wire.largeLogitsTiling.N, 200);
    EXPECT_EQ(wire.largeLogitsTiling.Ka, 6656);
    EXPECT_EQ(wire.largeLogitsTiling.baseM, 128);
    EXPECT_EQ(wire.largeLogitsTiling.baseN, 128);
    EXPECT_EQ(wire.largeLogitsTiling.baseK, 256);
    EXPECT_EQ(wire.largeWeightTiling.M, 208);
    EXPECT_EQ(wire.largeWeightTiling.N, 6656);
    EXPECT_EQ(wire.largeWeightTiling.Ka, 257);
    EXPECT_EQ(wire.largeWeightTiling.baseM, 128);
    EXPECT_EQ(wire.largeWeightTiling.baseN, 256);
    EXPECT_EQ(wire.largeWeightTiling.baseK, 64);
}
