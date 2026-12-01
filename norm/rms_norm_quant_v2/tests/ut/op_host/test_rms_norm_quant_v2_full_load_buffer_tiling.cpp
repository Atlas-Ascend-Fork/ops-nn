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

#include "kernel_run_context_facker.h"
#include "../../../op_host/rms_norm_quant_v2_tiling.h"

namespace {
class FullLoadBufferTiling : public optiling::RmsNormQuantV2RegbaseTilingFullLoad {
public:
    explicit FullLoadBufferTiling(gert::TilingContext* context) : optiling::RmsNormQuantV2RegbaseTilingFullLoad(context)
    {}

    void Configure(int64_t r, int64_t xBytes, uint64_t ubBytes, bool dualOutput, bool outputRstd)
    {
        tilingParams.r = r;
        tilingParams.xDtypeSize = xBytes;
        tilingParams.xDtypeAlignNum = 32 / xBytes;
        tilingParams.scaleDtypeSize = sizeof(float);
        tilingParams.ubBlockSize = 32;
        tilingParams.vecLength = 64;
        tilingParams.maxUbSize = ubBytes;
        tilingParams.hasScales2 = dualOutput;
        tilingParams.hasY2 = dualOutput;
        tilingParams.rstdFlag = outputRstd ? 1 : 0;
    }

    bool CheckCapacity() { return IsCapable(); }
    int64_t RowsPerTile() const { return tilingParams.ubFactor; }
};

struct BufferBudgetCase {
    int64_t r;
    int64_t scratchBytesPerRow;
    int64_t xBytes;
    bool dualOutput;
    bool outputRstd;
};

class RmsNormQuantV2FullLoadBufferBudget : public testing::TestWithParam<BufferBudgetCase> {};

TEST_P(RmsNormQuantV2FullLoadBufferBudget, accounts_for_float_reduce_scratch_before_selecting_tile)
{
    const auto p = GetParam();
    gert::StorageShape yShape = {{4096, p.r}, {4096, p.r}};
    auto tilingData = gert::TilingData::CreateCap(4096U);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(1U);
    ASSERT_NE(tilingData, nullptr);
    ASSERT_NE(workspaceHolder, nullptr);
    optiling::RmsNormQuantV2CompileInfo compileInfo;
    fe::PlatFormInfos platformInfo;
    ASSERT_TRUE(platformInfo.Init());
    auto holder = gert::TilingContextFaker()
                      .SetOpType("RmsNormQuantV2")
                      .NodeIoNum(7, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&yShape, &yShape, &yShape, &yShape, &yShape, &yShape, &yShape})
                      .OutputShapes({&yShape, &yShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)},
                                  {"div_mode", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(ge::DT_INT8)}})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .TilingData(tilingData.get())
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get()))
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    FullLoadBufferTiling tiling(context);

    // Physical allocations: one preloaded gamma/scales set; double-buffered x/y;
    // one or two float rstd rows; and the float scratch used by the reduction helper.
    const int64_t yCount = p.dualOutput ? 2 : 1;
    const int64_t fixedBytes = 8 * 32 + p.r * p.xBytes + p.r * yCount * sizeof(float);
    const int64_t rowBytes = 2 * p.r * p.xBytes + 2 * p.r * yCount + (p.outputRstd ? 2 : 1) * sizeof(float) +
                             p.scratchBytesPerRow;
    // One byte below the four-row boundary must never admit a four-row tile.
    tiling.Configure(p.r, p.xBytes, fixedBytes + 4 * rowBytes - 1, p.dualOutput, p.outputRstd);
    ASSERT_TRUE(tiling.CheckCapacity());
    EXPECT_EQ(tiling.RowsPerTile(), 3);
    EXPECT_LE(fixedBytes + tiling.RowsPerTile() * rowBytes, fixedBytes + 4 * rowBytes - 1);

    tiling.Configure(p.r, p.xBytes, fixedBytes + 4 * rowBytes, p.dualOutput, p.outputRstd);
    ASSERT_TRUE(tiling.CheckCapacity());
    EXPECT_EQ(tiling.RowsPerTile(), 4);
}

INSTANTIATE_TEST_SUITE_P(
    ReduceScratchBytes, RmsNormQuantV2FullLoadBufferBudget,
    testing::Values(BufferBudgetCase{512, 32, 4, false, false}, BufferBudgetCase{2048, 64, 4, false, false},
                    BufferBudgetCase{4096, 128, 4, true, false}, BufferBudgetCase{8192, 256, 2, false, false},
                    BufferBudgetCase{16384, 512, 2, true, false}, BufferBudgetCase{2048, 64, 2, false, true},
                    BufferBudgetCase{8192, 256, 4, true, true}));
} // namespace
