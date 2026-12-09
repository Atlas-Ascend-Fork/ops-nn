/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <initializer_list>

#include <map>
#include <string>

#include <gtest/gtest.h>

#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "tiling_context_faker.h"

#include "../../../../op_host/arch35/bn_training_reduce_tiling_arch35.h"
#include "../../../../op_host/arch35/bn_training_reduce_tiling_public.h"

namespace optiling {
namespace {

constexpr int64_t kTestUbSizeBytes = 256 * 1024;

BNTrainingReducePublicInputs MakeInputs(std::initializer_list<int64_t> shape, BNTrainingReducePublicFormat format)
{
    BNTrainingReducePublicInputs inputs;
    inputs.rank = static_cast<int32_t>(shape.size());
    size_t index = 0;
    for (const int64_t dim : shape) {
        inputs.shape[index++] = dim;
    }
    inputs.format = format;
    inputs.ubSize = kTestUbSizeBytes;
    const size_t channelIndex = format == BNTrainingReducePublicFormat::NHWC ? 3U : 1U;
    inputs.sumDim0 = inputs.shape[channelIndex];
    inputs.squareSumDim0 = inputs.shape[channelIndex];
    return inputs;
}

TEST(BNTrainingReduceTilingTest, DispatchesGroupPathByDeterministicMode)
{
    auto inputs = MakeInputs({32, 8, 64, 64}, BNTrainingReducePublicFormat::NCHW);
    inputs.systemWorkspaceSize = 4096;

    const auto nonDeterministicResult = ComputeBNTrainingReducePublicTiling(inputs);
    ASSERT_EQ(nonDeterministicResult.status, BNTrainingReducePublicStatus::SUCCESS);
    EXPECT_EQ(nonDeterministicResult.tilingKey, static_cast<int64_t>(BNTrainingReduceTilingKey::GROUP_TAIL_R));
    EXPECT_EQ(nonDeterministicResult.workspaceSize, inputs.systemWorkspaceSize);

    inputs.deterministic = true;
    const auto deterministicResult = ComputeBNTrainingReducePublicTiling(inputs);
    ASSERT_EQ(deterministicResult.status, BNTrainingReducePublicStatus::SUCCESS);
    EXPECT_EQ(deterministicResult.tilingKey,
              static_cast<int64_t>(BNTrainingReduceTilingKey::DETERMINISTIC_GROUP_TAIL_R));
    EXPECT_EQ(deterministicResult.blockDim, nonDeterministicResult.blockDim);
    EXPECT_EQ(deterministicResult.tilingData.rGroupCnt, nonDeterministicResult.tilingData.rGroupCnt);
    EXPECT_GT(deterministicResult.workspaceSize, nonDeterministicResult.workspaceSize);
}

TEST(BNTrainingReduceTilingTest, SupportsNhwc)
{
    const auto inputs = MakeInputs({2, 4, 5, 3}, BNTrainingReducePublicFormat::NHWC);
    const auto result = ComputeBNTrainingReducePublicTiling(inputs);

    EXPECT_EQ(result.status, BNTrainingReducePublicStatus::SUCCESS);
    EXPECT_GT(result.blockDim, 0U);
}

TEST(BNTrainingReduceTilingTest, SupportsNhwcEmptyChannel)
{
    const auto inputs = MakeInputs({2, 4, 5, 0}, BNTrainingReducePublicFormat::NHWC);
    const auto result = ComputeBNTrainingReducePublicTiling(inputs);

    EXPECT_EQ(result.status, BNTrainingReducePublicStatus::SUCCESS);
    EXPECT_EQ(result.tilingKey, static_cast<int64_t>(BNTrainingReduceTilingKey::EMPTY));
    EXPECT_EQ(result.blockDim, 1U);
}

TEST(BNTrainingReduceTilingTest, SupportsNhwcEmptyReduceAxis)
{
    const auto inputs = MakeInputs({0, 4, 5, 3}, BNTrainingReducePublicFormat::NHWC);
    const auto result = ComputeBNTrainingReducePublicTiling(inputs);

    EXPECT_EQ(result.status, BNTrainingReducePublicStatus::SUCCESS);
    EXPECT_EQ(result.tilingKey, static_cast<int64_t>(BNTrainingReduceTilingKey::EMPTY));
    EXPECT_EQ(result.tilingData.axisShape[0], 3);
    EXPECT_GT(result.tilingData.usedCoreNum, 0);
}

TEST(BNTrainingReduceTilingTest, SupportsNchwRank2)
{
    const auto inputs = MakeInputs({32, 8}, BNTrainingReducePublicFormat::NCHW);
    const auto result = ComputeBNTrainingReducePublicTiling(inputs);

    EXPECT_EQ(result.status, BNTrainingReducePublicStatus::SUCCESS);
    EXPECT_GT(result.blockDim, 0U);
}

TEST(BNTrainingReduceTilingTest, SupportsNcdhw)
{
    const auto inputs = MakeInputs({2, 3, 4, 5, 6}, BNTrainingReducePublicFormat::NCDHW);
    const auto result = ComputeBNTrainingReducePublicTiling(inputs);

    EXPECT_EQ(result.status, BNTrainingReducePublicStatus::SUCCESS);
    EXPECT_GT(result.blockDim, 0U);
}

TEST(BNTrainingReduceTilingTest, RejectsUnsupportedFormat)
{
    auto inputs = MakeInputs({2, 3, 4, 5}, BNTrainingReducePublicFormat::NCHW);
    inputs.format = static_cast<BNTrainingReducePublicFormat>(99);
    const auto result = ComputeBNTrainingReducePublicTiling(inputs);

    EXPECT_EQ(result.status, BNTrainingReducePublicStatus::SHAPE_MISMATCH);
}

TEST(BNTrainingReduceTilingTest, RejectsWrongRankForNhwc)
{
    const auto inputs = MakeInputs({2, 4, 3}, BNTrainingReducePublicFormat::NHWC);
    const auto result = ComputeBNTrainingReducePublicTiling(inputs);

    EXPECT_EQ(result.status, BNTrainingReducePublicStatus::SHAPE_MISMATCH);
}

TEST(BNTrainingReduceTilingTest, RejectsWrongRankForNcdhw)
{
    const auto inputs = MakeInputs({2, 3, 4, 5}, BNTrainingReducePublicFormat::NCDHW);
    const auto result = ComputeBNTrainingReducePublicTiling(inputs);

    EXPECT_EQ(result.status, BNTrainingReducePublicStatus::SHAPE_MISMATCH);
}

TEST(BNTrainingReduceTilingTest, SharedValidationRejectsInvalidSmallROutputs)
{
    auto inputs = MakeInputs({1, 64, 1, 3}, BNTrainingReducePublicFormat::NCHW);
    inputs.sumRank = 2;

    EXPECT_EQ(ValidateBNTrainingReducePublicInputs(inputs), BNTrainingReducePublicStatus::SHAPE_MISMATCH);
}

// 驱动注册的 TilingFunc，保证 arch35 tiling 入口在 UT 中被执行
TEST(BNTrainingReduceTilingTest, TilingFuncSmallRPath)
{
    static const char* kPlatformJson = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false,
                          "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l2ub": true,
                          "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
    })";
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aiCoreSpecs;
    std::map<std::string, std::string> intrinsics;
    GetPlatFormInfos(kPlatformJson, socInfos, aiCoreSpecs, intrinsics);
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    gert::StorageShape x = {{1, 64, 1, 3}, {1, 64, 1, 3}};
    gert::StorageShape sum = {{64}, {64}};
    gert::StorageShape squareSum = {{64}, {64}};
    int64_t dummyCompileInfo = 0;
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto* workspaces = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType("BNTrainingReduce")
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&x})
                      .OutputShapes({&sum, &squareSum})
                      .CompileInfo(&dummyCompileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .TilingData(tilingData.get())
                      .Workspace(workspaces)
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aiCoreSpecs);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(TilingFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetTilingKey(), static_cast<uint64_t>(BNTrainingReduceTilingKey::SMALL_R));
    EXPECT_EQ(context->GetBlockDim(), 1U);
}

// 输出 storage format 与输入 x 不一致时，入口应报错并返回失败
TEST(BNTrainingReduceTilingTest, TilingFuncRejectsFormatMismatch)
{
    static const char* kPlatformJson = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false,
                          "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l2ub": true,
                          "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
    })";
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aiCoreSpecs;
    std::map<std::string, std::string> intrinsics;
    GetPlatFormInfos(kPlatformJson, socInfos, aiCoreSpecs, intrinsics);
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    gert::StorageShape x = {{1, 64, 1, 3}, {1, 64, 1, 3}};
    gert::StorageShape sum = {{64}, {64}};
    gert::StorageShape squareSum = {{64}, {64}};
    int64_t dummyCompileInfo = 0;
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto* workspaces = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType("BNTrainingReduce")
                      .NodeIoNum(1, 2)
                      .IrInstanceNum({1})
                      .InputShapes({&x})
                      .OutputShapes({&sum, &squareSum})
                      .CompileInfo(&dummyCompileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_NCHW, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_NCHW, ge::FORMAT_ND)
                      .TilingData(tilingData.get())
                      .Workspace(workspaces)
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aiCoreSpecs);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(TilingFunc(context), ge::GRAPH_FAILED);
}

} // namespace
} // namespace optiling
