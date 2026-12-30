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
#include <vector>
#include <string>

#include "tiling_case_executor.h"
#include "../../../../op_kernel/softmax_v2_tiling_data.h"

class Softmaxv2Tiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "Softmaxv2Tiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "Softmaxv2Tiling TearDown" << std::endl; }
};

TEST_F(Softmaxv2Tiling, softmaxv2_tiling_fp32)
{
    struct Softmaxv2CompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara(
        "SoftmaxV2",
        {
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND}, // input x
        },
        {
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND}, // output y
        },
        {
            /* attrs */
        },
        &compileInfo,
        64,     // number of cores obtained in the tiling phase
        262144, // the ubsize obtained in the tiling phase
        4096);  // specifies the maximum size of the tiling data in the tiling phase
    TilingInfo result;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, result));
    EXPECT_EQ(result.tilingKey, 0);
    EXPECT_EQ(result.blockNum, 8U);
    ASSERT_EQ(result.workspaceSizes.size(), 1U);
    EXPECT_GE(result.workspaceSizes[0], 16 * 1024 * 1024);
    ASSERT_EQ(result.tilingDataSize, sizeof(SoftmaxV2TilingData));
    EXPECT_EQ(reinterpret_cast<const SoftmaxV2TilingData*>(result.tilingData.get())->dim, 3);
}

TEST_F(Softmaxv2Tiling, softmaxv2_tiling_shared_dim_and_launcher_axes)
{
    struct Softmaxv2CompileInfo {
    } compileInfo;
    gert::TilingContextPara params("SoftmaxV2", {{{{2, 8, 4, 4}, {2, 8, 4, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                   {{{{2, 8, 4, 4}, {2, 8, 4, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                   {{"axes", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({-2})},
                                    {"half_to_float", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                    {"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}},
                                   &compileInfo, 64, 262144, 4096);
    auto checkDim = [&](int32_t expected) {
        TilingInfo result;
        ASSERT_TRUE(ExecuteTiling(params, result));
        ASSERT_EQ(result.tilingDataSize, sizeof(SoftmaxV2TilingData));
        EXPECT_EQ(reinterpret_cast<const SoftmaxV2TilingData*>(result.tilingData.get())->dim, expected);
    };
    checkDim(1);
    params.attrs_.pop_back(); // aclnnSoftmax passes axes and half_to_float.
    checkDim(2);
    params.attrs_ = {{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}};
    checkDim(0);
}

TEST_F(Softmaxv2Tiling, softmaxv2_tiling_negative_dim_rejected)
{
    struct Softmaxv2CompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara("SoftmaxV2",
                                              {
                                                  {{{2, 8, 4, 4}, {2, 8, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 8, 4, 4}, {2, 8, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)}}, &compileInfo, 64,
                                              262144, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(Softmaxv2Tiling, softmaxv2_tiling_dim_out_of_range)
{
    struct Softmaxv2CompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara("SoftmaxV2",
                                              {
                                                  {{{2, 8}, {2, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 8}, {2, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(2)}}, &compileInfo, 64,
                                              262144, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(Softmaxv2Tiling, softmaxv2_tiling_rank_too_large)
{
    struct Softmaxv2CompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara("SoftmaxV2",
                                              {
                                                  {{{1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}}, &compileInfo, 64,
                                              262144, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(Softmaxv2Tiling, softmaxv2_tiling_empty_input_rejected)
{
    struct Softmaxv2CompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara("SoftmaxV2",
                                              {
                                                  {{{0, 4}, {0, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{0, 4}, {0, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}}, &compileInfo, 64,
                                              262144, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(Softmaxv2Tiling, softmaxv2_tiling_empty_partitions_have_no_tail)
{
    struct Softmaxv2CompileInfo {
    } compileInfo;
    for (int64_t rows = 1; rows <= 7; ++rows) {
        gert::TilingContextPara params(
            "SoftmaxV2", {{{{rows, 1, 1, 137}, {rows, 1, 1, 137}}, ge::DT_FLOAT, ge::FORMAT_ND}},
            {{{{rows, 1, 1, 137}, {rows, 1, 1, 137}}, ge::DT_FLOAT, ge::FORMAT_ND}},
            {{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(3)}}, &compileInfo, 64, 262144, 4096);
        TilingInfo result;
        ASSERT_TRUE(ExecuteTiling(params, result));
        const auto* tiling = reinterpret_cast<const SoftmaxV2TilingData*>(result.tilingData.get());
        ASSERT_NE(tiling, nullptr);
        EXPECT_EQ(tiling->small_tile_times, 0U);
        EXPECT_EQ(tiling->small_tail_num, 0U);
        EXPECT_EQ(tiling->big_tile_times, 1U);
        EXPECT_EQ(tiling->big_tail_num, 1U);
    }
}

TEST_F(Softmaxv2Tiling, softmaxv2_tiling_reduction_groups_are_core_owned)
{
    struct Softmaxv2CompileInfo {
    } compileInfo;
    gert::TilingContextPara params("SoftmaxV2", {{{{2, 8, 4, 4}, {2, 8, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                   {{{{2, 8, 4, 4}, {2, 8, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                   {{"axes", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1})},
                                    {"half_to_float", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                    {"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}},
                                   &compileInfo, 64, 262144, 4096);
    TilingInfo result;
    ASSERT_TRUE(ExecuteTiling(params, result));
    const auto* tiling = reinterpret_cast<const SoftmaxV2TilingData*>(result.tilingData.get());
    ASSERT_NE(tiling, nullptr);
    EXPECT_EQ(result.blockNum, 2U);
    EXPECT_EQ(tiling->partnum, 2U);
    EXPECT_EQ(tiling->small_tile_length, 32U);
    EXPECT_EQ(tiling->big_tile_length, 33U);
}

TEST_F(Softmaxv2Tiling, softmaxv2_tiling_workspace_matches_reduction_arrays)
{
    struct Softmaxv2CompileInfo {
    } compileInfo;
    gert::TilingContextPara params(
        "SoftmaxV2", {{{{8, 1024, 1024, 2}, {8, 1024, 1024, 2}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{8, 1024, 1024, 2}, {8, 1024, 1024, 2}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(3)}}, &compileInfo, 64, 262144, 4096);
    TilingInfo result;
    ASSERT_TRUE(ExecuteTiling(params, result));
    ASSERT_EQ(result.workspaceSizes.size(), 1U);
    EXPECT_GE(result.workspaceSizes[0], 64ULL * 1024ULL * 1024ULL);
}

TEST_F(Softmaxv2Tiling, softmaxv2_tiling_rejects_insufficient_ub_for_kernel_queues)
{
    struct Softmaxv2CompileInfo {
    } compileInfo;
    gert::TilingContextPara params("SoftmaxV2", {{{{1, 1, 1, 4096}, {1, 1, 1, 4096}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                   {{{{1, 1, 1, 4096}, {1, 1, 1, 4096}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                   {{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(3)}}, &compileInfo, 64, 196608,
                                   4096);
    ExecuteTestCase(params, ge::GRAPH_FAILED);
}
