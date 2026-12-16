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
    uint64_t expectTilingKey = 0;
    string expectTilingData = "";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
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
