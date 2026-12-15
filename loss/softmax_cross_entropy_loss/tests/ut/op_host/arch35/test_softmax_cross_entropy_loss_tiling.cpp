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
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
using namespace ge;

class SoftmaxCrossEntropyLossTiling : public testing::Test {
public:
    static void SetUpTestCase() { cout << "SoftmaxCrossEntropyLossTiling SetUp" << endl; }
    static void TearDownTestCase() { cout << "SoftmaxCrossEntropyLossTiling TearDown" << endl; }
};

struct SoftmaxCrossEntropyLossCompileInfo {};

// 常量：与tiling实现一致（partials从workspace元素偏移0开始）
static constexpr int64_t WS_LOSS_OFFSET = 0;

TEST_F(SoftmaxCrossEntropyLossTiling, shape_ok_mean_default_attrs)
{
    // 无属性时使用默认值：reduction="mean"、ignore_index=0；coreNum=16 -> blockDim=min(16,3)=3
    SoftmaxCrossEntropyLossCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SoftmaxCrossEntropyLoss",
                                              {
                                                  {{{3, 5}, {3, 5}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{3}, {3}}, ge::DT_INT64, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{3, 5}, {3, 5}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {}, &compileInfo, 16, 262144, 4096);
    const int64_t nRows = 3;
    const uint64_t blockDim = 3;
    uint64_t expectTilingKey = 2 | (1UL << 3); // Reduction=mean(2), HasWeights=0, LabelsInt64
    const string expectTilingData = to_string(nRows) + " 5 0 " + to_string(WS_LOSS_OFFSET) + " " +
                                    to_string(WS_LOSS_OFFSET + 4 * static_cast<int64_t>(blockDim)) + " ";
    vector<size_t> expectWorkspaces = {4 * blockDim * sizeof(float)};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SoftmaxCrossEntropyLossTiling, shape_ok_none)
{
    SoftmaxCrossEntropyLossCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "SoftmaxCrossEntropyLoss",
        {
            {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3}, {3}}, ge::DT_INT64, ge::FORMAT_ND},
        },
        {
            {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        // 属性须按op_proto顺序写全（ignore_index在前、reduction在后），tiling按下标读取
        {{"ignore_index", Ops::NN::AnyValue::CreateFrom<int64_t>(-100)},
         {"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("none")}},
        &compileInfo, 16, 262144, 4096);
    uint64_t expectTilingKey = 0 | (1UL << 3); // Reduction=none(0), HasWeights=0, LabelsInt64
    // none归约时ws_size置0（与workspace一致，kernel不会访问workspace）
    const string expectTilingData = "3 5 -100 " + to_string(WS_LOSS_OFFSET) + " " + to_string(WS_LOSS_OFFSET) + " ";
    vector<size_t> expectWorkspaces = {0}; // none归约无核间同步，不需要workspace
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SoftmaxCrossEntropyLossTiling, shape_ok_sum_with_weights)
{
    SoftmaxCrossEntropyLossCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SoftmaxCrossEntropyLoss",
                                              {
                                                  {{{12, 11}, {12, 11}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{12}, {12}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{11}, {11}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{12, 11}, {12, 11}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {{"ignore_index", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                               {"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("sum")}},
                                              &compileInfo, 16, 262144, 4096);
    const int64_t nRows = 12;
    // coreNum=16 -> AIC=16, AIV=16, MIX_AIC_1_2组数上界 = min(16, 16/2) = 8 -> blockDim = min(8, 12) = 8
    const uint64_t blockDim = 8;
    uint64_t expectTilingKey = 1 | (1UL << 2); // Reduction=sum(1), HasWeights=1, LabelsInt32
    const string expectTilingData = to_string(nRows) + " 11 0 " + to_string(WS_LOSS_OFFSET) + " " +
                                    to_string(WS_LOSS_OFFSET + 4 * static_cast<int64_t>(blockDim)) + " ";
    vector<size_t> expectWorkspaces = {4 * blockDim * sizeof(float)};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SoftmaxCrossEntropyLossTiling, shape_ok_3d_scores)
{
    // 高维scores (2,3,4)：展平为N=6，C=4；labels (2,3)
    SoftmaxCrossEntropyLossCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SoftmaxCrossEntropyLoss",
                                              {
                                                  {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 3}, {2, 3}}, ge::DT_INT64, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {{"ignore_index", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                               {"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("mean")}},
                                              &compileInfo, 16, 262144, 4096);
    const int64_t nRows = 6;
    const uint64_t blockDim = 6;
    uint64_t expectTilingKey = 2 | (1UL << 3); // mean, no weights, int64 labels
    const string expectTilingData = to_string(nRows) + " 4 0 " + to_string(WS_LOSS_OFFSET) + " " +
                                    to_string(WS_LOSS_OFFSET + 4 * static_cast<int64_t>(blockDim)) + " ";
    vector<size_t> expectWorkspaces = {4 * blockDim * sizeof(float)};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SoftmaxCrossEntropyLossTiling, labels_rank_mismatch)
{
    SoftmaxCrossEntropyLossCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SoftmaxCrossEntropyLoss",
                                              {
                                                  {{{3, 5}, {3, 5}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{3, 2}, {3, 2}}, ge::DT_INT64, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{3, 5}, {3, 5}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {}, &compileInfo, 16, 262144, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(SoftmaxCrossEntropyLossTiling, labels_size_mismatch)
{
    SoftmaxCrossEntropyLossCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SoftmaxCrossEntropyLoss",
                                              {
                                                  {{{4, 5}, {4, 5}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{3}, {3}}, ge::DT_INT64, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{4, 5}, {4, 5}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {}, &compileInfo, 16, 262144, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(SoftmaxCrossEntropyLossTiling, weights_shape_mismatch)
{
    SoftmaxCrossEntropyLossCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SoftmaxCrossEntropyLoss",
                                              {
                                                  {{{3, 5}, {3, 5}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{3}, {3}}, ge::DT_INT64, ge::FORMAT_ND},
                                                  {{{4}, {4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{3, 5}, {3, 5}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {}, &compileInfo, 16, 262144, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(SoftmaxCrossEntropyLossTiling, invalid_reduction)
{
    SoftmaxCrossEntropyLossCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SoftmaxCrossEntropyLoss",
                                              {
                                                  {{{3, 5}, {3, 5}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{3}, {3}}, ge::DT_INT64, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{3, 5}, {3, 5}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {{"ignore_index", Ops::NN::AnyValue::CreateFrom<int64_t>(-100)},
                                               {"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("max")}},
                                              &compileInfo, 16, 262144, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// BF16输入/输出：与FP16同路径（入口拓宽FP32、出口收窄），tiling结果与dtype无关
TEST_F(SoftmaxCrossEntropyLossTiling, dtype_bf16_ok)
{
    SoftmaxCrossEntropyLossCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SoftmaxCrossEntropyLoss",
                                              {
                                                  {{{12, 11}, {12, 11}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{12}, {12}}, ge::DT_INT64, ge::FORMAT_ND},
                                                  {{{11}, {11}}, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1}, {1}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{12, 11}, {12, 11}}, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {{"ignore_index", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                               {"reduction", Ops::NN::AnyValue::CreateFrom<std::string>("sum")}},
                                              &compileInfo, 16, 262144, 4096);
    const int64_t nRows = 12;
    // coreNum=16 -> AIC=16, AIV=16, MIX_AIC_1_2组数上界 = min(16, 16/2) = 8 -> blockDim = min(8, 12) = 8
    const uint64_t blockDim = 8;
    uint64_t expectTilingKey = 1 | (1UL << 2) | (1UL << 3); // Reduction=sum(1), HasWeights=1, LabelsInt64
    const string expectTilingData = to_string(nRows) + " 11 0 " + to_string(WS_LOSS_OFFSET) + " " +
                                    to_string(WS_LOSS_OFFSET + 4 * static_cast<int64_t>(blockDim)) + " ";
    vector<size_t> expectWorkspaces = {4 * blockDim * sizeof(float)};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// op_proto声明的DOUBLE本实现不支持，须在tiling阶段明确拒绝
TEST_F(SoftmaxCrossEntropyLossTiling, dtype_double_rejected)
{
    SoftmaxCrossEntropyLossCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SoftmaxCrossEntropyLoss",
                                              {
                                                  {{{3, 5}, {3, 5}}, ge::DT_DOUBLE, ge::FORMAT_ND},
                                                  {{{3}, {3}}, ge::DT_INT64, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1}, {1}}, ge::DT_DOUBLE, ge::FORMAT_ND},
                                                  {{{3, 5}, {3, 5}}, ge::DT_DOUBLE, ge::FORMAT_ND},
                                              },
                                              {}, &compileInfo, 16, 262144, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}
