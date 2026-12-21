/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "ut_op_common.h"
#include "ut_op_util.h"

using ut_util::ToVector;

class ChunkLossInferShape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ChunkLossInferShape SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ChunkLossInferShape TearDown" << std::endl; }
};

TEST_F(ChunkLossInferShape, chunk_loss_infershape_fp16_normal)
{
    const auto check = [](gert::StorageShape hiddenShape, gert::StorageShape weightShape,
                          gert::StorageShape labelsShape, ge::graphStatus expected, int64_t m, int64_t h) {
        gert::StorageShape lossShape = {{}, {}};
        gert::StorageShape maxShape = {{1}, {1}};
        gert::StorageShape sumShape = {{1}, {1}};
        gert::StorageShape dHShape = {{1, 1}, {1, 1}};

        auto holder = gert::InferShapeContextFaker()
                          .SetOpType("ChunkLoss")
                          .NodeIoNum(3, 4)
                          .IrInstanceNum({1, 1, 1})
                          .InputShapes({&hiddenShape, &weightShape, &labelsShape})
                          .OutputShapes({&lossShape, &maxShape, &sumShape, &dHShape})
                          .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeAttrs({{"alpha", Ops::NN::AnyValue::CreateFrom<float>(4.0f)},
                                      {"ignore_index", Ops::NN::AnyValue::CreateFrom<int64_t>(-100)}})
                          .Build();

        gert::InferShapeContext* context = holder.GetContext<gert::InferShapeContext>();
        auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ChunkLoss")->infer_shape;
        ASSERT_NE(inferShapeFunc, nullptr);
        ASSERT_EQ(inferShapeFunc(context), expected);
        if (expected == ge::GRAPH_SUCCESS) {
            EXPECT_EQ(ToVector(*context->GetOutputShape(0)), (std::vector<int64_t>{}));
            EXPECT_EQ(ToVector(*context->GetOutputShape(1)), (std::vector<int64_t>{m}));
            EXPECT_EQ(ToVector(*context->GetOutputShape(2)), (std::vector<int64_t>{m}));
            EXPECT_EQ(ToVector(*context->GetOutputShape(3)), (std::vector<int64_t>{m, h}));
        }
    };
    check({{4, 8}, {4, 8}}, {{16, 8}, {16, 8}}, {{4}, {4}}, ge::GRAPH_SUCCESS, 4, 8);
    check({{-1, 8}, {-1, 8}}, {{16, 8}, {16, 8}}, {{-1}, {-1}}, ge::GRAPH_SUCCESS, -1, 8);
    check({{-1, -1}, {-1, -1}}, {{16, 8}, {16, 8}}, {{4}, {4}}, ge::GRAPH_SUCCESS, 4, 8);
    check({{-2}, {-2}}, {{16, 8}, {16, 8}}, {{4}, {4}}, ge::GRAPH_SUCCESS, 4, 8);
    check({{-2}, {-2}}, {{-2}, {-2}}, {{-2}, {-2}}, ge::GRAPH_SUCCESS, -1, -1);
    check({{4, -1}, {4, -1}}, {{16, 8}, {16, 8}}, {{3}, {3}}, ge::GRAPH_FAILED, 0, 0);
    check({{-1, 8}, {-1, 8}}, {{16, 0}, {16, 0}}, {{4}, {4}}, ge::GRAPH_FAILED, 0, 0);
    check({{-2}, {-2}}, {{16, 8}, {16, 8}}, {{0}, {0}}, ge::GRAPH_FAILED, 0, 0);
}

TEST_F(ChunkLossInferShape, chunk_loss_infershape_bf16_normal)
{
    gert::StorageShape hiddenShape = {{128, 256}, {128, 256}};
    gert::StorageShape weightShape = {{512, 256}, {512, 256}};
    gert::StorageShape labelsShape = {{128}, {128}};
    gert::StorageShape lossShape = {{}, {}};
    gert::StorageShape maxShape = {{1}, {1}};
    gert::StorageShape sumShape = {{1}, {1}};
    gert::StorageShape dHShape = {{1, 1}, {1, 1}};

    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("ChunkLoss")
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&hiddenShape, &weightShape, &labelsShape})
                      .OutputShapes({&lossShape, &maxShape, &sumShape, &dHShape})
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"alpha", Ops::NN::AnyValue::CreateFrom<float>(1.0f)},
                                  {"ignore_index", Ops::NN::AnyValue::CreateFrom<int64_t>(-100)}})
                      .Build();

    gert::InferShapeContext* context = holder.GetContext<gert::InferShapeContext>();
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ChunkLoss")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);

    EXPECT_EQ(ToVector(*context->GetOutputShape(0)), (std::vector<int64_t>{}));
    EXPECT_EQ(ToVector(*context->GetOutputShape(1)), (std::vector<int64_t>{128}));
    EXPECT_EQ(ToVector(*context->GetOutputShape(2)), (std::vector<int64_t>{128}));
    EXPECT_EQ(ToVector(*context->GetOutputShape(3)), (std::vector<int64_t>{128, 256}));
}

TEST_F(ChunkLossInferShape, chunk_loss_infershape_invalid_rank)
{
    gert::StorageShape hiddenShape = {{4, 8, 1}, {4, 8, 1}};
    gert::StorageShape weightShape = {{16, 8}, {16, 8}};
    gert::StorageShape labelsShape = {{4}, {4}};
    gert::StorageShape lossShape = {{}, {}};
    gert::StorageShape maxShape = {{1}, {1}};
    gert::StorageShape sumShape = {{1}, {1}};
    gert::StorageShape dHShape = {{1, 1}, {1, 1}};

    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("ChunkLoss")
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&hiddenShape, &weightShape, &labelsShape})
                      .OutputShapes({&lossShape, &maxShape, &sumShape, &dHShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"alpha", Ops::NN::AnyValue::CreateFrom<float>(4.0f)},
                                  {"ignore_index", Ops::NN::AnyValue::CreateFrom<int64_t>(-100)}})
                      .Build();

    gert::InferShapeContext* context = holder.GetContext<gert::InferShapeContext>();
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ChunkLoss")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_FAILED);
}

TEST_F(ChunkLossInferShape, chunk_loss_infershape_m_mismatch)
{
    gert::StorageShape hiddenShape = {{4, 8}, {4, 8}};
    gert::StorageShape weightShape = {{16, 8}, {16, 8}};
    gert::StorageShape labelsShape = {{3}, {3}};
    gert::StorageShape lossShape = {{}, {}};
    gert::StorageShape maxShape = {{1}, {1}};
    gert::StorageShape sumShape = {{1}, {1}};
    gert::StorageShape dHShape = {{1, 1}, {1, 1}};

    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("ChunkLoss")
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&hiddenShape, &weightShape, &labelsShape})
                      .OutputShapes({&lossShape, &maxShape, &sumShape, &dHShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"alpha", Ops::NN::AnyValue::CreateFrom<float>(4.0f)},
                                  {"ignore_index", Ops::NN::AnyValue::CreateFrom<int64_t>(-100)}})
                      .Build();

    gert::InferShapeContext* context = holder.GetContext<gert::InferShapeContext>();
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ChunkLoss")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_FAILED);
}

TEST_F(ChunkLossInferShape, chunk_loss_infershape_h_mismatch)
{
    gert::StorageShape hiddenShape = {{4, 8}, {4, 8}};
    gert::StorageShape weightShape = {{16, 7}, {16, 7}};
    gert::StorageShape labelsShape = {{4}, {4}};
    gert::StorageShape lossShape = {{}, {}};
    gert::StorageShape maxShape = {{1}, {1}};
    gert::StorageShape sumShape = {{1}, {1}};
    gert::StorageShape dHShape = {{1, 1}, {1, 1}};

    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("ChunkLoss")
                      .NodeIoNum(3, 4)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&hiddenShape, &weightShape, &labelsShape})
                      .OutputShapes({&lossShape, &maxShape, &sumShape, &dHShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"alpha", Ops::NN::AnyValue::CreateFrom<float>(4.0f)},
                                  {"ignore_index", Ops::NN::AnyValue::CreateFrom<int64_t>(-100)}})
                      .Build();

    gert::InferShapeContext* context = holder.GetContext<gert::InferShapeContext>();
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("ChunkLoss")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);
    EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_FAILED);
}
