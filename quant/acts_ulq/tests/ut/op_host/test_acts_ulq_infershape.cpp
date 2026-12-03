/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infer_shape_context_faker.h"
#include "infershape_case_executor.h"

class ActsULQInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ActsULQInfershapeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ActsULQInfershapeTest TearDown" << std::endl; }
};

// positive: 3D x with scalar clamps — all four outputs inherit the x shape
TEST_F(ActsULQInfershapeTest, infershape_3d_success)
{
    gert::InfershapeContextPara para("ActsULQ",
                                     {
                                         {{{2, 4, 8}, {2, 4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {"fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                         {"num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8)},
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 4, 8}, {2, 4, 8}, {2, 4, 8}, {2, 4, 8}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// positive: scalar x (rank 0) with scalar clamps
TEST_F(ActsULQInfershapeTest, infershape_scalar_success)
{
    gert::InfershapeContextPara para("ActsULQ",
                                     {
                                         {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                     },
                                     {
                                         {"fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                         {"num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8)},
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {{}, {}, {}, {}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// positive: rank-9 x — rank has no operator-level upper bound, all four outputs
// inherit the x shape unchanged
TEST_F(ActsULQInfershapeTest, infershape_rank9_success)
{
    gert::InfershapeContextPara para(
        "ActsULQ",
        {
            {{{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)},
            {"num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{1, 1, 1, 1, 1, 1, 1, 1, 1},
                                                           {1, 1, 1, 1, 1, 1, 1, 1, 1},
                                                           {1, 1, 1, 1, 1, 1, 1, 1, 1},
                                                           {1, 1, 1, 1, 1, 1, 1, 1, 1}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// positive: dynamic x (-1 dim marker) — unknown dims are inherited as-is by all four outputs
TEST_F(ActsULQInfershapeTest, infershape_dynamic_x_dim_success)
{
    gert::InfershapeContextPara para("ActsULQ",
                                     {
                                         {{{-1, 4, 8}, {-1, 4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {"fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                         {"num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8)},
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {{-1, 4, 8}, {-1, 4, 8}, {-1, 4, 8}, {-1, 4, 8}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// positive: clamp_min with 2 elements — shape inference no longer validates clamp shapes
// (the scalar numel==1 check is enforced at the tiling stage; see tiling UT)
TEST_F(ActsULQInfershapeTest, infershape_clamp_min_size2_success)
{
    gert::InfershapeContextPara para("ActsULQ",
                                     {
                                         {{{2, 4, 8}, {2, 4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{2}, {2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {"fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                         {"num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8)},
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 4, 8}, {2, 4, 8}, {2, 4, 8}, {2, 4, 8}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// positive: clamp_max with 3 elements — shape inference no longer validates clamp shapes
// (the scalar numel==1 check is enforced at the tiling stage; see tiling UT)
TEST_F(ActsULQInfershapeTest, infershape_clamp_max_size3_success)
{
    gert::InfershapeContextPara para("ActsULQ",
                                     {
                                         {{{2, 4, 8}, {2, 4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {"fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                         {"num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8)},
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 4, 8}, {2, 4, 8}, {2, 4, 8}, {2, 4, 8}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// positive: dynamic clamp_min (-1 marker) — clamp shapes are not consumed by shape inference
TEST_F(ActsULQInfershapeTest, infershape_dynamic_clamp_min_success)
{
    gert::InfershapeContextPara para("ActsULQ",
                                     {
                                         {{{2, 4, 8}, {2, 4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{-1}, {-1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {"fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                         {"num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8)},
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 4, 8}, {2, 4, 8}, {2, 4, 8}, {2, 4, 8}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// positive: unknown-rank x ({-2} marker) — the four outputs inherit the unknown-rank
// shape as-is; clamp shapes are not consumed by shape inference
TEST_F(ActsULQInfershapeTest, infershape_unknown_rank_x_success)
{
    gert::InfershapeContextPara para("ActsULQ",
                                     {
                                         {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{2}, {2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {"fixed_min", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                         {"num_bits", Ops::NN::AnyValue::CreateFrom<int64_t>(8)},
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {{-2}, {-2}, {-2}, {-2}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}
