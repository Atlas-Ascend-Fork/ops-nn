/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_lp_norm_update_infershape.cpp
 * \brief LpNormUpdate InferShape UT（标准 Host UT runner）
 *
 * 直接调用注册在 OpImplRegistry 中的 InferShape4LpNormUpdate，覆盖：
 *   - 常规 2D/5D shape 原样透传
 *   - 0D 标量、含 0 维、含动态维 -1 的 shape
 *   - UnknownRank(-2) 输出保持 UnknownRank
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "infershape_test_util.h"
#include "kernel_run_context_facker.h"

namespace {

class LpNormUpdateInfershape : public testing::Test {};

void CheckLpNormUpdateInferShape(const std::vector<int64_t>& inputShape, ge::graphStatus expectStatus,
                                 const std::vector<int64_t>& expectShape)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("LpNormUpdate");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);

    auto xShape = CreateShape(inputShape);
    gert::Shape yShape;
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("LpNormUpdate")
                      .NodeIoNum(1, 1)
                      .IrInputNum(1)
                      .IrInstanceNum({1}, {1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);

    ASSERT_EQ(impl->infer_shape(context), expectStatus);
    if (expectStatus == ge::GRAPH_SUCCESS) {
        EXPECT_EQ(*context->GetOutputShape(0), CreateShape(expectShape));
    }
}

} // namespace

TEST_F(LpNormUpdateInfershape, TwoDShape) { CheckLpNormUpdateInferShape({8, 16}, ge::GRAPH_SUCCESS, {8, 16}); }

TEST_F(LpNormUpdateInfershape, Preserves5DShape)
{
    CheckLpNormUpdateInferShape({2, 3, 4, 5, 6}, ge::GRAPH_SUCCESS, {2, 3, 4, 5, 6});
}

TEST_F(LpNormUpdateInfershape, PreservesEmptyDim) { CheckLpNormUpdateInferShape({0}, ge::GRAPH_SUCCESS, {0}); }

TEST_F(LpNormUpdateInfershape, PreservesScalarRank0) { CheckLpNormUpdateInferShape({}, ge::GRAPH_SUCCESS, {}); }

TEST_F(LpNormUpdateInfershape, PreservesDynamicDim)
{
    CheckLpNormUpdateInferShape({2, -1, 4}, ge::GRAPH_SUCCESS, {2, -1, 4});
}

TEST_F(LpNormUpdateInfershape, UnknownRank) { CheckLpNormUpdateInferShape({-2}, ge::GRAPH_SUCCESS, {-2}); }
