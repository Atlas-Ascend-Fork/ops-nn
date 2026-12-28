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
#include <initializer_list>
#include "infer_shape_context_faker.h"
#include "infershape_case_executor.h"

TEST(ActiveRotatedFilterGradInferShape, Filter)
{
    gert::InfershapeContextPara context("ActiveRotatedFilterGrad",
                                        {{{{8, 6, 3, 3}, {8, 6, 3, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{2, 3, 3, 4}, {2, 3, 3, 4}}, ge::DT_INT64, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{2, 3, 2, 3, 3}});
}

TEST(ActiveRotatedFilterGradInferShape, DynamicRotation)
{
    gert::InfershapeContextPara context("ActiveRotatedFilterGrad",
                                        {{{{8, -1, 3, 3}, {8, -1, 3, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{2, 3, 3, -1}, {2, 3, 3, -1}}, ge::DT_INT64, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{-1, -1, 2, 3, 3}});
}

TEST(ActiveRotatedFilterGradInferShape, UnknownRank)
{
    gert::InfershapeContextPara context(
        "ActiveRotatedFilterGrad",
        {{{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND}, {{{2, 3, 3, 4}, {2, 3, 3, 4}}, ge::DT_INT64, ge::FORMAT_ND}},
        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{-1, -1, -1, -1, -1}});
}

TEST(ActiveRotatedFilterGradInferShape, ZeroRotations)
{
    gert::InfershapeContextPara context("ActiveRotatedFilterGrad",
                                        {{{{8, 6, 3, 3}, {8, 6, 3, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{2, 3, 3, 0}, {2, 3, 3, 0}}, ge::DT_INT64, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}

TEST(ActiveRotatedFilterGradInferShape, InvalidRank)
{
    gert::InfershapeContextPara context(
        "ActiveRotatedFilterGrad",
        {{{{8, 6}, {8, 6}}, ge::DT_FLOAT, ge::FORMAT_ND}, {{{2, 3, 3, 4}, {2, 3, 3, 4}}, ge::DT_INT64, ge::FORMAT_ND}},
        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}

TEST(ActiveRotatedFilterGradInferShape, NonDivisibleRotations)
{
    gert::InfershapeContextPara context("ActiveRotatedFilterGrad",
                                        {{{{5, 6, 3, 3}, {5, 6, 3, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{2, 3, 3, 2}, {2, 3, 3, 2}}, ge::DT_INT64, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}

TEST(ActiveRotatedFilterGradInferShape, NonDivisibleOrientations)
{
    gert::InfershapeContextPara context("ActiveRotatedFilterGrad",
                                        {{{{8, 5, 3, 3}, {8, 5, 3, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{2, 3, 3, 2}, {2, 3, 3, 2}}, ge::DT_INT64, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}

TEST(ActiveRotatedFilterGradInferShape, DynamicOutputPlanes)
{
    gert::InfershapeContextPara context("ActiveRotatedFilterGrad",
                                        {{{{-1, 6, 3, 3}, {-1, 6, 3, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{2, 3, 3, 2}, {2, 3, 3, 2}}, ge::DT_INT64, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{-1, 3, 2, 3, 3}});
}

TEST(ActiveRotatedFilterGradInferShape, ZeroOrientations)
{
    gert::InfershapeContextPara context("ActiveRotatedFilterGrad",
                                        {{{{8, 6, 3, 3}, {8, 6, 3, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{0, 3, 3, 2}, {0, 3, 3, 2}}, ge::DT_INT64, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}

namespace {
void CheckInvalidShape(std::initializer_list<int64_t> input, std::initializer_list<int64_t> indices)
{
    gert::InfershapeContextPara context(
        "ActiveRotatedFilterGrad",
        {{{input, input}, ge::DT_FLOAT, ge::FORMAT_ND}, {{indices, indices}, ge::DT_INT64, ge::FORMAT_ND}},
        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}
} // namespace

TEST(ActiveRotatedFilterGradInferShape, HeightMismatch) { CheckInvalidShape({8, 6, 3, 3}, {2, 4, 3, 4}); }

TEST(ActiveRotatedFilterGradInferShape, WidthMismatch) { CheckInvalidShape({8, 6, 3, 3}, {2, 3, 4, 4}); }

TEST(ActiveRotatedFilterGradInferShape, ZeroChannels) { CheckInvalidShape({0, 6, 3, 3}, {2, 3, 3, 4}); }

TEST(ActiveRotatedFilterGradInferShape, ZeroHeight) { CheckInvalidShape({8, 6, 0, 3}, {2, -1, 3, 4}); }

TEST(ActiveRotatedFilterGradInferShape, NegativeIndexWidth) { CheckInvalidShape({8, 6, 3, -1}, {2, 3, -3, 4}); }

TEST(ActiveRotatedFilterGradInferShape, InvalidIndicesRank) { CheckInvalidShape({8, 6, 3, 3}, {2, 3, 4}); }

TEST(ActiveRotatedFilterGradInferShape, UnknownIndicesRankWithZeroWidth) { CheckInvalidShape({8, 6, 3, 0}, {-2}); }

TEST(ActiveRotatedFilterGradInferShape, PartiallyKnownSpatialDimensions)
{
    gert::InfershapeContextPara context("ActiveRotatedFilterGrad",
                                        {{{{8, 6, -1, 3}, {8, 6, -1, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{2, 4, -1, 4}, {2, 4, -1, 4}}, ge::DT_INT64, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{2, 3, 2, 4, -1}});
}
