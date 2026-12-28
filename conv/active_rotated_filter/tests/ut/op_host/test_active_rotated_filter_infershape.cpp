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
#include <limits>
#include "infer_shape_context_faker.h"
#include "infershape_case_executor.h"

TEST(ActiveRotatedFilterInferShape, Filter)
{
    gert::InfershapeContextPara context("ActiveRotatedFilter",
                                        {{{{2, 3, 2, 3, 3}, {2, 3, 2, 3, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{2, 3, 3, 4}, {2, 3, 3, 4}}, ge::DT_INT64, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{8, 6, 3, 3}});
}

TEST(ActiveRotatedFilterInferShape, DynamicOrientation)
{
    gert::InfershapeContextPara context("ActiveRotatedFilter",
                                        {{{{2, 3, -1, 3, 3}, {2, 3, -1, 3, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{-1, 3, 3, 4}, {-1, 3, 3, 4}}, ge::DT_INT64, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{8, -1, 3, 3}});
}

TEST(ActiveRotatedFilterInferShape, UnknownRank)
{
    gert::InfershapeContextPara context("ActiveRotatedFilter",
                                        {{{{2, 3, 2, 3, 3}, {2, 3, 2, 3, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{-2}, {-2}}, ge::DT_INT64, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{-1, -1, -1, -1}});
}

TEST(ActiveRotatedFilterInferShape, InvalidRank)
{
    gert::InfershapeContextPara context("ActiveRotatedFilter",
                                        {{{{2, 3, 2, 3}, {2, 3, 2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{2, 3, 3, 4}, {2, 3, 3, 4}}, ge::DT_INT64, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}

TEST(ActiveRotatedFilterInferShape, OverflowOutputPlanes)
{
    gert::InfershapeContextPara context(
        "ActiveRotatedFilter",
        {{{{std::numeric_limits<int64_t>::max(), 3, 2, 3, 3}, {std::numeric_limits<int64_t>::max(), 3, 2, 3, 3}},
          ge::DT_FLOAT,
          ge::FORMAT_ND},
         {{{2, 3, 3, 2}, {2, 3, 3, 2}}, ge::DT_INT64, ge::FORMAT_ND}},
        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}

TEST(ActiveRotatedFilterInferShape, OverflowInputPlanes)
{
    gert::InfershapeContextPara context(
        "ActiveRotatedFilter",
        {{{{2, std::numeric_limits<int64_t>::max(), 2, 3, 3}, {2, std::numeric_limits<int64_t>::max(), 2, 3, 3}},
          ge::DT_FLOAT,
          ge::FORMAT_ND},
         {{{2, 3, 3, 2}, {2, 3, 3, 2}}, ge::DT_INT64, ge::FORMAT_ND}},
        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}

namespace {
void CheckInvalidShape(std::initializer_list<int64_t> input, std::initializer_list<int64_t> indices)
{
    gert::InfershapeContextPara context(
        "ActiveRotatedFilter",
        {{{input, input}, ge::DT_FLOAT, ge::FORMAT_ND}, {{indices, indices}, ge::DT_INT64, ge::FORMAT_ND}},
        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}
} // namespace

TEST(ActiveRotatedFilterInferShape, OrientationMismatch) { CheckInvalidShape({2, 3, 2, 3, 3}, {1, 3, 3, 4}); }

TEST(ActiveRotatedFilterInferShape, HeightMismatch) { CheckInvalidShape({2, 3, 2, 3, 3}, {2, 4, 3, 4}); }

TEST(ActiveRotatedFilterInferShape, WidthMismatch) { CheckInvalidShape({2, 3, 2, 3, 3}, {2, 3, 4, 4}); }

TEST(ActiveRotatedFilterInferShape, ZeroPlanes) { CheckInvalidShape({0, 3, 2, 3, 3}, {2, 3, 3, 4}); }

TEST(ActiveRotatedFilterInferShape, NegativeWidth) { CheckInvalidShape({2, 3, 2, 3, -3}, {2, 3, -1, 4}); }

TEST(ActiveRotatedFilterInferShape, ZeroRotations) { CheckInvalidShape({2, 3, 2, 3, 3}, {2, 3, 3, 0}); }

TEST(ActiveRotatedFilterInferShape, InvalidIndicesRank) { CheckInvalidShape({2, 3, 2, 3, 3}, {2, 3, 4}); }

TEST(ActiveRotatedFilterInferShape, InvalidIndicesWithUnknownRank) { CheckInvalidShape({-2}, {2, 0, 3, 4}); }

TEST(ActiveRotatedFilterInferShape, PartiallyKnownSpatialDimensions)
{
    gert::InfershapeContextPara context("ActiveRotatedFilter",
                                        {{{{2, 3, 2, -1, 3}, {2, 3, 2, -1, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{2, 4, -1, 4}, {2, 4, -1, 4}}, ge::DT_INT64, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{8, 6, -1, 3}});
}
