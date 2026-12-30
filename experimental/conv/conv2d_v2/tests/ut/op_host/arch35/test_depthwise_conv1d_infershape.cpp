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
#include "infer_shape_context_faker.h"
#include "register/op_impl_registry.h"
#include "op_impl_registry.h"
#include "../../../../op_graph/depthwise_conv1d_proto.h"

namespace {
using Ops::NN::AnyValue;

void CheckInference(gert::Shape x, gert::Shape weight, gert::Shape bias, gert::Shape expected, int64_t pad = 0,
                    int64_t dilation = 1, int64_t hasBias = 1)
{
    gert::Shape y;
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("DepthwiseConv1d")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&x, &weight, &bias})
                      .OutputShapes({&y})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"pad", AnyValue::CreateFrom<int64_t>(pad)},
                                  {"has_bias", AnyValue::CreateFrom<int64_t>(hasBias)},
                                  {"is_nlc", AnyValue::CreateFrom<int64_t>(0)},
                                  {"dilation", AnyValue::CreateFrom<int64_t>(dilation)},
                                  {"enable_hf32", AnyValue::CreateFrom<int64_t>(0)}})
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("DepthwiseConv1d");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    if (expected.GetDimNum() == 0) {
        EXPECT_EQ(impl->infer_shape(context), ge::GRAPH_FAILED);
        return;
    }
    ASSERT_EQ(impl->infer_shape(context), ge::GRAPH_SUCCESS);
    const auto* actual = context->GetOutputShape(0);
    ASSERT_NE(actual, nullptr);
    ASSERT_EQ(actual->GetDimNum(), expected.GetDimNum());
    for (size_t i = 0; i < expected.GetDimNum(); ++i) {
        EXPECT_EQ(actual->GetDim(i), expected.GetDim(i));
    }
}

TEST(DepthwiseConv1dInferShape, ConcreteAndPlaceholder)
{
    CheckInference({1, 16, 4}, {16, 1, 4}, {16}, {1, 16, 1});
    CheckInference({1, 16, 8}, {16, 1, 4}, {16, 1, 4}, {1, 16, 6}, 2, 2, 0);
}

TEST(DepthwiseConv1dInferShape, RejectsMalformedTensors)
{
    CheckInference({16, 4}, {16, 1, 4}, {16}, {});
    CheckInference({1, 16, 4}, {1, 1, 4}, {1}, {});
    CheckInference({1, 16, 4}, {16, 4}, {16}, {});
    CheckInference({1, 16, 4}, {16, 2, 4}, {16}, {});
    CheckInference({1, 16, 4}, {16, 1, 4}, {1}, {});
    CheckInference({1, 16, 4}, {16, 1, 4}, {1, 16}, {});
    CheckInference({1, -1, -1}, {16, 1, 4}, {15}, {});
    CheckInference({1, 16, -2}, {16, 1, 4}, {16}, {});
}

TEST(DepthwiseConv1dInferShape, PropagatesUnknownDimensionsAndRank)
{
    CheckInference({1, 16, -1}, {16, 1, 4}, {16}, {1, 16, -1}, 3);
    CheckInference({1, 16, 8}, {16, 1, -1}, {16}, {1, 16, -1}, 3);
    CheckInference({-1, -1, 8}, {-1, -1, 4}, {-1}, {-1, -1, 5});
    CheckInference({-2}, {16, 1, 4}, {16}, {-2});
    CheckInference({1, 16, 8}, {-2}, {16}, {-2});
    CheckInference({1, 16, 8}, {16, 1, 4}, {-2}, {1, 16, 5});
}

TEST(DepthwiseConv1dInferShape, RejectsInvalidAttributesAndLengths)
{
    CheckInference({1, 16, 6}, {16, 1, 4}, {16}, {}, 0, 2);
    CheckInference({1, 16, 4}, {16, 1, 4}, {16}, {}, 0, 2);
    CheckInference({1, 16, -1}, {16, 1, 4}, {16}, {}, -1);
    CheckInference({-2}, {-2}, {-2}, {}, 0, 0);
    CheckInference({1, 16, 4}, {16, 1, 4}, {16}, {}, INT64_MAX);
    CheckInference({1, 16, 4}, {16, 1, 4}, {16}, {}, 0, INT64_MAX);
    CheckInference({1, 1, INT64_MAX}, {1, 1, 4}, {1}, {}, 3);
    CheckInference({1, 1, 4}, {1, 1, INT64_MAX}, {1}, {}, 0, 16);
    CheckInference({1, 1, INT32_MAX}, {1, 1, 4}, {1}, {}, 1);
}
} // namespace
