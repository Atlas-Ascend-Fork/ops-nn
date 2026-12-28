/**
 * Copyright (c) 2026 dhltat.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <string>
#include <vector>
#include "infershape_test_util.h"
#include "ut_op_common.h"
namespace {
TEST(BatchNorm3DLadderInferShape, ComputesEveryOutputShape)
{
    auto x = CreateStorageShape({2, 4, 3, 5, 7});
    auto parameter = CreateStorageShape({4});
    auto y = CreateStorageShape({99});
    auto mean = CreateStorageShape({99});
    auto variance = CreateStorageShape({99});

    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("BatchNorm3DLadder")
                      .NodeIoNum(3, 3)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&x, &parameter, &parameter})
                      .OutputShapes({&y, &mean, &variance})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("BatchNorm3DLadder");
    ASSERT_NE(context, nullptr);
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    ASSERT_EQ(impl->infer_shape(context), ge::GRAPH_SUCCESS);
    const std::vector<std::vector<int64_t>> expected = {{2, 4, 3, 5, 7}, {4}, {4}};
    for (size_t index = 0; index < expected.size(); ++index) {
        const auto* out = context->GetOutputShape(index);
        ASSERT_NE(out, nullptr);
        ASSERT_EQ(out->GetDimNum(), expected[index].size());
        for (size_t dim = 0; dim < expected[index].size(); ++dim) {
            EXPECT_EQ(out->GetDim(dim), expected[index][dim]);
        }
    }
}
} // namespace
