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
#include <vector>
#include "infershape_test_util.h"
#include "ut_op_common.h"
namespace {
TEST(CeluFp32LadderInferShape, PreservesRanksAndDynamicDimensions)
{
    const std::vector<std::vector<int64_t>> cases = {{1}, {15}, {2, 17}, {0, 16}, {-1, 16}};
    for (const auto& dimensions : cases) {
        auto x = CreateStorageShape(dimensions);
        auto y = CreateStorageShape({99});
        auto holder = gert::InferShapeContextFaker()
                          .SetOpType("CeluFp32Ladder")
                          .NodeIoNum(1, 1)
                          .IrInstanceNum({1})
                          .InputShapes({&x})
                          .OutputShapes({&y})
                          .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .Build();
        auto* context = holder.GetContext<gert::InferShapeContext>();
        auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("CeluFp32Ladder");
        ASSERT_NE(context, nullptr);
        ASSERT_NE(impl, nullptr);
        ASSERT_NE(impl->infer_shape, nullptr);
        ASSERT_EQ(impl->infer_shape(context), ge::GRAPH_SUCCESS);
        const auto* out = context->GetOutputShape(0);
        ASSERT_NE(out, nullptr);
        ASSERT_EQ(out->GetDimNum(), dimensions.size());
        for (size_t i = 0; i < dimensions.size(); ++i) {
            EXPECT_EQ(out->GetDim(i), dimensions[i]);
        }
    }
}
} // namespace
