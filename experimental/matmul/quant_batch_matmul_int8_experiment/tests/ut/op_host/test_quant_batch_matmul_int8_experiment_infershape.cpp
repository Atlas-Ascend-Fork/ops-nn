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
struct QuantMatMulShapeCase {
    std::vector<int64_t> x1;
    std::vector<int64_t> x2;
    bool transposeX1;
    bool transposeX2;
    bool valid;
};

class QuantBatchMatmulInt8ExperimentInferShape : public testing::TestWithParam<QuantMatMulShapeCase> {};

TEST_P(QuantBatchMatmulInt8ExperimentInferShape, ChecksMatrixDimensionsAndTranspose)
{
    const auto& parameter = GetParam();
    auto x1 = CreateStorageShape(parameter.x1);
    auto x2 = CreateStorageShape(parameter.x2);
    auto scale = CreateStorageShape({4});
    auto perTokenScale = CreateStorageShape({2});
    auto output = CreateStorageShape({99});
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("QuantBatchMatmulInt8Experiment")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&x1, &x2, &scale, &perTokenScale})
                      .OutputShapes({&output})
                      .NodeInputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(parameter.transposeX1)},
                                  {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(parameter.transposeX2)}})
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    const auto* implementation = gert::OpImplRegistry::GetInstance().GetOpImpl("QuantBatchMatmulInt8Experiment");
    ASSERT_NE(context, nullptr);
    ASSERT_NE(implementation, nullptr);
    ASSERT_NE(implementation->infer_shape, nullptr);
    const auto result = implementation->infer_shape(context);
    if (!parameter.valid) {
        EXPECT_EQ(result, ge::GRAPH_FAILED);
        return;
    }
    ASSERT_EQ(result, ge::GRAPH_SUCCESS);
    const auto* shape = context->GetOutputShape(0);
    ASSERT_NE(shape, nullptr);
    ASSERT_EQ(shape->GetDimNum(), 2U);
    EXPECT_EQ(shape->GetDim(0), 2);
    EXPECT_EQ(shape->GetDim(1), 4);
}

INSTANTIATE_TEST_SUITE_P(TransposeAndInvalidShapes, QuantBatchMatmulInt8ExperimentInferShape,
                         testing::Values(QuantMatMulShapeCase{{2, 3}, {3, 4}, false, false, true},
                                         QuantMatMulShapeCase{{3, 2}, {3, 4}, true, false, true},
                                         QuantMatMulShapeCase{{2, 3}, {4, 3}, false, true, true},
                                         QuantMatMulShapeCase{{3, 2}, {4, 3}, true, true, true},
                                         QuantMatMulShapeCase{{2, 3}, {5, 4}, false, false, false},
                                         QuantMatMulShapeCase{{2, 3, 1}, {3, 4}, false, false, false},
                                         QuantMatMulShapeCase{{2, 3}, {3}, false, false, false},
                                         QuantMatMulShapeCase{{0, 3}, {3, 4}, false, false, false},
                                         QuantMatMulShapeCase{{-1, 3}, {3, 4}, false, false, false},
                                         QuantMatMulShapeCase{{2, 3}, {3, 0}, false, false, false}));
} // namespace
