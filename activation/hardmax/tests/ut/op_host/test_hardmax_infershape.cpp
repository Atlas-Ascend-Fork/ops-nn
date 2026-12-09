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
 * \file test_hardmax_infershape.cpp
 * \brief HardMax shape and dtype inference: output follows input x
 */

#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "gtest/gtest.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "graph/types.h"

class HardMaxRuntimeInferShape : public testing::Test {};

static gert::KernelRunContextHolder BuildHardMaxShapeContext(gert::StorageShape& x_shape, gert::StorageShape& y_shape,
                                                             ge::DataType dtype)
{
    gert::InferShapeContextFaker faker;
    return faker.NodeIoNum(1, 1)
        .SetOpType("HardMax")
        .IrInstanceNum({1})
        .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)}})
        .InputShapes({&x_shape})
        .OutputShapes({&y_shape})
        .Build();
}

static void CheckHardMaxInferShape(std::initializer_list<int64_t> x_dims, ge::DataType dtype)
{
    gert::StorageShape x_shape(x_dims, x_dims);
    gert::StorageShape y_shape({}, {});
    auto holder = BuildHardMaxShapeContext(x_shape, y_shape, dtype);
    auto* op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl("HardMax");
    ASSERT_NE(op_impl, nullptr);
    auto infer_shape_func = op_impl->infer_shape;
    ASSERT_NE(infer_shape_func, nullptr);
    auto ctx = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(infer_shape_func(ctx), ge::GRAPH_SUCCESS);
    ASSERT_NE(ctx->GetOutputShape(0), nullptr);
    ASSERT_EQ(ctx->GetOutputShape(0)->GetDimNum(), x_dims.size());
    size_t i = 0;
    for (auto dim : x_dims) {
        EXPECT_EQ(ctx->GetOutputShape(0)->GetDim(i++), dim);
    }
}

TEST_F(HardMaxRuntimeInferShape, infershapeStatic4dFp32) { CheckHardMaxInferShape({2, 3, 8, 16}, ge::DT_FLOAT); }

TEST_F(HardMaxRuntimeInferShape, infershapeStatic1dFp16) { CheckHardMaxInferShape({128}, ge::DT_FLOAT16); }

TEST_F(HardMaxRuntimeInferShape, infershapeDynamicDim) { CheckHardMaxInferShape({-1, 3, -1}, ge::DT_FLOAT); }

TEST_F(HardMaxRuntimeInferShape, infershapeUnknownRank) { CheckHardMaxInferShape({-2}, ge::DT_FLOAT); }
