/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstring>
#include <gtest/gtest.h>
#include <iostream>
#include <memory>
#include <vector>
#include "exe_graph/runtime/storage_shape.h"
#include "infershape_test_util.h"
#include "op_impl_registry.h"
#include "ut_op_common.h"
#include "base/context_builder/op_infer_datatype_context_builder.h"
#include "../../../op_graph/scatter_nd_proto.h"

namespace {
class ScatterNdInfershape : public testing::Test {};

template <typename T>
gert::Tensor* CreateConstTensor(const std::vector<T>& data, ge::DataType dataType,
                                std::unique_ptr<uint8_t[]>& tensorHolder)
{
    size_t totalSize = 0;
    tensorHolder = gert::Tensor::CreateFollowing(static_cast<int64_t>(data.size()), dataType, totalSize);
    auto tensor = reinterpret_cast<gert::Tensor*>(tensorHolder.get());
    tensor->MutableStorageShape().AppendDim(static_cast<int64_t>(data.size()));
    tensor->MutableOriginShape().AppendDim(static_cast<int64_t>(data.size()));
    tensor->SetOriginFormat(ge::FORMAT_ND);
    tensor->SetStorageFormat(ge::FORMAT_ND);
    if (!data.empty()) {
        if (memcpy_s(tensor->GetData<uint8_t>(), totalSize - sizeof(gert::Tensor), data.data(),
                     data.size() * sizeof(T)) != EOK) {
            return nullptr;
        }
    }
    return tensor;
}
} // namespace

TEST_F(ScatterNdInfershape, ConstInt32Shape)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterNd");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    gert::StorageShape indices = {{2, 2}, {2, 2}};
    gert::StorageShape x = {{2}, {2}};
    gert::Shape outShape = {};
    std::unique_ptr<uint8_t[]> holder;
    auto shapeTensor = CreateConstTensor<int32_t>({2, 3}, ge::DT_INT32, holder);
    ASSERT_NE(shapeTensor, nullptr);
    auto contextHolder = gert::InferShapeContextFaker()
                             .NodeIoNum(3, 1)
                             .IrInstanceNum({1, 1, 1})
                             .InputShapes({&indices, &x, shapeTensor})
                             .OutputShapes({&outShape})
                             .Build();
    auto* context = contextHolder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(impl->infer_shape(context), ge::GRAPH_SUCCESS);
    auto* output = context->GetOutputShape(0);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->GetDimNum(), 2U);
    EXPECT_EQ(output->GetDim(0), 2);
    EXPECT_EQ(output->GetDim(1), 3);
}

TEST_F(ScatterNdInfershape, ConstInt64Shape)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterNd");
    ASSERT_NE(impl, nullptr);
    gert::StorageShape indices = {{2, 2}, {2, 2}};
    gert::StorageShape x = {{2}, {2}};
    gert::Shape outShape = {};
    std::unique_ptr<uint8_t[]> holder;
    auto shapeTensor = CreateConstTensor<int64_t>({4, 5}, ge::DT_INT64, holder);
    ASSERT_NE(shapeTensor, nullptr);
    auto contextHolder = gert::InferShapeContextFaker()
                             .NodeIoNum(3, 1)
                             .IrInstanceNum({1, 1, 1})
                             .InputShapes({&indices, &x, shapeTensor})
                             .OutputShapes({&outShape})
                             .Build();
    auto* context = contextHolder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(impl->infer_shape(context), ge::GRAPH_SUCCESS);
    auto* output = context->GetOutputShape(0);
    ASSERT_NE(output, nullptr);
    EXPECT_EQ(output->GetDimNum(), 2U);
    EXPECT_EQ(output->GetDim(0), 4);
    EXPECT_EQ(output->GetDim(1), 5);
}

TEST_F(ScatterNdInfershape, InvalidShapeDtypeRejected)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterNd");
    ASSERT_NE(impl, nullptr);
    gert::Shape indices = {2, 2};
    gert::Shape x = {2};
    gert::Shape shape = {2};
    gert::Shape outShape = {};
    auto contextHolder = gert::InferShapeContextFaker()
                             .NodeIoNum(3, 1)
                             .IrInstanceNum({1, 1, 1})
                             .InputShapes({&indices, &x, &shape})
                             .OutputShapes({&outShape})
                             .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .Build();
    auto* context = contextHolder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(impl->infer_shape(context), ge::GRAPH_FAILED);
}

TEST_F(ScatterNdInfershape, ProtoConstruct)
{
    ge::op::ScatterNd op("scatter_nd_proto");
    EXPECT_EQ(op.GetOpType(), "ScatterNd");
}

TEST(ScatterNdInferDtype, OutputFollowsX)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterNd");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_datatype, nullptr);
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpName("ScatterNd")
        .OpType("ScatterNd")
        .IOInstanceNum(std::vector<uint32_t>(3, 1), std::vector<uint32_t>(1, 1));
    builder.InputTensorDesc(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(impl->infer_datatype(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT16);
}
