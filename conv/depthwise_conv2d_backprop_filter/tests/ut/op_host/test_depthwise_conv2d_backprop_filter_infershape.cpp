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
 * \file test_depthwise_conv2d_backprop_filter_infershape.cpp
 * \brief 覆盖迁移自1.0(nn_calculation_ops.cc DepthwiseConv2DBackpropFilterInferShape)的显式校验：
 *        filter_size为const且input为静态shape时，out_backprop的H/W维度不支持-1
 */

#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "gtest/gtest.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "log/log.h"

#include <vector>

namespace {
constexpr size_t kFilterSizeEleNum = 4;
} // namespace

class DepthwiseConv2DBackpropFilterRuntimeInferShape : public testing::Test {};

static gert::KernelRunContextHolder BuildDepthwiseConv2DBackpropFilterContext(
    std::unique_ptr<uint8_t[]>& tensor_holder, bool with_const_filter_size, const std::vector<int64_t>& filter_size,
    gert::StorageShape& x_shape, gert::StorageShape& dedy_shape, ge::Format dedy_format,
    int64_t filterSizeLength = kFilterSizeEleNum)
{
    gert::StorageShape output_shape = {{}, {}};
    gert::InferShapeContextFaker faker;
    faker.NodeIoNum(3, 1)
        .IrInstanceNum({1, 1, 1})
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
        .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT16, dedy_format, dedy_format)
        .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW);
    if (with_const_filter_size) {
        size_t total_size = 0;
        tensor_holder = gert::Tensor::CreateFollowing(kFilterSizeEleNum, ge::DT_INT64, total_size);
        auto tensor = reinterpret_cast<gert::Tensor*>(tensor_holder.get());
        tensor->MutableStorageShape().AppendDim(kFilterSizeEleNum);
        tensor->MutableOriginShape().AppendDim(kFilterSizeEleNum);
        tensor->SetOriginFormat(ge::FORMAT_ND);
        tensor->SetStorageFormat(ge::FORMAT_ND);
        std::vector<int64_t> filterSizeValues(filter_size);
        (void)memcpy_s(tensor->GetData<uint8_t>(), total_size - sizeof(gert::Tensor), filterSizeValues.data(),
                       filterSizeValues.size() * sizeof(int64_t));
        return faker.InputShapes({&x_shape, tensor, &dedy_shape}).OutputShapes({&output_shape}).Build();
    }
    gert::StorageShape filter_size_shape = {{filterSizeLength}, {filterSizeLength}};
    return faker.InputShapes({&x_shape, &filter_size_shape, &dedy_shape}).OutputShapes({&output_shape}).Build();
}

static ge::graphStatus RunDepthwiseConv2DBackpropFilterInferShape(
    std::unique_ptr<uint8_t[]>& tensor_holder, bool with_const_filter_size, const std::vector<int64_t>& filter_size,
    gert::StorageShape& x_shape, gert::StorageShape& dedy_shape, ge::Format dedy_format)
{
    auto holder = BuildDepthwiseConv2DBackpropFilterContext(tensor_holder, with_const_filter_size, filter_size, x_shape,
                                                            dedy_shape, dedy_format);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("DepthwiseConv2DBackpropFilter")->infer_shape;
    return infer_shape_func(holder.GetContext<gert::InferShapeContext>());
}

TEST_F(DepthwiseConv2DBackpropFilterRuntimeInferShape, constFilterSizeStaticXOutBackpropNegativeHFail)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("DepthwiseConv2DBackpropFilter"), nullptr);
    std::unique_ptr<uint8_t[]> tensor_holder;
    gert::StorageShape x_shape = {{2, 32, 16, 16}, {2, 32, 16, 16}};
    gert::StorageShape dedy_shape = {{2, 64, -1, 16}, {2, 64, -1, 16}};
    EXPECT_EQ(RunDepthwiseConv2DBackpropFilterInferShape(tensor_holder, true, {64, 32, 3, 3}, x_shape, dedy_shape,
                                                         ge::FORMAT_NCHW),
              ge::GRAPH_FAILED);
}

TEST_F(DepthwiseConv2DBackpropFilterRuntimeInferShape, constFilterSizeStaticXOutBackpropNegativeWNhwcFail)
{
    std::unique_ptr<uint8_t[]> tensor_holder;
    gert::StorageShape x_shape = {{2, 32, 16, 16}, {2, 32, 16, 16}};
    gert::StorageShape dedy_shape = {{2, 16, -1, 64}, {2, 16, -1, 64}};
    EXPECT_EQ(RunDepthwiseConv2DBackpropFilterInferShape(tensor_holder, true, {64, 32, 3, 3}, x_shape, dedy_shape,
                                                         ge::FORMAT_NHWC),
              ge::GRAPH_FAILED);
}

TEST_F(DepthwiseConv2DBackpropFilterRuntimeInferShape, constFilterSizeStaticXOutBackpropUnknownRankSuccess)
{
    std::unique_ptr<uint8_t[]> tensor_holder;
    gert::StorageShape x_shape = {{2, 32, 16, 16}, {2, 32, 16, 16}};
    gert::StorageShape dedy_shape = {{-2}, {-2}};
    EXPECT_EQ(RunDepthwiseConv2DBackpropFilterInferShape(tensor_holder, true, {64, 32, 3, 3}, x_shape, dedy_shape,
                                                         ge::FORMAT_NCHW),
              ge::GRAPH_SUCCESS);
}

TEST_F(DepthwiseConv2DBackpropFilterRuntimeInferShape, constFilterSizeStaticXOutBackpropNegativeNSuccess)
{
    std::unique_ptr<uint8_t[]> tensor_holder;
    gert::StorageShape x_shape = {{2, 32, 16, 16}, {2, 32, 16, 16}};
    gert::StorageShape dedy_shape = {{-1, 64, 16, 16}, {-1, 64, 16, 16}};
    EXPECT_EQ(RunDepthwiseConv2DBackpropFilterInferShape(tensor_holder, true, {64, 32, 3, 3}, x_shape, dedy_shape,
                                                         ge::FORMAT_NCHW),
              ge::GRAPH_SUCCESS);
}

TEST_F(DepthwiseConv2DBackpropFilterRuntimeInferShape, constFilterSizeStaticXOutBackpropStaticSuccess)
{
    std::unique_ptr<uint8_t[]> tensor_holder;
    gert::StorageShape x_shape = {{2, 32, 16, 16}, {2, 32, 16, 16}};
    gert::StorageShape dedy_shape = {{2, 64, 16, 16}, {2, 64, 16, 16}};
    auto holder = BuildDepthwiseConv2DBackpropFilterContext(tensor_holder, true, {64, 32, 3, 3}, x_shape, dedy_shape,
                                                            ge::FORMAT_NCHW);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("DepthwiseConv2DBackpropFilter")->infer_shape;
    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0)), "[64, 32, 3, 3]");
}

TEST_F(DepthwiseConv2DBackpropFilterRuntimeInferShape, constFilterSizeDynamicXOutBackpropNegativeSuccess)
{
    std::unique_ptr<uint8_t[]> tensor_holder;
    gert::StorageShape x_shape = {{-1, 32, 16, 16}, {-1, 32, 16, 16}};
    gert::StorageShape dedy_shape = {{2, 64, -1, 16}, {2, 64, -1, 16}};
    EXPECT_EQ(RunDepthwiseConv2DBackpropFilterInferShape(tensor_holder, true, {64, 32, 3, 3}, x_shape, dedy_shape,
                                                         ge::FORMAT_NCHW),
              ge::GRAPH_SUCCESS);
}

TEST_F(DepthwiseConv2DBackpropFilterRuntimeInferShape, dynamicFilterSizeStaticXOutBackpropNegativeSuccess)
{
    std::unique_ptr<uint8_t[]> tensor_holder;
    gert::StorageShape x_shape = {{2, 32, 16, 16}, {2, 32, 16, 16}};
    gert::StorageShape dedy_shape = {{2, 64, -1, 16}, {2, 64, -1, 16}};
    EXPECT_EQ(RunDepthwiseConv2DBackpropFilterInferShape(tensor_holder, false, {64, 32, 3, 3}, x_shape, dedy_shape,
                                                         ge::FORMAT_NCHW),
              ge::GRAPH_SUCCESS);
}

// 构造带dtype控制的filter_size const张量上下文；filterSizeBytes为按dtype编码的原始字节序列
static gert::KernelRunContextHolder BuildDepthwiseConv2DBackpropFilterRawContext(
    std::unique_ptr<uint8_t[]>& tensor_holder, const std::vector<uint8_t>& filter_size_bytes,
    ge::DataType filter_size_dtype, gert::StorageShape& x_shape, gert::StorageShape& dedy_shape, ge::Format dedy_format,
    size_t elementCount = kFilterSizeEleNum)
{
    gert::StorageShape output_shape = {{}, {}};
    size_t total_size = 0;
    tensor_holder = gert::Tensor::CreateFollowing(elementCount, filter_size_dtype, total_size);
    auto tensor = reinterpret_cast<gert::Tensor*>(tensor_holder.get());
    tensor->MutableStorageShape().AppendDim(elementCount);
    tensor->MutableOriginShape().AppendDim(elementCount);
    tensor->SetOriginFormat(ge::FORMAT_ND);
    tensor->SetStorageFormat(ge::FORMAT_ND);
    (void)memcpy_s(tensor->GetData<uint8_t>(), total_size - sizeof(gert::Tensor), filter_size_bytes.data(),
                   filter_size_bytes.size());
    gert::InferShapeContextFaker faker;
    faker.NodeIoNum(3, 1)
        .IrInstanceNum({1, 1, 1})
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
        .NodeInputTd(1, filter_size_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT16, dedy_format, dedy_format)
        .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
        .InputShapes({&x_shape, tensor, &dedy_shape})
        .OutputShapes({&output_shape});
    return faker.Build();
}

static std::vector<uint8_t> EncodeInt32Bytes(const std::vector<int64_t>& values)
{
    std::vector<uint8_t> bytes(values.size() * sizeof(int32_t));
    std::vector<int32_t> values32(values.begin(), values.end());
    (void)memcpy_s(bytes.data(), bytes.size(), values32.data(), bytes.size());
    return bytes;
}

static std::vector<uint8_t> EncodeInt64Bytes(const std::vector<int64_t>& values)
{
    std::vector<uint8_t> bytes(values.size() * sizeof(int64_t));
    (void)memcpy_s(bytes.data(), bytes.size(), values.data(), bytes.size());
    return bytes;
}

// 校验规格：filter_size为const int32时，y按int32数据推导（对齐def声明的int32/int64双dtype）
TEST_F(DepthwiseConv2DBackpropFilterRuntimeInferShape, constFilterSizeInt32DtypeSuccess)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("DepthwiseConv2DBackpropFilter"), nullptr);
    std::unique_ptr<uint8_t[]> tensor_holder;
    gert::StorageShape x_shape = {{2, 32, 16, 16}, {2, 32, 16, 16}};
    gert::StorageShape dedy_shape = {{2, 64, 16, 16}, {2, 64, 16, 16}};
    auto holder = BuildDepthwiseConv2DBackpropFilterRawContext(tensor_holder, EncodeInt32Bytes({2, 32, 3, 3}),
                                                               ge::DT_INT32, x_shape, dedy_shape, ge::FORMAT_NCHW);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("DepthwiseConv2DBackpropFilter")->infer_shape;
    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0)), "[2, 32, 3, 3]");
}

// 校验规格：filter_size为const但dtype非int32/int64时推导失败
TEST_F(DepthwiseConv2DBackpropFilterRuntimeInferShape, constFilterSizeInvalidDtypeFail)
{
    std::unique_ptr<uint8_t[]> tensor_holder;
    gert::StorageShape x_shape = {{2, 32, 16, 16}, {2, 32, 16, 16}};
    gert::StorageShape dedy_shape = {{2, 64, 16, 16}, {2, 64, 16, 16}};
    auto holder = BuildDepthwiseConv2DBackpropFilterRawContext(tensor_holder, EncodeInt32Bytes({2, 32, 3, 3}),
                                                               ge::DT_FLOAT, x_shape, dedy_shape, ge::FORMAT_NCHW);
    auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("DepthwiseConv2DBackpropFilter")->infer_shape;
    EXPECT_EQ(infer_shape_func(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(DepthwiseConv2DBackpropFilterRuntimeInferShape, constFilterSizeWrongElementCountFail)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("DepthwiseConv2DBackpropFilter");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    gert::StorageShape x_shape = {{1, 4, 8, 8}, {1, 4, 8, 8}};
    gert::StorageShape dedy_shape = {{1, 4, 6, 6}, {1, 4, 6, 6}};
    const std::vector<int64_t> invalidSizes[] = {{1, 4, 3}, {1, 4, 3, 3, 1}};
    for (const auto& values : invalidSizes) {
        SCOPED_TRACE(values.size());
        for (auto dtype : {ge::DT_INT32, ge::DT_INT64}) {
            SCOPED_TRACE(dtype);
            std::unique_ptr<uint8_t[]> tensor_holder;
            auto bytes = dtype == ge::DT_INT32 ? EncodeInt32Bytes(values) : EncodeInt64Bytes(values);
            auto holder = BuildDepthwiseConv2DBackpropFilterRawContext(tensor_holder, bytes, dtype, x_shape, dedy_shape,
                                                                       ge::FORMAT_NCHW, values.size());
            EXPECT_EQ(impl->infer_shape(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
        }
    }
}

// filter_size 非常量时，已知长度 4、未知长度和未知秩均应保留四维未知输出。
TEST_F(DepthwiseConv2DBackpropFilterRuntimeInferShape, dynamicFilterSizeOutputAllUnknownSuccess)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("DepthwiseConv2DBackpropFilter");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    gert::StorageShape x_shape = {{2, 32, 16, 16}, {2, 32, 16, 16}};
    gert::StorageShape dedy_shape = {{2, 64, -1, 16}, {2, 64, -1, 16}};
    for (int64_t length : {4, -1, -2}) {
        SCOPED_TRACE(length);
        std::unique_ptr<uint8_t[]> tensor_holder;
        auto holder = BuildDepthwiseConv2DBackpropFilterContext(tensor_holder, false, {}, x_shape, dedy_shape,
                                                                ge::FORMAT_NCHW, length);
        auto* context = holder.GetContext<gert::InferShapeContext>();
        ASSERT_EQ(impl->infer_shape(context), ge::GRAPH_SUCCESS);
        EXPECT_EQ(*context->GetOutputShape(0), gert::Shape({-1, -1, -1, -1}));
    }
}

// InferDataType：faker的OutputTensorDesc不携带声明dtype（推导槽位与desc独立，desc默认无有效声明），
// 走“无有效声明维持fp32”分支；声明dtype透传分支由图模式/ST路径覆盖（desc由真实图填充）
TEST_F(DepthwiseConv2DBackpropFilterRuntimeInferShape, inferDataTypeNoDeclaredFallbackFp32)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("DepthwiseConv2DBackpropFilter");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_datatype, nullptr);

    auto holder = gert::InferDataTypeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .Build();
    auto* context = holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(impl->infer_datatype(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}
