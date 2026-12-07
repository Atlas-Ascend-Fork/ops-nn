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
 * \file test_max_pool_v2_infershape.cpp
 * \brief
 */

#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "../../../op_graph/max_pool_v2_proto.h"
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "ut_op_util.h"

namespace {
class MaxPoolV2 : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MaxPoolV2 SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "MaxPoolV2 TearDown" << std::endl; }
};

static std::string Shape2String(const gert::Shape& shape)
{
    std::ostringstream oss;
    oss << "[";
    if (shape.GetDimNum() > 0) {
        for (size_t i = 0; i < shape.GetDimNum() - 1; ++i) {
            oss << shape.GetDim(i) << ", ";
        }
        oss << shape.GetDim(shape.GetDimNum() - 1);
    }
    oss << "]";
    return oss.str();
}

static std::unique_ptr<uint8_t[]> MakeConstInt32Tensor(const std::vector<int32_t>& data, gert::Tensor** tensorOut)
{
    size_t totalSize = 0;
    auto holder = gert::Tensor::CreateFollowing(static_cast<int64_t>(data.size()), ge::DT_INT32, totalSize);
    auto* tensor = reinterpret_cast<gert::Tensor*>(holder.get());
    tensor->MutableStorageShape().AppendDim(static_cast<int64_t>(data.size()));
    tensor->MutableOriginShape().AppendDim(static_cast<int64_t>(data.size()));
    tensor->SetOriginFormat(ge::FORMAT_ND);
    tensor->SetStorageFormat(ge::FORMAT_ND);
    (void)memcpy_s(tensor->GetData<uint8_t>(), totalSize - sizeof(gert::Tensor), data.data(),
                   data.size() * sizeof(int32_t));
    *tensorOut = tensor;
    return holder;
}

// 只有 shape、没有数据的 int32 张量: 用于触达 GetData<int32_t>() 返回空指针的防御分支
static void InitShapeOnlyInt32Tensor(gert::Tensor& tensor, int64_t dimSize)
{
    tensor.SetDataType(ge::DT_INT32);
    tensor.MutableStorageShape().AppendDim(dimSize);
    tensor.MutableOriginShape().AppendDim(dimSize);
    tensor.SetOriginFormat(ge::FORMAT_ND);
    tensor.SetStorageFormat(ge::FORMAT_ND);
}
} // namespace

TEST_F(MaxPoolV2, MaxPoolV2_infershape_test1)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolV2")->infer_shape;

    gert::StorageShape xShape = {{1, 3, 8, 8}, {1, 3, 8, 8}};
    gert::StorageShape yShape = {{}, {}};

    gert::Tensor* ksizeTensor = nullptr;
    auto ksizeHolder = MakeConstInt32Tensor({1, 1, 3, 3}, &ksizeTensor);
    gert::Tensor* stridesTensor = nullptr;
    auto stridesHolder = MakeConstInt32Tensor({1, 1, 2, 2}, &stridesTensor);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeAttrs({{"padding", Ops::NN::AnyValue::CreateFrom<std::string>("SAME")},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")}})
                      .InputShapes({&xShape, ksizeTensor, stridesTensor})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    gert::Shape* output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Shape2String(*output), "[1, 3, 4, 4]");
}

TEST_F(MaxPoolV2, MaxPoolV2_infershape_test2)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolV2")->infer_shape;

    gert::StorageShape xShape = {{1, 3, 8, 8}, {1, 3, 8, 8}};
    gert::StorageShape yShape = {{}, {}};

    gert::Tensor* ksizeTensor = nullptr;
    auto ksizeHolder = MakeConstInt32Tensor({1, 1, 3, 3}, &ksizeTensor);
    gert::Tensor* stridesTensor = nullptr;
    auto stridesHolder = MakeConstInt32Tensor({1, 1, 2, 2}, &stridesTensor);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeAttrs({{"padding", Ops::NN::AnyValue::CreateFrom<std::string>("VALID")},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")}})
                      .InputShapes({&xShape, ksizeTensor, stridesTensor})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    gert::Shape* output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Shape2String(*output), "[1, 3, 3, 3]");
}

TEST_F(MaxPoolV2, MaxPoolV2_infershape_nhwc)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolV2")->infer_shape;

    gert::StorageShape xShape = {{1, 8, 8, 3}, {1, 8, 8, 3}};
    gert::StorageShape yShape = {{}, {}};

    gert::Tensor* ksizeTensor = nullptr;
    auto ksizeHolder = MakeConstInt32Tensor({1, 3, 3, 1}, &ksizeTensor);
    gert::Tensor* stridesTensor = nullptr;
    auto stridesHolder = MakeConstInt32Tensor({1, 2, 2, 1}, &stridesTensor);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NHWC, ge::Format::FORMAT_NHWC)
                      .NodeInputTd(1, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NHWC, ge::Format::FORMAT_NHWC)
                      .NodeAttrs({{"padding", Ops::NN::AnyValue::CreateFrom<std::string>("SAME")},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NHWC")}})
                      .InputShapes({&xShape, ksizeTensor, stridesTensor})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    gert::Shape* output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Shape2String(*output), "[1, 4, 4, 3]");
}

TEST_F(MaxPoolV2, MaxPoolV2_infershape_dynamic_dim)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolV2")->infer_shape;

    gert::StorageShape xShape = {{1, 3, -1, 8}, {1, 3, -1, 8}};
    gert::StorageShape yShape = {{}, {}};

    gert::Tensor* ksizeTensor = nullptr;
    auto ksizeHolder = MakeConstInt32Tensor({1, 1, 3, 3}, &ksizeTensor);
    gert::Tensor* stridesTensor = nullptr;
    auto stridesHolder = MakeConstInt32Tensor({1, 1, 2, 2}, &stridesTensor);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeAttrs({{"padding", Ops::NN::AnyValue::CreateFrom<std::string>("VALID")},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")}})
                      .InputShapes({&xShape, ksizeTensor, stridesTensor})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    gert::Shape* output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Shape2String(*output), "[1, 3, -1, 3]");
}

TEST_F(MaxPoolV2, MaxPoolV2_infershape_unknown_rank)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolV2")->infer_shape;

    gert::StorageShape xShape = {{-2}, {}};
    gert::StorageShape yShape = {{}, {}};

    gert::Tensor* ksizeTensor = nullptr;
    auto ksizeHolder = MakeConstInt32Tensor({1, 1, 3, 3}, &ksizeTensor);
    gert::Tensor* stridesTensor = nullptr;
    auto stridesHolder = MakeConstInt32Tensor({1, 1, 2, 2}, &stridesTensor);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeAttrs({{"padding", Ops::NN::AnyValue::CreateFrom<std::string>("VALID")},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")}})
                      .InputShapes({&xShape, ksizeTensor, stridesTensor})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    gert::Shape* output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Shape2String(*output), "[-1, -1, -1, -1]");
}

TEST_F(MaxPoolV2, MaxPoolV2_infershape_fail_invalid_data_format)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolV2")->infer_shape;

    gert::StorageShape xShape = {{1, 3, 8, 8}, {1, 3, 8, 8}};
    gert::StorageShape yShape = {{}, {}};

    gert::Tensor* ksizeTensor = nullptr;
    auto ksizeHolder = MakeConstInt32Tensor({1, 1, 3, 3}, &ksizeTensor);
    gert::Tensor* stridesTensor = nullptr;
    auto stridesHolder = MakeConstInt32Tensor({1, 1, 2, 2}, &stridesTensor);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeAttrs({{"padding", Ops::NN::AnyValue::CreateFrom<std::string>("SAME")},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCDHW")}})
                      .InputShapes({&xShape, ksizeTensor, stridesTensor})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(MaxPoolV2, MaxPoolV2_infershape_fail_nhwc_ksize0_not_one)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolV2")->infer_shape;

    gert::StorageShape xShape = {{1, 8, 8, 3}, {1, 8, 8, 3}};
    gert::StorageShape yShape = {{}, {}};

    gert::Tensor* ksizeTensor = nullptr;
    auto ksizeHolder = MakeConstInt32Tensor({2, 3, 3, 1}, &ksizeTensor);
    gert::Tensor* stridesTensor = nullptr;
    auto stridesHolder = MakeConstInt32Tensor({1, 2, 2, 1}, &stridesTensor);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NHWC, ge::Format::FORMAT_NHWC)
                      .NodeInputTd(1, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NHWC, ge::Format::FORMAT_NHWC)
                      .NodeAttrs({{"padding", Ops::NN::AnyValue::CreateFrom<std::string>("SAME")},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NHWC")}})
                      .InputShapes({&xShape, ksizeTensor, stridesTensor})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(MaxPoolV2, MaxPoolV2_infershape_fail_nhwc_strides3_not_one)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolV2")->infer_shape;

    gert::StorageShape xShape = {{1, 8, 8, 3}, {1, 8, 8, 3}};
    gert::StorageShape yShape = {{}, {}};

    gert::Tensor* ksizeTensor = nullptr;
    auto ksizeHolder = MakeConstInt32Tensor({1, 3, 3, 1}, &ksizeTensor);
    gert::Tensor* stridesTensor = nullptr;
    auto stridesHolder = MakeConstInt32Tensor({1, 2, 2, 2}, &stridesTensor);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NHWC, ge::Format::FORMAT_NHWC)
                      .NodeInputTd(1, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NHWC, ge::Format::FORMAT_NHWC)
                      .NodeAttrs({{"padding", Ops::NN::AnyValue::CreateFrom<std::string>("SAME")},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NHWC")}})
                      .InputShapes({&xShape, ksizeTensor, stridesTensor})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(MaxPoolV2, MaxPoolV2_infershape_fail_nchw_ksize1_not_one)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolV2")->infer_shape;

    gert::StorageShape xShape = {{1, 3, 8, 8}, {1, 3, 8, 8}};
    gert::StorageShape yShape = {{}, {}};

    gert::Tensor* ksizeTensor = nullptr;
    auto ksizeHolder = MakeConstInt32Tensor({1, 2, 3, 3}, &ksizeTensor);
    gert::Tensor* stridesTensor = nullptr;
    auto stridesHolder = MakeConstInt32Tensor({1, 1, 2, 2}, &stridesTensor);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeAttrs({{"padding", Ops::NN::AnyValue::CreateFrom<std::string>("SAME")},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")}})
                      .InputShapes({&xShape, ksizeTensor, stridesTensor})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(MaxPoolV2, MaxPoolV2_infershape_fail_nchw_strides1_not_one)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolV2")->infer_shape;

    gert::StorageShape xShape = {{1, 3, 8, 8}, {1, 3, 8, 8}};
    gert::StorageShape yShape = {{}, {}};

    gert::Tensor* ksizeTensor = nullptr;
    auto ksizeHolder = MakeConstInt32Tensor({1, 1, 3, 3}, &ksizeTensor);
    gert::Tensor* stridesTensor = nullptr;
    auto stridesHolder = MakeConstInt32Tensor({1, 2, 2, 2}, &stridesTensor);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeAttrs({{"padding", Ops::NN::AnyValue::CreateFrom<std::string>("SAME")},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")}})
                      .InputShapes({&xShape, ksizeTensor, stridesTensor})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(MaxPoolV2, MaxPoolV2_infershape_fail_invalid_padding)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolV2")->infer_shape;

    gert::StorageShape xShape = {{1, 3, 8, 8}, {1, 3, 8, 8}};
    gert::StorageShape yShape = {{}, {}};

    gert::Tensor* ksizeTensor = nullptr;
    auto ksizeHolder = MakeConstInt32Tensor({1, 1, 3, 3}, &ksizeTensor);
    gert::Tensor* stridesTensor = nullptr;
    auto stridesHolder = MakeConstInt32Tensor({1, 1, 2, 2}, &stridesTensor);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeAttrs({{"padding", Ops::NN::AnyValue::CreateFrom<std::string>("EXPLICIT")},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")}})
                      .InputShapes({&xShape, ksizeTensor, stridesTensor})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(MaxPoolV2, MaxPoolV2_infershape_fail_ksize_length)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolV2")->infer_shape;

    gert::StorageShape xShape = {{1, 3, 8, 8}, {1, 3, 8, 8}};
    gert::StorageShape yShape = {{}, {}};

    gert::Tensor* ksizeTensor = nullptr;
    auto ksizeHolder = MakeConstInt32Tensor({1, 1}, &ksizeTensor);
    gert::Tensor* stridesTensor = nullptr;
    auto stridesHolder = MakeConstInt32Tensor({1, 1, 2, 2}, &stridesTensor);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeAttrs({{"padding", Ops::NN::AnyValue::CreateFrom<std::string>("SAME")},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")}})
                      .InputShapes({&xShape, ksizeTensor, stridesTensor})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(MaxPoolV2, MaxPoolV2_infershape_fail_strides_length)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolV2")->infer_shape;

    gert::StorageShape xShape = {{1, 3, 8, 8}, {1, 3, 8, 8}};
    gert::StorageShape yShape = {{}, {}};

    gert::Tensor* ksizeTensor = nullptr;
    auto ksizeHolder = MakeConstInt32Tensor({1, 1, 3, 3}, &ksizeTensor);
    gert::Tensor* stridesTensor = nullptr;
    auto stridesHolder = MakeConstInt32Tensor({1, 2, 2}, &stridesTensor);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeAttrs({{"padding", Ops::NN::AnyValue::CreateFrom<std::string>("SAME")},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")}})
                      .InputShapes({&xShape, ksizeTensor, stridesTensor})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(MaxPoolV2, MaxPoolV2_infershape_nd_nhwc)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolV2")->infer_shape;

    gert::StorageShape xShape = {{1, 8, 8, 3}, {1, 8, 8, 3}};
    gert::StorageShape yShape = {{}, {}};

    gert::Tensor* ksizeTensor = nullptr;
    auto ksizeHolder = MakeConstInt32Tensor({1, 3, 3, 1}, &ksizeTensor);
    gert::Tensor* stridesTensor = nullptr;
    auto stridesHolder = MakeConstInt32Tensor({1, 2, 2, 1}, &stridesTensor);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeAttrs({{"padding", Ops::NN::AnyValue::CreateFrom<std::string>("SAME")},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NHWC")}})
                      .InputShapes({&xShape, ksizeTensor, stridesTensor})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    gert::Shape* output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Shape2String(*output), "[1, 4, 4, 3]");
}

TEST_F(MaxPoolV2, MaxPoolV2_infershape_nd_nhwc_valid)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolV2")->infer_shape;

    gert::StorageShape xShape = {{1, 8, 8, 3}, {1, 8, 8, 3}};
    gert::StorageShape yShape = {{}, {}};

    gert::Tensor* ksizeTensor = nullptr;
    auto ksizeHolder = MakeConstInt32Tensor({1, 3, 3, 1}, &ksizeTensor);
    gert::Tensor* stridesTensor = nullptr;
    auto stridesHolder = MakeConstInt32Tensor({1, 2, 2, 1}, &stridesTensor);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeAttrs({{"padding", Ops::NN::AnyValue::CreateFrom<std::string>("VALID")},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NHWC")}})
                      .InputShapes({&xShape, ksizeTensor, stridesTensor})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    gert::Shape* output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Shape2String(*output), "[1, 3, 3, 3]");
}

TEST_F(MaxPoolV2, MaxPoolV2_infershape_nchw_fmt_nhwc_attr)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolV2")->infer_shape;

    gert::StorageShape xShape = {{1, 8, 8, 3}, {1, 8, 8, 3}};
    gert::StorageShape yShape = {{}, {}};

    gert::Tensor* ksizeTensor = nullptr;
    auto ksizeHolder = MakeConstInt32Tensor({1, 3, 3, 1}, &ksizeTensor);
    gert::Tensor* stridesTensor = nullptr;
    auto stridesHolder = MakeConstInt32Tensor({1, 2, 2, 1}, &stridesTensor);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_NCHW)
                      .NodeAttrs({{"padding", Ops::NN::AnyValue::CreateFrom<std::string>("SAME")},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NHWC")}})
                      .InputShapes({&xShape, ksizeTensor, stridesTensor})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    gert::Shape* output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Shape2String(*output), "[1, 4, 4, 3]");
}

TEST_F(MaxPoolV2, MaxPoolV2_infershape_default_data_format)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolV2")->infer_shape;

    gert::StorageShape xShape = {{2, 8, 8, 3}, {2, 8, 8, 3}};
    gert::StorageShape yShape = {{}, {}};

    gert::Tensor* ksizeTensor = nullptr;
    auto ksizeHolder = MakeConstInt32Tensor({1, 3, 3, 1}, &ksizeTensor);
    gert::Tensor* stridesTensor = nullptr;
    auto stridesHolder = MakeConstInt32Tensor({1, 2, 2, 1}, &stridesTensor);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NHWC, ge::Format::FORMAT_NHWC)
                      .NodeInputTd(1, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NHWC, ge::Format::FORMAT_NHWC)
                      .NodeAttrs({{"padding", Ops::NN::AnyValue::CreateFrom<std::string>("SAME")}})
                      .InputShapes({&xShape, ksizeTensor, stridesTensor})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    gert::Shape* output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Shape2String(*output), "[2, 4, 4, 3]");
}

TEST_F(MaxPoolV2, MaxPoolV2_infershape_fail_ksize_hw_product_over_255)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolV2")->infer_shape;

    gert::StorageShape xShape = {{1, 3, 8, 8}, {1, 3, 8, 8}};
    gert::StorageShape yShape = {{}, {}};

    gert::Tensor* ksizeTensor = nullptr;
    auto ksizeHolder = MakeConstInt32Tensor({1, 1, 16, 16}, &ksizeTensor);
    gert::Tensor* stridesTensor = nullptr;
    auto stridesHolder = MakeConstInt32Tensor({1, 1, 1, 1}, &stridesTensor);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeAttrs({{"padding", Ops::NN::AnyValue::CreateFrom<std::string>("SAME")},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")}})
                      .InputShapes({&xShape, ksizeTensor, stridesTensor})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(MaxPoolV2, MaxPoolV2_infershape_fail_strides_over_63)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolV2")->infer_shape;

    gert::StorageShape xShape = {{1, 8, 8, 3}, {1, 8, 8, 3}};
    gert::StorageShape yShape = {{}, {}};

    gert::Tensor* ksizeTensor = nullptr;
    auto ksizeHolder = MakeConstInt32Tensor({1, 3, 3, 1}, &ksizeTensor);
    gert::Tensor* stridesTensor = nullptr;
    auto stridesHolder = MakeConstInt32Tensor({1, 64, 2, 1}, &stridesTensor);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NHWC, ge::Format::FORMAT_NHWC)
                      .NodeInputTd(1, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NHWC, ge::Format::FORMAT_NHWC)
                      .NodeAttrs({{"padding", Ops::NN::AnyValue::CreateFrom<std::string>("SAME")},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NHWC")}})
                      .InputShapes({&xShape, ksizeTensor, stridesTensor})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(MaxPoolV2, MaxPoolV2_infershape_boundary_ksize_255_strides_63)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolV2")->infer_shape;

    gert::StorageShape xShape = {{1, 64, 64, 3}, {1, 64, 64, 3}};
    gert::StorageShape yShape = {{}, {}};

    gert::Tensor* ksizeTensor = nullptr;
    auto ksizeHolder = MakeConstInt32Tensor({1, 15, 17, 1}, &ksizeTensor);
    gert::Tensor* stridesTensor = nullptr;
    auto stridesHolder = MakeConstInt32Tensor({1, 63, 1, 1}, &stridesTensor);

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NHWC, ge::Format::FORMAT_NHWC)
                      .NodeInputTd(1, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NHWC, ge::Format::FORMAT_NHWC)
                      .NodeAttrs({{"padding", Ops::NN::AnyValue::CreateFrom<std::string>("SAME")},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NHWC")}})
                      .InputShapes({&xShape, ksizeTensor, stridesTensor})
                      .OutputShapes({&yShape})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    gert::Shape* output = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Shape2String(*output), "[1, 2, 64, 3]");
}

// ---------------- 上下文空指针防御分支 ----------------
// 说明: 单参数 IrInstanceNum 是空操作, 实例数必须由双参数 IrInstanceNum 控制;
//       某一路实例数置 0 时, 对应 GetInputShape/GetInputTensor 按下标越界规则返回空指针。

TEST_F(MaxPoolV2, MaxPoolV2_infershape_fail_null_input_shape)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolV2")->infer_shape;

    // 完全不注入输入: GetInputShape(0) 按下标越界规则返回空指针
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("MaxPoolV2")
                      .IrInstanceNum({1, 1, 1}, {1})
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeAttrs({{"padding", Ops::NN::AnyValue::CreateFrom<std::string>("SAME")},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")}})
                      .Build();

    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(context->GetInputShape(0), nullptr);
    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_FAILED);
}

TEST_F(MaxPoolV2, MaxPoolV2_infershape_fail_null_output_shape)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolV2")->infer_shape;

    gert::StorageShape xShape = {{1, 3, 8, 8}, {1, 3, 8, 8}};
    gert::Tensor* ksizeTensor = nullptr;
    auto ksizeHolder = MakeConstInt32Tensor({1, 1, 3, 3}, &ksizeTensor);
    gert::Tensor* stridesTensor = nullptr;
    auto stridesHolder = MakeConstInt32Tensor({1, 1, 2, 2}, &stridesTensor);

    // 输出实例数置 0 且不调用 NodeOutputTd, 使 GetOutputShape(0) 返回空指针
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("MaxPoolV2")
                      .IrInstanceNum({1, 1, 1}, {0})
                      .InputShapes({&xShape, ksizeTensor, stridesTensor})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeAttrs({{"padding", Ops::NN::AnyValue::CreateFrom<std::string>("SAME")},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")}})
                      .Build();

    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(context->GetOutputShape(0), nullptr);
    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_FAILED);
}

TEST_F(MaxPoolV2, MaxPoolV2_infershape_fail_null_attrs)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolV2")->infer_shape;

    gert::StorageShape xShape = {{1, 3, 8, 8}, {1, 3, 8, 8}};
    gert::Tensor* ksizeTensor = nullptr;
    auto ksizeHolder = MakeConstInt32Tensor({1, 1, 3, 3}, &ksizeTensor);
    gert::Tensor* stridesTensor = nullptr;
    auto stridesHolder = MakeConstInt32Tensor({1, 1, 2, 2}, &stridesTensor);

    // 不注入任何属性: 命中 attrs 空指针分支, 或属性缺失时的 padding 空指针分支
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("MaxPoolV2")
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&xShape, ksizeTensor, stridesTensor})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(MaxPoolV2, MaxPoolV2_infershape_fail_missing_padding_attr)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolV2")->infer_shape;

    gert::StorageShape xShape = {{1, 3, 8, 8}, {1, 3, 8, 8}};
    gert::Tensor* ksizeTensor = nullptr;
    auto ksizeHolder = MakeConstInt32Tensor({1, 1, 3, 3}, &ksizeTensor);
    gert::Tensor* stridesTensor = nullptr;
    auto stridesHolder = MakeConstInt32Tensor({1, 1, 2, 2}, &stridesTensor);

    // 只给 data_format, 缺 padding: GetAttrPointer<char>(0) 返回空指针
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("MaxPoolV2")
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&xShape, ksizeTensor, stridesTensor})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeAttrs({{"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")}})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(MaxPoolV2, MaxPoolV2_infershape_fail_null_ksize_tensor)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolV2")->infer_shape;

    gert::StorageShape xShape = {{1, 3, 8, 8}, {1, 3, 8, 8}};

    // 只注入 x, ksize 槽位不存在: GetInputTensor(1) 返回空指针
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("MaxPoolV2")
                      .IrInstanceNum({1, 0, 0}, {1})
                      .InputShapes({&xShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeAttrs({{"padding", Ops::NN::AnyValue::CreateFrom<std::string>("SAME")},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")}})
                      .Build();

    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(context->GetInputTensor(1), nullptr);
    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_FAILED);
}

TEST_F(MaxPoolV2, MaxPoolV2_infershape_fail_null_ksize_data)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolV2")->infer_shape;

    gert::StorageShape xShape = {{1, 3, 8, 8}, {1, 3, 8, 8}};
    gert::Tensor ksizeNoData;
    InitShapeOnlyInt32Tensor(ksizeNoData, 4);
    gert::Tensor* stridesTensor = nullptr;
    auto stridesHolder = MakeConstInt32Tensor({1, 1, 2, 2}, &stridesTensor);

    // ksize 长度合法但无数据: 越过长度校验后命中 GetData 空指针分支
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("MaxPoolV2")
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&xShape, &ksizeNoData, stridesTensor})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeAttrs({{"padding", Ops::NN::AnyValue::CreateFrom<std::string>("SAME")},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")}})
                      .Build();

    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context->GetInputTensor(1), nullptr);
    ASSERT_EQ(context->GetInputTensor(1)->GetData<int32_t>(), nullptr);
    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_FAILED);
}

TEST_F(MaxPoolV2, MaxPoolV2_infershape_fail_null_strides_tensor)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolV2")->infer_shape;

    gert::StorageShape xShape = {{1, 3, 8, 8}, {1, 3, 8, 8}};
    gert::Tensor* ksizeTensor = nullptr;
    auto ksizeHolder = MakeConstInt32Tensor({1, 1, 3, 3}, &ksizeTensor);

    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("MaxPoolV2")
                      .IrInstanceNum({1, 1, 0}, {1})
                      .InputShapes({&xShape, ksizeTensor, nullptr})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeAttrs({{"padding", Ops::NN::AnyValue::CreateFrom<std::string>("SAME")},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")}})
                      .Build();

    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(context->GetInputTensor(2), nullptr);
    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_FAILED);
}

TEST_F(MaxPoolV2, MaxPoolV2_infershape_fail_null_strides_data)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPoolV2")->infer_shape;

    gert::StorageShape xShape = {{1, 3, 8, 8}, {1, 3, 8, 8}};
    gert::Tensor* ksizeTensor = nullptr;
    auto ksizeHolder = MakeConstInt32Tensor({1, 1, 3, 3}, &ksizeTensor);
    gert::Tensor stridesNoData;
    InitShapeOnlyInt32Tensor(stridesNoData, 4);

    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("MaxPoolV2")
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&xShape, ksizeTensor, &stridesNoData})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_ND, ge::Format::FORMAT_ND)
                      .NodeAttrs({{"padding", Ops::NN::AnyValue::CreateFrom<std::string>("SAME")},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")}})
                      .Build();

    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context->GetInputTensor(2), nullptr);
    ASSERT_EQ(context->GetInputTensor(2)->GetData<int32_t>(), nullptr);
    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_FAILED);
}
