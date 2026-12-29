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
 * \file test_fused_extend_conv2d_infershape.cpp
 * \brief UT for FusedExtendConv2D InferShape with latest prototype attributes:
 *        y_dtype(9) / y_req_dtype(10) / act_type(11) / fuse_type(12), no dual_output; y and y_req share shape.
 */

#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "kernel_run_context_facker.h"
#include "log/log.h"

namespace {
Ops::NN::AnyValue IntList(std::initializer_list<int64_t> values)
{
    return Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(std::vector<int64_t>(values));
}

class TestFusedExtendConv2DInferShape : public testing::Test {
protected:
    static std::vector<std::pair<std::string, Ops::NN::AnyValue>> MakeAttrs(bool dualOutput, int64_t yDtype,
                                                                            int64_t yReqDtype,
                                                                            const std::string& fuseType,
                                                                            const std::string& actType = "silu")
    {
        return {
            {"strides", IntList({1, 1, 1, 1})},
            {"pads", IntList({1, 1, 1, 1})},
            {"dilations", IntList({1, 1, 1, 1})},
            {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
            {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")},
            {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
            {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("rint")},
            {"pad_mode", Ops::NN::AnyValue::CreateFrom<std::string>("SPECIFIC")},
            {"op_impl_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
            {"dual_output", Ops::NN::AnyValue::CreateFrom<bool>(dualOutput)},
            {"y_dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(yDtype)},
            {"y_req_dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(yReqDtype)},
            {"act_type", Ops::NN::AnyValue::CreateFrom<std::string>(actType)},
            {"fuse_type", Ops::NN::AnyValue::CreateFrom<std::string>(fuseType)},
        };
    }
};
} // namespace

// Static shape, single int8 quant output: y and y_req are both [1, 64, 16, 16].
TEST_F(TestFusedExtendConv2DInferShape, static_shape_single_output)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("FusedExtendConv2D")->infer_shape;
    gert::StorageShape xShape = {{1, 32, 16, 16}, {1, 32, 16, 16}};
    gert::StorageShape wShape = {{64, 32, 3, 3}, {64, 32, 3, 3}};
    gert::StorageShape yShape = {{}, {}};
    gert::StorageShape yReqShape = {{}, {}};
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("FusedExtendConv2D")
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&xShape, &wShape})
                      .OutputShapes({&yShape, &yReqShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_INT8, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_NCHW)
                      .NodeOutputTd(1, ge::DT_INT8, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_NCHW)
                      .NodeAttrs(MakeAttrs(false, ge::DT_INT8, ge::DT_INT8, "add"))
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    const gert::Shape* yOut = context->GetOutputShape(0);
    const gert::Shape* yReqOut = context->GetOutputShape(1);
    ASSERT_NE(yOut, nullptr);
    ASSERT_NE(yReqOut, nullptr);
    ASSERT_EQ(yOut->GetDimNum(), 4U);
    ASSERT_EQ(yReqOut->GetDimNum(), 4U);
    const int64_t expected[] = {1, 64, 16, 16};
    for (size_t i = 0; i < 4U; ++i) {
        EXPECT_EQ(yOut->GetDim(i), expected[i]);
        EXPECT_EQ(yReqOut->GetDim(i), expected[i]);
    }
}

// Dual requant output (y=fp16, y_req=int8): y_req logical shape matches y.
TEST_F(TestFusedExtendConv2DInferShape, requant_dual_output_y_req_shape_matches_y)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("FusedExtendConv2D")->infer_shape;
    gert::StorageShape xShape = {{2, 8, 7, 9}, {2, 8, 7, 9}};
    gert::StorageShape wShape = {{16, 8, 3, 3}, {16, 8, 3, 3}};
    gert::StorageShape yShape = {{}, {}};
    gert::StorageShape yReqShape = {{}, {}};
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("FusedExtendConv2D")
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&xShape, &wShape})
                      .OutputShapes({&yShape, &yReqShape})
                      .NodeInputTd(0, ge::DT_INT8, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_INT8, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_NCHW)
                      .NodeOutputTd(1, ge::DT_INT8, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_NCHW)
                      .NodeAttrs(MakeAttrs(true, ge::DT_FLOAT16, ge::DT_INT8, "add_relu", "none"))
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    const gert::Shape* yOut = context->GetOutputShape(0);
    const gert::Shape* yReqOut = context->GetOutputShape(1);
    ASSERT_NE(yOut, nullptr);
    ASSERT_NE(yReqOut, nullptr);
    const int64_t expected[] = {2, 16, 7, 9};
    for (size_t i = 0; i < 4U; ++i) {
        EXPECT_EQ(yOut->GetDim(i), expected[i]);
        EXPECT_EQ(yReqOut->GetDim(i), expected[i]);
    }
}

// Dynamic shape: y / y_req unknown dims match.
TEST_F(TestFusedExtendConv2DInferShape, dynamic_shape_y_req_matches_y)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("FusedExtendConv2D")->infer_shape;
    gert::StorageShape xShape = {{-1, 32, -1, 16}, {-1, 32, -1, 16}};
    gert::StorageShape wShape = {{64, 32, 3, 3}, {64, 32, 3, 3}};
    gert::StorageShape yShape = {{}, {}};
    gert::StorageShape yReqShape = {{}, {}};
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("FusedExtendConv2D")
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&xShape, &wShape})
                      .OutputShapes({&yShape, &yReqShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_NCHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_NCHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_NCHW)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::Format::FORMAT_NCHW, ge::Format::FORMAT_NCHW)
                      .NodeAttrs(MakeAttrs(false, ge::DT_FLOAT16, ge::DT_FLOAT16, "add"))
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
    const gert::Shape* yOut = context->GetOutputShape(0);
    const gert::Shape* yReqOut = context->GetOutputShape(1);
    ASSERT_NE(yOut, nullptr);
    ASSERT_NE(yReqOut, nullptr);
    ASSERT_EQ(yOut->GetDimNum(), 4U);
    ASSERT_EQ(yReqOut->GetDimNum(), 4U);
    for (size_t i = 0; i < 4U; ++i) {
        EXPECT_EQ(yOut->GetDim(i), yReqOut->GetDim(i));
    }
    EXPECT_EQ(yOut->GetDim(1), 64);
    EXPECT_EQ(yOut->GetDim(3), 16);
}
