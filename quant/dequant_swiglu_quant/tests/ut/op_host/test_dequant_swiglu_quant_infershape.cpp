/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_dequant_swiglu_quant_infershape.cpp
 * \brief
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "../../../op_graph/dequant_swiglu_quant_proto.h"
#include "runtime/infer_shape_range_context.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"

class DequantSwigluQuant : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "DequantSwigluQuant Proto Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "DequantSwigluQuant Proto Test TearDown" << std::endl; }
};

TEST_F(DequantSwigluQuant, DequantSwigluQuant_infershape)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("DequantSwigluQuant"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("DequantSwigluQuant")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape xShape = {{32, 128}, {32, 128}};
    gert::StorageShape out0Shape;
    gert::StorageShape out1Shape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(7, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&xShape, &xShape, &xShape, &xShape, &xShape, &xShape, &xShape})
                      .OutputShapes({&out0Shape, &out1Shape})
                      .NodeAttrs({})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto output0 = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    auto output1 = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(1);

    ASSERT_EQ(Ops::Base::ToString(*output0), "[32, 64]");
    ASSERT_EQ(Ops::Base::ToString(*output1), "[32]");
}

TEST_F(DequantSwigluQuant, DequantSwigluQuant_inferdtype)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("DequantSwigluQuant"), nullptr);
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("DequantSwigluQuant")->infer_datatype;
    ASSERT_NE(data_type_func, nullptr);
    ge::DataType input_0 = ge::DT_BF16;
    ge::DataType output_0 = ge::DT_BF16;
    ge::DataType output_1 = ge::DT_BF16;
    auto context_holder = gert::InferDataTypeContextFaker()
                              .IrInputNum(7)
                              .NodeIoNum(7, 2)
                              .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(4, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(5, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeInputTd(6, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeAttrs({})
                              .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                              .NodeOutputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                              .InputDataTypes({&input_0, &input_0, &input_0, &input_0, &input_0, &input_0, &input_0})
                              .OutputDataTypes({&output_0, &output_1})
                              .Build();
    auto context = context_holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(data_type_func(context), ge::GRAPH_SUCCESS);
    ASSERT_NE(context, nullptr);

    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_INT8);
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_FLOAT);
}

// InferShape框架对象缺失的首报：输出y/scale的shape缺失必须上报EZ1014且reason面向用户。
static std::vector<ErrorManager::ErrorItem> RunDsqMissingOutputShape(size_t nullOutputIndex)
{
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("DequantSwigluQuant");
    EXPECT_NE(impl, nullptr);
    auto inferShapeFunc = impl->infer_shape;
    EXPECT_NE(inferShapeFunc, nullptr);

    gert::StorageShape xShape = {{32, 128}, {32, 128}};
    gert::StorageShape out0Shape;
    gert::StorageShape out1Shape;
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(7, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&xShape, &xShape, &xShape, &xShape, &xShape, &xShape, &xShape})
                      .OutputShapes({&out0Shape, &out1Shape})
                      .NodeAttrs({})
                      .Build();
    auto* slot = holder.GetContext<gert::KernelContext>()->GetOutput(nullOutputIndex);
    EXPECT_NE(slot, nullptr);
    slot->Set(nullptr, nullptr);
    EXPECT_EQ(holder.GetContext<gert::InferShapeContext>()->GetOutputShape(nullOutputIndex), nullptr);

    auto& manager = ErrorManager::GetInstance();
    EXPECT_EQ(manager.Init(), 0);
    manager.GetRawErrorMessages();
    EXPECT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
    return manager.GetRawErrorMessages();
}

TEST_F(DequantSwigluQuant, InferShapeReportsMissingYOutputShape)
{
    const auto errors = RunDsqMissingOutputShape(0);
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ1014");
    EXPECT_EQ(errors[0].args_map.at("reason"),
              "Shape inference failed because the shape of output [y] is not available in the current graph context.");
}

TEST_F(DequantSwigluQuant, InferShapeReportsMissingScaleOutputShape)
{
    const auto errors = RunDsqMissingOutputShape(1);
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ1014");
    EXPECT_EQ(errors[0].args_map.at("reason"),
              "Shape inference failed because the shape of output [scale] is not available in the current graph "
              "context.");
}

// 说明：InferDtype4DequantSwigluQuant 的 attrsPtr==nullptr 分支为框架对象防御检查。
// InferDataTypeContext::GetAttrs 仅在 ComputeNodeInfo 缺失时返回空
// （extended_kernel_context.h:133-139），而 attrs 是 ComputeNodeInfo 的内联存储，
// InferDataTypeContextFaker 无法单独构造 attrs 为空，故该分支不做 UT 触发，以编译验证为准。
