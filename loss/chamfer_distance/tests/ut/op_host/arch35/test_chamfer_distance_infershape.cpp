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
 * \file test_chamfer_distance_infershape.cpp
 * \brief ChamferDistance infershape/inferdtype UT(需 --soc=ascend950, arch35 目录随 COMPUTE_UNIT 门控)。
 * 从 test_chamfer_distance_tiling.cpp 拆分: INFERSHAPE 模块按 test_*_infershape.cpp glob 装配,
 * faker 符号随 INFERSHAPE common_obj 链接; 混在 tiling 文件内会因模块库缺失链接失败。
 */
#include <gtest/gtest.h>

#include <iostream>

#include "op_impl_registry.h"
#include "infer_shape_context_faker.h"
#include "infer_datatype_context_faker.h"
#include "exe_graph/runtime/storage_shape.h"

using namespace ge;

class ChamferDistanceInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ChamferDistanceInfershape SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "ChamferDistanceInfershape TearDown" << std::endl; }
};

TEST_F(ChamferDistanceInfershape, output_shape_is_inferred_instead_of_rejected)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ChamferDistance");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    gert::Shape input = {2, 3, 5};
    gert::Shape outputs[] = {{999}, {999, 999, 999}, {}, {1}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 4)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&input, &input})
                      .OutputShapes({&outputs[0], &outputs[1], &outputs[2], &outputs[3]})
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(impl->infer_shape(context), ge::GRAPH_SUCCESS);
    for (size_t i = 0; i < 4; ++i) {
        const gert::Shape* shape = context->GetOutputShape(i);
        ASSERT_EQ(shape->GetDimNum(), 2);
        EXPECT_EQ(shape->GetDim(0), 3);
        EXPECT_EQ(shape->GetDim(1), 5);
    }
}

TEST_F(ChamferDistanceInfershape, output_dtype_is_inferred_instead_of_rejected)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ChamferDistance");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_datatype, nullptr);
    for (ge::DataType input : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        ge::DataType outputs[] = {ge::DT_BOOL, ge::DT_DOUBLE, ge::DT_FLOAT16, ge::DT_INT64};
        auto holder = gert::InferDataTypeContextFaker()
                          .NodeIoNum(2, 4)
                          .IrInstanceNum({1, 1})
                          .InputDataTypes({&input, &input})
                          .OutputDataTypes({&outputs[0], &outputs[1], &outputs[2], &outputs[3]})
                          .NodeInputTd(0, input, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(1, input, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, outputs[0], ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(1, outputs[1], ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(2, outputs[2], ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(3, outputs[3], ge::FORMAT_ND, ge::FORMAT_ND)
                          .Build();
        auto* context = holder.GetContext<gert::InferDataTypeContext>();
        ASSERT_EQ(impl->infer_datatype(context), ge::GRAPH_SUCCESS);
        EXPECT_EQ(context->GetOutputDataType(0), input);
        EXPECT_EQ(context->GetOutputDataType(1), input);
        EXPECT_EQ(context->GetOutputDataType(2), ge::DT_INT32);
        EXPECT_EQ(context->GetOutputDataType(3), ge::DT_INT32);
    }
}
