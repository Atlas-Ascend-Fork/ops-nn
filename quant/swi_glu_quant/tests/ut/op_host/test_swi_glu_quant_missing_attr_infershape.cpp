/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file test_swi_glu_quant_missing_attr_infershape.cpp
 * @brief SwiGluQuant InferDataType V1/V2 属性兼容性 UT
 *
 * dst_type/group_list_type 是 Version(V2) 属性；V1 图/旧 IR 不携带它们。
 * 本用例覆盖：
 *   - V1 节点缺 dst_type：不得空指针崩溃，按默认值 DT_INT8 推导
 *   - V2 节点显式 dst_type=DT_INT4：仍按属性值推导（防止兜底逻辑吞掉显式值）
 */

#include <gtest/gtest.h>

#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "../../../op_graph/swi_glu_quant_proto.h"

class SwiGluQuantMissingAttrTest : public testing::Test {};

TEST_F(SwiGluQuantMissingAttrTest, MissingDstTypeFallsBackToInt8)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("SwiGluQuant"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("SwiGluQuant")->infer_datatype;
    ASSERT_NE(dataTypeFunc, nullptr);

    ge::DataType inputRef = ge::DT_BF16;
    ge::DataType inputRef0 = ge::DT_INT32;
    ge::DataType outputRef0 = ge::DT_INT8;
    ge::DataType outputRef = ge::DT_FLOAT;
    // V1 节点：只下发 activate_left/quant_mode，不携带 V2 的 group_list_type/dst_type
    auto contextHolder = gert::InferDataTypeContextFaker()
                             .IrInputNum(4)
                             .NodeIoNum(4, 2)
                             .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputDataTypes({&inputRef, &outputRef, &outputRef, &inputRef0})
                             .OutputDataTypes({&outputRef0, &outputRef})
                             .NodeAttrs({{"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                         {"quant_mode", Ops::NN::AnyValue::CreateFrom<std::string>("dynamic")}})
                             .Build();
    auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);

    EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_INT8);
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_FLOAT);
}

TEST_F(SwiGluQuantMissingAttrTest, ExplicitDstTypeInt4IsHonored)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("SwiGluQuant"), nullptr);
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("SwiGluQuant")->infer_datatype;
    ASSERT_NE(dataTypeFunc, nullptr);

    ge::DataType inputRef = ge::DT_BF16;
    ge::DataType inputRef0 = ge::DT_INT32;
    ge::DataType outputRef0 = ge::DT_INT4;
    ge::DataType outputRef = ge::DT_FLOAT;
    // V2 节点：显式下发 dst_type=DT_INT4
    auto contextHolder = gert::InferDataTypeContextFaker()
                             .IrInputNum(4)
                             .NodeIoNum(4, 2)
                             .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(0, ge::DT_INT4, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                             .InputDataTypes({&inputRef, &outputRef, &outputRef, &inputRef0})
                             .OutputDataTypes({&outputRef0, &outputRef})
                             .NodeAttrs({{"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                         {"quant_mode", Ops::NN::AnyValue::CreateFrom<std::string>("dynamic")},
                                         {"group_list_type", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                         {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(ge::DT_INT4)}})
                             .Build();
    auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);

    EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_INT4);
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_FLOAT);
}
