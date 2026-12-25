/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "graph/operator_factory.h"
#include "../../../op_graph/quant_matmul_activation_quant_proto.h"

namespace {
TEST(QuantMatmulActivationQuantProto, RegistersBothOutputsAndMxDefaults)
{
    auto node = ge::OperatorFactory::CreateOperator("activation_quant", "QuantMatmulActivationQuant");
    ASSERT_EQ(node.GetOutputsSize(), 2U);
    ge::TensorDesc desc;
    desc.SetDataType(ge::DT_FLOAT8_E4M3FN);
    ASSERT_EQ(node.UpdateInputDesc("x1", desc), ge::GRAPH_SUCCESS);
    desc.SetDataType(ge::DT_FLOAT8_E5M2);
    ASSERT_EQ(node.UpdateInputDesc("x2", desc), ge::GRAPH_SUCCESS);
    EXPECT_EQ(node.GetInputDesc(0U).GetDataType(), ge::DT_FLOAT8_E4M3FN);
    EXPECT_EQ(node.GetInputDesc(1U).GetDataType(), ge::DT_FLOAT8_E5M2);
    desc.SetDataType(ge::DT_FLOAT8_E4M3FN);
    ASSERT_EQ(node.UpdateOutputDesc("y", desc), ge::GRAPH_SUCCESS);
    desc.SetDataType(ge::DT_FLOAT8_E8M0);
    ASSERT_EQ(node.UpdateOutputDesc("y_scale", desc), ge::GRAPH_SUCCESS);
    EXPECT_EQ(node.GetOutputDesc(0U).GetDataType(), ge::DT_FLOAT8_E4M3FN);
    EXPECT_EQ(node.GetOutputDesc(1U).GetDataType(), ge::DT_FLOAT8_E8M0);

    ge::op::QuantMatmulActivationQuant op("mx_defaults");
    EXPECT_EQ(op.get_attr_activation_type(), "gelu_tanh");
    EXPECT_EQ(op.get_attr_quant_mode(), "mx");
    EXPECT_EQ(op.get_attr_round_mode(), "rint");
    EXPECT_EQ(op.get_attr_y_dtype(), ge::DT_FLOAT8_E4M3FN);
    EXPECT_EQ(op.get_attr_scale_alg(), 0);
    EXPECT_FLOAT_EQ(op.get_attr_dst_type_max(), 0.0F);
}

TEST(QuantMatmulActivationQuantProto, PreservesActivationAndQuantizationAttributes)
{
    ge::op::QuantMatmulActivationQuant op("mx_attrs");
    op.set_attr_activation_type("swiglu").set_attr_transpose_x2(true).set_attr_y_dtype(ge::DT_FLOAT8_E5M2);
    ge::AscendString activation;
    ASSERT_EQ(op.GetAttr("activation_type", activation), ge::GRAPH_SUCCESS);
    EXPECT_STREQ(activation.GetString(), "swiglu");
    EXPECT_FALSE(op.get_attr_transpose_x1());
    EXPECT_TRUE(op.get_attr_transpose_x2());
    EXPECT_EQ(op.get_attr_y_dtype(), ge::DT_FLOAT8_E5M2);
}
} // namespace
