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

#include "../../../src/framework/conv_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }
} // namespace

// pads 长度为奇数：记录错误日志并返回 FAILED
TEST(OnnxConvPluginTest, OddPadsLengthFails)
{
    ge::onnx::NodeProto node;
    node.set_op_type("Conv");
    node.add_input("x");
    node.add_input("w");

    auto* pads = node.add_attribute();
    pads->set_name("pads");
    pads->set_type(ge::onnx::AttributeProto::INTS);
    pads->add_ints(1);
    pads->add_ints(1);
    pads->add_ints(1);

    ge::Operator op = CreateOperator("conv");
    EXPECT_EQ(domi::ParseParamsConv(&node, op), domi::FAILED);
}

// 5D 输入且 auto_pad 非 NOTSET/VALID：记录错误日志并返回 FAILED
TEST(OnnxConvPluginTest, FiveDimUnsupportedAutoPadFails)
{
    ge::Operator op = CreateOperator("conv_expand");
    op.SetAttr("name", std::string("node_x"));
    op.SetAttr("dim_size", 5);
    op.SetAttr("auto_pad", std::string("SAME_UPPER"));

    ge::Graph graph("conv_graph");
    EXPECT_EQ(domi::ParseOpToGraphConv(op, graph), domi::FAILED);
}
