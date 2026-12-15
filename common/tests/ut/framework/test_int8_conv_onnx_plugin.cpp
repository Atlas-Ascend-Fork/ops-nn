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

#include "../../../src/framework/int8_conv_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }
} // namespace

// order 非 NCHW/NHWC：记录格式告警日志，属性仍正常解析
TEST(OnnxInt8ConvPluginTest, UnknownOrderLogsWarning)
{
    ge::onnx::NodeProto node;
    node.set_op_type("Int8Conv");
    node.add_input("x");
    node.add_input("w");
    node.add_input("b");

    auto* scale0 = node.add_attribute();
    scale0->set_name("scale0");
    scale0->set_type(ge::onnx::AttributeProto::FLOAT);
    scale0->set_f(1.0f);
    auto* scale1 = node.add_attribute();
    scale1->set_name("scale1");
    scale1->set_type(ge::onnx::AttributeProto::FLOAT);
    scale1->set_f(2.0f);
    auto* scale2 = node.add_attribute();
    scale2->set_name("scale2");
    scale2->set_type(ge::onnx::AttributeProto::FLOAT);
    scale2->set_f(3.0f);

    auto* order = node.add_attribute();
    order->set_name("order");
    order->set_type(ge::onnx::AttributeProto::STRING);
    order->set_s("BAD");

    ge::Operator op_dest = CreateOperator("int8_conv");
    EXPECT_EQ(domi::ParseParamsInt8Conv(&node, op_dest), domi::SUCCESS);
}

// 合法属性组合：ParseOpToGraphInt8Conv 走完 format 更新与量化图构建流程
TEST(OnnxInt8ConvPluginTest, ParseOpToGraphWithValidAttrs)
{
    ge::Operator op = CreateOperator("int8_conv_expand");
    op.SetAttr("name", std::string("node_x"));
    op.SetAttr("strides", std::vector<int64_t>{1, 1});
    op.SetAttr("pads", std::vector<int64_t>{0, 0});
    op.SetAttr("dilations", std::vector<int64_t>{1, 1});
    op.SetAttr("groups", 1);
    op.SetAttr("Y_scale", 1.0f);
    op.SetAttr("Y_zero_point", static_cast<int64_t>(0));
    op.SetAttr("scale", 1.0f);
    op.SetAttr("order", std::string("NCHW"));

    ge::Graph graph("int8_conv_graph");
    EXPECT_EQ(domi::ParseOpToGraphInt8Conv(op, graph), domi::SUCCESS);
}
