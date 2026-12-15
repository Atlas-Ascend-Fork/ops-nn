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

#include "../../../src/framework/int8_fc_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }
} // namespace

// 第 4 个 zero_point 非 0：记录 dequant offset 告警日志
TEST(OnnxInt8FcPluginTest, NonZeroFourthOffsetLogsWarning)
{
    ge::onnx::NodeProto node;
    node.set_op_type("Int8FC");
    node.add_input("x");
    node.add_input("w");

    for (int i = 0; i < 4; ++i) {
        auto* scale = node.add_attribute();
        scale->set_name("scale" + std::to_string(i));
        scale->set_type(ge::onnx::AttributeProto::FLOAT);
        scale->set_f(static_cast<float>(i + 1));
    }
    for (int i = 0; i < 4; ++i) {
        auto* zp = node.add_attribute();
        zp->set_name("zero_point" + std::to_string(i));
        zp->set_type(ge::onnx::AttributeProto::INT);
        zp->set_i(i == 3 ? 5 : 0);
    }

    ge::Operator op = CreateOperator("int8_fc");
    EXPECT_EQ(domi::ParseParamsInt8Fc(&node, op), domi::SUCCESS);
}

// num_input 非 2/3：记录错误日志并返回 FAILED
TEST(OnnxInt8FcPluginTest, UnsupportedInputNumFails)
{
    ge::Operator op = CreateOperator("int8_fc_expand");
    op.SetAttr("name", std::string("node_x"));
    op.SetAttr("num_input", 4);

    ge::Graph graph("int8_fc_graph");
    EXPECT_EQ(domi::ParseOpToGraphInt8Fc(op, graph), domi::FAILED);
}
