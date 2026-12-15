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

#include "../../../src/framework/int8_conv_relu_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }
} // namespace

// pads 长度为奇数：记录错误日志并返回 FAILED
TEST(OnnxInt8ConvReluPluginTest, OddPadsLengthFails)
{
    ge::onnx::NodeProto node;
    node.set_op_type("Int8ConvRelu");
    node.add_input("x");
    node.add_input("w");
    node.add_input("b");

    auto* pads = node.add_attribute();
    pads->set_name("pads");
    pads->set_type(ge::onnx::AttributeProto::INTS);
    pads->add_ints(1);
    pads->add_ints(1);
    pads->add_ints(1);

    ge::Operator op = CreateOperator("int8_conv_relu");
    EXPECT_EQ(domi::ParseParamsInt8ConvRelu(&node, op), domi::FAILED);
}

// scale/offset 个数不足 4 个：记录告警日志，属性仍正常解析
TEST(OnnxInt8ConvReluPluginTest, FewScalesAndOffsetsLogWarnings)
{
    ge::onnx::NodeProto node;
    node.set_op_type("Int8ConvRelu");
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

    auto* z0 = node.add_attribute();
    z0->set_name("zero_point0");
    z0->set_type(ge::onnx::AttributeProto::INT);
    z0->set_i(0);
    auto* z1 = node.add_attribute();
    z1->set_name("zero_point1");
    z1->set_type(ge::onnx::AttributeProto::INT);
    z1->set_i(1);

    ge::Operator op = CreateOperator("int8_conv_relu");
    EXPECT_EQ(domi::ParseParamsInt8ConvRelu(&node, op), domi::SUCCESS);
}

// 第 4 个 zero_point 非 0：记录 dequant offset 告警日志
TEST(OnnxInt8ConvReluPluginTest, NonZeroFourthOffsetLogsWarning)
{
    ge::onnx::NodeProto node;
    node.set_op_type("Int8ConvRelu");
    node.add_input("x");
    node.add_input("w");
    node.add_input("b");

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

    ge::Operator op = CreateOperator("int8_conv_relu");
    EXPECT_EQ(domi::ParseParamsInt8ConvRelu(&node, op), domi::SUCCESS);
}

// data_format 不含 C 且 strides/dilations 为 2 维：记录格式告警日志，仍正常返回
TEST(OnnxInt8ConvReluPluginTest, UnknownFormatLogsWarnings)
{
    ge::Operator op = CreateOperator("int8_conv_relu_expand");
    op.SetAttr("dim_size", 4);
    op.SetAttr("input_num", 3);
    op.SetAttr("data_format", std::string("BOGUS"));
    op.SetAttr("strides", std::vector<int64_t>{1, 1});
    op.SetAttr("dilations", std::vector<int64_t>{1, 1});

    domi::Int8ConvAttr convAttr;
    EXPECT_EQ(domi::GetInt8ConvAttr(op, convAttr), domi::SUCCESS);
}
