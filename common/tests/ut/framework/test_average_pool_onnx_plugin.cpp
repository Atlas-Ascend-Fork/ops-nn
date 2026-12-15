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

#include "../../../src/framework/average_pool_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }
} // namespace

// auto_pad 为 SAME_LOWER：记录不支持告警日志，同时正常完成其余属性解析
TEST(OnnxAveragePoolPluginTest, SameLowerAutoPadLogsWarning)
{
    ge::onnx::NodeProto node;
    node.set_op_type("AveragePool");
    node.add_input("x");

    auto* auto_pad = node.add_attribute();
    auto_pad->set_name("auto_pad");
    auto_pad->set_type(ge::onnx::AttributeProto::STRING);
    auto_pad->set_s("SAME_LOWER");

    auto* kernel = node.add_attribute();
    kernel->set_name("kernel_shape");
    kernel->set_type(ge::onnx::AttributeProto::INTS);
    kernel->add_ints(1);
    kernel->add_ints(1);

    ge::Operator op_dest = CreateOperator("average_pool");
    EXPECT_EQ(domi::ParseParamsAveragePool(&node, op_dest), domi::SUCCESS);

    std::string padding_mode;
    EXPECT_EQ(op_dest.GetAttr("padding_mode", padding_mode), ge::GRAPH_SUCCESS);
    EXPECT_EQ(padding_mode, "SAME");
}
