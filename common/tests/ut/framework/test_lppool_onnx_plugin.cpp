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

#include "../../../src/framework/lppool_onnx_plugin.cpp"

// 存在 ceil_mode / dilations 属性：记录不支持告警日志，属性仍正常解析
TEST(OnnxLpPoolPluginTest, UnsupportedAttrsLogWarnings)
{
    ge::onnx::NodeProto node;
    node.set_op_type("LpPool");
    node.add_input("x");

    auto* ceil_mode = node.add_attribute();
    ceil_mode->set_name("ceil_mode");
    ceil_mode->set_type(ge::onnx::AttributeProto::INT);
    ceil_mode->set_i(1);

    auto* dilations = node.add_attribute();
    dilations->set_name("dilations");
    dilations->set_type(ge::onnx::AttributeProto::INTS);
    dilations->add_ints(1);
    dilations->add_ints(1);

    auto* kernel = node.add_attribute();
    kernel->set_name("kernel_shape");
    kernel->set_type(ge::onnx::AttributeProto::INTS);
    kernel->add_ints(1);
    kernel->add_ints(1);

    ge::Operator op("lppool", "TestOp");
    EXPECT_EQ(domi::ParseParamsLpPool(&node, op), domi::SUCCESS);
}
