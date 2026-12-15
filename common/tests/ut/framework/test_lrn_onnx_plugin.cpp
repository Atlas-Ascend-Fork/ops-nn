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

#include "../../../src/framework/lrn_onnx_plugin.cpp"

// 缺少 size 属性：记录错误日志并返回 FAILED
TEST(OnnxLrnPluginTest, MissingSizeAttrFails)
{
    ge::onnx::NodeProto node;
    node.set_op_type("LRN");
    node.add_input("x");

    auto* alpha = node.add_attribute();
    alpha->set_name("alpha");
    alpha->set_type(ge::onnx::AttributeProto::FLOAT);
    alpha->set_f(0.0001f);

    ge::Operator op("lrn", "TestOp");
    EXPECT_EQ(domi::ParseParamsLRN(&node, op), domi::FAILED);
}
