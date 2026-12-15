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

#include "../../../src/framework/max_pool_onnx_plugin.cpp"

// 输出个数非 1（带 Indices 输出）：记录错误日志并返回 FAILED
TEST(OnnxMaxPoolPluginTest, IndicesOutputNotSupportedFails)
{
    ge::onnx::NodeProto node;
    node.set_op_type("MaxPool");
    node.add_input("x");
    node.add_output("y");
    node.add_output("indices");

    ge::Operator op("max_pool", "TestOp");
    EXPECT_EQ(domi::ParseParamsMaxPool(&node, op), domi::FAILED);
}
