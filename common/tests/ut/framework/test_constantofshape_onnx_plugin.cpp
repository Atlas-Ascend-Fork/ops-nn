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

#include "../../../src/framework/constantofshape_onnx_plugin.cpp"

// 非 INT64/INT32/FLOAT/DOUBLE 的 value 张量数据类型：ParseTensorValue 走 default 分支并返回空指针
TEST(OnnxConstantOfShapePluginTest, UnsupportedTensorDataTypeReturnsNull)
{
    ge::onnx::TensorProto tp;
    tp.set_data_type(ge::onnx::TensorProto_DataType_BOOL);

    EXPECT_EQ(domi::ParseTensorValue(tp), nullptr);
}
