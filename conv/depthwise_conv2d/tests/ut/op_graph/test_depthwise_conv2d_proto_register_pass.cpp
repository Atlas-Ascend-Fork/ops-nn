/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_depthwise_conv2d_proto_register_pass.cpp
 * \brief DepthwiseConv2D op_graph proto（REG_OP 生成的构造/输入/属性接口）UT。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "graph/operator.h"
#include "../../../op_graph/depthwise_conv2d_proto.h"

namespace {
ge::Operator MakeData(const std::string& name, int64_t index)
{
    ge::Operator data(name, "Data");
    (void)data.SetAttr("index", index);
    return data;
}
} // namespace

TEST(DepthwiseConv2DProtoRegistration, BuildsOpWithOptionalInputsAndAllAttrs)
{
    ge::Operator x = MakeData("x", 0);
    ge::Operator w = MakeData("w", 1);
    ge::Operator b = MakeData("b", 2);
    ge::Operator offset = MakeData("offset_w", 3);

    ge::op::DepthwiseConv2D conv("dwconv2d");
    conv.set_input_x(x)
        .set_input_filter(w)
        .set_input_bias(b)
        .set_input_offset_w(offset)
        .set_attr_strides({1, 2, 2, 1})
        .set_attr_pads({1, 1, 1, 1})
        .set_attr_dilations({1, 1, 1, 1})
        .set_attr_data_format("NHWC")
        .set_attr_offset_x(0);

    EXPECT_EQ(conv.GetOpType(), "DepthwiseConv2D");
    EXPECT_EQ(conv.GetName(), "dwconv2d");

    std::vector<int64_t> strides;
    ASSERT_EQ(conv.GetAttr("strides", strides), ge::GRAPH_SUCCESS);
    EXPECT_EQ(strides, (std::vector<int64_t>{1, 2, 2, 1}));

    std::string dataFormat;
    ASSERT_EQ(conv.GetAttr("data_format", dataFormat), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dataFormat, "NHWC");
}

TEST(DepthwiseConv2DProtoRegistration, BuildsOpWithRequiredInputsAndDefaultAttrs)
{
    ge::Operator x = MakeData("x", 0);
    ge::Operator w = MakeData("w", 1);

    ge::op::DepthwiseConv2D conv("dwconv2d_default");
    conv.set_input_x(x).set_input_filter(w).set_attr_strides({1, 1, 1, 1}).set_attr_pads({0, 0, 0, 0});

    EXPECT_EQ(conv.GetOpType(), "DepthwiseConv2D");
    std::vector<int64_t> dilations;
    ASSERT_EQ(conv.GetAttr("dilations", dilations), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dilations, (std::vector<int64_t>{1, 1, 1, 1}));
    int64_t offsetX = -1;
    ASSERT_EQ(conv.GetAttr("offset_x", offsetX), ge::GRAPH_SUCCESS);
    EXPECT_EQ(offsetX, 0);
}

TEST(DepthwiseConv2DProtoRegistration, StaticFactoryCreatesOpWithExpectedType)
{
    ge::Operator created = ge::op::DepthwiseConv2D("dwconv2d_factory");
    EXPECT_EQ(created.GetOpType(), "DepthwiseConv2D");
    EXPECT_EQ(created.GetName(), "dwconv2d_factory");
}
