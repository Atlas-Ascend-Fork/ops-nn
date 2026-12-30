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
 * \file test_conv_forward_extra_infershape.cpp
 * \brief Extra UT for conv/common/op_host/conv_forward_infershape.cpp:
 *        error branches (invalid dims/bias/groups/strides/pads/format), zero-tensor
 *        quant check, ExtendConv2D unsupported cases, InferShapeRange validation,
 *        QuantConv2D/ExtendConv2D InferDataType, and shape-range validation and dtype inference.
 */

#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "kernel_run_context_facker.h"
#include "ut_op_common.h"
#include "log/log.h"
#include "../../../op_host/conv_backprop_infershape.h"

namespace {

using AttrList = std::vector<std::pair<std::string, Ops::NN::AnyValue>>;

gert::StorageShape MakeShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (int64_t d : dims) {
        shape.MutableOriginShape().AppendDim(d);
        shape.MutableStorageShape().AppendDim(d);
    }
    return shape;
}

AttrList MakeConv2dAttrs(const std::vector<int64_t>& strides = {1, 1, 1, 1},
                         const std::vector<int64_t>& pads = {0, 0, 0, 0},
                         const std::vector<int64_t>& dilations = {1, 1, 1, 1}, int64_t groups = 1,
                         const std::string& padMode = "SPECIFIC", const std::string& dataFormat = "NCHW")
{
    return {{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(strides)},
            {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(pads)},
            {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(dilations)},
            {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(groups)},
            {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(dataFormat)},
            {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
            {"pad_mode", Ops::NN::AnyValue::CreateFrom<std::string>(padMode)},
            {"enable_hf32", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}};
}

AttrList MakeConv3dAttrs(const std::vector<int64_t>& strides = {1, 1, 1, 1, 1},
                         const std::vector<int64_t>& pads = {0, 0, 0, 0, 0, 0},
                         const std::vector<int64_t>& dilations = {1, 1, 1, 1, 1}, int64_t groups = 1,
                         const std::string& padMode = "SPECIFIC", const std::string& dataFormat = "NCDHW")
{
    return {{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(strides)},
            {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(pads)},
            {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(dilations)},
            {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(groups)},
            {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(dataFormat)},
            {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
            {"pad_mode", Ops::NN::AnyValue::CreateFrom<std::string>(padMode)},
            {"enable_hf32", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}};
}

AttrList MakeQuantConv2dAttrs(const std::string& roundMode = "rint")
{
    return {{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
            {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1})},
            {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0})},
            {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1})},
            {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
            {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")},
            {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
            {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>(roundMode)}};
}

AttrList MakeExtendConv2dAttrs(bool dualOutput, bool enableRelu1, int64_t dtype0 = -1, int64_t dtype1 = -1)
{
    return {{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1})},
            {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0})},
            {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1})},
            {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
            {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")},
            {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
            {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("rint")},
            {"pad_mode", Ops::NN::AnyValue::CreateFrom<std::string>("SPECIFIC")},
            {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
            {"enable_relu0", Ops::NN::AnyValue::CreateFrom<bool>(false)},
            {"enable_relu1", Ops::NN::AnyValue::CreateFrom<bool>(enableRelu1)},
            {"dual_output", Ops::NN::AnyValue::CreateFrom<bool>(dualOutput)},
            {"dtype0", Ops::NN::AnyValue::CreateFrom<int64_t>(dtype0)},
            {"dtype1", Ops::NN::AnyValue::CreateFrom<int64_t>(dtype1)}};
}

ge::graphStatus RunConv2dV2(const std::vector<int64_t>& xDims, const std::vector<int64_t>& wDims,
                            const std::vector<int64_t>& biasDims, const AttrList& attrs,
                            ge::Format xFmt = ge::FORMAT_NCHW, ge::Format wFmt = ge::FORMAT_NCHW,
                            ge::Format biasFmt = ge::FORMAT_ND, ge::Format yFmt = ge::FORMAT_NCHW, bool hasBias = true)
{
    gert::StorageShape xShape = MakeShape(xDims);
    gert::StorageShape wShape = MakeShape(wDims);
    gert::StorageShape biasShape = MakeShape(biasDims);
    gert::StorageShape yShape = {{}, {}};
    std::vector<gert::StorageShape*> inputs = hasBias ? std::vector<gert::StorageShape*>{&xShape, &wShape, &biasShape} :
                                                        std::vector<gert::StorageShape*>{&xShape, &wShape};
    auto faker = gert::InferShapeContextFaker();
    faker.NodeIoNum(inputs.size(), 1).IrInstanceNum({1, 1});
    faker.NodeInputTd(0, ge::DT_FLOAT16, xFmt, ge::FORMAT_RESERVED);
    faker.NodeInputTd(1, ge::DT_FLOAT16, wFmt, ge::FORMAT_RESERVED);
    if (hasBias) {
        faker.NodeInputTd(2, ge::DT_FLOAT16, biasFmt, ge::FORMAT_RESERVED);
    }
    faker.NodeOutputTd(0, ge::DT_FLOAT16, yFmt, ge::FORMAT_RESERVED);
    faker.NodeAttrs(attrs).InputShapes(inputs).OutputShapes({&yShape});
    auto holder = faker.Build();
    auto* fn = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv2DV2")->infer_shape;
    return fn(holder.GetContext<gert::InferShapeContext>());
}

ge::graphStatus RunConv3dV2(const std::vector<int64_t>& xDims, const std::vector<int64_t>& wDims, const AttrList& attrs,
                            ge::Format xFmt = ge::FORMAT_NCDHW, ge::Format wFmt = ge::FORMAT_NCDHW,
                            ge::Format yFmt = ge::FORMAT_NCDHW)
{
    gert::StorageShape xShape = MakeShape(xDims);
    gert::StorageShape wShape = MakeShape(wDims);
    gert::StorageShape yShape = {{}, {}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, xFmt, ge::FORMAT_RESERVED)
                      .NodeInputTd(1, ge::DT_FLOAT16, wFmt, ge::FORMAT_RESERVED)
                      .NodeOutputTd(0, ge::DT_FLOAT16, yFmt, ge::FORMAT_RESERVED)
                      .NodeAttrs(attrs)
                      .InputShapes({&xShape, &wShape})
                      .OutputShapes({&yShape})
                      .Build();
    auto* fn = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv3DV2")->infer_shape;
    return fn(holder.GetContext<gert::InferShapeContext>());
}

ge::graphStatus RunQuantConv2d(const std::vector<int64_t>& xDims, const std::vector<int64_t>& wDims,
                               const AttrList& attrs, ge::DataType yDtype = ge::DT_FLOAT16,
                               ge::Format xFmt = ge::FORMAT_NCHW, ge::Format wFmt = ge::FORMAT_NCHW,
                               ge::Format yFmt = ge::FORMAT_NCHW)
{
    gert::StorageShape xShape = MakeShape(xDims);
    gert::StorageShape wShape = MakeShape(wDims);
    gert::StorageShape yShape = {{}, {}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .NodeInputTd(0, ge::DT_INT8, xFmt, ge::FORMAT_RESERVED)
                      .NodeInputTd(1, ge::DT_INT8, wFmt, ge::FORMAT_RESERVED)
                      .NodeOutputTd(0, yDtype, yFmt, ge::FORMAT_RESERVED)
                      .NodeAttrs(attrs)
                      .InputShapes({&xShape, &wShape})
                      .OutputShapes({&yShape})
                      .Build();
    auto* fn = gert::OpImplRegistry::GetInstance().GetOpImpl("QuantConv2D")->infer_shape;
    return fn(holder.GetContext<gert::InferShapeContext>());
}

ge::graphStatus RunExtendConv2d(const std::vector<int64_t>& xDims, const std::vector<int64_t>& wDims,
                                const std::vector<int64_t>& biasDims, const AttrList& attrs,
                                const std::vector<uint32_t>& instanceNum, int inputNum,
                                ge::Format xFmt = ge::FORMAT_NCHW, ge::Format wFmt = ge::FORMAT_NCHW,
                                ge::Format yFmt = ge::FORMAT_NCHW)
{
    gert::StorageShape xShape = MakeShape(xDims);
    gert::StorageShape wShape = MakeShape(wDims);
    gert::StorageShape biasShape = MakeShape(biasDims);
    gert::StorageShape offsetWShape = {{}, {}};
    gert::StorageShape scale0Shape = {{16}, {}};
    gert::StorageShape reluWeight0Shape = {{16}, {}};
    gert::StorageShape y0Shape = {{}, {}};
    gert::StorageShape y1Shape = {{}, {}};
    std::vector<gert::StorageShape*> shapes{&xShape,       &wShape,      &biasShape,
                                            &offsetWShape, &scale0Shape, &reluWeight0Shape};
    std::vector<void*> inputs;
    for (int i = 0; i < inputNum; ++i) {
        inputs.push_back(shapes[i]);
    }
    auto faker = gert::InferShapeContextFaker();
    faker.NodeIoNum(inputNum, 2).IrInstanceNum(instanceNum, {1, 1});
    faker.NodeInputTd(0, ge::DT_FLOAT16, xFmt, ge::FORMAT_RESERVED);
    faker.NodeInputTd(1, ge::DT_FLOAT16, wFmt, ge::FORMAT_RESERVED);
    if (inputNum > 2) {
        faker.NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_RESERVED);
    }
    if (inputNum > 3) {
        faker.NodeInputTd(3, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_RESERVED);
    }
    if (inputNum > 4) {
        faker.NodeInputTd(4, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_RESERVED);
    }
    if (inputNum > 5) {
        faker.NodeInputTd(5, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_RESERVED);
    }
    faker.NodeOutputTd(0, ge::DT_FLOAT16, yFmt, ge::FORMAT_RESERVED);
    faker.NodeOutputTd(1, ge::DT_FLOAT16, yFmt, ge::FORMAT_RESERVED);
    faker.NodeAttrs(attrs).InputShapes(inputs).OutputShapes({&y0Shape, &y1Shape});
    auto holder = faker.Build();
    auto* fn = gert::OpImplRegistry::GetInstance().GetOpImpl("ExtendConv2D")->infer_shape;
    return fn(holder.GetContext<gert::InferShapeContext>());
}

struct RangeShapes {
    gert::Shape xMin;
    gert::Shape xMax;
    gert::Shape wMin;
    gert::Shape wMax;
    gert::Shape yMin;
    gert::Shape yMax;
};

ge::graphStatus RunConv2dV2Range(RangeShapes& shapes, const AttrList& attrs, ge::Format xFmt = ge::FORMAT_NCHW,
                                 ge::Format wFmt = ge::FORMAT_NCHW, ge::Format yFmt = ge::FORMAT_NCHW)
{
    gert::Range<gert::Shape> xRange(&shapes.xMin, &shapes.xMax);
    gert::Range<gert::Shape> wRange(&shapes.wMin, &shapes.wMax);
    gert::Range<gert::Shape> yRange(&shapes.yMin, &shapes.yMax);
    auto holder = gert::InferShapeRangeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, xFmt, ge::FORMAT_RESERVED)
                      .NodeInputTd(1, ge::DT_FLOAT16, wFmt, ge::FORMAT_RESERVED)
                      .NodeOutputTd(0, ge::DT_FLOAT16, yFmt, ge::FORMAT_RESERVED)
                      .NodeAttrs(attrs)
                      .InputShapeRanges({&xRange, &wRange})
                      .OutputShapeRanges({&yRange})
                      .Build();
    auto* fn = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv2DV2")->infer_shape_range;
    return fn(holder.GetContext<gert::InferShapeRangeContext>());
}

} // namespace

class ConvForwardInferShapeExtra : public testing::Test {};

// ===================== Conv2DV2 shape dim / format errors =====================

TEST_F(ConvForwardInferShapeExtra, Conv2dV2FmapDimInvalid)
{
    EXPECT_EQ(RunConv2dV2({1, 32, 16}, {16, 32, 3, 3}, {}, MakeConv2dAttrs(), ge::FORMAT_NCHW, ge::FORMAT_NCHW,
                          ge::FORMAT_ND, ge::FORMAT_NCHW, false),
              ge::GRAPH_FAILED);
}

TEST_F(ConvForwardInferShapeExtra, Conv2dV2FilterDimInvalid)
{
    EXPECT_EQ(RunConv2dV2({1, 32, 16, 16}, {16, 32, 3}, {}, MakeConv2dAttrs(), ge::FORMAT_NCHW, ge::FORMAT_NCHW,
                          ge::FORMAT_ND, ge::FORMAT_NCHW, false),
              ge::GRAPH_FAILED);
}

TEST_F(ConvForwardInferShapeExtra, Conv2dV2FmapFormatReserved)
{
    EXPECT_EQ(RunConv2dV2({1, 32, 16, 16}, {16, 32, 3, 3}, {}, MakeConv2dAttrs(), ge::FORMAT_RESERVED, ge::FORMAT_NCHW,
                          ge::FORMAT_ND, ge::FORMAT_NCHW, false),
              ge::GRAPH_FAILED);
}

TEST_F(ConvForwardInferShapeExtra, Conv2dV2FilterFormatReserved)
{
    EXPECT_EQ(RunConv2dV2({1, 32, 16, 16}, {16, 32, 3, 3}, {}, MakeConv2dAttrs(), ge::FORMAT_NCHW, ge::FORMAT_RESERVED,
                          ge::FORMAT_ND, ge::FORMAT_NCHW, false),
              ge::GRAPH_FAILED);
}

TEST_F(ConvForwardInferShapeExtra, Conv2dV2OutputFormatInvalid)
{
    EXPECT_EQ(RunConv2dV2({1, 32, 16, 16}, {16, 32, 3, 3}, {}, MakeConv2dAttrs(), ge::FORMAT_NCHW, ge::FORMAT_NCHW,
                          ge::FORMAT_ND, ge::FORMAT_HWCN, false),
              ge::GRAPH_FAILED);
}

TEST_F(ConvForwardInferShapeExtra, Conv2dV2OutputFormatReserved)
{
    EXPECT_EQ(RunConv2dV2({1, 32, 16, 16}, {16, 32, 3, 3}, {}, MakeConv2dAttrs(), ge::FORMAT_NCHW, ge::FORMAT_NCHW,
                          ge::FORMAT_ND, ge::FORMAT_RESERVED, false),
              ge::GRAPH_FAILED);
}

// ===================== Conv2DV2 bias validation =====================

TEST_F(ConvForwardInferShapeExtra, Conv2dV2BiasUnknownRank)
{
    EXPECT_EQ(RunConv2dV2({1, 32, 16, 16}, {16, 32, 3, 3}, {-2}, MakeConv2dAttrs(), ge::FORMAT_NCHW, ge::FORMAT_NCHW,
                          ge::FORMAT_NCHW, ge::FORMAT_NCHW, true),
              ge::GRAPH_SUCCESS);
}

TEST_F(ConvForwardInferShapeExtra, Conv2dV2BiasDimInvalid)
{
    EXPECT_EQ(RunConv2dV2({1, 32, 16, 16}, {16, 32, 3, 3}, {2, 2}, MakeConv2dAttrs(), ge::FORMAT_NCHW, ge::FORMAT_NCHW,
                          ge::FORMAT_NCHW, ge::FORMAT_NCHW, true),
              ge::GRAPH_FAILED);
}

TEST_F(ConvForwardInferShapeExtra, Conv2dV2Bias4dChannelMismatch)
{
    EXPECT_EQ(RunConv2dV2({1, 32, 16, 16}, {16, 32, 3, 3}, {1, 8, 1, 1}, MakeConv2dAttrs(), ge::FORMAT_NCHW,
                          ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW, true),
              ge::GRAPH_FAILED);
}

TEST_F(ConvForwardInferShapeExtra, Conv2dV2Bias4dOtherDimNotOne)
{
    EXPECT_EQ(RunConv2dV2({1, 32, 16, 16}, {16, 32, 3, 3}, {2, 16, 1, 1}, MakeConv2dAttrs(), ge::FORMAT_NCHW,
                          ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW, true),
              ge::GRAPH_FAILED);
}

// ===================== Conv2DV2 attr size / value errors =====================

TEST_F(ConvForwardInferShapeExtra, Conv2dV2StridesSizeInvalid)
{
    EXPECT_EQ(RunConv2dV2({1, 32, 16, 16}, {16, 32, 3, 3}, {}, MakeConv2dAttrs({1, 1, 1}), ge::FORMAT_NCHW,
                          ge::FORMAT_NCHW, ge::FORMAT_ND, ge::FORMAT_NCHW, false),
              ge::GRAPH_FAILED);
}

TEST_F(ConvForwardInferShapeExtra, Conv2dV2DilationsSizeInvalid)
{
    EXPECT_EQ(RunConv2dV2({1, 32, 16, 16}, {16, 32, 3, 3}, {}, MakeConv2dAttrs({1, 1, 1, 1}, {0, 0, 0, 0}, {1, 1, 1}),
                          ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_ND, ge::FORMAT_NCHW, false),
              ge::GRAPH_FAILED);
}

TEST_F(ConvForwardInferShapeExtra, Conv2dV2PadsSizeInvalid)
{
    EXPECT_EQ(RunConv2dV2({1, 32, 16, 16}, {16, 32, 3, 3}, {}, MakeConv2dAttrs({1, 1, 1, 1}, {0, 0, 0}),
                          ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_ND, ge::FORMAT_NCHW, false),
              ge::GRAPH_FAILED);
}

TEST_F(ConvForwardInferShapeExtra, Conv2dV2NegativePads)
{
    EXPECT_EQ(RunConv2dV2({1, 32, 16, 16}, {16, 32, 3, 3}, {}, MakeConv2dAttrs({1, 1, 1, 1}, {-1, 0, 0, 0}),
                          ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_ND, ge::FORMAT_NCHW, false),
              ge::GRAPH_FAILED);
}

TEST_F(ConvForwardInferShapeExtra, Conv2dV2GroupsZero)
{
    EXPECT_EQ(
        RunConv2dV2({1, 32, 16, 16}, {16, 32, 3, 3}, {}, MakeConv2dAttrs({1, 1, 1, 1}, {0, 0, 0, 0}, {1, 1, 1, 1}, 0),
                    ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_ND, ge::FORMAT_NCHW, false),
        ge::GRAPH_FAILED);
}

// ===================== input-vs-pad checks =====================

TEST_F(ConvForwardInferShapeExtra, Conv2dV2HFilterGreaterThanFmap)
{
    // ih=2, kh=3, no padding -> ihPad=-1
    EXPECT_EQ(RunConv2dV2({1, 32, 2, 8}, {16, 32, 3, 3}, {}, MakeConv2dAttrs(), ge::FORMAT_NCHW, ge::FORMAT_NCHW,
                          ge::FORMAT_ND, ge::FORMAT_NCHW, false),
              ge::GRAPH_FAILED);
}

TEST_F(ConvForwardInferShapeExtra, Conv3dV2DFilterGreaterThanFmap)
{
    // id=2, kd=3, no padding -> idPad=-1
    EXPECT_EQ(RunConv3dV2({1, 32, 2, 8, 8}, {16, 32, 3, 3, 3}, MakeConv3dAttrs()), ge::GRAPH_FAILED);
}

TEST_F(ConvForwardInferShapeExtra, Conv3dV2FilterDimInvalid)
{
    EXPECT_EQ(RunConv3dV2({1, 32, 2, 8, 8}, {16, 32, 3, 3}, MakeConv3dAttrs()), ge::GRAPH_FAILED);
}

// ===================== quant conv zero-tensor & round mode =====================

TEST_F(ConvForwardInferShapeExtra, QuantConv2dZeroTensorRejected)
{
    // x C=0 and filter C=0 -> output H/W=0 while N/C nonzero -> QuantConv rejects zero tensor
    EXPECT_EQ(RunQuantConv2d({1, 0, 2, 2}, {16, 0, 3, 3}, MakeQuantConv2dAttrs()), ge::GRAPH_FAILED);
}

TEST_F(ConvForwardInferShapeExtra, QuantConv2dInt8InvalidRoundMode)
{
    EXPECT_EQ(RunQuantConv2d({1, 1, 1, 1}, {1, 1, 1, 1}, MakeQuantConv2dAttrs("round"), ge::DT_INT8), ge::GRAPH_FAILED);
}

// ===================== ExtendConv2D unsupported cases =====================

TEST_F(ConvForwardInferShapeExtra, ExtendConv2dDualOutputTrueRejected)
{
    EXPECT_EQ(RunExtendConv2d({1, 16, 8, 8}, {16, 16, 3, 3}, {16}, MakeExtendConv2dAttrs(true, false),
                              {1, 1, 1, 1, 1, 0, 0, 0, 0, 0}, 5),
              ge::GRAPH_FAILED);
}

TEST_F(ConvForwardInferShapeExtra, ExtendConv2dEnableRelu1WithDualOutputFalseRejected)
{
    EXPECT_EQ(RunExtendConv2d({1, 16, 8, 8}, {16, 16, 3, 3}, {16}, MakeExtendConv2dAttrs(false, true),
                              {1, 1, 1, 1, 1, 0, 0, 0, 0, 0}, 5),
              ge::GRAPH_FAILED);
}

TEST_F(ConvForwardInferShapeExtra, ExtendConv2dScale0InvalidDtypeRejected)
{
    EXPECT_EQ(RunExtendConv2d({1, 16, 8, 8}, {16, 16, 3, 3}, {16}, MakeExtendConv2dAttrs(false, false),
                              {1, 1, 1, 1, 1, 0, 0, 0, 0, 0}, 5),
              ge::GRAPH_FAILED);
}

TEST_F(ConvForwardInferShapeExtra, ExtendConv2dReluWeight0PresentRejected)
{
    EXPECT_EQ(RunExtendConv2d({1, 16, 8, 8}, {16, 16, 3, 3}, {16}, MakeExtendConv2dAttrs(false, false),
                              {1, 1, 1, 1, 1, 1, 0, 0, 0, 0}, 6),
              ge::GRAPH_FAILED);
}

// ===================== InferShapeRange validation =====================

TEST_F(ConvForwardInferShapeExtra, RangeXMaxFilterMaxDimMismatch)
{
    RangeShapes shapes;
    shapes.xMin = gert::Shape({1, 32, 8, 8});
    shapes.xMax = gert::Shape({1, 32, 8, 8, 1});
    shapes.wMin = gert::Shape({16, 32, 3, 3});
    shapes.wMax = gert::Shape({16, 32, 3, 3});
    EXPECT_EQ(RunConv2dV2Range(shapes, MakeConv2dAttrs()), ge::GRAPH_FAILED);
}

TEST_F(ConvForwardInferShapeExtra, RangeXMinMaxDimMismatch)
{
    RangeShapes shapes;
    shapes.xMin = gert::Shape({1, 32, 8});
    shapes.xMax = gert::Shape({1, 32, 8, 8});
    shapes.wMin = gert::Shape({16, 32, 3, 3});
    shapes.wMax = gert::Shape({16, 32, 3, 3});
    EXPECT_EQ(RunConv2dV2Range(shapes, MakeConv2dAttrs()), ge::GRAPH_FAILED);
}

TEST_F(ConvForwardInferShapeExtra, RangeFilterMinMaxDimMismatch)
{
    RangeShapes shapes;
    shapes.xMin = gert::Shape({1, 32, 8, 8});
    shapes.xMax = gert::Shape({1, 32, 16, 16});
    shapes.wMin = gert::Shape({16, 32, 3});
    shapes.wMax = gert::Shape({16, 32, 3, 3});
    EXPECT_EQ(RunConv2dV2Range(shapes, MakeConv2dAttrs()), ge::GRAPH_FAILED);
}

TEST_F(ConvForwardInferShapeExtra, RangeUnknownRankFmapAndFilter)
{
    RangeShapes shapes;
    shapes.xMin = gert::Shape({1, 32, -2, -2});
    shapes.xMax = gert::Shape({1, 32, -2, -2});
    shapes.wMin = gert::Shape({16, 32, -2, -2});
    shapes.wMax = gert::Shape({16, 32, -2, -2});
    EXPECT_EQ(RunConv2dV2Range(shapes, MakeConv2dAttrs()), ge::GRAPH_SUCCESS);
}

TEST_F(ConvForwardInferShapeExtra, RangeUnknownHighAndUnknownWeightN)
{
    RangeShapes shapes;
    shapes.xMin = gert::Shape({1, 32, 8, 8});
    shapes.xMax = gert::Shape({1, 32, -1, 8});
    shapes.wMin = gert::Shape({-1, 32, 3, 3});
    shapes.wMax = gert::Shape({-1, 32, 3, 3});
    EXPECT_EQ(RunConv2dV2Range(shapes, MakeConv2dAttrs()), ge::GRAPH_SUCCESS);
}

TEST_F(ConvForwardInferShapeExtra, RangeFmapFormatReserved)
{
    RangeShapes shapes;
    shapes.xMin = gert::Shape({1, 32, 8, 8});
    shapes.xMax = gert::Shape({1, 32, 16, 16});
    shapes.wMin = gert::Shape({16, 32, 3, 3});
    shapes.wMax = gert::Shape({16, 32, 3, 3});
    EXPECT_EQ(RunConv2dV2Range(shapes, MakeConv2dAttrs(), ge::FORMAT_RESERVED, ge::FORMAT_NCHW), ge::GRAPH_FAILED);
}

TEST_F(ConvForwardInferShapeExtra, RangeFilterFormatReserved)
{
    RangeShapes shapes;
    shapes.xMin = gert::Shape({1, 32, 8, 8});
    shapes.xMax = gert::Shape({1, 32, 16, 16});
    shapes.wMin = gert::Shape({16, 32, 3, 3});
    shapes.wMax = gert::Shape({16, 32, 3, 3});
    EXPECT_EQ(RunConv2dV2Range(shapes, MakeConv2dAttrs(), ge::FORMAT_NCHW, ge::FORMAT_RESERVED), ge::GRAPH_FAILED);
}

// ===================== InferDataType =====================

TEST_F(ConvForwardInferShapeExtra, QuantConv2dInferDataType)
{
    auto* fn = gert::OpImplRegistry::GetInstance().GetOpImpl("QuantConv2D")->infer_datatype;
    ASSERT_NE(fn, nullptr);
    auto holder = gert::InferDataTypeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .NodeInputTd(0, ge::DT_INT8, ge::FORMAT_NCHW, ge::FORMAT_RESERVED)
                      .NodeInputTd(1, ge::DT_INT8, ge::FORMAT_NCHW, ge::FORMAT_RESERVED)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_RESERVED)
                      .NodeAttrs(MakeQuantConv2dAttrs())
                      .Build();
    auto context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_EQ(fn(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), static_cast<ge::DataType>(0));
}

TEST_F(ConvForwardInferShapeExtra, ExtendConv2dInferDataTypeUndefinedFails)
{
    auto* fn = gert::OpImplRegistry::GetInstance().GetOpImpl("ExtendConv2D")->infer_datatype;
    ASSERT_NE(fn, nullptr);
    ge::DataType xDtype = ge::DT_UNDEFINED;
    ge::DataType y0Dtype = ge::DT_UNDEFINED;
    ge::DataType y1Dtype = ge::DT_UNDEFINED;
    auto holder = gert::InferDataTypeContextFaker()
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .NodeInputTd(0, ge::DT_UNDEFINED, ge::FORMAT_NCHW, ge::FORMAT_RESERVED)
                      .NodeInputTd(1, ge::DT_UNDEFINED, ge::FORMAT_NCHW, ge::FORMAT_RESERVED)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_RESERVED)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_RESERVED)
                      .NodeAttrs(MakeExtendConv2dAttrs(false, false))
                      .InputDataTypes({&xDtype})
                      .OutputDataTypes({&y0Dtype, &y1Dtype})
                      .Build();
    EXPECT_EQ(fn(holder.GetContext<gert::InferDataTypeContext>()), ge::GRAPH_FAILED);
}

TEST_F(ConvForwardInferShapeExtra, ExtendConv2dInferDataTypeUndefinedSecondFails)
{
    auto* fn = gert::OpImplRegistry::GetInstance().GetOpImpl("ExtendConv2D")->infer_datatype;
    ASSERT_NE(fn, nullptr);
    ge::DataType xDtype = ge::DT_UNDEFINED;
    ge::DataType y0Dtype = ge::DT_UNDEFINED;
    ge::DataType y1Dtype = ge::DT_UNDEFINED;
    auto holder = gert::InferDataTypeContextFaker()
                      .NodeIoNum(2, 2)
                      .IrInstanceNum({1, 1})
                      .NodeInputTd(0, ge::DT_UNDEFINED, ge::FORMAT_NCHW, ge::FORMAT_RESERVED)
                      .NodeInputTd(1, ge::DT_UNDEFINED, ge::FORMAT_NCHW, ge::FORMAT_RESERVED)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_RESERVED)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_RESERVED)
                      .NodeAttrs(MakeExtendConv2dAttrs(false, false, 0, -1))
                      .InputDataTypes({&xDtype})
                      .OutputDataTypes({&y0Dtype, &y1Dtype})
                      .Build();
    EXPECT_EQ(fn(holder.GetContext<gert::InferDataTypeContext>()), ge::GRAPH_FAILED);
}

// ===================== Round 3: remaining reachable branches =====================

namespace {

gert::Tensor MakeTensor(const std::initializer_list<int64_t>& dims, ge::DataType dtype = ge::DT_FLOAT16)
{
    return gert::Tensor(gert::StorageShape(dims, dims),
                        gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
                        gert::TensorPlacement::kOnHost, dtype, nullptr);
}

ge::graphStatus RunExtendConv2dPacked(const std::vector<gert::StorageShape*>& inShapes,
                                      const std::vector<int>& inputDtypes, const std::vector<ge::Format>& inputFormats,
                                      const std::vector<uint32_t>& instanceNum, const AttrList& attrs)
{
    gert::StorageShape y0Shape = {{}, {}};
    gert::StorageShape y1Shape = {{}, {}};
    std::vector<gert::StorageShape*> outShapes{&y0Shape, &y1Shape};
    auto faker = gert::InferShapeContextFaker();
    faker.NodeIoNum(inShapes.size(), 2).IrInstanceNum(instanceNum, {1, 1});
    for (size_t i = 0; i < inShapes.size(); ++i) {
        faker.NodeInputTd(static_cast<int32_t>(i), static_cast<ge::DataType>(inputDtypes[i]), inputFormats[i],
                          ge::FORMAT_RESERVED);
    }
    faker.NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_RESERVED);
    faker.NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_RESERVED);
    faker.NodeAttrs(attrs).InputShapes(inShapes).OutputShapes(outShapes);
    auto holder = faker.Build();
    auto* fn = gert::OpImplRegistry::GetInstance().GetOpImpl("ExtendConv2D")->infer_shape;
    return fn(holder.GetContext<gert::InferShapeContext>());
}

} // namespace

TEST_F(ConvForwardInferShapeExtra, ForwardConv2dV2DynamicKnBiasOneDim)
{
    // weight N dynamic (-1) and 1-dim bias: bias check exits early after dim check.
    EXPECT_EQ(RunConv2dV2({1, 16, 16, 16}, {-1, 16, 3, 3}, {16}, MakeConv2dAttrs()), ge::GRAPH_SUCCESS);
}

TEST_F(ConvForwardInferShapeExtra, ForwardConv2dV2BiasDimMismatchWithKn)
{
    // 1-dim bias whose element count differs from filter N.
    EXPECT_EQ(RunConv2dV2({1, 16, 16, 16}, {16, 16, 3, 3}, {8}, MakeConv2dAttrs()), ge::GRAPH_FAILED);
}

TEST_F(ConvForwardInferShapeExtra, ForwardConv2dV2Bias4DNCHWOnes)
{
    // 4-dim bias NCHW {1,16,1,1}: channel dim index is skipped by `continue`.
    EXPECT_EQ(RunConv2dV2({1, 16, 16, 16}, {16, 16, 3, 3}, {1, 16, 1, 1}, MakeConv2dAttrs(), ge::FORMAT_NCHW,
                          ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW, true),
              ge::GRAPH_SUCCESS);
}

TEST_F(ConvForwardInferShapeExtra, ForwardConv2dV2NegativePadsStaticShape)
{
    EXPECT_EQ(RunConv2dV2({1, 16, 16, 16}, {16, 16, 3, 3}, {}, MakeConv2dAttrs({1, 1, 1, 1}, {-1, 0, 0, 0}),
                          ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_ND, ge::FORMAT_NCHW, false),
              ge::GRAPH_FAILED);
}

TEST_F(ConvForwardInferShapeExtra, ForwardConv3dV2NegativePadsStaticShape)
{
    // 3D static shape with negative pad hits CheckPositivePads negConv3DPadFlag branch (531-533).
    EXPECT_EQ(RunConv3dV2({1, 16, 4, 8, 8}, {16, 16, 3, 3, 3}, MakeConv3dAttrs({1, 1, 1, 1, 1}, {-1, 0, 0, 0, 0, 0})),
              ge::GRAPH_FAILED);
}

TEST_F(ConvForwardInferShapeExtra, ExtendConv2dClipValuePresentRejected)
{
    // clip_value0 (IR input idx 6) present while relu_weight0 absent -> unsupported.
    // Packed actual inputs: x, w, bias, offset_w, scale0, clip_value0 (6 inputs).
    gert::StorageShape xShape = MakeShape({1, 16, 8, 8});
    gert::StorageShape wShape = MakeShape({16, 16, 3, 3});
    gert::StorageShape biasShape = MakeShape({16});
    gert::StorageShape offsetWShape = {{}, {}};
    gert::StorageShape scale0Shape = {{16}, {}};
    gert::StorageShape clip0Shape = {{16}, {}};
    std::vector<gert::StorageShape*> inShapes{&xShape, &wShape, &biasShape, &offsetWShape, &scale0Shape, &clip0Shape};
    AttrList attrs = MakeExtendConv2dAttrs(false, false);
    EXPECT_EQ(
        RunExtendConv2dPacked(
            inShapes, {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_FLOAT16, ge::DT_FLOAT16},
            {ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND},
            {1, 1, 1, 1, 1, 0, 1, 0, 0, 0}, attrs),
        ge::GRAPH_FAILED);
}

TEST_F(ConvForwardInferShapeExtra, ExtendConv2dScale1InvalidDtypeRejected)
{
    // scale1 (IR input idx 7) with float16 dtype -> invalid (must be uint64/int64).
    // Packed actual inputs: x, w, bias, offset_w, scale0, scale1 (6 inputs).
    gert::StorageShape xShape = MakeShape({1, 16, 8, 8});
    gert::StorageShape wShape = MakeShape({16, 16, 3, 3});
    gert::StorageShape biasShape = MakeShape({16});
    gert::StorageShape offsetWShape = {{}, {}};
    gert::StorageShape scale0Shape = {{16}, {}};
    gert::StorageShape scale1Shape = {{16}, {}};
    std::vector<gert::StorageShape*> inShapes{&xShape, &wShape, &biasShape, &offsetWShape, &scale0Shape, &scale1Shape};
    AttrList attrs = MakeExtendConv2dAttrs(false, false);
    EXPECT_EQ(
        RunExtendConv2dPacked(
            inShapes, {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_FLOAT16, ge::DT_FLOAT16},
            {ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND},
            {1, 1, 1, 1, 1, 0, 0, 1, 0, 0}, attrs),
        ge::GRAPH_FAILED);
}

TEST_F(ConvForwardInferShapeExtra, ForwardConv3dV2ZeroKernelH)
{
    // 3D filter with kh == 0 hits conv3d zero-tensor unsupported branch.
    EXPECT_EQ(RunConv3dV2({1, 16, 4, 8, 8}, {16, 16, 1, 0, 3}, MakeConv3dAttrs()), ge::GRAPH_FAILED);
}

// ===================== Conv backprop infershape (conv_backprop_infershape.cpp) =====================

TEST_F(ConvForwardInferShapeExtra, BackpropInferShapeConstUnknownRank)
{
    gert::Tensor xTensor = MakeTensor({1, 16, 16, 16});
    gert::Tensor wTensor = MakeTensor({-2});
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_RESERVED)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_RESERVED)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_RESERVED)
                      .InputTensors({&xTensor, &wTensor})
                      .NodeAttrs(MakeConv2dAttrs())
                      .Build();
    auto ctx = holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(Ops::NN::Conv::InferShapeForConvBackprop(ctx, 1, "filter_size", 4), ge::GRAPH_SUCCESS);
    auto outShape = ctx->GetOutputShape(0);
    ASSERT_NE(outShape, nullptr);
    EXPECT_EQ(outShape->GetDimNum(), 4u);
    for (size_t i = 0; i < 4; ++i) {
        EXPECT_EQ(outShape->GetDim(i), -1);
    }
}

TEST_F(ConvForwardInferShapeExtra, BackpropPartialFilterMissingGroupsAttr)
{
    AttrList attrs = {{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1})},
                      {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0})}};
    gert::Shape yShape;
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_RESERVED)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_RESERVED)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_RESERVED)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_RESERVED)
                      .NodeAttrs(attrs)
                      .Build();
    auto ctx = holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(Ops::NN::Conv::PartialInferFilterShapeWhenConstInvisible(ctx), ge::GRAPH_FAILED);
}

TEST_F(ConvForwardInferShapeExtra, BackpropExtend3dConstUnknownShape)
{
    gert::Tensor xTensor = MakeTensor({-1, -1, -1, -1, -1});
    gert::Tensor wTensor = MakeTensor({16, 16, 1, 3, 3});
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_RESERVED)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_RESERVED)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_RESERVED)
                      .InputTensors({&xTensor, &wTensor})
                      .Build();
    auto ctx = holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(Ops::NN::Conv::InferShapeForConvBackpropExtend3D(ctx, 0, "input_size"), ge::GRAPH_SUCCESS);
    auto outShape = ctx->GetOutputShape(0);
    ASSERT_NE(outShape, nullptr);
    EXPECT_EQ(outShape->GetDimNum(), 5u);
    for (size_t i = 0; i < 5; ++i) {
        EXPECT_EQ(outShape->GetDim(i), -1);
    }
}
