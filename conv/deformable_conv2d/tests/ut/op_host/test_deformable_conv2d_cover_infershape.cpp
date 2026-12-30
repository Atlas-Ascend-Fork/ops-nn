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
 * \file test_deformable_conv2d_infershape_cover.cpp
 * \brief DeformableConv2D InferShape 残余可达分支补测：
 *        x/filter/y format 为 RESERVED 与 y format 非法；零张量输入推出全非零输出。
 */

#include <string>
#include <utility>
#include <vector>

#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "gtest/gtest.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "log/log.h"

namespace {
struct DfmCoverOpt {
    std::vector<int64_t> strides{1, 1, 1, 1};
    std::vector<int64_t> pads{0, 0, 0, 0};
    std::vector<int64_t> dilations{1, 1, 1, 1};
    const char* dataFormat = "NCHW";
    int64_t deformableGroups = 1;
    ge::Format xFmt = ge::FORMAT_NCHW;
    ge::Format wFmt = ge::FORMAT_NCHW;
    ge::Format offsetsFmt = ge::FORMAT_NCHW;
    ge::Format yFmt = ge::FORMAT_NCHW;
};

std::vector<std::pair<std::string, Ops::NN::AnyValue>> MakeAttrs(const DfmCoverOpt& opt)
{
    return {{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(opt.strides)},
            {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(opt.pads)},
            {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(opt.dilations)},
            {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
            {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(opt.dataFormat)},
            {"deformable_groups", Ops::NN::AnyValue::CreateFrom<int64_t>(opt.deformableGroups)},
            {"modulated", Ops::NN::AnyValue::CreateFrom<bool>(true)}};
}

gert::StorageShape MakeShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (int64_t d : dims) {
        shape.MutableOriginShape().AppendDim(d);
    }
    return shape;
}

ge::graphStatus RunInfer(const std::vector<int64_t>& xDims, const std::vector<int64_t>& wDims,
                         const std::vector<int64_t>& offsetsDims, const DfmCoverOpt& opt)
{
    gert::StorageShape xShape = MakeShape(xDims);
    gert::StorageShape wShape = MakeShape(wDims);
    gert::StorageShape offsetsShape = MakeShape(offsetsDims);
    gert::StorageShape yShape;
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("fakeOp")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, opt.xFmt, ge::FORMAT_RESERVED)
                      .NodeInputTd(1, ge::DT_FLOAT16, opt.wFmt, ge::FORMAT_RESERVED)
                      .NodeInputTd(2, ge::DT_FLOAT16, opt.offsetsFmt, ge::FORMAT_RESERVED)
                      .NodeOutputTd(0, ge::DT_FLOAT16, opt.yFmt, ge::FORMAT_RESERVED)
                      .NodeAttrs(MakeAttrs(opt))
                      .InputShapes({&xShape, &wShape, &offsetsShape})
                      .OutputShapes({&yShape})
                      .Build();
    auto* inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("DeformableConv2D")->infer_shape;
    return inferShapeFunc(holder.GetContext<gert::InferShapeContext>());
}
} // namespace

TEST(DeformableConv2DInferShapeCover, FormatReservedXRejected)
{
    DfmCoverOpt opt;
    opt.xFmt = ge::FORMAT_RESERVED;
    ASSERT_EQ(RunInfer({1, 4, 8, 8}, {4, 4, 3, 3}, {1, 27, 6, 6}, opt), ge::GRAPH_FAILED);
}

TEST(DeformableConv2DInferShapeCover, FormatReservedFilterRejected)
{
    DfmCoverOpt opt;
    opt.wFmt = ge::FORMAT_RESERVED;
    ASSERT_EQ(RunInfer({1, 4, 8, 8}, {4, 4, 3, 3}, {1, 27, 6, 6}, opt), ge::GRAPH_FAILED);
}

TEST(DeformableConv2DInferShapeCover, FormatReservedYRejected)
{
    DfmCoverOpt opt;
    opt.yFmt = ge::FORMAT_RESERVED;
    ASSERT_EQ(RunInfer({1, 4, 8, 8}, {4, 4, 3, 3}, {1, 27, 6, 6}, opt), ge::GRAPH_FAILED);
}

TEST(DeformableConv2DInferShapeCover, FormatInvalidYRejected)
{
    DfmCoverOpt opt;
    opt.yFmt = ge::FORMAT_ND;
    ASSERT_EQ(RunInfer({1, 4, 8, 8}, {4, 4, 3, 3}, {1, 27, 6, 6}, opt), ge::GRAPH_FAILED);
}

TEST(DeformableConv2DInferShapeCover, ZeroTensorNonZeroOutputRejected)
{
    // x H=0，pads=2 使输出 H/W 非零（[1,4,2,10]）→ 零张量输入推出全非零输出，拒绝
    DfmCoverOpt opt;
    opt.pads = {2, 2, 2, 2};
    ASSERT_EQ(RunInfer({1, 4, 0, 8}, {4, 4, 3, 3}, {1, 27, 2, 10}, opt), ge::GRAPH_FAILED);
}

/* ==================== 第三轮：InferShapeRange 残余可达分支 ==================== */
namespace {
gert::Shape MakeRangeShape(const std::vector<int64_t>& dims)
{
    gert::Shape shape;
    for (int64_t d : dims) {
        shape.AppendDim(d);
    }
    return shape;
}

void FillRangeTensor(gert::Tensor& tensor, const std::vector<int64_t>& dims)
{
    tensor.SetDataType(ge::DT_FLOAT16);
    tensor.SetOriginFormat(ge::FORMAT_NCHW);
    tensor.SetStorageFormat(ge::FORMAT_NCHW);
    for (int64_t d : dims) {
        tensor.MutableOriginShape().AppendDim(d);
        tensor.MutableStorageShape().AppendDim(d);
    }
}

std::vector<int64_t> ReadShapeDims(const gert::Shape* shape)
{
    std::vector<int64_t> dims;
    if (shape == nullptr) {
        return dims;
    }
    for (size_t i = 0; i < shape->GetDimNum(); ++i) {
        dims.push_back(shape->GetDim(i));
    }
    return dims;
}

ge::graphStatus RunRange(const std::vector<int64_t>& xMinDims, const std::vector<int64_t>& xMaxDims,
                         const std::vector<int64_t>& wMinDims, const std::vector<int64_t>& wMaxDims,
                         const DfmCoverOpt& opt, std::vector<int64_t>* yMinOut = nullptr,
                         std::vector<int64_t>* yMaxOut = nullptr)
{
    gert::Shape xMin = MakeRangeShape(xMinDims);
    gert::Shape xMax = MakeRangeShape(xMaxDims);
    gert::Shape wMin = MakeRangeShape(wMinDims);
    gert::Shape wMax = MakeRangeShape(wMaxDims);
    gert::Range<gert::Shape> xRange(&xMin, &xMax);
    gert::Range<gert::Shape> wRange(&wMin, &wMax);
    auto holder = gert::InferShapeRangeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, opt.xFmt, ge::FORMAT_RESERVED)
                      .NodeInputTd(1, ge::DT_FLOAT16, opt.wFmt, ge::FORMAT_RESERVED)
                      .NodeInputTd(2, ge::DT_FLOAT16, opt.offsetsFmt, ge::FORMAT_RESERVED)
                      .NodeOutputTd(0, ge::DT_FLOAT16, opt.yFmt, ge::FORMAT_RESERVED)
                      .NodeAttrs(MakeAttrs(opt))
                      .InputShapeRanges({&xRange, &wRange})
                      .Build();
    auto* inferRangeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("DeformableConv2D")->infer_shape_range;
    auto* ctx = holder.GetContext<gert::InferShapeRangeContext>();
    ge::graphStatus ret = inferRangeFunc(ctx);
    if (ret == ge::GRAPH_SUCCESS && yMinOut != nullptr && yMaxOut != nullptr) {
        *yMinOut = ReadShapeDims(ctx->GetOutputShapeRange(0)->GetMin());
        *yMaxOut = ReadShapeDims(ctx->GetOutputShapeRange(0)->GetMax());
    }
    return ret;
}

// 直接使用 OpInferShapeRangeContextBuilder 构造 min 指针为 null 的 TensorRange：
// 覆盖 x range 半缺（706/707）与 filter range min 缺失（713/715）两个防御分支。
ge::graphStatus RunRangeWithNullMin(bool xMinNull, bool wMinNull, const DfmCoverOpt& opt)
{
    gert::Tensor xMin;
    gert::Tensor xMax;
    gert::Tensor wMin;
    gert::Tensor wMax;
    gert::Tensor offMin;
    gert::Tensor offMax;
    FillRangeTensor(xMin, {1, 4, 8, 8});
    FillRangeTensor(xMax, {1, 4, 8, 8});
    FillRangeTensor(wMin, {4, 4, 3, 3});
    FillRangeTensor(wMax, {4, 4, 3, 3});
    FillRangeTensor(offMin, {1, 27, 6, 6});
    FillRangeTensor(offMax, {1, 27, 6, 6});
    gert::Range<gert::Tensor> xTR(xMinNull ? nullptr : &xMin, &xMax);
    gert::Range<gert::Tensor> wTR(wMinNull ? nullptr : &wMin, &wMax);
    gert::Range<gert::Tensor> offTR(&offMin, &offMax);
    gert::OpInferShapeRangeContextBuilder builder;
    builder.OpType(ge::AscendString("DeformableConv2D")).OpName(ge::AscendString("DeformableConv2D")).IONum(3, 1);
    builder.InputTensorsRange({&xTR, &wTR, &offTR});
    builder.OutputTensorDesc(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW);
    builder.AppendAttr(opt.strides)
        .AppendAttr(opt.pads)
        .AppendAttr(opt.dilations)
        .AppendAttr(int64_t{1})
        .AppendAttr(ge::AscendString(opt.dataFormat))
        .AppendAttr(opt.deformableGroups)
        .AppendAttr(true);
    auto holder = builder.Build();
    auto* inferRangeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("DeformableConv2D")->infer_shape_range;
    return inferRangeFunc(holder.GetContext());
}
} // namespace

TEST(DeformableConv2DInferShapeCover, RangeFilterFormatInvalidRejected)
{
    DfmCoverOpt opt;
    opt.wFmt = ge::FORMAT_NHWC;
    ASSERT_EQ(RunRange({1, 4, 8, 8}, {1, 4, 8, 8}, {4, 4, 3, 3}, {4, 4, 3, 3}, opt), ge::GRAPH_FAILED);
}

TEST(DeformableConv2DInferShapeCover, RangeStaticSucceeds)
{
    DfmCoverOpt opt;
    std::vector<int64_t> yMin;
    std::vector<int64_t> yMax;
    ASSERT_EQ(RunRange({1, 4, 8, 8}, {1, 4, 8, 8}, {4, 4, 3, 3}, {4, 4, 3, 3}, opt, &yMin, &yMax), ge::GRAPH_SUCCESS);
    EXPECT_EQ(yMin, (std::vector<int64_t>{1, 4, 6, 6}));
    EXPECT_EQ(yMax, (std::vector<int64_t>{1, 4, 6, 6}));
}

TEST(DeformableConv2DInferShapeCover, RangeDynamicSucceeds)
{
    DfmCoverOpt opt;
    std::vector<int64_t> yMin;
    std::vector<int64_t> yMax;
    ASSERT_EQ(RunRange({1, 4, 8, 8}, {1, 4, 10, 10}, {4, 4, 3, 3}, {4, 4, 3, 3}, opt, &yMin, &yMax), ge::GRAPH_SUCCESS);
    EXPECT_EQ(yMin, (std::vector<int64_t>{1, 4, 6, 6}));
    EXPECT_EQ(yMax, (std::vector<int64_t>{1, 4, 8, 8}));
}

TEST(DeformableConv2DInferShapeCover, RangeXMinNullRejected)
{
    DfmCoverOpt opt;
    ASSERT_EQ(RunRangeWithNullMin(true, false, opt), ge::GRAPH_FAILED);
}

TEST(DeformableConv2DInferShapeCover, RangeFilterMinNullRejected)
{
    DfmCoverOpt opt;
    ASSERT_EQ(RunRangeWithNullMin(false, true, opt), ge::GRAPH_FAILED);
}
