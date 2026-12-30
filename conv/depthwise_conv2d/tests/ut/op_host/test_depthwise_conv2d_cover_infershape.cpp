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
 * \file test_depthwise_conv2d_infershape_cover.cpp
 * \brief DepthwiseConv2D InferShape / InferShapeRange 残余可达分支补测：
 *        x/w/y format 非法与 RESERVED；静态 x 通道为 0；动态 x 下 weight 零通道；
 *        零张量推出全非零输出；range 场景 auto_pad=VALID、filter format 非法、x/filter 非 4 维、
 *        strides 长度非法；可选属性缺省（GetAttrCStr/私有 padding 越界）；动态 shape 缓存命中。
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
struct DwCoverOpt {
    std::vector<int64_t> strides{1, 1, 1, 1};
    std::vector<int64_t> pads{0, 0, 0, 0};
    std::vector<int64_t> dilations{1, 1, 1, 1};
    const char* dataFormat = "NCHW";
    const char* padding = "";
    std::vector<int64_t> paddingList{-1, -1, -1, -1};
    ge::Format xFmt = ge::FORMAT_NCHW;
    ge::Format wFmt = ge::FORMAT_NCHW;
    ge::Format yFmt = ge::FORMAT_NCHW;
};

std::vector<std::pair<std::string, Ops::NN::AnyValue>> MakeAttrs(const DwCoverOpt& opt, bool minimal = false)
{
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs = {
        {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(opt.strides)},
        {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(opt.dilations)},
        {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(opt.pads)}};
    if (minimal) {
        return attrs;
    }
    attrs.emplace_back("data_format", Ops::NN::AnyValue::CreateFrom<std::string>(opt.dataFormat));
    attrs.emplace_back("offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0));
    attrs.emplace_back("_padding", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(opt.paddingList));
    attrs.emplace_back("padding", Ops::NN::AnyValue::CreateFrom<std::string>(opt.padding));
    return attrs;
}

gert::StorageShape MakeShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (int64_t d : dims) {
        shape.MutableOriginShape().AppendDim(d);
    }
    return shape;
}

ge::graphStatus RunInfer(const std::vector<int64_t>& xDims, const std::vector<int64_t>& wDims, const DwCoverOpt& opt,
                         const std::string& opName = "fakeOp", std::string* yStr = nullptr, bool minimal = false)
{
    gert::StorageShape xShape = MakeShape(xDims);
    gert::StorageShape wShape = MakeShape(wDims);
    gert::StorageShape yShape;
    gert::InferShapeContextFaker faker;
    faker.SetOpType(opName);
    faker.NodeIoNum(2, 1).IrInstanceNum({1, 1});
    faker.NodeInputTd(0, ge::DT_FLOAT16, opt.xFmt, ge::FORMAT_RESERVED);
    faker.NodeInputTd(1, ge::DT_FLOAT16, opt.wFmt, ge::FORMAT_RESERVED);
    faker.NodeOutputTd(0, ge::DT_FLOAT16, opt.yFmt, ge::FORMAT_RESERVED);
    faker.NodeAttrs(MakeAttrs(opt, minimal)).InputShapes({&xShape, &wShape}).OutputShapes({&yShape});
    auto holder = faker.Build();
    auto* inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("DepthwiseConv2D")->infer_shape;
    const ge::graphStatus ret = inferShapeFunc(holder.GetContext<gert::InferShapeContext>());
    if (yStr != nullptr && ret == ge::GRAPH_SUCCESS) {
        *yStr = Ops::Base::ToString(*holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0));
    }
    return ret;
}

ge::graphStatus RunRange(const std::vector<int64_t>& xMinDims, const std::vector<int64_t>& xMaxDims,
                         const std::vector<int64_t>& wMinDims, const std::vector<int64_t>& wMaxDims,
                         const DwCoverOpt& opt, std::string* yMinStr = nullptr, std::string* yMaxStr = nullptr)
{
    gert::Shape xMin;
    gert::Shape xMax;
    gert::Shape wMin;
    gert::Shape wMax;
    for (int64_t d : xMinDims) {
        xMin.AppendDim(d);
    }
    for (int64_t d : xMaxDims) {
        xMax.AppendDim(d);
    }
    for (int64_t d : wMinDims) {
        wMin.AppendDim(d);
    }
    for (int64_t d : wMaxDims) {
        wMax.AppendDim(d);
    }
    gert::Shape yMin{};
    gert::Shape yMax{};
    gert::Range<gert::Shape> xRange(&xMin, &xMax);
    gert::Range<gert::Shape> wRange(&wMin, &wMax);
    gert::Range<gert::Shape> yRange(&yMin, &yMax);
    auto holder = gert::InferShapeRangeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, opt.xFmt, ge::FORMAT_RESERVED)
                      .NodeInputTd(1, ge::DT_FLOAT16, opt.wFmt, ge::FORMAT_RESERVED)
                      .NodeOutputTd(0, ge::DT_FLOAT16, opt.yFmt, ge::FORMAT_RESERVED)
                      .NodeAttrs(MakeAttrs(opt))
                      .InputShapeRanges({&xRange, &wRange})
                      .OutputShapeRanges({&yRange})
                      .Build();
    auto* inferRangeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("DepthwiseConv2D")->infer_shape_range;
    const ge::graphStatus ret = inferRangeFunc(holder.GetContext<gert::InferShapeRangeContext>());
    if (ret == ge::GRAPH_SUCCESS) {
        if (yMinStr != nullptr) {
            *yMinStr = Ops::Base::ToString(
                *holder.GetContext<gert::InferShapeRangeContext>()->GetOutputShapeRange(0)->GetMin());
        }
        if (yMaxStr != nullptr) {
            *yMaxStr = Ops::Base::ToString(
                *holder.GetContext<gert::InferShapeRangeContext>()->GetOutputShapeRange(0)->GetMax());
        }
    }
    return ret;
}
} // namespace

TEST(DepthwiseConv2DInferShapeCover, FilterFormatInvalidRejected)
{
    DwCoverOpt opt;
    opt.wFmt = ge::FORMAT_ND;
    ASSERT_EQ(RunInfer({1, 3, 16, 16}, {3, 1, 3, 3}, opt), ge::GRAPH_FAILED);
}

TEST(DepthwiseConv2DInferShapeCover, FormatReservedXRejected)
{
    DwCoverOpt opt;
    opt.xFmt = ge::FORMAT_RESERVED;
    ASSERT_EQ(RunInfer({1, 3, 16, 16}, {3, 1, 3, 3}, opt), ge::GRAPH_FAILED);
}

TEST(DepthwiseConv2DInferShapeCover, FormatReservedYRejected)
{
    DwCoverOpt opt;
    opt.yFmt = ge::FORMAT_RESERVED;
    ASSERT_EQ(RunInfer({1, 3, 16, 16}, {3, 1, 3, 3}, opt), ge::GRAPH_FAILED);
}

TEST(DepthwiseConv2DInferShapeCover, FormatInvalidYRejected)
{
    DwCoverOpt opt;
    opt.yFmt = ge::FORMAT_ND;
    ASSERT_EQ(RunInfer({1, 3, 16, 16}, {3, 1, 3, 3}, opt), ge::GRAPH_FAILED);
}

TEST(DepthwiseConv2DInferShapeCover, StaticZeroChannelRejected)
{
    ASSERT_EQ(RunInfer({1, 0, 16, 16}, {32, 1, 3, 3}, DwCoverOpt{}), ge::GRAPH_FAILED);
}

TEST(DepthwiseConv2DInferShapeCover, DynamicWeightZeroChannelRejected)
{
    // x H/W 动态（通道已知=3），weight 零通道
    ASSERT_EQ(RunInfer({1, 3, -1, 16}, {32, 0, 3, 3}, DwCoverOpt{}), ge::GRAPH_FAILED);
}

TEST(DepthwiseConv2DInferShapeCover, ZeroTensorNonZeroOutputRejected)
{
    // x H=0 但 pads=3 使输出 H=4：零张量输入推出全非零输出 → 拒绝
    DwCoverOpt opt;
    opt.pads = {3, 3, 3, 3};
    ASSERT_EQ(RunInfer({1, 32, 0, 16}, {32, 1, 3, 3}, opt), ge::GRAPH_FAILED);
}

TEST(DepthwiseConv2DInferShapeCover, RangeAutoPadValidSucceeds)
{
    DwCoverOpt opt;
    opt.padding = "VALID";
    std::string yMin;
    std::string yMax;
    ASSERT_EQ(RunRange({1, 32, 4, 4}, {4, 32, 10, 20}, {32, 1, 3, 3}, {32, 1, 3, 3}, opt, &yMin, &yMax),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(yMin, "[1, 32, 2, 2]");
    EXPECT_EQ(yMax, "[4, 32, 8, 18]");
}

TEST(DepthwiseConv2DInferShapeCover, RangeFilterFormatInvalidRejected)
{
    DwCoverOpt opt;
    opt.wFmt = ge::FORMAT_ND;
    ASSERT_EQ(RunRange({1, 32, 4, 4}, {4, 32, 10, 20}, {32, 1, 3, 3}, {32, 1, 3, 3}, opt), ge::GRAPH_FAILED);
}

TEST(DepthwiseConv2DInferShapeCover, RangeXRankNot4Rejected)
{
    ASSERT_EQ(RunRange({1, 32, 4}, {4, 32, 10}, {32, 1, 3, 3}, {32, 1, 3, 3}, DwCoverOpt{}), ge::GRAPH_FAILED);
}

TEST(DepthwiseConv2DInferShapeCover, RangeFilterRankNot4Rejected)
{
    ASSERT_EQ(RunRange({1, 32, 4, 4}, {4, 32, 10, 20}, {32, 1, 3}, {32, 1, 3}, DwCoverOpt{}), ge::GRAPH_FAILED);
}

TEST(DepthwiseConv2DInferShapeCover, RangeInvalidStridesSizeRejected)
{
    DwCoverOpt opt;
    opt.strides = {1, 1, 1};
    ASSERT_EQ(RunRange({1, 32, 4, 4}, {4, 32, 10, 20}, {32, 1, 3, 3}, {32, 1, 3, 3}, opt), ge::GRAPH_FAILED);
}

TEST(DepthwiseConv2DInferShapeCover, InferWithoutOptionalAttrsSucceeds)
{
    // 仅提供 strides/dilations/pads 三个属性：data_format/_padding/padding 缺省均安全兜底
    DwCoverOpt opt;
    std::string y;
    ASSERT_EQ(RunInfer({1, 3, 16, 16}, {3, 1, 3, 3}, opt, "dwCoverMinimal", &y, true), ge::GRAPH_SUCCESS);
    EXPECT_EQ(y, "[1, 3, 14, 14]");
}

TEST(DepthwiseConv2DInferShapeCover, ShapeCacheHitForDynamicInputSucceeds)
{
    // 同一 node 先以静态 shape 建立缓存，再以动态 shape 命中缓存恢复真实 shape
    DwCoverOpt opt;
    std::string y;
    const std::string opName = "dwCoverCacheOp";
    ASSERT_EQ(RunInfer({1, 3, 224, 224}, {3, 1, 3, 3}, opt, opName, &y), ge::GRAPH_SUCCESS);
    y.clear();
    ASSERT_EQ(RunInfer({1, -1, 224, 224}, {3, -1, 3, 3}, opt, opName, &y), ge::GRAPH_SUCCESS);
    EXPECT_EQ(y, "[1, 3, 222, 222]");
}
