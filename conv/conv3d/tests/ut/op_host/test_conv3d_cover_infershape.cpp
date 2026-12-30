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
 * \file test_conv3d_infershape_cover.cpp
 * \brief Conv3D InferShape / InferShapeRange 残余可达分支补测：
 *        filter 非 5 维；dilation H/W 越界；SAME padding 与显式 pads 的 int64 溢出；
 *        H 维 filter 大于 feature map；x/y format 为 RESERVED；
 *        range SAME 上界未知、range 属性非法、range x format RESERVED。
 */

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "log/log.h"

namespace {
std::vector<std::pair<std::string, Ops::NN::AnyValue>> MakeAttrs(const std::vector<int64_t>& strides,
                                                                 const std::vector<int64_t>& pads,
                                                                 const std::vector<int64_t>& dilations,
                                                                 const std::string& padding)
{
    return {{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(strides)},
            {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(pads)},
            {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(dilations)},
            {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
            {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(std::string("NCDHW"))},
            {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
            {"padding", Ops::NN::AnyValue::CreateFrom<std::string>(padding)}};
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
                         const std::vector<int64_t>& strides, const std::vector<int64_t>& pads,
                         const std::vector<int64_t>& dilations, const std::string& padding,
                         ge::Format xFmt = ge::FORMAT_NCDHW, ge::Format yFmt = ge::FORMAT_NCDHW)
{
    gert::StorageShape xShape = MakeShape(xDims);
    gert::StorageShape wShape = MakeShape(wDims);
    gert::StorageShape yShape;
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, xFmt, ge::Format::FORMAT_RESERVED)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_RESERVED)
                      .NodeOutputTd(0, ge::DT_FLOAT16, yFmt, ge::Format::FORMAT_RESERVED)
                      .NodeAttrs(MakeAttrs(strides, pads, dilations, padding))
                      .InputShapes({&xShape, &wShape})
                      .OutputShapes({&yShape})
                      .Build();
    auto* inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv3D")->infer_shape;
    return inferShapeFunc(holder.GetContext<gert::InferShapeContext>());
}

ge::graphStatus RunRange(const std::vector<int64_t>& xMinDims, const std::vector<int64_t>& xMaxDims,
                         const std::vector<int64_t>& wMinDims, const std::vector<int64_t>& wMaxDims,
                         const std::vector<int64_t>& strides, const std::vector<int64_t>& pads,
                         const std::vector<int64_t>& dilations, const std::string& padding,
                         ge::Format xFmt = ge::FORMAT_NCDHW, std::string* yMinStr = nullptr,
                         std::string* yMaxStr = nullptr)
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
    gert::Shape yMin;
    gert::Shape yMax;
    gert::Range<gert::Shape> xRange(&xMin, &xMax);
    gert::Range<gert::Shape> wRange(&wMin, &wMax);
    gert::Range<gert::Shape> yRange(&yMin, &yMax);
    auto holder = gert::InferShapeRangeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInputNum(2)
                      .NodeInputTd(0, ge::DT_FLOAT16, xFmt, ge::Format::FORMAT_RESERVED)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_RESERVED)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::Format::FORMAT_NCDHW, ge::Format::FORMAT_RESERVED)
                      .InputShapeRanges({&xRange, &wRange})
                      .OutputShapeRanges({&yRange})
                      .NodeAttrs(MakeAttrs(strides, pads, dilations, padding))
                      .Build();
    auto* inferRangeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv3D")->infer_shape_range;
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

TEST(Conv3DInferShapeCover, FilterRankNot5Rejected)
{
    ASSERT_EQ(RunInfer({2, 32, 3, 18, 18}, {16, 32, 2, 3}, {1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}, ""),
              ge::GRAPH_FAILED);
}

TEST(Conv3DInferShapeCover, DilationHOutOfRangeRejected)
{
    // H 维 dilation 256 超出 [1, 255] 值域（此前用 D 维 256 只触发输出维负值分支）
    ASSERT_EQ(
        RunInfer({2, 32, 3, 18, 18}, {16, 32, 2, 3, 3}, {1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0}, {1, 1, 1, 256, 1}, ""),
        ge::GRAPH_FAILED);
}

TEST(Conv3DInferShapeCover, SamePaddingOverflowRejected)
{
    // SAME padding 计算 dilation * (kernel - 1) 时 int64 溢出
    const int64_t hugeKernel = INT64_MAX;
    ASSERT_EQ(RunInfer({2, 32, 3, 18, 18}, {16, 32, 2, hugeKernel, 3}, {1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0},
                       {1, 1, 1, 2, 1}, "SAME"),
              ge::GRAPH_FAILED);
}

TEST(Conv3DInferShapeCover, ExplicitPadOverflowRejected)
{
    // 显式 pads 极大导致 padded input size 计算溢出
    ASSERT_EQ(RunInfer({2, 32, 3, 18, 18}, {16, 32, 2, 3, 3}, {1, 1, 1, 1, 1}, {INT64_MAX, INT64_MAX, 0, 0, 0, 0},
                       {1, 1, 1, 1, 1}, ""),
              ge::GRAPH_FAILED);
}

TEST(Conv3DInferShapeCover, FilterHGreaterThanFmapRejected)
{
    // D/W 维满足约束，仅 H 维 filter 大于 feature map
    ASSERT_EQ(RunInfer({1, 1, 32, 1, 20}, {1, 1, 2, 3, 2}, {1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}, ""),
              ge::GRAPH_FAILED);
}

TEST(Conv3DInferShapeCover, FormatReservedXRejected)
{
    ASSERT_EQ(RunInfer({2, 32, 3, 18, 18}, {16, 32, 2, 3, 3}, {1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}, "",
                       ge::FORMAT_RESERVED),
              ge::GRAPH_FAILED);
}

TEST(Conv3DInferShapeCover, FormatReservedYRejected)
{
    ASSERT_EQ(RunInfer({2, 32, 3, 18, 18}, {16, 32, 2, 3, 3}, {1, 1, 1, 1, 1}, {0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}, "",
                       ge::FORMAT_NCDHW, ge::FORMAT_RESERVED),
              ge::GRAPH_FAILED);
}

TEST(Conv3DInferShapeCover, RangeSameUnknownHighSucceeds)
{
    // SAME 场景 H/W 上界为 -1（未知）：输出上界透传 -1
    std::string yMin;
    std::string yMax;
    ASSERT_EQ(RunRange({1, 32, 4, 8, 16}, {1, 32, 16, -1, -1}, {16, 32, 3, 3, 3}, {16, 32, 3, 3, 3}, {1, 1, 2, 2, 2},
                       {0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}, "SAME", ge::FORMAT_NCDHW, &yMin, &yMax),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(yMin, "[1, 16, 2, 4, 8]");
    EXPECT_EQ(yMax, "[1, 16, 8, -1, -1]");
}

TEST(Conv3DInferShapeCover, RangeInvalidDilationRejected)
{
    // range 入口属性解析失败（H 维 dilation 越界）
    ASSERT_EQ(RunRange({1, 32, 4, 8, 16}, {1, 32, 16, 64, 128}, {16, 32, 3, 3, 3}, {16, 32, 3, 3, 3}, {1, 1, 2, 2, 2},
                       {0, 0, 0, 0, 0, 0}, {1, 1, 1, 256, 1}, ""),
              ge::GRAPH_FAILED);
}

TEST(Conv3DInferShapeCover, RangeFormatReservedXRejected)
{
    ASSERT_EQ(RunRange({1, 32, 4, 8, 16}, {1, 32, 16, 64, 128}, {16, 32, 3, 3, 3}, {16, 32, 3, 3, 3}, {1, 1, 2, 2, 2},
                       {0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}, "", ge::FORMAT_RESERVED),
              ge::GRAPH_FAILED);
}
