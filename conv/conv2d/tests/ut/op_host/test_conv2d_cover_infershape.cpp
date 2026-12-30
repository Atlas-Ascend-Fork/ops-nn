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
 * \file test_conv2d_infershape_cover.cpp
 * \brief Conv2D InferShape / InferShapeRange 残余可达分支补测：
 *        x format 为 RESERVED；InferShapeRange 属性缺省 padding/auto_pad（GetAttrCStr 越界）；
 *        InferShapeRange filter range 非 4 维。
 */

#include <string>
#include <utility>
#include <vector>

#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "gtest/gtest.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "error_util.h"
#include "log/log.h"

namespace {
struct Conv2DCoverOpt {
    std::vector<int64_t> strides{1, 1, 1, 1};
    std::vector<int64_t> pads{1, 1, 1, 1};
    std::vector<int64_t> dilations{1, 1, 1, 1};
    int64_t groups = 1;
    const char* dataFormat = "NCHW";
    const char* padding = "";
    const char* autoPad = "";
    ge::Format xFmt = ge::FORMAT_NCHW;
    ge::Format wFmt = ge::FORMAT_NCHW;
    ge::Format yFmt = ge::FORMAT_NCHW;
};

std::vector<std::pair<std::string, Ops::NN::AnyValue>> MakeAttrs(const Conv2DCoverOpt& opt, bool withPadAttrs)
{
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs = {
        {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(opt.strides)},
        {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(opt.pads)},
        {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(opt.dilations)},
        {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(opt.groups)},
        {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(opt.dataFormat)},
        {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}};
    if (withPadAttrs) {
        attrs.emplace_back("padding", Ops::NN::AnyValue::CreateFrom<std::string>(opt.padding));
        attrs.emplace_back("auto_pad", Ops::NN::AnyValue::CreateFrom<std::string>(opt.autoPad));
    }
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

ge::graphStatus RunInfer(const std::vector<int64_t>& xDims, const std::vector<int64_t>& wDims,
                         const Conv2DCoverOpt& opt)
{
    gert::StorageShape xShape = MakeShape(xDims);
    gert::StorageShape wShape = MakeShape(wDims);
    gert::StorageShape yShape;
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .NodeInputTd(0, ge::DT_FLOAT16, opt.xFmt, ge::FORMAT_RESERVED)
                      .NodeInputTd(1, ge::DT_FLOAT16, opt.wFmt, ge::FORMAT_RESERVED)
                      .NodeOutputTd(0, ge::DT_FLOAT16, opt.yFmt, ge::FORMAT_RESERVED)
                      .NodeAttrs(MakeAttrs(opt, true))
                      .InputShapes({&xShape, &wShape})
                      .OutputShapes({&yShape})
                      .Build();
    auto* inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv2D")->infer_shape;
    return inferShapeFunc(holder.GetContext<gert::InferShapeContext>());
}

ge::graphStatus RunRange(const std::vector<int64_t>& xMinDims, const std::vector<int64_t>& xMaxDims,
                         const std::vector<int64_t>& wMinDims, const std::vector<int64_t>& wMaxDims,
                         const Conv2DCoverOpt& opt, bool withPadAttrs, std::string* yMinStr = nullptr,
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
                      .NodeAttrs(MakeAttrs(opt, withPadAttrs))
                      .InputShapeRanges({&xRange, &wRange})
                      .OutputShapeRanges({&yRange})
                      .Build();
    auto* inferRangeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv2D")->infer_shape_range;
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

TEST(Conv2DInferShapeCover, FormatReservedXRejected)
{
    Conv2DCoverOpt opt;
    opt.xFmt = ge::FORMAT_RESERVED;
    ASSERT_EQ(RunInfer({1, 32, 16, 16}, {64, 32, 3, 3}, opt), ge::GRAPH_FAILED);
}

TEST(Conv2DInferShapeCover, RangeWithoutOptionalPaddingAttrsSucceeds)
{
    // 属性仅含 strides/pads/dilations/groups/data_format/offset_x 时，
    // GetAttrCStr(padding/auto_pad) 走属性数越界分支并安全返回 nullptr。
    Conv2DCoverOpt opt;
    opt.strides = {1, 1, 2, 2};
    opt.pads = {0, 0, 0, 0};
    std::string yMin;
    std::string yMax;
    ASSERT_EQ(RunRange({1, 32, 1, 1}, {4, 32, 10, 20}, {64, 32, 3, 3}, {64, 32, 3, 3}, opt, false, &yMin, &yMax),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(yMin, "[1, 64, 1, 1]");
    EXPECT_EQ(yMax, "[4, 64, 4, 9]");
}

TEST(Conv2DInferShapeCover, RangeFilterRankNot4Rejected)
{
    Conv2DCoverOpt opt;
    ASSERT_EQ(RunRange({1, 32, 8, 8}, {4, 32, 8, 8}, {64, 32, 3}, {64, 32, 3}, opt, true), ge::GRAPH_FAILED);
}
