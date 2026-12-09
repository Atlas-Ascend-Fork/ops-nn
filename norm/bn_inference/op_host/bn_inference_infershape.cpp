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
 * \file bn_inference_infershape.cpp
 * \brief Shape/Format inference for BNInference.
 */
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "util/shape_util.h"

namespace ops {
namespace {
constexpr int64_t INPUT_X = 0;
constexpr int64_t INPUT_MEAN = 1;
constexpr int64_t INPUT_VARIANCE = 2;
constexpr int64_t INPUT_MOMENTUM = 3;
constexpr int64_t INPUT_SCALE = 4;
constexpr int64_t INPUT_OFFSET = 5;
constexpr int64_t OUTPUT_Y = 0;
constexpr int64_t ATTR_MODE = 2;
constexpr int64_t MIN_X_RANK = 4;
constexpr int64_t MAX_X_RANK = 5;

bool Is4DFormat(ge::Format format) { return format == ge::FORMAT_NCHW || format == ge::FORMAT_NHWC; }

bool Is5DFormat(ge::Format format) { return format == ge::FORMAT_NCDHW || format == ge::FORMAT_NDHWC; }

bool IsChannelLastFormat(ge::Format format) { return format == ge::FORMAT_NHWC || format == ge::FORMAT_NDHWC; }

// x 的 rank/维值与格式组合的合法性, 与 tiling ValidateFeatureTensor 对齐。格式不可判定
// (RESERVED 等)时只做格式无关的 rank∈{4,5} 与负维拦截; -1 为合法动态维, 跳过取值判断。
ge::graphStatus ValidateXShape(gert::InferShapeContext* context, const gert::Shape* xShape)
{
    const int64_t rank = static_cast<int64_t>(xShape->GetDimNum());
    OP_CHECK_IF(rank < MIN_X_RANK || rank > MAX_X_RANK,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x", std::to_string(rank).c_str(),
                                                         "NCHW/NHWC origins require rank 4, NCDHW/NDHWC origins "
                                                         "require rank 5, and an ND origin permits rank 4 or 5"),
                return ge::GRAPH_FAILED);
    const auto xDesc = context->GetInputDesc(INPUT_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    const ge::Format storage = static_cast<ge::Format>(ge::GetPrimaryFormat(xDesc->GetStorageFormat()));
    int64_t expectedRank = 0;
    if (Is4DFormat(storage)) {
        expectedRank = MIN_X_RANK;
    } else if (Is5DFormat(storage)) {
        expectedRank = MAX_X_RANK;
    } else if (storage == ge::FORMAT_ND) {
        const ge::Format origin = static_cast<ge::Format>(ge::GetPrimaryFormat(xDesc->GetOriginFormat()));
        if (Is4DFormat(origin)) {
            expectedRank = MIN_X_RANK;
        } else if (Is5DFormat(origin)) {
            expectedRank = MAX_X_RANK;
        }
    }
    OP_CHECK_IF(expectedRank != 0 && rank != expectedRank,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x", std::to_string(rank).c_str(),
                                                         "x rank does not match its layout"),
                return ge::GRAPH_FAILED);
    for (int64_t i = 0; i < rank; ++i) {
        OP_CHECK_IF(
            xShape->GetDim(i) < -1,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "x", Ops::Base::ToString(*xShape).c_str(),
                                                  "runtime dimensions must be non-negative"),
            return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

// 通道参数形状: mean/variance/scale/offset 必须为 [C], momentum 为 []/[1]/[C],
// 与 tiling ValidateParameterTensors 对齐。格式或维值不可判定(-1/未知 rank)时跳过取值比较。
ge::graphStatus ValidateParameterShapes(gert::InferShapeContext* context, const gert::Shape* xShape)
{
    const auto xDesc = context->GetInputDesc(INPUT_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    const ge::Format storage = static_cast<ge::Format>(ge::GetPrimaryFormat(xDesc->GetStorageFormat()));
    const ge::Format origin = static_cast<ge::Format>(ge::GetPrimaryFormat(xDesc->GetOriginFormat()));
    const bool formatKnown = Is4DFormat(storage) || Is5DFormat(storage) ||
                             (storage == ge::FORMAT_ND &&
                              (Is4DFormat(origin) || Is5DFormat(origin) || origin == ge::FORMAT_ND));
    int64_t c = -1;
    if (formatKnown) {
        const int64_t rank = static_cast<int64_t>(xShape->GetDimNum());
        const bool channelLast = IsChannelLastFormat(storage) ||
                                 (storage == ge::FORMAT_ND && IsChannelLastFormat(origin));
        c = channelLast ? xShape->GetDim(rank - 1) : xShape->GetDim(1);
    }
    auto checkChannelVector = [context, c](const gert::Shape* shape, const char* name) -> ge::graphStatus {
        if (shape == nullptr || Ops::Base::IsUnknownRank(*shape)) {
            return ge::GRAPH_SUCCESS;
        }
        OP_CHECK_IF(shape->GetDimNum() != 1,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        context->GetNodeName(), name, std::to_string(shape->GetDimNum()).c_str(), "shape must be [C]"),
                    return ge::GRAPH_FAILED);
        const int64_t dim0 = shape->GetDim(0);
        OP_CHECK_IF(c >= 0 && dim0 >= 0 && dim0 != c,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), name,
                                                          Ops::Base::ToString(*shape).c_str(), "shape must be [C]"),
                    return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    };
    const gert::Shape* meanShape = context->GetInputShape(INPUT_MEAN);
    const gert::Shape* varianceShape = context->GetInputShape(INPUT_VARIANCE);
    OP_CHECK_NULL_WITH_CONTEXT(context, meanShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, varianceShape);
    OP_CHECK_IF(checkChannelVector(meanShape, "mean") != ge::GRAPH_SUCCESS, , return ge::GRAPH_FAILED);
    OP_CHECK_IF(checkChannelVector(varianceShape, "variance") != ge::GRAPH_SUCCESS, , return ge::GRAPH_FAILED);
    OP_CHECK_IF(checkChannelVector(context->GetOptionalInputShape(INPUT_SCALE), "scale") != ge::GRAPH_SUCCESS, ,
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(checkChannelVector(context->GetOptionalInputShape(INPUT_OFFSET), "offset") != ge::GRAPH_SUCCESS, ,
                return ge::GRAPH_FAILED);

    const gert::Shape* momentumShape = context->GetInputShape(INPUT_MOMENTUM);
    OP_CHECK_NULL_WITH_CONTEXT(context, momentumShape);
    if (!Ops::Base::IsUnknownRank(*momentumShape)) {
        const size_t momentumRank = momentumShape->GetDimNum();
        const int64_t dim0 = momentumRank == 1 ? momentumShape->GetDim(0) : -1;
        const bool validMomentum = momentumRank == 0 ||
                                   (momentumRank == 1 && (dim0 == 1 || dim0 < 0 || (c >= 0 && dim0 == c) || c < 0));
        OP_CHECK_IF(!validMomentum,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "momentum",
                                                          Ops::Base::ToString(*momentumShape).c_str(),
                                                          "shape must be scalar [], [1] or [C]"),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

// mode=0(预折参数)时 offset 存在则 scale 必须存在, 与 tiling ReadAttributesAndShape 对齐。
ge::graphStatus ValidateModeCombination(gert::InferShapeContext* context)
{
    const auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    const int64_t* mode = attrs->GetInt(ATTR_MODE);
    if (mode == nullptr || *mode != 0) {
        return ge::GRAPH_SUCCESS;
    }
    const bool hasScale = context->GetOptionalInputShape(INPUT_SCALE) != nullptr;
    const bool hasOffset = context->GetOptionalInputShape(INPUT_OFFSET) != nullptr;
    OP_CHECK_IF(hasOffset && !hasScale,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "offset", "present while scale is absent",
                                                      "mode=0 requires scale when offset is present"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}
} // namespace

static ge::graphStatus InferShape4BNInference(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(INPUT_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    gert::Shape* yShape = context->GetOutputShape(OUTPUT_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    *yShape = *xShape;

    // 未知 rank(-2) 时形状信息不可用, 校验整体推迟到运行期 tiling。
    if (Ops::Base::IsUnknownRank(*xShape)) {
        return ge::GRAPH_SUCCESS;
    }
    OP_CHECK_IF(ValidateXShape(context, xShape) != ge::GRAPH_SUCCESS, , return ge::GRAPH_FAILED);
    OP_CHECK_IF(ValidateParameterShapes(context, xShape) != ge::GRAPH_SUCCESS, , return ge::GRAPH_FAILED);
    OP_CHECK_IF(ValidateModeCombination(context) != ge::GRAPH_SUCCESS, , return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 参数输入(mean/variance/momentum/scale/offset)契约固定 ND(def.cpp 仅注册 FORMAT_ND)。
// 不注册 InferFormat 时 GE 默认格式传播会把 x 的格式带给参数输入(实测 mean 被传成 NCHW,
// tiling 以 EZ0017 拒绝), 此处钉死为 ND。x/y 不动, 沿用框架传播结果。
IMPL_OP_INFERSHAPE(BNInference)
    .InferShape(InferShape4BNInference); // InferFormat 回退: 阻断 GE 格式传播后 NHWC/NCDHW 数值回归
} // namespace ops
