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
 * \file fused_extend_conv2d_infershape.cpp
 * \brief FusedExtendConv2D InferShape / InferShapeRange wrapper and graph registration.
 *
 * The generic convolution shape inference lives in conv/common and accepts only the standard OpParamIdx. This
 * wrapper supplies the FusedExtendConv2D input and attribute indices, mirrors y to y_req and owns the host-side
 * registration.
 */

#include <cstdint>
#include <vector>

#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_shape_range_context.h"
#include "graph/types.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "../../common/op_host/conv_forward_infershape.h"

namespace ops {
namespace {
constexpr int32_t X_IDX = 0;
constexpr int32_t FILTER_IDX = 1;
constexpr int32_t BIAS_IDX = 2;
constexpr int32_t Y_IDX = 0;
constexpr int32_t Y_REQ_IDX = 1;

constexpr int32_t STRIDES_IDX = 0;
constexpr int32_t PADS_IDX = 1;
constexpr int32_t DILATIONS_IDX = 2;
constexpr int32_t GROUPS_IDX = 3;
constexpr int32_t ROUND_MODE_IDX = 6;
constexpr int32_t PAD_MODE_IDX = 7;

Ops::NN::Conv::OpParamIdx MakeFusedExtendConv2DParamIdx()
{
    Ops::NN::Conv::OpParamIdx paramIdx;
    paramIdx.fMapIdx = X_IDX;
    paramIdx.weightIdx = FILTER_IDX;
    paramIdx.biasIdx = BIAS_IDX;
    paramIdx.outputIdx = Y_IDX;
    paramIdx.strideIdx = STRIDES_IDX;
    paramIdx.padIdx = PADS_IDX;
    paramIdx.dilationIdx = DILATIONS_IDX;
    paramIdx.groupsIdx = GROUPS_IDX;
    paramIdx.padModeIdx = PAD_MODE_IDX;
    paramIdx.roundModeIdx = ROUND_MODE_IDX;
    return paramIdx;
}
} // namespace

ge::graphStatus InferShapeForFusedExtendConv2D(gert::InferShapeContext* context)
{
    const Ops::NN::Conv::OpParamIdx paramIdx = MakeFusedExtendConv2DParamIdx();
    if (Ops::NN::Conv::InferShapeForConv2DLike(context, paramIdx) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape* yShape = context->GetOutputShape(Y_IDX);
    gert::Shape* yReqShape = context->GetOutputShape(Y_REQ_IDX);
    if (yShape == nullptr || yReqShape == nullptr) {
        OP_LOGE(context->GetNodeName(), "InferShapeForFusedExtendConv2D output shape is null.");
        return ge::GRAPH_FAILED;
    }
    // y_req has the same logical shape as y.
    *yReqShape = *yShape;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferShapeRangeForFusedExtendConv2D(gert::InferShapeRangeContext* context)
{
    const Ops::NN::Conv::OpParamIdx paramIdx = MakeFusedExtendConv2DParamIdx();
    if (Ops::NN::Conv::InferShapeRangeForConv2DLike(context, paramIdx) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    auto yRange = context->GetOutputShapeRange(Y_IDX);
    auto yReqRange = context->GetOutputShapeRange(Y_REQ_IDX);
    if (yRange != nullptr && yReqRange != nullptr && yRange->GetMin() != nullptr && yRange->GetMax() != nullptr &&
        yReqRange->GetMin() != nullptr && yReqRange->GetMax() != nullptr) {
        // y_req range mirrors y range.
        *yReqRange->GetMin() = *yRange->GetMin();
        *yReqRange->GetMax() = *yRange->GetMax();
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedExtendConv2D)
    .InferShape(InferShapeForFusedExtendConv2D)
    .InferShapeRange(InferShapeRangeForFusedExtendConv2D)
    .PrivateAttr("fixed_shift_value", static_cast<int64_t>(0))
    .PrivateAttr("total_shape", std::vector<int64_t>{});
} // namespace ops
