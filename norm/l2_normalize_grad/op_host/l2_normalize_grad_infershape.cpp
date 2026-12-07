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
 * \file l2_normalize_grad_infershape.cpp
 * \brief L2NormalizeGrad infershape: dx has the shape and dtype of x (== y == dy).
 */

#include <string>
#include "util/shape_util.h"
#include "op_common/log/log.h"
#include "error_util.h"
#include "register/op_impl_registry.h"
#include "arch35/l2_normalize_grad_tiling.h"

using namespace ge;

namespace ops {
static constexpr size_t INPUT_X_IDX = 0;
static constexpr size_t INPUT_Y_IDX = 1;
static constexpr size_t INPUT_DY_IDX = 2;
static constexpr size_t OUTPUT_DX_IDX = 0;
static constexpr size_t ATTR_DIM_IDX = 0;

static ge::graphStatus InferShape4L2NormalizeGrad(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin to do InferShape4L2NormalizeGrad.");
    const gert::Shape* xShape = context->GetInputShape(INPUT_X_IDX);
    OP_CHECK_IF(xShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "x"), return ge::GRAPH_FAILED);
    const gert::Shape* yShape = context->GetInputShape(INPUT_Y_IDX);
    OP_CHECK_IF(yShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "y"), return ge::GRAPH_FAILED);
    const gert::Shape* dyShape = context->GetInputShape(INPUT_DY_IDX);
    OP_CHECK_IF(dyShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "dy"), return ge::GRAPH_FAILED);
    gert::Shape* dxShape = context->GetOutputShape(OUTPUT_DX_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, dxShape);

    // 任一输入为动态秩(-2)时无法校验秩、形状与 dim，dx 的秩也置为未知并直接成功。
    if (Ops::Base::IsUnknownRank(*xShape) || Ops::Base::IsUnknownRank(*yShape) || Ops::Base::IsUnknownRank(*dyShape)) {
        Ops::Base::SetUnknownRank(*dxShape);
        OP_LOGD(context, "End to do InferShape4L2NormalizeGrad.");
        return ge::GRAPH_SUCCESS;
    }

    const int64_t rank = static_cast<int64_t>(xShape->GetDimNum());
    OP_CHECK_IF(rank < L2_NORMALIZE_GRAD_MIN_RANK || rank > L2_NORMALIZE_GRAD_MAX_RANK,
                OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                    context->GetNodeName(), "x", std::to_string(rank).c_str(),
                    ("the rank of x must be in the range [" + std::to_string(L2_NORMALIZE_GRAD_MIN_RANK) + ", " +
                     std::to_string(L2_NORMALIZE_GRAD_MAX_RANK) + "]")
                        .c_str()),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        yShape->GetDimNum() != xShape->GetDimNum() || dyShape->GetDimNum() != xShape->GetDimNum(),
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(context->GetNodeName(), "x, y, dy",
                                                  (std::to_string(rank) + ", " + std::to_string(yShape->GetDimNum()) +
                                                   ", " + std::to_string(dyShape->GetDimNum()))
                                                      .c_str(),
                                                  "the ranks of x, y and dy must be the same"),
        return ge::GRAPH_FAILED);
    // 未知维(-1)逐维跳过比较。
    for (int64_t i = 0; i < rank; i++) {
        const int64_t xDim = xShape->GetDim(i);
        if (xDim < 0 || yShape->GetDim(i) < 0 || dyShape->GetDim(i) < 0) {
            continue;
        }
        OP_CHECK_IF(
            yShape->GetDim(i) != xDim || dyShape->GetDim(i) != xDim,
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                context->GetNodeName(), "x, y, dy",
                (Ops::Base::ToString(*xShape) + ", " + Ops::Base::ToString(*yShape) + ", " +
                 Ops::Base::ToString(*dyShape))
                    .c_str(),
                ("the shapes of x, y and dy must be the same (dim " + std::to_string(i) + " mismatches)").c_str()),
            return ge::GRAPH_FAILED);
    }

    // dim 属性的长度、元素范围、去重与连续性规则与 tiling 共用同一份实现。
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const gert::ContinuousVector* dimAttr = attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_DIM_IDX);
    uint64_t axisMask = 0UL;
    OP_CHECK_IF(
        optiling::l2_normalize_grad::BuildAxisMask(context, dimAttr, rank, axisMask) != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "%s", "dim check failed, see the previously reported error"),
        return ge::GRAPH_FAILED);
    int64_t lo = -1;
    int64_t hi = -1;
    OP_CHECK_IF(axisMask != 0UL && !optiling::l2_normalize_grad::IsContiguousAxes(axisMask, rank, &lo, &hi),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context->GetNodeName(), "dim", (std::to_string(lo) + ".." + std::to_string(hi)).c_str(),
                    "the reduction axes must form a contiguous range (non-adjacent axis indices are not supported)"),
                return ge::GRAPH_FAILED);

    *dxShape = *xShape;
    OP_LOGD(context, "End to do InferShape4L2NormalizeGrad.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(L2NormalizeGrad).InferShape(InferShape4L2NormalizeGrad);
} // namespace ops
