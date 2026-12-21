/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_impl_registry.h"
#include "log/log.h"
#include "error_util.h"
#include "util/math_util.h"
#include "util/shape_util.h"

using namespace Ops::Base;

namespace ops {
static ge::graphStatus InferShapeChunkLoss(gert::InferShapeContext* context)
{
    if (context == nullptr || context->GetComputeNodeInfo() == nullptr) {
        return ReportTilingExecutionFailure("ChunkLoss", "Missing shape inference context or compute node information");
    }
    auto hidden = context->GetInputShape(0);
    auto weight = context->GetInputShape(1);
    auto labels = context->GetInputShape(2);
    auto loss = context->GetOutputShape(0);
    auto maxOut = context->GetOutputShape(1);
    auto sumOut = context->GetOutputShape(2);
    auto dH = context->GetOutputShape(3);
    OP_CHECK_NULL_WITH_INVALID_INPUT(context, hidden, "hidden");
    OP_CHECK_NULL_WITH_INVALID_INPUT(context, weight, "weight");
    OP_CHECK_NULL_WITH_INVALID_INPUT(context, labels, "labels");
    OP_CHECK_NULL_WITH_INVALID_INPUT(context, loss, "loss");
    OP_CHECK_NULL_WITH_INVALID_INPUT(context, maxOut, "maxOut");
    OP_CHECK_NULL_WITH_INVALID_INPUT(context, sumOut, "sumOut");
    OP_CHECK_NULL_WITH_INVALID_INPUT(context, dH, "dH");

    const bool hiddenUnknown = IsUnknownRank(*hidden);
    const bool weightUnknown = IsUnknownRank(*weight);
    const bool labelsUnknown = IsUnknownRank(*labels);
    if ((!hiddenUnknown && hidden->GetDimNum() != 2) || (!weightUnknown && weight->GetDimNum() != 2) ||
        (!labelsUnknown && labels->GetDimNum() != 1)) {
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            context->GetNodeName(), "hidden, weight, labels",
            (std::to_string(hidden->GetDimNum()) + ", " + std::to_string(weight->GetDimNum()) + ", " +
             std::to_string(labels->GetDimNum()))
                .c_str(),
            "hidden must be 2D, weight must be 2D, labels must be 1D");
        return ge::GRAPH_FAILED;
    }
    // Preserve known axes from either side of each equality until concrete tiling.
    constexpr int64_t unknown = -1;
    const int64_t m = hiddenUnknown ? unknown : hidden->GetDim(0);
    const int64_t h = hiddenUnknown ? unknown : hidden->GetDim(1);
    const int64_t v = weightUnknown ? unknown : weight->GetDim(0);
    const int64_t wh = weightUnknown ? unknown : weight->GetDim(1);
    const int64_t lm = labelsUnknown ? unknown : labels->GetDim(0);
    if ((m != unknown && lm != unknown && m != lm) || (h != unknown && wh != unknown && h != wh)) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            context->GetNodeName(), "hidden, weight, labels",
            (ToString(*hidden) + ", " + ToString(*weight) + ", " + ToString(*labels)).c_str(),
            "hidden.M must equal labels.M and hidden.H must equal weight.H");
        return ge::GRAPH_FAILED;
    }
    const auto invalid = [](int64_t dim) { return dim != -1 && dim < 1; };
    if (invalid(m) || invalid(h) || invalid(v) || invalid(wh) || invalid(lm)) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            context->GetNodeName(), "hidden, weight, labels",
            (ToString(*hidden) + ", " + ToString(*weight) + ", " + ToString(*labels)).c_str(),
            "Known M, H and V dimensions must be positive");
        return ge::GRAPH_FAILED;
    }
    const int64_t outputM = m == unknown ? lm : m;
    const int64_t outputH = h == unknown ? wh : h;
    loss->SetDimNum(0);
    maxOut->SetDimNum(1);
    maxOut->SetDim(0, outputM);
    sumOut->SetDimNum(1);
    sumOut->SetDim(0, outputM);
    dH->SetDimNum(2);
    dH->SetDim(0, outputM);
    dH->SetDim(1, outputH);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ChunkLoss).InferShape(InferShapeChunkLoss);
} // namespace ops
