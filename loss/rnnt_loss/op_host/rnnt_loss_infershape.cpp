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
#include "error_util.h"
#include "util/shape_util.h"
#include "log/log.h"

namespace ops {
static ge::graphStatus InferShape4RNNTLoss(gert::InferShapeContext* context)
{
    const auto* acts = context->GetInputShape(0);
    OPS_CHECK_NULL_WITH_CONTEXT(context, acts);
    const auto* labels = context->GetInputShape(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context, labels);
    const bool actsRankKnown = !Ops::Base::IsUnknownRank(*acts);
    OP_CHECK_IF(actsRankKnown && acts->GetDimNum() != 4, OP_LOGE(context, "acts must have rank 4."),
                return ge::GRAPH_FAILED);
    if (!Ops::Base::IsUnknownRank(*labels)) {
        const auto rank = labels->GetDimNum();
        OP_CHECK_IF(rank != 1 && rank != 2, OP_LOGE(context, "labels must have rank 1 or 2."), return ge::GRAPH_FAILED);
        if (rank == 2 && actsRankKnown) {
            const auto batch = acts->GetDim(0);
            const auto maxU = acts->GetDim(2);
            const auto rows = labels->GetDim(0);
            const auto width = labels->GetDim(1);
            OP_CHECK_IF((batch >= 0 && rows >= 0 && rows != batch) || (maxU >= 0 && width >= 0 && width != maxU - 1),
                        OP_LOGE(context, "Expected labels shape [batch, max_U - 1]."), return ge::GRAPH_FAILED);
        }
    }
    auto* costs = context->GetOutputShape(0);
    OPS_CHECK_NULL_WITH_CONTEXT(context, costs);
    auto* grads = context->GetOutputShape(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context, grads);
    *costs = {actsRankKnown ? acts->GetDim(0) : -1};
    *grads = *acts;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(RNNTLoss).InferShape(InferShape4RNNTLoss);
} // namespace ops
