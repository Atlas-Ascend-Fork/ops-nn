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
 * \file in_training_update_v2_infershape.cpp
 * \brief Shape inference for INTrainingUpdateV2.
 */

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "util/shape_util.h"

namespace ops {
namespace {
constexpr size_t INPUT_X = 0;
constexpr size_t INPUT_SUM = 1;
constexpr size_t OUTPUT_Y = 0;
constexpr size_t OUTPUT_BATCH_MEAN = 1;
constexpr size_t OUTPUT_BATCH_VARIANCE = 2;
constexpr size_t PUBLIC_RANK = 4;

ge::graphStatus InferShapeForINTrainingUpdateV2(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("INTrainingUpdateV2", "infer shape context is null");
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* xShape = context->GetRequiredInputShape(INPUT_X);
    const gert::Shape* sumShape = context->GetRequiredInputShape(INPUT_SUM);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, sumShape);
    gert::Shape* yShape = context->GetOutputShape(OUTPUT_Y);
    gert::Shape* batchMeanShape = context->GetOutputShape(OUTPUT_BATCH_MEAN);
    gert::Shape* batchVarianceShape = context->GetOutputShape(OUTPUT_BATCH_VARIANCE);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, batchMeanShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, batchVarianceShape);
    // 动态秩([-2])放行: 对齐 910B 注册语义(dynamicRankSupport=true), 输出置未知秩,
    // 具体维数(必须 4 维)由运行时 tiling 校验。
    if (Ops::Base::IsUnknownRank(*xShape) || Ops::Base::IsUnknownRank(*sumShape)) {
        Ops::Base::SetUnknownRank(*yShape);
        Ops::Base::SetUnknownRank(*batchMeanShape);
        Ops::Base::SetUnknownRank(*batchVarianceShape);
        return ge::GRAPH_SUCCESS;
    }
    OP_CHECK_IF(
        xShape->GetDimNum() != PUBLIC_RANK,
        OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "x", std::to_string(xShape->GetDimNum()).c_str(), "4"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        sumShape->GetDimNum() != PUBLIC_RANK,
        OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "sum", std::to_string(sumShape->GetDimNum()).c_str(), "4"),
        return ge::GRAPH_FAILED);

    *yShape = *xShape;
    *batchMeanShape = *sumShape;
    *batchVarianceShape = *sumShape;
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_INFERSHAPE(INTrainingUpdateV2).InferShape(InferShapeForINTrainingUpdateV2);
} // namespace ops
