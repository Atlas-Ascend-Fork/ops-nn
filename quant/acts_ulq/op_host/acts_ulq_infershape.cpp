/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// ActsULQ InferShape
// 职责: 仅 shape 推导——四路输出 shape 恒等 x.shape(未知维/未知 rank 原样继承)。
// clamp_min/clamp_max 的标量 numel==1 校验统一在 tiling 阶段执行(唯一防线)。
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"

using namespace ge;

namespace ops {
namespace {
constexpr size_t kInputX = 0;

// 将 input_idx 输入的 shape 恒等拷贝到 output_idxs 中的每个输出(未知维/未知 rank 原样继承)。
ge::graphStatus InferShape4InIdxAndOutVector(gert::InferShapeContext* context, int64_t inputIdx,
                                             const std::vector<int64_t>& outputIdxs)
{
    auto inShape = context->GetInputShape(inputIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, inShape);
    for (int64_t idx : outputIdxs) {
        auto outShape = context->GetOutputShape(idx);
        OP_CHECK_NULL_WITH_CONTEXT(context, outShape);
        *outShape = *inShape;
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace

static ge::graphStatus InferShape4ActsULQ(gert::InferShapeContext* context)
{
    // 四路输出 shape 恒等 x.shape(含未知维/unknown rank 继承,由公共助手承载;
    // clamp 标量 numel==1 校验在 tiling 阶段执行)
    static const std::vector<int64_t> outputIdxList = {0, 1, 2, 3};
    return InferShape4InIdxAndOutVector(context, kInputX, outputIdxList);
}

IMPL_OP_INFERSHAPE(ActsULQ).InferShape(InferShape4ActsULQ);

} // namespace ops
