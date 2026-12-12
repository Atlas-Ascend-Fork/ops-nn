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
 * \file softmax_focal_loss_grad_infershape.cpp
 * \brief
 */
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "util/shape_util.h"

using namespace ge;

namespace {
constexpr uint64_t INPUT_PRED_IDX = 0;
constexpr uint64_t INPUT_TARGET_IDX = 1;
constexpr uint64_t INPUT_DOUT_IDX = 2;
constexpr uint64_t INPUT_WEIGHT_IDX = 3;
constexpr uint64_t OUTPUT_GRAD_IDX = 0;
} // namespace

namespace ops {
static graphStatus InferShape4SoftmaxFocalLossGrad(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin to do InferShape4SoftmaxFocalLossGrad.");
    const gert::Shape* predShape = context->GetInputShape(INPUT_PRED_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, predShape);
    const gert::Shape* targetShape = context->GetInputShape(INPUT_TARGET_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, targetShape);
    const gert::Shape* doutShape = context->GetInputShape(INPUT_DOUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, doutShape);
    gert::Shape* gradShape = context->GetOutputShape(OUTPUT_GRAD_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradShape);

    // README 契约: target/dout/weight 的 shape 必须与 pred 完全一致(非未知 rank 时逐输入校验)
    // 逐维比较, -1(未知维)在任一侧均视为通配符, 不参与相等判断
    if (!Ops::Base::IsUnknownRank(*predShape)) {
        const gert::Shape* weightShape = context->GetOptionalInputShape(INPUT_WEIGHT_IDX);
        const gert::Shape* shapes[] = {targetShape, doutShape, weightShape};
        const char* names[] = {"target", "dout", "weight"};
        for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]); i++) {
            if (shapes[i] == nullptr || Ops::Base::IsUnknownRank(*shapes[i])) {
                continue;
            }
            OP_CHECK_IF(shapes[i]->GetDimNum() != predShape->GetDimNum(),
                        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                            context->GetNodeName(), names[i], std::to_string(shapes[i]->GetDimNum()).c_str(),
                            ("rank mismatch, expected " + std::to_string(predShape->GetDimNum())).c_str()),
                        return ge::GRAPH_FAILED);
            for (size_t d = 0; d < predShape->GetDimNum(); d++) {
                int64_t predDim = predShape->GetDim(d);
                int64_t otherDim = shapes[i]->GetDim(d);
                if (predDim != -1 && otherDim != -1 && predDim != otherDim) {
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        context->GetNodeName(), names[i],
                        (Ops::Base::ToString(*predShape) + " and " + Ops::Base::ToString(*shapes[i])).c_str(),
                        "shape must be the same as pred");
                    return ge::GRAPH_FAILED;
                }
            }
        }
    }

    // 梯度与 pred 同形, 与 reduction 无关(reduction 只折算为一个缩放系数)
    *gradShape = *predShape;
    OP_LOGD(context, "InferShape4SoftmaxFocalLossGrad End.");
    return ge::GRAPH_SUCCESS;
}

static graphStatus InferDataType4SoftmaxFocalLossGrad(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "InferDataType4SoftmaxFocalLossGrad Begin.");
    // 图路径入口校验: pred/dout/weight 限 fp16/fp32, target 限 int32, 不一致即拒绝
    auto predDtype = context->GetInputDataType(INPUT_PRED_IDX);
    OP_CHECK_IF(predDtype != ge::DT_FLOAT16 && predDtype != ge::DT_FLOAT,
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "pred", Ops::Base::ToString(predDtype).c_str(),
                                          "float16 or float"),
                return ge::GRAPH_FAILED);
    auto targetDtype = context->GetInputDataType(INPUT_TARGET_IDX);
    OP_CHECK_IF(
        targetDtype != ge::DT_INT32,
        OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "target", Ops::Base::ToString(targetDtype).c_str(), "int32"),
        return ge::GRAPH_FAILED);
    auto doutDtype = context->GetInputDataType(INPUT_DOUT_IDX);
    OP_CHECK_IF(doutDtype != ge::DT_FLOAT16 && doutDtype != ge::DT_FLOAT,
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "dout", Ops::Base::ToString(doutDtype).c_str(),
                                          "float16 or float"),
                return ge::GRAPH_FAILED);
    if (doutDtype != predDtype) {
        std::string dtypeMsg = Ops::Base::ToString(predDtype) + " and " + Ops::Base::ToString(doutDtype);
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context->GetNodeName(), "pred and dout", dtypeMsg.c_str(),
                                               "pred and dout should have the same dtype");
        return ge::GRAPH_FAILED;
    }
    // weight 为 OPTIONAL_INPUT: 未连接时返回 DT_UNDEFINED, 跳过校验
    auto weightDtype = context->GetOptionalInputDataType(INPUT_WEIGHT_IDX);
    if (weightDtype != ge::DT_UNDEFINED && weightDtype != predDtype) {
        std::string dtypeMsg = Ops::Base::ToString(predDtype) + " and " + Ops::Base::ToString(weightDtype);
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context->GetNodeName(), "pred and weight", dtypeMsg.c_str(),
                                               "pred and weight should have the same dtype");
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(OUTPUT_GRAD_IDX, predDtype);
    OP_LOGD(context, "InferDataType4SoftmaxFocalLossGrad End.");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SoftmaxFocalLossGrad)
    .InferShape(InferShape4SoftmaxFocalLossGrad)
    .InferDataType(InferDataType4SoftmaxFocalLossGrad);
} // namespace ops
