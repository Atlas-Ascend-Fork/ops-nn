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
 * \file softmax_cross_entropy_loss_infershape.cpp
 * \brief SoftmaxCrossEntropyLoss算子的shape推理和数据类型推理实现
 */
#include "register/op_impl_registry.h"
#include "log/log.h"
#include <cstring>
#include <string>

using namespace ge;

namespace ops {

// 常量索引定义
static constexpr size_t IDX_SCORES = 0;
static constexpr size_t IDX_LABELS = 1;
static constexpr size_t IDX_WEIGHTS = 2;
static constexpr size_t IDX_LOSS = 0;
static constexpr size_t IDX_LOG_PROP = 1;
static constexpr size_t ATTR_IGNORE_INDEX_IDX = 0;
static constexpr size_t ATTR_REDUCTION_IDX = 1;
static constexpr int64_t LOSS_SCALAR_SHAPE = 1;
static constexpr int64_t UNKNOWN_DIM = -1;
static constexpr int64_t UNKNOWN_RANK_DIM = -2;

/*!
 * \brief 推理SoftmaxCrossEntropyLoss算子的输出shape
 *
 * scores: (D0, ..., Dk-2, C)，最后一维为类别维C，其余维度展平为样本维N = D0*...*Dk-2
 * labels: (D0, ..., Dk-2)（与scores去掉类别维后的形状一致）
 * weights: 可选 (C)
 * loss: reduction="none"时同labels形状，否则为1元素标量(1,)
 * log_prop: 同scores形状
 * scores或labels为未知秩(-2)时，loss与log_prop均推导为未知秩，具体shape关系由Tiling侧校验兜底
 */
static ge::graphStatus InferShapeSoftmaxCrossEntropyLoss(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeSoftmaxCrossEntropyLoss");

    const gert::Shape* scoresShapePtr = context->GetInputShape(IDX_SCORES);
    OP_CHECK_NULL_WITH_CONTEXT(context, scoresShapePtr);
    const gert::Shape* labelsShapePtr = context->GetInputShape(IDX_LABELS);
    OP_CHECK_NULL_WITH_CONTEXT(context, labelsShapePtr);

    gert::Shape* lossShape = context->GetOutputShape(IDX_LOSS);
    OP_CHECK_NULL_WITH_CONTEXT(context, lossShape);
    gert::Shape* logProbShape = context->GetOutputShape(IDX_LOG_PROP);
    OP_CHECK_NULL_WITH_CONTEXT(context, logProbShape);

    const auto& scoresShape = *scoresShapePtr;
    const auto& labelsShape = *labelsShapePtr;

    // 未知秩场景：输出均设为未知秩
    if (scoresShape.GetDimNum() != 0 && scoresShape.GetDim(0) == UNKNOWN_RANK_DIM) {
        lossShape->SetDimNum(1);
        lossShape->SetDim(0, UNKNOWN_RANK_DIM);
        logProbShape->SetDimNum(1);
        logProbShape->SetDim(0, UNKNOWN_RANK_DIM);
        return GRAPH_SUCCESS;
    }
    // labels为未知秩时无法校验其与scores的秩关系，同样按未知秩输出，由Tiling侧校验兜底
    if (labelsShape.GetDimNum() != 0 && labelsShape.GetDim(0) == UNKNOWN_RANK_DIM) {
        lossShape->SetDimNum(1);
        lossShape->SetDim(0, UNKNOWN_RANK_DIM);
        logProbShape->SetDimNum(1);
        logProbShape->SetDim(0, UNKNOWN_RANK_DIM);
        return GRAPH_SUCCESS;
    }

    // scores至少1维（最后一维为类别维C）
    OP_CHECK_IF(scoresShape.GetDimNum() == 0, OP_LOGE(context->GetNodeName(), "scores rank must be >= 1, got 0"),
                return ge::GRAPH_FAILED);

    // labels秩 = scores秩 - 1，且逐维一致
    OP_CHECK_IF(labelsShape.GetDimNum() + 1 != scoresShape.GetDimNum(),
                OP_LOGE(context->GetNodeName(), "labels rank %zu must equal scores rank minus 1 (%zu)",
                        labelsShape.GetDimNum(), scoresShape.GetDimNum() - 1),
                return ge::GRAPH_FAILED);
    for (size_t i = 0; i < labelsShape.GetDimNum(); i++) {
        OP_CHECK_IF(labelsShape.GetDim(i) != UNKNOWN_DIM && scoresShape.GetDim(i) != UNKNOWN_DIM &&
                        labelsShape.GetDim(i) != scoresShape.GetDim(i),
                    OP_LOGE(context->GetNodeName(), "labels dim %zu (%ld) must equal scores dim %zu (%ld)", i,
                            labelsShape.GetDim(i), i, scoresShape.GetDim(i)),
                    return ge::GRAPH_FAILED);
    }

    // 可选输入weights：形状必须为[C]
    const gert::Shape* weightsShapePtr = context->GetOptionalInputShape(IDX_WEIGHTS);
    if (weightsShapePtr != nullptr) {
        const auto& weightsShape = *weightsShapePtr;
        if (weightsShape.GetDimNum() != 0 && weightsShape.GetDim(0) != UNKNOWN_RANK_DIM) {
            OP_CHECK_IF(weightsShape.GetDimNum() != 1,
                        OP_LOGE(context->GetNodeName(), "weights rank %zu must be 1", weightsShape.GetDimNum()),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(weightsShape.GetDim(0) != UNKNOWN_DIM &&
                            scoresShape.GetDim(scoresShape.GetDimNum() - 1) != UNKNOWN_DIM &&
                            weightsShape.GetDim(0) != scoresShape.GetDim(scoresShape.GetDimNum() - 1),
                        OP_LOGE(context->GetNodeName(), "weights size (%ld) must equal class dim of scores (%ld)",
                                weightsShape.GetDim(0), scoresShape.GetDim(scoresShape.GetDimNum() - 1)),
                        return ge::GRAPH_FAILED);
        }
    }

    // log_prop与scores同形
    *logProbShape = scoresShape;

    // loss形状由reduction属性决定：none -> labels形状，否则1元素标量
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const char* reduction = attrs->GetAttrPointer<char>(ATTR_REDUCTION_IDX);
    if (reduction != nullptr && strcmp(reduction, "none") == 0) {
        *lossShape = labelsShape;
    } else {
        lossShape->SetDimNum(1);
        lossShape->SetDim(0, LOSS_SCALAR_SHAPE);
    }

    OP_LOGD(context->GetNodeName(), "End to do InferShapeSoftmaxCrossEntropyLoss");
    return GRAPH_SUCCESS;
}

/*!
 * \brief 推理SoftmaxCrossEntropyLoss算子的输出数据类型：loss/log_prop均与scores一致
 */
static ge::graphStatus InferDataTypeSoftmaxCrossEntropyLoss(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeSoftmaxCrossEntropyLoss");

    ge::DataType scoresDtype = context->GetInputDataType(IDX_SCORES);
    context->SetOutputDataType(IDX_LOSS, scoresDtype);
    context->SetOutputDataType(IDX_LOG_PROP, scoresDtype);

    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeSoftmaxCrossEntropyLoss");
    return GRAPH_SUCCESS;
}

// infershape注册入口
IMPL_OP_INFERSHAPE(SoftmaxCrossEntropyLoss)
    .InferShape(InferShapeSoftmaxCrossEntropyLoss)
    .InferDataType(InferDataTypeSoftmaxCrossEntropyLoss);
} // namespace ops
