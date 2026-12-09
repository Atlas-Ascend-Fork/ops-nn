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
 * \file instance_norm_grad_infershape.cpp
 * \brief InferShape/InferDataType for InstanceNormGrad. pd_x copies x, pd_gamma/pd_beta copy gamma.
 *        Host 门独立拒绝静态可判的非法输入; 含 -1 动态维/-2 未知秩的部分透传给 tiling 运行时校验。
 */
#include <string>
#include <utility>
#include "log/log.h"
#include "error_util.h"
#include "register/op_impl_registry.h"
#include "util/shape_util.h"
#include "graph/utils/type_utils.h"

using namespace ge;
namespace ops {
static constexpr size_t INSTANCENORMGRAD_IDX_IN_DY = 0;
static constexpr size_t INSTANCENORMGRAD_IDX_IN_X = 1;
static constexpr size_t INSTANCENORMGRAD_IDX_IN_VARIANCE = 2;
static constexpr size_t INSTANCENORMGRAD_IDX_IN_MEAN = 3;
static constexpr size_t INSTANCENORMGRAD_IDX_IN_GAMMA = 4;
static constexpr size_t INSTANCENORMGRAD_IDX_OUT_PDX = 0;
static constexpr size_t INSTANCENORMGRAD_IDX_OUT_PDGAMMA = 1;
static constexpr size_t INSTANCENORMGRAD_IDX_OUT_PDBETA = 2;
static constexpr size_t ING_MIN_DIM_NUM = 2;
static constexpr size_t ING_MAX_DIM_NUM = 8; // FORMAT_ND 秩上限

// 全静态 shape: 非未知秩且所有维均为具体值。
static bool IngIsStaticShape(const gert::Shape& shape)
{
    if (Ops::Base::IsUnknownRank(shape)) {
        return false;
    }
    for (size_t i = 0; i < shape.GetDimNum(); i++) {
        if (shape.GetDim(i) < 0) {
            return false;
        }
    }
    return true;
}

static int64_t IngShapeSize(const gert::Shape& shape)
{
    int64_t size = 1;
    for (size_t i = 0; i < shape.GetDimNum(); i++) {
        size *= shape.GetDim(i);
    }
    return size;
}

// 校验具体秩落在 [2, 8]: README 要求 dy 至少 2 维, FORMAT_ND 秩上限为 8。未知秩留给运行时。
static ge::graphStatus IngCheckRank(gert::InferShapeContext* context, const gert::Shape& shape, const char* name)
{
    if (Ops::Base::IsUnknownRank(shape)) {
        return ge::GRAPH_SUCCESS;
    }
    const size_t dimNum = shape.GetDimNum();
    OP_CHECK_IF((dimNum < ING_MIN_DIM_NUM || dimNum > ING_MAX_DIM_NUM),
                OP_LOGE_FOR_INVALID_SHAPEDIM(
                    context->GetNodeName(), name, std::to_string(dimNum).c_str(),
                    ("between " + std::to_string(ING_MIN_DIM_NUM) + " and " + std::to_string(ING_MAX_DIM_NUM)).c_str()),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// dy 与 x 必须同形: 秩不等必拒; 维值只在两侧均具体时比较, -1 动态维留给 tiling。
static ge::graphStatus IngCheckDyXShapeEqual(gert::InferShapeContext* context, const gert::Shape& dyShape,
                                             const gert::Shape& xShape)
{
    OP_CHECK_IF((dyShape.GetDimNum() != xShape.GetDimNum()),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), "dy and x",
                    (Ops::Base::ToString(dyShape) + " and " + Ops::Base::ToString(xShape)).c_str(),
                    "The shapes of dy and x must be the same"),
                return ge::GRAPH_FAILED);
    for (size_t i = 0; i < dyShape.GetDimNum(); i++) {
        const int64_t dyDim = dyShape.GetDim(i);
        const int64_t xDim = xShape.GetDim(i);
        OP_CHECK_IF((dyDim >= 0 && xDim >= 0 && dyDim != xDim),
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        context->GetNodeName(), "dy and x",
                        (Ops::Base::ToString(dyShape) + " and " + Ops::Base::ToString(xShape)).c_str(),
                        "The shapes of dy and x must be the same"),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InstanceNormGradInferShape(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InstanceNormGradInferShape");

    const gert::Shape* dy_shape = context->GetInputShape(INSTANCENORMGRAD_IDX_IN_DY);
    OP_CHECK_NULL_WITH_CONTEXT(context, dy_shape);
    const gert::Shape* x_shape = context->GetInputShape(INSTANCENORMGRAD_IDX_IN_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);
    const gert::Shape* gamma_shape = context->GetInputShape(INSTANCENORMGRAD_IDX_IN_GAMMA);
    OP_CHECK_NULL_WITH_CONTEXT(context, gamma_shape);

    gert::Shape* pdx_shape = context->GetOutputShape(INSTANCENORMGRAD_IDX_OUT_PDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, pdx_shape);
    gert::Shape* pdgamma_shape = context->GetOutputShape(INSTANCENORMGRAD_IDX_OUT_PDGAMMA);
    OP_CHECK_NULL_WITH_CONTEXT(context, pdgamma_shape);
    gert::Shape* pdbeta_shape = context->GetOutputShape(INSTANCENORMGRAD_IDX_OUT_PDBETA);
    OP_CHECK_NULL_WITH_CONTEXT(context, pdbeta_shape);

    OP_CHECK_IF(IngCheckRank(context, *dy_shape, "dy") != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "dy rank check failed."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(IngCheckRank(context, *x_shape, "x") != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "x rank check failed."), return ge::GRAPH_FAILED);

    // 任一侧未知秩时形状契约无法静态判定, 原样透传, 由 tiling 在运行时校验。
    if (!Ops::Base::IsUnknownRank(*dy_shape) && !Ops::Base::IsUnknownRank(*x_shape)) {
        OP_CHECK_IF(IngCheckDyXShapeEqual(context, *dy_shape, *x_shape) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "dy/x shape check failed."),
                    return ge::GRAPH_FAILED);

        // 元素数契约只在 dy 全静态(N/C 具体)时可判: gamma 元素数 == C, variance/mean 元素数 == N*C。
        if (IngIsStaticShape(*dy_shape)) {
            const int64_t n = dy_shape->GetDim(0);
            const int64_t c = dy_shape->GetDim(dy_shape->GetDimNum() - 1);
            if (IngIsStaticShape(*gamma_shape)) {
                OP_CHECK_IF(
                    (IngShapeSize(*gamma_shape) != c),
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        context->GetNodeName(), "gamma", Ops::Base::ToString(*gamma_shape).c_str(),
                        ("The size of gamma must equal the C axis (last dim of dy), where C = " + std::to_string(c))
                            .c_str()),
                    return ge::GRAPH_FAILED);
            }
            const gert::Shape* var_shape = context->GetInputShape(INSTANCENORMGRAD_IDX_IN_VARIANCE);
            const gert::Shape* mean_shape = context->GetInputShape(INSTANCENORMGRAD_IDX_IN_MEAN);
            OP_CHECK_NULL_WITH_CONTEXT(context, var_shape);
            OP_CHECK_NULL_WITH_CONTEXT(context, mean_shape);
            if (IngIsStaticShape(*var_shape) && IngIsStaticShape(*mean_shape)) {
                OP_CHECK_IF(
                    (IngShapeSize(*var_shape) != n * c || IngShapeSize(*mean_shape) != n * c),
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        context->GetNodeName(), "variance/mean", Ops::Base::ToString(*var_shape).c_str(),
                        ("The size of variance and mean must equal N*C, where N*C = " + std::to_string(n * c)).c_str()),
                    return ge::GRAPH_FAILED);
                OP_CHECK_IF((*var_shape != *mean_shape),
                            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                                context->GetNodeName(), "variance and mean",
                                (Ops::Base::ToString(*var_shape) + " and " + Ops::Base::ToString(*mean_shape)).c_str(),
                                "The shapes of variance and mean must be the same"),
                            return ge::GRAPH_FAILED);
            }
        }
    }

    *pdx_shape = *x_shape;
    *pdgamma_shape = *gamma_shape;
    *pdbeta_shape = *gamma_shape;

    OP_LOGD(context->GetNodeName(), "End to do InstanceNormGradInferShape");
    return ge::GRAPH_SUCCESS;
}

static graphStatus InstanceNormGradInferDtype(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "InstanceNormGradInferDtype enter");
    const ge::DataType dyDtype = context->GetInputDataType(INSTANCENORMGRAD_IDX_IN_DY);
    // 契约: 所有输入输出 dtype 一致, 仅限 fp16/fp32(dtype 编译期即可静态判定, 无动态豁免)。
    OP_CHECK_IF((dyDtype != ge::DT_FLOAT && dyDtype != ge::DT_FLOAT16),
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "dy",
                                          ge::TypeUtils::DataTypeToSerialString(dyDtype).c_str(), "float32 or float16"),
                return ge::GRAPH_FAILED);
    const std::pair<size_t, const char*> inputs[] = {{INSTANCENORMGRAD_IDX_IN_X, "x"},
                                                     {INSTANCENORMGRAD_IDX_IN_VARIANCE, "variance"},
                                                     {INSTANCENORMGRAD_IDX_IN_MEAN, "mean"},
                                                     {INSTANCENORMGRAD_IDX_IN_GAMMA, "gamma"}};
    for (const auto& [idx, name] : inputs) {
        OP_CHECK_IF((context->GetInputDataType(idx) != dyDtype),
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        context->GetNodeName(), name,
                        (ge::TypeUtils::DataTypeToSerialString(context->GetInputDataType(idx)) + " and " +
                         ge::TypeUtils::DataTypeToSerialString(dyDtype))
                            .c_str(),
                        "The dtypes of all inputs and outputs must be the same"),
                    return ge::GRAPH_FAILED);
    }
    context->SetOutputDataType(INSTANCENORMGRAD_IDX_OUT_PDX, dyDtype);
    context->SetOutputDataType(INSTANCENORMGRAD_IDX_OUT_PDGAMMA, dyDtype);
    context->SetOutputDataType(INSTANCENORMGRAD_IDX_OUT_PDBETA, dyDtype);
    OP_LOGD(context, "InstanceNormGradInferDtype end");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(InstanceNormGrad).InferShape(InstanceNormGradInferShape).InferDataType(InstanceNormGradInferDtype);
} // namespace ops
