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
 * \file group_norm_silu_quant_infershape.cpp
 * \brief GroupNormSiluQuant graph infershape / inferdatatype.
 *   yOut  : same shape as x, dtype INT8 (quantized output).
 *   meanOut / rstdOut : shape (N, num_groups), dtype same as x.
 *   Host 门独立拒绝静态可判的非法输入(秩、num_groups、gamma/beta 形状);
 *   -1 动态维/-2 未知秩的部分透传给 tiling 运行时校验。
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
static constexpr size_t GNSQ_IDX_IN_X = 0;
static constexpr size_t GNSQ_IDX_IN_GAMMA = 1;
static constexpr size_t GNSQ_IDX_IN_BETA = 2;
static constexpr size_t GNSQ_IDX_IN_QUANT_SCALE = 3;
static constexpr size_t GNSQ_IDX_OUT_Y = 0;
static constexpr size_t GNSQ_IDX_OUT_MEAN = 1;
static constexpr size_t GNSQ_IDX_OUT_RSTD = 2;
static constexpr size_t GNSQ_NUMGROUPS_IDX = 0;
static constexpr size_t GNSQ_N_IDX = 0;
static constexpr size_t GNSQ_C_IDX = 1;
static constexpr size_t GNSQ_X_MIN_DIM = 2;
static constexpr size_t GNSQ_X_MAX_DIM = 8; // FORMAT_ND 秩上限

// 校验可选 1-D 参数(gamma/beta)的形状契约。C 或参数维为 -1 时跳过数值比较。
static ge::graphStatus GnsqCheck1DParam(gert::InferShapeContext* context, size_t idx, bool optional, const char* name,
                                        int64_t channel, bool allowOne)
{
    const gert::Shape* shape = optional ? context->GetOptionalInputShape(idx) : context->GetInputShape(idx);
    if (shape == nullptr) {
        // 可选输入缺省为合法
        return ge::GRAPH_SUCCESS;
    }
    if (Ops::Base::IsUnknownRank(*shape)) {
        return ge::GRAPH_SUCCESS;
    }
    OP_CHECK_IF(
        (shape->GetDimNum() != 1),
        OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), name, std::to_string(shape->GetDimNum()).c_str(), "1"),
        return ge::GRAPH_FAILED);
    const int64_t size = shape->GetDim(0);
    if (size < 0 || channel < 0) {
        return ge::GRAPH_SUCCESS;
    }
    const bool sizeOk = allowOne ? (size == 1 || size == channel) : (size == channel);
    OP_CHECK_IF((!sizeOk),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    context->GetNodeName(), name, Ops::Base::ToString(*shape).c_str(),
                    ("The element count must be " + std::string(allowOne ? "1 (per-tensor) or " : "") +
                     "the channel C (dim[1] of x), got size = " + std::to_string(size) +
                     ", channel = " + std::to_string(channel))
                        .c_str()),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GroupNormSiluQuantInferShape(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin to do GroupNormSiluQuantInferShape");

    const gert::Shape* x_shape = context->GetInputShape(GNSQ_IDX_IN_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);

    gert::Shape* y_shape = context->GetOutputShape(GNSQ_IDX_OUT_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context, y_shape);
    gert::Shape* mean_shape = context->GetOutputShape(GNSQ_IDX_OUT_MEAN);
    OP_CHECK_NULL_WITH_CONTEXT(context, mean_shape);
    gert::Shape* rstd_shape = context->GetOutputShape(GNSQ_IDX_OUT_RSTD);
    OP_CHECK_NULL_WITH_CONTEXT(context, rstd_shape);

    // 动态 rank（-2 / UNKNOWN_RANK）：x 的秩未知时，N 也无从取——
    // 直接按 GetDim(0) 会取到 -2 这个标记值，把 mean/rstd 推成非法的 (-2, group)。
    // def 已声明 DynamicRankSupportFlag(true)，此处必须显式把三个输出都置为未知秩。
    if (Ops::Base::IsUnknownRank(*x_shape)) {
        Ops::Base::SetUnknownRank(*y_shape);
        Ops::Base::SetUnknownRank(*mean_shape);
        Ops::Base::SetUnknownRank(*rstd_shape);
        OP_LOGD(context, "x is unknown rank, set all outputs to unknown rank");
        return ge::GRAPH_SUCCESS;
    }

    // x 秩必须落在 [2, 8]: 契约要求 2~8 维, FORMAT_ND 秩上限为 8。
    const size_t xDimNum = x_shape->GetDimNum();
    OP_CHECK_IF((xDimNum < GNSQ_X_MIN_DIM || xDimNum > GNSQ_X_MAX_DIM),
                OP_LOGE_FOR_INVALID_SHAPEDIM(
                    context->GetNodeName(), "x", std::to_string(xDimNum).c_str(),
                    ("between " + std::to_string(GNSQ_X_MIN_DIM) + " and " + std::to_string(GNSQ_X_MAX_DIM)).c_str()),
                return ge::GRAPH_FAILED);

    // num_groups 必须 > 0 且整除 C; C 为 -1 动态维时整除性留给 tiling。
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* num_groups = attrs->GetAttrPointer<int64_t>(GNSQ_NUMGROUPS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, num_groups);
    OP_CHECK_IF((*num_groups <= 0),
                OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "num_groups", std::to_string(*num_groups).c_str(),
                                          "greater than 0"),
                return ge::GRAPH_FAILED);
    const int64_t channel = x_shape->GetDim(GNSQ_C_IDX);
    OP_CHECK_IF((channel >= 0 && channel % *num_groups != 0),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context->GetNodeName(), "num_groups", std::to_string(*num_groups).c_str(),
                    ("channel(dim[1] of input x) must be integer multiples of num_groups, got channel = " +
                     std::to_string(channel) + ", num_groups = " + std::to_string(*num_groups))
                        .c_str()),
                return ge::GRAPH_FAILED);

    // gamma/beta(可选)的形状契约。
    OP_CHECK_IF(GnsqCheck1DParam(context, GNSQ_IDX_IN_GAMMA, true, "gamma", channel, false) != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "gamma shape check failed."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(GnsqCheck1DParam(context, GNSQ_IDX_IN_BETA, true, "beta", channel, false) != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "beta shape check failed."), return ge::GRAPH_FAILED);
    // quantScale 不在 Host 门校验形状：可选输入缺省时 GEIR 构图留给它的描述符是占位桩
    // （dtype 未定/shape 野值），真实校验由 aclnn 与 tiling 在具体张量上完成。

    // y 与 x 同形
    *y_shape = *x_shape;

    // mean/rstd = (N, num_groups)
    const int64_t n_dim = x_shape->GetDim(GNSQ_N_IDX);
    mean_shape->SetDimNum(0);
    mean_shape->AppendDim(n_dim);
    mean_shape->AppendDim(*num_groups);
    *rstd_shape = *mean_shape;

    OP_LOGD(context, "End to do GroupNormSiluQuantInferShape");
    return ge::GRAPH_SUCCESS;
}

static graphStatus GroupNormSiluQuantInferDataType(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Begin to do GroupNormSiluQuantInferDataType");
    auto xDtype = context->GetInputDataType(GNSQ_IDX_IN_X);
    // 契约: x/gamma/beta 同为 fp16/bf16, quantScale 为 fp32(dtype 编译期即可静态判定)。
    OP_CHECK_IF((xDtype != ge::DT_FLOAT16 && xDtype != ge::DT_BF16),
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "x",
                                          ge::TypeUtils::DataTypeToSerialString(xDtype).c_str(), "float16 or bfloat16"),
                return ge::GRAPH_FAILED);
    const std::pair<size_t, const char*> optionalParams[] = {{GNSQ_IDX_IN_GAMMA, "gamma"}, {GNSQ_IDX_IN_BETA, "beta"}};
    for (const auto& [idx, name] : optionalParams) {
        const ge::DataType paramDtype = context->GetOptionalInputDataType(idx);
        if (paramDtype == ge::DT_UNDEFINED || paramDtype == ge::DT_MAX) {
            continue;
        }
        OP_CHECK_IF((paramDtype != xDtype),
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context->GetNodeName(), name,
                                                           (ge::TypeUtils::DataTypeToSerialString(paramDtype) +
                                                            " and " + ge::TypeUtils::DataTypeToSerialString(xDtype))
                                                               .c_str(),
                                                           "The dtype of gamma/beta must be the same as x"),
                    return ge::GRAPH_FAILED);
    }
    const ge::DataType quantScaleDtype = context->GetOptionalInputDataType(GNSQ_IDX_IN_QUANT_SCALE);
    // quantScale 与 gamma/beta 同用 optional 接口: 图构建期 dtype 可能未定（可选输入缺省时
    // GEIR 构图留给它的描述符是占位桩），只在可判定且确实错误时拒绝，未定场景由 tiling/acll 门兜底。
    OP_CHECK_IF((quantScaleDtype != ge::DT_UNDEFINED && quantScaleDtype != ge::DT_FLOAT),
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "quantScale",
                                          ge::TypeUtils::DataTypeToSerialString(quantScaleDtype).c_str(), "float32"),
                return ge::GRAPH_FAILED);
    // yOut 恒为量化 INT8; meanOut/rstdOut 与 x 同 dtype(gamma/beta 已约束与 x 一致)。
    context->SetOutputDataType(GNSQ_IDX_OUT_Y, ge::DT_INT8);
    context->SetOutputDataType(GNSQ_IDX_OUT_MEAN, xDtype);
    context->SetOutputDataType(GNSQ_IDX_OUT_RSTD, xDtype);
    OP_LOGD(context, "End to do GroupNormSiluQuantInferDataType");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(GroupNormSiluQuant)
    .InferShape(GroupNormSiluQuantInferShape)
    .InferDataType(GroupNormSiluQuantInferDataType);
} // namespace ops
