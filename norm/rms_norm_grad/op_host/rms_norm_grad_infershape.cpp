/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rms_norm_grad_infershape.cpp
 * \brief
 */

#include "op_common/log/log.h"
#include "register/op_impl_registry.h"
#include "util/shape_util.h"

using namespace ge;
using namespace Ops::Base;

namespace ops {
static constexpr size_t MAX_DIM_NUM = 8;

// InferShape阶段框架契约类失败(输出shape容器为空)统一上报EZ1014, 不再生成EZ9999内部码
static void ReportInferShapeStageError(const char* opName, const std::string& reason)
{
    const std::vector<const char*> msgKey = {"opName", "reason"};
    const std::vector<const char*> msgValue = {opName != nullptr ? opName : "RmsNormGrad", reason.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1014", msgKey, msgValue);
}

static bool AllStaticDims(const gert::Shape& shape)
{
    for (size_t i = 0; i < shape.GetDimNum(); i++) {
        if (shape.GetDim(i) < 0) {
            return false;
        }
    }
    return true;
}

// 连乘带溢出检测：int64 溢出（UB）可被恶意 shape 构造回绕绕过一致性门
static bool MulOverflow(int64_t lhs, int64_t rhs, int64_t* result) { return __builtin_mul_overflow(lhs, rhs, result); }

static bool ShapeNumel(const gert::Shape& shape, int64_t& numel)
{
    numel = 1;
    for (size_t i = 0; i < shape.GetDimNum(); i++) {
        if (MulOverflow(numel, shape.GetDim(i), &numel)) {
            return false;
        }
    }
    return true;
}

static ge::graphStatus CheckRmsNormGradInputShapes(const gert::InferShapeContext* context, const gert::Shape* x_shape,
                                                   const gert::Shape* gamma_shape, const gert::Shape* dy_shape,
                                                   const gert::Shape* rstd_shape)
{
    OP_CHECK_IF(
        x_shape == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "x",
                                                 "the input shape of required input x is missing in the infer-shape "
                                                 "context; check that the graph node provides all required inputs"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(gamma_shape == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    context->GetNodeName(), "gamma",
                    "the input shape of required input gamma is missing in the infer-shape context; check that the "
                    "graph node provides all required inputs"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(dy_shape == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    context->GetNodeName(), "dy",
                    "the input shape of required input dy is missing in the infer-shape context; check that the graph "
                    "node provides all required inputs"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(rstd_shape == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    context->GetNodeName(), "rstd",
                    "the input shape of required input rstd is missing in the infer-shape context; check that the "
                    "graph node provides all required inputs"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckRmsNormGradRank(const gert::InferShapeContext* context, const gert::Shape* x_shape,
                                            const gert::Shape* gamma_shape)
{
    size_t xDimNum = x_shape->GetDimNum();
    size_t gammaDimNum = gamma_shape->GetDimNum();
    OP_CHECK_IF(xDimNum < 1 || xDimNum > MAX_DIM_NUM,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x", std::to_string(xDimNum).c_str(),
                                                         "in the range of [1, 8]"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(gammaDimNum < 1 || gammaDimNum > MAX_DIM_NUM,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "gamma",
                                                         std::to_string(gammaDimNum).c_str(), "in the range of [1, 8]"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(gammaDimNum > xDimNum,
                OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                    context->GetNodeName(), "gamma and x",
                    (std::to_string(gammaDimNum) + " and " + std::to_string(xDimNum)).c_str(),
                    "The shape dim of input gamma must be less than or equal to that of input x"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckRmsNormGradDyShape(const gert::InferShapeContext* context, const gert::Shape* x_shape,
                                               const gert::Shape* gamma_shape, const gert::Shape* dy_shape)
{
    size_t xDimNum = x_shape->GetDimNum();
    size_t gammaDimNum = gamma_shape->GetDimNum();
    if (!IsUnknownRank(*dy_shape)) {
        OP_CHECK_IF(dy_shape->GetDimNum() != xDimNum,
                    OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                        context->GetNodeName(), "dy and x",
                        (std::to_string(dy_shape->GetDimNum()) + " and " + std::to_string(xDimNum)).c_str(),
                        "The shape dims of input dy and input x must be the same"),
                    return ge::GRAPH_FAILED);
        size_t rowRank = xDimNum - gammaDimNum;
        for (size_t i = 0; i < xDimNum; i++) {
            int64_t dyDim = dy_shape->GetDim(i);
            int64_t xDim = x_shape->GetDim(i);
            OP_CHECK_IF(
                dyDim >= 0 && xDim >= 0 && dyDim != xDim,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), "dy and x",
                    ("dim " + std::to_string(i) + ": " + std::to_string(dyDim) + " vs " + std::to_string(xDim)).c_str(),
                    "The shapes of input dy and input x must be the same"),
                return ge::GRAPH_FAILED);
            if (i >= rowRank) {
                int64_t gammaDim = gamma_shape->GetDim(i - rowRank);
                OP_CHECK_IF(
                    gammaDim >= 0 && xDim >= 0 && gammaDim != xDim,
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        context->GetNodeName(), "gamma and x",
                        ("dim " + std::to_string(i) + ": " + std::to_string(gammaDim) + " vs " + std::to_string(xDim))
                            .c_str(),
                        "The shape of input gamma must match the last dims of input x"),
                    return ge::GRAPH_FAILED);
            }
        }
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckRmsNormGradRstdDims(const gert::InferShapeContext* context, const gert::Shape* x_shape,
                                                const gert::Shape* rstd_shape, size_t rowRank, int64_t rowNumel)
{
    size_t rstdDimNum = rstd_shape->GetDimNum();
    // rstd 维数超过 8 须显式拒绝（与 tiling CheckInputDim 同口径）
    OP_CHECK_IF(rstdDimNum > MAX_DIM_NUM,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "rstd",
                                                         std::to_string(rstdDimNum).c_str(), "in the range of [1, 8]"),
                return ge::GRAPH_FAILED);
    int64_t rstdNumel = 0;
    bool rstdOk = ShapeNumel(*rstd_shape, rstdNumel);
    OP_CHECK_IF(!rstdOk,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "rstd", "numel overflow",
                                                       "The element count of input rstd overflows int64"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        rstdNumel != rowNumel,
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "rstd",
                                               (std::to_string(rstdNumel) + " vs " + std::to_string(rowNumel)).c_str(),
                                               "The element count of input rstd must equal the row count of input x"),
        return ge::GRAPH_FAILED);
    // 逐维增强检查（仅 rstd rank ≥ rowRank 时）：前缀须与 x 逐维相等，剩余维必须为 1
    if (rstdDimNum >= rowRank) {
        for (size_t i = 0; i < rstdDimNum; i++) {
            int64_t rstdDim = rstd_shape->GetDim(i);
            int64_t expected = (i < rowRank) ? x_shape->GetDim(i) : 1;
            OP_CHECK_IF(rstdDim != expected,
                        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                            context->GetNodeName(), "rstd",
                            ("dim " + std::to_string(i) + ": " + std::to_string(rstdDim) + " vs expected " +
                             std::to_string(expected))
                                .c_str(),
                            "The shape of input rstd must match the non-normalized prefix of input x, "
                            "with optional trailing dims equal to 1"),
                        return ge::GRAPH_FAILED);
        }
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckRmsNormGradRstdShape(const gert::InferShapeContext* context, const gert::Shape* x_shape,
                                                 const gert::Shape* gamma_shape, const gert::Shape* rstd_shape)
{
    size_t xDimNum = x_shape->GetDimNum();
    size_t gammaDimNum = gamma_shape->GetDimNum();
    // rstd 校验仅依赖 rstd 与 x 前缀维的 rank/静态性，不要求 x 全部维静态。
    if (!IsUnknownRank(*rstd_shape) && !IsUnknownRank(*x_shape)) {
        size_t rowRank = xDimNum - gammaDimNum;
        // 仅要求 x 前缀维静态即可计算行数；溢出须显式拒绝（与旧版一致），动态维跳过。
        bool prefixDynamic = false;
        int64_t rowNumel = 1;
        for (size_t i = 0; i < rowRank; i++) {
            int64_t xDim = x_shape->GetDim(i);
            if (xDim < 0) {
                prefixDynamic = true;
                break;
            }
            if (MulOverflow(rowNumel, xDim, &rowNumel)) {
                OP_CHECK_IF(true,
                            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                                context->GetNodeName(), "x", "numel overflow",
                                "The product of the non-normalized prefix dims of input x overflows int64"),
                            return ge::GRAPH_FAILED);
            }
        }
        if (!prefixDynamic && AllStaticDims(*rstd_shape)) {
            return CheckRmsNormGradRstdDims(context, x_shape, rstd_shape, rowRank, rowNumel);
        }
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShape4RmsNormGrad(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin to do InferShape4RmsNormGrad.");
    const gert::Shape* dy_shape = context->GetInputShape(0);
    const gert::Shape* x_shape = context->GetInputShape(1);
    const gert::Shape* rstd_shape = context->GetInputShape(2);
    const gert::Shape* gamma_shape = context->GetInputShape(3);
    if (CheckRmsNormGradInputShapes(context, x_shape, gamma_shape, dy_shape, rstd_shape) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // get output shapes
    gert::Shape* dx_shape = context->GetOutputShape(0);
    gert::Shape* dgamma_shape = context->GetOutputShape(1);
    OP_CHECK_IF(dx_shape == nullptr,
                ReportInferShapeStageError(context->GetNodeName(),
                                           "the output shape container of dx (output index 0) is missing in the "
                                           "infer-shape context; check the InferShapeContext construction"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(dgamma_shape == nullptr,
                ReportInferShapeStageError(context->GetNodeName(),
                                           "the output shape container of dgamma (output index 1) is missing in the "
                                           "infer-shape context; check the InferShapeContext construction"),
                return ge::GRAPH_FAILED);

    // Host 门独立校验，与 tiling CheckInputDim 同口径；动态 shape（-1/-2）跳过数值比较。
    // 按各约束实际依赖的输入分别判 rank，避免任一输入 rank 未知导致全部校验连带跳过。
    if (!IsUnknownRank(*x_shape) && !IsUnknownRank(*gamma_shape)) {
        if (CheckRmsNormGradRank(context, x_shape, gamma_shape) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        if (CheckRmsNormGradDyShape(context, x_shape, gamma_shape, dy_shape) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        if (CheckRmsNormGradRstdShape(context, x_shape, gamma_shape, rstd_shape) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    *dx_shape = *x_shape;
    *dgamma_shape = *gamma_shape;

    OP_LOGD(context, "End to do InferShape4RmsNormGrad.");
    return ge::GRAPH_SUCCESS;
}

static bool IsSupportedDtype(ge::DataType dtype)
{
    return dtype == ge::DataType::DT_FLOAT16 || dtype == ge::DataType::DT_BF16 || dtype == ge::DataType::DT_FLOAT;
}

static graphStatus InferDataType4RmsNormGrad(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Begin to do InferDataType4RmsNormGrad");
    // Host 门独立校验，与 tiling dtype 检查同口径
    auto dyDtype = context->GetInputDataType(0);
    auto xDtype = context->GetInputDataType(1);
    auto rstdDtype = context->GetInputDataType(2);
    auto gammaDtype = context->GetInputDataType(3);
    OP_CHECK_IF(
        !IsSupportedDtype(dyDtype),
        OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "dy", std::to_string(static_cast<int64_t>(dyDtype)).c_str(),
                                  "FLOAT, FLOAT16 or BFLOAT16"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(xDtype != dyDtype,
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "x",
                                          std::to_string(static_cast<int64_t>(xDtype)).c_str(), "the same as input dy"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(gammaDtype != dyDtype && gammaDtype != ge::DataType::DT_FLOAT,
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "gamma",
                                          std::to_string(static_cast<int64_t>(gammaDtype)).c_str(),
                                          "FLOAT or the same as input dy"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(rstdDtype != ge::DataType::DT_FLOAT,
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "rstd",
                                          std::to_string(static_cast<int64_t>(rstdDtype)).c_str(), "FLOAT"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context->SetOutputDataType(0, dyDtype) != ge::GRAPH_SUCCESS,
                ReportInferShapeStageError(context->GetNodeName(),
                                           "InferDataType: failed to set output dtype of dx (output index 0)"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context->SetOutputDataType(1, ge::DataType::DT_FLOAT) != ge::GRAPH_SUCCESS,
                ReportInferShapeStageError(context->GetNodeName(),
                                           "InferDataType: failed to set output dtype of dgamma (output index 1)"),
                return ge::GRAPH_FAILED);
    OP_LOGD(context, "End to do InferDataType4RmsNormGrad");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(RmsNormGrad).InferShape(InferShape4RmsNormGrad).InferDataType(InferDataType4RmsNormGrad);
} // namespace ops
