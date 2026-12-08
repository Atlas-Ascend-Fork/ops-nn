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
 * \file mse_loss_infershape.cpp
 * \brief
 */

#include "graph/utils/type_utils.h"
#include "runtime/infer_shape_context.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/shape_util.h"
#include "util/math_util.h"
#include "error_util.h"

using namespace ge;
namespace ops {
static ge::graphStatus InferShapeTwoInOneOutWithReduction(gert::InferShapeContext* context)
{
    auto input_x_shape = context->GetInputShape(0);
    OP_CHECK_IF(input_x_shape == nullptr,
                ReportTilingExecutionFailure((context->GetNodeName() != nullptr ? context->GetNodeName() : "MseLoss"),
                                             "predict is nullptr"),
                return ge::GRAPH_FAILED);
    auto input_y_shape = context->GetInputShape(1);
    OP_CHECK_IF(input_y_shape == nullptr,
                ReportTilingExecutionFailure((context->GetNodeName() != nullptr ? context->GetNodeName() : "MseLoss"),
                                             "label is nullptr"),
                return ge::GRAPH_FAILED);

    auto out_shape = context->GetOutputShape(0);
    OP_CHECK_IF(out_shape == nullptr,
                ReportTilingExecutionFailure((context->GetNodeName() != nullptr ? context->GetNodeName() : "MseLoss"),
                                             "y is nullptr"),
                return ge::GRAPH_FAILED);
    auto attrs = context->GetAttrs();
    OP_CHECK_IF(attrs == nullptr,
                ReportTilingExecutionFailure((context->GetNodeName() != nullptr ? context->GetNodeName() : "MseLoss"),
                                             "attrs is nullptr"),
                return ge::GRAPH_FAILED);

    const char* reduction = attrs->GetAttrPointer<char>(0);
    OP_CHECK_IF(reduction == nullptr,
                ReportTilingExecutionFailure((context->GetNodeName() != nullptr ? context->GetNodeName() : "MseLoss"),
                                             "reduction is nullptr"),
                return ge::GRAPH_FAILED);
    if (strcmp(reduction, "none") == 0) {
        auto in_shape = context->GetInputShape(0);
        OP_CHECK_IF(in_shape == nullptr,
                    ReportTilingExecutionFailure(
                        (context->GetNodeName() != nullptr ? context->GetNodeName() : "MseLoss"), "predict is nullptr"),
                    return ge::GRAPH_FAILED);
        *out_shape = *in_shape;
    } else {
        // if reduction == "mean" or reduction == "sum" , output a scalar
        out_shape->SetDimNum(0);
    }

    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MseLoss).InferShape(InferShapeTwoInOneOutWithReduction);

} // namespace ops
