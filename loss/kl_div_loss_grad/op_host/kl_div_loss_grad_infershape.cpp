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
 * \file elewise.cc
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

namespace {
// EZ1008 正式上报：入口 context 为空属于框架调用异常（Arglist: opName, reason）
ge::graphStatus ReportInfershapeFailure(const char* opName, const std::string& reason)
{
    const std::vector<const char*> keys = {"opName", "reason"};
    const std::vector<const char*> values = {opName, reason.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1008", keys, values);
    OP_LOGE_WITHOUT_REPORT(opName, "%s", reason.c_str());
    return ge::GRAPH_FAILED;
}
} // namespace

using namespace ge;
namespace ops {

ge::graphStatus CopyShapeInput2OutputWithForKlDivLossGrad(gert::InferShapeContext* context, int64_t input_idx,
                                                          int64_t output_idx)
{
    if (context == nullptr) {
        return ReportInfershapeFailure("KlDivLossGrad",
                                       "the infershape context is null; this is a framework invocation error, check "
                                       "that KlDivLossGrad is registered for infershape.");
    }
    auto in_shape = context->GetInputShape(input_idx);
    OP_CHECK_IF(in_shape == nullptr,
                OP_LOGE_WITH_INVALID_INPUT(
                    (context->GetNodeName() != nullptr ? context->GetNodeName() : "KlDivLossGrad"), "input"),
                return ge::GRAPH_FAILED);
    auto out_shape = context->GetOutputShape(output_idx);
    OP_CHECK_IF(
        out_shape == nullptr,
        OP_LOGE_WITH_INVALID_INPUT((context->GetNodeName() != nullptr ? context->GetNodeName() : "KlDivLossGrad"), "y"),
        return ge::GRAPH_FAILED);
    *out_shape = *in_shape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShape4InIdx1AndOutIdx0(gert::InferShapeContext* context)
{
    constexpr size_t input_index = 1;
    constexpr size_t output_index = 0;
    return CopyShapeInput2OutputWithForKlDivLossGrad(context, input_index, output_index);
}

graphStatus InferDtypeForKlDivLossGrad(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ReportInfershapeFailure("KlDivLossGrad",
                                       "the infer data type context is null; this is a framework invocation error, "
                                       "check that KlDivLossGrad is registered for infer data type.");
    }
    auto xDtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, xDtype);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(KlDivLossGrad).InferShape(InferShape4InIdx1AndOutIdx0).InferDataType(InferDtypeForKlDivLossGrad);
} // namespace ops
