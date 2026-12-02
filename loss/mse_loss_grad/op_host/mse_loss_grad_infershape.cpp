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
 * \file mse_loss_grad_infer.cc
 * \brief mse_loss_grad_infer
 */

#include "register/op_impl_registry.h"
#include "infershape_broadcast_util.h"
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
using namespace Ops::Base;

namespace ops {

ge::graphStatus Infershape4MseLossGrad(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ReportInfershapeFailure("MseLossGrad", "infershape context is nullptr");
    }
    const size_t inputCount = 3;
    static const char* inputNames[3] = {"predict", "label", "dout"};
    std::vector<const gert::Shape*> to_broadcast_shapes(inputCount);
    for (size_t i = 0; i < inputCount; i++) {
        auto in_shape = context->GetInputShape(i);
        OP_CHECK_IF(in_shape == nullptr,
                    OP_LOGE_WITH_INVALID_INPUT(
                        (context->GetNodeName() != nullptr ? context->GetNodeName() : "MseLossGrad"), inputNames[i]),
                    return ge::GRAPH_FAILED);
        to_broadcast_shapes[i] = in_shape;
    }
    auto out_shape = context->GetOutputShape(0);
    OP_CHECK_IF(
        out_shape == nullptr,
        OP_LOGE_WITH_INVALID_INPUT((context->GetNodeName() != nullptr ? context->GetNodeName() : "MseLossGrad"), "y"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(!BroadcastShape(to_broadcast_shapes, out_shape),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "predict, label and dout",
                                                       ToString(to_broadcast_shapes).c_str(),
                                                       "shapes of predict, label and dout must be broadcastable"),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType4MseLossGrad(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ReportInfershapeFailure("MseLossGrad", "infer dtype context is nullptr");
    }
    OP_LOGD(context->GetNodeName(), "InferDataType4MseLossGrad enter");
    auto input_x_dtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, input_x_dtype);
    OP_LOGD(context->GetNodeName(), "InferDataType4MseLossGrad end");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MseLossGrad).InferShape(Infershape4MseLossGrad).InferDataType(InferDataType4MseLossGrad);
} // namespace ops
