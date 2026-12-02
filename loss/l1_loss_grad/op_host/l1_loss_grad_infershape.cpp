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
 * \file l1_loss_grad_infershape.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "op_common/op_host/infershape_broadcast_util.h"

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
constexpr size_t THREE_NUM_INPUT = 3;

static ge::graphStatus Infershape4BroadcastByThree(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ReportInfershapeFailure("L1LossGrad", "infershape context is nullptr");
    }
    static const char* inputNames[THREE_NUM_INPUT] = {"grads", "predict", "label"};
    std::vector<const gert::Shape*> broadcastShapes;
    for (size_t i = 0; i < THREE_NUM_INPUT; ++i) {
        auto inShape = context->GetInputShape(i);
        OP_CHECK_IF(inShape == nullptr,
                    OP_LOGE_WITH_INVALID_INPUT(
                        (context->GetNodeName() != nullptr ? context->GetNodeName() : "L1LossGrad"), inputNames[i]),
                    return ge::GRAPH_FAILED);
        broadcastShapes.push_back(inShape);
    }
    auto outShape = context->GetOutputShape(0);
    OP_CHECK_IF(
        outShape == nullptr,
        OP_LOGE_WITH_INVALID_INPUT((context->GetNodeName() != nullptr ? context->GetNodeName() : "L1LossGrad"), "y"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(!BroadcastShape(broadcastShapes, outShape),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "grads, predict and label",
                                                       ToString(broadcastShapes).c_str(),
                                                       "shapes of grads, predict and label must be broadcastable"),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeOutSameInput(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ReportInfershapeFailure("L1LossGrad", "infer dtype context is nullptr");
    }
    auto xDtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, xDtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(L1LossGrad).InferShape(Infershape4BroadcastByThree).InferDataType(InferDataTypeOutSameInput);
} // namespace ops
