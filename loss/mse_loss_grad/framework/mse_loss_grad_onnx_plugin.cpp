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
 * \file mse_loss_grad_onnx_plugin.cpp
 * \brief
 */

#include "onnx_common.h"

namespace domi {
using NodeProto = ge::onnx::NodeProto;

static Status ParseParamsMseLossGrad(const Message* op_src, ge::Operator& op_dest)
{
    const NodeProto* node = dynamic_cast<const NodeProto*>(op_src);
    if (node == nullptr) {
        OP_LOGE(GetOpName(op_dest).c_str(), "Dynamic cast op_src to NodeProto failed.");
        return FAILED;
    }
    std::string reduction = "mean";
    for (const auto& attr : node->attribute()) {
        if (attr.name() == "reduction") {
            if (attr.type() != ge::onnx::AttributeProto::STRING) {
                OP_LOGE(GetOpName(op_dest).c_str(), "Attribute reduction should be STRING.");
                return FAILED;
            }
            reduction = attr.s();
        }
    }
    op_dest.SetAttr("reduction", reduction);
    return SUCCESS;
}

REGISTER_CUSTOM_OP("MseLossGrad")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("npu::1::NPUMseLossGrad"),      ge::AscendString("ai.onnx::8::NPUMseLossGrad"),
                   ge::AscendString("ai.onnx::9::NPUMseLossGrad"),  ge::AscendString("ai.onnx::10::NPUMseLossGrad"),
                   ge::AscendString("ai.onnx::11::NPUMseLossGrad"), ge::AscendString("ai.onnx::12::NPUMseLossGrad"),
                   ge::AscendString("ai.onnx::13::NPUMseLossGrad"), ge::AscendString("ai.onnx::14::NPUMseLossGrad"),
                   ge::AscendString("ai.onnx::15::NPUMseLossGrad"), ge::AscendString("ai.onnx::16::NPUMseLossGrad"),
                   ge::AscendString("ai.onnx::17::NPUMseLossGrad"), ge::AscendString("ai.onnx::18::NPUMseLossGrad"),
                   ge::AscendString("ai.onnx::8::MseLossGrad"),     ge::AscendString("ai.onnx::9::MseLossGrad"),
                   ge::AscendString("ai.onnx::10::MseLossGrad"),    ge::AscendString("ai.onnx::11::MseLossGrad"),
                   ge::AscendString("ai.onnx::12::MseLossGrad"),    ge::AscendString("ai.onnx::13::MseLossGrad"),
                   ge::AscendString("ai.onnx::14::MseLossGrad"),    ge::AscendString("ai.onnx::15::MseLossGrad"),
                   ge::AscendString("ai.onnx::16::MseLossGrad"),    ge::AscendString("ai.onnx::17::MseLossGrad"),
                   ge::AscendString("ai.onnx::18::MseLossGrad")})
    .ParseParamsFn(ParseParamsMseLossGrad)
    .ImplyType(ImplyType::TVM);
} // namespace domi
