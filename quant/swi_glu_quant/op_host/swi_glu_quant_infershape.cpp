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
 * \file swi_glu_quant_infershape.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"
#include <string>
#include <vector>
#include "base/err_msg.h"
#include "swi_glu_quant_attr_defaults.h"

using namespace ge;

namespace {
constexpr size_t GLU_IN_X = 0;
constexpr size_t GLU_OUT_Y = 0;
constexpr size_t GLU_OUT_Y2 = 1;
constexpr size_t GLU_ATTR_DIM = 0;
constexpr size_t ATTR_DST_TYPE = 3;
const size_t SPLIT_NUM = 2;
} // namespace

namespace ops {
static ge::graphStatus InferShapeForSwiGluQuant(gert::InferShapeContext* context)
{
    auto x_shape = context->GetInputShape(GLU_IN_X);
    OP_CHECK_IF(
        x_shape == nullptr,
        OP_LOGE_WITH_INVALID_INPUT(
            ((context) == nullptr || (context)->GetNodeName() == nullptr ? "swi_glu_quant" : (context)->GetNodeName()),
            "x"),
        return ge::GRAPH_FAILED);
    auto y_shape = context->GetOutputShape(GLU_OUT_Y);
    if (y_shape == nullptr) {
        const std::string msgOpName = std::string(
            ((context) == nullptr || (context)->GetNodeName() == nullptr ? "swi_glu_quant" : (context)->GetNodeName()));
        OP_LOGE_WITHOUT_REPORT(msgOpName.c_str(), "%s",
                               "InferShape framework object y_shape is unavailable; check the operator registration "
                               "and context construction.");
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1014", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{msgOpName.c_str(), "InferShape framework object y_shape is unavailable; check "
                                                         "the operator registration and context construction."}));
        return ge::GRAPH_FAILED;
    };
    auto scale_shape = context->GetOutputShape(GLU_OUT_Y2);
    if (scale_shape == nullptr) {
        const std::string msgOpName = std::string(
            ((context) == nullptr || (context)->GetNodeName() == nullptr ? "swi_glu_quant" : (context)->GetNodeName()));
        OP_LOGE_WITHOUT_REPORT(msgOpName.c_str(), "%s",
                               "InferShape framework object scale_shape is unavailable; check the operator "
                               "registration and context construction.");
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1014", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{msgOpName.c_str(), "InferShape framework object scale_shape is unavailable; "
                                                         "check the operator registration and context construction."}));
        return ge::GRAPH_FAILED;
    };
    int64_t in_dim = x_shape->GetDimNum();
    int64_t split_dim = (static_cast<int64_t>(in_dim) - 1);
    if (split_dim < 0 || split_dim >= static_cast<int64_t>(x_shape->GetDimNum())) {
        D_OP_LOGE("SwiGluQuant", "The value of attr [dim] must be in the range [-%zu, %zu], but got [%ld].",
                  x_shape->GetDimNum(), x_shape->GetDimNum() - 1, split_dim);
        return GRAPH_FAILED;
    }
    *y_shape = *x_shape;
    // dynamic shape
    if (x_shape->GetDim(split_dim) == -1) {
        return ge::GRAPH_SUCCESS;
    }
    if (x_shape->GetDim(split_dim) < 0 || x_shape->GetDim(split_dim) % SPLIT_NUM != 0) {
        D_OP_LOGE("SwiGluQuant", "The shape [%s] is not divisible by 2.", Ops::Base::ToString(*x_shape).c_str());
        return ge::GRAPH_FAILED;
    }
    y_shape->SetDim(split_dim, x_shape->GetDim(split_dim) / SPLIT_NUM);
    scale_shape->SetDimNum(0);
    for (int i = 0; i < in_dim - 1; i++) {
        scale_shape->AppendDim(x_shape->GetDim(i));
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForSwiGluQuant(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "====Enter SwiGluQuant inferDataType impl.=====");
    // dst_type 是从 V2 开始新增的 OPTIONAL 属性（见 op def 的 Version(SWI_GLU_QUANT_VERSION_TWO)）。
    // V1 图/旧 IR 不携带该属性，GetInt 返回 nullptr；此时按 op def/proto 声明的默认值
    // 推导（V1 aclnn example 的 out 也是 ACL_INT8），避免裸解引用空指针。
    ge::DataType dstType = swi_glu_quant::DEFAULT_DST_TYPE;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* dstTypePtr = attrs->GetInt(ATTR_DST_TYPE);
        if (dstTypePtr != nullptr) {
            dstType = static_cast<ge::DataType>(*dstTypePtr);
        }
    }
    context->SetOutputDataType(0, dstType);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    OP_LOGD(context, "====Enter SwiGluQuant inferDataType impl end.=====");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SwiGluQuant).InferShape(InferShapeForSwiGluQuant).InferDataType(InferDataTypeForSwiGluQuant);
} // namespace ops
