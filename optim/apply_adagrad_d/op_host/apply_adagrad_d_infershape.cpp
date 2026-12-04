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
 * \file apply_adagrad_d_infershape.cpp
 * \brief
 */
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "error_util.h"
#include "log/log.h"

using namespace ge;
using namespace gert;
using namespace std;
namespace {
constexpr const char* kInputNames[] = {"var", "accum", "lr", "grad"};
constexpr const char* kOutputNames[] = {"var", "accum"};

inline ge::graphStatus CopyShapeInputToOutputWithIdx(gert::InferShapeContext* context, int64_t input_idx,
                                                     int64_t output_idx)
{
    auto in_shape = context->GetInputShape(input_idx);
    OP_CHECK_NULL_WITH_INVALID_INPUT(context, in_shape, kInputNames[input_idx]);
    auto out_shape = context->GetOutputShape(output_idx);
    OP_CHECK_NULL_WITH_INVALID_INPUT(context, out_shape, kOutputNames[output_idx]);
    *out_shape = *in_shape;
    return ge::GRAPH_SUCCESS;
}
} // namespace
namespace ops {
static ge::graphStatus InferShape4ApplyAdagradD(gert::InferShapeContext* context)
{
    constexpr size_t input_var_idx = 0;
    constexpr size_t input_accum_idx = 1;
    constexpr size_t output_var_idx = 0;
    constexpr size_t output_accum_idx = 1;
    // 拷贝 helper 已在根因层首报，本层仅补 PLOG 并透传。
    OP_CHECK_IF(CopyShapeInputToOutputWithIdx(context, input_var_idx, output_var_idx) != GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context->GetNodeName(),
                                       "copy var shape to output failed; propagate the lower-layer first error."),
                return GRAPH_FAILED);

    return CopyShapeInputToOutputWithIdx(context, input_accum_idx, output_accum_idx);
}

static ge::graphStatus InferDataType4ApplyAdagradD(gert::InferDataTypeContext* context)
{
    constexpr size_t input_var_idx = 0;
    constexpr size_t input_num = 4;
    constexpr size_t output_var_idx = 0;
    constexpr size_t output_accum_idx = 1;
    const ge::DataType varDtype = context->GetInputDataType(input_var_idx);
    for (size_t inputIdx = input_var_idx + 1; inputIdx < input_num; ++inputIdx) {
        const ge::DataType curDtype = context->GetInputDataType(inputIdx);
        // 输入 dtype 不一致属于用户可构造的多参数 dtype 关系错误：按 EZ0021 首报，携带双方实际 dtype。
        OP_CHECK_IF(curDtype != varDtype,
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        context->GetNodeName(), (std::string(kInputNames[inputIdx]) + " and var").c_str(),
                        (Ops::Base::ToString(curDtype) + " and " + Ops::Base::ToString(varDtype)).c_str(),
                        "Their dtypes should be the same"),
                    return ge::GRAPH_FAILED);
    }
    context->SetOutputDataType(output_var_idx, varDtype);
    context->SetOutputDataType(output_accum_idx, varDtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ApplyAdagradD).InferShape(InferShape4ApplyAdagradD).InferDataType(InferDataType4ApplyAdagradD);

} // namespace ops
