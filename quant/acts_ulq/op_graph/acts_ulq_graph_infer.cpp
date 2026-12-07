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
 * \file acts_ulq_graph_infer.cpp
 * \brief 输出 dtype 推导——y/x_clamped_loss=x.dtype；mask 为 BOOL 保留，其余（未声明/非 BOOL 声明）统一取 x.dtype
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_datatype_context.h"

using namespace ge;

namespace ops {
namespace {
constexpr size_t kInputX = 0;
constexpr size_t kOutputY = 0;
constexpr size_t kOutputClampMinMask = 1;
constexpr size_t kOutputClampMaxMask = 2;
constexpr size_t kOutputLoss = 3;
} // namespace

static ge::graphStatus InferDataType4ActsULQ(gert::InferDataTypeContext* context)
{
    const ge::DataType xDtype = context->GetInputDataType(kInputX);
    context->SetOutputDataType(kOutputY, xDtype);
    context->SetOutputDataType(kOutputLoss, xDtype);
    const size_t maskOutputs[] = {kOutputClampMinMask, kOutputClampMaxMask};
    for (size_t mask : maskOutputs) {
        if (context->GetOutputDataType(mask) != ge::DT_BOOL) {
            context->SetOutputDataType(mask, xDtype); // BOOL 保留；其余(未声明/非 BOOL 声明)统一取 x.dtype
        }
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(ActsULQ).InferDataType(InferDataType4ActsULQ);

} // namespace ops
