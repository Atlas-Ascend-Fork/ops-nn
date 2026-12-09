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
 * \file in_infer_v2_graph_infer.cpp
 * \brief INInferV2 inferDataType：y dtype 同 x；batch_mean/batch_variance dtype 同 mean/variance
 *        （对齐 canndev built-in ELMTWISE_INFER_SHAPEANDTYPE 的 type 推导语义）
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

namespace ops {
ge::graphStatus InferDataTypeForINInferV2(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    OP_LOGI("Begin InferDataTypeForINInferV2");
    // dtype 支持域校验（与 tiling CheckXDescAndShape 的 EZ0019、def 注册的 TensorType 一致）：
    //   - x 必须为 FLOAT16/FLOAT；DT_UNDEFINED 一并拒绝（REQUIRED 输入 dtype 应为确定值；
    //     实测 GEIR 通路 CSV 解析层已拒 DT_UNDEFINED，不会到达本回调）；
    //   - gamma/beta/mean/variance 存在时必须为 FLOAT（缺席的 optional 输入返回 DT_UNDEFINED，放行）。
    const ge::DataType xDtype = context->GetRequiredInputDataType(0);
    OP_CHECK_IF(
        xDtype != ge::DT_FLOAT16 && xDtype != ge::DT_FLOAT,
        OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "x", Ops::Base::ToString(xDtype).c_str(), "FLOAT16 or FLOAT"),
        return ge::GRAPH_FAILED);
    for (size_t statIndex = 1; statIndex < 5; ++statIndex) {
        const ge::DataType statDtype = context->GetOptionalInputDataType(statIndex);
        OP_CHECK_IF(statDtype != ge::DT_UNDEFINED && statDtype != ge::DT_FLOAT,
                    OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "statistics",
                                              Ops::Base::ToString(statDtype).c_str(), "FLOAT"),
                    return ge::GRAPH_FAILED);
    }
    // optional 输入缺席时框架会压实输入存储，raw index 的 GetInputDataType(3)/(4) 会错位，
    // 必须用 IR 原型序访问器（与 infershape 的 GetOptionalInputShape 同理）；
    // mean/variance 缺席（语义必需）时返回 DT_UNDEFINED，由后续校验/tiling 拦截
    const ge::DataType outputTypes[] = {
        context->GetRequiredInputDataType(0),
        context->GetOptionalInputDataType(3),
        context->GetOptionalInputDataType(4),
    };
    // 与算子原型输出顺序一致, 用于按索引定位实例数不符的具体输出
    static const char* kOutputParamNames[] = {"y", "batch_mean", "batch_variance"};
    for (size_t i = 0; i < 3; ++i) {
        const auto* instance = context->GetIrOutputInstanceInfo(i);
        if (instance == nullptr || instance->GetInstanceNum() == 0) {
            OP_CHECK_IF(i == 0,
                        OP_LOGE_FOR_INVALID_TENSORNUM(context->GetNodeName(), kOutputParamNames[i],
                                                      static_cast<int64_t>(0), "1"),
                        return ge::GRAPH_FAILED);
            continue;
        }
        OP_CHECK_IF(instance->GetInstanceNum() != 1,
                    OP_LOGE_FOR_INVALID_TENSORNUM(context->GetNodeName(), kOutputParamNames[i],
                                                  static_cast<int64_t>(instance->GetInstanceNum()), "1"),
                    return ge::GRAPH_FAILED);
        const auto status = context->SetOutputDataType(instance->GetInstanceStart(), outputTypes[i]);
        if (status != ge::GRAPH_SUCCESS) {
            return status;
        }
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(INInferV2).InferDataType(InferDataTypeForINInferV2);
} // namespace ops
