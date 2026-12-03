/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "log/log.h"
#include "register/op_impl_registry.h"

namespace ops {
static constexpr size_t INPUT_BATCH_MEAN_INDEX = 2;
static constexpr size_t INPUT_BATCH_VARIANCE_INDEX = 3;
static constexpr size_t OUTPUT_DIFF_SCALE_INDEX = 0;
static constexpr size_t OUTPUT_DIFF_OFFSET_INDEX = 1;

ge::graphStatus BNTrainingUpdateGradInferDataType(gert::InferDataTypeContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    OP_LOGD(context->GetNodeName(), "Begin to do BNTrainingUpdateGradInferDataType");
    static constexpr const char* statNames[] = {"batch_mean", "batch_variance"};
    for (size_t index = INPUT_BATCH_MEAN_INDEX; index <= INPUT_BATCH_VARIANCE_INDEX; ++index) {
        const auto dtype = context->GetRequiredInputDataType(index);
        if (dtype != ge::DT_FLOAT) {
            OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), statNames[index - INPUT_BATCH_MEAN_INDEX],
                                      Ops::Base::ToString(dtype), "float32");
            return ge::GRAPH_FAILED;
        }
    }
    context->SetOutputDataType(OUTPUT_DIFF_SCALE_INDEX, ge::DT_FLOAT);
    context->SetOutputDataType(OUTPUT_DIFF_OFFSET_INDEX, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(BNTrainingUpdateGrad).InferDataType(BNTrainingUpdateGradInferDataType);
} // namespace ops
