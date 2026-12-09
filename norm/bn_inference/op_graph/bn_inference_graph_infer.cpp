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
 * \file bn_inference_graph_infer.cpp
 * \brief Graph-only data type inference for BNInference.
 */
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "../op_host/bn_inference_dtype.h"

namespace ops {
namespace {
constexpr int64_t INPUT_X = 0;
constexpr int64_t INPUT_MEAN = 1;
constexpr int64_t INPUT_VARIANCE = 2;
constexpr int64_t INPUT_MOMENTUM = 3;
constexpr int64_t INPUT_SCALE = 4;
constexpr int64_t INPUT_OFFSET = 5;
constexpr int64_t OUTPUT_Y = 0;
} // namespace

static ge::graphStatus InferDataType4BNInference(gert::InferDataTypeContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetInputDesc(INPUT_X));
    // 联合 dtype 必须命中注册行(bn_inference_dtype.h DTYPE_COMBINATIONS, 与 tiling ResolveDtypes
    // 同源), 在 Host 推理门先行拒绝。可选输入未连接时报 DT_UNDEFINED, 不参与匹配。
    const ge::DataType xDtype = context->GetInputDataType(INPUT_X);
    const ge::DataType meanDtype = context->GetInputDataType(INPUT_MEAN);
    const ge::DataType varianceDtype = context->GetInputDataType(INPUT_VARIANCE);
    const ge::DataType momentumDtype = context->GetInputDataType(INPUT_MOMENTUM);
    const ge::DataType scaleDtype = context->GetOptionalInputDataType(INPUT_SCALE);
    const ge::DataType offsetDtype = context->GetOptionalInputDataType(INPUT_OFFSET);
    bool matched = false;
    for (const auto& combination : BNInferenceSupport::DTYPE_COMBINATIONS) {
        if (xDtype == combination.x && meanDtype == combination.statistics && varianceDtype == combination.statistics &&
            momentumDtype == combination.momentum &&
            (scaleDtype == ge::DT_UNDEFINED || scaleDtype == combination.affine) &&
            (offsetDtype == ge::DT_UNDEFINED || offsetDtype == combination.affine)) {
            matched = true;
            break;
        }
    }
    OP_CHECK_IF(!matched,
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context->GetNodeName(), "x, mean, variance and momentum",
                                                       "mismatched", "all inputs must match one supported dtype row"),
                return ge::GRAPH_FAILED);
    return context->SetOutputDataType(OUTPUT_Y, context->GetInputDataType(INPUT_X));
}

IMPL_OP(BNInference).InferDataType(InferDataType4BNInference);
} // namespace ops
