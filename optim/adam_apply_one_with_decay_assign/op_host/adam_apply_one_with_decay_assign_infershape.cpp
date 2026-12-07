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
 * \file adam_apply_one_with_decay_assign_infershape.cpp
 * \brief
 */
#include <vector>
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "error_util.h"
#include "infershape_broadcast_util.h"
#include "util/shape_util.h"

using namespace Ops::Base;
using namespace ge;
namespace ops {
constexpr size_t TENSOR_INPUT_NUM = 4;
constexpr size_t OUTPUT_NUM = 3;
constexpr const char* kInputNames[] = {"input0", "input1", "input2", "input3"};
constexpr const char* kOutputNames[] = {"input1", "input2", "input3"};

static ge::graphStatus InferShape4AdamApplyOneWithDecayAssign(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    std::vector<const gert::Shape*> inputs(TENSOR_INPUT_NUM);
    for (size_t idx = 0; idx < TENSOR_INPUT_NUM; ++idx) {
        inputs[idx] = context->GetInputShape(idx);
        OP_CHECK_NULL_WITH_INVALID_INPUT(context, inputs[idx], kInputNames[idx]);
    }

    gert::Shape broadcastShape;
    OP_CHECK_IF(!BroadcastShape(inputs[0], inputs[1], &broadcastShape),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "input0 and input1",
                                                       (ToString(*inputs[0]) + " and " + ToString(*inputs[1])).c_str(),
                                                       "The shapes of input0 and input1 should be broadcastable"),
                return ge::GRAPH_FAILED);
    for (size_t idx = 2; idx < TENSOR_INPUT_NUM; ++idx) {
        gert::Shape tmpShape;
        OP_CHECK_IF(!BroadcastShape(&broadcastShape, inputs[idx], &tmpShape),
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        context->GetNodeName(), kInputNames[idx],
                        (ToString(*inputs[idx]) + " and " + ToString(broadcastShape)).c_str(),
                        "The shape of this input should be broadcastable with previous inputs"),
                    return ge::GRAPH_FAILED);
        broadcastShape = tmpShape;
    }

    // input1/input2/input3 are in-place outputs. Their storage must cover the common compute domain.
    for (size_t state = 1; state < TENSOR_INPUT_NUM; ++state) {
        if (Ops::Base::IsUnknownRank(broadcastShape) || Ops::Base::IsUnknownRank(*inputs[state]) ||
            Ops::Base::IsUnknownShape(broadcastShape) || Ops::Base::IsUnknownShape(*inputs[state])) {
            continue;
        }
        OP_CHECK_IF(*inputs[state] != broadcastShape,
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        context->GetNodeName(), kInputNames[state],
                        (ToString(*inputs[state]) + " and " + ToString(broadcastShape)).c_str(),
                        "The shape of this in-place input must equal the common broadcast shape"),
                    return ge::GRAPH_FAILED);
    }

    for (size_t idx = 0; idx < OUTPUT_NUM; ++idx) {
        auto outputShape = context->GetOutputShape(idx);
        OP_CHECK_NULL_WITH_INVALID_INPUT(context, outputShape, kOutputNames[idx]);
        *outputShape = broadcastShape;
    }
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4AdamApplyOneWithDecayAssign(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    for (size_t idx = 0; idx < OUTPUT_NUM; ++idx) {
        context->SetOutputDataType(idx, context->GetInputDataType(idx + 1));
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AdamApplyOneWithDecayAssign)
    .InferShape(InferShape4AdamApplyOneWithDecayAssign)
    .InferDataType(InferDataType4AdamApplyOneWithDecayAssign);
} // namespace ops
