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
 * \file logit_infershape.cc
 * \brief
 */
#include "log/log.h"
#include "register/op_impl_registry.h"
#include <string>
#include <vector>
#include "base/err_msg.h"

using namespace ge;

namespace ops {

static constexpr int64_t IDX_0 = 0;

static ge::graphStatus InferShape4Logit(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin to do InferShape4Logit");

    // get input shapes
    auto xShape = context->GetInputShape(IDX_0);
    OP_CHECK_IF(xShape == nullptr,
                OP_LOGE_WITH_INVALID_INPUT(
                    ((context) == nullptr || (context)->GetNodeName() == nullptr ? "logit" : (context)->GetNodeName()),
                    "input"),
                return ge::GRAPH_FAILED);

    // get output shapes
    auto yShape = context->GetOutputShape(IDX_0);
    if (yShape == nullptr) {
        const std::string msgOpName = std::string(
            ((context) == nullptr || (context)->GetNodeName() == nullptr ? "logit" : (context)->GetNodeName()));
        OP_LOGE_WITHOUT_REPORT(msgOpName.c_str(), "%s",
                               "InferShape framework object yShape is unavailable; check the operator registration and "
                               "context construction.");
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1014", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{msgOpName.c_str(), "InferShape framework object yShape is unavailable; check the "
                                                         "operator registration and context construction."}));
        return ge::GRAPH_FAILED;
    };

    size_t xDimNum = xShape->GetDimNum();
    yShape->SetDimNum(xDimNum);

    *yShape = *xShape;

    OP_LOGD(context, "End to do InferShape4Logit");
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType4Logit(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Begin to do InferDataType4Logit");

    auto input_dtype = context->GetInputDataType(IDX_0);

    auto output_dtype = (input_dtype == ge::DT_INT16 || input_dtype == ge::DT_INT8 || input_dtype == ge::DT_UINT8) ?
                            ge::DT_FLOAT :
                            input_dtype;

    context->SetOutputDataType(IDX_0, output_dtype);

    OP_LOGD(context, "End to do InferDataType4Logit");

    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Logit).InferShape(InferShape4Logit).InferDataType(InferDataType4Logit);
} // namespace ops
