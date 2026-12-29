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
 * \file fused_extend_conv2d_infershape_dtype.cpp
 * \brief FusedExtendConv2D InferDataType implementation and registration for the graph stage.
 *
 * Output dtype rules:
 *   - y_dtype (attr 10) / y_req_dtype (attr 11) are explicit output dtype hints when they are not -1.
 *   - Without a hint, y follows the Conv-side dtype of x: int8 x with scale_deq (input 6) dequantizes to fp16.
 *   - Requantization is determined by the presence of scale_req (input 7) / offset_req (input 8), not by fuse_type.
 *   - With requantization: dual_output=true gives y=fp16 and y_req=int8; dual_output=false gives y=y_req=int8.
 *   - Without requantization, y_req follows its own hint or mirrors y.
 */

#include <cstddef>
#include <cstdint>

#include "exe_graph/runtime/infer_datatype_context.h"
#include "graph/types.h"
#include "log/log.h"
#include "register/op_impl_registry.h"

namespace ops {
namespace {
constexpr size_t X_IDX = 0;
constexpr size_t Y_IDX = 0;
constexpr size_t Y_REQ_IDX = 1;

constexpr size_t SCALE_DEQ_IDX = 6;
constexpr size_t SCALE_REQ_IDX = 7;
constexpr size_t OFFSET_REQ_IDX = 8;

constexpr size_t DUAL_OUTPUT_IDX = 9;
constexpr size_t Y_DTYPE_IDX = 10;
constexpr size_t Y_REQ_DTYPE_IDX = 11;

constexpr int64_t DTYPE_ATTR_DEFAULT = -1;
} // namespace

ge::graphStatus InferDataTypeFusedExtendConv2D(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("FusedExtendConv2D", "InferDataType context is null.");
        return ge::GRAPH_FAILED;
    }
    OP_LOGI(context->GetNodeName(), "InferDataTypeFusedExtendConv2D run begin.");

    const auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        OP_LOGE(context->GetNodeName(), "InferDataTypeFusedExtendConv2D attrs is null.");
        return ge::GRAPH_FAILED;
    }

    const int64_t* yDtypeNum = attrs->GetAttrPointer<int64_t>(Y_DTYPE_IDX);
    const int64_t* yReqDtypeNum = attrs->GetAttrPointer<int64_t>(Y_REQ_DTYPE_IDX);
    const ge::DataType xDtype = context->GetInputDataType(X_IDX);
    const bool yDtypeValid = (yDtypeNum != nullptr) && (*yDtypeNum != DTYPE_ATTR_DEFAULT);
    const bool yReqDtypeValid = (yReqDtypeNum != nullptr) && (*yReqDtypeNum != DTYPE_ATTR_DEFAULT);

    if (!yDtypeValid && xDtype == ge::DT_UNDEFINED) {
        OP_LOGE(context->GetNodeName(), "When the y_dtype attribute is -1, the dtype of x cannot be DT_UNDEFINED.");
        return ge::GRAPH_FAILED;
    }
    if (!yReqDtypeValid && xDtype == ge::DT_UNDEFINED) {
        OP_LOGE(context->GetNodeName(), "When the y_req_dtype attribute is -1, the dtype of x cannot be DT_UNDEFINED.");
        return ge::GRAPH_FAILED;
    }

    const bool hasRequant = (context->GetOptionalInputDesc(SCALE_REQ_IDX) != nullptr) ||
                            (context->GetOptionalInputDesc(OFFSET_REQ_IDX) != nullptr);
    const bool* dualOutputNum = attrs->GetAttrPointer<bool>(DUAL_OUTPUT_IDX);
    const bool dualOutput = (dualOutputNum != nullptr) && *dualOutputNum;

    // An int8 x with the Conv-side deq scale present dequantizes to fp16.
    const ge::DataType xSideDtype = (context->GetOptionalInputDesc(SCALE_DEQ_IDX) != nullptr) ? ge::DT_FLOAT16 : xDtype;
    ge::DataType yDtype = yDtypeValid ? static_cast<ge::DataType>(*yDtypeNum) : xSideDtype;
    ge::DataType yReqDtype = yReqDtypeValid ? static_cast<ge::DataType>(*yReqDtypeNum) :
                                              (hasRequant ? ge::DT_INT8 : yDtype);

    if (hasRequant) {
        if (dualOutput) {
            // Dual output requant path: fp16 intermediate y and int8 requantized y_req.
            yDtype = ge::DT_FLOAT16;
            yReqDtype = ge::DT_INT8;
        } else {
            // Single output requant path: y holds the int8 requant result and y_req mirrors it as a placeholder.
            yDtype = ge::DT_INT8;
            yReqDtype = ge::DT_INT8;
        }
    }

    if (context->SetOutputDataType(Y_IDX, yDtype) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "InferDataTypeFusedExtendConv2D failed to set y dtype %d.",
                static_cast<int32_t>(yDtype));
        return ge::GRAPH_FAILED;
    }
    if (context->SetOutputDataType(Y_REQ_IDX, yReqDtype) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "InferDataTypeFusedExtendConv2D failed to set y_req dtype %d.",
                static_cast<int32_t>(yReqDtype));
        return ge::GRAPH_FAILED;
    }

    OP_LOGD(context->GetNodeName(), "Set y dtype: %d success.", static_cast<int32_t>(yDtype));
    OP_LOGD(context->GetNodeName(), "Set y_req dtype: %d success.", static_cast<int32_t>(yReqDtype));
    OP_LOGI(context->GetNodeName(), "InferDataTypeFusedExtendConv2D run success.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(FusedExtendConv2D).InferDataType(InferDataTypeFusedExtendConv2D);
} // namespace ops
