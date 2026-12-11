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
 * \file max_pool_with_argmax_v1_graph_infer.cpp
 * \brief MaxPoolWithArgmaxV1 operator graph infer (InferDataType).
 *        InferShape is registered separately in ../op_host/max_pool_with_argmax_v1_infershape.cpp.
 */

#include <cstdint>

#include "graph/types.h"
#include "register/op_impl_registry.h"
#include "log/log.h"

namespace ops {
namespace {
constexpr size_t INDEX_DTYPE = 3;
constexpr size_t INDEX_IN_X = 0;
constexpr size_t INDEX_OUT_MAX = 0;
constexpr size_t INDEX_OUT_INDICES = 1;
constexpr int64_t INT32_DTYPE = 3;
constexpr int64_t INT64_DTYPE = 9;
} // namespace

ge::graphStatus InferDataTypeMaxPoolWithArgmaxV1(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MaxPoolWithArgmaxV1", "InferDataType context is nullptr.");
        return ge::GRAPH_FAILED;
    }

    const ge::DataType x = context->GetInputDataType(INDEX_IN_X);
    context->SetOutputDataType(INDEX_OUT_MAX, x);

    auto attrsPtr = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrsPtr);
    const int64_t* dstDtype = attrsPtr->GetAttrPointer<int64_t>(INDEX_DTYPE);
    OP_CHECK_NULL_WITH_CONTEXT(context, dstDtype);

    // V1/V2 的 argmax 在 5HD(NC1HWC0) mask 场景下为 uint16，此时 dtype attr 无法唯一决定输出类型。
    const auto* inDesc = context->GetInputDesc(INDEX_IN_X);
    const bool isMask = (inDesc != nullptr) &&
                        (ge::GetPrimaryFormat(static_cast<int32_t>(inDesc->GetFormat().GetStorageFormat())) ==
                         static_cast<int32_t>(ge::FORMAT_NC1HWC0));

    ge::DataType indicesDtype = ge::DT_UNDEFINED;
    if (isMask) {
        indicesDtype = ge::DT_UINT16;
    } else if (*dstDtype == INT32_DTYPE) {
        indicesDtype = ge::DT_INT32;
    } else if (*dstDtype == INT64_DTYPE) {
        indicesDtype = ge::DT_INT64;
    } else {
        OP_LOGE(context->GetNodeName(), "Unsupported dtype attr %ld for argmax output.", static_cast<long>(*dstDtype));
        return ge::GRAPH_FAILED;
    }

    context->SetOutputDataType(INDEX_OUT_INDICES, indicesDtype);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP(MaxPoolWithArgmaxV1).InferDataType(InferDataTypeMaxPoolWithArgmaxV1);

} // namespace ops
