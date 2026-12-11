/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Preserve the shape semantics of legacy runtime/max_pool.cc using current APIs.
#include <cstring>
#include "log/log.h"
#include "register/op_impl_registry.h"

namespace ops {
namespace {
constexpr size_t ATTR_KSIZE = 0;
constexpr size_t ATTR_STRIDES = 1;
constexpr size_t ATTR_PADDING = 2;
constexpr size_t ATTR_DATA_FORMAT = 3;
constexpr size_t DIM_COUNT = 4;
constexpr int64_t UNKNOWN_DIM = -1;

const int64_t* ReadMaxPoolAttr(const gert::InferShapeContext* context, size_t index)
{
    const auto* attrs = context->GetAttrs();
    const auto* values = attrs == nullptr ? nullptr : attrs->GetAttrPointer<gert::ContinuousVector>(index);
    return values != nullptr && values->GetSize() == DIM_COUNT ? static_cast<const int64_t*>(values->GetData()) :
                                                                 nullptr;
}
} // namespace

ge::graphStatus InferShapeForMaxPool(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context->GetNodeName(), "MaxPool NN shape inference (legacy semantics).");
    const auto* input = context->GetInputShape(0);
    auto* output = context->GetOutputShape(0);
    if (input == nullptr || output == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (input->GetDimNum() == 1 && input->GetDim(0) == -2) {
        output->SetDimNum(DIM_COUNT);
        for (size_t i = 0; i < DIM_COUNT; ++i) {
            output->SetDim(i, UNKNOWN_DIM);
        }
        return ge::GRAPH_SUCCESS;
    }
    const auto* desc = context->GetInputDesc(0);
    const auto* attrs = context->GetAttrs();
    const auto* kernel = ReadMaxPoolAttr(context, ATTR_KSIZE);
    const auto* strides = ReadMaxPoolAttr(context, ATTR_STRIDES);
    if (desc == nullptr || attrs == nullptr || kernel == nullptr || strides == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* padding = attrs->GetAttrPointer<char>(ATTR_PADDING);
    const auto* format = attrs->GetAttrPointer<char>(ATTR_DATA_FORMAT);
    if (padding == nullptr || format == nullptr ||
        (std::strcmp(padding, "SAME") != 0 && std::strcmp(padding, "VALID") != 0) ||
        (std::strcmp(format, "NCHW") != 0 && std::strcmp(format, "NHWC") != 0 && std::strcmp(format, "NC1HWC0") != 0)) {
        return ge::GRAPH_FAILED;
    }
    const auto originFormat = desc->GetOriginFormat();
    const size_t rank = input->GetDimNum();
    if (rank != DIM_COUNT && !(originFormat == ge::FORMAT_NC1HWC0 && rank == DIM_COUNT + 1)) {
        return ge::GRAPH_FAILED;
    }
    // The input layout chooses shape axes; data_format chooses attribute axes.
    const size_t inputH = originFormat == ge::FORMAT_NHWC ? 1 : 2;
    const size_t attrH = std::strcmp(format, "NHWC") == 0 ? 1 : 2;
    const bool same = std::strcmp(padding, "SAME") == 0;
    const bool global = kernel[attrH] == -1 && kernel[attrH + 1] == -1;
    *output = *input;
    for (size_t i = 0; i < 2; ++i) {
        const int64_t stride = strides[attrH + i];
        if (stride <= 0 || (kernel[attrH + i] <= 0 && !global)) {
            return ge::GRAPH_FAILED;
        }
        const int64_t dim = input->GetDim(inputH + i);
        if (dim == UNKNOWN_DIM) {
            continue;
        }
        if (dim < 0) {
            return ge::GRAPH_FAILED;
        }
        const int64_t window = global ? dim : (same ? 1 : kernel[attrH + i]);
        const int64_t numerator = dim - window + stride;
        output->SetDim(inputH + i, numerator / stride - (numerator % stride < 0 ? 1 : 0));
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MaxPool).InferShape(InferShapeForMaxPool);
} // namespace ops
