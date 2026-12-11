/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Adapt the shape semantics of legacy nn_pooling_ops.cc to the current gert API.
// InferDataType remains independently registered in ../op_graph/max_pool_with_argmax_v1_graph_infer.cpp.
#include <array>
#include "register/op_impl_registry.h"
#include "log/log.h"

namespace ops {
namespace {
constexpr size_t KSIZE = 0;
constexpr size_t STRIDES = 1;
constexpr size_t PADS = 2;
constexpr size_t DILATION = 4;
constexpr size_t CEIL_MODE = 5;
constexpr size_t ATTR_SIZE = 4;
constexpr size_t C0_SIZE = 16;
constexpr int64_t UNKNOWN_DIM = -1;
constexpr int64_t UNKNOWN_RANK = -2;

const int64_t* ReadPoolAttr(const gert::InferShapeContext* context, size_t index, const char* name)
{
    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return nullptr;
    }
    const auto* values = attrs->GetAttrPointer<gert::ContinuousVector>(index);
    if (values == nullptr || values->GetSize() != ATTR_SIZE) {
        OP_LOGE(context->GetNodeName(), "Attribute %s must contain four elements.", name);
        return nullptr;
    }
    return static_cast<const int64_t*>(values->GetData());
}

int64_t PoolOutputDim(int64_t input, int64_t kernel, int64_t stride, int64_t pad, int64_t dilation, bool ceilMode)
{
    if (input == UNKNOWN_DIM) {
        return UNKNOWN_DIM;
    }
    const int64_t numerator = input + 2 * pad - dilation * (kernel - 1) - 1 + (ceilMode ? stride - 1 : 0);
    // C++ truncates negative division; pooling requires floor division.
    int64_t output = numerator / stride - (numerator % stride < 0 ? 1 : 0) + 1;
    if (ceilMode && (output - 1) * stride >= input + pad) {
        --output;
    }
    return output;
}
} // namespace

ge::graphStatus InferShapeMaxPoolWithArgmaxV1(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context->GetNodeName(), "MaxPoolWithArgmaxV1 NN shape inference (legacy proto semantics).");
    const auto* desc = context->GetInputDesc(0);
    const auto* input = context->GetInputShape(0);
    const auto* indicesDesc = context->GetOutputDesc(1);
    auto* output = context->GetOutputShape(0);
    auto* indices = context->GetOutputShape(1);
    if (desc == nullptr || input == nullptr || indicesDesc == nullptr || output == nullptr || indices == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto format = desc->GetOriginFormat();
    if (format != ge::FORMAT_NCHW && format != ge::FORMAT_NC1HWC0) {
        OP_LOGE(context->GetNodeName(), "V1 input format must be NCHW or NC1HWC0.");
        return ge::GRAPH_FAILED;
    }
    const auto* kernel = ReadPoolAttr(context, KSIZE, "ksize");
    const auto* stride = ReadPoolAttr(context, STRIDES, "strides");
    const auto* pad = ReadPoolAttr(context, PADS, "pads");
    const auto* dilation = ReadPoolAttr(context, DILATION, "dilation");
    if (kernel == nullptr || stride == nullptr || pad == nullptr || dilation == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* ceilMode = context->GetAttrs()->GetAttrPointer<bool>(CEIL_MODE);
    if (ceilMode == nullptr) {
        return ge::GRAPH_FAILED;
    }
    for (size_t axis = 1; axis <= 2; ++axis) {
        if (kernel[axis] <= 0 || stride[axis] <= 0 || pad[axis] < 0 || dilation[axis] <= 0) {
            OP_LOGE(context->GetNodeName(), "Invalid pooling parameters on spatial axis %zu.", axis);
            return ge::GRAPH_FAILED;
        }
    }
    const auto indexType = indicesDesc->GetDataType();
    const bool mask = indexType == ge::DT_UINT16;
    if (!mask && indexType != ge::DT_INT32 && indexType != ge::DT_INT64) {
        OP_LOGE(context->GetNodeName(), "Unsupported argmax data type %d.", indexType);
        return ge::GRAPH_FAILED;
    }
    *output = *input;
    *indices = *input;
    const size_t rank = input->GetDimNum();
    if (rank == 1 && input->GetDim(0) == UNKNOWN_RANK) {
        return ge::GRAPH_SUCCESS;
    }
    if (rank != 3 && rank != 4 && !(format == ge::FORMAT_NC1HWC0 && rank == 5)) {
        OP_LOGE(context->GetNodeName(), "Invalid V1 input rank %zu.", rank);
        return ge::GRAPH_FAILED;
    }
    const size_t hAxis = rank == 3 ? 1 : 2;
    const size_t wAxis = hAxis + 1;
    std::array<int64_t, 2> spatial{};
    for (size_t axis = 0; axis < spatial.size(); ++axis) {
        const int64_t dim = input->GetDim(hAxis + axis);
        if (dim < UNKNOWN_DIM) {
            return ge::GRAPH_FAILED;
        }
        spatial[axis] = PoolOutputDim(dim, kernel[axis + 1], stride[axis + 1], pad[axis + 1], dilation[axis + 1],
                                      *ceilMode);
        if (dim != UNKNOWN_DIM && spatial[axis] <= 0) {
            OP_LOGE(context->GetNodeName(), "Pooling output dimension must be positive.");
            return ge::GRAPH_FAILED;
        }
        output->SetDim(hAxis + axis, spatial[axis]);
        indices->SetDim(hAxis + axis, spatial[axis]);
    }
    if (mask) {
        // Preserve the legacy 5HD mask contract, rather than changing it to indices.
        indices->SetDim(hAxis, kernel[1] * kernel[2]);
        const int64_t maskWidth = spatial[0] == UNKNOWN_DIM || spatial[1] == UNKNOWN_DIM ?
                                      UNKNOWN_DIM :
                                      (spatial[0] * spatial[1] + C0_SIZE - 1) / C0_SIZE + 1;
        indices->SetDim(wAxis, maskWidth);
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MaxPoolWithArgmaxV1).InferShape(InferShapeMaxPoolWithArgmaxV1);
} // namespace ops
