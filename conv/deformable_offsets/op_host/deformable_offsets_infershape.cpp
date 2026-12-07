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
 * \file deformable_offsets_infershape.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "util/shape_util.h"
#include "register/op_impl_registry.h"
#include "runtime/storage_shape.h"
#include "error_util.h"

using namespace ge;
namespace ops {
constexpr size_t kDimNum = 4U;
constexpr size_t kDilationsSize = 4U;
constexpr size_t kStridesSize = 4U;
constexpr size_t kKSizeSize = 2U;
constexpr size_t kPadsSize = 4U;
constexpr size_t kNCHWN = 0U;
constexpr size_t kNCHWC = 1U;
constexpr size_t kNCHWH = 2U;
constexpr size_t kNCHWW = 3U;
constexpr size_t kNHWCN = 0U;
constexpr size_t kNHWCH = 1U;
constexpr size_t kNHWCW = 2U;
constexpr size_t kNHWCC = 3U;

static ge::graphStatus DeformableOffsetsInferShape(gert::InferShapeContext* context)
{
    auto attrs = context->GetAttrs();
    OP_CHECK_IF(
        attrs == nullptr,
        ReportTilingExecutionFailure((context->GetNodeName() != nullptr ? context->GetNodeName() : "DeformableOffsets"),
                                     "attrs is nullptr"),
        return ge::GRAPH_FAILED);
    auto stridesPtr = attrs->GetListInt(0);
    OP_CHECK_IF(
        stridesPtr == nullptr,
        ReportTilingExecutionFailure((context->GetNodeName() != nullptr ? context->GetNodeName() : "DeformableOffsets"),
                                     "strides is nullptr"),
        return ge::GRAPH_FAILED);
    auto padsPtr = attrs->GetListInt(1);
    OP_CHECK_IF(
        padsPtr == nullptr,
        ReportTilingExecutionFailure((context->GetNodeName() != nullptr ? context->GetNodeName() : "DeformableOffsets"),
                                     "pads is nullptr"),
        return ge::GRAPH_FAILED);
    auto ksizePtr = attrs->GetListInt(2); // 2 is for ksize
    OP_CHECK_IF(
        ksizePtr == nullptr,
        ReportTilingExecutionFailure((context->GetNodeName() != nullptr ? context->GetNodeName() : "DeformableOffsets"),
                                     "ksize is nullptr"),
        return ge::GRAPH_FAILED);
    auto dilationsPtr = attrs->GetListInt(3); // 3 is for dilations
    OP_CHECK_IF(
        dilationsPtr == nullptr,
        ReportTilingExecutionFailure((context->GetNodeName() != nullptr ? context->GetNodeName() : "DeformableOffsets"),
                                     "dilations is nullptr"),
        return ge::GRAPH_FAILED);
    auto dataFormat = attrs->GetStr(4); // 4 is for dataFormat
    OP_CHECK_IF(
        dataFormat == nullptr,
        ReportTilingExecutionFailure((context->GetNodeName() != nullptr ? context->GetNodeName() : "DeformableOffsets"),
                                     "dataFormat is nullptr"),
        return ge::GRAPH_FAILED);
    auto dilations = dilationsPtr->GetData();
    OP_CHECK_IF(
        dilations == nullptr,
        ReportTilingExecutionFailure((context->GetNodeName() != nullptr ? context->GetNodeName() : "DeformableOffsets"),
                                     "dilations is nullptr"),
        return ge::GRAPH_FAILED);
    if (dilationsPtr->GetSize() != kDilationsSize) {
        OP_LOGE_FOR_INVALID_LISTSIZE((context->GetNodeName() != nullptr ? context->GetNodeName() : "DeformableOffsets"),
                                     "dilations", std::to_string(dilationsPtr->GetSize()).c_str(),
                                     std::to_string(kDilationsSize).c_str());
        return ge::GRAPH_FAILED;
    }
    auto strides = stridesPtr->GetData();
    OP_CHECK_IF(
        strides == nullptr,
        ReportTilingExecutionFailure((context->GetNodeName() != nullptr ? context->GetNodeName() : "DeformableOffsets"),
                                     "strides is nullptr"),
        return ge::GRAPH_FAILED);
    if (stridesPtr->GetSize() != kStridesSize) {
        OP_LOGE_FOR_INVALID_LISTSIZE((context->GetNodeName() != nullptr ? context->GetNodeName() : "DeformableOffsets"),
                                     "strides", std::to_string(stridesPtr->GetSize()).c_str(),
                                     std::to_string(kStridesSize).c_str());
        return ge::GRAPH_FAILED;
    }
    int64_t dilationsH;
    int64_t dilationsW;
    int64_t strideH;
    int64_t strideW;
    // 这里的data_format 仅仅表示属性的format，已经不能表示input/output的format
    if (strcmp(dataFormat, "NCHW") == 0) {
        dilationsH = dilations[kNCHWH];
        dilationsW = dilations[kNCHWW];
        strideH = strides[kNCHWH];
        strideW = strides[kNCHWW];
    } else if (strcmp(dataFormat, "NHWC") == 0) {
        dilationsH = dilations[kNHWCH];
        dilationsW = dilations[kNHWCW];
        strideH = strides[kNHWCH];
        strideW = strides[kNHWCW];
    } else {
        OP_LOGE_FOR_INVALID_FORMAT((context->GetNodeName() != nullptr ? context->GetNodeName() : "DeformableOffsets"),
                                   "data_format", dataFormat, "NCHW or NHWC");
        return ge::GRAPH_FAILED;
    }

    if ((strideH <= 0) || (strideW <= 0)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            (context->GetNodeName() != nullptr ? context->GetNodeName() : "DeformableOffsets"), "strides",
            (std::to_string(strideH) + ", " + std::to_string(strideW)).c_str(),
            "stride height and width must be greater than 0");
        return ge::GRAPH_FAILED;
    }

    OP_CHECK_IF((ksizePtr->GetSize() != kKSizeSize),
                OP_LOGE_FOR_INVALID_LISTSIZE(
                    (context->GetNodeName() != nullptr ? context->GetNodeName() : "DeformableOffsets"), "kSize",
                    std::to_string(ksizePtr->GetSize()).c_str(), std::to_string(kKSizeSize).c_str()),
                return ge::GRAPH_FAILED);
    auto ksize = ksizePtr->GetData();
    OP_CHECK_IF(
        ksize == nullptr,
        ReportTilingExecutionFailure((context->GetNodeName() != nullptr ? context->GetNodeName() : "DeformableOffsets"),
                                     "ksize is nullptr"),
        return ge::GRAPH_FAILED);
    auto ksizeH = ksize[0];
    auto ksizeW = ksize[1];

    auto dilKsizeH = (ksizeH - 1) * dilationsH + 1;
    auto dilKsizeW = (ksizeW - 1) * dilationsW + 1;

    const gert::Shape* xShape = context->GetInputShape(0);
    OP_CHECK_IF(xShape == nullptr,
                ReportTilingExecutionFailure(
                    (context->GetNodeName() != nullptr ? context->GetNodeName() : "DeformableOffsets"), "x is nullptr"),
                return ge::GRAPH_FAILED);
    const gert::Shape* offsetShape = context->GetInputShape(1);
    OP_CHECK_IF(
        offsetShape == nullptr,
        ReportTilingExecutionFailure((context->GetNodeName() != nullptr ? context->GetNodeName() : "DeformableOffsets"),
                                     "offset is nullptr"),
        return ge::GRAPH_FAILED);
    if (Ops::Base::IsUnknownRank(*xShape) || Ops::Base::IsUnknownRank(*offsetShape)) {
        gert::Shape* outputShape = context->GetOutputShape(0);
        OP_CHECK_IF(
            outputShape == nullptr,
            ReportTilingExecutionFailure(
                (context->GetNodeName() != nullptr ? context->GetNodeName() : "DeformableOffsets"), "y is nullptr"),
            return ge::GRAPH_FAILED);
        Ops::Base::SetUnknownRank(*outputShape);
        return GRAPH_SUCCESS;
    }
    OP_CHECK_IF(
        (xShape->GetDimNum() != kDimNum),
        OP_LOGE_FOR_INVALID_SHAPEDIM((context->GetNodeName() != nullptr ? context->GetNodeName() : "DeformableOffsets"),
                                     "x", std::to_string(xShape->GetDimNum()).c_str(), std::to_string(kDimNum).c_str()),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF((offsetShape->GetDimNum() != kDimNum),
                OP_LOGE_FOR_INVALID_SHAPEDIM(
                    (context->GetNodeName() != nullptr ? context->GetNodeName() : "DeformableOffsets"), "offset",
                    std::to_string(offsetShape->GetDimNum()).c_str(), std::to_string(kDimNum).c_str()),
                return ge::GRAPH_FAILED);
    auto posH = strchr(dataFormat, 'H') - dataFormat;
    auto posW = strchr(dataFormat, 'W') - dataFormat;

    auto xH = xShape->GetDim(posH);
    auto xW = xShape->GetDim(posW);
    auto offsetH = offsetShape->GetDim(posH);
    auto offsetW = offsetShape->GetDim(posW);
    auto pads = padsPtr->GetData();
    OP_CHECK_IF(
        pads == nullptr,
        ReportTilingExecutionFailure((context->GetNodeName() != nullptr ? context->GetNodeName() : "DeformableOffsets"),
                                     "pads is nullptr"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF((padsPtr->GetSize() != kPadsSize),
                OP_LOGE_FOR_INVALID_LISTSIZE(
                    (context->GetNodeName() != nullptr ? context->GetNodeName() : "DeformableOffsets"), "pads",
                    std::to_string(padsPtr->GetSize()).c_str(), std::to_string(kPadsSize).c_str()),
                return ge::GRAPH_FAILED);
    auto padU = pads[0];
    auto padD = pads[1];
    auto padL = pads[2];
    auto padR = pads[3];

    auto convOutH = (xH == ge::UNKNOWN_DIM) ? ge::UNKNOWN_DIM : (xH + padU + padD - dilKsizeH) / strideH + 1;
    auto convOutW = (xW == ge::UNKNOWN_DIM) ? ge::UNKNOWN_DIM : (xW + padL + padR - dilKsizeW) / strideW + 1;

    if (((convOutH != ge::UNKNOWN_DIM) && (offsetH != ge::UNKNOWN_DIM) && (convOutH != offsetH)) ||
        ((convOutW != ge::UNKNOWN_DIM) && (offsetW != ge::UNKNOWN_DIM) && (convOutW != offsetW))) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            (context->GetNodeName() != nullptr ? context->GetNodeName() : "DeformableOffsets"), "offsets and x",
            (Ops::Base::ToString(*offsetShape) + ", " + Ops::Base::ToString(*xShape)).c_str(),
            ("offsets h/w " + std::to_string(offsetH) + ", " + std::to_string(offsetW) +
             " must equal the convolved h/w " + std::to_string(convOutH) + ", " + std::to_string(convOutW))
                .c_str());
        return ge::GRAPH_FAILED;
    }

    auto outputShape = context->GetOutputShape(0);
    OP_CHECK_IF(outputShape == nullptr,
                ReportTilingExecutionFailure(
                    (context->GetNodeName() != nullptr ? context->GetNodeName() : "DeformableOffsets"), "y is nullptr"),
                return ge::GRAPH_FAILED);
    *outputShape = *xShape;
    outputShape->SetDim(posH, (offsetH == ge::UNKNOWN_DIM) ? ge::UNKNOWN_DIM : offsetH * ksizeH);
    outputShape->SetDim(posW, (offsetW == ge::UNKNOWN_DIM) ? ge::UNKNOWN_DIM : offsetW * ksizeW);
    OP_LOGD(context->GetNodeName(), "x shape is %s, offset shape is %s, output shape is %s, dataFormat is %s",
            Ops::Base::ToString(*xShape).c_str(), Ops::Base::ToString(*offsetShape).c_str(),
            Ops::Base::ToString(*outputShape).c_str(), dataFormat);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus DeformableOffsetsInferDataType(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "DeformableOffsetsInferDataType begin");
    auto inputXDtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputXDtype);
    OP_LOGD(context->GetNodeName(), "DeformableOffsetsInferDataType end");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(DeformableOffsets)
    .InferShape(DeformableOffsetsInferShape)
    .InferDataType(DeformableOffsetsInferDataType);
} // namespace ops
