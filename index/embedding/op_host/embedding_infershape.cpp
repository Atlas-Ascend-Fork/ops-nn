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
 * \file embedding_infershape.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/shape_util.h"
#include "version/metadef_version.h"

using namespace ge;
namespace ops {
const size_t INPUT_IDX_X = 0;
const size_t INPUT_IDX_INDICES = 1;
const size_t OUTPUT_IDX_Y = 0;
const int64_t DIM_TWO = 2;

static ge::graphStatus InferShapeForEmbedding(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "infershape begins");
    auto xShape = context->GetInputShape(INPUT_IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    auto indicesShape = context->GetInputShape(INPUT_IDX_INDICES);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesShape);

    auto outShape = context->GetOutputShape(OUTPUT_IDX_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);
    if (Ops::Base::IsUnknownRank(*xShape)) {
        OP_LOGD(context->GetNodeName(), "x shape is unknown rank, set output shape to (-2, ).");
        Ops::Base::SetUnknownRank(*outShape);
        return ge::GRAPH_SUCCESS;
    }

    int64_t xDim = xShape->GetDimNum();
    OP_CHECK_IF(xDim != DIM_TWO,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x", std::to_string(xDim),
                                                         "the rank of x must be 2"),
                return ge::GRAPH_FAILED);

    if (Ops::Base::IsUnknownRank(*indicesShape)) {
        OP_LOGD(context->GetNodeName(), "indices shape is unknown rank, set output shape to (-2, ).");
        Ops::Base::SetUnknownRank(*outShape);
        return ge::GRAPH_SUCCESS;
    }

    int64_t rankIndices = indicesShape->GetDimNum();
    outShape->SetDimNum(rankIndices + 1);

    for (int64_t i = 0; i < rankIndices; i++) {
        outShape->SetDim(i, indicesShape->GetDim(i));
    }

    outShape->SetDim(rankIndices, xShape->GetDim(xDim - 1));
    OP_CHECK_IF(xShape->GetShapeSize() > INT32_MAX || outShape->GetShapeSize() > INT32_MAX,
                OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                    context->GetNodeName(), "x, y",
                    std::to_string(xShape->GetShapeSize()) + ", " + std::to_string(outShape->GetShapeSize()),
                    "the input or output shape is too large; the shape size must not exceed INT32_MAX"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDtypeForEmbedding(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDtypeForEmbedding");
    auto xDtype = context->GetInputDataType(INPUT_IDX_X);
    context->SetOutputDataType(OUTPUT_IDX_Y, xDtype);
    OP_LOGD(context->GetNodeName(), "End to do InferDtypeForEmbedding");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Embedding)
    .InferShape(InferShapeForEmbedding)
    .InferDataType(InferDtypeForEmbedding)
#if defined(METADEF_VERSION_NUM) && METADEF_VERSION_NUM >= 90200000
    .SetSupportPcieThrough()
#endif
    ;
} // namespace ops
