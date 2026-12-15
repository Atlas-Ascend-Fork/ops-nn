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
 * \file lru_cache_v2_infershape.cpp
 * \brief
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace {
constexpr size_t INDEX_LIST_IDX = 0;
constexpr size_t DATA_IDX = 1;
constexpr size_t CACHE_IDX = 2;
constexpr size_t TAG_IDX = 3;

constexpr size_t OUT_DATA_IDX = 0;
constexpr size_t OUT_CACHE_IDX = 1;
constexpr size_t OUT_TAG_IDX = 2;
constexpr size_t OUT_INDEX_OFFSET_IDX = 3;
constexpr size_t OUT_NOT_IN_CACHE_IDX = 4;
constexpr size_t OUT_NOT_IN_CACHE_NUM_IDX = 5;
} // namespace

namespace ops {
ge::graphStatus InferShapeForLRUCacheV2(gert::InferShapeContext* context)
{
    const gert::Shape* indexListShape = context->GetInputShape(INDEX_LIST_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, indexListShape);
    const gert::Shape* dataShape = context->GetInputShape(DATA_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, dataShape);
    const gert::Shape* cacheShape = context->GetInputShape(CACHE_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, cacheShape);
    const gert::Shape* tagShape = context->GetInputShape(TAG_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, tagShape);

    *context->GetOutputShape(OUT_DATA_IDX) = *dataShape;
    *context->GetOutputShape(OUT_CACHE_IDX) = *cacheShape;
    *context->GetOutputShape(OUT_TAG_IDX) = *tagShape;
    *context->GetOutputShape(OUT_INDEX_OFFSET_IDX) = *indexListShape;
    *context->GetOutputShape(OUT_NOT_IN_CACHE_IDX) = *indexListShape;

    gert::Shape& numShape = *context->GetOutputShape(OUT_NOT_IN_CACHE_NUM_IDX);
    numShape.SetDimNum(1);
    numShape.SetDim(0, 1);
    return ge::GRAPH_SUCCESS;
}

namespace {
// Copies an input's [min, max] shape range to an output. Null-tolerant: a
// static-shape input carries no range and an output whose range the caller
// did not provide cannot be filled; both are simply skipped.
void CopyShapeRange(const gert::Range<gert::Shape>* src, gert::Range<gert::Shape>* dst)
{
    if (src == nullptr || dst == nullptr || src->GetMax() == nullptr || src->GetMin() == nullptr ||
        dst->GetMax() == nullptr || dst->GetMin() == nullptr) {
        return;
    }
    *dst->GetMax() = *src->GetMax();
    *dst->GetMin() = *src->GetMin();
}
} // namespace

// Shape-range inference (dynamic shapes). Every output mirrors an input, so
// every output range mirrors the matching input range: data/cache/tag are
// updated in place, and index_offset_list / not_in_cache_index_list take
// index_list's range — the propagation the reference performs for a dynamic
// index_list. not_in_cache_number is the fixed shape {1}.
ge::graphStatus InferShapeRangeForLRUCacheV2(gert::InferShapeRangeContext* context)
{
    CopyShapeRange(context->GetInputShapeRange(DATA_IDX), context->GetOutputShapeRange(OUT_DATA_IDX));
    CopyShapeRange(context->GetInputShapeRange(CACHE_IDX), context->GetOutputShapeRange(OUT_CACHE_IDX));
    CopyShapeRange(context->GetInputShapeRange(TAG_IDX), context->GetOutputShapeRange(OUT_TAG_IDX));
    CopyShapeRange(context->GetInputShapeRange(INDEX_LIST_IDX), context->GetOutputShapeRange(OUT_INDEX_OFFSET_IDX));
    CopyShapeRange(context->GetInputShapeRange(INDEX_LIST_IDX), context->GetOutputShapeRange(OUT_NOT_IN_CACHE_IDX));
    gert::Range<gert::Shape>* numRange = context->GetOutputShapeRange(OUT_NOT_IN_CACHE_NUM_IDX);
    if (numRange != nullptr && numRange->GetMax() != nullptr && numRange->GetMin() != nullptr) {
        for (gert::Shape* shape : {numRange->GetMax(), numRange->GetMin()}) {
            shape->SetDimNum(1);
            shape->SetDim(0, 1);
        }
    }
    return ge::GRAPH_SUCCESS;
}

// The dtype inference is registered in op_graph/lru_cache_v2_graph_infer.cpp.
IMPL_OP_INFERSHAPE(LRUCacheV2).InferShape(InferShapeForLRUCacheV2).InferShapeRange(InferShapeRangeForLRUCacheV2);
} // namespace ops
