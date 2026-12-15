/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file lru_cache_v2_graph_infer.cpp
 * \brief
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "log/log.h"

using namespace ge;

namespace {
// Input and output positions, in the order of the operator prototype.
constexpr size_t INDEX_LIST_IDX = 0;
constexpr size_t DATA_IDX = 1;
constexpr size_t TAG_IDX = 3;

constexpr size_t OUT_DATA_IDX = 0;
constexpr size_t OUT_CACHE_IDX = 1;
constexpr size_t OUT_TAG_IDX = 2;
constexpr size_t OUT_INDEX_OFFSET_IDX = 3;
constexpr size_t OUT_NOT_IN_CACHE_IDX = 4;
constexpr size_t OUT_NOT_IN_CACHE_NUM_IDX = 5;
} // namespace

namespace ops {
// data and cache are updated in place and keep the dtype of data, tag that of
// tag; index_offset_list, not_in_cache_index_list and not_in_cache_number
// take the dtype of index_list.
ge::graphStatus InferDataTypeForLRUCacheV2(gert::InferDataTypeContext* context)
{
    auto indexDtype = context->GetInputDataType(INDEX_LIST_IDX);
    auto dataDtype = context->GetInputDataType(DATA_IDX);
    auto tagDtype = context->GetInputDataType(TAG_IDX);

    context->SetOutputDataType(OUT_DATA_IDX, dataDtype);
    context->SetOutputDataType(OUT_CACHE_IDX, dataDtype);
    context->SetOutputDataType(OUT_TAG_IDX, tagDtype);
    context->SetOutputDataType(OUT_INDEX_OFFSET_IDX, indexDtype);
    context->SetOutputDataType(OUT_NOT_IN_CACHE_IDX, indexDtype);
    context->SetOutputDataType(OUT_NOT_IN_CACHE_NUM_IDX, indexDtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(LRUCacheV2).InferDataType(InferDataTypeForLRUCacheV2);

} // namespace ops
