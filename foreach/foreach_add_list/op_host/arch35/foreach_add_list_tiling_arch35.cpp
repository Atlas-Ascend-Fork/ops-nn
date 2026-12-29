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
 * \file foreach_add_list_tiling_arch35.cpp
 * \brief Operator-owned validation plus shared flat RegBase tiling for ForeachAddList.
 */
#include "register/op_impl_registry.h"
#include "../../../foreach_utils/op_host/foreach_flat_regbase_tiling.h"
#include "../../../foreach_utils/op_host/foreach_flat_regbase_validator.h"

namespace optiling {
struct ForeachAddListCompileInfo {};

static bool IsForeachAddListDtype(ge::DataType dtype)
{
    return ForeachFlatRegbaseValidation::IsFloatFamily(dtype) || dtype == ge::DT_INT32 || dtype == ge::DT_INT16 ||
           dtype == ge::DT_INT8 || dtype == ge::DT_UINT8 || dtype == ge::DT_INT64;
}

static bool IsExpectedAlphaDtype(ge::DataType dtype, ge::DataType alphaDtype)
{
    if (dtype == ge::DT_INT64) {
        return alphaDtype == ge::DT_INT32 || alphaDtype == ge::DT_INT64;
    }
    if (dtype == ge::DT_BF16) {
        return alphaDtype == ge::DT_FLOAT;
    }
    if (dtype == ge::DT_FLOAT16) {
        return alphaDtype == ge::DT_FLOAT16 || alphaDtype == ge::DT_FLOAT;
    }
    if (dtype == ge::DT_INT16 || dtype == ge::DT_INT8 || dtype == ge::DT_UINT8) {
        return alphaDtype == ge::DT_INT32;
    }
    return alphaDtype == dtype;
}

static ge::graphStatus ValidateForeachAddList(gert::TilingContext* context)
{
    if (ForeachFlatRegbaseValidation::ValidateHomogeneous<2>(context, IsForeachAddListDtype) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    auto xDesc = context->GetDynamicInputDesc(0, 0);
    auto alphaDesc = context->GetRequiredInputDesc(2);
    auto alphaShape = context->GetRequiredInputShape(2);
    if (xDesc == nullptr || alphaDesc == nullptr || alphaShape == nullptr) {
        OP_LOGE(context, "x1 or alpha metadata is null");
        return ge::GRAPH_FAILED;
    }
    if (!IsExpectedAlphaDtype(xDesc->GetDataType(), alphaDesc->GetDataType())) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            context->GetNodeName(), "alpha", Ops::Base::ToString(alphaDesc->GetDataType()).c_str(),
            "the dtype of alpha must be FLOAT for FLOAT/BF16 x1, FLOAT16 or FLOAT for FLOAT16 x1, "
            "INT32 or INT64 for INT64 x1, and INT32 for other integer inputs");
        return ge::GRAPH_FAILED;
    }

    const gert::Shape& alphaStorageShape = alphaShape->GetStorageShape();
    if (ForeachFlatRegbaseValidation::ValidateShape(context, alphaStorageShape, "alpha", 0) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (alphaStorageShape.GetShapeSize() != 1) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context->GetNodeName(), "alpha",
                                                  std::to_string(alphaStorageShape.GetShapeSize()).c_str(),
                                                  "alpha must contain exactly one element");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ForeachAddListTilingFunc(gert::TilingContext* context)
{
    if (ValidateForeachAddList(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ForeachFlatRegbaseTiling::Build<2>(context);
}

static ge::graphStatus TilingParseForForeachAddList([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ForeachAddList)
    .Tiling(ForeachAddListTilingFunc)
    .TilingParse<ForeachAddListCompileInfo>(TilingParseForForeachAddList);
} // namespace optiling
