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
 * \file index_put_v2.cc
 * \brief IndexPutV2 tiling file
 */
#include <cstddef>
#include <cstdint>
#include <string>
#include "log/log.h"
#include "op_host/tiling_templates_registry.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../../../index/op_host/arch35/index_tiling.h"

constexpr size_t INDEX_MASK = 2;
namespace optiling {
using namespace Ops::Base;
using Ops::NN::Optiling::TilingRegistry;

namespace {
constexpr size_t FIRST_INDEX = 4;
constexpr size_t MAX_X_RANK = 8;

ge::graphStatus CheckInputLayout(const gert::TilingContext* context)
{
    const auto* x = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, x);
    const auto rank = GetIndexShape(x, context->InputIsView(0)).GetDimNum();
    OP_CHECK_IF(rank > MAX_X_RANK,
                OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "x", std::to_string(rank).c_str(), "<= 8"),
                return ge::GRAPH_FAILED);

    // Check all data views before selecting a template, including each dynamic index input.
    const size_t numInputs = context->GetComputeNodeInputNum();
    for (size_t i = 0; i < numInputs; ++i) {
        if ((i >= INDEX_MASK && i < FIRST_INDEX) || !context->InputIsView(i)) {
            continue;
        }
        const int64_t offset = context->GetInputOffset(i);
        if (offset < 0) {
            const std::string name = i < INDEX_MASK ? (i == 0 ? "x" : "value") :
                                                      "indices[" + std::to_string(i - FIRST_INDEX) + "]";
            OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), (name + " storage offset").c_str(),
                                      std::to_string(offset).c_str(), ">= 0");
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace

static ge::graphStatus Tiling4IndexPutV2(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Tiling4IndexPutV2 rt2.0 is running.");
    auto compile_info = static_cast<const IndexCompileInfo*>(context->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context, compile_info);
    const auto* xDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    const auto* attrs = context->GetAttrs();
    const auto* accumulate = attrs == nullptr ? nullptr : attrs->GetAttrPointer<bool>(0);
    const auto dtype = xDesc->GetDataType();
    OP_CHECK_IF(accumulate != nullptr && *accumulate && (dtype == ge::DT_INT8 || dtype == ge::DT_UINT8),
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "x", Ops::Base::ToString(dtype).c_str(),
                                                      "IndexPutV2 does not support INT8/UINT8 with accumulate=true"),
                return ge::GRAPH_FAILED);
    if (CheckInputLayout(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context->GetNodeName(), "Tiling4IndexPutV2 compile info is ready, running tiling registry.");
    return TilingRegistry::GetInstance().DoTilingImpl(context);
}

static ge::graphStatus TilingPrepare4IndexPutV2(gert::TilingParseContext* context)
{
    OP_LOGD(context->GetNodeName(), "Start init TilingPrepare4IndexPutV2.");
    auto ci = context->GetCompiledInfo<IndexCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, ci);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    ci->core_num = static_cast<int32_t>(ascendcPlatform.GetCoreNumAiv());
    OP_CHECK_IF(
        (ci->core_num <= 0),
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "core_num", std::to_string(ci->core_num).c_str(), "> 0"),
        return ge::GRAPH_FAILED);
    uint64_t ubSize;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    ci->ubSize = ubSize;
    OP_CHECK_IF((ci->ubSize == 0),
                OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "ubSize", std::to_string(ci->ubSize).c_str(), "> 0"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// register tiling interface of the IndexPutV2 op.
IMPL_OP_OPTILING(IndexPutV2)
    .Tiling(Tiling4IndexPutV2)
    .TilingInputsDataDependency({INDEX_MASK})
    .TilingParse<IndexCompileInfo>(TilingPrepare4IndexPutV2);
} // namespace optiling
