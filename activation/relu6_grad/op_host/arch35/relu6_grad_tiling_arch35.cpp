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
 * \file relu6_grad_tiling_arch35.cpp
 * \brief
 */
// Include op-api utilities before host headers to preserve host logging macros.
#include "opdev/format_utils.h"
#include "relu6_grad_tiling_arch35.h"
#include <graph/utils/type_utils.h>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "log/log.h"
#include "register/tilingdata_base.h"
#include "atvoss/broadcast/broadcast_tiling.h"
#include "activation/relu6_grad/op_kernel/arch35/relu6_grad_dag.h"
#include "activation/relu6_grad/op_kernel/arch35/relu6_grad_struct.h"
#include "op_host/tiling_templates_registry.h"

using namespace AscendC;
using namespace Relu6GradOp;

namespace optiling {
static constexpr uint64_t RELU6_GRAD_COMMON_TILING_PRIORITY = 0;
static constexpr int64_t FEATURES_INPUT_INDEX = 1;
// atvoss BroadcastBaseTiling 最多支持 8 维（BROADCAST_MAX_DIMS）
static constexpr size_t MAX_INPUT_DIM_NUM = 8;

ge::graphStatus Relu6GradTiling::GetShapeAttrsInfo()
{
    auto gradInputShape = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, gradInputShape);
    size_t gradDimNum = gradInputShape->GetStorageShape().GetDimNum();
    OP_CHECK_IF(gradDimNum > MAX_INPUT_DIM_NUM,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    context_->GetNodeName(), "gradients",
                    (std::to_string(gradDimNum) + ", " + std::to_string(MAX_INPUT_DIM_NUM)).c_str(),
                    "input gradients dim num not supported, max support dims]"),
                return ge::GRAPH_FAILED);

    auto featInputShape = context_->GetInputShape(FEATURES_INPUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, featInputShape);
    size_t featDimNum = featInputShape->GetStorageShape().GetDimNum();
    OP_CHECK_IF(featDimNum > MAX_INPUT_DIM_NUM,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    context_->GetNodeName(), "features",
                    (std::to_string(featDimNum) + ", " + std::to_string(MAX_INPUT_DIM_NUM)).c_str(),
                    "input features dim num not supported, max support dims]"),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

bool Relu6GradTiling::IsCapable() { return true; }

ge::graphStatus Relu6GradTiling::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "Relu6GradTiling RunTiling enter.");
    auto gradInputDesc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, gradInputDesc);
    const auto gradInputFormat = gradInputDesc->GetStorageFormat();
    OP_CHECK_IF(op::IsPrivateFormat(op::GetPrimaryFormat(gradInputFormat)),
                OP_LOGE_FOR_INVALID_FORMAT(context_->GetNodeName(), "gradients",
                                           ge::TypeUtils::FormatToSerialString(gradInputFormat).c_str(),
                                           "a non-private storage format"),
                return ge::GRAPH_FAILED);
    ge::DataType gradInputDtype = gradInputDesc->GetDataType();
    OP_CHECK_IF(gradInputDtype != ge::DT_FLOAT16 && gradInputDtype != ge::DT_BF16 && gradInputDtype != ge::DT_FLOAT,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    context_->GetNodeName(), "gradients",
                    std::string(ge::TypeUtils::DataTypeToSerialString(gradInputDtype).c_str()).c_str(),
                    "input gradients dtype not supported, only support [float16, bfloat16, float32"),
                return ge::GRAPH_FAILED);

    auto featInputDesc = context_->GetInputDesc(FEATURES_INPUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, featInputDesc);
    const auto featInputFormat = featInputDesc->GetStorageFormat();
    OP_CHECK_IF(op::IsPrivateFormat(op::GetPrimaryFormat(featInputFormat)),
                OP_LOGE_FOR_INVALID_FORMAT(context_->GetNodeName(), "features",
                                           ge::TypeUtils::FormatToSerialString(featInputFormat).c_str(),
                                           "a non-private storage format"),
                return ge::GRAPH_FAILED);
    ge::DataType featInputDtype = featInputDesc->GetDataType();
    OP_CHECK_IF(featInputDtype != gradInputDtype,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    context_->GetNodeName(), "gradients",
                    (std::string(ge::TypeUtils::DataTypeToSerialString(featInputDtype).c_str()) + ", " +
                     std::string(ge::TypeUtils::DataTypeToSerialString(gradInputDtype).c_str()))
                        .c_str(),
                    "input features dtype not equal gradients dtype"),
                return ge::GRAPH_FAILED);

    auto outputDesc = context_->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputDesc);
    const auto outputFormat = outputDesc->GetStorageFormat();
    OP_CHECK_IF(op::IsPrivateFormat(op::GetPrimaryFormat(outputFormat)),
                OP_LOGE_FOR_INVALID_FORMAT(context_->GetNodeName(), "backprops",
                                           ge::TypeUtils::FormatToSerialString(outputFormat).c_str(),
                                           "a non-private storage format"),
                return ge::GRAPH_FAILED);
    ge::DataType outputDtype = outputDesc->GetDataType();
    OP_CHECK_IF(outputDtype != gradInputDtype,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    context_->GetNodeName(), "gradients",
                    (std::string(ge::TypeUtils::DataTypeToSerialString(outputDtype).c_str()) + ", " +
                     std::string(ge::TypeUtils::DataTypeToSerialString(gradInputDtype).c_str()))
                        .c_str(),
                    "output backprops dtype not same as input gradients"),
                return ge::GRAPH_FAILED);

    // Empty tensor (empty in, empty out): when the output has 0 elements, emit all-zero tiling data with
    // 1 core so the kernel exits immediately (blockFormer=0). Same approach as lamb_apply_weight_assign.
    auto outputShape = context_->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputShape);
    if (outputShape->GetStorageShape().GetShapeSize() == 0) {
        using EmptyTilingData = Ops::Base::BroadcastBaseTilingData<Relu6Grad<float>::OpDag>;
        auto rawTilingData = context_->GetRawTilingData();
        OP_CHECK_NULL_WITH_CONTEXT(context_, rawTilingData);
        auto rawTilingPtr = static_cast<uint8_t*>(rawTilingData->GetData());
        OP_CHECK_NULL_WITH_CONTEXT(context_, rawTilingPtr);
        OP_CHECK_IF(
            rawTilingData->GetCapacity() < sizeof(EmptyTilingData),
            OP_LOGE(context_->GetNodeName(), "Tiling data capacity %zu is smaller than the empty tiling structure %zu.",
                    rawTilingData->GetCapacity(), sizeof(EmptyTilingData)),
            return ge::GRAPH_FAILED);
        for (size_t i = 0; i < sizeof(EmptyTilingData); ++i) {
            rawTilingPtr[i] = 0;
        }
        rawTilingData->SetDataSize(sizeof(EmptyTilingData));
        size_t* workspaces = context_->GetWorkspaceSizes(1);
        if (workspaces != nullptr) {
            workspaces[0] = 0;
        }
        context_->SetBlockDim(1);
        tilingKey = GET_TPL_TILING_KEY(1); // schMode=1, exits on all-zero tiling data
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus baseTilingResult = ge::GRAPH_FAILED;
    if (gradInputDtype == ge::DT_FLOAT16) {
        BroadcastBaseTiling<Relu6GradFloatCast<half, float>::OpDag> brcBaseTiling(context_);
        baseTilingResult = brcBaseTiling.DoTiling();
        OP_CHECK_IF(
            baseTilingResult == ge::GRAPH_FAILED,
            OP_LOGE(context_->GetNodeName(), "BroadcastBaseTiling<Relu6GradFloatCast<half, float>::OpDag> failed"),
            return ge::GRAPH_FAILED);
        tilingKey = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode());
    } else if (gradInputDtype == ge::DT_BF16) {
        BroadcastBaseTiling<Relu6GradFloatCast<bfloat16_t, float>::OpDag> brcBaseTiling(context_);
        baseTilingResult = brcBaseTiling.DoTiling();
        OP_CHECK_IF(baseTilingResult == ge::GRAPH_FAILED,
                    OP_LOGE(context_->GetNodeName(),
                            "BroadcastBaseTiling<Relu6GradFloatCast<bfloat16_t, float>::OpDag> failed"),
                    return ge::GRAPH_FAILED);
        tilingKey = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode());
    } else if (gradInputDtype == ge::DT_FLOAT) {
        BroadcastBaseTiling<Relu6Grad<float>::OpDag> brcBaseTiling(context_);
        baseTilingResult = brcBaseTiling.DoTiling();
        OP_CHECK_IF(baseTilingResult == ge::GRAPH_FAILED,
                    OP_LOGE(context_->GetNodeName(), "BroadcastBaseTiling<Relu6Grad<float>::OpDag> failed"),
                    return ge::GRAPH_FAILED);
        tilingKey = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode());
    } else {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            context_->GetNodeName(), "input",
            std::string(ge::TypeUtils::DataTypeToSerialString(gradInputDtype).c_str()).c_str(),
            "input dtype not supported, only support [float16, bfloat16, float32");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Relu6GradTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

uint64_t Relu6GradTiling::GetTilingKey() const { return tilingKey; }

ge::graphStatus Relu6GradTiling::GetWorkspaceSize() { return ge::GRAPH_SUCCESS; }

ge::graphStatus Relu6GradTiling::PostTiling() { return ge::GRAPH_SUCCESS; }

ge::graphStatus Relu6GradTiling::GetPlatformInfo() { return ge::GRAPH_SUCCESS; }

static ge::graphStatus Tiling4Relu6Grad(gert::TilingContext* tilingContextGen)
{
    OP_CHECK_IF(tilingContextGen == nullptr, OP_LOGE("Tiling4Relu6Grad", "Tiling context is null"),
                return ge::GRAPH_FAILED);
    OP_LOGD(tilingContextGen->GetNodeName(), "Enter Tiling4Relu6Grad");
    OP_LOGD(tilingContextGen->GetNodeName(), "Tiling4Relu6Grad rt2.0 is running.");
    Relu6GradTiling tiling(tilingContextGen);
    return tiling.DoTiling();
}

ge::graphStatus TilingPrepareForRelu6Grad(gert::TilingParseContext* context)
{
    auto compileInfo = context->GetCompiledInfo<Ops::Base::BroadcastCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Relu6Grad)
    .Tiling(Tiling4Relu6Grad)
    .TilingParse<Ops::Base::BroadcastCompileInfo>(TilingPrepareForRelu6Grad);

REGISTER_OPS_TILING_TEMPLATE(Relu6Grad, Relu6GradTiling, RELU6_GRAD_COMMON_TILING_PRIORITY);
} // namespace optiling
