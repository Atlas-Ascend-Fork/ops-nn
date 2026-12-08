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
 * \file apply_momentum_tiling.cpp
 * \brief
 */
#include "apply_momentum_tiling.h"
#include <graph/utils/type_utils.h>
#include "error_util.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "op_host/tiling_templates_registry.h"

using namespace ge;
using namespace ApplyMomentumOp;

namespace optiling {
const static std::map<int32_t, string> TENSOR_INDEX_LIST = {{1, "accum"}, {3, "grad"}};
const static std::map<int32_t, string> SCALAR_INDEX_LIST = {{2, "lr"}, {4, "momentum"}};
constexpr const char* K_OP_NAME = "ApplyMomentum";

ge::graphStatus ApplyMomentumRegbaseTiling::CheckScalarShape(int32_t inputIdx)
{
    auto inputShape = tilingContext_->GetInputShape(inputIdx);
    OP_CHECK_NULL_WITH_INVALID_INPUT(tilingContext_, inputShape, SCALAR_INDEX_LIST.at(inputIdx).c_str());
    auto storageShape = inputShape->GetStorageShape();
    std::string paramName = SCALAR_INDEX_LIST.at(inputIdx);
    OP_CHECK_IF((!storageShape.IsScalar() && storageShape.GetShapeSize() != 1),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    tilingContext_->GetNodeName(), paramName.c_str(), Ops::Base::ToString(storageShape).c_str(),
                    (string("input ") + paramName + " must be scalar(0D) or have shape size 1").c_str()),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyMomentumRegbaseTiling::CheckSameShape(int32_t inputIdx, const gert::Shape& input0Shape)
{
    auto inputShape = tilingContext_->GetInputShape(inputIdx);
    // 调用方已完成必选输入判空并首报，此处仅做防御性日志，不重复上报。
    OP_CHECK_IF(inputShape == nullptr,
                OP_LOGE_WITHOUT_REPORT(tilingContext_->GetNodeName(), "Missing input shape of index %d", inputIdx),
                return ge::GRAPH_FAILED);
    auto curStorageShape = inputShape->GetStorageShape();
    if (curStorageShape != input0Shape) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyMomentumRegbaseTiling::CheckSameDtype(int32_t inputIdx, const ge::DataType& input0Dtype)
{
    auto inputDesc = tilingContext_->GetInputDesc(inputIdx);
    // 调用方已完成必选输入判空并首报，此处仅做防御性日志，不重复上报。
    OP_CHECK_IF(inputDesc == nullptr,
                OP_LOGE_WITHOUT_REPORT(tilingContext_->GetNodeName(), "Missing input desc of index %d", inputIdx),
                return ge::GRAPH_FAILED);
    auto curDtype = inputDesc->GetDataType();
    if (curDtype != input0Dtype) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyMomentumRegbaseTiling::CheckShapeAndType()
{
    auto inputShape = tilingContext_->GetInputShape(0);
    OP_CHECK_NULL_WITH_INVALID_INPUT(tilingContext_, inputShape, "var");
    auto inputStorageShape = inputShape->GetStorageShape();

    auto inputVarDesc = tilingContext_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_INVALID_INPUT(tilingContext_, inputVarDesc, "var");
    auto inputDtype = inputVarDesc->GetDataType();
    // check scalar input
    for (const auto& pair : SCALAR_INDEX_LIST) {
        // 先判空再进入探针 helper：避免 helper 返回失败后消息参数解引用空指针，也保证一次故障只有一个首错。
        const gert::StorageShape* curShape = tilingContext_->GetInputShape(pair.first);
        OP_CHECK_NULL_WITH_INVALID_INPUT(tilingContext_, curShape, pair.second.c_str());
        auto curDesc = tilingContext_->GetInputDesc(pair.first);
        OP_CHECK_NULL_WITH_INVALID_INPUT(tilingContext_, curDesc, pair.second.c_str());
        OP_CHECK_IF(CheckScalarShape(pair.first) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(tilingContext_->GetNodeName(),
                                           "CheckScalarShape of %s failed; propagate the lower-layer first error.",
                                           pair.second.c_str()),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(CheckSameDtype(pair.first, inputDtype) != ge::GRAPH_SUCCESS,
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        tilingContext_->GetNodeName(), (string("var and ") + pair.second).c_str(),
                        (ge::TypeUtils::DataTypeToSerialString(inputDtype) + " and " +
                         ge::TypeUtils::DataTypeToSerialString(curDesc->GetDataType()))
                            .c_str(),
                        (string("The dtypes of input ") + pair.second + " and input var must be the same").c_str()),
                    return ge::GRAPH_FAILED);
    }
    // check tensor input
    for (const auto& pair : TENSOR_INDEX_LIST) {
        const gert::StorageShape* curShape = tilingContext_->GetInputShape(pair.first);
        OP_CHECK_NULL_WITH_INVALID_INPUT(tilingContext_, curShape, pair.second.c_str());
        auto curDesc = tilingContext_->GetInputDesc(pair.first);
        OP_CHECK_NULL_WITH_INVALID_INPUT(tilingContext_, curDesc, pair.second.c_str());
        OP_CHECK_IF(
            CheckSameShape(pair.first, inputStorageShape) != ge::GRAPH_SUCCESS,
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                tilingContext_->GetNodeName(), (string("var and ") + pair.second).c_str(),
                (Ops::Base::ToString(inputStorageShape) + " and " + Ops::Base::ToString(curShape->GetStorageShape()))
                    .c_str(),
                (string("The shapes of input ") + pair.second + " and input var must be the same").c_str()),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(CheckSameDtype(pair.first, inputDtype) != ge::GRAPH_SUCCESS,
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        tilingContext_->GetNodeName(), (string("var and ") + pair.second).c_str(),
                        (ge::TypeUtils::DataTypeToSerialString(inputDtype) + " and " +
                         ge::TypeUtils::DataTypeToSerialString(curDesc->GetDataType()))
                            .c_str(),
                        (string("The dtypes of input ") + pair.second + " and input var must be the same").c_str()),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyMomentumRegbaseTiling::GetAttr()
{
    auto attrs = tilingContext_->GetAttrs();
    OP_CHECK_NULL_EXEC_FAILURE(tilingContext_, attrs, "attrs is null in GetAttr");
    const bool* useNesterovAttr = attrs->GetAttrPointer<bool>(0);
    useNesterov_ = useNesterovAttr != nullptr ? *useNesterovAttr : false;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyMomentumRegbaseTiling::DoElewiseTiling()
{
    ElewiseBaseTiling eleBaseTiling(tilingContext_);
    auto varDesc = tilingContext_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_INVALID_INPUT(tilingContext_, varDesc, "var");
    ge::DataType varDType = varDesc->GetDataType();
    ge::graphStatus ret = ge::GRAPH_FAILED;
    if (useNesterov_) {
        OP_LOGI(tilingContext_->GetNodeName(), "Do elemwise base tiling with attr useNesterov true");
        useNesterovKey_ = 1;
        if (varDType == ge::DT_FLOAT) {
            ret = eleBaseTiling.DoTiling<ApplyMomentumOp::ApplyNesterovMomentumDag<float, float>::OpDag>(
                tiling_->elewiseTiling);
        } else if (varDType == ge::DT_FLOAT16) {
            ret = eleBaseTiling.DoTiling<ApplyMomentumOp::ApplyNesterovMomentumDag<half, float>::OpDag>(
                tiling_->elewiseTiling);
        } else if (varDType == ge::DT_BF16) {
            ret = eleBaseTiling.DoTiling<ApplyMomentumOp::ApplyNesterovMomentumDag<bfloat16_t, float>::OpDag>(
                tiling_->elewiseTiling);
        } else {
            OP_LOGE_FOR_INVALID_DTYPE(tilingContext_->GetNodeName(), "var",
                                      ge::TypeUtils::DataTypeToSerialString(varDType).c_str(), "fp32, fp16 or bf16");
            ret = ge::GRAPH_FAILED;
        }
    } else {
        OP_LOGI(tilingContext_->GetNodeName(), "Do elemwise base tiling with attr useNesterov false");
        if (varDType == ge::DT_FLOAT) {
            ret = eleBaseTiling.DoTiling<ApplyMomentumOp::ApplyMomentumDag<float, float>::OpDag>(
                tiling_->elewiseTiling);
        } else if (varDType == ge::DT_FLOAT16) {
            ret = eleBaseTiling.DoTiling<ApplyMomentumOp::ApplyMomentumDag<half, float>::OpDag>(tiling_->elewiseTiling);
        } else if (varDType == ge::DT_BF16) {
            ret = eleBaseTiling.DoTiling<ApplyMomentumOp::ApplyMomentumDag<bfloat16_t, float>::OpDag>(
                tiling_->elewiseTiling);
        } else {
            OP_LOGE_FOR_INVALID_DTYPE(tilingContext_->GetNodeName(), "var",
                                      ge::TypeUtils::DataTypeToSerialString(varDType).c_str(), "fp32, fp16 or bf16");
            ret = ge::GRAPH_FAILED;
        }
    }
    return ret;
}

ge::graphStatus ApplyMomentumRegbaseTiling::SetTilingData()
{
    OP_LOGD(tilingContext_->GetNodeName(), "Enter SetTilingData");
    size_t* currentWorkspace = tilingContext_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_EXEC_FAILURE(tilingContext_, currentWorkspace, "workspace size is null in SetTilingData");
    currentWorkspace[0] = 0;
    OP_LOGI(tilingContext_->GetNodeName(), "scheMode is %ld, useNesterov is %ld", tiling_->elewiseTiling.scheMode,
            useNesterovKey_);
    tilingKey_ = GET_TPL_TILING_KEY(tiling_->elewiseTiling.scheMode, useNesterovKey_);
    tilingContext_->SetTilingKey(tilingKey_);
    uint32_t blockDim = static_cast<uint32_t>(tiling_->elewiseTiling.blockNum);
    OP_CHECK_IF(blockDim <= 0,
                ReportTilingExecutionFailure(tilingContext_->GetNodeName(),
                                             "the blockNum of elewiseTiling is " + std::to_string(blockDim) +
                                                 ", expected to be positive in SetTilingData"),
                return ge::GRAPH_FAILED);
    tilingContext_->SetBlockDim(blockDim);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyMomentumRegbaseTiling::RunTiling()
{
    if (tilingContext_ == nullptr) {
        return ReportTilingExecutionFailure(K_OP_NAME, "TilingContext is nullptr in RunTiling");
    }
    // GetAttr/CheckShapeAndType 在根因层已正式首报，本层只透传返回值，不再追加错误码。
    if (GetAttr() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckShapeAndType() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    tiling_ = tilingContext_->GetTilingData<ApplyMomentumRegbaseTilingData>();
    OP_CHECK_NULL_EXEC_FAILURE(tilingContext_, tiling_, "tiling data is null in RunTiling");
    // ElewiseBaseTiling::DoTiling 内部已产生首错，本层仅补 PLOG 并透传，不重复上报。
    OP_CHECK_IF(DoElewiseTiling() != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(tilingContext_->GetNodeName(),
                                       "DoElewiseTiling failed; propagate the lower-layer first error."),
                return ge::GRAPH_FAILED);
    return SetTilingData();
}

ge::graphStatus Tiling4ApplyMomentum(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin the tiling process for Arch35 architecture");
    OP_LOGD(context, "Tiling4ApplyMomentum running begin");
    ApplyMomentumRegbaseTiling tiling(context);
    return tiling.RunTiling();
}

ge::graphStatus TilingPrepareForApplyMomentum(gert::TilingParseContext* context)
{
    OP_LOGD(context, "TilingPrepareForApplyMomentum running begin");
    return ge::GRAPH_SUCCESS;
}

struct ApplyMomentumCompileInfo {};

IMPL_OP_OPTILING(ApplyMomentum)
    .Tiling(Tiling4ApplyMomentum)
    .TilingParse<ApplyMomentumCompileInfo>(TilingPrepareForApplyMomentum);

} // namespace optiling
