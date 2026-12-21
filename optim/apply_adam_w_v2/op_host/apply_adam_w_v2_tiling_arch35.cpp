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
 * \file apply_adam_w_v2_tiling_arch35.cpp
 * \brief
 */
#include "apply_adam_w_v2_tiling_arch35.h"

#include <graph/utils/type_utils.h>

#include <iostream>

#include "error_util.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include "op_host/tiling_templates_registry.h"

using namespace ge;
using namespace ApplyAdamWV2RegbaseOp;

namespace optiling {
constexpr static int32_t OPTIONAL_INPUT_INDEX = 5;
constexpr static int32_t SCALAR_INPUT_INDEX = 4;
constexpr static int32_t INPUT_GRAD_INDEX = 3;
constexpr static float ATTR_INIT_VALUE = 0.1;
constexpr static float EPS_INIT_VALUE = 1e-8;
constexpr const char* K_OP_NAME = "ApplyAdamWV2";
const static std::map<size_t, string> TENSOR_INDEX_LIST = {{1, "m"}, {2, "v"}};
void ApplyAdamWV2RegbaseTiling::PrintInfo()
{
    auto nodeName = tilingContext_->GetNodeName();
    OP_LOGD(nodeName, "Start to print ApplyAdamWV2RegbaseTiling custom tiling data");
    OP_LOGD(nodeName, "lr: %f", tiling_->lr);
    OP_LOGD(nodeName, "beta1: %f", tiling_->beta1);
    OP_LOGD(nodeName, "beta2: %f", tiling_->beta2);
    OP_LOGD(nodeName, "weightDecay: %f", tiling_->weightDecay);
    OP_LOGD(nodeName, "eps: %f", tiling_->eps);
    OP_LOGD(nodeName, "gt: %f", tiling_->gt);
    OP_LOGD(nodeName, "Print ApplyAdamWV2RegbaseTiling custom tiling data end");
}

ge::graphStatus ApplyAdamWV2RegbaseTiling::SetTilingData()
{
    OP_LOGD(tilingContext_->GetNodeName(), "Enter SetTilingData");
    tiling_->lr = lrAttr_;
    tiling_->beta1 = beta1Attr_;
    tiling_->beta2 = beta2Attr_;
    tiling_->weightDecay = weightDecayAttr_;
    tiling_->eps = epsAttr_;
    if (maximizeAttr_) {
        tiling_->gt = -1.0f;
    } else {
        tiling_->gt = 1.0f;
    }
    size_t* currentWorkspace = tilingContext_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_EXEC_FAILURE(tilingContext_, currentWorkspace, "workspace size is null in SetTilingData");
    currentWorkspace[0] = 0;
    PrintInfo();
    tilingKey = GET_TPL_TILING_KEY(schMode, amsgrad);
    tilingContext_->SetTilingKey(tilingKey);
    uint32_t numBlocks = static_cast<uint32_t>(tiling_->elewiseTiling.blockNum);
    OP_CHECK_IF(numBlocks <= 0,
                ReportTilingExecutionFailure(tilingContext_->GetNodeName(),
                                             "the blockNum of elewiseTiling is " + std::to_string(numBlocks) +
                                                 ", expected to be positive in SetTilingData"),
                return ge::GRAPH_FAILED);
    tilingContext_->SetBlockDim(numBlocks);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamWV2RegbaseTiling::CheckScalarInput()
{
    size_t index = SCALAR_INPUT_INDEX;
    auto inputShape = tilingContext_->GetInputShape(index);
    OP_CHECK_NULL_WITH_INVALID_INPUT(tilingContext_, inputShape, "step");
    auto storageShape = inputShape->GetStorageShape();
    OP_CHECK_IF((!storageShape.IsScalar() && storageShape.GetShapeSize() != 1),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(tilingContext_->GetNodeName(), "step",
                                                      Ops::Base::ToString(storageShape).c_str(),
                                                      "Step should be a scalar(0D) or have shape size 1"),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamWV2RegbaseTiling::CheckSameShape(size_t inputIdx, const gert::Shape& input0Shape)
{
    auto inputShape = tilingContext_->GetInputShape(inputIdx);
    // 调用方已完成必选输入判空并首报，此处仅做防御性日志，不重复上报。
    OP_CHECK_IF(inputShape == nullptr,
                OP_LOGE_WITHOUT_REPORT(tilingContext_->GetNodeName(), "Missing input shape of index %zu", inputIdx),
                return ge::GRAPH_FAILED);
    auto curStorageShape = inputShape->GetStorageShape();
    if (curStorageShape != input0Shape) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamWV2RegbaseTiling::CheckSameDtype(size_t inputIdx, ge::DataType& input0Dtype)
{
    auto inputDesc = tilingContext_->GetInputDesc(inputIdx);
    // 调用方已完成必选输入判空并首报，此处仅做防御性日志，不重复上报。
    OP_CHECK_IF(inputDesc == nullptr,
                OP_LOGE_WITHOUT_REPORT(tilingContext_->GetNodeName(), "Missing input desc of index %zu", inputIdx),
                return ge::GRAPH_FAILED);
    auto curDtype = inputDesc->GetDataType();
    if (curDtype != input0Dtype) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamWV2RegbaseTiling::CheckMixAndOptionalInput(const gert::Shape& inputStorageShape)
{
    auto inputGradShape = tilingContext_->GetInputShape(INPUT_GRAD_INDEX);
    OP_CHECK_NULL_WITH_INVALID_INPUT(tilingContext_, inputGradShape, "grad");
    auto gradStorageShape = inputGradShape->GetStorageShape();

    OP_CHECK_IF(gradStorageShape != inputStorageShape,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    tilingContext_->GetNodeName(), "var and grad",
                    (Ops::Base::ToString(inputStorageShape) + " and " + Ops::Base::ToString(gradStorageShape)).c_str(),
                    "The shape of input grad must be the same as that of input var"),
                return ge::GRAPH_FAILED);
    auto inputGradDesc = tilingContext_->GetInputDesc(INPUT_GRAD_INDEX);
    OP_CHECK_NULL_WITH_INVALID_INPUT(tilingContext_, inputGradDesc, "grad");
    auto gradDtype = inputGradDesc->GetDataType();
    // check optional input
    auto maxGradNormDesc = tilingContext_->GetOptionalInputDesc(OPTIONAL_INPUT_INDEX);
    OP_CHECK_IF(amsgradAttr_ && maxGradNormDesc == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("ApplyAdamWV2", "max_grad_norm", "None",
                                                      "max_grad_norm is required when amsgrad is true"),
                return ge::GRAPH_FAILED);
    if (maxGradNormDesc != nullptr) {
        auto maxGradNormDtype = maxGradNormDesc->GetDataType();
        OP_CHECK_IF(maxGradNormDtype != gradDtype,
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(tilingContext_->GetNodeName(), "max_grad_norm and grad",
                                                           (ge::TypeUtils::DataTypeToSerialString(maxGradNormDtype) +
                                                            " and " + ge::TypeUtils::DataTypeToSerialString(gradDtype))
                                                               .c_str(),
                                                           "The dtype of max_grad_norm must be the same as grad"),
                    return ge::GRAPH_FAILED);
    }
    auto maxGradNormShape = tilingContext_->GetOptionalInputShape(OPTIONAL_INPUT_INDEX);
    if (maxGradNormShape != nullptr) {
        auto maxGradNormStorageShape = maxGradNormShape->GetStorageShape();
        OP_CHECK_IF(maxGradNormStorageShape != gradStorageShape,
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        tilingContext_->GetNodeName(), "max_grad_norm and grad",
                        (Ops::Base::ToString(maxGradNormStorageShape) + " and " + Ops::Base::ToString(gradStorageShape))
                            .c_str(),
                        "The shapes of max_grad_norm and grad must be the same"),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamWV2RegbaseTiling::CheckShapeAndType()
{
    auto inputShape = tilingContext_->GetInputShape(0);
    OP_CHECK_NULL_WITH_INVALID_INPUT(tilingContext_, inputShape, "var");
    auto inputStorageShape = inputShape->GetStorageShape();

    auto inputDesc = tilingContext_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_INVALID_INPUT(tilingContext_, inputDesc, "var");
    auto inputDtype = inputDesc->GetDataType();
    // check scalar input
    OP_CHECK_IF(CheckScalarInput() != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(tilingContext_->GetNodeName(),
                                       "CheckScalarInput failed; propagate the lower-layer first error."),
                return ge::GRAPH_FAILED);
    // check tensor input
    for (const auto& pair : TENSOR_INDEX_LIST) {
        // 先判空再进入探针 helper：避免 helper 返回失败后消息参数解引用空指针，也保证一次故障只有一个首错。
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
                (string("The shapes of input ") + pair.second + " and var must be the same").c_str()),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(CheckSameDtype(pair.first, inputDtype) != ge::GRAPH_SUCCESS,
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        tilingContext_->GetNodeName(), (string("var and ") + pair.second).c_str(),
                        (ge::TypeUtils::DataTypeToSerialString(inputDtype) + " and " +
                         ge::TypeUtils::DataTypeToSerialString(curDesc->GetDataType()))
                            .c_str(),
                        (string("The dtypes of input ") + pair.second + " and var must be the same").c_str()),
                    return ge::GRAPH_FAILED);
    }
    OP_CHECK_IF(CheckMixAndOptionalInput(inputStorageShape) != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(tilingContext_->GetNodeName(),
                                       "CheckMixAndOptionalInput failed; propagate the lower-layer first error."),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamWV2RegbaseTiling::DoAmsGradTiling(ElewiseBaseTiling& eleBaseTiling, ge::DataType& varDType,
                                                           ge::DataType& gradDType, ge::DataType& stepDType)
{
    uint32_t maxLiveNodeCount = 0;
    uint32_t extraBuffer = 0;
    AscendC::GetPowerTmpBufferFactorSize(false, true, false, sizeof(float), maxLiveNodeCount, extraBuffer);
    ge::graphStatus ret = ge::GRAPH_FAILED;
    amsgrad = static_cast<uint64_t>(ATTR_IS_TRUE);
    if (varDType != ge::DT_FLOAT && stepDType == ge::DT_FLOAT) {
        ret = eleBaseTiling.DoTiling<ApplyAdamWV2AmsGradDAG<half, half, float, float>::OpDag>(
            tiling_->elewiseTiling, extraBuffer, maxLiveNodeCount);
    } else if (varDType != ge::DT_FLOAT && stepDType == ge::DT_INT64) {
        ret = eleBaseTiling.DoTiling<ApplyAdamWV2AmsGradDAG<half, half, int64_t, float>::OpDag>(
            tiling_->elewiseTiling, extraBuffer, maxLiveNodeCount);
    } else if (varDType == ge::DT_FLOAT && gradDType == ge::DT_FLOAT && stepDType == ge::DT_FLOAT) {
        ret = eleBaseTiling.DoTiling<ApplyAdamWV2AmsGradDAG<float, float, float, float>::OpDag>(
            tiling_->elewiseTiling, extraBuffer, maxLiveNodeCount);
    } else if (varDType == ge::DT_FLOAT && gradDType == ge::DT_FLOAT && stepDType == ge::DT_INT64) {
        ret = eleBaseTiling.DoTiling<ApplyAdamWV2AmsGradDAG<float, float, int64_t, float>::OpDag>(
            tiling_->elewiseTiling, extraBuffer, maxLiveNodeCount);
    } else if (varDType == ge::DT_FLOAT && gradDType != ge::DT_FLOAT && stepDType == ge::DT_FLOAT) {
        ret = eleBaseTiling.DoTiling<ApplyAdamWV2AmsGradDAG<float, half, float, float>::OpDag>(
            tiling_->elewiseTiling, extraBuffer, maxLiveNodeCount);
    } else if (varDType == ge::DT_FLOAT && gradDType != ge::DT_FLOAT && stepDType == ge::DT_INT64) {
        ret = eleBaseTiling.DoTiling<ApplyAdamWV2AmsGradDAG<float, half, int64_t, float>::OpDag>(
            tiling_->elewiseTiling, extraBuffer, maxLiveNodeCount);
    } else {
        OP_LOGE_FOR_INVALID_DTYPE(
            tilingContext_->GetNodeName(), "var, grad and step",
            (ge::TypeUtils::DataTypeToSerialString(varDType) + ", " + ge::TypeUtils::DataTypeToSerialString(gradDType) +
             ", " + ge::TypeUtils::DataTypeToSerialString(stepDType))
                .c_str(),
            "fp16, fp32, bf16 for var and grad, fp32 or int64 for step");
        ret = ge::GRAPH_FAILED;
    }
    return ret;
}

ge::graphStatus ApplyAdamWV2RegbaseTiling::DoNormTiling(ElewiseBaseTiling& eleBaseTiling, ge::DataType& varDType,
                                                        ge::DataType& gradDType, ge::DataType& stepDType)
{
    uint32_t maxLiveNodeCount = 0;
    uint32_t extraBuffer = 0;
    AscendC::GetPowerTmpBufferFactorSize(false, true, false, sizeof(float), maxLiveNodeCount, extraBuffer);
    ge::graphStatus ret = ge::GRAPH_FAILED;
    if (varDType != ge::DT_FLOAT && stepDType == ge::DT_FLOAT) {
        ret = eleBaseTiling.DoTiling<ApplyAdamWV2DAG<half, half, float, float>::OpDag>(tiling_->elewiseTiling,
                                                                                       extraBuffer, maxLiveNodeCount);
    } else if (varDType != ge::DT_FLOAT && stepDType == ge::DT_INT64) {
        ret = eleBaseTiling.DoTiling<ApplyAdamWV2DAG<half, half, int64_t, float>::OpDag>(tiling_->elewiseTiling,
                                                                                         extraBuffer, maxLiveNodeCount);
    } else if (varDType == ge::DT_FLOAT && gradDType == ge::DT_FLOAT && stepDType == ge::DT_FLOAT) {
        ret = eleBaseTiling.DoTiling<ApplyAdamWV2DAG<float, float, float, float>::OpDag>(tiling_->elewiseTiling,
                                                                                         extraBuffer, maxLiveNodeCount);
    } else if (varDType == ge::DT_FLOAT && gradDType == ge::DT_FLOAT && stepDType == ge::DT_INT64) {
        ret = eleBaseTiling.DoTiling<ApplyAdamWV2DAG<float, float, int64_t, float>::OpDag>(
            tiling_->elewiseTiling, extraBuffer, maxLiveNodeCount);
    } else if (varDType == ge::DT_FLOAT && gradDType != ge::DT_FLOAT && stepDType == ge::DT_FLOAT) {
        ret = eleBaseTiling.DoTiling<ApplyAdamWV2DAG<float, half, float, float>::OpDag>(tiling_->elewiseTiling,
                                                                                        extraBuffer, maxLiveNodeCount);
    } else if (varDType == ge::DT_FLOAT && gradDType != ge::DT_FLOAT && stepDType == ge::DT_INT64) {
        ret = eleBaseTiling.DoTiling<ApplyAdamWV2DAG<float, half, int64_t, float>::OpDag>(
            tiling_->elewiseTiling, extraBuffer, maxLiveNodeCount);
    } else {
        OP_LOGE_FOR_INVALID_DTYPE(
            tilingContext_->GetNodeName(), "var, grad and step",
            (ge::TypeUtils::DataTypeToSerialString(varDType) + ", " + ge::TypeUtils::DataTypeToSerialString(gradDType) +
             ", " + ge::TypeUtils::DataTypeToSerialString(stepDType))
                .c_str(),
            "fp16, fp32, bf16 for var and grad, fp32 or int64 for step");
        ret = ge::GRAPH_FAILED;
    }
    return ret;
}

ge::graphStatus ApplyAdamWV2RegbaseTiling::DoElewiseTiling()
{
    ElewiseBaseTiling eleBaseTiling(tilingContext_);
    auto varDesc = tilingContext_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_INVALID_INPUT(tilingContext_, varDesc, "var");
    auto gradDesc = tilingContext_->GetInputDesc(3);
    OP_CHECK_NULL_WITH_INVALID_INPUT(tilingContext_, gradDesc, "grad");
    auto stepDesc = tilingContext_->GetInputDesc(4);
    OP_CHECK_NULL_WITH_INVALID_INPUT(tilingContext_, stepDesc, "step");

    ge::DataType varDType = varDesc->GetDataType();
    ge::DataType gradDType = gradDesc->GetDataType();
    ge::DataType stepDType = stepDesc->GetDataType();
    ge::graphStatus ret = ge::GRAPH_FAILED;
    if (amsgradAttr_) {
        ret = DoAmsGradTiling(eleBaseTiling, varDType, gradDType, stepDType);
    } else {
        ret = DoNormTiling(eleBaseTiling, varDType, gradDType, stepDType);
    }
    return ret;
}

ge::graphStatus ApplyAdamWV2RegbaseTiling::GetAttributes()
{
    auto attrs = tilingContext_->GetAttrs();
    OP_CHECK_NULL_EXEC_FAILURE(tilingContext_, attrs, "attrs is null in GetAttributes");

    const float* lr = attrs->GetAttrPointer<float>(0);
    lrAttr_ = lr != nullptr ? *lr : ATTR_INIT_VALUE;

    const float* beta1 = attrs->GetAttrPointer<float>(1);
    beta1Attr_ = beta1 != nullptr ? *beta1 : ATTR_INIT_VALUE;

    const float* beta2 = attrs->GetAttrPointer<float>(2);
    beta2Attr_ = beta2 != nullptr ? *beta2 : ATTR_INIT_VALUE;

    const float* weightDecay = attrs->GetAttrPointer<float>(3);
    weightDecayAttr_ = weightDecay != nullptr ? *weightDecay : ATTR_INIT_VALUE;

    const float* eps = attrs->GetAttrPointer<float>(4);
    epsAttr_ = eps != nullptr ? *eps : EPS_INIT_VALUE;

    const bool* amsgradAttr = attrs->GetAttrPointer<bool>(5);
    amsgradAttr_ = amsgradAttr != nullptr ? *amsgradAttr : false;

    const bool* maximizeAttr = attrs->GetAttrPointer<bool>(6);
    maximizeAttr_ = maximizeAttr != nullptr ? *maximizeAttr : false;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamWV2RegbaseTiling::RunTiling()
{
    if (tilingContext_ == nullptr) {
        return ReportTilingExecutionFailure(K_OP_NAME, "TilingContext is nullptr in RunTiling");
    }
    OP_CHECK_IF(GetAttributes() != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(tilingContext_->GetNodeName(),
                                       "GetAttributes failed; propagate the lower-layer first error."),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(CheckShapeAndType() != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(tilingContext_->GetNodeName(),
                                       "CheckShapeAndType failed; propagate the lower-layer first error."),
                return ge::GRAPH_FAILED);

    tiling_ = tilingContext_->GetTilingData<ApplyAdamWV2RegbaseTilingData>();
    OP_CHECK_NULL_EXEC_FAILURE(tilingContext_, tiling_, "tiling data is null in RunTiling");
    OP_CHECK_IF(DoElewiseTiling() != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(tilingContext_->GetNodeName(),
                                       "DoElewiseTiling failed; propagate the lower-layer first error."),
                return ge::GRAPH_FAILED);
    return SetTilingData();
}
} // namespace optiling
