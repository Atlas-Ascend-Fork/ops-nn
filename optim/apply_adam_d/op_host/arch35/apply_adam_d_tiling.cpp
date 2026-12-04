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
 * \file apply_adam_d_tiling.cpp
 * \brief
 */
#include "apply_adam_d_tiling.h"
#include <graph/utils/type_utils.h>
#include "platform/platform_ascendc.h"
#include "error_util.h"
#include "log/log.h"
#include "register/tilingdata_base.h"
#include "register/op_impl_registry.h"
#include "../../op_kernel/arch35/apply_adam_d_dag.h"
#include "../../op_kernel/arch35/apply_adam_d_tiling_struct.h"

#include <iostream>

using namespace ge;

namespace optiling {

constexpr int32_t VAR_INDEX = 0;
constexpr int32_t M_INDEX = 1;
constexpr int32_t V_INDEX = 2;
constexpr int32_t BETA1_POWER_INDEX = 3;
constexpr int32_t BETA2_POWER_INDEX = 4;
constexpr int32_t LR_INDEX = 5;
constexpr int32_t BETA1_INDEX = 6;
constexpr int32_t BETA2_INDEX = 7;
constexpr int32_t EPSILON_INDEX = 8;
constexpr int32_t GRAD_INDEX = 9;
constexpr int32_t INPUT_NUM = 10;
constexpr int32_t VAR_OUT_INDEX = 0;
constexpr int32_t M_OUT_INDEX = 1;
constexpr int32_t V_OUT_INDEX = 2;
constexpr int32_t OUTPUT_NUM = 3;
constexpr const char* kInputNames[] = {"var", "m",     "v",     "beta1_power", "beta2_power",
                                       "lr",  "beta1", "beta2", "epsilon",     "grad"};
constexpr const char* kOutputNames[] = {"var", "m", "v"};
constexpr const char* K_OP_NAME = "ApplyAdamD";

class ApplyAdamDTiling {
public:
    explicit ApplyAdamDTiling(gert::TilingContext* context) : tilingContext_(context) {};

    ge::graphStatus RunTiling();
    ApplyAdamDTilingData* tiling_ = nullptr;

protected:
    ge::graphStatus SetTilingData();
    ge::graphStatus CheckShape();
    ge::graphStatus CheckDtype();

private:
    ge::DataType varDtype_ = ge::DT_FLOAT16;
    gert::TilingContext* tilingContext_;

    bool useLocking_ = false;
    bool useNesterov_ = false;
};

ge::graphStatus ApplyAdamDTiling::SetTilingData()
{
    OP_LOGD(tilingContext_->GetNodeName(), "Enter SetTilingData");

    tiling_->useLocking = useLocking_;
    tiling_->useNesterov = useNesterov_;

    auto rawTilingData = tilingContext_->GetRawTilingData();
    OP_CHECK_NULL_EXEC_FAILURE(tilingContext_, rawTilingData, "raw tiling data is null in SetTilingData");

    size_t* currentWorkspace = tilingContext_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_EXEC_FAILURE(tilingContext_, currentWorkspace, "workspace sizes is null in SetTilingData");
    fe::PlatFormInfos* platformInfoPtr = tilingContext_->GetPlatformInfo();
    OP_CHECK_NULL_EXEC_FAILURE(tilingContext_, platformInfoPtr, "platform info is null in SetTilingData");
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    currentWorkspace[0] = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());

    if (this->varDtype_ == ge::DT_FLOAT16) {
        tilingContext_->SetTilingKey(101UL);
    } else if (this->varDtype_ == ge::DT_BF16) {
        tilingContext_->SetTilingKey(102UL);
    } else {
        tilingContext_->SetTilingKey(103UL);
    }

    tilingContext_->SetBlockDim(tiling_->baseTiling.blockNum);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamDTiling::CheckDtype()
{
    auto varDesc = tilingContext_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_INVALID_INPUT(tilingContext_, varDesc, kInputNames[VAR_INDEX]);

    this->varDtype_ = varDesc->GetDataType();

    for (int32_t inputIdx = M_INDEX; inputIdx < INPUT_NUM; inputIdx++) {
        auto inputDesc = tilingContext_->GetInputDesc(inputIdx);
        OP_CHECK_NULL_WITH_INVALID_INPUT(tilingContext_, inputDesc, kInputNames[inputIdx]);

        auto curDtype = inputDesc->GetDataType();
        if (curDtype != varDtype_) {
            std::string paramNames = std::string(kInputNames[inputIdx]) + " and var";
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                tilingContext_->GetNodeName(), paramNames.c_str(),
                (Ops::Base::ToString(curDtype) + " and " + Ops::Base::ToString(varDtype_)).c_str(),
                "Their dtypes should be the same");
            return ge::GRAPH_FAILED;
        }
    }

    for (int32_t outputIdx = 0; outputIdx < OUTPUT_NUM; outputIdx++) {
        auto outputDesc = tilingContext_->GetOutputDesc(outputIdx);
        OP_CHECK_NULL_WITH_INVALID_INPUT(tilingContext_, outputDesc, kOutputNames[outputIdx]);

        auto curDtype = outputDesc->GetDataType();
        if (curDtype != varDtype_) {
            std::string paramNames = std::string(kOutputNames[outputIdx]) +
                                     "(output parameter) and var(input parameter)";
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                tilingContext_->GetNodeName(), paramNames.c_str(),
                (Ops::Base::ToString(curDtype) + " and " + Ops::Base::ToString(varDtype_)).c_str(),
                "Their dtypes should be the same");
            return ge::GRAPH_FAILED;
        }
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamDTiling::CheckShape()
{
    const auto* varShapePtr = tilingContext_->GetInputShape(VAR_INDEX);
    OP_CHECK_IF(varShapePtr == nullptr,
                OP_LOGE_WITH_INVALID_INPUT(tilingContext_->GetNodeName(), kInputNames[VAR_INDEX]),
                return ge::GRAPH_FAILED);
    const auto& varShape = varShapePtr->GetStorageShape();

    constexpr int32_t tensorInputs[] = {M_INDEX, V_INDEX, GRAD_INDEX};
    for (int32_t inputIdx : tensorInputs) {
        const auto* inputShape = tilingContext_->GetInputShape(inputIdx);
        OP_CHECK_IF(inputShape == nullptr,
                    OP_LOGE_WITH_INVALID_INPUT(tilingContext_->GetNodeName(), kInputNames[inputIdx]),
                    return ge::GRAPH_FAILED);
        const auto& shape = inputShape->GetStorageShape();
        if (shape != varShape) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(tilingContext_->GetNodeName(), kInputNames[inputIdx],
                                                  Ops::Base::ToString(shape).c_str(),
                                                  "Expected the same shape as input var");
            return ge::GRAPH_FAILED;
        }
    }

    constexpr int32_t scalarInputs[] = {BETA1_POWER_INDEX, BETA2_POWER_INDEX, LR_INDEX,
                                        BETA1_INDEX,       BETA2_INDEX,       EPSILON_INDEX};
    for (int32_t inputIdx : scalarInputs) {
        const auto* inputShape = tilingContext_->GetInputShape(inputIdx);
        OP_CHECK_IF(inputShape == nullptr,
                    OP_LOGE_WITH_INVALID_INPUT(tilingContext_->GetNodeName(), kInputNames[inputIdx]),
                    return ge::GRAPH_FAILED);
        const auto& shape = inputShape->GetStorageShape();
        if (!shape.IsScalar() && shape.GetShapeSize() != 1) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(tilingContext_->GetNodeName(), kInputNames[inputIdx],
                                                  Ops::Base::ToString(shape).c_str(),
                                                  "Expected a scalar or a tensor with one element");
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamDTiling::RunTiling()
{
    ElewiseBaseTiling eleBaseTiling(tilingContext_);
    tiling_ = tilingContext_->GetTilingData<ApplyAdamDTilingData>();

    OP_CHECK_NULL_EXEC_FAILURE(tilingContext_, tiling_, "tiling data is null in RunTiling");
    // CheckDtype/CheckShape 在根因层已正式首报，本层只透传返回值，不再追加错误码。
    if (CheckDtype() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckShape() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    auto attrs = tilingContext_->GetAttrs();
    OP_CHECK_NULL_EXEC_FAILURE(tilingContext_, attrs, "attrs is null in RunTiling");

    const bool* useLockingAttr = attrs->GetAttrPointer<bool>(0);
    useLocking_ = useLockingAttr != nullptr ? *useLockingAttr : false;

    const bool* useNesterovAttr = attrs->GetAttrPointer<bool>(1);
    useNesterov_ = useNesterovAttr != nullptr ? *useNesterovAttr : false;

    // ElewiseBaseTiling::DoTiling 内部已产生首错，本层仅补 PLOG 并透传，不重复上报。
    if (useNesterov_) {
        if (this->varDtype_ == ge::DT_FLOAT16 || this->varDtype_ == ge::DT_BF16) {
            OP_CHECK_IF(eleBaseTiling.DoTiling<ApplyAdamDDagFusionNesterov<half>::OpDag>(tiling_->baseTiling) !=
                            ge::GRAPH_SUCCESS,
                        OP_LOGE_WITHOUT_REPORT(tilingContext_->GetNodeName(),
                                               "DoTiling failed for fp16/bf16 with nesterov; propagate the "
                                               "lower-layer first error."),
                        return ge::GRAPH_FAILED);
        } else if (this->varDtype_ == ge::DT_FLOAT) {
            OP_CHECK_IF(eleBaseTiling.DoTiling<ApplyAdamDDagFusionNesterov<float>::OpDag>(tiling_->baseTiling) !=
                            ge::GRAPH_SUCCESS,
                        OP_LOGE_WITHOUT_REPORT(tilingContext_->GetNodeName(),
                                               "DoTiling failed for fp32 with nesterov; propagate the lower-layer "
                                               "first error."),
                        return ge::GRAPH_FAILED);
        } else {
            OP_LOGE_FOR_INVALID_DTYPE(tilingContext_->GetNodeName(), "var (nesterov)",
                                      Ops::Base::ToString(this->varDtype_).c_str(), "fp16, bf16 or fp32");
            return ge::GRAPH_FAILED;
        }
    } else {
        if (this->varDtype_ == ge::DT_FLOAT16 || this->varDtype_ == ge::DT_BF16) {
            OP_CHECK_IF(
                eleBaseTiling.DoTiling<ApplyAdamDDagFusion<half>::OpDag>(tiling_->baseTiling) != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(tilingContext_->GetNodeName(),
                                       "DoTiling failed for fp16/bf16 without nesterov; propagate the lower-layer "
                                       "first error."),
                return ge::GRAPH_FAILED);
        } else if (this->varDtype_ == ge::DT_FLOAT) {
            OP_CHECK_IF(
                eleBaseTiling.DoTiling<ApplyAdamDDagFusion<float>::OpDag>(tiling_->baseTiling) != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(tilingContext_->GetNodeName(),
                                       "DoTiling failed for fp32 without nesterov; propagate the lower-layer first "
                                       "error."),
                return ge::GRAPH_FAILED);
        } else {
            OP_LOGE_FOR_INVALID_DTYPE(tilingContext_->GetNodeName(), "var (non-nesterov)",
                                      Ops::Base::ToString(this->varDtype_).c_str(), "fp16, bf16 or fp32");
            return ge::GRAPH_FAILED;
        }
    }

    return SetTilingData();
}

static ge::graphStatus TilingPrepareForApplyAdamD(gert::TilingParseContext* context)
{
    auto compileInfoPtr = context->GetCompiledInfo<ApplyAdamDCompileInfo>();
    OP_CHECK_NULL_EXEC_FAILURE(context, compileInfoPtr, "compile info is null in TilingParse");
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_EXEC_FAILURE(context, platformInfoPtr, "platform info is null in TilingParse");
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingForApplyAdamD(gert::TilingContext* context)
{
    OP_LOGD("ApplyAdamDTiling", "Enter TilingForApplyAdamD");
    if (context == nullptr) {
        return ReportTilingExecutionFailure(K_OP_NAME, "TilingContext is nullptr in TilingForApplyAdamD");
    }

    auto compileInfo = static_cast<const ApplyAdamDCompileInfo*>(context->GetCompileInfo());
    OP_CHECK_NULL_EXEC_FAILURE(context, compileInfo, "compile info is null in TilingForApplyAdamD");

    OP_LOGD("ApplyAdamDTiling", "Enter new ApplyAdamDTiling");
    ApplyAdamDTiling tiling(context);
    return tiling.RunTiling();
}

IMPL_OP_OPTILING(ApplyAdamD).Tiling(TilingForApplyAdamD).TilingParse<ApplyAdamDCompileInfo>(TilingPrepareForApplyAdamD);
} // namespace optiling
