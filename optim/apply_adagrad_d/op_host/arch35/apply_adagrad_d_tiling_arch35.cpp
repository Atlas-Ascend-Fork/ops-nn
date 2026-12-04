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
 * \file apply_adagrad_d_tiling_arch35.cpp
 * \brief
 */

#include <graph/utils/type_utils.h>
#include <iostream>
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "optim/apply_adagrad_d/op_kernel/arch35/apply_adagrad_d_dag.h"
#include "optim/apply_adagrad_d/op_kernel/arch35/apply_adagrad_d_tiling_key.h"
#include "apply_adagrad_d_tiling_arch35.h"
#include "op_host/tiling_base.h"
#include "error_util.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "atvoss/elewise/elewise_tiling.h"

using namespace ge;
using namespace ApplyAdagradDTilingData;

namespace optiling {
const int32_t VAR_INDEX = 0;
const int32_t ACCUM_INDEX = 1;
const int32_t LR_INDEX = 2;
const int32_t GRAD_INDEX = 3;
const int32_t INPUT_NUM = 4;
const int32_t OUTPUT_NUM = 2;
constexpr const char* K_OP_NAME = "ApplyAdagradD";
constexpr const char* kInputNames[] = {"var", "accum", "lr", "grad"};
constexpr const char* kOutputNames[] = {"var", "accum"};

const gert::Shape g_vec_1_shape = {1};
/**
 * Ensure that the returned shape is non-scalar.
 * When the dim num of shape is 0, this shape is considered to express a scalar.
 * This function returns the original shape when it receives a non-scalar shape,
 * and returns the vector shape that returns a {1} when it receives a scalar shape
 * @param in_shape input shape
 * @return non-scalar shape
 */
inline const gert::Shape& EnsureNotScalar(const gert::Shape& in_shape)
{
    if (in_shape.IsScalar()) {
        return g_vec_1_shape;
    }
    return in_shape;
}

ge::graphStatus ApplyAdagradDTiling::SetTilingData()
{
    OP_LOGD(tilingContext_->GetNodeName(), "Enter SetTilingData");
    schMode = tiling_->baseTiling.scheMode;
    const uint64_t tilingKey = GET_TPL_TILING_KEY(schMode, updateSlots);
    OP_LOGD(tilingContext_->GetNodeName(), "[TilingData] : tilingKey=%lu", tilingKey);
    tilingContext_->SetTilingKey(tilingKey);
    tilingContext_->SetBlockDim(tiling_->baseTiling.blockNum);

    auto rawTilingData = tilingContext_->GetRawTilingData();
    OP_CHECK_NULL_EXEC_FAILURE(tilingContext_, rawTilingData, "raw tiling data is null in SetTilingData");

    size_t* currentWorkspace = tilingContext_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_EXEC_FAILURE(tilingContext_, currentWorkspace, "workspace sizes is null in SetTilingData");
    fe::PlatFormInfos* platformInfoPtr = tilingContext_->GetPlatformInfo();
    OP_CHECK_NULL_EXEC_FAILURE(tilingContext_, platformInfoPtr, "platform info is null in SetTilingData");
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    currentWorkspace[0] = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdagradDTiling::CheckDtype()
{
    auto varDesc = tilingContext_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_INVALID_INPUT(tilingContext_, varDesc, kInputNames[VAR_INDEX]);

    this->varDtype_ = varDesc->GetDataType();

    for (int32_t inputIdx = ACCUM_INDEX; inputIdx < INPUT_NUM; inputIdx++) {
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

ge::graphStatus ApplyAdagradDTiling::CheckIsScalar(int32_t inputIdx)
{
    auto inputShape = tilingContext_->GetInputShape(inputIdx);
    // 必选输入 shape 缺失按 EZ0004 首报；返回 graphStatus 而非 bool，避免 GRAPH_FAILED 隐式转 true 放行。
    OP_CHECK_NULL_WITH_INVALID_INPUT(tilingContext_, inputShape, kInputNames[inputIdx]);
    auto storageShape = inputShape->GetStorageShape();
    if (storageShape.IsScalar() || storageShape.GetShapeSize() == 1) {
        return ge::GRAPH_SUCCESS;
    }
    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(tilingContext_->GetNodeName(), kInputNames[inputIdx],
                                          Ops::Base::ToString(storageShape).c_str(),
                                          "Input must be a scalar or a tensor with one element");
    return ge::GRAPH_FAILED;
}

ge::graphStatus ApplyAdagradDTiling::CheckShape()
{
    if (CheckIsScalar(LR_INDEX) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    auto varStorageShape = tilingContext_->GetInputShape(VAR_INDEX);
    OP_CHECK_NULL_WITH_INVALID_INPUT(tilingContext_, varStorageShape, kInputNames[VAR_INDEX]);
    auto accumStorageShape = tilingContext_->GetInputShape(ACCUM_INDEX);
    OP_CHECK_NULL_WITH_INVALID_INPUT(tilingContext_, accumStorageShape, kInputNames[ACCUM_INDEX]);
    auto gradStorageShape = tilingContext_->GetInputShape(GRAD_INDEX);
    OP_CHECK_NULL_WITH_INVALID_INPUT(tilingContext_, gradStorageShape, kInputNames[GRAD_INDEX]);
    const gert::Shape& varShape = EnsureNotScalar(varStorageShape->GetStorageShape());
    const gert::Shape& accumShape = EnsureNotScalar(accumStorageShape->GetStorageShape());
    const gert::Shape& gradShape = EnsureNotScalar(gradStorageShape->GetStorageShape());

    if (varShape != accumShape || varShape != gradShape) {
        std::string varShapeStr = Ops::Base::ToString(varShape);
        std::string accumShapeStr = Ops::Base::ToString(accumShape);
        std::string gradShapeStr = Ops::Base::ToString(gradShape);
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(tilingContext_->GetNodeName(), "var, accum and grad",
                                               (varShapeStr + ", " + accumShapeStr + " and " + gradShapeStr).c_str(),
                                               "The shapes of var, accum and grad should be the same");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdagradDTiling::DoUpdateSlotsTiling()
{
    ElewiseBaseTiling eleBaseTiling(tilingContext_);
    updateSlots = static_cast<uint64_t>(UPDATE_SLOTS_TPL_TRUE);
    // ElewiseBaseTiling::DoTiling 内部已产生首错，本层仅补 PLOG 并透传，不重复上报。
    if (this->varDtype_ == ge::DT_FLOAT16) {
        OP_CHECK_IF(eleBaseTiling.DoTiling<ApplyAdagradDOp::ApplyAdagradDUpdateSlots<half>::OpDag>(
                        tiling_->baseTiling) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(tilingContext_->GetNodeName(),
                                           "DoTiling failed for fp16 with update_slots; propagate the lower-layer "
                                           "first error."),
                    return ge::GRAPH_FAILED);
    } else if (this->varDtype_ == ge::DT_BF16) {
        OP_CHECK_IF(eleBaseTiling.DoTiling<ApplyAdagradDOp::ApplyAdagradDUpdateSlots<bfloat16_t>::OpDag>(
                        tiling_->baseTiling) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(tilingContext_->GetNodeName(),
                                           "DoTiling failed for bf16 with update_slots; propagate the lower-layer "
                                           "first error."),
                    return ge::GRAPH_FAILED);
    } else if (this->varDtype_ == ge::DT_FLOAT) {
        OP_CHECK_IF(eleBaseTiling.DoTiling<ApplyAdagradDOp::ApplyAdagradDUpdateSlots<float>::OpDag>(
                        tiling_->baseTiling) != ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(tilingContext_->GetNodeName(),
                                           "DoTiling failed for fp32 with update_slots; propagate the lower-layer "
                                           "first error."),
                    return ge::GRAPH_FAILED);
    } else {
        OP_LOGE_FOR_INVALID_DTYPE(tilingContext_->GetNodeName(), "var", Ops::Base::ToString(this->varDtype_).c_str(),
                                  "fp16, bf16 or fp32");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdagradDTiling::DoNonUpdateSlotsTiling()
{
    ElewiseBaseTiling eleBaseTiling(tilingContext_);
    updateSlots = static_cast<uint64_t>(UPDATE_SLOTS_TPL_FALSE);
    // ElewiseBaseTiling::DoTiling 内部已产生首错，本层仅补 PLOG 并透传，不重复上报。
    if (this->varDtype_ == ge::DT_FLOAT16) {
        OP_CHECK_IF(eleBaseTiling.DoTiling<ApplyAdagradDOp::ApplyAdagradD<half>::OpDag>(tiling_->baseTiling) !=
                        ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(tilingContext_->GetNodeName(),
                                           "DoTiling failed for fp16 without update_slots; propagate the lower-layer "
                                           "first error."),
                    return ge::GRAPH_FAILED);
    } else if (this->varDtype_ == ge::DT_BF16) {
        OP_CHECK_IF(eleBaseTiling.DoTiling<ApplyAdagradDOp::ApplyAdagradD<bfloat16_t>::OpDag>(tiling_->baseTiling) !=
                        ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(tilingContext_->GetNodeName(),
                                           "DoTiling failed for bf16 without update_slots; propagate the lower-layer "
                                           "first error."),
                    return ge::GRAPH_FAILED);
    } else if (this->varDtype_ == ge::DT_FLOAT) {
        OP_CHECK_IF(eleBaseTiling.DoTiling<ApplyAdagradDOp::ApplyAdagradD<float>::OpDag>(tiling_->baseTiling) !=
                        ge::GRAPH_SUCCESS,
                    OP_LOGE_WITHOUT_REPORT(tilingContext_->GetNodeName(),
                                           "DoTiling failed for fp32 without update_slots; propagate the lower-layer "
                                           "first error."),
                    return ge::GRAPH_FAILED);
    } else {
        OP_LOGE_FOR_INVALID_DTYPE(tilingContext_->GetNodeName(), "var", Ops::Base::ToString(this->varDtype_).c_str(),
                                  "fp16, bf16 or fp32");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdagradDTiling::RunTiling()
{
    // CheckDtype/CheckShape 在根因层已正式首报，本层只透传返回值，不再追加错误码。
    if (CheckDtype() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckShape() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // FR-001 fix: early return for empty tensors (no kernel launch needed)
    auto varStorageShape = tilingContext_->GetInputShape(VAR_INDEX);
    OP_CHECK_NULL_WITH_INVALID_INPUT(tilingContext_, varStorageShape, kInputNames[VAR_INDEX]);
    const gert::Shape& varShape = EnsureNotScalar(varStorageShape->GetStorageShape());
    if (varShape.GetShapeSize() == 0) {
        return ge::GRAPH_SUCCESS;
    }

    auto attrs = tilingContext_->GetAttrs();
    OP_CHECK_NULL_EXEC_FAILURE(tilingContext_, attrs, "attrs is null in RunTiling");

    const bool* updateSlotsAttr = attrs->GetAttrPointer<bool>(0);
    updateSlots_ = updateSlotsAttr != nullptr ? *updateSlotsAttr : true;
    tiling_ = tilingContext_->GetTilingData<ApplyAdagradDTilingDataStruct>();
    OP_CHECK_NULL_EXEC_FAILURE(tilingContext_, tiling_, "tiling data is null in RunTiling");
    if (updateSlots_) {
        if (DoUpdateSlotsTiling() != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    } else {
        if (DoNonUpdateSlotsTiling() != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    return SetTilingData();
}

static ge::graphStatus TilingForApplyAdagradD(gert::TilingContext* context)
{
    OP_LOGD("ApplyAdagradDTiling", "Enter TilingForApplyAdagradD");
    if (context == nullptr) {
        return ReportTilingExecutionFailure(K_OP_NAME, "TilingContext is nullptr in TilingForApplyAdagradD");
    }

    auto compileInfo = reinterpret_cast<const ApplyAdagradDCompileInfo*>(context->GetCompileInfo());
    OP_CHECK_NULL_EXEC_FAILURE(context, compileInfo, "compile info is null in TilingForApplyAdagradD");
    OP_LOGD("ApplyAdagradDTiling", "Enter ApplyAdagradD Elewise DAG Tiling");
    ApplyAdagradDTiling tiling(context);
    return tiling.RunTiling();
}

static ge::graphStatus TilingPrepareForElewiseApplyAdagradD(gert::TilingParseContext* context)
{
    auto compileInfoPtr = context->GetCompiledInfo<ApplyAdagradDCompileInfo>();
    OP_CHECK_NULL_EXEC_FAILURE(context, compileInfoPtr, "compile info is null in TilingParse");
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_EXEC_FAILURE(context, platformInfoPtr, "platform info is null in TilingParse");
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ApplyAdagradD)
    .Tiling(TilingForApplyAdagradD)
    .TilingParse<ApplyAdagradDCompileInfo>(TilingPrepareForElewiseApplyAdagradD);
} // namespace optiling
