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
 * \file inplace_apply_adagrad_tiling_arch35.cpp
 * \brief
 */

#include <graph/utils/type_utils.h>
#include <iostream>
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "optim/inplace_apply_adagrad/op_kernel/arch35/inplace_apply_adagrad_dag.h"
#include "optim/inplace_apply_adagrad/op_kernel/arch35/inplace_apply_adagrad_tiling_key.h"
#include "inplace_apply_adagrad_tiling_arch35.h"
#include "op_host/tiling_base.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "atvoss/elewise/elewise_tiling.h"

using namespace ge;
using namespace InplaceApplyAdagradTilingData;

namespace optiling {
const int32_t VAR_INDEX = 0;
const int32_t ACCUM_INDEX = 1;
const int32_t LR_INDEX = 2;
const int32_t GRAD_INDEX = 3;
const int32_t INPUT_NUM = 4;
const int32_t OUTPUT_NUM = 2;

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

ge::graphStatus InplaceApplyAdagradTiling::SetTilingData()
{
    OP_LOGD(tilingContext_->GetNodeName(), "Enter SetTilingData");
    schMode = tiling_->baseTiling.scheMode;
    const uint64_t tilingKey = GET_TPL_TILING_KEY(schMode, updateSlots);
    OP_LOGD(tilingContext_->GetNodeName(), "[TilingData] : tilingKey=%lu", tilingKey);
    tilingContext_->SetTilingKey(tilingKey);
    tilingContext_->SetBlockDim(tiling_->baseTiling.blockNum);

    auto rawTilingData = tilingContext_->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, rawTilingData);

    size_t* currentWorkspace = tilingContext_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, currentWorkspace);
    if (tiling_->baseTiling.dim0 == 0) {
        currentWorkspace[0] = 0;
        return ge::GRAPH_SUCCESS;
    }
    fe::PlatFormInfos* platformInfoPtr = tilingContext_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    currentWorkspace[0] = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InplaceApplyAdagradTiling::CheckDtype()
{
    auto varDesc = tilingContext_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, varDesc);

    this->varDtype_ = varDesc->GetDataType();
    static const char* kInputNames[] = {"var", "accum", "lr", "grad"};
    static const char* kOutputNames[] = {"var", "accum"};

    for (int32_t inputIdx = ACCUM_INDEX; inputIdx < INPUT_NUM; inputIdx++) {
        auto inputDesc = tilingContext_->GetInputDesc(inputIdx);
        OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputDesc);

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
        OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, outputDesc);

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

bool InplaceApplyAdagradTiling::CheckIsScalar(int32_t inputIdx)
{
    auto inputShape = tilingContext_->GetInputShape(inputIdx);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputShape);
    auto storageShape = inputShape->GetStorageShape();
    if (storageShape.IsScalar() || storageShape.GetShapeSize() == 1) {
        return true;
    }
    return false;
}

ge::graphStatus InplaceApplyAdagradTiling::CheckShape()
{
    OP_CHECK_IF(!CheckIsScalar(LR_INDEX), OP_LOGE(tilingContext_->GetNodeName(), "Input lr must be a scalar."),
                return ge::GRAPH_FAILED);
    auto varStorageShape = tilingContext_->GetInputShape(VAR_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, varStorageShape);
    auto accumStorageShape = tilingContext_->GetInputShape(ACCUM_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, accumStorageShape);
    auto gradStorageShape = tilingContext_->GetInputShape(GRAD_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, gradStorageShape);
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

ge::graphStatus InplaceApplyAdagradTiling::DoUpdateSlotsTiling()
{
    ElewiseBaseTiling eleBaseTiling(tilingContext_);
    if (this->varDtype_ == ge::DT_FLOAT16) {
        OP_CHECK_IF(eleBaseTiling.DoTiling<InplaceApplyAdagradOp::InplaceApplyAdagradUpdateSlots<half>::OpDag>(
                        tiling_->baseTiling) != ge::GRAPH_SUCCESS,
                    OP_LOGE(tilingContext_->GetNodeName(), "Do tiling failed for fp16/bf16 with updates_slots"),
                    return ge::GRAPH_FAILED);
    } else if (this->varDtype_ == ge::DT_BF16) {
        OP_CHECK_IF(eleBaseTiling.DoTiling<InplaceApplyAdagradOp::InplaceApplyAdagradUpdateSlots<bfloat16_t>::OpDag>(
                        tiling_->baseTiling) != ge::GRAPH_SUCCESS,
                    OP_LOGE(tilingContext_->GetNodeName(), "Do tiling failed for fp16/bf16 with updates_slots"),
                    return ge::GRAPH_FAILED);
    } else if (this->varDtype_ == ge::DT_FLOAT) {
        OP_CHECK_IF(eleBaseTiling.DoTiling<InplaceApplyAdagradOp::InplaceApplyAdagradUpdateSlots<float>::OpDag>(
                        tiling_->baseTiling) != ge::GRAPH_SUCCESS,
                    OP_LOGE(tilingContext_->GetNodeName(), "Do tiling failed for fp32 with updates_slots"),
                    return ge::GRAPH_FAILED);
    } else {
        OP_LOGE_FOR_INVALID_DTYPE(tilingContext_->GetNodeName(), "var", Ops::Base::ToString(this->varDtype_).c_str(),
                                  "fp16, bf16 or fp32");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InplaceApplyAdagradTiling::DoNonUpdateSlotsTiling()
{
    ElewiseBaseTiling eleBaseTiling(tilingContext_);
    if (this->varDtype_ == ge::DT_FLOAT16) {
        OP_CHECK_IF(eleBaseTiling.DoTiling<InplaceApplyAdagradOp::InplaceApplyAdagrad<half>::OpDag>(
                        tiling_->baseTiling) != ge::GRAPH_SUCCESS,
                    OP_LOGE(tilingContext_->GetNodeName(), "Do tiling failed for fp16."), return ge::GRAPH_FAILED);
    } else if (this->varDtype_ == ge::DT_BF16) {
        OP_CHECK_IF(eleBaseTiling.DoTiling<InplaceApplyAdagradOp::InplaceApplyAdagrad<bfloat16_t>::OpDag>(
                        tiling_->baseTiling) != ge::GRAPH_SUCCESS,
                    OP_LOGE(tilingContext_->GetNodeName(), "Do tiling failed for bf16."), return ge::GRAPH_FAILED);
    } else if (this->varDtype_ == ge::DT_FLOAT) {
        OP_CHECK_IF(eleBaseTiling.DoTiling<InplaceApplyAdagradOp::InplaceApplyAdagrad<float>::OpDag>(
                        tiling_->baseTiling) != ge::GRAPH_SUCCESS,
                    OP_LOGE(tilingContext_->GetNodeName(), "Do tiling failed for fp32."), return ge::GRAPH_FAILED);
    } else {
        OP_LOGE_FOR_INVALID_DTYPE(tilingContext_->GetNodeName(), "var", Ops::Base::ToString(this->varDtype_).c_str(),
                                  "fp16, bf16 or fp32");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InplaceApplyAdagradTiling::RunTiling()
{
    OP_CHECK_IF(CheckDtype() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext_->GetNodeName(), "Dtype check failed."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(CheckShape() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext_->GetNodeName(), "Shape check failed."),
                return ge::GRAPH_FAILED);

    auto attrs = tilingContext_->GetAttrs();
    const bool* updateSlotsAttr = attrs == nullptr ? nullptr : attrs->GetAttrPointer<bool>(0);
    updateSlots = (updateSlotsAttr == nullptr || *updateSlotsAttr) ? UPDATE_SLOTS_TPL_TRUE : UPDATE_SLOTS_TPL_FALSE;
    tiling_ = tilingContext_->GetTilingData<InplaceApplyAdagradTilingDataStruct>();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, tiling_);

    // ATVOSS rejects zero dimensions. Emit a single idle block with the normal template key.
    auto varStorageShape = tilingContext_->GetInputShape(VAR_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, varStorageShape);
    if (EnsureNotScalar(varStorageShape->GetStorageShape()).GetShapeSize() == 0) {
        auto& base = tiling_->baseTiling;
        base = {};
        base.coreNum = 1;
        base.blockNum = 1;
        base.scheMode = ELEMENTWISE_TPL_SCH_MODE_0;
        return SetTilingData();
    }
    if (updateSlots == UPDATE_SLOTS_TPL_TRUE) {
        OP_CHECK_IF(DoUpdateSlotsTiling() != ge::GRAPH_SUCCESS,
                    OP_LOGE(tilingContext_->GetNodeName(), "Do tiling failed for update slots."),
                    return ge::GRAPH_FAILED);
    } else {
        OP_CHECK_IF(DoNonUpdateSlotsTiling() != ge::GRAPH_SUCCESS,
                    OP_LOGE(tilingContext_->GetNodeName(), "Do tiling failed for non-update slots."),
                    return ge::GRAPH_FAILED);
    }
    return SetTilingData();
}

static ge::graphStatus TilingForInplaceApplyAdagrad(gert::TilingContext* context)
{
    OP_LOGD("InplaceApplyAdagradTiling", "Enter TilingForInplaceApplyAdagrad");
    if (context == nullptr) {
        OP_LOGE("InplaceApplyAdagradTiling", "Tiling context is null");
        return ge::GRAPH_FAILED;
    }

    auto compileInfo = reinterpret_cast<const InplaceApplyAdagradCompileInfo*>(context->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    OP_LOGD("InplaceApplyAdagradTiling", "Enter InplaceApplyAdagrad Elewise DAG Tiling");
    InplaceApplyAdagradTiling tiling(context);
    return tiling.RunTiling();
}

static ge::graphStatus TilingPrepareForElewiseInplaceApplyAdagrad(gert::TilingParseContext* context)
{
    auto compileInfoPtr = context->GetCompiledInfo<InplaceApplyAdagradCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(InplaceApplyAdagrad)
    .Tiling(TilingForInplaceApplyAdagrad)
    .TilingParse<InplaceApplyAdagradCompileInfo>(TilingPrepareForElewiseInplaceApplyAdagrad);
} // namespace optiling
