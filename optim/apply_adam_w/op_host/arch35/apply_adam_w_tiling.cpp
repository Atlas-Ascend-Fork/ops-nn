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
 * \file apply_adam_w_tiling.cpp
 * \brief
 */
#include <iostream>
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include <graph/utils/type_utils.h>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "error_util.h"
#include "log/log.h"
#include "../op_kernel/arch35/apply_adam_w_dag.h"
#include "apply_adam_w_tiling.h"

using namespace ge;
using namespace ApplyAdamWOp;
using namespace ApplyAdamWNs;

namespace optiling {
const size_t SYS_WORKSPACE = 16777216; // 16M
constexpr static int32_t OPTIONAL_INPUT_INDEX = 11;
constexpr const char* K_OP_NAME = "ApplyAdamW";
const static std::map<size_t, string> TENSOR_INDEX_LIST = {{1, "m"}, {2, "v"}, {10, "grad"}};
const static std::map<size_t, string> SCALAR_INDEX_LIST = {
    {3, "beta1_power"}, {4, "beta2_power"}, {5, "lr"}, {6, "weight_decay"}, {7, "beta1"}, {8, "beta2"}, {9, "epsilon"}};

ge::graphStatus ApplyAdamWTiling::SetTilingData()
{
    OP_LOGD(tilingContext_->GetNodeName(), "Enter SetTilingData");
    if (maximizeAttr_) {
        tiling_->maximizeFactor = static_cast<float>(-1.0);
    } else {
        tiling_->maximizeFactor = static_cast<float>(1.0);
    }
    auto rawTilingData = tilingContext_->GetRawTilingData();
    OP_CHECK_NULL_EXEC_FAILURE(tilingContext_, rawTilingData, "raw tiling data is null in SetTilingData");

    size_t* currentWorkspace = tilingContext_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_EXEC_FAILURE(tilingContext_, currentWorkspace, "workspace sizes is null in SetTilingData");
    currentWorkspace[0] = SYS_WORKSPACE;

    tilingKey = GET_TPL_TILING_KEY(schMode, amsgrad, dType);
    tilingContext_->SetTilingKey(tilingKey);
    tilingContext_->SetBlockDim(tiling_->eleBaseTilingData.blockNum);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamWTiling::CheckIsScalar(size_t inputIdx)
{
    auto inputShape = tilingContext_->GetInputShape(inputIdx);
    // 调用方已完成必选输入判空并首报，此处仅做防御性日志，不重复上报。
    OP_CHECK_IF(inputShape == nullptr,
                OP_LOGE_WITHOUT_REPORT(tilingContext_->GetNodeName(), "Missing input shape of index %zu", inputIdx),
                return ge::GRAPH_FAILED);
    auto storageShape = inputShape->GetStorageShape();
    if (storageShape.IsScalar() || storageShape.GetShapeSize() == 1) {
        return ge::GRAPH_SUCCESS;
    }
    return ge::GRAPH_FAILED;
}

ge::graphStatus ApplyAdamWTiling::CheckSameShape(size_t inputIdx, const gert::Shape& input0Shape)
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

ge::graphStatus ApplyAdamWTiling::CheckSameDtype(size_t inputIdx, const ge::DataType& input0Dtype,
                                                 ge::DataType& curDtype)
{
    auto inputDesc = tilingContext_->GetInputDesc(inputIdx);
    // 调用方已完成必选输入判空并首报，此处仅做防御性日志，不重复上报。
    OP_CHECK_IF(inputDesc == nullptr,
                OP_LOGE_WITHOUT_REPORT(tilingContext_->GetNodeName(), "Missing input desc of index %zu", inputIdx),
                return ge::GRAPH_FAILED);
    curDtype = inputDesc->GetDataType();
    if (curDtype != input0Dtype) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamWTiling::CheckShapeAndType()
{
    auto inputShape = tilingContext_->GetInputShape(0);
    OP_CHECK_NULL_WITH_INVALID_INPUT(tilingContext_, inputShape, "var");
    auto inputStorageShape = inputShape->GetStorageShape();

    // var 的 desc 与上方 var 的 shape 同源同界（GetInputDesc/GetInputShape 对越界 index 均返回空指针），
    // shape 已按 EZ0004 判空首报，此处不再重复检查
    auto inputDtype = tilingContext_->GetInputDesc(0)->GetDataType();
    for (const auto& pair : SCALAR_INDEX_LIST) {
        const gert::StorageShape* curShape = tilingContext_->GetInputShape(pair.first);
        OP_CHECK_NULL_WITH_INVALID_INPUT(tilingContext_, curShape, pair.second.c_str());
        auto curDesc = tilingContext_->GetInputDesc(pair.first);
        OP_CHECK_NULL_WITH_INVALID_INPUT(tilingContext_, curDesc, pair.second.c_str());
        OP_CHECK_IF(CheckIsScalar(pair.first) != ge::GRAPH_SUCCESS,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(tilingContext_->GetNodeName(), pair.second.c_str(),
                                                          Ops::Base::ToString(curShape->GetStorageShape()).c_str(),
                                                          "Input should be a scalar or have shape size 1"),
                    return ge::GRAPH_FAILED);
        ge::DataType curDtype = ge::DT_UNDEFINED;
        OP_CHECK_IF(CheckSameDtype(pair.first, inputDtype, curDtype) != ge::GRAPH_SUCCESS,
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        tilingContext_->GetNodeName(), (pair.second + " and var").c_str(),
                        (Ops::Base::ToString(curDtype) + " and " + Ops::Base::ToString(inputDtype)).c_str(),
                        "Their dtypes should be the same"),
                    return ge::GRAPH_FAILED);
    }
    for (const auto& pair : TENSOR_INDEX_LIST) {
        const gert::StorageShape* curShape = tilingContext_->GetInputShape(pair.first);
        OP_CHECK_NULL_WITH_INVALID_INPUT(tilingContext_, curShape, pair.second.c_str());
        auto curDesc = tilingContext_->GetInputDesc(pair.first);
        OP_CHECK_NULL_WITH_INVALID_INPUT(tilingContext_, curDesc, pair.second.c_str());
        OP_CHECK_IF(
            CheckSameShape(pair.first, inputStorageShape) != ge::GRAPH_SUCCESS,
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                tilingContext_->GetNodeName(), (std::string("var and ") + pair.second).c_str(),
                (Ops::Base::ToString(inputStorageShape) + " and " + Ops::Base::ToString(curShape->GetStorageShape()))
                    .c_str(),
                (std::string("The shapes of input ") + pair.second + " and var should be the same").c_str()),
            return ge::GRAPH_FAILED);
        ge::DataType curDtype = ge::DT_UNDEFINED;
        OP_CHECK_IF(CheckSameDtype(pair.first, inputDtype, curDtype) != ge::GRAPH_SUCCESS,
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        tilingContext_->GetNodeName(), (pair.second + " and var").c_str(),
                        (Ops::Base::ToString(curDtype) + " and " + Ops::Base::ToString(inputDtype)).c_str(),
                        "Their dtypes should be the same"),
                    return ge::GRAPH_FAILED);
    }

    auto maxGradNormDesc = tilingContext_->GetOptionalInputDesc(OPTIONAL_INPUT_INDEX);
    if (maxGradNormDesc != nullptr) {
        auto maxGradNormDtype = maxGradNormDesc->GetDataType();
        if (maxGradNormDtype != inputDtype) {
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                tilingContext_->GetNodeName(), "max_grad_norm and var",
                (Ops::Base::ToString(maxGradNormDtype) + " and " + Ops::Base::ToString(inputDtype)).c_str(),
                "The dtypes of max_grad_norm and var should be the same");
            return ge::GRAPH_FAILED;
        }
    }

    auto maxGradNormShape = tilingContext_->GetOptionalInputShape(OPTIONAL_INPUT_INDEX);
    if (maxGradNormShape != nullptr) {
        auto maxGradNormStorageShape = maxGradNormShape->GetStorageShape();
        if (maxGradNormStorageShape != inputStorageShape) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                tilingContext_->GetNodeName(), "max_grad_norm and var",
                (Ops::Base::ToString(maxGradNormStorageShape) + " and " + Ops::Base::ToString(inputStorageShape))
                    .c_str(),
                "The shapes of max_grad_norm and var should be the same");
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamWTiling::DoElewiseTiling()
{
    ElewiseBaseTiling eleBaseTiling(tilingContext_);
    // var 的 desc 已在 CheckShapeAndType 入口按 EZ0004 判空首报，此处不再重复检查
    ge::DataType input0DType = tilingContext_->GetInputDesc(0)->GetDataType();
    ge::graphStatus ret = ge::GRAPH_FAILED;
    if (amsgradAttr_) {
        amsgrad = ATTR_IS_TRUE;
        if (input0DType == ge::DT_FLOAT16) {
            ret = eleBaseTiling.DoTiling<ApplyAdamWAmsGradDAG<half, float>::OpDag>(tiling_->eleBaseTilingData);
            dType = APPLY_ADAM_W_TPL_FP16;
        } else if (input0DType == ge::DT_BF16) {
            ret = eleBaseTiling.DoTiling<ApplyAdamWAmsGradDAG<half, float>::OpDag>(tiling_->eleBaseTilingData);
            dType = APPLY_ADAM_W_TPL_BF16;
        } else if (input0DType == ge::DT_FLOAT) {
            ret = eleBaseTiling.DoTiling<ApplyAdamWAmsGradDAG<float, float>::OpDag>(tiling_->eleBaseTilingData);
            dType = APPLY_ADAM_W_TPL_FP32;
        } else {
            OP_LOGE_FOR_INVALID_DTYPE(tilingContext_->GetNodeName(), "var (amsgrad branch)",
                                      Ops::Base::ToString(input0DType).c_str(), "fp16, bf16 or fp32");
            ret = ge::GRAPH_FAILED;
        }
    } else {
        if (input0DType == ge::DT_FLOAT16) {
            ret = eleBaseTiling.DoTiling<ApplyAdamWDAG<half, float>::OpDag>(tiling_->eleBaseTilingData);
            dType = APPLY_ADAM_W_TPL_FP16;
        } else if (input0DType == ge::DT_BF16) {
            ret = eleBaseTiling.DoTiling<ApplyAdamWDAG<half, float>::OpDag>(tiling_->eleBaseTilingData);
            dType = APPLY_ADAM_W_TPL_BF16;
        } else if (input0DType == ge::DT_FLOAT) {
            ret = eleBaseTiling.DoTiling<ApplyAdamWDAG<float, float>::OpDag>(tiling_->eleBaseTilingData);
            dType = APPLY_ADAM_W_TPL_FP32;
        } else {
            OP_LOGE_FOR_INVALID_DTYPE(tilingContext_->GetNodeName(), "var (non-amsgrad branch)",
                                      Ops::Base::ToString(input0DType).c_str(), "fp16, bf16 or fp32");
            ret = ge::GRAPH_FAILED;
        }
    }
    return ret;
}

ge::graphStatus ApplyAdamWTiling::RunTiling()
{
    if (tilingContext_ == nullptr) {
        return ReportTilingExecutionFailure(K_OP_NAME, "TilingContext is nullptr in RunTiling");
    }
    OP_CHECK_IF(CheckShapeAndType() != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(tilingContext_->GetNodeName(),
                                       "CheckShapeAndType failed; propagate the lower-layer first error."),
                return ge::GRAPH_FAILED);
    ElewiseBaseTiling elewiseBaseTiling(tilingContext_);
    tiling_ = tilingContext_->GetTilingData<ApplyAdamWTilingData>();
    OP_CHECK_NULL_EXEC_FAILURE(tilingContext_, tiling_, "tiling data is null in RunTiling");
    auto attrs = tilingContext_->GetAttrs();
    OP_CHECK_NULL_EXEC_FAILURE(tilingContext_, attrs, "attrs is null in RunTiling");

    const bool* amsgradAttr = attrs->GetAttrPointer<bool>(0);
    amsgradAttr_ = amsgradAttr != nullptr ? *amsgradAttr : false;

    // amsgrad=true 时可选输入 max_grad_norm 必选（对齐 aclnn 层校验与 apply_adam_w_v2 的
    // SEQ28 裁决修复）：GE/GEIR 图通路不经过 aclnn，tiling 是唯一拦截点；
    // 缺失时 kernel amsgrad DAG 会对 nullptr GM 地址执行 CopyIn（非法地址访问）。
    OP_CHECK_IF(amsgradAttr_ && tilingContext_->GetOptionalInputDesc(OPTIONAL_INPUT_INDEX) == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("ApplyAdamW", "max_grad_norm", "None",
                                                      "max_grad_norm is required when amsgrad is true"),
                return ge::GRAPH_FAILED);

    const bool* maximizeAttr = attrs->GetAttrPointer<bool>(1);
    maximizeAttr_ = maximizeAttr != nullptr ? *maximizeAttr : false;
    OP_CHECK_IF(DoElewiseTiling() != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(tilingContext_->GetNodeName(),
                                       "DoElewiseTiling failed; propagate the lower-layer first error."),
                return ge::GRAPH_FAILED);
    return SetTilingData();
}

static ge::graphStatus TilingForApplyAdamW(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ReportTilingExecutionFailure(K_OP_NAME, "TilingContext is nullptr in TilingForApplyAdamW");
    }
    OP_LOGD("ApplyAdamWTiling", "Enter TilingForApplyAdamW");

    auto compileInfo = reinterpret_cast<const ApplyAdamWCompileInfo*>(context->GetCompileInfo());
    OP_CHECK_NULL_EXEC_FAILURE(context, compileInfo, "compile info is null in TilingForApplyAdamW");

    OP_LOGD("ApplyAdamWTiling", "Enter new ApplyAdamWTiling");
    ApplyAdamWTiling tiling(context);
    return tiling.RunTiling();
}

ge::graphStatus TilingPrepareForApplyAdamW(gert::TilingParseContext* context)
{
    auto compileInfoPtr = context->GetCompiledInfo<ApplyAdamWCompileInfo>();
    OP_CHECK_NULL_EXEC_FAILURE(context, compileInfoPtr, "compile info is null in TilingParse");
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_EXEC_FAILURE(context, platformInfoPtr, "platform info is null in TilingParse");
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ApplyAdamW).Tiling(TilingForApplyAdamW).TilingParse<ApplyAdamWCompileInfo>(TilingPrepareForApplyAdamW);
} // namespace optiling
