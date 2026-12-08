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
 * \file nll_loss_grad_tiling_arch35.cpp
 * \brief nll_loss_grad_tiling_arch35
 */

#include "nll_loss_grad_tiling_arch35.h"
#include "op_host/tiling_templates_registry.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "error_util.h"
#include "platform/platform_info.h"
#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"

using namespace AscendC;
using namespace Ops::Base;

namespace optiling {
// tilingkey
constexpr int64_t DTYPE_BF16 = 3;
constexpr int64_t DTYPE_F32 = 5;
constexpr int64_t DTYPE_F16 = 7;

constexpr int64_t NUMBER_TWO = 2;
constexpr int64_t NUMBER_THREE = 3;

constexpr uint32_t NONE_MODE = 0;
constexpr uint32_t MEAN_MODE = 1;
constexpr uint32_t SUM_MODE = 2;

constexpr uint32_t INPUT_X_ONE_DIM = 1;
constexpr uint32_t INPUT_X_TWO_DIM = 2;
constexpr uint32_t INPUT_X_FOUR_DIM = 4;
constexpr uint32_t INPUT_Y_GRAD_IDX = 1;
constexpr uint32_t INPUT_TARGET_IDX = 2;
constexpr uint32_t INPUT_WEIGHT_IDX = 3;
constexpr uint32_t INPUT_TOTAL_WEIGHT_IDX = 4;
constexpr int64_t TILING_OFFSET = 10;
constexpr uint32_t DCACHE_SIZE = 32 * 1024;

constexpr uint64_t MAGIC_AND_SPECIAL_CONSTANT = 128;

ge::graphStatus NLLLossGradSimtTiling::GetShapeAttrsInfo()
{
    OP_LOGD(context_->GetNodeName(), "Tiling4SimtNLLLossGrad rt2.0 is running.");
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);

    ge::graphStatus shapeStatus = ProcessShapeInfo();
    if (shapeStatus != ge::GRAPH_SUCCESS) {
        return shapeStatus;
    }

    ge::graphStatus attrStatus = ProcessAttributesInfo();
    if (attrStatus != ge::GRAPH_SUCCESS) {
        return attrStatus;
    }

    ge::graphStatus checkStatus = CheckShapes();
    if (checkStatus != ge::GRAPH_SUCCESS) {
        return checkStatus;
    }

    OP_LOGD("NLLLossGrad Simt", "ignoreIndex: %ld", tilingData_.get_ignoreIdx());
    OP_LOGD("NLLLossGrad Simt", "batchNum_: %lu", batchNum_);
    OP_LOGD("NLLLossGrad Simt", "classNum: %lu", tilingData_.get_classNum());
    OP_LOGD("NLLLossGrad Simt", "height_: %lu", height_);
    OP_LOGD("NLLLossGrad Simt", "width_: %lu", width_);
    OP_LOGD("NLLLossGrad Simt", "reductionMode: %u", tilingData_.get_reductionMode());
    return GenerateTilingKey();
}

ge::graphStatus NLLLossGradSimtTiling::ProcessShapeInfo()
{
    auto const inShape = context_->GetInputShape(0);
    OP_CHECK_IF(inShape == nullptr,
                ReportTilingExecutionFailure(
                    (context_->GetNodeName() != nullptr ? context_->GetNodeName() : "NLLLossGrad"), "x is nullptr"),
                return ge::GRAPH_FAILED);
    auto const inShapeVal = inShape->GetStorageShape();
    uint32_t inputRank = inShapeVal.GetDimNum();
    tilingData_.set_xDims(inputRank);
    if (inputRank == INPUT_X_ONE_DIM) {
        batchNum_ = 1;
        tilingData_.set_batchNum(1);
        tilingData_.set_classNum(inShapeVal.GetDim(0));
    } else if (inputRank == INPUT_X_TWO_DIM) {
        batchNum_ = inShapeVal.GetDim(0);
        tilingData_.set_batchNum(batchNum_);
        tilingData_.set_classNum(inShapeVal.GetDim(1));
    } else if (inputRank == INPUT_X_FOUR_DIM) {
        batchNum_ = inShapeVal.GetDim(0);
        height_ = inShapeVal.GetDim(NUMBER_TWO);
        width_ = inShapeVal.GetDim(NUMBER_THREE);
        OP_CHECK_IF((height_ <= 0U),
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        (context_->GetNodeName() != nullptr ? context_->GetNodeName() : "NLLLossGrad"), "x",
                        ToString(inShapeVal).c_str(),
                        "The H-dimension of input x must be a positive number, where H is the 2nd axis"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF((width_ <= 0U),
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        (context_->GetNodeName() != nullptr ? context_->GetNodeName() : "NLLLossGrad"), "x",
                        ToString(inShapeVal).c_str(),
                        "The W-dimension of input x must be a positive number, where W is the 3rd axis"),
                    return ge::GRAPH_FAILED);
        tilingData_.set_batchNum(batchNum_);
        tilingData_.set_classNum(inShapeVal.GetDim(1));
        tilingData_.set_height(height_);
        tilingData_.set_width(width_);
    } else {
        OP_LOGE_FOR_INVALID_SHAPEDIM((context_->GetNodeName() != nullptr ? context_->GetNodeName() : "NLLLossGrad"),
                                     "x", std::to_string(inputRank).c_str(), "1D, 2D or 4D");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NLLLossGradSimtTiling::ProcessAttributesInfo()
{
    auto const attrs = context_->GetAttrs();
    OP_CHECK_IF(attrs == nullptr,
                ReportTilingExecutionFailure(
                    (context_->GetNodeName() != nullptr ? context_->GetNodeName() : "NLLLossGrad"), "attrs is nullptr"),
                return ge::GRAPH_FAILED);
    auto* reduction = attrs->GetAttrPointer<char>(0);
    OP_CHECK_IF(
        reduction == nullptr,
        ReportTilingExecutionFailure((context_->GetNodeName() != nullptr ? context_->GetNodeName() : "NLLLossGrad"),
                                     "reduction is nullptr"),
        return ge::GRAPH_FAILED);
    if (strcmp(reduction, "none") == 0) {
        tilingData_.set_reductionMode(NONE_MODE);
    } else if (strcmp(reduction, "mean") == 0) {
        tilingData_.set_reductionMode(MEAN_MODE);
    } else if (strcmp(reduction, "sum") == 0) {
        tilingData_.set_reductionMode(SUM_MODE);
    } else {
        OP_LOGE_FOR_INVALID_VALUE((context_->GetNodeName() != nullptr ? context_->GetNodeName() : "NLLLossGrad"),
                                  "reduction", reduction, "mean, sum or none");
        return ge::GRAPH_FAILED;
    }

    auto* ignoreIndex = attrs->GetAttrPointer<int64_t>(1);
    OP_CHECK_IF(
        ignoreIndex == nullptr,
        ReportTilingExecutionFailure((context_->GetNodeName() != nullptr ? context_->GetNodeName() : "NLLLossGrad"),
                                     "ignore_index is nullptr"),
        return ge::GRAPH_FAILED);
    tilingData_.set_ignoreIdx(*ignoreIndex);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NLLLossGradSimtTiling::CheckShapes()
{
    auto const xShape = context_->GetInputShape(0);
    OP_CHECK_IF(xShape == nullptr,
                ReportTilingExecutionFailure(
                    (context_->GetNodeName() != nullptr ? context_->GetNodeName() : "NLLLossGrad"), "x is nullptr"),
                return ge::GRAPH_FAILED);
    const gert::Shape& xShapeVal = xShape->GetStorageShape();
    int64_t xShapeSize = xShapeVal.GetShapeSize();
    OP_CHECK_IF(xShapeSize <= 0,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    (context_->GetNodeName() != nullptr ? context_->GetNodeName() : "NLLLossGrad"), "x",
                    ToString(xShapeVal).c_str(),
                    "x must be greater than 0; empty tensor is not supported "
                    "by NLLLossGrad"),
                return ge::GRAPH_FAILED);

    auto const xGradShape = context_->GetOutputShape(0);
    OP_CHECK_IF(
        xGradShape == nullptr,
        ReportTilingExecutionFailure((context_->GetNodeName() != nullptr ? context_->GetNodeName() : "NLLLossGrad"),
                                     "x_grad is nullptr"),
        return ge::GRAPH_FAILED);
    const gert::Shape& xGradShapeVal = xGradShape->GetStorageShape();
    bool isXGradShapeSameAsX = xGradShapeVal.GetDimNum() == xShapeVal.GetDimNum();
    for (size_t i = 0; isXGradShapeSameAsX && i < xShapeVal.GetDimNum(); ++i) {
        isXGradShapeSameAsX = xGradShapeVal.GetDim(i) == xShapeVal.GetDim(i);
    }
    if (!isXGradShapeSameAsX) {
        std::string reasonMsg = "The shape of output x_grad must be the same as input x";
        std::string shapeMsg = ToString(xGradShapeVal) + " and " + ToString(xShapeVal);
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            (context_->GetNodeName() != nullptr ? context_->GetNodeName() : "NLLLossGrad"), "x_grad and x",
            shapeMsg.c_str(), reasonMsg.c_str());
        return ge::GRAPH_FAILED;
    }

    const int64_t productOfNHW = static_cast<int64_t>(batchNum_) * static_cast<int64_t>(height_) *
                                 static_cast<int64_t>(width_);
    const int64_t classNum = static_cast<int64_t>(tilingData_.get_classNum());

    auto const targetShape = context_->GetInputShape(INPUT_TARGET_IDX);
    OP_CHECK_IF(
        targetShape == nullptr,
        ReportTilingExecutionFailure((context_->GetNodeName() != nullptr ? context_->GetNodeName() : "NLLLossGrad"),
                                     "target is nullptr"),
        return ge::GRAPH_FAILED);
    int64_t targetShapeSize = targetShape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(targetShapeSize < 0,
                OP_LOGE_FOR_INVALID_SHAPESIZE(
                    (context_->GetNodeName() != nullptr ? context_->GetNodeName() : "NLLLossGrad"), "target",
                    ToString(targetShape->GetStorageShape()).c_str(), "greater than or equal to 0"),
                return ge::GRAPH_FAILED);
    if (targetShapeSize < productOfNHW) {
        std::string reasonMsg = "The element count of input target must be greater than or equal to " +
                                std::to_string(productOfNHW) + " (N * H * W of input x), but current is " +
                                std::to_string(targetShapeSize);
        std::string shapeMsg = ToString(targetShape->GetStorageShape()) + " and " + ToString(xShapeVal);
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            (context_->GetNodeName() != nullptr ? context_->GetNodeName() : "NLLLossGrad"), "target and x",
            shapeMsg.c_str(), reasonMsg.c_str());
        return ge::GRAPH_FAILED;
    }

    auto const weightShape = context_->GetInputShape(INPUT_WEIGHT_IDX);
    OP_CHECK_IF(
        weightShape == nullptr,
        ReportTilingExecutionFailure((context_->GetNodeName() != nullptr ? context_->GetNodeName() : "NLLLossGrad"),
                                     "weight is nullptr"),
        return ge::GRAPH_FAILED);
    int64_t weightShapeSize = weightShape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(weightShapeSize < 0,
                OP_LOGE_FOR_INVALID_SHAPESIZE(
                    (context_->GetNodeName() != nullptr ? context_->GetNodeName() : "NLLLossGrad"), "weight",
                    ToString(weightShape->GetStorageShape()).c_str(), "greater than or equal to 0"),
                return ge::GRAPH_FAILED);
    if (weightShapeSize != classNum) {
        std::string reasonMsg = "The element count of input weight must be equal to the C-dimension of input x (" +
                                std::to_string(classNum) + "), but current is " + std::to_string(weightShapeSize);
        std::string shapeMsg = ToString(weightShape->GetStorageShape()) + " and " + ToString(xShapeVal);
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            (context_->GetNodeName() != nullptr ? context_->GetNodeName() : "NLLLossGrad"), "weight and x",
            shapeMsg.c_str(), reasonMsg.c_str());
        return ge::GRAPH_FAILED;
    }

    auto const yGradShape = context_->GetInputShape(INPUT_Y_GRAD_IDX);
    OP_CHECK_IF(
        yGradShape == nullptr,
        ReportTilingExecutionFailure((context_->GetNodeName() != nullptr ? context_->GetNodeName() : "NLLLossGrad"),
                                     "y_grad is nullptr"),
        return ge::GRAPH_FAILED);
    int64_t yGradShapeSize = yGradShape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(yGradShapeSize < 0,
                OP_LOGE_FOR_INVALID_SHAPESIZE(
                    (context_->GetNodeName() != nullptr ? context_->GetNodeName() : "NLLLossGrad"), "y_grad",
                    ToString(yGradShape->GetStorageShape()).c_str(), "greater than or equal to 0"),
                return ge::GRAPH_FAILED);
    int64_t requiredYGradSize = tilingData_.get_reductionMode() == NONE_MODE ? productOfNHW : 1;
    if (yGradShapeSize < requiredYGradSize) {
        std::string reasonMsg = "The element count of input y_grad must be greater than or equal to " +
                                std::to_string(requiredYGradSize) + " for current reduction mode, but current is " +
                                std::to_string(yGradShapeSize);
        std::string shapeMsg = ToString(yGradShape->GetStorageShape()) + " and " + ToString(xShapeVal);
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            (context_->GetNodeName() != nullptr ? context_->GetNodeName() : "NLLLossGrad"), "y_grad and x",
            shapeMsg.c_str(), reasonMsg.c_str());
        return ge::GRAPH_FAILED;
    }

    auto const totalWeightShape = context_->GetInputShape(INPUT_TOTAL_WEIGHT_IDX);
    OP_CHECK_IF(
        totalWeightShape == nullptr,
        ReportTilingExecutionFailure((context_->GetNodeName() != nullptr ? context_->GetNodeName() : "NLLLossGrad"),
                                     "total_weight is nullptr"),
        return ge::GRAPH_FAILED);
    int64_t totalWeightShapeSize = totalWeightShape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(totalWeightShapeSize < 1,
                OP_LOGE_FOR_INVALID_SHAPESIZE(
                    (context_->GetNodeName() != nullptr ? context_->GetNodeName() : "NLLLossGrad"), "total_weight",
                    ToString(totalWeightShape->GetStorageShape()).c_str(), "greater than or equal to 1"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NLLLossGradSimtTiling::GetPlatformInfo()
{
    auto platformInfo = this->context_->GetPlatformInfo();
    OP_CHECK_IF(
        nullptr == platformInfo,
        ReportTilingExecutionFailure((context_->GetNodeName() != nullptr ? context_->GetNodeName() : "NLLLossGrad"),
                                     "platformInfo is nullptr"),
        return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    this->aivCoreNum_ = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(
        this->aivCoreNum_ <= 0,
        ReportTilingExecutionFailure((context_->GetNodeName() != nullptr ? context_->GetNodeName() : "NLLLossGrad"),
                                     "aivCoreNum must be positive: " + std::to_string(this->aivCoreNum_)),
        return ge::GRAPH_FAILED);

    OP_LOGW("NLLLossGrad Simt", "Get aivCoreNum: %ld", this->aivCoreNum_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NLLLossGradSimtTiling::DoOpTiling()
{
    auto const outShape = context_->GetOutputShape(0);
    OP_CHECK_IF(
        outShape == nullptr,
        ReportTilingExecutionFailure((context_->GetNodeName() != nullptr ? context_->GetNodeName() : "NLLLossGrad"),
                                     "x_grad is nullptr"),
        return ge::GRAPH_FAILED);

    int64_t totalOutElements = outShape->GetStorageShape().GetShapeSize();
    this->notVeryImportantProcessCoreNums_ = totalOutElements < this->aivCoreNum_ ? totalOutElements :
                                                                                    this->aivCoreNum_;
    this->blockPerCore_ = Ops::Base::FloorDiv(totalOutElements, this->notVeryImportantProcessCoreNums_);
    this->blockTailCore_ = totalOutElements - this->blockPerCore_ * this->notVeryImportantProcessCoreNums_;
    OP_LOGD("NLLLossGrad Simt",
            "Get totalOutElements=%ld, notVeryImportantProcessCoreNums_=%ld, blockPerCore_=%ld, blockTailCore_=%ld",
            totalOutElements, this->notVeryImportantProcessCoreNums_, this->blockPerCore_, this->blockTailCore_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NLLLossGradSimtTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

ge::graphStatus NLLLossGradSimtTiling::GenerateTilingKey()
{
    auto paramsDesc = context_->GetInputDesc(0);
    auto paramsDtype = paramsDesc == nullptr ? ge::DT_UNDEFINED : paramsDesc->GetDataType();
    if (paramsDtype == ge::DT_FLOAT) {
        tilingKey_ = DTYPE_F32;
    } else if (paramsDtype == ge::DT_BF16) {
        tilingKey_ = DTYPE_BF16;
    } else if (paramsDtype == ge::DT_FLOAT16) {
        tilingKey_ = DTYPE_F16;
    } else {
        OP_LOGE_FOR_INVALID_DTYPE((context_->GetNodeName() != nullptr ? context_->GetNodeName() : "NLLLossGrad"), "x",
                                  ToString(paramsDtype).c_str(), "FLOAT, FLOAT16 or BF16");
        return ge::GRAPH_FAILED;
    }
    auto targetDesc = context_->GetInputDesc(INPUT_TARGET_IDX);
    auto targetDtype = targetDesc == nullptr ? ge::DT_UNDEFINED : targetDesc->GetDataType();
    if (targetDtype != ge::DT_INT64 && targetDtype != ge::DT_INT32 && targetDtype != ge::DT_UINT8) {
        OP_LOGE_FOR_INVALID_DTYPE((context_->GetNodeName() != nullptr ? context_->GetNodeName() : "NLLLossGrad"),
                                  "target", ToString(targetDtype).c_str(), "INT32, INT64 or UINT8");
        return ge::GRAPH_FAILED;
    }
    // no need of tiingkey
    tilingKey_ = 0;
    return ge::GRAPH_SUCCESS;
}

uint64_t NLLLossGradSimtTiling::GetTilingKey() const { return tilingKey_; }

ge::graphStatus NLLLossGradSimtTiling::GetWorkspaceSize()
{
    size_t* workspace = context_->GetWorkspaceSizes(1);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NLLLossGradSimtTiling::PostTiling()
{
    uint64_t usedThread = std::min(maxThread_, MAX_THREAD);
    OP_LOGD("NLLLossGrad Simt", "usedThread: %lu", usedThread);
    tilingData_.set_usedThread(usedThread);
    int64_t veryImportantProcessCoreNums = std::min(Ops::Base::CeilDiv(batchNum_ * height_ * width_, usedThread),
                                                    coreNum_);
    tilingData_.set_veryImportantProcessCoreNums(veryImportantProcessCoreNums);
    tilingData_.set_notVeryImportantProcessCoreNums(this->notVeryImportantProcessCoreNums_);
    tilingData_.set_blockPerCore(this->blockPerCore_);
    tilingData_.set_blockTailCore(this->blockTailCore_);

    context_->SetBlockDim(std::max(this->notVeryImportantProcessCoreNums_, veryImportantProcessCoreNums));
    context_->SetScheduleMode(1); // kernel 使用 SyncAll，需设置为 batch mode，所有核同时启动

    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());
    context_->SetLocalMemorySize(ubSizePlatForm - DCACHE_SIZE);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus NLLLossGradTiling(gert::TilingContext* context)
{
    auto compile_info = static_cast<const NLLLossGradCompileInfo*>(context->GetCompileInfo());
    OP_CHECK_IF(
        compile_info == nullptr,
        ReportTilingExecutionFailure((context->GetNodeName() != nullptr ? context->GetNodeName() : "NLLLossGrad"),
                                     "compile_info is nullptr"),
        return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "Tiling4NLLLossGrad dsl compile_info is Null, running Simt tiling.");
    NLLLossGradSimtTiling tilingObj(context);
    tilingObj.maxThread_ = compile_info->max_thread;
    tilingObj.coreNum_ = compile_info->core_num;
    return tilingObj.DoTiling();
}

ge::graphStatus TilingPrepareNLLLossGradForAscendC(gert::TilingParseContext* context)
{
    OP_LOGD(context->GetNodeName(), "Start init NLLLossGrad AscendC Tiling.");
    auto compile_info = context->GetCompiledInfo<NLLLossGradCompileInfo>();
    OP_CHECK_IF(
        compile_info == nullptr,
        ReportTilingExecutionFailure((context->GetNodeName() != nullptr ? context->GetNodeName() : "NLLLossGrad"),
                                     "compile_info is nullptr"),
        return ge::GRAPH_FAILED);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_IF(
        platformInfo == nullptr,
        ReportTilingExecutionFailure((context->GetNodeName() != nullptr ? context->GetNodeName() : "NLLLossGrad"),
                                     "platformInfo is nullptr"),
        return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compile_info->core_num = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(
        (compile_info->core_num <= 0),
        ReportTilingExecutionFailure((context->GetNodeName() != nullptr ? context->GetNodeName() : "NLLLossGrad"),
                                     "core_num must be positive: " + std::to_string(compile_info->core_num)),
        return ge::GRAPH_FAILED);
    uint64_t ubSize;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    compile_info->ub_size = static_cast<int64_t>(ubSize);
    OP_CHECK_IF(
        (compile_info->ub_size <= 0),
        ReportTilingExecutionFailure((context->GetNodeName() != nullptr ? context->GetNodeName() : "NLLLossGrad"),
                                     "ub_size must be positive: " + std::to_string(compile_info->ub_size)),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus NLLLossGradParse(gert::TilingParseContext* context)
{
    auto compile_info = context->GetCompiledInfo<NLLLossGradCompileInfo>();
    OP_CHECK_IF(
        compile_info == nullptr,
        ReportTilingExecutionFailure((context->GetNodeName() != nullptr ? context->GetNodeName() : "NLLLossGrad"),
                                     "compile_info is nullptr"),
        return ge::GRAPH_FAILED);
    compile_info->max_thread = Ops::Base::GetSimtMaxThreadNum<gert::TilingParseContext>(context);
    OP_CHECK_IF(TilingPrepareNLLLossGradForAscendC(context) != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT((context->GetNodeName() != nullptr ? context->GetNodeName() : "NLLLossGrad"),
                                       "TilingPrepareNLLLossGradForAscendC failed"),
                return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "AscendC TilingPrepare4NLLLossGrad Simt Mode success!");
    return ge::GRAPH_SUCCESS;
}

// register tiling interface of the NLLLossGrad op.
IMPL_OP_OPTILING(NLLLossGrad).Tiling(NLLLossGradTiling).TilingParse<NLLLossGradCompileInfo>(NLLLossGradParse);
} // namespace optiling
