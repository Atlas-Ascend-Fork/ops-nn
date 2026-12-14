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
 * \file rms_norm_grad_quant_empty_tiling.cpp
 * \brief RmsNormGradQuant empty tiling file
 */

#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "util/math_util.h"
#include "rms_norm_grad_quant_tiling.h"

namespace optiling {
// 框架契约/平台元数据类失败属于 CANN 内部错误，统一按内部码 EZ9999 上报（不再占用用户段 EZ1008/EZ1014）
static void ReportTilingStageError(const char* opName, const std::string& reason)
{
    OP_LOGE(opName != nullptr ? opName : "RmsNormGradQuant", "%s", reason.c_str());
}

// 用户漏配属性属于用户可自助修复的问题：保留正式错误码 EZ1008，不占用内部码（ops-nn !19666 检视意见）
static void ReportUserAttrError(const char* opName, const std::string& reason)
{
    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                              (std::vector<const char*>{opName != nullptr ? opName : "opName", reason.c_str()}));
}

using namespace Ops::Base;
static constexpr int64_t INPUT_NUM = 4;
static constexpr int64_t INPUT_INDEX_0 = 0;
static constexpr int64_t INPUT_INDEX_1 = 1;
static constexpr int64_t INPUT_INDEX_2 = 2;
static constexpr int64_t INPUT_INDEX_3 = 3;
static constexpr int64_t INPUT_INDEX_4 = 4;
static constexpr int64_t INPUT_INDEX_5 = 5;
static constexpr int64_t ATTR_INDEX_0 = 0;
static constexpr int64_t ATTR_INDEX_1 = 1;
static constexpr int64_t STATIC_QUANT_MODE = 0;
static constexpr int64_t TWO = 2;
static constexpr int64_t BUFFER_NUM = 2;
static constexpr int64_t FLOATBYTESIZE = 4;
static constexpr int64_t MAX_CORE_COLS = 8192;
// 文档约束：rstd/gamma维度数为1-7（rstd_shape = x_shape[0:n]，gamma_shape = x_shape[n:]，n < x_shape.dims()）。
static constexpr int64_t MIN_DIMS_RSTD_GAMMA = 1;
static constexpr int64_t MAX_DIMS_RSTD_GAMMA = 7;
static constexpr uint32_t EMPTY_TENSOR_KEY = 8000;
static const gert::Shape g_vec_1_shape = {1};

const std::string OP_NAME = "RmsNormGradQuant";
static const std::vector<std::string> inputNames = {"dy", "x", "rstd", "gamma"};

ge::graphStatus RmsNormGradQuantEmptyTiling::GetPlatformInfo()
{
    auto platformInfo = context_->GetPlatformInfo(); // 判断条件修改
    if (platformInfo != nullptr) {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        aivCoreNum_ = ascendcPlatform.GetCoreNumAiv();
        uint64_t ubSizePlatform;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
        ubSize_ = ubSizePlatform;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RmsNormGradQuantEmptyTiling::CheckShapeAllPositive(gert::Shape& shape)
{
    for (size_t i = 0; i < shape.GetDimNum(); i++) {
        OP_CHECK_IF(shape.GetDim(i) < 0,
                    OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(),
                                           "Dim %lu of input should be positive, but actual %ld.", i, shape.GetDim(i)),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RmsNormGradQuantEmptyTiling::CheckShapesEqual(gert::Shape& shape0, gert::Shape& shape1)
{
    OP_CHECK_IF(shape0.GetDimNum() != shape1.GetDimNum(),
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "DimNum of shapes are not equal: %lu vs %lu",
                                       shape0.GetDimNum(), shape1.GetDimNum()),
                return ge::GRAPH_FAILED);

    for (size_t i = 0; i < shape0.GetDimNum(); i++) {
        OP_CHECK_IF(shape0.GetDim(i) != shape1.GetDim(i),
                    OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "Dim %lu of shapes are not equal: %ld vs %ld", i,
                                           shape0.GetDim(i), shape1.GetDim(i)),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

const gert::Shape& RmsNormGradQuantEmptyTiling::EnsureNotScalar(const gert::Shape& inShape)
{
    if (inShape.IsScalar()) {
        return g_vec_1_shape;
    }
    return inShape;
}

void RmsNormGradQuantEmptyTiling::CalcRowsAndCols(gert::Shape& gammaShape)
{
    rows_ = 0;
    cols_ = 1;
    for (size_t i = 0; i < gammaShape.GetDimNum(); i++) {
        cols_ *= gammaShape.GetDim(i);
    }
}

ge::graphStatus RmsNormGradQuantEmptyTiling::CheckDyAndXShapes()
{
    // check dy
    auto inputShape = context_->GetInputShape(INPUT_INDEX_0);
    OP_CHECK_IF(
        inputShape == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "dy",
                                                 "the input shape/desc of required input dy is missing in the tiling "
                                                 "context; check that the graph node provides all required inputs"),
        return ge::GRAPH_FAILED);
    auto storageShape0 = EnsureNotScalar(inputShape->GetStorageShape());
    if (CheckShapeAllPositive(storageShape0) != ge::GRAPH_SUCCESS) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "dy", ToString(storageShape0).c_str(),
                                              "The shape of input dy can not be an invalid tensor with a negative dim");
        return ge::GRAPH_FAILED;
    }

    // check x
    inputShape = context_->GetInputShape(INPUT_INDEX_1);
    OP_CHECK_IF(
        inputShape == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "x",
                                                 "the input shape/desc of required input x is missing in the tiling "
                                                 "context; check that the graph node provides all required inputs"),
        return ge::GRAPH_FAILED);
    auto storageShape1 = EnsureNotScalar(inputShape->GetStorageShape());
    if (CheckShapeAllPositive(storageShape1) != ge::GRAPH_SUCCESS) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "x", ToString(storageShape1).c_str(),
                                              "The shape of input x can not be an invalid tensor with a negative dim");
        return ge::GRAPH_FAILED;
    }

    // check shapes of input0 and input1 are equal
    if (CheckShapesEqual(storageShape0, storageShape1) != ge::GRAPH_SUCCESS) {
        std::string shapeMsg = ToString(storageShape0) + " and " + ToString(storageShape1);
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context_->GetNodeName(), "dy and x", shapeMsg.c_str(),
                                               "The shapes of input dy and input x should be the same");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RmsNormGradQuantEmptyTiling::CheckRstdGammaShapes(gert::Shape& gammaStorage)
{
    // check rstd
    auto inputShape = context_->GetInputShape(INPUT_INDEX_2);
    OP_CHECK_IF(
        inputShape == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "rstd",
                                                 "the input shape/desc of required input rstd is missing in the tiling "
                                                 "context; check that the graph node provides all required inputs"),
        return ge::GRAPH_FAILED);
    auto storageShape2 = EnsureNotScalar(inputShape->GetStorageShape());
    if (CheckShapeAllPositive(storageShape2) != ge::GRAPH_SUCCESS) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            context_->GetNodeName(), "rstd", ToString(storageShape2).c_str(),
            "The shape of input rstd can not be an invalid tensor with a negative dim");
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(static_cast<int64_t>(storageShape2.GetDimNum()) < MIN_DIMS_RSTD_GAMMA ||
                    static_cast<int64_t>(storageShape2.GetDimNum()) > MAX_DIMS_RSTD_GAMMA,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    context_->GetNodeName(), "rstd", std::to_string(storageShape2.GetDimNum()).c_str(),
                    ("the dim num of rstd must be in range [" + std::to_string(MIN_DIMS_RSTD_GAMMA) + ", " +
                     std::to_string(MAX_DIMS_RSTD_GAMMA) + "]")
                        .c_str()),
                return ge::GRAPH_FAILED);

    // check gamma
    inputShape = context_->GetInputShape(INPUT_INDEX_3);
    OP_CHECK_IF(inputShape == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    context_->GetNodeName(), "gamma",
                    "the input shape/desc of required input gamma is missing in the tiling context; check that the "
                    "graph node provides all required inputs"),
                return ge::GRAPH_FAILED);
    gammaStorage = EnsureNotScalar(inputShape->GetStorageShape());
    if (CheckShapeAllPositive(gammaStorage) != ge::GRAPH_SUCCESS) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            context_->GetNodeName(), "gamma", ToString(gammaStorage).c_str(),
            "The shape of input gamma can not be an invalid tensor with a negative dim");
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(static_cast<int64_t>(gammaStorage.GetDimNum()) < MIN_DIMS_RSTD_GAMMA ||
                    static_cast<int64_t>(gammaStorage.GetDimNum()) > MAX_DIMS_RSTD_GAMMA,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    context_->GetNodeName(), "gamma", std::to_string(gammaStorage.GetDimNum()).c_str(),
                    ("the dim num of gamma must be in range [" + std::to_string(MIN_DIMS_RSTD_GAMMA) + ", " +
                     std::to_string(MAX_DIMS_RSTD_GAMMA) + "]")
                        .c_str()),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RmsNormGradQuantEmptyTiling::CheckScalesOffsetXShapes(gert::Shape& gammaStorage)
{
    CalcRowsAndCols(gammaStorage);
    OP_CHECK_IF(cols_ == 0,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "gamma", ToString(gammaStorage).c_str(),
                                                      "the product of the dims of gamma must not be zero"),
                return ge::GRAPH_FAILED);

    // check scalesX (required input)
    auto inputShape = context_->GetInputShape(INPUT_INDEX_4);
    OP_CHECK_IF(inputShape == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    context_->GetNodeName(), "scales_x",
                    "the input shape/desc of required input scales_x is missing in the tiling context; check that the "
                    "graph node provides all required inputs"),
                return ge::GRAPH_FAILED);
    {
        auto storageShape4 = inputShape->GetStorageShape();
        if (storageShape4.GetDimNum() != 1 || storageShape4.GetDim(0) != 1) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "scalesX", ToString(storageShape4).c_str(),
                                                  "The shape of input scalesX should be same with [1]");
            return ge::GRAPH_FAILED;
        }
    }

    // check offsetX
    inputShape = context_->GetInputShape(INPUT_INDEX_5);
    if (inputShape != nullptr) {
        hasOffsetX_ = rms_norm_grad_quant::ComputeModeOffsetX::WITH_OFFSET_X;
        auto storageShape5 = inputShape->GetStorageShape();
        if (storageShape5.GetDimNum() != 1 || storageShape5.GetDim(0) != 1) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "offsetX", ToString(storageShape5).c_str(),
                                                  "The shape of input offsetX should be same with [1]");
            return ge::GRAPH_FAILED;
        }
    } else {
        hasOffsetX_ = rms_norm_grad_quant::ComputeModeOffsetX::WITHOUT_OFFSET_X;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RmsNormGradQuantEmptyTiling::CheckInputsShape()
{
    gert::Shape gammaStorage;
    if (CheckDyAndXShapes() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckRstdGammaShapes(gammaStorage) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckScalesOffsetXShapes(gammaStorage) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RmsNormGradQuantEmptyTiling::CheckInputsDtype()
{
    for (int i = 0; i < INPUT_NUM; i++) {
        auto inputDesc = context_->GetInputDesc(i);
        OP_CHECK_IF(
            inputDesc == nullptr,
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), inputNames[i].c_str(),
                                                     "the input desc of a required input is missing in the tiling "
                                                     "context; check that the graph node provides all required inputs"),
            return ge::GRAPH_FAILED);
        // check dtype
        auto dtype = inputDesc->GetDataType();
        if (dtype != ge::DataType::DT_FLOAT16 && dtype != ge::DataType::DT_BF16 && dtype != ge::DataType::DT_FLOAT) {
            OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), inputNames[i].c_str(), ToString(dtype).c_str(),
                                      "FLOAT, FLOAT16 or BF16");
            return ge::GRAPH_FAILED;
        }
    }

    // check scalesX (required input)
    auto scaleXDesc = context_->GetInputDesc(INPUT_INDEX_4);
    OP_CHECK_IF(scaleXDesc == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    context_->GetNodeName(), "scales_x",
                    "the input shape/desc of required input scales_x is missing in the tiling context; check that the "
                    "graph node provides all required inputs"),
                return ge::GRAPH_FAILED);
    {
        auto scaleXDtype = scaleXDesc->GetDataType();
        if (scaleXDtype != ge::DataType::DT_FLOAT && scaleXDtype != ge::DataType::DT_BF16 &&
            scaleXDtype != ge::DataType::DT_FLOAT16) {
            std::string dtypeMsg = ToString(scaleXDtype);
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "scalesX", dtypeMsg.c_str(),
                                                  "The dtype of input scalesX should be FLOAT, FLOAT16 or BF16");
            return ge::GRAPH_FAILED;
        }
    }

    // check offsetX
    auto emptyOffsetDesc = context_->GetInputDesc(INPUT_INDEX_5);
    if (emptyOffsetDesc != nullptr) {
        auto emptyOffsetType = emptyOffsetDesc->GetDataType();
        if (emptyOffsetType != ge::DataType::DT_INT32) {
            std::string emptyDtypeMsg = ToString(emptyOffsetType);
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "offsetX", emptyDtypeMsg.c_str(),
                                                  "The dtype of input offsetX should be INT32");
            return ge::GRAPH_FAILED;
        }
    }

    // check dx dtype (scales_x is required, always quant mode)
    auto emptyDxDesc = context_->GetOutputDesc(0);
    OP_CHECK_IF(
        emptyDxDesc == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "dx",
                                                 "the output desc of required output dx is missing in the tiling "
                                                 "context; check that the graph node provides all required outputs"),
        return ge::GRAPH_FAILED);
    auto edxType = emptyDxDesc->GetDataType();
    OP_CHECK_IF((edxType != ge::DataType::DT_HIFLOAT8 && edxType != ge::DataType::DT_INT8),
                OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "dx", ToString(edxType).c_str(), "HIFLOAT8 or INT8"),
                return ge::GRAPH_FAILED);

    // check dgamma dtype
    auto emptyDgammaDesc = context_->GetOutputDesc(1);
    OP_CHECK_IF(
        emptyDgammaDesc == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "dgamma",
                                                 "the output desc of required output dgamma is missing in the tiling "
                                                 "context; check that the graph node provides all required outputs"),
        return ge::GRAPH_FAILED);
    auto eDgammaType = emptyDgammaDesc->GetDataType();
    OP_CHECK_IF((eDgammaType != ge::DataType::DT_FLOAT),
                OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "dgamma", ToString(eDgammaType).c_str(), "FLOAT"),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RmsNormGradQuantEmptyTiling::GetShapeAttrsInfo()
{
    if (context_ == nullptr) {
        ReportTilingStageError("RmsNormGradQuant",
                               "GetShapeAttrsInfo: TilingContext is null; the tiling framework contract is broken");
        return ge::GRAPH_FAILED;
    }

    // check inputs shape
    if (CheckInputsShape() != ge::GRAPH_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "Inputs shape invalid.");
        return ge::GRAPH_FAILED;
    }
    // check inputs dtype
    if (CheckInputsDtype() != ge::GRAPH_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "Inputs dtype invalid.");
        return ge::GRAPH_FAILED;
    }

    // set Attrs
    auto attrs = context_->GetAttrs();
    OP_CHECK_IF(
        attrs == nullptr,
        ReportTilingStageError(context_->GetNodeName(),
                               "GetShapeAttrsInfo: GetAttrs() returned null; check the TilingContext construction"),
        return ge::GRAPH_FAILED);
    // check quant
    const char* quantMode = attrs->GetAttrPointer<char>(ATTR_INDEX_0);
    OP_CHECK_IF(
        quantMode == nullptr,
        ReportUserAttrError(
            context_->GetNodeName(),
            "the required attr quant_mode is missing in the tiling context; set the quant_mode attribute on the node"),
        return ge::GRAPH_FAILED);
    if (strcmp(quantMode, "static") == 0) {
        quantMode_ = STATIC_QUANT_MODE;
    } else {
        OP_CHECK_IF((true),
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "quant_mode", quantMode,
                                                          "the value of attr quant_mode must be \"static\""),
                    return ge::GRAPH_FAILED);
    }
    // set divMode
    const bool* divModePtr = attrs->GetBool(ATTR_INDEX_1);
    OP_CHECK_IF(
        divModePtr == nullptr,
        ReportUserAttrError(
            context_->GetNodeName(),
            "the required attr div_mode is missing in the tiling context; set the div_mode attribute on the node"),
        return ge::GRAPH_FAILED);
    divMode_ = *divModePtr ? rms_norm_grad_quant::ComputeModeDivMode::DIV_MODE :
                             rms_norm_grad_quant::ComputeModeDivMode::NOT_DIV_MODE;
    return ge::GRAPH_SUCCESS;
}

bool RmsNormGradQuantEmptyTiling::IsCapable()
{
    const gert::StorageShape* dy_shape = context_->GetInputShape(0);
    const gert::StorageShape* gamma = context_->GetInputShape(3);
    auto gamma_dim_num = gamma->GetStorageShape().GetDimNum();
    auto dyDimNum = dy_shape->GetStorageShape().GetDimNum();
    if (dyDimNum < gamma_dim_num) {
        return false;
    }
    int64_t row_val = 1;
    for (uint32_t i = 0; i < dyDimNum - gamma_dim_num; i++) {
        row_val *= dy_shape->GetStorageShape().GetDim(i);
    }
    if (row_val == 0) {
        return true; // 高优先级
    }
    return false;
}

uint64_t RmsNormGradQuantEmptyTiling::GetTilingKey() const
{
    rms_norm_grad_quant::RmsNormGradQuantTilingKey tilingKey;
    tilingKey.SetComputeModeDgamma(computeModeDgamma_);
    return tilingKey.GetTilingKey();
}

ge::graphStatus RmsNormGradQuantEmptyTiling::PostTiling()
{
    context_->SetBlockDim(aivCoreNum_);
    auto emptyRawData = context_->GetRawTilingData();
    OP_CHECK_IF(sizeof(tilingData_) > emptyRawData->GetCapacity(),
                ReportTilingStageError(context_->GetNodeName(), "PostTiling: tiling data size " +
                                                                    std::to_string(sizeof(tilingData_)) +
                                                                    " exceeds the tiling buffer capacity " +
                                                                    std::to_string(emptyRawData->GetCapacity())),
                return ge::GRAPH_FAILED);
    auto emptyCapacity = emptyRawData->GetCapacity();
    void* emptyDataPtr = emptyRawData->GetData();
    OP_CHECK_IF(
        emptyDataPtr == nullptr,
        ReportTilingStageError(
            context_->GetNodeName(),
            "PostTiling: the data pointer of the raw tiling buffer is null; check the TilingContext construction"),
        return ge::GRAPH_FAILED);
    void* emptyStructPtr = static_cast<void*>(&tilingData_);
    OP_CHECK_IF(emptyStructPtr == nullptr,
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "PostTiling: emptyStructPtr is null."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(memcpy_s(emptyDataPtr, emptyCapacity, emptyStructPtr, sizeof(tilingData_)) != 0,
                ReportTilingStageError(
                    context_->GetNodeName(),
                    "PostTiling: memcpy_s to the tiling buffer failed, dest capacity=" + std::to_string(emptyCapacity)),
                return ge::GRAPH_FAILED);
    emptyRawData->SetDataSize(sizeof(tilingData_));

    size_t* emptyWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_IF(emptyWorkspace == nullptr,
                ReportTilingStageError(context_->GetNodeName(),
                                       "PostTiling: GetWorkspaceSizes(1) returned null; required output-slot count is "
                                       "1. Check the TilingContext construction, not the user device allocation"),
                return ge::GRAPH_FAILED);
    emptyWorkspace[0] = workspaceSize_;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RmsNormGradQuantEmptyTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

ge::graphStatus RmsNormGradQuantEmptyTiling::GetWorkspaceSize()
{
    fe::PlatFormInfos* platformInfoPtr = context_->GetPlatformInfo();
    OP_CHECK_IF(
        platformInfoPtr == nullptr,
        ReportTilingStageError(
            context_->GetNodeName(),
            "GetPlatformInfo: platform info is null; check the platform info query and the OPP/SoC installation"),
        return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    workspaceSize_ = ascendcPlatform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RmsNormGradQuantEmptyTiling::CalcUsedCoreNumGamma()
{
    if (cols_ <= MAX_CORE_COLS) {
        // 单核计算单colset
        usedCoreNumDG_ = 1;
        colsPerCoreDG_ = cols_;
        colsLastCoreDG_ = cols_;
        coreUbBlockCount_ = 0;
        tailUbCols_ = colsPerCoreDG_;
        colsPerUBDG_ = colsPerCoreDG_;
        lastCoreBlockCount_ = 0;
        lastCoreTailUbCols_ = colsLastCoreDG_;
    } else {
        // 多核计算
        ge::graphStatus result = ge::GRAPH_SUCCESS;
        usedCoreNumDG_ = aivCoreNum_;
        colsPerCoreDG_ = Ops::Base::CeilDiv(cols_, usedCoreNumDG_);
        colsPerUBDG_ = colsPerCoreDG_;
        colsLastCoreDG_ = cols_ - colsPerCoreDG_ * (usedCoreNumDG_ - 1);
        result = CalcTilingDataDgamma();
        return result;
    }
    return ge::GRAPH_SUCCESS;
}

int32_t RmsNormGradQuantEmptyTiling::NearestLowerPowerOfTwo(int32_t temp)
{
    int64_t power = 0;
    int32_t powerofTwoValueDG = 0;
    while (power <= temp) {
        powerofTwoValueDG += 1;
        power = std::pow(TWO, powerofTwoValueDG);
    }
    return powerofTwoValueDG - 1;
}

ge::graphStatus RmsNormGradQuantEmptyTiling::CalcTilingDataDgamma()
{
    if (static_cast<uint64_t>(ubSize_) >= BUFFER_NUM * (colsPerCoreDG_ * FLOATBYTESIZE)) {
        // full-load
        coreUbBlockCount_ = 0;
        tailUbCols_ = colsPerCoreDG_;
        lastCoreBlockCount_ = 0;
        lastCoreTailUbCols_ = colsLastCoreDG_;
    } else {
        // UB最多存放多少列
        int maxRowsNumDG_ = ubSize_ / (BUFFER_NUM * FLOATBYTESIZE);
        OP_CHECK_IF(maxRowsNumDG_ <= 0,
                    ReportTilingStageError(context_->GetNodeName(),
                                           "CalcTilingDataDgamma: maxRowsNumDG_ is " + std::to_string(maxRowsNumDG_) +
                                               "; the UB cannot fit the minimum dgamma row buffer"),
                    return ge::GRAPH_FAILED);
        colsPerUBDG_ = std::pow(TWO, NearestLowerPowerOfTwo(maxRowsNumDG_));
        OP_CHECK_IF(
            colsPerUBDG_ <= 0,
            ReportTilingStageError(context_->GetNodeName(), "CalcTilingDataDgamma: colsPerUBDG_ is " +
                                                                std::to_string(colsPerUBDG_) + "; invalid UB split"),
            return ge::GRAPH_FAILED);
        coreUbBlockCount_ = (colsPerCoreDG_ + colsPerUBDG_ - 1) / colsPerUBDG_ - 1;
        tailUbCols_ = colsPerCoreDG_ - colsPerUBDG_ * coreUbBlockCount_;
        if (colsPerUBDG_ > colsLastCoreDG_) {
            lastCoreBlockCount_ = 0;
            lastCoreTailUbCols_ = colsLastCoreDG_;
        } else {
            lastCoreBlockCount_ = (colsLastCoreDG_ + colsPerUBDG_ - 1) / colsPerUBDG_ - 1;
            lastCoreTailUbCols_ = colsLastCoreDG_ - colsPerUBDG_ * lastCoreBlockCount_;
        }
    }
    return ge::GRAPH_SUCCESS;
}

void RmsNormGradQuantEmptyTiling::LogTilingResult() { OP_LOGI(OP_NAME, "rows: %ld, cols_: %ld", rows_, cols_); }

ge::graphStatus RmsNormGradQuantEmptyTiling::DoOpTiling()
{
    tilingKey_ = EMPTY_TENSOR_KEY;
    computeModeDx_ = rms_norm_grad_quant::ComputeModeDx::FULL_LOAD;
    computeModeDgamma_ = rms_norm_grad_quant::ComputeModeDgamma::EMPTY;
    // split cores
    ge::graphStatus result = CalcUsedCoreNumGamma();
    if (result != ge::GRAPH_SUCCESS) {
        return result;
    }

    tilingData_.colsPerUBDG = colsPerUBDG_;
    tilingData_.tailUbCols = tailUbCols_;
    tilingData_.coreUbBlockCount = coreUbBlockCount_;
    tilingData_.lastCoreBlockCount = lastCoreBlockCount_;
    tilingData_.lastCoreTailUbCols = lastCoreTailUbCols_;
    tilingData_.ubSize = ubSize_;
    tilingData_.cols = cols_;
    tilingData_.usedCoreNumDG = usedCoreNumDG_;
    tilingData_.colsPerCoreDG = colsPerCoreDG_;
    tilingData_.colsLastCoreDG = colsLastCoreDG_;
    LogTilingResult();
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(RmsNormGradQuant, RmsNormGradQuantEmptyTiling, 100);
} // namespace optiling
