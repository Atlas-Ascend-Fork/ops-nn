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
 * \file rms_norm_grad_regbase_tiling.cpp
 * \brief RmsNormGrad regbase tiling file
 */

#include "rms_norm_grad_error_report.h"
#include <cstdint>
#include <limits>

#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "util/math_util.h"
#include "rms_norm_grad_tiling.h"

namespace optiling {
static constexpr auto& ReportTilingStageError = Ops::NN::ErrorReport::ReportRmsNormGradError;

using namespace Ops::Base;
constexpr int64_t MIN_DATANUM_PER_CORE = 1024;
constexpr int64_t UB_RESERVED_SIZE = 256;
constexpr uint32_t MIN_WORKSPACE_SIZE = 0;
constexpr int64_t INPUT_NUM = 4;
constexpr int64_t OUTPUT_NUM = 2;
constexpr int64_t BUFFER_NUM = 2;
constexpr int64_t ATTR_INDEX_0 = 0;
constexpr int64_t ATTR_INDEX_1 = 1;
constexpr int64_t INPUT_INDEX_0 = 0;
constexpr int64_t INPUT_INDEX_1 = 1;
constexpr int64_t INPUT_INDEX_2 = 2;
constexpr int64_t INPUT_INDEX_3 = 3;
constexpr int64_t INPUT_INDEX_4 = 4;
constexpr int64_t TWO = 2;
constexpr int64_t THREE = 3;
constexpr int64_t FLOATBYTESIZE = 4;
constexpr int64_t DX_UB_FACTOR = 6144;
constexpr int64_t DX_SPLIT_D_UB_FACTOR = 4096; // keep in sync with kernel UB_FACTOR_DX_SPLIT_D
constexpr uint32_t REG_BASE_KEY = 7000;
constexpr uint32_t DX_SPLIT_KEY = 10;
constexpr uint32_t DG_SPLIT_KEY = 1;
const std::string OP_NAME = "RmsNormGrad";

ge::graphStatus RmsNormGradRegbaseTiling::GetPlatformInfo()
{
    auto platformInfo = context_->GetPlatformInfo(); // 判断条件修改
    if (platformInfo != nullptr) {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        uint64_t ubSizePlatform;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
        ubSize_ = ubSizePlatform;
        aivCoreNum_ = ascendcPlatform.GetCoreNumAiv();
        blockSize_ = Ops::Base::GetUbBlockSize(context_);
        vecRegSize_ = Ops::Base::GetVRegSize(context_);
    }
    vlFp32_ = vecRegSize_ / sizeof(float);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RmsNormGradRegbaseTiling::CheckShapeAllPositive(gert::Shape& shape)
{
    for (size_t i = 0; i < shape.GetDimNum(); i++) {
        OP_CHECK_IF(shape.GetDim(i) <= 0,
                    OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(),
                                           "Dim %lu of input should be positive, but actual %ld.", i, shape.GetDim(i)),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RmsNormGradRegbaseTiling::CheckShapesEqual(gert::Shape& lhsShape, gert::Shape& rhsShape)
{
    OP_CHECK_IF(lhsShape.GetDimNum() != rhsShape.GetDimNum(),
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(),
                                       "The numbers of dims of the two shapes are not equal: %zu vs %zu",
                                       lhsShape.GetDimNum(), rhsShape.GetDimNum()),
                return ge::GRAPH_FAILED);

    for (size_t i = 0; i < lhsShape.GetDimNum(); i++) {
        OP_CHECK_IF(lhsShape.GetDim(i) != rhsShape.GetDim(i),
                    OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "Dim %lu of shapes are not equal: %ld vs %ld", i,
                                           lhsShape.GetDim(i), rhsShape.GetDim(i)),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

void RmsNormGradRegbaseTiling::CalcRowsAndCols(gert::Shape& xShape, gert::Shape& gammaShape)
{
    // Regbase 入口已检查 int64 行数和总元素数；不能再收窄到 uint32。
    rows_ = 1;
    cols_ = 1;
    for (size_t i = 0; i < xShape.GetDimNum() - gammaShape.GetDimNum(); i++) {
        rows_ *= xShape.GetDim(i);
    }
    for (size_t i = 0; i < gammaShape.GetDimNum(); i++) {
        cols_ *= gammaShape.GetDim(i);
    }
}

ge::graphStatus RmsNormGradRegbaseTiling::CheckInputsShape()
{
    // check dy
    auto inputShape = context_->GetInputShape(INPUT_INDEX_0);
    OP_CHECK_IF(
        inputShape == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "dy",
                                                 "the input desc of required input dy is missing in the tiling "
                                                 "context; check that the graph node provides all required inputs"),
        return ge::GRAPH_FAILED);
    auto storageShape0 = inputShape->GetStorageShape();
    if (CheckShapeAllPositive(storageShape0) != ge::GRAPH_SUCCESS) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "dy", ToString(storageShape0).c_str(),
                                              "All axes of input dy must be positive numbers");
        return ge::GRAPH_FAILED;
    }

    // check x
    inputShape = context_->GetInputShape(INPUT_INDEX_1);
    OP_CHECK_IF(
        inputShape == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "x",
                                                 "the input desc of required input x is missing in the tiling context; "
                                                 "check that the graph node provides all required inputs"),
        return ge::GRAPH_FAILED);
    auto storageShape1 = inputShape->GetStorageShape();
    if (CheckShapeAllPositive(storageShape1) != ge::GRAPH_SUCCESS) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "x", ToString(storageShape1).c_str(),
                                              "All axes of input x must be positive numbers");
        return ge::GRAPH_FAILED;
    }

    // check shapes of input0 and input1 are equal
    if (CheckShapesEqual(storageShape0, storageShape1) != ge::GRAPH_SUCCESS) {
        std::string shapeMsg = ToString(storageShape0) + " and " + ToString(storageShape1);
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context_->GetNodeName(), "dy and x", shapeMsg.c_str(),
                                               "The shapes of input dy and input x must be the same");
        return ge::GRAPH_FAILED;
    }

    // check rstd
    inputShape = context_->GetInputShape(INPUT_INDEX_2);
    OP_CHECK_IF(
        inputShape == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "rstd",
                                                 "the input desc of required input rstd is missing in the tiling "
                                                 "context; check that the graph node provides all required inputs"),
        return ge::GRAPH_FAILED);
    auto storageShape2 = inputShape->GetStorageShape();
    if (CheckShapeAllPositive(storageShape2) != ge::GRAPH_SUCCESS) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "rstd", ToString(storageShape2).c_str(),
                                              "All axes of input rstd must be positive numbers");
        return ge::GRAPH_FAILED;
    }

    // check gamma
    inputShape = context_->GetInputShape(INPUT_INDEX_3);
    OP_CHECK_IF(
        inputShape == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "gamma",
                                                 "the input desc of required input gamma is missing in the tiling "
                                                 "context; check that the graph node provides all required inputs"),
        return ge::GRAPH_FAILED);
    auto storageShape3 = inputShape->GetStorageShape();
    if (CheckShapeAllPositive(storageShape3) != ge::GRAPH_SUCCESS) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "gamma", ToString(storageShape3).c_str(),
                                              "All axes of input gamma must be positive numbers");
        return ge::GRAPH_FAILED;
    }

    CalcRowsAndCols(storageShape0, storageShape3);

    // rstd 元素数必须等于 x 的行数 M（公开契约 rstd_shape=x_shape[0:n]，
    // GEIR 允许末尾补 1 后元素数不变）。缺失该检查时 8 维 rstd 等元素数不符的非法形状
    // 会通过 tiling 并上板执行。
    int64_t rstdShapeSize = 1;
    for (size_t i = 0; i < storageShape2.GetDimNum(); i++) {
        rstdShapeSize *= storageShape2.GetDim(i);
    }
    OP_CHECK_IF(
        rstdShapeSize != rows_,
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context_->GetNodeName(), "rstd", ToString(storageShape2).c_str(),
                                               "The element count of input rstd must equal the row count of input x"),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RmsNormGradRegbaseTiling::CheckInputsDtypeAndFormat()
{
    const std::vector<std::string> inputNames = {"dy", "x", "rstd", "gamma"};
    for (int i = 0; i < INPUT_NUM; i++) {
        auto inputDesc = context_->GetInputDesc(i);
        OP_CHECK_IF(
            inputDesc == nullptr,
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), inputNames[i].c_str(),
                                                     "the input desc of a required input is missing in the tiling "
                                                     "context; check that the graph node provides all required inputs"),
            return ge::GRAPH_FAILED);
        // check format
        auto format = inputDesc->GetFormat().GetStorageFormat();
        if (format != ge::FORMAT_ND) {
            OP_LOGE_FOR_INVALID_FORMAT(context_->GetNodeName(), inputNames[i].c_str(), ToString(format).c_str(), "ND");
            return ge::GRAPH_FAILED;
        }
    }

    auto dyDesc = context_->GetInputDesc(0);
    OP_CHECK_IF(
        dyDesc == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "dy",
                                                 "the input desc of required input dy is missing in the tiling "
                                                 "context; check that the graph node provides all required inputs"),
        return ge::GRAPH_FAILED);
    dyDtype_ = dyDesc->GetDataType();
    OP_CHECK_IF(
        (dyDtype_ != ge::DataType::DT_FLOAT16 && dyDtype_ != ge::DataType::DT_BF16 &&
         dyDtype_ != ge::DataType::DT_FLOAT),
        OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "dy", ToString(dyDtype_).c_str(), "FLOAT, FLOAT16 or BF16"),
        return ge::GRAPH_FAILED);

    auto xDesc = context_->GetInputDesc(1);
    OP_CHECK_IF(
        xDesc == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "x",
                                                 "the input desc of required input x is missing in the tiling context; "
                                                 "check that the graph node provides all required inputs"),
        return ge::GRAPH_FAILED);
    auto xDtype = xDesc->GetDataType();
    if (dyDtype_ != xDtype) {
        std::string dtypeMsg = ToString(xDtype) + " and " + ToString(dyDtype_);
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context_->GetNodeName(), "x and dy", dtypeMsg.c_str(),
                                               "The dtypes of input x and input dy must be the same");
        return ge::GRAPH_FAILED;
    }

    auto rstdDesc = context_->GetInputDesc(2);
    OP_CHECK_IF(
        rstdDesc == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "rstd",
                                                 "the input desc of required input rstd is missing in the tiling "
                                                 "context; check that the graph node provides all required inputs"),
        return ge::GRAPH_FAILED);
    auto rstdDtype = rstdDesc->GetDataType();
    OP_CHECK_IF((rstdDtype != ge::DataType::DT_FLOAT),
                OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "rstd", ToString(rstdDtype).c_str(), "FLOAT"),
                return ge::GRAPH_FAILED);

    auto gammaDesc = context_->GetInputDesc(3);
    OP_CHECK_IF(
        gammaDesc == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "gamma",
                                                 "the input desc of required input gamma is missing in the tiling "
                                                 "context; check that the graph node provides all required inputs"),
        return ge::GRAPH_FAILED);
    auto gammaDtype = gammaDesc->GetDataType();
    if (gammaDtype != ge::DataType::DT_FLOAT && gammaDtype != dyDtype_) {
        std::string dtypeMsg = ToString(gammaDtype);
        std::string reasonMsg = "The dtype of input gamma must be FLOAT or the same as the dtype {" +
                                ToString(dyDtype_) + "} of input dy";
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "gamma", dtypeMsg.c_str(), reasonMsg.c_str());
        return ge::GRAPH_FAILED;
    }

    auto dxDesc = context_->GetOutputDesc(0);
    OP_CHECK_IF(
        dxDesc == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "dx",
                                                 "the output desc of required output dx is missing in the tiling "
                                                 "context; check that the graph node provides all required outputs"),
        return ge::GRAPH_FAILED);
    auto dxDtype = dxDesc->GetDataType();
    if (dyDtype_ != dxDtype) {
        std::string dtypeMsg = ToString(dxDtype) + " and " + ToString(dyDtype_);
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context_->GetNodeName(), "dx and dy", dtypeMsg.c_str(),
                                               "The dtypes of output dx and input dy must be the same");
        return ge::GRAPH_FAILED;
    }

    auto dgammaDesc = context_->GetOutputDesc(1);
    OP_CHECK_IF(
        dgammaDesc == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "dgamma",
                                                 "the output desc of required output dgamma is missing in the tiling "
                                                 "context; check that the graph node provides all required outputs"),
        return ge::GRAPH_FAILED);
    auto dgammaDtype = dgammaDesc->GetDataType();
    OP_CHECK_IF((dgammaDtype != ge::DataType::DT_FLOAT),
                OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "dgamma", ToString(dgammaDtype).c_str(), "FLOAT"),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RmsNormGradRegbaseTiling::GetShapeAttrsInfo()
{
    if (context_ == nullptr) {
        ReportTilingStageError("RmsNormGrad",
                               "GetShapeAttrsInfo: TilingContext is null; the tiling framework contract is broken");
        return ge::GRAPH_FAILED;
    }

    // check inputs shape
    if (CheckInputsShape() != ge::GRAPH_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "Inputs shape invalid.");
        return ge::GRAPH_FAILED;
    }
    // check inputs dtype and format
    if (CheckInputsDtypeAndFormat() != ge::GRAPH_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "Inputs dtype/format invalid.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

bool RmsNormGradRegbaseTiling::IsCapable() { return true; }

uint64_t RmsNormGradRegbaseTiling::GetTilingKey() const { return tilingKey_; }

ge::graphStatus RmsNormGradRegbaseTiling::PostTiling()
{
    context_->SetBlockDim(aivCoreNum_);
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_IF(currentWorkspace == nullptr,
                ReportTilingStageError(context_->GetNodeName(),
                                       "PostTiling: GetWorkspaceSizes(1) returned null; required output-slot count is "
                                       "1. Check the TilingContext construction, not the user device allocation"),
                return ge::GRAPH_FAILED);
    currentWorkspace[0] = workspaceSize_;
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RmsNormGradRegbaseTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

ge::graphStatus RmsNormGradRegbaseTiling::GetWorkspaceSize()
{
    workspaceSize_ = MIN_WORKSPACE_SIZE;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RmsNormGradRegbaseTiling::CalcTilingDataDx()
{
    blockFactorDx_ = Ops::Base::CeilDiv(rows_, static_cast<int64_t>(aivCoreNum_));
    usedCoreNumDx_ = Ops::Base::CeilDiv(rows_, blockFactorDx_);
    if (cols_ > DX_UB_FACTOR) {
        tilingKey_ += DX_SPLIT_KEY;
        // bodyPart_ 取小于 cols_ 的最大二次幂，确保 Split-D 前半段覆盖完整。
        bodyPart_ = 1;
        while (bodyPart_ < Ops::Base::CeilDiv(cols_, TWO)) {
            bodyPart_ *= TWO;
        }
        // Split-D kernel folds column sums through a fixed three-level accumulator (each level
        // holds ONCE_VECTOR_SIZE entries, i.e. the vector register size, with no fold-out at the
        // top; see ComputeMultiLevelReduce in rms_norm_grad_regbase_common.h). One chunk is
        // DX_SPLIT_D_UB_FACTOR columns, so the tree saturates at
        // vecRegSize_^3 * DX_SPLIT_D_UB_FACTOR bodyPart_ columns. Past that the top-level merge
        // writes beyond level2Buf_ into the adjacent tmpSum buffer (silent wrong dx), so cap
        // the body part at the tree capacity.
        const int64_t splitDMaxBodyPart = static_cast<int64_t>(vecRegSize_) * vecRegSize_ * vecRegSize_ *
                                          DX_SPLIT_D_UB_FACTOR;
        OP_CHECK_IF(
            bodyPart_ > splitDMaxBodyPart,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "gamma", std::to_string(cols_).c_str(),
                                                  "Column count exceeds the dx Split-D reduction tree capacity"),
            return ge::GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}

void RmsNormGradRegbaseTiling::CalcUsedCoreNumGamma()
{
    cols_sets_ = (cols_ + vlFp32_ - 1) / vlFp32_;
    if (cols_sets_ <= aivCoreNum_) {
        // 单核计算单colset
        isMultiColset_ = false;
        usedCoreNumDG_ = cols_sets_;
        colsPerCoreDG_ = vlFp32_;
        colsPerTailCoreDG_ = cols_ - (cols_sets_ - 1) * vlFp32_;
        tailCoreNumDG_ = 1;
        colsLastCoreDG_ = colsPerTailCoreDG_;
    } else {
        // 单核计算多个colset
        isMultiColset_ = true;
        usedCoreNumDG_ = aivCoreNum_;
        colsPerCoreDG_ = (cols_sets_ / usedCoreNumDG_) * vlFp32_;
        if (colsPerCoreDG_ * usedCoreNumDG_ > cols_) {
            colsPerCoreDG_ = colsPerCoreDG_ - vlFp32_;
        }
        colsPerTailCoreDG_ = colsPerCoreDG_ + vlFp32_;
        tailCoreNumDG_ = cols_sets_ - (colsPerCoreDG_ / vlFp32_ * usedCoreNumDG_);
        colsLastCoreDG_ = cols_ - (cols_sets_ - 1) * vlFp32_;
    }
}

int64_t RmsNormGradRegbaseTiling::GetSizeOfBlockAlign(int64_t nonAlignSize)
{
    return (nonAlignSize + blockSize_ - 1) / blockSize_ * blockSize_;
}

int32_t RmsNormGradRegbaseTiling::NearestLowerPowerOfTwo(int64_t temp)
{
    int64_t power = 0;
    int32_t powerofTwoValueDG = 0;
    while (power <= temp) {
        powerofTwoValueDG += 1;
        power = std::pow(TWO, powerofTwoValueDG);
    }
    return powerofTwoValueDG - 1;
}

ge::graphStatus RmsNormGradRegbaseTiling::CalcTilingDataDgamma()
{
    // The full-load budget multiplies rows_ by ~(24*vlFp32_+8) bytes per row; at int64-scale
    // row counts this overflows before the result could compare against any UB size, and
    // such inputs can never fit any UB. Reject cleanly instead of wrapping into a bogus
    // full-load decision.
    // The 1024-row headroom absorbs the three GetSizeOfBlockAlign paddings (< blockSize each)
    // and the (rows_+1) term, so the comparisons below stay clear of overflow at the bound.
    const int64_t dgammaUbBudgetPerRow = TWO * FLOATBYTESIZE * (3 * static_cast<int64_t>(vlFp32_) + 1);
    OP_CHECK_IF(rows_ > std::numeric_limits<int64_t>::max() / dgammaUbBudgetPerRow - 1024,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "dy", std::to_string(rows_).c_str(),
                                                      "row count exceeds the dgamma UB budget limit"),
                return ge::GRAPH_FAILED);
    // dy, x, gamma
    int64_t xUbSizeForOneColSet = GetSizeOfBlockAlign(rows_ * FLOATBYTESIZE) * vlFp32_;
    int64_t dyUbSizeForOneColSet = GetSizeOfBlockAlign(rows_ * FLOATBYTESIZE) * vlFp32_;
    int64_t rstdUbSize = GetSizeOfBlockAlign(rows_ * FLOATBYTESIZE);
    int64_t inputUbSizeForOneColSet = xUbSizeForOneColSet + dyUbSizeForOneColSet + rstdUbSize;

    // dgamma
    int64_t outputUbSizeForOneColSet = GetSizeOfBlockAlign((rows_ + 1) * FLOATBYTESIZE) * vlFp32_;
    colsPerUBDG_ = vlFp32_;
    if (static_cast<int64_t>(ubSize_) >= TWO * (inputUbSizeForOneColSet + outputUbSizeForOneColSet)) {
        // full-load
        isFullLoadDG_ = true;
        rowsPerUBDG_ = rows_;
    } else {
        // UB二分累加
        isFullLoadDG_ = false;
        tilingKey_ += DG_SPLIT_KEY;
        // 反算一次UB能放下多少数据rows
        // 一行数据的buffer为(dy + x + dgamma + dgamma1) *64 + (binaryAddCache + rstd)
        maxRowsNumDG_ = ubSize_ / BUFFER_NUM / ((vlFp32_ * 4 + TWO) * FLOATBYTESIZE);
        rowsPerUBDG_ = std::pow(TWO, NearestLowerPowerOfTwo(maxRowsNumDG_));
        OP_CHECK_IF(maxRowsNumDG_ <= 0,
                    ReportTilingStageError(context_->GetNodeName(),
                                           "CalcTilingDataDgamma: maxRowsNumDG_ is " + std::to_string(maxRowsNumDG_) +
                                               "; the UB cannot fit the minimum dgamma row buffer"),
                    return ge::GRAPH_FAILED);
        totalBlockCountDG_ = (rows_ + rowsPerUBDG_ - 1) / rowsPerUBDG_;
        mainBlockCountDG_ = totalBlockCountDG_;
        tailBlockCountwithPadDG_ = 0;
        if (rows_ % rowsPerUBDG_) {
            mainBlockCountDG_ = totalBlockCountDG_ - 1;
            tailBlockCountwithPadDG_ = 1;
        }
        binaryAddKDG_ = NearestLowerPowerOfTwo(mainBlockCountDG_);
        powerOfTwoBlockCountDG_ = static_cast<int64_t>(std::pow(TWO, binaryAddKDG_));
        tailBlockCountWithoutPadDG_ = mainBlockCountDG_ - powerOfTwoBlockCountDG_;
    }
    int32_t n = NearestLowerPowerOfTwo(rows_);
    rowsTailDG_ = rows_ - static_cast<int64_t>(std::pow(TWO, n));
    return ge::GRAPH_SUCCESS;
}

void RmsNormGradRegbaseTiling::LogTilingResult() { OP_LOGI(OP_NAME, "rows: %ld, cols_: %ld", rows_, cols_); }

ge::graphStatus RmsNormGradRegbaseTiling::DoOpTiling()
{
    ge::graphStatus result = ge::GRAPH_SUCCESS;
    tilingKey_ = REG_BASE_KEY;
    // split cores
    CalcUsedCoreNumGamma();

    // choose template and calc ub buffer size
    result = CalcTilingDataDgamma();
    OP_CHECK_IF(result != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(OP_NAME.c_str(), "Regbase template do op tiling dgamma failed."), return result);

    result = CalcTilingDataDx();
    OP_CHECK_IF(result != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(OP_NAME.c_str(), "Regbase template do op tiling dx failed."), return result);

    tilingData_.dxTilingData.set_cols(cols_);
    tilingData_.dxTilingData.set_rows(rows_);
    tilingData_.dxTilingData.set_blockFactorDx(blockFactorDx_);
    tilingData_.dxTilingData.set_bodyPart(bodyPart_);
    tilingData_.dxTilingData.set_usedCoreNumDx(usedCoreNumDx_);

    tilingData_.set_blockSize(blockSize_);
    tilingData_.set_usedCoreNumDG(usedCoreNumDG_);
    tilingData_.set_colsPerCoreDG(colsPerCoreDG_);
    tilingData_.set_rowsPerUBDG(rowsPerUBDG_);
    tilingData_.set_vlFp32(vlFp32_);
    tilingData_.set_colsPerTailCoreDG(colsPerTailCoreDG_);
    tilingData_.set_isFullLoad(isFullLoadDG_);
    tilingData_.set_isMultiColset(isMultiColset_);
    tilingData_.set_colsLastCoreDG(colsLastCoreDG_);
    tilingData_.set_tailCoreNumDG(tailCoreNumDG_);
    tilingData_.set_powerofTwoValueDG(powerofTwoValueDG_);
    tilingData_.set_rowsTailDG(rowsTailDG_);

    tilingData_.set_totalBlockCountDG(totalBlockCountDG_);
    tilingData_.set_mainBlockCountDG(mainBlockCountDG_);
    tilingData_.set_tailBlockCountwithPadDG(tailBlockCountwithPadDG_);
    tilingData_.set_powerOfTwoBlockCountDG(powerOfTwoBlockCountDG_);
    tilingData_.set_tailBlockCountWithoutPadDG(tailBlockCountWithoutPadDG_);
    tilingData_.set_binaryAddKDG(binaryAddKDG_);

    LogTilingResult();
    return result;
}

REGISTER_TILING_TEMPLATE("RmsNormGrad", RmsNormGradRegbaseTiling, 200);
} // namespace optiling
