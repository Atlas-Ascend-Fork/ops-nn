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
 * \file dynamic_block_mx_quant_tiling.cpp
 * \brief
 */

#include "dynamic_block_mx_quant_tiling.h"
#include <cmath>
#include "op_common/op_host/util/platform_util.h"
#include "error_util.h"
#include "util/math_util.h"
#include "quant/dynamic_block_mx_quant/op_kernel/arch35/dynamic_block_mx_quant_struct.h"

using namespace std;
using namespace ge;
using namespace AscendC;
using namespace DynamicBlockMxQuantOp;

namespace optiling {
// Tiling阶段内部状态类失败(框架对象为空/内部处理失败)统一走 OP_LOGE 自带的 EZ9999 内部码上报, 不占用用户错误码段
static void ReportTilingInternalFailure(const char* opName, const std::string& reason)
{
    OP_LOGE(opName != nullptr ? opName : "DynamicBlockMxQuant", "%s", reason.c_str());
}

// 平台信息缺失属于用户可处理的外部错误, 保留 EZ1008 用户码
static void ReportTilingStageError(const char* opName, const std::string& reason)
{
    const std::vector<const char*> msgKey = {"opName", "reason"};
    const std::vector<const char*> msgValue = {opName != nullptr ? opName : "DynamicBlockMxQuant", reason.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1008", msgKey, msgValue);
}

constexpr int64_t INDEX_ATTR_ROUND_MODE = 0;
constexpr int64_t INDEX_ATTR_DST_DTYPE = 1;
constexpr int64_t INDEX_ATTR_SCALE_ALG = 2;
constexpr int64_t INDEX_ATTR_DST_TYPE_MAX = 3;
constexpr int64_t INDEX_ATTR_MAX_LOW_BOUND = 4;
constexpr int64_t BYTES_OF_INPUT_TYPE = 2;
constexpr int64_t BYTES_OF_FP32_INPUT_TYPE = 4;
constexpr int64_t BYTES_OF_RECIPROCAL_SCALE_TYPE = 2;
constexpr int64_t BYTES_OF_OUTPUT_Y_TYPE = 1;
constexpr int64_t DIGIT_ONE = 1;
constexpr int64_t DIGIT_TWO = 2;
constexpr int64_t N_BUFFER = 2;
constexpr int64_t DIGIT_ZERO = 0;
constexpr float DIGIT_ZERO_FLOAT = 0.0;
constexpr float DST_TYPE_MAX_LOWER_BOUND = 6.0;
constexpr float DST_TYPE_MAX_UPPER_BOUND = 12.0;
constexpr int64_t DIGIT_64 = 64;
constexpr int64_t gatherCommandRequire = 256;
const std::set<ge::DataType> INPUT_SUPPORT_DTYPE_SET = {ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT};
const std::set<ge::DataType> Y_SUPPORT_DTYPE_SET = {ge::DT_FLOAT4_E2M1, ge::DT_FLOAT4_E1M2, ge::DT_FLOAT8_E4M3FN,
                                                    ge::DT_FLOAT8_E5M2};
const std::set<ge::DataType> Y_SUPPORT_DTYPE_FP4_SET = {ge::DT_FLOAT4_E2M1, ge::DT_FLOAT4_E1M2};
const std::set<ge::DataType> Y_SUPPORT_DTYPE_FP8_SET = {ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2};
const std::set<ge::DataType> MX_SCALE_SUPPORT_DTYPE_SET = {ge::DT_FLOAT8_E8M0};
constexpr int64_t BLOCK_SIZE = 32;
constexpr int64_t BASE_BLOCK_SIZE_ROW = 64;
constexpr int64_t BASE_BLOCK_SIZE_COL = 256;
constexpr int64_t BLOCK_SIZE_ROW = 32;
constexpr int64_t BLOCK_SIZE_COL = 32;
constexpr int64_t RESERVED_UB_SIZE = 1024; // 预留空间

RoundModeList DynamicBlockMxQuantTiling::GetRoundMode(const std::string& roundMode) const
{
    if (roundMode == "rint") {
        return RoundModeList::MODE_RINT;
    } else if (roundMode == "round") {
        return RoundModeList::MODE_ROUND;
    } else if (roundMode == "floor") {
        return RoundModeList::MODE_FLOOR;
    }
    return RoundModeList::MODE_UNDEFINED;
}

// roundMode, dstType
ge::graphStatus DynamicBlockMxQuantTiling::GetAttr()
{
    auto* attrs = context_->GetAttrs();
    OP_CHECK_IF(attrs == nullptr,
                ReportTilingInternalFailure(
                    context_->GetNodeName(),
                    "GetShapeAttrsInfo: GetAttrs() returned null; check the TilingContext construction"),
                return ge::GRAPH_FAILED);

    auto outputYPtr = context_->GetOutputDesc(0);
    OP_CHECK_IF(outputYPtr == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "y",
                                                         "the output desc of y is missing in the tiling context; check "
                                                         "that the graph node provides all required outputs"),
                return ge::GRAPH_FAILED);
    auto yDtype = outputYPtr->GetDataType();
    ge::graphStatus ret = CheckRoundModeAndDstType(attrs, yDtype);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    ret = CheckScaleAlgAttr(attrs, yDtype);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    return CheckDstTypeMaxAndMaxLowBound(attrs, yDtype);
}

ge::graphStatus DynamicBlockMxQuantTiling::CheckRoundModeAndDstType(const gert::RuntimeAttrs* attrs,
                                                                    ge::DataType yDtype)
{
    auto* attrRoundMode = attrs->GetAttrPointer<char>(INDEX_ATTR_ROUND_MODE);
    OP_CHECK_IF(attrRoundMode == nullptr,
                ReportTilingInternalFailure(context_->GetNodeName(),
                                            "the optional attr round_mode is missing in the tiling context; set the "
                                            "round_mode attribute or rely on its registered default"),
                return ge::GRAPH_FAILED);
    std::string roundModeStr = attrRoundMode;
    RoundModeList roundMode = GetRoundMode(roundModeStr);
    OP_CHECK_IF((roundMode == RoundModeList::MODE_UNDEFINED),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "round_mode", roundModeStr,
                                                      "The value of round_mode must be rint, floor, or round"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF((Y_SUPPORT_DTYPE_FP8_SET.count(yDtype) != 0 && roundMode != RoundModeList::MODE_RINT),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context_->GetNodeName(), "round_mode", roundModeStr,
                    "If the dtype of output y is FLOAT8_E4M3FN/FLOAT8_E5M2, parameter round_mode must be rint"),
                return ge::GRAPH_FAILED);
    tilingParams.roundMode = static_cast<int64_t>(roundMode);

    auto* attrDstType = attrs->GetAttrPointer<int64_t>(INDEX_ATTR_DST_DTYPE);
    OP_CHECK_IF(
        attrDstType == nullptr,
        ReportTilingInternalFailure(context_->GetNodeName(), "the optional attr dst_type is missing in the tiling "
                                                             "context; set the dst_type attribute or rely on its "
                                                             "registered default"),
        return ge::GRAPH_FAILED);
    tilingParams.dstType = static_cast<int64_t>(*attrDstType);
    int checkDstType = static_cast<int>(*attrDstType);
    OP_CHECK_IF((yDtype == ge::DT_FLOAT4_E2M1 && checkDstType != 40) ||
                    (yDtype == ge::DT_FLOAT4_E1M2 && checkDstType != 41) ||
                    (yDtype == ge::DT_FLOAT8_E4M3FN && checkDstType != 36) ||
                    (yDtype == ge::DT_FLOAT8_E5M2 && checkDstType != 35),
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                    context_->GetNodeName(), "y, dst_type",
                    Ops::Base::ToString(yDtype) + ", " + std::to_string(tilingParams.dstType),
                    "The dtypes of y and dst_type must be the same"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DynamicBlockMxQuantTiling::CheckScaleAlgAttr(const gert::RuntimeAttrs* attrs, ge::DataType yDtype)
{
    auto* attrScaleAlg = attrs->GetAttrPointer<int64_t>(INDEX_ATTR_SCALE_ALG);
    OP_CHECK_IF(attrScaleAlg == nullptr,
                ReportTilingInternalFailure(context_->GetNodeName(),
                                            "the optional attr scale_algo is missing in the tiling context; set the "
                                            "scale_algo attribute or rely on its registered default"),
                return ge::GRAPH_FAILED);
    tilingParams.scaleAlg = static_cast<int64_t>(*attrScaleAlg);
    OP_CHECK_IF(
        tilingParams.scaleAlg != DIGIT_ZERO && tilingParams.scaleAlg != DIGIT_ONE && tilingParams.scaleAlg != DIGIT_TWO,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "scale_alg",
                                              std::to_string(tilingParams.scaleAlg),
                                              "The value of scale_alg must be 0, 1 or 2"),
        return ge::GRAPH_FAILED);
    // alg=1（cuBLAS ceil）只支持 FP8：FP4 的满量程语义由 alg=2 的 dst_type_max 覆盖。
    OP_CHECK_IF((tilingParams.scaleAlg == DIGIT_ONE) && (yDtype == ge::DT_FLOAT4_E2M1 || yDtype == ge::DT_FLOAT4_E1M2),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context_->GetNodeName(), "scale_alg", std::to_string(tilingParams.scaleAlg),
                    "If the dtype of output y is FLOAT4_E2M1/FLOAT4_E1M2, parameter scale_alg must be 0 or 2"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        (tilingParams.scaleAlg == DIGIT_TWO) &&
            (yDtype == ge::DT_FLOAT8_E4M3FN || yDtype == ge::DT_FLOAT8_E5M2 || yDtype == ge::DT_FLOAT4_E1M2),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context_->GetNodeName(), "scale_alg", std::to_string(tilingParams.scaleAlg),
            "If the dtype of output y is FLOAT4_E1M2/FLOAT8_E4M3FN/FLOAT8_E5M2, parameter scale_alg must be 0 or 1"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        (yDtype == ge::DT_FLOAT4_E2M1 && tilingParams.scaleAlg != DIGIT_ZERO && tilingParams.scaleAlg != DIGIT_TWO),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context_->GetNodeName(), "scale_alg", std::to_string(tilingParams.scaleAlg),
            "If the dtype of output y is FLOAT4_E2M1, parameter scale_alg must be 0 or 2"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DynamicBlockMxQuantTiling::CheckDstTypeMaxAndMaxLowBound(const gert::RuntimeAttrs* attrs,
                                                                         ge::DataType yDtype)
{
    auto* attrDstTypeMax = attrs->GetAttrPointer<float>(INDEX_ATTR_DST_TYPE_MAX);
    OP_CHECK_IF(attrDstTypeMax == nullptr,
                ReportTilingInternalFailure(context_->GetNodeName(),
                                            "the optional attr dst_type_max is missing in the tiling context; set the "
                                            "dst_type_max attribute or rely on its registered default"),
                return ge::GRAPH_FAILED);
    tilingParams.dstTypeMax = static_cast<float>(*attrDstTypeMax);
    OP_CHECK_IF((tilingParams.dstTypeMax != DIGIT_ZERO_FLOAT &&
                 (tilingParams.scaleAlg != DIGIT_TWO || yDtype != ge::DT_FLOAT4_E2M1)),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context_->GetNodeName(), "dst_type_max", std::to_string(tilingParams.dstTypeMax),
                    "When scale_alg is not 2 or the yDtype is not FLOAT4_E2M1, the value of dst_type_max must be 0.0"),
                return ge::GRAPH_FAILED);
    // dst_type_max：0 表示取目标类型最大值；否则允许 [6.0, 12.0]（与 DynamicMxQuant 对齐）。
    OP_CHECK_IF((tilingParams.scaleAlg == DIGIT_TWO && yDtype == ge::DT_FLOAT4_E2M1 &&
                 tilingParams.dstTypeMax != DIGIT_ZERO_FLOAT &&
                 (!(tilingParams.dstTypeMax >= DST_TYPE_MAX_LOWER_BOUND &&
                    tilingParams.dstTypeMax <= DST_TYPE_MAX_UPPER_BOUND) ||
                  !std::isfinite(tilingParams.dstTypeMax))),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "dst_type_max",
                                                      std::to_string(tilingParams.dstTypeMax),
                                                      "When scale_alg is 2 and the yDtype is FLOAT4_E2M1, the value of "
                                                      "dst_type_max must be 0.0 or within [6.0, 12.0]"),
                return ge::GRAPH_FAILED);

    // max_low_bound：V2 新增的可选属性，仅 scale_alg=1 生效，必须为非负有限数。
    // 老图/老接口（V1）不带该属性，此时保持默认值 0（不做钳位）。
    auto* attrMaxLowBound = attrs->GetAttrPointer<float>(INDEX_ATTR_MAX_LOW_BOUND);
    if (attrMaxLowBound != nullptr) {
        tilingParams.maxLowBound = static_cast<float>(*attrMaxLowBound);
    }
    OP_CHECK_IF((tilingParams.maxLowBound != DIGIT_ZERO_FLOAT && tilingParams.scaleAlg != DIGIT_ONE),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "max_low_bound",
                                                      std::to_string(tilingParams.maxLowBound),
                                                      "The value of max_low_bound must be 0.0 unless scale_alg is 1"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!(tilingParams.maxLowBound >= DIGIT_ZERO_FLOAT) || !std::isfinite(tilingParams.maxLowBound),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context_->GetNodeName(), "max_low_bound", std::to_string(tilingParams.maxLowBound),
                    "The value of max_low_bound must be a non-negative finite number"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DynamicBlockMxQuantTiling::CheckDtype() const
{
    auto inputXPtr = context_->GetInputDesc(0);
    OP_CHECK_IF(inputXPtr == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "x",
                                                         "the input desc/shape of x is missing in the tiling context; "
                                                         "check that the graph node provides all required inputs"),
                return ge::GRAPH_FAILED);
    auto xDtype = inputXPtr->GetDataType();
    OP_CHECK_IF(INPUT_SUPPORT_DTYPE_SET.count(xDtype) == 0,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "x", Ops::Base::ToString(xDtype),
                                                      "The dtype of x must be DT_FLOAT16, DT_BF16 or DT_FLOAT"),
                return ge::GRAPH_FAILED);

    auto outputYPtr = context_->GetOutputDesc(0);
    OP_CHECK_IF(outputYPtr == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "y",
                                                         "the output desc of y is missing in the tiling context; check "
                                                         "that the graph node provides all required outputs"),
                return ge::GRAPH_FAILED);
    auto yDtype = outputYPtr->GetDataType();
    OP_CHECK_IF(Y_SUPPORT_DTYPE_SET.count(yDtype) == 0,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    context_->GetNodeName(), "y", Ops::Base::ToString(yDtype),
                    "The dtype of y must be DT_FLOAT4_E2M1, DT_FLOAT4_E1M2, DT_FLOAT8_E4M3FN, or DT_FLOAT8_E5M2"),
                return ge::GRAPH_FAILED);

    auto outputScale1Ptr = context_->GetOutputDesc(1);
    OP_CHECK_IF(outputScale1Ptr == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "scale1",
                                                         "the output desc of scale1 is missing in the tiling context; "
                                                         "check that the graph node provides all required outputs"),
                return ge::GRAPH_FAILED);
    auto scale1Dtype = outputScale1Ptr->GetDataType();
    OP_CHECK_IF(MX_SCALE_SUPPORT_DTYPE_SET.count(scale1Dtype) == 0,
                OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "scale1", Ops::Base::ToString(scale1Dtype),
                                          "DT_FLOAT8_E8M0"),
                return ge::GRAPH_FAILED);

    auto outputScale2Ptr = context_->GetOutputDesc(2);
    OP_CHECK_IF(outputScale2Ptr == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "scale2",
                                                         "the output desc of scale2 is missing in the tiling context; "
                                                         "check that the graph node provides all required outputs"),
                return ge::GRAPH_FAILED);
    auto scale2Dtype = outputScale2Ptr->GetDataType();
    OP_CHECK_IF(MX_SCALE_SUPPORT_DTYPE_SET.count(scale2Dtype) == 0,
                OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "scale2", Ops::Base::ToString(scale2Dtype),
                                          "DT_FLOAT8_E8M0"),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DynamicBlockMxQuantTiling::CheckShape() const
{
    auto xShapePtr = context_->GetInputShape(0);
    OP_CHECK_IF(xShapePtr == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "x",
                                                         "the input desc/shape of x is missing in the tiling context; "
                                                         "check that the graph node provides all required inputs"),
                return ge::GRAPH_FAILED);
    auto xShape = xShapePtr->GetStorageShape();
    size_t xSizeNum = xShape.GetShapeSize();
    if (xSizeNum == 0ULL) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context_->GetNodeName(), "x", std::to_string(xSizeNum),
                                                  "dynamic_block_mx_quant does not support empty tensor");
        return ge::GRAPH_FAILED;
    }

    OP_CHECK_IF(xShape.GetDimNum() != 2 && xShape.GetDimNum() != 3,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "x",
                                                         std::to_string(static_cast<int64_t>(xShape.GetDimNum())),
                                                         "The shape dim of x must be 2 or 3"),
                return ge::GRAPH_FAILED);

    auto outputYPtr = context_->GetOutputDesc(0);
    OP_CHECK_IF(outputYPtr == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "y",
                                                         "the output desc of y is missing in the tiling context; check "
                                                         "that the graph node provides all required outputs"),
                return ge::GRAPH_FAILED);
    auto yDtype = outputYPtr->GetDataType();

    OP_CHECK_IF(xShape.GetDim(xShape.GetDimNum() - 1) % DIGIT_TWO != 0 && Y_SUPPORT_DTYPE_FP4_SET.count(yDtype) != 0,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    context_->GetNodeName(), "x", std::to_string(xShape.GetDim(xShape.GetDimNum() - 1)),
                    "If the dtype of output y is FLOAT4_E2M1/FLOAT4_E1M2, the last dim of x must be even"),
                return ge::GRAPH_FAILED);

    auto yShapePtr = context_->GetOutputShape(0);
    OP_CHECK_IF(yShapePtr == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "y",
                                                         "the output desc of y is missing in the tiling context; check "
                                                         "that the graph node provides all required outputs"),
                return ge::GRAPH_FAILED);
    auto yShape = yShapePtr->GetStorageShape();

    OP_CHECK_IF(xShape != yShape,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context_->GetNodeName(), "x, y",
                                                       Ops::Base::ToString(xShape) + ", " + Ops::Base::ToString(yShape),
                                                       "The shapes of x and y must be the same"),
                return ge::GRAPH_FAILED);

    auto scale1ShapePtr = context_->GetOutputShape(1);
    OP_CHECK_IF(scale1ShapePtr == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "scale1",
                                                         "the output desc of scale1 is missing in the tiling context; "
                                                         "check that the graph node provides all required outputs"),
                return ge::GRAPH_FAILED);
    auto scale1Shape = scale1ShapePtr->GetStorageShape();

    auto scale2ShapePtr = context_->GetOutputShape(2);
    OP_CHECK_IF(scale2ShapePtr == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "scale2",
                                                         "the output desc of scale2 is missing in the tiling context; "
                                                         "check that the graph node provides all required outputs"),
                return ge::GRAPH_FAILED);
    auto scale2Shape = scale2ShapePtr->GetStorageShape();

    auto newScale1Shape = xShape;
    newScale1Shape.SetDim(xShape.GetDimNum() - DIGIT_ONE,
                          Ops::Base::CeilDiv(xShape.GetDim(xShape.GetDimNum() - DIGIT_ONE), DIGIT_64));
    newScale1Shape.AppendDim(DIGIT_TWO);

    auto newScale2Shape = xShape;
    newScale2Shape.SetDim(xShape.GetDimNum() - DIGIT_TWO,
                          Ops::Base::CeilDiv(xShape.GetDim(xShape.GetDimNum() - DIGIT_TWO), DIGIT_64));
    newScale2Shape.AppendDim(DIGIT_TWO);

    OP_CHECK_IF(newScale1Shape != scale1Shape,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context_->GetNodeName(), "scale1",
                    (Ops::Base::ToString(newScale1Shape) + ", " + Ops::Base::ToString(scale1Shape)).c_str(),
                    "the shape of scale1 must be the same as the shape derived from x"),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(newScale2Shape != scale2Shape,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context_->GetNodeName(), "scale2",
                    (Ops::Base::ToString(newScale2Shape) + ", " + Ops::Base::ToString(scale2Shape)).c_str(),
                    "the shape of scale2 must be the same as the shape derived from x"),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// totalCoreNum，ubSize，workspaceSize
ge::graphStatus DynamicBlockMxQuantTiling::GetPlatformInfo()
{
    OP_LOGD(context_->GetNodeName(), "Enter DynamicBlockMxQuantTiling GetPlatformInfo.");

    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_IF(
        platformInfo == nullptr,
        ReportTilingStageError(
            context_->GetNodeName(),
            "GetPlatformInfo: platform info is null; check the platform info query and the OPP/SoC installation"),
        return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    tilingParams.totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF((tilingParams.totalCoreNum <= 0),
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(),
                                       "Failed to get core num, totalCoreNum=%ld, expected greater than 0.",
                                       tilingParams.totalCoreNum),
                return ge::GRAPH_FAILED);
    uint64_t ubSize;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    tilingParams.ubSize = static_cast<int64_t>(ubSize);
    OP_CHECK_IF((tilingParams.ubSize <= 0), OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "Failed to get ub size."),
                return ge::GRAPH_FAILED);
    tilingParams.workspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DynamicBlockMxQuantTiling::CalcAxisSize()
{
    auto xShapePtr = context_->GetInputShape(0);
    OP_CHECK_IF(xShapePtr == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "x",
                                                         "the input desc/shape of x is missing in the tiling context; "
                                                         "check that the graph node provides all required inputs"),
                return ge::GRAPH_FAILED);
    auto xShape = xShapePtr->GetStorageShape();
    if (xShape.GetDimNum() == 2) {
        tilingParams.batchNum = 1;
        tilingParams.rowNum = xShape.GetDim(0);
        tilingParams.colNum = xShape.GetDim(xShape.GetDimNum() - 1);
    } else {
        tilingParams.batchNum = xShape.GetDim(0);
        tilingParams.rowNum = xShape.GetDim(1);
        tilingParams.colNum = xShape.GetDim(2);
    }

    tilingParams.singleBatchRowBlockLoopNum = Ops::Base::CeilDiv(tilingParams.rowNum, tilingParams.blockH);
    tilingParams.rowBlockLoopNum = tilingParams.singleBatchRowBlockLoopNum * tilingParams.batchNum;
    tilingParams.colBlockLoopNum = Ops::Base::CeilDiv(tilingParams.colNum, tilingParams.blockW);

    return ge::GRAPH_SUCCESS;
}

// ub能处理的基本块
void DynamicBlockMxQuantTiling::SplitCore()
{
    // 每个block需要的临时ub大小
    int64_t perBlockTmpUbSize = 0;
    // 每个block需要的ub大小
    int64_t perBlockUbSize = 0;
    // 输入字节数随 dtype 变化：fp16/bf16=2，fp32=4
    int64_t inputByteSize = BYTES_OF_INPUT_TYPE;
    if (context_->GetInputDesc(0) != nullptr && context_->GetInputDesc(0)->GetDataType() == ge::DT_FLOAT) {
        inputByteSize = BYTES_OF_FP32_INPUT_TYPE;
    }
    // input and output size
    perBlockTmpUbSize += tilingParams.blockH * tilingParams.blockW * (inputByteSize + BYTES_OF_OUTPUT_Y_TYPE);
    // scale size
    perBlockTmpUbSize += tilingParams.blockH * BLOCK_SIZE + tilingParams.blockH / BLOCK_SIZE * tilingParams.blockW;
    // double buffer
    perBlockTmpUbSize *= N_BUFFER;
    // 1/scale && gather comand require
    int64_t scaleAlignedBlockW = Ops::Base::CeilAlign((tilingParams.blockW / BLOCK_SIZE), BLOCK_SIZE);
    perBlockUbSize = perBlockTmpUbSize +
                     (tilingParams.blockH / BLOCK_SIZE) * scaleAlignedBlockW * BYTES_OF_RECIPROCAL_SCALE_TYPE;
    // Keep raw scale2 separate from the double-buffered interleaved output.
    perBlockUbSize += (tilingParams.blockH / BLOCK_SIZE) * tilingParams.blockW;

    perBlockUbSize = perBlockUbSize != 0 ? perBlockUbSize : 1;

    int64_t maxUbAvailable = (tilingParams.ubSize - gatherCommandRequire - RESERVED_UB_SIZE) / perBlockUbSize;
    // 兜底：fp32 输入时单块占用更大，UB 极小时也至少放 1 个块，避免除 0
    maxUbAvailable = maxUbAvailable > 0 ? maxUbAvailable : 1;
    // normalCoreColTileNum:一个核列方向的基本块数
    // maxUbAvailable: Ub能放入的基本块数量
    // ub内一行可以搬多少个block
    tilingParams.colUbBlockLoopNum = maxUbAvailable < tilingParams.normalCoreColTileNum ?
                                         maxUbAvailable :
                                         tilingParams.normalCoreColTileNum;
    maxUbAvailable = maxUbAvailable / tilingParams.colUbBlockLoopNum;
    tilingParams.rowUbBlockLoopNum = maxUbAvailable > tilingParams.normalCoreRowTileNum ?
                                         tilingParams.normalCoreRowTileNum :
                                         maxUbAvailable;
    tilingParams.rowUbFactor = tilingParams.rowUbBlockLoopNum * tilingParams.blockH;
    tilingParams.colUbFactor = tilingParams.colUbBlockLoopNum * tilingParams.blockW;
}

inline std::set<int64_t> FindUniqueCut(int64_t usedCoreNum)
{
    std::set<int64_t> result;
    int64_t upbound = std::ceil(std::sqrt(usedCoreNum) + 1);

    for (int64_t m = 1; m < upbound; m++) {
        int64_t y = usedCoreNum / m;
        result.insert(m);
        result.insert(y);
    }
    return result;
}

ge::graphStatus DynamicBlockMxQuantTiling::AutoTiling()
{
    OP_LOGD("AutoTiling", "DynamicBlockMxQuant AutoTiling Enter.");

    // 计算可用核数
    tilingParams.usedCoreNum = std::min(tilingParams.totalCoreNum,
                                        tilingParams.rowBlockLoopNum * tilingParams.colBlockLoopNum);
    tilingParams.usedCoreNum = tilingParams.usedCoreNum == 0 ? 1 : tilingParams.usedCoreNum;

    // 查找切分的组合
    std::set<int64_t> cutSet = FindUniqueCut(tilingParams.usedCoreNum);
    std::vector<std::vector<int64_t>> allTiling;

    // 行方向切分，枚举 m 的取值
    for (int64_t m : cutSet) {
        if (m > tilingParams.rowBlockLoopNum) {
            continue;
        }

        int64_t n = tilingParams.usedCoreNum / m;
        n = n < 1 ? 1 : n;
        if (n > tilingParams.colBlockLoopNum) {
            continue;
        }

        int64_t rowNormalBlock = Ops::Base::CeilDiv(tilingParams.rowBlockLoopNum, m);
        int64_t colNormalBlock = Ops::Base::CeilDiv(tilingParams.colBlockLoopNum, n);
        if (rowNormalBlock == 0 || colNormalBlock == 0) {
            continue;
        }

        // delta 语义：单核最大块数 - 单核最小块数（负载不均衡度），0 表示完全均衡。
        // 最小核 = 行尾核块数(rows of tail row group) * 列尾核块数(tail col group)，
        // 因此 C%n==0 分支应乘列方向每核块数 colNormalBlock，而非列方向核数 n。
        int64_t delta = rowNormalBlock * colNormalBlock;
        if (m * n == static_cast<int64_t>(tilingParams.usedCoreNum)) {
            if (tilingParams.rowBlockLoopNum % m == 0 && tilingParams.colBlockLoopNum % n == 0) {
                delta = 0;
            } else if (tilingParams.rowBlockLoopNum % m == 0) {
                delta = delta - rowNormalBlock * (tilingParams.colBlockLoopNum % colNormalBlock);
            } else if (tilingParams.colBlockLoopNum % n == 0) {
                delta = delta - (tilingParams.rowBlockLoopNum % rowNormalBlock) * colNormalBlock;
            } else {
                delta = delta - (tilingParams.rowBlockLoopNum % rowNormalBlock) *
                                    (tilingParams.colBlockLoopNum % colNormalBlock);
            }
        }

        allTiling.push_back({m, n, m * n, delta});
    }

    if (allTiling.empty()) {
        OP_LOGE(context_->GetNodeName(), "Failed to find valid tiling split combination.");
        return ge::GRAPH_FAILED;
    }

    // 排序以选择最合适的切分
    std::sort(allTiling.begin(), allTiling.end(), [](const std::vector<int64_t>& a, const std::vector<int64_t>& b) {
        constexpr int NIndex = 1;
        constexpr int DeltaIndex = 3;
        return std::make_pair(a[DeltaIndex], a[NIndex]) < std::make_pair(b[DeltaIndex], b[NIndex]);
    });

    tilingParams.rowTileNum = static_cast<uint16_t>(allTiling[0][0]);
    tilingParams.colTileNum = static_cast<uint16_t>(allTiling[0][1]);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DynamicBlockMxQuantTiling::DoTiling()
{
    OP_LOGD(context_->GetNodeName(), "Enter DynamicBlockMxQuantTiling DoTiling.");

    OP_CHECK_IF(GetPlatformInfo() != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "Failed to get platform info."),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(CheckDtype() != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "The data type check failed."),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(GetAttr() != ge::GRAPH_SUCCESS, OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "The attr get failed."),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(CheckShape() != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "The shape check failed."), return ge::GRAPH_FAILED);

    OP_CHECK_IF(SetTilingParams() != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "DynamicBlockMxQuantTiling SetTilingParams failed"),
                return ge::GRAPH_FAILED);

    SetTilingKey();
    tilingData_ = context_->GetTilingData<DynamicBlockMxQuantTilingData>();
    OP_CHECK_IF(tilingData_ == nullptr,
                ReportTilingInternalFailure(context_->GetNodeName(),
                                            "GetRawTilingData() returned null; check the TilingContext construction"),
                return ge::GRAPH_FAILED);
    SetTilingData();
    PrintTilingData();

    OP_LOGD(context_->GetNodeName(), "Tiling usedCoreNum is %lu.", tilingParams.usedCoreNum);
    context_->SetBlockDim(tilingParams.usedCoreNum);
    context_->SetTilingKey(tilingParams.tilingKey);

    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_IF(
        workspaces == nullptr,
        ReportTilingInternalFailure(context_->GetNodeName(),
                                    "PostTiling: GetWorkspaceSizes(1) returned null; required output-slot count is "
                                    "1. Check the TilingContext construction, not the user device allocation"),
        return ge::GRAPH_FAILED);
    workspaces[0] = tilingParams.workspaceSize;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DynamicBlockMxQuantTiling::SetTilingParams()
{
    OP_LOGD(context_->GetNodeName(), "Enter DynamicBlockMxQuantTiling SetTilingParams.");

    tilingParams.blockH = BASE_BLOCK_SIZE_ROW;
    tilingParams.blockW = BASE_BLOCK_SIZE_COL;

    CalcAxisSize();
    AutoTiling();

    tilingParams.usedCoreNum = tilingParams.rowTileNum * tilingParams.colTileNum;

    // 头核行方向基本块的数量
    tilingParams.normalCoreRowTileNum = Ops::Base::CeilDiv(tilingParams.rowBlockLoopNum, tilingParams.rowTileNum);
    // 头核列方向基本块的数量
    tilingParams.normalCoreColTileNum = Ops::Base::CeilDiv(tilingParams.colBlockLoopNum, tilingParams.colTileNum);

    // 尾核行方向基本块的数量
    tilingParams.tailCoreRowTileNum = Ops::Base::FloorDiv(tilingParams.rowBlockLoopNum, tilingParams.rowTileNum);
    // 尾核行方向基本块的数量
    tilingParams.tailCoreColTileNum = Ops::Base::FloorDiv(tilingParams.colBlockLoopNum, tilingParams.colTileNum);

    // rowTileNum：100，rowTileNum：9；normalCoreColTileNum：12，tailCoreRowTileNum：11
    tilingParams.rowNormalCoreNum = tilingParams.rowBlockLoopNum -
                                    tilingParams.rowTileNum * tilingParams.tailCoreRowTileNum;
    tilingParams.colNormalCoreNum = tilingParams.colBlockLoopNum -
                                    tilingParams.colTileNum * tilingParams.tailCoreColTileNum;

    tilingParams.rowNormalCoreNum = tilingParams.rowNormalCoreNum == 0 ? tilingParams.rowTileNum :
                                                                         tilingParams.rowNormalCoreNum;
    tilingParams.colNormalCoreNum = tilingParams.colNormalCoreNum == 0 ? tilingParams.colTileNum :
                                                                         tilingParams.colNormalCoreNum;

    tilingParams.rowTailCoreNum = tilingParams.rowTileNum - tilingParams.rowNormalCoreNum;
    tilingParams.colTailCoreNum = tilingParams.colTileNum - tilingParams.colNormalCoreNum;
    tilingParams.blockSizeRow = BLOCK_SIZE_ROW;
    tilingParams.blockSizeCol = BLOCK_SIZE_COL;
    tilingParams.rowScaleNum = Ops::Base::CeilDiv(tilingParams.rowNum, DIGIT_TWO * BLOCK_SIZE_ROW) * DIGIT_TWO;
    tilingParams.colScaleNum = Ops::Base::CeilDiv(tilingParams.colNum, DIGIT_TWO * BLOCK_SIZE_COL) * DIGIT_TWO;

    SplitCore();
    return ge::GRAPH_SUCCESS;
}

void DynamicBlockMxQuantTiling::SetTilingKey()
{
    if (tilingParams.roundMode == static_cast<int64_t>(RoundModeList::MODE_ROUND)) {
        roundMode_ = TPL_ROUND;
    } else if (tilingParams.roundMode == static_cast<int64_t>(RoundModeList::MODE_FLOOR)) {
        roundMode_ = TPL_FLOOR;
    } else if (tilingParams.roundMode == static_cast<int64_t>(RoundModeList::MODE_RINT)) {
        roundMode_ = TPL_RINT;
    }

    scaleAlg_ = tilingParams.scaleAlg;
    tilingParams.tilingKey = GET_TPL_TILING_KEY(roundMode_, scaleAlg_);
    OP_LOGD(context_->GetNodeName(), "roundMode is %ld, scaleAlg is %ld", roundMode_, scaleAlg_);
}

void DynamicBlockMxQuantTiling::SetTilingData()
{
    tilingData_->tilingKey = tilingParams.tilingKey;
    tilingData_->totalCoreNum = tilingParams.totalCoreNum;
    tilingData_->usedCoreNum = tilingParams.usedCoreNum;
    tilingData_->ubSize = tilingParams.ubSize;
    tilingData_->roundMode = tilingParams.roundMode;
    tilingData_->dstType = tilingParams.dstType;
    tilingData_->scaleAlg = tilingParams.scaleAlg;
    tilingData_->dstTypeMax = tilingParams.dstTypeMax;
    tilingData_->maxLowBound = tilingParams.maxLowBound;
    tilingData_->blockSizeRow = tilingParams.blockSizeRow;
    tilingData_->blockSizeCol = tilingParams.blockSizeCol;
    tilingData_->batchNum = tilingParams.batchNum;
    tilingData_->rowNum = tilingParams.rowNum;
    tilingData_->colNum = tilingParams.colNum;
    tilingData_->singleBatchRowBlockLoopNum = tilingParams.singleBatchRowBlockLoopNum;
    tilingData_->rowBlockLoopNum = tilingParams.rowBlockLoopNum;
    tilingData_->colBlockLoopNum = tilingParams.colBlockLoopNum;
    tilingData_->rowUbBlockLoopNum = tilingParams.rowUbBlockLoopNum;
    tilingData_->colUbBlockLoopNum = tilingParams.colUbBlockLoopNum;
    tilingData_->rowUbFactor = tilingParams.rowUbFactor;
    tilingData_->colUbFactor = tilingParams.colUbFactor;
    tilingData_->rowTileNum = tilingParams.rowTileNum;
    tilingData_->colTileNum = tilingParams.colTileNum;
    tilingData_->normalCoreRowTileNum = tilingParams.normalCoreRowTileNum;
    tilingData_->normalCoreColTileNum = tilingParams.normalCoreColTileNum;
    tilingData_->tailCoreRowTileNum = tilingParams.tailCoreRowTileNum;
    tilingData_->tailCoreColTileNum = tilingParams.tailCoreColTileNum;
    tilingData_->rowNormalCoreNum = tilingParams.rowNormalCoreNum;
    tilingData_->colNormalCoreNum = tilingParams.colNormalCoreNum;
    tilingData_->rowTailCoreNum = tilingParams.rowTailCoreNum;
    tilingData_->colTailCoreNum = tilingParams.colTailCoreNum;
    tilingData_->blockH = tilingParams.blockH;
    tilingData_->blockW = tilingParams.blockW;
    tilingData_->rowScaleNum = tilingParams.rowScaleNum;
    tilingData_->colScaleNum = tilingParams.colScaleNum;
}

void DynamicBlockMxQuantTiling::PrintTilingData()
{
    OP_LOGD(
        context_->GetNodeName(),
        "TilingData tilingKey: %ld, totalCoreNum: %ld, usedCoreNum: %ld, ubSize: %ld, roundMode: %ld, "
        "dstType: %ld, scaleAlg: %ld, batchNum: %ld, rowNum: %ld, colNum: %ld, singleBatchRowBlockLoopNum: %ld, "
        "rowBlockLoopNum: %ld, colBlockLoopNum: %ld, rowUbBlockLoopNum: %ld, colUbBlockLoopNum: %ld, rowUbFactor: %ld, "
        "colUbFactor: %ld, rowTileNum: %ld, colTileNum: %ld, normalCoreRowTileNum: %ld, normalCoreColTileNum: %ld, "
        "tailCoreRowTileNum: %ld, tailCoreColTileNum: %ld, rowNormalCoreNum: %ld, colNormalCoreNum: %ld, "
        "rowTailCoreNum: %ld, colTailCoreNum: %ld, blockH: %ld, blockW: %ld, rowScaleNum: %ld, colScaleNum: %ld, "
        "dstTypeMax: %f, maxLowBound: %f ",
        tilingData_->tilingKey, tilingData_->totalCoreNum, tilingData_->usedCoreNum, tilingData_->ubSize,
        tilingData_->roundMode, tilingData_->dstType, tilingData_->scaleAlg, tilingData_->batchNum, tilingData_->rowNum,
        tilingData_->colNum, tilingData_->singleBatchRowBlockLoopNum, tilingData_->rowBlockLoopNum,
        tilingData_->colBlockLoopNum, tilingData_->rowUbBlockLoopNum, tilingData_->colUbBlockLoopNum,
        tilingData_->rowUbFactor, tilingData_->colUbFactor, tilingData_->rowTileNum, tilingData_->colTileNum,
        tilingData_->normalCoreRowTileNum, tilingData_->normalCoreColTileNum, tilingData_->tailCoreRowTileNum,
        tilingData_->tailCoreColTileNum, tilingData_->rowNormalCoreNum, tilingData_->colNormalCoreNum,
        tilingData_->rowTailCoreNum, tilingData_->colTailCoreNum, tilingData_->blockH, tilingData_->blockW,
        tilingData_->rowScaleNum, tilingData_->colScaleNum, tilingData_->dstTypeMax, tilingData_->maxLowBound);
}

static ge::graphStatus TilingForDynamicBlockMxQuant(gert::TilingContext* context)
{
    OP_LOGD("DynamicBlockMxQuantTiling", "Enter TilingForDynamicBlockMxQuantTiling");

    OP_CHECK_IF(context == nullptr,
                ReportTilingInternalFailure("DynamicBlockMxQuant",
                                            "Tiling: TilingContext is null; the tiling framework contract is broken"),
                return ge::GRAPH_FAILED);

    DynamicBlockMxQuantTiling blockMxQuantTiling(context);
    return blockMxQuantTiling.DoTiling();
}

static ge::graphStatus TilingPrepareForDynamicBlockMxQuant(gert::TilingParseContext* context)
{
    OP_LOGD("DynamicBlockMxQuantTiling", "Enter TilingPrepareForDynamicBlockMxQuantTiling");

    OP_CHECK_IF(context == nullptr,
                ReportTilingInternalFailure(
                    "DynamicBlockMxQuant",
                    "TilingPrepare: TilingParseContext is null; the tiling framework contract is broken"),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(DynamicBlockMxQuant)
    .Tiling(TilingForDynamicBlockMxQuant)
    .TilingParse<DynamicBlockMxQuantCompileInfo>(TilingPrepareForDynamicBlockMxQuant);

} // namespace optiling
