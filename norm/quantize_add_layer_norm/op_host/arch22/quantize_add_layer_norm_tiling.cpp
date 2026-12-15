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
 * \file quantize_add_layer_norm_tiling.cpp
 * \brief
 */
#include "../quantize_add_layer_norm_error_report.h"
#include "quantize_add_layer_norm_tiling.h"
#include "op_host/tiling_util.h"

namespace optiling {
static constexpr auto& ReportTilingStageError = Ops::NN::ErrorReport::ReportQuantizeAddLayerNormError;

static constexpr int64_t UB_RESERVED_BYTE = 256;
static constexpr int64_t BLOCK_SIZE = 32;
static constexpr int64_t BIG_N_MAX_D = 500;
static constexpr int64_t MAX_REPEAT_TIMES = 255;
static constexpr int64_t RESERVED_WORKSPACE_SIZE_910B = 16 * 1024 * 1024;
static constexpr int64_t AXIS_VALUE_FOR_PER_TENSOR = 65535;
static constexpr int64_t AXIS_VALUE_FOR_MUL_DIV_MODE = -65535;

static constexpr uint64_t TILING_DATATYPE_FP16 = 1000;
static constexpr uint64_t TILING_DATATYPE_FP32 = 2000;
static constexpr uint64_t TILING_DATATYPE_BF16 = 3000;
static constexpr uint64_t TILING_ADDITIONAL_OUTPUT = 100;
static constexpr uint64_t TILING_SLICED = 10;
static constexpr uint64_t TILING_SINGLE_ROW = 20;
static constexpr uint64_t TILING_SINGLE_ROW_EXT = 30;
static constexpr uint64_t TILING_NORMAL_BIG_N = 40;
static constexpr uint64_t TILING_SLICE_EXT = 50;
static constexpr uint64_t TILING_NORMAL_SPECIAL = 60;
static constexpr uint64_t TILING_PER_CHANNEL = 0;
static constexpr uint64_t TILING_PER_TENSOR = 1;
static constexpr uint64_t TILING_MUL_MODE = 2;
static constexpr uint64_t CONST_6 = 6;

const std::string OP_NAME = "QuantizeAddLayerNorm";

inline uint32_t CEIL_DIV(uint32_t x, uint32_t y)
{
    if (y > 0) {
        return static_cast<uint32_t>((static_cast<uint64_t>(x) + y - 1) / y);
    }
    return 0;
}

bool CheckUbLimit(uint64_t ubSize, int32_t numCol, int64_t axis, int32_t dtSize)
{
    uint64_t ubRequired = 0;
    OP_CHECK_IF(dtSize == 0,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    "QuantizeAddLayerNorm", "x1",
                    "The input data type has a zero-byte element size. Use float16, bfloat16 or float32"),
                return false);
    const uint32_t blockNum = static_cast<uint32_t>(BLOCK_SIZE / dtSize);
    const uint64_t numColAligned = static_cast<uint64_t>(CEIL_DIV(static_cast<uint32_t>(numCol), blockNum)) * blockNum;
    if (axis == AXIS_VALUE_FOR_PER_TENSOR) {
        // 2 inQue, 1 outQue, 6 = 3 TBuf + 3 gammabetabias_TBuf
        ubRequired = (TILING_MUL_MODE + 1) * numColAligned * dtSize + numColAligned * sizeof(int8_t) +
                     CONST_6 * numColAligned * sizeof(float);
    } else {
        // 1 inQue, 1 outQue, 2 Tbuf + 2 gammabeta
        ubRequired = (1 + 1) * numColAligned * dtSize + numColAligned * sizeof(int8_t) +
                     TILING_MUL_MODE * numColAligned * sizeof(float) + TILING_MUL_MODE * numColAligned * dtSize;
    }
    OP_LOGI("CheckUbLimit", "maxUB: %lu, ubRequired: %lu", ubSize, ubRequired);
    OP_CHECK_IF(ubRequired >= ubSize,
                OP_LOGW("QuantizeAddLayerNorm", "Reduce axis is too large, Tiling is not support."), return false);
    return true;
}

static inline uint64_t ComputeTilingKey(ge::DataType dataType, bool enableAdditionalOutput, int64_t axis)
{
    uint64_t tilingKey = 0;
    if (dataType == ge::DT_FLOAT16) {
        tilingKey = TILING_DATATYPE_FP16;
    } else if (dataType == ge::DT_FLOAT) {
        tilingKey = TILING_DATATYPE_FP32;
    } else if (dataType == ge::DT_BF16) {
        tilingKey = TILING_DATATYPE_BF16;
    }

    if (enableAdditionalOutput) {
        tilingKey += TILING_ADDITIONAL_OUTPUT;
    }

    if (axis == AXIS_VALUE_FOR_PER_TENSOR) {
        tilingKey += TILING_PER_TENSOR;
    } else if (axis == AXIS_VALUE_FOR_MUL_DIV_MODE) {
        tilingKey += TILING_MUL_MODE;
    }
    OP_LOGD("QuantizeAddLayerNorm", "tilingKey: %lu", tilingKey);
    return tilingKey;
}

static bool GetAndSetAttrs(gert::TilingContext* context, int64_t& qdtype, int64_t& axis, float& eps,
                           bool& enableAdditionalOutput)
{
    auto attrs = context->GetAttrs();
    OP_CHECK_IF(
        nullptr == attrs,
        ReportTilingStageError(context->GetNodeName(),
                               "GetShapeAttrsInfo: GetAttrs() returned null; check the TilingContext construction"),
        return false);

    const int64_t* qdtypePtr = attrs->GetInt(0);
    OP_CHECK_IF(nullptr == qdtypePtr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context->GetNodeName() != nullptr ? context->GetNodeName() : "QuantizeAddLayerNorm", "dtype",
                    "missing", "The required output data type attribute is missing. Set dtype, for example to DT_INT8"),
                return false);
    qdtype = *qdtypePtr;

    const int64_t* axisPtr = attrs->GetInt(1);
    OP_CHECK_IF(nullptr == axisPtr,
                ReportTilingStageError(
                    context->GetNodeName(),
                    "the optional attr axis is missing in the tiling context; check the attr registration on the node"),
                return false);
    axis = *axisPtr;

    const float* epsPtr = attrs->GetFloat(2);
    OP_CHECK_IF(
        nullptr == epsPtr,
        ReportTilingStageError(
            context->GetNodeName(),
            "the optional attr epsilon is missing in the tiling context; check the attr registration on the node"),
        return false);
    eps = *epsPtr;

    const bool* enableAdditionalOutputPtr = attrs->GetBool(3);
    OP_CHECK_IF(
        nullptr == enableAdditionalOutputPtr,
        ReportTilingStageError(context->GetNodeName(), "the optional attr additional_output is missing in the tiling "
                                                       "context; check the attr registration on the node"),
        return false);
    enableAdditionalOutput = *enableAdditionalOutputPtr;

    OP_LOGD("QuantizeAddLayerNorm", "eps: %f, x_out: %d, qdtype: %ld, axis: %ld", eps, enableAdditionalOutput, qdtype,
            axis);
    return true;
}

static ge::graphStatus Tiling4QuantizeAddLayerNorm(gert::TilingContext* context)
{
    OP_CHECK_IF(nullptr == context,
                ReportTilingStageError("QuantizeAddLayerNorm",
                                       "the TilingContext is null; check the tiling framework invocation"),
                return ge::GRAPH_FAILED);
    OP_LOGD("QuantizeAddLayerNorm", "Enter QuantizeAddLayerNorm tiling");

    QuantizeAddLayerNormTilingData tiling;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const auto* x1Desc = context->GetInputDesc(0);
    OP_CHECK_IF(x1Desc == nullptr, ReportTilingStageError("QuantizeAddLayerNorm", "the x1 input description is null"),
                return ge::GRAPH_FAILED);
    auto dataType = x1Desc->GetDataType();
    auto dataTypeSize = GetSizeByDataType(dataType);
    OP_LOGD("QuantizeAddLayerNorm", "dataTypeSize: %d", dataTypeSize);

    int64_t qdtype = 0;
    int64_t axis = 0;
    float eps = 0.00001;
    bool enableAdditionalOutput = false;
    bool res = GetAndSetAttrs(context, qdtype, axis, eps, enableAdditionalOutput);
    OP_CHECK_IF(!res, OP_LOGE_WITHOUT_REPORT("QuantizeAddLayerNorm", "GetAndSetAttrs Failed"), return ge::GRAPH_FAILED);

    auto maxCoreNum = ascendcPlatform.GetCoreNumAiv();
    const auto* x1Shape = context->GetInputShape(0);
    OP_CHECK_IF(x1Shape == nullptr, ReportTilingStageError("QuantizeAddLayerNorm", "the x1 input shape is null"),
                return ge::GRAPH_FAILED);
    const auto& storageShape = x1Shape->GetStorageShape();
    OP_CHECK_IF(
        storageShape.GetDimNum() < 1,
        OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "x1", std::to_string(storageShape.GetDimNum()), ">= 1"),
        return ge::GRAPH_FAILED);
    int64_t numRow = 1;
    for (size_t i = 0; i < storageShape.GetDimNum() - 1; i++) {
        const int64_t dimValue = storageShape.GetDim(i);
        OP_CHECK_IF(dimValue <= 0 || numRow > 4294967295LL / dimValue,
                    OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                        context->GetNodeName(), "x1", std::to_string(dimValue),
                        "the leading dim must be positive and the cumulative product must fit uint32"),
                    return ge::GRAPH_FAILED);
        numRow *= dimValue;
    }
    OP_CHECK_IF(numRow > 4294967295LL,
                OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context->GetNodeName(), "x1", std::to_string(numRow),
                                                          "the product of the leading dims of x1 must fit uint32"),
                return ge::GRAPH_FAILED);
    const uint32_t numRow32 = static_cast<uint32_t>(numRow);
    const int64_t lastDim = storageShape.GetDim(storageShape.GetDimNum() - 1);
    OP_CHECK_IF(lastDim > 2147483647LL,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "x1", std::to_string(lastDim),
                                                      "the last dim of x1 must fit int32"),
                return ge::GRAPH_FAILED);
    int32_t numCol = static_cast<int32_t>(lastDim);

    uint64_t ubSize = -1;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(!(CheckUbLimit(ubSize, numCol, axis, dataTypeSize)),
                OP_LOGE_WITHOUT_REPORT("QuantizeAddLayerNorm", "CheckUbLimit Failed"), return ge::GRAPH_FAILED);

    auto firstdimPerCore = CEIL_DIV(numRow32, maxCoreNum);
    uint32_t numCore = CEIL_DIV(numRow32, firstdimPerCore);

    context->SetBlockDim(numCore);

    tiling.set_numFirstDim(numRow32);
    tiling.set_numLastDim(numCol);
    tiling.set_numCore(numCore);

    auto rowFactor = CEIL_DIV(numRow32, numCore);
    auto rowTail = numRow32 - rowFactor * (numCore - 1);

    tiling.set_firstDimPerCore(rowFactor);
    tiling.set_firstDimPerCoreTail(rowTail);
    tiling.set_firstDimPerTime(1);

    float tempAve = (numCol == 0) ? 0 : float(1.0 / numCol);
    tiling.set_eps(eps);
    tiling.set_aveFactor(tempAve);
    OP_LOGD("QuantizeAddLayerNorm",
            "numRow: %u, numCol: %d, numCore: %u, maxCoreNum: %u, firstDimPerCore: %u, firstDimPerCoreTail: %u, "
            "firstDimPerTime: %d, eps: %f, aveFactor: %f",
            numRow32, numCol, numCore, maxCoreNum, rowFactor, rowTail, 1, eps, tempAve);

    uint64_t tilingKey = ComputeTilingKey(dataType, enableAdditionalOutput, axis);
    context->SetTilingKey(tilingKey);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t usrSize = numCore * numCol * sizeof(float) *
                     4; // useCore * column_size * sizeof(float32) * count(beta, gamma, scales, offsets)
    size_t sysWorkspaceSize = 16 * 1024 * 1024;
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = usrSize + sysWorkspaceSize;
    OP_LOGD("QuantizeAddLayerNorm", "usrSize: %zu", usrSize);
    OP_LOGD("QuantizeAddLayerNorm", "Successful QuantizeAddLayerNorm tiling");

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4QuantizeAddLayerNorm(gert::TilingParseContext* context)
{
    OP_LOGD(context, "Enter TilingPrepare4QuantizeAddLayerNorm ");
    return ge::GRAPH_SUCCESS;
}

struct QuantizeAddLayerNormCompileInfo {};

IMPL_OP_OPTILING(QuantizeAddLayerNorm)
    .Tiling(Tiling4QuantizeAddLayerNorm)
    .TilingParse<QuantizeAddLayerNormCompileInfo>(TilingPrepare4QuantizeAddLayerNorm);
} // namespace optiling
