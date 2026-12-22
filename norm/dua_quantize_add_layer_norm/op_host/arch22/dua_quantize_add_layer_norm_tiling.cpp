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
 * \file dua_quantize_add_layer_norm_tiling.cpp
 * \brief
 */
#include <iostream>
#include <limits>
#include <vector>
#include "dua_quantize_add_layer_norm_tiling.h"

namespace optiling {

// Tiling阶段框架契约类失败(框架对象为空/平台信息异常/策略失败)统一上报EZ1008, 不再生成EZ9999内部码
static void ReportTilingStageError(const char* opName, const std::string& reason)
{
    const std::vector<const char*> msgKey = {"opName", "reason"};
    const std::vector<const char*> msgValue = {opName != nullptr ? opName : "DuaQuantizeAddLayerNorm", reason.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1008", msgKey, msgValue);
}

static constexpr uint64_t TILING_BASE = 1000;
static constexpr uint64_t TILING_MUL_MODE = 1;
static constexpr int64_t AXIS_VALUE_FOR_MUL_MODE = static_cast<int64_t>(-65535LL);
static constexpr int64_t BLOCK_SIZE = 32;

static constexpr size_t AXIS_IDX = 1;
static constexpr size_t EPS_IDX = 2;

static constexpr size_t ZERO_POINTS_1_IDX = 7;
static constexpr size_t ZERO_POINTS_2_IDX = 8;

inline uint32_t CEIL_DIV(uint32_t x, uint32_t y)
{
    if (y > 0U) {
        return (x + y - 1U) / y;
    }
    return 0;
}

inline int64_t CEIL_DIV(int64_t x, int64_t y)
{
    if (y > 0LL) {
        return (x + y - 1LL) / y;
    }
    return 0;
}

bool CheckUbLimit(uint64_t ubSize, int32_t numCol, int32_t dtSize)
{
    if (dtSize == 0) {
        return false;
    }
    int32_t blockNum = static_cast<int32_t>(BLOCK_SIZE) / dtSize;
    int64_t numColAligned = static_cast<int64_t>(
                                CEIL_DIV(static_cast<uint32_t>(numCol), static_cast<uint32_t>(blockNum))) *
                            blockNum;

    // 1 inQue, 1 outQue, 3 Tbuf
    uint64_t ubRequired = (1U + 1U) * static_cast<uint64_t>(numColAligned) * static_cast<uint64_t>(dtSize) +
                          static_cast<uint64_t>(numColAligned) * static_cast<uint64_t>(sizeof(int8_t)) +
                          3U * static_cast<uint64_t>(numColAligned) * static_cast<uint64_t>(sizeof(float));

    OP_LOGI("CheckUbLimit", "maxUB: %lu, ubRequired: %lu", ubSize, ubRequired);
    OP_CHECK_IF(ubRequired > ubSize,
                OP_LOGW("DuaQuantizeAddLayerNorm", "Reduce axis is too large, Tiling is not support."), return false);
    return true;
}

static inline void GetSocInfos(gert::TilingContext* context, uint64_t& ubSize, uint32_t& maxCoreNum)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    maxCoreNum = ascendcPlatform.GetCoreNumAiv();
}

static bool GetAndSetAttrs(gert::TilingContext* context, DuaQuantizeAddLayerNormTilingData* tiling, uint64_t& tilingKey)
{
    auto attrs = context->GetAttrs();
    OP_CHECK_IF(
        nullptr == attrs,
        ReportTilingStageError(context->GetNodeName(),
                               "GetShapeAttrsInfo: GetAttrs() returned null; check the TilingContext construction"),
        return false);

    const float* epsPtr = attrs->GetFloat(EPS_IDX);
    OP_CHECK_IF(
        nullptr == epsPtr,
        ReportTilingStageError(
            context->GetNodeName(),
            "the required attr epsilon is missing in the tiling context; check the attr registration on the node"),
        return false);
    float eps = *epsPtr;

    const int64_t* axisPtr = attrs->GetInt(AXIS_IDX);
    OP_CHECK_IF(nullptr == axisPtr,
                ReportTilingStageError(
                    context->GetNodeName(),
                    "the required attr axis is missing in the tiling context; check the attr registration on the node"),
                return false);
    int64_t axis = *axisPtr;

    OP_LOGD("DuaQuantizeAddLayerNorm", "eps: %f, axis: %ld", eps, axis);
    tiling->set_eps(eps);
    if (axis == AXIS_VALUE_FOR_MUL_MODE) {
        tilingKey += TILING_MUL_MODE;
    }
    return true;
}

static inline void GetRowCols(const gert::Shape& x1Shape, int64_t& numRow, int64_t& numLastDim)
{
    const size_t dimNum = x1Shape.GetDimNum();
    numRow = 1;
    numLastDim = 1;
    // 0 维输入时 dimNum - 1 会回绕成 SIZE_MAX, 这里提前返回, 不依赖调用方的前置 rank 校验
    if (dimNum == 0UL) {
        return;
    }
    numLastDim = x1Shape.GetDim(dimNum - 1);
    for (size_t i = 0; i + 1 < dimNum; i++) {
        const int64_t dim = x1Shape.GetDim(i);
        // 前导维乘积超过 UINT32_MAX 时置超限哨兵并退出，避免 int64 有符号乘法溢出(UB)绕过 numRow 上界校验
        if (dim > 0 && numRow > static_cast<int64_t>(UINT32_MAX) / dim) {
            numRow = static_cast<int64_t>(UINT32_MAX) + 1;
            return;
        }
        numRow *= dim;
    }
}

static inline void SetOptInputs(gert::TilingContext* context, DuaQuantizeAddLayerNormTilingData* tiling)
{
    auto zeroPoint1Shape = context->GetOptionalInputShape(ZERO_POINTS_1_IDX);
    auto zeroPoint2Shape = context->GetOptionalInputShape(ZERO_POINTS_2_IDX);
    if (zeroPoint1Shape == nullptr) {
        tiling->set_isZeroPoint1Exist(0);
    } else {
        tiling->set_isZeroPoint1Exist(1);
    }
    if (zeroPoint2Shape == nullptr) {
        tiling->set_isZeroPoint2Exist(0);
    } else {
        tiling->set_isZeroPoint2Exist(1);
    }
}

static inline void SetTilingData(DuaQuantizeAddLayerNormTilingData* tiling, int64_t numRow, int64_t numLastDim,
                                 int64_t numCore, int64_t nlFirstDimPerCore)
{
    tiling->set_numCore(numCore);
    tiling->set_numRow(numRow);
    tiling->set_numLastDim(static_cast<uint32_t>(numLastDim));
    tiling->set_nlFirstDimPerCore(nlFirstDimPerCore);
    if (nlFirstDimPerCore == 0LL) {
        return;
    }
    if (numRow % nlFirstDimPerCore == 0) {
        tiling->set_lFirstDimPerCore(nlFirstDimPerCore);
    } else {
        tiling->set_lFirstDimPerCore(numRow - (numCore - 1) * nlFirstDimPerCore);
    }
    tiling->set_firstDimPerTime(1);
    tiling->set_lastDimPerTime(1);
    if (numLastDim == 0) {
        return;
    }
    float aveNum = 1.0f / numLastDim;
    tiling->set_aveNum(aveNum);
    tiling->set_colMoveCnt(1);
    tiling->set_colTail(1);

    OP_LOGD("DuaQuantizeAddLayerNorm", "numCore:%ld, numLastDim:%ld, numRow:%ld, nlFirstDimPerCore:%ld, aveNum:%f",
            numCore, numLastDim, numRow, nlFirstDimPerCore, aveNum);
}

static ge::graphStatus Tiling4DuaQuantizeAddLayerNorm(gert::TilingContext* context)
{
    OP_LOGD("DuaQuantizeAddLayerNorm", "Enter Tiling4DuaQuantizeAddLayerNorm tiling");
    DuaQuantizeAddLayerNormTilingData tiling;
    uint64_t ubSize = 0;
    uint32_t maxCoreNum = 0;
    GetSocInfos(context, ubSize, maxCoreNum);

    uint64_t tilingKey = TILING_BASE;
    bool res = GetAndSetAttrs(context, &tiling, tilingKey);
    OP_CHECK_IF(!res, OP_LOGE_WITHOUT_REPORT("DuaQuantizeAddLayerNorm", "GetAndSetAttrs Failed"),
                return ge::GRAPH_FAILED);

    const auto* x1Shape = context->GetInputShape(0);
    OP_CHECK_IF(x1Shape == nullptr,
                ReportTilingStageError(context->GetNodeName(),
                                       "the x1 input shape is null; check the graph construction on the node"),
                return ge::GRAPH_FAILED);
    // arch22 没有 arch35 EnsureNotScalar 的标量归一化路径（内核侧也不支持标量布局），修复前 rank-0 会命中
    // GetDimNum()-1 的越界读；本 PR 在入口按参数错误拒绝，与 arch35 把 scalar 归一化为 {1} 属于有意的架构差异。
    OP_CHECK_IF(x1Shape->GetStorageShape().GetDimNum() == 0,
                OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "x1",
                                             std::to_string(x1Shape->GetStorageShape().GetDimNum()), ">= 1"),
                return ge::GRAPH_FAILED);
    int64_t numRow = 1;
    int64_t numLastDim = 1;
    GetRowCols(x1Shape->GetStorageShape(), numRow, numLastDim);
    OP_CHECK_IF(numLastDim > static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "x1", std::to_string(numLastDim),
                                                      "the last dim must fit in int32 for UB usage and tiling"),
                return ge::GRAPH_FAILED);
    const int32_t numLastDim32 = static_cast<int32_t>(numLastDim);

    OP_CHECK_IF(numRow > static_cast<int64_t>(UINT32_MAX),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON("DuaQuantizeAddLayerNorm", "x1", std::to_string(numRow).c_str(),
                                                      "the product of the leading dims of x1 (numRow) exceeds "
                                                      "the uint32_t limit; reduce the input size"),
                return ge::GRAPH_FAILED);

    int64_t nlFirstDimPerCore = CEIL_DIV(numRow, static_cast<int64_t>(maxCoreNum));
    int64_t numCore = CEIL_DIV(numRow, nlFirstDimPerCore);

    int32_t dataTypeSize = GetSizeByDataType(context->GetInputDesc(0)->GetDataType());
    OP_CHECK_IF(!(CheckUbLimit(ubSize, numLastDim32, dataTypeSize)),
                ReportTilingStageError(context->GetNodeName(),
                                       "the tiling requires more UB than the platform provides for the given "
                                       "input; reduce the last-dim size of x1 or check the SoC UB capacity"),
                return ge::GRAPH_FAILED);

    SetTilingData(&tiling, numRow, numLastDim, numCore, nlFirstDimPerCore);
    SetOptInputs(context, &tiling);

    context->SetBlockDim(numCore);
    context->SetTilingKey(tilingKey);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t usrSize = 0;
    size_t sysWorkspaceSize = 16 * 1024 * 1024;
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = usrSize + sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4DuaQuantizeAddLayerNorm(gert::TilingParseContext* context)
{
    OP_LOGD(context, "Enter TilingPrepare4DuaQuantizeAddLayerNorm");
    return ge::GRAPH_SUCCESS;
}

struct DuaQuantizeAddLayerNormCompileInfo {};

IMPL_OP_OPTILING(DuaQuantizeAddLayerNorm)
    .Tiling(Tiling4DuaQuantizeAddLayerNorm)
    .TilingParse<DuaQuantizeAddLayerNormCompileInfo>(TilingPrepare4DuaQuantizeAddLayerNorm);
} // namespace optiling
