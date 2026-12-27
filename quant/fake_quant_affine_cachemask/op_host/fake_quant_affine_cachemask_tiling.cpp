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
 * \file fake_quant_affine_cachemask_tiling.cpp
 * \brief
 */

#include "fake_quant_affine_cachemask_tiling.h"
#include <algorithm>
#include "tiling_util.h"
#include "fake_quant_affine_cachemask_tiling_arch35.h"

namespace optiling {
using namespace Ops::NN::OpTiling;

constexpr uint64_t FP32_MODE = 1;
constexpr uint64_t FP16_MODE = 2;
constexpr uint32_t BYTES_PER_DATA_FP32 = 36;
constexpr uint32_t BYTES_PER_DATA_FP16 = 26;
constexpr uint32_t SIZE_OF_FP16 = 2;
constexpr uint32_t SIZE_OF_FP32 = 4;
constexpr uint32_t BYTE_BLOCK = 32;
constexpr uint32_t BYTE_REPEAT = 256; // The amount of data that can be processed by a repeat.
constexpr uint32_t
    SELECT_MODE_GE_ZERO_TMP_UB = 8U * 1024U;    // 8 KiB scratch allowance for Select VSEL_TENSOR_TENSOR_MODE on A2
constexpr uint64_t SUB_CORE_ALIGN = 32;         // 32 elements = 32B for uint8_t mask
constexpr uint64_t MIN_SUB_CORE_SPLIT_LEN = 64; // at least 2 aligned 32-element blocks per channel
class FakeQuantAffineCachemaskTiling {
public:
    explicit FakeQuantAffineCachemaskTiling(gert::TilingContext* context) : tilingContext(context) {};
    ge::graphStatus Init();
    ge::graphStatus RunKernelTiling();
    void TilingDataPrint() const;

private:
    void SetTilingKeyMode(ge::DataType dType);
    uint32_t GetNeedCoreNum(const uint32_t coreNumPlatform, ge::DataType dType);
    void CalTilingAligned(ge::DataType dType);
    FakeQuantAffineCachemaskTilingData tilingData;
    gert::TilingContext* tilingContext = nullptr;
    uint32_t coreNum = 0;
    uint64_t loopNum = 0;
    uint32_t remainNum = 0;
    int64_t quantMin = 0;
    int64_t quantMax = 0;
    uint32_t dataPerRepeat = 0;
    uint32_t tileLength = 0;
    uint64_t totalLength = 1;        // the length of input
    uint64_t calcLength = 1;         // the length of input on axis != 0
    uint64_t headNum = 1;            // the length of input on axis = 0
    uint32_t alignNum = 0;           // data count per block
    uint64_t totalLengthAligned = 0; // length to align 32B
    uint64_t ubSizePlatForm = 0;
    uint32_t bytesPerData = 0;
    NpuArch npuArch = NpuArch::DAV_2201;
};

void FakeQuantAffineCachemaskTiling::SetTilingKeyMode(ge::DataType dType)
{
    switch (dType) {
        case ge::DT_FLOAT16:
            tilingContext->SetTilingKey(FP16_MODE);
            bytesPerData = BYTES_PER_DATA_FP16;
            break;
        case ge::DT_FLOAT:
            tilingContext->SetTilingKey(FP32_MODE);
            bytesPerData = BYTES_PER_DATA_FP32;
            break;
        default:
            tilingContext->SetTilingKey(FP32_MODE);
            bytesPerData = BYTES_PER_DATA_FP32;
            break;
    }
}

uint32_t FakeQuantAffineCachemaskTiling::GetNeedCoreNum(const uint32_t coreNumPlatform, ge::DataType dType)
{
    if (dType == ge::DT_FLOAT16) {
        dataPerRepeat = BYTE_REPEAT / SIZE_OF_FP16;
    } else {
        dataPerRepeat = BYTE_REPEAT / SIZE_OF_FP32;
    }
    if (headNum < coreNumPlatform) {
        // Sub-channel split requires 32-element GM alignment on intra-channel cuts (headNum==1 or
        // calcLength%32==0). Unaligned multi-channel inputs keep whole-channel distribution with
        // exact-length disjoint DataCopyPad writes.
        if (calcLength >= MIN_SUB_CORE_SPLIT_LEN && (headNum == 1 || (calcLength % SUB_CORE_ALIGN == 0))) {
            const uint64_t blocksPerHead = (calcLength + SUB_CORE_ALIGN - 1) / SUB_CORE_ALIGN;
            const uint64_t maxSubCores = std::min<uint64_t>(coreNumPlatform / headNum, blocksPerHead);
            if (maxSubCores > 1) {
                return static_cast<uint32_t>(headNum * maxSubCores);
            }
        }
        return static_cast<uint32_t>(headNum);
    }
    return coreNumPlatform;
}

void FakeQuantAffineCachemaskTiling::CalTilingAligned(ge::DataType dType)
{
    alignNum = BYTE_BLOCK / SIZE_OF_FP32;
    if (dType == ge::DT_FLOAT16) {
        alignNum = BYTE_BLOCK / SIZE_OF_FP16;
    }
    totalLengthAligned = ((calcLength + alignNum - 1) / alignNum) * alignNum;

    if (npuArch == NpuArch::DAV_1001) {
        tileLength = ubSizePlatForm / bytesPerData / dataPerRepeat * dataPerRepeat;
    } else {
        tileLength = (ubSizePlatForm - SELECT_MODE_GE_ZERO_TMP_UB) / bytesPerData / dataPerRepeat * dataPerRepeat;
    }
}

ge::graphStatus FakeQuantAffineCachemaskTiling::Init()
{
    OP_LOGD(tilingContext->GetNodeName(), "Tiling initing.");
    size_t sysWorkspaceSize = 16 * 1024 * 1024;
    size_t* currentWorkSpace = tilingContext->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, currentWorkSpace);
    currentWorkSpace[0] = sysWorkspaceSize;
    auto xStorageShape = tilingContext->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, xStorageShape);
    auto xShape = xStorageShape->GetStorageShape();
    totalLength = xShape.GetShapeSize();
    // 0 维（标量）x 无 GetDim(0) 可读，视为单通道
    headNum = (xShape.GetDimNum() == 0) ? 1 : xShape.GetDim(0);
    if (headNum == 0) {
        // 空张量（首维为 0）：headNum 规整为 1、calcLength=0，kernel 侧 tileNum=0 早退，
        // 不再返回 GRAPH_FAILED 导致编译失败
        headNum = 1;
        calcLength = 0;
    } else {
        calcLength = totalLength / headNum;
    }

    OP_LOGD(tilingContext->GetNodeName(), "headNum %lu, calcLength %lu, totalLength %lu.", headNum, calcLength,
            totalLength);

    auto compileInfo = tilingContext->GetCompileInfo<FakeQuantAffineCachemaskCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, compileInfo);
    coreNum = static_cast<uint32_t>(compileInfo->totalCoreNum);
    OP_LOGD(tilingContext->GetNodeName(), "coreNum %u.", coreNum);
    if (coreNum == 0) {
        return ge::GRAPH_FAILED;
    }
    ubSizePlatForm = compileInfo->ubSizePlatForm;
    OP_LOGD(tilingContext->GetNodeName(), "ub_size_platform is %lu.", ubSizePlatForm);
    auto xDesc = tilingContext->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, xDesc);
    auto dType = xDesc->GetDataType();

    auto attrs = tilingContext->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, attrs);
    // A2/A3（非 regbase）路径的 kernel 按 axis=0 的 [headNum, calcLength] 布局索引
    // scale/zero_point，TilingData 无 axis 字段；axis 指向非 0 维时若继续执行会
    // 静默按 axis=0 计算并返回成功。此处显式拒绝非 0 维 axis（aclnn 入口已通过
    // Transpose 归一化到 axis=0，仅图模式直调可触发本分支）。
    const int64_t* axisPtr = attrs->GetAttrPointer<int64_t>(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, axisPtr);
    {
        const int64_t xRank = static_cast<int64_t>(xShape.GetDimNum());
        int64_t axisVal = *axisPtr;
        if (xRank == 0) {
            // 0 维（标量）x：合法 axis 仅 {0, -1}（与 InferShape 同口径）
            if (axisVal != 0 && axisVal != -1) {
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("FakeQuantAffineCachemask", "axis",
                                                      std::to_string(*axisPtr).c_str(),
                                                      "for 0-dim x on the non-regbase path, axis must be 0 or -1");
                return ge::GRAPH_FAILED;
            }
            axisVal = 0;
        }
        if (axisVal < 0) {
            axisVal += xRank;
        }
        if (axisVal != 0) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                "FakeQuantAffineCachemask", "axis",
                ("the non-regbase path on the current SoC supports only axis=0, but got " + std::to_string(*axisPtr) +
                 "; use the aclnn entry (which normalizes via Transpose) or pre-transpose the input")
                    .c_str());
            return ge::GRAPH_FAILED;
        }
    }

    auto scaleStorageShape = tilingContext->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, scaleStorageShape);
    auto zpStorageShape = tilingContext->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, zpStorageShape);
    const int64_t scaleSize = scaleStorageShape->GetStorageShape().GetShapeSize();
    const int64_t zpSize = zpStorageShape->GetStorageShape().GetShapeSize();
    if (calcLength > 0) {
        if (scaleSize == 1 && zpSize == 1) {
            // Direct graph mode allows singleton per-tensor scale/zero_point for multi-channel x:
            // fold to a single logical channel so kernels never read scale/zero_point OOB and can
            // parallelize across all AIV cores via sub-channel splitting.
            headNum = 1;
            calcLength = totalLength;
        } else if (scaleSize != static_cast<int64_t>(headNum)) {
            OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                "FakeQuantAffineCachemask", "scale", std::to_string(scaleSize).c_str(),
                ("scale and zero_point sizes must both be 1 or both equal headNum " + std::to_string(headNum)).c_str());
            return ge::GRAPH_FAILED;
        } else if (zpSize != static_cast<int64_t>(headNum)) {
            OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                "FakeQuantAffineCachemask", "zero_point", std::to_string(zpSize).c_str(),
                ("scale and zero_point sizes must both be 1 or both equal headNum " + std::to_string(headNum)).c_str());
            return ge::GRAPH_FAILED;
        }
    }

    coreNum = GetNeedCoreNum(coreNum, dType);
    if (coreNum > headNum) {
        loopNum = 1;
        remainNum = 0;
    } else {
        loopNum = headNum / coreNum;
        remainNum = headNum % coreNum;
    }
    quantMin = *(attrs->GetAttrPointer<int64_t>(1));
    // 2 is quant_max in op of index
    quantMax = *(attrs->GetAttrPointer<int64_t>(2));

    SetTilingKeyMode(dType);
    CalTilingAligned(dType);
    OP_LOGD(tilingContext->GetNodeName(), "Tiling inited.");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FakeQuantAffineCachemaskTiling::RunKernelTiling()
{
    OP_LOGD(tilingContext->GetNodeName(), "Tiling start.");
    tilingContext->SetBlockDim(coreNum);
    tilingData.set_quantMin(quantMin);
    tilingData.set_quantMax(quantMax);
    tilingData.set_loopNum(loopNum);
    tilingData.set_remainNum(remainNum);
    tilingData.set_calcLength(calcLength);
    tilingData.set_headNum(headNum);
    tilingData.set_dataPerRepeat(dataPerRepeat);
    tilingData.set_totalLengthAligned(totalLengthAligned);
    tilingData.set_tileLength(tileLength);
    tilingData.SaveToBuffer(tilingContext->GetRawTilingData()->GetData(),
                            tilingContext->GetRawTilingData()->GetCapacity());
    tilingContext->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    TilingDataPrint();
    OP_LOGD(tilingContext->GetNodeName(), "Tiling end.");
    return ge::GRAPH_SUCCESS;
}

void FakeQuantAffineCachemaskTiling::TilingDataPrint() const
{
    OP_LOGD(tilingContext->GetNodeName(), "usedCoreNum: %u.", coreNum);
    OP_LOGD(tilingContext->GetNodeName(), "quantMin: %ld.", quantMin);
    OP_LOGD(tilingContext->GetNodeName(), "quantMax: %ld.", quantMax);
    OP_LOGD(tilingContext->GetNodeName(), "loopNum: %lu.", loopNum);
    OP_LOGD(tilingContext->GetNodeName(), "remainNum: %u.", remainNum);
    OP_LOGD(tilingContext->GetNodeName(), "totalLength: %lu.", totalLength);
    OP_LOGD(tilingContext->GetNodeName(), "calcLength: %lu.", calcLength);
    OP_LOGD(tilingContext->GetNodeName(), "headNum: %lu.", headNum);
    OP_LOGD(tilingContext->GetNodeName(), "alignNum: %u.", alignNum);
    OP_LOGD(tilingContext->GetNodeName(), "totalLengthAligned: %lu.", totalLengthAligned);
    OP_LOGD(tilingContext->GetNodeName(), "tileLength: %u.", tileLength);
    OP_LOGD(tilingContext->GetNodeName(), "dataPerRepeat: %u.", dataPerRepeat);
}

static ge::graphStatus TilingFakeQuantAffineCachemask(gert::TilingContext* context)
{
    if (IsRegbaseSocVersion(context)) {
        return Tiling4FakeQuantAffineCachemaskArch35(context);
    }
    FakeQuantAffineCachemaskTiling tilingObject(context);
    // Init 失败（headNum==0/平台核数为 0 等）必须终止：原实现丢弃返回值后仍执行
    // RunKernelTiling，以 blockDim=0 与默认 tiling 数据返回 SUCCESS
    OP_CHECK_IF(tilingObject.Init() != ge::GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "FakeQuantAffineCachemaskTiling Init failed"), return ge::GRAPH_FAILED);
    return tilingObject.RunKernelTiling();
}

static ge::graphStatus TilingPrepareForFakeQuantAffineCachemask(gert::TilingParseContext* context)
{
    OP_LOGD(context, "TilingPrepareForFakeQuantAffineCachemask start.");
    auto compileInfo = context->GetCompiledInfo<FakeQuantAffineCachemaskCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    compileInfo->ubSizePlatForm = static_cast<int64_t>(ubSizePlatForm);
    OP_CHECK_IF((compileInfo->ubSizePlatForm <= 0), OP_LOGE(context, "Failed to get ub size."),
                return ge::GRAPH_FAILED);
    OP_LOGD(context, "ub_size_platform is %lu.", compileInfo->ubSizePlatForm);
    uint64_t totalUbSize = 0;
    platformInfo->GetLocalMemSize(fe::LocalMemType::UB, totalUbSize);
    OP_LOGD(context, "total_ub_size is %lu.", totalUbSize);
    OP_LOGD(context, "TilingPrepareForFakeQuantAffineCachemask end.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FakeQuantAffineCachemask)
    .Tiling(TilingFakeQuantAffineCachemask)
    .TilingParse<FakeQuantAffineCachemaskCompileInfo>(TilingPrepareForFakeQuantAffineCachemask);
} // namespace optiling
