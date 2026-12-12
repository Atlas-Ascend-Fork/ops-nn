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
 * \file instance_norm_grad_empty_tiling_arch35.cpp
 * \brief Empty-tensor tiling for InstanceNormGrad (tilingKey 500). Only pd_gamma/pd_beta are
 *        zeroed along the C axis; pd_x is empty. Mirrors group_norm_grad_empty_tiling structure.
 */
#include "instance_norm_grad_empty_tiling_arch35.h"
#include "op_host/tiling_templates_registry.h"

namespace optiling {
namespace {
constexpr uint32_t MIN_WORKSPACE_SIZE = 16 * 1024 * 1024;
constexpr uint16_t INPUT_IDX_DY = 0;
constexpr uint16_t INPUT_IDX_X = 1;
constexpr uint16_t INPUT_IDX_VARIANCE = 2;
constexpr uint16_t INPUT_IDX_MEAN = 3;
constexpr uint16_t INPUT_IDX_GAMMA = 4;
constexpr uint16_t OUTPUT_IDX_PDX = 0;
constexpr uint16_t OUTPUT_IDX_PDGAMMA = 1;
constexpr uint16_t OUTPUT_IDX_PDBETA = 2;
constexpr uint32_t EMPTY_TENSOR_KEY = 500;
constexpr uint32_t CONST_TWO = 2;
constexpr uint32_t BYTES_OF_FLOAT = 4;
constexpr uint32_t BUFFER_NUM = 2;
constexpr int64_t MAX_CORE_COLS = 8000;
constexpr uint16_t MIN_X_DIM = 2;
constexpr uint16_t MAX_X_DIM = 8; // FORMAT_ND 秩上限
} // namespace

ge::graphStatus InstanceNormGradEmptyTiling::GetPlatformInfo()
{
    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    aivCoreNum_ = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSizePlatform = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
    ubSize_ = ubSizePlatform;
    return ge::GRAPH_SUCCESS;
}

// 空 Tensor 路径与主路径同一契约: dtype 全一致(fp16/fp32)、dy/x/pd_x 同形、gamma/pd_gamma/pd_beta
// 元素数 == C、variance/mean 同形且元素数 == N*C。此前只读 gamma, 非法输入被静默接受。
ge::graphStatus InstanceNormGradEmptyTiling::CheckEmptyContract()
{
    auto dyDesc = context_->GetInputDesc(INPUT_IDX_DY);
    OP_CHECK_NULL_WITH_CONTEXT(context_, dyDesc);
    const ge::DataType dtype = dyDesc->GetDataType();
    OP_CHECK_IF((dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16),
                OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "dy",
                                          ge::TypeUtils::DataTypeToSerialString(dtype).c_str(), "float32 or float16"),
                return ge::GRAPH_FAILED);
    const std::pair<uint16_t, const char*> tensors[] = {
        {INPUT_IDX_X, "x"}, {INPUT_IDX_VARIANCE, "variance"}, {INPUT_IDX_MEAN, "mean"}, {INPUT_IDX_GAMMA, "gamma"}};
    for (const auto& [idx, name] : tensors) {
        auto desc = context_->GetInputDesc(idx);
        OP_CHECK_NULL_WITH_CONTEXT(context_, desc);
        OP_CHECK_IF((desc->GetDataType() != dtype),
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context_->GetNodeName(), name,
                                                           (ge::TypeUtils::DataTypeToSerialString(desc->GetDataType()) +
                                                            " and " + ge::TypeUtils::DataTypeToSerialString(dtype))
                                                               .c_str(),
                                                           "The dtypes of all inputs and outputs must be the same"),
                    return ge::GRAPH_FAILED);
    }
    const std::pair<uint16_t, const char*> outputs[] = {
        {OUTPUT_IDX_PDX, "pd_x"}, {OUTPUT_IDX_PDGAMMA, "pd_gamma"}, {OUTPUT_IDX_PDBETA, "pd_beta"}};
    for (const auto& [idx, name] : outputs) {
        auto desc = context_->GetOutputDesc(idx);
        OP_CHECK_NULL_WITH_CONTEXT(context_, desc);
        OP_CHECK_IF((desc->GetDataType() != dtype),
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context_->GetNodeName(), name,
                                                           (ge::TypeUtils::DataTypeToSerialString(desc->GetDataType()) +
                                                            " and " + ge::TypeUtils::DataTypeToSerialString(dtype))
                                                               .c_str(),
                                                           "The dtypes of all inputs and outputs must be the same"),
                    return ge::GRAPH_FAILED);
    }

    auto dyShapePtr = context_->GetInputShape(INPUT_IDX_DY);
    auto xShapePtr = context_->GetInputShape(INPUT_IDX_X);
    auto pdxShapePtr = context_->GetOutputShape(OUTPUT_IDX_PDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, dyShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context_, pdxShapePtr);
    auto dyShape = dyShapePtr->GetStorageShape();
    auto xShape = xShapePtr->GetStorageShape();
    auto pdxShape = pdxShapePtr->GetStorageShape();
    const auto dimNum = dyShape.GetDimNum();
    OP_CHECK_IF(
        (dimNum < MIN_X_DIM || dimNum > MAX_X_DIM),
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "dy", Ops::Base::ToString(dyShape).c_str(),
                                              "dy must have 2 to 8 dims [N, ..., C] (FORMAT_ND rank limit is 8)"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        (dyShape != xShape || xShape != pdxShape),
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context_->GetNodeName(), "dy, x and pd_x",
                                               (Ops::Base::ToString(dyShape) + ", " + Ops::Base::ToString(xShape) +
                                                " and " + Ops::Base::ToString(pdxShape))
                                                   .c_str(),
                                               "The shapes of dy, x and pd_x must be the same"),
        return ge::GRAPH_FAILED);

    const int64_t n = dyShape.GetDim(0);
    const int64_t c = dyShape.GetDim(dimNum - 1);
    auto elementCount = [](const gert::Shape& s) {
        int64_t size = 1;
        for (size_t i = 0; i < s.GetDimNum(); i++) {
            size *= s.GetDim(i);
        }
        return size;
    };
    auto gammaShapePtr = context_->GetInputShape(INPUT_IDX_GAMMA);
    OP_CHECK_NULL_WITH_CONTEXT(context_, gammaShapePtr);
    auto gammaShape = gammaShapePtr->GetStorageShape();
    OP_CHECK_IF(
        (elementCount(gammaShape) != c),
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            context_->GetNodeName(), "gamma", Ops::Base::ToString(gammaShape).c_str(),
            ("The size of gamma must equal the C axis (last dim of dy), where C = " + std::to_string(c)).c_str()),
        return ge::GRAPH_FAILED);

    auto varShapePtr = context_->GetInputShape(INPUT_IDX_VARIANCE);
    auto meanShapePtr = context_->GetInputShape(INPUT_IDX_MEAN);
    OP_CHECK_NULL_WITH_CONTEXT(context_, varShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context_, meanShapePtr);
    auto varShape = varShapePtr->GetStorageShape();
    auto meanShape = meanShapePtr->GetStorageShape();
    OP_CHECK_IF((elementCount(varShape) != n * c || elementCount(meanShape) != n * c),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    context_->GetNodeName(), "variance/mean", Ops::Base::ToString(varShape).c_str(),
                    ("The size of variance and mean must equal N*C, where N*C = " + std::to_string(n * c)).c_str()),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(varShape != meanShape,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context_->GetNodeName(), "variance and mean",
                    (Ops::Base::ToString(varShape) + " and " + Ops::Base::ToString(meanShape)).c_str(),
                    "The shapes of variance and mean must be the same"),
                return ge::GRAPH_FAILED);

    const std::pair<uint16_t, const char*> cOutputs[] = {{OUTPUT_IDX_PDGAMMA, "pd_gamma"},
                                                         {OUTPUT_IDX_PDBETA, "pd_beta"}};
    for (const auto& [idx, name] : cOutputs) {
        auto shPtr = context_->GetOutputShape(idx);
        OP_CHECK_NULL_WITH_CONTEXT(context_, shPtr);
        OP_CHECK_IF(elementCount(shPtr->GetStorageShape()) != c,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        context_->GetNodeName(), name, Ops::Base::ToString(shPtr->GetStorageShape()).c_str(),
                        ("The size of this output must equal the C axis, where C = " + std::to_string(c)).c_str()),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InstanceNormGradEmptyTiling::GetShapeAttrsInfo()
{
    OP_CHECK_IF(CheckEmptyContract() != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "Empty-tensor contract check failed."),
                return ge::GRAPH_FAILED);
    auto gammaShapePtr = context_->GetInputShape(INPUT_IDX_GAMMA);
    OP_CHECK_NULL_WITH_CONTEXT(context_, gammaShapePtr);
    auto gammaShape = gammaShapePtr->GetStorageShape();
    cols_ = 1;
    for (size_t i = 0; i < gammaShape.GetDimNum(); i++) {
        cols_ *= gammaShape.GetDim(i);
    }
    return ge::GRAPH_SUCCESS;
}

bool InstanceNormGradEmptyTiling::IsCapable() { return true; }

uint64_t InstanceNormGradEmptyTiling::NearestLowerPowerOfTwo(int32_t tmp)
{
    int64_t power = 0;
    uint64_t powerOfTwoValue = 0;
    while (power <= tmp) {
        powerOfTwoValue += 1;
        power = std::pow(CONST_TWO, powerOfTwoValue);
    }
    return powerOfTwoValue - 1;
}

ge::graphStatus InstanceNormGradEmptyTiling::CalcuTilingData()
{
    if (ubSize_ >= BUFFER_NUM * (colsPerCoreDG_ * BYTES_OF_FLOAT)) {
        // 装得下时也必须给 colsPerUBDG_ 赋值: 内核按它 InitBuffer, 留 0 会建出 0 字节缓冲后被
        // Duplicate/DataCopyPad 按 colsPerCoreDG_ 越界写。
        colsPerUBDG_ = colsPerCoreDG_;
        coreUbBlockCount_ = 0;
        tailUbCols_ = colsPerCoreDG_;
        lastCoreBlockCount_ = 0;
        lastCoreTailUbCols_ = colsLastCoreDG_;
    } else {
        int64_t maxRowsNumDG = ubSize_ / (BUFFER_NUM * BYTES_OF_FLOAT);
        colsPerUBDG_ = std::pow(CONST_TWO, NearestLowerPowerOfTwo(maxRowsNumDG));
        OP_CHECK_IF(maxRowsNumDG <= 0, OP_LOGE(context_->GetNodeName(), "maxRowsNumDG is neg: %ld.", maxRowsNumDG),
                    return ge::GRAPH_FAILED);
        if (colsPerUBDG_ == 0) {
            OP_LOGE(context_->GetNodeName(), "colsPerUBDG_ is zero, cannot perform division.");
            return ge::GRAPH_FAILED;
        }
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

ge::graphStatus InstanceNormGradEmptyTiling::CalcUsedCoreNumGamma()
{
    if (cols_ == 0) {
        // C 轴为 0:pd_gamma/pd_beta 同样为空,没有任何元素要写回。让所有核在 Init 里就退出,
        // 否则 colsPerUB_ = 0 会走到 InitBuffer(0)/Duplicate(count=0)/DataCopyPad(blockLen=0)。
        usedCoreNumDG_ = 0;
        return ge::GRAPH_SUCCESS;
    }
    if (cols_ <= MAX_CORE_COLS) {
        usedCoreNumDG_ = 1;
        colsPerCoreDG_ = cols_;
        colsLastCoreDG_ = cols_;
        coreUbBlockCount_ = 0;
        tailUbCols_ = colsPerCoreDG_;
        colsPerUBDG_ = colsPerCoreDG_;
        lastCoreBlockCount_ = 0;
        lastCoreTailUbCols_ = colsLastCoreDG_;
        return ge::GRAPH_SUCCESS;
    }
    // 多核分派消费平台核数;平台信息缺失时 aivCoreNum_ 为 0,必须拒绝而非产出无效执行计划。
    OP_CHECK_IF((aivCoreNum_ == 0),
                OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(context_->GetNodeName(), "aivCoreNum", "0",
                                                       "aivCoreNum must be positive (platform info missing)."),
                return ge::GRAPH_FAILED);
    usedCoreNumDG_ = aivCoreNum_;
    colsPerCoreDG_ = Ops::Base::CeilDiv(cols_, usedCoreNumDG_);
    colsLastCoreDG_ = cols_ - colsPerCoreDG_ * (usedCoreNumDG_ - 1);
    // CalcuTilingData 的失败必须向上传播:吞掉会继续产出 blockDim 与未初始化的 tiling 字段。
    OP_CHECK_IF(CalcuTilingData() == ge::GRAPH_FAILED,
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "CalcuTilingData failed."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InstanceNormGradEmptyTiling::DoOpTiling() { return CalcUsedCoreNumGamma(); }

ge::graphStatus InstanceNormGradEmptyTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

uint64_t InstanceNormGradEmptyTiling::GetTilingKey() const { return EMPTY_TENSOR_KEY; }

ge::graphStatus InstanceNormGradEmptyTiling::GetWorkspaceSize()
{
    workSpaceSize_ = MIN_WORKSPACE_SIZE;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InstanceNormGradEmptyTiling::PostTiling()
{
    SetTilingData();
    context_->SetBlockDim(aivCoreNum_);
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = workSpaceSize_;
    tilingData.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

void InstanceNormGradEmptyTiling::SetTilingData()
{
    tilingData.set_colsPerUBDG(colsPerUBDG_);
    tilingData.set_tailUbCols(tailUbCols_);
    tilingData.set_coreUbBlockCount(coreUbBlockCount_);
    tilingData.set_lastCoreBlockCount(lastCoreBlockCount_);
    tilingData.set_lastCoreTailUbCols(lastCoreTailUbCols_);
    tilingData.set_usedCoreNumDG(usedCoreNumDG_);
    tilingData.set_colsPerCoreDG(colsPerCoreDG_);
    tilingData.set_colsLastCoreDG(colsLastCoreDG_);
}
} // namespace optiling
