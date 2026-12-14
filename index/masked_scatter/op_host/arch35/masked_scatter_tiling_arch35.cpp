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
 * \file masked_scatter_tiling_arch35.cpp
 * \brief
 */
#include "masked_scatter_tiling_arch35.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include "matmul/common/op_host/log_format_util.h"

namespace optiling {
constexpr int64_t OUTPUT_Y_IDX = 0;
constexpr int64_t INPUT_X_IDX = 0;
constexpr int64_t INPUT_MASK_IDX = 1;
constexpr int64_t INPUT_UPDATES_IDX = 2;
constexpr int64_t ASCENDC_TOOLS_WORKSPACE = 16777216;
constexpr int64_t DOUBLE_BUFFER = 2;
constexpr int64_t DIGIT_TWO = 2;
constexpr int64_t DIGIT_TEN = 10;
constexpr int64_t MIN_DATA_SIZE = 1024;
constexpr int64_t DCACHE_SIZE = 32768;
static const std::set<ge::DataType> SUPPORT_DTYPE = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_DOUBLE, ge::DT_UINT8,
                                                     ge::DT_INT8,  ge::DT_INT16,   ge::DT_INT32,  ge::DT_INT64,
                                                     ge::DT_BOOL,  ge::DT_BF16};

inline static bool IsSupportDtype(const std::set<ge::DataType>& supportDtype, const ge::DataType dtype)
{
    return (supportDtype.count(dtype) != 0);
}

bool MaskedScatterTiling::IsCapable() { return true; }

ge::graphStatus MaskedScatterTiling::GetPlatformInfo()
{
    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_IF(platformInfo == nullptr, OP_LOGE(context_, "MaskedScatter: platform information is missing."),
                return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    totalCoreNum_ = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSizePlatform = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
    if (totalCoreNum_ <= 0 || ubSizePlatform <= DCACHE_SIZE) {
        OP_LOGE(context_,
                "MaskedScatter requires a positive AIV core count and UB size greater than the cache reservation. "
                "Got cores=%ld, ubBytes=%lu, reservedBytes=%ld.",
                totalCoreNum_, ubSizePlatform, DCACHE_SIZE);
        return ge::GRAPH_FAILED;
    }
    ubSize_ = ubSizePlatform - DCACHE_SIZE;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaskedScatterTiling::CheckDataType()
{
    auto inputXPtr = context_->GetRequiredInputDesc(INPUT_X_IDX);
    OP_CHECK_IF(inputXPtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "x"),
                return ge::GRAPH_FAILED);
    dType_ = inputXPtr->GetDataType();
    auto inputMaskPtr = context_->GetRequiredInputDesc(INPUT_MASK_IDX);
    OP_CHECK_IF(inputMaskPtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "mask"),
                return ge::GRAPH_FAILED);
    auto maskDtype = inputMaskPtr->GetDataType();
    if (maskDtype != ge::DT_BOOL) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "mask",
                                              ge::TypeUtils::DataTypeToSerialString(maskDtype).c_str(),
                                              "The dtype of mask must be BOOL");
        return ge::GRAPH_FAILED;
    }
    auto inputUpdatesPtr = context_->GetRequiredInputDesc(INPUT_UPDATES_IDX);
    OP_CHECK_IF(inputUpdatesPtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "updates"),
                return ge::GRAPH_FAILED);
    auto updatesDtype = inputUpdatesPtr->GetDataType();
    auto outputYPtr = context_->GetOutputDesc(OUTPUT_Y_IDX);
    OP_CHECK_IF(outputYPtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(Ops::Base::GetOpInfo(context_), "output y"),
                return ge::GRAPH_FAILED);
    auto yDtype = outputYPtr->GetDataType();
    if (dType_ != updatesDtype || dType_ != yDtype) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            context_->GetNodeName(), "x, updates, y",
            Ops::NN::FormatString("%s, %s, %s", ge::TypeUtils::DataTypeToSerialString(dType_).c_str(),
                                  ge::TypeUtils::DataTypeToSerialString(updatesDtype).c_str(),
                                  ge::TypeUtils::DataTypeToSerialString(yDtype).c_str())
                .c_str(),
            "The dtype of x, updates and y must be the same");
        return ge::GRAPH_FAILED;
    }
    if (!IsSupportDtype(SUPPORT_DTYPE, dType_)) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            context_->GetNodeName(), "x", ge::TypeUtils::DataTypeToSerialString(dType_).c_str(),
            "The dtype of x must be in [FLOAT32, FLOAT16, DOUBLE, UINT8, INT8, INT16, INT32, INT64, BOOL, BFLOAT16]");
        return ge::GRAPH_FAILED;
    }
    dataTypeSize_ = ge::GetSizeByDataType(dType_);
    if (dataTypeSize_ == -1) {
        OP_LOGE(context_, "MaskedScatter: cannot obtain the byte size of supported dtype %s.",
                ge::TypeUtils::DataTypeToSerialString(dType_).c_str());
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaskedScatterTiling::CheckOutputShape()
{
    auto xShapePtr = context_->GetRequiredInputShape(INPUT_X_IDX);
    OP_CHECK_IF(xShapePtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "x"),
                return ge::GRAPH_FAILED);
    auto xShape = xShapePtr->GetStorageShape();
    auto updatesShapePtr = context_->GetRequiredInputShape(INPUT_UPDATES_IDX);
    OP_CHECK_IF(updatesShapePtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "updates"),
                return ge::GRAPH_FAILED);
    auto updatesShape = updatesShapePtr->GetStorageShape();
    updateEleNums_ = updatesShape.GetShapeSize();
    auto maskShapePtr = context_->GetRequiredInputShape(INPUT_MASK_IDX);
    OP_CHECK_IF(maskShapePtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "mask"),
                return ge::GRAPH_FAILED);
    auto maskShape = maskShapePtr->GetStorageShape();
    auto yShapePtr = context_->GetOutputShape(OUTPUT_Y_IDX);
    OP_CHECK_IF(yShapePtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(Ops::Base::GetOpInfo(context_), "output y"),
                return ge::GRAPH_FAILED);
    auto yShape = yShapePtr->GetStorageShape();
    if (xShape != maskShape || xShape != yShape) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            context_->GetNodeName(), "x, mask, y",
            Ops::NN::FormatString("%s, %s, %s", Ops::Base::ToString(xShape).c_str(),
                                  Ops::Base::ToString(maskShape).c_str(), Ops::Base::ToString(yShape).c_str())
                .c_str(),
            "The shape of x, mask and y must be the same");
        return ge::GRAPH_FAILED;
    }
    inputShape_ = xShape;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaskedScatterTiling::GetShapeAttrsInfo()
{
    if (CheckDataType() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    return CheckOutputShape();
}

ge::graphStatus MaskedScatterTiling::DoOpTiling()
{
    xEleNums_ = inputShape_.GetShapeSize();
    isInt64Mask_ = xEleNums_ > INT32_MAX;
    int64_t prefixSumDtypeSize = isInt64Mask_ ? static_cast<int64_t>(sizeof(int64_t)) :
                                                static_cast<int64_t>(sizeof(int32_t));
    const int64_t ubBytesPerElement = DOUBLE_BUFFER + DIGIT_TWO * prefixSumDtypeSize;
    const int64_t vfLen = Ops::Base::GetVRegSize(context_) / prefixSumDtypeSize;
    OP_CHECK_IF(vfLen <= 0,
                OP_LOGE(context_, "MaskedScatter: invalid vector length %ld for a %ld-byte prefix sum element.", vfLen,
                        prefixSumDtypeSize),
                return ge::GRAPH_FAILED);
    const int64_t minTileUbBytes = vfLen * ubBytesPerElement;
    OP_CHECK_IF(ubSize_ < minTileUbBytes,
                OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                    Ops::Base::GetOpInfo(context_), "x", std::to_string(xEleNums_),
                    "The prefix-sum tile requires at least " + std::to_string(minTileUbBytes) +
                        " usable UB bytes for this element count, but the usable UB capacity is " +
                        std::to_string(ubSize_) + " B after the cache reservation"),
                return ge::GRAPH_FAILED);
    const int64_t maxUbAvailable = ubSize_ / ubBytesPerElement;
    normalCoreData_ = std::max(Ops::Base::CeilDiv(xEleNums_, totalCoreNum_), MIN_DATA_SIZE);
    usedCoreNum_ = Ops::Base::CeilDiv(xEleNums_, normalCoreData_);
    tailCoreData_ = xEleNums_ - (usedCoreNum_ - 1) * normalCoreData_;
    ubFactor_ = Ops::Base::FloorAlign(maxUbAvailable, vfLen);
    blockFactor_ = Ops::Base::CeilDiv(normalCoreData_, ubFactor_);
    tailBlockFactor_ = Ops::Base::CeilDiv(tailCoreData_, ubFactor_);
    tailUbFactor_ = normalCoreData_ % ubFactor_;
    tailUbFactor_ = tailUbFactor_ == 0 ? ubFactor_ : tailUbFactor_;
    tailCoreTailUbFactor_ = tailCoreData_ % ubFactor_;
    tailCoreTailUbFactor_ = tailCoreTailUbFactor_ == 0 ? ubFactor_ : tailCoreTailUbFactor_;
    if (dataTypeSize_ != 1 && dataTypeSize_ != DIGIT_TWO) {
        return ge::GRAPH_SUCCESS;
    }
    // 执行scatter操作时，如果位宽是1或者2，先scatter到ub，再搬出，此时需要冲切UB
    const int64_t oneBlockSize = Ops::Base::GetUbBlockSize(context_);
    OP_CHECK_IF(oneBlockSize <= 0, OP_LOGE(context_, "MaskedScatter: invalid UB block size %ld bytes.", oneBlockSize),
                return ge::GRAPH_FAILED);
    prefixSumUbSize_ = Ops::Base::CeilAlign(totalCoreNum_ * prefixSumDtypeSize, oneBlockSize);
    const int64_t scatterBytesPerElement = DOUBLE_BUFFER + DOUBLE_BUFFER * dataTypeSize_ + dataTypeSize_;
    const int64_t minScatterUbBytes = prefixSumUbSize_ + oneBlockSize * scatterBytesPerElement;
    OP_CHECK_IF(ubSize_ < minScatterUbBytes,
                OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    Ops::Base::GetOpInfo(context_), "x dtype, x element count",
                    ge::TypeUtils::DataTypeToSerialString(dType_) + ", " + std::to_string(xEleNums_),
                    "The prefix-sum and scatter buffers require at least " + std::to_string(minScatterUbBytes) +
                        " usable UB bytes, but only " + std::to_string(ubSize_) + " bytes are available"),
                return ge::GRAPH_FAILED);
    bufferSize_ = (ubSize_ - prefixSumUbSize_) / scatterBytesPerElement;
    bufferSize_ = Ops::Base::FloorAlign(bufferSize_, oneBlockSize);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaskedScatterTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

uint64_t MaskedScatterTiling::GetTilingKey() const
{
    // tilingKey由两位组成，第一位表示x的位宽，第二位表示mask的shapeSize大于/小于INT32_MAX, 0表示小于等于，1表示大于
    return isInt64Mask_ ? dataTypeSize_ * DIGIT_TEN + 1 : dataTypeSize_ * DIGIT_TEN;
}

ge::graphStatus MaskedScatterTiling::GetWorkspaceSize()
{
    int64_t maskDataTypeSize = isInt64Mask_ ? static_cast<int64_t>(sizeof(int64_t)) :
                                              static_cast<int64_t>(sizeof(int32_t));
    workspaceSize_ = ASCENDC_TOOLS_WORKSPACE + usedCoreNum_ * maskDataTypeSize + xEleNums_ * maskDataTypeSize;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaskedScatterTiling::PostTiling()
{
    tilingData_.set_normalCoreData(normalCoreData_);
    tilingData_.set_tailCoreData(tailCoreData_);
    tilingData_.set_ubFactor(ubFactor_);
    tilingData_.set_blockFactor(blockFactor_);
    tilingData_.set_tailBlockFactor(tailBlockFactor_);
    tilingData_.set_tailUbFactor(tailUbFactor_);
    tilingData_.set_tailCoreTailUbFactor(tailCoreTailUbFactor_);
    tilingData_.set_updateEleNums(updateEleNums_);
    tilingData_.set_bufferSize(bufferSize_);
    tilingData_.set_prefixSumUbSize(prefixSumUbSize_);
    auto workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_IF(workspaces == nullptr, OP_LOGE(context_, "MaskedScatter: workspace size output slot is missing."),
                return ge::GRAPH_FAILED);
    workspaces[0] = workspaceSize_;
    context_->SetBlockDim(usedCoreNum_);
    context_->SetScheduleMode(1);
    const auto status = context_->SetDynUBufSize(ubSize_);
    if (status != ge::GRAPH_SUCCESS) {
        OP_LOGE(context_, "MaskedScatter: SetDynUBufSize(%ld bytes) failed with status %u.", ubSize_, status);
        return status;
    }
    auto* raw = context_->GetRawTilingData();
    OP_CHECK_IF(raw == nullptr, OP_LOGE(context_, "MaskedScatter: raw tiling data buffer is missing."),
                return ge::GRAPH_FAILED);
    if (raw->GetCapacity() < tilingData_.GetDataSize()) {
        OP_LOGE(context_, "MaskedScatter: tiling data requires %zu bytes, but the buffer holds %zu bytes.",
                tilingData_.GetDataSize(), raw->GetCapacity());
        return ge::GRAPH_FAILED;
    }
    tilingData_.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(tilingData_.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

void MaskedScatterTiling::DumpTilingInfo()
{
    std::ostringstream info;
    info << "usedCoreNum: " << usedCoreNum_;
    info << ", normalCoreData: " << normalCoreData_;
    info << ", tailCoreData: " << tailCoreData_;
    info << ", ubFactor: " << ubFactor_;
    info << ", blockFactor: " << blockFactor_;
    info << ", tailBlockFactor: " << tailBlockFactor_;
    info << ", tailUbFactor:" << tailUbFactor_;
    info << ", tailCoreTailUbFactor: " << tailCoreTailUbFactor_;
    info << ", updateEleNums: " << updateEleNums_;
    info << ", bufferSize: " << bufferSize_;
    info << ", prefixSumUbSize: " << prefixSumUbSize_;
    info << ", tilingKey: " << GetTilingKey();
    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

static ge::graphStatus Tiling4MaskedScatter(gert::TilingContext* context)
{
    MaskedScatterTiling tiling(context);
    return tiling.DoTiling();
}

static ge::graphStatus TilingPrepare4MaskedScatter([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MaskedScatter)
    .Tiling(Tiling4MaskedScatter)
    .TilingParse<MaskedScatterCompileInfo>(TilingPrepare4MaskedScatter);
} // namespace optiling
