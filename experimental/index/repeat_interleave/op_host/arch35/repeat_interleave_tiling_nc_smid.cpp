/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "repeat_interleave_tiling_nc_smid.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "op_host/tiling_templates_registry.h"
#include "op_host/tiling_util.h"

#include <limits>

namespace optiling {
static constexpr int64_t UB_ALIGN = 32;
static constexpr int64_t CACHELINE_SIZE = 128;
static constexpr int64_t UB_RESERVED_BYTES = 2 * 1024;
static constexpr int64_t REPEAT_CHUNK_BYTES = 16 * 1024;
static constexpr int64_t MIN_TILE_BYTES = 256;
static constexpr int64_t CUMSUMINUB_REPEATS_BYTES = 8192;
static constexpr int64_t STRIDE_LIMIT = (1LL << 40);

bool RepeatInterleaveTilingKernelNc::IsCapable()
{
    if (!Ops::NN::OpTiling::IsRegbaseSocVersion(context_)) {
        return false;
    }
    if (!isView_) {
        return false;
    }
    if (rank_ < 1 || rank_ > MAX_DIM_NUM) {
        return false;
    }
    int64_t prevStride = 0;
    bool hasPrev = false;
    for (int64_t i = 0; i < rank_; ++i) {
        if (xStrides_[i] <= 0 || xStrides_[i] >= STRIDE_LIMIT) {
            return false;
        }
        if (inputShape_.GetDim(i) == 1) {
            continue;
        }
        if (hasPrev && (prevStride < inputShape_.GetDim(i) * xStrides_[i] || prevStride % xStrides_[i] != 0)) {
            return false;
        }
        prevStride = xStrides_[i];
        hasPrev = true;
    }
    bool hasValidInner = false;
    for (int64_t i = axis_ + 1; i < rank_; ++i) {
        if (inputShape_.GetDim(i) > 1) {
            hasValidInner = true;
            break;
        }
    }
    if (!hasValidInner) {
        return false;
    }
    return true;
}

void RepeatInterleaveTilingKernelNc::ComputeRowDims()
{
    outerCount_ = 1;
    outerDimNum_ = 0;
    for (int64_t i = 0; i < axis_; ++i) {
        outerCount_ *= inputShape_.GetDim(i);
        if (inputShape_.GetDim(i) > 1) {
            outerDimSize_[outerDimNum_] = inputShape_.GetDim(i);
            outerDimStride_[outerDimNum_] = xStrides_[i];
            outerDimNum_++;
        }
    }
    axisLen_ = inputShape_.GetDim(axis_);
    axisStride_ = xStrides_[axis_];
    rowElemCount_ = 1;
    tailDimNum_ = 0;
    for (int64_t i = axis_ + 1; i < rank_; ++i) {
        rowElemCount_ *= inputShape_.GetDim(i);
        if (inputShape_.GetDim(i) > 1) {
            tailDimSize_[tailDimNum_] = inputShape_.GetDim(i);
            tailDimStride_[tailDimNum_] = xStrides_[i];
            tailDimNum_++;
        }
    }
    rowCount_ = outerCount_ * axisLen_;
    totalOutAxis_ = yShape_.GetDim(axis_);
    repeatScalarValue_ = -1;
    if (repeatShape_.GetDimNum() == 0 || repeatShape_.GetDim(0) == 1) {
        repeatScalarValue_ = totalOutAxis_ / axisLen_;
    }
    const int64_t repeatBytes = axisLen_ * repeatElemBytes_;
    if (repeatScalarValue_ > -1) {
        prefixMode_ = REPEAT_INTERLEAVE_SMID_TILING_KEY;
    } else if (repeatBytes < PREFIX_SCAN_REPEATS_BYTES) {
        prefixMode_ = REPEAT_INTERLEAVE_SMID_TILING_KEY_CUMSUMINUB;
    } else if (repeatBytes < CUMSUMINUB_REPEATS_BYTES) {
        prefixMode_ = REPEAT_INTERLEAVE_SMID_TILING_KEY_PREFIX_UB;
    } else {
        prefixMode_ = REPEAT_INTERLEAVE_SMID_TILING_KEY;
    }
}

void RepeatInterleaveTilingKernelNc::ComputeRowGroup()
{
    rowGroupNum_ = std::min(rowCount_, totalCoreNum_);
    rowsPerCore_ = Ops::Base::CeilDiv(rowCount_, rowGroupNum_);
    rowGroupNum_ = Ops::Base::CeilDiv(rowCount_, rowsPerCore_);
    tailCoreRows_ = rowCount_ - rowsPerCore_ * (rowGroupNum_ - 1);
}

int64_t RepeatInterleaveTilingKernelNc::GetMaxInputElement()
{
    if (repeatScalarValue_ > -1) {
        repeatCapacity_ = UB_ALIGN;
    } else {
        int64_t repeatChunkElems = REPEAT_CHUNK_BYTES / repeatElemBytes_;
        repeatCapacity_ = std::min(axisLen_, repeatChunkElems);
        repeatCapacity_ = Ops::Base::CeilDiv(repeatCapacity_, UB_ALIGN) * UB_ALIGN;
    }
    int64_t repeatBytes = repeatCapacity_ * repeatElemBytes_;
    int64_t scanBytes = 0;
    if (prefixMode_ == REPEAT_INTERLEAVE_SMID_TILING_KEY_PREFIX_UB) {
        const int64_t vfLen = static_cast<int64_t>(Ops::Base::GetVRegSize(context_)) / sizeof(int32_t);
        const int64_t paddedLanes = Ops::Base::CeilDiv(axisLen_, vfLen) * vfLen;
        repeatCapacity_ = std::max(repeatCapacity_, paddedLanes);
        repeatBytes = repeatCapacity_ * repeatElemBytes_;
        scanBytes = paddedLanes * static_cast<int64_t>(sizeof(int64_t)) + UB_ALIGN;
        if (repeatElemBytes_ != sizeof(int64_t)) {
            scanBytes *= 2;
        }
    }
    return (ubSize_ - UB_RESERVED_BYTES - repeatBytes - scanBytes) / (2 * elemBytes_) / UB_ALIGN * UB_ALIGN;
}

void RepeatInterleaveTilingKernelNc::ComputeNddmaPlan(int64_t targetTileSize)
{
    maxUbElems_ = GetMaxInputElement();
    int64_t suffixProd[SMID_MAX_TAIL_DIM_NUM] = {0, 0, 0};
    suffixProd[tailDimNum_ - 1] = tailDimSize_[tailDimNum_ - 1];
    for (int64_t i = tailDimNum_ - 2; i >= 0; --i) {
        suffixProd[i] = suffixProd[i + 1] * tailDimSize_[i];
    }

    int64_t alignCap = std::min(maxUbElems_, targetTileSize);
    if (suffixProd[tailDimNum_ - 1] > alignCap) {
        alignUnitSize_ = 1;
        dmaLevel_ = 1;
    } else {
        alignUnitSize_ = suffixProd[tailDimNum_ - 1];
        int64_t coveredTailDimNum = 1;
        for (int64_t i = tailDimNum_ - 2; i >= 0; --i) {
            if (suffixProd[i] <= alignCap) {
                alignUnitSize_ = suffixProd[i];
                coveredTailDimNum = tailDimNum_ - i;
            }
        }
        dmaLevel_ = std::min(coveredTailDimNum + 1, tailDimNum_);
    }
    copyBlockSize_ = (maxUbElems_ / alignUnitSize_) * alignUnitSize_;
    if (copyBlockSize_ > rowElemCount_) {
        copyBlockSize_ = rowElemCount_;
    }
}

int64_t RepeatInterleaveTilingKernelNc::ComputeDesiredColTile()
{
    int64_t minTileElems = MIN_TILE_BYTES / elemBytes_;
    int64_t maxColTileNum = std::max<int64_t>(1, rowElemCount_ / minTileElems);
    int64_t availableCoreNum = std::max<int64_t>(1, totalCoreNum_ / rowGroupNum_);
    desiredColTileNum_ = std::min(availableCoreNum, maxColTileNum);
    return Ops::Base::CeilDiv(rowElemCount_, desiredColTileNum_);
}

void RepeatInterleaveTilingKernelNc::FinalizeColTile(int64_t targetTileSize)
{
    colTileElemCount_ = Ops::Base::CeilDiv(targetTileSize, alignUnitSize_) * alignUnitSize_;
    if (colTileElemCount_ > rowElemCount_) {
        colTileElemCount_ = rowElemCount_;
    }
    colTileNum_ = Ops::Base::CeilDiv(rowElemCount_, colTileElemCount_);
    usedCoreNum_ = rowGroupNum_ * colTileNum_;
}

ge::graphStatus RepeatInterleaveTilingKernelNc::DoOpTiling()
{
    elemBytes_ = static_cast<int64_t>(ge::GetSizeByDataType(inputDtype_));
    repeatElemBytes_ = static_cast<int64_t>(ge::GetSizeByDataType(repeatDtype_));
    ComputeRowDims();
    ComputeRowGroup();
    if (repeatScalarValue_ == -1 && prefixMode_ == REPEAT_INTERLEAVE_SMID_TILING_KEY) {
        CumSumTiling();
    }
    int64_t targetTileSize = ComputeDesiredColTile();
    ComputeNddmaPlan(targetTileSize);
    FinalizeColTile(targetTileSize);
    xInCapacity_ = std::min(Ops::Base::CeilDiv(copyBlockSize_, UB_ALIGN) * UB_ALIGN, maxUbElems_);
    return ge::GRAPH_SUCCESS;
}

uint64_t RepeatInterleaveTilingKernelNc::GetTilingKey() const { return static_cast<uint64_t>(prefixMode_); }

void RepeatInterleaveTilingKernelNc::SaveTilingData()
{
    tilingData_.set_axisLen(axisLen_);
    tilingData_.set_axisStride(axisStride_);
    tilingData_.set_outerDimNum(outerDimNum_);
    tilingData_.set_outerDimSize(outerDimSize_);
    tilingData_.set_outerDimStride(outerDimStride_);
    tilingData_.set_totalOutAxis(totalOutAxis_);
    tilingData_.set_tailDimNum(tailDimNum_);
    tilingData_.set_tailDimSize(tailDimSize_);
    tilingData_.set_tailDimStride(tailDimStride_);
    tilingData_.set_dmaLevel(dmaLevel_);
    tilingData_.set_alignUnitSize(alignUnitSize_);
    tilingData_.set_copyBlockSize(copyBlockSize_);
    tilingData_.set_repeatCapacity(repeatCapacity_);
    tilingData_.set_usedCoreNum(usedCoreNum_);
    tilingData_.set_rowsPerCore(rowsPerCore_);
    tilingData_.set_colTileElemCount(colTileElemCount_);
    tilingData_.set_repeatScalarValue(repeatScalarValue_);
    tilingData_.set_cumSumCoreNum(cumSumCoreNum_);
    tilingData_.set_cumSumNormalCoreRepeatsCount(cumSumNormalCoreRepeatsCount_);
    tilingData_.set_cumSumNormalCoreLoops(cumSumNormalCoreLoops_);
    tilingData_.set_cumSumTailCoreLoops(cumSumTailCoreLoops_);
    tilingData_.set_cumSumNormalUbFactors(cumSumNormalUbFactors_);
    tilingData_.set_cumSumNormalCoreTailUbFactors(cumSumNormalCoreTailUbFactors_);
    tilingData_.set_cumSumTailCoreTailUbFactors(cumSumTailCoreTailUbFactors_);
    int64_t mergedDims[REPEAT_INTERLEAVE_MERGED_DIM_LENGTH] = {0, axisLen_, 0};
    tilingData_.set_mergedDims(mergedDims);
}

ge::graphStatus RepeatInterleaveTilingKernelNc::PostTiling()
{
    SaveTilingData();
    context_->SetBlockDim(static_cast<uint32_t>(usedCoreNum_));
    const bool needSyncAll = repeatScalarValue_ == -1 && prefixMode_ == REPEAT_INTERLEAVE_SMID_TILING_KEY;
    context_->SetScheduleMode(needSyncAll ? SCHEDULE_MODE_BATCH : SCHEDULE_MODE_NORMAL);
    context_->SetLocalMemorySize(static_cast<uint32_t>(ubSize_));
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RepeatInterleaveTilingKernelNc::GetWorkspaceSize()
{
    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    size_t sysWorkspace = ascendcPlatform.GetLibApiWorkSpaceSize();
    if (repeatScalarValue_ == -1 && prefixMode_ == REPEAT_INTERLEAVE_SMID_TILING_KEY) {
        OP_CHECK_IF(axisLen_ < 0 || cumSumCoreNum_ < 0,
                    OP_LOGE(context_, "RepeatInterleave: invalid prefix workspace dimensions."),
                    return ge::GRAPH_FAILED);
        const uint64_t prefixElements = static_cast<uint64_t>(axisLen_);
        const uint64_t coreElements = static_cast<uint64_t>(cumSumCoreNum_);
        constexpr uint64_t maxSize = std::numeric_limits<size_t>::max();
        OP_CHECK_IF(prefixElements > maxSize - coreElements,
                    OP_LOGE(context_, "RepeatInterleave: prefix workspace element count overflow."),
                    return ge::GRAPH_FAILED);
        const uint64_t elementCount = prefixElements + coreElements;
        OP_CHECK_IF(elementCount > (maxSize - sysWorkspace) / sizeof(int64_t),
                    OP_LOGE(context_, "RepeatInterleave: prefix workspace byte count overflow."),
                    return ge::GRAPH_FAILED);
        sysWorkspace += static_cast<size_t>(elementCount) * sizeof(int64_t);
    } else {
        sysWorkspace += static_cast<size_t>(totalCoreNum_) * CACHELINE_SIZE;
    }
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = sysWorkspace;
    return ge::GRAPH_SUCCESS;
}

void RepeatInterleaveTilingKernelNc::DumpTilingInfo()
{
    std::ostringstream info;
    info << "nc: axis=" << axis_ << ", outerCount=" << outerCount_ << ", outerDimNum=" << outerDimNum_
         << ", axisLen=" << axisLen_ << ", axisStride=" << axisStride_ << ", rowCount=" << rowCount_
         << ", rowElemCount=" << rowElemCount_ << ", tailDimNum=" << tailDimNum_ << ", dmaLevel=" << dmaLevel_
         << ", alignUnitSize=" << alignUnitSize_ << ", copyBlockSize=" << copyBlockSize_
         << ", maxUbElems=" << maxUbElems_ << ", xInCapacity=" << xInCapacity_ << ", repeatCapacity=" << repeatCapacity_
         << ", rowGroupNum=" << rowGroupNum_ << ", desiredColTileNum=" << desiredColTileNum_
         << ", usedCoreNum=" << usedCoreNum_ << ", rowsPerCore=" << rowsPerCore_ << ", colTileNum=" << colTileNum_
         << ", colTileElemCount=" << colTileElemCount_ << ", repeatScalarValue=" << repeatScalarValue_
         << ", totalOutAxis=" << totalOutAxis_;
    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

REGISTER_TILING_TEMPLATE("RepeatInterleave", RepeatInterleaveTilingKernelNc, 0);
} // namespace optiling
