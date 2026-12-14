/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "repeat_interleave_tiling_nc_simt.h"
#include "op_host/tiling_templates_registry.h"
#include "log/log.h"

#include <algorithm>
#include <limits>
#include <vector>

namespace optiling {
namespace {
constexpr int64_t INT32_MAX_BOUND = 2147483647;
constexpr int64_t INT64_MAX_BOUND = std::numeric_limits<int64_t>::max();
constexpr int64_t ALIGN_32 = 32;
constexpr int64_t SIMT_DCACHE_SIZE = 128 * 1024;
constexpr int64_t CUMSUMUB_REPEATS_THRESHOLD = 8192;
constexpr int64_t CUMSUMUB_UB_RESERVED = 512;
constexpr int64_t SIMT_UB_PARAM_BUF_NUM = 4;
} // namespace

bool RepeatInterleaveTilingKernelSimt::IsCapable()
{
    return isView_ && rank_ >= 1 && rank_ <= REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM;
}

uint64_t RepeatInterleaveTilingKernelSimt::GetTilingKey() const
{
    if (isRepeatScalar_ != 0 || prefixInUb_ != 0) {
        return static_cast<uint64_t>(useInt64_ ? REPEAT_INTERLEAVE_SIMT_TILING_KEY_UB_INT64 :
                                                 REPEAT_INTERLEAVE_SIMT_TILING_KEY_UB);
    }
    return static_cast<uint64_t>(useInt64_ ? REPEAT_INTERLEAVE_SIMT_TILING_KEY_INT64 :
                                             REPEAT_INTERLEAVE_SIMT_TILING_KEY);
}

ge::graphStatus RepeatInterleaveTilingKernelSimt::GetWorkspaceSize()
{
    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);

    int64_t repeatAxisDim = repeatAxisSize_;
    int64_t userSize = 0;
    srcRowTabOffset_ = 0;
    if (isRepeatScalar_ == 0) {
        int64_t idxBytes = useInt64_ ? sizeof(int64_t) : sizeof(int32_t);
        int64_t prefixSize = 0;
        int64_t coreSumSize = 0;
        if (prefixInUb_ == 0) {
            prefixSize = repeatAxisDim * idxBytes;
            coreSumSize = cumSumCoreNum_ * idxBytes;
        }
        int64_t srcRowTabSize = totalRepeatSum_ * idxBytes;
        srcRowTabOffset_ = prefixSize + coreSumSize;
        userSize = prefixSize + coreSumSize + srcRowTabSize;
    }

    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = ascendcPlatform.GetLibApiWorkSpaceSize() + static_cast<uint64_t>(userSize);
    return ge::GRAPH_SUCCESS;
}

void RepeatInterleaveTilingKernelSimt::DumpTilingInfo() { DumpSimtTilingInfo(); }

void RepeatInterleaveTilingKernelSimt::CalcOutStrides()
{
    int64_t outDims[REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM] = {0};
    for (int64_t k = 0; k < rank_; k++) {
        outDims[k] = (k == axis_) ? yShape_.GetDim(axis_) : inputShape_.GetDim(k);
    }
    outStrides_[rank_ - 1] = 1;
    for (int64_t k = rank_ - 2; k >= 0; k--) {
        outStrides_[k] = outStrides_[k + 1] * outDims[k + 1];
    }
}

void RepeatInterleaveTilingKernelSimt::CalcUseInt64()
{
    int64_t xSpan = 1;
    for (int64_t k = 0; k < rank_; k++) {
        xSpan += (inputShape_.GetDim(k) - 1) * xStrides_[k];
    }
    useInt64_ = (totalOutSize_ > INT32_MAX_BOUND) || (xSpan > INT32_MAX_BOUND) ||
                (inputShape_.GetDim(axis_) > INT32_MAX_BOUND) || (isRepeatScalar_ == 0 && repeatDtype_ == ge::DT_INT64);
}

void RepeatInterleaveTilingKernelSimt::UseOriginalView()
{
    simtRank_ = rank_;
    simtAxis_ = axis_;
    for (int64_t i = 0; i < REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM; ++i) {
        simtXStrides_[i] = xStrides_[i];
        simtOutStrides_[i] = outStrides_[i];
    }
}

bool RepeatInterleaveTilingKernelSimt::BuildMergedView()
{
    if (totalOutSize_ <= 0 || rank_ < 1 || rank_ > REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM) {
        return false;
    }

    struct DimEntry {
        int64_t dim;
        int64_t stride;
    };
    std::vector<DimEntry> leading;
    std::vector<DimEntry> trailing;
    for (int64_t i = 0; i < rank_; ++i) {
        if (i != axis_ && inputShape_.GetDim(i) == 1) {
            continue;
        }
        DimEntry entry{inputShape_.GetDim(i), xStrides_[i]};
        if (i < axis_) {
            leading.push_back(entry);
        } else if (i > axis_) {
            trailing.push_back(entry);
        }
    }

    auto mergeAdjacent = [](std::vector<DimEntry>& dims) {
        std::vector<DimEntry> merged;
        for (const auto& entry : dims) {
            if (!merged.empty()) {
                auto& prev = merged.back();
                if (prev.stride > 0 && entry.stride > 0 && entry.dim > 0 &&
                    entry.stride <= INT64_MAX_BOUND / entry.dim && prev.stride == entry.stride * entry.dim) {
                    prev.dim *= entry.dim;
                    prev.stride = entry.stride;
                    continue;
                }
            }
            merged.push_back(entry);
        }
        dims.swap(merged);
    };
    mergeAdjacent(leading);
    mergeAdjacent(trailing);

    std::vector<DimEntry> entries;
    entries.reserve(leading.size() + 1 + trailing.size());
    entries.insert(entries.end(), leading.begin(), leading.end());
    const int64_t axisIdx = static_cast<int64_t>(entries.size());
    entries.push_back({repeatAxisSize_, xStrides_[axis_]});
    entries.insert(entries.end(), trailing.begin(), trailing.end());
    if (entries.size() > REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM) {
        return false;
    }

    int64_t outProduct = 1;
    for (size_t i = 0; i < entries.size(); ++i) {
        const int64_t outDim = (static_cast<int64_t>(i) == axisIdx) ? totalRepeatSum_ : entries[i].dim;
        if (outDim <= 0 || outProduct > INT64_MAX_BOUND / outDim) {
            return false;
        }
        outProduct *= outDim;
    }
    if (outProduct != totalOutSize_) {
        return false;
    }

    simtRank_ = static_cast<int64_t>(entries.size());
    simtAxis_ = axisIdx;
    simtOutStrides_[simtRank_ - 1] = 1;
    for (int64_t i = simtRank_ - 2; i >= 0; --i) {
        const int64_t outDim = (i + 1 == axisIdx) ? totalRepeatSum_ : entries[i + 1].dim;
        simtOutStrides_[i] = simtOutStrides_[i + 1] * outDim;
    }
    for (int64_t i = 0; i < simtRank_; ++i) {
        simtXStrides_[i] = entries[i].stride;
    }
    return true;
}

ge::graphStatus RepeatInterleaveTilingKernelSimt::DoOpTiling()
{
    OP_CHECK_IF(rank_ < 1 || rank_ > REPEAT_INTERLEAVE_SIMT_MAX_DIM_NUM,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "x", std::to_string(rank_).c_str(),
                                                         "simt path only supports rank in [1, 4]"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(ubSize_ <= SIMT_DCACHE_SIZE,
                OP_LOGE(context_, "Platform UB capacity %ld bytes must exceed the SIMT cache reservation of %ld bytes.",
                        ubSize_, static_cast<int64_t>(SIMT_DCACHE_SIZE)),
                return ge::GRAPH_FAILED);
    ubSize_ -= SIMT_DCACHE_SIZE;

    isRepeatScalar_ = (repeatShape_.GetDimNum() == 0 || repeatShape_.GetShapeSize() <= 1) ? 1 : 0;
    repeatAxisSize_ = inputShape_.GetDim(axis_);
    totalRepeatSum_ = yShape_.GetDim(axis_);
    repeatsCount_ = (isRepeatScalar_ != 0) ? totalRepeatSum_ / repeatAxisSize_ : -1;

    CalcOutStrides();
    totalOutSize_ = 1;
    for (int64_t k = 0; k < rank_; k++) {
        totalOutSize_ *= yShape_.GetDim(k);
    }
    if (totalOutSize_ <= 0) {
        usedCoreNum_ = 1;
        formerCoreOutNum_ = 0;
        tailCoreOutNum_ = 0;
    } else {
        formerCoreOutNum_ = Ops::Base::CeilDiv(totalOutSize_, totalCoreNum_);
        usedCoreNum_ = Ops::Base::CeilDiv(totalOutSize_, formerCoreOutNum_);
        tailCoreOutNum_ = totalOutSize_ - formerCoreOutNum_ * (usedCoreNum_ - 1);
    }
    CalcUseInt64();
    if (isRepeatScalar_ == 0) {
        isCumSumCast_ = (repeatDtype_ == ge::DT_INT32 && useInt64_);
        CumSumTiling();
    }

    prefixInUb_ = 0;
    maxPrefixByUb_ = 0;
    maxPrefixInUb_ = 0;
    if (isRepeatScalar_ == 0) {
        int64_t uBytes = static_cast<int64_t>(ge::GetSizeByDataType(repeatDtype_));
        int64_t vBytes = useInt64_ ? static_cast<int64_t>(sizeof(int64_t)) : static_cast<int64_t>(sizeof(int32_t));
        bool isCast = (repeatDtype_ == ge::DT_INT32 && useInt64_);
        int64_t perElemBytes = uBytes + vBytes + (isCast ? vBytes : 0);
        int64_t dataBufCnt = isCast ? 3 : 2;
        int64_t fixedUb = dataBufCnt * (ALIGN_32 + ALIGN_32 - 1) + SIMT_UB_PARAM_BUF_NUM * ALIGN_32;
        int64_t availUb = ubSize_ - fixedUb - CUMSUMUB_UB_RESERVED;
        maxPrefixByUb_ = (availUb > 0 && perElemBytes > 0) ? availUb / perElemBytes : 0;
        int64_t maxPrefixByPerf = uBytes > 0 ? (CUMSUMUB_REPEATS_THRESHOLD - 1) / uBytes : 0;
        maxPrefixInUb_ = std::min(maxPrefixByUb_, maxPrefixByPerf);
        prefixInUb_ = (repeatAxisSize_ <= maxPrefixInUb_) ? 1 : 0;
    }
    if (!BuildMergedView()) {
        UseOriginalView();
    }
    mergedDim_[0] = 0;
    mergedDim_[1] = repeatAxisSize_;
    mergedDim_[REPEAT_INTERLEAVE_MERGED_DIM_LENGTH - 1] = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RepeatInterleaveTilingKernelSimt::PostTiling()
{
    int64_t blockDim = usedCoreNum_;
    if (isRepeatScalar_ == 0 && prefixInUb_ == 0 && cumSumCoreNum_ > blockDim) {
        blockDim = cumSumCoreNum_;
    }
    context_->SetBlockDim(blockDim);
    const bool needSyncAll = isRepeatScalar_ == 0 && (prefixInUb_ == 0 || totalOutSize_ > 0);
    context_->SetScheduleMode(needSyncAll ? SCHEDULE_MODE_BATCH : SCHEDULE_MODE_NORMAL);
    context_->SetLocalMemorySize(ubSize_);

    auto* rawTilingData = context_->GetRawTilingData();
    OP_CHECK_IF(rawTilingData == nullptr, OP_LOGE(context_, "RepeatInterleave: raw tiling data buffer is missing."),
                return ge::GRAPH_FAILED);
    RepeatInterleaveTilingKernelDataSimt tilingDataSimt;
    const size_t tilingDataSize = tilingDataSimt.GetDataSize();
    const size_t capacity = rawTilingData->GetCapacity();
    OP_CHECK_IF(tilingDataSize > capacity,
                OP_LOGE(context_->GetNodeName(), "Tiling data requires %zu bytes, but the buffer holds %zu bytes.",
                        tilingDataSize, capacity),
                return ge::GRAPH_FAILED);
    tilingDataSimt.set_cumSumCoreNum(cumSumCoreNum_);
    tilingDataSimt.set_cumSumNormalCoreRepeatsCount(cumSumNormalCoreRepeatsCount_);
    tilingDataSimt.set_cumSumNormalCoreLoops(cumSumNormalCoreLoops_);
    tilingDataSimt.set_cumSumTailCoreLoops(cumSumTailCoreLoops_);
    tilingDataSimt.set_cumSumNormalUbFactors(cumSumNormalUbFactors_);
    tilingDataSimt.set_cumSumNormalCoreTailUbFactors(cumSumNormalCoreTailUbFactors_);
    tilingDataSimt.set_cumSumTailCoreTailUbFactors(cumSumTailCoreTailUbFactors_);
    tilingDataSimt.set_mergedDims(mergedDim_);
    tilingDataSimt.set_usedCoreNum(usedCoreNum_);
    tilingDataSimt.set_rank(simtRank_);
    tilingDataSimt.set_axis(simtAxis_);
    tilingDataSimt.set_repeatAxisSize(repeatAxisSize_);
    tilingDataSimt.set_totalRepeatSum(totalRepeatSum_);
    tilingDataSimt.set_totalOutSize(totalOutSize_);
    tilingDataSimt.set_isRepeatScalar(isRepeatScalar_);
    tilingDataSimt.set_srcRowTabOffset(srcRowTabOffset_);
    tilingDataSimt.set_outStrides(simtOutStrides_);
    tilingDataSimt.set_xStrides(simtXStrides_);
    tilingDataSimt.SaveToBuffer(rawTilingData->GetData(), capacity);
    rawTilingData->SetDataSize(tilingDataSize);
    return ge::GRAPH_SUCCESS;
}

void RepeatInterleaveTilingKernelSimt::DumpSimtTilingInfo()
{
    std::ostringstream info;
    info << "simt tiling: usedCoreNum: " << usedCoreNum_;
    info << ", formerCoreOutNum: " << formerCoreOutNum_;
    info << ", tailCoreOutNum: " << tailCoreOutNum_;
    info << ", origRank: " << rank_;
    info << ", origAxis: " << axis_;
    info << ", rank: " << simtRank_;
    info << ", axis: " << simtAxis_;
    info << ", repeatAxisSize: " << repeatAxisSize_;
    info << ", broadcast: " << (repeatAxisSize_ == 1 ? 1 : 0);
    info << ", totalRepeatSum: " << totalRepeatSum_;
    info << ", totalOutSize: " << totalOutSize_;
    info << ", isRepeatScalar: " << isRepeatScalar_;
    info << ", repeatsCount: " << repeatsCount_;
    info << ", prefixInUb: " << prefixInUb_;
    info << ", maxPrefixByUb: " << maxPrefixByUb_;
    info << ", maxPrefixInUb: " << maxPrefixInUb_;
    info << ", cumSumCoreNum: " << cumSumCoreNum_;
    info << ", srcRowTabOffset: " << srcRowTabOffset_;
    info << ", outStrides: [" << simtOutStrides_[0] << " " << simtOutStrides_[1] << " " << simtOutStrides_[2] << " "
         << simtOutStrides_[3] << "]";
    info << ", xStrides: [" << simtXStrides_[0] << " " << simtXStrides_[1] << " " << simtXStrides_[2] << " "
         << simtXStrides_[3] << "]";
    info << ", origOutStrides: [" << outStrides_[0] << " " << outStrides_[1] << " " << outStrides_[2] << " "
         << outStrides_[3] << "]";
    info << ", origXStrides: [" << xStrides_[0] << " " << xStrides_[1] << " " << xStrides_[2] << " " << xStrides_[3]
         << "]";
    info << ", indexWidth: " << (useInt64_ ? 64 : 32);
    info << ", tilingKey: " << GetTilingKey();
    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
    return;
}

REGISTER_TILING_TEMPLATE("RepeatInterleave", RepeatInterleaveTilingKernelSimt, 1);
} // namespace optiling
