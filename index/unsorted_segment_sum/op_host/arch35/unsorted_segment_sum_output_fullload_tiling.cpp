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
 * \file unsorted_segment_sum_output_fullload_tiling.cpp
 * \brief unsorted_segment_sum_output_fullload_tiling
 */
#include "unsorted_segment_sum_output_fullload_tiling.h"
#include "util/platform_util.h"
#include "util/math_util.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"

namespace optiling {
using namespace UnsortedSegmentSum;
static constexpr uint32_t ROW_NUM = 16;
static constexpr uint32_t MAX_LAST_DIM_RANG = 1024;
static constexpr uint64_t DCACHE_SIZE = static_cast<uint64_t>(32 * 1024);
static constexpr uint64_t BUFFER_ADD_NUM = 2;
static constexpr uint64_t UB_MIN_FACTOR = 2048;
static constexpr uint32_t SIMD_RESERVED_SIZE = 8192;
static constexpr uint64_t ARCH92_MIN_ROWS_PER_CORE = 128;
static constexpr uint64_t ARCH92_SORT_MIN_SEGMENTS = 32;
static constexpr uint64_t ARCH92_SORT_MIN_ROWS = 32768;
static constexpr uint64_t SORT_MIN_RATIO = 5;
static constexpr uint64_t SORT_MAX_ROW_BYTES_EXCLUSIVE = 128;

bool UnsortedSegmentSumOutFlTiling::UseArch92Tuning()
{
    return dataType_ == ge::DT_FLOAT && idType_ == ge::DT_INT32 && IsArch92Platform() &&
           context_->GetDeterministic() == 0;
}

bool UnsortedSegmentSumOutFlTiling::IsCapable()
{
    // OutputFullLoad has higher priority than SortSimt. Measurements on 960 show that when the input is
    // sufficiently large, has enough segments, and has a narrow row, SortSimt's reduction benefit amortizes
    // its sorting cost. Let this template yield so that the later SortSimt template can be considered.
    // These thresholds are empirically derived for 960, not OutputFullLoad capability requirements.
    // UseArch92Tuning keeps the behavior unchanged on older architectures, other dtype combinations, and
    // deterministic mode. Empty inputs retain the existing OutputFullLoad handling.
    if (dataShapeSize_ != 0 && inputOuterDim_ >= ARCH92_SORT_MIN_ROWS && outputOuterDim_ >= ARCH92_SORT_MIN_SEGMENTS &&
        ratio_ >= SORT_MIN_RATIO && innerDim_ * valueTypeBytes_ < SORT_MAX_ROW_BYTES_EXCLUSIVE && UseArch92Tuning()) {
        return false;
    }
    if ((isSupportDtype() && isSupportSize()) || dataShapeSize_ == 0UL) {
        return true;
    }
    return false;
}

bool UnsortedSegmentSumOutFlTiling::isSupportDtype()
{
    if (dataType_ != ge::DT_INT64 && dataType_ != ge::DT_UINT64 && dataType_ != ge::DT_UINT32) {
        return true;
    }
    return false;
}

bool UnsortedSegmentSumOutFlTiling::isSupportSize()
{
    uint32_t lastDimRange = MAX_LAST_DIM_RANG / ROW_NUM;
    uint64_t outSize = outputOuterDim_ * innerDim_;
    uint64_t xBufferSize = ROW_NUM * innerDim_ * valueTypeBytes_ + ubBlockSize_;
    uint64_t indexBufferSize = ROW_NUM * idTypeBytes_ + ubBlockSize_;
    uint64_t tmpBufferSize = Ops::Base::CeilAlign(outSize * valueTypeBytes_, ubBlockSize_) * ROW_NUM;
    uint64_t needUb = xBufferSize * BUFFER_ADD_NUM + indexBufferSize * BUFFER_ADD_NUM + tmpBufferSize;
    ubSize_ = ubSize_ - DCACHE_SIZE - SIMD_RESERVED_SIZE;
    return needUb < ubSize_ && innerDimAlign_ <= lastDimRange;
}

ge::graphStatus UnsortedSegmentSumOutFlTiling::DoOpTiling()
{
    UbAddBranch();
    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus UnsortedSegmentSumOutFlTiling::UbAddBranch()
{
    if (dataShapeSize_ == 0UL) {
        uint64_t outSize = outputOuterDim_ * innerDim_;
        uint64_t normBlockData = Ops::Base::CeilDiv(outSize, totalCoreNum_);
        normBlockData = std::max(normBlockData, UB_MIN_FACTOR / valueTypeBytes_);
        usedCoreNum_ = Ops::Base::CeilDiv(outSize, normBlockData);
        return ge::GRAPH_SUCCESS;
    }
    maxIndexNum_ = Ops::Base::CeilDiv(inputOuterDim_, totalCoreNum_);
    // maxIndexNum_ is the target number of input rows assigned to each core. OutputFullLoad has a fixed per-core
    // cost to clear, reduce, and write back the complete set of output replicas. On arch92, avoid launching many
    // cores for tiny row slices by using at least 128 rows per active core; usedCoreNum_ is recomputed below.
    if (maxIndexNum_ < ARCH92_MIN_ROWS_PER_CORE && UseArch92Tuning()) {
        maxIndexNum_ = std::min(inputOuterDim_, ARCH92_MIN_ROWS_PER_CORE);
    }
    if (1UL == maxIndexNum_) {
        usedCoreNum_ = std::min(inputOuterDim_, totalCoreNum_);
    } else {
        usedCoreNum_ = std::min(Ops::Base::CeilDiv(inputOuterDim_, maxIndexNum_), totalCoreNum_);
    }
    uint64_t oneRowinnerDimSize = innerDim_ * valueTypeBytes_;
    uint64_t outTailSize = Ops::Base::CeilAlign(outputOuterDim_ * innerDim_ * valueTypeBytes_, ubBlockSize_) * ROW_NUM;
    uint64_t remainUbSize = (ubSize_ - outTailSize) / BUFFER_ADD_NUM;
    // one ubBlockSize_ is left for input align
    rowNumUb_ = (remainUbSize - ubBlockSize_ - ubBlockSize_) / (oneRowinnerDimSize + idTypeBytes_);
    oneCoreUbLoopTimes_ = (maxIndexNum_ + rowNumUb_ - 1UL) / rowNumUb_;
    return ge::GRAPH_SUCCESS;
}

uint64_t UnsortedSegmentSumOutFlTiling::GetTilingKey() const
{
    uint64_t tilingKey = GET_TPL_TILING_KEY(USS_TEMPLATE_OUT_FL, USS_CAST_NONE);
    return tilingKey;
}

void UnsortedSegmentSumOutFlTiling::SetTilingData()
{
    auto tilingData = context_->GetTilingData<UnsortedSegmentSumOutFlTilingData>();
    tilingData->inputOuterDim = inputOuterDim_;
    tilingData->outputOuterDim = outputOuterDim_;
    tilingData->innerDim = innerDim_;
    tilingData->maxIndexNum = maxIndexNum_;
    tilingData->oneCoreUbLoopTimes = oneCoreUbLoopTimes_;
    tilingData->rowNumUb = rowNumUb_;
}

ge::graphStatus UnsortedSegmentSumOutFlTiling::PostTiling()
{
    context_->SetTilingKey(GetTilingKey());
    context_->SetBlockDim(usedCoreNum_);
    context_->SetScheduleMode(1);
    context_->SetLocalMemorySize(ubSize_);
    return ge::GRAPH_SUCCESS;
}

void UnsortedSegmentSumOutFlTiling::DumpTilingInfo()
{
    auto tilingData = context_->GetTilingData<UnsortedSegmentSumOutFlTilingData>();
    std::ostringstream info;
    info << "tilingKey: " << GetTilingKey();
    info << ", usedCoreNum: " << usedCoreNum_;
    info << ", inputOuterDim: " << tilingData->inputOuterDim;
    info << ", outputOuterDim: " << tilingData->outputOuterDim;
    info << ", innerDim: " << tilingData->innerDim;
    info << ", maxIndexNum: " << tilingData->maxIndexNum;
    info << ", oneCoreUbLoopTimes: " << tilingData->oneCoreUbLoopTimes;
    info << ", rowNumUb: " << tilingData->rowNumUb;
    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

REGISTER_TILING_TEMPLATE("UnsortedSegmentSum", UnsortedSegmentSumOutFlTiling, 10);
} // namespace optiling
