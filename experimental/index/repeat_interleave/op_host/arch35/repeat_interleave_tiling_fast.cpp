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
 * \file repeat_interleave_tiling_fast.cpp
 * \brief
 */

#include "repeat_interleave_tiling_fast.h"
#include <algorithm>
#include <limits>
#include "op_common/op_host/util/math_util.h"
#include "op_host/tiling_templates_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
// Match eligible scalar inputs before the view and split-repeat templates (priorities 0 to 2).
static constexpr int32_t FAST_TILING_PRIORITY = -1;
static constexpr int64_t ALIGN_COUNT = 32;
static constexpr int64_t INT32_MAX_LIM = 2147483647;
static constexpr int64_t FAST_ROWS = 701;
static constexpr int64_t FAST_STRIPS = 702;
static constexpr int64_t FAST_TILES = 703;
static constexpr int64_t FAST_LAST = 704;
static constexpr int64_t FAST_VECTOR_ROWS = 705;
static constexpr int64_t FAST_LAST_FOUR = 706;
static constexpr int64_t FAST_PAIR = 707;
static constexpr int64_t FAST_TRIPLE = 708;
static constexpr int64_t FAST_QUAD = 709;
static constexpr int64_t FAST_NARROW = 710;
static constexpr int64_t FAST_BROADCAST = 711;
static constexpr int64_t FAST_PAGE_FOUR = 712;
static constexpr int64_t FAST_PAGE_EIGHT = 713;
static constexpr int64_t FAST_PAGE_SIX = 714;
static constexpr int64_t FAST_HALF_QUAD = 715;
static constexpr int64_t FAST_KILO_QUAD = 716;
static constexpr int64_t FAST_STRIPS_FOUR = 717;
static constexpr int64_t FAST_TRANSPOSE = 718;
static constexpr int64_t FAST_LAST_VECTOR = 719;
static constexpr int64_t FAST_NARROW_PAGE = 720;
static constexpr int64_t FAST_PIPE_FOUR = 721;
static constexpr int64_t FAST_LAST_THREE = 722;
static constexpr int64_t FAST_PAIR_ROWS = 723;
static constexpr int64_t SMALL_TILE_BYTES = 4096;
static constexpr int64_t TILE_BYTES = 65536;
static constexpr int64_t MAX_DMA_LOOPS = 255;
static constexpr int64_t MAX_VECTOR_TILE_BYTES = 16384;
static constexpr int64_t MIN_STRIP_BYTES = 16384;
static constexpr int64_t VECTOR_BYTES = 256;

bool RepeatInterleaveTilingKernelFast::IsCapable()
{
    if ((repeatShape_.GetDimNum() != 0 && repeatShape_.GetDim(0) != 1) || isDefaultAxis_ || totalCoreNum_ <= 0 ||
        ubSize_ < 192 * 1024 || yShape_.GetDim(axis_) % inputShape_.GetDim(axis_) != 0) {
        return false;
    }
    auto platform = context_->GetPlatformInfo();
    return platform != nullptr && platform_ascendc::PlatformAscendC(platform).GetCurNpuArch() == NpuArch::DAV_3510;
}

bool RepeatInterleaveTilingKernelFast::IsDenseView() const
{
    const auto* stride = context_->GetInputStride(0);
    if (stride == nullptr || stride->GetDimNum() != inputShape_.GetDimNum()) {
        return false;
    }
    int64_t expected = 1;
    for (int64_t i = rank_ - 1; i >= 0; --i) {
        const int64_t dim = inputShape_.GetDim(i);
        if (dim > 1 && stride->GetStride(i) != expected) {
            return false;
        }
        expected *= dim;
    }
    return true;
}

ge::graphStatus RepeatInterleaveTilingKernelFast::DoOpTiling()
{
    MergDimForScalar();
    const int64_t rep = yShape_.GetDim(axis_) / inputShape_.GetDim(axis_);
    const int64_t bytes = ge::GetSizeByDataType(inputDtype_);
    const int64_t rows = mergedDim_[0];
    if (bytes <= 0 || rows <= 0 || mergedDim_[2] <= 0 || rep < 2 || rep > INT32_MAX_LIM ||
        mergedDim_[2] > std::numeric_limits<int64_t>::max() / bytes / rows / rep) {
        return ge::GRAPH_PARAM_INVALID;
    }
    const int64_t width = mergedDim_[2] * bytes;
    const int64_t tasks = TileFastRows(rows, width, rep);
    if (tasks == 0) {
        return ge::GRAPH_PARAM_INVALID;
    }
    if ((fastKey_ == FAST_ROWS || fastKey_ == FAST_STRIPS) && (rep > MAX_DMA_LOOPS || width > INT32_MAX_LIM)) {
        fastKey_ = FAST_TILES;
    }
    usedCoreNum_ = std::min(totalCoreNum_, tasks);
    repeatsCount_ = rep;
    fastWidth_ = width;
    return ge::GRAPH_SUCCESS;
}

int64_t RepeatInterleaveTilingKernelFast::TileVectors(int64_t inputBytes, int64_t rep, bool last)
{
    fastKey_ = last ? FAST_LAST : FAST_NARROW;
    const int64_t vectors = Ops::Base::CeilDiv(inputBytes, VECTOR_BYTES);
    // The four-copy VF processes 1024 input elements per full tile for both data types.
    const int64_t minTile = last && rep == 4 ? 1024 * ge::GetSizeByDataType(inputDtype_) : SMALL_TILE_BYTES;
    const int64_t target = Ops::Base::CeilDiv(vectors, totalCoreNum_) * VECTOR_BYTES;
    fastTile_ = std::clamp(target, minTile, MAX_VECTOR_TILE_BYTES);
    int64_t tasks = Ops::Base::CeilDiv(inputBytes, fastTile_);
    if (last && rep == 4 && inputBytes < minTile && inputBytes <= totalCoreNum_ * VECTOR_BYTES &&
        inputBytes % VECTOR_BYTES == 0) {
        fastKey_ = FAST_LAST_VECTOR;
        tasks = inputBytes / VECTOR_BYTES;
    } else if (last && rep == 3 && tasks <= totalCoreNum_) {
        fastKey_ = FAST_LAST_THREE;
    } else if (fastTile_ == minTile && tasks <= totalCoreNum_ && inputBytes % fastTile_ == 0) {
        if (last && rep == 4) {
            fastKey_ = FAST_LAST_FOUR;
        } else if (!last) {
            fastKey_ = FAST_NARROW_PAGE;
        }
    }
    return tasks;
}

int64_t RepeatInterleaveTilingKernelFast::TileWide(int64_t rows, int64_t width, int64_t rep)
{
    int64_t tasks = 0;
    const int64_t parallel = totalCoreNum_ / rows;
    // Half-row transfers use shift-based addressing without a tiling load.
    const int64_t halfRow = 4096 * ge::GetSizeByDataType(inputDtype_);
    if (rep == 4 && parallel >= 2 && width == 2 * halfRow) {
        fastKey_ = FAST_STRIPS_FOUR;
        tasks = rows * 2;
    } else if (rep == 4 && width >= 2 * TILE_BYTES && parallel >= 2 && width <= parallel * TILE_BYTES &&
               width % VECTOR_BYTES == 0) {
        // Keep adjacent strip boundaries aligned even for non-power-of-two splits.
        // Limit the number of strips to leave room for the pipelined loads even on the tail core.
        const int64_t strips = std::min<int64_t>(parallel, width / MIN_STRIP_BYTES);
        fastTile_ = Ops::Base::CeilDiv(width, strips * VECTOR_BYTES) * VECTOR_BYTES;
        fastStrips_ = Ops::Base::CeilDiv(width, fastTile_);
        tasks = rows * fastStrips_;
        const int64_t tail = width - (fastStrips_ - 1) * fastTile_;
        fastKey_ = tail >= 1024 ? FAST_PIPE_FOUR : FAST_STRIPS;
    } else {
        // Balance wide rows across whole waves so the final few cores do not run a second tile alone.
        const int64_t strips = std::max<int64_t>(1, parallel);
        const int64_t target = Ops::Base::CeilDiv(Ops::Base::CeilDiv(width, strips), VECTOR_BYTES) * VECTOR_BYTES;
        fastTile_ = std::clamp<int64_t>(target, MIN_STRIP_BYTES, TILE_BYTES);
        fastStrips_ = Ops::Base::CeilDiv(width, fastTile_);
        tasks = rows * fastStrips_;
        fastKey_ = tasks <= totalCoreNum_ ? FAST_STRIPS : FAST_TILES;
    }
    return tasks;
}

int64_t RepeatInterleaveTilingKernelFast::TileFastRows(int64_t rows, int64_t width, int64_t rep)
{
    int64_t tasks = 0;
    const bool last = mergedDim_[2] == 1 && rep <= 4 && (inputDtype_ == ge::DT_BF16 || inputDtype_ == ge::DT_FLOAT);
    // Power-of-two widths up to 128 bytes divide half a vector, so both gathers use the same pattern.
    const bool narrow = rep == 2 && width >= 4 && width <= VECTOR_BYTES / 2 && (width & (width - 1)) == 0;
    constexpr int64_t rowsPerGroup = SMALL_TILE_BYTES / VECTOR_BYTES;
    const auto* stride = isView_ ? context_->GetInputStride(0) : nullptr;
    if (stride != nullptr && stride->GetDimNum() == 4 && rank_ == 4 && axis_ == 2 && inputDtype_ == ge::DT_BF16 &&
        rep == 3 && inputShape_.GetDim(0) == 1 && inputShape_.GetDim(3) == 128 && inputShape_.GetDim(2) <= 65535 &&
        inputShape_.GetDim(1) >= 128 && inputShape_.GetDim(1) <= INT32_MAX_LIM && xStrides_[1] == 1 &&
        xStrides_[2] == 128 * inputShape_.GetDim(1) && xStrides_[3] == inputShape_.GetDim(1)) {
        fastKey_ = FAST_TRANSPOSE;
        fastStrips_ = inputShape_.GetDim(2);
        // Each slot holds the input tile and three packed transposed copies.
        const int64_t timeSteps = ubSize_ >= 224 * 1024 ? 112 : 80;
        fastTile_ = timeSteps * width;
        tasks = Ops::Base::CeilDiv(inputShape_.GetDim(1), timeSteps) * fastStrips_;
    } else if (isView_ && !IsDenseView()) {
        // Other strided views need the non-contiguous templates.
        return 0;
    } else if (width == VECTOR_BYTES && rows == rowsPerGroup && (rep == 2 || rep == 3)) {
        fastKey_ = rep == 2 ? FAST_PAIR : FAST_TRIPLE;
        tasks = 1;
    } else if (rep == 2 && width >= 32 && width <= 2048 && width % 32 == 0 && rows <= totalCoreNum_ * 4 &&
               rows % 4 == 0) {
        // Prefer identical groups for aligned pairs, without a partial last transfer.
        fastGroup_ = 4;
        while (fastGroup_ * width < SMALL_TILE_BYTES && fastGroup_ < 128 && rows % (2 * fastGroup_) == 0) {
            fastGroup_ *= 2;
        }
        tasks = rows / fastGroup_;
        fastTile_ = fastGroup_ * width;
        fastKey_ = FAST_PAIR_ROWS;
    } else if (last || narrow) {
        tasks = TileVectors(rows * width, rep, last);
    } else if (width < ALIGN_COUNT) {
        return 0;
    } else if (width == VECTOR_BYTES && rep == 4 && rows % rowsPerGroup == 0 && rows / rowsPerGroup <= totalCoreNum_) {
        fastKey_ = FAST_QUAD;
        tasks = rows / rowsPerGroup;
    } else if (rep == 4 && (width == 512 || width == 1024) && rows % (SMALL_TILE_BYTES / width) == 0 &&
               rows / (SMALL_TILE_BYTES / width) <= totalCoreNum_) {
        fastKey_ = width == 512 ? FAST_HALF_QUAD : FAST_KILO_QUAD;
        tasks = rows / (SMALL_TILE_BYTES / width);
    } else if (rows == 1 && (rep == 4 || rep == 8) && width == SMALL_TILE_BYTES) {
        fastKey_ = rep == 4 ? FAST_PAGE_FOUR : FAST_PAGE_EIGHT;
        tasks = 1;
    } else if (rows == 1 && width <= 2 * SMALL_TILE_BYTES && rep <= MAX_DMA_LOOPS) {
        fastKey_ = rep == 6 ? FAST_PAGE_SIX : FAST_BROADCAST;
        tasks = 1;
    } else if (rows == 1 && width <= totalCoreNum_ * SMALL_TILE_BYTES) {
        // Load each strip once, then issue all copies from the same UB tile.
        fastKey_ = FAST_STRIPS;
        const int64_t strips = Ops::Base::CeilDiv(width, SMALL_TILE_BYTES);
        fastTile_ = Ops::Base::CeilDiv(width, strips * VECTOR_BYTES) * VECTOR_BYTES;
        fastStrips_ = Ops::Base::CeilDiv(width, fastTile_);
        tasks = fastStrips_;
    } else if (width == VECTOR_BYTES && rep == 3 && rows > totalCoreNum_ * 64) {
        // Each slot holds 24 KiB of input and 72 KiB of packed output.
        fastKey_ = FAST_VECTOR_ROWS;
        fastTile_ = 24 * 1024;
        tasks = Ops::Base::CeilDiv(rows, fastTile_ / VECTOR_BYTES);
    } else if (width <= SMALL_TILE_BYTES && rep - 1 <= UINT32_MAX / width) {
        // Amortize core startup for small transfers, but keep long rows parallel.
        const int64_t pitch = Ops::Base::CeilDiv(width, ALIGN_COUNT) * ALIGN_COUNT;
        const int64_t minGroup = std::min<int64_t>(64, 8192 / pitch);
        fastGroup_ = std::clamp(Ops::Base::CeilDiv(rows, totalCoreNum_), minGroup, TILE_BYTES / pitch);
        tasks = Ops::Base::CeilDiv(rows, fastGroup_);
        fastKey_ = tasks <= totalCoreNum_ ? FAST_ROWS : FAST_TILES;
    } else {
        tasks = TileWide(rows, width, rep);
    }
    return tasks;
}

uint64_t RepeatInterleaveTilingKernelFast::GetTilingKey() const { return fastKey_; }

ge::graphStatus RepeatInterleaveTilingKernelFast::GetWorkspaceSize()
{
    size_t* workspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_IF(workspace == nullptr, OP_LOGE(context_, "Missing workspace size output"), return ge::GRAPH_FAILED);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RepeatInterleaveTilingKernelFast::PostTiling()
{
    const auto status = context_->SetDynUBufSize(ubSize_);
    if (status != ge::GRAPH_SUCCESS) {
        OP_LOGE(context_, "SetDynUBufSize failed: requestedBytes=%ld, rc=%u", static_cast<int64_t>(ubSize_), status);
        return status;
    }
    context_->SetBlockDim(usedCoreNum_);
    context_->SetScheduleMode(SCHEDULE_MODE_NORMAL);
    RepeatInterleaveFastData data;
    data.set_rows(mergedDim_[0]);
    data.set_width(fastWidth_);
    data.set_strips(fastStrips_);
    data.set_group(fastGroup_);
    data.set_tileBytes(fastTile_);
    data.set_copies(repeatsCount_);
    data.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(data.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("RepeatInterleave", RepeatInterleaveTilingKernelFast, FAST_TILING_PRIORITY);
} // namespace optiling
