/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file softmax_v2_ar_full_load_tiling.cpp
 * \brief
 */
#include "softmax_v2_tiling.h"
#include "util/math_util.h"
#include "op_api/op_util.h"
#include "op_host/tiling_templates_registry.h"

using namespace Ops::Base;
using namespace ge;

namespace optiling {
static constexpr int64_t UB_RESERVED_BYTE = 1024;

static int64_t FindNearestPower2(int64_t value)
{
    if (value <= CONST_ONE) {
        return CONST_ZERO;
    } else if (value <= CONST_TWO) {
        return CONST_ONE;
    } else if (value <= CONST_FOUR) {
        return CONST_TWO;
    } else {
        const int64_t num = value - CONST_ONE;
        const int64_t pow = CONST_SIXTY_THREE - __builtin_clzl(num);
        return (CONST_ONE << pow);
    }
}

bool SoftmaxV2TilingAR::IsCapable()
{
    OP_CHECK_IF(a0_ != DIM_NUM_ONE || (enableBatchInvariant_ && reduceAxes_ != xShapeSize_ - DIM_NUM_ONE),
                OP_LOGI(context_->GetNodeName(), "AR full load template is not capable. "), return false);

    const int64_t rMaxValue = CONST_FOUR * vlFp32_ * vlFp32_;
    OP_CHECK_IF(r_ > rMaxValue,
                OP_LOGI(context_->GetNodeName(),
                        "AR full load template is not capable. actual r is %ld, larger than %ld", r_, rMaxValue),
                return false);
    return true;
}

ge::graphStatus SoftmaxV2TilingAR::DoOpTiling()
{
    isFastAr_ = CanUseFastRows();
    if (isFastAr_) {
        const int64_t stride = CeilAlign(r_, FAST_VECTOR_WIDTH);
        const int64_t cores = aicoreParams_.numBlocks;
        // Amortize launches across a few rows without serializing narrow reductions.
        const int64_t targetElements = stride > 256 ? 2048 : 1024;
        const int64_t rowLimit = a1_ < 4 * cores && r_ >= 32 ? 8 : FAST_MAX_ROWS;
        const int64_t pack = std::min(rowLimit, std::max<int64_t>(1, targetElements / stride));
        const int64_t rowsPerCore = std::max(pack, CeilDiv(a1_, cores));
        // Avoid idle cores for short batches. Spread large batches evenly.
        usedCoreNums_ = a1_ < std::max<int64_t>(4, pack) * cores ? CeilDiv(a1_, rowsPerCore) : cores;
        // Pack short aligned rows in full 16-row tiles.
        if ((r_ == 32 || r_ == 64) && a1_ % 16 == 0 && a1_ <= 16 * cores) {
            usedCoreNums_ = a1_ / 16;
        }
        if (r_ > 128 && r_ < 192 && a1_ <= 8) {
            usedCoreNums_ = 1;
        }
        if (UseAligned64Rows()) {
            usedCoreNums_ = a1_ / 64;
        } else if (UsePackedRows()) {
            usedCoreNums_ = CeilDiv(a1_, int64_t{40});
        }
        tilingData_.set_a(a1_);
        tilingData_.set_r(r_);
        tilingData_.set_rAligned(stride);
        tilingData_.set_rLoopCount(stride / FAST_VECTOR_WIDTH);
        if (UseResidentRows()) {
            // Only the last core can receive an incomplete partition.
            usedCoreNums_ = CeilDiv(a1_, 16 * DenseBatch());
        } else if (UseStream()) {
            // Match Stream's register batches. Only dense four-vector rows
            // can use larger batches without reserving registers for masking.
            const int64_t batch = r_ <= 128 ? 8 : r_ <= 256 ? (r_ == 256 ? DenseBatch() : 4) : (r_ <= 512 ? 2 : 1);
            const int64_t batches = CeilDiv(a1_, batch);
            usedCoreNums_ = cores;
            tilingData_.set_aBlockFactor((batches / cores) * batch);
            // In streaming mode ubFactor counts the cores with an extra batch.
            tilingData_.set_ubFactor(batches % cores);
        } else {
            tilingData_.set_aBlockFactor(a1_ / usedCoreNums_);
            tilingData_.set_ubFactor(CeilDiv(a1_, usedCoreNums_));
        }
        tilingData_.set_binaryTmpSize(0);
        return ge::GRAPH_SUCCESS;
    }
    int64_t rAligned = CeilAlign(r_, (blockSize_ / xDtypeSize_));

    int64_t binaryTmpPerRow = 0;
    if (r_ > CONST_TWO * vlFp32_) {
        int64_t ceilVLCount = CeilDiv(r_, vlFp32_);
        int64_t foldPoint = FindNearestPower2(ceilVLCount);
        int64_t outerLoopDstStride = CeilAlign(foldPoint, blockSize_ / FLOAT32_BYTES);
        binaryTmpPerRow = outerLoopDstStride * FLOAT32_BYTES;
    }

    int64_t ubFactor = (aicoreParams_.ubSize - UB_RESERVED_BYTE) /
                       (rAligned * FLOAT32_BYTES + DOUBLE_BUFFER * rAligned * xDtypeSize_ +
                        DOUBLE_BUFFER * rAligned * yDtypeSize_ + binaryTmpPerRow);
    OP_CHECK_IF(
        (ubFactor <= 0),
        OP_LOGI(context_->GetNodeName(), "AR full load template is not capable. r is %ld, ubFactor %ld", r_, ubFactor),
        return ge::GRAPH_PARAM_INVALID);

    int64_t rLoopCount = CeilDiv(rAligned, vlFp32_);

    // 按a1分核
    int64_t aBlockFactor = CeilDiv(a1_, static_cast<int64_t>(aicoreParams_.numBlocks));
    usedCoreNums_ = CeilDiv(a1_, aBlockFactor);

    ubFactor = ubFactor < aBlockFactor ? ubFactor : aBlockFactor;

    int64_t binaryTmpSize = ubFactor * binaryTmpPerRow;

    // tiling data设置
    tilingData_.set_a(a1_);
    tilingData_.set_r(r_);
    tilingData_.set_rAligned(rAligned);
    tilingData_.set_aBlockFactor(aBlockFactor);
    tilingData_.set_rLoopCount(rLoopCount);
    tilingData_.set_ubFactor(ubFactor);
    tilingData_.set_binaryTmpSize(binaryTmpSize);

    return ge::GRAPH_SUCCESS;
}

uint64_t SoftmaxV2TilingAR::GetTilingKey() const
{
    if (!isFastAr_) {
        return TILINGKEY_AR;
    }
    if (a1_ == 1) {
        switch (r_) {
            case 64:
                return TILINGKEY_FAST_64;
            case 128:
                return TILINGKEY_FAST_128;
            case 256:
                return TILINGKEY_FAST_256;
            case 512:
                return TILINGKEY_FAST_512;
        }
        if (r_ < 64) {
            return TILINGKEY_FAST_TAIL_64;
        }
        if (r_ < 128) {
            return TILINGKEY_FAST_TAIL_128;
        }
        if (r_ <= 192) {
            return TILINGKEY_FAST_TAIL_SINGLE;
        }
        if (r_ < 256) {
            return TILINGKEY_FAST_TAIL_256;
        }
        if (r_ < 512) {
            return TILINGKEY_FAST_TAIL_512;
        }
        if (r_ <= 1024) {
            return r_ <= 768 ? TILINGKEY_FAST_TAIL_768 : TILINGKEY_FAST_TAIL_1024;
        }
    }
    if (UseStream()) {
        if (IsWideStream()) {
            return TILINGKEY_FAST_STREAM_WIDE;
        }
        switch (r_) {
            case 64:
                return TILINGKEY_FAST_STREAM_64;
            case 128:
                return TILINGKEY_FAST_STREAM_128;
            case 256:
                return TILINGKEY_FAST_STREAM_256;
            case 512:
                return TILINGKEY_FAST_STREAM_512;
            case 1024:
                return TILINGKEY_FAST_STREAM_1024;
            default:
                if (r_ < 128) {
                    return TILINGKEY_FAST_PAD_128;
                }
                if (r_ <= 192) {
                    return TILINGKEY_FAST_PAD_192;
                }
                if (r_ < 256) {
                    return TILINGKEY_FAST_PAD_256;
                }
                if (r_ < 512) {
                    return TILINGKEY_FAST_PAD_512;
                }
                return r_ <= 768 ? TILINGKEY_FAST_PAD_768 : TILINGKEY_FAST_PAD_1024;
        }
    }
    if (UseResidentRows()) {
        return TILINGKEY_FAST_RESIDENT_256;
    }
    if (UseAligned64Rows()) {
        return TILINGKEY_FAST_128X64;
    }
    if (UsePackedRows()) {
        return TILINGKEY_FAST_128X40;
    }
    // A fixed tile covers any batch that divides evenly into this layout.
    if (a1_ % usedCoreNums_ == 0) {
        struct Layout {
            int64_t width;
            int64_t rows;
            uint64_t key;
        };
        static constexpr Layout layouts[] = {
            {32, 8, TILINGKEY_FAST_32X8},     {32, 16, TILINGKEY_FAST_32X16},   {64, 8, TILINGKEY_FAST_64X8},
            {64, 16, TILINGKEY_FAST_64X16},   {256, 4, TILINGKEY_FAST_256X4},   {512, 4, TILINGKEY_FAST_512X4},
            {1024, 2, TILINGKEY_FAST_1024X2}, {4096, 1, TILINGKEY_FAST_4096X1},
        };
        const int64_t rows = a1_ / usedCoreNums_;
        for (const auto& layout : layouts) {
            if (r_ == layout.width && rows == layout.rows) {
                return layout.key;
            }
        }
        if (r_ < 32 && rows == 16) {
            return TILINGKEY_FAST_PAIRED_TAIL;
        }
        if (r_ < FAST_VECTOR_WIDTH && rows == 8) {
            return TILINGKEY_FAST_NARROW;
        }
        if (r_ > 128 && r_ < 192 && rows <= 8 && usedCoreNums_ == 1) {
            return TILINGKEY_FAST_TAIL;
        }
    }
    return TILINGKEY_FAST_AR;
}

ge::graphStatus SoftmaxV2TilingAR::PostTiling()
{
    context_->SetBlockDim(usedCoreNums_);
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = workspaceSize_;
    if (isFastAr_ && !UseStream() && GetTilingKey() != TILINGKEY_FAST_AR) {
        SaveFixedTiling(context_, a1_, r_);
        return ge::GRAPH_SUCCESS;
    }
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(SoftmaxV2, SoftmaxV2TilingAR, TEMPLATE_AR_FULL_LOAD_PRIORITY);

} // namespace optiling
