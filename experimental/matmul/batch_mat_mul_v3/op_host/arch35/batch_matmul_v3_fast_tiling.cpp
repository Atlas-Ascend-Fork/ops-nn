/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../op_kernel/arch35/batch_mat_mul_fast_tiling.h"
#include "batch_matmul_v3_tiling_key.h"
#include "batch_matmul_v3_tiling_strategy.h"
#include "matmul_v3_base_tiling_advanced.h"
#include "matmul_tiling_registry.h"

namespace optiling::batch_matmul_v3_advanced {
using namespace matmul_v3_advanced;
using namespace strategy;

class BatchMatMulFastArch35 : public MatMulV3BaseTiling {
public:
    using MatMulV3BaseTiling::MatMulV3BaseTiling;

private:
    // Both operands must flatten to a sequence of dense physical matrices.
    // Only the left operand can have a gap between consecutive matrices.
    bool GetPitch(size_t index, uint32_t& pitch) const
    {
        const auto& shape = context_->GetInputShape(index)->GetOriginShape();
        const size_t rank = shape.GetDimNum();
        const auto& result = context_->GetOutputShape(0)->GetOriginShape();
        if (rank < 3 || rank > 6 || rank != result.GetDimNum()) {
            return false;
        }
        const auto* stride = context_->InputIsView(index) ? context_->GetInputStride(index) : nullptr;
        // Dense ACLNN descriptors may be marked as views with no explicit strides.
        // Never infer a pitch from flat storage without a real stride descriptor.
        if (!stride || stride->GetDimNum() == 0) {
            const auto& storage = context_->GetInputShape(index)->GetStorageShape();
            if (storage != shape) {
                return false;
            }
            stride = nullptr;
        }
        const int64_t cols = shape[rank - 1];
        const int64_t size = cols * shape[rank - 2];
        if (stride &&
            (stride->GetDimNum() != rank || stride->GetStride(rank - 1) != 1 || stride->GetStride(rank - 2) != cols)) {
            return false;
        }
        int64_t step = size;
        int64_t count = 1;
        for (size_t i = rank - 2; i-- > 0;) {
            if (shape[i] != result[i]) {
                return false;
            }
            if (shape[i] == 1) {
                continue;
            }
            if (stride) {
                if (count == 1 && index == 0) {
                    step = stride->GetStride(i);
                }
                if (step < size || step > UINT32_MAX || stride->GetStride(i) != step * count) {
                    return false;
                }
            }
            count *= shape[i];
        }
        pitch = step;
        return count == static_cast<int64_t>(batchInfo_->batchC);
    }

    static bool SmallAxis(uint64_t dim) { return dim >= 16 && dim <= 128 && dim % 16 == 0; }

    static bool GridAxis(uint64_t dim)
    {
        // Both 64-wide FP32 and 128-wide BF16 tiles must fit without a tail.
        return dim >= 256 && dim <= 512 && dim % 128 == 0;
    }

    bool IsCapable() override
    {
        if (compileInfo_.socVersion != platform_ascendc::SocVersion::ASCEND950 || args_.hasBias || args_.isHf32 ||
            args_.isForceGrpAccForFp32 || args_.hasScale || args_.hasX3Input || args_.aFormat != ge::FORMAT_ND ||
            args_.bFormat != ge::FORMAT_ND || args_.outFormat != ge::FORMAT_ND ||
            (args_.aType != ge::DT_FLOAT && args_.aType != ge::DT_BF16) || args_.aType != args_.bType ||
            args_.aType != args_.cType || batchInfo_ == nullptr || batchInfo_->batchC < 2 ||
            batchInfo_->batchC > 65535 || strcmp(context_->GetNodeType(), "BatchMatMulV3") != 0) {
            return false;
        }
        const bool fp32 = args_.aType == ge::DT_FLOAT;
        const bool plain = !args_.isATrans && !args_.isBTrans;
        const uint32_t cores = compileInfo_.aicNum;
        const uint32_t batch = batchInfo_->batchC;
        stripeCount_ = 1;
        stripeWidth_ = args_.nValue;
        gridSize_ = 0;
        if (plain && GridAxis(args_.mValue) && GridAxis(args_.nValue) && args_.kValue == 128 && batch <= 16) {
            // Two-dimensional partition. Smaller FP32 tiles reduce the idle
            // fraction of the last wave. BF16 favors fewer L1 transfers.
            gridSize_ = fp32 ? 64 : 128;
        } else if (plain && args_.mValue == 1 && args_.kValue == 128 && args_.nValue >= 256 && args_.nValue <= 512 &&
                   args_.nValue % 128 == 0 && batch >= cores && batch <= 2 * cores) {
            // One full K reduction per stripe. A B panel occupies exactly 32 KiB.
            stripeWidth_ = fp32 ? 64 : 128;
            stripeCount_ = args_.nValue / stripeWidth_;
        } else if (plain && args_.mValue >= 16 && args_.mValue <= 64 && args_.kValue >= 64 && args_.kValue <= 96 &&
                   args_.nValue > 128 && args_.nValue <= 160 && batch <= (fp32 ? cores / 4 : cores)) {
            // The last FP32 stripe has 33..64 columns, so even a padded
            // 96 x 64 panel fits one slot. Use spare cores for BF16 too.
            if (fp32 || batch <= cores / 2) {
                stripeWidth_ = fp32 ? 32 : 80;
                stripeCount_ = fp32 ? 4 : 2;
            }
        } else if (!SmallAxis(args_.mValue) || !SmallAxis(args_.nValue) || !SmallAxis(args_.kValue)) {
            return false;
        }
        if (!GetPitch(0, pitchA_)) {
            return false;
        }
        // The stock pipelined kernel is faster for large batches of dense matrices.
        const bool stridedA = pitchA_ > args_.mValue * args_.kValue;
        if (!stridedA && batch > 256) {
            return false;
        }
        uint32_t pitchB;
        return GetPitch(1, pitchB);
    }

    ge::graphStatus DoOpTiling() override
    {
        const uint32_t tiles = gridSize_ ? (args_.mValue / gridSize_) * (args_.nValue / gridSize_) : stripeCount_;
        runInfo_.usedCoreNum = std::min<uint64_t>(compileInfo_.aicNum, batchInfo_->batchC * tiles);
        FillSchedule(schedule_);
        return ge::GRAPH_SUCCESS;
    }

    uint64_t GetTilingKey() const override
    {
        const bool oneWave = schedule_.gridSize == 0 && schedule_.tasks == runInfo_.usedCoreNum &&
                             schedule_.panelK == schedule_.k;
        return BatchMatMulV3TilingKey::FastKey(args_.isATrans, args_.isBTrans, oneWave);
    }

    ge::graphStatus GetTilingData(TilingResult& tiling) const override
    {
        try {
            auto tile = std::make_shared<BatchMatMulFastTilingData>(schedule_);
            tiling.tilingData = tile;
            tiling.tilingDataSize = sizeof(*tile);
            return ge::GRAPH_SUCCESS;
        } catch (const std::bad_alloc&) {
            OP_LOGE(context_->GetNodeName(), "Failed to allocate fast batch tiling data");
            return ge::GRAPH_FAILED;
        }
    }

    void FillSchedule(BatchMatMulFastTilingData& tile) const
    {
        const uint32_t batch = batchInfo_->batchC;
        tile.m = args_.mValue;
        tile.n = args_.nValue;
        tile.k = args_.kValue;
        tile.pitchA = pitchA_;
        const bool fp32 = args_.aType == ge::DT_FLOAT;
        const uint32_t blocks = runInfo_.usedCoreNum;
        tile.gridSize = gridSize_;
        tile.width = stripeWidth_;
        tile.whole = batch;
        tile.tasks = batch;
        tile.bypassL2 = 0;
        if (gridSize_) {
            tile.tasks = batch * (tile.m / gridSize_) * (tile.n / gridSize_);
            tile.panelK = fp32 ? 32 : tile.k;
            tile.stripeK = tile.panelK;
            tile.stripes = 1;
            return;
        }
        tile.stripes = stripeCount_;
        if (stripeCount_ > 1) {
            tile.whole = 0;
            tile.tasks = batch * stripeCount_;
            tile.panelK = tile.k;
            tile.stripeK = tile.k;
            return;
        }
        tile.panelK = fp32 ? std::min(tile.k, 32U) : tile.k;
        // K=64 fits one 32 KiB FP32 slot for every eligible matrix.
        // Favor fewer transfers when there are enough tasks to fill the pipeline.
        if (fp32 && (batch > 2 * blocks || (batch <= blocks && tile.k <= 64))) {
            tile.panelK = std::min(tile.k, 64U);
        }
        if (!fp32 && batch > blocks && (batch - blocks) * 2 <= blocks && tile.n % 64 == 0) {
            tile.stripes = 2;
        }
        if (fp32 && batch > blocks && batch <= 2 * blocks && tile.n % 64 == 0) {
            const uint32_t remaining = batch - blocks;
            // Four stripes per residual matrix fit in one wave for a short tail.
            // For compute-heavy products, three stripe waves are still profitable.
            const bool large = tile.n == 128 && tile.m >= 64 && tile.k >= 64;
            if (remaining * FAST_BATCH_ROW_TILES <= blocks && large &&
                (tile.m == 128 || (tile.m == 64 && tile.k == 128))) {
                // Four 32-column tiles above three tiles of widths 48, 48 and 32.
                tile.stripes = FAST_BATCH_ROW_TILES;
            } else if (remaining * 4 <= blocks || (large && remaining * 4 <= 3 * blocks)) {
                tile.stripes = 4;
            }
            // Start computing early on the full-width tasks. Wider K panels on
            // the narrower stripes amortize the extra DMA and MMAD instructions.
            if (large && (tile.stripes > 1 || tile.m * tile.k >= 8192)) {
                tile.panelK = 16;
            }
        }
        tile.stripeK = fp32 && tile.stripes > 1 ? std::min(tile.k, 64U) : tile.panelK;
        if (tile.stripes > 1) {
            tile.whole = blocks;
            tile.tasks = blocks + (batch - blocks) * tile.stripes;
            tile.width = tile.stripes == FAST_BATCH_ROW_TILES ? 32 : tile.n / tile.stripes;
        }
        const uint64_t bytes = static_cast<uint64_t>(batch) * tile.k * (tile.m + tile.n) * args_.aDtypeSize;
        tile.bypassL2 = compileInfo_.l2Size != 0 && bytes >= compileInfo_.l2Size;
    }

    BatchMatMulFastTilingData schedule_{};
    uint32_t gridSize_ = 0;
    uint32_t pitchA_ = 0;
    uint32_t stripeCount_ = 1;
    uint32_t stripeWidth_ = 0;
};

MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulFastArch35, DAV_3510, FAST_BATCH);
} // namespace optiling::batch_matmul_v3_advanced
