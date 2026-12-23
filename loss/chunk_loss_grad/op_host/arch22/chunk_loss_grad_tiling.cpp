/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../op_kernel/arch22/chunk_loss_grad_tiling_data_arch22.h"
#include "../chunk_loss_grad_large_h_tiling.h"
#include "chunk_loss_grad_panel.h"

namespace optiling {
static ge::graphStatus Tiling(gert::TilingContext* context)
{
    if (!context || !context->GetPlatformInfo() || !context->GetInputShape(0) || !context->GetInputShape(1)) {
        return ge::GRAPH_FAILED;
    }
    const auto& hiddenShape = context->GetInputShape(0)->GetStorageShape();
    const auto& weightShape = context->GetInputShape(1)->GetStorageShape();
    if (hiddenShape.GetDimNum() != 2 || weightShape.GetDimNum() != 2 ||
        !ChunkLossGradArch22::ValidDimensions(hiddenShape[0], hiddenShape[1], weightShape[0])) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t tokens = hiddenShape[0];
    const uint64_t hidden = hiddenShape[1];
    const uint64_t vocab = weightShape[0];
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const auto groups = platform.GetCoreNumAic();
    // Keep the same H reduction order as forward below the large-stride threshold.
    if (ChunkLossGradLargeH::IsLargeHiddenSmallVocab(tokens, hidden, vocab)) {
        const auto status = ChunkLossGradLargeH::BuildLargeHiddenTiling<ChunkLossGradArch22TilingData>(context);
        if (status == ge::GRAPH_SUCCESS) {
            return status;
        }
    }
    constexpr uint32_t tile = ChunkLossGradArch22::TILE;
    const auto reduction = ChunkLossGradArch22::PlanReduction(tokens, hidden, vocab, groups);
    const bool segmented = reduction.columns != 0;
    const uint64_t window = segmented ? ChunkLossGradArch22TilingData::REDUCTION_TOKENS :
                                        (tokens + tile - 1) / tile * tile;
    constexpr auto rows = ChunkLossGradArch22::LOGITS_ROWS;
    constexpr auto narrow = ChunkLossGradArch22::NARROW_TILE;
    const bool useNarrow = segmented ? !reduction.wide :
                                       ChunkLossGradArch22::UseNarrowPanel(window, hidden, vocab, groups);
    const bool pipeline = !segmented && hidden < UINT16_MAX && !useNarrow &&
                          ChunkLossGradArch22::UseVocabPipeline(window, hidden, vocab, groups);
    const auto result = useNarrow ? BuildChunkLossGradTiling<ChunkLossGradArch22TilingData, tile, narrow>(
                                        context, window, rows) :
                                    BuildChunkLossGradTiling<ChunkLossGradArch22TilingData, tile, tile>(
                                        context, window, pipeline ? window : rows);
    if (result != ge::GRAPH_SUCCESS || vocab == 1) {
        return result;
    }
    auto* data = context->GetTilingData<ChunkLossGradArch22TilingData>();
    if (data == nullptr) {
        return ge::GRAPH_FAILED;
    }
    uint64_t l1Bytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Bytes);
    ChunkLossGradArch22::PreferResidentG(data->weightTiling, window, l1Bytes, data->vocabTile);
    if (!useNarrow) {
        ChunkLossGradArch22::TunePanelTransfers(data->logitsTiling, data->hiddenDim, l1Bytes);
        ChunkLossGradArch22::TunePanelTransfers(data->weightTiling, segmented ? window : tokens, l1Bytes);
    }
    if (segmented) {
        // Append the FP32 reduction stack after the shared logits/dW scratch.
        data->set_vectorChunk(reduction.columns);
        data->set_coreWorkspaceBytes(data->coreWorkspaceBytes + reduction.bytes);
        context->GetWorkspaceSizes(1)[0] += reduction.bytes * data->coreNum;
        context->SetTilingKey(5);
        return result;
    }
    if (pipeline) {
        data->set_partialBytes(uint64_t(tile) * data->hiddenDim * sizeof(float));
        const auto bytes = 2 * (data->logitsBytes + data->logitsGradBytes) + data->partialBytes;
        context->GetWorkspaceSizes(1)[0] += (bytes - data->coreWorkspaceBytes) * data->coreNum;
        data->set_coreWorkspaceBytes(bytes);
        data->set_vectorChunk(data->hiddenDim);
    }
    context->SetTilingKey(pipeline ? 2 : 1);
    return result;
}
IMPL_OP_OPTILING(ChunkLossGrad).Tiling(Tiling).TilingParse<ChunkLossGradCompileInfo>(ParseChunkLossGrad);
} // namespace optiling
