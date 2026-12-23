/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or
 * modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 *
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS
 * SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT
 * NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of
 * the software repository for the full text of the License.
 */

#include "../../op_kernel/arch35/chunk_loss_grad_tiling_data_arch35.h"
#include "../chunk_loss_grad_large_h_tiling.h"
#include "chunk_loss_grad_direct_tiling.h"

namespace optiling {
namespace {
using ChunkLossGradDirectTiling::Align;
using ChunkLossGradDirectTiling::UB_RESERVE;

bool TryDirect(gert::TilingContext* context, platform_ascendc::PlatformAscendC& platform, uint64_t ubBytes,
               uint64_t numTokens, uint64_t hiddenDim, uint64_t vocabSize, bool bf16)
{
    using namespace ChunkLossGradOptions;
    using namespace ChunkLossGradDirectTiling;
    const uint32_t cores = platform.GetCoreNumAic();
    // Split-M Fixpipe needs an even tile. An odd tail overlaps its predecessor
    // and cannot extend before the first vocabulary row.
    if (cores == 0 || vocabSize < MIN_ROWS) {
        return false;
    }
    uint32_t rows = SelectVocabTile(vocabSize, cores);
    const uint32_t groups = std::min<uint64_t>(cores, (vocabSize + rows - 1) / rows);
    if (platform.GetCoreNumAiv() < 2 * groups) {
        return false;
    }
    uint32_t options = bf16 ? BUILD_MASK :
                              (BUILD_MASK &
                               (REUSE_METADATA | P_VIA_GM | REUSE_LOGITS_WEIGHT | LOGITS_GROUP_TWO | REUSE_LOGITS_L0A));
    if (numTokens < 2 * TOKEN_COLS || hiddenDim < 2 * OUTPUT_COLS) {
        options &= ~(REUSE_LOGITS_WEIGHT | LOGITS_GROUP_TWO | REUSE_LOGITS_L0A);
    }
    uint64_t l1Bytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Bytes);
    const Storage storage = SelectStorage(numTokens, rows, l1Bytes, ubBytes, options);
    const bool panel = storage == Storage::GM_PANEL;
    const bool pViaGm = !panel && (options & P_VIA_GM);
    if (storage == Storage::WINDOW || (pViaGm && (vocabSize & 1))) {
        return false;
    }
    const uint32_t sharedRows = panel && platform.GetCoreNumAiv() >= 2 * cores ?
                                    SelectSharedRows(numTokens, hiddenDim, vocabSize, rows, cores, l1Bytes, ubBytes,
                                                     options) :
                                    0;
    const bool share = sharedRows != 0;
    const uint32_t blocks = share ? cores : groups;
    // In shared mode one G buffer belongs to a V panel, not to a physical core.
    const uint32_t buffers = share ? vocabSize / sharedRows : groups;
    if (share) {
        rows = sharedRows;
    }
    const uint32_t pitch = Align(numTokens, panel ? OUTPUT_COLS : 16);
    const uint64_t gradient = panel ? uint64_t(rows) * pitch * sizeof(uint16_t) : 0;
    const uint64_t partial = pViaGm ? Align(uint64_t(rows) * hiddenDim * sizeof(float), 512) : 0;
    const uint64_t perCore = gradient + 2 * partial;
    const uint64_t system = platform.GetLibApiWorkSpaceSize();
    if (perCore > (UINT64_MAX - system) / buffers) {
        return false;
    }
    ChunkLossGradArch35TilingData data{};
    data.set_alpha(GetChunkLossGradAlpha(context));
    data.set_ignoreIndex(GetChunkLossGradIgnoreIndex(context));
    data.set_numTokens(numTokens);
    data.set_hiddenDim(hiddenDim);
    data.set_vocabSize(vocabSize);
    data.set_coreNum(blocks);
    data.set_tokenTile(panel ? OUTPUT_COLS : TOKEN_COLS);
    data.set_vocabTile(rows);
    data.set_vectorChunk(rows / 2 * OUTPUT_COLS);
    data.set_tokenPitch(pitch);
    data.set_cacheElements(panel ? OUTPUT_COLS : Align(numTokens, 64));
    data.set_logitsGradBytes(gradient);
    data.set_partialBytes(partial);
    data.set_coreWorkspaceBytes(perCore);
    data.set_slotCount(2);
    if (share) {
        // All vector cores must be resident together for the G publication barrier.
        if (context->SetScheduleMode(1) != ge::GRAPH_SUCCESS) {
            return false;
        }
        data.set_scheduleMode(ChunkLossGradArch35TilingData::SHARED_TOKEN_REDUCTION);
    } else {
        data.set_scheduleMode(panel ? ChunkLossGradArch35TilingData::FULL_TOKEN_REDUCTION :
                                      (5 | (options << MODE_SHIFT)));
    }
    if (!WriteChunkLossGradTilingData(context, data)) {
        return false;
    }
    context->SetBlockDim(blocks);
    context->SetTilingKey(2);
    context->GetWorkspaceSizes(1)[0] = system + perCore * buffers;
    return true;
}
} // namespace
static ge::graphStatus Tiling(gert::TilingContext* context)
{
    if (context && context->GetInputShape(0) && context->GetInputShape(1)) {
        const auto& hidden = context->GetInputShape(0)->GetStorageShape();
        const auto& weight = context->GetInputShape(1)->GetStorageShape();
        if (hidden.GetDimNum() == 2 && weight.GetDimNum() == 2 &&
            ChunkLossGradLargeH::IsLargeHiddenSmallVocab(hidden[0], hidden[1], weight[0])) {
            const auto result = ChunkLossGradLargeH::BuildLargeHiddenTiling<ChunkLossGradArch35TilingData, true>(
                context);
            if (result == ge::GRAPH_SUCCESS) {
                return result;
            }
        }
    }
    // The large-stride fallback bounds the FP32 accumulation chain of logits.
    const auto result = BuildChunkLossGradTiling<ChunkLossGradArch35TilingData, 64, 128>(context, 0, 0, true);
    if (result != ge::GRAPH_SUCCESS) {
        return result;
    }
    const auto& hiddenShape = context->GetInputShape(0)->GetStorageShape();
    const auto& weightShape = context->GetInputShape(1)->GetStorageShape();
    const uint64_t numTokens = hiddenShape[0], hiddenDim = hiddenShape[1], vocabSize = weightShape[0];
    if (vocabSize == 1) {
        return ge::GRAPH_SUCCESS;
    }
    if (numTokens <= 4 && hiddenDim <= 32 && vocabSize <= 32) {
        // Compile the tiny route independently of the larger new backend.
        context->SetTilingKey(1);
        return ge::GRAPH_SUCCESS;
    }
    if (hiddenDim > UINT16_MAX) {
        // Explicitly mark the validated batched coarse-layout fallback.
        auto* fallback = context->GetTilingData<ChunkLossGradArch35TilingData>();
        if (fallback == nullptr) {
            return ge::GRAPH_FAILED;
        }
        fallback->set_scheduleMode(3);
        return ge::GRAPH_SUCCESS;
    }
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());

    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    const bool bf16 = context->GetInputDesc(0)->GetDataType() == ge::DT_BF16;
    if (TryDirect(context, platform, ubBytes, numTokens, hiddenDim, vocabSize, bf16)) {
        return ge::GRAPH_SUCCESS;
    }
    // Bounded token windows cover unsupported pitches, short vocabularies
    // and devices without enough on-chip memory for the direct kernel.
    const bool largeDense = numTokens >= 128 && hiddenDim >= 128 && vocabSize >= 1024;
    uint32_t vocabTileSize = largeDense ? (bf16 ? 64 : 128) :
                                          (numTokens <= 4 && hiddenDim <= 4 && vocabSize >= 2048 ? 256 : 16);
    if (largeDense) {
        while (vocabTileSize > 16 && (vocabSize + vocabTileSize - 1) / vocabTileSize < 4 * platform.GetCoreNumAic()) {
            vocabTileSize /= 2;
        }
    }
    uint32_t tokenTileSize = std::min<uint64_t>(numTokens, largeDense ? 512 : 256);
    const uint64_t accumElementsPerLane = Align((uint64_t(vocabTileSize) * hiddenDim + 1) / 2, 16);
    uint32_t vectorElements = std::min<uint64_t>(accumElementsPerLane, 8192);
    bool resident = true;
    uint64_t vectorBytes = 0;
    bool fits = false;
    // Compare both accumulator modes at a token-window size BEFORE reducing
    // that size. An impossible full accumulator must not force NT down to16
    // before the usable segmented route is considered.
    for (;;) {
        const bool singleWindow = largeDense && numTokens <= tokenTileSize;
        for (uint32_t mode = 0; mode < (singleWindow ? 1U : 2U) && !fits; ++mode) {
            resident = !singleWindow && mode == 0;
            vectorElements = std::min<uint64_t>(accumElementsPerLane, singleWindow ? 16384 : 8192);
            for (;;) {
                const uint64_t cache = Align(tokenTileSize, 64), pitch = Align(tokenTileSize, 16),
                               rows = (vocabTileSize + 1) / 2;
                const uint64_t staging = rows * cache * 4 + rows * pitch * 2 + cache * 20 +
                                         uint64_t(vectorElements + 64) * 4 + uint64_t(vectorElements) * 2 + 64;
                const uint64_t accum = singleWindow ? 0 :
                                                      (resident ? (accumElementsPerLane + 64) * 4 :
                                                                  uint64_t(vectorElements + 64) * 4);
                vectorBytes = staging + accum;
                if (vectorBytes + UB_RESERVE <= ubBytes) {
                    fits = true;
                    break;
                }
                if (vectorElements <= 1024) {
                    break;
                }
                vectorElements /= 2;
            }
        }
        if (fits) {
            break;
        }
        if (tokenTileSize <= 16) {
            return ge::GRAPH_FAILED;
        }
        tokenTileSize = (tokenTileSize + 1) / 2;
    }
    const uint32_t numCoreGroups = std::min<uint64_t>(platform.GetCoreNumAic(),
                                                      (vocabSize + vocabTileSize - 1) / vocabTileSize);
    const uint64_t tasks = (vocabSize + vocabTileSize - 1) / vocabTileSize;
    const uint64_t numTokenChunks = (numTokens + tokenTileSize - 1) / tokenTileSize;
    // Only groups with multiple work chunks can benefit from look-ahead. Slots
    // are GM L/G/P ownership, independent of the single-stage UB scratch.
    const uint32_t slots = numTokenChunks > 1 || tasks > numCoreGroups ? 2 : 1;
    const uint64_t logitsWorkspaceBytes = Align(uint64_t(vocabTileSize) * tokenTileSize * 4, 512);
    const uint64_t gradientWorkspaceBytes = Align(uint64_t(vocabTileSize) * Align(tokenTileSize, 16) * 2, 512);
    const uint64_t partialWorkspaceBytes = Align(uint64_t(vocabTileSize) * hiddenDim * 4, 512);
    const uint64_t perCore = slots * (logitsWorkspaceBytes + gradientWorkspaceBytes + partialWorkspaceBytes) +
                             (resident || numTokenChunks == 1 ? 0 : partialWorkspaceBytes);
    const uint64_t system = platform.GetLibApiWorkSpaceSize();
    if (numCoreGroups == 0 || platform.GetCoreNumAiv() < 2 * numCoreGroups ||
        perCore > (UINT64_MAX - system) / numCoreGroups) {
        return ge::GRAPH_FAILED;
    }
    ChunkLossGradArch35TilingData tilingData{};
    tilingData.set_alpha(GetChunkLossGradAlpha(context));
    tilingData.set_logitsKTile(0);
    tilingData.set_ignoreIndex(GetChunkLossGradIgnoreIndex(context));
    tilingData.set_numTokens(numTokens);
    tilingData.set_hiddenDim(hiddenDim);
    tilingData.set_vocabSize(vocabSize);
    tilingData.set_coreNum(numCoreGroups);
    tilingData.set_tokenTile(tokenTileSize);
    tilingData.set_vocabTile(vocabTileSize);
    tilingData.set_vectorChunk(vectorElements);
    tilingData.set_logitsBytes(logitsWorkspaceBytes);
    tilingData.set_logitsGradBytes(gradientWorkspaceBytes);
    tilingData.set_partialBytes(partialWorkspaceBytes);
    tilingData.set_coreWorkspaceBytes(perCore);
    tilingData.set_scheduleMode(slots == 2 ? 2 : 1);
    tilingData.set_tokenPitch(Align(tokenTileSize, 16));
    tilingData.set_cacheElements(Align(tokenTileSize, 64));
    tilingData.set_residentAccum(resident);
    tilingData.set_accumElements(resident ? accumElementsPerLane : vectorElements);
    tilingData.set_slotCount(slots);
    if (!WriteChunkLossGradTilingData(context, tilingData)) {
        return ge::GRAPH_FAILED;
    }
    context->SetBlockDim(numCoreGroups);
    context->SetTilingKey(0);
    context->GetWorkspaceSizes(1)[0] = perCore * numCoreGroups + system;
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(ChunkLossGrad).Tiling(Tiling).TilingParse<ChunkLossGradCompileInfo>(ParseChunkLossGrad);
} // namespace optiling
