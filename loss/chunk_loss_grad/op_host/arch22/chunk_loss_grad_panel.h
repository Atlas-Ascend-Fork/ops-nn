/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#include <cstdint>
#include "../../op_kernel/arch22/chunk_loss_grad_tiling_data_arch22.h"

namespace optiling::ChunkLossGradArch22 {
constexpr uint32_t TILE = 128;
constexpr uint32_t INPUT_BYTES = sizeof(uint16_t);
// Two projection slots also back one vector write of up to 2048 FP32 elements per row.
constexpr uint32_t LOGITS_ROWS = 1024;
constexpr uint32_t NARROW_TILE = TILE / 2;

// Prefer adjacent V panels until token slicing can reuse a projection
// slot. With more slices, keep the bounded two-slot workspace.
constexpr uint32_t MAX_PIPELINE_SLICES = 2;
inline bool UseVocabPipeline(uint64_t paddedTokens, uint64_t hidden, uint64_t vocab, uint32_t groups)
{
    if (!groups || vocab / TILE <= groups || paddedTokens > MAX_PIPELINE_SLICES * LOGITS_ROWS) {
        return false;
    }
    // Two complete (logits, G) pairs and one FP32 output. H is not padded.
    const uint64_t pairs = 2 * paddedTokens * TILE * (sizeof(float) + INPUT_BYTES);
    const uint64_t result = TILE * hidden * sizeof(float);
    return pairs + result <= UINT32_MAX / groups;
}

inline bool ValidDimensions(int64_t tokens, int64_t hidden, int64_t vocab)
{
    return tokens > 0 && tokens <= INT32_MAX && hidden > 0 && hidden <= INT32_MAX && vocab > 0 && vocab <= INT32_MAX;
}

// Before the final window, bit i of the number of processed windows
// denotes a live sum of 2^i partial dW tiles. Bound their combined width
// per group, even at INT32_MAX tokens. A pass covers whole Cube tiles.
struct ReductionPlan {
    uint32_t columns;
    uint64_t bytes;
    bool wide;
};

inline ReductionPlan PlanReduction(uint64_t tokens, uint64_t hidden, uint64_t vocab, uint32_t groups)
{
    constexpr uint32_t window = ChunkLossGradArch22TilingData::REDUCTION_TOKENS;
    constexpr uint32_t maxColumns = 8192;
    if (tokens <= window) {
        return {0, 0, false};
    }
    uint32_t levels = 0;
    for (uint64_t prior = (tokens - 1) / window; prior; prior >>= 1) {
        ++levels;
    }
    const uint32_t limit = maxColumns / levels / TILE * TILE;
    const uint32_t columns = hidden < limit ? static_cast<uint32_t>(hidden) : limit;
    // Retain V128 throughput if it fills at least half a wave and the
    // entire scratch (G, two logits slots and tree) fits two FP32 dW tiles.
    const uint64_t stackCols = uint64_t(levels) * columns;
    const bool wide = vocab > uint64_t(groups / 2) * TILE && window / 2 + 2 * LOGITS_ROWS + stackCols <= 2 * hidden;
    return {columns, stackCols * (wide ? TILE : NARROW_TILE) * sizeof(float), wide};
}

inline bool UseNarrowPanel(uint64_t tokens, uint64_t hidden, uint64_t vocab, uint32_t groups)
{
    // Prefer the wider tile for throughput. With a small vocabulary use
    // 64 columns if G + two projection slots exceed two full dW tiles.
    const uint64_t panelBytes = TILE * (tokens * INPUT_BYTES + 2 * LOGITS_ROWS * sizeof(float));
    const uint64_t weightBytes = TILE * hidden * sizeof(float);
    return tokens > LOGITS_ROWS && vocab < uint64_t(groups) * TILE && panelBytes > 2 * weightBytes;
}

// MDL sees A = G^T [Vt,N], B = X [N,H]. A full Ka step and N-major
// traversal reuse the same A1 allocation across H tiles. Otherwise keep
// the API's streamed GM panel. Neither choice splits the L0C reduction.
template <typename Cube>
inline void PreferResidentG(Cube& w, uint64_t tokens, uint64_t l1Bytes, uint32_t width = TILE)
{
    const uint64_t gBytes = width * tokens * INPUT_BYTES;
    constexpr uint32_t baseK = 64;
    constexpr uint64_t streamBytes = 2 * TILE * baseK * INPUT_BYTES;
    if (gBytes + streamBytes > l1Bytes || uint64_t(w.stepKa) * w.baseK >= tokens) {
        return;
    }
    // The API may prefer a 256-column B tile that displaces G. Narrow
    // it to 128 columns and double buffer one K fragment at a time.
    w.baseM = width;
    w.baseN = TILE;
    w.baseK = baseK;
    w.stepM = 1;
    w.stepN = 1;
    w.stepKa = tokens / baseK;
    w.depthA1 = w.stepKa;
    w.stepKb = 1;
    w.depthB1 = 2;
    w.iterateOrder = 1;
    w.dbL0C = 1;
}

// For the 256x128 and 128x256 MDL tiles, stage 256 reduction elements
// per transfer. Two A1/B1 stages use 384 KiB. Preserve any full-load
// operand (notably resident G) and plans with different L0 geometry.
template <typename Cube>
inline void TunePanelTransfers(Cube& cube, uint64_t reduction, uint64_t l1Bytes)
{
    constexpr int32_t step = 4;
    constexpr int32_t baseK = 64;
    constexpr uint64_t bytes = 2 * (256 + 128) * step * baseK * INPUT_BYTES;
    if (l1Bytes < bytes || cube.baseK != baseK || cube.stepM != 1 || cube.stepN != 1 ||
        !((cube.baseM == 256 && cube.baseN == 128) || (cube.baseM == 128 && cube.baseN == 256)) ||
        reduction <= uint64_t(step * baseK) || uint64_t(cube.stepKa) * baseK >= reduction ||
        uint64_t(cube.stepKb) * baseK >= reduction) {
        return;
    }
    cube.stepKa = step;
    cube.stepKb = step;
    cube.depthA1 = 2 * step;
    cube.depthB1 = 2 * step;
}

} // namespace optiling::ChunkLossGradArch22
