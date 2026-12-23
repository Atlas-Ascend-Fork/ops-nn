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

#pragma once

#include "../../op_kernel/arch35/chunk_loss_grad_direct_options.h"

namespace optiling::ChunkLossGradDirectTiling {
constexpr uint32_t MIN_ROWS = 16;
constexpr uint32_t MAX_ROWS = 128;
constexpr uint32_t TOKEN_COLS = 128;
constexpr uint32_t OUTPUT_COLS = 256;
constexpr uint32_t METADATA_BYTES = 2 * sizeof(float) + sizeof(int64_t) + sizeof(int32_t);
constexpr uint32_t L1_STAGE_BYTES = 128 * 1024;
constexpr uint32_t UB_RESERVE = 16 * 1024;

constexpr uint64_t Align(uint64_t size, uint64_t alignment) { return (size + alignment - 1) / alignment * alignment; }

// Aim for one wave of AIC groups on small vocabularies. Keep the tile
// within V so an odd tail can overlap earlier rows even with one core.
// Never shrink the tile just to fit G in L1.
constexpr uint32_t SelectVocabTile(uint64_t vocabSize, uint32_t cores)
{
    uint32_t rows = MAX_ROWS;
    while (rows > MIN_ROWS && (vocabSize < rows || vocabSize <= uint64_t(cores) * (rows / 2))) {
        rows /= 2;
    }
    return rows;
}

enum class Storage { WINDOW, L1_RESIDENT, GM_PANEL };

constexpr Storage SelectStorage(uint64_t tokens, uint32_t rows, uint64_t l1Bytes, uint64_t ubBytes, uint32_t options)
{
    using namespace ChunkLossGradOptions;
    const uint64_t gSlot = Align(uint64_t(rows) * Align(tokens, 16) * sizeof(uint16_t), 512);
    const uint64_t vectorElements = rows / 2 * OUTPUT_COLS;
    const uint64_t shared = 2 * vectorElements * sizeof(float) + 64 + UB_RESERVE;
    const uint64_t extraLogits = (options & SEPARATE_L_P) ? rows * TOKEN_COLS * sizeof(float) : 0;
    const uint64_t outputSlots = (options & OUTPUT_DOUBLE_BUFFER) ? 2 : 1;
    const uint64_t residentUb = shared + extraLogits + (rows + 1) * TOKEN_COLS * sizeof(uint16_t) +
                                Align(tokens, 64) * METADATA_BYTES + outputSlots * vectorElements * sizeof(uint16_t) +
                                ((options & P_VIA_GM) ? 64 * sizeof(float) : 0);
    if (2 * L1_STAGE_BYTES + 2 * gSlot <= l1Bytes && residentUb <= ubBytes) {
        return Storage::L1_RESIDENT;
    }
    // The panel streams metadata and uses four L1 stages. Its aligned GM
    // row pitch must fit the ND-to-NZ source stride used by the Cube copy.
    const uint64_t panelUb = shared + 2 * vectorElements * sizeof(uint16_t) + OUTPUT_COLS * METADATA_BYTES;
    if (4 * L1_STAGE_BYTES <= l1Bytes && panelUb <= ubBytes && Align(tokens, OUTPUT_COLS) <= UINT16_MAX) {
        return Storage::GM_PANEL;
    }
    return Storage::WINDOW;
}

// Equal-cost tile estimate: tasks / (cores * ceil(tasks / cores)).
// Compare against the original single wave (groups / cores) exactly.
constexpr bool ImprovesBalance(uint32_t panels, uint64_t extent, uint32_t groups, uint32_t cores)
{
    if (cores == 0 || panels * (extent / OUTPUT_COLS) < cores) {
        return false; // Do not count a short tail towards the first full wave.
    }
    const uint64_t tasks = panels * ((extent + OUTPUT_COLS - 1) / OUTPUT_COLS);
    const uint64_t waves = (tasks + cores - 1) / cores;
    return tasks > waves * groups;
}

// Share G only if both phases gain parallelism. Prefer wider Cube tiles
// for operand reuse. Full V panels give every G column a unique writer.
constexpr uint32_t SelectSharedRows(uint64_t tokens, uint64_t hidden, uint64_t vocab, uint32_t rows, uint32_t cores,
                                    uint64_t l1Bytes, uint64_t ubBytes, uint32_t options)
{
    if (rows < MIN_ROWS || vocab == 0) {
        return 0;
    }
    const uint32_t groups = (vocab + rows - 1) / rows;
    if (groups >= cores) {
        return 0;
    }
    for (uint32_t width = MAX_ROWS; width >= rows; width /= 2) {
        if (vocab % width != 0) {
            continue;
        }
        const uint32_t panels = vocab / width;
        if (ImprovesBalance(panels, tokens, groups, cores) && ImprovesBalance(panels, hidden, groups, cores) &&
            SelectStorage(tokens, width, l1Bytes, ubBytes, options) == Storage::GM_PANEL) {
            return width;
        }
    }
    return 0;
}
} // namespace optiling::ChunkLossGradDirectTiling
