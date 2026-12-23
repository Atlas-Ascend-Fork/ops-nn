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
#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"
class ChunkLossGradArch35TilingData {
public:
    static constexpr uint32_t FULL_TOKEN_REDUCTION = 6;
    static constexpr uint32_t SHARED_TOKEN_REDUCTION = 7;
    uint64_t numTokens;
    uint64_t hiddenDim;
    uint64_t vocabSize;
    uint32_t coreNum;
    uint32_t tokenTile;
    uint32_t vocabTile;
    uint32_t vectorChunk;
    uint64_t logitsBytes;
    uint64_t logitsGradBytes;
    uint64_t partialBytes;
    uint64_t coreWorkspaceBytes;
    AscendC::tiling::TCubeTiling logitsTiling;
    AscendC::tiling::TCubeTiling weightTiling;
    uint32_t scheduleMode;
    uint32_t tokenPitch;
    uint32_t cacheElements;
    uint32_t residentAccum;
    uint32_t accumElements;
    uint32_t slotCount;
    int64_t ignoreIndex;
    float alpha;
    uint32_t logitsKTile;
    uint32_t largePanelWidth;
    uint32_t largeVocabPitch;
    uint64_t largePanelHiddenBytes;
    uint64_t largePanelWeightBytes;
    uint64_t largePanelLogitsBytes;
    uint64_t largeGBytes;
    uint64_t largePanelPartialBytes;
    AscendC::tiling::TCubeTiling largeLogitsTiling;
    AscendC::tiling::TCubeTiling largeWeightTiling;

    void set_numTokens(uint64_t value) { numTokens = value; }
    void set_hiddenDim(uint64_t value) { hiddenDim = value; }
    void set_vocabSize(uint64_t value) { vocabSize = value; }
    void set_coreNum(uint32_t value) { coreNum = value; }
    void set_tokenTile(uint32_t value) { tokenTile = value; }
    void set_vocabTile(uint32_t value) { vocabTile = value; }
    void set_vectorChunk(uint32_t value) { vectorChunk = value; }
    void set_logitsBytes(uint64_t value) { logitsBytes = value; }
    void set_logitsGradBytes(uint64_t value) { logitsGradBytes = value; }
    void set_partialBytes(uint64_t value) { partialBytes = value; }
    void set_coreWorkspaceBytes(uint64_t value) { coreWorkspaceBytes = value; }
    void set_logitsTiling(const AscendC::tiling::TCubeTiling& value) { logitsTiling = value; }
    void set_weightTiling(const AscendC::tiling::TCubeTiling& value) { weightTiling = value; }
    void set_scheduleMode(uint32_t value) { scheduleMode = value; }
    void set_tokenPitch(uint32_t value) { tokenPitch = value; }
    void set_cacheElements(uint32_t value) { cacheElements = value; }
    void set_residentAccum(uint32_t value) { residentAccum = value; }
    void set_accumElements(uint32_t value) { accumElements = value; }
    void set_slotCount(uint32_t value) { slotCount = value; }
    void set_ignoreIndex(int64_t value) { ignoreIndex = value; }
    void set_alpha(float value) { alpha = value; }
    void set_logitsKTile(uint32_t value) { logitsKTile = value; }
    void set_largePanelWidth(uint32_t value) { largePanelWidth = value; }
    void set_largeVocabPitch(uint32_t value) { largeVocabPitch = value; }
    void set_largePanelHiddenBytes(uint64_t value) { largePanelHiddenBytes = value; }
    void set_largePanelWeightBytes(uint64_t value) { largePanelWeightBytes = value; }
    void set_largePanelLogitsBytes(uint64_t value) { largePanelLogitsBytes = value; }
    void set_largeGBytes(uint64_t value) { largeGBytes = value; }
    void set_largePanelPartialBytes(uint64_t value) { largePanelPartialBytes = value; }
    void set_largeLogitsTiling(const AscendC::tiling::TCubeTiling& value) { largeLogitsTiling = value; }
    void set_largeWeightTiling(const AscendC::tiling::TCubeTiling& value) { largeWeightTiling = value; }
};
