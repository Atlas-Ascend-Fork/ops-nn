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
#include "chunk_loss_grad_tiling_common.h"

namespace optiling::ChunkLossGradLargeH {
// Large-H small-V route (tiling key 4). Each Cube core group owns one column
// panel. Staged panels keep the pitch inside the uint16 range of A2 ND2NZ.
constexpr int64_t kLargeHiddenMinDim = 65536;
constexpr int64_t kLargeHiddenMaxTokens = 4096;
constexpr int64_t kLargeHiddenMaxVocab = 2048;
// Bound the FP32 logits workspace per panel while allowing either axis to grow.
constexpr int64_t kLargeHiddenMaxLogitsElements = 1280 * 1024;
constexpr uint64_t kLargeHiddenPanelAlignment = 128;
constexpr uint64_t kLargeHiddenMaxPanelWidth = 65535;
constexpr uint32_t kBatchScheduleMode = 1;

inline bool IsLargeHiddenSmallVocab(int64_t numTokens, int64_t hiddenDim, int64_t vocabSize)
{
    // A single vocabulary row is handled exactly by the zero route (tiling key 3).
    return numTokens > 0 && numTokens <= kLargeHiddenMaxTokens && hiddenDim >= kLargeHiddenMinDim && vocabSize >= 2 &&
           vocabSize <= kLargeHiddenMaxVocab && numTokens * vocabSize <= kLargeHiddenMaxLogitsElements;
}

inline bool HasValidAuxiliaryInputs(gert::TilingContext* context, int64_t numTokens)
{
    for (int i = 2; i < 6; ++i) {
        auto shape = context->GetInputShape(i);
        auto desc = context->GetInputDesc(i);
        if (!shape || !desc || shape->GetStorageShape().GetDimNum() != 1 ||
            shape->GetStorageShape()[0] != (i == 5 ? 1 : numTokens) ||
            desc->GetDataType() != (i == 2 ? ge::DT_INT64 : ge::DT_FLOAT)) {
            return false;
        }
    }
    return true;
}

template <class TilingData, bool directInputSupported = false>
inline ge::graphStatus BuildLargeHiddenTiling(gert::TilingContext* context)
{
    if (!context || !context->GetPlatformInfo() || !context->GetInputShape(0) || !context->GetInputShape(1) ||
        !context->GetInputDesc(0) || !context->GetInputDesc(1) || !context->GetRawTilingData()) {
        return ge::GRAPH_FAILED;
    }
    const float alpha = GetChunkLossGradAlpha(context);
    if (!std::isfinite(alpha) || alpha <= 0.0f) {
        return ge::GRAPH_FAILED;
    }
    const auto& hiddenShape = context->GetInputShape(0)->GetStorageShape();
    const auto& weightShape = context->GetInputShape(1)->GetStorageShape();
    if (hiddenShape.GetDimNum() != 2 || weightShape.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const int64_t numTokens = hiddenShape[0];
    const int64_t hiddenDim = hiddenShape[1];
    const int64_t vocabSize = weightShape[0];
    if (numTokens <= 0 || hiddenDim <= 0 || vocabSize < 2 || weightShape[1] != hiddenDim || numTokens > INT32_MAX ||
        hiddenDim > INT32_MAX || vocabSize > INT32_MAX) {
        return ge::GRAPH_FAILED;
    }
    const auto dtype = context->GetInputDesc(0)->GetDataType();
    if ((dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16) || context->GetInputDesc(1)->GetDataType() != dtype ||
        !HasValidAuxiliaryInputs(context, numTokens)) {
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const uint64_t cubeCores = platform.GetCoreNumAic();
    if (cubeCores == 0 || platform.GetCoreNumAiv() < cubeCores * 2) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t maxPanels = std::min<uint64_t>(
        cubeCores, (hiddenDim + kLargeHiddenPanelAlignment - 1) / kLargeHiddenPanelAlignment);
    const uint64_t panelWidth = ((hiddenDim + maxPanels - 1) / maxPanels + kLargeHiddenPanelAlignment - 1) /
                                kLargeHiddenPanelAlignment * kLargeHiddenPanelAlignment;
    if (panelWidth > kLargeHiddenMaxPanelWidth) {
        return ge::GRAPH_FAILED;
    }
    // Rounding the panel width up can leave the last groups with no columns.
    const uint64_t panels = (hiddenDim + panelWidth - 1) / panelWidth;
    const uint64_t vocabPitch = (vocabSize + 15) / 16 * 16;
    auto align512 = [](uint64_t value) { return (value + 511) / 512 * 512; };
    // A5 reads the original row stride for long sequences and wider vocabularies.
    // This also leaves UB available for the wider logits rows.
    const bool stageInputs = !directInputSupported || (numTokens <= 1024 && vocabSize <= 1024);
    const uint64_t panelHiddenBytes = stageInputs ? align512(uint64_t(numTokens) * panelWidth * 2) : 0;
    const uint64_t panelWeightBytes = stageInputs ? align512(uint64_t(vocabSize) * panelWidth * 2) : 0;
    const uint64_t panelLogitsBytes = align512(uint64_t(numTokens) * vocabSize * 4);
    const uint64_t gradientBytes = align512(uint64_t(numTokens) * vocabPitch * 2);
    const uint64_t panelPartialBytes = align512(vocabPitch * panelWidth * 4);
    const uint64_t perPanel = panelHiddenBytes + panelWeightBytes + panelLogitsBytes + panelPartialBytes;
    const uint64_t systemWorkspaceBytes = platform.GetLibApiWorkSpaceSize();
    if (gradientBytes > std::numeric_limits<uint64_t>::max() - systemWorkspaceBytes ||
        perPanel > (std::numeric_limits<uint64_t>::max() - systemWorkspaceBytes - gradientBytes) / panels) {
        return ge::GRAPH_FAILED;
    }
    TilingData tilingData{};
    tilingData.set_alpha(alpha);
    tilingData.set_ignoreIndex(GetChunkLossGradIgnoreIndex(context));
    tilingData.set_numTokens(numTokens);
    tilingData.set_hiddenDim(hiddenDim);
    tilingData.set_vocabSize(vocabSize);
    tilingData.set_coreNum(panels);
    tilingData.set_largePanelWidth(panelWidth);
    tilingData.set_largeVocabPitch(vocabPitch);
    tilingData.set_largePanelHiddenBytes(panelHiddenBytes);
    tilingData.set_largePanelWeightBytes(panelWeightBytes);
    tilingData.set_largePanelLogitsBytes(panelLogitsBytes);
    tilingData.set_largeGBytes(gradientBytes);
    tilingData.set_largePanelPartialBytes(panelPartialBytes);
    auto matmulDtype = dtype == ge::DT_BF16 ? matmul_tiling::DataType::DT_BFLOAT16 :
                                              matmul_tiling::DataType::DT_FLOAT16;
    auto makeMatmul = [&](AscendC::tiling::TCubeTiling& cubeTiling, bool transA, bool transB, int rows, int columns,
                          int reductionSize) {
        matmul_tiling::MultiCoreMatmulTiling matmulTiling(platform);
        matmulTiling.SetDim(1);
        matmulTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmulDtype, transA);
        matmulTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmulDtype, transB);
        matmulTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                              matmul_tiling::DataType::DT_FLOAT);
        matmulTiling.SetBias(false);
        matmulTiling.SetShape(rows, columns, reductionSize);
        matmulTiling.SetOrgShape(rows, columns, reductionSize);
        matmulTiling.SetSingleShape(rows, columns, reductionSize);
        return matmulTiling.GetTiling(cubeTiling) >= 0;
    };
    // Logits: [N, W] x [V, W]^T. For G^T [Vp, N] x [N, W], give Matmul the
    // full token reduction axis so each output tile accumulates across K tiles before it is stored.
    AscendC::tiling::TCubeTiling logitsTiling{};
    AscendC::tiling::TCubeTiling weightTiling{};
    if (!makeMatmul(logitsTiling, false, true, numTokens, vocabSize, panelWidth) ||
        !makeMatmul(weightTiling, true, false, vocabPitch, panelWidth, numTokens)) {
        return ge::GRAPH_FAILED;
    }
    tilingData.set_largeLogitsTiling(logitsTiling);
    tilingData.set_largeWeightTiling(weightTiling);
    auto* outputTiling = context->GetTilingData<TilingData>();
    if (outputTiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // SyncAll requires all participating cores to be scheduled together.
    if (context->SetScheduleMode(kBatchScheduleMode) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    *outputTiling = tilingData;
    context->SetBlockDim(panels);
    context->SetTilingKey(4);
    context->GetWorkspaceSizes(1)[0] = perPanel * panels + gradientBytes + systemWorkspaceBytes;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling::ChunkLossGradLargeH
