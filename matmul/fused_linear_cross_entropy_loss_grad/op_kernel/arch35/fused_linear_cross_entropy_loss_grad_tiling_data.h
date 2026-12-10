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
 * \file fused_linear_cross_entropy_loss_grad_tiling_data.h
 * \brief Shared host/device tiling data for fused_linear_cross_entropy_loss_grad.
 *
 * Filled by host via the kernel-side overload of MatmulApiTiling::GetTiling and
 * passed to Matmul::Init by stack pointer (tiling metadata must never go via UB/L1).
 */

#ifndef FUSED_LINEAR_CROSS_ENTROPY_LOSS_GRAD_TILING_DATA_H
#define FUSED_LINEAR_CROSS_ENTROPY_LOSS_GRAD_TILING_DATA_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

using FlcegTCubeTiling = AscendC::tiling::TCubeTiling;

constexpr uint32_t FLCEG_STRIPES_PER_WAVE = 2;

#pragma pack(push, 8)
struct alignas(8) FusedLinearCrossEntropyLossGradTilingData {
    int64_t tokenCount; // Token count (BT=0 empty tensor allowed)
    int64_t vocabSize;  // Vocab shard size
    int64_t hiddenDim;  // Hidden dim (H=0 empty output allowed)
    // Target mask layout: 1 = uint8 bitmap (LSB-first unpacking), 0 = bool per-element
    uint32_t maskIsBitmap;
    uint32_t blockDim; // Core group count, obtained at runtime (never hardcode)
    // Stage 2 Vector: U = (P - onehot * (1 - maskBit)) * grad (subtract first, then multiply)
    uint32_t updateRowTile;  // Row tile (16; <=32 due to 2D strided DataCopy blockCount limit)
    uint32_t updateColTile;  // Col tile (host adaptive, 16-aligned)
    uint32_t updateRowCount; // ceil(BT / updateRowTile)
    uint32_t updateRowTail;
    uint32_t updateColCount; // ceil(V / updateColTile)
    uint32_t updateColTail;
    uint32_t updateTotalTileCount; // updateRowCount * updateColCount
    // Stage 3 dual backward GEMMs (K not split across cores, enAtomic=0, FP32 L0C accumulation)
    FlcegTCubeTiling inputGradTiling;  // SetShape(M=BT, N=H, K=V): A=updateMatrix (transA=false), B=weight
    FlcegTCubeTiling weightGradTiling; // SetShape(M=V, N=H, K=BT): A=U (transA=true), B=input
    FlcegTCubeTiling
        logitsRecomputeTiling;         // memSave only: SetShape(M=stripeRowCount, N=V, K=H): A=input, B=weight (transB)
    uint32_t inputGradTotalBlockCount; // inputGradMBlockCount * inputGradNBlockCount
    uint32_t weightGradTotalBlockCount; // weightGradMBlockCount * weightGradNBlockCount
    uint32_t inputGradMBlockCount;      // ceil(BT / inputGradTiling.singleCoreM)
    uint32_t inputGradNBlockCount;      // ceil(H / inputGradTiling.singleCoreN)
    uint32_t weightGradMBlockCount;     // ceil(V / weightGradTiling.singleCoreM)
    uint32_t weightGradNBlockCount;     // ceil(H / weightGradTiling.singleCoreN)
    int32_t inputGradTailM;
    int32_t inputGradTailN;
    int32_t weightGradTailM;
    int32_t weightGradTailN;
    // Stage 1 logitsRecompute GEMM stripes (memSave mode only; zero in high-perf mode)
    uint32_t stripeRowCount; // Rows per stripe (128; 16-aligned, >= updateRowTile, multiple of updateRowTile)
    uint32_t stripeCount;    // ceil(BT / R)
    uint32_t waveCount;      // ceil(stripeCount / 2), double-buffer slots (slot = stripe % 2)
    uint32_t logitsRecomputeMBlockCount; // ceil(R / logitsRecomputeTiling.singleCoreM)
    uint32_t logitsRecomputeNBlockCount; // ceil(V / logitsRecomputeTiling.singleCoreN)
    // Workspace layout (GM, host computed, 32B aligned); logits slots sit right after U
    int64_t workspaceUpdateMatrixSize; // Update matrix size: BT * V * sizeof(inDtype); 0 when BT=0
};
#pragma pack(pop)

#endif // FUSED_LINEAR_CROSS_ENTROPY_LOSS_GRAD_TILING_DATA_H
