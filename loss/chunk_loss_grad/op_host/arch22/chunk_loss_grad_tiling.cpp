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
namespace optiling {
namespace {
bool IsSingleWindowShape(int64_t numTokens, int64_t hiddenDim, int64_t vocabSize)
{
    if (numTokens < 128 || hiddenDim < 128) {
        return false;
    }
    return (numTokens <= 512 && hiddenDim <= 8192 && vocabSize >= 1024) ||
           (numTokens <= 4096 && hiddenDim <= 1024 && vocabSize >= 256);
}

} // namespace
static ge::graphStatus Tiling(gert::TilingContext* context)
{
    // Kernel packing keeps all three Cube dimensions aligned for tail windows.
    if (context && context->GetInputShape(0) && context->GetInputShape(1)) {
        const auto& hiddenShape = context->GetInputShape(0)->GetStorageShape();
        const auto& weightShape = context->GetInputShape(1)->GetStorageShape();
        if (hiddenShape.GetDimNum() == 2 && weightShape.GetDimNum() == 2 &&
            ChunkLossGradLargeH::IsLargeHiddenSmallVocab(hiddenShape[0], hiddenShape[1], weightShape[0])) {
            // An unsupported platform or Matmul tiling falls back to the generic routes.
            const auto largeResult = ChunkLossGradLargeH::BuildLargeHiddenTiling<ChunkLossGradArch22TilingData>(
                context);
            if (largeResult == ge::GRAPH_SUCCESS) {
                return largeResult;
            }
        }
        if (hiddenShape.GetDimNum() == 2 && weightShape.GetDimNum() == 2 &&
            IsSingleWindowShape(hiddenShape[0], hiddenShape[1], weightShape[0])) {
            const uint64_t window = (uint64_t(hiddenShape[0]) + 127) / 128 * 128;
            const uint64_t hiddenPitch = (uint64_t(hiddenShape[1]) + 127) / 128 * 128;
            const auto result = BuildChunkLossGradTiling<ChunkLossGradArch22TilingData, 512, 128>(context, window,
                                                                                                  hiddenPitch);
            if (result == ge::GRAPH_SUCCESS) {
                context->SetTilingKey(1);
                return result;
            }
            // Retain the existing resource-compatible route if a platform
            // cannot construct the larger Cube tile.
        }
    }
    return BuildChunkLossGradTiling<ChunkLossGradArch22TilingData, 32, 128>(context, 0, 0, true);
}
IMPL_OP_OPTILING(ChunkLossGrad).Tiling(Tiling).TilingParse<ChunkLossGradCompileInfo>(ParseChunkLossGrad);
} // namespace optiling
