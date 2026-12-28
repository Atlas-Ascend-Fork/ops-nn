/**
 * Copyright (c) 2026 sohnkee and dhltat.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file confusion_matrix_ladder.cpp
 * \brief ConfusionMatrixLadder 算子 kernel 入口
 */

#include "confusion_matrix_ladder.h"

template <uint32_t schMode>
__global__ __aicore__ void confusion_matrix_ladder(GM_ADDR labels, GM_ADDR predictions, GM_ADDR weights, GM_ADDR y,
                                                   GM_ADDR workspace, GM_ADDR tiling)
{
    // All specialized paths, including the direct sparse path, execute on AIV.
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(ConfusionMatrixLadderTilingData);
#if TILING_KEY_VAR == CONFUSIONMATRIXLADDER_TPL_SCH_MODE_6
    const __gm__ ConfusionMatrixLadderTilingData*
        tilingData = reinterpret_cast<const __gm__ ConfusionMatrixLadderTilingData*>(tiling);
    const uint64_t packedShape = static_cast<uint64_t>(tilingData->blockFactor);
    NsConfusionMatrixLadder::ConfusionMatrixLadder op;
    op.InitAtomicSparse(labels, predictions, y, static_cast<int64_t>(static_cast<uint16_t>(packedShape)),
                        static_cast<int64_t>(static_cast<uint16_t>(packedShape >> 16U)));
    op.ProcessAtomicSparse(static_cast<uint64_t>(static_cast<uint16_t>(packedShape >> 32U)));
#elif TILING_KEY_VAR == CONFUSIONMATRIXLADDER_TPL_SCH_MODE_0
    if (AscendC::GetBlockIdx() != 0) {
        return;
    }
    const __gm__ ConfusionMatrixLadderTilingData*
        tilingData = reinterpret_cast<const __gm__ ConfusionMatrixLadderTilingData*>(tiling);
    NsConfusionMatrixLadder::ProcessTinyInt32NoWeight(labels, predictions, y,
                                                      static_cast<uint32_t>(tilingData->totalNum),
                                                      static_cast<uint32_t>(tilingData->numClasses));
#elif TILING_KEY_VAR == CONFUSIONMATRIXLADDER_TPL_SCH_MODE_2
    if (AscendC::GetBlockIdx() != 0) {
        return;
    }
    GET_TILING_DATA_WITH_STRUCT(ConfusionMatrixLadderTilingData, tilingData, tiling);
    NsConfusionMatrixLadder::ProcessTinyInt32WeightInt32(labels, predictions, weights, y, &tilingData);
#elif TILING_KEY_VAR == CONFUSIONMATRIXLADDER_TPL_SCH_MODE_3
    if (AscendC::GetBlockIdx() != 0) {
        return;
    }
    GET_TILING_DATA_WITH_STRUCT(ConfusionMatrixLadderTilingData, tilingData, tiling);
    NsConfusionMatrixLadder::ProcessTinyInt64WeightFloat(labels, predictions, weights, y, &tilingData);
#elif TILING_KEY_VAR == CONFUSIONMATRIXLADDER_TPL_SCH_MODE_4
    if (AscendC::GetBlockIdx() >= 3) {
        return;
    }
    const __gm__ ConfusionMatrixLadderTilingData*
        tilingData = reinterpret_cast<const __gm__ ConfusionMatrixLadderTilingData*>(tiling);
    NsConfusionMatrixLadder::ProcessC3VectorHistogram<false>(labels, predictions, y,
                                                             static_cast<uint64_t>(tilingData->totalNum));
#elif TILING_KEY_VAR == CONFUSIONMATRIXLADDER_TPL_SCH_MODE_5
    if (AscendC::GetBlockIdx() >= 3) {
        return;
    }
    const __gm__ ConfusionMatrixLadderTilingData*
        tilingData = reinterpret_cast<const __gm__ ConfusionMatrixLadderTilingData*>(tiling);
    NsConfusionMatrixLadder::ProcessC3VectorHistogram<true>(labels, predictions, y,
                                                            static_cast<uint64_t>(tilingData->totalNum));
#else
    GET_TILING_DATA_WITH_STRUCT(ConfusionMatrixLadderTilingData, tilingData, tiling);
    NsConfusionMatrixLadder::ConfusionMatrixLadder op;
    op.Init(labels, predictions, weights, y, &tilingData);
    op.Process();
#endif
}
