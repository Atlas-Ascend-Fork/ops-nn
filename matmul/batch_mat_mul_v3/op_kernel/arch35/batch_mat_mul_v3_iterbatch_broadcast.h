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

#include "blaze/gemm/kernel/kernel_universal.h"
#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/block/block_scheduler_iterbatch_broadcast.h"
#include "blaze/gemm/policy/dispatch_policy.h"

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class A_LAYOUT, class B_LAYOUT, class C_LAYOUT,
          bool A_BC, bool B_BC>
__aicore__ inline void BatchMatMulIterBatchBroadcastKernel(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR cGM,
                                                           GM_ADDR workspaceGM,
                                                           const BatchMatMulV3BroadcastBasicTilingData& tilingData)
{
    using AType = A_TYPE;
    using BType = B_TYPE;
    using BiasType = BIAS_TYPE;
    using OutType = C_TYPE;

    using LayoutA = A_LAYOUT;
    using LayoutB = B_LAYOUT;
    using LayoutC = C_LAYOUT;
    using LayoutBias = LayoutC;

    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;

    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerIterBatchBroadcast<ProblemShape>;

    using DispatchPolicy = Blaze::Gemm::MatmulIterBatchBroadcast<A_BC, B_BC>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType, LayoutA, BType, LayoutB, OutType, LayoutC,
                                                    BiasType, LayoutBias>;

    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueEmpty;

    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename MatmulKernel::Params;
    using SchedulerParams = typename BlockScheduler::Params;

    SchedulerParams schParams = {tilingData.matMulTilingData.baseM,
                                 tilingData.matMulTilingData.baseN,
                                 tilingData.matMulTilingData.baseK,
                                 tilingData.iterBatchL1,
                                 tilingData.iterBatchL0,
                                 tilingData.broadcastAxisA,
                                 tilingData.broadcastAxisB,
                                 tilingData.aBatchDim0,
                                 tilingData.aBatchDim1,
                                 tilingData.aBatchDim2,
                                 tilingData.aBatchDim3,
                                 tilingData.bBatchDim0,
                                 tilingData.bBatchDim1,
                                 tilingData.bBatchDim2,
                                 tilingData.bBatchDim3,
                                 tilingData.cBatchDim0,
                                 tilingData.cBatchDim1,
                                 tilingData.cBatchDim2,
                                 tilingData.cBatchDim3,
                                 tilingData.matMulTilingData.mmadParam,
                                 tilingData.aBatchDim4,
                                 tilingData.bBatchDim4,
                                 tilingData.cBatchDim4,
                                 tilingData.aBatchDim5,
                                 tilingData.bBatchDim5,
                                 tilingData.cBatchDim5};

    Params params = {
        {tilingData.matMulTilingData.m, tilingData.matMulTilingData.n, tilingData.matMulTilingData.k,
         tilingData.batchDimAll},
        {aGM, bGM, cGM, biasGM, nullptr, nullptr, static_cast<uint64_t>(tilingData.matMulTilingData.m),
         static_cast<uint64_t>(tilingData.matMulTilingData.n), static_cast<uint64_t>(tilingData.matMulTilingData.k),
         static_cast<uint64_t>(tilingData.matMulTilingData.baseM),
         static_cast<uint64_t>(tilingData.matMulTilingData.baseN),
         static_cast<uint64_t>(tilingData.matMulTilingData.baseK), static_cast<uint64_t>(tilingData.iterBatchL1),
         static_cast<uint64_t>(tilingData.iterBatchL0), false, false},
        {},
        schParams};

    MatmulKernel mm;
    mm(params);
}
