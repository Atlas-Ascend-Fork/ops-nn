/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file batch_mat_mul_v3_asw_broadcast.h
 * \brief
 */
#ifndef BATCH_MAT_MUL_ASW_BROADCAST_TENSORAPI_H
#define BATCH_MAT_MUL_ASW_BROADCAST_TENSORAPI_H

#include "blaze/gemm/kernel/kernel_universal.h"
#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/block/block_scheduler_matmul_basic.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "blaze/gemm/utils/layout_utils.h"

namespace BatchMatMulV3Advanced {

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class A_LAYOUT, class B_LAYOUT, class C_LAYOUT,
          uint64_t FULL_LOAD_MODE = 0, uint64_t FUSED_OP_TYPE = 0>
__aicore__ inline void BatchMatMulBroadcastKernel(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR cGM,
                                                  GM_ADDR workspaceGM,
                                                  const BatchMatMulV3BroadcastBasicTilingData& tilingData)
{
    // 定义矩阵的类型和布局
    using AType = A_TYPE;
    using BType = B_TYPE;
    using BiasType = BIAS_TYPE;
    using OutType = C_TYPE;

    using LayoutA = A_LAYOUT;
    using LayoutB = B_LAYOUT;
    using LayoutC = C_LAYOUT;
    using LayoutBias = LayoutC;

    // 定义shape的形状，tuple保存 m n k batch
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;

    static constexpr bool isFp32 = (AscendC::Std::is_same_v<BType, float>);
    static constexpr bool isNDFormat = !(Blaze::Gemm::IsWeightNz<LayoutB>::value);
    // 定义scheduler类型
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerMatmulBasic<ProblemShape, FULL_LOAD_MODE, isFp32,
                                                                         isNDFormat>;
    // 定义MMAD类型
    using DispatchPolicy = Blaze::Gemm::MatmulMultiBlockBasic<FULL_LOAD_MODE, FUSED_OP_TYPE,
                                                              Blaze::Gemm::KernelMmadMultiBlockBmmBroadcast>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType, LayoutA, BType, LayoutB, OutType, LayoutC,
                                                    BiasType, LayoutBias>;

    // 定义BlockEpilogue类型
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueEmpty;

    // 定义Kernel类型
    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename MatmulKernel::Params;
    Params params = {
        {tilingData.matMulTilingData.m, tilingData.matMulTilingData.n, tilingData.matMulTilingData.k,
         tilingData.batchDimAll}, // problemShape
        {aGM, bGM, cGM, biasGM, nullptr, nullptr, tilingData.matMulTilingData.mL1, tilingData.matMulTilingData.nL1,
         tilingData.matMulTilingData.kL1, tilingData.matMulTilingData.baseM, tilingData.matMulTilingData.baseN,
         tilingData.matMulTilingData.baseK, tilingData.matMulTilingData.l1BufferNum, tilingData.matMulTilingData.l0cDB,
         nullptr},                                                         // blockMmad args
        {},                                                                // blockEpilogue args
        {tilingData.matMulTilingData.mL1, tilingData.matMulTilingData.nL1, // blockScheduler args
         tilingData.matMulTilingData.kL1, tilingData.matMulTilingData.baseM, tilingData.matMulTilingData.baseN,
         tilingData.matMulTilingData.baseK, tilingData.matMulTilingData.mTailCnt, tilingData.matMulTilingData.nTailCnt,
         tilingData.matMulTilingData.mBaseTailSplitCnt, tilingData.matMulTilingData.nBaseTailSplitCnt,
         tilingData.matMulTilingData.mTailMain, tilingData.matMulTilingData.nTailMain,
         tilingData.matMulTilingData.mmadParam, static_cast<uint32_t>(tilingData.matMulTilingData.l2CacheDisable),
         tilingData.matMulTilingData.sliceM, tilingData.matMulTilingData.srcNdStride,
         tilingData.matMulTilingData.innerBatch, tilingData.matMulTilingData.aswWindowLen},
        {tilingData.aBatchDim0, tilingData.bBatchDim0, tilingData.aBatchDim1, tilingData.bBatchDim1,
         tilingData.cBatchDim1, tilingData.aBatchDim2, tilingData.bBatchDim2, tilingData.cBatchDim2,
         tilingData.aBatchDim3, tilingData.bBatchDim3, tilingData.cBatchDim3, tilingData.biasBatchDimAll,
         tilingData.aBatchDim4, tilingData.bBatchDim4, tilingData.cBatchDim4, tilingData.aBatchDim5,
         tilingData.bBatchDim5, tilingData.cBatchDim5}};
    MatmulKernel mm;
    mm(params);
}
} // namespace BatchMatMulV3Advanced
#endif
