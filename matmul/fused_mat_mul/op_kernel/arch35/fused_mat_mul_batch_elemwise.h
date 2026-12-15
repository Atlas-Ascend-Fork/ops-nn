/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_mat_mul_batch_elemwise.h
 * \brief FusedMatMul BMM add/mul Blaze 组装(TENSOR_LEVEL)——BMM 侧 kernel 独立文件, 对齐 MM 侧
 * fused_mat_mul_elemwise.h 的组装模式. basic/AL1/BL1 全载挂 BlockEpilogueMatmulElemwise; 纯 SK 直连
 * BlockEpilogueMatmulStreamK. batch 寻址: problemShape 第 4 维 + epilogue 的 x3BatchBroadcast.
 * 共享组件(FmmAccTypeSelector/Blaze include 链/MatMulV3BasicTilingData 宏)由 elemwise 头提供.
 */
#pragma once

#include "fused_mat_mul_elemwise.h"

namespace FusedMatMulAdvanced {
// BMM add/mul Blaze assembly (TENSOR_LEVEL): same components as MM but with batch > 1.
// BlockSchedulerMatmulBasic handles (m,n,b) tile distribution; fixpipe_opti kernel has batch-offset GM addressing.
// Template takes LayoutX1/LayoutX2 (types) matching the BMM dispatch convention in fused_mat_mul.cpp.
template <typename AType, typename BType, typename CType, typename BiasType, typename LayoutA, typename LayoutB,
          uint64_t FusedOpType, int8_t InnerPrecise, uint64_t FullLoadMode>
__aicore__ inline void FusedMatMulAddMulBmmKernel(GM_ADDR x1GM, GM_ADDR x2GM, GM_ADDR biasGM, GM_ADDR x3GM, GM_ADDR yGM,
                                                  GM_ADDR workspaceGM, const MatMulV3BasicTilingData& tiling,
                                                  int64_t batchDimAll, int64_t batchX3)
{
    using AccType = typename FmmAccTypeSelector<CType, InnerPrecise>::type;
    using Layout = asc::te::nd_ext_layout_ptn;
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;

    // BMM add/mul asw tiling恒发NO_FULL_LOAD+ON_THE_FLY, policy取值对齐MM在920x上ST验证过的模式.
    using DispatchPolicy = AscendC::Std::conditional_t<
        FullLoadMode == MAT_MUL_B_FULL_LOAD, Blaze::Gemm::MatmulMultiBlockBFullLoad<MAT_MUL_ON_THE_FLY, FusedOpType>,
        AscendC::Std::conditional_t<FullLoadMode == MAT_MUL_A_FULL_LOAD,
                                    Blaze::Gemm::MatmulMultiBlockAFullLoad<MAT_MUL_A_FULL_LOAD, FusedOpType>,
                                    Blaze::Gemm::MatmulMultiBlockFixpipeOpti<MAT_MUL_ON_THE_FLY, FusedOpType>>>;

    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerMatmulBasic<ProblemShape, FullLoadMode, false, true>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType, LayoutA, BType, LayoutB, AccType, Layout,
                                                    BiasType, Layout>;
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueMatmulElemwise<
        DispatchPolicy, CType, AccType, /*FusionSameDomain=*/InnerPrecise == F_INNER_PRECISE_HIGH_PERFORMANCE>;
    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using KernelParams = typename MatmulKernel::Params;

    // splitM: 单AIV架构(MIX_CV_RATIO=1)强制0; 其余沿MM默认双AIV分M.
    constexpr bool dualAiv = Blaze::Gemm::MIX_CV_RATIO == 2U;
    const uint8_t splitM = dualAiv && (FullLoadMode == MAT_MUL_NO_FULL_LOAD ||
                                       AscendC::IsSameType<AccType, float>::value) ?
                               1U :
                               0U;
    // x3/output 复用 FP32 累加器之后的 UB 空间, 累加器 UB 乒乓保持禁用(单缓冲), 对齐 MM 路径.
    static constexpr uint8_t singleUbBuffer = 1U;
    // ubPitchGran恒0: 行距由AccType自然表达, 对齐MM路径.
    constexpr uint32_t ubPitchGran = 0U;

    // BlockMmad::Params布局: al1无workspace(15字段); bl1含workspace/splitM(18字段);
    // fixpipe_opti再加ubPitchGran(19字段), 与MM路径三分支逐字段一致.
    typename BlockMmad::Params mmadParams = {};
    if constexpr (FullLoadMode == MAT_MUL_A_FULL_LOAD) {
        mmadParams = {x1GM,
                      x2GM,
                      nullptr,
                      biasGM,
                      tiling.k,
                      tiling.mL1,
                      tiling.kL1,
                      tiling.baseM,
                      tiling.baseN,
                      tiling.baseK,
                      tiling.l1BufferNum,
                      tiling.l0cDB,
                      tiling.rowStride,
                      splitM,
                      singleUbBuffer};
    } else if constexpr (FullLoadMode == MAT_MUL_B_FULL_LOAD) {
        mmadParams = {
            x1GM,         x2GM,       nullptr,        biasGM,          nullptr,      workspaceGM,  tiling.k,
            tiling.mL1,   tiling.nL1, tiling.kL1,     tiling.baseM,    tiling.baseN, tiling.baseK, tiling.l1BufferNum,
            tiling.l0cDB, splitM,     singleUbBuffer, tiling.rowStride};
    } else {
        mmadParams = {
            x1GM,         x2GM,       nullptr,        biasGM,           nullptr,      workspaceGM,  tiling.k,
            tiling.mL1,   tiling.nL1, tiling.kL1,     tiling.baseM,     tiling.baseN, tiling.baseK, tiling.l1BufferNum,
            tiling.l0cDB, splitM,     singleUbBuffer, tiling.rowStride, ubPitchGran};
    }

    KernelParams params = {
        {tiling.m, tiling.n, tiling.k, batchDimAll}, // batch > 1, 沿problemShape第4维下发
        mmadParams,
        {},
        {tiling.mL1, tiling.nL1, tiling.kL1, tiling.baseM, tiling.baseN, tiling.baseK, tiling.mTailCnt, tiling.nTailCnt,
         tiling.mBaseTailSplitCnt, tiling.nBaseTailSplitCnt, tiling.mTailMain, tiling.nTailMain,
         static_cast<uint8_t>(tiling.mmadParam > 0 ? 1 : 0), static_cast<uint32_t>(tiling.l2CacheDisable),
         tiling.sliceM, tiling.srcNdStride, tiling.innerBatch, tiling.aswWindowLen}};

    // epilogue params: x3 batch broadcast from batchX3
    params.epilogueParams.cGmAddr = yGM;
    params.epilogueParams.x3GmAddr = x3GM;
    params.epilogueParams.x3BatchBroadcast = (batchX3 == 1 && batchDimAll > 1);
    params.epilogueParams.x3M = tiling.m;
    params.epilogueParams.problemShape = params.problemShape;

    MatmulKernel kernel;
    kernel(params);
}

// BMM add/mul streamK Blaze assembly (TENSOR_LEVEL): MM streamK kernel with batch in the problemShape
// 4th dim. The streamK kernel slices A/B/C by curBatchIdx_ (3D layouts) and the epilogue's offsetCGm
// carries bCntIndex * m * n, so both C and x3 addressing are batch-aware; x3 batch broadcast follows
// the same %x3M wrap as the elemwise epilogue. Pure-SK shapes only (tiling pre-filters
// totalTiles <= aicNum / 2 so no DP tiles starve the fused AIV epilogue).
template <typename AType, typename BType, typename CType, typename BiasType, typename LayoutA, typename LayoutB,
          uint64_t FusedOpType, int8_t InnerPrecise, uint64_t L0C2OutMode>
__aicore__ inline void FusedMatMulAddMulBmmStreamKKernel(GM_ADDR x1GM, GM_ADDR x2GM, GM_ADDR biasGM, GM_ADDR x3GM,
                                                         GM_ADDR yGM, GM_ADDR workspaceGM,
                                                         const MatMulV3BasicTilingData& tiling, int64_t batchDimAll,
                                                         int64_t batchX3)
{
    using AccType = typename FmmAccTypeSelector<CType, InnerPrecise>::type;
    using Layout = asc::te::nd_ext_layout_ptn;
    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;
    using DispatchPolicy = Blaze::Gemm::MatmulMultiBlockWithStreamK<
        static_cast<Blaze::Gemm::MatMulL0C2Out>(L0C2OutMode), FusedOpType>;
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerMatmulStreamK<ProblemShape>;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<DispatchPolicy, AType, LayoutA, BType, LayoutB, float, Layout,
                                                    BiasType, Layout>;
    // streamK: 直连基类, 第4参传融合域判断.
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueMatmulStreamK<
        float, CType, DispatchPolicy, AscendC::IsSameType<AccType, CType>::value>;
    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using KernelParams = typename MatmulKernel::Params;

    KernelParams params = {{tiling.m, tiling.n, tiling.k, batchDimAll},
                           {x1GM, x2GM, nullptr, biasGM, nullptr, workspaceGM, tiling.mL1, tiling.nL1, tiling.kL1,
                            tiling.baseM, tiling.baseN, tiling.baseK, tiling.l1BufferNum, tiling.l0cDB},
                           {},
                           {tiling.usedCoreNum, tiling.baseM, tiling.baseN, tiling.baseK, tiling.skSingleCoreK,
                            tiling.kL1, static_cast<uint8_t>(tiling.mmadParam > 0 ? 1 : 0),
                            static_cast<uint32_t>(tiling.l2CacheDisable), tiling.aswWindowLen}};
    // epilogue params: x3三件套随基类Params下发, windowLen由streamK kernel侧填充
    params.epilogueParams.cGmAddr = yGM;
    params.epilogueParams.workspaceGmAddr = workspaceGM;
    params.epilogueParams.x3GmAddr = x3GM;
    params.epilogueParams.x3BatchBroadcast = (batchX3 == 1 && batchDimAll > 1);
    params.epilogueParams.x3M = tiling.m;

    MatmulKernel kernel;
    kernel(params);
}
} // namespace FusedMatMulAdvanced
