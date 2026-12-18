/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file mat_mul_emu_bf16x9_kernel.h
 * \brief FP32高精度emulated BF16x9模板(arch3510, MIX 1:2): AIV拆分 -> wks GM -> AIC 9路mmad -> wks GM -> AIV合并;
 *        转置由传入的布局编译期推导, scheduler的transA/transB与之同源
 */
#pragma once

#include "blaze/gemm/policy/dispatch_policy.h"
#include "blaze/epilogue/block/block_epilogue_fp32_emu_bf16.h"
#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/block/block_scheduler_matmul_fp32_emu_bf16.h"
#include "blaze/gemm/kernel/kernel_universal.h"
#include "blaze/gemm/utils/layout_utils.h"

namespace MatmulV3Advanced {

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class A_LAYOUT, class B_LAYOUT, class C_LAYOUT>
__aicore__ inline void MatMulEmuBf16x9Kernel(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR cGM, GM_ADDR workspaceGM,
                                             const MatMulEmuBf16x9TilingData& tilingData)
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

    // 转置由布局推导(与BlockMmad内的TRANS_A/TRANS_B同源)
    static constexpr bool isTransA = Blaze::Gemm::IsTrans<LayoutA>::value;
    static constexpr bool isTransB = Blaze::Gemm::IsTrans<LayoutB>::value;

    // 定义scheduler类型
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerMatmulFp32EmuBf16<ProblemShape>;

    // 定义MMAD类型
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<Blaze::Gemm::MatmulFp32EmuBf16Policy, AType, LayoutA, BType,
                                                    LayoutB, OutType, LayoutC, BiasType, LayoutBias>;

    // 定义BlockEpilogue类型(AIV合并epilogue: wks GM累加链按scale桶精确合并后写C)
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueFp32EmuBf16<Blaze::Gemm::MatmulFp32EmuBf16Policy>;

    // 定义Kernel类型
    using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename MatmulKernel::Params;
    Params params = {
        {tilingData.m, tilingData.n, tilingData.k, 1}, // shape
        (tilingData.hasBias != 0) ? biasGM : nullptr,  // bias
        {tilingData.baseM,
         tilingData.baseN,
         tilingData.kL1,
         tilingData.mCnt,
         tilingData.nCnt,
         tilingData.kCnt,
         tilingData.mTail,
         tilingData.nTail,
         tilingData.kTail,
         tilingData.kLen,
         tilingData.kLastLen,
         tilingData.gCnt,
         tilingData.accCnt,
         tilingData.chunkSegs,
         tilingData.lastChunkSegs,
         tilingData.teA,
         tilingData.teB,
         tilingData.teC,
         tilingData.gSpan,
         tilingData.chainSpan,
         tilingData.compStrideA,
         tilingData.compStrideB,
         tilingData.stripRows,
         tilingData.stripElems,
         tilingData.lastStrip0Rows,
         tilingData.lastStrip1Rows,
         tilingData.offA0,
         tilingData.offB0,
         isTransA,
         isTransB},              // scheduler params(转置由布局编译期推导)
        {aGM, bGM, workspaceGM}, // prologue args
        {workspaceGM, nullptr, tilingData.baseM, tilingData.baseN, tilingData.kL1, tilingData.baseK, tilingData.stepK,
         tilingData.accCnt, tilingData.teA, tilingData.teB, tilingData.compStrideA, tilingData.compStrideB,
         tilingData.offAcc0, tilingData.offAcc1, tilingData.offAcc2}, // mmad args(bias由kernel回填)
        {workspaceGM, cGM, tilingData.baseN, tilingData.stripRows, tilingData.gCnt, tilingData.accCnt,
         tilingData.chunkCount, tilingData.lastChunkCount, tilingData.gSpan, tilingData.chainSpan, tilingData.offAcc0,
         tilingData.offAcc1, tilingData.offAcc2}}; // epilogue args
    MatmulKernel mm;
    mm(params);
}
} // namespace MatmulV3Advanced
