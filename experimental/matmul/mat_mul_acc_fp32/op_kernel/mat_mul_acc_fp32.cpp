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
 * \file mat_mul_acc_fp32.cpp
 * \brief MatMulAccFp32 -- a MatMul whose first-class output is the fp32 accumulator.
 *
 *   acc[M, N] = a[M, K] @ b[K, N]       fp16 in, fp32 out
 *
 * How it stays generic: SetOrgShape / SetSingleShape are driven purely
 * by the tiling's (M, N, K), so one compiled binary serves three different K
 * regimes -- K=7C (a dilated convolution expanded to a GEMM), K=C (a pointwise
 * convolution) and K=2*stride*C_in (a strided down convolution) -- with no
 * recompile and no per-shape template instantiation.
 *
 * enAtomic=0: every (m, n) tile is written exactly once by exactly one core, so a
 * plain store is correct and avoids the atomic-add cost.
 *
 * KFC note: a "KFC" (kernel function call) matmul runs the whole GEMM from one
 * AIV sub-block client; GetBlockIdx() is the AIV index (2*aic + sub), so the AIC
 * core index is /2. Sub-block 1 shares the same AIC server and must return
 * immediately or the work is dispatched twice.
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "mat_mul_acc_fp32_tiling_data.h"

using namespace AscendC;

using AType = MatmulType<TPosition::GM, CubeFormat::ND, half>;
using BType = MatmulType<TPosition::GM, CubeFormat::ND, half>; // B stored [K, N]
using CType = MatmulType<TPosition::GM, CubeFormat::ND, float>;
using BiasType = MatmulType<TPosition::GM, CubeFormat::ND, float>;

constexpr MatmulConfig MDL_CFG = GetMDLConfig(true, false, 0, false, false, false, true);

namespace {

struct MatMulAccFp32Kernel {
    __aicore__ inline MatMulAccFp32Kernel(TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR aRaw, GM_ADDR bRaw, GM_ADDR accRaw, GM_ADDR wsRaw,
                                const MatMulAccFp32TilingData* td)
    {
        m_ = td->m;
        k_ = td->k;
        n_ = td->n;
        blockDim_ = td->blockDim;
        mTotalCnt_ = td->mTotalCnt;
        nTotalCnt_ = td->nTotalCnt;
        mBaseTail_ = td->mBaseTail;
        nBaseTail_ = td->nBaseTail;
        singleCoreM_ = td->cubeTiling.singleCoreM;
        singleCoreN_ = td->cubeTiling.singleCoreN;

        aGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(aRaw), static_cast<int64_t>(m_) * k_);
        bGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bRaw), static_cast<int64_t>(k_) * n_);
        accGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(accRaw), static_cast<int64_t>(m_) * n_);
        aicCoreNum_ = blockDim_;
        (void)wsRaw;
    }

    __aicore__ inline void Process()
    {
        // Only sub-block 0's AIV drives the matmul client (see header note).
        if (GetSubBlockIdx() == 1) {
            return;
        }
        const int32_t K = k_;
        const int32_t N = n_;
        const int32_t sM = singleCoreM_;
        const int32_t sN = singleCoreN_;

        const int32_t coreIdx = GetBlockIdx() / 2;
        // Guard cores beyond the real tile grid: when M is small the tiling may
        // report usedCore == aicNum while fewer [mTotalCnt * nTotalCnt] tiles
        // exist; an unguarded core would overrun GM.
        const int32_t totalTiles = mTotalCnt_ * nTotalCnt_;
        if (coreIdx >= static_cast<int32_t>(aicCoreNum_) || coreIdx >= totalTiles) {
            return;
        }
        const int32_t mIdx = coreIdx % mTotalCnt_;
        const int32_t nIdx = coreIdx / mTotalCnt_;
        const int32_t m0 = mIdx * sM;
        const int32_t n0 = nIdx * sN;
        const int32_t curM = (mIdx == mTotalCnt_ - 1) ? mBaseTail_ : sM;
        const int32_t curN = (nIdx == nTotalCnt_ - 1) ? nBaseTail_ : sN;

        // orgN stays the full row width N: it is the row pitch B and acc are stored with, not an extent.
        // The per-core extent is (curM, curN) -- curN, not N, because when the N axis is split this core
        // owns one N tile starting at n0 and must neither read past its own tile nor write another's.
        mm_.SetOrgShape(curM, N, K);
        mm_.SetSingleShape(curM, curN, K);
        mm_.SetTensorA(aGm_[static_cast<int64_t>(m0) * K]);
        mm_.SetTensorB(bGm_[static_cast<int64_t>(n0)]);
        mm_.IterateAll(accGm_[static_cast<int64_t>(m0) * N + n0], /*enAtomic=*/0);
        mm_.End();
    }

    TPipe* pipe_;
    matmul::Matmul<AType, BType, CType, BiasType, MDL_CFG> mm_;

    int32_t m_;
    int32_t k_;
    int32_t n_;
    int32_t blockDim_;
    int32_t mTotalCnt_;
    int32_t nTotalCnt_;
    int32_t mBaseTail_;
    int32_t nBaseTail_;
    int32_t singleCoreM_;
    int32_t singleCoreN_;
    int64_t aicCoreNum_;

    GlobalTensor<half> aGm_;
    GlobalTensor<half> bGm_;
    GlobalTensor<float> accGm_;
};

} // namespace

extern "C" __global__ __aicore__ void mat_mul_acc_fp32(GM_ADDR a, GM_ADDR b, GM_ADDR acc, GM_ADDR workspace,
                                                       GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MatMulAccFp32TilingData);
    GET_TILING_DATA_WITH_STRUCT(MatMulAccFp32TilingData, tiling_data, tiling);
    const MatMulAccFp32TilingData* __restrict tilingData = &tiling_data;

    GM_ADDR userWs = GetUserWorkspace(workspace);
    (void)userWs;

    TPipe pipe;
    MatMulAccFp32Kernel op(&pipe);
    REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), op.mm_, &tilingData->cubeTiling);
    op.Init(a, b, acc, userWs, tilingData);
    op.Process();
}
