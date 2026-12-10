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
 * \file fused_linear_cross_entropy_loss_grad.cpp
 * \brief fused_linear_cross_entropy_loss_grad Ascend 950 (arch35) kernel entry.
 *
 * Single entry with three-stage orchestration: highPerf mode runs vector update
 * chain -> SyncAll -> inputGrad/weightGrad dual GEMMs; memSave mode adds a logitsRecompute GEMM
 * prologue orchestrated per wave over logits double-buffer slots
 * (slot = stripe % 2): logitsRecompute GEMM -> SyncAll (slots ready) -> vector consume ->
 * SyncAll (slots reusable; last wave doubles as the stage 2->3 barrier).
 * The AIC runs the KfcServer loop for the GEMMs; AIV clients drive requests
 * and run the vector stage. H==0 returns immediately; BT==0 fills
 * weightGradOut [V,H] with zeros (sum over zero rows).
 */

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "fused_linear_cross_entropy_loss_grad_tiling_key.h"
#include "fused_linear_cross_entropy_loss_grad_tiling_data.h"
#include "fused_linear_cross_entropy_loss_grad_stage_vector.h"
#include "fused_linear_cross_entropy_loss_grad_stage_gemm.h"

using namespace AscendC;

namespace {

constexpr uint32_t FLCEG_ZERO_BUF_BYTES = 4096;

// BT=0 shortcut: weightGradOut [V,H] is the all-zero sum over zero rows
template <typename TIn>
__aicore__ inline void FlcegZeroWeightGradOut(const FusedLinearCrossEntropyLossGradTilingData* __restrict tilingData,
                                              TPipe* pipe, GM_ADDR weightGradOut)
{
    const uint32_t blockDim = tilingData->blockDim;
    if (blockDim == 0) {
        return;
    }
    const int64_t totalElems = tilingData->vocabSize * tilingData->hiddenDim;
    // Split [elemStart, elemEnd) in element space over the AIV global core id domain:
    // chunks stay exactly disjoint and gapless, whereas byte-space floor rounding
    // could overlap or leave 1-byte holes (breaking the all-zero contract).
    const int64_t taskRation = GetTaskRation(); // AIV side returns per-group AIV count under MIX (AIC side is always 1)
    const uint32_t aivStride = blockDim * static_cast<uint32_t>(taskRation > 0 ? taskRation : 1);
    const int64_t elemStart = static_cast<int64_t>(GetBlockIdx()) * totalElems / aivStride;
    const int64_t elemEnd = static_cast<int64_t>(GetBlockIdx() + 1) * totalElems / aivStride;
    if (elemEnd <= elemStart) {
        return;
    }
    GlobalTensor<TIn> wgradGm;
    wgradGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(weightGradOut));
    TBuf<> zeroBuf;
    pipe->InitBuffer(zeroBuf, FLCEG_ZERO_BUF_BYTES);
    LocalTensor<TIn> zeroUb = zeroBuf.GetWithOffset<TIn>(FLCEG_ZERO_BUF_BYTES / sizeof(TIn), 0);
    Duplicate(zeroUb, static_cast<TIn>(0), FLCEG_ZERO_BUF_BYTES / sizeof(TIn));
    // No AllocMutexID/Mutex intrinsics in this CANN version; keep SetFlag/WaitFlag
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0); // V->MTE3 event: MTE3 must not read the zero block before V finishes
    const int64_t chunkElemsMax = static_cast<int64_t>(FLCEG_ZERO_BUF_BYTES / sizeof(TIn));
    for (int64_t off = elemStart; off < elemEnd;) {
        const int64_t chunkElems = (elemEnd - off) >= chunkElemsMax ? chunkElemsMax : (elemEnd - off);
        const uint32_t chunkBytes = static_cast<uint32_t>(chunkElems * static_cast<int64_t>(sizeof(TIn)));
        DataCopyExtParams zeroParams{1, chunkBytes, 0, 0, 0};
        DataCopyPad(wgradGm[off], zeroUb, zeroParams);
        off += chunkElems;
    }
    // Only the MTE3 drain needs serialization; use a fine-grained PIPE_MTE3 barrier
    PipeBarrier<PIPE_MTE3>();
}

} // namespace

template <uint64_t T_IDX, uint64_t T_IN, uint64_t MODE>
__global__ __aicore__ void fused_linear_cross_entropy_loss_grad(GM_ADDR grad, GM_ADDR input, GM_ADDR weight,
                                                                GM_ADDR targetMask, GM_ADDR maskedTarget,
                                                                GM_ADDR logitsMaxOptional, GM_ADDR sumExpLogitsOptional,
                                                                GM_ADDR softmaxOptional, GM_ADDR inputGradOut,
                                                                GM_ADDR weightGradOut, GM_ADDR workspace,
                                                                GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2); // Device core ratio AIC:AIV = 1:2
    REGISTER_TILING_DEFAULT(FusedLinearCrossEntropyLossGradTilingData);
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    __gm__ uint8_t* userWorkspace = GetUserWorkspace(workspace);

    // Boundary shortcuts
    if (tilingData.hiddenDim == 0) {
        return;
    }
    if (tilingData.tokenCount == 0) {
        if ASCEND_IS_AIV {
            FlcegZeroWeightGradOut<DTYPE_INPUT>(&tilingData, &pipe, weightGradOut);
        }
        return;
    }

    if constexpr (MODE == FLCEG_MODE_HIGH_PERF) {
        // REGIST_MATMUL_OBJ starts the KfcServer loop on AIC; AIV continues as the client
        NsFusedLinearCrossEntropyLossGrad::FlcegGemmStage<DTYPE_INPUT> gemmStage;
        gemmStage.Init(&tilingData, userWorkspace, input, weight, inputGradOut, weightGradOut);
        REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), gemmStage.inputGradMm_, &tilingData.inputGradTiling,
                          gemmStage.weightGradMm_, &tilingData.weightGradTiling);

        if ASCEND_IS_AIV {
            NsFusedLinearCrossEntropyLossGrad::FlcegVectorStage<DTYPE_INPUT, DTYPE_MASKED_TARGET> vecStage;
            vecStage.Init(&tilingData, &pipe, softmaxOptional, grad, targetMask, maskedTarget, logitsMaxOptional,
                          sumExpLogitsOptional, userWorkspace);
            vecStage.ProcessHighPerf();
        }
        // Stage 2->3 barrier (AIC is inside the server loop, so SyncAll is AIV-only)
        SyncAll();
        if ASCEND_IS_AIV {
            gemmStage.ProcessDualGemm();
        }
    } else {
        // MODE == MEM_SAVE: logitsRecompute GEMM prologue + softmax rebuild + dual GEMMs
        NsFusedLinearCrossEntropyLossGrad::FlcegGemmStage<DTYPE_INPUT> gemmStage;
        gemmStage.Init(&tilingData, userWorkspace, input, weight, inputGradOut, weightGradOut);
        REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), gemmStage.logitsRecomputeMm_, &tilingData.logitsRecomputeTiling,
                          gemmStage.inputGradMm_, &tilingData.inputGradTiling, gemmStage.weightGradMm_,
                          &tilingData.weightGradTiling);

        if ASCEND_IS_AIV {
            NsFusedLinearCrossEntropyLossGrad::FlcegVectorStage<DTYPE_INPUT, DTYPE_MASKED_TARGET> vecStage;
            vecStage.Init(&tilingData, &pipe, softmaxOptional, grad, targetMask, maskedTarget, logitsMaxOptional,
                          sumExpLogitsOptional, userWorkspace);
            // Wave loop over double-buffer slots; all AIVs run the same number of waves
            const uint32_t waveCount = tilingData.waveCount;
            for (uint32_t w = 0; w < waveCount; w++) {
                gemmStage.ProcessFwdWave(w);
                SyncAll(); // Slots fully written and GM-visible
                vecStage.ProcessMemSaveWave(w);
                SyncAll(); // Slots reusable; last wave doubles as the stage 2->3 barrier
            }
            gemmStage.EndFwd();
            gemmStage.ProcessDualGemm();
        }
    }
}
