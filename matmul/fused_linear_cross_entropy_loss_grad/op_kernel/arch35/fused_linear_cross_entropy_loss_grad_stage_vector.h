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
 * \file fused_linear_cross_entropy_loss_grad_stage_vector.h
 * \brief Stage 2 vector stage (AIV role): produces U = (P - onehot * (1 - maskBit)) * grad
 *        (one-hot scatter subtract first, then row-wise multiply by grad) and
 *        materializes it into GM workspace U (dtype = input dtype).
 *
 * High-perf mode consumes P as-is from softmaxOptional; memSave mode rebuilds P
 * per row from the fwdGemm logits slots as exp(l - rowMax) / rowSum, using the
 * GIVEN global row max/sum (never recomputed). targetMask is dual-semantic
 * (maskIsBitmap): 1 = uint8 bitmap unpacked LSB-first, 0 = bool per-element.
 * DataCopy discipline: srcStride is in bytes (GM), dstStride in 32B blocks (UB);
 * UB rows are pitched up to a 16-element alignment and the padding is never read back.
 */

#ifndef FUSED_LINEAR_CROSS_ENTROPY_LOSS_GRAD_STAGE_VECTOR_H
#define FUSED_LINEAR_CROSS_ENTROPY_LOSS_GRAD_STAGE_VECTOR_H

#include "kernel_operator.h"
#include "fused_linear_cross_entropy_loss_grad_tiling_data.h"

using namespace AscendC;

namespace NsFusedLinearCrossEntropyLossGrad {

constexpr uint32_t FLCEG_ALIGN_UNIT = 16; // Element granularity: fp32 rows 64B, fp16/bf16 rows 32B (both 32B aligned)
constexpr uint32_t FLCEG_MASK_BUF_BYTES = 64; // targetMask row segment bytes + slack (32B-aligned bound)
// DataBlock 32B is an architectural invariant (UB-side stride unit)
constexpr int64_t FLCEG_DATA_BLOCK_BYTES = 32;
// Row-vector aux segments (gradOutput / logitsMax / logitsSum, each updateRowTile * 4B)
constexpr uint32_t FLCEG_AUX_ROW_SEG_CNT = 3;
// uint8 bitmap unpack (LSB-first): bit index -> byte index is a >> 3 (/ 8) shift,
// in-byte bit select uses mask 0b111
constexpr uint32_t FLCEG_BITS_PER_BYTE_SHIFT = 3;
constexpr uint32_t FLCEG_BIT_MASK_IN_BYTE = 7;
// TQue double-buffer slot count (serial slot consumption)
constexpr uint32_t FLCEG_QUE_SLOT_NUM = 2;

__aicore__ inline uint32_t FlcegAlignUp16(uint32_t x)
{
    return (x + FLCEG_ALIGN_UNIT - 1) / FLCEG_ALIGN_UNIT * FLCEG_ALIGN_UNIT;
}

template <typename TIn, typename TIdx>
class FlcegVectorStage {
public:
    __aicore__ inline FlcegVectorStage() {}
    __aicore__ inline void Init(const FusedLinearCrossEntropyLossGradTilingData* __restrict tilingData, TPipe* pipe,
                                GM_ADDR softmaxOptional, GM_ADDR grad, GM_ADDR targetMask, GM_ADDR maskedTarget,
                                GM_ADDR logitsMaxOptional, GM_ADDR sumExpLogitsOptional, GM_ADDR userWorkspace);
    // High-perf mode: P passed through from softmaxOptional, U produced per tile
    __aicore__ inline void ProcessHighPerf();
    // MemSave mode: rebuild softmax from the wave's two logits slots, then produce U
    __aicore__ inline void ProcessMemSaveWave(uint32_t wave);

private:
    __aicore__ inline void ProcessTile(uint32_t rowIdx, uint32_t colIdx);
    __aicore__ inline void ProcessMemSaveTile(uint32_t stripe, uint32_t rowIdx, uint32_t colIdx);
    __aicore__ inline float GetMaskUpdate(uint32_t globalBit, uint32_t byteStart, const LocalTensor<uint8_t>& maskUb);
    // auxBuf_ is a TBuf (no EnQue/DeQue), so Scalar-pipe reads of MTE2-filled rows and Vector-pipe
    // reads of Scalar-pipe SetValue results need explicit event syncs (ctc_loss_v2 arch35 pattern)
    __aicore__ inline void SyncMte2ToScalar();
    __aicore__ inline void SyncScalarToVector();
    __aicore__ inline void SyncVectorToScalar();
    // One-hot scatter subtract for a tile (Scalar pipe only); the per-row grad scale stays with the caller
    __aicore__ inline void ScatterOneHotSub(LocalTensor<float>& uF32, const LocalTensor<TIdx>& idxUb,
                                            const LocalTensor<uint8_t>& maskUb, uint32_t r0, uint32_t rows, uint32_t c0,
                                            uint32_t cols, uint32_t pitch, uint32_t byteStart);

    const FusedLinearCrossEntropyLossGradTilingData* __restrict tilingData_ = nullptr;
    TPipe* pipe_ = nullptr;
    GlobalTensor<float> softmaxGm_; // High-perf P source [BT, V] FP32 (read-only)
    GlobalTensor<float> gradOutputGm_;
    GlobalTensor<float> logitsMaxGm_;    // memSave: GIVEN global row max [BT] FP32 (never recomputed)
    GlobalTensor<float> logitsSumGm_;    // memSave: GIVEN global row sum [BT] FP32
    GlobalTensor<float> logitsGm_;       // memSave: logitsRecompute GEMM logits double-buffer slots (2 x [R,V] FP32)
    GlobalTensor<uint8_t> targetMaskGm_; // uint8 bitmap / bool per-element (dual semantics)
    GlobalTensor<TIdx> maskedTargetGm_;
    GlobalTensor<TIn> updateMatrixGm_; // GM workspace updateMatrix [BT, V] (input dtype)

    TQue<QuePosition::VECIN, FLCEG_QUE_SLOT_NUM> inQue_;   // FP32 P/logits tiles (double-slot serial consumption)
    TQue<QuePosition::VECOUT, FLCEG_QUE_SLOT_NUM> outQue_; // U tiles (TIn, double-slot serial consumption)
    TBuf<> auxBuf_; // Aux: gradOutput/logitsMax/logitsSum/maskedTarget/targetMask segments

    uint32_t tokenCount_ = 0;
    uint32_t vocabSize_ = 0;
    uint32_t updateRowTile_ = 0; // Row tile
    uint32_t updateColTile_ = 0; // Col tile
    uint32_t updateRowCount_ = 0;
    uint32_t updateColCount_ = 0;
    uint32_t updateTotalTileCount_ = 0;
    uint32_t stripeRows_ = 0;   // R (memSave)
    uint32_t stripeCnt_ = 0;    // ceil(BT / R) (memSave)
    uint32_t blockIdx_ = 0;     // AIV global core id (MIX: block_idx * ration + sub_idx)
    uint32_t aivStride_ = 1;    // Total AIV count (blockDim * ration)
    uint32_t maskIsBitmap_ = 1; // 1 = uint8 bitmap, 0 = bool per-element
};

template <typename TIn, typename TIdx>
__aicore__ inline void FlcegVectorStage<TIn, TIdx>::Init(
    const FusedLinearCrossEntropyLossGradTilingData* __restrict tilingData, TPipe* pipe, GM_ADDR softmaxOptional,
    GM_ADDR grad, GM_ADDR targetMask, GM_ADDR maskedTarget, GM_ADDR logitsMaxOptional, GM_ADDR sumExpLogitsOptional,
    GM_ADDR userWorkspace)
{
    tilingData_ = tilingData;
    pipe_ = pipe;
    tokenCount_ = static_cast<uint32_t>(tilingData->tokenCount);
    vocabSize_ = static_cast<uint32_t>(tilingData->vocabSize);
    updateRowTile_ = tilingData->updateRowTile;
    updateColTile_ = tilingData->updateColTile;
    updateRowCount_ = tilingData->updateRowCount;
    updateColCount_ = tilingData->updateColCount;
    updateTotalTileCount_ = tilingData->updateTotalTileCount;
    stripeRows_ = tilingData->stripeRowCount;
    stripeCnt_ = tilingData->stripeCount;
    blockIdx_ = GetBlockIdx();
    maskIsBitmap_ = tilingData->maskIsBitmap;

    softmaxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(softmaxOptional));
    gradOutputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(grad));
    logitsMaxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(logitsMaxOptional));
    logitsSumGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sumExpLogitsOptional));
    targetMaskGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(targetMask));
    maskedTargetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TIdx*>(maskedTarget));
    updateMatrixGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TIn*>(userWorkspace));
    // Logits double-buffer layout: [U | slot0 [R,V] FP32 | slot1 [R,V] FP32]
    logitsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(userWorkspace) +
                              tilingData->workspaceUpdateMatrixSize / static_cast<int64_t>(sizeof(float)));

    // Vector tasks rotate across all AIVs
    const uint32_t blockDim = tilingData->blockDim;
    const int64_t taskRation = GetTaskRation(); // AIV side returns per-group AIV count under MIX (AIC side is always 1)
    // Guard against zero stride (t += 0 would loop forever)
    aivStride_ = blockDim * static_cast<uint32_t>(taskRation > 0 ? taskRation : 1);
    if (aivStride_ == 0) {
        aivStride_ = 1;
    }

    // UB plan: ~196KB peak <= 248KB per core (UB shared with AIC Matmul); TQue double
    // slots are serial consumption, not a pipeline.
    pipe_->InitBuffer(inQue_, FLCEG_QUE_SLOT_NUM, updateRowTile_ * updateColTile_ * sizeof(float));
    pipe_->InitBuffer(outQue_, FLCEG_QUE_SLOT_NUM, updateRowTile_ * updateColTile_ * sizeof(TIn));
    const uint32_t auxBytes = updateRowTile_ * sizeof(float)   // grad rows
                              + updateRowTile_ * sizeof(float) // logitsMax rows
                              + updateRowTile_ * sizeof(float) // sumExpLogits rows
                              + updateRowTile_ * sizeof(TIdx)  // maskedTarget rows
                              + FLCEG_MASK_BUF_BYTES;          // targetMask bytes
    pipe_->InitBuffer(auxBuf_, auxBytes);
}

// Unified mask update: bitmap path indexes byte (globalBit >> FLCEG_BITS_PER_BYTE_SHIFT) and bit (globalBit &
// FLCEG_BIT_MASK_IN_BYTE); bool path reads element globalBit directly (byteStart is the row-segment offset).
template <typename TIn, typename TIdx>
__aicore__ inline void FlcegVectorStage<TIn, TIdx>::SyncMte2ToScalar()
{
    const event_t evt = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    SetFlag<HardEvent::MTE2_S>(evt);
    WaitFlag<HardEvent::MTE2_S>(evt);
}

template <typename TIn, typename TIdx>
__aicore__ inline void FlcegVectorStage<TIn, TIdx>::SyncScalarToVector()
{
    const event_t evt = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(evt);
    WaitFlag<HardEvent::S_V>(evt);
}

template <typename TIn, typename TIdx>
__aicore__ inline void FlcegVectorStage<TIn, TIdx>::SyncVectorToScalar()
{
    const event_t evt = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(evt);
    WaitFlag<HardEvent::V_S>(evt);
}

template <typename TIn, typename TIdx>
__aicore__ inline void FlcegVectorStage<TIn, TIdx>::ScatterOneHotSub(LocalTensor<float>& uF32,
                                                                     const LocalTensor<TIdx>& idxUb,
                                                                     const LocalTensor<uint8_t>& maskUb, uint32_t r0,
                                                                     uint32_t rows, uint32_t c0, uint32_t cols,
                                                                     uint32_t pitch, uint32_t byteStart)
{
    // Out-of-range targets are skipped, never clamped to a vocabulary entry (golden semantics)
    for (uint32_t i = 0; i < rows; i++) {
        const int64_t idx = static_cast<int64_t>(idxUb.GetValue(i));
        const float upd = GetMaskUpdate(r0 + i, byteStart, maskUb);
        if (upd != 0.0f && idx >= 0 && idx < static_cast<int64_t>(vocabSize_) && idx >= static_cast<int64_t>(c0) &&
            idx < static_cast<int64_t>(c0 + cols)) {
            const uint32_t off = i * pitch + static_cast<uint32_t>(idx - static_cast<int64_t>(c0));
            uF32.SetValue(off, uF32.GetValue(off) - upd);
        }
    }
}

template <typename TIn, typename TIdx>
__aicore__ inline float FlcegVectorStage<TIn, TIdx>::GetMaskUpdate(uint32_t globalBit, uint32_t byteStart,
                                                                   const LocalTensor<uint8_t>& maskUb)
{
    const uint8_t mbyte = maskUb.GetValue(maskIsBitmap_ != 0 ? ((globalBit >> FLCEG_BITS_PER_BYTE_SHIFT) - byteStart) :
                                                               (globalBit - byteStart));
    if (maskIsBitmap_ != 0) {
        return 1.0f - static_cast<float>((mbyte >> (globalBit & FLCEG_BIT_MASK_IN_BYTE)) & 1U);
    }
    return (mbyte != 0U) ? 0.0f : 1.0f; // bool per-element: non-zero (out-of-range) -> no subtract
}

template <typename TIn, typename TIdx>
__aicore__ inline void FlcegVectorStage<TIn, TIdx>::ProcessTile(uint32_t rowIdx, uint32_t colIdx)
{
    const uint32_t rowTail = tilingData_->updateRowTail;
    const uint32_t colTail = tilingData_->updateColTail;
    const uint32_t r0 = rowIdx * updateRowTile_;
    const uint32_t rows = (rowIdx == updateRowCount_ - 1) ? rowTail : updateRowTile_;
    const uint32_t c0 = colIdx * updateColTile_;
    const uint32_t cols = (colIdx == updateColCount_ - 1) ? colTail : updateColTile_;
    const uint32_t pitch = FlcegAlignUp16(cols); // UB row pitch: 16-element aligned

    // Batched copy-in (multi-row 2D DataCopyPad; GM blockLen in bytes)
    LocalTensor<float> inTile = inQue_.AllocTensor<float>();
    DataCopyExtParams inParams{static_cast<uint16_t>(rows), static_cast<uint32_t>(cols * sizeof(float)),
                               static_cast<int64_t>((vocabSize_ - cols) * sizeof(float)), // GM srcStride: bytes
                               static_cast<int64_t>((pitch - cols) * sizeof(float) / FLCEG_DATA_BLOCK_BYTES),
                               0}; // UB dstStride: 32B blocks
    DataCopyPadExtParams<float> inPad{false, 0, 0, 0.0f};
    DataCopyPad(inTile, softmaxGm_[static_cast<int64_t>(r0) * vocabSize_ + c0], inParams, inPad);

    LocalTensor<float> gradUb = auxBuf_.GetWithOffset<float>(updateRowTile_, 0);
    DataCopyExtParams gradParams{1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> gradPad{false, 0, 0, 0.0f};
    DataCopyPad(gradUb, gradOutputGm_[r0], gradParams, gradPad);

    const uint32_t idxOff = FLCEG_AUX_ROW_SEG_CNT * updateRowTile_ *
                            sizeof(float); // gradOutput/logitsMax/logitsSum each updateRowTile*4B
    LocalTensor<TIdx> idxUb = auxBuf_.GetWithOffset<TIdx>(updateRowTile_, idxOff);
    DataCopyExtParams idxParams{1, static_cast<uint32_t>(rows * sizeof(TIdx)), 0, 0, 0};
    DataCopyPadExtParams<TIdx> idxPad{false, 0, 0, static_cast<TIdx>(0)};
    DataCopyPad(idxUb, maskedTargetGm_[r0], idxParams, idxPad);

    const uint32_t maskOff = idxOff + updateRowTile_ * sizeof(TIdx);
    LocalTensor<uint8_t> maskUb = auxBuf_.GetWithOffset<uint8_t>(FLCEG_MASK_BUF_BYTES, maskOff);
    // Bitmap path copies the bit segment [r0, r0+rows); bool path copies per element
    const uint32_t byteStart = (maskIsBitmap_ != 0) ? (r0 >> FLCEG_BITS_PER_BYTE_SHIFT) : r0;
    const uint32_t byteCnt = (maskIsBitmap_ != 0) ? (((r0 + rows - 1) >> FLCEG_BITS_PER_BYTE_SHIFT) - byteStart + 1) :
                                                    rows;
    DataCopyExtParams maskParams{1, byteCnt, 0, 0, 0};
    DataCopyPadExtParams<uint8_t> maskPad{false, 0, 0, 0};
    DataCopyPad(maskUb, targetMaskGm_[byteStart], maskParams, maskPad);

    inQue_.EnQue(inTile);
    LocalTensor<float> uF32 = inQue_.DeQue<float>(); // In-place FP32 update: u = (p - onehot) * g
    SyncMte2ToScalar(); // auxBuf_ rows (grad/idx/mask) are TBuf-filled: Scalar reads must wait for MTE2

    // Padding area [cols, pitch) is never read: all later reads stay within [0, cols)

    // One-hot scatter subtract (Scalar pipe), then make the writes visible to the Vector pipe
    ScatterOneHotSub(uF32, idxUb, maskUb, r0, rows, c0, cols, pitch, byteStart);
    SyncScalarToVector();

    // Row broadcast: multiply each (already subtracted) row by its grad; count = cols excludes padding
    for (uint32_t i = 0; i < rows; i++) {
        const float g = gradUb.GetValue(i);
        Muls(uF32[i * pitch], uF32[i * pitch], g, cols);
    }

    // U rounding: CAST_RINT then 2D write to GM. A full tile is contiguous in UB (pitch == cols,
    // updateColTile is 16-aligned), so it casts in one call; only the column tail needs per-row casts.
    LocalTensor<TIn> outTile = outQue_.AllocTensor<TIn>();
    if (cols == pitch) {
        AscendC::Cast(outTile, uF32, RoundMode::CAST_RINT, static_cast<int32_t>(rows * cols));
    } else {
        for (uint32_t i = 0; i < rows; i++) {
            AscendC::Cast(outTile[i * pitch], uF32[i * pitch], RoundMode::CAST_RINT, cols);
        }
    }
    // EnQue/DeQue keep MTE3 waiting for the Vector-pipe cast (an earlier copy would read stale data)
    inQue_.FreeTensor(uF32);
    outQue_.EnQue(outTile);                           // Sync point: mark V-side production done
    LocalTensor<TIn> outReady = outQue_.DeQue<TIn>(); // Sync point: wait for V before starting MTE3
    DataCopyExtParams outParams{
        static_cast<uint16_t>(rows), static_cast<uint32_t>(cols * sizeof(TIn)),
        static_cast<int64_t>((pitch - cols) * sizeof(TIn) / FLCEG_DATA_BLOCK_BYTES), // UB srcStride: 32B blocks
        static_cast<int64_t>((vocabSize_ - cols) * sizeof(TIn)), 0};                 // GM dstStride: bytes
    DataCopyPad(updateMatrixGm_[static_cast<int64_t>(r0) * vocabSize_ + c0], outReady, outParams);
    outQue_.FreeTensor(outReady);
}

template <typename TIn, typename TIdx>
__aicore__ inline void FlcegVectorStage<TIn, TIdx>::ProcessHighPerf()
{
    // Rotation: AIV i handles tiles i, i+aivStride_, ...
    for (uint32_t t = blockIdx_; t < updateTotalTileCount_; t += aivStride_) {
        ProcessTile(t / updateColCount_, t % updateColCount_);
    }
}

template <typename TIn, typename TIdx>
__aicore__ inline void FlcegVectorStage<TIn, TIdx>::ProcessMemSaveTile(uint32_t stripe, uint32_t rowIdx,
                                                                       uint32_t colIdx)
{
    const uint32_t colTail = tilingData_->updateColTail;
    // Rows capped by the stripe size (tail stripe < R)
    const uint32_t rowsInStripe = (stripe == stripeCnt_ - 1) ? (tokenCount_ - (stripeCnt_ - 1) * stripeRows_) :
                                                               stripeRows_;
    const uint32_t rowInStripe = rowIdx * updateRowTile_;
    const uint32_t rows = (rowInStripe + updateRowTile_ <= rowsInStripe) ? updateRowTile_ :
                                                                           (rowsInStripe - rowInStripe);
    const uint32_t r0 = stripe * stripeRows_ + rowInStripe; // Global row id (U/logits slots address globally)
    const uint32_t c0 = colIdx * updateColTile_;
    const uint32_t cols = (colIdx == updateColCount_ - 1) ? colTail : updateColTile_;
    const uint32_t pitch = FlcegAlignUp16(cols);
    const uint32_t slot = stripe & 1U; // Double-buffer slot = stripe % 2
    const int64_t slotBase = static_cast<int64_t>(slot) * stripeRows_ * vocabSize_;

    LocalTensor<float> inTile = inQue_.AllocTensor<float>();
    DataCopyExtParams inParams{static_cast<uint16_t>(rows), static_cast<uint32_t>(cols * sizeof(float)),
                               static_cast<int64_t>((vocabSize_ - cols) * sizeof(float)), // GM srcStride: bytes
                               static_cast<int64_t>((pitch - cols) * sizeof(float) / FLCEG_DATA_BLOCK_BYTES),
                               0}; // UB dstStride: 32B blocks
    DataCopyPadExtParams<float> inPad{false, 0, 0, 0.0f};
    DataCopyPad(inTile, logitsGm_[slotBase + static_cast<int64_t>(rowInStripe) * vocabSize_ + c0], inParams, inPad);

    LocalTensor<float> gradUb = auxBuf_.GetWithOffset<float>(updateRowTile_, 0);
    DataCopyExtParams gradParams{1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> gradPad{false, 0, 0, 0.0f};
    DataCopyPad(gradUb, gradOutputGm_[r0], gradParams, gradPad);

    const uint32_t lmaxOff = updateRowTile_ * sizeof(float);
    LocalTensor<float> lmaxUb = auxBuf_.GetWithOffset<float>(updateRowTile_, lmaxOff);
    DataCopyExtParams lmaxParams{1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> lmaxPad{false, 0, 0, 0.0f};
    DataCopyPad(lmaxUb, logitsMaxGm_[r0], lmaxParams, lmaxPad);

    const uint32_t lsumOff = lmaxOff + updateRowTile_ * sizeof(float);
    LocalTensor<float> lsumUb = auxBuf_.GetWithOffset<float>(updateRowTile_, lsumOff);
    DataCopyExtParams lsumParams{1, static_cast<uint32_t>(rows * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> lsumPad{false, 0, 0, 0.0f};
    DataCopyPad(lsumUb, logitsSumGm_[r0], lsumParams, lsumPad);

    const uint32_t idxOff = lsumOff + updateRowTile_ * sizeof(float);
    LocalTensor<TIdx> idxUb = auxBuf_.GetWithOffset<TIdx>(updateRowTile_, idxOff);
    DataCopyExtParams idxParams{1, static_cast<uint32_t>(rows * sizeof(TIdx)), 0, 0, 0};
    DataCopyPadExtParams<TIdx> idxPad{false, 0, 0, static_cast<TIdx>(0)};
    DataCopyPad(idxUb, maskedTargetGm_[r0], idxParams, idxPad);

    const uint32_t maskOff = idxOff + updateRowTile_ * sizeof(TIdx);
    LocalTensor<uint8_t> maskUb = auxBuf_.GetWithOffset<uint8_t>(FLCEG_MASK_BUF_BYTES, maskOff);
    // Mask segment copy, dual semantics as in ProcessTile
    const uint32_t byteStart = (maskIsBitmap_ != 0) ? (r0 >> FLCEG_BITS_PER_BYTE_SHIFT) : r0;
    const uint32_t byteCnt = (maskIsBitmap_ != 0) ? (((r0 + rows - 1) >> FLCEG_BITS_PER_BYTE_SHIFT) - byteStart + 1) :
                                                    rows;
    DataCopyExtParams maskParams{1, byteCnt, 0, 0, 0};
    DataCopyPadExtParams<uint8_t> maskPad{false, 0, 0, 0};
    DataCopyPad(maskUb, targetMaskGm_[byteStart], maskParams, maskPad);

    inQue_.EnQue(inTile);
    LocalTensor<float> uF32 = inQue_.DeQue<float>(); // In-place FP32 rebuild: u = (exp(l - max)/sum - onehot) * g
    SyncMte2ToScalar(); // auxBuf_ rows (lmax/lsum/grad/idx/mask) are TBuf-filled: Scalar must wait for MTE2

    // Softmax rebuild with the GIVEN global row max/sum (never recomputed). Subs/Divs carry a
    // per-row scalar, Exp is elementwise: on a full tile (pitch == cols) the rows are contiguous,
    // so Exp runs once over rows*cols instead of per row; the column tail keeps the per-row form.
    for (uint32_t i = 0; i < rows; i++) {
        Subs(uF32[i * pitch], uF32[i * pitch], lmaxUb.GetValue(i), cols);
    }
    if (cols == pitch) {
        Exp(uF32, uF32, static_cast<int32_t>(rows * cols));
    } else {
        for (uint32_t i = 0; i < rows; i++) {
            Exp(uF32[i * pitch], uF32[i * pitch], static_cast<int32_t>(cols));
        }
    }
    for (uint32_t i = 0; i < rows; i++) {
        Divs(uF32[i * pitch], uF32[i * pitch], lsumUb.GetValue(i), cols);
    }

    // One-hot scatter subtract (Scalar pipe) on the Vector-built softmax, then make the writes
    // visible to the Vector pipe for the grad scale below
    SyncVectorToScalar();
    ScatterOneHotSub(uF32, idxUb, maskUb, r0, rows, c0, cols, pitch, byteStart);
    SyncScalarToVector();

    // Multiply each (already subtracted) row by its grad
    for (uint32_t i = 0; i < rows; i++) {
        Muls(uF32[i * pitch], uF32[i * pitch], gradUb.GetValue(i), cols);
    }

    // Rounding cast then 2D write; a full tile is contiguous so it casts in one call
    LocalTensor<TIn> outTile = outQue_.AllocTensor<TIn>();
    if (cols == pitch) {
        AscendC::Cast(outTile, uF32, RoundMode::CAST_RINT, static_cast<int32_t>(rows * cols));
    } else {
        for (uint32_t i = 0; i < rows; i++) {
            AscendC::Cast(outTile[i * pitch], uF32[i * pitch], RoundMode::CAST_RINT, cols);
        }
    }
    inQue_.FreeTensor(uF32);
    outQue_.EnQue(outTile);                           // Sync point: mark V-side production done
    LocalTensor<TIn> outReady = outQue_.DeQue<TIn>(); // Sync point: wait for V before starting MTE3
    DataCopyExtParams outParams{
        static_cast<uint16_t>(rows), static_cast<uint32_t>(cols * sizeof(TIn)),
        static_cast<int64_t>((pitch - cols) * sizeof(TIn) / FLCEG_DATA_BLOCK_BYTES), // UB srcStride: 32B blocks
        static_cast<int64_t>((vocabSize_ - cols) * sizeof(TIn)), 0};                 // GM dstStride: bytes
    DataCopyPad(updateMatrixGm_[static_cast<int64_t>(r0) * vocabSize_ + c0], outReady, outParams);
    outQue_.FreeTensor(outReady);
}

template <typename TIn, typename TIdx>
__aicore__ inline void FlcegVectorStage<TIn, TIdx>::ProcessMemSaveWave(uint32_t wave)
{
    // Wave w consumes stripes {2w, 2w+1} produced by fwdGemm (SyncAll between stages
    // guarantees the slots are fully written); tiles rotate across all AIVs.
    const uint32_t s0 = wave * FLCEG_STRIPES_PER_WAVE;
    const uint32_t s1 = s0 + 1;
    const bool hasS1 = s1 < stripeCnt_;
    const uint32_t tailRows = tokenCount_ - (stripeCnt_ - 1) * stripeRows_; // Tail stripe rows (< R)
    const uint32_t rows0 = (s0 == stripeCnt_ - 1) ? tailRows : stripeRows_;
    const uint32_t rows1 = hasS1 ? ((s1 == stripeCnt_ - 1) ? tailRows : stripeRows_) : 0;
    const uint32_t rowBlocks0 = (rows0 + updateRowTile_ - 1) / updateRowTile_;
    const uint32_t rowBlocks1 = hasS1 ? (rows1 + updateRowTile_ - 1) / updateRowTile_ : 0;
    const uint32_t tiles0 = rowBlocks0 * updateColCount_;
    const uint32_t totalTiles = tiles0 + rowBlocks1 * updateColCount_;

    for (uint32_t t = blockIdx_; t < totalTiles; t += aivStride_) {
        if (t < tiles0) {
            ProcessMemSaveTile(s0, t / updateColCount_, t % updateColCount_);
        } else {
            const uint32_t taskIdxInS1 = t - tiles0;
            ProcessMemSaveTile(s1, taskIdxInS1 / updateColCount_, taskIdxInS1 % updateColCount_);
        }
    }
}

} // namespace NsFusedLinearCrossEntropyLossGrad

#endif // FUSED_LINEAR_CROSS_ENTROPY_LOSS_GRAD_STAGE_VECTOR_H
