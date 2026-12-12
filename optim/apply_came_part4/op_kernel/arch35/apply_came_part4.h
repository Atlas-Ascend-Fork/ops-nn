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
 * \file apply_came_part4.h
 * \brief ApplyCamePart4 kernel class definition (arch35)
 *
 * Aligned to canndev ApplyCamePart4 (apply_came_part4_float32.h / _float16.h / _pre.h),
 * merged into one template class:
 *   - T = float:            compute directly (canndev float32 path)
 *   - T = half / bfloat16:  cast to fp32 after CopyIn, compute in fp32, cast back before CopyOut
 *
 * Update formulas (n = len(r), m = len(c); N/M from global_shape if given, else n/m):
 *   sum_r  = sum(r_in)                       (computed in-kernel when the optional input is absent)
 *   r_out  = beta3 * r_in + (1-beta3)/M * sum_u_r
 *   c_out  = beta3 * c_in + (1-beta3)/N * sum_u_c
 *   denom  = beta3 * sum_r / N + (1-beta3) * sum_u_rc / (M*N)
 *   param_out = (1 - lr*weight_decay) * param_in - lr * m / sqrt(r_out * c_out / denom)
 *
 * v1 simplification vs canndev: the r*c outer product always uses the per-row
 * Muls fallback (canndev CalcRcCycleMode); the ConfusionTranspose fast path is
 * dropped (in canndev it is effectively unreachable because rRcNumPerLoop < 128).
 */
#ifndef APPLY_CAME_PART4_H
#define APPLY_CAME_PART4_H

#include "kernel_operator.h"
#include "apply_came_part4_tiling_data.h"
#include "apply_came_part4_tiling_key.h"
#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"
#include "op_kernel/platform_util.h"

namespace NsApplyCamePart4 {

using namespace AscendC;

// m == 1 register-level SIMD param update (RegBase). Reads bf16/half/fp32 UB,
// Casts to fp32 at register level (official Reg::Cast), computes, Casts back.
constexpr AscendC::Reg::CastTrait m1B16ToF32 = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
                                                AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
constexpr AscendC::Reg::CastTrait m1F32ToB16 = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
                                                AscendC::Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
template <typename T>
__simd_vf__ inline void M1ParamUpdateVecFull(uint32_t count, __ubuf__ T* rAddr, __ubuf__ T* mAddr, __ubuf__ T* pAddr,
                                             __ubuf__ T* outAddr, float c0rc, float lr, float mScalar)
{
    // Reg API guide (Ascend950): mask in element units, tail handled per chunk,
    // bf16 via DIST_UNPACK_B16 load / DIST_PACK_B32 store, no POST_MODE_UPDATE.
    constexpr uint32_t vectorLength = AscendC::VECTOR_REG_WIDTH / sizeof(float);
    uint32_t chunkCount = (count + vectorLength - 1) / vectorLength;
    Reg::MaskReg mask;
    Reg::RegTensor<float> rF, mF, pF, tmp, outF;
    for (uint32_t chunk = 0; chunk < chunkCount; ++chunk) {
        uint32_t offset = chunk * vectorLength;
        uint32_t remaining = count - offset;
        mask = Reg::UpdateMask<float>(remaining);
        if constexpr (AscendC::IsSameType<T, float>::value) {
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(rF, rAddr + offset);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(mF, mAddr + offset);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(pF, pAddr + offset);
        } else {
            Reg::RegTensor<T> rIn, mIn, pIn;
            Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(rIn, rAddr + offset);
            Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(mIn, mAddr + offset);
            Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(pIn, pAddr + offset);
            Reg::Cast<float, T, m1B16ToF32>(rF, rIn, mask);
            Reg::Cast<float, T, m1B16ToF32>(mF, mIn, mask);
            Reg::Cast<float, T, m1B16ToF32>(pF, pIn, mask);
        }
        Reg::Muls(rF, rF, c0rc, mask);    // S = r_out*c0rc
        Reg::Sqrt(rF, rF, mask);          // sqrt(S)
        Reg::Muls(mF, mF, lr, mask);      // lr*m
        Reg::Div(mF, mF, rF, mask);       // lr*m/sqrt(S)
        Reg::Muls(pF, pF, mScalar, mask); // mScalar*param
        Reg::Sub(outF, pF, mF, mask);     // out
        if constexpr (AscendC::IsSameType<T, float>::value) {
            Reg::StoreAlign<float, Reg::StoreDist::DIST_NORM_B32>(outAddr + offset, outF, mask);
        } else {
            Reg::RegTensor<T> outBf;
            Reg::Cast<T, float, m1F32ToB16>(outBf, outF, mask);
            Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(outAddr + offset, outBf, mask);
        }
    }
}

template <typename T>
class ApplyCamePart4 {
    static constexpr bool IS_REDUCED = !AscendC::IsSameType<T, float>::value;
    static constexpr int64_t ONE_BLK = 32;
    // Pre phase (sum_r reduction) chunk sizes, aligned to canndev
    static constexpr int64_t PRE_MAX_ONCE_NUM = IS_REDUCED ? (56 * 1024 / sizeof(T)) : (128 * 1024 / sizeof(float));
    static constexpr int64_t PRE_CAST_MAX_NUM = 112 * 1024 / sizeof(float);
    // ReduceSum workspace: dav_3510 shapeScope6 needs count2 = ceil(count / 8)
    // partial sums, count <= PRE_MAX_ONCE_NUM -> max 28672/8 = 3584 floats.
    static constexpr int64_t PRE_TMPBUF_NUM = 4096;
    // Sub-tile for the R/C phases: the tiling's per-loop chunk (up to 32640 bf16)
    // overflows the 950 UB budget (TOTAL_UB_SIZE = 248KB) once param-phase buffers
    // are added on huge-n tensors. Capping the R/C buffers and looping sub-tiles
    // keeps total UB usage in budget.
    static constexpr int64_t RC_SUB_BUF_NUM = 8192;
    // arch35 reduced-precision VCONV operates on aligned lane groups
    static constexpr int64_t CAST_ALIGN = 16;
    // arch35 vector repeat = 256B, i.e. 64 fp32 lanes. All R/C vector math runs on
    // fp32 buffers, so a tail shorter than one repeat must still be covered: round
    // the working length up to a whole repeat (extra lanes are never copied out).
    static constexpr int64_t VEC_ALIGN = 64;
    static constexpr int64_t M1_CHUNK = 2048;

public:
    __aicore__ inline ApplyCamePart4() {}
    __aicore__ inline void Init(GM_ADDR paramIn, GM_ADDR m, GM_ADDR rIn, GM_ADDR cIn, GM_ADDR weightDecay, GM_ADDR lr,
                                GM_ADDR beta3, GM_ADDR sumUR, GM_ADDR sumUC, GM_ADDR sumURC, GM_ADDR sumR,
                                GM_ADDR globalShape, GM_ADDR paramOut, GM_ADDR rOut, GM_ADDR cOut, GM_ADDR workspace,
                                const ApplyCamePart4TilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ParseTilingData(const ApplyCamePart4TilingData* tilingData);
    __aicore__ inline void CalcScalarInput();

    // Pre phase: sum_r reduction on core 0 + SyncAll (only when sum_r input is absent)
    __aicore__ inline void ProcessPre();
    __aicore__ inline void ComputeSumR(uint64_t gmOffset, uint64_t num);
    __aicore__ inline void ComputeSumROnce(uint64_t gmOffset, uint64_t num);

    __aicore__ inline void ProcessR();
    __aicore__ inline void CopyInR(int64_t iter, int64_t num);
    __aicore__ inline void CopyInSumur(int64_t iter, int64_t num);
    __aicore__ inline void ComputeR(int64_t num);
    __aicore__ inline void CopyOutR(int64_t iter, int64_t num);

    __aicore__ inline void ProcessC();
    __aicore__ inline void CopyInC(int64_t iter, int64_t num);
    __aicore__ inline void CopyInSumuc(int64_t iter, int64_t num);
    __aicore__ inline void ComputeC(int64_t num);
    __aicore__ inline void CopyOutC(int64_t iter, int64_t num);

    __aicore__ inline void ProcessParam();
    __aicore__ inline void ProcessParamM1(int64_t rCoreIdx);
    __aicore__ inline void InitForCalcParam();
    __aicore__ inline void InitProcessParam();
    __aicore__ inline void ProcessParamBlock(int64_t rNum, int64_t cNum);
    __aicore__ inline void CalcParam(int64_t rLoopIdx, int64_t cLoopIdx, int64_t curRNum, int64_t curCNum);
    __aicore__ inline void CopyInParamr(int64_t loopIdx, int64_t dataCount);
    __aicore__ inline void CopyInNotAlignedParamr(int64_t loopIdx, int64_t dataCount);
    __aicore__ inline void CopyInParamc(int64_t loopIdx, int64_t dataCount);
    __aicore__ inline void CopyInNotAlignedParamc(int64_t loopIdx, int64_t dataCount);
    __aicore__ inline void CopyInParam(int64_t rLoopIdx, int64_t cLoopIdx, int64_t curRNum, int64_t curCNum);
    __aicore__ inline void CopyInNotAlignedParam(int64_t rLoopIdx, int64_t cLoopIdx, int64_t curRNum, int64_t curCNum);
    __aicore__ inline void CopyInm(int64_t rLoopIdx, int64_t cLoopIdx, int64_t curRNum, int64_t curCNum);
    __aicore__ inline void CopyInNotAlignedm(int64_t rLoopIdx, int64_t cLoopIdx, int64_t curRNum, int64_t curCNum);
    __aicore__ inline void ComputeParam(int64_t curRNum, int64_t curCNum);
    __aicore__ inline void CalcRcCycleMode(LocalTensor<float>& dst, LocalTensor<float>& src,
                                           LocalTensor<float>& srcScalar, int64_t curRNum, int64_t curCNum);
    __aicore__ inline void CopyOutParam(int64_t rLoopIdx, int64_t cLoopIdx, int64_t curRNum, int64_t curCNum);

    template <typename T1, typename T2>
    __aicore__ inline T1 CeilDiv(T1 a, T2 b)
    {
        return b == 0 ? 0 : (a + b - 1) / b;
    }

private:
    TPipe pipe_;
    TPipe prePipe_; // separate pipe: Pre-phase buffers overlap main-phase buffers (sequential phases)
    TQue<QuePosition::VECIN, 1> rcInQue_;   // r & c input
    TQue<QuePosition::VECIN, 1> sumurcQue_; // sum_u_r & sum_u_c input (float)
    TQue<QuePosition::VECOUT, 1> rcOutQue_; // r & c output
    TBuf<QuePosition::VECCALC> scalarBuf_;

    TQue<QuePosition::VECIN, 1> inQueR_;
    TQue<QuePosition::VECIN, 1> inQueC_;
    TQue<QuePosition::VECIN, 1> inQuem_;
    TQue<QuePosition::VECIN, 1> inQueParam_;   // tile of param_in, shape (rRcNumPerLoop, cRcNumPerLoop)
    TQue<QuePosition::VECOUT, 1> outQueParam_; // tile of param_out
    TBuf<QuePosition::VECCALC> ub1Buf_;        // rc * coefficient
    TBuf<QuePosition::VECCALC> ub2Buf_;        // sqrt / div tmp
    TBuf<QuePosition::VECCALC> ub3Buf_;        // r * c

    // fp32 compute buffers (reduced precision only)
    TBuf<QuePosition::VECCALC> castInRBuf_;
    TBuf<QuePosition::VECCALC> castOutRBuf_;
    TBuf<QuePosition::VECCALC> castInCBuf_;
    TBuf<QuePosition::VECCALC> castOutCBuf_;
    TBuf<QuePosition::VECCALC> castParamBuf_;
    TBuf<QuePosition::VECCALC> castmBuf_;
    TQue<QuePosition::VECIN, 1> m1InRQue_; // r_in(bf16)
    TQue<QuePosition::VECIN, 1> m1InMQue_; // m(bf16)
    TQue<QuePosition::VECIN, 1> m1InPQue_; // param(bf16)
    TQue<QuePosition::VECOUT, 1> m1OutPQue_;

    // Pre phase buffers (allocated on prePipe_, only when sum_r input is absent)
    TQue<QuePosition::VECIN, 1> preInQue_;
    TBuf<QuePosition::VECCALC> preTmpBuf_;
    TBuf<QuePosition::VECCALC> preCastBuf_;

    GlobalTensor<T> rInGm_;
    GlobalTensor<T> rOutGm_;
    GlobalTensor<T> cInGm_;
    GlobalTensor<T> cOutGm_;
    GlobalTensor<T> mGm_;
    GlobalTensor<T> paramInGm_;
    GlobalTensor<T> paramOutGm_;
    GlobalTensor<float> sumurGm_;
    GlobalTensor<float> sumucGm_;
    GlobalTensor<float> sumRWorkspaceGm_;

    GlobalTensor<float> weightDecayGm_;
    GlobalTensor<float> lrGm_;
    GlobalTensor<float> beta3Gm_;
    GlobalTensor<float> sumurcGm_;
    GlobalTensor<float> sumRGm_;
    GlobalTensor<int64_t> globalShapeGm_;

    float beta3_ = 0.0f;
    float sumR_ = 0.0f;
    float sumURC_ = 0.0f;
    float N_ = 0.0f;
    float M_ = 0.0f;
    float lr_ = 0.0f;
    float weightDecay_ = 0.0f;
    float rcCoefficient_ = 0.0f;

    int64_t blockIdx_ = 0;

    GM_ADDR rIn_;
    GM_ADDR rOut_;
    GM_ADDR sumUR_;
    GM_ADDR cIn_;
    GM_ADDR cOut_;
    GM_ADDR sumUC_;
    GM_ADDR sumRAddr_;
    GM_ADDR globalShapeAddr_;
    GM_ADDR paramIn_;
    GM_ADDR paramOut_;
    GM_ADDR mIn_;

    LocalTensor<T> rRcLocalTensor_;

    int64_t nShape_ = 0;
    int64_t mShape_ = 0;
    int64_t totalCoreNum_ = 0;
    int64_t handleMax_ = 0;

    int64_t rNumPerCore_ = 0;
    int64_t rCoreNumToUse_ = 0;
    int64_t rNumPerLoop_ = 0;
    int64_t rLoopCount_ = 0;
    int64_t rNumTailPerLoop_ = 0;
    int64_t rLoopCountTailCore_ = 0;
    int64_t rNumTailLoopLast_ = 0;

    int64_t cNumPerCore_ = 0;
    int64_t cCoreNumToUse_ = 0;
    int64_t cNumPerLoop_ = 0;
    int64_t cLoopCount_ = 0;
    int64_t cNumTailPerLoop_ = 0;
    int64_t cLoopCountTailCore_ = 0;
    int64_t cNumTailLoopLast_ = 0;

    int64_t rRcNumPerCore_ = 0;
    int64_t rRcCoreNumToUse_ = 0;
    int64_t rRcNumOnTailCore_ = 0;
    int64_t rRcNumPerLoop_ = 0;
    int64_t cRcNumPerLoop_ = 0;
    int64_t cRcNumPerCore_ = 0;
    int64_t cRcCoreNumToUse_ = 0;
    int64_t cRcNumOnTailCore_ = 0;

    int64_t rRcBlockOffset_ = 0;
    int64_t cRcBlockOffset_ = 0;

    const int64_t NUM_PER_BLOCK = ONE_BLK / sizeof(T);
};

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::ParseTilingData(const ApplyCamePart4TilingData* tilingData)
{
    nShape_ = tilingData->n;
    mShape_ = tilingData->m;
    totalCoreNum_ = tilingData->totalCoreNum;
    handleMax_ = tilingData->handleMax;

    rNumPerCore_ = tilingData->rNumPerCore;
    rCoreNumToUse_ = tilingData->rCoreNumToUse;
    rNumPerLoop_ = tilingData->rNumPerLoop;
    rLoopCount_ = tilingData->rLoopCount;
    rNumTailPerLoop_ = tilingData->rNumTailPerLoop;
    rLoopCountTailCore_ = tilingData->rLoopCountTailCore;
    rNumTailLoopLast_ = tilingData->rNumTailLoopLast;

    cNumPerCore_ = tilingData->cNumPerCore;
    cCoreNumToUse_ = tilingData->cCoreNumToUse;
    cNumPerLoop_ = tilingData->cNumPerLoop;
    cLoopCount_ = tilingData->cLoopCount;
    cNumTailPerLoop_ = tilingData->cNumTailPerLoop;
    cLoopCountTailCore_ = tilingData->cLoopCountTailCore;
    cNumTailLoopLast_ = tilingData->cNumTailLoopLast;

    rRcNumPerCore_ = tilingData->rRcNumPerCore;
    rRcCoreNumToUse_ = tilingData->rRcCoreNumToUse;
    rRcNumOnTailCore_ = tilingData->rRcNumOnTailCore;
    rRcNumPerLoop_ = tilingData->rRcNumPerLoop;
    cRcNumPerLoop_ = tilingData->cRcNumPerLoop;
    cRcNumPerCore_ = tilingData->cRcNumPerCore;
    cRcCoreNumToUse_ = tilingData->cRcCoreNumToUse;
    cRcNumOnTailCore_ = tilingData->cRcNumOnTailCore;
}

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::Init(GM_ADDR paramIn, GM_ADDR m, GM_ADDR rIn, GM_ADDR cIn,
                                               GM_ADDR weightDecay, GM_ADDR lr, GM_ADDR beta3, GM_ADDR sumUR,
                                               GM_ADDR sumUC, GM_ADDR sumURC, GM_ADDR sumR, GM_ADDR globalShape,
                                               GM_ADDR paramOut, GM_ADDR rOut, GM_ADDR cOut, GM_ADDR workspace,
                                               const ApplyCamePart4TilingData* tilingData)
{
    ParseTilingData(tilingData);
    blockIdx_ = GetBlockIdx();

    rInGm_.SetGlobalBuffer((__gm__ T*)rIn + blockIdx_ * rNumPerCore_);
    cInGm_.SetGlobalBuffer((__gm__ T*)cIn + blockIdx_ * cNumPerCore_);
    sumurGm_.SetGlobalBuffer((__gm__ float*)sumUR + blockIdx_ * rNumPerCore_);
    sumucGm_.SetGlobalBuffer((__gm__ float*)sumUC + blockIdx_ * cNumPerCore_);
    rOutGm_.SetGlobalBuffer((__gm__ T*)rOut + blockIdx_ * rNumPerCore_);
    cOutGm_.SetGlobalBuffer((__gm__ T*)cOut + blockIdx_ * cNumPerCore_);
    mGm_.SetGlobalBuffer((__gm__ T*)m);
    paramInGm_.SetGlobalBuffer((__gm__ T*)paramIn);
    paramOutGm_.SetGlobalBuffer((__gm__ T*)paramOut);

    weightDecayGm_.SetGlobalBuffer((__gm__ float*)weightDecay);
    lrGm_.SetGlobalBuffer((__gm__ float*)lr);
    beta3Gm_.SetGlobalBuffer((__gm__ float*)beta3);
    sumurcGm_.SetGlobalBuffer((__gm__ float*)sumURC);
    globalShapeGm_.SetGlobalBuffer((__gm__ int64_t*)globalShape);
    // workspace layout: [0, totalCoreNum*32) reserved (sync flags), then 32B sum_r slot
    sumRWorkspaceGm_.SetGlobalBuffer((__gm__ float*)((__gm__ uint8_t*)workspace + totalCoreNum_ * 32));

    rIn_ = rIn;
    rOut_ = rOut;
    sumUR_ = sumUR;
    cIn_ = cIn;
    cOut_ = cOut;
    sumUC_ = sumUC;
    sumRAddr_ = sumR;
    globalShapeAddr_ = globalShape;
    paramIn_ = paramIn;
    paramOut_ = paramOut;
    mIn_ = m;

    if (nShape_ <= 0 || mShape_ <= 0) {
        return;
    }

    // buffers for R / C phase (capped to RC_SUB_BUF_NUM to fit the 950 UB budget)
    int64_t rcBufNum = handleMax_ < RC_SUB_BUF_NUM ? handleMax_ : RC_SUB_BUF_NUM;
    // Round the capacity up to whole vector repeats: ComputeR/ComputeC round the
    // working length up to ceil64(num), so a plain >=64 floor is not enough —
    // e.g. num=2864/352 would round to 2880/384 and overrun the buffer.
    rcBufNum = CeilDiv(rcBufNum, VEC_ALIGN) * VEC_ALIGN;
    pipe_.InitBuffer(rcInQue_, 1, (rcBufNum * sizeof(T) + ONE_BLK - 1) / ONE_BLK * ONE_BLK);
    pipe_.InitBuffer(sumurcQue_, 1, (rcBufNum * sizeof(float) + ONE_BLK - 1) / ONE_BLK * ONE_BLK);
    pipe_.InitBuffer(rcOutQue_, 1, (rcBufNum * sizeof(T) + ONE_BLK - 1) / ONE_BLK * ONE_BLK);
    pipe_.InitBuffer(scalarBuf_, ONE_BLK);

    int64_t rBufferLength = rNumPerLoop_ > rRcNumPerLoop_ ? rNumPerLoop_ : rRcNumPerLoop_;
    int64_t cBufferLength = cNumPerLoop_ > cRcNumPerLoop_ ? cNumPerLoop_ : cRcNumPerLoop_;
    rBufferLength = rBufferLength < RC_SUB_BUF_NUM ? rBufferLength : RC_SUB_BUF_NUM;
    cBufferLength = cBufferLength < RC_SUB_BUF_NUM ? cBufferLength : RC_SUB_BUF_NUM;
    // Same rule for the fp32 compute buffers (VEC_ALIGN is a multiple of
    // NUM_PER_BLOCK, so this also keeps the 32B block alignment).
    rBufferLength = CeilDiv(rBufferLength, VEC_ALIGN) * VEC_ALIGN;
    cBufferLength = CeilDiv(cBufferLength, VEC_ALIGN) * VEC_ALIGN;
    pipe_.InitBuffer(inQueR_, 1, (rBufferLength * sizeof(T) + ONE_BLK - 1) / ONE_BLK * ONE_BLK);
    pipe_.InitBuffer(inQueC_, 1, (cBufferLength * sizeof(T) + ONE_BLK - 1) / ONE_BLK * ONE_BLK);

    if constexpr (IS_REDUCED) {
        pipe_.InitBuffer(castInRBuf_, rBufferLength * sizeof(float));
        pipe_.InitBuffer(castInCBuf_, cBufferLength * sizeof(float));
        pipe_.InitBuffer(castOutRBuf_, rBufferLength * sizeof(float));
        pipe_.InitBuffer(castOutCBuf_, cBufferLength * sizeof(float));
    }

    InitForCalcParam();

    if (mShape_ == 1) {
        int64_t mb = M1_CHUNK * sizeof(T);
        prePipe_.InitBuffer(m1InRQue_, 1, mb);
        prePipe_.InitBuffer(m1InMQue_, 1, mb);
        prePipe_.InitBuffer(m1InPQue_, 1, mb);
        prePipe_.InitBuffer(m1OutPQue_, 1, mb);
    }

    if (sumRAddr_ == nullptr) {
        prePipe_.InitBuffer(preInQue_, 1, PRE_MAX_ONCE_NUM * sizeof(T));
        prePipe_.InitBuffer(preTmpBuf_, PRE_TMPBUF_NUM * sizeof(float));
        if constexpr (IS_REDUCED) {
            prePipe_.InitBuffer(preCastBuf_, PRE_CAST_MAX_NUM * sizeof(float));
        }
    }

    CalcScalarInput();
}

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::InitForCalcParam()
{
    // Cap per-row column count to m (NUM_PER_BLOCK-aligned): on huge-n / small-m
    // tensors this keeps the 7 param-phase buffers within the 950 UB budget,
    // where the raw rRcNumPerLoop*cRcNumPerLoop tile would overflow UB.
    int64_t mAligned = NUM_PER_BLOCK * CeilDiv(mShape_, NUM_PER_BLOCK);
    int64_t colPerLoop = cRcNumPerLoop_ < mAligned ? cRcNumPerLoop_ : mAligned;
    int64_t num = rRcNumPerLoop_ * colPerLoop;
    num = CeilDiv(num, NUM_PER_BLOCK) * NUM_PER_BLOCK;
    int64_t perLoopBytes = num * sizeof(float);
    pipe_.InitBuffer(inQuem_, 1, perLoopBytes);
    pipe_.InitBuffer(inQueParam_, 1, perLoopBytes);
    pipe_.InitBuffer(outQueParam_, 1, perLoopBytes);
    pipe_.InitBuffer(ub1Buf_, perLoopBytes);
    pipe_.InitBuffer(ub2Buf_, perLoopBytes);
    pipe_.InitBuffer(ub3Buf_, perLoopBytes);
    if constexpr (IS_REDUCED) {
        pipe_.InitBuffer(castParamBuf_, perLoopBytes);
        pipe_.InitBuffer(castmBuf_, perLoopBytes);
    }
}

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::CalcScalarInput()
{
    LocalTensor<float> inputLocal = scalarBuf_.Get<float>();
    event_t eventIdMte2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    DataCopyExtParams scalarCopyParams{1, sizeof(float), 0, 0, 0};
    DataCopyPadExtParams<float> scalarPadParams{false, 0, 0, 0};

    DataCopyPad(inputLocal, weightDecayGm_, scalarCopyParams, scalarPadParams);
    SetFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
    WaitFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
    weightDecay_ = inputLocal.GetValue(0);

    DataCopyPad(inputLocal, lrGm_, scalarCopyParams, scalarPadParams);
    SetFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
    WaitFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
    lr_ = inputLocal.GetValue(0);

    DataCopyPad(inputLocal, beta3Gm_, scalarCopyParams, scalarPadParams);
    SetFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
    WaitFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
    beta3_ = inputLocal.GetValue(0);

    DataCopyPad(inputLocal, sumurcGm_, scalarCopyParams, scalarPadParams);
    SetFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
    WaitFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
    sumURC_ = inputLocal.GetValue(0);

    if (sumRAddr_ != nullptr) {
        sumRGm_.SetGlobalBuffer((__gm__ float*)sumRAddr_);
        DataCopyPad(inputLocal, sumRGm_, scalarCopyParams, scalarPadParams);
        SetFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
        WaitFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
        sumR_ = inputLocal.GetValue(0);
    }

    constexpr int64_t INT64_PER_BLOCK = ONE_BLK / sizeof(int64_t);
    LocalTensor<int64_t> int64Local = scalarBuf_.Get<int64_t>();
    if (globalShapeAddr_ != nullptr) {
        DataCopy(int64Local, globalShapeGm_, INT64_PER_BLOCK);
    } else {
        int64Local.SetValue(0, nShape_);
        int64Local.SetValue(1, mShape_);
    }
    PipeBarrier<PIPE_ALL>();
    Cast(inputLocal, int64Local, RoundMode::CAST_ROUND, INT64_PER_BLOCK);
    PipeBarrier<PIPE_ALL>();
    N_ = inputLocal.GetValue(0);
    M_ = inputLocal.GetValue(1);
    PipeBarrier<PIPE_ALL>();
}

// ------------------------------- Pre phase (sum_r) -------------------------------

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::ProcessPre()
{
    if (sumRAddr_ != nullptr) {
        return;
    }
    if (GetBlockIdx() == 0) {
        InitOutput<float>(sumRWorkspaceGm_, 1, 0.0f);
        uint64_t loopTime = (nShape_ + PRE_MAX_ONCE_NUM - 1) / PRE_MAX_ONCE_NUM;
        uint64_t preEleNum = (nShape_ + loopTime - 1) / loopTime;
        uint64_t lastEleNum = nShape_ - preEleNum * (loopTime - 1);

        if (loopTime == 1) {
            ComputeSumROnce(0, lastEleNum);
        } else {
            for (uint64_t i = 0; i + 1 < loopTime; i++) {
                ComputeSumR(i * preEleNum, preEleNum);
            }
            ComputeSumR((loopTime - 1) * preEleNum, lastEleNum);
        }
    }
    SyncAll();
}

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::ComputeSumR(uint64_t gmOffset, uint64_t num)
{
    LocalTensor<T> rcInUb = preInQue_.AllocTensor<T>();
    DataCopyExtParams copyParams{1, (uint32_t)(num * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(rcInUb, rInGm_[gmOffset], copyParams, padParams);
    preInQue_.EnQue(rcInUb);
    preInQue_.DeQue<T>();

    LocalTensor<float> workLocal = preTmpBuf_.Get<float>();
    event_t eventIdVToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    if constexpr (IS_REDUCED) {
        LocalTensor<float> inputCast = preCastBuf_.Get<float>();
        Cast(inputCast, rcInUb, RoundMode::CAST_NONE, num);
        PipeBarrier<PIPE_V>();
        ReduceSum(inputCast, inputCast, workLocal, num);
        SetFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
        SetAtomicAdd<float>();
        DataCopyPad(sumRWorkspaceGm_, inputCast, {1, (uint16_t)sizeof(float), 0, 0});
        SetAtomicNone();
    } else {
        ReduceSum(rcInUb, rcInUb, workLocal, num);
        SetFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
        SetAtomicAdd<float>();
        DataCopyPad(sumRWorkspaceGm_, rcInUb, {1, (uint16_t)sizeof(float), 0, 0});
        SetAtomicNone();
    }
    preInQue_.FreeTensor(rcInUb);
}

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::ComputeSumROnce(uint64_t gmOffset, uint64_t num)
{
    LocalTensor<T> rcInUb = preInQue_.AllocTensor<T>();
    DataCopyExtParams copyParams{1, (uint32_t)(num * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(rcInUb, rInGm_[gmOffset], copyParams, padParams);
    preInQue_.EnQue(rcInUb);
    preInQue_.DeQue<T>();

    LocalTensor<float> workLocal = preTmpBuf_.Get<float>();
    event_t eventIdVToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    if constexpr (IS_REDUCED) {
        LocalTensor<float> inputCast = preCastBuf_.Get<float>();
        Cast(inputCast, rcInUb, RoundMode::CAST_NONE, num);
        PipeBarrier<PIPE_V>();
        ReduceSum(inputCast, inputCast, workLocal, num);
        SetFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
        DataCopyPad(sumRWorkspaceGm_, inputCast, {1, (uint16_t)sizeof(float), 0, 0});
    } else {
        ReduceSum(rcInUb, rcInUb, workLocal, num);
        SetFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
        DataCopyPad(sumRWorkspaceGm_, rcInUb, {1, (uint16_t)sizeof(float), 0, 0});
    }
    preInQue_.FreeTensor(rcInUb);
}

// ------------------------------- R / C phase -------------------------------

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::ProcessR()
{
    if (GetBlockIdx() >= rCoreNumToUse_) {
        return;
    }
    // Each core owns rNumPerCore_ rows (tail core owns the remainder). rInGm_/
    // rOutGm_/sumurGm_ already point at this core's slice; loop it in sub-tiles
    // of RC_SUB_BUF_NUM so the UB footprint fits the 950 budget.
    int64_t total = (GetBlockIdx() == rCoreNumToUse_ - 1) ? nShape_ - (rCoreNumToUse_ - 1) * rNumPerCore_ :
                                                            rNumPerCore_;
    for (int64_t off = 0; off < total; off += RC_SUB_BUF_NUM) {
        int64_t chunk = total - off > RC_SUB_BUF_NUM ? RC_SUB_BUF_NUM : total - off;
        CopyInR(off, chunk);
        CopyInSumur(off, chunk);
        ComputeR(chunk);
        CopyOutR(off, chunk);
    }
}

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::CopyInR(int64_t baseOffset, int64_t num)
{
    LocalTensor<T> rInput = rcInQue_.AllocTensor<T>();
    DataCopy(rInput, rInGm_[baseOffset], CeilDiv(num, NUM_PER_BLOCK) * NUM_PER_BLOCK);
    rcInQue_.EnQue(rInput);
}

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::CopyInSumur(int64_t baseOffset, int64_t num)
{
    LocalTensor<float> sumurInput = sumurcQue_.AllocTensor<float>();
    constexpr int64_t FLOAT_PER_BLOCK = ONE_BLK / sizeof(float);
    DataCopy(sumurInput, sumurGm_[baseOffset], CeilDiv(num, FLOAT_PER_BLOCK) * FLOAT_PER_BLOCK);
    sumurcQue_.EnQue(sumurInput);
}

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::ComputeR(int64_t num)
{
    LocalTensor<T> rInput = rcInQue_.DeQue<T>();
    LocalTensor<float> sumurInput = sumurcQue_.DeQue<float>();
    LocalTensor<T> output = rcOutQue_.AllocTensor<T>();

    // Work on whole vector repeats so the tail lanes are actually computed.
    const int64_t vecNum = CeilDiv(num, VEC_ALIGN) * VEC_ALIGN;
    float scalarVal = (1.0f - beta3_) / M_;
    if constexpr (IS_REDUCED) {
        LocalTensor<float> rLocal = castInRBuf_.Get<float>();
        Cast(rLocal, rInput, RoundMode::CAST_NONE, vecNum);
        LocalTensor<float> outCast = castOutRBuf_.Get<float>();
        PipeBarrier<PIPE_V>();
        Muls(outCast, rLocal, beta3_, vecNum);
        PipeBarrier<PIPE_V>();
        Axpy(outCast, sumurInput, scalarVal, vecNum);
        PipeBarrier<PIPE_V>();
        Cast(output, outCast, RoundMode::CAST_RINT, vecNum);
        PipeBarrier<PIPE_V>();
    } else {
        Muls(output, rInput, beta3_, vecNum);
        PipeBarrier<PIPE_V>();
        Axpy(output, sumurInput, scalarVal, vecNum);
    }
    rcOutQue_.EnQue<T>(output);
    rcInQue_.FreeTensor(rInput);
    sumurcQue_.FreeTensor(sumurInput);
}

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::CopyOutR(int64_t baseOffset, int64_t num)
{
    LocalTensor<T> output = rcOutQue_.DeQue<T>();
    DataCopyParams dataCopyParams{1, (uint16_t)(num * sizeof(T)), 0, 0};
    DataCopyPad(rOutGm_[baseOffset], output, dataCopyParams);
    rcOutQue_.FreeTensor(output);
}

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::ProcessC()
{
    if (GetBlockIdx() >= cCoreNumToUse_) {
        return;
    }
    // Same sub-tile loop as ProcessR, over the c dimension (length m).
    int64_t total = (GetBlockIdx() == cCoreNumToUse_ - 1) ? mShape_ - (cCoreNumToUse_ - 1) * cNumPerCore_ :
                                                            cNumPerCore_;
    for (int64_t off = 0; off < total; off += RC_SUB_BUF_NUM) {
        int64_t chunk = total - off > RC_SUB_BUF_NUM ? RC_SUB_BUF_NUM : total - off;
        CopyInC(off, chunk);
        CopyInSumuc(off, chunk);
        ComputeC(chunk);
        CopyOutC(off, chunk);
    }
}

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::CopyInC(int64_t baseOffset, int64_t num)
{
    LocalTensor<T> cInput = rcInQue_.AllocTensor<T>();
    DataCopy(cInput, cInGm_[baseOffset], CeilDiv(num, NUM_PER_BLOCK) * NUM_PER_BLOCK);
    rcInQue_.EnQue(cInput);
}

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::CopyInSumuc(int64_t baseOffset, int64_t num)
{
    LocalTensor<float> sumucInput = sumurcQue_.AllocTensor<float>();
    constexpr int64_t FLOAT_PER_BLOCK = ONE_BLK / sizeof(float);
    DataCopy(sumucInput, sumucGm_[baseOffset], CeilDiv(num, FLOAT_PER_BLOCK) * FLOAT_PER_BLOCK);
    sumurcQue_.EnQue(sumucInput);
}

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::ComputeC(int64_t num)
{
    LocalTensor<T> cInput = rcInQue_.DeQue<T>();
    LocalTensor<float> sumucInput = sumurcQue_.DeQue<float>();
    LocalTensor<T> output = rcOutQue_.AllocTensor<T>();

    // Work on whole vector repeats so the tail lanes are actually computed.
    const int64_t vecNum = CeilDiv(num, VEC_ALIGN) * VEC_ALIGN;
    float scalarVal = (1.0f - beta3_) / N_;
    if constexpr (IS_REDUCED) {
        LocalTensor<float> cLocal = castInCBuf_.Get<float>();
        Cast(cLocal, cInput, RoundMode::CAST_NONE, vecNum);
        LocalTensor<float> outCast = castOutCBuf_.Get<float>();
        PipeBarrier<PIPE_V>();
        Muls(outCast, cLocal, beta3_, vecNum);
        PipeBarrier<PIPE_V>();
        Axpy(outCast, sumucInput, scalarVal, vecNum);
        PipeBarrier<PIPE_V>();
        Cast(output, outCast, RoundMode::CAST_RINT, vecNum);
        PipeBarrier<PIPE_V>();
    } else {
        Muls(output, cInput, beta3_, vecNum);
        PipeBarrier<PIPE_V>();
        Axpy(output, sumucInput, scalarVal, vecNum);
    }
    rcOutQue_.EnQue<T>(output);
    rcInQue_.FreeTensor(cInput);
    sumurcQue_.FreeTensor(sumucInput);
}

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::CopyOutC(int64_t baseOffset, int64_t num)
{
    LocalTensor<T> output = rcOutQue_.DeQue<T>();
    DataCopyParams dataCopyParams{1, (uint16_t)(num * sizeof(T)), 0, 0};
    DataCopyPad(cOutGm_[baseOffset], output, dataCopyParams);
    rcOutQue_.FreeTensor(output);
}

// ------------------------------- Param phase -------------------------------

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::ProcessParam()
{
    const int64_t totalRcCores = rRcCoreNumToUse_ * cRcCoreNumToUse_;
    if (blockIdx_ >= totalRcCores) {
        return;
    }

    InitProcessParam();

    // calc denominator once, not in cycle
    float denominator = beta3_ * sumR_ / N_ + (1.0f - beta3_) * sumURC_ / (M_ * N_);
    rcCoefficient_ = 1.0f / denominator;

    // 2D core mapping: rows split over rRcCoreNumToUse_, columns split over cRcCoreNumToUse_.
    const int64_t rCoreIdx = blockIdx_ / cRcCoreNumToUse_;
    const int64_t cCoreIdx = blockIdx_ % cRcCoreNumToUse_;
    rRcBlockOffset_ = rCoreIdx * rRcNumPerCore_;
    cRcBlockOffset_ = cCoreIdx * cRcNumPerCore_;

    // m==1 always uses the register-SIMD path. The general path degenerates to
    // one column per tile when m==1 and is ~38x slower on large n (n=89478000:
    // 6.6ms vs 254ms); on small m==1 shapes both paths are equally fast (~10us),
    // so there is no reason to keep a shape threshold. m==1 implies
    // cRcCoreNumToUse_ == 1, hence cRcBlockOffset_ is always 0 here.
    if (mShape_ == 1) {
        ProcessParamM1(rCoreIdx);
        return;
    }

    const bool isTailRowCore = (rCoreIdx == rRcCoreNumToUse_ - 1);
    const int64_t rNum = isTailRowCore ? rRcNumOnTailCore_ : rRcNumPerCore_;
    const int64_t cNum = (cCoreIdx == cRcCoreNumToUse_ - 1) ? cRcNumOnTailCore_ : cRcNumPerCore_;
    ProcessParamBlock(rNum, cNum);
}

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::ProcessParamM1(int64_t rCoreIdx)
{
    // m==1 register-level SIMD param update. Reads the R/C phase outputs
    // (r_out/c_out) back from GM -- already rounded to the operator output
    // dtype -- casts to fp32 at register level, computes in fp32 and casts back.
    constexpr int64_t CAST_AL = CAST_ALIGN;
    float c0 = 0.0f;
    {
        LocalTensor<T> cScalar = scalarBuf_.Get<T>();
        DataCopyExtParams cp{1, (uint32_t)sizeof(T), 0, 0, 0};
        DataCopyPadExtParams<T> pp{false, 0, 0, 0};
        DataCopyPad(cScalar, cOutGm_, cp, pp);
        event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(ev);
        WaitFlag<HardEvent::MTE2_S>(ev);
        T cv = cScalar.GetValue(0);
        if constexpr (AscendC::IsSameType<T, float>::value) {
            c0 = (float)cv;
        } else if constexpr (AscendC::IsSameType<T, bfloat16_t>::value) {
            uint16_t cbits = (uint16_t&)cv; // bf16 bits = top 16 of fp32
            uint32_t cb32 = (uint32_t)cbits << 16;
            c0 = (float&)cb32;
        } else { // half
            // ScalarCast only supports fp32->half(CAST_ODD)/fp32->int32 on dav_3510;
            // ScalarCast<float, half, CAST_NONE> takes the illegal-mode branch and
            // returns 0. half->float must use the plain scalar conversion.
            c0 = static_cast<float>(cv);
        }
    }
    float c0rc = c0 * rcCoefficient_;
    float mScalar = 1.0f - lr_ * weightDecay_;

    // Tail row core: use rCoreIdx (blockIdx_ / cRcCoreNumToUse_), not blockIdx_,
    // so this stays correct if column-splitting ever applies to m==1 as well.
    int64_t total = (rCoreIdx == rRcCoreNumToUse_ - 1) ? rRcNumOnTailCore_ : rRcNumPerCore_;
    for (int64_t off = 0; off < total; off += M1_CHUNK) {
        int64_t cur = (total - off > M1_CHUNK) ? M1_CHUNK : total - off;
        int64_t g = rRcBlockOffset_ + off;
        auto rIn = m1InRQue_.AllocTensor<T>(); // r_out (bf16)
        auto mIn = m1InMQue_.AllocTensor<T>();
        auto pIn = m1InPQue_.AllocTensor<T>();
        DataCopyExtParams ct{1, (uint32_t)(cur * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pp{false, 0, 0, 0};
        GlobalTensor<T> rOutG;
        rOutG.SetGlobalBuffer((__gm__ T*)rOut_);
        GlobalTensor<T> mInG;
        mInG.SetGlobalBuffer((__gm__ T*)mIn_);
        GlobalTensor<T> pInG;
        pInG.SetGlobalBuffer((__gm__ T*)paramIn_);
        DataCopyPad(rIn, rOutG[g], ct, pp);
        DataCopyPad(mIn, mInG[g], ct, pp);
        DataCopyPad(pIn, pInG[g], ct, pp);
        m1InRQue_.EnQue(rIn);
        m1InMQue_.EnQue(mIn);
        m1InPQue_.EnQue(pIn);
        auto rT = m1InRQue_.DeQue<T>();
        auto mT = m1InMQue_.DeQue<T>();
        auto pT = m1InPQue_.DeQue<T>();
        auto out = m1OutPQue_.AllocTensor<T>();
        // register VF does bf16->fp32 Cast, compute, fp32->bf16 Cast (all Reg::)
        {
            __ubuf__ T* rAddr = (__ubuf__ T*)rT.GetPhyAddr();
            __ubuf__ T* mAddr = (__ubuf__ T*)mT.GetPhyAddr();
            __ubuf__ T* pAddr = (__ubuf__ T*)pT.GetPhyAddr();
            __ubuf__ T* oAddr = (__ubuf__ T*)out.GetPhyAddr();
            uint32_t totalLen = (uint32_t)cur;
            asc_vf_call<M1ParamUpdateVecFull<T>>(totalLen, rAddr, mAddr, pAddr, oAddr, c0rc, lr_, mScalar);
        }
        m1OutPQue_.EnQue<T>(out);
        auto oD = m1OutPQue_.DeQue<T>();
        DataCopyPad(paramOutGm_[g], oD, {1, (uint16_t)(cur * sizeof(T)), 0, 0});
        m1OutPQue_.FreeTensor(oD);
        m1InRQue_.FreeTensor(rT);
        m1InMQue_.FreeTensor(mT);
        m1InPQue_.FreeTensor(pT);
    }
}

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::InitProcessParam()
{
    rOutGm_.SetGlobalBuffer((__gm__ T*)rOut_);
    cOutGm_.SetGlobalBuffer((__gm__ T*)cOut_);

    if (sumRAddr_ == nullptr) {
        LocalTensor<float> inputLocal = scalarBuf_.Get<float>();
        DataCopyExtParams scalarCopyParams{1, sizeof(float), 0, 0, 0};
        DataCopyPadExtParams<float> scalarPadParams{false, 0, 0, 0};
        DataCopyPad(inputLocal, sumRWorkspaceGm_, scalarCopyParams, scalarPadParams);
        event_t eventIdMte2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
        WaitFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
        sumR_ = inputLocal.GetValue(0);
    }
}

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::ProcessParamBlock(int64_t rNum, int64_t cNum)
{
    const int64_t rLoopCount = CeilDiv(rNum, rRcNumPerLoop_);
    const int64_t cLoopCount = CeilDiv(cNum, cRcNumPerLoop_);
    int64_t curRNum = rRcNumPerLoop_;
    int64_t curCNum = 0;
    int64_t rLoopIdx = 0;
    // non-tail r loop
    for (rLoopIdx = 0; rLoopIdx < rLoopCount - 1; ++rLoopIdx) {
        CopyInParamr(rLoopIdx, curRNum);
        int64_t cLoopIdx = 0;
        // non-tail c loop
        for (cLoopIdx = 0; cLoopIdx < cLoopCount - 1; ++cLoopIdx) {
            curCNum = cRcNumPerLoop_;
            CalcParam(rLoopIdx, cLoopIdx, curRNum, curCNum);
        }
        // tail c loop
        curCNum = cNum - (cLoopCount - 1) * cRcNumPerLoop_;
        CalcParam(rLoopIdx, cLoopIdx, curRNum, curCNum);
        inQueR_.FreeTensor(rRcLocalTensor_);
    }

    // tail r loop
    curRNum = rNum - (rLoopCount - 1) * rRcNumPerLoop_;
    if (curRNum % NUM_PER_BLOCK == 0) {
        CopyInParamr(rLoopIdx, curRNum);
    } else {
        CopyInNotAlignedParamr(rLoopIdx, curRNum);
    }
    int64_t cLoopIdx = 0;
    for (cLoopIdx = 0; cLoopIdx < cLoopCount - 1; ++cLoopIdx) {
        curCNum = cRcNumPerLoop_;
        CalcParam(rLoopIdx, cLoopIdx, curRNum, curCNum);
    }
    // tail c loop
    curCNum = cNum - (cLoopCount - 1) * cRcNumPerLoop_;
    CalcParam(rLoopIdx, cLoopIdx, curRNum, curCNum);
    inQueR_.FreeTensor(rRcLocalTensor_);
}

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::CopyInParamr(int64_t loopIdx, int64_t dataCount)
{
    LocalTensor<T> rLocal = inQueR_.AllocTensor<T>();
    int64_t offset = rRcBlockOffset_ + loopIdx * rRcNumPerLoop_;
    DataCopy(rLocal, rOutGm_[offset], dataCount);
    inQueR_.EnQue(rLocal);
    rRcLocalTensor_ = inQueR_.DeQue<T>();
}

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::CopyInNotAlignedParamr(int64_t loopIdx, int64_t dataCount)
{
    DataCopyParams dataCopyParams{1, (uint16_t)(dataCount * sizeof(T)), 0, 0};
    uint8_t rightPadding = NUM_PER_BLOCK * CeilDiv(dataCount, NUM_PER_BLOCK) - dataCount;
    DataCopyPadParams padParams{true, 0, rightPadding, 0};

    LocalTensor<T> rLocal = inQueR_.AllocTensor<T>();
    int64_t offset = rRcBlockOffset_ + loopIdx * rRcNumPerLoop_;
    DataCopyPad(rLocal, rOutGm_[offset], dataCopyParams, padParams);
    inQueR_.EnQue(rLocal);
    rRcLocalTensor_ = inQueR_.DeQue<T>();
}

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::CopyInParamc(int64_t loopIdx, int64_t dataCount)
{
    LocalTensor<T> cLocal = inQueC_.AllocTensor<T>();
    int64_t offset = cRcBlockOffset_ + loopIdx * cRcNumPerLoop_;
    DataCopy(cLocal, cOutGm_[offset], dataCount);
    inQueC_.EnQue(cLocal);
}

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::CopyInNotAlignedParamc(int64_t loopIdx, int64_t dataCount)
{
    DataCopyParams dataCopyParams{1, (uint16_t)(dataCount * sizeof(T)), 0, 0};
    uint8_t rightPadding = NUM_PER_BLOCK * CeilDiv(dataCount, NUM_PER_BLOCK) - dataCount;
    DataCopyPadParams padParams{true, 0, rightPadding, 0};

    LocalTensor<T> cLocal = inQueC_.AllocTensor<T>();
    int64_t offset = cRcBlockOffset_ + loopIdx * cRcNumPerLoop_;
    DataCopyPad(cLocal, cOutGm_[offset], dataCopyParams, padParams);
    inQueC_.EnQue(cLocal);
}

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::CopyInParam(int64_t rLoopIdx, int64_t cLoopIdx, int64_t curRNum,
                                                      int64_t curCNum)
{
    LocalTensor<T> paramLocal = inQueParam_.AllocTensor<T>();
    int64_t startRow = rRcBlockOffset_ + rLoopIdx * rRcNumPerLoop_;
    int64_t startCol = cRcBlockOffset_ + cLoopIdx * cRcNumPerLoop_;
    int64_t startOffset = startRow * mShape_ + startCol;
    int64_t alignedCNum = CeilDiv(curCNum, NUM_PER_BLOCK) * NUM_PER_BLOCK;
    for (int64_t i = 0; i < curRNum; ++i) {
        DataCopy(paramLocal[i * alignedCNum], paramInGm_[startOffset + i * mShape_], alignedCNum);
    }
    inQueParam_.EnQue(paramLocal);
}

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::CopyInNotAlignedParam(int64_t rLoopIdx, int64_t cLoopIdx, int64_t curRNum,
                                                                int64_t curCNum)
{
    LocalTensor<T> paramLocal = inQueParam_.AllocTensor<T>();
    int64_t startRow = rRcBlockOffset_ + rLoopIdx * rRcNumPerLoop_;
    int64_t startCol = cRcBlockOffset_ + cLoopIdx * cRcNumPerLoop_;
    int64_t startOffset = startRow * mShape_ + startCol;
    int64_t alignedCNum = NUM_PER_BLOCK * CeilDiv(curCNum, NUM_PER_BLOCK);
    DataCopyParams dataCopyParams{1, (uint16_t)(curCNum * sizeof(T)), 0, 0};
    uint8_t rightPadding = alignedCNum - curCNum;
    DataCopyPadParams padParams{true, 0, rightPadding, 0};
    for (int64_t i = 0; i < curRNum; ++i) {
        DataCopyPad(paramLocal[i * alignedCNum], paramInGm_[startOffset + i * mShape_], dataCopyParams, padParams);
    }
    inQueParam_.EnQue(paramLocal);
}

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::CopyInm(int64_t rLoopIdx, int64_t cLoopIdx, int64_t curRNum, int64_t curCNum)
{
    LocalTensor<T> mLocal = inQuem_.AllocTensor<T>();
    int64_t startRow = rRcBlockOffset_ + rLoopIdx * rRcNumPerLoop_;
    int64_t startCol = cRcBlockOffset_ + cLoopIdx * cRcNumPerLoop_;
    int64_t startOffset = startRow * mShape_ + startCol;
    int64_t alignedCNum = CeilDiv(curCNum, NUM_PER_BLOCK) * NUM_PER_BLOCK;
    for (int64_t i = 0; i < curRNum; ++i) {
        DataCopy(mLocal[i * alignedCNum], mGm_[startOffset + i * mShape_], alignedCNum);
    }
    inQuem_.EnQue(mLocal);
}

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::CopyInNotAlignedm(int64_t rLoopIdx, int64_t cLoopIdx, int64_t curRNum,
                                                            int64_t curCNum)
{
    LocalTensor<T> mLocal = inQuem_.AllocTensor<T>();
    int64_t startRow = rRcBlockOffset_ + rLoopIdx * rRcNumPerLoop_;
    int64_t startCol = cRcBlockOffset_ + cLoopIdx * cRcNumPerLoop_;
    int64_t startOffset = startRow * mShape_ + startCol;
    int64_t alignedCNum = NUM_PER_BLOCK * CeilDiv(curCNum, NUM_PER_BLOCK);
    DataCopyParams dataCopyParams{1, (uint16_t)(curCNum * sizeof(T)), 0, 0};
    uint8_t rightPadding = alignedCNum - curCNum;
    DataCopyPadParams padParams{true, 0, rightPadding, 0};
    for (int64_t i = 0; i < curRNum; ++i) {
        DataCopyPad(mLocal[i * alignedCNum], mGm_[startOffset + i * mShape_], dataCopyParams, padParams);
    }
    inQuem_.EnQue(mLocal);
}

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::CalcParam(int64_t rLoopIdx, int64_t cLoopIdx, int64_t curRNum,
                                                    int64_t curCNum)
{
    if ((curRNum % NUM_PER_BLOCK == 0) && (curCNum % NUM_PER_BLOCK == 0)) {
        CopyInParamc(cLoopIdx, curCNum);
        CopyInParam(rLoopIdx, cLoopIdx, curRNum, curCNum);
        CopyInm(rLoopIdx, cLoopIdx, curRNum, curCNum);
        ComputeParam(curRNum, curCNum);
        CopyOutParam(rLoopIdx, cLoopIdx, curRNum, curCNum);
        return;
    }

    CopyInNotAlignedParamc(cLoopIdx, curCNum);
    CopyInNotAlignedm(rLoopIdx, cLoopIdx, curRNum, curCNum);
    CopyInNotAlignedParam(rLoopIdx, cLoopIdx, curRNum, curCNum);
    int64_t alignedCNum = NUM_PER_BLOCK * CeilDiv(curCNum, NUM_PER_BLOCK);
    ComputeParam(curRNum, alignedCNum);
    CopyOutParam(rLoopIdx, cLoopIdx, curRNum, curCNum);
}

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::ComputeParam(int64_t curRNum, int64_t curCNum)
{
    int64_t alignedCNum = NUM_PER_BLOCK * CeilDiv(curCNum, NUM_PER_BLOCK);
    curCNum = alignedCNum;
    LocalTensor<T> cLocal = inQueC_.DeQue<T>();
    LocalTensor<T> mLocal = inQuem_.DeQue<T>();
    LocalTensor<T> paramInLocal = inQueParam_.DeQue<T>();
    LocalTensor<T> paramOutLocal = outQueParam_.AllocTensor<T>();
    int64_t dataCount = curCNum * curRNum;

    LocalTensor<float> ub1 = ub1Buf_.Get<float>();
    LocalTensor<float> ub2 = ub2Buf_.Get<float>();
    LocalTensor<float> ub3 = ub3Buf_.Get<float>();

    // fp32 views of the inputs (cast for reduced precision)
    LocalTensor<float> rF;
    LocalTensor<float> cF;
    LocalTensor<float> mF;
    LocalTensor<float> pF;
    if constexpr (IS_REDUCED) {
        rF = castInRBuf_.Get<float>();
        cF = castInCBuf_.Get<float>();
        mF = castmBuf_.Get<float>();
        pF = castParamBuf_.Get<float>();
        Cast(rF, rRcLocalTensor_, RoundMode::CAST_NONE, CeilDiv(curRNum, CAST_ALIGN) * CAST_ALIGN);
        Cast(cF, cLocal, RoundMode::CAST_NONE, curCNum);
        Cast(mF, mLocal, RoundMode::CAST_NONE, dataCount);
        Cast(pF, paramInLocal, RoundMode::CAST_NONE, dataCount);
        PipeBarrier<PIPE_V>();
    } else {
        rF = rRcLocalTensor_;
        cF = cLocal;
        mF = mLocal;
        pF = paramInLocal;
    }

    // ub3: r*c (per-row scalar Muls)
    CalcRcCycleMode(ub3, cF, rF, curRNum, curCNum);
    PipeBarrier<PIPE_V>();
    // ub1: rc*coefficient
    Muls(ub1, ub3, rcCoefficient_, dataCount);
    PipeBarrier<PIPE_V>();
    // ub2 = sqrt(1/S)
    Sqrt(ub2, ub1, dataCount);
    PipeBarrier<PIPE_V>();
    // lr*m
    Muls(mF, mF, lr_, dataCount);
    PipeBarrier<PIPE_V>();
    // (m*lr) / ub2
    Div(ub2, mF, ub2, dataCount);
    PipeBarrier<PIPE_V>();

    // (1 - lr * weight_decay) * param
    float mScalar = 1.0f - lr_ * weightDecay_;
    Muls(pF, pF, mScalar, dataCount);
    PipeBarrier<PIPE_V>();

    if constexpr (IS_REDUCED) {
        Sub(pF, pF, ub2, dataCount);
        PipeBarrier<PIPE_V>();
        Cast(paramOutLocal, pF, RoundMode::CAST_RINT, dataCount);
        PipeBarrier<PIPE_V>();
    } else {
        Sub(paramOutLocal, pF, ub2, dataCount);
        PipeBarrier<PIPE_V>();
    }

    outQueParam_.EnQue<T>(paramOutLocal);
    inQueC_.FreeTensor(cLocal);
    inQuem_.FreeTensor(mLocal);
    inQueParam_.FreeTensor(paramInLocal);
}

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::CalcRcCycleMode(LocalTensor<float>& dst, LocalTensor<float>& src,
                                                          LocalTensor<float>& srcScalar, int64_t curRNum,
                                                          int64_t curCNum)
{
    // srcScalar lives in UB written by MTE2 (fp32 path) or by Vector cast (reduced path)
    if constexpr (IS_REDUCED) {
        event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(eventId);
        WaitFlag<HardEvent::V_S>(eventId);
    } else {
        event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(eventId);
        WaitFlag<HardEvent::MTE2_S>(eventId);
    }
    for (int64_t rLoopIdx = 0; rLoopIdx < curRNum; ++rLoopIdx) {
        int64_t dstOffset = rLoopIdx * curCNum;
        Muls(dst[dstOffset], src, srcScalar.GetValue(rLoopIdx), curCNum);
    }
}

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::CopyOutParam(int64_t rLoopIdx, int64_t cLoopIdx, int64_t curRNum,
                                                       int64_t curCNum)
{
    LocalTensor<T> paramLocal = outQueParam_.DeQue<T>();
    int64_t startRow = rRcBlockOffset_ + rLoopIdx * rRcNumPerLoop_;
    int64_t startCol = cRcBlockOffset_ + cLoopIdx * cRcNumPerLoop_;
    int64_t startOffset = startRow * mShape_ + startCol;
    if (curCNum % NUM_PER_BLOCK == 0) {
        for (int64_t i = 0; i < curRNum; ++i) {
            DataCopy(paramOutGm_[startOffset + i * mShape_], paramLocal[i * curCNum], curCNum);
        }
    } else {
        int64_t alignedCNum = NUM_PER_BLOCK * CeilDiv(curCNum, NUM_PER_BLOCK);
        DataCopyParams dataCopyParams{1, (uint16_t)(curCNum * sizeof(T)), 0, 0};
        for (int64_t i = 0; i < curRNum; ++i) {
            DataCopyPad(paramOutGm_[startOffset + i * mShape_], paramLocal[i * alignedCNum], dataCopyParams);
        }
    }
    outQueParam_.FreeTensor(paramLocal);
}

template <typename T>
__aicore__ inline void ApplyCamePart4<T>::Process()
{
    if (nShape_ <= 0 || mShape_ <= 0) {
        return;
    }

    ProcessPre();

    ProcessR();

    ProcessC();

    // multi-core sync: r_out / c_out are consumed by the param phase
    SyncAll();

    ProcessParam();
}

} // namespace NsApplyCamePart4
#endif // APPLY_CAME_PART4_H
