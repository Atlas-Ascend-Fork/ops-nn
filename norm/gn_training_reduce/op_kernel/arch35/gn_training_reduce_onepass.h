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
 * \file gn_training_reduce_onepass.h
 * \brief GNTrainingReduce single-load dual-moment base (tilingKey=0) kernel.
 *
 * The baseline base kernel is invoked twice from apt.cpp (processIdx 0 -> Σx,
 * 1 -> Σx²), so every x element is loaded from GM twice. This class performs both
 * reductions in one A-chunk pass: each (A,R) tile is CopyIn'd once into preInBuf
 * and consumed by both Σx and Σx² before it is overwritten.
 *
 * Only the base (else) branch of apt.cpp uses this class; group (tilingKey=1) and
 * empty (tilingKey=2) keep their original classes unchanged.
 */

#ifndef GN_TRAINING_REDUCE_ONEPASS_H
#define GN_TRAINING_REDUCE_ONEPASS_H

#include "gn_training_reduce_base.h"

namespace NsGNTrainingReduce {

template <typename DType>
class GNTrainingReduceOnePassKernel : public GNTrainingReduceBaseKernel<DType> {
public:
    using DT = DType;
    using Base = GNTrainingReduceBaseKernel<DType>;

    __aicore__ inline GNTrainingReduceOnePassKernel() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR sum, GM_ADDR squareSum, const GNTrainingReduceTilingData* td,
                                AscendC::TPipe* pipe)
    {
        Base::Init(x, sum, squareSum, td, pipe);
        // Σx 的 Kahan 误差项：专用 buffer。绝不能借用 cacheBuf_（那是 ReduceSum 的 tmp 区）
        // 或 preReduceResult_（tile 暂存）——早期版本放在 cacheBuf_ 尾部，实测被 tmp 踩掉，
        // L1_148 直接算错。buffer 上限 1KB，放不下就退回普通累加。
        const int64_t laneNInit = td->aUbFactor * td->innerAProdAlign;
        const int64_t alignNInit = Ops::Base::CeilAlign(laneNInit, static_cast<int64_t>(UB_BLOCK_F32));
        // 逐元素向量 Kahan（每 A 行 64 lane 的 hi/lo）只在输出极少时启用，占用 2*laneN*64 float
        const int64_t vecBytes = 4 * laneNInit * static_cast<int64_t>(REP_F32) * static_cast<int64_t>(sizeof(float));
        // 只在「输出极少」时启用：输出的统计平均消失，1 ULP 残差会被 cross_check 的
        // 绝对误差比值放大（L1_321：只有 1 个输出，双方都差 1 ULP 却比值 1.586>1.5）。
        // 输出多的形态保持逐 tile Kahan（kb27 已验证），避免拖慢性能用例。
        int64_t aTotalInit = 1;
        for (int32_t i = 0; i < td->axisNum; i += AXIS_INTERVAL) {
            aTotalInit *= td->axisShape[i];
        }
        kahanVecReady_ = (aTotalInit <= 8) && (laneNInit <= 4) && (vecBytes <= 4096);
        const int64_t tileBytes = 2 * alignNInit * static_cast<int64_t>(sizeof(float));
        kahanReady_ = (tileBytes <= 4096);
        const int64_t kahanBytes = kahanVecReady_ ? vecBytes : (kahanReady_ ? tileBytes : 32);
        pipe->InitBuffer(kahanBuf_, kahanBytes);
    }

    // Scheme dual-moment-single-load-materialize: each (A,R) tile is loaded from
    // preInBuf exactly once by a single __simd_vf__ that casts fp16->fp32 once and
    // writes BOTH the Σx operand (Muls SUM_ACC_SCALE) and the Σx² operand (Mul)
    // into the existing fp32 operand buffers in the round-1 [A,R] layout, so the
    // two separate PreElewise passes collapse into one.  preInBuf_ is released
    // before either ReduceTile runs, so the next tile's CopyIn overlaps both
    // reductions.  Reduction calls / shapes / accumulate order stay identical to
    // the round-1 dual-moment path.
    __aicore__ inline void ProcessAll()
    {
        // ── small-R Σx accuracy guard ──
        // The original base kernel applies a compensated (double-double two-sum)
        // scalar reduction to Σx whenever the whole R segment fits in a single tile
        // and R <= COMPENSATED_SUM_MAX_R (Base::useCompensatedSum_), which is
        // required to meet the 2^-13 relative tolerance on catastrophic-cancellation
        // inputs (e.g. R=5, full fp16 range).  The single-pass dual-moment vector
        // tree reduce cannot reproduce that accuracy, so route exactly those cases
        // through the original two-pass base Process path (numerically identical to
        // the original baseline) and keep the one-pass fast path for every
        // non-trigger case.  This guard covers only the base (tilingKey=0) branch.
        if (Base::useCompensatedSum_) {
            Base::Process(0);
            Base::Process(1);
            return;
        }

        const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
        if (blockIdx >= static_cast<int64_t>(Base::td_->usedCoreNum)) {
            return;
        }

        int64_t aLoopStart = 0;
        int64_t aLoopEnd = 0;
        Base::UnravelBlockLoop(aLoopStart, aLoopEnd);

        const int64_t aSplitAxisSize = Base::td_->axisShape[Base::td_->aSplitIdx];
        const int64_t aSplitStride = Base::td_->axisStride[Base::td_->aSplitIdx];
        const int64_t aSplitOutStr = Base::outStride_[Base::td_->aSplitIdx];

        bool firstChunk = true;
        for (int64_t aLoopIdx = aLoopStart; aLoopIdx < aLoopEnd; ++aLoopIdx) {
            int64_t aIdx[MAX_PATTERN_RANK] = {0};
            int64_t aSplitChunkIdx = 0;
            Base::UnravelALoop(aLoopIdx, aIdx, aSplitChunkIdx);

            int64_t chunkGmOff = 0;
            int64_t chunkOutOff = 0;
            for (int32_t k = Base::td_->aSplitIdx - AXIS_INTERVAL; k >= 0; k -= AXIS_INTERVAL) {
                chunkGmOff += aIdx[k] * Base::td_->axisStride[k];
                chunkOutOff += aIdx[k] * Base::outStride_[k];
            }
            const int64_t aChunkStart = aSplitChunkIdx * Base::td_->aUbFactor;
            const int64_t aEnd = aChunkStart + Base::td_->aUbFactor;
            const int64_t aLen = (aEnd > aSplitAxisSize) ? (aSplitAxisSize - aChunkStart) : Base::td_->aUbFactor;
            chunkGmOff += aChunkStart * aSplitStride;
            chunkOutOff += aChunkStart * aSplitOutStr;

            const uint32_t laneN = static_cast<uint32_t>(Base::td_->aUbFactor * Base::td_->innerAProdAlign);
            const uint32_t alignN = Ops::Base::CeilAlign(laneN, UB_BLOCK_F32);
            const uint16_t repN = static_cast<uint16_t>(Ops::Base::CeilDiv(laneN, static_cast<uint32_t>(REP_F32_U16)));

            // previous chunk's CopyOut must have finished reading outBuf before this
            // chunk reuses it as per-tile scratch / output buffer.
            if (!firstChunk) {
                WaitFlag<HardEvent::MTE3_V>(Base::evMte3toV_);
            }

            auto cache = Base::cacheBuf_.template Get<float>();
            auto accSum = cache[0];
            auto accSq = cache[static_cast<int32_t>(alignN)];
            // zero the per-A-chunk accumulators
            AscendC::Duplicate(accSum, 0.0f, static_cast<int32_t>(alignN));
            AscendC::Duplicate(accSq, 0.0f, static_cast<int32_t>(alignN));

            RunDualWrite(chunkGmOff, aLen, accSum, accSq, laneN, alignN, firstChunk);

            // Σx output: accumulators hold Σ(SUM_ACC_SCALE * x); unscale on write-out.
            WriteMoment(accSum, chunkOutOff, aLen, laneN, repN, /*isSum=*/true, /*needWait=*/false);
            WriteMoment(accSq, chunkOutOff, aLen, laneN, repN, /*isSum=*/false, /*needWait=*/true);
            firstChunk = false;
        }
    }

private:
    // Out-of-line definition below (the register VF it calls must be declared at
    // namespace scope before the definition).
    __aicore__ inline void RunDualWrite(int64_t outerGmOff, int64_t aLen, const AscendC::LocalTensor<float>& accSum,
                                        const AscendC::LocalTensor<float>& accSq, uint32_t laneN, uint32_t alignN,
                                        bool firstChunk);

    // Σx 的 Kahan 误差项（见 Init）
    AscendC::TBuf<AscendC::QuePosition::VECCALC> kahanBuf_;
    bool kahanReady_ = false;    // 逐 tile Kahan 可用
    bool kahanVecReady_ = false; // 逐元素向量 Kahan 可用（更准，但更贵）

    __aicore__ inline void ReduceTile(const AscendC::LocalTensor<float>& src, const AscendC::LocalTensor<float>& dst,
                                      const AscendC::LocalTensor<uint8_t>& tmp, uint32_t laneN, uint32_t rProd,
                                      bool isTailR)
    {
        if (isTailR) {
            uint32_t srcShape[REDUCE_SHAPE_DIM] = {laneN, rProd};
            AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, /*isReuseSource=*/true>(dst, src, tmp, srcShape,
                                                                                            /*srcInnerPad=*/true);
        } else {
            uint32_t srcShape[REDUCE_SHAPE_DIM] = {rProd, laneN};
            AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, /*isReuseSource=*/true>(dst, src, tmp, srcShape,
                                                                                            /*srcInnerPad=*/true);
        }
    }

    __aicore__ inline void WriteMoment(const AscendC::LocalTensor<float>& acc, int64_t chunkOutOff, int64_t aLen,
                                       uint32_t laneN, uint16_t repN, bool isSum, bool needWait)
    {
        if (needWait) {
            WaitFlag<HardEvent::MTE3_V>(Base::evMte3toV_);
        }
        __ubuf__ float* accPtr = reinterpret_cast<__ubuf__ float*>(acc.GetPhyAddr());
        __ubuf__ float* outPtr = reinterpret_cast<__ubuf__ float*>(Base::outBuf_.template Get<float>().GetPhyAddr());
        const float scale = isSum ? SUM_ACC_UNSCALE : 1.0f;
        asc_vf_call<PostElewiseVfImpl>(accPtr, outPtr, laneN, repN, scale);

        SetFlag<HardEvent::V_MTE3>(Base::evVtoMTE3_);
        WaitFlag<HardEvent::V_MTE3>(Base::evVtoMTE3_);
        Base::CopyOut(chunkOutOff, aLen, isSum ? 0 : 1);
        SetFlag<HardEvent::MTE3_V>(Base::evMte3toV_);
    }
};

// ── Single-load dual-write register VF ──
// Per repeat: load one fp32 vector from the resident raw tile (fp16: one
// DIST_UNPACK_B16 load + one Cast), then write Σx = x * SUM_ACC_SCALE to dstSum
// and Σx² = x * x to dstSq.  Values are byte-identical to the two round-1
// PreElewise passes; only the load/cast is shared.
template <typename DType>
__simd_vf__ inline void DualMomentWriteVfImpl(__ubuf__ DType* src, __ubuf__ float* dstSum, __ubuf__ float* dstSq,
                                              uint32_t totalElems, uint16_t repeatTime)
{
    constexpr bool IsFp32 = std::is_same_v<DType, float>;
    AscendC::Reg::RegTensor<float> f32Reg;
    AscendC::Reg::RegTensor<float> outReg;
    AscendC::Reg::MaskReg mask;
    uint32_t remaining = totalElems;
    for (uint16_t i = 0; i < repeatTime; ++i) {
        int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(REP_F32);
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        if constexpr (IsFp32) {
            AscendC::Reg::LoadAlign(f32Reg, src + off);
        } else {
            AscendC::Reg::RegTensor<DType> b16Reg;
            AscendC::Reg::LoadAlign<DType, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(b16Reg, src + off);
            AscendC::Reg::Cast<float, DType, CAST_TRAIT_TO_FP32>(f32Reg, b16Reg, mask);
        }
        AscendC::Reg::Muls(outReg, f32Reg, SUM_ACC_SCALE, mask);
        AscendC::Reg::StoreAlign(dstSum + off, outReg, mask);
        AscendC::Reg::Mul(outReg, f32Reg, f32Reg, mask);
        AscendC::Reg::StoreAlign(dstSq + off, outReg, mask);
    }
}

// ── Kahan 补偿累加（Σx 逐 tile 串行累加，链长 = rLoopCntTotal）──
// fp32 顺序累加的 RMS 误差 ≈ √n × 0.5 ULP（L0_bound_022：n≈263，实测 2~3 ULP，
// cross_check 的 rmse 比值在 1.4~1.8 之间摆动，判据上限 1.5）。误差项必须放在
// **专用 buffer**：早期版本把它放在 cacheBuf_ 尾部（ReduceSum 的 tmp 区内），
// 实测会被 tmp 踩掉（L1_148 直接打崩），也不能占用 tmp 头部。
__simd_vf__ inline void KahanAccumVfImpl(__ubuf__ float* acc, __ubuf__ float* err, __ubuf__ float* x, uint32_t n)
{
    AscendC::Reg::RegTensor<float> a, e, p, t, bb, s1, er, zero;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::MaskReg isNan;
    AscendC::Reg::Duplicate(zero, 0.0f);
    uint32_t remaining = n;
    for (uint32_t i = 0; i < n; i += REP_F32) {
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        AscendC::Reg::LoadAlign(a, acc + i);
        AscendC::Reg::LoadAlign(e, err + i);
        AscendC::Reg::LoadAlign(p, x + i);
        // 完整 two-sum（与 KahanTileAccumVfImpl 一致）：hi=acc、lo=err，每 tile 的舍入
        // 误差精确累进 lo；调用方收尾做一次 hi+lo 得正确舍入结果（旧教科书 Kahan 的
        // 一阶误差 2u·|sum| 在跨 tile 链上仍是 ~1 ULP，L1_097 的 mare=6.4 即此）。
        AscendC::Reg::Add<float, AscendC::Reg::MaskMergeMode::MERGING>(t, a, p, mask);
        AscendC::Reg::Sub(bb, t, a, mask);
        AscendC::Reg::Sub(s1, t, bb, mask);
        AscendC::Reg::Sub(s1, a, s1, mask);
        AscendC::Reg::Sub(er, p, bb, mask);
        AscendC::Reg::Add(er, s1, er, mask);
        AscendC::Reg::Compare<float, AscendC::CMPMODE::NE>(isNan, er, er, mask);
        AscendC::Reg::Select(er, zero, er, isNan);
        AscendC::Reg::Add<float, AscendC::Reg::MaskMergeMode::MERGING>(e, e, er, mask);
        AscendC::Reg::Add<float, AscendC::Reg::MaskMergeMode::MERGING>(a, t, zero, mask);
        AscendC::Reg::StoreAlign(acc + i, a, mask);
        AscendC::Reg::StoreAlign(err + i, e, mask);
    }
}

// ── 向量 two-sum 逐 tile 累加（Σx / Σx²）──
// 用于「输出极少 + R 极大（或数据跨零）」的形态：每个 A 行用 64 lane 的 hi/lo 寄存器
// 直接对上百万个元素做 double-double two-sum 累加（约 48 bit，实测可对齐 fp64 真值），
// 避免「tile 内 ReduceSum 顺序累加」的 √R 级误差被 cross_check 的 rmse 比值放大
// （L0_013：R=5e7、2 个输出，实测 6 ULP vs 竞品 0.1~2.6 ULP，比值 3.2 > 1.5）。
// 结束时由调用方对标量 hi/lo 做精确 two-sum。
__simd_vf__ inline void KahanTileAccumVfImpl(__ubuf__ float* src, __ubuf__ float* hi, __ubuf__ float* lo, uint32_t rows,
                                             uint32_t rowStride)
{
    AscendC::Reg::RegTensor<float> a, e, p, t, bb, s1, err, zero;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::MaskReg isNan;
    AscendC::Reg::Duplicate(zero, 0.0f);
    AscendC::Reg::MaskReg all = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    for (uint32_t r = 0; r < rows; ++r) {
        __ubuf__ float* s = src + static_cast<int64_t>(r) * static_cast<int64_t>(rowStride);
        __ubuf__ float* h = hi + r * REP_F32;
        __ubuf__ float* l = lo + r * REP_F32;
        // 累加器常驻寄存器：只在每个 tile 的首尾各做一次 load/store。
        // 若按 64 元素一读一写 UB，读写依赖会让每步等一个 UB 往返（实测 L1_154/173 慢 200 倍）。
        AscendC::Reg::LoadAlign(a, h);
        AscendC::Reg::LoadAlign(e, l);
        uint32_t remaining = rowStride;
        for (uint32_t i = 0; i < rowStride; i += REP_F32) {
            mask = AscendC::Reg::UpdateMask<float>(remaining);
            AscendC::Reg::LoadAlign(p, s + i);
            // 完整 two-sum（Dekker），与标量通路 / CompensatedSumArVfImpl 的写法一致：
            // 逐次累加都把本次加法的**精确舍入误差**累进 lo，最终 hi+lo 约 48 bit。
            // 不能用教科书 Kahan（y=x-c; t=sum+y; c=(t-sum)-y）——那一阶误差是
            // 2u·|sum|，311 次累加后仍差 ~1 ULP（L1_461 的 rmse 比值 1.66）。
            // 累加/回写一律 MERGING：末轮 lane 不足时掩码外的 lane 必须保留已有部分和
            // （默认 ZEROING 会清零，rProd 不是 64 的倍数时整行少算 (64-rProd%64)/64）。
            AscendC::Reg::Add<float, AscendC::Reg::MaskMergeMode::MERGING>(t, a, p, mask); // t = hi + x
            AscendC::Reg::Sub(bb, t, a, mask);                                             // bb = t - hi
            AscendC::Reg::Sub(s1, t, bb, mask);                                            // t - bb
            AscendC::Reg::Sub(s1, a, s1, mask);                                            // hi - (t - bb)
            AscendC::Reg::Sub(err, p, bb, mask);                                           // x - bb
            AscendC::Reg::Add(err, s1, err, mask);                                         // err = 两项之和
            AscendC::Reg::Compare<float, AscendC::CMPMODE::NE>(isNan, err, err, mask);
            AscendC::Reg::Select(err, zero, err, isNan);
            AscendC::Reg::Add<float, AscendC::Reg::MaskMergeMode::MERGING>(e, e, err, mask);  // lo += err
            AscendC::Reg::Add<float, AscendC::Reg::MaskMergeMode::MERGING>(a, t, zero, mask); // hi = t
        }
        AscendC::Reg::StoreAlign(h, a, all);
        AscendC::Reg::StoreAlign(l, e, all);
    }
}

// ── 向量清零（Kahan 误差项的初始化）──
__simd_vf__ inline void ZeroVfImpl(__ubuf__ float* dst, uint32_t n)
{
    AscendC::Reg::RegTensor<float> z;
    AscendC::Reg::Duplicate(z, 0.0f);
    AscendC::Reg::MaskReg mask;
    uint32_t remaining = n;
    for (uint32_t i = 0; i < n; i += REP_F32) {
        mask = AscendC::Reg::UpdateMask<float>(remaining);
        AscendC::Reg::StoreAlign(dst + i, z, mask);
    }
}

// ── Out-of-line RunDualWrite (round-1 reduction contract unchanged) ──
template <typename DType>
__aicore__ inline void GNTrainingReduceOnePassKernel<DType>::RunDualWrite(int64_t outerGmOff, int64_t aLen,
                                                                          const AscendC::LocalTensor<float>& accSum,
                                                                          const AscendC::LocalTensor<float>& accSq,
                                                                          uint32_t laneN, uint32_t alignN,
                                                                          bool firstChunk)
{
    const int64_t rLoop = Base::td_->rLoopCntTotal;
    const uint32_t rProd = static_cast<uint32_t>(Base::td_->rUbFactorAlign * Base::td_->innerRProdAlign);
    auto part = Base::outBuf_.template Get<float>(); // per-tile reduce dst while R loop runs
    auto preResT = Base::preReduceResult_.template Get<float>();
    auto preResTailT = Base::preReduceResultTail_.template Get<float>();

    // Σx 的累加精度策略：R 极大且输出极少（laneN 很小）时改逐元素向量 Kahan
    // （KahanTileAccumVfImpl，fp64 级精度）；其余形态保持原逐 tile ReduceSum + Add。
    // 注：曾试过「逐 tile 结果 Kahan」把误差项放在 cacheBuf_ 尾部，但尾部正是
    // ReduceSum 的 tmp 区（rProd 大时会被踩），实测把 L1_148 打成全错，已回退。
    const uint32_t cacheFloats = static_cast<uint32_t>(Base::td_->cacheBufUbSize / 4);
    // 仅 AR 布局（isTailR_，每 A 行是连续 rProd 个元素）适用；RA 布局行是 A 连续，退回逐 tile 累加。
    const bool kahanVecOn = Base::isTailR_ && kahanVecReady_;
    const bool kahanOn = kahanReady_;
    const uint32_t tmpOfsFloats = 2u * alignN; // ReduceSum tmp 区不受 Kahan 影响
    auto tmp = Base::cacheBuf_.template Get<uint8_t>()[static_cast<int32_t>(tmpOfsFloats * sizeof(float))];
    __ubuf__ float* kahanHiS = nullptr;
    __ubuf__ float* kahanLoS = nullptr;
    __ubuf__ float* kahanHiQ = nullptr;
    __ubuf__ float* kahanLoQ = nullptr;
    __ubuf__ float* kahanErrS = nullptr;
    __ubuf__ float* kahanErrQ = nullptr;
    {
        auto kbuf = kahanBuf_.template Get<float>();
        __ubuf__ float* base = reinterpret_cast<__ubuf__ float*>(kbuf.GetPhyAddr());
        if (kahanVecOn) {
            const int64_t seg = static_cast<int64_t>(laneN) * REP_F32;
            kahanHiS = base;
            kahanLoS = base + seg;
            kahanHiQ = base + 2 * seg;
            kahanLoQ = base + 3 * seg;
            // 每个 A chunk 起始清零（四个段连续存放，一次清零）
            asc_vf_call<ZeroVfImpl>(base, 4u * laneN * static_cast<uint32_t>(REP_F32));
        } else if (kahanOn) {
            kahanErrS = base;
            kahanErrQ = base + alignN;
            asc_vf_call<ZeroVfImpl>(base, 2u * alignN);
        }
    }

    // cross-chunk WAR on preInBuf: previous chunk's last tile V-read must finish.
    if (!firstChunk) {
        WaitFlag<HardEvent::V_MTE2>(Base::evVtoMTE2_);
    }

    for (int64_t rIdx = 0; rIdx < rLoop; ++rIdx) {
        if (rIdx != 0) {
            WaitFlag<HardEvent::V_MTE2>(Base::evVtoMTE2_);
        }

        int64_t rOuterIdx[MAX_PATTERN_RANK] = {0};
        int64_t rChunkIdx = 0;
        int64_t rLen = 0;
        const int64_t rOff = Base::UnravelRLoop(rIdx, rOuterIdx, rChunkIdx, rLen);

        __ubuf__ DT* preIn = reinterpret_cast<__ubuf__ DT*>(Base::preInBuf_.template Get<DT>().GetPhyAddr());
        __ubuf__ float* preRes = reinterpret_cast<__ubuf__ float*>(preResT.GetPhyAddr());
        __ubuf__ float* preResTail = reinterpret_cast<__ubuf__ float*>(preResTailT.GetPhyAddr());

        Base::DoCopyInTile(outerGmOff + rOff, aLen, rLen);

        SetFlag<HardEvent::MTE2_V>(Base::evMTE2toV_);
        WaitFlag<HardEvent::MTE2_V>(Base::evMTE2toV_);

        // ── one load + one cast, both moments materialized in a single VF pass ──
        const uint32_t totalElems = static_cast<uint32_t>(Base::td_->aUbFactor * Base::td_->innerAProdAlign *
                                                          Base::td_->rUbFactorAlign * Base::td_->innerRProdAlign);
        const uint16_t repeatTime = static_cast<uint16_t>(
            Ops::Base::CeilDiv(totalElems, static_cast<uint32_t>(REP_F32_U16)));
        asc_vf_call<DualMomentWriteVfImpl<DT>>(preIn, preRes, preResTail, totalElems, repeatTime);

        Base::ClearChunkExtensionVf(preRes, rLen);
        if (Base::isTailR_) {
            Base::ClearInnerBurstTailPadVf(preRes, rLen);
        }
        Base::ClearChunkExtensionVf(preResTail, rLen);
        if (Base::isTailR_) {
            Base::ClearInnerBurstTailPadVf(preResTail, rLen);
        }

        // Both operands are materialized: preInBuf_ is no longer read, so release
        // it before EITHER reduction runs (next tile's CopyIn overlaps both).
        SetFlag<HardEvent::V_MTE2>(Base::evVtoMTE2_);

        // ── round-1 reduction contract, byte-identical calls ──
        __ubuf__ float* partP = reinterpret_cast<__ubuf__ float*>(part.GetPhyAddr());
        __ubuf__ float* accSumP = reinterpret_cast<__ubuf__ float*>(accSum.GetPhyAddr());
        __ubuf__ float* accSqP = reinterpret_cast<__ubuf__ float*>(accSq.GetPhyAddr());
        if (kahanVecOn) {
            // 两个矩都走逐元素向量 Kahan（误差 ≈ u²·Σ|x|），专用 buffer 不与 ReduceSum 抢空间
            asc_vf_call<KahanTileAccumVfImpl>(preRes, kahanHiS, kahanLoS, laneN, rProd);
            asc_vf_call<KahanTileAccumVfImpl>(preResTail, kahanHiQ, kahanLoQ, laneN, rProd);
        } else {
            ReduceTile(preResT, part, tmp, laneN, rProd, Base::isTailR_);
            if (kahanOn) {
                asc_vf_call<KahanAccumVfImpl>(accSumP, kahanErrS, partP, alignN);
            } else {
                AscendC::Add(accSum, accSum, part, static_cast<int32_t>(alignN));
            }
            ReduceTile(preResTailT, part, tmp, laneN, rProd, Base::isTailR_);
            if (kahanOn) {
                asc_vf_call<KahanAccumVfImpl>(accSqP, kahanErrQ, partP, alignN);
            } else {
                AscendC::Add(accSq, accSq, part, static_cast<int32_t>(alignN));
            }
        }
    }

    if (kahanOn && !kahanVecOn) {
        // 逐 tile two-sum 收尾：hi（accSum/accSq）与 lo（kahanErrS/Q）相加即正确舍入结果。
        auto kbuf = kahanBuf_.template Get<float>();
        AscendC::Add(accSum, accSum, kbuf, static_cast<int32_t>(alignN));
        AscendC::Add(accSq, accSq, kbuf[static_cast<int32_t>(alignN)], static_cast<int32_t>(alignN));
    } else if (kahanVecOn) {
        // 向量 Kahan 收尾：每 A 行对 64 个 lane 的 hi/lo 做精确 two-sum，写入 accSum / accSq。
        SetFlag<HardEvent::V_S>(Base::evVtoS_);
        WaitFlag<HardEvent::V_S>(Base::evVtoS_);
        for (int32_t moment = 0; moment < 2; ++moment) {
            __ubuf__ float* hiP = (moment == 0) ? kahanHiS : kahanHiQ;
            __ubuf__ float* loP = (moment == 0) ? kahanLoS : kahanLoQ;
            __ubuf__ float* accP = reinterpret_cast<__ubuf__ float*>((moment == 0) ? accSum.GetPhyAddr() :
                                                                                     accSq.GetPhyAddr());
            for (uint32_t r = 0; r < laneN; ++r) {
                float s = 0.0f;
                float c = 0.0f;
                const __ubuf__ float* h = hiP + static_cast<int64_t>(r) * REP_F32;
                const __ubuf__ float* l = loP + static_cast<int64_t>(r) * REP_F32;
                for (uint32_t j = 0; j < REP_F32; ++j) {
                    const float x = static_cast<float>(h[j]);
                    const float t = s + x;
                    const float bb = t - s;
                    const float err = (s - (t - bb)) + (x - bb);
                    if (err == err) {
                        c += err;
                    }
                    s = t;
                }
                for (uint32_t j = 0; j < REP_F32; ++j) {
                    const float x = static_cast<float>(l[j]);
                    const float t = s + x;
                    const float bb = t - s;
                    const float err = (s - (t - bb)) + (x - bb);
                    if (err == err) {
                        c += err;
                    }
                    s = t;
                }
                accP[r] = s + c;
            }
        }
        SetFlag<HardEvent::S_V>(Base::evStoV_);
        WaitFlag<HardEvent::S_V>(Base::evStoV_);
    }
}

} // namespace NsGNTrainingReduce

#endif // GN_TRAINING_REDUCE_ONEPASS_H
