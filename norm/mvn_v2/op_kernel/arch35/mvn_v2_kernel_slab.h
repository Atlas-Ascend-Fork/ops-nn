/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#include "kernel_operator.h"
#include "mvn_v2_tiling_data.h"
#include "mvn_v2_stat_common.h"
#include <type_traits>

using namespace mvn_v2_stat;

// Flat row kernel plan marker (kernelMode 7 with reservedCoreLoop1 == FLAT_ROW_MARKER).
constexpr int64_t FLAT_ROW_MARKER = 1;

template <typename D_T>
class Mvnv2SlabKernel {
    using F = float;
    static constexpr uint32_t VL = AscendC::GetVecLen() / sizeof(F);
    static constexpr F MIN_NORMAL_F32 = 1.1754943508222875e-38f;
    static constexpr F F32_MAX = 3.402823466e38f;
    static constexpr F SCALE_UNDERFLOW_GUARD = 9.0949470177292824e-13f;
    static constexpr F MAX_SCALE_FACTOR = 8.5070591730234615e37f;
    // tensors
    AscendC::GlobalTensor<D_T> gmX_, gmY_;
    AscendC::GlobalTensor<F> gmWs_;
    AscendC::LocalTensor<D_T> pre_;
    AscendC::LocalTensor<F> tmp0_, tmp1_, cache_;
    // Flat row plan (reservedCoreLoop1 marker) or classic with optional per-lane fold.
    bool flat_ = false;
    bool laneMode_ = false;
    // kernel-wide decode
    int64_t R1_ = 0;
    int64_t A1_ = 0;
    int64_t lanes_ = 0;
    int64_t G_ = 0;
    int64_t M_ = 0;
    int64_t P_ = 0;
    int64_t J_ = 0;
    int64_t nM_ = 0;
    int64_t units_ = 0;
    int64_t cores_ = 0;
    F invR_ = 0.0f;
    F eps_ = 0.0f;
    // flat row plan geometry (Pk lines per DMA block)
    int64_t Ms_ = 0;
    int64_t Pk_ = 1;
    F scale_ = 1.0f;
    // block range
    int64_t b_ = 0;
    int64_t uBeg_ = 0;
    int64_t uEnd_ = 0;
    bool multi_ = false;
    // per unit
    int64_t a0_ = 0;
    int64_t g_ = 0;
    int64_t mChunk_ = 0;
    int64_t rBeg_ = 0;
    int64_t rEnd_ = 0;
    int64_t mBeg_ = 0;
    int64_t rows_ = 0;
    int64_t nStride_ = 0;
    int64_t a0Stride_ = 0;
    int64_t S_ = 0;
    int64_t MP_ = 0;
    // flat per unit
    int64_t LcU_ = 0;
    int64_t PaccU_ = 0;
    // cache slots
    enum {
        V_AMAX = 0,
        V_SHI = 1,
        V_SLO = 2,
        V_THI = 3,
        V_TLO = 4,
        V_WHI = 5,
        V_WLO = 6,
        V_INV = 7,
        V_MEANL = 8,
        V_MLL = 9,
        V_DEN = 10,
        V_ACC = 11,
        V_LOW = 12,
        V_Q = 13,
        V_Q2 = 14,
        V_Q3 = 15,
        V_HI8 = 16,
        V_ERR8 = 24
    };
    // T0(3 * S_ + 64), T1(3 * S_ + 64): inside the 128 floats the host reserves after the three slabs of
    // each tmp buffer (the first 64 are slack for the fold's [8][M8] vectors), written once
    AscendC::LocalTensor<F> zeros64_;

    __aicore__ inline AscendC::LocalTensor<F> Slot(int64_t k) { return cache_[k * Ms_]; }

    __aicore__ inline AscendC::LocalTensor<F> T0(int64_t off) { return tmp0_[off]; }

    __aicore__ inline AscendC::LocalTensor<F> T1(int64_t off) { return tmp1_[off]; }

    __aicore__ inline AscendC::LocalTensor<F> PreF(int64_t off) { return pre_.template ReinterpretCast<F>()[off]; }

    __aicore__ inline int64_t Xoff(int64_t j) { return (j * rows_) * P_; }

    __aicore__ inline F InvScaleCap() const
    {
        if (eps_ > 0.0f) {
            const F lim = F32_MAX / eps_;
            return lim < MAX_SCALE_FACTOR ? lim : MAX_SCALE_FACTOR;
        }
        return MAX_SCALE_FACTOR;
    }

    __aicore__ inline AscendC::LocalTensor<F> Big(int64_t k) { return cache_[k * P_]; }

    __aicore__ inline AscendC::LocalTensor<F> Small(int64_t k) { return cache_[NBig() * P_ + k * Ms_]; }

    static constexpr int64_t B_ACCS() { return 0; }

    static constexpr int64_t B_ACCSLO() { return std::is_same_v<D_T, float> ? 1 : 0; }

    static constexpr int64_t B_ACCQ() { return std::is_same_v<D_T, float> ? 2 : 1; }

    static constexpr int64_t B_ACCQLO() { return std::is_same_v<D_T, float> ? 3 : 0; }

    static constexpr int64_t B_ACCT() { return std::is_same_v<D_T, float> ? 0 : 2; }

    static constexpr int64_t B_REPMUH() { return std::is_same_v<D_T, float> ? 4 : 3; }

    static constexpr int64_t B_REPMULO() { return std::is_same_v<D_T, float> ? 5 : 3; }

    static constexpr int64_t B_REPDEN() { return std::is_same_v<D_T, float> ? 6 : 4; }

    // per-m planes (small): folded S hi/lo, folded Q hi/lo, mu hi/lo, den, residual mean T, reduce, stage
    enum { F_SHI = 0, F_SLO = 1, F_QHI = 2, F_QLO = 3, F_MUH = 4, F_MULO = 5, F_DEN = 6, F_TS = 7, F_STAGE = 9 };

    __aicore__ inline int64_t NBig() const { return std::is_same_v<D_T, float> ? 7 : 5; }

    __aicore__ inline int64_t Eb() const { return static_cast<int64_t>(sizeof(D_T)); }

    static constexpr int64_t Align(int64_t x, int64_t a) { return (x + a - 1) / a * a; }

    __aicore__ inline int64_t LaneAlign() const { return sizeof(D_T) == 2 ? 16 : 8; }

    __aicore__ inline int64_t PartitionStart(int64_t total, int64_t index, int64_t parts) const
    {
        const int64_t quotient = total / parts;
        const int64_t remainder = total % parts;
        return quotient * index + (index < remainder ? index : remainder);
    }

    __aicore__ inline int64_t GmSlabLine(int64_t n) const { return a0_ * a0Stride_ + n * nStride_ + mBeg_ * lanes_; }

    __aicore__ inline void BeginUnit(int64_t u)
    {
        const int64_t perA0 = G_ * nM_;
        a0_ = u / perA0;
        const int64_t rest = u % perA0;
        g_ = rest / nM_;
        mChunk_ = rest % nM_;
        mBeg_ = PartitionStart(A1_, mChunk_, nM_);
        rows_ = PartitionStart(A1_, mChunk_ + 1, nM_) - mBeg_;
        rBeg_ = PartitionStart(R1_, g_, G_);
        rEnd_ = PartitionStart(R1_, g_ + 1, G_);
        if (flat_) {
            LcU_ = rows_ * lanes_;
            PaccU_ = Align(Pk_ * LcU_, LaneAlign());
            return;
        }
        AscendC::Duplicate(Slot(V_HI8), 0.0f, static_cast<int32_t>(8 * M_));
        AscendC::Duplicate(Slot(V_ERR8), 0.0f, static_cast<int32_t>(8 * M_));
    }

    template <bool Store>
    __aicore__ inline void CopySlabBlock(int64_t ub, int64_t gm, const AscendC::DataCopyExtParams& ext,
                                         const AscendC::DataCopyPadExtParams<D_T>& pad)
    {
        if constexpr (Store) {
            AscendC::DataCopyPad(gmY_[gm], pre_[ub], ext);
        } else {
            AscendC::DataCopyPad(pre_[ub], gmX_[gm], ext, pad);
        }
    }

    __aicore__ inline void CastIn(int64_t j, const AscendC::LocalTensor<F>& plane)
    {
        AscendC::Cast(plane, pre_[Xoff(j)], AscendC::RoundMode::CAST_NONE, static_cast<uint32_t>(rows_ * P_));
    }

    __aicore__ inline void CastOut(int64_t j, const AscendC::LocalTensor<F>& plane)
    {
        AscendC::Cast(pre_[Xoff(j)], plane, AscendC::RoundMode::CAST_RINT, static_cast<uint32_t>(rows_ * P_));
    }

    __aicore__ inline int64_t PackedGroups(int64_t rows) const { return (rows + Pk_ - 1) / Pk_; }

    __aicore__ inline int64_t PackedElements(int64_t rows, int64_t group) const
    {
        const int64_t left = rows - group * Pk_;
        return (left < Pk_ ? left : Pk_) * LcU_;
    }

    template <bool Store>
    __aicore__ inline void TransferSlab(int64_t lin, int64_t rows)
    {
        constexpr auto before = Store ? AscendC::HardEvent::V_MTE3 : AscendC::HardEvent::V_MTE2;
        constexpr auto after = Store ? AscendC::HardEvent::MTE3_S : AscendC::HardEvent::MTE2_V;
        PipeFence<before>();
        if (flat_) {
            const AscendC::DataCopyPadExtParams<D_T> pad{false, 0, 0, 0};
            for (int64_t g = 0, groups = PackedGroups(rows); g < groups; ++g) {
                const AscendC::DataCopyExtParams ext{1, static_cast<uint32_t>(PackedElements(rows, g) * Eb()), 0, 0, 0};
                CopySlabBlock<Store>(g * PaccU_, GmSlabLine(lin + g * Pk_), ext, pad);
            }
        } else {
            // Keep the existing burst sizes: only a padded full-width classic slab combines its R1 lines.
            const int64_t padLanes = P_ - lanes_;
            const int64_t lines = padLanes > 0 && nM_ == 1 ? rows : 1;
            const AscendC::DataCopyPadExtParams<D_T> pad{padLanes > 0, 0, static_cast<uint8_t>(padLanes), 0};
            const AscendC::DataCopyExtParams ext{static_cast<uint16_t>(lines * rows_),
                                                 static_cast<uint32_t>(lanes_ * Eb()), 0, 0, 0};
            for (int64_t j = 0; j < rows; j += lines) {
                CopySlabBlock<Store>((j * rows_) * P_, GmSlabLine(lin + j), ext, pad);
            }
        }
        PipeFence<after>();
    }

    __aicore__ inline void LoadSlab(int64_t lin, int64_t rows) { TransferSlab<false>(lin, rows); }

    __aicore__ inline void StoreSlab(int64_t lin, int64_t rows) { TransferSlab<true>(lin, rows); }

    __aicore__ inline AscendC::LocalTensor<F> CastPlane() { return tmp0_[0]; }

    template <bool Store = false, typename Visit>
    __aicore__ inline void ForPackedRows(Visit visit)
    {
        for (int64_t lin = rBeg_; lin < rEnd_; lin += J_) {
            const int64_t rows = J_ < rEnd_ - lin ? J_ : rEnd_ - lin;
            LoadSlab(lin, rows);
            for (int64_t g = 0, groups = PackedGroups(rows); g < groups; ++g) {
                const int64_t off = g * PaccU_;
                const int64_t cnt = PackedElements(rows, g);
                const AscendC::LocalTensor<F> row = std::is_same_v<D_T, float> ? PreF(off) : CastPlane();
                if constexpr (!std::is_same_v<D_T, float>) {
                    ChunkCastIn(row, 0, pre_, off, cnt);
                }
                visit(row, cnt);
                if constexpr (Store && !std::is_same_v<D_T, float>) {
                    ChunkCastOut(pre_, off, row, 0, cnt);
                }
            }
            if constexpr (Store) {
                StoreSlab(lin, rows);
            }
        }
    }

    // The host reserves seven Align(M_, 8)-float rows per unit when G_ > 1.
    __aicore__ inline int64_t WsOffset(int64_t u, int64_t f) const { return (u * 7 + f) * Ms_; }

    template <AscendC::HardEvent EVENT>
    __aicore__ inline void PipeFence()
    {
        AscendC::SetFlag<EVENT>(EVENT_ID0);
        AscendC::WaitFlag<EVENT>(EVENT_ID0);
    }

    __aicore__ inline void StoreField(int64_t u, int64_t f, const AscendC::LocalTensor<F>& v)
    {
        const AscendC::LocalTensor<F> stage = flat_ ? Small(F_STAGE) : PreF(0);
        if (flat_) {
            ChunkCopy(stage, 0, v, 0, rows_);
        } else {
            AscendC::Copy(stage, v, static_cast<uint32_t>(rows_));
        }
        AscendC::PipeBarrier<PIPE_V>();
        PipeFence<AscendC::HardEvent::V_MTE3>();
        AscendC::DataCopy(gmWs_[WsOffset(u, f)], stage, static_cast<uint32_t>(Align(rows_, 8)));
        PipeFence<AscendC::HardEvent::MTE3_S>();
    }

    __aicore__ inline void LoadField(int64_t u, int64_t f, const AscendC::LocalTensor<F>& dst)
    {
        const AscendC::LocalTensor<F> stage = flat_ ? Small(F_STAGE) : PreF(0);
        PipeFence<AscendC::HardEvent::V_MTE2>();
        AscendC::DataCopy(stage, gmWs_[WsOffset(u, f)], static_cast<uint32_t>(Align(rows_, 8)));
        PipeFence<AscendC::HardEvent::MTE2_V>();
        if (flat_) {
            ChunkAdds(dst, 0, stage, 0, 0.0f, rows_);
        } else {
            AscendC::Adds(dst, stage, 0.0f, static_cast<int32_t>(rows_));
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void StoreAmax(int64_t u, F v)
    {
        PipeFence<AscendC::HardEvent::V_S>();
        Small(F_STAGE).SetValue(0, v);
        PipeFence<AscendC::HardEvent::S_MTE3>();
        AscendC::DataCopy(gmWs_[WsOffset(u, 2)], Small(F_STAGE), 8);
        PipeFence<AscendC::HardEvent::MTE3_S>();
    }

    __aicore__ inline F LoadAmax(int64_t u)
    {
        PipeFence<AscendC::HardEvent::V_MTE2>();
        AscendC::DataCopy(Small(F_STAGE), gmWs_[WsOffset(u, 2)], 8);
        PipeFence<AscendC::HardEvent::MTE2_S>();
        return Small(F_STAGE).GetValue(0);
    }

    __aicore__ inline void Pass1()
    {
        if (flat_) {
            const AscendC::LocalTensor<F> accS = Big(B_ACCS());
            const AscendC::LocalTensor<F> accLo = Big(B_ACCSLO());
            const AscendC::LocalTensor<F> amax = Big(B_ACCQ());
            ChunkDuplicate(accS, 0, 0.0f, PaccU_);
            if constexpr (std::is_same_v<D_T, float>) {
                ChunkDuplicate(amax, 0, 0.0f, PaccU_);
                ChunkDuplicate(accLo, 0, 0.0f, PaccU_);
            }
            ForPackedRows([&](const AscendC::LocalTensor<F>& row, int64_t cnt) __aicore__ {
                if constexpr (std::is_same_v<D_T, float>) {
                    ChunkAbs(tmp0_, 0, row, 0, cnt);
                    ChunkMax(amax, 0, amax, 0, tmp0_, 0, cnt);
                }
                AccChunk<D_T>(accS, 0, accLo, row, 0, cnt, tmp1_[0], tmp1_[VL]);
            });
            return;
        }
        const AscendC::LocalTensor<F> amax = Slot(V_AMAX);
        const AscendC::LocalTensor<F> shi = Slot(V_SHI);
        const AscendC::LocalTensor<F> slo = Slot(V_SLO);
        const int32_t n = static_cast<int32_t>(rows_);
        const int32_t nmp = static_cast<int32_t>(rows_ * P_);
        const bool lane = laneMode_;
        if constexpr (std::is_same_v<D_T, float>) {
            AscendC::Duplicate(amax, 0.0f, n);
        }
        AscendC::Duplicate(shi, 0.0f, n);
        AscendC::Duplicate(slo, 0.0f, n);
        if (lane) {
            AscendC::Duplicate(T0(MP_), 0.0f, nmp);
            AscendC::Duplicate(T0(2 * MP_), 0.0f, nmp);
            AscendC::Duplicate(T0(3 * MP_), 0.0f, nmp);
            if constexpr (!std::is_same_v<D_T, float>) {
                AscendC::Duplicate(T1(0), 0.0f, nmp);
                AscendC::Duplicate(T1(MP_), 0.0f, nmp);
            }
        }
        for (int64_t lin = rBeg_; lin < rEnd_; lin += J_) {
            const int64_t Jn = J_ < rEnd_ - lin ? J_ : rEnd_ - lin;
            LoadSlab(lin, Jn);
            for (int64_t j = 0; j < Jn; ++j) {
                if constexpr (std::is_same_v<D_T, float>) {
                    const AscendC::LocalTensor<F> xb = pre_[Xoff(j)];
                    AscendC::Abs(T1(0), xb, nmp);
                    if (!lane) {
                        RowMax(T1(0), P_, rows_, Slot(V_Q), T1(MP_), P_);
                        AscendC::Max(amax, amax, Slot(V_Q), n);
                        FoldTwoSum(xb, P_, rows_, T1(0), T1(MP_), Slot(V_Q), Slot(V_DEN), P_, Ms_, Slot(V_Q3));
                        AccTwoSum(shi, slo, Slot(V_Q), rows_, Slot(V_HI8), Slot(V_ERR8), Slot(V_Q3));
                        AscendC::Add(slo, slo, Slot(V_DEN), n);
                    } else {
                        AscendC::Max(T0(MP_), T0(MP_), T1(0), nmp);
                        LaneTwoSum(T0(2 * MP_), T0(3 * MP_), xb, T1(2 * MP_), T1(3 * MP_), rows_ * P_);
                    }
                } else {
                    const AscendC::LocalTensor<F> xf = T0(MP_);
                    CastIn(j, xf);
                    if (!lane) {
                        RowSum(xf, 0, P_, rows_, Slot(V_Q), P_, Slot(V_Q3));
                        AscendC::Duplicate(Slot(V_DEN), 0.0f, n);
                        AccTwoSum(shi, slo, Slot(V_Q), rows_, Slot(V_HI8), Slot(V_ERR8), Slot(V_Q3));
                        AscendC::Add(slo, slo, Slot(V_DEN), n);
                    } else {
                        LaneTwoSum(T1(0), T1(MP_), xf, T0(2 * MP_), T0(3 * MP_), rows_ * P_);
                    }
                }
            }
        }
        if (lane) {
            if constexpr (std::is_same_v<D_T, float>) {
                FoldTwoSum(T0(2 * MP_), P_, rows_, T1(0), T1(MP_), shi, Slot(V_Q), P_, Ms_, Slot(V_Q3));
                AscendC::Duplicate(slo, 0.0f, n);
                AscendC::Add(slo, slo, Slot(V_Q), n);
                RowSum(T0(3 * MP_), 0, P_, rows_, Slot(V_Q), P_, Slot(V_Q3));
                AscendC::Add(slo, slo, Slot(V_Q), n);
                RowMax(T0(MP_), P_, rows_, amax, T1(0), P_);
            } else {
                RowSum(T1(0), 0, P_, rows_, shi, P_, Slot(V_Q3));
                AscendC::Duplicate(slo, 0.0f, n);
                RowSum(T1(MP_), 0, P_, rows_, Slot(V_Q), P_, Slot(V_Q3));
                AscendC::Add(slo, slo, Slot(V_Q), n);
            }
        }
    }

    __aicore__ inline void Pass2()
    {
        if (flat_) {
            ExpandRep<false>();
            const AscendC::LocalTensor<F> accQ = Big(B_ACCQ());
            const AscendC::LocalTensor<F> accLo = Big(B_ACCQLO());
            const AscendC::LocalTensor<F> accT = Big(B_ACCT());
            const AscendC::LocalTensor<F> muHi = Big(B_REPMUH());
            const AscendC::LocalTensor<F> muLo = Big(B_REPMULO());
            ChunkDuplicate(accQ, 0, 0.0f, PaccU_);
            if constexpr (std::is_same_v<D_T, float>) {
                ChunkDuplicate(accLo, 0, 0.0f, PaccU_);
            } else {
                ChunkDuplicate(accT, 0, 0.0f, PaccU_);
            }
            ForPackedRows([&](const AscendC::LocalTensor<F>& row, int64_t cnt) __aicore__ {
                ChunkSub(row, 0, row, 0, muHi, 0, cnt);
                if constexpr (std::is_same_v<D_T, float>) {
                    ChunkSub(row, 0, row, 0, muLo, 0, cnt);
                    ChunkMuls(row, 0, row, 0, scale_, cnt);
                } else {
                    AccChunk<D_T>(accT, 0, accLo, row, 0, cnt, tmp1_[0], tmp1_[VL]);
                }
                ChunkMul(row, 0, row, 0, row, 0, cnt);
                AccChunk<D_T>(accQ, 0, accLo, row, 0, cnt, tmp1_[0], tmp1_[VL]);
            });
            FoldToM(B_ACCQ(), std::is_same_v<D_T, float> ? B_ACCQLO() : -1, F_QHI, F_QLO);
            if constexpr (!std::is_same_v<D_T, float>) {
                FoldToM(B_ACCT(), -1, F_TS, F_TS);
            }
            return;
        }
        const int32_t n = static_cast<int32_t>(rows_);
        const int32_t nmp = static_cast<int32_t>(rows_ * P_);
        const int64_t mp = rows_ * P_;
        const bool lane = laneMode_;
        const AscendC::LocalTensor<F> thi = Slot(V_THI);
        const AscendC::LocalTensor<F> tlo = Slot(V_TLO);
        const AscendC::LocalTensor<F> whi = Slot(V_WHI);
        const AscendC::LocalTensor<F> wlo = Slot(V_WLO);
        AscendC::Duplicate(thi, 0.0f, n);
        AscendC::Duplicate(tlo, 0.0f, n);
        AscendC::Duplicate(whi, 0.0f, n);
        AscendC::Duplicate(wlo, 0.0f, n);
        if constexpr (std::is_same_v<D_T, float>) {
            const AscendC::LocalTensor<F> muHiL = T0(0);
            const AscendC::LocalTensor<F> muLoL = T0(MP_);
            const AscendC::LocalTensor<F> invL = T1(0);
            if (lane) {
                AscendC::Duplicate(T0(2 * MP_), 0.0f, nmp);
                AscendC::Duplicate(T0(3 * MP_), 0.0f, nmp);
                AscendC::Duplicate(T0(4 * MP_), 0.0f, nmp);
                AscendC::Duplicate(T0(5 * MP_), 0.0f, nmp);
            }
            for (int64_t lin = rBeg_; lin < rEnd_; lin += J_) {
                const int64_t Jn = J_ < rEnd_ - lin ? J_ : rEnd_ - lin;
                LoadSlab(lin, Jn);
                for (int64_t j = 0; j < Jn; ++j) {
                    const AscendC::LocalTensor<F> xb = pre_[Xoff(j)];
                    const AscendC::LocalTensor<F> fh = T1(MP_);
                    const AscendC::LocalTensor<F> lo = T1(2 * MP_);
                    if (!lane) {
                        // The residual is split exactly so the residual sum T corrects the mean: on wide
                        // statistics with a large common offset an fp32 mean is off by a fraction of an
                        // ulp, which is visible as an absolute offset on outputs that sit near zero.
                        // The split is the compensated (TwoSum) difference in plain vector operators over
                        // the whole slab - the same per-lane sequence as Mvnv2ShiftedResidualSplitVf with
                        // a zero origin, without one VF call per 64-lane chunk.
                        AscendC::LocalTensor<F> xs = xb;
                        const AscendC::LocalTensor<F> va = T0(2 * MP_);
                        AscendC::Mul(xs, xs, invL, nmp);  // a = x * invL (exact for the 2^-E scale)
                        AscendC::Sub(fh, xs, muHiL, nmp); // high = a - muHi
                        AscendC::Sub(lo, xs, fh, nmp);    // virtualB = a - high
                        AscendC::Add(va, fh, lo, nmp);    // virtualA = high + virtualB
                        AscendC::Sub(lo, lo, muHiL, nmp); // deltaB = virtualB - muHi
                        AscendC::Sub(va, xs, va, nmp);    // deltaA = a - virtualA
                        AscendC::Add(lo, va, lo, nmp);    // low = deltaA + deltaB
                        AscendC::Sub(lo, lo, muLoL, nmp);
                        const AscendC::LocalTensor<F> e2 = T0(2 * MP_);
                        AscendC::Add(e2, fh, lo, nmp);
                        RowSum(lo, 0, P_, rows_, Slot(V_Q), P_, Slot(V_Q3));
                        AscendC::Add(tlo, tlo, Slot(V_Q), n);
                        FoldTwoSum(fh, P_, rows_, PreF(0), Slot(V_HI8), Slot(V_Q), Slot(V_DEN), P_, Ms_, Slot(V_Q3));
                        AccTwoSum(thi, tlo, Slot(V_Q), rows_, Slot(V_HI8), Slot(V_ERR8), Slot(V_Q3));
                        AscendC::Add(tlo, tlo, Slot(V_DEN), n);
                        AscendC::Mul(e2, e2, e2, nmp);
                        RowSum(e2, 0, P_, rows_, Slot(V_Q), P_, Slot(V_Q3));
                        AccTwoSum(whi, wlo, Slot(V_Q), rows_, Slot(V_HI8), Slot(V_ERR8), Slot(V_Q3));
                    } else {
                        for (int64_t o = 0; o < mp; o += static_cast<int64_t>(VL)) {
                            const int64_t c = mp - o < static_cast<int64_t>(VL) ? mp - o : static_cast<int64_t>(VL);
                            asc_vf_call<Mvnv2ShiftedResidualSplitVf<F>>(
                                (__ubuf__ F*)fh.GetPhyAddr() + o, (__ubuf__ F*)lo.GetPhyAddr() + o,
                                (__ubuf__ F*)xb.GetPhyAddr() + o, (__ubuf__ F*)invL.GetPhyAddr() + o,
                                (__ubuf__ F*)zeros64_.GetPhyAddr(), (__ubuf__ F*)muHiL.GetPhyAddr() + o,
                                static_cast<uint32_t>(c), VL, 1);
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                        AscendC::Sub(lo, lo, muLoL, nmp);
                        const AscendC::LocalTensor<F> e2 = T1(5 * MP_);
                        AscendC::Add(e2, fh, lo, nmp);
                        AscendC::Mul(e2, e2, e2, nmp);
                        LaneTwoSum(T0(2 * MP_), T0(3 * MP_), fh, T1(3 * MP_), T1(4 * MP_), rows_ * P_);
                        AscendC::Add(T0(3 * MP_), T0(3 * MP_), lo, nmp);
                        LaneTwoSum(T0(4 * MP_), T0(5 * MP_), e2, T1(3 * MP_), T1(4 * MP_), rows_ * P_);
                    }
                }
            }
            if (lane) {
                // the lane path reduces several lines per unit, so the mean low part T keeps the exact
                // per-row fold (small-value atol on clean baselines); W sums squares and stays plain.
                FoldTwoSum(T0(2 * MP_), P_, rows_, T1(MP_), T1(2 * MP_), thi, Slot(V_Q), P_, Ms_, Slot(V_Q3));
                AscendC::Duplicate(tlo, 0.0f, n);
                AscendC::Add(tlo, tlo, Slot(V_Q), n);
                RowSum(T0(3 * MP_), 0, P_, rows_, Slot(V_Q), P_, Slot(V_Q3));
                AscendC::Add(tlo, tlo, Slot(V_Q), n);
                RowSum(T0(4 * MP_), 0, P_, rows_, Slot(V_Q), P_, Slot(V_Q3));
                AscendC::Duplicate(whi, 0.0f, n);
                AscendC::Duplicate(wlo, 0.0f, n);
                AccTwoSum(whi, wlo, Slot(V_Q), rows_, Slot(V_HI8), Slot(V_ERR8), Slot(V_Q3));
                RowSum(T0(5 * MP_), 0, P_, rows_, Slot(V_Q), P_, Slot(V_Q3));
                AscendC::Add(wlo, wlo, Slot(V_Q), n);
            }
        } else {
            // muHiL T0(0) | xf T0(MP_) | q T0(2 * MP_) | z T0(3 * MP_) (lane); accT/compT/accW/compW
            // T1(0)/T1(MP_)/T1(2 * MP_)/T1(3 * MP_) (lane); squares in xr = T1(4 * MP_) (lane) / T1(0)
            const AscendC::LocalTensor<F> muHiL = T0(0);
            const AscendC::LocalTensor<F> q = T0(2 * MP_);
            const AscendC::LocalTensor<F> z = T0(3 * MP_);
            const AscendC::LocalTensor<F> accT = T1(0);
            const AscendC::LocalTensor<F> compT = T1(MP_);
            const AscendC::LocalTensor<F> accW = T1(2 * MP_);
            const AscendC::LocalTensor<F> compW = T1(3 * MP_);
            const AscendC::LocalTensor<F> xr = lane ? T1(4 * MP_) : T1(0);
            if (lane) {
                AscendC::Duplicate(accT, 0.0f, nmp);
                AscendC::Duplicate(compT, 0.0f, nmp);
                AscendC::Duplicate(accW, 0.0f, nmp);
                AscendC::Duplicate(compW, 0.0f, nmp);
            }
            for (int64_t lin = rBeg_; lin < rEnd_; lin += J_) {
                const int64_t Jn = J_ < rEnd_ - lin ? J_ : rEnd_ - lin;
                LoadSlab(lin, Jn);
                for (int64_t j = 0; j < Jn; ++j) {
                    const AscendC::LocalTensor<F> xf = T0(MP_);
                    CastIn(j, xf);
                    AscendC::Sub(xf, xf, muHiL, nmp);
                    AscendC::Mul(xr, xf, xf, nmp);
                    if (!lane) {
                        RowSum(xf, 0, P_, rows_, Slot(V_Q), P_, Slot(V_Q3));
                        AscendC::Duplicate(Slot(V_DEN), 0.0f, n);
                        AccTwoSum(thi, tlo, Slot(V_Q), rows_, Slot(V_HI8), Slot(V_ERR8), Slot(V_Q3));
                        AscendC::Add(tlo, tlo, Slot(V_DEN), n);
                        RowSum(xr, 0, P_, rows_, Slot(V_Q), P_, Slot(V_Q3));
                        AscendC::Duplicate(Slot(V_DEN), 0.0f, n);
                        AccTwoSum(whi, wlo, Slot(V_Q), rows_, Slot(V_HI8), Slot(V_ERR8), Slot(V_Q3));
                        AscendC::Add(wlo, wlo, Slot(V_DEN), n);
                    } else {
                        LaneTwoSum(accT, compT, xf, q, z, rows_ * P_);
                        LaneTwoSum(accW, compW, xr, q, z, rows_ * P_);
                    }
                }
            }
            if (lane) {
                RowSum(accT, 0, P_, rows_, thi, P_, Slot(V_Q3));
                AscendC::Duplicate(tlo, 0.0f, n);
                RowSum(compT, 0, P_, rows_, Slot(V_Q), P_, Slot(V_Q3));
                AscendC::Add(tlo, tlo, Slot(V_Q), n);
                RowSum(accW, 0, P_, rows_, whi, P_, Slot(V_Q3));
                AscendC::Duplicate(wlo, 0.0f, n);
                RowSum(compW, 0, P_, rows_, Slot(V_Q), P_, Slot(V_Q3));
                AscendC::Add(wlo, wlo, Slot(V_Q), n);
            }
        }
    }

    __aicore__ inline void Merge1()
    {
        if constexpr (std::is_same_v<D_T, float>) {
            const int32_t n = static_cast<int32_t>(rows_);
            const int64_t base = a0_ * G_ * nM_ + mChunk_;
            const AscendC::LocalTensor<F> amax = Slot(V_AMAX);
            AscendC::Duplicate(amax, 0.0f, n);
            for (int64_t g = 0; g < G_; ++g) {
                LoadField(base + g * nM_, 0, Slot(V_Q));
                AscendC::Max(amax, amax, Slot(V_Q), n);
            }
        }
        MergePair(1, Slot(V_SHI), Slot(V_SLO));
    }

    __aicore__ inline void MergePair(int64_t f, const AscendC::LocalTensor<F>& hi, const AscendC::LocalTensor<F>& lo)
    {
        const int32_t n = static_cast<int32_t>(rows_);
        const int64_t a0Base = (a0_ * G_ * nM_ + mChunk_);
        AscendC::Duplicate(Slot(V_ACC), 0.0f, n);
        AscendC::Duplicate(Slot(V_LOW), 0.0f, n);
        for (int64_t g = 0; g < G_; ++g) {
            const int64_t u = a0Base + g * nM_;
            LoadField(u, f, Slot(V_DEN));
            AccTwoSum(Slot(V_ACC), Slot(V_LOW), Slot(V_DEN), rows_, Slot(V_HI8), Slot(V_ERR8), Slot(V_Q3));
            LoadField(u, f + 1, Slot(V_Q));
            AscendC::Add(Slot(V_LOW), Slot(V_LOW), Slot(V_Q), n);
        }
        AscendC::Copy(hi, Slot(V_ACC), static_cast<uint32_t>(rows_));
        AscendC::Copy(lo, Slot(V_LOW), static_cast<uint32_t>(rows_));
    }

    __aicore__ inline void Merge2()
    {
        MergePair(3, Slot(V_THI), Slot(V_TLO));
        MergePair(5, Slot(V_WHI), Slot(V_WLO));
    }

    template <bool VARIANCE>
    __aicore__ inline void MergeFlat()
    {
        constexpr bool FP32 = std::is_same_v<D_T, float>;
        constexpr int64_t field = VARIANCE ? 3 : 0;
        const AscendC::LocalTensor<F> hi = Small(VARIANCE ? F_QHI : F_SHI);
        const AscendC::LocalTensor<F> lo = Small(VARIANCE ? F_QLO : F_SLO);
        const AscendC::LocalTensor<F> stage = Small(F_STAGE);
        ChunkDuplicate(hi, 0, 0.0f, rows_);
        ChunkDuplicate(lo, 0, 0.0f, rows_);
        if constexpr (VARIANCE && !FP32) {
            ChunkDuplicate(Small(F_TS), 0, 0.0f, rows_);
        }
        F amax = 0.0f;
        const int64_t base = a0_ * G_ * nM_ + mChunk_;
        for (int64_t g = 0; g < G_; ++g) {
            const int64_t u = base + g * nM_;
            if constexpr (!VARIANCE && FP32) {
                const F a = LoadAmax(u);
                amax = a > amax ? a : amax;
            }
            LoadField(u, field, stage);
            if constexpr (FP32) {
                AccChunk<D_T>(hi, 0, lo, stage, 0, rows_, tmp1_[0], tmp1_[VL]);
                LoadField(u, field + 1, stage);
                ChunkAdd(lo, 0, lo, 0, stage, 0, rows_);
            } else {
                ChunkAdd(hi, 0, hi, 0, stage, 0, rows_);
                if constexpr (VARIANCE) {
                    LoadField(u, field + 1, stage);
                    ChunkAdd(Small(F_TS), 0, Small(F_TS), 0, stage, 0, rows_);
                }
            }
        }
        if constexpr (!VARIANCE && FP32) {
            scale_ = ScaleFromAmax<D_T>(amax);
        }
        PipeFence<AscendC::HardEvent::S_V>();
    }

    __aicore__ inline void Merge()
    {
        if (flat_) {
            MergeFlat<false>();
            return;
        }
        Merge1();
    }

    __aicore__ inline void MergeSecond()
    {
        if (flat_) {
            MergeFlat<true>();
            return;
        }
        Merge2();
    }

    __aicore__ inline void Finalize1()
    {
        if (flat_) {
            const int64_t nM = rows_;
            if constexpr (std::is_same_v<D_T, float>) {
                PipeFence<AscendC::HardEvent::V_S>();
                ExactMean(Small(F_SHI), Small(F_SLO), Small(F_MUH), Small(F_MULO), nM, static_cast<F>(R1_ * lanes_));
            } else {
                ChunkMuls(Small(F_MUH), 0, Small(F_SHI), 0, invR_, nM);
            }
            PipeFence<AscendC::HardEvent::S_V>();
            return;
        }
        const int32_t n = static_cast<int32_t>(rows_);
        if constexpr (std::is_same_v<D_T, float>) {
            const AscendC::LocalTensor<F> inv = Slot(V_INV);
            const AscendC::LocalTensor<F> work = T0(MP_);
            // pad lanes of the slot (count-mode ops write up to align8(count) lanes) must not enter the max;
            // isReuseSource = false: with more than 512 elements the API otherwise folds the tail into src.
            PipeFence<AscendC::HardEvent::V_S>();
            for (int64_t j = rows_; j < Ms_; ++j) {
                Slot(V_AMAX).SetValue(j, 0.0f);
            }
            PipeFence<AscendC::HardEvent::S_V>();
            uint32_t shape[2] = {1, static_cast<uint32_t>(Ms_)};
            AscendC::ReduceMax<F, AscendC::Pattern::Reduce::AR, false>(work, Slot(V_AMAX), shape, true);
            PipeFence<AscendC::HardEvent::V_S>();
            const F amaxGlobal = work.GetValue(0);
            const bool scaleUp = amaxGlobal < SCALE_UNDERFLOW_GUARD;
            const bool needScale = amaxGlobal > 1.0f || scaleUp;
            if (!needScale) {
                AscendC::Duplicate(inv, 1.0f, n);
            } else if (!scaleUp && amaxGlobal <= F32_MAX) {
                // power of two per m row (x * 2^-E is exact); scalar form of kernel.h :1698-1714 because Compare
                // on 3510 aborts unless count * sizeof(T) is a multiple of 256
                for (int64_t j = 0; j < rows_; ++j) {
                    inv.SetValue(j, Pow2Inv(Slot(V_AMAX).GetValue(j)));
                }
            } else {
                PipeFence<AscendC::HardEvent::S_V>();
                AscendC::Maxs(work, Slot(V_AMAX), scaleUp ? MIN_NORMAL_F32 : 1.0f, n);
                AscendC::Reciprocal(inv, work, n);
            }
            PipeFence<AscendC::HardEvent::S_V>();
            AscendC::Maxs(inv, inv, MIN_NORMAL_F32, n);
            AscendC::Mins(inv, inv, InvScaleCap(), n);
            // a = S0 * invScale as (hi, lo), then (muHi, muLo) = a * invR
            AscendC::Mul(Slot(V_Q), Slot(V_SHI), inv, n);
            AscendC::Mul(Slot(V_Q2), Slot(V_SLO), inv, n);
            // mu = (S0 * invScale) / R as two floats. Dividing instead of multiplying by the fp32
            // reciprocal keeps the low word honest: an fp32 1/R rounds the mean by one ulp of mu, which
            // shows up as an absolute offset on outputs that sit near zero.
            PipeFence<AscendC::HardEvent::V_S>();
            ExactMean(Slot(V_Q), Slot(V_Q2), Slot(V_MEANL), Slot(V_MLL), rows_, static_cast<F>(R1_ * lanes_));
            PipeFence<AscendC::HardEvent::S_V>();
            ExpandRow(Slot(V_MEANL), T0(0), rows_, P_);
            ExpandRow(Slot(V_MLL), T0(MP_), rows_, P_);
            ExpandRow(inv, T1(0), rows_, P_);
            if (lanes_ < P_) {
                // the zero padding lanes of x must stay zero residuals: mu is zeroed on lanes [len, P)
                BuildTailMask(T0(2 * MP_));
                AscendC::Mul(T0(0), T0(0), T0(2 * MP_), static_cast<int32_t>(rows_ * P_));
                AscendC::Mul(T0(MP_), T0(MP_), T0(2 * MP_), static_cast<int32_t>(rows_ * P_));
            }
        } else {
            AscendC::Add(Slot(V_Q), Slot(V_SHI), Slot(V_SLO), n);
            AscendC::Muls(Slot(V_MEANL), Slot(V_Q), invR_, n);
            ExpandRow(Slot(V_MEANL), T0(0), rows_, P_);
            if (lanes_ < P_) {
                BuildTailMask(T0(MP_));
                AscendC::Mul(T0(0), T0(0), T0(MP_), static_cast<int32_t>(rows_ * P_));
            }
        }
    }

    __aicore__ inline void BuildTailMask(const AscendC::LocalTensor<F>& plane)
    {
        // the template row needs P floats: T1(2 * MP_) is free while no slab is loaded (for fp16 pre_
        // seen as float only holds S / 2 floats, which can be less than P)
        const AscendC::LocalTensor<F> tmpl = T1(2 * MP_);
        AscendC::Duplicate(tmpl, 1.0f, static_cast<int32_t>(P_));
        PipeFence<AscendC::HardEvent::V_S>();
        for (int64_t k = lanes_; k < P_; ++k) {
            tmpl.SetValue(k, 0.0f);
        }
        PipeFence<AscendC::HardEvent::S_V>();
        StrideCopy(plane, P_, tmpl, 0, P_, rows_);
    }

    __aicore__ inline F ReduceAmax(int64_t laneCount)
    {
        const AscendC::LocalTensor<F> red = tmp1_[4 * VL];
        AscendC::Duplicate(red, 0.0f, static_cast<int32_t>(VL));
        for (int64_t o = 0; o < laneCount; o += static_cast<int64_t>(VL)) {
            const int64_t c = (laneCount - o) < static_cast<int64_t>(VL) ? (laneCount - o) : static_cast<int64_t>(VL);
            AscendC::Max(red, red, Big(B_ACCQ())[o], static_cast<int32_t>(c));
        }
        AscendC::WholeReduceMax(tmp1_[3 * VL], red, static_cast<int32_t>(VL), 1, 1, 1, 0);
        PipeFence<AscendC::HardEvent::V_S>();
        return tmp1_[3 * VL].GetValue(0);
    }

    __aicore__ inline void FoldToM(int64_t bigHi, int64_t bigLo, int64_t smallHi, int64_t smallLo)
    {
        constexpr bool FP32 = std::is_same_v<D_T, float>;
        const AscendC::LocalTensor<F> hiP = Big(bigHi);
        const AscendC::LocalTensor<F> loP = FP32 ? Big(bigLo) : hiP;
        const AscendC::LocalTensor<F> outHi = Small(smallHi);
        const AscendC::LocalTensor<F> outLo = Small(smallLo);
        PipeFence<AscendC::HardEvent::V_S>();
        for (int64_t m = 0; m < rows_; ++m) {
            F h = 0.0f;
            F l = 0.0f;
            for (int64_t c = 0; c < lanes_; ++c) {
                const int64_t lane = m * lanes_ + c;
                for (int64_t k = 0; k < Pk_; ++k) {
                    const F x = hiP.GetValue(k * LcU_ + lane);
                    if constexpr (FP32) {
                        const F s = h + x;
                        const F bb = s - h;
                        const F err = (h - (s - bb)) + (x - bb);
                        h = s;
                        l += err + loP.GetValue(k * LcU_ + lane);
                    } else {
                        h += x;
                    }
                }
            }
            outHi.SetValue(m, h);
            if constexpr (FP32) {
                outLo.SetValue(m, l);
            }
        }
        PipeFence<AscendC::HardEvent::S_V>();
    }

    __aicore__ inline void Finalize2()
    {
        if (flat_) {
            const int64_t nM = rows_;
            if constexpr (std::is_same_v<D_T, float>) {
                ChunkAdd(Small(F_QHI), 0, Small(F_QHI), 0, Small(F_QLO), 0, nM);
            } else {
                ChunkMuls(Small(F_TS), 0, Small(F_TS), 0, invR_, nM);
                ChunkAdd(Small(F_MUH), 0, Small(F_MUH), 0, Small(F_TS), 0, nM);
                PipeFence<AscendC::HardEvent::S_V>();
            }
            ChunkMuls(Small(F_QHI), 0, Small(F_QHI), 0, invR_, nM);
            ChunkMaxs(Small(F_QHI), 0, Small(F_QHI), 0, 0.0f, nM);
            ChunkSqrt(Small(F_DEN), 0, Small(F_QHI), 0, nM);
            if (eps_ != 0.0f) {
                ChunkAdds(Small(F_DEN), 0, Small(F_DEN), 0, eps_ * scale_, nM);
            }
            PipeFence<AscendC::HardEvent::S_V>();
            return;
        }
        const int32_t n = static_cast<int32_t>(rows_);
        const int32_t nmp = static_cast<int32_t>(rows_ * P_);
        AscendC::Add(Slot(V_Q), Slot(V_THI), Slot(V_TLO), n);
        AscendC::Muls(Slot(V_MLL), Slot(V_Q), invR_, n);
        AscendC::Add(Slot(V_Q), Slot(V_WHI), Slot(V_WLO), n);
        AscendC::Muls(Slot(V_Q), Slot(V_Q), invR_, n);
        AscendC::Mul(Slot(V_Q2), Slot(V_MLL), Slot(V_MLL), n);
        AscendC::Sub(Slot(V_Q), Slot(V_Q), Slot(V_Q2), n);
        AscendC::Maxs(Slot(V_Q), Slot(V_Q), 0.0f, n);
        AscendC::Sqrt(Slot(V_DEN), Slot(V_Q), n);
        if (eps_ != 0.0f) {
            if constexpr (std::is_same_v<D_T, float>) {
                AscendC::Muls(Slot(V_Q), Slot(V_INV), eps_, n);
                AscendC::Add(Slot(V_DEN), Slot(V_DEN), Slot(V_Q), n);
            } else {
                AscendC::Adds(Slot(V_DEN), Slot(V_DEN), eps_, n);
            }
        }
        if constexpr (std::is_same_v<D_T, float>) {
            // The exact residual sum T corrects the low part of the mean before normalization.
            ExpandRow(Slot(V_MLL), T0(2 * MP_), rows_, P_);
            AscendC::Add(T0(MP_), T0(MP_), T0(2 * MP_), nmp);
            ExpandRow(Slot(V_DEN), T0(2 * MP_), rows_, P_);
        } else {
            ExpandRow(Slot(V_MLL), T1(0), rows_, P_);
            ExpandRow(Slot(V_DEN), T1(MP_), rows_, P_);
        }
    }

    template <bool OUTPUT>
    __aicore__ inline void ExpandRep()
    {
        PipeFence<AscendC::HardEvent::V_S>();
        const AscendC::LocalTensor<F> muHi = Small(F_MUH);
        const AscendC::LocalTensor<F> muLo = Small(F_MULO);
        const AscendC::LocalTensor<F> den = Small(F_DEN);
        const AscendC::LocalTensor<F> dHi = Big(B_REPMUH());
        const AscendC::LocalTensor<F> dLo = Big(B_REPMULO());
        const AscendC::LocalTensor<F> dDen = Big(B_REPDEN());
        constexpr bool two = std::is_same_v<D_T, float>;
        for (int64_t m = 0; m < rows_; ++m) {
            const F h = muHi.GetValue(m);
            const F l = two ? muLo.GetValue(m) : 0.0f;
            const F d = OUTPUT ? den.GetValue(m) : 0.0f;
            for (int64_t c = 0; c < lanes_; ++c) {
                const int64_t lane = m * lanes_ + c;
                for (int64_t k = 0; k < Pk_; ++k) {
                    const int64_t i = k * LcU_ + lane;
                    dHi.SetValue(i, h);
                    if constexpr (two) {
                        dLo.SetValue(i, l);
                    }
                    if constexpr (OUTPUT) {
                        dDen.SetValue(i, d);
                    }
                }
            }
        }
        PipeFence<AscendC::HardEvent::S_V>();
    }

    __aicore__ inline void PostPass()
    {
        if (flat_) {
            ExpandRep<true>();
            const AscendC::LocalTensor<F> muHi = Big(B_REPMUH());
            const AscendC::LocalTensor<F> muLo = Big(B_REPMULO());
            const AscendC::LocalTensor<F> den = Big(B_REPDEN());
            ForPackedRows<true>([&](const AscendC::LocalTensor<F>& row, int64_t cnt) __aicore__ {
                ChunkSub(row, 0, row, 0, muHi, 0, cnt);
                if constexpr (std::is_same_v<D_T, float>) {
                    ChunkSub(row, 0, row, 0, muLo, 0, cnt);
                    ChunkMuls(row, 0, row, 0, scale_, cnt);
                }
                ChunkDiv(row, 0, row, 0, den, 0, cnt);
            });
            return;
        }
        const int64_t mp = rows_ * P_;
        const int32_t nmp = static_cast<int32_t>(mp);
        const AscendC::LocalTensor<F> muHiL = T0(0);
        for (int64_t lin = rBeg_; lin < rEnd_; lin += J_) {
            const int64_t Jn = J_ < rEnd_ - lin ? J_ : rEnd_ - lin;
            LoadSlab(lin, Jn);
            for (int64_t j = 0; j < Jn; ++j) {
                if constexpr (std::is_same_v<D_T, float>) {
                    const AscendC::LocalTensor<F> xb = pre_[Xoff(j)];
                    const AscendC::LocalTensor<F> invL = T1(0);
                    const AscendC::LocalTensor<F> muLowL = T0(MP_);
                    const AscendC::LocalTensor<F> denL = T0(2 * MP_);
                    // plain chain instead of a per-64-lane VF call: h1 = x * invL is exact for the
                    // power-of-two scale and the two-float mean subtraction is exact by Sterbenz
                    AscendC::Mul(xb, xb, invL, nmp);
                    AscendC::Sub(xb, xb, muHiL, nmp);
                    AscendC::Sub(xb, xb, muLowL, nmp);
                    AscendC::Div(xb, xb, denL, nmp);
                } else {
                    const AscendC::LocalTensor<F> xf = T0(MP_);
                    CastIn(j, xf);
                    AscendC::Sub(xf, xf, muHiL, nmp);
                    AscendC::Sub(xf, xf, T1(0), nmp);
                    for (int64_t o = 0; o < mp; o += static_cast<int64_t>(VL)) {
                        const int64_t c = mp - o < static_cast<int64_t>(VL) ? mp - o : static_cast<int64_t>(VL);
                        asc_vf_call<Mvnv2DivVf<F>>((__ubuf__ F*)xf.GetPhyAddr() + o, (__ubuf__ F*)xf.GetPhyAddr() + o,
                                                   (__ubuf__ F*)T1(MP_).GetPhyAddr() + o, static_cast<uint32_t>(c), VL,
                                                   1);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    CastOut(j, xf);
                }
            }
            StoreSlab(lin, Jn);
        }
    }

    // Publish partials only for cross-core plans. A single FP32 flat unit can compute its scale here.
    __aicore__ inline void Phase1Finish(int64_t u)
    {
        if (!flat_) {
            if (multi_) {
                if constexpr (std::is_same_v<D_T, float>) {
                    StoreField(u, 0, Slot(V_AMAX));
                }
                StoreField(u, 1, Slot(V_SHI));
                StoreField(u, 2, Slot(V_SLO));
            }
            return;
        }
        FoldToM(B_ACCS(), std::is_same_v<D_T, float> ? B_ACCSLO() : -1, F_SHI, F_SLO);
        if (multi_) {
            StoreField(u, 0, Small(F_SHI));
            if constexpr (std::is_same_v<D_T, float>) {
                StoreField(u, 1, Small(F_SLO));
            }
        }
        if constexpr (std::is_same_v<D_T, float>) {
            const F amax = ReduceAmax(PaccU_);
            if (multi_) {
                StoreAmax(u, amax);
            } else {
                scale_ = ScaleFromAmax<D_T>(amax);
            }
        }
    }

    __aicore__ inline void StorePhase2(int64_t u)
    {
        if (flat_) {
            StoreField(u, 3, Small(F_QHI));
            if constexpr (std::is_same_v<D_T, float>) {
                StoreField(u, 4, Small(F_QLO));
            } else {
                StoreField(u, 4, Small(F_TS));
            }
            return;
        }
        StoreField(u, 3, Slot(V_THI));
        StoreField(u, 4, Slot(V_TLO));
        StoreField(u, 5, Slot(V_WHI));
        StoreField(u, 6, Slot(V_WLO));
    }

    // phase 1: amax + S per unit (partials stored when multi); phase 2: merge, finalize, T + W/Q; phase 3:
    // merge, finalize, merge the last partials, post pass. The classic plan and the flat row plan only differ
    // in the per-phase work, which the helpers above dispatch on flat_.
    __aicore__ inline void Process()
    {
        b_ = AscendC::GetBlockIdx();
        if (b_ >= cores_) {
            return;
        }
        uBeg_ = PartitionStart(units_, b_, cores_);
        uEnd_ = PartitionStart(units_, b_ + 1, cores_);
        if constexpr (std::is_same_v<D_T, float>) {
            if (laneMode_) {
                zeros64_ = T1(3 * S_ + 64);
                AscendC::Duplicate(zeros64_, 0.0f, 64);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }
        if (!multi_) {
            // No cross-core merge: the statistic slots are not saved between phases, so all phases of a unit
            // must run together.
            for (int64_t u = uBeg_; u < uEnd_; ++u) {
                BeginUnit(u);
                Pass1();
                Phase1Finish(u);
                Finalize1();
                Pass2();
                Finalize2();
                PostPass();
            }
            return;
        }
        for (int64_t u = uBeg_; u < uEnd_; ++u) {
            BeginUnit(u);
            Pass1();
            Phase1Finish(u);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll();
        for (int64_t u = uBeg_; u < uEnd_; ++u) {
            BeginUnit(u);
            Merge();
            Finalize1();
            Pass2();
            StorePhase2(u);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll();
        for (int64_t u = uBeg_; u < uEnd_; ++u) {
            BeginUnit(u);
            Merge();
            Finalize1();
            MergeSecond();
            Finalize2();
            PostPass();
        }
    }

public:
    __aicore__ inline void Init(const MVNV2TilingData* td, const AscendC::GlobalTensor<D_T>& gmX,
                                const AscendC::GlobalTensor<D_T>& gmY, const AscendC::GlobalTensor<F>& gmWs,
                                const AscendC::LocalTensor<D_T>& pre, const AscendC::LocalTensor<F>& tmp0,
                                const AscendC::LocalTensor<F>& tmp1, const AscendC::LocalTensor<F>& cache)
    {
        gmX_ = gmX;
        gmY_ = gmY;
        gmWs_ = gmWs;
        pre_ = pre;
        tmp0_ = tmp0;
        tmp1_ = tmp1;
        cache_ = cache;
        flat_ = (td->reservedCoreLoop1 == FLAT_ROW_MARKER);
        R1_ = td->axisShape[1];
        A1_ = td->axisShape[2];
        lanes_ = td->axisShape[3];
        nStride_ = A1_ * lanes_;
        a0Stride_ = R1_ * nStride_;
        G_ = td->rGroupCnt;
        M_ = td->aUbFactor;
        P_ = td->aUbFactorAlign;
        J_ = td->rUbFactor;
        nM_ = td->aLoopCntTotal;
        units_ = td->reservedCoreLoop0;
        cores_ = td->usedCoreNum;
        Pk_ = td->innerAProd;
        // Classic remaps a two-axis input to [1,1,A,R,1]; Flat uses the host's logical reduce extent.
        invR_ = flat_ ? td->invRTotal : 1.0f / static_cast<F>(R1_ * lanes_);
        eps_ = td->eps;
        S_ = J_ * M_ * P_;
        MP_ = M_ * P_;
        Ms_ = Align(M_, 8);
        laneMode_ = (J_ > 1) && !flat_;
        multi_ = G_ > 1;
    }

    __aicore__ inline void Run() { Process(); }
};

template <typename D_T>
__aicore__ inline void Mvnv2SlabProcess(const MVNV2TilingData* td, const AscendC::GlobalTensor<D_T>& gmX,
                                        const AscendC::GlobalTensor<D_T>& gmY,
                                        const AscendC::GlobalTensor<float>& gmWorkspace,
                                        const AscendC::LocalTensor<D_T>& pre, const AscendC::LocalTensor<float>& tmp0,
                                        const AscendC::LocalTensor<float>& tmp1,
                                        const AscendC::LocalTensor<float>& cache)
{
    Mvnv2SlabKernel<D_T> k;
    k.Init(td, gmX, gmY, gmWorkspace, pre, tmp0, tmp1, cache);
    k.Run();
}
