/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef PP_MATMUL_W8A8_CUBE_H
#define PP_MATMUL_W8A8_CUBE_H

#include "kernel_operator.h"
#include "../transpose_batch_mat_mul/utils/iterator.h"
#include "../transpose_batch_mat_mul/utils/mem.h"
#include "../transpose_batch_mat_mul/utils/utils.h"

#ifndef PP_W8A8_CONSTANTS_H
#define PP_W8A8_CONSTANTS_H
namespace PpW8A8 {
constexpr unsigned L1_K = 512;
constexpr unsigned L1_K_ND = 256;
constexpr unsigned L1_SLOTS_MIN = 2;
constexpr unsigned L1_SLOTS_MAX = 8;
constexpr unsigned L0_K = 128;
constexpr unsigned L0C_SLOT_BYTES = 65536;
constexpr unsigned L0AB_BYTES = 32768;
constexpr unsigned CUBE_BLOCK = 16;
constexpr unsigned INT8_N_BOX = 32;
constexpr unsigned L0C_DB = 2;
constexpr unsigned MTE1_EVENT_OFFSET = 4;
constexpr unsigned EXT_K_SHIFT = 32;
constexpr unsigned EXT_M_SHIFT = 16;
constexpr int MMAD_UNIT_CHECK = 2;
constexpr int MMAD_UNIT_SET = 3;
constexpr int FIXPIPE_UNIT_FLAG = 3;
} // namespace PpW8A8
#endif

namespace PpMatMulNS {

// INT8 producer. CV ownership stays in the W8A8 epilogue wrapper.
template <bool B_NZ>
class PpMatmulW8A8Cube {
public:
    __aicore__ inline void Init(uint32_t batch, uint32_t k, uint32_t n, uint32_t tileM, uint32_t tileN,
                                uint32_t l0cBuffers, bool weightNz)
    {
        l0cBuffers_ = l0cBuffers;
        batch_ = batch;
        k_ = k;
        n_ = n;
        weightNz_ = weightNz;
        if (!weightNz && (n_ % PpW8A8::INT8_N_BOX) != 0U) {
            l0cBuffers_ = 1U;
        }
        l1K_ = weightNz ? PpW8A8::L1_K : PpW8A8::L1_K_ND;
        uint32_t nPad = Align32(tileN);
        if (weightNz) {
            l0cSlotElems_ = PpW8A8::L0C_SLOT_BYTES / sizeof(int32_t);
        } else {
            // Compact m*n slots alias INT8 L0C banks under Fixpipe vs MMAD.
            // Use the same 64KB spacing as the NZ path.
            l0cSlotElems_ = PpW8A8::L0C_SLOT_BYTES / sizeof(int32_t);
            const uint32_t nAlign = Align32(n_);
            nPad = nPad * (l0cBuffers_ == 0 ? 1U : l0cBuffers_);
            if (nPad > nAlign) {
                nPad = nAlign;
            }
            if (l0cBuffers_ >= 4U) {
                l1K_ = PpW8A8::L0_K;
            } else if (l0cBuffers_ == 1U) {
                // 96x256: match NZ panel K so B is one 512-wide K pass per N tile.
                l1K_ = PpW8A8::L1_K;
            }
        }
        bL1Offset_ = tileM * l1K_;
        l1SlotBytes_ = (tileM + nPad) * l1K_;
        // Same rule as PpW8A8::L1Slots. Written out because cce leaves that call unresolved.
        uint32_t slots = l1SlotBytes_ == 0 ? 0 : HardwareInfo<ArchType::ASCEND_V220>::l1Size / l1SlotBytes_;
        while (slots < PpW8A8::L1_SLOTS_MIN && l1K_ > PpW8A8::L0_K) {
            l1K_ /= 2U;
            bL1Offset_ = tileM * l1K_;
            l1SlotBytes_ = (tileM + nPad) * l1K_;
            slots = l1SlotBytes_ == 0 ? 0 : HardwareInfo<ArchType::ASCEND_V220>::l1Size / l1SlotBytes_;
        }
        if (slots > PpW8A8::L1_SLOTS_MAX) {
            slots = PpW8A8::L1_SLOTS_MAX;
        }
        // Tiling already rejects infeasible L1; never store 0 (kt % l1Slots_ would fault).
        l1Slots_ = slots < 1U ? 1U : slots;
        // ND L1 uses HardEvent 0/1. Keep FIX_M off those ids (see L0cEvt).
        if (!weightNz && l1Slots_ > PpW8A8::L1_SLOTS_MIN) {
            l1Slots_ = PpW8A8::L1_SLOTS_MIN;
        }
        OnChipBuffer<ArchType::ASCEND_V220> buf;
        l1_ = buf.template GetBuffer<BufferType::ASCEND_CB, int8_t>(0);
        l0a_ = buf.template GetBuffer<BufferType::ASCEND_L0A, int8_t>(0);
        l0b_ = buf.template GetBuffer<BufferType::ASCEND_L0B, int8_t>(0);
        l0c_ = buf.template GetBuffer<BufferType::ASCEND_L0C, int32_t>(0);
        SetPadding<uint64_t>(0);
        SetNdpara(1, 0, 0);
        SetAtomicnone();
        for (uint32_t slot = 0; slot < l1Slots_; ++slot) {
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
        }
        // TPipe reserves and seeds M_MTE1 IDs 0/1/2 on A2.
        // Own 4/5 so both direct and mix launch have exactly one seed.
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID4);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID5);
        const uint32_t nL0c = l0cBuffers_ == 0U ? 1U : l0cBuffers_;
        for (uint32_t slot = 0; slot < nL0c && slot < PpW8A8::L0C_DB; ++slot) {
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(L0cEvt(slot));
        }
    }

    __aicore__ inline void Compute(const AscendC::GlobalTensor<int8_t>& a, const AscendC::GlobalTensor<int8_t>& b,
                                   uint32_t curM, uint32_t curN, uint32_t resultSlot)
    {
        mRound_ = (curM + 15U) / 16U * 16U;
        // INT8 cube N boxes are 32 wide. MMAD at 16-align (N=48) races Fixpipe.
        nRound_ = Align32(curN);
        c_ = l0c_[resultSlot * l0cSlotElems_];
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(L0cEvt(resultSlot));
        if (!prefetched_)
            CopyL1(a, b, 0, 0, curM, curN);
        prefetched_ = false;
        const uint32_t kTiles = (k_ - 1) / l1K_ + 1;
        // Fill the ring once. Slot 0 may already contain the cross-task
        // prefetch; every other ready event is produced exactly once here.
        for (uint32_t kt = 1; kt < kTiles && kt < l1Slots_; ++kt) {
            CopyL1(a, b, kt, kt * l1K_, curM, curN);
        }
        uint32_t l0Sequence = 0;
        uint8_t padding[4] = {0, 0, 0, 0};
        AscendC::Load3DSetFMatrixCal(1, mRound_, padding);
        for (uint32_t kt = 0; kt < kTiles; ++kt) {
            const uint32_t slot = kt % l1Slots_;
            const uint32_t remainingK = k_ - kt * l1K_;
            const uint32_t panelK = remainingK < l1K_ ? remainingK : l1K_;
            const auto a1 = l1_[slot * l1SlotBytes_];
            const auto b1 = l1_[slot * l1SlotBytes_ + bL1Offset_];
            // Refill the slot consumed on the previous iteration. Waiting
            // for its last MTE1 read never overwrites a live L1 tile.
            const uint32_t ahead = kt + l1Slots_ - 1;
            if (kt > 0 && ahead < kTiles) {
                CopyL1(a, b, ahead % l1Slots_, ahead * l1K_, curM, curN);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
            for (uint32_t ki = 0; ki < panelK; ki += PpW8A8::L0_K) {
                const uint32_t remainingPart = panelK - ki;
                const uint32_t partK = remainingPart < PpW8A8::L0_K ? remainingPart : PpW8A8::L0_K;
                const uint32_t l0Slot = l0Sequence++ % 2;
                auto a2 = l0a_[l0Slot * 32768U];
                auto b2 = l0b_[l0Slot * 32768U];
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0Slot + PpW8A8::MTE1_EVENT_OFFSET);
                // Same non-transposed INT8 A Load3DV2 shape as the SDK path:
                // feature matrix width=M, channels=actual L1 K, K offset in bits 32+.
                AscendC::LoadData3DParamsV2Pro params;
                params.channelSize = panelK;
                params.enSmallK = partK < PpW8A8::L0_K;
                params.extConfig = (static_cast<unsigned long long>(ki) << PpW8A8::EXT_K_SHIFT) |
                                   (static_cast<unsigned long long>(mRound_) << PpW8A8::EXT_M_SHIFT) | partK;
                AscendC::LoadData<int8_t>(a2, a1, params);
                // [K, N] NZ in L1 is (N/32, K/16, 16, 32). Transpose into L0B.
                const uint32_t l1KRound = (panelK + 15U) / 16U * 16U;
                l1_to_l0_b<ArchType::ASCEND_V220, int8_t, false, DataFormat::ZN, DataFormat::NZ>(
                    b2, b1[ki * PpW8A8::INT8_N_BOX], nRound_, partK, l1KRound / PpW8A8::CUBE_BLOCK, 1, 1,
                    Align32(nRound_) / PpW8A8::CUBE_BLOCK);
                if (ki + partK == panelK) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0Slot);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0Slot);
                // L0C ping-pong uses an explicit M_FIX fence in Store; unit-flag
                // SET/CHECK hangs Fixpipe on a single small-K MMAD (case 10).
                AscendC::Mmad(c_, a2, b2, AscendC::MmadParams(mRound_, nRound_, partK, 0, false, kt == 0 && ki == 0));
                AfterMmad(true);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0Slot + PpW8A8::MTE1_EVENT_OFFSET);
            }
        }
        // Store uses an explicit M_FIX fence; drain M so that flag is valid.
        AfterMmad(true);
    }

    // One GM->L1 Nd2Nz of [K, nA+nB]. Each N tile uses the same MTE1/M
    // handshake as Compute, so L0 ping-pong is never shared across MMADs.
    __aicore__ inline void ComputePair(const AscendC::GlobalTensor<int8_t>& a, const AscendC::GlobalTensor<int8_t>& b,
                                       uint32_t curM, uint32_t nA, uint32_t nB, uint32_t slotA, uint32_t slotB)
    {
        mRound_ = (curM + 15U) / 16U * 16U;
        const uint32_t nRoundA = Align32(nA);
        const uint32_t nRoundB = nB ? Align32(nB) : 0;
        const uint32_t nPadA = Align32(nA);
        const uint32_t copyN = nA + nB;
        auto c0 = l0c_[slotA * l0cSlotElems_];
        auto c1 = l0c_[slotB * l0cSlotElems_];
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(L0cEvt(slotA));
        if (nB) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(L0cEvt(slotB));
        }
        prefetched_ = false;
        CopyL1(a, b, 0, 0, curM, copyN);
        const uint32_t kTiles = (k_ - 1) / l1K_ + 1;
        for (uint32_t kt = 1; kt < kTiles && kt < l1Slots_; ++kt) {
            CopyL1(a, b, kt, kt * l1K_, curM, copyN);
        }
        uint32_t l0Sequence = 0;
        uint8_t padding[4] = {0, 0, 0, 0};
        AscendC::Load3DSetFMatrixCal(1, mRound_, padding);
        for (uint32_t kt = 0; kt < kTiles; ++kt) {
            const uint32_t slot = kt % l1Slots_;
            const uint32_t remainingK = k_ - kt * l1K_;
            const uint32_t panelK = remainingK < l1K_ ? remainingK : l1K_;
            const auto a1 = l1_[slot * l1SlotBytes_];
            const auto b1 = l1_[slot * l1SlotBytes_ + bL1Offset_];
            const uint32_t ahead = kt + l1Slots_ - 1;
            if (kt > 0 && ahead < kTiles) {
                CopyL1(a, b, ahead % l1Slots_, ahead * l1K_, curM, copyN);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
            const uint32_t l1KRound = (panelK + 15U) / 16U * 16U;
            for (uint32_t pass = 0; pass < (nB ? 2U : 1U); ++pass) {
                const uint32_t nRound = pass == 0 ? nRoundA : nRoundB;
                auto c = pass == 0 ? c0 : c1;
                for (uint32_t ki = 0; ki < panelK; ki += PpW8A8::L0_K) {
                    const uint32_t remainingPart = panelK - ki;
                    const uint32_t partK = remainingPart < PpW8A8::L0_K ? remainingPart : PpW8A8::L0_K;
                    const uint32_t l0Slot = l0Sequence++ % 2;
                    auto a2 = l0a_[l0Slot * 32768U];
                    auto b2 = l0b_[l0Slot * 32768U];
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0Slot + PpW8A8::MTE1_EVENT_OFFSET);
                    AscendC::LoadData3DParamsV2Pro params;
                    params.channelSize = panelK;
                    params.enSmallK = partK < PpW8A8::L0_K;
                    params.extConfig = (static_cast<unsigned long long>(ki) << PpW8A8::EXT_K_SHIFT) |
                                       (static_cast<unsigned long long>(mRound_) << PpW8A8::EXT_M_SHIFT) | partK;
                    AscendC::LoadData<int8_t>(a2, a1, params);
                    const uint32_t bOff = pass == 0 ? ki * PpW8A8::INT8_N_BOX :
                                                      nPadA * l1KRound + ki * PpW8A8::INT8_N_BOX;
                    l1_to_l0_b<ArchType::ASCEND_V220, int8_t, false, DataFormat::ZN, DataFormat::NZ>(
                        b2, b1[bOff], nRound, partK, l1KRound / PpW8A8::CUBE_BLOCK, 1, 1,
                        Align32(nRound) / PpW8A8::CUBE_BLOCK);
                    if (pass == (nB ? 1U : 0U) && ki + partK == panelK) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0Slot);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0Slot);
                    AscendC::Mmad(c, a2, b2, AscendC::MmadParams(mRound_, nRound, partK, 0, false, kt == 0 && ki == 0));
                    AfterMmad(true);
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0Slot + PpW8A8::MTE1_EVENT_OFFSET);
                }
            }
        }
    }

    // One GM->L1 of [K, full group N]. Each N tile gets its own L0C slot.
    __aicore__ inline void ComputeAllN(const AscendC::GlobalTensor<int8_t>& a, const AscendC::GlobalTensor<int8_t>& b,
                                       uint32_t curM, uint32_t tileN, uint32_t nTiles, uint32_t availN)
    {
        if (nTiles == 0U) {
            return;
        }
        // Do not silently drop N tiles: RunPpNdGroup still Store/epilogue
        // nTiles times. Shrinking here Fixpipes an L0C slot that never got MMAD.
        mRound_ = (curM + 15U) / 16U * 16U;
        uint32_t nCur[8];
        uint32_t nRound[8];
        uint32_t nOff[8];
        uint32_t copyN = 0;
        for (uint32_t i = 0; i < nTiles && i < 8U; ++i) {
            const uint32_t remain = availN - copyN;
            nCur[i] = remain < tileN ? remain : tileN;
            nRound[i] = Align32(nCur[i]);
            nOff[i] = Align32(copyN);
            copyN += nCur[i];
        }
        for (uint32_t i = 0; i < nTiles && i < l0cBuffers_ && i < PpW8A8::L0C_DB; ++i) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(L0cEvt(i));
        }
        prefetched_ = false;
        CopyL1(a, b, 0, 0, curM, copyN);
        const uint32_t kTiles = (k_ - 1) / l1K_ + 1;
        for (uint32_t kt = 1; kt < kTiles && kt < l1Slots_; ++kt) {
            CopyL1(a, b, kt, kt * l1K_, curM, copyN);
        }
        uint8_t padding[4] = {0, 0, 0, 0};
        AscendC::Load3DSetFMatrixCal(1, mRound_, padding);
        for (uint32_t kt = 0; kt < kTiles; ++kt) {
            const uint32_t slot = kt % l1Slots_;
            const uint32_t remainingK = k_ - kt * l1K_;
            const uint32_t panelK = remainingK < l1K_ ? remainingK : l1K_;
            const auto a1 = l1_[slot * l1SlotBytes_];
            const auto b1 = l1_[slot * l1SlotBytes_ + bL1Offset_];
            const uint32_t ahead = kt + l1Slots_ - 1;
            if (kt > 0 && ahead < kTiles) {
                CopyL1(a, b, ahead % l1Slots_, ahead * l1K_, curM, copyN);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
            const uint32_t l1KRound = (panelK + 15U) / 16U * 16U;
            uint32_t l0Sequence = 0;
            for (uint32_t i = 0; i < nTiles && i < 8U; ++i) {
                auto c = l0c_[i * l0cSlotElems_];
                for (uint32_t ki = 0; ki < panelK; ki += PpW8A8::L0_K) {
                    const uint32_t remainingPart = panelK - ki;
                    const uint32_t partK = remainingPart < PpW8A8::L0_K ? remainingPart : PpW8A8::L0_K;
                    const uint32_t l0Slot = l0Sequence++ % 2;
                    auto a2 = l0a_[l0Slot * 32768U];
                    auto b2 = l0b_[l0Slot * 32768U];
                    AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(l0Slot + PpW8A8::MTE1_EVENT_OFFSET);
                    AscendC::LoadData3DParamsV2Pro params;
                    params.channelSize = panelK;
                    params.enSmallK = partK < PpW8A8::L0_K;
                    params.extConfig = (static_cast<unsigned long long>(ki) << PpW8A8::EXT_K_SHIFT) |
                                       (static_cast<unsigned long long>(mRound_) << PpW8A8::EXT_M_SHIFT) | partK;
                    AscendC::LoadData<int8_t>(a2, a1, params);
                    l1_to_l0_b<ArchType::ASCEND_V220, int8_t, false, DataFormat::ZN, DataFormat::NZ>(
                        b2, b1[nOff[i] * l1KRound + ki * PpW8A8::INT8_N_BOX], nRound[i], partK,
                        l1KRound / PpW8A8::CUBE_BLOCK, 1, 1, Align32(nRound[i]) / PpW8A8::CUBE_BLOCK);
                    if (i + 1 == nTiles && ki + partK == panelK) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(l0Slot);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(l0Slot);
                    AscendC::Mmad(c, a2, b2,
                                  AscendC::MmadParams(mRound_, nRound[i], partK, 0, false, kt == 0 && ki == 0));
                    AfterMmad(true);
                    AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(l0Slot + PpW8A8::MTE1_EVENT_OFFSET);
                }
            }
        }
    }

    // Issue the next task's first GM->L1 tile while the last MMAD of the
    // current task and its Fixpipe/Vector consumer are still in flight.
    __aicore__ inline void Prefetch(const AscendC::GlobalTensor<int8_t>& a, const AscendC::GlobalTensor<int8_t>& b,
                                    uint32_t curM, uint32_t curN)
    {
        CopyL1(a, b, 0, 0, curM, curN);
        prefetched_ = true;
    }

    __aicore__ inline void Store(const AscendC::GlobalTensor<int32_t>& dst, uint32_t curM, uint32_t curN,
                                 uint32_t resultSlot)
    {
        const uint32_t mRound = (curM + 15U) / 16U * 16U;
        // M must finish before Fixpipe. Then FIX_M(slot) lets the next MMAD
        // on this L0C slot wait until Fixpipe has released the buffer.
        // Skipping that handshake races Fixpipe vs the next tile's MMAD:
        // exception on l0cBuffers=1 (case 0) or silent corruption (case 1).
        // Do not use EVENT_ID6 here: V2C_PING_FLAG is 0x6.
        // M_FIX on the L0C event drains MMAD before Fixpipe. PIPE_M alone
        // does not for INT8 N not 32-aligned.
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(L0cEvt(resultSlot));
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(L0cEvt(resultSlot));
        l0c_to_gm<ArchType::ASCEND_V220, DataFormat::ND, int32_t, int32_t>(dst, l0c_[resultSlot * l0cSlotElems_], curM,
                                                                           curN, mRound, curN, 0);
        AscendC::PipeBarrier<PIPE_FIX>();
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(L0cEvt(resultSlot));
    }

    __aicore__ inline void End()
    {
        for (uint32_t slot = 0; slot < l1Slots_; ++slot) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
        }
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID5);
        const uint32_t nL0c = l0cBuffers_ == 0U ? 1U : l0cBuffers_;
        for (uint32_t slot = 0; slot < nL0c && slot < PpW8A8::L0C_DB; ++slot) {
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(L0cEvt(slot));
        }
    }

private:
    // NZ and multi-N ND (ComputePair/AllN) keep the drain. Single-N ND Compute
    // uses M_MTE1 ping-pong so L0 issues can overlap like BF16.
    __aicore__ inline void AfterMmad(bool drain = false)
    {
        if (weightNz_ || drain) {
            AscendC::PipeBarrier<PIPE_M>();
        }
    }

    __aicore__ inline uint32_t Align32(uint32_t value) const
    {
        return (value + PpW8A8::INT8_N_BOX - 1U) / PpW8A8::INT8_N_BOX * PpW8A8::INT8_N_BOX;
    }

    // TPipe seeds M_MTE1 0/1/2; L1 ring uses 0/1; M_MTE1 ping-pong uses 4/5;
    // V2C_PING is 6. EVENT_ID3/7 are the only free HardEvent ids for L0C.
    __aicore__ inline uint32_t L0cEvt(uint32_t slot) const { return slot == 0U ? EVENT_ID3 : EVENT_ID7; }

    __aicore__ inline void CopyL1(const AscendC::GlobalTensor<int8_t>& a, const AscendC::GlobalTensor<int8_t>& b,
                                  uint32_t slot, uint32_t kStart, uint32_t curM, uint32_t curN)
    {
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
        const uint32_t remainingK = k_ - kStart;
        const uint32_t copyK = remainingK < l1K_ ? remainingK : l1K_;
        auto a1 = l1_[slot * l1SlotBytes_];
        auto b1 = l1_[slot * l1SlotBytes_ + bL1Offset_];
        gm_to_l1<ArchType::ASCEND_V220, int8_t, DataFormat::ND, DataFormat::NZ>(
            a1, a[kStart], curM, (curM + 15U) / 16U * 16U, curM, copyK, copyK, static_cast<uint64_t>(batch_) * k_);
        const uint32_t kRound = (copyK + 15U) / 16U * 16U;
        const uint32_t nRound32 = (curN + 31U) / 32U * 32U;
        if (weightNz_) {
            const uint32_t kAlign = (k_ + 15U) / 16U * 16U;
            const uint32_t nAlign = (n_ + 31U) / 32U * 32U;
            gm_to_l1<ArchType::ASCEND_V220, int8_t, DataFormat::NZ, DataFormat::NZ>(
                b1, b[static_cast<unsigned long long>(kStart) * 32U], copyK, kRound, kAlign, curN, nRound32, nAlign);
        } else {
            gm_to_l1<ArchType::ASCEND_V220, int8_t, DataFormat::ND, DataFormat::NZ>(
                b1, b[static_cast<unsigned long long>(kStart) * n_], copyK, kRound, kRound, curN, nRound32, n_);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
    }

    AscendC::LocalTensor<int8_t> l1_, l0a_, l0b_;
    AscendC::LocalTensor<int32_t> l0c_, c_;
    bool prefetched_ = false;
    bool weightNz_ = true;
    uint32_t l0cBuffers_, batch_, k_, n_, l1K_, l0cSlotElems_, bL1Offset_, l1SlotBytes_, l1Slots_, mRound_, nRound_;
};
} // namespace PpMatMulNS
#endif
