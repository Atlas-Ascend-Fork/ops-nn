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
 * \file cube_op.h
 * \brief ChunkLoss arch35 手写 Cube matmul 流水
 *
 * Pass1 ShuffleK / L1 分片 + 双 L0C；Pass2 FullLoadA + 双 L0C（H=256/L0K=64）。
 */
#ifndef CHUNKLOSS_ARCH35_CUBE_OP_H_
#define CHUNKLOSS_ARCH35_CUBE_OP_H_

#include "chunk_loss_common_arch35.h"
#include "chunk_loss_cube_helper.h"

namespace NsChunkLoss {

template <typename Element, uint32_t TileM, bool kL0cToUb = false>
class CubeOp {
public:
    static constexpr uint32_t STAGES = 2;
    static constexpr uint32_t kDhABanks = 4;
    static constexpr uint32_t TILE_H_PASS2 = kTileH;
    static constexpr uint32_t L0K_PASS2_USE = kL0KPass2;
    static constexpr uint32_t L1A_ELEMS = TileM * kL1K;
    // L1B 按 Pass1（N×L1K）与 Pass2（L1K×H）取较大值。
    static constexpr uint32_t L1B_ELEMS = (kTileN * kL1K) > (kL1K * kTileH) ? (kTileN* kL1K) : (kL1K* kTileH);
    static constexpr uint32_t L0A_ELEMS = 32 * 1024 / sizeof(Element);
    static constexpr uint32_t L0B_ELEMS = 32 * 1024 / sizeof(Element);
    static constexpr uint32_t L0C_ELEMS = 256 * 1024 / sizeof(float);

    CHUNKLOSS_DEVICE CubeOp() {}

    CHUNKLOSS_DEVICE void SetReuseL0A(bool logits, bool dh)
    {
        reuseLogitsA_ = logits;
        reuseDhA_ = dh;
    }

    CHUNKLOSS_DEVICE void Init(AscendC::TPipe* tPipe)
    {
        tPipe_ = tPipe;
        constexpr uint32_t l1Bytes = (L1A_ELEMS * kDhABanks + L1B_ELEMS * STAGES) * sizeof(Element);
        static_assert(l1Bytes <= static_cast<uint32_t>(kL1Size), "CubeOp L1 OOB");

        tPipe_->InitBuffer(l1Buf_, l1Bytes);
        tPipe_->InitBuffer(l0aBuf_, kL0AbSize);
        tPipe_->InitBuffer(l0bBuf_, kL0AbSize);
        tPipe_->InitBuffer(l0cBuf_, kL0CSize);

        uint32_t off = 0;
        for (uint32_t i = 0; i < STAGES; ++i) {
            l1A_[i] = l1Buf_.GetWithOffset<Element>(L1A_ELEMS, off);
            off += L1A_ELEMS * sizeof(Element);
        }
        for (uint32_t i = 0; i < STAGES; ++i) {
            l1B_[i] = l1Buf_.GetWithOffset<Element>(L1B_ELEMS, off);
            off += L1B_ELEMS * sizeof(Element);
        }

        for (uint32_t i = STAGES; i < kDhABanks; ++i) {
            l1A_[i] = l1Buf_.GetWithOffset<Element>(L1A_ELEMS, off);
            off += L1A_ELEMS * sizeof(Element);
        }

        l0A_[0] = l0aBuf_.GetWithOffset<Element>(L0A_ELEMS, 0);
        l0A_[1] = l0aBuf_.GetWithOffset<Element>(L0A_ELEMS, L0A_ELEMS * sizeof(Element));
        l0B_[0] = l0bBuf_.GetWithOffset<Element>(L0B_ELEMS, 0);
        l0B_[1] = l0bBuf_.GetWithOffset<Element>(L0B_ELEMS, L0B_ELEMS * sizeof(Element));
        // Pass1/Pass2 共用双 L0C bank（TileM×N / TileM×H，H=256 时各占半片）。
        static_assert(TileM * kTileN <= L0C_ELEMS / STAGES, "Pass1 L0C bank OOB");
        static_assert(TileM * TILE_H_PASS2 <= L0C_ELEMS / STAGES, "Pass2 L0C bank OOB");
        constexpr uint32_t kL0cBank = L0C_ELEMS / STAGES;
        l0C_[0] = l0cBuf_.GetWithOffset<float>(kL0cBank, 0);
        l0C_[1] = l0cBuf_.GetWithOffset<float>(kL0cBank, kL0cBank * sizeof(float));

        l1Id_ = 0;
        l0AId_ = 0;
        l0BId_ = 0;
        zCId_ = 0;
        dhCId_ = 0;
        eventPingPong_ = 0;
        writeToUb_ = false;
        dhAResident_ = false;
        dhBPreloaded_ = false;
        fenceFix_ = false;
        SetEventFlag();
    }

    CHUNKLOSS_DEVICE void SetEventFlag()
    {
        // L1A:0/1  L1B:2/3  L0A:4/5  L0B:6/7  FIX L0C banks:0/1
        CHUNKLOSS_SET_FLAG(MTE1, MTE2, EVENT_ID0);
        CHUNKLOSS_SET_FLAG(MTE1, MTE2, EVENT_ID1);
        CHUNKLOSS_SET_FLAG(MTE1, MTE2, EVENT_ID2);
        CHUNKLOSS_SET_FLAG(MTE1, MTE2, EVENT_ID3);
        CHUNKLOSS_SET_FLAG(MTE1, MTE2, EVENT_ID4);
        CHUNKLOSS_SET_FLAG(MTE1, MTE2, EVENT_ID5);
        CHUNKLOSS_SET_FLAG(M, MTE1, EVENT_ID4);
        CHUNKLOSS_SET_FLAG(M, MTE1, EVENT_ID5);
        CHUNKLOSS_SET_FLAG(M, MTE1, EVENT_ID6);
        CHUNKLOSS_SET_FLAG(M, MTE1, EVENT_ID7);
        CHUNKLOSS_SET_FLAG(FIX, M, EVENT_ID0);
        CHUNKLOSS_SET_FLAG(FIX, M, EVENT_ID1);
    }

    CHUNKLOSS_DEVICE void WaitEventFlag()
    {
        CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, EVENT_ID0);
        CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, EVENT_ID1);
        CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, EVENT_ID2);
        CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, EVENT_ID3);
        CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, EVENT_ID4);
        CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, EVENT_ID5);
        CHUNKLOSS_WAIT_FLAG(M, MTE1, EVENT_ID4);
        CHUNKLOSS_WAIT_FLAG(M, MTE1, EVENT_ID5);
        CHUNKLOSS_WAIT_FLAG(M, MTE1, EVENT_ID6);
        CHUNKLOSS_WAIT_FLAG(M, MTE1, EVENT_ID7);
        CHUNKLOSS_WAIT_FLAG(FIX, M, EVENT_ID0);
        CHUNKLOSS_WAIT_FLAG(FIX, M, EVENT_ID1);
    }

    CHUNKLOSS_DEVICE void Fini() { WaitEventFlag(); }

    /** SoftSync: BlockMmadZ dtor drains flags, BlockMmadH ctor re-posts before Pass2. */
    CHUNKLOSS_DEVICE void ResetForPass2()
    {
        WaitEventFlag();
        l1Id_ = 0;
        l0AId_ = 0;
        l0BId_ = 0;
        zCId_ = 0;
        dhCId_ = 0;
        eventPingPong_ = 0;
        writeToUb_ = false;
        dhAResident_ = false;
        dhBPreloaded_ = false;
        SetEventFlag();
    }

    /** Pass2 AtomicAdd：FIX→M 保证 Fixpipe 归约顺序确定性（默认开启）。 */
    CHUNKLOSS_DEVICE void SetPass2Fence(bool enable) { fenceFix_ = enable; }

    CHUNKLOSS_DEVICE void SetUbDst(const AscendC::LocalTensor<float>& ub, uint32_t dstStride)
    {
        writeToUb_ = true;
        ubC_ = ub;
        ubDstStride_ = dstStride;
    }

    // gmOut: fp32 GM ping-pong for Pass1 LSE (L0C→UB ignores gmOut and writes UB).
    CHUNKLOSS_DEVICE void MatmulZW(AscendC::GlobalTensor<Element> gmX, AscendC::GlobalTensor<Element> gmW,
                                   AscendC::GlobalTensor<float> gmOut, uint32_t actualM, uint32_t actualN, uint32_t h,
                                   uint32_t n0, uint32_t n0Next, uint32_t actualNNext, bool isFirst, bool hasNext)
    {
        MatmulZWOnce(gmX, gmW, gmOut, actualM, actualN, h, n0, n0Next, actualNNext, isFirst, hasNext);
    }

    CHUNKLOSS_DEVICE void MatmulZWOnce(AscendC::GlobalTensor<Element> gmX, AscendC::GlobalTensor<Element> gmW,
                                       AscendC::GlobalTensor<float> gmOut, uint32_t actualM, uint32_t actualN,
                                       uint32_t h, uint32_t n0, uint32_t n0Next, uint32_t actualNNext, bool isFirst,
                                       bool hasNext)
    {
        const int32_t mAlign = static_cast<int32_t>(CeilAlignU(actualM, kCubeBlock));
        const int32_t nAlign = static_cast<int32_t>(CeilAlignU(actualN, kCubeBlock));
        const uint32_t mmadM = MmadMFloor(actualM);
        const uint32_t kTileCount = CeilDivU(h, kL1K);
        if (kTileCount == 0u) {
            return;
        }

        // ShuffleK/split/indep-L0 only on L0C→UB path.
        const bool largeH = kL0cToUb && (h >= 1024u) && (kTileCount >= 4u);
        const uint32_t startK = largeH ? (AscendC::GetBlockIdx() % kTileCount) : 0u;
        uint32_t k0Cur = startK * kL1K;
        uint32_t kAct = (k0Cur + kL1K <= h) ? kL1K : (h - k0Cur);
        if (isFirst) {
            if (largeH) {
                LoadZwL1Split(l1Id_, gmX, gmW, actualM, actualN, h, n0, k0Cur, kAct, mAlign, nAlign);
            } else {
                LoadZwL1(l1Id_, gmX, gmW, actualM, actualN, h, n0, k0Cur, kAct, mAlign, nAlign);
            }
        }

        for (uint32_t kLoop = 0; kLoop < kTileCount; ++kLoop) {
            const uint32_t l1Next = (l1Id_ + 1u < STAGES) ? (l1Id_ + 1u) : 0u;
            uint32_t kActNext = 0u;
            const bool lastK = (kLoop + 1u >= kTileCount);

            if (!lastK) {
                const uint32_t kIdxNext = largeH ? ((startK + kLoop + 1u) % kTileCount) : (kLoop + 1u);
                const uint32_t k0Next = kIdxNext * kL1K;
                kActNext = (k0Next + kL1K <= h) ? kL1K : (h - k0Next);
                if (largeH) {
                    LoadZwL1Split(l1Next, gmX, gmW, actualM, actualN, h, n0, k0Next, kActNext, mAlign, nAlign);
                } else {
                    LoadZwL1(l1Next, gmX, gmW, actualM, actualN, h, n0, k0Next, kActNext, mAlign, nAlign);
                }
            } else if (hasNext) {
                const uint32_t k0Next = startK * kL1K;
                kActNext = (k0Next + kL1K <= h) ? kL1K : (h - k0Next);
                const int32_t nAlignNext = static_cast<int32_t>(CeilAlignU(actualNNext, kCubeBlock));
                if (largeH) {
                    LoadZwL1Split(l1Next, gmX, gmW, actualM, actualNNext, h, n0Next, k0Next, kActNext, mAlign,
                                  nAlignNext);
                } else {
                    LoadZwL1(l1Next, gmX, gmW, actualM, actualNNext, h, n0Next, k0Next, kActNext, mAlign, nAlignNext);
                }
            }

            AscendC::TEventID evA = (l1Id_ == 0u) ? EVENT_ID0 : EVENT_ID1;
            AscendC::TEventID evB = (l1Id_ == 0u) ? EVENT_ID2 : EVENT_ID3;

            if (reuseLogitsA_) {
                RunHalfTileK<true>(l0C_[zCId_], l1A_[l1Id_], l1B_[l1Id_], kAct, kLoop == 0u, lastK, evA, evB,
                                   zCId_ == 0u ? EVENT_ID0 : EVENT_ID1);
                l1Id_ = l1Next;
                kAct = kActNext;
                continue;
            }
            const uint32_t kPartLoop = CeilDivU(kAct, kL0K);
            for (uint32_t kp = 0; kp < kPartLoop; ++kp) {
                const uint32_t kPart = (kp + 1u < kPartLoop) ? kL0K : (kAct - kp * kL0K);
                const uint32_t kPartAlign = CeilAlignU(kPart, kC0Fp16);
                const uint32_t l1AOff = kp * kL0K * static_cast<uint32_t>(mAlign);
                const uint32_t l1BOff = kp * kL0K * static_cast<uint32_t>(nAlign);

                if (largeH) {
                    AscendC::TEventID evL0A = (l0AId_ == 0u) ? EVENT_ID4 : EVENT_ID5;
                    AscendC::TEventID evL0B = (l0BId_ == 0u) ? EVENT_ID6 : EVENT_ID7;

                    CHUNKLOSS_WAIT_FLAG(M, MTE1, evL0A);
                    if (kp == 0u) {
                        CHUNKLOSS_WAIT_FLAG(MTE2, MTE1, evA);
                    }
                    LoadL1ToL0Nz(l0A_[l0AId_], l1A_[l1Id_][l1AOff], mAlign, static_cast<int32_t>(kPartAlign));
                    if (kp + 1u >= kPartLoop) {
                        CHUNKLOSS_SET_FLAG(MTE1, MTE2, evA);
                    }

                    CHUNKLOSS_WAIT_FLAG(M, MTE1, evL0B);
                    if (kp == 0u) {
                        CHUNKLOSS_WAIT_FLAG(MTE2, MTE1, evB);
                    }
                    LoadL1ToL0Nz(l0B_[l0BId_], l1B_[l1Id_][l1BOff], nAlign, static_cast<int32_t>(kPartAlign));
                    if (kp + 1u >= kPartLoop) {
                        CHUNKLOSS_SET_FLAG(MTE1, MTE2, evB);
                    }

                    CHUNKLOSS_SET_FLAG(MTE1, M, EVENT_ID0);
                    CHUNKLOSS_WAIT_FLAG(MTE1, M, EVENT_ID0);

                    AscendC::TEventID evFixZ = (zCId_ == 0u) ? EVENT_ID0 : EVENT_ID1;
                    if (kLoop == 0u && kp == 0u) {
                        CHUNKLOSS_WAIT_FLAG(FIX, M, evFixZ);
                    }
                    const bool initC = (kLoop == 0u && kp == 0u);
                    uint8_t unitFlag = (lastK && kp + 1u >= kPartLoop) ? static_cast<uint8_t>(0b11) :
                                                                         static_cast<uint8_t>(0b10);
                    MmadUnit(l0C_[zCId_], l0A_[l0AId_], l0B_[l0BId_], mmadM, actualN, kPart, initC, unitFlag);
                    CHUNKLOSS_SET_FLAG(M, MTE1, evL0B);
                    l0BId_ = (l0BId_ + 1u < STAGES) ? (l0BId_ + 1u) : 0u;
                    CHUNKLOSS_SET_FLAG(M, MTE1, evL0A);
                    l0AId_ = (l0AId_ + 1u < STAGES) ? (l0AId_ + 1u) : 0u;
                } else {
                    const uint32_t l0Id = static_cast<uint32_t>(eventPingPong_);
                    AscendC::TEventID ev = eventPingPong_ ? EVENT_ID5 : EVENT_ID4;

                    CHUNKLOSS_WAIT_FLAG(M, MTE1, ev);
                    if (kp == 0u) {
                        CHUNKLOSS_WAIT_FLAG(MTE2, MTE1, evA);
                    }
                    LoadL1ToL0Nz(l0A_[l0Id], l1A_[l1Id_][l1AOff], mAlign, static_cast<int32_t>(kPartAlign));
                    LoadL1ToL0Nz(l0B_[l0Id], l1B_[l1Id_][l1BOff], nAlign, static_cast<int32_t>(kPartAlign));
                    if (kp + 1u >= kPartLoop) {
                        CHUNKLOSS_SET_FLAG(MTE1, MTE2, evA);
                    }
                    CHUNKLOSS_SET_FLAG(MTE1, M, EVENT_ID0);
                    CHUNKLOSS_WAIT_FLAG(MTE1, M, EVENT_ID0);

                    AscendC::TEventID evFixZ = (zCId_ == 0u) ? EVENT_ID0 : EVENT_ID1;
                    if (kLoop == 0u && kp == 0u) {
                        CHUNKLOSS_WAIT_FLAG(FIX, M, evFixZ);
                    }
                    const bool initC = (kLoop == 0u && kp == 0u);
                    uint8_t unitFlag = (lastK && kp + 1u >= kPartLoop) ? static_cast<uint8_t>(0b11) :
                                                                         static_cast<uint8_t>(0b10);
                    MmadUnit(l0C_[zCId_], l0A_[l0Id], l0B_[l0Id], mmadM, actualN, kPart, initC, unitFlag);
                    CHUNKLOSS_SET_FLAG(M, MTE1, ev);
                    eventPingPong_ = 1 - eventPingPong_;
                }
            }

            l1Id_ = l1Next;
            kAct = kActNext;
        }

        const uint8_t unitFlag = 0b11;
        AscendC::TEventID evFixZ = (zCId_ == 0u) ? EVENT_ID0 : EVENT_ID1;
        if constexpr (kL0cToUb) {
            if (writeToUb_) {
                // Must pass actualM (not mAlign): dualDstCtl splits mSize/2 per AIV.
                // Rem e.g. M=28 → half=14; mAlign=32 would split 16+16 and misalign AIV1.
                if (reuseLogitsA_) {
                    FixpipeUbSplitM(ubC_, l0C_[zCId_], TileM, 128u, ubDstStride_, unitFlag);
                    FixpipeUbSplitM(ubC_[128u], l0C_[zCId_][TileM * 128u], TileM, 128u, ubDstStride_, unitFlag);
                } else {
                    FixpipeUbSplitM(ubC_, l0C_[zCId_], actualM, actualN, ubDstStride_, unitFlag);
                }
                writeToUb_ = false;
            }
            CHUNKLOSS_SET_FLAG(FIX, M, evFixZ);
        } else {
            // Pass1 写出 fp32，供 AIV online LSE。
            FixpipeGmRowMajor<float, float>(gmOut, l0C_[zCId_], actualM, actualN, kTileN, unitFlag);
            CHUNKLOSS_SET_FLAG(FIX, M, evFixZ);
        }
        zCId_ = (zCId_ + 1u < STAGES) ? (zCId_ + 1u) : 0u;
    }

    CHUNKLOSS_DEVICE void MatmulDH(AscendC::GlobalTensor<Element> gmDz, AscendC::GlobalTensor<Element> gmW,
                                   AscendC::GlobalTensor<float> gmOut, uint32_t actualM, uint32_t actualN,
                                   uint32_t actualH, uint32_t h0, uint32_t n0, uint32_t fullH, bool loadA = true,
                                   bool hasNextH = false, uint32_t actualHNext = 0, uint32_t h0Next = 0,
                                   uint32_t dstStride = 0)
    {
        MatmulDHOnce(gmDz, gmW, gmOut, actualM, actualN, actualH, h0, n0, fullH, true, true, loadA, hasNextH,
                     actualHNext, h0Next, 0, 0, dstStride);
    }

    CHUNKLOSS_DEVICE void PreloadDhWeight(AscendC::GlobalTensor<Element> weights, uint32_t n0, uint32_t h0,
                                          uint32_t hSize, uint32_t fullH)
    {
        const auto event = l1Id_ == 0u ? EVENT_ID2 : EVENT_ID3;
        CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, event);
        const uint64_t offset = static_cast<uint64_t>(n0) * fullH + h0;
        LoadGm2L1(l1B_[l1Id_], weights[offset], kTileN, hSize, kTileN, CeilAlignU(hSize, kCubeBlock), fullH);
        CHUNKLOSS_SET_FLAG(MTE2, MTE1, event);
        dhBPreloaded_ = true;
    }

    CHUNKLOSS_DEVICE void LoadDhBatchA(AscendC::GlobalTensor<Element> gmDz, uint32_t actualM, uint32_t bank,
                                       uint16_t freeFlag)
    {
        const AscendC::TEventID events[kDhABanks] = {EVENT_ID0, EVENT_ID1, EVENT_ID4, EVENT_ID5};
        const auto event = events[bank];
        const int32_t mAlign = static_cast<int32_t>(CeilAlignU(actualM, kCubeBlock));
        CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, event);
        LoadGm2L1(l1A_[bank], gmDz, static_cast<int32_t>(actualM), kTileN, mAlign, kTileN, kTileN);
        if (freeFlag != 0u) {
            AscendC::CrossCoreSetFlag<2, PIPE_MTE2>(freeFlag);
        }
        CHUNKLOSS_SET_FLAG(MTE2, MTE1, event);
        CHUNKLOSS_WAIT_FLAG(MTE2, MTE1, event);
    }

    CHUNKLOSS_DEVICE void ReleaseDhBatchA(uint32_t bank)
    {
        const AscendC::TEventID events[kDhABanks] = {EVENT_ID0, EVENT_ID1, EVENT_ID4, EVENT_ID5};
        const auto event = events[bank];
        CHUNKLOSS_SET_FLAG(MTE1, MTE2, event);
    }

    template <bool kPreloadedA = false>
    CHUNKLOSS_DEVICE void MatmulDHOnce(AscendC::GlobalTensor<Element> gmDz, AscendC::GlobalTensor<Element> gmW,
                                       AscendC::GlobalTensor<float> gmOut, uint32_t actualM, uint32_t actualN,
                                       uint32_t actualH, uint32_t h0, uint32_t n0, uint32_t fullH, bool initCTile,
                                       bool doFixpipe, bool loadA = true, bool hasNextH = false,
                                       uint32_t actualHNext = 0, uint32_t h0Next = 0, uint32_t aBank = 0,
                                       uint32_t n0Next = 0, uint32_t dstStride = 0)
    {
        const int32_t mAlign = static_cast<int32_t>(CeilAlignU(actualM, kCubeBlock));
        const int32_t hAlign = static_cast<int32_t>(CeilAlignU(actualH, kCubeBlock));
        const uint32_t mmadM = MmadMFloor(actualM);
        const uint32_t kTileCount = CeilDivU(actualN, kL1K);
        // FullLoadA only when A fits one L1K tile (typical N-tile=256).
        const bool fullLoadA = (kTileCount == 1u);

        if (!fullLoadA) {
            // Multi-K: reload A+B each K tile.
            l1Id_ = 0u;
            for (uint32_t kLoop = 0; kLoop < kTileCount; ++kLoop) {
                const uint32_t k0 = kLoop * kL1K;
                const uint32_t kAct = (k0 + kL1K <= actualN) ? kL1K : (actualN - k0);
                const uint32_t kAlign = CeilAlignU(kAct, kC0Fp16);
                const int32_t kRowAlign = static_cast<int32_t>(CeilAlignU(kAct, kCubeBlock));
                const bool lastK = (kLoop + 1u >= kTileCount);

                CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, EVENT_ID0);
                LoadGm2L1(l1A_[0], gmDz[k0], static_cast<int32_t>(actualM), static_cast<int32_t>(kAct), mAlign,
                          static_cast<int32_t>(kAlign), static_cast<int32_t>(kTileN));
                const uint64_t wOff = static_cast<uint64_t>(n0 + k0) * fullH + h0;
                LoadGm2L1(l1B_[0], gmW[wOff], static_cast<int32_t>(kAct), static_cast<int32_t>(actualH), kRowAlign,
                          hAlign, static_cast<int32_t>(fullH));
                CHUNKLOSS_SET_FLAG(MTE2, MTE1, EVENT_ID2);
                CHUNKLOSS_WAIT_FLAG(MTE2, MTE1, EVENT_ID2);

                RunDhKParts(actualM, actualH, kAct, kRowAlign, hAlign, mAlign, mmadM, initCTile && kLoop == 0u,
                            doFixpipe && lastK);
                CHUNKLOSS_SET_FLAG(MTE1, MTE2, EVENT_ID0);
            }
        } else {
            const uint32_t kAct = actualN;
            const uint32_t kAlign = CeilAlignU(kAct, kC0Fp16);
            const int32_t kRowAlign = static_cast<int32_t>(CeilAlignU(kAct, kCubeBlock));

            if (!kPreloadedA && (loadA || !dhAResident_)) {
                CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, EVENT_ID0);
                LoadGm2L1(l1A_[0], gmDz[0], static_cast<int32_t>(actualM), static_cast<int32_t>(kAct), mAlign,
                          static_cast<int32_t>(kAlign), static_cast<int32_t>(kTileN));
                CHUNKLOSS_SET_FLAG(MTE2, MTE1, EVENT_ID0);
                CHUNKLOSS_WAIT_FLAG(MTE2, MTE1, EVENT_ID0);
                dhAResident_ = true;
            }

            AscendC::TEventID evB = (l1Id_ == 0u) ? EVENT_ID2 : EVENT_ID3;
            if (!dhBPreloaded_) {
                CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, evB);
                const uint64_t wOff = static_cast<uint64_t>(n0) * fullH + h0;
                LoadGm2L1(l1B_[l1Id_], gmW[wOff], static_cast<int32_t>(kAct), static_cast<int32_t>(actualH), kRowAlign,
                          hAlign, static_cast<int32_t>(fullH));
                CHUNKLOSS_SET_FLAG(MTE2, MTE1, evB);
            }
            dhBPreloaded_ = false;

            const uint32_t l1Next = (l1Id_ + 1u < STAGES) ? (l1Id_ + 1u) : 0u;
            if (hasNextH && actualHNext > 0u) {
                const int32_t hAlignNext = static_cast<int32_t>(CeilAlignU(actualHNext, kCubeBlock));
                AscendC::TEventID evBNext = (l1Next == 0u) ? EVENT_ID2 : EVENT_ID3;
                CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, evBNext);
                const uint32_t nextN = kPreloadedA ? n0Next : n0;
                const uint64_t wOffNext = static_cast<uint64_t>(nextN) * fullH + h0Next;
                LoadGm2L1(l1B_[l1Next], gmW[wOffNext], static_cast<int32_t>(kAct), static_cast<int32_t>(actualHNext),
                          kRowAlign, hAlignNext, static_cast<int32_t>(fullH));
                CHUNKLOSS_SET_FLAG(MTE2, MTE1, evBNext);
                dhBPreloaded_ = true;
            }

            CHUNKLOSS_WAIT_FLAG(MTE2, MTE1, evB);
            RunDhKParts(actualM, actualH, kAct, kRowAlign, hAlign, mAlign, mmadM, initCTile, doFixpipe, aBank);
            CHUNKLOSS_SET_FLAG(MTE1, MTE2, evB);
            l1Id_ = l1Next;
        }

        if (doFixpipe) {
            if (reuseDhA_) {
                FixpipeGmRowMajor<float, float>(gmOut, l0C_[dhCId_], TileM, 128u, kTileH, 0b11);
                FixpipeGmRowMajor<float, float>(gmOut[128u], l0C_[dhCId_][TileM * 128u], TileM, 128u, kTileH, 0b11);
            } else {
                FixpipeGmRowMajor<float, float>(gmOut, l0C_[dhCId_], actualM, actualH,
                                                dstStride == 0u ? fullH : dstStride, 0b11);
            }
            if (fenceFix_) {
                AscendC::TEventID evFix = (dhCId_ == 0u) ? EVENT_ID0 : EVENT_ID1;
                CHUNKLOSS_SET_FLAG(FIX, M, evFix);
            }
            dhCId_ = (dhCId_ + 1u < STAGES) ? (dhCId_ + 1u) : 0u;
        }
    }

    CHUNKLOSS_DEVICE void ReleaseDhA()
    {
        if (dhAResident_) {
            CHUNKLOSS_SET_FLAG(MTE1, MTE2, EVENT_ID0);
            dhAResident_ = false;
        }
        dhBPreloaded_ = false;
    }

private:
    // Two C subtiles occupy one normal C bank. The K=128 A panel stays in L0A
    // for both 128-column MMADs, while B keeps its original double buffer.
    template <bool IsLogits>
    CHUNKLOSS_DEVICE void RunHalfTileK(const AscendC::LocalTensor<float>& dst, const AscendC::LocalTensor<Element>& a,
                                       const AscendC::LocalTensor<Element>& b, uint32_t activeK, bool first, bool last,
                                       AscendC::TEventID evA, AscendC::TEventID evB, AscendC::TEventID evFix)
    {
        constexpr uint32_t kPart = 128u;
        constexpr uint32_t nPart = 128u;
        for (uint32_t k0 = 0u; k0 < activeK; k0 += kPart) {
            const auto aEvent = l0AId_ == 0u ? EVENT_ID4 : EVENT_ID5;
            CHUNKLOSS_WAIT_FLAG(M, MTE1, aEvent);
            if constexpr (IsLogits) {
                if (k0 == 0u) {
                    CHUNKLOSS_WAIT_FLAG(MTE2, MTE1, evA);
                }
            }
            LoadL1ToL0Nz(l0A_[l0AId_], a[k0 * TileM], TileM, kPart);
            if constexpr (IsLogits) {
                if (k0 + kPart == activeK) {
                    CHUNKLOSS_SET_FLAG(MTE1, MTE2, evA);
                }
            }
            for (uint32_t half = 0u; half < 2u; ++half) {
                const auto bEvent = l0BId_ == 0u ? EVENT_ID6 : EVENT_ID7;
                CHUNKLOSS_WAIT_FLAG(M, MTE1, bEvent);
                if constexpr (IsLogits) {
                    if (k0 == 0u && half == 0u) {
                        CHUNKLOSS_WAIT_FLAG(MTE2, MTE1, evB);
                    }
                    AscendC::LoadData2DParamsV2 params;
                    params.mStartPosition = half * (nPart / kCubeBlock);
                    params.kStartPosition = 0;
                    params.mStep = nPart / kCubeBlock;
                    params.kStep = kPart / kC0Fp16;
                    params.srcStride = kTileN / kCubeBlock;
                    params.dstStride = nPart / kCubeBlock;
                    params.ifTranspose = false;
                    AscendC::LoadData(l0B_[l0BId_], b[k0 * kTileN], params);
                    if (k0 + kPart == activeK && half == 1u) {
                        CHUNKLOSS_SET_FLAG(MTE1, MTE2, evB);
                    }
                } else {
                    LoadL1ToL0Zn(l0B_[l0BId_], b[half * nPart * kTileN], kTileN, nPart, k0 / kCubeBlock,
                                 kPart / kCubeBlock);
                }
                CHUNKLOSS_SET_FLAG(MTE1, M, EVENT_ID0);
                CHUNKLOSS_WAIT_FLAG(MTE1, M, EVENT_ID0);
                if (first && k0 == 0u && half == 0u) {
                    CHUNKLOSS_WAIT_FLAG(FIX, M, evFix);
                }
                const uint8_t flag = last && k0 + kPart == activeK ? 0b11 : 0b10;
                MmadUnit(dst[half * TileM * nPart], l0A_[l0AId_], l0B_[l0BId_], TileM, nPart, kPart, first && k0 == 0u,
                         flag);
                CHUNKLOSS_SET_FLAG(M, MTE1, bEvent);
                l0BId_ = (l0BId_ + 1u) % STAGES;
            }
            CHUNKLOSS_SET_FLAG(M, MTE1, aEvent);
            l0AId_ = (l0AId_ + 1u) % STAGES;
        }
    }

    CHUNKLOSS_DEVICE void RunDhKParts(uint32_t actualM, uint32_t actualH, uint32_t kAct, int32_t kRowAlign,
                                      int32_t hAlign, int32_t mAlign, uint32_t mmadM, bool initCTile, bool lastTile,
                                      uint32_t aBank = 0)
    {
        if (reuseDhA_) {
            RunHalfTileK<false>(l0C_[dhCId_], l1A_[aBank], l1B_[l1Id_], kAct, initCTile, lastTile, EVENT_ID0, EVENT_ID0,
                                dhCId_ == 0u ? EVENT_ID0 : EVENT_ID1);
            return;
        }
        const uint32_t kPartLoop = CeilDivU(kAct, L0K_PASS2_USE);
        for (uint32_t kp = 0; kp < kPartLoop; ++kp) {
            const uint32_t kPart = (kp + 1u < kPartLoop) ? L0K_PASS2_USE : (kAct - kp * L0K_PASS2_USE);
            const uint32_t kPartAlign = CeilAlignU(kPart, kC0Fp16);
            const uint32_t l1AOff = kp * L0K_PASS2_USE * static_cast<uint32_t>(mAlign);
            const int32_t mFracStart = static_cast<int32_t>((kp * L0K_PASS2_USE) / kCubeBlock);
            const int32_t mFracCount = static_cast<int32_t>(kPartAlign / kCubeBlock);
            AscendC::TEventID evL0A = (l0AId_ == 0u) ? EVENT_ID4 : EVENT_ID5;
            AscendC::TEventID evL0B = (l0BId_ == 0u) ? EVENT_ID6 : EVENT_ID7;

            CHUNKLOSS_WAIT_FLAG(M, MTE1, evL0A);
            LoadL1ToL0Nz(l0A_[l0AId_], l1A_[aBank][l1AOff], mAlign, static_cast<int32_t>(kPartAlign));

            CHUNKLOSS_WAIT_FLAG(M, MTE1, evL0B);
            LoadL1ToL0Zn(l0B_[l0BId_], l1B_[l1Id_], kRowAlign, hAlign, mFracStart, mFracCount);
            CHUNKLOSS_SET_FLAG(MTE1, M, EVENT_ID0);
            CHUNKLOSS_WAIT_FLAG(MTE1, M, EVENT_ID0);

            AscendC::TEventID evFix = (dhCId_ == 0u) ? EVENT_ID0 : EVENT_ID1;
            if (fenceFix_ && initCTile && kp == 0u) {
                CHUNKLOSS_WAIT_FLAG(FIX, M, evFix);
            }
            const bool initC = initCTile && (kp == 0u);
            const bool lastPart = lastTile && (kp + 1u >= kPartLoop);
            uint8_t unitFlag = lastPart ? static_cast<uint8_t>(0b11) : static_cast<uint8_t>(0b10);
            MmadUnit(l0C_[dhCId_], l0A_[l0AId_], l0B_[l0BId_], mmadM, actualH, kPart, initC, unitFlag);
            CHUNKLOSS_SET_FLAG(M, MTE1, evL0B);
            l0BId_ = (l0BId_ + 1u < STAGES) ? (l0BId_ + 1u) : 0u;
            CHUNKLOSS_SET_FLAG(M, MTE1, evL0A);
            l0AId_ = (l0AId_ + 1u < STAGES) ? (l0AId_ + 1u) : 0u;
        }
        (void)actualM;
    }

    CHUNKLOSS_DEVICE void LoadZwL1(uint32_t l1Id, AscendC::GlobalTensor<Element> gmX,
                                   AscendC::GlobalTensor<Element> gmW, uint32_t actualM, uint32_t actualN, uint32_t h,
                                   uint32_t nBase, uint32_t k0, uint32_t kAct, int32_t mAlign, int32_t nAlign)
    {
        const uint32_t kAl = CeilAlignU(kAct, kC0Fp16);
        AscendC::TEventID evL1 = (l1Id == 0u) ? EVENT_ID0 : EVENT_ID1;
        CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, evL1);
        LoadGm2L1(l1A_[l1Id], gmX[k0], static_cast<int32_t>(actualM), static_cast<int32_t>(kAct), mAlign,
                  static_cast<int32_t>(kAl), static_cast<int32_t>(h));
        LoadGm2L1(l1B_[l1Id], gmW[static_cast<uint64_t>(nBase) * h + k0], static_cast<int32_t>(actualN),
                  static_cast<int32_t>(kAct), nAlign, static_cast<int32_t>(kAl), static_cast<int32_t>(h));
        CHUNKLOSS_SET_FLAG(MTE2, MTE1, evL1);
    }

    /** Issue A then B MTE2 so both can be in flight. */
    CHUNKLOSS_DEVICE void LoadZwL1Split(uint32_t l1Id, AscendC::GlobalTensor<Element> gmX,
                                        AscendC::GlobalTensor<Element> gmW, uint32_t actualM, uint32_t actualN,
                                        uint32_t h, uint32_t nBase, uint32_t k0, uint32_t kAct, int32_t mAlign,
                                        int32_t nAlign)
    {
        const uint32_t kAl = CeilAlignU(kAct, kC0Fp16);
        AscendC::TEventID evA = (l1Id == 0u) ? EVENT_ID0 : EVENT_ID1;
        AscendC::TEventID evB = (l1Id == 0u) ? EVENT_ID2 : EVENT_ID3;
        CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, evA);
        LoadGm2L1(l1A_[l1Id], gmX[k0], static_cast<int32_t>(actualM), static_cast<int32_t>(kAct), mAlign,
                  static_cast<int32_t>(kAl), static_cast<int32_t>(h));
        CHUNKLOSS_SET_FLAG(MTE2, MTE1, evA);
        CHUNKLOSS_WAIT_FLAG(MTE1, MTE2, evB);
        LoadGm2L1(l1B_[l1Id], gmW[static_cast<uint64_t>(nBase) * h + k0], static_cast<int32_t>(actualN),
                  static_cast<int32_t>(kAct), nAlign, static_cast<int32_t>(kAl), static_cast<int32_t>(h));
        CHUNKLOSS_SET_FLAG(MTE2, MTE1, evB);
    }

    AscendC::TPipe* tPipe_{nullptr};
    bool reuseLogitsA_{};
    bool reuseDhA_{};
    AscendC::TBuf<AscendC::TPosition::A1> l1Buf_;
    AscendC::TBuf<AscendC::TPosition::A2> l0aBuf_;
    AscendC::TBuf<AscendC::TPosition::B2> l0bBuf_;
    AscendC::TBuf<AscendC::TPosition::CO1> l0cBuf_;
    AscendC::LocalTensor<Element> l1A_[kDhABanks];
    AscendC::LocalTensor<Element> l1B_[STAGES];
    AscendC::LocalTensor<Element> l0A_[STAGES];
    AscendC::LocalTensor<Element> l0B_[STAGES];
    AscendC::LocalTensor<float> l0C_[STAGES];
    uint32_t zCId_{0};
    uint32_t dhCId_{0};
    bool fenceFix_{false};
    uint32_t l1Id_{0};
    uint32_t l0AId_{0};
    uint32_t l0BId_{0};
    int32_t eventPingPong_{0};
    bool writeToUb_{false};
    bool dhAResident_{false};
    bool dhBPreloaded_{false};
    AscendC::LocalTensor<float> ubC_;
    uint32_t ubDstStride_{0};
};

} // namespace NsChunkLoss

#endif
