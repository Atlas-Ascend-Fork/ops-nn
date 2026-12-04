/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file block_epilogue_qbmm_pergroup.h
 * \brief Direct-UB group consumption, FP32 cross-group reduction and FP16/FP32 bias for
 * X2 per-group. On top of the plain FP16 baseline it optionally fuses, in the AIV FP32
 * domain: ReLU, and a per-tensor requant (y = sat_int8(round(relu(acc + bias) * y_scale))).
 * Both extensions are runtime flags (hasRelu / yScaleGmAddr): when absent, the emitted
 * sequence is identical to the FP16-only baseline.
 * With UbDequant=true the group slots hold verbatim INT32 (FixPipe NoQuant); this class
 * stages the pair's FP32 scale rows GM->UB and dequantizes with a register-fused
 * Cast(INT32->FP32) + per-column scale Mul + FP32 accumulation in one pass per pair.
 * The default route consumes FixPipe-dequantized (VDEQF16) FP16 slots directly.
 */
#pragma once

#include "../utils/common_utils.h"

namespace Cmct {
namespace Gemm {
namespace Block {

// Selects the UB group-result element type of the two per-group dequant routes.
template <bool UbDequant>
struct X2PerGroupResultType;
template <>
struct X2PerGroupResultType<false> {
    using Type = half;
};
template <>
struct X2PerGroupResultType<true> {
    // Verbatim INT32 slots: FixPipe NoQuant (pertile template params on the Cube side); the AIV
    // casts to FP32 and applies the per-group FP32 scale.
    using Type = int32_t;
};

template <class GroupResultParams, bool UbDequant = false>
class BlockEpilogueX2PerGroup {
public:
    using ResultDType = typename X2PerGroupResultType<UbDequant>::Type;
    // Pair-reduction result slots: the FIXPIPE route stages two pairs (four FP16 slots), while
    // the register-fused UbDequant route reuses one INT32 pair per batch, matching the FIXPIPE
    // 14-bytes-per-element UB budget.
    static constexpr uint8_t RESULT_SLOTS = UbDequant ? GroupResultParams::UB_RING_DEPTH :
                                                        GroupResultParams::PAIR_RESULT_SLOTS;

    struct Params {
        GM_ADDR outGmAddr{nullptr};
        GM_ADDR biasGmAddr{nullptr};
        // FP32[1] per-tensor requant multiplier (1 / quant_scale). Non-null enables the
        // requant path; the flag is derived here so tiling data needs no extra field.
        GM_ADDR yScaleGmAddr{nullptr};
        // UbDequant only: FP32 scale [batch, ceilDiv(K, groupSizeK), N] read directly from GM.
        GM_ADDR scaleGmAddr{nullptr};
        uint64_t groupCount{0};
        uint64_t m{0}, n{0};
        uint32_t baseM{0}, baseN{0};
        bool pairReduction{false};
        // fqmm (fused_op_type == "relu") executes ReLU in the AIV FP32 domain: it must run
        // after accumulation+bias and before requant (graph order: Relu precedes AscendQuant).
        bool hasRelu{false};
        // The Add-derived bias may be FP16 (staged then cast to FP32) or FP32 (loaded
        // directly into the FP32 bias buffer, no cast).
        bool biasIsFp32{false};
    };

    __aicore__ inline void Init(const Params& params, AscendC::TPipe* pipe)
    {
        params_ = &params;
        pipe_ = pipe;
        pairReduction_ = params.pairReduction;
        hasRelu_ = params.hasRelu;
        // y_scale presence is the sole requant switch: qbmmv4 INT8 output always passes it,
        // the FP16 forms (qbmmv3 / qbmmv4 without requant / fqmm relu-only) pass nullptr.
        hasRequant_ = params.yScaleGmAddr != nullptr;
        InitEvents();
        ringSlotElements_ = static_cast<uint64_t>(params_->baseM) * params_->baseN;
        InitGlobalTensor(params);
        InitUbBuffer();
        if constexpr (UbDequant) {
            // Seed both scale-row drain credits so the first copies of rows 0/1 never wait.
            for (uint8_t slot = 0U; slot < GroupResultParams::UB_RING_DEPTH; ++slot) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(slotReadDoneEvent_[slot]);
            }
        }
        outputInFlight_ = false;
    }

    __aicore__ inline AscendC::LocalTensor<ResultDType> GetGroupResultTensor(uint64_t group)
    {
        return groupResult_[GetResultSlot(group)];
    }

    // One-pass register tail for the relu-only (FP16 output) forms: [bias add] -> [relu] ->
    // rint(FP16) -> DIST_PACK_B32 store, reusing the unified-cast row stride so the common
    // MTE3 copy-out below is unchanged. DIST_PACK_B32 is mandatory: a Cast-produced half
    // register is half-filled; DIST_NORM_B16 would emit the full 256B register and smear
    // garbage into neighbouring data. HasBias/HasRelu are compile-time parameters.
    template <bool HasBias, bool HasRelu>
    __aicore__ inline void RegHalfCastTail(uint32_t rows, uint32_t cols, uint32_t rowStride) const
    {
        constexpr uint32_t lanes = AscendC::VECTOR_REG_WIDTH / sizeof(float);
        static constexpr AscendC::Reg::CastTrait floatToHalf = {
            AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT, AscendC::Reg::MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_RINT};
        auto src = reinterpret_cast<__ubuf__ float*>(accumulation_.GetPhyAddr());
        auto dst = reinterpret_cast<__ubuf__ half*>(output_.GetPhyAddr());
        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<float> accReg;
            AscendC::Reg::RegTensor<half> halfReg;
            AscendC::Reg::RegTensor<float> zeroReg;
            AscendC::Reg::MaskReg mask;
            if constexpr (HasRelu) {
                AscendC::Reg::Duplicate(zeroReg, 0);
            }
            const uint16_t rowLimit = static_cast<uint16_t>(rows);
            const uint16_t colLimit = static_cast<uint16_t>(cols);
            // Column-block-outer / row-inner: the mask and the bias column block are
            // computed/loaded once per column block and reused across all rows (the
            // row-outer form re-fetched the same bias block and re-ran UpdateMask per row).
            if constexpr (HasBias) {
                AscendC::Reg::RegTensor<float> biasReg;
                auto bias = reinterpret_cast<__ubuf__ float*>(biasU_.GetPhyAddr());
                for (uint16_t col = 0; col < colLimit; col += lanes) {
                    uint32_t width = static_cast<uint32_t>(colLimit) - col < lanes ?
                                         static_cast<uint32_t>(colLimit) - col :
                                         lanes;
                    mask = AscendC::Reg::UpdateMask<float>(width);
                    const uint64_t colOffset = col;
                    AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(biasReg, bias + colOffset);
                    for (uint16_t row = 0; row < rowLimit; ++row) {
                        const uint64_t offset = static_cast<uint64_t>(row) * rowStride;
                        AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(accReg,
                                                                                         src + offset + colOffset);
                        AscendC::Reg::Add(accReg, accReg, biasReg, mask);
                        if constexpr (HasRelu) {
                            AscendC::Reg::Max(accReg, accReg, zeroReg, mask);
                        }
                        AscendC::Reg::Cast<half, float, floatToHalf>(halfReg, accReg, mask);
                        AscendC::Reg::DataCopy<half, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst + offset + colOffset,
                                                                                             halfReg, mask);
                    }
                }
            } else {
                for (uint16_t col = 0; col < colLimit; col += lanes) {
                    uint32_t width = static_cast<uint32_t>(colLimit) - col < lanes ?
                                         static_cast<uint32_t>(colLimit) - col :
                                         lanes;
                    mask = AscendC::Reg::UpdateMask<float>(width);
                    const uint64_t colOffset = col;
                    for (uint16_t row = 0; row < rowLimit; ++row) {
                        const uint64_t offset = static_cast<uint64_t>(row) * rowStride;
                        AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(accReg,
                                                                                         src + offset + colOffset);
                        if constexpr (HasRelu) {
                            AscendC::Reg::Max(accReg, accReg, zeroReg, mask);
                        }
                        AscendC::Reg::Cast<half, float, floatToHalf>(halfReg, accReg, mask);
                        AscendC::Reg::DataCopy<half, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst + offset + colOffset,
                                                                                             halfReg, mask);
                    }
                }
            }
        }
    }
    template <class TileParams>
    __aicore__ inline void ProcessGroupResults(uint64_t firstGroup, bool hasSecond, const TileParams& tile)
    {
        if constexpr (!UbDequant) {
            if (!pairReduction_) {
                const uint8_t slot = GetResultSlot(firstGroup);
                WaitGroupResult(firstGroup);
                WaitPendingAccumulation();
                const uint32_t count = tile.actualM * GetUbRowStride(tile.actualN);
                if (firstGroup == 0UL) {
                    AscendC::Cast(accumulation_, groupResult_[slot], AscendC::RoundMode::CAST_NONE, count);
                } else {
                    AscendC::Cast(castTmp_, groupResult_[slot], AscendC::RoundMode::CAST_NONE, count);
                }
                ReleaseGroupResult(firstGroup);
                if (firstGroup != 0UL) {
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(accumulation_, accumulation_, castTmp_, count);
                }
                accumulationPending_ = true;
                return;
            }
            WaitGroupResult(firstGroup);
            WaitPendingAccumulation();
            const uint8_t firstSlot = GetResultSlot(firstGroup);
            const uint32_t count = tile.actualM * GetUbRowStride(tile.actualN);
            if (firstGroup == 0UL) {
                if (hasSecond) {
                    AccumulateGroups<true, true>(firstSlot, count);
                } else {
                    AccumulateGroups<true, false>(firstSlot, count);
                }
            } else if (hasSecond) {
                AccumulateGroups<false, true>(firstSlot, count);
            } else {
                AccumulateGroups<false, false>(firstSlot, count);
            }
            ReleaseGroupResult(firstGroup);
            accumulationPending_ = true;
        } else {
            // UbDequant: pair scheduling with a pair-granular scale drain. The two staged scale
            // banks rotate per pair: copy(pair i) into bank i%2 drains only pair i-2's Vector
            // read of the same bank - the previous pair's in-flight read never blocks it.
            const uint8_t scaleBank = static_cast<uint8_t>((firstGroup / GroupResultParams::GROUPS_PER_BATCH) %
                                                           GroupResultParams::UB_RING_DEPTH);
            CopyGroupScales(firstGroup, hasSecond, scaleBank, tile);
            WaitGroupResult(firstGroup);
            WaitPendingAccumulation();
            const uint8_t firstSlot = GetResultSlot(firstGroup);
            const uint32_t lanes = AscendC::GetVecLen() / sizeof(float);
            const uint32_t ubRowStride = GetUbRowStride(tile.actualN);
            auto dst = reinterpret_cast<__ubuf__ float*>(accumulation_.GetPhyAddr());
            auto first = reinterpret_cast<__ubuf__ int32_t*>(groupResult_[firstSlot].GetPhyAddr());
            // Non-pair mode passes the same slot as a placeholder: hasSecond is false and the
            // <..., false> instantiation never dereferences it.
            const uint8_t secondSlot = pairReduction_ ? static_cast<uint8_t>(firstSlot + 1U) : firstSlot;
            auto second = reinterpret_cast<__ubuf__ int32_t*>(groupResult_[secondSlot].GetPhyAddr());
            auto scaleFirst = reinterpret_cast<__ubuf__ float*>(scaleU_.GetPhyAddr()) +
                              scaleBank * GroupResultParams::GROUPS_PER_BATCH * scaleRowStride_;
            auto scaleSecond = scaleFirst + scaleRowStride_;
            const bool secondInBatch = pairReduction_ && hasSecond;
            if (firstGroup == 0UL) {
                if (secondInBatch) {
                    DequantGroups<true, true>(dst, first, second, scaleFirst, scaleSecond, tile.actualM, tile.actualN,
                                              ubRowStride, lanes);
                } else {
                    DequantGroups<true, false>(dst, first, second, scaleFirst, scaleSecond, tile.actualM, tile.actualN,
                                               ubRowStride, lanes);
                }
            } else if (secondInBatch) {
                DequantGroups<false, true>(dst, first, second, scaleFirst, scaleSecond, tile.actualM, tile.actualN,
                                           ubRowStride, lanes);
            } else {
                DequantGroups<false, false>(dst, first, second, scaleFirst, scaleSecond, tile.actualM, tile.actualN,
                                            ubRowStride, lanes);
            }
            // Pair-granular drain credit for the next copy targeting this bank.
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(slotReadDoneEvent_[scaleBank]);
            ReleaseGroupResult(firstGroup);
            accumulationPending_ = true;
        }
    }

    template <class TileParams>
    __aicore__ inline void AddBiasAndCopyOut(const TileParams& tile)
    {
        WaitPendingAccumulation();
        WaitPreviousStore();
        if (hasBias_) {
            CopyInBias(tile);
        }
        AddBiasCastAndCopyOut(tile);
    }

    __aicore__ inline void End()
    {
        WaitPendingAccumulation();
        WaitPreviousStore();
        for (uint8_t slot = 0U; slot < GroupResultParams::UB_RING_DEPTH; ++slot) {
            pipe_->ReleaseEventID<AscendC::HardEvent::MTE2_V>(inputReadyEvent_[slot]);
            pipe_->ReleaseEventID<AscendC::HardEvent::V_MTE2>(slotReadDoneEvent_[slot]);
        }
    }

private:
    __aicore__ inline uint8_t GetResultSlot(uint64_t group) const
    {
        const uint8_t slots = pairReduction_ ? RESULT_SLOTS : GroupResultParams::UB_RING_DEPTH;
        return static_cast<uint8_t>(group % slots);
    }

    __aicore__ inline void WaitGroupResult(uint64_t group)
    {
        const uint8_t slot = GroupResultParams::GetCreditSlot(group, pairReduction_);
        {
            AscendC::TQueSync<PIPE_FIX, PIPE_V> ready;
            ready.WaitFlag(static_cast<uint16_t>(GroupResultParams::CUBE2VEC_FLAG + slot));
        }
    }

    __aicore__ inline void ReleaseGroupResult(uint64_t group)
    {
        const uint8_t slot = GroupResultParams::GetCreditSlot(group, pairReduction_);
        AscendC::TQueSync<PIPE_V, PIPE_FIX> credit;
        credit.SetFlag(static_cast<uint16_t>(GroupResultParams::VEC2CUBE_FLAG + slot));
    }

    __aicore__ inline void WaitBiasBufferAvailable()
    {
        // Wait for Vector before reusing the FP16 bias buffer.
        const auto biasReadDone = pipe_->FetchEventID<AscendC::HardEvent::V_MTE2>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(biasReadDone);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(biasReadDone);
    }

    __aicore__ inline void WaitBiasReady()
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_[0]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_[0]);
    }

    // Copies the scale rows of the groups starting at firstGroup into scaleU_; consecutive
    // groups occupy consecutive GM rows, so one padded DMA covers a reduction pair. The
    // drain is pair-granular: a bank copy waits only on the previous pair that read the
    // same bank rows (slotReadDoneEvent_[bank]) - the other bank's in-flight read never
    // blocks this copy.
    // hasSecond gates the row count: an odd group count leaves a single-group final pair,
    // and copying two rows there would DMA one row past the end of the scale tensor
    // (review RED-2: K=770/G=384 reads the non-existent row 3). The tail pair copies
    // one row only.
    template <class TileParams>
    __aicore__ inline void CopyGroupScales(uint64_t firstGroup, bool hasSecond, uint32_t bank, const TileParams& tile)
    {
        const auto& mm = *params_;
        const uint32_t rows = (pairReduction_ && hasSecond) ? 2U : 1U;
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(slotReadDoneEvent_[bank]);
        const uint64_t gmOffset = (tile.batchB * params_->groupCount + firstGroup) * mm.n + tile.nOffset;
        constexpr uint64_t floatPerBlock = DATA_BLOCK_BYTES / sizeof(float);
        const uint64_t paddedN = Cmct::Gemm::Align(tile.actualN, floatPerBlock);
        AscendC::DataCopyExtParams params{};
        params.blockCount = static_cast<uint16_t>(rows);
        params.blockLen = static_cast<uint32_t>(tile.actualN * sizeof(float));
        if (rows > 1U) {
            params.srcStride = static_cast<uint32_t>((mm.n - tile.actualN) * sizeof(float));
            params.dstStride = static_cast<uint32_t>((scaleRowStride_ - paddedN) * sizeof(float) / DATA_BLOCK_BYTES);
        }
        AscendC::DataCopyPadExtParams<float> padParams{true, 0, static_cast<uint8_t>(paddedN - tile.actualN), 0UL};
        AscendC::DataCopyPad(scaleU_[bank * GroupResultParams::GROUPS_PER_BATCH * scaleRowStride_],
                             scaleGlobal_[gmOffset], params, padParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_[1]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(inputReadyEvent_[1]);
    }

    // Register-fused UbDequant pass: one UB traversal per group pair. Column blocks load
    // their FP32 scale rows once (outer loop) and every M row reuses them (inner loop);
    // all accesses use Reg::DataCopy (32-byte alignment). The two ordered FP32 adds below
    // are deliberate: acc + (a + b) differs from (acc + a) + b in FP32 accumulation.
    template <bool isFirstPair, bool hasSecond>
    static __simd_vf__ inline void DequantGroupsVf(__ubuf__ float* dst, __ubuf__ int32_t* first,
                                                   __ubuf__ int32_t* second, __ubuf__ float* scaleFirst,
                                                   __ubuf__ float* scaleSecond, uint32_t rows, uint32_t cols,
                                                   uint32_t rowStride, uint32_t lanes)
    {
        static constexpr AscendC::Reg::CastTrait intToFloat = {
            AscendC::Reg::RegLayout::UNKNOWN, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_RINT};
        AscendC::Reg::RegTensor<int32_t> input;
        AscendC::Reg::RegTensor<float> converted;
        AscendC::Reg::RegTensor<float> acc;
        AscendC::Reg::RegTensor<float> firstScale;
        AscendC::Reg::RegTensor<float> secondScale;
        for (uint32_t col = 0; col < cols; col += lanes) {
            // UpdateMask binds a mutable lvalue; keep width non-const like the other VF call sites.
            uint32_t width = cols - col < lanes ? cols - col : lanes;
            auto mask = AscendC::Reg::UpdateMask<float>(width);
            AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(firstScale, scaleFirst + col);
            if constexpr (hasSecond) {
                AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(secondScale, scaleSecond + col);
            }
            for (uint32_t row = 0; row < rows; ++row) {
                const uint32_t offset = row * rowStride + col;
                AscendC::Reg::DataCopy<int32_t, AscendC::Reg::LoadDist::DIST_NORM>(input, first + offset);
                AscendC::Reg::Cast<float, int32_t, intToFloat>(converted, input, mask);
                if constexpr (isFirstPair) {
                    // Initialize from group zero of the tile, not +0: preserve signed zero.
                    AscendC::Reg::Mul(acc, converted, firstScale, mask);
                } else {
                    AscendC::Reg::Mul(converted, converted, firstScale, mask);
                    AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(acc, dst + offset);
                    AscendC::Reg::Add(acc, acc, converted, mask);
                }
                if constexpr (hasSecond) {
                    AscendC::Reg::DataCopy<int32_t, AscendC::Reg::LoadDist::DIST_NORM>(input, second + offset);
                    AscendC::Reg::Cast<float, int32_t, intToFloat>(converted, input, mask);
                    AscendC::Reg::Mul(converted, converted, secondScale, mask);
                    // Two ordered FP32 adds, never acc + (first + second).
                    AscendC::Reg::Add(acc, acc, converted, mask);
                }
                AscendC::Reg::DataCopy<float, AscendC::Reg::StoreDist::DIST_NORM_B32>(dst + offset, acc, mask);
            }
        }
    }

    template <bool isFirstPair, bool hasSecond>
    __aicore__ inline void DequantGroups(__ubuf__ float* dst, __ubuf__ int32_t* first, __ubuf__ int32_t* second,
                                         __ubuf__ float* scaleFirst, __ubuf__ float* scaleSecond, uint32_t actualM,
                                         uint32_t actualN, uint32_t ubRowStride, uint32_t lanes)
    {
        AscendC::VF_CALL<DequantGroupsVf<isFirstPair, hasSecond>>(dst, first, second, scaleFirst, scaleSecond, actualM,
                                                                  actualN, ubRowStride, lanes);
    }

    template <bool isFirstPair, bool hasSecond>
    static __simd_vf__ inline void AccumulateGroupsVf(__ubuf__ float* dst, __ubuf__ half* first, __ubuf__ half* second,
                                                      uint32_t count, uint16_t repeats, uint32_t lanes)
    {
        static constexpr AscendC::Reg::CastTrait halfToFloat = {
            AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
            AscendC::RoundMode::UNKNOWN};
        AscendC::Reg::RegTensor<half> input;
        AscendC::Reg::RegTensor<float> converted;
        AscendC::Reg::RegTensor<float> acc;
        for (uint16_t i = 0; i < repeats; ++i) {
            auto mask = AscendC::Reg::UpdateMask<float>(count);
            const uint32_t offset = static_cast<uint32_t>(i) * lanes;
            AscendC::Reg::LoadAlign<half, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(input, first + offset);
            if constexpr (isFirstPair) {
                // Initialize from group zero, not +0: preserve signed zero.
                AscendC::Reg::Cast<float, half, halfToFloat>(acc, input, mask);
            } else {
                AscendC::Reg::Cast<float, half, halfToFloat>(converted, input, mask);
                AscendC::Reg::LoadAlign(acc, dst + offset);
                AscendC::Reg::Add(acc, acc, converted, mask);
            }
            if constexpr (hasSecond) {
                AscendC::Reg::LoadAlign<half, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(input, second + offset);
                AscendC::Reg::Cast<float, half, halfToFloat>(converted, input, mask);
                // Two ordered FP32 adds, never acc + (first + second).
                AscendC::Reg::Add(acc, acc, converted, mask);
            }
            AscendC::Reg::StoreAlign(dst + offset, acc, mask);
        }
    }

    template <bool isFirstPair, bool hasSecond>
    __aicore__ inline void AccumulateGroups(uint8_t firstSlot, uint32_t count)
    {
        const uint32_t lanes = AscendC::GetVecLen() / sizeof(float);
        const uint16_t repeats = static_cast<uint16_t>(
            Cmct::Gemm::CeilDiv(static_cast<uint64_t>(count), static_cast<uint64_t>(lanes)));
        auto dst = reinterpret_cast<__ubuf__ float*>(accumulation_.GetPhyAddr());
        auto first = reinterpret_cast<__ubuf__ half*>(groupResult_[firstSlot].GetPhyAddr());
        auto second = reinterpret_cast<__ubuf__ half*>(groupResult_[firstSlot + 1U].GetPhyAddr());
        // The final full-register read stays inside baseM*baseN capacity;
        // only actualM*aligned(actualN) elements are written under the mask.
        AscendC::VF_CALL<AccumulateGroupsVf<isFirstPair, hasSecond>>(dst, first, second, count, repeats, lanes);
    }

    __aicore__ inline void InitEvents()
    {
        for (uint8_t slot = 0U; slot < GroupResultParams::UB_RING_DEPTH; ++slot) {
            inputReadyEvent_[slot] = pipe_->AllocEventID<AscendC::HardEvent::MTE2_V>();
            slotReadDoneEvent_[slot] = pipe_->AllocEventID<AscendC::HardEvent::V_MTE2>();
        }
        outputReadyEvent_ = pipe_->FetchEventID<AscendC::HardEvent::V_MTE3>();
        outputReleasedEvent_ = pipe_->FetchEventID<AscendC::HardEvent::MTE3_V>();
    }

    __aicore__ inline void InitGlobalTensor(const Params& params)
    {
        yGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(params.outGmAddr));
        hasBias_ = params.biasGmAddr != nullptr;
        biasIsFp32_ = params.biasIsFp32;
        if (hasBias_) {
            if (biasIsFp32_) {
                biasGlobalF32_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.biasGmAddr));
            } else {
                biasGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(params.biasGmAddr));
            }
        }
        if (hasRequant_) {
            // Per-tensor scalar: read once at Init, reused as an immediate in every tile.
            yScaleGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.yScaleGmAddr));
            yScaleVal_ = yScaleGlobal_.GetValue(0);
            yInt8Global_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(params.outGmAddr));
        }
        if constexpr (UbDequant) {
            scaleGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.scaleGmAddr));
        }
    }

    __aicore__ inline void InitUbBuffer()
    {
        const auto& mm = *params_;
        const uint64_t halfBytes = ringSlotElements_ * sizeof(half);
        const uint64_t floatBytes = ringSlotElements_ * sizeof(float);
        if constexpr (UbDequant) {
            // Two INT32 group slots + FP32 accumulator + FP16 output: the same 14 B/elem
            // UB budget as the FIXPIPE route; no cast temporary is needed.
            const uint64_t resultBytes = ringSlotElements_ * sizeof(ResultDType);
            const uint64_t groupBytes = resultBytes * GroupResultParams::UB_RING_DEPTH;
            for (uint8_t slot = 0; slot < GroupResultParams::UB_RING_DEPTH; ++slot) {
                groupResult_[slot] = AscendC::LocalTensor<ResultDType>(AscendC::TPosition::VECCALC, slot * resultBytes,
                                                                       ringSlotElements_);
            }
            accumulation_ = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, groupBytes, ringSlotElements_);
            uint64_t outputOffset = groupBytes + floatBytes;
            output_ = AscendC::LocalTensor<half>(AscendC::TPosition::VECCALC, outputOffset, ringSlotElements_);
            uint64_t tailOffset = outputOffset + halfBytes;
            if (hasBias_) {
                biasU_ = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, tailOffset, mm.baseN);
                biasHalf_ = AscendC::LocalTensor<half>(AscendC::TPosition::VECCALC,
                                                       tailOffset + static_cast<uint64_t>(mm.baseN) * sizeof(float),
                                                       mm.baseN);
                tailOffset += static_cast<uint64_t>(mm.baseN) * (sizeof(float) + sizeof(half));
            }
            if (hasRequant_) {
                // INT8 rows are staged with a 32B-aligned row stride: DataCopyPad advances
                // the source block address by Align(blockLen, 32B). FP16 satisfies that
                // implicitly, a 1-byte element does not (Align(N,32) != Align(N,16)).
                // The whole 2-byte output slot is available for the staging (2*E bytes
                // >= baseM*Align(baseN,32)); RequantCastPackRows writes it directly.
                outputInt8_ = AscendC::LocalTensor<int8_t>(
                    AscendC::TPosition::VECCALC, outputOffset,
                    static_cast<uint64_t>(mm.baseM) * Cmct::Gemm::Align(mm.baseN, DATA_BLOCK_BYTES));
            }
            // Each scale row is padded to a full register lane block so full-lane loads of
            // the tail column block stay inside the staged buffer.
            scaleRowStride_ = static_cast<uint32_t>(Cmct::Gemm::Align(mm.baseN, AscendC::GetVecLen() / sizeof(float)));
            scaleU_ = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, tailOffset,
                                                  X2_SCALE_UB_ROWS * scaleRowStride_);
        } else {
            const uint8_t resultSlots = pairReduction_ ? GroupResultParams::PAIR_RESULT_SLOTS :
                                                         GroupResultParams::UB_RING_DEPTH;
            const uint64_t groupBytes = halfBytes * resultSlots;
            for (uint8_t slot = 0; slot < resultSlots; ++slot) {
                groupResult_[slot] = AscendC::LocalTensor<half>(AscendC::TPosition::VECCALC, slot * halfBytes,
                                                                ringSlotElements_);
            }
            // Both modes use 14 bytes per tile element, plus optional FP32/FP16 bias buffers.
            accumulation_ = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, groupBytes, ringSlotElements_);
            uint64_t outputOffset = groupBytes + floatBytes;
            if (!pairReduction_) {
                castTmp_ = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, outputOffset, ringSlotElements_);
                outputOffset += floatBytes;
            }
            output_ = AscendC::LocalTensor<half>(AscendC::TPosition::VECCALC, outputOffset, ringSlotElements_);
            if (hasBias_) {
                biasU_ = AscendC::LocalTensor<float>(AscendC::TPosition::VECCALC, outputOffset + halfBytes, mm.baseN);
                biasHalf_ = AscendC::LocalTensor<half>(
                    AscendC::TPosition::VECCALC,
                    outputOffset + halfBytes + static_cast<uint64_t>(mm.baseN) * sizeof(float), mm.baseN);
            }
            if (hasRequant_) {
                // No direct FP32->INT8 Cast exists on this target, so requant runs as
                // FP32->FP16 (CAST_RINT) then FP16->INT8 (CAST_RINT, saturating) inside
                // RequantCastPackRows. INT8 staging uses the same 32B-aligned rows as the
                // UbDequant branch above.
                outputInt8_ = AscendC::LocalTensor<int8_t>(
                    AscendC::TPosition::VECCALC, outputOffset,
                    static_cast<uint64_t>(mm.baseM) * Cmct::Gemm::Align(mm.baseN, DATA_BLOCK_BYTES));
            }
        }
    }

    __aicore__ inline void WaitPendingAccumulation()
    {
        if (accumulationPending_) {
            AscendC::PipeBarrier<PIPE_V>();
            accumulationPending_ = false;
        }
    }

    __aicore__ inline static uint32_t GetUbRowStride(uint32_t actualN)
    {
        constexpr uint32_t halfPerBlock = 32U / sizeof(half);
        return static_cast<uint32_t>(Cmct::Gemm::Align(actualN, halfPerBlock));
    }

    template <class TileParams>
    __aicore__ inline void CopyInBias(const TileParams& tile)
    {
        WaitBiasBufferAvailable();
        const uint64_t gmOffset = tile.nOffset;
        if (biasIsFp32_) {
            // FP32 bias: GM -> UB straight into the FP32 buffer - no FP16 staging, no cast
            // (the whole point of the FP32 dataflow; the register tails are unchanged).
            // No PipeBarrier here: unlike the FP16 branch there is no Vector cast to drain,
            // WaitBiasReady already orders the MTE2 landing before the Vector reads.
            AscendC::DataCopyExtParams paramsFp32{1, static_cast<uint32_t>(tile.actualN * sizeof(float)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<float> padParamsFp32;
            AscendC::DataCopyPad(biasU_, biasGlobalF32_[gmOffset], paramsFp32, padParamsFp32);
            WaitBiasReady();
            return;
        }
        AscendC::DataCopyExtParams params{1, static_cast<uint32_t>(tile.actualN * sizeof(half)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<half> padParams;
        AscendC::DataCopyPad(biasHalf_, biasGlobal_[gmOffset], params, padParams);
        WaitBiasReady();
        // Bias is in the output domain, with no group scale.
        AscendC::Cast(biasU_, biasHalf_, AscendC::RoundMode::CAST_NONE, tile.actualN);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void AddBias(const AscendC::LocalTensor<float>& accumulation, uint32_t actualM, uint32_t actualN)
    {
        constexpr uint32_t elemsPerRepeat = 256U / sizeof(float);
        const uint8_t rowStride = static_cast<uint8_t>(GetUbRowStride(actualN) * sizeof(float) / 32U);
        // Split Vector repeats because a tile can have 256 rows but the repeat field is uint8.
        constexpr uint32_t maxRepeat = 255U;
        const uint32_t ubRowStride = GetUbRowStride(actualN);
        for (uint32_t row = 0; row < actualM; row += maxRepeat) {
            const uint8_t repeats = static_cast<uint8_t>(Cmct::Gemm::Min<uint64_t>(actualM - row, maxRepeat));
            const uint64_t rowOffset = static_cast<uint64_t>(row) * ubRowStride;
            for (uint32_t col = 0; col < actualN; col += elemsPerRepeat) {
                const uint32_t width = static_cast<uint32_t>(Cmct::Gemm::Min<uint64_t>(actualN - col, elemsPerRepeat));
                AscendC::Add<float>(accumulation[rowOffset + col], accumulation[rowOffset + col], biasU_[col],
                                    static_cast<uint64_t>(width), repeats,
                                    AscendC::BinaryRepeatParams(1, 1, 1, rowStride, rowStride, 0));
            }
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    // Fused register tail for the whole requant epilogue: one FP32 read and one INT8 write
    // per element carry the full chain load(acc) -> [bias add, broadcast column block] ->
    // [relu] -> Muls(y_scale) -> rint(FP16) -> rint+sat(INT8) -> PACK4_B32. Replaces the
    // standalone AddBias sweep (a full FP32 read-modify-write of the accumulator) plus
    // staging. HasBias/HasRelu are compile-time parameters.
    template <bool HasBias, bool HasRelu>
    __aicore__ inline void RequantCastPackRows(uint32_t rows, uint32_t cols, uint32_t srcRowStride,
                                               uint32_t dstRowStride, float yScale) const
    {
        constexpr uint32_t lanes = AscendC::VECTOR_REG_WIDTH / sizeof(float);
        // Saturation must stay on for the half->int8 step: this is the sat_int8 semantic
        // (the unified-API half->int8 Cast saturates by trait). Do NOT copy NO_SAT from
        // other register-tail call sites - their contracts differ.
        static constexpr AscendC::Reg::CastTrait floatToHalf = {
            AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT, AscendC::Reg::MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_RINT};
        static constexpr AscendC::Reg::CastTrait halfToInt8 = {
            AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::SAT, AscendC::Reg::MaskMergeMode::ZEROING,
            AscendC::RoundMode::CAST_RINT};
        auto src = reinterpret_cast<__ubuf__ float*>(accumulation_.GetPhyAddr());
        auto dst = reinterpret_cast<__ubuf__ int8_t*>(outputInt8_.GetPhyAddr());
        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<float> accReg;
            AscendC::Reg::RegTensor<half> halfReg;
            AscendC::Reg::RegTensor<int8_t> int8Reg;
            AscendC::Reg::RegTensor<float> zeroReg;
            AscendC::Reg::MaskReg mask;
            if constexpr (HasRelu) {
                AscendC::Reg::Duplicate(zeroReg, 0);
            }
            // The vector-scope compiler requires uint16_t induction variables; column
            // offsets/widths stay uint32_t so they never become induction state.
            // Column-block-outer / row-inner: the mask and the bias column block are
            // computed/loaded once per column block and reused across all rows.
            const uint16_t rowLimit = static_cast<uint16_t>(rows);
            const uint16_t colLimit = static_cast<uint16_t>(cols);
            if constexpr (HasBias) {
                AscendC::Reg::RegTensor<float> biasReg;
                auto bias = reinterpret_cast<__ubuf__ float*>(biasU_.GetPhyAddr());
                for (uint16_t col = 0; col < colLimit; col += lanes) {
                    // UpdateMask binds a mutable lvalue - keep width non-const (same pitfall
                    // documented at the DequantGroupsVf call sites).
                    uint32_t width = static_cast<uint32_t>(colLimit) - col < lanes ?
                                         static_cast<uint32_t>(colLimit) - col :
                                         lanes;
                    mask = AscendC::Reg::UpdateMask<float>(width);
                    const uint64_t colOffset = col;
                    AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(biasReg, bias + colOffset);
                    for (uint16_t row = 0; row < rowLimit; ++row) {
                        const uint64_t srcOffset = static_cast<uint64_t>(row) * srcRowStride;
                        const uint64_t dstOffset = static_cast<uint64_t>(row) * dstRowStride;
                        AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(accReg,
                                                                                         src + srcOffset + colOffset);
                        // Bias first (baseline order bias -> relu -> requant); the column
                        // block load above is broadcast across the rows of this tile.
                        AscendC::Reg::Add(accReg, accReg, biasReg, mask);
                        if constexpr (HasRelu) {
                            AscendC::Reg::Max(accReg, accReg, zeroReg, mask);
                        }
                        AscendC::Reg::Muls(accReg, accReg, yScale, mask);
                        AscendC::Reg::Cast<half, float, floatToHalf>(halfReg, accReg, mask);
                        AscendC::Reg::Cast<int8_t, half, halfToInt8>(int8Reg, halfReg, mask);
                        AscendC::Reg::DataCopy<int8_t, AscendC::Reg::StoreDist::DIST_PACK4_B32>(
                            dst + dstOffset + colOffset, int8Reg, mask);
                    }
                }
            } else {
                for (uint16_t col = 0; col < colLimit; col += lanes) {
                    uint32_t width = static_cast<uint32_t>(colLimit) - col < lanes ?
                                         static_cast<uint32_t>(colLimit) - col :
                                         lanes;
                    mask = AscendC::Reg::UpdateMask<float>(width);
                    const uint64_t colOffset = col;
                    for (uint16_t row = 0; row < rowLimit; ++row) {
                        const uint64_t srcOffset = static_cast<uint64_t>(row) * srcRowStride;
                        const uint64_t dstOffset = static_cast<uint64_t>(row) * dstRowStride;
                        AscendC::Reg::DataCopy<float, AscendC::Reg::LoadDist::DIST_NORM>(accReg,
                                                                                         src + srcOffset + colOffset);
                        if constexpr (HasRelu) {
                            AscendC::Reg::Max(accReg, accReg, zeroReg, mask);
                        }
                        AscendC::Reg::Muls(accReg, accReg, yScale, mask);
                        AscendC::Reg::Cast<half, float, floatToHalf>(halfReg, accReg, mask);
                        AscendC::Reg::Cast<int8_t, half, halfToInt8>(int8Reg, halfReg, mask);
                        AscendC::Reg::DataCopy<int8_t, AscendC::Reg::StoreDist::DIST_PACK4_B32>(
                            dst + dstOffset + colOffset, int8Reg, mask);
                    }
                }
            }
        }
    }

    template <class TileParams>
    __aicore__ inline void AddBiasCastAndCopyOut(const TileParams& tile)
    {
        const auto& mm = *params_;
        const uint64_t yBase = tile.batchC * static_cast<uint64_t>(mm.m) * mm.n + tile.mOffset * mm.n + tile.nOffset;

        // The standalone AddBias sweep only serves the plain FP16 baseline (no relu, no
        // requant): every fused form runs its whole tail in one register pass below, and
        // skipping the sweep there is also a correctness requirement of the fused order -
        // relu(acc) + bias != relu(acc + bias).
        if (hasBias_ && !hasRelu_ && !hasRequant_) {
            AddBias(accumulation_, tile.actualM, tile.actualN);
        }
        const uint32_t count = tile.actualM * GetUbRowStride(tile.actualN);
        if (hasRequant_) {
            // Per-tensor requant: y = sat_int8(rint(rint(relu(acc + bias) * y_scale))). The
            // whole chain runs in one register pass; INT8 rows are staged with a 32B-aligned
            // row stride (see InitUbBuffer).
            const uint32_t ubRowStride = GetUbRowStride(tile.actualN);
            const uint32_t rowStride8 = static_cast<uint32_t>(Cmct::Gemm::Align(tile.actualN, DATA_BLOCK_BYTES));
            if (hasBias_) {
                if (hasRelu_) {
                    RequantCastPackRows<true, true>(tile.actualM, tile.actualN, ubRowStride, rowStride8, yScaleVal_);
                } else {
                    RequantCastPackRows<true, false>(tile.actualM, tile.actualN, ubRowStride, rowStride8, yScaleVal_);
                }
            } else {
                if (hasRelu_) {
                    RequantCastPackRows<false, true>(tile.actualM, tile.actualN, ubRowStride, rowStride8, yScaleVal_);
                } else {
                    RequantCastPackRows<false, false>(tile.actualM, tile.actualN, ubRowStride, rowStride8, yScaleVal_);
                }
            }
            // A separate output buffer lets the next tile reuse group slots during MTE3.
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outputReadyEvent_);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outputReadyEvent_);
            AscendC::DataCopyExtParams params8{static_cast<uint16_t>(tile.actualM),
                                               static_cast<uint32_t>(tile.actualN * sizeof(int8_t)), 0,
                                               static_cast<uint32_t>((mm.n - tile.actualN) * sizeof(int8_t)), 0};
            AscendC::DataCopyPad(yInt8Global_[yBase], outputInt8_, params8);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(outputReleasedEvent_);
            outputInFlight_ = true;
            return;
        }
        // FP16 output. Relu-only forms (with or without bias) run their whole tail in one
        // register pass (RegHalfCastTail). The plain baseline keeps its unified-API
        // AddBias + Cast sequence untouched.
        if (hasRelu_) {
            const uint32_t ubRowStride = GetUbRowStride(tile.actualN);
            if (hasBias_) {
                RegHalfCastTail<true, true>(tile.actualM, tile.actualN, ubRowStride);
            } else {
                RegHalfCastTail<false, true>(tile.actualM, tile.actualN, ubRowStride);
            }
        } else {
            AscendC::LocalTensor<half> output = output_;
            AscendC::Cast(output, accumulation_, AscendC::RoundMode::CAST_RINT, count);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(outputReadyEvent_);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(outputReadyEvent_);
        AscendC::DataCopyExtParams params{static_cast<uint16_t>(tile.actualM),
                                          static_cast<uint32_t>(tile.actualN * sizeof(half)), 0,
                                          static_cast<uint32_t>((mm.n - tile.actualN) * sizeof(half)), 0};
        AscendC::DataCopyPad(yGlobal_[yBase], output_, params);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(outputReleasedEvent_);
        outputInFlight_ = true;
    }

    __aicore__ inline void WaitPreviousStore()
    {
        if (outputInFlight_) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(outputReleasedEvent_);
            outputInFlight_ = false;
        }
    }

private:
    // GM->UB MTE2 granularity, in bytes; padded scale rows keep 32-byte alignment.
    static constexpr uint64_t DATA_BLOCK_BYTES = 32UL;
    // Two staged rows cover one pair-reduction batch (groups g and g+1).
    // Two banks of two staged rows each: one bank per pair-reduction pair, rotated so a copy
    // only drains the pair two batches back, never the in-flight one.
    static constexpr uint32_t X2_SCALE_UB_ROWS = 4U;

    const Params* params_{nullptr};
    AscendC::TPipe* pipe_{nullptr};
    AscendC::GlobalTensor<half> yGlobal_;
    AscendC::GlobalTensor<half> biasGlobal_;
    AscendC::GlobalTensor<float> biasGlobalF32_;
    AscendC::GlobalTensor<float> yScaleGlobal_;
    AscendC::GlobalTensor<int8_t> yInt8Global_;
    AscendC::GlobalTensor<float> scaleGlobal_;
    AscendC::LocalTensor<ResultDType> groupResult_[GroupResultParams::PAIR_RESULT_SLOTS];
    AscendC::LocalTensor<half> output_;
    AscendC::LocalTensor<int8_t> outputInt8_;
    AscendC::LocalTensor<half> biasHalf_;
    AscendC::LocalTensor<float> accumulation_;
    AscendC::LocalTensor<float> castTmp_;
    AscendC::LocalTensor<float> biasU_;
    AscendC::LocalTensor<float> scaleU_;
    // FP32-scale route: staged scale row stride in elements, lane-block aligned.
    uint32_t scaleRowStride_{0};
    bool hasBias_{false};
    bool biasIsFp32_{false};
    bool pairReduction_{false};
    bool hasRelu_{false};
    bool hasRequant_{false};
    bool outputInFlight_{false};
    bool accumulationPending_{false};
    float yScaleVal_{0.0f};
    uint64_t ringSlotElements_{0};
    AscendC::TEventID inputReadyEvent_[GroupResultParams::UB_RING_DEPTH]{};
    AscendC::TEventID slotReadDoneEvent_[GroupResultParams::UB_RING_DEPTH]{};
    AscendC::TEventID outputReadyEvent_{};
    AscendC::TEventID outputReleasedEvent_{};
};

} // namespace Block
} // namespace Gemm
} // namespace Cmct
