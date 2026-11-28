/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Included in the SIMD class. Two budgeted UB buffers carry exact encoded IDs
// and membership payloads. No top-k truncation or GM intermediate is used.
__aicore__ inline bool LoadMembershipInput()
{
    bool resident = rows_ > 0 && topK_ % Plan::kDmaWords == 0 && topK_ <= InputRows() * window_ / rows_;
    for (int32_t row = 0; row < rows_ && resident; ++row) {
        resident = cnt_.GetValue(row) >= topK_ - Plan::kDmaWords + 1;
    }
    if (resident) {
        // Nearly full count prefixes share the same physical row allocation.
        // Load its final DMA block too, while packing still consumes only
        // count entries. This also avoids fragmented reads for virtual tails.
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        CopyInput(rowData_, input_[(head_ * totalQ_ + qStart_) * topK_], uint32_t(rows_ * topK_));
        // This event stays outstanding while independent sort scratch is initialized.
        SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
    }

    return resident;
}

__aicore__ inline void InitMembershipOffsets(LocalTensor<uint32_t> scratch, int32_t allocated)
{
    const bool initialize = !vectorOffsetsReady_ ||
                            vectorScratchOffset_ != int64_t(allocated) * Plan::kResidentRecordWords;
    InitVectorOffsets(scratch, int64_t(allocated) * Plan::kResidentRecordWords);
    if (initialize) {
        auto shifts = scratch[kPackingVector * kVectorStride + Plan::kPairWords * kVectorLanes];
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        for (int32_t stage = kBasePrefixStages; stage < kExtendedPrefixStages; ++stage) {
            const int32_t distance = 1 << stage;
            auto table = shifts[(stage + kExtendedShiftBias) * kVectorLanes];
            ArithProgression(table.ReinterpretCast<int32_t>(), -distance * Plan::kWordBytes, Plan::kWordBytes,
                             kVectorLanes);
            PipeBarrier<PIPE_V>();
            Duplicate(table, uint32_t(kVectorLanes * Plan::kWordBytes),
                      uint32_t(distance < kVectorLanes ? distance : kVectorLanes));
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
    }
}

template <bool Exact = false>
__aicore__ inline void PackMembershipRows(LocalTensor<uint32_t> words, LocalTensor<uint32_t> scratch,
                                          const int32_t* starts, int32_t allocated, bool resident)
{
    for (int32_t row = 0; row < rows_; ++row) {
        const int64_t visible = nonCausal_ ? kvLen_ : kvLen_ - qLen_ + q0_ + row + 1;
        const int64_t upper = residual_ ? (visible > 0 ? visible / by_ : 0) : logicalBlocks_;
        const int64_t count = cnt_.GetValue(row);
        const int32_t limit = int32_t(count < 0 ? 0 : (count > topK_ ? topK_ : count));
        uint32_t previous = 0;
        if (upper > 0) {
            for (int32_t at = 0; at < limit; at += kVectorLanes) {
                const int32_t n = limit - at < kVectorLanes ? limit - at : kVectorLanes;
                const int32_t capacity = (n + Plan::kDmaWords - 1) / Plan::kDmaWords * Plan::kDmaWords;
                // Sort32 consumes separate key/member planes. Compact directly
                // into those planes instead of interleaving each input window
                // and immediately extracting the two planes again.
                auto ids = LoadVectorWindow((head_ * totalQ_ + qStart_ + row) * topK_ + at, n, -1,
                                            resident ? int32_t(row * topK_ + at) : -1);
                auto selected = scratch[kPackingVector * kVectorStride + Plan::kPairWords * kVectorLanes +
                                        kExtendedShiftTables * kVectorLanes]
                                    .ReinterpretCast<uint8_t>();
                if constexpr (Exact) {
                    auto encoded = scratch[kEncodedVector * kVectorStride].ReinterpretCast<int32_t>();
                    auto valid = selected[kVectorBitmapBytes];
                    const uint32_t compared = uint32_t((n + Plan::kCompareLanes - 1) / Plan::kCompareLanes *
                                                       Plan::kCompareLanes);
                    // Whole-group exact-key compaction deduplicates every row.
                    // Only validate here; an adjacent-key scan would be repeated work.
                    SetFlag<HardEvent::S_V>(EVENT_ID0);
                    WaitFlag<HardEvent::S_V>(EVENT_ID0);
                    Duplicate(encoded, int32_t(kVectorKey), compared);
                    PipeBarrier<PIPE_V>();
                    Sub(encoded, encoded, ids, uint32_t(n));
                    PipeBarrier<PIPE_V>();
                    CompareScalar(selected, encoded.ReinterpretCast<float>(),
                                  KeyFloat(kVectorKey - uint32_t(upper - 1)), CMPMODE::GE, compared);
                    CompareScalar(valid, encoded.ReinterpretCast<float>(), KeyFloat(kVectorKey), CMPMODE::LE, compared);
                    PipeBarrier<PIPE_V>();
                    And(selected.ReinterpretCast<uint16_t>(), selected.ReinterpretCast<uint16_t>(),
                        valid.ReinterpretCast<uint16_t>(), kVectorLanes / Plan::kBitsPerHalfword);
                    PipeBarrier<PIPE_V>();
                    // Order (block,row) exactly through positive normal FP32
                    // bit patterns; no lossy integer-to-float conversion.
                    Muls(encoded, encoded, int32_t(8), uint32_t(n));
                    PipeBarrier<PIPE_V>();
                    Adds(encoded, encoded, int32_t(uint32_t(kVectorKey - 8U * kVectorKey) - uint32_t(row)),
                         uint32_t(n));
                    PipeBarrier<PIPE_V>();
                } else {
                    FilterVectorWindow<true>(scratch, ids, n, previous, upper);
                }
                uint64_t extracted = 0;
                GatherMask(words[starts[row] + at], scratch[kEncodedVector * kVectorStride],
                           selected.ReinterpretCast<uint32_t>(), true, uint32_t(n),
                           GatherMaskParams{1, 1, Plan::kVectorRepeatBlocks, Plan::kVectorRepeatBlocks}, extracted);
                if constexpr (!Exact) {
                    Duplicate(words[allocated + starts[row] + at], 1U << uint32_t(row), uint32_t(capacity));
                }
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
            }
        }
        if (residual_ && visible > 0 && visible % by_ != 0) {
            words.SetValue(starts[row] + limit,
                           kVectorKey - uint32_t(visible / by_) * (Exact ? 8U : 1U) - (Exact ? uint32_t(row) : 0U));
            words.SetValue(allocated + starts[row] + limit, 1U << uint32_t(row));
        }
    }
}

__aicore__ inline void MergeMembershipSortTail(LocalTensor<float> dst, LocalTensor<float> src, int32_t allocated,
                                               int32_t complete, int32_t runs, int32_t run)
{
    const int32_t first = complete * Plan::kMergeFanIn, count = runs - first;
    uint16_t lens[Plan::kMergeFanIn] = {};
    for (int32_t i = 0; i < count; ++i) {
        lens[i] = uint16_t(allocated - (first + i) * run < run ? allocated - (first + i) * run : run);
    }
    const int32_t offset = first * run * Plan::kPairWords;
    if (count == 1) {
        // A pure V copy is bit-exact and requires no MTE->V fence.
        Adds(dst[offset].ReinterpretCast<int32_t>(), src[offset].ReinterpretCast<int32_t>(), int32_t(0),
             uint32_t(lens[0] * Plan::kPairWords));
    } else {
        auto a = src[offset], b = src[(first + 1) * run * Plan::kPairWords];
        auto c = src[(first + (count > Plan::kMergeThirdInput ? Plan::kMergeThirdInput : Plan::kMergeFirstInput)) *
                     run * Plan::kPairWords],
             d = src[(first + (count > Plan::kMergeFourthInput ? Plan::kMergeFourthInput : Plan::kMergeFirstInput)) *
                     run * Plan::kPairWords];
        MrgSort(dst[offset], MrgSortSrcList<float>(a, b, c, d),
                MrgSort4Info(lens, false, uint16_t((1U << count) - 1), 1));
    }
}

__aicore__ inline LocalTensor<float> MergeMembershipRuns(LocalTensor<float> src, LocalTensor<float> dst,
                                                         int32_t allocated)
{
    int32_t runs = allocated / Plan::kSort32Elements, run = Plan::kSort32Elements;
    while (runs > 1) {
        // Batch all complete four-way groups in one vector instruction.
        const int32_t complete = (runs - 1) / Plan::kMergeFanIn;
        if (complete) {
            uint16_t lens[Plan::kMergeFanIn] = {uint16_t(run), uint16_t(run), uint16_t(run), uint16_t(run)};
            MrgSort(dst,
                    MrgSortSrcList<float>(src, src[run * Plan::kPairWords],
                                          src[run * (Plan::kPairWords * Plan::kMergeThirdInput)],
                                          src[run * (Plan::kPairWords * Plan::kMergeFourthInput)]),
                    MrgSort4Info(lens, false, (1U << Plan::kMergeFanIn) - 1, uint8_t(complete)));
        }
        MergeMembershipSortTail(dst, src, allocated, complete, runs, run);
        PipeBarrier<PIPE_V>();
        auto swap = src;
        src = dst;
        dst = swap;
        runs = (runs + Plan::kMergeFanIn - 1) / Plan::kMergeFanIn;
        run *= Plan::kMergeFanIn;
    }

    return src;
}

__aicore__ inline void EmitMembershipRuns(LocalTensor<uint32_t> sorted, LocalTensor<uint32_t> scratch,
                                          int32_t allocated)
{
    uint32_t pendingKey = 0, pendingBits = 0;
    const int32_t outputChunk = tile_ < kVectorLanes ? tile_ : kVectorLanes;
    for (int32_t at = 0; at < allocated; at += outputChunk) {
        if (!ReduceVectorPart<true>(sorted[at * Plan::kPairWords],
                                    allocated - at < outputChunk ? allocated - at : outputChunk, scratch, pendingKey,
                                    pendingBits)) {
            break;
        }
    }
    if (pendingKey) {
        Emit(int32_t(kVectorKey - pendingKey), pendingBits);
    }
    if (buffered_) {
        Flush(buffered_);
    }
    FinishGroupCount();
}

// Seed one DMA block, then double the initialized prefix with vector adds.
// ArithProgression's scalar seed needs V->S when recycling a vector plane.
__aicore__ inline void ExactMembershipOffsets(LocalTensor<uint32_t> offsets, int32_t count, int32_t first)
{
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    for (int32_t i = 0; i < Plan::kDmaWords && i < count; ++i) {
        offsets.SetValue(i, uint32_t(first + i * Plan::kWordBytes));
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    for (int32_t filled = Plan::kDmaWords; filled < count; filled *= 2) {
        const int32_t n = count - filled < filled ? count - filled : filled;
        Adds(offsets[filled].ReinterpretCast<int32_t>(), offsets.ReinterpretCast<int32_t>(), filled * Plan::kWordBytes,
             uint32_t(n));
        PipeBarrier<PIPE_V>();
    }
}

// Reuse the four sort planes after sorting. Exact (block,row) compaction
// bounds each remaining block run by eight independently of duplicate count.
__aicore__ inline void EmitExactMembership(LocalTensor<uint32_t> pairs, LocalTensor<uint32_t> freeWords,
                                           LocalTensor<uint32_t> scratch, int32_t allocated)
{
    auto keys = freeWords;
    auto shifted = freeWords[allocated];
    auto offsets = pairs;
    auto members = pairs[allocated];
    auto selected = scratch.ReinterpretCast<uint8_t>();
    auto lookup = scratch[kVectorStride];
    const GatherMaskParams params{1, 1, Plan::kVectorRepeatBlocks, Plan::kVectorRepeatBlocks};
    uint64_t extracted = 0;
    GatherMask(keys, pairs, uint8_t(Plan::kGatherKeyPattern), true, uint32_t(allocated * Plan::kPairWords), params,
               extracted);
    PipeBarrier<PIPE_V>();
    ExactMembershipOffsets(offsets, allocated, -Plan::kWordBytes);
    PipeBarrier<PIPE_V>();
    Maxs(offsets.ReinterpretCast<int32_t>(), offsets.ReinterpretCast<int32_t>(), int32_t(0), allocated);
    PipeBarrier<PIPE_V>();
    Gather(shifted, keys, offsets, 0, uint32_t(allocated));
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    shifted.SetValue(0, uint32_t(0));
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    Compare(selected, keys.ReinterpretCast<int32_t>(), shifted.ReinterpretCast<int32_t>(), CMPMODE::EQ, allocated);
    PipeBarrier<PIPE_V>();
    Not(selected.ReinterpretCast<uint16_t>(), selected.ReinterpretCast<uint16_t>(), allocated / Plan::kBitsPerHalfword);
    PipeBarrier<PIPE_V>();
    GatherMask(members, keys, selected.ReinterpretCast<uint32_t>(), true, allocated, params, extracted);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    int32_t exact = int32_t(extracted);
    if (exact != 0 && members.GetValue(exact - 1) == 0) {
        --exact;
    }
    if (exact == 0) {
        FinishGroupCount();
        return;
    }
    for (int32_t row = 0; row < 8; ++row) {
        lookup.SetValue(row, 1U << uint32_t(row));
    }
    const uint32_t compared = uint32_t((exact + Plan::kCompareLanes - 1) / Plan::kCompareLanes * Plan::kCompareLanes);
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    Duplicate(keys, kVectorKey, uint32_t(exact));
    PipeBarrier<PIPE_V>();
    Sub(members.ReinterpretCast<int32_t>(), keys.ReinterpretCast<int32_t>(), members.ReinterpretCast<int32_t>(), exact);
    PipeBarrier<PIPE_V>();
    ShiftRight(keys, members, uint32_t(3), exact);
    PipeBarrier<PIPE_V>();
    Muls(offsets.ReinterpretCast<int32_t>(), keys.ReinterpretCast<int32_t>(), int32_t(8), exact);
    PipeBarrier<PIPE_V>();
    Sub(offsets.ReinterpretCast<int32_t>(), members.ReinterpretCast<int32_t>(), offsets.ReinterpretCast<int32_t>(),
        exact);
    PipeBarrier<PIPE_V>();
    Muls(offsets.ReinterpretCast<int32_t>(), offsets.ReinterpretCast<int32_t>(), Plan::kWordBytes, exact);
    PipeBarrier<PIPE_V>();
    Gather(members, lookup, offsets, 0, uint32_t(exact));
    PipeBarrier<PIPE_V>();
    // Native integer equality can reduce decoded block IDs directly. Only
    // the preceding hardware sort needs the positive-FP32 key encoding.
    for (int32_t distance = 1; distance < 8; distance <<= 1) {
        ExactMembershipOffsets(offsets, exact, -distance * Plan::kWordBytes);
        PipeBarrier<PIPE_V>();
        Maxs(offsets.ReinterpretCast<int32_t>(), offsets.ReinterpretCast<int32_t>(), int32_t(0), exact);
        PipeBarrier<PIPE_V>();
        Gather(shifted, keys, offsets, 0, uint32_t(exact));
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (int32_t i = 0; i < distance && i < exact; ++i) {
            shifted.SetValue(i, uint32_t(-1));
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        Compare(selected, keys.ReinterpretCast<int32_t>(), shifted.ReinterpretCast<int32_t>(), CMPMODE::EQ, compared);
        PipeBarrier<PIPE_V>();
        Gather(shifted, members, offsets, 0, uint32_t(exact));
        PipeBarrier<PIPE_V>();
        Duplicate(offsets, uint32_t(0), uint32_t(exact));
        PipeBarrier<PIPE_V>();
        Select(shifted.ReinterpretCast<float>(), selected, shifted.ReinterpretCast<float>(),
               offsets.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, uint32_t(exact));
        PipeBarrier<PIPE_V>();
        Add(members.ReinterpretCast<int32_t>(), members.ReinterpretCast<int32_t>(), shifted.ReinterpretCast<int32_t>(),
            exact);
        PipeBarrier<PIPE_V>();
    }
    ExactMembershipOffsets(offsets, exact, Plan::kWordBytes);
    PipeBarrier<PIPE_V>();
    Mins(offsets.ReinterpretCast<int32_t>(), offsets.ReinterpretCast<int32_t>(), (exact - 1) * Plan::kWordBytes, exact);
    PipeBarrier<PIPE_V>();
    Gather(shifted, keys, offsets, 0, uint32_t(exact));
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    shifted.SetValue(exact - 1, uint32_t(-1));
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    Compare(selected, keys.ReinterpretCast<int32_t>(), shifted.ReinterpretCast<int32_t>(), CMPMODE::EQ, compared);
    PipeBarrier<PIPE_V>();
    Not(selected.ReinterpretCast<uint16_t>(), selected.ReinterpretCast<uint16_t>(), compared / Plan::kBitsPerHalfword);
    PipeBarrier<PIPE_V>();
    GatherMask(offsets, keys, selected.ReinterpretCast<uint32_t>(), true, exact, params, extracted);
    uint64_t bitsCount = 0;
    GatherMask(shifted, members, selected.ReinterpretCast<uint32_t>(), true, exact, params, bitsCount);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    const int32_t rank = int32_t(extracted);
    if (rank > capacity_) {
        Trap();
        return;
    }
    // Whole-group compaction keeps the common writer's visibility clipping,
    // arbitrary blockY, unaligned output, and padding semantics unchanged.
    for (int32_t at = 0; at < rank;) {
        const int32_t n = rank - at < tile_ ? rank - at : tile_;
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        Adds(pairIdx_, offsets[at].ReinterpretCast<int32_t>(), int32_t(0), uint32_t(n));
        Adds(pairMask_.ReinterpretCast<int32_t>(), shifted[at].ReinterpretCast<int32_t>(), int32_t(0), uint32_t(n));
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        Flush(n);
        at += n;
    }
    FinishGroupCount();
}

template <bool Exact = false>
__aicore__ inline void MergeUnsortedBatchMode(int32_t stride)
{
    BeginGroupMerge();
    // Keep row destinations DMA aligned, but only align the complete group
    // to Sort32. A possible tail must not reserve 32 slots for every row.
    int32_t starts[Plan::kMaxGroupWidth];
    int32_t allocated = 0;
    for (int32_t row = 0; row < rows_; ++row) {
        starts[row] = allocated;
        const int64_t count = cnt_.GetValue(row);
        const int32_t limit = int32_t(count < 0 ? 0 : (count > topK_ ? topK_ : count));
        const int64_t visible = nonCausal_ ? kvLen_ : kvLen_ - qLen_ + q0_ + row + 1;
        const int32_t tail = residual_ && visible > 0 && visible % by_ != 0 ? 1 : 0;
        allocated += (limit + tail + Plan::kDmaWords - 1) / Plan::kDmaWords * Plan::kDmaWords;
    }
    constexpr int32_t alignment = Exact ? Plan::kCompareLanes : Plan::kSort32Elements;
    allocated = (allocated + alignment - 1) / alignment * alignment;
    if (allocated == 0) {
        FinishGroupCount();
        return;
    }
    const bool resident = LoadMembershipInput();
    auto words = algorithmBuf_.Get<uint32_t>();
    auto temporary = words[allocated * Plan::kPairWords];
    // Keep lookup tables at their reserved address as group counts change.
    // Only the sort planes use the tighter active record count.
    const int32_t reserved = int32_t(Width()) * stride;
    auto scratch = words[reserved * Plan::kResidentRecordWords];
    if constexpr (!Exact) {
        // Exact compaction builds offsets in the recycled sort planes; it
        // never uses the windowed reduction's persistent lookup tables.
        InitMembershipOffsets(scratch, reserved);
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    Duplicate(words, uint32_t(0), uint32_t(allocated * Plan::kPairWords));
    PipeBarrier<PIPE_V>();
    if (resident) {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
    }
    PackMembershipRows<Exact>(words, scratch, starts, allocated, resident);
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    Sort32(temporary.ReinterpretCast<float>(), words.ReinterpretCast<float>(), words[allocated],
           uint8_t(allocated / Plan::kSort32Elements));
    PipeBarrier<PIPE_V>();
    LocalTensor<float> sorted = MergeMembershipRuns(temporary.ReinterpretCast<float>(), words.ReinterpretCast<float>(),
                                                    allocated);
    if constexpr (Exact) {
        auto freeWords = sorted.GetPhyAddr() == words.GetPhyAddr() ? temporary : words;
        EmitExactMembership(sorted.ReinterpretCast<uint32_t>(), freeWords, scratch, allocated);
    } else {
        EmitMembershipRuns(sorted.ReinterpretCast<uint32_t>(), scratch, allocated);
    }
}

__aicore__ inline void MergeUnsortedBatch(int32_t stride)
{
    if (Width() == 8 && logicalBlocks_ <= kVectorMaxLogicalBlocks / 8 && topK_ >= 64 &&
        Width() * stride <= kVectorStride * Plan::kWordBytes * Plan::kBitsPerByte) {
        MergeUnsortedBatchMode<true>(stride);
    } else {
        MergeUnsortedBatchMode<false>(stride);
    }
}
