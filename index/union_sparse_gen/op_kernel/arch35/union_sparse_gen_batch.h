/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Included inside UnionSparseGen. The four sort planes are reused for compaction.
template <bool Causal>
__aicore__ inline uint32_t PrepareVectorBatch(LocalTensor<uint32_t> keys, LocalTensor<uint32_t> rowWords,
                                              LocalTensor<uint32_t> filteredWords, LocalTensor<uint32_t> encodedWords)
{
    auto state = extendedStateBuffer_.Get<int64_t>();
    const int64_t qStart = state.GetValue(offsetof(UnionSparseGenA5GroupState, qStart) / sizeof(int64_t));
    const int64_t head = state.GetValue(offsetof(UnionSparseGenA5GroupState, head) / sizeof(int64_t));
    const int64_t qLen = state.GetValue(offsetof(UnionSparseGenA5GroupState, qLen) / sizeof(int64_t));
    const int64_t kvLen = state.GetValue(offsetof(UnionSparseGenA5GroupState, kvLen) / sizeof(int64_t));
    const int64_t local = state.GetValue(offsetof(UnionSparseGenA5GroupState, local) / sizeof(int64_t));
    const int32_t rows = int32_t(state.GetValue(offsetof(UnionSparseGenA5GroupState, rows) / sizeof(int64_t)));
    const int32_t logical = int32_t(state.GetValue(offsetof(UnionSparseGenA5GroupState, logical) / sizeof(int64_t)));
    const int64_t y = tiling_->blockY;
    const bool residual = tiling_->residualBlockMode != 0;
    auto counts = state.ReinterpretCast<int32_t>()[offsetof(UnionSparseGenA5GroupState, counts) / Plan::kWordBytes];
    const int64_t maskOffset = plan_->radixCapacity * Plan::kRadixRecordBytes + plan_->radixTmpBytes;
    auto mask = extendedScratchBuffer_.Get<uint8_t>()[maskOffset];
    auto rowData = rowWords.ReinterpretCast<int32_t>();
    auto filtered = filteredWords.ReinterpretCast<int32_t>();
    auto encoded = encodedWords.ReinterpretCast<int32_t>();
    GlobalTensor<int32_t> input;
    input.SetGlobalBuffer(sparseIdx_);
    Duplicate(keys, Plan::kBatchInvalidKey, uint32_t(plan_->radixCapacity));
    PipeBarrier<PIPE_V>();
    uint32_t at = 0;
    for (int32_t row = 0; row < rows; ++row) {
        const uint32_t count = uint32_t(counts.GetValue(row));
        const int64_t visible = Causal ? kvLen - qLen + local + row + 1 : kvLen;
        const bool tail = residual && visible > 0 && visible % y != 0;
        const int64_t visibleBlocks = visible > 0 ? visible / y : 0;
        const int32_t upper = residual && visibleBlocks < logical ? int32_t(visibleBlocks) : logical;
        if (count != 0) {
            DataCopyPad(rowData, input[(head * tiling_->totalQ + qStart + row) * tiling_->topK],
                        DataCopyExtParams{1, count * Plan::kWordBytes, 0, 0, 0},
                        DataCopyPadExtParams<int32_t>{true, 0, 0, -1});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            CompareScalar(mask, rowData, 0, CMPMODE::GE, count);
            PipeBarrier<PIPE_V>();
            Select(filtered, mask, rowData, int32_t(Plan::kBatchInvalidKey), SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
            PipeBarrier<PIPE_V>();
            CompareScalar(mask, filtered, upper, CMPMODE::LT, count);
            PipeBarrier<PIPE_V>();
            Muls(encoded, filtered, Plan::kMinGroupWidth, count);
            PipeBarrier<PIPE_V>();
            Adds(encoded, encoded, row, count);
            PipeBarrier<PIPE_V>();
            Select(keys[at].ReinterpretCast<int32_t>(), mask, encoded, int32_t(Plan::kBatchInvalidKey),
                   SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        if (tail) {
            keys.SetValue(at + count, uint32_t(visible / y) * Plan::kMinGroupWidth + uint32_t(row));
        }
        at += (count + uint32_t(tail) + Plan::kDmaWords - 1) / Plan::kDmaWords * Plan::kDmaWords;
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
    }
    return at;
}

__aicore__ inline void BatchVectorToScalar()
{
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
}

__aicore__ inline void BatchScalarToVector()
{
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
}

__aicore__ inline void BatchPredecessorOffsets(LocalTensor<uint32_t> offsets, uint32_t count, uint32_t shift)
{
    auto values = offsets.ReinterpretCast<int32_t>();
    ArithProgression(values, -int32_t(shift * Plan::kWordBytes), Plan::kWordBytes, count);
    PipeBarrier<PIPE_V>();
    Maxs(values, values, 0, count);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void DecodeBatchMembership(LocalTensor<uint32_t> unique, LocalTensor<uint32_t> blocks, uint32_t count)
{
    auto* words = (__local_mem__ int32_t*)unique.GetPhyAddr();
    auto* ids = (__local_mem__ int32_t*)blocks.GetPhyAddr();
    constexpr uint32_t lanes = AscendC::VECTOR_REG_WIDTH / sizeof(uint32_t);
    uint32_t remaining = count;
    const uint16_t repeats = uint16_t((count + lanes - 1) / lanes);
    // Decode in registers instead of rebuilding a scalar lane lookup table
    // and round-tripping each arithmetic step through the UB planes.
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<int32_t> indices, code, block, lane, member, constant;
        MicroAPI::MaskReg active;
        MicroAPI::Arange(indices, int32_t(0));
        for (uint16_t repeat = 0; repeat < repeats; ++repeat) {
            active = MicroAPI::UpdateMask<int32_t>(remaining);
            MicroAPI::DataCopyGather(code, words, (MicroAPI::RegTensor<uint32_t>&)indices, active);
            MicroAPI::Duplicate(constant, int32_t(3), active);
            MicroAPI::ShiftRight(block, code, constant, active);
            MicroAPI::Duplicate(constant, int32_t(Plan::kMinGroupWidth - 1), active);
            MicroAPI::And(lane, code, constant, active);
            MicroAPI::Duplicate(member, int32_t(1), active);
            MicroAPI::ShiftLeft(member, member, lane, active);
            MicroAPI::DataCopy(ids + repeat * lanes, block, active);
            MicroAPI::DataCopy(words + repeat * lanes, member, active);
            MicroAPI::Adds(indices, indices, int32_t(lanes), active);
        }
    }
}

__aicore__ inline uint32_t CompactBatchMembership(LocalTensor<uint32_t> unique, LocalTensor<uint32_t> blocks,
                                                  LocalTensor<uint32_t> offsets, LocalTensor<uint32_t> other,
                                                  uint32_t n)
{
    const int64_t maskOffset = plan_->radixCapacity * Plan::kRadixRecordBytes + plan_->radixTmpBytes;
    auto mask = extendedScratchBuffer_.Get<uint8_t>()[maskOffset];
    const GatherMaskParams params{1, 1, 8, 8};
    // Deduplicate the exact (block, query) key first. Repeated indices within
    // one row must contribute a bit once, not increase its numeric weight.
    BatchPredecessorOffsets(offsets, n, 1);
    Gather(unique, blocks, offsets, 0U, n);
    BatchVectorToScalar();
    unique.SetValue(0, Plan::kInvalidSortKey);
    BatchScalarToVector();
    Compare(mask, blocks.ReinterpretCast<int32_t>(), unique.ReinterpretCast<int32_t>(), CMPMODE::NE, n);
    PipeBarrier<PIPE_V>();
    uint64_t kept = 0;
    GatherMask(unique, blocks, mask.ReinterpretCast<uint32_t>(), true, n, params, kept);
    BatchVectorToScalar();
    uint32_t count = uint32_t(kept);
    if (count > 0 && unique.GetValue(count - 1) == Plan::kBatchInvalidKey) {
        --count;
    }
    if (count == 0) {
        return 0;
    }
    BatchScalarToVector();
    DecodeBatchMembership(unique, blocks, count);
    PipeBarrier<PIPE_V>();
    // At most eight distinct query bits remain per block. Three segmented
    // prefix stages replace contended per-candidate atomics. Disjoint bits
    // make addition equivalent to OR; the exact-key dedup above is required.
    for (uint32_t shift = 1; shift < Plan::kMinGroupWidth; shift *= 2) {
        BatchPredecessorOffsets(offsets, count, shift);
        Gather(other, blocks, offsets, 0U, count);
        PipeBarrier<PIPE_V>();
        Duplicate(other, Plan::kInvalidSortKey, shift < count ? shift : count);
        PipeBarrier<PIPE_V>();
        Compare(mask, blocks.ReinterpretCast<int32_t>(), other.ReinterpretCast<int32_t>(), CMPMODE::EQ, count);
        PipeBarrier<PIPE_V>();
        Gather(other, unique, offsets, 0U, count);
        PipeBarrier<PIPE_V>();
        Select(other.ReinterpretCast<int32_t>(), mask, other.ReinterpretCast<int32_t>(), 0,
               SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
        PipeBarrier<PIPE_V>();
        Add(unique.ReinterpretCast<int32_t>(), unique.ReinterpretCast<int32_t>(), other.ReinterpretCast<int32_t>(),
            count);
        PipeBarrier<PIPE_V>();
    }
    ArithProgression(offsets.ReinterpretCast<int32_t>(), Plan::kWordBytes, Plan::kWordBytes, count);
    PipeBarrier<PIPE_V>();
    Mins(offsets.ReinterpretCast<int32_t>(), offsets.ReinterpretCast<int32_t>(), int32_t(count - 1) * Plan::kWordBytes,
         count);
    PipeBarrier<PIPE_V>();
    Gather(other, blocks, offsets, 0U, count);
    BatchVectorToScalar();
    other.SetValue(count - 1, Plan::kInvalidSortKey);
    BatchScalarToVector();
    Compare(mask, blocks.ReinterpretCast<int32_t>(), other.ReinterpretCast<int32_t>(), CMPMODE::NE, count);
    PipeBarrier<PIPE_V>();
    GatherMask(offsets, blocks, mask.ReinterpretCast<uint32_t>(), true, count, params, kept);
    PipeBarrier<PIPE_V>();
    uint64_t bitCount = 0;
    GatherMask(other, unique, mask.ReinterpretCast<uint32_t>(), true, count, params, bitCount);
    BatchVectorToScalar();
    return uint32_t(kept);
}

template <bool Causal>
__aicore__ inline void ExpandBatchMask(LocalTensor<uint32_t> output, LocalTensor<uint32_t> ids,
                                       LocalTensor<uint32_t> members, uint32_t first, uint32_t count, int32_t yShift,
                                       int32_t kvLen, int32_t causalBase, int32_t rows)
{
    auto* dst = (__local_mem__ int32_t*)output.GetPhyAddr();
    auto* blockIds = (__local_mem__ int32_t*)ids.GetPhyAddr();
    auto* bits = (__local_mem__ int32_t*)members.GetPhyAddr();
    constexpr uint32_t lanes = AscendC::VECTOR_REG_WIDTH / sizeof(uint32_t);
    uint32_t remaining = count;
    const uint16_t repeats = uint16_t((count + lanes - 1) / lanes);
    const int32_t tokenMask = (1 << yShift) - 1;
    // Once every visible query is before token zero, all masks are empty.
    // Clamping this base also prevents signed overflow for Q much larger than KV.
    const int32_t base = causalBase < -rows ? -rows : causalBase;
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<int32_t> indices, rank, block, member, token, constant, zero, queryMask;
        MicroAPI::RegTensor<int32_t> position, slot;
        MicroAPI::MaskReg active, visible;
        MicroAPI::Arange(indices, int32_t(first));
        for (uint16_t repeat = 0; repeat < repeats; ++repeat) {
            active = MicroAPI::UpdateMask<int32_t>(remaining);
            MicroAPI::Duplicate(constant, yShift, active);
            MicroAPI::ShiftRight(rank, indices, constant, active);
            MicroAPI::DataCopyGather(block, blockIds, (MicroAPI::RegTensor<uint32_t>&)rank, active);
            MicroAPI::DataCopyGather(member, bits, (MicroAPI::RegTensor<uint32_t>&)rank, active);
            MicroAPI::ShiftLeft(block, block, constant, active);
            MicroAPI::Duplicate(constant, tokenMask, active);
            MicroAPI::And(token, indices, constant, active);
            MicroAPI::Add(position, block, token, active);
            MicroAPI::Compares<int32_t, CMPMODE::LT>(visible, position, kvLen, active);
            if constexpr (Causal) {
                MicroAPI::Mins(slot, position, base + rows, active);
                MicroAPI::Adds(slot, slot, -base, active);
                MicroAPI::Maxs(slot, slot, 0, active);
                MicroAPI::Duplicate(queryMask, int32_t(0xff), active);
                MicroAPI::ShiftLeft(queryMask, queryMask, slot, active);
                MicroAPI::And(member, member, queryMask, active);
            }
            MicroAPI::Duplicate(zero, int32_t(0), active);
            MicroAPI::Select(member, member, zero, visible);
            MicroAPI::DataCopy(dst + repeat * lanes, member, active);
            MicroAPI::Adds(indices, indices, int32_t(lanes), active);
        }
    }
}

template <bool Causal>
__aicore__ inline void WriteVectorBatch(LocalTensor<uint32_t> ids, LocalTensor<uint32_t> members,
                                        LocalTensor<uint32_t> temporary, int64_t work, uint32_t rank, uint32_t tile)
{
    temporary.SetSize(tile);
    auto state = extendedStateBuffer_.Get<int64_t>();
    const int32_t kvLen = int32_t(state.GetValue(offsetof(UnionSparseGenA5GroupState, kvLen) / sizeof(int64_t)));
    const int32_t qLen = int32_t(state.GetValue(offsetof(UnionSparseGenA5GroupState, qLen) / sizeof(int64_t)));
    const int32_t local = int32_t(state.GetValue(offsetof(UnionSparseGenA5GroupState, local) / sizeof(int64_t)));
    const int32_t rows = int32_t(
        state.ReinterpretCast<int32_t>().GetValue(offsetof(UnionSparseGenA5GroupState, rows) / sizeof(int32_t)));
    const uint32_t capacity = uint32_t(tiling_->unionCapacity);
    const uint32_t y = uint32_t(tiling_->blockY);
    const int32_t yShift = __builtin_ctz(y);
    GlobalTensor<uint32_t> indexOutput, maskOutput;
    indexOutput.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(unionIdx_) + work * capacity);
    maskOutput.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(exactMask_) + work * capacity * y);
    if (rank != 0) {
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(indexOutput, ids, DataCopyExtParams{1, rank * Plan::kWordBytes, 0, 0, 0});
    }
    // The key sort plane is dead after compaction. Reuse it for contiguous
    // mask tiles; no additional UB or GM storage is required for larger Y.
    for (uint32_t first = 0; first < rank * y; first += tile) {
        const uint32_t count = rank * y - first < tile ? rank * y - first : tile;
        ExpandBatchMask<Causal>(temporary, ids, members, first, count, yShift, kvLen, kvLen - qLen + local, rows);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyPad(maskOutput[first], temporary, DataCopyExtParams{1, count * Plan::kWordBytes, 0, 0, 0});
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
    const uint32_t padding = capacity - rank;
    if (padding != 0) {
        Duplicate(temporary, uint32_t(-1), padding < tile ? padding : tile);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        for (uint32_t first = rank; first < capacity; first += tile) {
            const uint32_t count = capacity - first < tile ? capacity - first : tile;
            DataCopyPad(indexOutput[first], temporary, DataCopyExtParams{1, count * Plan::kWordBytes, 0, 0, 0});
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        Duplicate(temporary, uint32_t(0), padding * y < tile ? padding * y : tile);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        for (uint32_t first = rank * y; first < capacity * y; first += tile) {
            const uint32_t count = capacity * y - first < tile ? capacity * y - first : tile;
            DataCopyPad(maskOutput[first], temporary, DataCopyExtParams{1, count * Plan::kWordBytes, 0, 0, 0});
        }
    }
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}
