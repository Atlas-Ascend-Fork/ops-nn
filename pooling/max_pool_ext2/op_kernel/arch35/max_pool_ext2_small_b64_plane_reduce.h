/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MAX_POOL_EXT2_SMALL_B64_PLANE_REDUCE_H_
#define MAX_POOL_EXT2_SMALL_B64_PLANE_REDUCE_H_

#include "kernel_tpipe.h"
#include "reg_compute/kernel_reg_compute_intf.h"
#include "max_pool_ext2_tiling_data.h"

namespace NsMaxPoolExt2SmallB64 {
using namespace AscendC;

// Inputs are dense complete planes. Only the actual batch tail needs an initialized guard.
__simd_vf__ inline void ReduceBatch(__ubuf__ int64_t* raw, __ubuf__ int64_t* out, uint32_t planeElements,
                                    uint32_t batch)
{
    constexpr int64_t minimum = -9223372036854775807LL - 1;
    Reg::RegTensor<int64_t> empty, zero;
    Reg::Duplicate(empty, minimum);
    Reg::Duplicate(zero, static_cast<int64_t>(0));
    Reg::MaskReg full = Reg::CreateMask<int64_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg vl1 = Reg::CreateMask<int64_t, Reg::MaskPattern::VL1>();
    Reg::MaskReg vl4 = Reg::CreateMask<int64_t, Reg::MaskPattern::VL4>();
    const uint32_t guardOffset = batch * planeElements;
    Reg::StoreAlign(raw + guardOffset, empty, full);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    const uint16_t batches = static_cast<uint16_t>(batch), elements = static_cast<uint16_t>(planeElements);
    for (uint16_t b = 0; b < batches; ++b) {
        const uint32_t inputOffset = static_cast<uint32_t>(b) * planeElements;
        const uint32_t outputOffset = static_cast<uint32_t>(b) * 4;
        Reg::RegTensor<int64_t> acc, value, next, reduced, valueOnly;
        uint16_t first = 0;
        if (elements >= 32) {
            Reg::LoadAlign(acc, raw + inputOffset);
            first = 32;
        } else {
            acc = empty;
        }
        for (uint16_t e = first; e < elements; e += 32) {
            uint32_t count = elements - e < 32 ? elements - e : 32;
            Reg::MaskReg active = Reg::UpdateMask<int64_t>(count);
            Reg::LoadAlign(value, raw + inputOffset + e);
            Reg::Max(next, acc, value, active);
            // Native Max is ZEROING; keep the previous accumulator outside this chunk's tail.
            Reg::Select(acc, next, acc, active);
        }
        Reg::Reduce<Reg::ReduceType::MAX>(reduced, acc, full);
        // Discard the index lane and initialize the entire aligned 32-byte output slot.
        Reg::Select(valueOnly, reduced, zero, vl1);
        Reg::StoreAlign(out + outputOffset, valueOnly, vl4);
    }
}

__aicore__ inline void Process(GM_ADDR x, GM_ADDR y, const MaxPoolExt2TilingData* t, TPipe* pipe)
{
    // Physical buffer #0 owns all raw DMA/guard/load accesses; #1 owns output slots and MTE3 reads.
    TBuf<TPosition::VECIN> rawBuffer;
    TBuf<TPosition::VECOUT> outBuffer;
    pipe->InitBuffer(rawBuffer, static_cast<uint32_t>(t->sbRawBytes));
    pipe->InitBuffer(outBuffer, static_cast<uint32_t>(t->sbOutBytes));
    auto raw = rawBuffer.Get<int64_t>(), out = outBuffer.Get<int64_t>();
    auto* rawPtr = reinterpret_cast<__ubuf__ int64_t*>(raw.GetPhyAddr());
    auto* outPtr = reinterpret_cast<__ubuf__ int64_t*>(out.GetPhyAddr());
    const auto rawReady = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE2_V>());
    const auto rawConsumed = static_cast<event_t>(pipe->AllocEventID<HardEvent::V_MTE2>());
    const auto outReady = static_cast<event_t>(pipe->AllocEventID<HardEvent::V_MTE3>());
    const auto outConsumed = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE3_V>());
    // Publish initially free ownership. Each task acquires both buffers before
    // writing, and publishes the same tokens after their consumers finish.
    SetFlag<HardEvent::V_MTE2>(rawConsumed);
    SetFlag<HardEvent::MTE3_V>(outConsumed);
    GlobalTensor<int64_t> input, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(x));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(y));
    const int64_t planes = t->totalElements, core = GetBlockIdx();
    const int64_t first = core * t->sbTaskFactor + (core < t->sbTaskTail ? core : t->sbTaskTail);
    const int64_t tasks = t->sbTaskFactor + (core < t->sbTaskTail ? 1 : 0);
    const uint32_t planeElements = static_cast<uint32_t>(t->sbPlaneElements);
    for (int64_t task = 0; task < tasks; ++task) {
        WaitFlag<HardEvent::V_MTE2>(rawConsumed);
        WaitFlag<HardEvent::MTE3_V>(outConsumed);
        const int64_t plane = (first + task) * t->sbBatch;
        const uint32_t batch = static_cast<uint32_t>(planes - plane < t->sbBatch ? planes - plane : t->sbBatch);
        DataCopyExtParams copyIn(1, batch * planeElements * 8, 0, 0, 0);
        DataCopyPadExtParams<int64_t> pad{false, 0, 0, 0};
        DataCopyPad<int64_t, PaddingMode::Normal>(raw, input[plane * t->sbPlaneElements], copyIn, pad);
        SetFlag<HardEvent::MTE2_V>(rawReady);
        WaitFlag<HardEvent::MTE2_V>(rawReady);
        asc_vf_call<ReduceBatch>(rawPtr, outPtr, planeElements, batch);
        SetFlag<HardEvent::V_MTE2>(rawConsumed);
        SetFlag<HardEvent::V_MTE3>(outReady);
        WaitFlag<HardEvent::V_MTE3>(outReady);
        // Normal mode advances UB by Align32(8)=32 bytes and GM by 8 bytes per block.
        DataCopyExtParams copyOut(static_cast<uint16_t>(batch), 8, 0, 0, 0);
        DataCopyPad<int64_t, PaddingMode::Normal>(output[plane], out, copyOut);
        SetFlag<HardEvent::MTE3_V>(outConsumed);
    }
    WaitFlag<HardEvent::V_MTE2>(rawConsumed);
    WaitFlag<HardEvent::MTE3_V>(outConsumed);
    pipe->ReleaseEventID<HardEvent::MTE2_V>(rawReady);
    pipe->ReleaseEventID<HardEvent::V_MTE2>(rawConsumed);
    pipe->ReleaseEventID<HardEvent::V_MTE3>(outReady);
    pipe->ReleaseEventID<HardEvent::MTE3_V>(outConsumed);
}
} // namespace NsMaxPoolExt2SmallB64
#endif
