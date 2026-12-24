/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MAX_POOL_EXT2_NATIVE_U16_COMMON_W_ROWS_H_
#define MAX_POOL_EXT2_NATIVE_U16_COMMON_W_ROWS_H_
#include "kernel_tpipe.h"
#include "reg_compute/kernel_reg_compute_intf.h"
#include "max_pool_ext2_tiling_data.h"

namespace NsMaxPoolExt2NativeU16Rows {
using namespace AscendC;

__simd_vf__ inline void ReduceRows(__ubuf__ uint16_t* raw, __ubuf__ uint16_t* out, uint32_t height, uint32_t width,
                                   uint32_t pitchElements, uint32_t batch)
{
    Reg::RegTensor<uint16_t> zero;
    Reg::Duplicate(zero, static_cast<uint16_t>(0));
    Reg::MaskReg full = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::StoreAlign(raw + batch * height * pitchElements, zero, full);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    uint32_t validCount = width, roundedCount = pitchElements;
    Reg::MaskReg valid = Reg::UpdateMask<uint16_t>(validCount);
    Reg::MaskReg rounded = Reg::UpdateMask<uint16_t>(roundedCount);
    Reg::MaskReg valueOnly = Reg::CreateMask<uint16_t, Reg::MaskPattern::VL1>();
    const uint16_t planes = static_cast<uint16_t>(batch), rows = static_cast<uint16_t>(height);
    for (uint16_t b = 0; b < planes; ++b) {
        const uint32_t plane = static_cast<uint32_t>(b) * height * pitchElements;
        Reg::RegTensor<uint16_t> source, current, next, merged, broadcast;
        Reg::LoadAlign(source, raw + plane);
        Reg::Reduce<Reg::ReduceType::MAX>(current, source, valid);
        for (uint16_t y = 0; y + 1 < rows; ++y) {
            const uint32_t row = plane + static_cast<uint32_t>(y) * pitchElements;
            Reg::LoadAlign(source, raw + row + pitchElements);
            Reg::Reduce<Reg::ReduceType::MAX>(next, source, valid);
            Reg::Max(merged, current, next, valueOnly);
            Reg::Duplicate(broadcast, merged, rounded);
            Reg::StoreAlign(out + row, broadcast, rounded);
            current = next;
        }
        Reg::Duplicate(broadcast, current, rounded);
        Reg::StoreAlign(out + plane + (height - 1) * pitchElements, broadcast, rounded);
    }
}

__aicore__ inline void Process(GM_ADDR x, GM_ADDR y, const MaxPoolExt2TilingData* t, TPipe* pipe)
{
    TBuf<TPosition::VECIN> rawBuffer;
    TBuf<TPosition::VECOUT> outBuffer;
    pipe->InitBuffer(rawBuffer, static_cast<uint32_t>(t->cwRawBytes));
    pipe->InitBuffer(outBuffer, static_cast<uint32_t>(t->cwOutBytes));
    auto raw = rawBuffer.Get<uint16_t>(), out = outBuffer.Get<uint16_t>();
    auto* rawPtr = reinterpret_cast<__ubuf__ uint16_t*>(raw.GetPhyAddr());
    auto* outPtr = reinterpret_cast<__ubuf__ uint16_t*>(out.GetPhyAddr());
    const auto rawReady = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE2_V>());
    const auto rawConsumed = static_cast<event_t>(pipe->AllocEventID<HardEvent::V_MTE2>());
    const auto outReady = static_cast<event_t>(pipe->AllocEventID<HardEvent::V_MTE3>());
    const auto outConsumed = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE3_V>());
    SetFlag<HardEvent::V_MTE2>(rawConsumed);
    SetFlag<HardEvent::MTE3_V>(outConsumed);
    GlobalTensor<uint16_t> input, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(x));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(y));
    const int64_t core = GetBlockIdx();
    const int64_t first = core * t->cwPlaneFactor + (core < t->cwPlaneTail ? core : t->cwPlaneTail);
    const int64_t owned = t->cwPlaneFactor + (core < t->cwPlaneTail ? 1 : 0);
    const uint32_t height = static_cast<uint32_t>(t->hInDim), width = static_cast<uint32_t>(t->wInDim);
    const uint32_t pitchElements = static_cast<uint32_t>(t->cwRowPitch / 2);
    for (int64_t done = 0; done < owned; done += t->cwBatch) {
        const uint32_t q = static_cast<uint32_t>(owned - done < t->cwBatch ? owned - done : t->cwBatch);
        const int64_t gm = (first + done) * t->hInDim * t->wInDim;
        WaitFlag<HardEvent::V_MTE2>(rawConsumed);
        WaitFlag<HardEvent::MTE3_V>(outConsumed);
        DataCopyExtParams cp(static_cast<uint16_t>(q * height), width * 2, 0, 0, 0);
        DataCopyPadExtParams<uint16_t> pad{true, 0, static_cast<uint8_t>(pitchElements - width), 0};
        DataCopyPad<uint16_t, PaddingMode::Normal>(raw, input[gm], cp, pad);
        SetFlag<HardEvent::MTE2_V>(rawReady);
        WaitFlag<HardEvent::MTE2_V>(rawReady);
        asc_vf_call<ReduceRows>(rawPtr, outPtr, height, width, pitchElements, q);
        SetFlag<HardEvent::V_MTE2>(rawConsumed);
        SetFlag<HardEvent::V_MTE3>(outReady);
        WaitFlag<HardEvent::V_MTE3>(outReady);
        DataCopyPad<uint16_t, PaddingMode::Normal>(output[gm], out, cp);
        SetFlag<HardEvent::MTE3_V>(outConsumed);
    }
    WaitFlag<HardEvent::V_MTE2>(rawConsumed);
    WaitFlag<HardEvent::MTE3_V>(outConsumed);
    pipe->ReleaseEventID<HardEvent::MTE2_V>(rawReady);
    pipe->ReleaseEventID<HardEvent::V_MTE2>(rawConsumed);
    pipe->ReleaseEventID<HardEvent::V_MTE3>(outReady);
    pipe->ReleaseEventID<HardEvent::MTE3_V>(outConsumed);
}
} // namespace NsMaxPoolExt2NativeU16Rows
#endif
