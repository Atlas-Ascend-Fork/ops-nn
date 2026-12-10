/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or
 * modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 *
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS
 * SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT
 * NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of
 * the software repository for the full text of the License.
 */
#pragma once
#include "kernel_operator.h"

namespace ChunkLossGradZero {

__aicore__ inline void Process(GM_ADDR output, uint64_t elements, uint32_t cores, uint32_t tile)
{
    using namespace AscendC;
    constexpr uint64_t elementsPerBlock = 32 / sizeof(uint16_t);
    const uint64_t blocks = (elements + elementsPerBlock - 1) / elementsPerBlock;
    const uint64_t perCore = (blocks + cores - 1) / cores * elementsPerBlock;
    const uint64_t start = uint64_t(GetBlockIdx()) * perCore;
    if (start >= elements) {
        return;
    }
    const uint64_t end = start + perCore < elements ? start + perCore : elements;
    GlobalTensor<uint16_t> outputGm;
    outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(output));
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, tile * sizeof(uint16_t));
    const auto zeros = buffer.Get<uint16_t>();
    // FP16 and BF16 both represent positive zero with all bits cleared.
    Duplicate(zeros, uint16_t(0), tile);
    const auto ready = pipe.FetchEventID<HardEvent::V_MTE3>();
    SetFlag<HardEvent::V_MTE3>(ready);
    WaitFlag<HardEvent::V_MTE3>(ready);
    for (uint64_t offset = start; offset < end; offset += tile) {
        const uint32_t count = end - offset < tile ? end - offset : tile;
        DataCopyExtParams copy{1, uint32_t(count * sizeof(uint16_t)), 0, 0, 0};
        DataCopyPad(outputGm[offset], zeros, copy);
    }
}

} // namespace ChunkLossGradZero
