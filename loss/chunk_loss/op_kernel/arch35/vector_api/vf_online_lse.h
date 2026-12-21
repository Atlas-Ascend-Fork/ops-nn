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
 * \file vf_online_lse.h
 * \brief ChunkLoss arch35 online LSE（max / sum）
 *
 * Reg VF 完成 Sub+Exp；reduce 使用 LocalTensor 接口。
 */
#ifndef CHUNKLOSS_ARCH35_VF_ONLINE_LSE_H_
#define CHUNKLOSS_ARCH35_VF_ONLINE_LSE_H_

#include "copy_z_dz.h"

namespace NsChunkLoss {

template <bool cacheExp>
__simd_vf__ inline void VfSubBrcbExp(__ubuf__ float* expLogits, __ubuf__ float* logits, __ubuf__ float* brcbMax,
                                     uint16_t rows)
{
    using namespace AscendC::Reg;
    RegTensor<float> z0, z1, z2, z3, m;
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    RegTensor<half> low;
    RegTensor<float> scaled;
    for (uint16_t r = 0; r < rows; ++r) {
        DataCopy<float, LoadDist::DIST_BRC_B32>(m, brcbMax + r * 8);
        DataCopy<float, LoadDist::DIST_NORM>(z0, logits + r * kTileN);
        DataCopy<float, LoadDist::DIST_NORM>(z1, logits + r * kTileN + 64);
        DataCopy<float, LoadDist::DIST_NORM>(z2, logits + r * kTileN + 128);
        DataCopy<float, LoadDist::DIST_NORM>(z3, logits + r * kTileN + 192);
        Sub(z0, z0, m, all);
        Sub(z1, z1, m, all);
        Sub(z2, z2, m, all);
        Sub(z3, z3, m, all);
        Exp(z0, z0, all);
        Exp(z1, z1, all);
        Exp(z2, z2, all);
        Exp(z3, z3, all);
        if constexpr (cacheExp) {
            // Compact the checkpoint after loading all FP32 values for this row.
            auto dst = (__ubuf__ half*)logits + r * kTileN;
            Muls(scaled, z0, kExpLogitScale, all);
            Cast<half, float, kCheckpointCast>(low, scaled, all);
            StoreAlign<half, StoreDist::DIST_PACK_B32>(dst, low, all);
            Muls(scaled, z1, kExpLogitScale, all);
            Cast<half, float, kCheckpointCast>(low, scaled, all);
            StoreAlign<half, StoreDist::DIST_PACK_B32>(dst + 64, low, all);
            Muls(scaled, z2, kExpLogitScale, all);
            Cast<half, float, kCheckpointCast>(low, scaled, all);
            StoreAlign<half, StoreDist::DIST_PACK_B32>(dst + 128, low, all);
            Muls(scaled, z3, kExpLogitScale, all);
            Cast<half, float, kCheckpointCast>(low, scaled, all);
            StoreAlign<half, StoreDist::DIST_PACK_B32>(dst + 192, low, all);
        }
        DataCopy<float, StoreDist::DIST_NORM>(expLogits + r * kTileN, z0, all);
        DataCopy<float, StoreDist::DIST_NORM>(expLogits + r * kTileN + 64, z1, all);
        DataCopy<float, StoreDist::DIST_NORM>(expLogits + r * kTileN + 128, z2, all);
        DataCopy<float, StoreDist::DIST_NORM>(expLogits + r * kTileN + 192, z3, all);
    }
}

CHUNKLOSS_DEVICE void OnlineMax(AscendC::LocalTensor<float>& logits, AscendC::LocalTensor<float>& maxTensor,
                                AscendC::LocalTensor<float>& preMax, uint32_t rows)
{
    int32_t repeatTimes = static_cast<int32_t>(rows * kTileN / kDataPerRepeat);
    if (repeatTimes > kMaxReduceRepeat) {
        int32_t first = (repeatTimes / 2 + 7) / 8 * 8;
        int32_t second = repeatTimes - first;
        AscendC::WholeReduceMax(maxTensor, logits, static_cast<uint64_t>(kDataPerRepeat), first, 1, 1, 8);
        AscendC::WholeReduceMax(maxTensor[first * 2], logits[first * kDataPerRepeat],
                                static_cast<uint64_t>(kDataPerRepeat), second, 1, 1, 8);
    } else {
        AscendC::WholeReduceMax(maxTensor, logits, static_cast<uint64_t>(kDataPerRepeat), repeatTimes, 1, 1, 8);
    }
    AscendC::PipeBarrier<PIPE_V>();
    uint8_t dupRepeat = static_cast<uint8_t>((rows * 8 + kDataPerRepeat - 1) / kDataPerRepeat);
    uint64_t dupMask[2] = {0b1010101010101010101010101010101010101010101010101010101010101010u, 0};
    AscendC::Duplicate(maxTensor.template ReinterpretCast<int32_t>(), kNegInfBits, dupMask, dupRepeat, 1, 8);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::BlockReduceMax(maxTensor, maxTensor, dupRepeat, static_cast<uint64_t>(kDataPerRepeat), 1, 1, 8);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Max(maxTensor, maxTensor, preMax, rows);
}

CHUNKLOSS_DEVICE void OnlineSum(AscendC::LocalTensor<float>& logits, AscendC::LocalTensor<float>& expLogits,
                                AscendC::LocalTensor<float>& sumTensor, AscendC::LocalTensor<float>& brcbMax,
                                AscendC::LocalTensor<float>& preMax, AscendC::LocalTensor<float>& preSum,
                                AscendC::LocalTensor<float>& maxTensor, uint32_t rows, bool cacheExp,
                                AscendC::LocalTensor<float>& correction)
{
    uint8_t brcbRepeat = static_cast<uint8_t>((rows + 7) / 8);
    AscendC::Brcb(brcbMax, maxTensor, brcbRepeat, {1, 8});
    AscendC::Sub(preMax, preMax, maxTensor, rows);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(preMax, preMax, rows);
    AscendC::Mul(preSum, preSum, preMax, rows);
    AscendC::Mul(correction, correction, preMax, rows);
    AscendC::PipeBarrier<PIPE_V>();

    __ubuf__ float* logitsPtr = (__ubuf__ float*)logits.GetPhyAddr();
    __ubuf__ float* brcbPtr = (__ubuf__ float*)brcbMax.GetPhyAddr();
    __ubuf__ float* expLogitsPtr = (__ubuf__ float*)expLogits.GetPhyAddr();
    if (cacheExp) {
        VfSubBrcbExp<true>(expLogitsPtr, logitsPtr, brcbPtr, static_cast<uint16_t>(rows));
    } else {
        VfSubBrcbExp<false>(expLogitsPtr, logitsPtr, brcbPtr, static_cast<uint16_t>(rows));
    }
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Duplicate(sumTensor, 0.0f, rows * 8);
    AscendC::PipeBarrier<PIPE_V>();
    // Four repeats per row keep each partial-reduction destination 32-byte aligned.
    const int32_t firstRepeat = static_cast<int32_t>((rows + 1u) / 2u * 4u);
    const int32_t secondRepeat = static_cast<int32_t>(rows * 4u) - firstRepeat;
    AscendC::WholeReduceSum(sumTensor, expLogits, static_cast<uint64_t>(kDataPerRepeat), firstRepeat, 2, 1, 8);
    if (secondRepeat > 0) {
        AscendC::WholeReduceSum(sumTensor[firstRepeat * 2], expLogits[firstRepeat * kDataPerRepeat],
                                static_cast<uint64_t>(kDataPerRepeat), secondRepeat, 2, 1, 8);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceSum(sumTensor, sumTensor, static_cast<uint64_t>(8), static_cast<int32_t>(rows), 1, 1, 1);
    AscendC::PipeBarrier<PIPE_V>();
    // Rescale the compensation with its sum. brcbMax is dead after VfSubBrcbExp.
    AscendC::Sub(brcbMax, sumTensor, correction, rows);
    AscendC::Add(sumTensor, preSum, brcbMax, rows);
    AscendC::Sub(correction, sumTensor, preSum, rows);
    AscendC::Sub(correction, correction, brcbMax, rows);
}

} // namespace NsChunkLoss

#endif
