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
 * \file vf_build_dz.h
 * \brief ChunkLoss arch35 BuildDz（softmax − one_hot）
 *
 * Reg VF 完成 Sub/Exp，再按 dzScale 与标签写出 dZ。
 */
#ifndef CHUNKLOSS_ARCH35_VF_BUILD_DZ_H_
#define CHUNKLOSS_ARCH35_VF_BUILD_DZ_H_

#include "../chunk_loss_common_arch35.h"

namespace NsChunkLoss {

// Retain the native dZ bits while packing 32-byte C0 blocks. A single spare
// row per UB plane keeps adjacent planes from using the same UB bank.
__simd_vf__ inline void PackDzFractal(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* src, uint16_t rows)
{
    using namespace AscendC::Reg;
    constexpr uint32_t c0 = 16u;
    const uint32_t blockStride = rows + 1u;
    auto right = dst + 8u * blockStride * c0;
    auto input = src;
    auto inputRight = src + 128u;
    MaskReg mask = CreateMask<uint16_t, MaskPattern::ALL>();
    RegTensor<uint16_t> low, high;
    for (uint16_t row = 0; row < rows; ++row) {
        DataCopy<uint16_t, PostLiteral::POST_MODE_UPDATE>(low, input, kTileN);
        DataCopy<uint16_t, PostLiteral::POST_MODE_UPDATE>(high, inputRight, kTileN);
        DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(dst, low, blockStride, 1u,
                                                                                         mask);
        DataCopy<uint16_t, DataCopyMode::DATA_BLOCK_COPY, PostLiteral::POST_MODE_UPDATE>(right, high, blockStride, 1u,
                                                                                         mask);
    }
}

/** Sub(max)→Exp→Mul(scale) fused into one VF. */
__simd_vf__ inline void VfSubMaxExpMul(__ubuf__ float* logits, __ubuf__ float* brcbMax, __ubuf__ float* brcbScale,
                                       uint16_t rows)
{
    using namespace AscendC::Reg;
    RegTensor<float> z0, z1, z2, z3, m, s;
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    for (uint16_t r = 0; r < rows; ++r) {
        DataCopy<float, LoadDist::DIST_BRC_B32>(m, brcbMax + r * 8);
        DataCopy<float, LoadDist::DIST_BRC_B32>(s, brcbScale + r * 8);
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
        Mul(z0, z0, s, all);
        Mul(z1, z1, s, all);
        Mul(z2, z2, s, all);
        Mul(z3, z3, s, all);
        DataCopy<float, StoreDist::DIST_NORM>(logits + r * kTileN, z0, all);
        DataCopy<float, StoreDist::DIST_NORM>(logits + r * kTileN + 64, z1, all);
        DataCopy<float, StoreDist::DIST_NORM>(logits + r * kTileN + 128, z2, all);
        DataCopy<float, StoreDist::DIST_NORM>(logits + r * kTileN + 192, z3, all);
    }
}

CHUNKLOSS_DEVICE void PrepareDzScale(AscendC::LocalTensor<float>& preMax, AscendC::LocalTensor<float>& preSum,
                                     AscendC::LocalTensor<float>& brcbMax, AscendC::LocalTensor<float>& brcbScale,
                                     AscendC::LocalTensor<float>& rowScale, const bool* valid, uint32_t rows,
                                     float dzScale)
{
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    for (uint32_t r = 0; r < rows; ++r) {
        float s = preSum.GetValue(r);
        rowScale.SetValue(r, (valid[r] && s > 0.0f) ? (dzScale / s) : 0.0f);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
    AscendC::Brcb(brcbMax, preMax, static_cast<uint8_t>((rows + 7) / 8), {1, 8});
    AscendC::Brcb(brcbScale, rowScale, static_cast<uint8_t>((rows + 7) / 8), {1, 8});
    AscendC::PipeBarrier<PIPE_V>();
}

template <typename Element>
CHUNKLOSS_DEVICE void BuildDz(AscendC::LocalTensor<float>& logits, AscendC::LocalTensor<Element>& dzUb,
                              AscendC::LocalTensor<float>& brcbMax, AscendC::LocalTensor<float>& brcbScale,
                              const bool* valid, const int64_t* lab, uint32_t rows, uint32_t actualN, uint32_t n0,
                              float dzScale, uint32_t padLeft, bool applyOneHot)
{
    __ubuf__ float* logitsPtr = (__ubuf__ float*)logits.GetPhyAddr();
    __ubuf__ float* brcbMaxPtr = (__ubuf__ float*)brcbMax.GetPhyAddr();
    __ubuf__ float* brcbScalePtr = (__ubuf__ float*)brcbScale.GetPhyAddr();
    VfSubMaxExpMul(logitsPtr, brcbMaxPtr, brcbScalePtr, static_cast<uint16_t>(rows));
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    const int64_t own0 = static_cast<int64_t>(n0 + padLeft);
    const int64_t own1 = static_cast<int64_t>(n0 + actualN);
    const bool fullTile = (padLeft == 0u && actualN == kTileN);
    for (uint32_t r = 0; r < rows; ++r) {
        if (!valid[r]) {
            AscendC::Duplicate(logits[r * kTileN], 0.0f, kTileN);
            continue;
        }
        if (!fullTile) {
            if (actualN < kTileN) {
                uint32_t pad = kTileN - actualN;
                uint32_t aligned = (pad * static_cast<uint32_t>(sizeof(float)) / 32u) * 32u /
                                   static_cast<uint32_t>(sizeof(float));
                if (aligned > 0u) {
                    AscendC::Duplicate(logits[r * kTileN + actualN], 0.0f, aligned);
                }
                for (uint32_t c = actualN + aligned; c < kTileN; ++c) {
                    logits.SetValue(r * kTileN + c, 0.0f);
                }
            }
            if (padLeft >= 8u) {
                const uint32_t nAligned = (padLeft / 8u) * 8u;
                AscendC::Duplicate(logits[r * kTileN], 0.0f, nAligned);
                for (uint32_t c = nAligned; c < padLeft; ++c) {
                    logits.SetValue(r * kTileN + c, 0.0f);
                }
            } else {
                for (uint32_t c = 0; c < padLeft; ++c) {
                    logits.SetValue(r * kTileN + c, 0.0f);
                }
            }
        }
        if (applyOneHot) {
            int64_t y = lab[r];
            if (y >= own0 && y < own1) {
                uint32_t col = static_cast<uint32_t>(y - static_cast<int64_t>(n0));
                logits.SetValue(r * kTileN + col, logits.GetValue(r * kTileN + col) - dzScale);
            }
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::Cast(dzUb, logits, AscendC::RoundMode::CAST_ROUND, rows * kTileN);
}

} // namespace NsChunkLoss

#endif
