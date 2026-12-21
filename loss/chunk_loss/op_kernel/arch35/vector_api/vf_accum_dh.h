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
 * \file vf_accum_dh.h
 * \brief ChunkLoss arch35 Vector float 累加 dH
 *
 * 在 UB 上以 float 完成 dH += dZ @ W，并提供 UseVecDh 路径选择。
 */
#ifndef CHUNKLOSS_ARCH35_VF_ACCUM_DH_H_
#define CHUNKLOSS_ARCH35_VF_ACCUM_DH_H_

#include "../chunk_loss_common_arch35.h"
#include "copy_z_dz.h"

namespace NsChunkLoss {

/** Zero a [rows, actualH] stripe of gmDhAcc (row stride = h, UB row stride = kTileH). */
CHUNKLOSS_DEVICE void ZeroDhTile(AscendC::GlobalTensor<float> gmDhAcc, AscendC::LocalTensor<float>& ub, uint64_t dhBase,
                                 uint32_t rowBegin, uint32_t rows, uint32_t h0, uint32_t actualH, uint32_t h)
{
    AscendC::Duplicate(ub, 0.0f, rows * kTileH);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    StoreDhTile(gmDhAcc, ub, dhBase, rowBegin, rows, h0, actualH, h);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
}

/**
 * dhUb[rows, kTileH] += dzFloat[rows, kTileN] @ W[n0Cube:n0Cube+nCube, h0:h0+actualH]
 * W is Element [V,H] row-major. padLeft cols of dz are zero (stub); safe to include.
 *
 * 先批量 GetValue 取 scales，再统一 Axpy。
 * 列地址常非 32B 对齐，不能对 dz 列直接 DIST_BRC。
 */
template <typename Element>
CHUNKLOSS_DEVICE void VecAccumDhTile(AscendC::LocalTensor<float>& dhUb, AscendC::LocalTensor<float>& dzFloat,
                                     AscendC::LocalTensor<Element>& wElem, AscendC::LocalTensor<float>& wFloat,
                                     AscendC::GlobalTensor<Element> gmW, uint32_t rows, uint32_t n0Cube, uint32_t nCube,
                                     uint32_t h0, uint32_t actualH, uint32_t fullH)
{
    float scales[64];
    for (uint32_t k = 0; k < nCube; ++k) {
        AscendC::GlobalTensor<Element> src = gmW[static_cast<uint64_t>(n0Cube + k) * fullH + h0];
        AscendC::DataCopyPad(wElem, src, {1, static_cast<uint32_t>(actualH * sizeof(Element)), 0, 0, 0},
                             {false, 0, 0, static_cast<Element>(0)});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::Cast(wFloat, wElem, AscendC::RoundMode::CAST_NONE, actualH);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        const uint32_t nR = rows < 64u ? rows : 64u;
        for (uint32_t r = 0; r < nR; ++r) {
            scales[r] = dzFloat.GetValue(r * kTileN + k);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
        for (uint32_t r = 0; r < nR; ++r) {
            if (scales[r] == 0.0f) {
                continue;
            }
            AscendC::Axpy(dhUb[r * kTileH], wFloat, scales[r], actualH);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }
}

/** True when UseCubePass2Dh is false (Vector float dH path). */
CHUNKLOSS_DEVICE bool UseVecDh(uint32_t m, uint32_t h, uint32_t v, uint32_t nSplit)
{
    return !UseCubePass2Dh(m, h, v, nSplit);
}

} // namespace NsChunkLoss

#endif
