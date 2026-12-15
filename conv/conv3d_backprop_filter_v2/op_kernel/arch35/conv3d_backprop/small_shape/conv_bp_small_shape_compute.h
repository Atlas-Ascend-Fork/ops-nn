/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv_bp_small_shape_compute.h
 * \brief MmadCompute：一个baseK子块的L1→L0装载（见load.h）+ Mmad，结果在L0C中全量累加。
 *        L0C的N轴布局为[cin16组][hkwk][c0]（camodel实测，与通用路径一致），
 *        Mmad的n取nLenPad=ci16*hwK，补齐列不会被后续fixpipe消费。
 */

#ifndef CONV_BP_SMALL_SHAPE_COMPUTE_H
#define CONV_BP_SMALL_SHAPE_COMPUTE_H

#include "conv_bp_small_shape_config.h"
#include "conv_bp_small_shape_load.h"

namespace BpSmallShape {

// j：批内子块序号；l0pp：当前L0半区索引（子块级乒乓）；l1Set：当前L1缓冲集索引（批末释放）；
// isFirstMmad：是否为本核首个Mmad（决定L0C是否清零）
template <typename SrcT>
__aicore__ inline void MmadCompute(const SmallShapeCtx<SrcT>& ctx, const BatchInfo& batch, uint32_t j, uint32_t l0pp,
                                   uint32_t l1Set, bool& isFirstMmad)
{
    // 末子块的K长按批终点收缩
    const bool isLastChunk = (j + 1 == batch.nChunk);
    const uint32_t kLen = isLastChunk ? (batch.bKLen - j * ctx.cfg.baseK) : ctx.cfg.baseK;
    LoadL1ToL0<SrcT>(ctx, batch, j, kLen);

    // 批内全部L1→L0装载入队后释放L1缓冲集（flag在MTE1队列中按序生效）
    if (isLastChunk) {
        SetFlag<HardEvent::MTE1_MTE2>(l1Set);
    }
    SetFlag<HardEvent::MTE1_M>(l0pp);
    WaitFlag<HardEvent::MTE1_M>(l0pp);

    MmadParams mmad = {};
    mmad.m = ctx.mmadM;
    mmad.n = ctx.nLenPad;
    mmad.k = kLen;
    mmad.cmatrixInitVal = isFirstMmad;
    Mmad(ctx.l0c, ctx.l0a, ctx.l0b, mmad);
    isFirstMmad = false;
    if (ctx.mmadBarrier) {
        PipeBarrier<PIPE_M>();
    }
    SetFlag<HardEvent::M_MTE1>(l0pp);
}

} // namespace BpSmallShape

#endif // CONV_BP_SMALL_SHAPE_COMPUTE_H
