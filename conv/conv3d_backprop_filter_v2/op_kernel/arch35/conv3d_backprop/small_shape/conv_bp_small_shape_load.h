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
 * \file conv_bp_small_shape_load.h
 * \brief LoadIn模块：GM→L1双条Dn2Nz（MTE2阶段）。
 * 布局（NCDHW，dnNum恒1——dk折叠进基本块轴、pad=0/stride=1/dilation=1下窗口恒有效）：
 *   A1(dedy)：源 [howo行×cout段]，相邻howo步长1、相邻cout步长dhwO；
 *             NZ目的 [cout16组][Kpad行][16]，Kpad=Ceil(kLen,16)*16
 *   B1(fmap)：源本轮din平面内 [hiCopyLen*wi行×ciSlice]，相邻cin步长dhwI；
 *             NZ目的 [ci16组][hw行][16]，与load3d的fmatrix视图[c1g][h][w][c0]一致
 *   B1patch行 = 本块K位置覆盖的ho行数 + (hk-1)窗尾（pad=0下恒不越hi，无须截断）
 */

#ifndef CONV_BP_SMALL_SHAPE_LOAD_H
#define CONV_BP_SMALL_SHAPE_LOAD_H

#include "conv_bp_small_shape_config.h"

namespace BpSmallShape {

// dyRoundOff/fmapRoundOff：本轮(batch,dout)的A/B源基址（含本核m/n/dk块偏移，由串联类计算）
template <typename SrcT>
__aicore__ inline void LoadIn(const SmallShapeCtx<SrcT>& ctx, uint64_t dyRoundOff, uint64_t fmapRoundOff, uint32_t k)
{
    const uint32_t kLen = ChunkKLen(ctx.cfg, k);

    // A(dedy)：本轮K分块[k*baseK, +kLen)的howo行 × 本核cout段
    Dn2NzParams aParams = {};
    aParams.dnNum = 1;
    aParams.nValue = kLen;     // howo行数（K方向，w内层连续）
    aParams.dValue = ctx.mLen; // cout段长（NZ内16对齐补齐）
    aParams.srcDValue = ctx.dhwO;
    aParams.dstNzC0Stride = CeilDivU64(kLen, SS_C0) * SS_C0; // Kpad行距
    aParams.dstNzNStride = 1;
    aParams.dstNzMatrixStride = 1;
    DataCopy(ctx.l1a, ctx.dyGm[dyRoundOff + k * ctx.cfg.baseK], aParams);

    // B(fmap)：K分块窗口覆盖的hi行patch（含hk-1窗尾行）
    const uint32_t kStart = k * ctx.cfg.baseK;
    const uint32_t srcHo = kStart / ctx.cfg.wo;
    const uint32_t hoRows = (kLen - 1) / ctx.cfg.wo + 1; // 分块覆盖的ho行数
    const uint32_t hiCopyLen = hoRows + ctx.cfg.hk - 1;  // pad=0下 srcHo+hiCopyLen <= hi 恒成立
    Dn2NzParams bParams = {};
    bParams.dnNum = 1;
    bParams.nValue = static_cast<uint16_t>(hiCopyLen) * ctx.cfg.wi; // 单din平面内hw行（w内层连续）
    bParams.dValue = ctx.ciSlice;                                   // ci段长（NZ内16对齐补齐）
    bParams.srcDValue = ctx.dhwI;
    bParams.srcDnMatrixStride = ctx.hwI;
    bParams.dstNzC0Stride = bParams.nValue;
    bParams.dstNzNStride = 1;
    bParams.dstNzMatrixStride = CeilDivU64(ctx.ciSlice, SS_C0) * bParams.nValue * SS_C0;
    DataCopy(ctx.l1b, ctx.fmapGm[fmapRoundOff + static_cast<uint64_t>(srcHo) * ctx.cfg.wi], bParams);
}

} // namespace BpSmallShape

#endif // CONV_BP_SMALL_SHAPE_LOAD_H
