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
 * \brief MmadCompute模块：L1→L0搬运 + Mmad（L0C全量累加，无GM部分和）。
 * 参数式（NCDHW/fp16-bf16定-config翻译自通用路径）：
 *   A1→L0A（LoadData2D转置）：kStep=dstStride=Ceil(mLen,16)（M的m0组数，mLen==1时按16补齐）；
 *             mStep=srcStride=Ceil(kLen,16)（K的k0组数，即L1A行距Kpad/16）
 *   B1→L0B（LoadData3D单命令）：l1H=patch行数、l1W=wi、channelSize=Ceil(nLen,hk*wk*16)*16、
 *             kExtension=nLen（N=ci*hwK窗宽）、mStartPt=块起点行内wo偏移、mExtension=kLen；
 *             repeat={0,1,0,Ceil(nLen,16)}
 *   Mmad：m=(mLen==1?16:mLen)（m==1硬件限制需补16，L0C多余列由fixpipe真实mSize截断）、
 *             n=nLen、k=kLen、cmatrixInitVal仅首个分块为true；小块(m*n<2560)补PIPE_M同步
 * 事件（与串联类配合，语义与通用ComputeLoop一致；l1Set/l0pp为当前L1缓冲集/L0半区索引）：
 *   Wait<MTE2_MTE1>(l1Set)→L1→L0装载→Set<MTE1_MTE2>(l1Set，集释放供后续MTE2)→
 *   Set/Wait<MTE1_M>(l0pp)→Mmad→Set<M_MTE1>(l0pp，半区释放)
 */

#ifndef CONV_BP_SMALL_SHAPE_COMPUTE_H
#define CONV_BP_SMALL_SHAPE_COMPUTE_H

#include "conv_bp_small_shape_config.h"

namespace BpSmallShape {

// l1Set/l0pp：当前L1缓冲集与L0A/L0B半区索引（0/1，由串联类按tiling pbuffer乒乓）；
// isFirstMmad：全核首个分块（L0C初始化替代清零）
template <typename SrcT>
__aicore__ inline void MmadCompute(const SmallShapeCtx<SrcT>& ctx, uint32_t k, uint32_t l0pp, uint32_t l1Set,
                                   bool& isFirstMmad)
{
    const uint32_t kLen = ChunkKLen(ctx.cfg, k);
    const uint32_t kPad = CeilDivU64(kLen, SS_C0) * SS_C0;
    // mLen==1需按m0补齐（mmad m==1硬件限制）；kStep=Ceil(mLen,16)对补齐前后一致
    const uint32_t mmadM = (ctx.mLen == 1) ? SS_C0 : ctx.mLen;

    // L1数据就绪
    WaitFlag<HardEvent::MTE2_MTE1>(l1Set);

    // A1→L0A：[cout16组][Kpad行][16] --转置--> L0A NZ [k16组][m][16]
    LoadData2DParamsV2 load2d = {};
    load2d.mStartPosition = 0;
    load2d.kStartPosition = 0;
    load2d.kStep = CeilDivU64(ctx.mLen, SS_C0);
    load2d.dstStride = load2d.kStep;
    load2d.srcStride = kPad / SS_C0;
    load2d.mStep = kPad / SS_C0;
    load2d.ifTranspose = 1;
    LoadData(ctx.l0a, ctx.l1a, load2d);

    // B1→L0B：load3d按(hk,wk)窗提取，N轴=ci*hwK展开为[cin16][hkwk][c0]
    const uint32_t kStart = k * ctx.cfg.baseK;
    const uint32_t hoRows = (kLen - 1) / ctx.cfg.wo + 1;
    const uint32_t hkwk16 = ctx.hwK * SS_C0;
    LoadData3DParamsV2<SrcT> load3d = {};
    load3d.l1H = static_cast<uint16_t>(hoRows + ctx.cfg.hk - 1);
    load3d.l1W = static_cast<uint16_t>(ctx.cfg.wi);
    load3d.padList[0] = 0;
    load3d.padList[1] = 0;
    load3d.padList[2] = 0;
    load3d.padList[3] = SS_PAD_BOTTOM_COMPAT;
    load3d.channelSize = CeilDivU64(ctx.nLen, hkwk16) * SS_C0;
    load3d.kExtension = ctx.nLen;
    load3d.kStartPt = 0;
    load3d.mStartPt = static_cast<uint16_t>(kStart % ctx.cfg.wo);
    load3d.mExtension = kLen;
    load3d.strideW = 1;
    load3d.strideH = 1;
    load3d.filterW = static_cast<uint8_t>(ctx.cfg.wk);
    load3d.filterH = static_cast<uint8_t>(ctx.cfg.hk);
    load3d.dilationFilterW = 1;
    load3d.dilationFilterH = 1;
    load3d.filterSizeW = false;
    load3d.filterSizeH = false;
    load3d.enTranspose = false;
    load3d.fMatrixCtrl = false;
    LoadDataRepeatParamWithStride repeatParam = {0, 1, 0, static_cast<uint16_t>(CeilDivU64(ctx.nLen, SS_C0))};
    SetLoadDataRepeatWithStride(repeatParam);
    LoadDataWithStride(ctx.l0b, ctx.l1b, load3d);

    // L1集释放（MTE1读毕即可被后续MTE2覆写；双缓冲时供2轮后的MTE2使用）
    SetFlag<HardEvent::MTE1_MTE2>(l1Set);

    SetFlag<HardEvent::MTE1_M>(l0pp);
    WaitFlag<HardEvent::MTE1_M>(l0pp);

    MmadParams mmad = {};
    mmad.m = mmadM;
    mmad.n = ctx.nLen;
    mmad.k = kLen;
    mmad.unitFlag = 0;
    mmad.kDirectionAlign = 0;
    mmad.cmatrixSource = 0;
    mmad.cmatrixInitVal = isFirstMmad;
    Mmad(ctx.l0c, ctx.l0a, ctx.l0b, mmad);
    isFirstMmad = false;
    if (mmadM * ctx.nLen < SS_MMAD_BARRIER_THRESHOLD) {
        PipeBarrier<PIPE_M>();
    }

    SetFlag<HardEvent::M_MTE1>(l0pp);
}

} // namespace BpSmallShape

#endif // CONV_BP_SMALL_SHAPE_COMPUTE_H
