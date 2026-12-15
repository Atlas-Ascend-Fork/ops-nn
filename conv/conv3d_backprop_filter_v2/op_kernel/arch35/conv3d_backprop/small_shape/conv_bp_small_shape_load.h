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
 * \brief 搬运模块：LoadIn（GM→L1，每个驻留批一次）与LoadL1ToL0（L1→L0，每个baseK子块一次）。
 *        A1(dedy)为NZ布局[cout16组][K行][16]；B1(fmap)为NZ布局[ci16组][hw行][16]（即load3d的fmatrix视图）。
 *        B侧窗口的装载行数与顶部pad存于BatchInfo.bhWin，Dn2Nz与load3d共用，保证两边读取范围一致。
 */

#ifndef CONV_BP_SMALL_SHAPE_LOAD_H
#define CONV_BP_SMALL_SHAPE_LOAD_H

#include "conv_bp_small_shape_config.h"

namespace BpSmallShape {

// dyRoundOff/fmapRoundOff：当前batch*dout轮内本核A/B块的GM基址（由串联类计算）
template <typename SrcT>
__aicore__ inline void LoadIn(const SmallShapeCtx<SrcT>& ctx, uint64_t dyRoundOff, uint64_t fmapRoundOff,
                              const BatchInfo& batch)
{
    // A(dedy)：[批bKLen个K行 × cout段]，源地址相邻K步长1、相邻cout步长dhwO
    Dn2NzParams aParams = {};
    aParams.dnNum = 1;
    aParams.nValue = batch.bKLen;
    aParams.dValue = ctx.mLen;
    aParams.srcDValue = ctx.dhwO;
    aParams.dstNzC0Stride = batch.kGrp * SS_C0;
    aParams.dstNzNStride = 1;
    aParams.dstNzMatrixStride = 1;
    DataCopy(ctx.l1a, ctx.dyGm[dyRoundOff + batch.bStart], aParams);

    // B(fmap)：[窗口实装行 × ci段]，源地址相邻(h,w)步长1、相邻cin步长dhwI
    Dn2NzParams bParams = {};
    bParams.dnNum = 1;
    bParams.nValue = static_cast<uint16_t>(batch.bhWin.loadRows) * ctx.cfg.wi;
    bParams.dValue = ctx.ciSlice;
    bParams.srcDValue = ctx.dhwI;
    bParams.srcDnMatrixStride = ctx.hwI;
    bParams.dstNzC0Stride = bParams.nValue;
    bParams.dstNzNStride = 1;
    bParams.dstNzMatrixStride = ctx.ci16 * bParams.nValue;
    DataCopy(ctx.l1b, ctx.fmapGm[fmapRoundOff + static_cast<uint64_t>(batch.bhWin.srcRow) * ctx.cfg.wi], bParams);
}

template <typename SrcT>
__aicore__ inline void LoadL1ToL0(const SmallShapeCtx<SrcT>& ctx, const BatchInfo& batch, uint32_t j, uint32_t kLen)
{
    // A1→L0A：A1 NZ [cout16组][K行][16]按子块转置为L0A NZ [k16组][cout][16]
    // （对照通用路径LoadL12L0a的fp16分支：kStep=dstStride=Ceil(mLen,16)为M组数，
    //   srcStride为批K的16对齐组数，mStep为本子块的K组数，源偏移=子块首K*16）
    LoadData2DParamsV2 load2d = {};
    load2d.kStep = ctx.mLen16 / SS_C0; // M组数
    load2d.dstStride = load2d.kStep;   // dst侧按M组步进
    load2d.srcStride = batch.kGrp;     // 源内K行距（每行16个元素）
    load2d.mStep = CeilDivU64(kLen, SS_C0);
    load2d.ifTranspose = 1;
    const uint32_t aSrcOff = j * ctx.cfg.baseK * SS_C0;
    LoadData(ctx.l0a, ctx.l1a[aSrcOff], load2d);

    // B1→L0B：load3d按(hk,wk)窗从B1提取本子块K范围的fmap窗口。
    // N轴为[cin16组][hkwk][c0]，故channelSize取ci16、kExtension取nLenPad=ci16*hwK；
    // mStartPt=批首列偏移+子块首K（硬件按wo换行，批首不在行首的批靠列偏移修正）；
    // mExtension按16填充（3510约束），尾部窗多读的数据不会被Mmad的k消费
    LoadData3DParamsV2<SrcT> load3d = {};
    load3d.l1H = static_cast<uint16_t>(batch.bhWin.loadRows);
    load3d.l1W = static_cast<uint16_t>(ctx.cfg.wi);
    load3d.padList[0] = static_cast<uint8_t>(ctx.cfg.padL);
    load3d.padList[1] = static_cast<uint8_t>(ctx.cfg.padR);
    load3d.padList[2] = static_cast<uint8_t>(batch.bhWin.padUpClamp);
    load3d.padList[3] = SS_PAD_BOTTOM_COMPAT;
    load3d.channelSize = static_cast<uint16_t>(ctx.ci16);
    load3d.kExtension = static_cast<uint16_t>(ctx.nLenPad);
    load3d.mStartPt = static_cast<uint16_t>(batch.colDrift + j * ctx.cfg.baseK);
    load3d.mExtension = static_cast<uint16_t>(CeilDivU64(kLen, SS_C0) * SS_C0);
    load3d.strideW = static_cast<uint8_t>(ctx.cfg.strideW);
    load3d.strideH = static_cast<uint8_t>(ctx.cfg.strideH);
    load3d.filterW = static_cast<uint8_t>(ctx.cfg.wk);
    load3d.filterH = static_cast<uint8_t>(ctx.cfg.hk);
    // dilation恒为1（host准入），取默认值；repeat的dstStride为N轴的16宽分形数
    LoadDataRepeatParamWithStride repeatParam = {0, SS_LOAD3D_REPEAT_TIMES, 0,
                                                 static_cast<uint16_t>(ctx.nLenPad / SS_C0)};
    SetLoadDataRepeatWithStride(repeatParam);
    LoadDataWithStride(ctx.l0b, ctx.l1b, load3d);
}

} // namespace BpSmallShape

#endif // CONV_BP_SMALL_SHAPE_LOAD_H
